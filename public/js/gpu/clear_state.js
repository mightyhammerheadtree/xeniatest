/**
 * clear_state.js — the Xenos guest render-target CLEAR path.
 *
 * On the Xenos the guest does not have a "clear the framebuffer" command:
 * the render target is cleared by the *copy* path. The guest programs
 * RB_COPY_CONTROL with a clear enable, points the copy source at the render
 * target it wants cleared (render target 0…3 for color, 4 for depth) and
 * issues a draw with RB_MODECONTROL.edram_mode = kCopy. The copy itself
 * moves eDRAM into main RAM; the clear-enable bits make the same operation
 * *also* clear the copied region, so a clear-only operation is a copy whose
 * destination is empty.
 *
 * xenia (BSD-3-Clause) is the reference:
 *   - gpu/draw_util.h  ResolveInfo::IsCopyingDepth()   copy_src_select >= 4
 *                       ResolveInfo::IsClearingDepth()  depth_clear_enable != 0
 *                       ResolveInfo::IsClearingColor()  !IsCopyingDepth() &&
 *                                                        color_clear_enable != 0
 *                       GetDepthClearShaderConstants() rb_depth_clear → both slots
 *                       GetColorClearShaderConstants() rb_color_clear / _lo → slots
 *   - gpu/draw_util.cc  GetResolveInfo(): the clear/copy rectangle comes from
 *                       the guest's vertex fetch 0 (three 2-component vertices
 *                       written by the CPU), converted to 16.8 fixed point, then
 *                       window-offset, scissor-clamped, 8-pixel aligned and
 *                       clamped to the surface pitch.
 *   - gpu/d3d12/d3d12_render_target_cache.cc PerformTransfersAndResolveClears():
 *                       the guest clear value → the host clear value, per
 *                       target format.
 *
 * This module is pure: it decodes registers into numbers. It never touches
 * WebGPU. The command processor gates the copy-mode draw and the backend
 * applies the clear (see webgpu_backend.js#clearRenderTargets).
 */
(function (global) {
  'use strict';

  class XenosClearStateError extends Error {}

  // Register indices (xenia gpu/register_table.inc).
  const RB_COPY_CONTROL = 0x2318;
  const RB_COPY_DEST_BASE = 0x2319;
  const RB_COPY_DEST_PITCH = 0x231a;
  const RB_COPY_DEST_INFO = 0x231b;
  const RB_DEPTH_CLEAR = 0x231d;
  const RB_COLOR_CLEAR = 0x231e;
  const RB_COLOR_CLEAR_LO = 0x231f;

  // xenos::CopyCommand (xenia gpu/xenos.h) — RB_COPY_CONTROL bits 20-21.
  // xenia's GetResolveInfo refuses anything but kRaw/kConvert.
  const COPY_COMMAND_RAW = 0;
  const COPY_COMMAND_CONVERT = 1;
  const COPY_COMMAND_CONSTANT_ONE = 2;
  const COPY_COMMAND_NULL = 3;

  // xenos::kMaxColorRenderTargets — the copy source select that means "depth".
  const K_MAX_COLOR_RENDER_TARGETS = 4;

  // xenos::kResolveAlignmentPixels — the copy/clear rectangle is 8-pixel aligned.
  const K_RESOLVE_ALIGNMENT_PIXELS = 8;

  /**
   * Decode RB_COPY_CONTROL.
   * @param {number} value
   * @returns {{value:number, copySrcSelect:number, copySampleSelect:number,
   *   colorClearEnable:number, depthClearEnable:number, copyCommand:number,
   *   copyingDepth:boolean, clearingColor:boolean, clearingDepth:boolean}}
   */
  function decodeCopyControl(value) {
    const v = value >>> 0;
    const copySrcSelect = v & 0x7;
    const copyingDepth = copySrcSelect >= K_MAX_COLOR_RENDER_TARGETS;
    const colorClearEnable = (v >>> 8) & 0x1;
    const depthClearEnable = (v >>> 9) & 0x1;
    return {
      value: v,
      copySrcSelect,
      copySampleSelect: (v >>> 4) & 0x7,
      colorClearEnable,
      depthClearEnable,
      copyCommand: (v >>> 20) & 0x3,
      // xenia: IsCopyingDepth() — the copy source is the depth render target.
      copyingDepth,
      // xenia: IsClearingColor() — a color clear is suppressed when the copy
      // source is the depth target.
      clearingColor: !copyingDepth && colorClearEnable !== 0,
      // xenia: IsClearingDepth() — independent of the copy source.
      clearingDepth: depthClearEnable !== 0,
    };
  }

  /**
   * Decode RB_COPY_DEST_PITCH: copy_dest_pitch +0:14, copy_dest_height +16:14.
   * A destination height of zero means the copy writes no memory at all
   * (xenia: "copy_dest_extent_length may be zero … clearing may still be
   * done, but copying must be dropped").
   */
  function decodeCopyDestPitch(value) {
    const v = value >>> 0;
    return { value: v, copyDestPitch: v & 0x3fff, copyDestHeight: (v >>> 16) & 0x3fff };
  }

  // --- value conversions (xenia gpu/xenos.cc / gpu/xenos.h) ------------------

  /**
   * xenia's UNorm24To32 — 24-bit unorm to float. Exact: the division is by
   * 2^24 (an exponent shift), not by 0xFFFFFF.
   */
  function unorm24To32(n24) {
    const n = n24 >>> 0;
    return (n + (n >>> 23)) * (1 / 16777216);
  }

  const _f32Scratch = new Float32Array(1);
  const _u32Scratch = new Uint32Array(_f32Scratch.buffer);

  /** Reinterpret a 32-bit pattern as an IEEE-754 float. */
  function floatFromBits(bits) {
    _u32Scratch[0] = bits >>> 0;
    return _f32Scratch[0];
  }

  /**
   * xenia's Float20e4To32 — Xenos 20e4 float depth (20-bit mantissa,
   * 4-bit exponent) to float32. Zero maps to zero; a zero exponent is
   * denormal and is normalized first.
   */
  function float20e4To32(value) {
    let f24 = value & 0xffffff;
    if (!f24) return 0;
    let mantissa = f24 & 0xfffff;
    let exponent = f24 >>> 20;
    if (!exponent) {
      // Normalize: shift the mantissa up until its hidden bit is set.
      const lzcnt = 21 - Math.clz32(mantissa);
      exponent = 1 - lzcnt;
      mantissa = (mantissa << lzcnt) & 0xfffff;
    }
    return floatFromBits(((exponent + 112) << 23) | (mantissa << 3));
  }

  /**
   * xenia's Float7e3To32 — Xenos 7e3 float (7-bit mantissa, 3-bit exponent)
   * to float32.
   */
  function float7e3To32(value) {
    let f10 = value & 0x3ff;
    if (!f10) return 0;
    let mantissa = f10 & 0x7f;
    let exponent = f10 >>> 7;
    if (!exponent) {
      const lzcnt = 8 - Math.clz32(mantissa);
      exponent = 1 - lzcnt;
      mantissa = (mantissa << lzcnt) & 0x7f;
    }
    return floatFromBits(((exponent + 124) << 23) | (mantissa << 3));
  }

  // --- the color clear value ------------------------------------------------

  // The guest color formats (xenia's xenos::ColorRenderTargetFormat, the same
  // nibble RB_COLOR_INFO carries at bits 16-19).
  const COLOR_FORMAT_K_8_8_8_8 = 0;
  const COLOR_FORMAT_K_8_8_8_8_GAMMA = 1;
  const COLOR_FORMAT_K_2_10_10_10 = 2;
  const COLOR_FORMAT_K_2_10_10_10_FLOAT = 3;
  const COLOR_FORMAT_K_16_16 = 4;
  const COLOR_FORMAT_K_16_16_16_16 = 5;
  const COLOR_FORMAT_K_16_16_FLOAT = 6;
  const COLOR_FORMAT_K_16_16_16_16_FLOAT = 7;
  const COLOR_FORMAT_K_2_10_10_10_AS_10_10_10_10 = 10;
  const COLOR_FORMAT_K_2_10_10_10_FLOAT_AS_16_16_16_16 = 12;
  const COLOR_FORMAT_K_32_FLOAT = 14;
  const COLOR_FORMAT_K_32_32_FLOAT = 15;

  /**
   * The guest's 64-bit color clear value, assembled from RB_COLOR_CLEAR (the
   * low dword) and RB_COLOR_CLEAR_LO (the high dword). xenia builds it as
   * `rb_color_clear | (uint64_t(rb_color_clear_lo) << 32)`.
   */
  function colorClearValue64(colorClear, colorClearLo) {
    return (BigInt(colorClearLo >>> 0) << 32n) | BigInt(colorClear >>> 0);
  }

  /**
   * The color clear value for the given guest format, exactly as xenia's
   * D3D12 render-target cache computes it (PerformTransfersAndResolveClears):
   * the 64-bit clear register is unpacked per format into the four host
   * channel values.
   *
   * The returned values are the values *stored in the render target*. For
   * k_8_8_8_8_GAMMA xenia converts gamma → linear first, because its host
   * render target is linear (R16G16B16A16_UNORM) and its pixel path encodes
   * to gamma on write. This port's render target for that format stores the
   * gamma-encoded bytes directly (the translated pixel shader encodes on
   * write), so the gamma value is stored as-is — the guest-visible bytes are
   * the same either way.
   *
   * @param {number} format — the guest color format nibble
   * @param {number} colorClear — RB_COLOR_CLEAR (low dword)
   * @param {number} colorClearLo — RB_COLOR_CLEAR_LO (high dword)
   * @returns {[number, number, number, number]} RGBA
   */
  function colorClearValue(format, colorClear, colorClearLo) {
    const v = colorClearValue64(colorClear, colorClearLo);
    const get = (offset, count) => Number((v >> BigInt(offset)) & ((1n << BigInt(count)) - 1n));
    switch (format) {
      case COLOR_FORMAT_K_8_8_8_8:
      case COLOR_FORMAT_K_8_8_8_8_GAMMA:
        return [get(0, 8) / 255, get(8, 8) / 255, get(16, 8) / 255, get(24, 8) / 255];
      case COLOR_FORMAT_K_2_10_10_10:
      case COLOR_FORMAT_K_2_10_10_10_AS_10_10_10_10:
        return [get(0, 10) / 1023, get(10, 10) / 1023, get(20, 10) / 1023, get(30, 2) / 3];
      case COLOR_FORMAT_K_2_10_10_10_FLOAT:
      case COLOR_FORMAT_K_2_10_10_10_FLOAT_AS_16_16_16_16:
        return [float7e3To32(get(0, 10)), float7e3To32(get(10, 10)), float7e3To32(get(20, 10)), get(30, 2) / 3];
      case COLOR_FORMAT_K_16_16:
      case COLOR_FORMAT_K_16_16_FLOAT:
        // xenia loads the 16-bit fields as plain integers ("using uint for
        // loading both, disregarding the current -32...32 vs. -1...1
        // settings for consistency with color clear via depth aliasing").
        return [get(0, 16), get(16, 16), 0, 0];
      case COLOR_FORMAT_K_16_16_16_16:
      case COLOR_FORMAT_K_16_16_16_16_FLOAT:
        return [get(0, 16), get(16, 16), get(32, 16), get(48, 16)];
      case COLOR_FORMAT_K_32_FLOAT:
        return [get(0, 32), 0, 0, 0];
      case COLOR_FORMAT_K_32_32_FLOAT:
        return [get(0, 32), get(32, 32), 0, 0];
      default:
        throw new XenosClearStateError(
          `color clear: unknown guest color format ${format} — refusing to fabricate a clear value`);
    }
  }

  /**
   * The depth/stencil clear value, as xenia's D3D12 render-target cache
   * computes it: the guest depth value is the 24 bits at +8 of RB_DEPTH_CLEAR
   * and the stencil value is its low byte.
   *
   * @param {number} depthFormat — 0 = kD24S8, 1 = kD24FS8 ("20e4" float)
   * @param {number} depthClear — RB_DEPTH_CLEAR
   * @returns {{depth: number, stencil: number}}
   */
  function depthClearValue(depthFormat, depthClear) {
    const v = depthClear >>> 0;
    const guestDepth = (v >>> 8) & 0xffffff;
    return {
      // kD24S8: 24-bit unorm depth. kD24FS8: 20e4 float depth, remapped from
      // [0, 2) to the host's [0, 1] depth range (xenia multiplies by 0.5).
      depth: depthFormat === 1 ? float20e4To32(guestDepth) * 0.5 : unorm24To32(guestDepth),
      stencil: v & 0xff,
    };
  }

  // --- the clear / copy rectangle -------------------------------------------

  /**
   * xenia's ui::FloatToD3D11Fixed16p8 — a float to a 16.8 fixed-point
   * integer, round to nearest even (the Direct3D 11 functional spec's
   * float → fixed-point conversion).
   */
  function floatToD3D11Fixed16p8(f32) {
    if (!(Math.abs(f32) >= 1 / 512)) return 0;
    if (f32 >= 32768 - 1 / 256) return (1 << 23) - 1;
    if (f32 <= -32768) return -32768 * 256;
    _f32Scratch[0] = f32;
    const bits = _u32Scratch[0];
    let result = (bits & ((1 << 23) - 1)) | (1 << 23);
    if ((bits >>> 31) !== 0) result = -result;
    const exponent = ((bits >>> 23) & 255) - 127;
    const extraBits = 15 - exponent;
    if (extraBits) {
      let u = result >>> 0;
      u = (u + ((1 << (extraBits - 1)) - 1) + ((u >>> extraBits) & 1)) >>> 0;
      result = (u | 0) >> extraBits;
    }
    return result;
  }

  /**
   * The rectangle the guest's copy (and therefore its clear) covers, derived
   * exactly like xenia's GetResolveInfo():
   *   - the six vertex components (three 2-component vertices) the guest
   *     wrote into its vertex fetch 0 buffer, converted to 16.8 fixed point;
   *   - the top-left rasterization rule (x0/y0 round up, x1/y1 round down);
   *   - the window offset, when the guest enabled it;
   *   - the scissor clamp;
   *   - the 8-pixel resolve alignment;
   *   - the surface-pitch clamp.
   *
   * @param {object} opts
   * @param {ArrayLike<number>} opts.vertices — six components (x0,y0,x1,y1,x2,y2),
   *   already endian-swapped by the caller.
   * @param {number} opts.halfPixelOffset — 0.5 when the guest's pixel centre
   *   is kD3DZero (xenia's PA_SU_VTX_CNTL.pix_center), 0 otherwise.
   * @param {number} opts.windowOffsetX
   * @param {number} opts.windowOffsetY
   * @param {boolean} opts.vtxWindowOffsetEnable — PA_SU_SC_MODE_CNTL.vtx_window_offset_enable
   * @param {{x:number, y:number, width:number, height:number}} opts.scissor — the
   *   decoded scissor rectangle (xenia's GetScissor).
   * @param {number} opts.surfacePitch — RB_SURFACE_INFO.surface_pitch.
   * @returns {{x:number, y:number, width:number, height:number}|null} the
   *   rectangle, or null when it is empty (nothing is cleared).
   */
  function deriveCopyRect({ vertices, halfPixelOffset, windowOffsetX, windowOffsetY, vtxWindowOffsetEnable, scissor, surfacePitch }) {
    const fixed = [];
    for (let i = 0; i < 6; i++) fixed.push(floatToD3D11Fixed16p8(vertices[i] + halfPixelOffset));
    let x0 = Math.min(fixed[0], fixed[2], fixed[4]);
    let y0 = Math.min(fixed[1], fixed[3], fixed[5]);
    let x1 = Math.max(fixed[0], fixed[2], fixed[4]);
    let y1 = Math.max(fixed[1], fixed[3], fixed[5]);
    // Top-left rasterization rule.
    x0 = (x0 + 127) >> 8; y0 = (y0 + 127) >> 8;
    x1 = (x1 + 127) >> 8; y1 = (y1 + 127) >> 8;
    if (vtxWindowOffsetEnable) {
      x0 += windowOffsetX; y0 += windowOffsetY;
      x1 += windowOffsetX; y1 += windowOffsetY;
    }
    const scissorRight = scissor.x + scissor.width;
    const scissorBottom = scissor.y + scissor.height;
    x0 = Math.min(Math.max(x0, scissor.x), scissorRight);
    y0 = Math.min(Math.max(y0, scissor.y), scissorBottom);
    x1 = Math.min(Math.max(x1, scissor.x), scissorRight);
    y1 = Math.min(Math.max(y1, scissor.y), scissorBottom);
    // 8-pixel resolve alignment (xenia expands to the right/bottom).
    x0 &= ~(K_RESOLVE_ALIGNMENT_PIXELS - 1);
    y0 &= ~(K_RESOLVE_ALIGNMENT_PIXELS - 1);
    x1 = (x1 + (K_RESOLVE_ALIGNMENT_PIXELS - 1)) & ~(K_RESOLVE_ALIGNMENT_PIXELS - 1);
    y1 = (y1 + (K_RESOLVE_ALIGNMENT_PIXELS - 1)) & ~(K_RESOLVE_ALIGNMENT_PIXELS - 1);
    // Clamp to the surface pitch.
    const pitchAligned = (surfacePitch & ~(K_RESOLVE_ALIGNMENT_PIXELS - 1)) | 0;
    if (x1 > pitchAligned) {
      x0 = Math.min(x0, pitchAligned);
      x1 = Math.min(x1, pitchAligned);
    }
    if (x0 >= x1 || y0 >= y1) return null;
    return { x: x0, y: y0, width: x1 - x0, height: y1 - y0 };
  }

  const api = {
    XenosClearStateError,
    RB_COPY_CONTROL, RB_COPY_DEST_BASE, RB_COPY_DEST_PITCH, RB_COPY_DEST_INFO,
    RB_DEPTH_CLEAR, RB_COLOR_CLEAR, RB_COLOR_CLEAR_LO,
    COPY_COMMAND_RAW, COPY_COMMAND_CONVERT, COPY_COMMAND_CONSTANT_ONE, COPY_COMMAND_NULL,
    K_MAX_COLOR_RENDER_TARGETS, K_RESOLVE_ALIGNMENT_PIXELS,
    decodeCopyControl, decodeCopyDestPitch,
    unorm24To32, float20e4To32, float7e3To32, floatFromBits,
    colorClearValue, colorClearValue64, depthClearValue,
    floatToD3D11Fixed16p8, deriveCopyRect,
  };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  global.XenonGpuClearState = api;
})(typeof self !== 'undefined' ? self : globalThis);
