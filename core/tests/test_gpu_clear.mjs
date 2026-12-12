/**
 * Guest render-target clear tests — public/js/gpu/clear_state.js + the
 * command processor's copy-mode gate + the backend's clear application.
 *
 * The Xenos has no "clear the framebuffer" command: the guest clears a
 * render target through the *copy* path (RB_COPY_CONTROL's clear-enable bits
 * clear the copied region while it resolves eDRAM into guest memory). The
 * decode contracts here come from xenia (BSD-3-Clause):
 *   - gpu/draw_util.h      ResolveInfo::IsClearingColor / IsClearingDepth
 *   - gpu/draw_util.cc     GetResolveInfo (the copy/clear rectangle)
 *   - gpu/d3d12/d3d12_render_target_cache.cc  the clear-value conversions
 *
 * The backend's WebGPU application is asserted against a recording fake device
 * (the same pattern the translated-draw tests use): what is checked is the
 * render-pass descriptor the backend asks WebGPU for, not a rendered pixel.
 */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import '../../public/js/gpu/xenos_registers.js';
import '../../public/js/gpu/register_file.js';
import '../../public/js/gpu/pm4.js';
import '../../public/js/gpu/clear_state.js';
import '../../public/js/gpu/command_processor.js';
import '../../public/js/gpu/vertex_fetch.js';
import '../../public/js/gpu/render_state.js';
import '../../public/js/gpu/webgpu_backend.js';

const CS = globalThis.XenonGpuClearState;
const PM4 = globalThis.XenonPM4;
const { XenosCommandProcessor, XenosGpuError } = globalThis.XenonGpuCommandProcessor;
const { XenosWebGpuBackend, XenosWebGpuError } = globalThis.XenonWebGpuBackend;

// The WebGPU usage flags the backend needs to create its attachments.
globalThis.GPUTextureUsage = { COPY_SRC: 0x01, COPY_DST: 0x02, TEXTURE_BINDING: 0x04, RENDER_ATTACHMENT: 0x10 };

// ---------------------------------------------------------------- RB_COPY_CONTROL
test('RB_COPY_CONTROL decodes the copy source, the sample select and the two clear enables', () => {
  const c = CS.decodeCopyControl(0x00000000 | 0 | (2 << 4) | (1 << 8) | (1 << 9) | (1 << 20));
  assert.equal(c.copySrcSelect, 0);
  assert.equal(c.copySampleSelect, 2);
  assert.equal(c.colorClearEnable, 1);
  assert.equal(c.depthClearEnable, 1);
  assert.equal(c.copyCommand, 1);
  assert.equal(c.copyingDepth, false);
  assert.equal(c.clearingColor, true);
  assert.equal(c.clearingDepth, true);
});

test('a depth copy source (copy_src_select >= 4) suppresses the color clear (xenia IsClearingColor)', () => {
  const c = CS.decodeCopyControl(4 | (1 << 8) | (1 << 9));
  assert.equal(c.copyingDepth, true);
  assert.equal(c.clearingColor, false, 'xenia: IsClearingColor() is !IsCopyingDepth() && color_clear_enable');
  assert.equal(c.clearingDepth, true, 'xenia: the depth clear is independent of the copy source');
});

test('no clear enable means no clear (both clear bits clear)', () => {
  const c = CS.decodeCopyControl(0);
  assert.equal(c.clearingColor, false);
  assert.equal(c.clearingDepth, false);
});

test('RB_COPY_DEST_PITCH decodes the destination height (an empty destination = a clear-only copy)', () => {
  const d = CS.decodeCopyDestPitch((64 << 16) | 128);
  assert.equal(d.copyDestPitch, 128);
  assert.equal(d.copyDestHeight, 64);
  assert.equal(CS.decodeCopyDestPitch(0).copyDestHeight, 0);
});

// ---------------------------------------------------------------- value conversions
test('UNorm24To32 is exact (xenia divides by 2^24, not by 0xFFFFFF)', () => {
  assert.equal(CS.unorm24To32(0), 0);
  assert.equal(CS.unorm24To32(0xffffff), 1);
  assert.equal(CS.unorm24To32(0x800000), (0x800000 + 1) / 16777216);
});

test('Float20e4To32 decodes the Xenos 20e4 float depth (xenia gpu/xenos.cc)', () => {
  assert.equal(CS.float20e4To32(0), 0);
  // exponent 15, mantissa 0 → 1.0
  assert.equal(CS.float20e4To32(0x00f00000), 1);
  // exponent 15, mantissa 0x80000 → 1.5
  assert.equal(CS.float20e4To32(0x00f80000), 1.5);
  // the 20e4 exponent field is 4 bits, so the format covers [0, 2) — the
  // largest value is exponent 15 with the largest mantissa.
  assert.ok(CS.float20e4To32(0x00ffffff) < 2);
  assert.ok(CS.float20e4To32(0x00ffffff) > 1.99);
});

test('Float7e3To32 decodes the Xenos 7e3 float (xenia gpu/xenos.cc)', () => {
  assert.equal(CS.float7e3To32(0), 0);
  assert.equal(CS.float7e3To32(0x180), 1); // exponent 3, mantissa 0
  assert.equal(CS.float7e3To32(0x100), 0.5); // exponent 2
});

// ---------------------------------------------------------------- the color clear value
test('the k_8_8_8_8 color clear unpacks the low dword byte by byte (R in the low byte)', () => {
  const v = CS.colorClearValue(0, 0x80402010, 0);
  assert.deepEqual(v, [0x10 / 255, 0x20 / 255, 0x40 / 255, 0x80 / 255]);
});

test('the k_8_8_8_8_GAMMA color clear keeps the gamma value (this port\'s target stores gamma)', () => {
  const v = CS.colorClearValue(1, 0x80402010, 0);
  assert.deepEqual(v, [0x10 / 255, 0x20 / 255, 0x40 / 255, 0x80 / 255]);
});

test('the k_2_10_10_10 color clear unpacks 10-bit channels and a 2-bit alpha', () => {
  const value = (0x3ff) | (0x155 << 10) | (0x2aa << 20) | (0x2 << 30);
  const v = CS.colorClearValue(2, value >>> 0, 0);
  assert.deepEqual(v, [0x3ff / 1023, 0x155 / 1023, 0x2aa / 1023, 2 / 3]);
});

test('the k_2_10_10_10_FLOAT color clear decodes 7e3 floats per channel', () => {
  const value = (0x180) | (0x100 << 10) | (0x000 << 20) | (0x1 << 30);
  const v = CS.colorClearValue(3, value >>> 0, 0);
  assert.equal(v[0], 1);
  assert.equal(v[1], 0.5);
  assert.equal(v[2], 0);
  assert.equal(v[3], 1 / 3);
});

test('the 64-bit color clear value spans RB_COLOR_CLEAR and RB_COLOR_CLEAR_LO', () => {
  // k_16_16_16_16: four 16-bit channels, R in the low dword.
  const v = CS.colorClearValue(5, 0x00040003, 0x00080007);
  assert.deepEqual(v, [3, 4, 7, 8]);
  assert.equal(CS.colorClearValue64(0x00040003, 0x00080007), (0x00080007n << 32n) | 0x00040003n);
});

test('an unknown color format refuses to fabricate a clear value', () => {
  assert.throws(() => CS.colorClearValue(9, 0, 0), (e) => e instanceof CS.XenosClearStateError && /unknown guest color format/.test(e.message));
});

// ---------------------------------------------------------------- the depth clear value
test('the depth clear value is the 24 bits at +8 of RB_DEPTH_CLEAR, the stencil its low byte', () => {
  const v = CS.depthClearValue(0 /* kD24S8 */, (0x00ff80 << 8) | 0x40);
  assert.equal(v.stencil, 0x40);
  assert.equal(v.depth, CS.unorm24To32(0x00ff80));
});

test('the kD24FS8 depth clear remaps the 20e4 value from [0,2) to [0,1]', () => {
  const v = CS.depthClearValue(1 /* kD24FS8 */, (0x00f00000 << 8) | 0x00);
  assert.equal(v.depth, 0.5); // 1.0 in 20e4, halved
});

// ---------------------------------------------------------------- the fixed-point conversion
test('FloatToD3D11Fixed16p8 matches the Direct3D 11 float → fixed-point conversion', () => {
  assert.equal(CS.floatToD3D11Fixed16p8(0), 0);
  assert.equal(CS.floatToD3D11Fixed16p8(0.5), 128);
  assert.equal(CS.floatToD3D11Fixed16p8(1), 256);
  assert.equal(CS.floatToD3D11Fixed16p8(-1), -256);
  assert.equal(CS.floatToD3D11Fixed16p8(64.5), 16512);
  assert.equal(CS.floatToD3D11Fixed16p8(1 / 1024), 0, 'below the smallest representable step');
});

// ---------------------------------------------------------------- the copy/clear rectangle
const RECT_OPTS = {
  halfPixelOffset: 0.5,
  windowOffsetX: 0,
  windowOffsetY: 0,
  vtxWindowOffsetEnable: false,
  scissor: { x: 0, y: 0, width: 64, height: 64 },
  surfacePitch: 64,
};

test('the copy/clear rectangle is the bounding box of the three guest vertices', () => {
  const r = CS.deriveCopyRect({ ...RECT_OPTS, vertices: [0, 0, 64, 0, 0, 64] });
  assert.deepEqual(r, { x: 0, y: 0, width: 64, height: 64 });
});

test('the copy/clear rectangle uses the top-left rasterization rule and the half-pixel offset', () => {
  // With the kD3DZero pixel centre the vertices carry a -0.5 offset, which
  // xenia reverses: 0.0 → 0.5 → the pixel at 0 is covered.
  const r = CS.deriveCopyRect({ ...RECT_OPTS, vertices: [-0.5, -0.5, 63.5, -0.5, -0.5, 63.5] });
  assert.deepEqual(r, { x: 0, y: 0, width: 64, height: 64 });
});

test('the copy/clear rectangle is aligned to 8 pixels (the resolve alignment)', () => {
  const r = CS.deriveCopyRect({ ...RECT_OPTS, vertices: [0, 0, 61, 0, 0, 61] });
  assert.deepEqual(r, { x: 0, y: 0, width: 64, height: 64 });
});

test('the copy/clear rectangle is clamped by the scissor', () => {
  const r = CS.deriveCopyRect({ ...RECT_OPTS, vertices: [0, 0, 64, 0, 0, 64], scissor: { x: 8, y: 8, width: 16, height: 16 } });
  assert.deepEqual(r, { x: 8, y: 8, width: 16, height: 16 });
});

test('the copy/clear rectangle is clamped by the surface pitch', () => {
  const r = CS.deriveCopyRect({ ...RECT_OPTS, vertices: [0, 0, 128, 0, 0, 128], surfacePitch: 64 });
  assert.deepEqual(r, { x: 0, y: 0, width: 64, height: 64 });
});

test('the copy/clear rectangle applies the window offset when the guest enabled it', () => {
  const r = CS.deriveCopyRect({ ...RECT_OPTS, vertices: [0, 0, 32, 0, 0, 32], windowOffsetX: 8, windowOffsetY: 8, vtxWindowOffsetEnable: true });
  assert.deepEqual(r, { x: 8, y: 8, width: 32, height: 32 });
});

test('an empty copy/clear rectangle reports null (nothing is cleared)', () => {
  const r = CS.deriveCopyRect({ ...RECT_OPTS, vertices: [0, 0, 0, 0, 0, 0] });
  assert.equal(r, null);
});

// ---------------------------------------------------------------- the command processor's copy gate
const GUEST_ADDR = 0x00100000;

function makeGuest(size = 0x02000000) {
  const arena = new Uint8Array(size);
  const view = new DataView(arena.buffer);
  return {
    arena,
    view,
    readGuestMemory(addr) { const a = addr >>> 0; return new DataView(arena.buffer, a, arena.length - a); },
    writeGuestMemory(addr, arr) { arena.set(arr, addr); },
    writeU32BE(addr, v) { view.setUint32(addr, v >>> 0, false); },
    writeFloatBE(addr, v) { view.setFloat32(addr, v, false); },
  };
}

function beWords(words) {
  const buf = new Uint8Array(words.length * 4);
  const view = new DataView(buf.buffer);
  words.forEach((w, i) => view.setUint32(i * 4, w >>> 0, false));
  return buf;
}

/** A backend double that records the clear the command processor asks for. */
function makeRecordingBackend() {
  const calls = [];
  return {
    calls,
    clearRenderTargets(params) { calls.push(params); },
    draw(params) { calls.push({ kind: 'draw', params }); },
  };
}

/**
 * Program the registers a guest clear needs: the copy control, an empty copy
 * destination, the scissor, the surface pitch and the vf0 vertex buffer the
 * copy/clear rectangle comes from.
 */
function programClear(guest, { copyControl = 0x100, colorClear = 0x80402010, colorClearLo = 0, depthClear = 0, width = 64, height = 64 } = {}) {
  const cp = new XenosCommandProcessor({ backend: makeRecordingBackend(), readGuestMemory: guest.readGuestMemory });
  // The three vertices of the copy rectangle (xenia reads them from vf0).
  guest.writeFloatBE(GUEST_ADDR + 0, 0);
  guest.writeFloatBE(GUEST_ADDR + 4, 0);
  guest.writeFloatBE(GUEST_ADDR + 8, width);
  guest.writeFloatBE(GUEST_ADDR + 12, 0);
  guest.writeFloatBE(GUEST_ADDR + 16, 0);
  guest.writeFloatBE(GUEST_ADDR + 20, height);
  // The fetch constant carries the byte address in bits 2+ (the same encoding
  // the vertex-fetch tests use) and the fetch type in bits 0-1.
  const fetch0 = (GUEST_ADDR & 0x1ffffffc) | 3; // type = kVertex
  const fetch1 = (6 << 2) | 0;                          // size = 6 words, endian = none
  cp.executeCommandBuffer(beWords([
    PM4.makePacketType0(0x2208 /* RB_MODECONTROL */, 1), 0x00000006,           // kCopy
    PM4.makePacketType0(0x2000 /* RB_SURFACE_INFO */, 1), width & 0x3fff,      // surface pitch
    PM4.makePacketType0(0x2318 /* RB_COPY_CONTROL */, 1), copyControl >>> 0,
    PM4.makePacketType0(0x231a /* RB_COPY_DEST_PITCH */, 1), 0x00000000,        // empty destination
    PM4.makePacketType0(0x231d /* RB_DEPTH_CLEAR */, 1), depthClear >>> 0,
    PM4.makePacketType0(0x231e /* RB_COLOR_CLEAR */, 1), colorClear >>> 0,
    PM4.makePacketType0(0x231f /* RB_COLOR_CLEAR_LO */, 1), colorClearLo >>> 0,
    PM4.makePacketType0(0x2081 /* PA_SC_WINDOW_SCISSOR_TL */, 1), 0x80000000,
    PM4.makePacketType0(0x2082 /* PA_SC_WINDOW_SCISSOR_BR */, 1), (height << 16) | width,
    PM4.makePacketType0(0x200e /* PA_SC_SCREEN_SCISSOR_TL */, 1), 0x00000000,
    PM4.makePacketType0(0x200f /* PA_SC_SCREEN_SCISSOR_BR */, 1), (height << 16) | width,
    PM4.makePacketType0(0x4800 /* SHADER_CONSTANT_FETCH_00 */, 2), fetch0 >>> 0, fetch1 >>> 0,
  ]));
  return cp;
}

const INITIATOR = ((3 & 0xffff) << 16) | (PM4.SOURCE_SELECT.kAutoIndex << 6) | PM4.PRIMITIVE_TYPE.kTriangleList;

test('a copy-mode draw without a clear enable is still refused as a render-target copy', () => {
  const guest = makeGuest();
  const cp = programClear(guest, { copyControl: 0x000 });
  assert.throws(
    () => cp.executeCommandBuffer(beWords([PM4.makePacketType3(PM4.PM4_OPCODE.PM4_DRAW_INDX_2, 1), INITIATOR])),
    (e) => e instanceof XenosGpuError && /render-target copy/.test(e.message));
});

test('a copy-mode draw with a color clear reaches the backend as a clear (not a draw)', () => {
  const guest = makeGuest();
  const cp = programClear(guest);
  cp.executeCommandBuffer(beWords([PM4.makePacketType3(PM4.PM4_OPCODE.PM4_DRAW_INDX_2, 1), INITIATOR]));
  const clears = cp.backend.calls.filter((c) => c.clear);
  assert.equal(clears.length, 1, 'the clear reaches the backend exactly once');
  assert.equal(cp.backend.calls.filter((c) => c.kind === 'draw').length, 0, 'a copy-mode draw never rasterizes');
  const clear = clears[0].clear;
  assert.equal(clear.clearingColor, true);
  assert.equal(clear.clearingDepth, false);
  assert.deepEqual(clear.rect, { x: 0, y: 0, width: 64, height: 64 });
  assert.equal(clear.colorClear, 0x80402010);
  assert.equal(cp.stats.clears, 1);
});

test('a depth clear is independent of the copy source (xenia IsClearingDepth)', () => {
  const guest = makeGuest();
  // copy_src_select = 4 (depth) with the depth clear enable set.
  const cp = programClear(guest, { copyControl: 4 | (1 << 9) });
  cp.executeCommandBuffer(beWords([PM4.makePacketType3(PM4.PM4_OPCODE.PM4_DRAW_INDX_2, 1), INITIATOR]));
  const clear = cp.backend.calls[0].clear;
  assert.equal(clear.clearingDepth, true);
  assert.equal(clear.clearingColor, false, 'a depth copy source suppresses the color clear');
});

test('a copy with a non-empty destination is refused (the copy itself is not implemented)', () => {
  const guest = makeGuest();
  const cp = programClear(guest);
  cp.executeCommandBuffer(beWords([PM4.makePacketType0(0x231a /* RB_COPY_DEST_PITCH */, 1), (64 << 16)]));
  assert.throws(
    () => cp.executeCommandBuffer(beWords([PM4.makePacketType3(PM4.PM4_OPCODE.PM4_DRAW_INDX_2, 1), INITIATOR])),
    (e) => e instanceof XenosGpuError && /render-target copy into guest memory/.test(e.message));
});

test('an unsupported copy command is refused (xenia only supports kRaw/kConvert)', () => {
  const guest = makeGuest();
  const cp = programClear(guest, { copyControl: 0x100 | (3 << 20) });
  assert.throws(
    () => cp.executeCommandBuffer(beWords([PM4.makePacketType3(PM4.PM4_OPCODE.PM4_DRAW_INDX_2, 1), INITIATOR])),
    (e) => e instanceof XenosGpuError && /copy_command/.test(e.message));
});

test('clearing a render target other than 0 is refused (this port has one render target)', () => {
  const guest = makeGuest();
  const cp = programClear(guest, { copyControl: 0x100 | 1 });
  assert.throws(
    () => cp.executeCommandBuffer(beWords([PM4.makePacketType3(PM4.PM4_OPCODE.PM4_DRAW_INDX_2, 1), INITIATOR])),
    (e) => e instanceof XenosGpuError && /color render target 1/.test(e.message));
});

test('an occlusion-hint draw is skipped before the copy (xenia checks the viz query before IssueDraw)', () => {
  const guest = makeGuest();
  const cp = programClear(guest);
  // PA_SC_VIZ_QUERY: viz_query_ena (bit 0) + kill_pix_post_hi_z (bit 7).
  cp.executeCommandBuffer(beWords([PM4.makePacketType0(0x2293 /* PA_SC_VIZ_QUERY */, 1), 0x00000081]));
  cp.executeCommandBuffer(beWords([PM4.makePacketType3(PM4.PM4_OPCODE.PM4_DRAW_INDX_2, 1), INITIATOR]));
  assert.equal(cp.backend.calls.length, 0, 'the copy (and its clear) never happens for an occlusion hint');
});

test('a copy/clear rectangle that is not a vertex fetch is refused', () => {
  const guest = makeGuest();
  const cp = programClear(guest);
  // fetch constant 0 → type texture (2) instead of vertex (3)
  cp.executeCommandBuffer(beWords([PM4.makePacketType0(0x4800, 2), (GUEST_ADDR & 0x1ffffffc) | 2, 6 << 2]));
  assert.throws(
    () => cp.executeCommandBuffer(beWords([PM4.makePacketType3(PM4.PM4_OPCODE.PM4_DRAW_INDX_2, 1), INITIATOR])),
    (e) => e instanceof XenosGpuError && /vertex fetch 0 buffer/.test(e.message));
});

// ---------------------------------------------------------------- the backend's clear
function makeFakeDevice() {
  const log = { passes: [], submits: 0 };
  const device = {
    queue: { writeBuffer() {}, submit() { log.submits++; } },
    createBuffer(desc) { return { desc }; },
    createTexture(desc) {
      const tex = { desc, destroy() { tex.destroyed = true; }, createView() { return { kind: 'texture-view' }; } };
      return tex;
    },
    createShaderModule(desc) { return { desc }; },
    createRenderPipeline(desc) { return { desc, getBindGroupLayout() { return { kind: 'fake-bgl' }; } }; },
    createBindGroup(desc) { return { desc }; },
    createCommandEncoder() {
      const pass = {
        setPipeline() {}, setVertexBuffer() {}, setBindGroup() {}, setIndexBuffer() {},
        setBlendConstant() {}, setScissorRect() {}, setStencilReference() {},
        draw() {}, drawIndexed() {}, end() { log.passEnded = (log.passEnded ?? 0) + 1; },
      };
      return {
        beginRenderPass(desc) { log.passes.push(desc); return pass; },
        finish() { return { fake: true }; },
      };
    },
    destroy() {},
  };
  return { device, log };
}

function makeBackend(guest, { width = 64, height = 64 } = {}) {
  const { device, log } = makeFakeDevice();
  const backend = new XenosWebGpuBackend({ readGuestMemory: guest.readGuestMemory, writeGuestMemory: guest.writeGuestMemory });
  backend.device = device;
  backend.format = 'bgra8unorm';
  const canvas = { width, height, getContext: () => ({ getCurrentTexture: () => ({ createView: () => ({}) }) }) };
  backend.canvas = canvas;
  backend.context = canvas.getContext('webgpu');
  backend._recreateDepth();
  return { backend, log };
}

const RT_SNAPSHOT = {
  surfaceInfo: 64,
  colorInfo0: 0, colorInfo1: 0, colorInfo2: 0, colorInfo3: 0,
  depthInfo: 0,
  colorMask: 0x0000ffff,
  blendRed: 0, blendGreen: 0, blendBlue: 0, blendAlpha: 0,
  stencilRefMask: 0, stencilRefMaskBf: 0,
  depthControl: 0,
  blendControl0: 0x00010001, blendControl1: 0x00010001, blendControl2: 0x00010001, blendControl3: 0x00010001,
  colorControl: 0,
  alphaRef: 0,
};

test('the backend applies a guest color clear by restarting the pass with the guest\'s clear value', () => {
  const guest = makeGuest();
  const { backend, log } = makeBackend(guest);
  const clear = {
    clearingColor: true, clearingDepth: false,
    rect: { x: 0, y: 0, width: 64, height: 64 },
    depthClear: 0, colorClear: 0x80402010, colorClearLo: 0,
  };
  // The first clear opens the frame (its first pass carries the clear).
  backend.clearRenderTargets({ renderTargets: RT_SNAPSHOT, clear });
  assert.equal(log.passes.length, 1);
  // The second clear is mid-frame: the pass is restarted so the clear can
  // happen at the start of the new pass.
  backend.clearRenderTargets({ renderTargets: RT_SNAPSHOT, clear });
  assert.equal(log.passes.length, 2, 'the pass is restarted so the clear can happen at its start');
  const last = log.passes[log.passes.length - 1];
  assert.equal(last.colorAttachments[0].loadOp, 'clear');
  assert.deepEqual(last.colorAttachments[0].clearValue, {
    r: 0x10 / 255, g: 0x20 / 255, b: 0x40 / 255, a: 0x80 / 255,
  });
  // The depth is untouched: it loads its previous contents.
  assert.equal(last.depthStencilAttachment.depthLoadOp, 'load');
  assert.equal(backend.uploads.clears, 2);
});

test('the backend applies a guest depth clear without touching the color attachment', () => {
  const guest = makeGuest();
  const { backend, log } = makeBackend(guest);
  backend.clearRenderTargets({
    renderTargets: RT_SNAPSHOT,
    clear: {
      clearingColor: false, clearingDepth: true,
      rect: { x: 0, y: 0, width: 64, height: 64 },
      depthClear: (0x00ff80 << 8) | 0x40, colorClear: 0, colorClearLo: 0,
    },
  });
  const last = log.passes[log.passes.length - 1];
  assert.equal(last.colorAttachments[0].loadOp, 'load', 'the color keeps its contents');
  assert.equal(last.depthStencilAttachment.depthLoadOp, 'clear');
  assert.equal(last.depthStencilAttachment.depthClearValue, CS.unorm24To32(0x00ff80));
  assert.equal(last.depthStencilAttachment.stencilClearValue, 0x40);
});

test('a partial guest clear is refused (WebGPU cannot clear a sub-rectangle)', () => {
  const guest = makeGuest();
  const { backend } = makeBackend(guest);
  assert.throws(
    () => backend.clearRenderTargets({
      renderTargets: RT_SNAPSHOT,
      clear: {
        clearingColor: true, clearingDepth: false,
        rect: { x: 0, y: 0, width: 32, height: 64 },
        depthClear: 0, colorClear: 0, colorClearLo: 0,
      },
    }),
    (e) => e instanceof XenosWebGpuError && /partial guest clear|clears the/.test(e.message));
});

test('the backend refuses a clear before attach()', () => {
  const guest = makeGuest();
  const backend = new XenosWebGpuBackend({ readGuestMemory: guest.readGuestMemory, writeGuestMemory: guest.writeGuestMemory });
  assert.throws(
    () => backend.clearRenderTargets({
      renderTargets: RT_SNAPSHOT,
      clear: { clearingColor: true, clearingDepth: false, rect: { x: 0, y: 0, width: 64, height: 64 }, depthClear: 0, colorClear: 0, colorClearLo: 0 },
    }),
    (e) => e instanceof XenosWebGpuError && /before attach\(\)/.test(e.message));
});
