/**
 * recompiler.js — PPC64 (Xbox 360) → WebAssembly static recompiler.
 *
 * Reads a guest image (flat bytes + base VMA + entry VMA), discovers
 * fragments by following control flow, lifts each to a wasm function, and
 * links them with shared mutable global state (mirrors the C lifter in
 * tools/xenorecomp). Branches:
 *
 *   b/bl   → block within the fragment (jump) or a wasm call to the
 *            fragment containing the target (every direct-branch target is
 *            forced to be a fragment start, so calls are always direct)
 *   bc*    → in-fragment block selection via local $blk + br_table
 *   blr    → wasm `return` (guest LR semantics fall out of direct calls)
 *   bctr   → if a jump table was detected statically for this address, a
 *            compare chain on CTR calling the case fragments (labels are
 *            seeded as fragments); otherwise the imported host icall
 *            (runtime resolution; loud if unresolved)
 *
 * MMIO console window [0x00F00000, 0x00F01000) and the exit door at
 * 0x00F00FFC are routed to host imports (xenorecomp.mmio_store / mmio_load),
 * identical in behavior to the guest's architectural semantics.
 * A second window, the GPU register aperture [0x00F02000, 0x00F03000), routes
 * guest loads/stores to the GPU host (xenorecomp.gpu_mmio_store / gpu_mmio_load):
 * byte offset = register × 4 from the window base. CP_RB_WPTR (register 0x01C5)
 * is the doorbell. The flat 64 MiB arena cannot hold the real GPU BAR
 * (0x7FC8_xxxx), so the aperture is the same homebrew convention the console
 * MMIO uses; a retail guest's BAR accesses need remapping onto it (HLE).
 */
import { decodeInstruction } from './ppc_decode.js';
import { WasmBuilder, Ops, sleb, uleb } from './wasm_emitter.js';
import { loadXex2, XexLoadError } from './xex_loader.js';
import { detectSwitchTables } from './switch_tables.js';
import { detectSaveRestoreStubs, emitVmxStubOps } from './save_restore.js';
import './hle.js'; // UMD side effect: sets globalThis.XenonHLE (the HLE host)
import './hle_tables.js'; // UMD side effect: sets globalThis.XenonHLETables (ordinal → name)

export const GUEST_MEM_MASK = 0x03ffffff; // 64 MiB flat arena
export const GUEST_MEM_SIZE = 64 * 1024 * 1024;

/**
 * The cache block size that dcbz zeroes.
 *
 * dcbz has no rT field; it zeroes the cache block that holds the
 * effective address (QEMU's dcbz_common aligns the address down to the
 * data cache line and zeroes dcbz_size bytes). The recompiler has no
 * cache — its memory is coherent — so the only visible effect left is
 * the zeroing, and this is the size of the region that gets zeroed.
 * 64 bytes is the data cache line of the 64-bit PowerPC cores.
 */
const DCBZ_LINE = 64;
export const MMIO_BASE = 0x00f00000;
export const MMIO_END = 0x00f01000;
export const GPU_MMIO_BASE = 0x00f02000;
export const GPU_MMIO_END = 0x00f03000;

const HLE_CTX_ADDR = 0x00F11000; // scratch area: r0..r31 as 32 × u64 BE (read by the HLE host)

const G = {
  R0: 0,           // r0..r31 → globals 0..31
  R3: 3,           // r3 — holds HLE/indirect-call return values
  F0: 32,          // f0..f31 → globals 32..63
  CR: 64,          // i32
  XER: 65,         // i32
  LR: 66,          // i64
  CTR: 67,         // i64
  RESERV: 68,      // i32 — address reserved by lwarx (0xffffffff = none)
};
const L_BLK = 0, L_T64 = 1, L_T64B = 2, L_T32 = 3, L_T32B = 4;

/**
 * The load/store forms that write the effective address back into their
 * base register.
 *
 * There are two families and they are told apart by their spelling rather
 * than by a suffix test: the D-form variants end in "u" (lbzu, lwzu, ldu,
 * stbu, ... plus the floating-point lfsu/lfdu/stfsu/stfdu) and the indexed
 * variants end in "ux" (lbzux, lhzux, lhaux, lwzux, lwaux, ldux and their
 * store counterparts, plus lfsux/ldfdux/stfsux/stfdux). A suffix test for
 * "u" alone silently drops the write-back of every indexed update form.
 */
const UPDATE_FORMS = new Set([
  // D-form (and DS-form) update variants.
  'lbzu', 'lhzu', 'lhau', 'lwzu', 'ldu',
  'stbu', 'sthu', 'stwu', 'stdu',
  'lfsu', 'lfdu', 'stfsu', 'stfdu',
  // Indexed (X-form) update variants.
  'lbzux', 'lhzux', 'lhaux', 'lwzux', 'lwaux', 'ldux',
  'stbux', 'sthux', 'stwux', 'stdux',
  'lfsux', 'lfdux', 'stfsux', 'stfdux',
]);

const IMAGE_BASE_DEFAULT = 0x10000;

export class RecompError extends Error {}

/** Load/segment helpers ------------------------------------------------ */

/** Build the flat guest arena image from parsed file info. */
export function buildImage(kind, parsed, bytes, opts = {}) {
  const arena = new Uint8Array(GUEST_MEM_SIZE);
  let entry = 0;
  let base = IMAGE_BASE_DEFAULT;
  const segments = [];
  let hleCalls; // Map<addr, {addr, type, ordinal, moduleId, moduleName, name}> — XEX2 imports only
  let functionStarts = []; // seed function starts (XEX2 .pdata — XenonRecomp-style discovery); empty for bin/elf
  let peSections = null;   // XEX2 PE section table (null when unparseable or not XEX2)
  let peError = null;      // XEX2 PE parse breadcrumb, if any
  let switchTables = new Map(); // masked bctr addr → switch table descriptor (XEX2 code sections)
  let vmxStubs = new Map();   // masked VMX save/restore entry addr → synthesized-stub descriptor
  if (kind === 'bin') {
    const n = Math.min(bytes.length, GUEST_MEM_SIZE);
    arena.set(bytes.subarray(0, n), IMAGE_BASE_DEFAULT);
    segments.push({ addr: IMAGE_BASE_DEFAULT, data: bytes.subarray(0, n).slice() });
    entry = IMAGE_BASE_DEFAULT;
  } else if (kind === 'elf') {
    for (const ph of parsed.programHeaders) {
      if (ph.type !== 1) continue; // PT_LOAD
      const off = Number(ph.offset), vaddr = Number(ph.vaddr) & GUEST_MEM_MASK;
      const filesz = Number(ph.filesz), memsz = Number(ph.memsz);
      const n = Math.min(filesz, Math.max(0, GUEST_MEM_SIZE - vaddr));
      arena.set(bytes.subarray(off, off + n), vaddr);
      if (memsz > filesz) arena.fill(0, vaddr + n, Math.min(vaddr + memsz, GUEST_MEM_SIZE));
      segments.push({ addr: vaddr, data: bytes.subarray(off, off + n).slice() });
    }
    entry = Number(parsed.entry) & GUEST_MEM_MASK;
    base = entry;
  } else if (kind === 'xex2') {
    // XEX2: retail images are decrypted with the public retail XEX2 key
    // (the same constant xenia ships) — no console, no NAND, no CPU key.
    // Devkit images fall back automatically (xenia's own fallback). BASIC
    // decompression is supported; LZX/delta fail loudly. See docs/HLE.md.
    let loaded;
    try {
      loaded = loadXex2(bytes, opts);
    } catch (e) {
      if (e instanceof XexLoadError) throw new RecompError(e.message);
      throw e;
    }
    const loadBase = loaded.base & GUEST_MEM_MASK;
    if (loaded.image.length > GUEST_MEM_SIZE - loadBase) {
      throw new RecompError('XEX2 image is larger than the 64 MiB guest arena');
    }
    arena.set(loaded.image, loadBase);
    segments.push({ addr: loadBase, data: loaded.image.slice() });
    entry = loaded.entry & GUEST_MEM_MASK;
    base = entry;
    hleCalls = new Map(loaded.imports.filter((i) => i.type === 1).map((i) => [i.addr, i]));
    peSections = loaded.peSections ?? null;
    peError = loaded.peError ?? null;
    // Seeds: masked guest addresses, HLE import thunks excluded (those resolve
    // to host calls, never to recompiled code). discoverFragments re-filters.
    functionStarts = (loaded.pdataFunctions ?? [])
      .map((f) => f.addr & GUEST_MEM_MASK)
      .filter((a) => !hleCalls.has(a));
    // Jump-table detection over the code sections (XenonRecomp-style). The
    // table labels are intra-function destinations no direct branch reaches;
    // they are seeded as fragments too so the emitted compare chain can call
    // them. Any table that fails validation is dropped — its `bctr` keeps the
    // runtime `icall` behavior (loud on unknown targets).
    if (peSections) {
      const ranges = peSections
        .filter((s) => s.isCode)
        .map((s) => {
          const start = (loadBase + (s.virtualAddress & GUEST_MEM_MASK)) & GUEST_MEM_MASK;
          const size = (s.virtualSize || s.sizeOfRawData) >>> 0;
          return [start, Math.min(start + size, GUEST_MEM_SIZE)];
        });
      if (ranges.length) {
        const detected = detectSwitchTables(arena, { ranges, mask: GUEST_MEM_MASK });
        switchTables = detected.tables;
        const labels = new Set(functionStarts);
        for (const table of switchTables.values()) {
          for (const label of table.labels) {
            if (!hleCalls.has(label)) labels.add(label & GUEST_MEM_MASK);
          }
        }
        functionStarts = [...labels].sort((a, b) => a - b);
        // Save/restore stub detection (XenonRecomp-style): FPR/GPR entries are
        // liftable — seed them. VMX entries are seeded too but synthesized
        // (zero-filled save slots / no-op restore) since there is no VMX model.
        const saved = detectSaveRestoreStubs(arena, { ranges, mask: GUEST_MEM_MASK });
        vmxStubs = saved.vmxStubs;
        if (saved.seedAddresses.length) {
          for (const a of saved.seedAddresses) {
            if (!hleCalls.has(a)) labels.add(a);
          }
          functionStarts = [...labels].sort((a, b) => a - b);
        }
      }
    }
  } else {
    throw new RecompError('unsupported image kind: ' + kind);
  }
  return { arena, entry, base, segments, hleCalls, functionStarts, peSections, peError, switchTables, vmxStubs };
}

/** Discovery -------------------------------------------------------------- */

function readWordBE(arena, addr) {
  const a = addr & GUEST_MEM_MASK;
  return ((arena[a] << 24) | (arena[a + 1] << 16) | (arena[a + 2] << 8) | arena[a + 3]) >>> 0;
}

function isBranchTargetCandidate(insn) {
  return insn.isBranch && insn.branchTarget != null;
}

/**
 * Does control continue at addr+4? (b is a hard stop; bl/bc* fall through.)
 *
 * The register-indirect branches (blr/bclr/blrl/bctr/bctrl) are only
 * unconditional when their BO field forces both the CR and the CTR
 * conditions to true (BO[4]=1 means "the CR is not tested", BO[2]=1 means
 * "the CTR is neither decremented nor tested"). A conditional bclr/bctr
 * therefore continues at addr+4 when its condition is false.
 */
function branchFallsThrough(insn) {
  const n = insn.name;
  if (n === 'b') return !!insn.LK; // a linked branch returns to addr+4
  if (n === 'bl' || n === 'bctrl') return true;
  if (n === 'bctr' || n === 'blr' || n === 'bclr' || n === 'blrl') {
    return branchMayNotBeTaken(insn);
  }
  return insn.isBranch; // conditional bc*
}

/**
 * Can a register-indirect branch fail to be taken? BO[4]=1 forces the CR
 * condition to true and BO[2]=1 disables the CTR test, so BO=20 (the
 * encoding of blr/bctr) always branches; every other BO may fall through.
 */
function branchMayNotBeTaken(insn) {
  const bo = insn.BO ?? 20;
  return !((bo & 0x10) && (bo & 0x04));
}

/**
 * Discovery, phase A: collect entry + known function starts + every
 * direct-branch target as a fragment entry. `seedStarts` carries function
 * starts discovered outside the control flow — for XEX2 images these come
 * from the PE `.pdata` (IMAGE_CE_RUNTIME_FUNCTION), like XenonRecomp's
 * primary discovery seed. Phase B (finalizeFragments) cuts fragments at the
 * next known start, so every direct branch becomes a wasm call or block jump
 * with no exponential re-scanning.
 */
export function discoverFragments(arena, entry, hleCalls, seedStarts, vmxStubs) {
  const starts = new Set([entry]);
  if (Array.isArray(seedStarts)) {
    for (const s of seedStarts) {
      const a = (Number(s) >>> 0) & GUEST_MEM_MASK;
      if (a + 4 <= GUEST_MEM_SIZE && !(hleCalls && hleCalls.has(a))) starts.add(a);
    }
  }
  const queue = [...starts];
  const inImage = (a) => a >= 0 && a + 4 <= GUEST_MEM_SIZE;
  while (queue.length) {
    const f = queue.pop();
    let addr = f, steps = 0;
    while (steps++ < (1 << 16)) {
      if (!inImage(addr)) break;
      const word = readWordBE(arena, addr);
      if (word === 0) break;
      const insn = decodeInstruction(word, addr);
      if (insn.branchTarget != null) {
        const t = insn.branchTarget & GUEST_MEM_MASK;
        if (inImage(t) && !(hleCalls && hleCalls.has(t)) && !starts.has(t)) {
          starts.add(t);
          queue.push(t);
        }
      }
      if (insn.isBranch || insn.ends) {
        if (branchFallsThrough(insn)) {
          const f = addr + 4;
          if (inImage(f) && !(hleCalls && hleCalls.has(f)) && !starts.has(f)) {
            starts.add(f);
            queue.push(f);
          }
        }
        break;
      }
      addr += 4;
    }
  }
  return finalizeFragments(arena, entry, starts, vmxStubs);
}

function finalizeFragments(arena, entry, startsSet, vmxStubs) {
  const starts = [...startsSet].sort((a, b) => a - b);
  const startSet = new Set(starts);
  const fragments = new Map();
  for (const start of starts) {
    const insns = [];
    let addr = start, steps = 0;
    let cutTo = null;
    // Synthesized VMX stub: no guest bytes are decoded; the body is emitted
    // from the descriptor (see emitVmxStubOps).
    const vmxStub = vmxStubs ? vmxStubs.get(start) : null;
    if (vmxStub) { fragments.set(start, { start, insns: [], cutTo: null, vmxStub }); continue; }
    while (steps++ < (1 << 16)) {
      if (addr + 4 > GUEST_MEM_SIZE) break;
      if (addr !== start && startSet.has(addr)) { cutTo = addr; break; } // cut: falls into another fragment
      const word = readWordBE(arena, addr);
      if (word === 0 && addr > start) break; // zero padding — trap (data/padding)
      const insn = decodeInstruction(word, addr);
      insns.push(insn);
      if (insn.isBranch || insn.ends) {
        const f = addr + 4;
        if (startSet.has(f)) cutTo = f; // fallthrough lands in another fragment
        break;
      }
      addr += 4;
    }
    fragments.set(start, { start, insns, cutTo });
  }
  return fragments;
}

// ---------- WASM emission -------------------------------------------------

const O = Ops;
const B = (fn) => Array.from({ length: fn }, (_, i) => i);

/**
 * Rotate-and-mask field masks (rlwinm / rlwimi / rlwnm and the 64-bit
 * rld* family).
 *
 * MB and ME are IBM bit numbers, where bit 0 is the *most significant* bit
 * of the register: the mask has 1s from MB through ME and wraps around when
 * MB > ME (IBM AIX Assembler Language Reference, rlwinm: "If the MB value
 * is greater than the ME value + 1, then all of the mask bits between and
 * including the ME value + 1 and the MB value - 1 are set to zeros. All
 * other bits are set to ones").
 *
 * The mask is returned as a plain 32/64-bit value with the conventional
 * (least-significant-bit-first) bit numbering.
 */
function ones(n, width) {
  if (n >= width) return width === 32 ? 0xffffffff : 0xffffffffffffffffn;
  return width === 32 ? ((1 << n) - 1) >>> 0 : ((1n << BigInt(n)) - 1n);
}
function maskField(mb, me, width) {
  if (me < 0 || mb < 0) return width === 32 ? 0 : 0n;
  if (BigInt(mb) <= BigInt(me)) {
    // 1s in IBM bits mb..me -> conventional bits (width-1-me)..(width-1-mb)
    return width === 32
      ? ((ones(me - mb + 1, 32) << (width - 1 - me)) >>> 0)
      : (((ones(me - mb + 1, 64) << BigInt(width - 1 - me)) & 0xffffffffffffffffn));
  }
  // Wrapped: 1s in IBM bits mb..width-1 and 0..me.
  const low = ones(width - mb, width);            // conventional bits 0..width-1-mb
  const high = width === 32                        // conventional bits width-1-me..width-1
    ? ((ones(me + 1, 32) << (width - 1 - me)) >>> 0)
    : ((ones(me + 1, 64) << BigInt(width - 1 - me)) & 0xffffffffffffffffn);
  return width === 32 ? ((low | high) >>> 0) : ((low | high) & 0xffffffffffffffffn);
}

const T_VOID = 0x40;
const T_FUNC_NONE = 0, T_I32_VOID = 1, T_I64_VOID = 2, T_I64I32_VOID = 3, T_I64_I64 = 4;

class Lifter {
  constructor(fragments, opts, hleCalls) {
    this.fragments = fragments;               // Map start -> {start, insns}
    this.starts = new Set(fragments.keys());
    this.hleCalls = hleCalls ?? null;        // Map<addr, import descriptor> — XEX2 imports only
    this.switchTables = opts?.switchTables ?? null; // Map<bctr addr, descriptor> — detected jump tables
    this.b = new WasmBuilder();
    // Types
    this.tyNone = this.b.addType([], []);
    this.tyI32 = this.b.addType([0x7f], []);
    this.tyI64 = this.b.addType([0x7e], []);
    this.tyI64I32 = this.b.addType([0x7e, 0x7f], []);
    this.tyI64I64I32 = this.b.addType([0x7e, 0x7e, 0x7f], []);
    this.tyMulHigh = this.b.addType([0x7e, 0x7e, 0x7f], [0x7e]);
    // Imports (indices 0..4 are imports)
    this.imPUTC = this.b.addImport('xenorecomp', 'putc', this.tyI32);
    this.imEXIT = this.b.addImport('xenorecomp', 'exit', this.tyI32);
    this.imUNIMPL = this.b.addImport('xenorecomp', 'unimpl', this.tyI64I32);
    this.imICALL = this.b.addImport('xenorecomp', 'icall', this.tyI64);
    this.imMMIO_STORE = this.b.addImport('xenorecomp', 'mmio_store', this.tyI64I64I32);
    this.imMMIO_LOAD = this.b.addImport('xenorecomp', 'mmio_load', this.b.addType([0x7e, 0x7f], [0x7e]));
    this.imGPU_MMIO_STORE = this.b.addImport('xenorecomp', 'gpu_mmio_store', this.tyI64I64I32);
    this.imGPU_MMIO_LOAD = this.b.addImport('xenorecomp', 'gpu_mmio_load', this.b.addType([0x7e, 0x7f], [0x7e]));
    this.imSC = this.b.addImport('xenorecomp', 'sc', this.tyI64);
    // Local helper (function index 7, right after the imports): writes r0..r31
    // big-endian into HLE_CTX_ADDR for the HLE host. Body is spliced in at build time.
    this.storeCtxIndex = this.b.addFunction(this.tyNone, [[1, 0x7e], [1, 0x7f]], []);
    // Local helper: the high 64 bits of a 64x64 product (mulhd/mulhdu).
    this.mulHighIndex = this.b.addFunction(this.tyMulHigh, [[11, 0x7e]], []);
    // Memory: 64 MiB flat arena, fixed (no growth, no OOM).
    this.b.addMemory(1024, 1024);
    // Guest state globals
    for (let i = 0; i < 32; i++) this.b.addGlobal(0x7e, true, O.i64_const(0n));
    for (let i = 0; i < 32; i++) this.b.addGlobal(0x7c, true, O.f64_const(0.0));
    this.b.addGlobal(0x7f, true, O.i32_const(0)); // CR
    this.b.addGlobal(0x7f, true, O.i32_const(0)); // XER
    this.b.addGlobal(0x7e, true, O.i64_const(0n)); // LR
    this.b.addGlobal(0x7e, true, O.i64_const(0n)); // CTR
    // Reservation register of the load-and-reserve / store-conditional
    // pair: the masked address held by lwarx, or 0xffffffff when there is
    // no reservation.
    this.b.addGlobal(0x7f, true, O.i32_const(-1)); // RESERV
    this.stats = { fragments: fragments.size, insns: 0, unimpl: 0, blocks: 0, switchTables: this.switchTables?.size ?? 0, vmxStubs: 0 };
  }

  // -- operand helpers --
  raOrZero(ops, regPos = 1) {
    const reg = ops[regPos];
    return reg === 0 ? O.i64_const(0n) : O.global_get(reg);
  }
  /** Effective address (i64) on the stack. */
  ea(ops, reg = 'RA', off = 'SIMM') {
    const out = [...this.lifter.raOrZero(ops, this._regIndex(reg))];
    out.push(...O.i64_const(BigInt(ops[off] ?? 0)));
    out.push(O.i64_add);
    return out;
  }
  _regIndex() { return 1; } // helper kept for readability; EA uses [RT, RA, SIMM] order
  /** mask i64 addr → i32 memory index */
  addrMem() {
    return [O.i64_const(BigInt(GUEST_MEM_MASK)), O.i64_and, O.i32_wrap_i64];
  }
  /** set CR field (0..7) from crf bits i32 on stack (lt<<3|gt<<2|eq<<1|so) */
  crStoreFieldBits(field) {
    const shift = 28 - field * 4;
    const mask = (0x0f << shift) >>> 0;
    return [
      O.i32_const(shift), O.i32_shl,
      O.global_get(G.CR), O.i32_const((~mask) >>> 0), O.i32_and, O.i32_or, O.global_set(G.CR),
    ];
  }
  /** three-way compare → CR field */
  crSetCompare(field, aOps, bOps, isUnsigned, is64) {
    const lt = is64 ? (isUnsigned ? O.i64_lt_u : O.i64_lt_s) : (isUnsigned ? O.i32_lt_u : O.i32_lt_s);
    const gt = is64 ? (isUnsigned ? O.i64_gt_u : O.i64_gt_s) : (isUnsigned ? O.i32_gt_u : O.i32_gt_s);
    const eq = is64 ? O.i64_eq : O.i32_eq;
    return [
      ...aOps, ...bOps, lt, O.i32_const(3), O.i32_shl,
      ...aOps, ...bOps, gt, O.i32_const(2), O.i32_shl, O.i32_or,
      ...aOps, ...bOps, eq, O.i32_const(1), O.i32_shl, O.i32_or,
      ...this.crStoreFieldBits(field),
    ];
  }
  /** CR0 from an i32 result value (already in local L_T32B) */
  cr0FromI32Local() {
    return [
      O.local_get(L_T32B), O.i32_const(0), O.i32_lt_s, O.i32_const(3), O.i32_shl,
      O.local_get(L_T32B), O.i32_const(0), O.i32_gt_s, O.i32_const(2), O.i32_shl, O.i32_or,
      O.local_get(L_T32B), O.i32_eqz, O.i32_const(1), O.i32_shl, O.i32_or,
      ...this.crStoreFieldBits(0),
    ];
  }
  /** CR0 from an i64 result value (already in local L_T64B) */
  cr0FromI64Local() {
    return [
      O.local_get(L_T64B), O.i64_const(0n), O.i64_lt_s, O.i32_const(3), O.i32_shl,
      O.local_get(L_T64B), O.i64_const(0n), O.i64_gt_s, O.i32_const(2), O.i32_shl, O.i32_or,
      O.local_get(L_T64B), O.i64_eqz, O.i32_const(1), O.i32_shl, O.i32_or,
      ...this.crStoreFieldBits(0),
    ];
  }
}

/**
 * Build the body of the local `store_ctx` helper: copies all 32 GPRs
 * (wasm globals 0..31) into memory at HLE_CTX_ADDR as big-endian u64s.
 * Emitted once per module and called before every indirect call so the
 * HLE host can read the guest context (xenia's ppc_context save).
 * Locals: 0 = t64 (i64), 1 = t32 (i32).
 */
function buildStoreCtxOps() {
  const O2 = Ops;
  const bswapToL1 = () => [ // consume stack i32 → bswapped value in local 1
    O2.local_set(1),
    O2.local_get(1), O2.i32_const(8), O2.i32_shr_u, O2.i32_const(0x00ff00ff), O2.i32_and,
    O2.local_get(1), O2.i32_const(8), O2.i32_shl, O2.i32_const(0xff00ff00), O2.i32_and, O2.i32_or, O2.local_set(1),
    O2.local_get(1), O2.i32_const(16), O2.i32_shr_u,
    O2.local_get(1), O2.i32_const(16), O2.i32_shl, O2.i32_or, O2.local_set(1),
  ];
  const ops = [];
  for (let i = 0; i < 32; i++) {
    const addr = HLE_CTX_ADDR + i * 8;
    // high 32 bits, big-endian at addr
    ops.push(...O2.global_get(i), ...O2.local_tee(0), ...O2.i64_const(32n), O2.i64_shr_u, O2.i32_wrap_i64, ...bswapToL1(),
      ...O2.i32_const(addr), ...O2.local_get(1), ...O2.i32_store(2, 0));
    // low 32 bits, big-endian at addr+4
    ops.push(O2.local_get(0), O2.i32_wrap_i64, ...bswapToL1(),
      ...O2.i32_const(addr + 4), ...O2.local_get(1), ...O2.i32_store(2, 0));
  }
  return flattenOps(ops);
}

/**
 * Build the body of the local `mul_high` helper: the high 64 bits of the
 * 128-bit product of two 64-bit values.
 *
 * WebAssembly has no 128-bit multiply, so the product is built from 32-bit
 * halves (the schoolbook decomposition):
 *
 *   a = ah·2^32 + al,  b = bh·2^32 + bl
 *   a·b = t3·2^64 + (t1 + t2)·2^32 + t0
 *        with t0 = al·bl, t1 = ah·bl, t2 = al·bh, t3 = ah·bh
 *
 * The middle sum needs 65 bits, so it is carried explicitly: `m` holds the
 * low 32 bits of (t1 + t2 + carry) and `hi` the bits above them.
 *
 * The signed form (mulhd) reuses the unsigned result: for two's-complement
 * operands the signed product differs from the unsigned one by
 * (a<0 ? b : 0) + (b<0 ? a : 0) times 2^64, which only changes the high
 * half.
 *
 * Params: 0 = a, 1 = b, 2 = signed flag. Returns the high half.
 */
function buildMulHighOps() {
  const O2 = Ops;
  const M = 0xffffffffn;
  // Params: 0 = multiplicand A, 1 = multiplicand B, 2 = signed flag (i32).
  // Locals 3..13 are i64 scratch space.
  //
  // The high 64 bits of the 128-bit product are built from 32-bit halves:
  //   A = ah*2^32 + al, B = bh*2^32 + bl
  //   A*B = ah*bh*2^64 + (ah*bl + al*bh)*2^32 + al*bl
  // The middle coefficient is summed in two halves so that no intermediate
  // 64-bit value overflows.
  const ops = [];
  const set = (idx, ...src) => { ops.push(...src, ...O2.local_set(idx)); };
  set(3, ...O2.local_get(0), ...O2.i64_const(M), O2.i64_and);   // al
  set(4, ...O2.local_get(0), ...O2.i64_const(32n), O2.i64_shr_u); // ah
  set(5, ...O2.local_get(1), ...O2.i64_const(M), O2.i64_and);   // bl
  set(6, ...O2.local_get(1), ...O2.i64_const(32n), O2.i64_shr_u); // bh
  set(7, ...O2.local_get(3), ...O2.local_get(5), O2.i64_mul);   // al*bl
  set(8, ...O2.local_get(4), ...O2.local_get(5), O2.i64_mul);   // ah*bl
  set(9, ...O2.local_get(3), ...O2.local_get(6), O2.i64_mul);   // al*bh
  set(10, ...O2.local_get(4), ...O2.local_get(6), O2.i64_mul);  // ah*bh
  // mid = (ah*bl & 0xffffffff) + (al*bh & 0xffffffff) + (al*bl >> 32)
  set(11,
    ...O2.local_get(8), ...O2.i64_const(M), O2.i64_and,
    ...O2.local_get(9), ...O2.i64_const(M), O2.i64_and, O2.i64_add,
    ...O2.local_get(7), ...O2.i64_const(32n), O2.i64_shr_u, O2.i64_add);
  // carry = (ah*bl >> 32) + (al*bh >> 32) + (mid >> 32)
  set(12,
    ...O2.local_get(8), ...O2.i64_const(32n), O2.i64_shr_u,
    ...O2.local_get(9), ...O2.i64_const(32n), O2.i64_shr_u, O2.i64_add,
    ...O2.local_get(11), ...O2.i64_const(32n), O2.i64_shr_u, O2.i64_add);
  // unsigned high word = ah*bh + carry
  set(13, ...O2.local_get(10), ...O2.local_get(12), O2.i64_add);
  // The signed product differs from the unsigned one by (A<0 ? B : 0) and
  // (B<0 ? A : 0) in the high word.
  set(3,
    ...O2.local_get(1), ...O2.i64_const(0n),
    ...O2.local_get(0), ...O2.i64_const(0n), O2.i64_lt_s, O2.select);
  set(4,
    ...O2.local_get(0), ...O2.i64_const(0n),
    ...O2.local_get(1), ...O2.i64_const(0n), O2.i64_lt_s, O2.select);
  set(5, ...O2.local_get(13), ...O2.local_get(3), O2.i64_sub, ...O2.local_get(4), O2.i64_sub);
  // result = signed ? signed high word : unsigned high word
  ops.push(...O2.local_get(5), ...O2.local_get(13), ...O2.local_get(2), O2.select);
  return flattenOps(ops);
}


// ---------- fragments / basic blocks ----------

class FragmentCompiler {
  /** @param {Lifter} lifter @param {{start:number,insns:object[]}} fragment @param {number} fragCutTo next fragment's start (or null) @param {Map<number,number>} fnIndex wasm func idx per fragment start */
  constructor(lifter, fragment, fragCutTo, fnIndex) {
    this.lifter = lifter;
    this.fragment = fragment;
    this.cutTo = fragCutTo;
    this.fnIndex = fnIndex;
    this.blocks = this.blockSplit();
    this.blocksByAddr = new Map(this.blocks.map((b, i) => [b.start, i]));
  }

  blockSplit() {
    const targets = new Set();
    for (const insn of this.fragment.insns) if (insn.branchTarget != null) targets.add(insn.branchTarget & GUEST_MEM_MASK);
    const blocks = [];
    let cur = null;
    for (const insn of this.fragment.insns) {
      if (!cur) cur = { start: insn.address, insns: [] };
      else if (targets.has(insn.address)) { blocks.push(cur); cur = { start: insn.address, insns: [] }; }
      cur.insns.push(insn);
      if (insn.isBranch || insn.ends) { blocks.push(cur); cur = null; }
    }
    if (cur) blocks.push(cur);
    return blocks;
  }

  fnIdxOf(addr) { return this.fnIndex.get(addr & GUEST_MEM_MASK) ?? -1; }

  isInFragment(addr) { return this.blocksByAddr.has(addr & GUEST_MEM_MASK); }

  emit(b) {
    const blocks = this.blocks, n = blocks.length;
    const ops = [];
    ops.push(...O.i32_const(0), ...O.local_set(L_BLK)); // entry = block 0
    ops.push(...O.loop(T_VOID));
    for (let k = 0; k < n; k++) ops.push(...O.block(T_VOID));
    const labels = [];
    for (let k = 0; k < n; k++) labels.push(n - 1 - k);
    ops.push(...O.local_get(L_BLK));
    ops.push(...O.br_table(labels, Math.max(0, n - 1)));
    for (let k = n - 1; k >= 0; k--) {
      ops.push(O.end); // /block k
      ops.push(...this.emitBlock(blocks[k], k));
      ops.push(...O.br(k)); // $dispatch — depth k (enclosed in k blocks)
    }
    ops.push(O.end); // /loop
    return flattenOps(ops);
  }

  setBlkAndDispatch(blockIdx, enclosing) {
    return [...O.i32_const(blockIdx), ...O.local_set(L_BLK), ...O.br(enclosing)];
  }

  /** Jump (tail call) to another fragment: call + return. */
  tailCall(addr) {
    const a = addr & GUEST_MEM_MASK;
    if (this.lifter.hleCalls?.has(a)) {
      // Tail-call into an import thunk: snapshot the context and go through icall.
      return [...O.call(this.lifter.storeCtxIndex), ...O.i64_const(BigInt(a)), ...O.call(this.lifter.imICALL), O.return];
    }
    const idx = this.fnIdxOf(a);
    if (idx >= 0) return [...O.call(idx), O.return];
    // Unknown fragment: trap loudly via unimpl.
    return [...O.i64_const(BigInt(a)), ...O.i32_const(-1), ...O.call(this.lifter.imUNIMPL), O.unreachable];
  }

  /** Call another fragment inline (for bl). */
  callFragment(addr) {
    const a = addr & GUEST_MEM_MASK;
    if (this.lifter.hleCalls?.has(a)) {
      // bl to an import thunk: snapshot the context and go through icall.
      return [...O.call(this.lifter.storeCtxIndex), ...O.i64_const(BigInt(a)), ...O.call(this.lifter.imICALL)];
    }
    const idx = this.fnIdxOf(a);
    if (idx >= 0) return [...O.call(idx)];
    return [...O.i64_const(BigInt(a)), ...O.i32_const(-2), ...O.call(this.lifter.imUNIMPL)];
  }

  emitBranchCommon(insn, enclosing) {
    const bi = insn.BI, bo = insn.BO;
    const out = [];
    // cond bit: t = (cr >> (31 - bi)) & 1
    // BI selects the CR field (bits 31-4f .. 28-4f) and the condition bit
    // inside it, so a non-zero CR field is honoured like CR0.
    out.push(...O.global_get(G.CR), ...O.i32_const(31 - bi), O.i32_shr_u, ...O.i32_const(1), O.i32_and, ...O.local_set(L_T32));
    // cond_ok
    if (bo & 0x10) { out.push(...O.i32_const(1)); }        // BO[4]: the CR is not tested
    else if (bo & 0x08) { out.push(...O.local_get(L_T32)); } // BO[3]: branch if the bit is 1
    else { out.push(...O.local_get(L_T32), ...O.i32_const(1), O.i32_xor); } // BO[3]: branch if the bit is 0
    out.push(...O.local_set(L_T32B));
    // ctr_ok
    if (!(bo & 0x04)) {
      // BO[2]=0: the CTR is tested. BO[0]=1 suppresses the decrement.
      if (bo & 0x01) {
        out.push(...O.global_get(G.CTR), O.i32_wrap_i64);
      } else {
        out.push(...O.global_get(G.CTR), ...O.i64_const(1n), O.i64_sub, ...O.local_tee(L_T64), ...O.global_set(G.CTR));
        out.push(...O.local_get(L_T64), O.i32_wrap_i64);
      }
      if (bo & 0x02) { out.push(O.i32_eqz); } // BO[1]: branch if CTR==0
      else { out.push(O.i32_eqz, O.i32_const(1), O.i32_xor); } // BO[1]: branch if CTR!=0
      out.push(...O.local_set(L_T32));
    } else {
      out.push(...O.i32_const(1), ...O.local_set(L_T32));
    }
    // br = cond_ok & ctr_ok
    out.push(...O.local_get(L_T32B), ...O.local_get(L_T32), O.i32_and, ...O.local_set(L_T32));
    return out;
  }

  emitCondBranch(insn, enclosing, nextBlockIdx) {
    const out = this.emitBranchCommon(insn, enclosing);
    const target = insn.branchTarget & GUEST_MEM_MASK;
    const tIdx = this.blocksByAddr.get(target);
    const tIsHere = tIdx !== undefined;
    // if (cond && ctr) { take } else { fall through }
    out.push(...O.local_get(L_T32));
    out.push(...O.if_(T_VOID));
    if (insn.LK) out.push(...O.i64_const(BigInt(insn.address + 4)), ...O.global_set(G.LR));
    if (tIsHere) out.push(...this.setBlkAndDispatch(tIdx, enclosing + 1));
    else out.push(...this.tailCall(target));
    out.push(O.else);
    // fallthrough
    if (nextBlockIdx !== null) out.push(...this.setBlkAndDispatch(nextBlockIdx, enclosing + 1));
    else out.push(...this.emitFallthrough(enclosing + 1));
    out.push(O.end);
    return out;
  }

  emitFallthrough(enclosing) {
    if (this.cutTo != null) return [...this.callFragment(this.cutTo), O.return];
    return [O.unreachable];
  }

  /**
   * Fall through to the next block of this fragment, or leave the fragment
   * (the cut) when the next block does not exist.
   */
  emitFallthroughTo(nextBlockIdx, blockIdx) {
    if (nextBlockIdx !== null) return this.setBlkAndDispatch(nextBlockIdx, blockIdx);
    return this.emitFallthrough(blockIdx + 1);
  }

  emitBlock(block, blockIdx) {
    const isLast = blockIdx === this.blocks.length - 1;
    const nextBlockIdx = isLast ? null : blockIdx + 1;
    const ops = [];
    this.lifter.stats.blocks++;
    for (const insn of block.insns) {
      this.lifter.stats.insns++;
      const insnOps = this.emitInsn(insn, blockIdx, nextBlockIdx);
      ops.push(...insnOps);
    }
    // If the block didn't end with a control transfer, fall through to the next fragment (cut) or stop.
    const last = block.insns[block.insns.length - 1];
    const endsWithControl = last && (last.isBranch || last.ends);
    if (!endsWithControl) {
      if (!isLast) ops.push(...this.setBlkAndDispatch(blockIdx + 1, blockIdx));
      else if (this.cutTo != null) ops.push(...this.callFragment(this.cutTo), O.return);
      else ops.push(O.unreachable);
    }
    return flattenOps(ops);
  }
}

// Deep-flatten nested byte arrays (defensive: any missed spread collapses here) and validate.
function flattenOps(ops) {
  const out = [];
  const walk = (a) => {
    for (const x of a) {
      if (Array.isArray(x)) walk(x);
      else if (typeof x === 'number' && x >= 0 && x <= 255) out.push(x);
      else throw new Error('recompiler emitted invalid byte: ' + String(x));
    }
  };
  walk(ops);
  return out;
}

// ---------- memory helpers (appended to FragmentCompiler) ----------

Object.assign(FragmentCompiler.prototype, {
  eaD(insn) {
    const out = insn.RA === 0 ? [O.i64_const(0n)] : [...O.global_get(insn.RA)];
    out.push(...O.i64_const(BigInt(insn.SIMM ?? 0)), O.i64_add);
    return out;
  },
  eaX(insn) {
    const out = insn.RA === 0 ? [O.i64_const(0n)] : [...O.global_get(insn.RA)];
    out.push(...O.global_get(insn.RB), O.i64_add);
    return out;
  },
  bswap32Seq() { // consumes nothing; transforms L_T32 → L_T32 swapped
    return [
      O.local_get(L_T32), O.i32_const(8), O.i32_shr_u, O.i32_const(0x00ff00ff), O.i32_and,
      O.local_get(L_T32), O.i32_const(8), O.i32_shl, O.i32_const(0xff00ff00), O.i32_and, O.i32_or,
      O.local_set(L_T32),
      O.local_get(L_T32), O.i32_const(16), O.i32_shr_u,
      O.local_get(L_T32), O.i32_const(16), O.i32_shl, O.i32_or,
      O.local_set(L_T32),
    ];
  },
  bswap64Seq() { // L_T64 → L_T64 swapped
    return [
      O.local_get(L_T64), O.i32_wrap_i64, O.local_set(L_T32),
      ...this.bswap32Seq(),
      O.local_get(L_T32), O.i64_extend_i32_u, O.i64_const(32n), O.i64_shl,
      O.local_set(L_T64B),
      O.local_get(L_T64), O.i64_const(32n), O.i64_shr_u, O.i32_wrap_i64, O.local_set(L_T32),
      ...this.bswap32Seq(),
      O.local_get(L_T32), O.i64_extend_i32_u, O.local_set(L_T64),
      O.local_get(L_T64B), O.local_get(L_T64), O.i64_or, O.local_set(L_T64),
    ];
  },
  bswap16Seq() { // L_T32 → L_T32 swapped (low 16 bits)
    return [
      O.local_get(L_T32), O.i32_const(8), O.i32_shl,
      O.local_get(L_T32), O.i32_const(8), O.i32_shr_u, O.i32_or,
      O.i32_const(0xffff), O.i32_and, O.local_set(L_T32),
    ];
  },
  mmioAddrCheck() { // stack i32 (1 if addr in MMIO window) — uses L_T64
    return [
      O.local_get(L_T64), O.i64_const(BigInt(MMIO_BASE)), O.i64_ge_u,
      O.local_get(L_T64), O.i64_const(BigInt(MMIO_END)), O.i64_lt_u, O.i32_and,
    ];
  },
  gpuMmioAddrCheck() { // stack i32 (1 if addr in the GPU register aperture) — uses L_T64
    return [
      O.local_get(L_T64), O.i64_const(BigInt(GPU_MMIO_BASE)), O.i64_ge_u,
      O.local_get(L_T64), O.i64_const(BigInt(GPU_MMIO_END)), O.i64_lt_u, O.i32_and,
    ];
  },
  emitLoad(insn, signed, size, dest, eaOps = null) {
    const L = this.lifter;
    const ea = eaOps ?? (insn.RB !== undefined ? this.eaX(insn) : this.eaD(insn));
    const out = [...ea, ...O.local_set(L_T64)];
    // locked-prefix: update RA for -u forms AFTER ea is captured
    if (this._writebackRA(insn)) {
      out.push(...O.local_get(L_T64), ...O.global_set(insn.RA));
    }
    out.push(...this.mmioAddrCheck(), ...O.if_(0x7e));
    out.push(...O.local_get(L_T64), ...O.i32_const(size), ...O.call(L.imMMIO_LOAD));
    out.push(O.else);
    out.push(...this.gpuMmioAddrCheck(), ...O.if_(0x7e));
    out.push(...O.local_get(L_T64), ...O.i32_const(size), ...O.call(L.imGPU_MMIO_LOAD));
    out.push(O.else);
    out.push(...O.local_get(L_T64), ...L.addrMem());
    if (size === 1) out.push(...O.i32_load8_u(0, 0), O.i64_extend_i32_u);
    else if (size === 2) out.push(...O.i32_load16_u(0, 0), ...O.local_set(L_T32), ...this.bswap16Seq(), O.local_get(L_T32), O.i64_extend_i32_u);
    else if (size === 4) out.push(...O.i32_load(0, 0), ...O.local_set(L_T32), ...this.bswap32Seq(), O.local_get(L_T32), O.i64_extend_i32_u);
    else out.push(...O.i64_load(0, 0), ...O.local_set(L_T64), ...this.bswap64Seq(), O.local_get(L_T64)); // value must land in L_T64 for bswap64Seq — bswap64(ea) is never a load result
    out.push(O.end); // flat-memory else
    out.push(O.end); // gpu-aperture else
    // single, uniform extension
    if (size === 2 && signed === 's16') out.push(O.i32_wrap_i64, O.i32_extend16_s, O.i64_extend_i32_s);
    else if (size === 2) out.push(O.i32_wrap_i64, O.i32_const(0xffff), O.i32_and, O.i64_extend_i32_u);
    else if (size === 4 && signed === 's32') out.push(O.i32_wrap_i64, O.i64_extend_i32_s);
    else if (size === 4) out.push(O.i32_wrap_i64, O.i64_extend_i32_u);
    out.push(...O.global_set(dest));
    return out;
  },
  _writebackRA(insn) {
    return this._isUpdateForm(insn.name) && insn.RA !== 0;
  },
  _isUpdateForm(name) {
    return UPDATE_FORMS.has(name);
  },
  /**
   * lwarx — load a word and reserve the addressed location. The
   * reservation is held in the RESERV global (the masked address) until a
   * matching stwcx. stores it; a store that writes the reserved bytes
   * drops it.
   */
  emitLoadReserve(insn, size, dest) {
    const out = [...this.eaX(insn), ...O.local_set(L_T64)];
    out.push(...O.local_get(L_T64), O.i32_wrap_i64, ...O.i32_const(GUEST_MEM_MASK), O.i32_and, ...O.global_set(G.RESERV));
    out.push(...this.emitLoad(insn, 's32', size, dest, [O.local_get(L_T64)]));
    return out;
  },
  /**
   * stwcx. — store a word and clear the reservation. The store only
   * happens while the reservation still covers the addressed word; CR0
   * reports the outcome (0b0010 on success, 0b0000 on failure) and the
   * reservation is dropped either way.
   */
  emitStoreConditional(insn, size, srcReg) {
    const out = [...this.eaX(insn), ...O.local_set(L_T64)];
    out.push(...O.global_get(G.RESERV));
    out.push(...O.local_get(L_T64), O.i32_wrap_i64, ...O.i32_const(GUEST_MEM_MASK), O.i32_and);
    out.push(O.i32_eq, ...O.if_(T_VOID));
    out.push(...this.emitStore(insn, size, srcReg, [O.local_get(L_T64)]));
    out.push(...O.i32_const(0b0010), ...this.lifter.crStoreFieldBits(0)); // CR0: EQ
    out.push(O.else);
    out.push(...O.i32_const(0), ...this.lifter.crStoreFieldBits(0));       // CR0: 0
    out.push(O.end);
    out.push(...O.i32_const(-1), ...O.global_set(G.RESERV));
    return out;
  },
  emitStore(insn, size, srcReg, eaOps = null) {
    const L = this.lifter;
    const ea = eaOps ?? (insn.RB !== undefined ? this.eaX(insn) : this.eaD(insn));
    const out = [...ea, ...O.local_set(L_T64)];
    // Writing the reserved bytes drops the reservation (PowerPC: the
    // reservation is lost when the reserved location is stored to). This
    // runs before the store itself so that the effective address is still
    // live in L_T64.
    out.push(...this.clearReservation());
    if (this._writebackRA(insn)) out.push(...O.local_get(L_T64), ...O.global_set(insn.RA));
    // value into L_T64B
    out.push(...O.global_get(srcReg), ...O.local_set(L_T64B));
    out.push(...this.mmioAddrCheck());
    out.push(...O.if_(T_VOID));
    out.push(...O.local_get(L_T64), ...O.local_get(L_T64B), ...O.i32_const(size), ...O.call(L.imMMIO_STORE));
    out.push(O.else);
    out.push(...this.gpuMmioAddrCheck());
    out.push(...O.if_(T_VOID));
    out.push(...O.local_get(L_T64), ...O.local_get(L_T64B), ...O.i32_const(size), ...O.call(L.imGPU_MMIO_STORE));
    out.push(O.else);
    out.push(...O.local_get(L_T64), ...L.addrMem());
    if (size === 1) {
      out.push(...O.local_get(L_T64B), O.i32_wrap_i64, ...O.i32_store8(0, 0));
    } else if (size === 2) {
      out.push(...O.local_get(L_T64B), O.i32_wrap_i64, O.local_set(L_T32), ...this.bswap16Seq(), O.local_get(L_T32), ...O.i32_store16(0, 0));
    } else if (size === 4) {
      out.push(...O.local_get(L_T64B), O.i32_wrap_i64, O.local_set(L_T32), ...this.bswap32Seq(), O.local_get(L_T32), ...O.i32_store(0, 0));
    } else {
      out.push(...O.local_get(L_T64B), O.local_set(L_T64), ...this.bswap64Seq(), O.local_get(L_T64), ...O.i64_store(0, 0));
    }
    out.push(O.end); // flat-memory else
    out.push(O.end); // gpu-aperture else
    return out;
  },
  /** Drop the reservation when the store just wrote the reserved word. */
  clearReservation() {
    return [
      ...O.global_get(G.RESERV),
      ...O.local_get(L_T64), O.i32_wrap_i64, ...O.i32_const(GUEST_MEM_MASK), O.i32_and,
      O.i32_eq, ...O.if_(T_VOID),
      ...O.i32_const(-1), ...O.global_set(G.RESERV),
      O.end,
    ];
  },
});

// ---------- instruction handlers ----------

Object.assign(FragmentCompiler.prototype, {
  emitInsn(insn, blockIdx, nextBlockIdx) {
    const L = this.lifter;
    const e = (ops) => ops;
    const RA = insn.RA ?? 0, RB = insn.RB ?? 0, RT = insn.RT ?? 0;
    const SIMM = insn.SIMM ?? 0, UIMM = insn.UIMM ?? 0;
    const sext = (v) => BigInt(v);
    const name = insn.name;

    // ===== control flow =====
    if (name === 'b' || name === 'bl') {
      const t = insn.branchTarget & GUEST_MEM_MASK;
      const inFrag = this.blocksByAddr.has(t);
      const ops = [];
      // LK=1 links: the LR takes the address of the next instruction.
      const isCall = !!insn.LK;
      if (isCall) ops.push(...O.i64_const(BigInt(insn.address + 4)), ...O.global_set(G.LR));
      if (!isCall && inFrag) ops.push(...this.setBlkAndDispatch(this.blocksByAddr.get(t), blockIdx));
      else if (!isCall) ops.push(...this.tailCall(t));
      else {
        // bl — call the callee, then fall into the continuation fragment
        // (every bl is a fragment end; cutTo is addr+4 or null at image end).
        ops.push(...this.callFragment(t));
        if (this.cutTo != null) ops.push(...this.callFragment(this.cutTo), O.return);
        else ops.push(O.return);
      }
      return ops;
    }
    if (insn.isBranch && insn.branchTarget != null) { // conditional bc*
      return this.emitCondBranch(insn, blockIdx, nextBlockIdx);
    }
    if (name === 'blr' || name === 'bclr' || name === 'blrl') {
      const ops = [...this.emitBranchCommon(insn, blockIdx), ...O.local_get(L_T32), ...O.if_(T_VOID)];
      // blrl links: the LR takes the address of the next instruction. The
      // branch itself still targets the *old* LR, which the wasm return
      // below already implements (the direct-call model).
      if (insn.LK) ops.push(...O.i64_const(BigInt(insn.address + 4)), ...O.global_set(G.LR));
      ops.push(O.return, O.end);
      // A conditional bclr/blrl that is not taken continues at the next
      // instruction; without this the block would run off its end.
      if (branchMayNotBeTaken(insn)) {
        ops.push(...this.emitFallthroughTo(nextBlockIdx, blockIdx));
      }
      return ops;
    }
    // Opcode 19 with XO=528 branches to the count register (bctr/bcctr);
    // XO=16 is the link-register form (blr/bclr/blrl) handled above.
    // bctrl is the linked variant: it jumps to the address in the CTR and
    // stores the address of the next instruction in the LR.
    if (name === 'bctr' || name === 'bcctr' || name === 'bctrl') {
      const ops = this.emitBranchCommon(insn, blockIdx);
      ops.push(...O.local_get(L_T32), ...O.if_(T_VOID));
      const LK = insn.LK ? 1 : 0;
      if (LK) ops.push(...O.i64_const(BigInt(insn.address + 4)), ...O.global_set(G.LR));
      // Jump tables (detected statically): compare CTR against the table's
      // labels; on a match, tail-call that case fragment — a `bctr` never
      // falls through. No match → fall back to the runtime icall path (loud
      // on unknown targets), preserving today's behavior exactly.
      const table = !LK && this.lifter.switchTables ? this.lifter.switchTables.get(insn.address & GUEST_MEM_MASK) : null;
      if (table) {
        for (const label of table.labels) {
          ops.push(...O.global_get(G.CTR), ...O.i64_const(BigInt(GUEST_MEM_MASK)), O.i64_and,
                   ...O.i64_const(BigInt(label)), O.i64_eq, O.if_(T_VOID));
          ops.push(...this.tailCall(label));
          ops.push(O.end);
        }
      }
      ops.push(...O.call(L.storeCtxIndex), ...O.global_get(G.CTR), ...O.i64_const(BigInt(GUEST_MEM_MASK)), O.i64_and, ...O.call(L.imICALL));
      if (!insn.LK) ops.push(O.return);
      else if (this.cutTo != null) ops.push(...this.callFragment(this.cutTo), O.return);
      else ops.push(O.return);
      ops.push(O.end);
      // The branch was NOT taken: execution continues at the next
      // instruction. The `if` above is already closed, so the dispatch
      // depth is the block's own (an open `if` would add one level).
      if (insn.LK) {
        if (nextBlockIdx !== null) ops.push(...this.setBlkAndDispatch(nextBlockIdx, blockIdx));
        else if (this.cutTo != null) ops.push(...this.callFragment(this.cutTo), O.return);
      } else if (branchMayNotBeTaken(insn)) {
        // A conditional bctr that is not taken continues at the next
        // instruction; without this the block would run off its end.
        ops.push(...this.emitFallthroughTo(nextBlockIdx, blockIdx));
      }
      return ops;
    }
    if (name === 'rfi' || name === 'rfid') return [O.return];
    if (name === 'sc') {
      return [...O.global_get(G.LR), ...O.call(L.imSC)];
    }
    if (name === 'sync' || name === 'lwsync' || name === 'isync' || name === 'eieio' || name === 'nop') return [];

    // ===== D-form immediates / ALU =====
    if (name === 'li' || name === 'addi') {
      return [...this.lifter.raOrZero([RT, RA, SIMM], 1), ...O.i64_const(sext(SIMM)), O.i64_add, ...O.global_set(RT)];
    }
    if (name === 'lis') {
      const v = (SIMM << 16) | 0; // i32 signed
      return [...O.i32_const(v), O.i64_extend_i32_s, ...O.global_set(RT)];
    }
    if (name === 'addis') {
      return [...this.lifter.raOrZero([RT, RA, SIMM], 1), ...O.i64_const(BigInt(SIMM) << 16n), O.i64_add, ...O.global_set(RT)];
    }
    if (name === 'addic' || name === 'addic.') {
      return this.emitAddi32(insn, name.endsWith('.'));
    }
    if (name === 'subfic') return this.emitSubfic(insn);
    if (name === 'mulli') {
      return [...this.lifter.raOrZero([RT, RA, SIMM], 1), ...O.i64_const(sext(SIMM)), O.i64_mul, ...O.global_set(RT)];
    }

    // ===== compares =====
    if (name === 'cmpi' || name === 'cmpli') {
      const is64 = insn.L === 1;
      const isUnsigned = name === 'cmpli';
      const a64 = [...O.global_get(RA)];
      if (is64) {
        const bOps = [O.i64_const(BigInt(UIMM)) /* cmpi 32-bit imm sign-extended; cmpli zero-extended */];
        if (!isUnsigned) bOps[0] = O.i64_const(BigInt(SIMM));
        return this.compareOps(insn.CRFD ?? 0, a64, bOps, isUnsigned, true);
      }
      const a32 = [...a64, O.i32_wrap_i64];
      const b32 = [isUnsigned ? O.i32_const(UIMM) : O.i32_const(SIMM)];
      return this.compareOps(insn.CRFD ?? 0, a32, b32, isUnsigned, false);
    }
    if (name === 'cmp' || name === 'cmpl') {
      const is64 = insn.L === 1;
      const isUnsigned = name === 'cmpl';
      if (is64) return this.compareOps(insn.CRFD ?? 0, [...O.global_get(RA)], [...O.global_get(RB)], isUnsigned, true);
      return this.compareOps(insn.CRFD ?? 0, [...O.global_get(RA), O.i32_wrap_i64], [...O.global_get(RB), O.i32_wrap_i64], isUnsigned, false);
    }

    // ===== logical =====
    if (name === 'or' || name === 'and' || name === 'xor' || name === 'nor' || name === 'andc' ||
        name === 'eqv' || name === 'orc' || name === 'nand') {
      return this.emitLogic(insn, name);
    }
    // The D-form logical instructions write into the rA field (bits
    // 16-20) and read their source from the rS field (bits 21-25):
    // binutils' operand lists for ori/oris/xori/andi./andis. all start
    // with RA, while the D-form arithmetic instructions (addi, addis,
    // ...) write the rT field.
    if (name === 'ori' || name === 'oris' || name === 'xori' || name === 'xoris') {
      const shift = (name.endsWith('is')) ? 16 : 0;
      const imm = BigInt(UIMM << shift);
      const op = name.startsWith('or') ? O.i64_or : O.i64_xor;
      return [...O.global_get(RT), ...O.i64_const(imm), op, ...O.global_set(RA)];
    }
    if (name === 'andi.' || name === 'andis.') {
      const shift = name === 'andis.' ? 16 : 0;
      const imm = (UIMM << shift) >>> 0;
      const out = [...O.global_get(RT), ...O.i64_const(BigInt(imm)), O.i64_and, ...O.global_set(RA)];
      // CR0 from the low 32 bits of the result
      out.push(...O.global_get(RA), O.i32_wrap_i64, ...O.local_set(L_T32B), ...this.lifter.cr0FromI32Local());
      return out;
    }
    // r0-r0 mr alias handled by 'or' generic path

    // ===== shifts / extends =====
    // The extend family writes into the rA field and reads its source
    // from the rS field, like the shifts and the logical instructions
    // (LLVM's XForm_11r, binutils' {RA, RS} operand lists).
    if (name === 'extsb') return [...O.global_get(RT), O.i64_extend8_s, ...O.global_set(RA)];
    if (name === 'extsh') return [...O.global_get(RT), O.i64_extend16_s, ...O.global_set(RA)];
    if (name === 'extsw') return [...O.global_get(RT), O.i64_extend32_s, ...O.global_set(RA)];
    if (name === 'slwi' || name === 'slw' || name === 'sld') {
      const sh = name === 'slwi' ? [O.i32_const(insn.SH)] : null;
      return this.emitShift(insn, name);
    }
    if (name === 'srwi' || name === 'srw') return this.emitShift(insn, name);
    if (name === 'sraw' || name === 'srawi') return this.emitShift(insn, name);
    if (name === 'sradi') return this.emitShift(insn, name);

    // ===== rotate =====
    if (name === 'rlwinm') return this.emitRlwinm(insn);
    if (name === 'rlwimi') return this.emitRlwimi(insn);
    if (name === 'rlwnm') return this.emitRlwnm(insn);
    if (name === 'rldicl' || name === 'rldicr' || name === 'rldic' || name === 'rldimi' ||
        name === 'rldcl' || name === 'rldcr') return this.emitRld(insn, name);

    // ===== X-form arithmetic =====
    if (name === 'add') return this.emitAdd64(insn, false, false);
    if (name === 'addc') return this.emitAdd64(insn, true, false);
    if (name === 'adde') return this.emitAdd64(insn, true, true);
    if (name === 'addze') return this.emitAdd64(insn, true, 'ze');
    if (name === 'addme') return this.emitAdd64(insn, true, 'me');
    if (name === 'subf' || name === 'subfc' || name === 'subfe' || name === 'subfze' || name === 'subfme') {
      return this.emitSubf(insn, name);
    }
    if (name === 'mullw') {
      const out = [...O.global_get(RA), O.i32_wrap_i64, ...O.global_get(RB), O.i32_wrap_i64, O.i32_mul, O.i64_extend_i32_s, ...O.global_set(RT)];
      out.push(...this.cr0FromRT(insn, false));
      return out;
    }
    if (name === 'mulld') {
      const out = [...O.global_get(RA), ...O.global_get(RB), O.i64_mul, ...O.global_set(RT)];
      out.push(...this.cr0FromRT(insn, true));
      return out;
    }
    if (name === 'mulhw' || name === 'mulhwu') {
      return this.emitMulh(insn, name);
    }
    if (name === 'mulhd' || name === 'mulhdu') {
      // The high half of the 128-bit product: the local mul_high helper
      // builds it (WebAssembly has no 128-bit multiply).
      const out = [
        ...O.global_get(RA), ...O.global_get(RB),
        ...O.i32_const(name === 'mulhd' ? 1 : 0),
        ...O.call(this.lifter.mulHighIndex),
        ...O.global_set(RT),
      ];
      out.push(...this.cr0FromRT(insn, true));
      return out;
    }
    if (name === 'divw' || name === 'divwu' || name === 'divd' || name === 'divdu') return this.emitDiv(insn, name);
    if (name === 'neg') return this.emitNeg(insn);
    if (name === 'cntlzw') return this.emitCntlzw(insn);
    if (name === 'mfcr') return this.emitMfcr(insn);
    if (name === 'mtcrf') return this.emitMtcrf(insn);
    if (name === 'mcrf') return this.emitMcrf(insn);
    if (name === 'crand' || name === 'cror' || name === 'crxor' || name === 'crandc' ||
        name === 'crorc' || name === 'crnand' || name === 'crnor' || name === 'creqv') {
      return this.emitCrLogical(insn, name);
    }
    if (name === 'mcrxr') return this.emitMcrxr(insn);
    // sync and lwsync are memory barriers. The recompiler runs a single
    // guest thread against a coherent memory, so a barrier has nothing to
    // order (QEMU's trans_SYNC is a no-op in user mode as well).
    if (name === 'sync' || name === 'lwsync') return [];
    // Cache management instructions are hints: the emulator keeps a
    // single coherent view of guest memory and has no cache to
    // invalidate and no prefetcher to steer, so none of them changes an
    // architecturally visible result. They still have to be accepted,
    // otherwise a guest that prefetches its data traps.
    if (name === 'dcbf' || name === 'dcbst' || name === 'dcbt' || name === 'dcbtst' || name === 'icbi') return [];
    // dcbz does have an architecturally visible effect: it zeroes the
    // cache block at the effective address.
    if (name === 'dcbz') return this.emitDcbz(insn);
    // eciwx writes to the external control interface. The Xbox 360 has
    // no ECI bus, so there is nothing to write to; the instruction is
    // accepted and dropped (QEMU does the same on a machine without an
    // ECI device).
    if (name === 'eciwx') return [];

    // ===== SPRs =====
    if (name === 'mtspr') {
      const spr = insn.SPR;
      if (spr === 8) return [...O.global_get(RT), O.global_set(G.LR)];
      if (spr === 9) return [...O.global_get(RT), O.global_set(G.CTR)];
      if (spr === 1) return [...O.global_get(RT), O.i32_wrap_i64, O.global_set(G.XER)];
      return this.unimplInsn(insn);
    }
    if (name === 'mfspr') {
      const spr = insn.SPR;
      if (spr === 8) return [...O.global_get(G.LR), O.global_set(RT)];
      if (spr === 9) return [...O.global_get(G.CTR), O.global_set(RT)];
      if (spr === 1) return [...O.global_get(G.XER), O.i64_extend_i32_u, O.global_set(RT)];
      return this.unimplInsn(insn);
    }

    // ===== loads =====
    // The 'u' forms (lbzu/lhzu/lhau/lwzu/ldu) update the base register.
    if (name === 'lbz' || name === 'lbzu') return this.emitLoad(insn, 'none', 1, RT);
    if (name === 'lhz' || name === 'lhzu') return this.emitLoad(insn, 'none', 2, RT);
    if (name === 'lha' || name === 'lhau') return this.emitLoad(insn, 's16', 2, RT);
    if (name === 'lwz' || name === 'lwzu') return this.emitLoad(insn, 'none', 4, RT);
    if (name === 'lwa') return this.emitLoad(insn, 's32', 4, RT);
    if (name === 'ld' || name === 'ldu') return this.emitLoad(insn, 'none', 8, RT);
    if (name === 'lwzx' || name === 'lbzx' || name === 'lhzx' || name === 'lhax' || name === 'lwax' || name === 'ldx' ||
        name === 'lwzux' || name === 'lbzux' || name === 'lhzux' || name === 'lhaux' || name === 'lwaux' ||
        name === 'ldux') {
      // The indexed forms take their effective address from RA+RB; the
      // "update" forms (the 'ux' suffix) additionally write the effective
      // address back into RA.
      const size = { lwzx: 4, lbzx: 1, lhzx: 2, lhax: 2, lwax: 4, ldx: 8,
                     lwzux: 4, lbzux: 1, lhzux: 2, lhaux: 2, lwaux: 4, ldux: 8 }[name];
      const signed = (name === 'lwax' || name === 'lwaux') ? 's32'
        : (name === 'lhax' || name === 'lhaux') ? 's16' : 'none';
      return this.emitLoad(insn, signed, size, RT);
    }
    // lwarx: load a word and reserve the addressed location. The word is
    // sign-extended; the reservation is held until the matching stwcx.
    if (name === 'lwarx') return this.emitLoadReserve(insn, 4, RT);
    // ldarx: the 64-bit load-and-reserve. The doubleword is loaded
    // unaltered and the addressed location is reserved for the matching
    // stdcx.
    if (name === 'ldarx') return this.emitLoadReserve(insn, 8, RT);
    // ===== stores =====
    // stwcx.: store a word and clear the reservation. The store only
    // happens while the reservation still covers the addressed word.
    if (name === 'stwcx.') return this.emitStoreConditional(insn, 4, RT);
    // stdcx.: the 64-bit store-conditional, the partner of ldarx.
    if (name === 'stdcx.') return this.emitStoreConditional(insn, 8, RT);
    if (name === 'stb' || name === 'stbu') return this.emitStore(insn, 1, RT);
    if (name === 'sth' || name === 'sthu') return this.emitStore(insn, 2, RT);
    if (name === 'stw' || name === 'stwu') return this.emitStore(insn, 4, RT);
    if (name === 'std' || name === 'stdu') return this.emitStore(insn, 8, RT);
    // lmw/stmw move a register range to/from consecutive words. The base
    // register is never updated (unlike the 'u' forms).
    if (name === 'lmw' || name === 'stmw') {
      const ops = [];
      const first = RT;
      for (let r = first; r < 32; r++) {
        const sub = { ...insn, RT: r, SIMM: (insn.SIMM ?? 0) + 4 * (r - first) };
        if (name === 'lmw') ops.push(...this.emitLoad(sub, 'none', 4, r));
        else ops.push(...this.emitStore(sub, 4, r));
      }
      return ops;
    }
    if (name === 'stbx' || name === 'sthx' || name === 'stwx' || name === 'stdx' ||
        name === 'stbux' || name === 'sthux' || name === 'stwux' || name === 'stdux') {
      const size = { stbx: 1, sthx: 2, stwx: 4, stdx: 8,
                     stbux: 1, sthux: 2, stwux: 4, stdux: 8 }[name];
      return this.emitStore(insn, size, RT);
    }

    // ===== FP =====
    // Operand roles follow the IBM AIX Assembler Language Reference:
    //   A-form  fadd/fsub/fdiv : FRT <- FRA op FRB      (FRC reserved)
    //           fmul           : FRT <- FRA * FRC      (FRB reserved)
    //           fmadd/fmsub    : FRT <- (FRA * FRC) +/- FRB
    //           fnmadd/fnmsub  : FRT <- -((FRA * FRC) +/- FRB)
    //           fsel           : FRT <- (FRA >= 0) ? FRC : FRB
    //   X-form  fmr/fneg/fabs/fnabs/frsp/fsqrt : FRT <- op(FRB)
    //           fcmpu/fcmpo                      : CRFD <- compare(FRA, FRB)
    if (name === 'lfd' || name === 'lfdu') return this.emitFpLoad(insn, 8);
    if (name === 'lfs' || name === 'lfsu') return this.emitFpLoad(insn, 4);
    if (name === 'stfd' || name === 'stfdu') return this.emitFpStore(insn, 8);
    if (name === 'stfs' || name === 'stfsu') return this.emitFpStore(insn, 4);
    // The indexed floating-point forms (lfsx/lfdx and their update
    // variants) take their effective address from RA+RB.
    if (name === 'lfsx' || name === 'lfsux') return this.emitFpLoad(insn, 4);
    if (name === 'lfdx' || name === 'lfdux') return this.emitFpLoad(insn, 8);
    if (name === 'stfsx' || name === 'stfsux') return this.emitFpStore(insn, 4);
    if (name === 'stfdx' || name === 'stfdux') return this.emitFpStore(insn, 8);
    // stfiwx: store the single-precision value of FRB to the effective
    // address. The FPR holds a double, so the value is rounded to single
    // precision before it is written as four bytes.
    if (name === 'stfiwx') return this.emitFpStoreWord(insn);
    if (name === 'fmr') return [...O.global_get(32 + insn.FRB), ...O.global_set(32 + insn.FRT)];
    if (name === 'fneg') return [...O.global_get(32 + insn.FRB), O.f64_neg, ...O.global_set(32 + insn.FRT)];
    if (name === 'fabs') return [...O.global_get(32 + insn.FRB), O.f64_abs, ...O.global_set(32 + insn.FRT)];
    if (name === 'fnabs') return [...O.global_get(32 + insn.FRB), O.f64_abs, O.f64_neg, ...O.global_set(32 + insn.FRT)];
    if (name === 'frsp') return this.emitFpRound(insn);
    if (name === 'fsqrt') return [...O.global_get(32 + insn.FRB), O.f64_sqrt, ...O.global_set(32 + insn.FRT)];
    if (name === 'fadd' || name === 'fadds') return this.emitFpBin(insn, O.f64_add, O.f32_add, insn.FRA, insn.FRB);
    if (name === 'fsub' || name === 'fsubs') return this.emitFpBin(insn, O.f64_sub, O.f32_sub, insn.FRA, insn.FRB);
    if (name === 'fmul' || name === 'fmuls') return this.emitFpBin(insn, O.f64_mul, O.f32_mul, insn.FRA, insn.FRC);
    if (name === 'fdiv' || name === 'fdivs') return this.emitFpBin(insn, O.f64_div, O.f32_div, insn.FRA, insn.FRB);
    if (name === 'fmadd' || name === 'fmadds' || name === 'fmsub' || name === 'fmsubs' ||
        name === 'fnmadd' || name === 'fnmadds' || name === 'fnmsub' || name === 'fnmsubs') {
      return this.emitFpFused(insn);
    }
    if (name === 'fsel') return this.emitFpSel(insn);
    if (name === 'fres') return this.emitFpRecip(insn);
    if (name === 'frsqrte') return this.emitFpRsqrte(insn);
    if (name === 'fcmpu' || name === 'fcmpo') return this.emitFpCmp(insn);
    // The floating-point conversions and the round-to-integer instructions.
    // All of them read and write floating-point registers: the IBM AIX
    // Assembler Language Reference spells them "fctiw FRT,FRB" and
    // "fcfid FRT,FRB", with the source in the frB field and the result in
    // the frD field.
    //   fctiw/fctiwz/fctiwu/fctiwuz   floating point -> 32-bit integer
    //   fctid/fctidz/fctidu/fctiduz   floating point -> 64-bit integer
    //   fcfid/fcfids/fcfidu/fcfidus   integer -> floating point
    //   frin/friz/frip/frim            round to an integral value
    if (name === 'fcfid' || name === 'fcfids' || name === 'fcfidu' || name === 'fcfidus') {
      return this.emitFpFromInt(insn, name);
    }
    if (name === 'fctiw' || name === 'fctiwz' || name === 'fctiwu' || name === 'fctiwuz' ||
        name === 'fctid' || name === 'fctidz' || name === 'fctidu' || name === 'fctiduz') {
      return this.emitFpToInt(insn, name);
    }
    // The round-to-integer instructions keep the value in an FPR.
    if (name === 'frin' || name === 'friz' || name === 'frim' || name === 'frip') {
      return this.emitFpRoundInt(insn, name);
    }

    return this.unimplInsn(insn);
  },

  unimplInsn(insn) {
    this.lifter.stats.unimpl++;
    return [...O.i64_const(BigInt(insn.address)), ...O.i32_const(insn.word | 0), ...O.call(this.lifter.imUNIMPL), O.unreachable];
  },

  compareOps(field, aOps, bOps, isUnsigned, is64) {
    return this.lifter.crSetCompare(field, aOps, bOps, isUnsigned, is64);
  },
});

// ---------- remaining instruction helpers ----------

Object.assign(FragmentCompiler.prototype, {
  /**
   * Unified 64-bit add-with-carry chain matching PowerISA semantics:
   *   t1 = a + b (wraps); c1 = t1 <u a; sum = t1 + cin; c2 = sum <u t1; ca = c1|c2
   * @param aOps operand A (i64 on stack producer) @param bOps operand B producer
   * @param cinOps 'one' | 'xer' | 'zero' @param setCA whether to write XER.CA
   */
  emitAddCarry(rt, aOps, bOps, cin, setCA, withRc) {
    const L = this.lifter;
    const cinOps = cin === 'one'
      ? [O.i64_const(1n)]
      : cin === 'xer'
        ? [...O.global_get(G.XER), ...O.i32_const(29), O.i32_shr_u, ...O.i32_const(1), O.i32_and, O.i64_extend_i32_u]
        : [O.i64_const(0n)];
    const out = [
      ...aOps, ...bOps, O.i64_add, ...O.local_set(L_T64B),   // t1
      ...O.local_get(L_T64B), ...aOps, O.i64_lt_u, ...O.local_set(L_T32),  // c1 = t1 <u a
      ...O.local_get(L_T64B), ...cinOps, O.i64_add, ...O.local_set(L_T64),          // sum
      ...O.local_get(L_T64), ...O.local_get(L_T64B), O.i64_lt_u, ...O.local_set(L_T32B), // c2
    ];
    if (setCA) {
      out.push(
        ...O.global_get(G.XER), O.i32_const(~0x20000000 >>> 0), O.i32_and,
        ...O.local_get(L_T32), ...O.local_get(L_T32B), O.i32_or,
        O.i32_const(29), O.i32_shl, O.i32_or, ...O.global_set(G.XER),
      );
    }
    out.push(...O.local_get(L_T64), ...O.global_set(rt));
    if (withRc) out.push(...this.lifter.cr0FromI64Local());
    return out;
  },

  /** X-form add family: add (no CA), addc, adde (cin=XER), addze (b=0), addme (b=-1) */
  emitAdd64(insn, setCA, mode) {
    const RT = insn.RT, RA = insn.RA, RB = insn.RB;
    let aOps, bOps, cin;
    if (mode === 'ze') { aOps = RA === 0 ? [O.i64_const(0n)] : [O.global_get(RA)]; bOps = [O.i64_const(0n)]; cin = 'xer'; }
    else if (mode === 'me') { aOps = RA === 0 ? [O.i64_const(0n)] : [O.global_get(RA)]; bOps = [O.i64_const(-1n)]; cin = 'xer'; }
    else { aOps = RA === 0 ? [O.i64_const(0n)] : [O.global_get(RA)]; bOps = [O.global_get(RB)]; cin = mode === true ? 'xer' : 'zero'; }
    const withRc = !!insn.Rc;
    return this.emitAddCarry(RT, aOps, bOps, cin, setCA, withRc);
  },

  /** subf/subfc/subfe/subfme/subfze: r = b + ~a + (subf|subfc ? 1 : XER.CA) */
  emitSubf(insn, name) {
    const RT = insn.RT, RA = insn.RA, RB = insn.RB;
    const isBase = name === 'subf' || name === 'subfc';
    const setCA = name !== 'subf'; // subf (plain) does not write CA
    const aOps = RA === 0 ? [O.i64_const(0n)] : [O.global_get(RA)];
    const aInv = [...aOps, ...O.i64_const(-1n), O.i64_xor];
    let bOps, cin;
    if (name === 'subfme') { bOps = [O.i64_const(-1n)]; cin = 'xer'; }
    else if (name === 'subfze') { bOps = [O.i64_const(0n)]; cin = 'xer'; }
    else { bOps = [O.global_get(RB)]; cin = isBase ? 'one' : 'xer'; }
    return this.emitAddCarry(RT, bOps, aInv, cin, setCA, !!insn.Rc);
  },

  emitAddi32(insn, withRc) {
    const RT = insn.RT, RA = insn.RA;
    const SIMM = BigInt(insn.SIMM) & 0xffffffffn;
    const raOps = RA === 0 ? [O.i64_const(0n)] : [O.global_get(RA)];
    const out = [
      ...raOps, O.i32_wrap_i64, O.i64_extend_i32_u,
      ...O.i64_const(SIMM), O.i64_add, O.i32_wrap_i64, ...O.local_set(L_T32B),
      O.local_get(L_T32B), O.i64_extend_i32_s, ...O.global_set(RT),
      // CA = sum > 0xFFFFFFFF (recompute u64 sum)
      ...raOps, O.i32_wrap_i64, O.i64_extend_i32_u,
      ...O.i64_const(SIMM), O.i64_add, ...O.local_set(L_T64),
      ...O.global_get(G.XER), O.i32_const(~0x20000000 >>> 0), O.i32_and,
      ...O.local_get(L_T64), O.i64_const(0xffffffffn), O.i64_gt_u,
      O.i32_const(29), O.i32_shl, O.i32_or, ...O.global_set(G.XER),
    ];
    if (withRc) out.push(...this.lifter.cr0FromI32Local());
    return out;
  },

  emitSubfic(insn) {
    const RT = insn.RT, RA = insn.RA;
    const SIMM = BigInt(insn.SIMM) & 0xffffffffn;
    const raOps = RA === 0 ? [O.i64_const(0n)] : [O.global_get(RA)];
    const out = [
      ...O.i64_const(SIMM),
      ...raOps, O.i32_wrap_i64, O.i64_extend_i32_u, O.i64_const(0xffffffffn), O.i64_xor, O.i64_add,
      ...O.i64_const(1n), O.i64_add, ...O.local_set(L_T64),
      O.local_get(L_T64), O.i64_extend_i32_s, ...O.global_set(RT),
      ...O.global_get(G.XER), O.i32_const(~0x20000000 >>> 0), O.i32_and,
      ...O.local_get(L_T64), O.i64_const(0xffffffffn), O.i64_gt_u,
      O.i32_const(29), O.i32_shl, O.i32_or, ...O.global_set(G.XER),
    ];
    return out;
  },

  /** CR0 from the RT register just written (after global_set(RT)). */
  cr0FromRT(insn, is64) {
    if (!insn.Rc) return [];
    if (is64) return [...O.global_get(insn.RT), ...O.local_set(L_T64B), ...this.lifter.cr0FromI64Local()];
    return [...O.global_get(insn.RT), O.i32_wrap_i64, ...O.local_set(L_T32B), ...this.lifter.cr0FromI32Local()];
  },

  /**
   * neg: RT ← ¬RA + 1 (the full 64-bit two's-complement negate).
   *
   * The 64-bit form of the instruction (LLVM's NEG8) negates all 64 bits;
   * the result of negating 0 is 0 and negating the most negative value
   * wraps to itself.
   */
  emitNeg(insn) {
    const RT = insn.RT, RA = insn.RA;
    const out = [
      ...O.global_get(RA), ...O.i64_const(-1n), O.i64_xor, ...O.i64_const(1n), O.i64_add,
      ...O.global_set(RT),
    ];
    out.push(...this.cr0FromRT(insn, true));
    return out;
  },

  /**
   * cntlzw: RT ← the number of leading zeros in the low 32 bits of RA.
   *
   * The 64-bit form counts the zeros of the low word only (LLVM's
   * CNTLZW8); the result is zero-extended into the 64-bit register.
   */
  emitCntlzw(insn) {
    const RT = insn.RT, RA = insn.RA;
    // cntlzw writes into the rA field and reads its source from the rS
    // field (LLVM's XForm_11r, binutils' {RA, RS} operand list).
    // i32.clz counts the leading zeros of a 32-bit value; the zero case is
    // defined as 32, which is what the instruction wants.
    const out = [
      ...O.global_get(RT), O.i32_wrap_i64, O.i32_clz,
      O.i64_extend_i32_u, ...O.global_set(RA),
    ];
    out.push(...this.cr0FromRT({ ...insn, RT: RA }, false));
    return out;
  },

  /**
   * mfcr: copy the condition register into RT.
   *
   * The CR is a packed 32-bit register — CR0 in bits 31:28 down to CR7 in
   * bits 3:0 — and mfcr copies it into the *low* half of the target
   * register, zero-extending it into the 64-bit GPR (QEMU's gen_mfcr
   * deposits the packed CR into RT[31:0] and clears RT[63:32]).
   */
  emitMfcr(insn) {
    const RT = insn.RT;
    return [
      ...O.global_get(G.CR), O.i64_extend_i32_u, ...O.global_set(RT),
    ];
  },

  /**
   * mtcrf fxm, rS: copy the CR fields selected by the FXM mask out of rS.
   *
   * The mask is numbered from the most significant bit: FXM bit 7 selects
   * CR0, bit 6 selects CR1 and so on down to bit 0 for CR7 (QEMU's
   * trans_MTCRF writes cpu_crf[7 - crn], and the IBM "PowerPC 600 series"
   * notes spell out the same thing: the mask 128 copies the top four bits
   * of rS into CR0).
   *
   * The four bits of a field travel together: the source field sits at
   * the same bit positions in rS as the destination field sits in the CR
   * (CR field n occupies bits 28-4n to 31-4n, with LT in bit 3, GT in
   * bit 2, EQ in bit 1 and SO in bit 0).
   */
  emitMtcrf(insn) {
    const RS = insn.RT;              // the source GPR is in the rS field
    const out = [];
    const fxm = insn.FXM ?? 0xff;
    for (let field = 0; field < 8; field++) {
      if (!((fxm >> (7 - field)) & 1)) continue;
      const shift = 28 - field * 4;
      const mask = (0x0f << shift) >>> 0;
      out.push(
        // CR = (CR & ~mask) | ((rS >> shift) & 0xf) << shift
        ...O.global_get(G.CR), ...O.i32_const((~mask) >>> 0), O.i32_and,
        ...O.global_get(RS), O.i32_wrap_i64, ...O.i32_const(shift), O.i32_shr_u,
        ...O.i32_const(0x0f), O.i32_and, ...O.i32_const(shift), O.i32_shl,
        O.i32_or, ...O.global_set(G.CR),
      );
    }
    return out;
  },

  /**
   * mcrf crfD, crfS: copy CR field crfS into CR field crfD.
   */
  emitMcrf(insn) {
    const dst = insn.CRFD ?? 0, src = insn.CRFS ?? 0;
    const dstShift = 28 - dst * 4, srcShift = 28 - src * 4;
    const dstMask = (0x0f << dstShift) >>> 0;
    return [
      ...O.global_get(G.CR), ...O.i32_const((~dstMask) >>> 0), O.i32_and,
      ...O.global_get(G.CR), ...O.i32_const(srcShift), O.i32_shr_u,
      ...O.i32_const(0x0f), O.i32_and, ...O.i32_const(dstShift), O.i32_shl,
      O.i32_or, ...O.global_set(G.CR),
    ];
  },

  /**
   * The condition-register logical instructions (crand, cror, crxor and the
   * complemented forms): they work on single CR *bits*.
   *
   * A CR bit number n names the field n >> 2 and the bit inside that field
   * with the ISA's numbering (0 = LT, 1 = GT, 2 = EQ, 3 = SO). The packed
   * CR keeps CR0 in the top nibble, so bit n lives at packed position
   * 31 - n — the same mapping the branch instructions use.
   *
   *   crand  BT,BA,BB -> CR[BT] = CR[BA] AND CR[BB]
   *   cror   BT,BA,BB -> CR[BT] = CR[BA] OR  CR[BB]
   *   crxor  BT,BA,BB -> CR[BT] = CR[BA] XOR CR[BB]
   *   crandc BT,BA,BB -> CR[BT] = CR[BA] AND NOT CR[BB]
   *   crorc  BT,BA,BB -> CR[BT] = CR[BA] OR  NOT CR[BB]
   *   crnand BT,BA,BB -> CR[BT] = NOT(CR[BA] AND CR[BB])
   *   crnor  BT,BA,BB -> CR[BT] = NOT(CR[BA] OR  CR[BB])
   *   creqv  BT,BA,BB -> CR[BT] = NOT(CR[BA] XOR CR[BB])
   *
   * Only the destination bit changes; the other three bits of its field
   * keep their value (QEMU's cr_logic_common keeps them too).
   */
  emitCrLogical(insn, name) {
    const bit = (n) => [
      ...O.global_get(G.CR), ...O.i32_const(31 - n), O.i32_shr_u,
      ...O.i32_const(1), O.i32_and,
    ];
    const a = bit(insn.BA), b = bit(insn.BB);
    const notB = [...b, ...O.i32_const(-1), O.i32_xor];
    let value;
    switch (name) {
      case 'crand': value = [...a, ...b, O.i32_and]; break;
      case 'cror': value = [...a, ...b, O.i32_or]; break;
      case 'crxor': value = [...a, ...b, O.i32_xor]; break;
      case 'crandc': value = [...a, ...notB, O.i32_and]; break;
      case 'crorc': value = [...a, ...notB, O.i32_or]; break;
      case 'crnand': value = [...a, ...b, O.i32_and, ...O.i32_const(-1), O.i32_xor]; break;
      case 'crnor': value = [...a, ...b, O.i32_or, ...O.i32_const(-1), O.i32_xor]; break;
      case 'creqv': value = [...a, ...b, O.i32_xor, ...O.i32_const(-1), O.i32_xor]; break;
      default: value = [];
    }
    // Store the result into the destination bit, keeping the rest of the
    // field as it is.
    // The complemented forms compute the full 32-bit complement, so the
    // result is masked back down to the single bit it is.
    const pos = 31 - insn.BT;
    return [
      ...value, ...O.i32_const(1), O.i32_and, ...O.i32_const(pos), O.i32_shl,
      ...O.global_get(G.CR), ...O.i32_const(~(1 << pos)), O.i32_and,
      O.i32_or, ...O.global_set(G.CR),
    ];
  },

  /**
   * mcrxr: copy the XER summary bits into the CR field BF and clear them.
   *
   * QEMU's gen_mcrxr deposits the top four bits of the XER into the CR
   * field: XER[SO] (bit 31) lands in the field's bit 3, XER[OV] (bit 30)
   * in bit 2 and XER[CA] (bit 29) in bit 1, while the field's bit 0 (the
   * SO position) is cleared. The XER's own SO, OV and CA bits are cleared
   * afterwards.
   */
  emitMcrxr(insn) {
    const BF = insn.CRFD;
    // The CR field value is (XER >> 28) & 0xe: XER[SO] (bit 31) lands in
    // the field's bit 3, XER[OV] (bit 30) in bit 2 and XER[CA] (bit 29) in
    // bit 1, while the field's bit 0 (the SO position) is always clear.
    // QEMU's gen_mcrxr builds the field from the three summary bits and
    // never touches the reserved bit, so the mask drops it.
    const field = [
      ...O.global_get(G.XER), ...O.i32_const(28), O.i32_shr_u, ...O.i32_const(0xe), O.i32_and,
    ];
    // Store it into the field and clear the XER's summary bits.
    const shift = 28 - BF * 4;
    const mask = (0x0f << shift) >>> 0;
    const out = [
      ...field, ...O.i32_const(shift), O.i32_shl,
      ...O.global_get(G.CR), ...O.i32_const((~mask) >>> 0), O.i32_and, O.i32_or,
      ...O.global_set(G.CR),
      // XER[SO] (bit 31), XER[OV] (bit 30) and XER[CA] (bit 29) are
      // cleared; the rest of the XER is left alone.
      ...O.global_get(G.XER), ...O.i32_const(0x1fffffff), O.i32_and, ...O.global_set(G.XER),
    ];
    return out;
  },

  /**
   * dcbz: zero the cache block at the effective address RA+RB.
   *
   * The instruction has no rT field (binutils' XRT_MASK). QEMU's
   * dcbz_common aligns the address down to the data cache line, drops a
   * reservation that lives in that line and zeroes the whole line; the
   * recompiler does the same, minus the cache.
   */
  emitDcbz(insn) {
    const L = this.lifter;
    const out = [...this.eaX(insn), ...O.local_set(L_T64)];
    // Align the address down to the cache line.
    out.push(
      ...O.local_get(L_T64), ...O.i64_const(-BigInt(DCBZ_LINE)), O.i64_and,
      ...O.local_set(L_T64),
    );
    // A reservation that lives in the zeroed block is dropped.
    out.push(
      ...O.global_get(G.RESERV), ...O.i32_const(~(DCBZ_LINE - 1)), O.i32_and,
      ...O.local_get(L_T64), O.i32_wrap_i64, ...O.i32_const(~(DCBZ_LINE - 1)), O.i32_and,
      O.i32_eq, ...O.if_(T_VOID),
      ...O.i32_const(-1), ...O.global_set(G.RESERV),
      O.end,
    );
    // Zero the block in the flat arena.
    out.push(...O.local_get(L_T64), ...L.addrMem(), ...O.local_set(L_T32));
    for (let off = 0; off < DCBZ_LINE; off += 8) {
      out.push(...O.local_get(L_T32), ...O.i64_const(0n), ...O.i64_store(3, off));
    }
    return out;
  },

  /**
   * stfiwx: store the single-precision value of an FPR to the effective
   * address RA+RB as four bytes.
   *
   * The source FPR is the one named by the rT field (binutils' FRS), the
   * FPR holds a double, so the value is rounded to single precision before
   * it is written, and the four bytes go out in big-endian order like
   * every other guest store. The address is routed through the MMIO and
   * the GPU aperture first, exactly like the other stores.
   */
  emitFpStoreWord(insn) {
    const L = this.lifter;
    const FRS = insn.FRS ?? insn.RT;
    const out = [...this.eaX(insn), ...O.local_set(L_T64)];
    // The value: the FPR's double rounded to single precision, swapped
    // into big-endian order.
    out.push(
      ...O.global_get(32 + FRS), O.f32_demote_f64, O.i32_reinterpret_f32,
      ...O.local_set(L_T32), ...this.bswap32Seq(), ...O.local_get(L_T32),
      O.i64_extend_i32_u, ...O.local_set(L_T64B),
    );
    out.push(...this.mmioAddrCheck(), ...O.if_(T_VOID));
    out.push(...O.local_get(L_T64), ...O.local_get(L_T64B), ...O.i32_const(4), ...O.call(L.imMMIO_STORE));
    out.push(O.else);
    out.push(...this.gpuMmioAddrCheck(), ...O.if_(T_VOID));
    out.push(...O.local_get(L_T64), ...O.local_get(L_T64B), ...O.i32_const(4), ...O.call(L.imGPU_MMIO_STORE));
    out.push(O.else);
    out.push(...O.local_get(L_T64), ...L.addrMem());
    out.push(...O.local_get(L_T64B), O.i32_wrap_i64, ...O.i32_store(0, 0));
    out.push(O.end); // flat-memory else
    out.push(O.end); // gpu-aperture else
    return out;
  },

  emitLogic(insn, name) {
    const RT = insn.RT, RA = insn.RA, RB = insn.RB;
    // The logical family writes its result into the rA field (bits 16-20)
    // and reads its first source from the rS field (bits 21-25): binutils'
    // operand lists for and/andc/or/nor/xor/eqv are {RA, RS, RB} and
    // LLVM's XForm_6r has the same layout (the arithmetic family — add,
    // subf, mulhw, ... — is the other way round and writes the rT field).
    const out = [...O.global_get(RT)];
    switch (name) {
      case 'and': out.push(...O.global_get(RB), O.i64_and); break;
      case 'or': out.push(...O.global_get(RB), O.i64_or); break;
      case 'xor': out.push(...O.global_get(RB), O.i64_xor); break;
      case 'nor': out.push(...O.global_get(RB), O.i64_or, ...O.i64_const(-1n), O.i64_xor); break;
      case 'andc': out.push(...O.global_get(RB), ...O.i64_const(-1n), O.i64_xor, O.i64_and); break;
      case 'eqv': out.push(...O.global_get(RB), O.i64_xor, ...O.i64_const(-1n), O.i64_xor); break;
      // orc: RA = (RS) OR (NOT RB); nand: RA = NOT((RS) AND (RB)).
      case 'orc': out.push(...O.global_get(RB), ...O.i64_const(-1n), O.i64_xor, O.i64_or); break;
      case 'nand': out.push(...O.global_get(RB), O.i64_and, ...O.i64_const(-1n), O.i64_xor); break;
    }
    out.push(...O.global_set(RA));
    if (insn.Rc) { out.push(...O.global_get(RA), ...O.local_set(L_T64B), ...this.lifter.cr0FromI64Local()); }
    return out;
  },

  emitShift(insn, name) {
    const RT = insn.RT, RA = insn.RA, RB = insn.RB;
    // The shift and rotate family puts the *destination* in the rA field
    // (bits 16-20) and the source in the rS field (bits 21-25): binutils'
    // operand lists for slw/sraw/srawi/srw/sld and for rlwinm/slwi/srwi
    // all start with RA, while the arithmetic family (add, subf, mulhd,
    // ...) starts with RT.
    const src = insn.RS ?? RT;
    let out;
    switch (name) {
      case 'slwi': // M-form: dest is the rA field (decoder RA), source the rS field
        out = [...O.global_get(src), O.i32_wrap_i64, ...O.i32_const(insn.SH), O.i32_shl, O.i64_extend_i32_u, ...O.global_set(RA)]; break;
      case 'slw':
        out = [...O.global_get(src), O.i32_wrap_i64, ...O.global_get(RB), O.i32_wrap_i64, ...O.i32_const(31), O.i32_and, O.i32_shl, O.i64_extend_i32_u, ...O.global_set(RA)]; break;
      case 'sld':
        out = [...O.global_get(src), ...O.global_get(RB), ...O.i64_const(63n), O.i64_and, O.i64_shl, ...O.global_set(RA)]; break;
      case 'srwi': // M-form: dest is the rA field, source the rS field
        // srwi RA,RS,n = rlwinm RA,RS,32-n,0,n -> a logical right shift by n.
        out = [...O.global_get(src), O.i32_wrap_i64, ...O.i32_const(32 - insn.SH), O.i32_shr_u, O.i64_extend_i32_u, ...O.global_set(RA)]; break;
      case 'srw':
        out = [...O.global_get(src), O.i32_wrap_i64, ...O.global_get(RB), O.i32_wrap_i64, ...O.i32_const(31), O.i32_and, O.i32_shr_u, O.i64_extend_i32_u, ...O.global_set(RA)]; break;
      case 'sraw':
        // sraw is a 32-bit arithmetic shift: the shift count is the low
        // five bits of rB and the result is sign-extended into the 64-bit
        // register.
        out = [...O.global_get(src), O.i32_wrap_i64, ...O.global_get(RB), O.i32_wrap_i64, ...O.i32_const(31), O.i32_and, O.i32_shr_s, O.i64_extend_i32_s, ...O.global_set(RA)];
        out.push(...this.emitShiftCarry32(insn, [...O.global_get(RB), O.i32_wrap_i64, ...O.i32_const(31), O.i32_and]));
        break;
      case 'srawi':
        out = [...O.global_get(src), O.i32_wrap_i64, ...O.i32_const(insn.RB & 31), O.i32_shr_s, O.i64_extend_i32_s, ...O.global_set(RA)];
        out.push(...this.emitShiftCarry32(insn, [...O.i32_const(insn.RB & 31)]));
        break;
      case 'sradi': {
        // sradi is an XS-form: the destination is the rA field, the source
        // the rS field, and the six bit shift amount is split over two
        // places - SH[4:0] in bits 11-15 and SH[5] in bit 1 (binutils'
        // extract_sh6). Rc is bit 0 and must not be mistaken for SH[5].
        const sh = insn.SH ?? 0;
        out = [...O.global_get(src), ...O.i64_const(BigInt(sh)), O.i64_shr_s, ...O.global_set(RA)];
        out.push(...this.emitShiftCarry64(insn, sh));
        break;
      }
      default: out = [];
    }
    const is64 = name === 'sld' || name === 'sradi';
    // Every shift writes its result into the rA field, so CR0 is taken
    // from there.
    out = [...out, ...this.cr0FromRT({ ...insn, RT: insn.RA }, is64)];
    return out;
  },

  /**
   * Write a carry value into XER[CA] (bit 29 of the 32-bit XER global).
   * @param caOps i32 operations producing 0 or 1
   */
  setXerCarry(caOps) {
    return [
      ...O.global_get(G.XER), O.i32_const(~0x20000000 >>> 0), O.i32_and,
      ...caOps, O.i32_const(29), O.i32_shl, O.i32_or, ...O.global_set(G.XER),
    ];
  },

  /**
   * XER[CA] for the 32-bit arithmetic shifts (sraw / srawi).
   *
   * The architecture sets CA when the source is negative and at least one
   * "1" bit is shifted out; a shift of zero clears it. (The PowerPC 601
   * manual and the Xilinx PowerPC Reference Guide state the same rule:
   * CA <- sign AND (the shifted out bits are not all zero).)
   *
   * @param countOps i32 operations producing the shift amount
   */
  emitShiftCarry32(insn, countOps) {
    const src = insn.RS ?? insn.RT;      // the source is in the rS field
    const src32 = [...O.global_get(src), O.i32_wrap_i64];
    // The mask of the bits that leave the register: (1 << n) - 1.
    const mask = [...O.i32_const(1), ...countOps, O.i32_shl, ...O.i32_const(1), O.i32_sub];
    return this.setXerCarry([
      ...src32, ...O.i32_const(31), O.i32_shr_s,                       // the sign bit
      ...src32, ...mask, O.i32_and, O.i32_eqz, O.i32_eqz,               // 1 if a "1" bit was shifted out
      O.i32_and,
    ]);
  },

  /**
   * XER[CA] for sradi - the 64-bit arithmetic shift, with the same rule as
   * the 32-bit shifts.
   *
   * QEMU's trans_SRADI derives the carry from the low `n` bits of the
   * source and the source's sign bit — bit 63 for the 64-bit form — and
   * clears CA outright when the shift count is zero.
   *
   * @param n the shift amount (0..63)
   */
  emitShiftCarry64(insn, n) {
    const src = insn.RS ?? insn.RT;
    const mask = n <= 0 ? 0n : (1n << BigInt(n)) - 1n;
    return this.setXerCarry([
      ...O.global_get(src), ...O.i64_const(63n), O.i64_shr_s, O.i32_wrap_i64,   // the sign bit (63)
      ...O.global_get(src), ...O.i64_const(mask), O.i64_and, O.i64_eqz, O.i32_eqz,
      O.i32_and,
    ]);
  },

  emitRlwinm(insn) {
    const RA = insn.RA, RS = insn.RS ?? insn.RT; // M-form: rA = rotate(rS) & mask
    const SH = insn.SH, MB = insn.MB, ME = insn.ME;
    const mask = maskField(MB, ME, 32);
    const out = [
      ...O.global_get(RS), O.i32_wrap_i64, ...O.i32_const(SH), O.i32_rotl,
      ...O.i32_const(mask), O.i32_and, O.i64_extend_i32_u, ...O.global_set(RA),
    ];
    if (insn.Rc) out.push(...O.global_get(RA), O.i32_wrap_i64, ...O.local_set(L_T32B), ...this.lifter.cr0FromI32Local());
    return out;
  },

  emitRlwimi(insn) {
    const RA = insn.RA, RS = insn.RS ?? insn.RT; // M-form: rA = (rA & ~mask) | (rotate(rS) & mask)
    const SH = insn.SH, MB = insn.MB, ME = insn.ME;
    const mask = maskField(MB, ME, 32);
    // rlwimi is a mask insert: the bits outside the mask keep their value,
    // including the high-order half of rA.
    const mask64 = BigInt(mask);
    const out = [
      ...O.global_get(RA), ...O.i64_const(~mask64), O.i64_and,
      ...O.global_get(RS), O.i32_wrap_i64, ...O.i32_const(SH), O.i32_rotl,
      O.i64_extend_i32_u, ...O.i64_const(mask64), O.i64_and,
      O.i64_or, ...O.global_set(RA),
    ];
    if (insn.Rc) out.push(...O.global_get(RA), O.i32_wrap_i64, ...O.local_set(L_T32B), ...this.lifter.cr0FromI32Local());
    return out;
  },

  emitRlwnm(insn) {
    const RA = insn.RA, RS = insn.RS ?? insn.RT, RB = insn.RB; // M-form: rA = rotate(rS, rB) & mask
    const MB = insn.MB, ME = insn.ME;
    const mask = maskField(MB, ME, 32);
    const out = [
      ...O.global_get(RS), O.i32_wrap_i64,
      ...O.global_get(RB), O.i32_wrap_i64, ...O.i32_const(31), O.i32_and, O.i32_rotl,
      ...O.i32_const(mask), O.i32_and, O.i64_extend_i32_u, ...O.global_set(RA),
    ];
    out.push(...this.cr0FromRT({ ...insn, RT: RA }, false));
    return out;
  },

  /**
   * 64-bit rotate-and-mask family.
   *
   *   MD-form  (immediate shift)   MDS-form (register shift)
   *   rldicl rA,rS,SH,MB  mask MB..63      rldcl rA,rS,rB,MB  mask MB..63
   *   rldicr rA,rS,SH,ME  mask 0..ME       rldcr rA,rS,rB,ME  mask 0..ME
   *   rldic  rA,rS,SH,MB  mask MB..63-SH
   *   rldimi rA,rS,SH,MB  mask MB..63-SH   (inserted into rA)
   *
   * The mask ranges above are IBM bit numbers, where bit 0 is the most
   * significant bit: "mask MB..63" therefore keeps the low-order 64-MB
   * bits and clears the high-order MB bits (rldicl), "mask 0..ME" keeps the
   * high-order ME+1 bits and clears the low-order 63-ME bits (rldicr), and
   * rldic/rldimi keep the bits MB..63-SH. See the IBM AIX Assembler
   * Language Reference pages for rldicl, rldicr, rldic, rldimi, rldcl and
   * rldcr.
   */
  emitRld(insn, name) {
    const RA = insn.RA, RS = insn.RS ?? insn.RT;
    const SH = BigInt(insn.SH ?? 0);
    let mask;
    switch (name) {
      case 'rldicl': case 'rldcl': mask = maskField(insn.MB, 63, 64); break;
      case 'rldicr': case 'rldcr': mask = maskField(0, insn.ME, 64); break;
      case 'rldic': case 'rldimi': mask = maskField(insn.MB, 63 - Number(SH), 64); break;
      default: mask = 0n; break;
    }
    // The MD-form shifts by the immediate; the MDS-form shifts by the low six
    // bits of RB (WebAssembly's i64.rotl masks the count to 64 itself).
    const shift = insn.RB !== undefined
      ? [...O.global_get(insn.RB), ...O.i64_const(63n), O.i64_and]
      : [...O.i64_const(SH)];
    const rotated = [...O.global_get(RS), ...shift, O.i64_rotl];
    let out;
    if (name === 'rldimi') {
      // The masked rotated value is inserted into rA; the other bits of rA
      // are preserved.
      out = [
        ...O.global_get(RA), ...O.i64_const(~mask), O.i64_and,
        ...rotated, ...O.i64_const(mask), O.i64_and, O.i64_or,
        ...O.global_set(RA),
      ];
    } else {
      out = [...rotated, ...O.i64_const(mask), O.i64_and, ...O.global_set(RA)];
    }
    out.push(...this.cr0FromRT({ ...insn, RT: RA }, true));
    return out;
  },

  emitMulh(insn, name) {
    const RT = insn.RT, RA = insn.RA, RB = insn.RB;
    const signed = name === 'mulhw';
    const ext = signed ? O.i64_extend_i32_s : O.i64_extend_i32_u;
    const out = [
      ...O.global_get(RA), O.i32_wrap_i64, ext,
      ...O.global_get(RB), O.i32_wrap_i64, ext, O.i64_mul,
      ...O.i64_const(32n), O.i64_shr_s, O.i32_wrap_i64,
      ...(signed ? [O.i64_extend_i32_s] : [O.i64_extend_i32_u]),
      ...O.global_set(RT),
    ];
    out.push(...this.cr0FromRT(insn, false));
    return out;
  },

  emitDiv(insn, name) {
    const RT = insn.RT, RA = insn.RA, RB = insn.RB;
    const is64 = name === 'divd' || name === 'divdu';
    const signed = name === 'divw' || name === 'divd';
    const wrap = (ops) => is64 ? ops : [...ops, O.i32_wrap_i64];
    const out = [];
    // if (b == 0) r = 0 else if (signed && a == MIN && b == -1) r = a else r = a / b
    const blk = is64 ? 0x7e : 0x7f;
    out.push(...wrap([...O.global_get(RB)]), ...(is64 ? [O.i64_eqz] : [O.i32_eqz]), ...O.if_(blk));
    out.push(...(is64 ? [O.i64_const(0n)] : [O.i32_const(0)]));
    out.push(O.else);
    if (signed) {
      // overflow case
      const min = is64 ? O.i64_const(-(1n << 63n)) : O.i32_const(-2147483648);
      const one = is64 ? O.i64_const(-1n) : O.i32_const(-1);
      out.push(...wrap([...O.global_get(RA)]), ...min, is64 ? O.i64_eq : O.i32_eq);
      out.push(...wrap([...O.global_get(RB)]), ...one, is64 ? O.i64_eq : O.i32_eq);
      out.push(O.i32_and, ...O.if_(blk));
      out.push(...wrap([...O.global_get(RA)]));
      out.push(O.else);
      out.push(...wrap([...O.global_get(RA)]), ...wrap([...O.global_get(RB)]), ...(is64 ? (signed ? [O.i64_div_s] : [O.i64_div_u]) : (signed ? [O.i32_div_s] : [O.i32_div_u])));
      out.push(O.end);
    } else {
      out.push(...wrap([...O.global_get(RA)]), ...wrap([...O.global_get(RB)]), ...(is64 ? [O.i64_div_u] : [O.i32_div_u]));
    }
    out.push(O.end);
    // promote to i64 GPR
    if (!is64) out.push(...(signed ? [O.i64_extend_i32_s] : [O.i64_extend_i32_u]));
    out.push(...O.global_set(RT));
    out.push(...this.cr0FromRT(insn, is64));
    return out;
  },

  /**
   * A-form binary FP op (fadd/fsub/fmul/fdiv).
   * The single-precision forms are evaluated with WebAssembly's f32 ops, so
   * the result is rounded to single precision exactly once (the ISA rounds
   * the completed operation under FPSCR.RN); the FPR holds the result
   * widened back to double precision ("the result is in single-precision
   * format, stored in double-precision format in the FPR").
   */
  /**
   * fcfid / fcfids / fcfidu / fcfidus: convert a 64-bit integer to a
   * floating-point value.
   *
   * The integer lives in a floating-point register, not in a GPR: the IBM
   * AIX Assembler Language Reference describes fcfid as "the 64-bit signed
   * fixed-point operand in floating-point register (FPR) FRB is converted
   * to an infinitely precise floating-point integer", and the destination
   * is the FPR named by the frD field. So the source is read as the raw
   * bits of FRB and the result is written to FRT.
   *
   * The single-precision forms (fcfids, fcfidus) round the result to
   * single precision; it is then widened back into the double-precision
   * FPR the recompiler keeps.
   */
  emitFpFromInt(insn, name) {
    const unsigned = name.includes('u');
    const single = name === 'fcfids' || name === 'fcfidus';
    const out = [
      ...O.global_get(32 + insn.FRB), O.i64_reinterpret_f64,
      single
        ? (unsigned ? O.f32_convert_i64_u : O.f32_convert_i64_s)
        : (unsigned ? O.f64_convert_i64_u : O.f64_convert_i64_s),
    ];
    if (single) out.push(O.f64_promote_f32);
    out.push(...O.global_set(32 + insn.FRT));
    return out;
  },

  /**
   * fctiw / fctiwz / fctiwu / fctiwuz / fctid / fctidz / fctidu /
   * fctiduz: convert the floating-point value in FRB to an integer and
   * leave the integer in FRT.
   *
   * Both registers are floating-point ones — the IBM AIX Assembler
   * Language Reference spells the instruction "fctiw FRT,FRB" — and the
   * integer result is kept in the FPR: the 32-bit forms put it in the low
   * 32 bits (sign-extended for the signed forms, zero-extended for the
   * unsigned ones) and the 64-bit forms put it in the whole doubleword.
   * The FPR therefore holds the raw bit pattern of the integer, which is
   * what the "fctiw; stfd; lwz" sequence that lifts a converted integer
   * out of an FPR depends on.
   *
   * The plain forms round with the FPSCR rounding mode (round to nearest
   * with ties to even, the mode the recompiler always runs in) and the
   * "z" forms round toward zero.
   *
   * A NaN produces the "integer indefinite" value the ISA names
   * (0x80000000 for the signed 32-bit forms, 0x8000000000000000 for the
   * signed 64-bit ones and 0 for the unsigned ones), and a value that is
   * out of range saturates to the largest or the smallest value of the
   * target format.
   */
  emitFpToInt(insn, name) {
    const wide = name.startsWith('fctid');
    const unsigned = name.includes('u');
    // The value that is converted: rounded for the plain forms, cut off
    // toward zero for the "z" forms.
    const value = [
      ...O.global_get(32 + insn.FRB),
      name.endsWith('z') ? O.f64_trunc : O.f64_nearest,
    ];
    // A NaN has to become the "integer indefinite" value. For the signed
    // forms that value is the smallest one of the format, and clamping
    // the operand to it produces it: the comparison is false for a NaN,
    // so a NaN clamps to that value, and a value below the range
    // saturates to the same place. The unsigned forms want 0, which is
    // what the saturating conversion already produces for a NaN.
    const operand = unsigned
      ? value
      : (() => {
          const low = wide ? -9223372036854775808.0 : -2147483648.0;
          return [
            ...value,                    // the value ...
            O.f64_const(low),            // ... or the smallest one
            ...value, O.f64_const(low), O.f64_ge,
            O.select,
          ];
        })();
    const convert = wide
      ? (unsigned ? O.i64_trunc_sat_f64_u : O.i64_trunc_sat_f64_s)
      : (unsigned ? O.i32_trunc_sat_f64_u : O.i32_trunc_sat_f64_s);
    const out = [...operand, convert];
    // The 32-bit forms keep their result in the low 32 bits of the FPR.
    if (!wide) out.push(unsigned ? O.i64_extend_i32_u : O.i64_extend_i32_s);
    out.push(O.f64_reinterpret_i64, ...O.global_set(32 + insn.FRT));
    return out;
  },

  /**
   * frin / friz / frim / frip: round a floating-point value to an
   * integral value, keeping it in an FPR.
   *
   *   friz - round toward zero          (f64.trunc)
   *   frim - round toward minus infinity (f64.floor)
   *   frip - round toward plus infinity  (f64.ceil)
   *   frin - round to nearest, ties away from zero
   *
   * WebAssembly's f64.nearest breaks halfway cases to even, which is not
   * what frin does, so frin is built out of f64.trunc: the magnitude of
   * the fractional part decides whether the result moves away from zero.
   */
  emitFpRoundInt(insn, name) {
    const src = 32 + insn.FRB;
    if (name !== 'frin') {
      const op = { friz: O.f64_trunc, frip: O.f64_ceil, frim: O.f64_floor }[name];
      return [
        ...O.global_get(src), op, ...O.global_set(32 + insn.FRT),
      ];
    }
    // frin: round to nearest with ties away from zero. The magnitude of
    // the fractional part (exactly computed: the truncation of a double
    // and the double itself differ by an exactly representable amount)
    // decides whether the result moves away from zero by one.
    return [
      O.f64_const(1.0),                       // the step ...
      O.f64_const(0.0),                       // ... or no step at all
      ...O.global_get(src),                   // the value ...
      ...O.global_get(src), O.f64_trunc,      // ... minus its integer part
      O.f64_sub,                              // the fractional part
      O.f64_abs,                              // ... and its magnitude
      O.f64_const(0.5), O.f64_ge,             // at least a half?
      O.select,                               // the step
      ...O.global_get(src), O.f64_trunc, O.f64_abs, O.f64_add,
      ...O.global_get(src), O.f64_copysign,   // with the sign of the source
      ...O.global_set(32 + insn.FRT),
    ];
  },

  emitFpBin(insn, op, op32, srcA, srcB) {
    const a = [...O.global_get(32 + srcA)];
    const b = [...O.global_get(32 + srcB)];
    const out = insn.single
      ? [...a, O.f32_demote_f64, ...b, O.f32_demote_f64, op32, O.f64_promote_f32]
      : [...a, ...b, op];
    out.push(...O.global_set(32 + insn.FRT));
    return out;
  },

  /**
   * A-form fused multiply-add.
   *
   * The ISA defines the negated forms as the *completed* add/subtract with
   * the result negated, with the rounding happening before the negation:
   *   fmadd  : FRT <-  (FRA * FRC) + FRB
   *   fmsub  : FRT <-  (FRA * FRC) - FRB
   *   fnmadd : FRT <- -((FRA * FRC) + FRB)
   *   fnmsub : FRT <- -((FRA * FRC) - FRB)
   */
  emitFpFused(insn) {
    const single = insn.single;
    const negate = insn.name.startsWith('fnm');
    const subtract = insn.name.includes('msub');
    const a = [...O.global_get(32 + insn.FRA)];
    const c = [...O.global_get(32 + insn.FRC)];
    const b = [...O.global_get(32 + insn.FRB)];
    if (single) {
      // WebAssembly has no fused multiply-add, so the single-precision fused
      // forms are evaluated in f64 with f32-precision operands (the product
      // of two f32 values is exact in f64) and rounded once at the end.
      for (const o of [a, c, b]) o.push(O.f32_demote_f64, O.f64_promote_f32);
    }
    const out = [...a, ...c, O.f64_mul, ...b, subtract ? O.f64_sub : O.f64_add];
    if (single) out.push(O.f32_demote_f64, O.f64_promote_f32);
    if (negate) out.push(O.f64_neg);
    out.push(...O.global_set(32 + insn.FRT));
    return out;
  },

  /** fsel: FRT <- (FRA >= 0) ? FRC : FRB. A NaN FRA selects FRB. */
  emitFpSel(insn) {
    return [
      ...O.global_get(32 + insn.FRA), O.f64_const(0.0), O.f64_ge,
      O.if_(0x7c),
      ...O.global_get(32 + insn.FRC),
      O.else,
      ...O.global_get(32 + insn.FRB),
      O.end,
      ...O.global_set(32 + insn.FRT),
    ];
  },

  /** frsp: round the double in FRB to single precision (kept in FPR as double). */
  emitFpRound(insn) {
    return [
      ...O.global_get(32 + insn.FRB), O.f32_demote_f64, O.f64_promote_f32,
      ...O.global_set(32 + insn.FRT),
    ];
  },
  /**
   * fres: FRT <- 1/FRB (single-precision reciprocal estimate).
   *
   * The IBM AIX Assembler Language Reference specifies an estimate that is
   * "correct to a precision of one part in 256 of the reciprocal of FRB"
   * and states that "the value placed into FRT may vary between
   * implementations, and between different executions on the same
   * implementation" — the exact reciprocal is inside that bound, so it is
   * used here. The operand is rounded to single precision first, because
   * that is the precision the instruction works in.
   *
   * The documented special cases fall out of the division: -inf -> -0,
   * +-0 -> +-inf, +inf -> +0, NaN -> NaN.
   */
  emitFpRecip(insn) {
    const out = insn.single
      ? [
        ...O.f32_const(1.0), ...O.global_get(32 + insn.FRB), O.f32_demote_f64,
        O.f32_div, O.f64_promote_f32,
      ]
      : [...O.f64_const(1.0), ...O.global_get(32 + insn.FRB), O.f64_div];
    out.push(...O.global_set(32 + insn.FRT));
    return out;
  },
  /**
   * frsqrte: FRT <- 1/sqrt(FRB) (double-precision reciprocal square root
   * estimate).
   *
   * The AIX reference gives the same "may vary between implementations"
   * freedom with an error bound of one part in 32, so the exact value is
   * used. The special cases match the reference table: a negative operand
   * (and -inf) yields QNaN, +-0 yields +-inf and +inf yields +0 — all of
   * which follow from the square root and the division.
   */
  emitFpRsqrte(insn) {
    const out = [
      ...O.f64_const(1.0), ...O.global_get(32 + insn.FRB), O.f64_sqrt, O.f64_div,
    ];
    out.push(...O.global_set(32 + insn.FRT));
    return out;
  },

  emitFpCmp(insn) {
    // FL-form: CRFD lives in bits 23-25 of the RT field.
    const BF = (insn.CRFD ?? ((insn.FRT ?? 0) >>> 2)) & 7;
    const FRA = insn.FRA, FRB = insn.FRB;
    return [
      ...O.global_get(32 + FRA), ...O.global_get(32 + FRB), O.f64_lt, O.i32_const(3), O.i32_shl,
      ...O.global_get(32 + FRA), ...O.global_get(32 + FRB), O.f64_gt, O.i32_const(2), O.i32_shl, O.i32_or,
      ...O.global_get(32 + FRA), ...O.global_get(32 + FRB), O.f64_eq, O.i32_const(1), O.i32_shl, O.i32_or,
      // so = unordered (either operand is a NaN)
      ...O.global_get(32 + FRA), ...O.global_get(32 + FRA), O.f64_ne,
      ...O.global_get(32 + FRB), ...O.global_get(32 + FRB), O.f64_ne, O.i32_or, O.i32_or,
      ...this.lifter.crStoreFieldBits(BF),
    ];
  },

  emitFpLoad(insn, size) {
    const FRET = insn.FRT ?? insn.RT;
    const ea = (insn.RB !== undefined ? this.eaX(insn) : this.eaD(insn));
    const out = [...ea, ...O.local_set(L_T64)];
    // locked-prefix: update RA for -u forms AFTER ea is captured
    if (this._writebackRA(insn)) {
      out.push(...O.local_get(L_T64), ...O.global_set(insn.RA));
    }
    out.push(...this.mmioAddrCheck(), ...O.if_(0x7e));
    out.push(...O.local_get(L_T64), ...O.i32_const(size), ...O.call(this.lifter.imMMIO_LOAD));
    out.push(O.else);
    out.push(...this.gpuMmioAddrCheck(), ...O.if_(0x7e));
    out.push(...O.local_get(L_T64), ...O.i32_const(size), ...O.call(this.lifter.imGPU_MMIO_LOAD));
    out.push(O.else);
    out.push(...O.local_get(L_T64), ...this.lifter.addrMem());
    if (size === 8) {
      out.push(...O.i64_load(0, 0), ...O.local_set(L_T64), ...this.bswap64Seq(), O.local_get(L_T64)); // value in L_T64 for bswap64Seq
    } else {
      out.push(...O.i32_load(0, 0), ...O.local_set(L_T32), ...this.bswap32Seq(), O.local_get(L_T32), O.i64_extend_i32_u);
    }
    out.push(O.end); // flat-memory else
    out.push(O.end); // gpu-aperture else
    if (size === 8) out.push(O.f64_reinterpret_i64);
    else { out.push(O.i32_wrap_i64, O.f32_reinterpret_i32, O.f64_promote_f32); }
    out.push(...O.global_set(32 + FRET));
    return out;
  },

  emitFpStore(insn, size) {
    const FRS = insn.FRT ?? insn.RT;
    const ea = (insn.RB !== undefined ? this.eaX(insn) : this.eaD(insn));
    const out = [...ea, ...O.local_set(L_T64)];
    // locked-prefix: update RA for -u forms AFTER ea is captured
    if (this._writebackRA(insn)) {
      out.push(...O.local_get(L_T64), ...O.global_set(insn.RA));
    }
    if (size === 8) {
      out.push(...O.global_get(32 + FRS), O.i64_reinterpret_f64, ...O.local_set(L_T64B));
    } else {
      out.push(...O.global_get(32 + FRS), O.f32_demote_f64, O.i32_reinterpret_f32, ...O.local_set(L_T32), ...this.bswap32Seq(), O.local_get(L_T32), O.i64_extend_i32_u, ...O.local_set(L_T64B));
    }
    out.push(...this.mmioAddrCheck(), ...O.if_(T_VOID));
    out.push(...O.local_get(L_T64), ...O.local_get(L_T64B), ...O.i32_const(size), ...O.call(this.lifter.imMMIO_STORE));
    out.push(O.else);
    out.push(...this.gpuMmioAddrCheck(), ...O.if_(T_VOID));
    out.push(...O.local_get(L_T64), ...O.local_get(L_T64B), ...O.i32_const(size), ...O.call(this.lifter.imGPU_MMIO_STORE));
    out.push(O.else);
    out.push(...O.local_get(L_T64), ...this.lifter.addrMem());
    if (size === 8) {
      out.push(...O.local_get(L_T64B), ...O.local_set(L_T64), ...this.bswap64Seq(), O.local_get(L_T64), ...O.i64_store(0, 0));
    } else {
      out.push(...O.local_get(L_T64B), O.i32_wrap_i64, ...O.i32_store(0, 0));
    }
    out.push(O.end); // flat-memory else
    out.push(O.end); // gpu-aperture else
    return out;
  },
});

// ---------- module assembly & host harness ----------

export function recompileImage(arena, entry, opts = {}) {
  const vmxStubs = opts.vmxStubs ?? null;
  const lifter = new Lifter(discoverFragments(arena, entry, opts.hleCalls, opts.functionStarts, vmxStubs), { switchTables: opts.switchTables ?? null }, opts.hleCalls);
  const L = lifter;
  // Pre-assign wasm function indices: imports 0..6, store_ctx at 7, then one per fragment (sorted).
  const sorted = [...L.fragments.keys()].sort((a, b) => a - b);
  const fnIndex = new Map();
  // The two local helpers (store_ctx and mul_high) occupy the first two
  // local function slots; the fragments follow them.
  const localBase = L.b.imports.length + 2;
  sorted.forEach((addr, i) => fnIndex.set(addr, localBase + i));

  // Cut addresses: next fragment's start (or null) for fallthrough calls.
  const cutOf = new Map();
  for (const addr of sorted) cutOf.set(addr, L.fragments.get(addr).cutTo ?? null);

  // Two passes: create all function entries, then bodies.
  const funcIdx = new Map();
  for (const addr of sorted) {
    funcIdx.set(addr, L.b.addFunction(L.tyNone, [[1, 0x7f] /* blk */, [1, 0x7e] /* t64 */, [1, 0x7e] /* t64b */, [1, 0x7f] /* t32 */, [1, 0x7f] /* t32b */], []));
  }
  const codeBodies = [];
  for (const addr of sorted) {
    const frag = L.fragments.get(addr);
    L.stats.fragments = sorted.length;
    if (frag.vmxStub) {
      L.stats.vmxStubs++;
      codeBodies.push({ addr, ops: emitVmxStubOps(L, frag.vmxStub, O) });
      continue;
    }
    const fc = new FragmentCompiler(L, frag, cutOf.get(addr), fnIndex);
    codeBodies.push({ addr, ops: fc.emit(L.b) });
  }
  // Splice bodies in creation order (functions were created in sorted order),
  // with the two local helper bodies first (store_ctx and mul_high were
  // registered as the first local functions).
  codeBodies.sort((a, b) => fnIndex.get(a.addr) - fnIndex.get(b.addr));
  L.b.funcBodies = [[...buildStoreCtxOps(), O.end], [...buildMulHighOps(), O.end]];
  for (const { ops } of codeBodies) L.b.funcBodies.push([...flattenOps(ops), O.end]);

  // Exports: memory + one fn per fragment + the r3 GPR (the HLE host writes
  // return values back into it — JS cannot otherwise reach wasm globals).
  L.b.addExport('memory', 2, 0);
  L.b.addExport('r3', 3, 3); // export kind 3 = global, index 3 = r3
  // `cr` is exported too so callers (tests, debug UI) can inspect the
  // condition register after a run.
  L.b.addExport('cr', 3, G.CR);
  for (const addr of sorted) {
    L.b.addExport('fn_' + addr.toString(16), 0, fnIndex.get(addr));
  }

  const wasm = L.b.build();
  return { wasm, entry, stats: L.stats, functionStarts: sorted };
}

export class RecompExit extends Error {
  constructor(code) { super('guest exited with code ' + code); this.code = code; }
}
export class RecompUnimpl extends Error {
  constructor(addr, word) { super(`unimplemented instruction 0x${word.toString(16).padStart(8, '0')} at 0x${addr.toString(16)}`); this.addr = addr; }
}

export function makeImports({ onConsoleByte, onSc, onLog } = {}) {
  let consoleBuf = '';
  const createHleHost = () => globalThis.XenonHLE.createHleHost({
    onConsoleByte: onConsoleByte ?? ((ch) => {
      consoleBuf += String.fromCharCode(typeof ch === 'string' ? ch.charCodeAt(0) : ch);
    }),
    onLog,
  });
  const imports = {
    xenorecomp: {
      putc(ch) {
        if (onConsoleByte) onConsoleByte(ch);
        else consoleBuf += String.fromCharCode(ch);
      },
      exit(code) { throw new RecompExit(code | 0); },
      unimpl(addr, word) { throw new RecompUnimpl(Number(BigInt(addr) & 0x03ffffffn), word | 0); },
      icall(addr) {
        const target = Number(BigInt(addr) & 0x03ffffffn);
        const hle = imports.__hleCalls && imports.__hleCalls.get(target);
        if (hle) return imports.xenorecomp.hcall(hle.moduleId, hle.ordinal);
        const fn = imports.__exports && imports.__exports['fn_' + target.toString(16)];
        if (!fn) throw new RecompUnimpl(target, -2);
        fn();
        return imports.__exports && imports.__exports.r3 ? imports.__exports.r3.value : 0n;
      },
      hcall(moduleId, ordinal) {
        const host = (imports.__hleHost ??= createHleHost());
        const result = host.call(String(moduleId), Number(ordinal) & 0xffffffff);
        // propagate the return value into the guest's r3 (wasm globals are not
        // otherwise reachable from JS — the module exports r3)
        const exp = imports.__exports;
        if (exp && exp.r3) exp.r3.value = result;
        return result;
      },
      mmio_store(addr, value, size) {
        // Echo big-endian bytes before the exit door; the exit door halts the guest.
        const a = Number(BigInt(addr) & 0x03ffffffn);
        const sizeBytes = size | 0;
        const v = BigInt(value);
        const bytes = [];
        for (let i = 0; i < sizeBytes; i++) bytes.push(Number((v >> BigInt((sizeBytes - 1 - i) * 8)) & 0xffn));
        let echoLen = sizeBytes;
        if (a <= 0x00f00ffc && 0x00f00ffc < a + sizeBytes) echoLen = 0x00f00ffc - a;
        for (let i = 0; i < echoLen; i++) imports.xenorecomp.putc(bytes[i]);
        if (a <= 0x00f00ffc && 0x00f00ffc < a + sizeBytes) throw new RecompExit(0);
      },
      mmio_load(addr, size) { return 0n; },
      gpu_mmio_store(addr, value, size) {
        const a = Number(BigInt(addr) & 0x03ffffffn);
        const host = globalThis.XenonGpuHost;
        if (host && typeof host.mmioStore === 'function') return host.mmioStore(a, BigInt(value ?? 0n), size | 0);
        throw new Error(`GPU MMIO store at 0x${a.toString(16)} (register 0x${(((a - 0x00f02000) >>> 0) / 4).toString(16).padStart(4, '0')}) but no GPU host is attached — attach public/js/gpu/gpu_host.js (it sets globalThis.XenonGpuHost)`);
      },
      gpu_mmio_load(addr, size) {
        const a = Number(BigInt(addr) & 0x03ffffffn);
        const host = globalThis.XenonGpuHost;
        if (host && typeof host.mmioLoad === 'function') return BigInt(host.mmioLoad(a, size | 0));
        throw new Error(`GPU MMIO load at 0x${a.toString(16)} (register 0x${(((a - 0x00f02000) >>> 0) / 4).toString(16).padStart(4, '0')}) but no GPU host is attached — attach public/js/gpu/gpu_host.js (it sets globalThis.XenonGpuHost)`);
      },
      sc(addr) { if (onSc) onSc(Number(BigInt(addr) & 0x03ffffffn)); },
    },
  };
  imports.__consoleBuf = () => consoleBuf;
  imports.__attachMemory = (memory) => {
    // attach before any call happens; the HLE host snapshots GPRs per call
    const host = (imports.__hleHost ??= createHleHost());
    host.attachMemory(memory);
  };
  imports.__setHleCalls = (m) => { imports.__hleCalls = m; };
  return imports;
}

/**
 * @param {{arena: Uint8Array, entry: number, hleCalls?: Map, functionStarts?: number[], switchTables?: Map, vmxStubs?: Map}} built
 */
export async function runImage({ arena, entry, hleCalls, functionStarts, switchTables, vmxStubs }, { onConsole, onSc, onLog } = {}) {
  entry = entry & GUEST_MEM_MASK;
  const { wasm, stats } = recompileImage(arena, entry, { hleCalls, functionStarts, switchTables, vmxStubs });
  const imports = makeImports({ onConsoleByte: onConsole ? (b) => onConsole(String.fromCharCode(typeof b === 'string' ? b.charCodeAt(0) : b)) : undefined, onSc, onLog });
  if (hleCalls) imports.__setHleCalls(hleCalls);
  const { instance } = await WebAssembly.instantiate(wasm, imports);
  imports.__exports = instance.exports;
  imports.__attachMemory(instance.exports.memory);
  // Load the arena into wasm memory
  new Uint8Array(instance.exports.memory.buffer).set(arena);
  const t0 = performance.now();
  let exitCode = null;
  try {
    instance.exports['fn_' + entry.toString(16)]();
    exitCode = 0;
  } catch (e) {
    if (e instanceof RecompExit) exitCode = e.code;
    else throw e;
  }
  const elapsed = performance.now() - t0;
  return { exitCode, stats, elapsedMs: elapsed, exports: instance.exports, memory: instance.exports.memory };
}
