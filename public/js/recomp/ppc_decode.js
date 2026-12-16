/**
 * ppc_decode.js — PowerPC64 (big-endian) decoder for the web static
 * recompiler. Dependency-free. X-form/A-form opcode matching uses xenia's
 * masked base-opcode constants (BSD-3, xenia-canary).
 *
 * Returns { name, address, word, ...fields }. Unknown instructions get
 * { name: 'op<primary>' } and are rejected loudly by the lifter.
 */

/**
 * X-form (primary opcode 31).
 *
 * The extended opcodes follow the IBM AIX Assembler Language Reference,
 * Appendix F ("PowerPC instructions") and are cross-checked against QEMU's
 * decodetree (target/ppc/insn32.decode) and LLVM's PowerPC backend.
 *
 * The table stores the *ten bit* extended opcode field of the instruction
 * (word bits 1-10): for the arithmetic forms that field is OE<<9 | XO
 * (add is XO 266 with OE=0), and for the forms without an OE bit it is the
 * ISA's own ten bit number (lswi 597, stswi 725, sync 598, ...). The
 * "with update indexed" forms sit 32 above their plain counterpart
 * (lbzx 87 → lbzux 119, lwzx 23 → lwzux 55, stwx 151 → stwux 183, ...);
 * the AIX table lists lhzux as 331, which breaks that pattern — 311
 * (lhzx 279 + 32) is the encoding that matches the rest of the family and
 * the value the Linux kernel, LLVM and QEMU use.
 *
 * Four forms need a mask of their own:
 *   - sradi is an XS-form: its nine bit extended opcode lives in word bits
 *     2-10 and word bit 1 carries SH[5], so the opcode mask has to stop at
 *     bit 1 (0xfc0007fc) or every shift of 32 or more decodes as an
 *     unknown instruction.
 *   - stdcx. is XO 214 with Rc=1 (like stwcx., XO 150 with Rc=1), so its
 *     mask covers the Rc bit (0xfc0007ff).
 *   - mfcr (XO 19) and mtcrf (XO 144) are XFX forms: bit 20 tells them
 *     apart from mfocrf/mtocrf, which set it (binutils' XFXM macro puts
 *     the p4 flag in bit 20), so the mask covers bit 20 as well
 *     (0xfc1007fe).
 *   - dcbz (XO 1014) has no rT field (binutils' XRT_MASK), so its mask
 *     covers the whole rT field (0xffe007ff).
 */
const X31 = [
  [0x54000000, 0xfc0007fe, 'rlwinm'],
  [0x5c000000, 0xfc0007fe, 'rlwnm'],
  [0x7c000000, 0xfc0007fe, 'cmp'],
  [0x7c0004ac, 0xffffffff, 'sync'],
  [0x7c2004ac, 0xffffffff, 'lwsync'],
  [0x7c0006ac, 0xffffffff, 'eieio'],
  [0x7c000010, 0xfc0007fe, 'subfc'],
  [0x7c000014, 0xfc0007fe, 'addc'],
  [0x7c000012, 0xfc0007fe, 'mulhdu'],
  [0x7c000016, 0xfc0007fe, 'mulhwu'],
  [0x7c000026, 0xfc1007fe, 'mfcr'],
  [0x7c000028, 0xfc0007fe, 'lwarx'],
  // stwcx.: XO 150 with Rc=1 — the conditional store that completes a
  // load-and-reserve pair. Its mask covers bit 0 (Rc), which every other
  // X-form entry leaves out, so it cannot collide with them.
  [0x7c00012d, 0xfc0007ff, 'stwcx.'],
  [0x7c00002a, 0xfc0007fe, 'ldx'],
  [0x7c00002e, 0xfc0007fe, 'lwzx'],
  [0x7c000030, 0xfc0007fe, 'slw'],
  [0x7c000034, 0xfc0007fe, 'cntlzw'],
  [0x7c000036, 0xfc0007fe, 'sld'],
  [0x7c000038, 0xfc0007fe, 'and'],
  [0x7c000040, 0xfc0007fe, 'cmpl'],
  [0x7c000050, 0xfc0007fe, 'subf'],
  [0x7c00006a, 0xfc0007fe, 'ldux'],
  [0x7c00006c, 0xfc0007fe, 'dcbst'],
  [0x7c00006e, 0xfc0007fe, 'lwzux'],
  [0x7c000078, 0xfc0007fe, 'andc'],
  [0x7c000092, 0xfc0007fe, 'mulhd'],
  [0x7c000096, 0xfc0007fe, 'mulhw'],
  [0x7c0000a8, 0xfc0007fe, 'ldarx'],
  [0x7c0000ac, 0xfc0007fe, 'dcbf'],
  [0x7c0000ae, 0xfc0007fe, 'lbzx'],
  [0x7c0000d0, 0xfc0007fe, 'neg'],
  [0x7c0000ee, 0xfc0007fe, 'lbzux'],
  [0x7c000120, 0xfc1007fe, 'mtcrf'],
  [0x7c00026c, 0xfc0007fe, 'eciwx'],
  [0x7c0000f8, 0xfc0007fe, 'nor'],
  [0x7c000110, 0xfc0007fe, 'subfe'],
  [0x7c000114, 0xfc0007fe, 'adde'],
  [0x7c00012a, 0xfc0007fe, 'stdx'],
  [0x7c00012e, 0xfc0007fe, 'stwx'],
  [0x7c00016a, 0xfc0007fe, 'stdux'],
  [0x7c00016e, 0xfc0007fe, 'stwux'],
  [0x7c000190, 0xfc0007fe, 'subfze'],
  [0x7c000194, 0xfc0007fe, 'addze'],
  [0x7c0001ad, 0xfc0007ff, 'stdcx.'],
  [0x7c0001ae, 0xfc0007fe, 'stbx'],
  [0x7c0001d0, 0xfc0007fe, 'subfme'],
  [0x7c0001d2, 0xfc0007fe, 'mulld'],
  [0x7c0001d4, 0xfc0007fe, 'addme'],
  [0x7c0001d6, 0xfc0007fe, 'mullw'],
  [0x7c0001ec, 0xfc0007fe, 'dcbtst'],
  [0x7c0001ee, 0xfc0007fe, 'stbux'],
  [0x7c000214, 0xfc0007fe, 'add'],
  [0x7c00022c, 0xfc0007fe, 'dcbt'],
  [0x7c00022e, 0xfc0007fe, 'lhzx'],
  [0x7c000238, 0xfc0007fe, 'eqv'],
  [0x7c00026e, 0xfc0007fe, 'lhzux'],
  [0x7c000278, 0xfc0007fe, 'xor'],
  [0x7c0002a6, 0xfc0007fe, 'mfspr'],
  [0x7c000338, 0xfc0007fe, 'orc'],
  [0x7c0003b8, 0xfc0007fe, 'nand'],
  [0x7c0002aa, 0xfc0007fe, 'lwax'],
  [0x7c0002ae, 0xfc0007fe, 'lhax'],
  [0x7c0002ea, 0xfc0007fe, 'lwaux'],
  [0x7c0002ee, 0xfc0007fe, 'lhaux'],
  [0x7c00032e, 0xfc0007fe, 'sthx'],
  [0x7c00036e, 0xfc0007fe, 'sthux'],
  [0x7c000378, 0xfc0007fe, 'or'],
  [0x7c000392, 0xfc0007fe, 'divdu'],
  [0x7c000396, 0xfc0007fe, 'divwu'],
  [0x7c0003a6, 0xfc0007fe, 'mtspr'],
  [0x7c0003d2, 0xfc0007fe, 'divd'],
  [0x7c0003d6, 0xfc0007fe, 'divw'],
  [0x7c000400, 0xfc0007fe, 'mcrxr'],
  // sync and lwsync share the extended opcode 598; the L field in bits
  // 21-22 tells them apart (LLVM's XForm_24_sync puts L in bits 21-22:
  // sync is L=0 and lwsync is L=1).
  [0x7c0004ac, 0xfc6007fe, 'sync'],
  [0x7c2004ac, 0xfc6007fe, 'lwsync'],
  [0x7c00042e, 0xfc0007fe, 'lfsx'],
  [0x7c000430, 0xfc0007fe, 'srw'],
  [0x7c00046e, 0xfc0007fe, 'lfsux'],
  [0x7c0004ae, 0xfc0007fe, 'lfdx'],
  [0x7c0004ee, 0xfc0007fe, 'lfdux'],
  [0x7c00052e, 0xfc0007fe, 'stfsx'],
  [0x7c00056e, 0xfc0007fe, 'stfsux'],
  [0x7c0005ae, 0xfc0007fe, 'stfdx'],
  [0x7c0005ee, 0xfc0007fe, 'stfdux'],
  [0x7c000630, 0xfc0007fe, 'sraw'],
  [0x7c000670, 0xfc0007fe, 'srawi'],
  [0x7c000674, 0xfc0007fc, 'sradi'],
  [0x7c000734, 0xfc0007fe, 'extsh'],
  [0x7c000774, 0xfc0007fe, 'extsb'],
  [0x7c0007ac, 0xfc0007fe, 'icbi'],
  [0x7c0007ae, 0xfc0007fe, 'stfiwx'],
  [0x7c0007b4, 0xfc0007fe, 'extsw'],
  // dcbz: zero the cache block at the effective address. The instruction has
  // no rT field, so the mask covers it (binutils' XRT_MASK).
  [0x7c0007ec, 0xffe007ff, 'dcbz'],
];

/**
 * A-form floating point (primary opcode 59 = single precision, 63 = double).
 *
 *   31 29 26 | 25 21 | 20 16 | 15 11 | 10  6 |  5  1 | 0
 *      op    |  FRT  |  FRA  |  FRB  |  FRC  |  XO   |Rc
 *
 * The A-form extended opcode is only five bits wide (XO = bits 1-5), so the
 * match mask must NOT cover the FRC field (bits 10-6) — fused multiply-adds
 * and fsel take their third operand from there. Masking it away (as an
 * X-form mask does) makes every A-form instruction with a non-zero FRC
 * undecodable.
 */
const FP_A = [
  [0xec000024, 0xfc00003e, 'fdivs'],
  [0xec000028, 0xfc00003e, 'fsubs'],
  [0xec00002a, 0xfc00003e, 'fadds'],
  [0xec000030, 0xfc00003e, 'fres'],
  [0xec000032, 0xfc00003e, 'fmuls'],
  [0xec000038, 0xfc00003e, 'fmsubs'],
  [0xec00003a, 0xfc00003e, 'fmadds'],
  [0xec00003c, 0xfc00003e, 'fnmsubs'],
  [0xec00003e, 0xfc00003e, 'fnmadds'],
  [0xfc000024, 0xfc00003e, 'fdiv'],
  [0xfc000028, 0xfc00003e, 'fsub'],
  [0xfc00002a, 0xfc00003e, 'fadd'],
  [0xfc00002e, 0xfc00003e, 'fsel'],
  [0xfc000032, 0xfc00003e, 'fmul'],
  [0xfc000034, 0xfc00003e, 'frsqrte'],
  [0xfc000038, 0xfc00003e, 'fmsub'],
  [0xfc00003a, 0xfc00003e, 'fmadd'],
  [0xfc00003c, 0xfc00003e, 'fnmsub'],
  [0xfc00003e, 0xfc00003e, 'fnmadd'],
];

/**
 * X-form floating point (primary opcode 63 only).
 *
 *   31 29 26 | 25 21 | 20 16 | 15 11 | 10      1 | 0
 *      op    |  FRT  |  FRA  |  FRB  |   XO (10)  |Rc
 *
 * Here the extended opcode really is ten bits wide, so the mask covers
 * bits 1-10.
 */
const FP_X = [
  [0xfc000000, 0xfc0007fe, 'fcmpu'],
  // The floating-point rounding and conversion instructions. They all take
  // their source from the frB field and write their result to the frD
  // field, both of which are floating-point registers:
  //
  //   fctiw/fctiwz/fctiwu/fctiwuz  convert to an integer word
  //   fctid/fctidz/fctidu/fctiduz  convert to an integer doubleword
  //   fcfid/fcfidu                 convert from an integer doubleword
  //   frin/friz/frip/frim          round to an integral value
  //
  // The extended opcodes are the ones the IBM AIX Assembler Language
  // Reference and QEMU's insn32.decode agree on.
  [0xfc00001c, 0xfc0007fe, 'fctiw'],    // XO 14
  [0xfc00001e, 0xfc0007fe, 'fctiwz'],   // XO 15
  [0xfc00011c, 0xfc0007fe, 'fctiwu'],   // XO 142
  [0xfc00011e, 0xfc0007fe, 'fctiwuz'],  // XO 143
  [0xfc000310, 0xfc0007fe, 'frin'],     // XO 392
  [0xfc000350, 0xfc0007fe, 'friz'],     // XO 424
  [0xfc000390, 0xfc0007fe, 'frip'],     // XO 456
  [0xfc0003d0, 0xfc0007fe, 'frim'],     // XO 488
  [0xfc00065c, 0xfc0007fe, 'fctid'],    // XO 814
  [0xfc00065e, 0xfc0007fe, 'fctidz'],   // XO 815
  [0xfc00069c, 0xfc0007fe, 'fcfid'],    // XO 846
  [0xfc00075c, 0xfc0007fe, 'fctidu'],   // XO 942
  [0xfc00075e, 0xfc0007fe, 'fctiduz'],  // XO 943
  [0xfc00079c, 0xfc0007fe, 'fcfidu'],   // XO 974
  [0xfc000018, 0xfc0007fe, 'frsp'],
  [0xfc00002c, 0xfc0007fe, 'fsqrt'],
  [0xfc000040, 0xfc0007fe, 'fcmpo'],
  [0xfc000050, 0xfc0007fe, 'fneg'],
  [0xfc000090, 0xfc0007fe, 'fmr'],
  [0xfc000210, 0xfc0007fe, 'fabs'],
  [0xfc000110, 0xfc0007fe, 'fnabs'],
];

/** Single-precision (result rounded to f32) forms. */
const FP_SINGLE = new Set([
  'fadds', 'fsubs', 'fmuls', 'fdivs', 'fmadds', 'fmsubs', 'fnmadds', 'fnmsubs', 'fres',
]);

const X31_MAP = new Map(X31.map(([b, m, n]) => [(b & m) >>> 0, n]));
const X31_MASKS = X31.map(([b, m]) => [b >>> 0, m >>> 0]);
const FP_A_MAP = new Map(FP_A.map(([b, m, n]) => [(b & m) >>> 0, n]));
const FP_A_MASKS = FP_A.map(([b, m]) => [b >>> 0, m >>> 0]);
const FP_X_MAP = new Map(FP_X.map(([b, m, n]) => [(b & m) >>> 0, n]));
const FP_X_MASKS = FP_X.map(([b, m]) => [b >>> 0, m >>> 0]);

/**
 * The X-form floating-point instructions of the single-precision opcode
 * (59): fcfids and fcfidus, the integer-to-single conversions.
 */
const FP_X59 = [
  [0xec00069c, 0xfc0007fe, 'fcfids'],
  [0xec00079c, 0xfc0007fe, 'fcfidus'],
];
const FP_X59_MAP = new Map(FP_X59.map(([b, m, n]) => [(b & m) >>> 0, n]));
const FP_X59_MASKS = FP_X59.map(([b, m]) => [b >>> 0, m >>> 0]);

function matchMasked(word, masks, map) {
  for (const [base, mask] of masks) {
    if (((word & mask) >>> 0) === (base >>> 0)) return map.get((base >>> 0));
  }
  return null;
}

const ext = (v, bits) => {
  const m = 1 << (bits - 1);
  return (v ^ m) - m;
};

/**
 * Name a generic `bc` (primary opcode 16) from its BO/BI fields.
 *
 * The BO field follows the IBM AIX Assembler Language Reference and the
 * PowerPC ISA:
 *
 *   BO[4]  1 = the CR condition is not tested
 *   BO[3]  when the CR condition is tested: branch if the bit is 1 (0 = if 0)
 *   BO[2]  1 = the CTR is neither decremented nor tested
 *   BO[1]  when the CTR is tested: branch if it is 0 (0 = if it is not 0)
 *   BO[0]  1 = the CTR is not decremented
 *
 * The extended mnemonics only exist for a narrow set of encodings:
 * blt/bgt/beq/bso and bge/ble/bne/bns name the four CR0 condition bits,
 * bdnz/bdz name the two BO values that test the CTR alone, and `b` names an
 * unconditional branch. Everything else — a non-zero CR field, a combined
 * CR+CTR test, or a CTR test without a decrement — keeps the generic `bc`
 * name so that the lifter applies the canonical rules.
 */
function condName(BO, BI) {
  const crField = BI >> 2;   // CR field 0..7
  const crBit = BI & 3;      // 0 = LT, 1 = GT, 2 = EQ, 3 = SO
  if (BO & 0x10) {           // BO[4]: the CR condition is not tested
    if (BO & 0x04) return 'b';   // BO[2]: the CTR is not tested either
    if (BO & 0x01) return 'bc';  // BO[0]: no decrement — not the bdnz/bdz alias
    return (BO & 0x02) ? 'bdz' : 'bdnz';
  }
  if ((BO & 0x04) && crField === 0) {
    return (BO & 0x08)
      ? ['blt', 'bgt', 'beq', 'bso'][crBit]
      : ['bge', 'ble', 'bne', 'bns'][crBit];
  }
  return 'bc';
}

function dsOffset(word) {
  let v = (word >>> 2) & 0x3fff;
  if (v & 0x2000) v |= ~0x3fff;
  return v * 4;
}

function sprOf(word) {
  const f = (word >>> 11) & 0x3ff;
  return ((f & 0x1f) << 5) | (f >> 5);
}

/**
 * Decode one instruction word.
 * @param {number} word 32-bit big-endian instruction
 * @param {number} address guest address of the instruction
 */
export function decodeInstruction(word, address) {
  const op = (word >>> 26) & 0x3f;
  const a = (name, fields) => ({ name, address, word, ...fields });
  const RT = (word >>> 21) & 31, RA = (word >>> 16) & 31, RB = (word >>> 11) & 31;
  const SIMM = ext(word & 0xffff, 16);
  const UIMM = word & 0xffff;
  const Rc = word & 1, OE = (word >>> 10) & 1;

  switch (op) {
    case 7: return a('mulli', { RT, RA, SIMM });
    case 8: return a('subfic', { RT, RA, SIMM });
    case 10: return a('cmpli', { CRFD: (word >>> 23) & 7, L: (word >>> 21) & 1, RA, UIMM });
    case 11: return a('cmpi', { CRFD: (word >>> 23) & 7, L: (word >>> 21) & 1, RA, SIMM });
    case 12: return a('addic', { RT, RA, SIMM });
    case 13: return a('addic.', { RT, RA, SIMM });
    case 14: {
      if (RA === 0) return a(RT === 0 && SIMM === 0 ? 'nop' : 'li', { RT, RA, SIMM });
      return a('addi', { RT, RA, SIMM });
    }
    case 15: return a(RA === 0 ? 'lis' : 'addis', { RT, RA, SIMM });
    case 16: {
      const BO = (word >>> 21) & 31, BI = (word >>> 16) & 31;
      const BD = ext((word >>> 2) & 0x3fff, 14) << 2;
      const AA = (word >>> 1) & 1, LK = word & 1;
      // `bc 20,0,target,lk` is the branch-and-link form of an unconditional
      // branch — it behaves exactly like `bl`.
      const unconditional = (BO & 0x10) && (BO & 0x04);
      const nm = (LK && unconditional) ? 'bl' : condName(BO, BI);
      return a(nm, { BO, BI, BD, AA, LK, isBranch: true, isCall: !!LK,
        branchTarget: (AA ? BD : address + BD) >>> 0 });
    }
    case 17: return a('sc', { LEV: (word >>> 5) & 0x7f, ends: true });
    case 18: {
      const LI = ext((word >>> 2) & 0x00ffffff, 24) << 2;
      const AA = (word >>> 1) & 1, LK = word & 1;
      return a(LK ? 'bl' : 'b', { LI, AA, LK, isBranch: true, isCall: !!LK, ends: !LK,
        branchTarget: (AA ? LI : address + LI) >>> 0 });
    }
    case 19: {
      const BO = (word >>> 21) & 31, BI = (word >>> 16) & 31;
      const XO = (word >>> 1) & 0x3ff, LK = word & 1;
      if (XO === 50) return a('rfi', { BO, BI, XO, LK, ends: true });
      if (XO === 18) return a('rfid', { BO, BI, XO, LK, ends: true });
      if (XO === 150) return a('isync', { BO, BI, XO, LK });
      if (XO === 0) {
        // mcrf crfD, crfS — the XL form (opcode 19, XO 0): CR field crfS is
        // copied into CR field crfD (LLVM's XLForm_3 puts BF in bits 23-25
        // and BFA in bits 18-20).
        return a('mcrf', { BO, BI, XO, LK, CRFD: (word >>> 23) & 7, CRFS: (word >>> 18) & 7 });
      }
      // The condition-register logical instructions (opcode 19): they work
      // on single CR *bits*, not on fields. The three bit numbers live in
      // bits 21-25 (BT), 16-20 (BA) and 11-15 (BB) — LLVM's XLForm_1
      // puts CRD, CRA and CRB there.
      const CRLOGIC = {
        33: 'crnor', 129: 'crandc', 193: 'crxor', 225: 'crnand',
        257: 'crand', 289: 'creqv', 417: 'crorc', 449: 'cror',
      };
      if (CRLOGIC[XO]) {
        return a(CRLOGIC[XO], {
          XO, LK,
          BT: (word >>> 21) & 31,
          BA: (word >>> 16) & 31,
          BB: (word >>> 11) & 31,
        });
      }
      if (XO === 16 || XO === 528) {
        // BO=20 (0b10100) is the unconditional form (blr/bctr); any other
        // BO makes the branch conditional (bclr/bcctr).
        // XO=16 branches to the link register (blr/bclr/blrl), XO=528 to
        // the count register (bctr/bcctr/bctrl) — the "l" in bctrl/blrl
        // is the link, not the register.
        const unconditional = (BO & 0x10) && (BO & 0x04);
        let name;
        if (XO === 16) name = LK ? 'blrl' : (unconditional ? 'blr' : 'bclr');
        else name = LK ? 'bctrl' : (unconditional ? 'bctr' : 'bcctr');
        return a(name, { BO, BI, XO, LK, isBranch: true, isIndirect: true });
      }
      return a('xl_' + XO.toString(16), { BO, BI, XO, LK });
    }
    case 20: { // rlwimi
      const SH = (word >>> 11) & 31, MB = (word >>> 6) & 31, ME = (word >>> 1) & 31;
      return a('rlwimi', { RO: RT, RA, RS: RT, SH, MB, ME, Rc });
    }
    case 21: { // rlwinm (+ slwi/srwi aliases)
      const SH = (word >>> 11) & 31, MB = (word >>> 6) & 31, ME = (word >>> 1) & 31;
      let name = 'rlwinm';
      // The IBM AIX extended mnemonics:
      //   slwi RA,RS,n = rlwinm RA,RS,n,0,31-n
      //   srwi RA,RS,n = rlwinm RA,RS,32-n,n,31
      if (MB === 0 && ME === (31 - SH)) name = 'slwi';
      else if (ME === 31 && MB === (32 - SH)) name = 'srwi';
      return a(name, { RT, RA, RS: RT, SH, MB, ME, Rc });
    }
    case 23: { // rlwnm
      // The M-form layout: RS at bits 6-10, rA at 11-15, rB at 16-20,
      // MB at 21-25, ME at 26-30 (IBM AIX bit table, most significant bit
      // first). Opcode 22 is unused; rlwnm is opcode 23.
      const MB = (word >>> 6) & 31, ME = (word >>> 1) & 31;
      return a('rlwnm', { RT, RA, RB, RS: RT, MB, ME, Rc });
    }
    case 24: return a('ori', { RT, RA, UIMM });
    case 25: return a('oris', { RT, RA, UIMM });
    case 26: return a('xori', { RT, RA, UIMM });
    case 27: return a('xoris', { RT, RA, UIMM });
    case 28: return a('andi.', { RT, RA, UIMM });
    case 29: return a('andis.', { RT, RA, UIMM });
    case 30: { // MD / MDS forms: rldicl, rldicr, rldic, rldimi, rldcl, rldcr
      // The two forms share the opcode but not the layout:
      //   MD-form  (immediate shift)  XO = bits 2-4, bit 1 carries SH[5]
      //   MDS-form (register shift)   XO = bits 1-4, bit 1 carries XO[0]
      // The XO ranges do not overlap (MD: 0-3, MDS: 8-9), so bits 2-4 tell
      // the forms apart. Bit 1 must stay out of the MD-form's opcode —
      // masking it in (as an X-form mask would) makes every rotate with
      // SH >= 32 decode as the wrong instruction.
      const md = (word >>> 2) & 7;     // MD-form XO (bits 2-4)
      const mds = (word >>> 1) & 0xf;  // MDS-form XO (bits 1-4)
      const MDS_FORM = md === 4;       // MDS-form XOs are 8 and 9 -> bits 2-4 = 4
      let name;
      if (!MDS_FORM) {
        name = ['rldicl', 'rldicr', 'rldic', 'rldimi'][md] ?? ('rld_' + md.toString(16));
      } else {
        name = mds === 8 ? 'rldcl' : mds === 9 ? 'rldcr' : ('rld_' + md.toString(16));
      }
      // The 6-bit mask field sits at bits 5-10 in both forms: the IBM AIX
      // bit tables put it at bits 21-26 (most-significant bit first), so the
      // field's bit 0 lives in bit 5 and its bit 5 in bit 10. It is MB for
      // rldicl/rldic/rldimi/rldcl and ME for rldicr/rldcr.
      const MASK = (word >>> 5) & 0x3f;
      const usesME = name === 'rldicr' || name === 'rldcr';
      const fields = { RT, RA, RS: RT, MASK, Rc };
      if (MDS_FORM) {
        fields.RB = RB;                 // the shift amount comes from a register
      } else {
        // SH is 6 bits: SH[5] at bit 1, SH[4:0] at bits 11..15.
        fields.SH = (((word >>> 1) & 1) << 5) | ((word >>> 11) & 31);
      }
      if (usesME) fields.ME = MASK; else fields.MB = MASK;
      return a(name, fields);
    }
    case 31: {
      const name = matchMasked(word, X31_MASKS, X31_MAP);
      const base = { RT, RA, RB, XO: (word >>> 1) & 0x3ff, OE, Rc, CRFD: (word >>> 23) & 7 };
      if (name === 'cmp' || name === 'cmpl') {
        // X-form compare: CRFD = bits 23-25, L = bit 21 (not the OE bit).
        base.CRFD = (word >>> 23) & 7;
        base.L = (word >>> 21) & 1;
      }
      if (name === 'mfspr' || name === 'mtspr') base.SPR = sprOf(word);
      if (name === 'sradi') {
        // sradi is an XS-form: the destination is the rA field and the
        // source the rS field, and the six bit shift amount is split:
        // SH[4:0] sits in bits 11-15 (binutils' extract_sh6) while SH[5]
        // rides in bit 1 next to the extended opcode.
        base.RS = RT;
        base.SH = (((word >>> 1) & 1) << 5) | ((word >>> 11) & 31);
      }
      if (name === 'stfiwx') {
        // stfiwx stores the FPR named by the rT field (binutils' FRS).
        base.FRS = RT;
      }
      if (name === 'mtcrf') {
        // mtcrf's FXM mask selects the CR fields to update: bit i of FXM
        // selects CR field 7-i (binutils' XFXM macro puts FXM in bits
        // 12-19; QEMU's trans_MTCRF writes cpu_crf[7 - crn]).
        base.FXM = (word >>> 12) & 0xff;
      }
      return a(name ?? ('x31_' + ((word >>> 1) & 0x3ff).toString(16)), base);
    }
    // D-form load/store opcodes (IBM AIX Assembler Language Reference,
    // Appendix F). The 'u' forms update the base register.
    case 32: return a('lwz', { RT, RA, SIMM });
    case 33: return a('lwzu', { RT, RA, SIMM });
    case 34: return a('lbz', { RT, RA, SIMM });
    case 35: return a('lbzu', { RT, RA, SIMM });
    case 36: return a('stw', { RT, RA, SIMM });
    case 37: return a('stwu', { RT, RA, SIMM });
    case 38: return a('stb', { RT, RA, SIMM });
    case 39: return a('stbu', { RT, RA, SIMM });
    case 40: return a('lhz', { RT, RA, SIMM });
    case 41: return a('lhzu', { RT, RA, SIMM });
    case 42: return a('lha', { RT, RA, SIMM });
    case 43: return a('lhau', { RT, RA, SIMM });
    case 44: return a('sth', { RT, RA, SIMM });
    case 45: return a('sthu', { RT, RA, SIMM });
    case 46: return a('lmw', { RT, RA, SIMM });
    case 47: return a('stmw', { RT, RA, SIMM });
    case 48: return a('lfs', { RT, RA, SIMM });
    case 49: return a('lfsu', { RT, RA, SIMM });
    case 50: return a('lfd', { RT, RA, SIMM });
    case 51: return a('lfdu', { RT, RA, SIMM });
    case 52: return a('stfs', { RT, RA, SIMM });
    case 53: return a('stfsu', { RT, RA, SIMM });
    case 54: return a('stfd', { RT, RA, SIMM });
    case 55: return a('stfdu', { RT, RA, SIMM });
    case 58: {
      const XO = word & 3;
      if (XO === 2) return a('lwa', { RT, RA, SIMM: dsOffset(word) });
      if (XO === 0) return a('ld', { RT, RA, SIMM: dsOffset(word) });
      if (XO === 1) return a('ldu', { RT, RA, SIMM: dsOffset(word) });
      return a('ds58_' + XO, { RT, RA, SIMM: dsOffset(word) });
    }
    case 62: {
      const XO = word & 3;
      if (XO === 0) return a('std', { RT, RA, SIMM: dsOffset(word) });
      if (XO === 1) return a('stdu', { RT, RA, SIMM: dsOffset(word) });
      return a('ds62_' + XO, { RT, RA, SIMM: dsOffset(word) });
    }
    case 59: case 63: {
      // Opcode 63 hosts both A- and X-form FP instructions; their extended
      // opcode ranges do not overlap, so X-form is tried first.
      const name = op === 59
        ? (matchMasked(word, FP_X59_MASKS, FP_X59_MAP) ?? matchMasked(word, FP_A_MASKS, FP_A_MAP))
        : (matchMasked(word, FP_X_MASKS, FP_X_MAP) ?? matchMasked(word, FP_A_MASKS, FP_A_MAP));
      return a(name ?? ('f_' + ((word >>> 1) & 0x3ff).toString(16)), {
        FRT: RT,                // FRT / FD   — bits 21-25
        FRA: RA,                // FRA        — bits 16-20
        FRB: RB,                // FRB        — bits 11-15
        FRC: (word >>> 6) & 31, // FRC        — bits 10-6
        CRFD: (word >>> 23) & 7, // CRFD      — bits 23-25 (fcmpu/fcmpo only)
        XO: (word >>> 1) & 0x3ff,
        Rc,
        single: FP_SINGLE.has(name),
      });
    }
    default: return a('op' + op, { op });
  }
}

export const TERMINATORS = new Set(['b', 'blr', 'blrl', 'bclr', 'bctr', 'bcctr', 'bctrl', 'rfi', 'rfid', 'sc']);
export const BRANCH_OPS = new Set([
  'b', 'bl', 'bc', 'beq', 'bne', 'blt', 'bgt', 'bge', 'ble', 'bso', 'bns', 'bdz', 'bdnz',
  'blr', 'blrl', 'bclr', 'bctr', 'bctrl', 'bcctr',
]);
