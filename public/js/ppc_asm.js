/**
 * ppc_asm.js — a tiny two-pass assembler for a big-endian 64-bit PowerPC
 * (Xenon "PPC64") subset, sufficient to author built-in demo programs and
 * unit-test payloads. Not a full toolchain: no relocations, no macros, no
 * vector unit. Scalar and A-form floating point are covered.
 *
 * Supported syntax:
 *   label:                      (own line, or "label: instr ...")
 *   addi r3, r4, 5              register numbers are r0..r31
 *   li r3, 0x1234 / lis r3, -1
 *   lis r3, sym@ha ; addi r3, r3, sym@l
 *   b label / bl label / beq label / bne / blt / bgt / bge / ble / bdnz / blr
 *   .org 0x10000                set location counter (gap filled with zeros)
 *   .byte 1, 2, 'A'
 *   .ascii "text\n"
 *   .asciiz "text\n"            NUL terminated
 *   .word 0xDEADBEEF            4 bytes, big-endian
 *   .dword 0x1122334455667788   8 bytes, big-endian
 *   .space 24                   reserve zeroed bytes
 *   lfd f1, 0(r3) / stfd f1, 8(r3)     double-precision load/store
 *   fadd f1, f2, f3 / fmul f1, f2, f3   A-form float arithmetic
 *   fmadd f1, f2, f3, f4 / fsel f1, f2, f3, f4
 *   fcmpu crf, f1, f2 / frsp f1, f2     float compare / round to single
 *   fctiw f1, f2 / fcfid f1, f2         float<->integer conversions
 *   frin f1, f2 / friz f1, f2           round to an integral value
 *   rldicl r1, r2, 16, 8 / rldicr r1, r2, 0, 31   64-bit rotate and mask
 *   # comment     (also // and ;)
 *
 * Assembled bytes are exactly what a big-endian Xenon would fetch.
 */

const REG_NAMES = { lr: 8, ctr: 9, xer: 1, cr: 0 };

function parseRegister(token) {
  const m = /^r([0-9]|[12][0-9]|3[01])$/.exec(token);
  if (m) return Number(m[1]);
  if (token in REG_NAMES) return REG_NAMES[token];
  throw new Error(`bad register: '${token}' (expected r0..r31, lr, ctr)`);
}

function parseFpRegister(token) {
  const m = /^f([0-9]|[12][0-9]|3[01])$/.exec(token);
  if (m) return Number(m[1]);
  throw new Error(`bad FP register: '${token}' (expected f0..f31)`);
}

/**
 * The register number of an already parsed floating-point operand.
 *
 * The FP instructions name their operands `f0`..`f31`, and a parsed FP
 * operand carries that number in `fp`; a general-purpose register is a
 * plain number instead. Mixing the two up is worth reporting: `fcfid`
 * takes its source from an FPR (the IBM AIX Assembler Language Reference
 * spells it "fcfid FRT,FRB"), so `fcfid f1, r2` is a mistake, not a
 * synonym.
 */
function fpReg(operand) {
  if (operand === null || typeof operand !== 'object' || typeof operand.fp !== 'number') {
    throw new Error('expected a floating-point register (f0..f31)');
  }
  return operand.fp;
}

/**
 * A condition-register *field* — cr0 .. cr7 — as the IBM AIX Assembler
 * Language Reference spells it. The field number selects one of the eight
 * four-bit fields of the CR (field n occupies bits 28-4n to 31-4n); it is
 * not a GPR, so it is parsed separately from parseRegister().
 */
function parseCrField(token) {
  const m = /^cr([0-7])$/.exec(token);
  if (m) return Number(m[1]);
  throw new Error(`bad CR field: '${token}' (expected cr0..cr7)`);
}

/**
 * The mnemonics that take one or more condition-register fields as
 * operands. Only these accept the `cr0`..`cr7` spelling, so a symbol that
 * happens to be called `cr3` still resolves elsewhere.
 */
const CR_FIELD_MNEMONICS = new Set([
  'mcrf', 'mcrxr', 'mfocrf', 'mtocrf',
  'fcmpu', 'fcmpo',
  'cmpw', 'cmpd', 'cmplw', 'cmpld',
  'cmpwi', 'cmpdi', 'cmplwi', 'cmpldi',
]);

function parseImmediate(token, symbols) {
  if (/^-?0x[0-9a-fA-F]+$/.test(token)) return parseInt(token, 16);
  if (/^-?\d+$/.test(token)) return parseInt(token, 10);
  const sym = /^([A-Za-z_.$][\w.$]*)(@ha|@h|@l)?$/.exec(token);
  if (!sym) throw new Error(`bad immediate: '${token}'`);
  if (!(sym[1] in symbols)) throw new Error(`unknown symbol '${sym[1]}'`);
  const value = symbols[sym[1]];
  switch (sym[2] || '@l') {
    case '@h': return (value >>> 16) & 0xffff;
    case '@ha': return ((value + 0x8000) >>> 16) & 0xffff;
    case '@l': return value & 0xffff;
    default: throw new Error(`bad relocation '${sym[2]}'`);
  }
}

function parseBranchTarget(token, symbols) {
  if (!(token in symbols)) throw new Error(`unknown label '${token}'`);
  return symbols[token];
}

const swapSpr = (spr) => ((spr & 0x1f) << 5) | ((spr >> 5) & 0x1f);

function buildEncoders() {
  const enc = {};
  // li/lis are aliases for addi/addis with r0.
  enc.li = ([rt, imm]) => (rt << 21) | (parseImm16(imm) & 0xffff) | (14 << 26);
  enc.lis = ([rt, imm]) => (rt << 21) | (parseImm16(imm) & 0xffff) | (15 << 26);
  enc.addi = ([rt, ra, imm]) => (14 << 26) | (rt << 21) | (ra << 16) | (imm & 0xffff);
  enc.addis = ([rt, ra, imm]) => (15 << 26) | (rt << 21) | (ra << 16) | (imm & 0xffff);
  enc.addic = ([rt, ra, imm]) => (12 << 26) | (rt << 21) | (ra << 16) | (imm & 0xffff);
  enc.subfic = ([rt, ra, imm]) => (8 << 26) | (rt << 21) | (ra << 16) | (imm & 0xffff);
  enc.ori = ([ra, rs, imm]) => (24 << 26) | (rs << 21) | (ra << 16) | (imm & 0xffff);
  enc.oris = ([ra, rs, imm]) => (25 << 26) | (rs << 21) | (ra << 16) | (imm & 0xffff);
  enc.xori = ([ra, rs, imm]) => (26 << 26) | (rs << 21) | (ra << 16) | (imm & 0xffff);
  enc.xoris = ([ra, rs, imm]) => (27 << 26) | (rs << 21) | (ra << 16) | (imm & 0xffff);
  enc.andi = ([ra, rs, imm]) => (28 << 26) | (rs << 21) | (ra << 16) | (imm & 0xffff);
  enc.andis = ([ra, rs, imm]) => (29 << 26) | (rs << 21) | (ra << 16) | (imm & 0xffff);
  // andi./andis. are the record spellings of the same encodings: the
  // D-form logical instructions have no Rc bit, so the hardware always
  // updates CR0 for opcodes 28 and 29 (QEMU's decode names them ANDI_
  // and ANDIS_ and its do_addi_ calls gen_set_Rc0 unconditionally).
  enc['andi.'] = enc.andi;
  enc['andis.'] = enc.andis;
  // Arithmetic X-form: destination RT at field0.
  const x = (xo) => ([rs, ra, rb = 0]) =>
    (31 << 26) | (rs << 21) | (ra << 16) | (rb << 11) | (xo << 1);
  // The two-operand forms (addze/addme/subfze/subfme) have no rB field.
  const x2 = (xo) => ([rt, ra]) => (31 << 26) | (rt << 21) | (ra << 16) | (xo << 1);
  enc.add = x(266); enc.subf = x(40); enc.mullw = x(235);
  // The carry family: addc/adde/subfc/subfe take an rB, the "zero" and
  // "minus one" variants do not (binutils' XO(31,...) forms).
  enc.addc = x(10); enc.adde = x(138);
  enc.subfc = x(8); enc.subfe = x(136);
  enc.addze = x2(202); enc.addme = x2(234);
  enc.subfze = x2(200); enc.subfme = x2(232);
  enc.divw = x(491); enc.divwu = x(459);
  // Logical X-form: destination RA at field1; sources RS (field0) and RB.
  const xlogic = (xo) => ([ra, rs, rb = 0]) =>
    (31 << 26) | (rs << 21) | (ra << 16) | (rb << 11) | (xo << 1);
  enc.xor = xlogic(316); enc.and = xlogic(28); enc.or = xlogic(444); enc.nor = xlogic(124);
  enc.andc = xlogic(60); enc.eqv = xlogic(284);
  enc.orc = xlogic(412); enc.nand = xlogic(476);
  // not rA,rS = nor rA,rS,rS
  enc.not = ([ra, rs]) => xlogic(124)([ra, rs, rs]);
  // The shift family writes into the rA field and reads its source from
  // the rS field, like the logical family (binutils' {RA, RS, RB} operand
  // lists; LLVM's XForm_6r).
  enc.slw = xlogic(24); enc.srw = xlogic(536); enc.sraw = xlogic(792); enc.sld = xlogic(27);
  // srawi rA,rS,SH — the shift amount sits in the rB field.
  enc.srawi = ([ra, rs, sh]) => (31 << 26) | (rs << 21) | (ra << 16) | ((sh & 31) << 11) | (824 << 1);
  // The count and extend families: rA = f(rS).
  enc.cntlzw = ([ra, rs]) => (31 << 26) | (rs << 21) | (ra << 16) | (26 << 1);
  enc.extsb = ([ra, rs]) => (31 << 26) | (rs << 21) | (ra << 16) | (954 << 1);
  enc.extsh = ([ra, rs]) => (31 << 26) | (rs << 21) | (ra << 16) | (922 << 1);
  enc.extsw = ([ra, rs]) => (31 << 26) | (rs << 21) | (ra << 16) | (986 << 1);
  // sradi is an XS-form: the nine bit extended opcode lives in bits 2-10,
  // SH[4:0] in bits 11-15 and SH[5] in bit 1.
  enc.sradi = ([ra, rs, sh]) =>
    (31 << 26) | (rs << 21) | (ra << 16) | ((sh & 31) << 11) | (413 << 2) | (((sh >> 5) & 1) << 1);
  // The multiply and divide family (the destination is the rT field).
  enc.mulhd = x(73); enc.mulhdu = x(9);
  enc.mulhw = x(75); enc.mulhwu = x(11);
  enc.mulld = x(233);
  enc.divd = x(489); enc.divdu = x(457);
  // neg is an arithmetic instruction: the destination is the rT field.
  enc.neg = ([rt, ra]) => (31 << 26) | (rt << 21) | (ra << 16) | (104 << 1);
  // mr rA,rS = or rA,rS,rS — a logical instruction, so the destination
  // goes into the rA field.
  enc.mr = ([rd, rs]) => (31 << 26) | (rs << 21) | (rd << 16) | (rs << 11) | (444 << 1);
  // The condition-register family.
  //   mfcr rT        — copy the CR into rT (XFX form, XO 19, bit 20 clear).
  //   mtcrf fxm,rS   — copy the CR fields selected by fxm out of rS.
  //   mcrf crfD,crfS — copy CR field crfS into CR field crfD (XL form).
  //   mcrxr bf       — move the XER summary bits into CR field bf.
  enc.mfcr = ([rt]) => (31 << 26) | (rt << 21) | (19 << 1);
  enc.mtcrf = ([fxm, rs]) => (31 << 26) | (rs << 21) | ((fxm & 0xff) << 12) | (144 << 1);
  enc.mcrf = ([crfd, crfs]) => (19 << 26) | ((crfd & 7) << 23) | ((crfs & 7) << 18);
  enc.mcrxr = ([bf]) => (31 << 26) | ((bf & 7) << 23) | (512 << 1);
  // The condition-register logical instructions (opcode 19) work on
  // single CR bits: BT in bits 21-25, BA in 16-20 and BB in 11-15.
  const crLogic = (xo) => ([bt, ba, bb]) =>
    (19 << 26) | ((bt & 31) << 21) | ((ba & 31) << 16) | ((bb & 31) << 11) | (xo << 1);
  enc.crnor = crLogic(33); enc.crandc = crLogic(129);
  enc.crxor = crLogic(193); enc.crnand = crLogic(225);
  enc.crand = crLogic(257); enc.creqv = crLogic(289);
  enc.crorc = crLogic(417); enc.cror = crLogic(449);
  // dcbz has no rT field; eciwx stores a GPR to the external control
  // interface.
  enc.dcbz = ([ra, rb]) => (31 << 26) | (ra << 16) | (rb << 11) | (1014 << 1);
  enc.eciwx = ([rt, ra, rb]) => (31 << 26) | (rt << 21) | (ra << 16) | (rb << 11) | (310 << 1);
  enc.nop = () => (24 << 26); // ori r0, r0, 0
  // sync (L=0) and lwsync (L=1): the L field lives in bits 21-22.
  enc.sync = () => (31 << 26) | (598 << 1);
  enc.lwsync = () => (31 << 26) | (598 << 1) | (1 << 21);
  enc.mulli = ([rt, ra, imm]) => (7 << 26) | (rt << 21) | (ra << 16) | (imm & 0xffff);
  // Loads / stores. The D-form opcodes follow the IBM AIX Assembler
  // Language Reference (Appendix F): lwz 32, lwzu 33, lbz 34, lbzu 35,
  // stw 36, stwu 37, stb 38, stbu 39, lhz 40, lhzu 41, lha 42, lhau 43,
  // sth 44, sthu 45, lmw 46, stmw 47.
  const dForm = (op) => ([rt, ra, d]) => (op << 26) | (rt << 21) | (ra << 16) | (d & 0xffff);
  enc.lwz = dForm(32); enc.lwzu = dForm(33);
  enc.lbz = dForm(34); enc.lbzu = dForm(35);
  enc.stw = dForm(36); enc.stwu = dForm(37);
  enc.stb = dForm(38); enc.stbu = dForm(39);
  enc.lhz = dForm(40); enc.lhzu = dForm(41);
  enc.lha = dForm(42); enc.lhau = dForm(43);
  enc.sth = dForm(44); enc.sthu = dForm(45);
  enc.lmw = dForm(46); enc.stmw = dForm(47);
  // DS-form (ld/lwa/std): displacement is a signed 16-bit ds<<2.
  const ds = (op, xo) => ([rt, ra, d]) =>
    (op << 26) | (rt << 21) | (ra << 16) | (((d >> 2) & 0x3fff) << 2) | xo;
  enc.ld = ds(58, 0);
  enc.ldu = ds(58, 1);
  enc.lwa = ds(58, 2);
  enc.std = ([rs, ra, d]) => (62 << 26) | (rs << 21) | (ra << 16) | (((d >> 2) & 0x3fff) << 2);
  enc.stdu = ([rs, ra, d]) => (62 << 26) | (rs << 21) | (ra << 16) | (((d >> 2) & 0x3fff) << 2) | 1;
  // FP loads/stores, D-form (fpr = {fp:n} sentinel — see resolveInstructionOperands).
  const dFormFp = (op) => ([frt, ra, d]) => (op << 26) | (fpReg(frt) << 21) | (ra << 16) | (d & 0xffff);
  enc.lfd = dFormFp(50); enc.lfdu = dFormFp(51);
  enc.lfs = dFormFp(48); enc.lfsu = dFormFp(49);
  enc.stfd = dFormFp(54); enc.stfdu = dFormFp(55);
  enc.stfs = dFormFp(52); enc.stfsu = dFormFp(53);
  // FP A-form: FRT 21-25, FRA 20-16, FRB 15-11, FRC 10-6, XO 5-1.
  // Operand order follows the IBM AIX assembler syntax:
  //   fadd fd,fa,fb      FRT <- FRA op FRB   (FRC reserved)
  //   fmul fd,fa,fc      FRT <- FRA * FRC   (FRB reserved)
  //   fmadd fd,fa,fc,fb  FRT <- (FRA * FRC) +/- FRB
  const fpAB = (op, xo) => ([frt, fra, frb]) =>
    (op << 26) | (fpReg(frt) << 21) | (fpReg(fra) << 16) | (fpReg(frb) << 11) | (xo << 1);
  const fpAC = (op, xo) => ([frt, fra, frc]) =>
    (op << 26) | (fpReg(frt) << 21) | (fpReg(fra) << 16) | (fpReg(frc) << 6) | (xo << 1);
  const fpACB = (op, xo) => ([frt, fra, frc, frb]) =>
    (op << 26) | (fpReg(frt) << 21) | (fpReg(fra) << 16) | (fpReg(frb) << 11) |
    (fpReg(frc) << 6) | (xo << 1);
  enc.fadd = fpAB(63, 21); enc.fadds = fpAB(59, 21);
  enc.fsub = fpAB(63, 20); enc.fsubs = fpAB(59, 20);
  enc.fdiv = fpAB(63, 18); enc.fdivs = fpAB(59, 18);
  enc.fmul = fpAC(63, 25); enc.fmuls = fpAC(59, 25);
  enc.fmadd = fpACB(63, 29); enc.fmadds = fpACB(59, 29);
  enc.fmsub = fpACB(63, 28); enc.fmsubs = fpACB(59, 28);
  enc.fnmadd = fpACB(63, 31); enc.fnmadds = fpACB(59, 31);
  enc.fnmsub = fpACB(63, 30); enc.fnmsubs = fpACB(59, 30);
  enc.fsel = fpACB(63, 23);
  // FP X-form: FRT 21-25, FRB 11-15 (source), XO 10-1.
  const fpX = (xo) => ([frt, frb]) =>
    (63 << 26) | (fpReg(frt) << 21) | (fpReg(frb) << 11) | (xo << 1);
  enc.fmr = fpX(72); enc.fneg = fpX(40); enc.fabs = fpX(264); enc.fnabs = fpX(136);
  enc.frsp = fpX(12); enc.fsqrt = fpX(22);
  // FP conversions and rounding (X-form). Both operands are floating-point
  // registers: the IBM AIX Assembler Language Reference spells them
  // "fctiw FRT,FRB" and "fcfid FRT,FRB", and the source register is the
  // frB field (bits 11-15) with the frA field (bits 16-20) reserved.
  //   fctiw/fctiwz   convert to a 32-bit signed integer
  //   fctiwu/fctiwuz the unsigned 32-bit forms
  //   fctid/fctidz   convert to a 64-bit signed integer
  //   fctidu/fctiduz the unsigned 64-bit forms
  //   fcfid/fcfidu   convert a 64-bit integer to a double
  //   fcfids/fcfidus the single-precision forms of those
  //   frin/friz/frip/frim  round to an integral value
  enc.fctiw = fpX(14); enc.fctiwz = fpX(15);
  enc.fctiwu = fpX(142); enc.fctiwuz = fpX(143);
  enc.fctid = fpX(814); enc.fctidz = fpX(815);
  enc.fctidu = fpX(942); enc.fctiduz = fpX(943);
  enc.fcfid = fpX(846); enc.fcfidu = fpX(974);
  enc.frin = fpX(392); enc.friz = fpX(424);
  enc.frip = fpX(456); enc.frim = fpX(488);
  // The single-precision opcode (59) carries fcfids and fcfidus.
  const fpX59 = (xo) => ([frt, frb]) =>
    (59 << 26) | (fpReg(frt) << 21) | (fpReg(frb) << 11) | (xo << 1);
  enc.fcfids = fpX59(846); enc.fcfidus = fpX59(974);
  // Reciprocal estimates (A-form, FRB only):
  //   fres frt,frb   (opcode 59, XO 24) single-precision 1/frb
  //   frsqrte frt,frb (opcode 63, XO 26) double-precision 1/sqrt(frb)
  const fpRecip = (op, xo) => ([frt, frb]) =>
    (op << 26) | (fpReg(frt) << 21) | (fpReg(frb) << 11) | (xo << 1);
  enc.fres = fpRecip(59, 24); enc.frsqrte = fpRecip(63, 26);
  // FP compare: CRFD 23-25, FRA 16-20, FRB 11-15.
  const fpCmp = (xo) => ([crfd, fra, frb]) =>
    (63 << 26) | ((crfd & 7) << 23) | (fpReg(fra) << 16) | (fpReg(frb) << 11) | (xo << 1);
  enc.fcmpu = fpCmp(0); enc.fcmpo = fpCmp(32);
  // Compares. cr field defaults to 0.
  // X-form compares (opcode 31): CRFD 23-25, L 21, RA 16-20, RB 11-15, XO 1-10.
  // XO 0 = cmp, XO 32 = cmpl; L 0 = 32-bit compare, L 1 = 64-bit compare.
  const cmpReg = (xo, l) => ([ra, rb, crf = 0]) =>
    (31 << 26) | ((crf & 7) << 23) | (l << 21) | (ra << 16) | (rb << 11) | (xo << 1);
  enc.cmpw = ([ra, rb, crf = 0]) => cmpReg(0, 0)([ra, rb, crf]);
  enc.cmplw = ([ra, rb, crf = 0]) => cmpReg(32, 0)([ra, rb, crf]);
  enc.cmpd = ([ra, rb, crf = 0]) => cmpReg(0, 1)([ra, rb, crf]);
  enc.cmpld = ([ra, rb, crf = 0]) => cmpReg(32, 1)([ra, rb, crf]);
  enc.cmpi = ([ra, simm, crf = 0]) => (11 << 26) | ((crf << 2) << 21) | (ra << 16) | (simm & 0xffff);
  enc.cmpwi = ([ra, simm, crf = 0]) => enc.cmpi([ra, simm, crf]);
  enc.cmplwi = ([ra, uimm, crf = 0]) => (10 << 26) | ((crf << 2) << 21) | (ra << 16) | (uimm & 0xffff);
  enc.cmpdi = ([ra, simm, crf = 0]) => (11 << 26) | (((crf << 2) | 1) << 21) | (ra << 16) | (simm & 0xffff);
  enc.cmpldi = ([ra, uimm, crf = 0]) => (10 << 26) | (((crf << 2) | 1) << 21) | (ra << 16) | (uimm & 0xffff);
  // SPRs: mtspr takes the SPR number, not the swapped encoding.
  enc.mtspr = ([spr, rt]) => (31 << 26) | (rt << 21) | (swapSpr(spr) << 11) | (467 << 1);
  enc.mfspr = ([rt, spr]) => (31 << 26) | (rt << 21) | (swapSpr(spr) << 11) | (339 << 1);
  enc.mtlr = ([rt]) => enc.mtspr([REG_NAMES.lr, rt]);
  enc.mtctr = ([rt]) => enc.mtspr([REG_NAMES.ctr, rt]);
  enc.mfctr = ([rt]) => enc.mfspr([rt, REG_NAMES.ctr]);
  enc.mflr = ([rt]) => enc.mfspr([rt, REG_NAMES.lr]);
  enc.mtxer = ([rt]) => enc.mtspr([REG_NAMES.xer, rt]);
  // Calls. blr = bclr with BO=0b10100, BI=0, LK=0.
  // The register-indirect branches take an explicit BO/BI pair; BO=20
  // (0b10100) is the unconditional form used by blr/bctr, and the linked
  // forms add LK=1.
  const bcReg = (xo, lk = 0) => (args = []) => {
    const bo = args.length >= 2 ? (args[0] & 31) : 20;
    const bi = args.length >= 2 ? (args[1] & 31) : 0;
    return (19 << 26) | (bo << 21) | (bi << 16) | (xo << 1) | lk;
  };
  enc.blr = bcReg(16);
  enc.blrl = bcReg(16, 1);
  enc.bclr = bcReg(16);
  // bcctr with BO=0b10100, BI=0, XO=528.
  enc.bctr = bcReg(528);
  enc.bctrl = bcReg(528, 1);
  enc.bcctr = bcReg(528);
  // 32-bit rotate/mask: MB,ME are 5-bit fields.
  enc.rlwinm = ([ra, rs, sh, mb, me]) => (21 << 26) | (rs << 21) | (ra << 16) | ((sh & 31) << 11) | ((mb & 31) << 6) | ((me & 31) << 1);
  // rlwimi/rlwnm share the M-form field layout: RS 6-10, rA 11-15,
  // SH/rB 16-20, MB 21-25, ME 26-30, Rc 31.
  enc.rlwimi = ([ra, rs, sh, mb, me]) => (20 << 26) | (rs << 21) | (ra << 16) | ((sh & 31) << 11) | ((mb & 31) << 6) | ((me & 31) << 1);
  enc.rlwnm = ([ra, rs, rb, mb, me]) => (23 << 26) | (rs << 21) | (ra << 16) | (rb << 11) | ((mb & 31) << 6) | ((me & 31) << 1);
  enc.slwi = ([ra, rs, sh]) => enc.rlwinm([ra, rs, sh, 0, 31 - sh]);
  // srwi RA,RS,n = rlwinm RA,RS,32-n,n,31 (IBM AIX extended mnemonics):
  // rotate right by n and keep the low 32-n bits.
  enc.srwi = ([ra, rs, sh]) => enc.rlwinm([ra, rs, (32 - sh) & 31, sh & 31, 31]);
  // 64-bit rotate-and-mask, MD-form (opcode 30): the extended opcode is the
  // 3-bit field in bits 2-4 and bit 1 carries SH[5].
  //   rldicl rd,rs,sh,mb : rd = rotl(rs,sh) & mask(mb..63)
  //   rldicr rd,rs,sh,me : rd = rotl(rs,sh) & mask(0..me)
  //   rldic  rd,rs,sh,mb : rd = rotl(rs,sh) & mask(mb..63-sh)
  //   rldimi rd,rs,sh,mb : rd ^= rotl(rs,sh) & mask(mb..63-sh)
  const rldMD = (xo) => ([rd, rs, sh, mask]) =>
    (30 << 26) | (rs << 21) | (rd << 16) | ((sh & 31) << 11) | ((mask & 0x3f) << 5) |
    (xo << 2) | (((sh >> 5) & 1) << 1);
  enc.rldicl = rldMD(0); enc.rldicr = rldMD(1); enc.rldic = rldMD(2); enc.rldimi = rldMD(3);
  // 64-bit rotate-and-mask, MDS-form (opcode 30): the extended opcode is the
  // 4-bit field in bits 1-4 and bits 11-15 hold the shift-amount register.
  //   rldcl rd,rs,rb,mb : rd = rotl(rs,rb&63) & mask(mb..63)
  //   rldcr rd,rs,rb,me : rd = rotl(rs,rb&63) & mask(0..me)
  const rldMDS = (xo) => ([rd, rs, rb, mask]) =>
    (30 << 26) | (rs << 21) | (rd << 16) | (rb << 11) | ((mask & 0x3f) << 5) | (xo << 1);
  enc.rldcl = rldMDS(8); enc.rldcr = rldMDS(9);
  // Indexed loads and stores (X-form): the destination / data register is
  // in the rT field and the effective address is rA + rB.
  const xidx = (xo) => ([rt, ra, rb]) =>
    (31 << 26) | (rt << 21) | (ra << 16) | (rb << 11) | (xo << 1);
  enc.lbzx = xidx(87); enc.lhzx = xidx(279); enc.lhax = xidx(343);
  enc.lwax = xidx(341); enc.lwzx = xidx(23); enc.ldx = xidx(21);
  // lwarx/ldarx: load and reserve. The base encodings 0x7c000028 and
  // 0x7c0000a8 give the extended opcodes 20 and 84 (see the Linux
  // kernel's ppc-opcode.h).
  enc.lwarx = xidx(20); enc.ldarx = xidx(84);
  // The "update" indexed forms write the effective address back into rA.
  enc.lbzux = xidx(119); enc.lhzux = xidx(311); enc.lhaux = xidx(375);
  enc.lwzux = xidx(55); enc.lwaux = xidx(373); enc.ldux = xidx(53);
  enc.stbx = xidx(215); enc.sthx = xidx(407); enc.stwx = xidx(151); enc.stdx = xidx(149);
  enc.stbux = xidx(247); enc.sthux = xidx(439); enc.stwux = xidx(183); enc.stdux = xidx(181);
  // stwcx.: store word and clear exclusive. XO 150 with Rc=1 — the partner
  // of lwarx; the store only happens while the reservation still holds.
  enc['stwcx.'] = ([rs, ra, rb]) => (31 << 26) | (rs << 21) | (ra << 16) | (rb << 11) | (150 << 1) | 1;
  // stdcx.: the 64-bit partner of ldarx — XO 214 with Rc=1.
  enc['stdcx.'] = ([rs, ra, rb]) => (31 << 26) | (rs << 21) | (ra << 16) | (rb << 11) | (214 << 1) | 1;
  // Indexed floating-point loads and stores: the FPR is in the rT field.
  const fpIdx = (xo) => ([frt, ra, rb]) =>
    (31 << 26) | (fpReg(frt) << 21) | (ra << 16) | (rb << 11) | (xo << 1);
  enc.lfsx = fpIdx(535); enc.lfsux = fpIdx(567);
  enc.lfdx = fpIdx(599); enc.ldfdux = fpIdx(631);
  enc.stfsx = fpIdx(663); enc.stfsux = fpIdx(695);
  enc.stfdx = fpIdx(727); enc.stfdux = fpIdx(759);
  // stfiwx stores the single-precision value of the FPR named by the rT
  // field (binutils' FRS).
  enc.stfiwx = ([frs, ra, rb]) =>
    (31 << 26) | (fpReg(frs) << 21) | (ra << 16) | (rb << 11) | (983 << 1);
  // sc with LEV=0.
  enc.sc = () => (17 << 26) | 0x02;
  return enc;
}

// Branch condition table: mnemonic => {bo, bi}
// The BO values follow the IBM AIX Assembler Language Reference (Extended
// Mnemonics of Branch Instructions):
//   BO=12 branch if the condition is true      (beq/blt/bgt/bso)
//   BO=4  branch if the condition is false     (bne/bge/ble/bns)
//   BO=16 decrement the CTR, branch if CTR!=0  (bdnz)
//   BO=18 decrement the CTR, branch if CTR==0  (bdz)
// The BI field selects the CR0 condition bit: 0 = LT, 1 = GT, 2 = EQ,
// 3 = SO. A branch on another CR field uses the generic `bc` form.
const BCOND = {
  beq: { bo: 12, bi: 2 }, bne: { bo: 4, bi: 2 },
  blt: { bo: 12, bi: 0 }, bgt: { bo: 12, bi: 1 },
  bge: { bo: 4, bi: 0 }, ble: { bo: 4, bi: 1 },
  bso: { bo: 12, bi: 3 }, bns: { bo: 4, bi: 3 },
  bdnz: { bo: 16, bi: 0 }, bdz: { bo: 18, bi: 0 },
};

function parseImm16(value) {
  // Already resolved to a number by the operand pass. May be negative
  // (sign-extended 16-bit immediates); clamp via modulo instead of |0
  // so large unsigned values survive.
  return Number(value) & 0xffff;
}

export function assemble(source) {
  const lines = source.split('\n');
  const items = []; // collected work items
  // Absolute ("linked") addresses are used for labels and branches. The first
  // .org sets the image base; the returned byte array starts at that base so
  // no huge zero-filled prefix is materialized.
  let addr = 0;
  let origin = null;
  const symbols = {};
  for (let lineno = 0; lineno < lines.length; lineno++) {
    const rawLine = lines[lineno];
    const line = rawLine
      .replace(/(\/\/|#|;).*$/, '')
      .trim();
    if (!line) continue;

    // Label(s) at start of line, e.g. "foo:" or "foo: bar".
    let rest = line;
    const labelNames = [];
    const labelRe = /^([A-Za-z_.$][\w.$]*):/;
    let m = labelRe.exec(rest);
    while (m) {
      if (labelNames.includes(m[1])) throw new Error(`line ${lineno + 1}: duplicate label '${m[1]}'`);
      labelNames.push(m[1]);
      rest = rest.slice(m[0].length).trim();
      m = labelRe.exec(rest);
    }

    // Instruction fetch is 4-byte aligned: pad the location counter before
    // emitting any instruction (or .word/.dword) so a preceding odd-length
    // string can't misalign the code that follows it.
    const isInstr = rest && !rest.startsWith('.');
    const dir0 = isInstr ? null : (rest.slice(1).split(/\s+/)[0] || '').toLowerCase();
    const alignUp = (a, m) => Math.ceil(a / m) * m; // double-safe: guest bases exceed 2^31
    if (isInstr || dir0 === 'word') addr = alignUp(addr, 4);
    else if (dir0 === 'dword') addr = alignUp(addr, 8);
    else if (labelNames.length) addr = alignUp(addr, 4);

    for (const name of labelNames) {
      if (name in symbols) throw new Error(`line ${lineno + 1}: duplicate label '${name}'`);
      symbols[name] = addr;
    }

    if (!rest) continue;

    if (rest.startsWith('.')) {
      const parts = rest.slice(1).split(/\s+/);
      const dir = parts[0].toLowerCase();
      const argStr = parts.slice(1).join(' ');
      if (dir === 'org') { const a = parseImmediate(argStr.trim(), symbols); if (origin === null) origin = a; addr = a; continue; }
      if (dir === 'space') { const n = parseImmediate(argStr.trim(), symbols) || 0; items.push({ type: 'data', dir, args: argStr, addr, size: n, lineno }); addr += n; continue; }
      if (dir === 'byte') { const n = splitOperands(argStr).length; items.push({ type: 'data', dir, args: argStr, addr, size: n, lineno }); addr += n; continue; }
      if (dir === 'word') { const n = splitOperands(argStr).length * 4; items.push({ type: 'data', dir, args: argStr, addr, size: n, lineno }); addr += n; continue; }
      if (dir === 'dword') { const n = splitOperands(argStr).length * 8; items.push({ type: 'data', dir, args: argStr, addr, size: n, lineno }); addr += n; continue; }
      if (dir === 'ascii' || dir === 'asciiz' || dir === 'string') {
        const bytes = stringDirectiveBytes(argStr, lineno, dir !== 'ascii');
        items.push({ type: 'data', dir: 'bytes', args: bytes, addr, size: bytes.length, lineno });
        addr += bytes.length; continue;
      }
      throw new Error(`line ${lineno + 1}: unknown directive '.${dir}'`);
    }

    const mnemo = rest.split(/\s+/)[0].toLowerCase();
    items.push({ type: 'instr', mnemo, args: rest.slice(rest.indexOf(mnemo) + mnemo.length).trim(), addr, size: 4, lineno });
    addr += 4;
  }

  // ---- Pass 2: resolve operands and emit.
  const base = origin ?? 0;
  const out = new Uint8Array(addr - base);
  const view = new DataView(out.buffer);
  const encoders = buildEncoders();

  for (const item of items) {
    if (item.type === 'data') {
      writeData(out, view, item, symbols, linenoOf(item), base);
      continue;
    }
    const ops = resolveInstructionOperands(item, symbols);
    const pc = item.addr;
    let word;
    if (item.mnemo in BCOND) {
      const { bo, bi } = BCOND[item.mnemo];
      const [targetTok, lkTok] = splitOperands(item.args);
      const target = parseBranchTarget(targetTok, symbols);
      const bd = ((target - pc) >> 2) & 0x3fff;
      const disp = target - pc;
      if (disp < -0x8000 || disp >= 0x8000) {
        throw new Error(`line ${item.lineno + 1}: branch out of range (${disp} bytes)`);
      }
      const lk = lkTok === 'lk' ? 1 : 0;
      word = (16 << 26) | (bo << 21) | (bi << 16) | (bd << 2) | lk;
    } else if (item.mnemo === 'b' || item.mnemo === 'bl') {
      const [targetTok] = splitOperands(item.args);
      const target = parseBranchTarget(targetTok, symbols);
      const disp = target - pc;
      if (disp < -0x2000000 || disp >= 0x2000000) {
        throw new Error(`line ${item.lineno + 1}: branch out of range (${disp} bytes)`);
      }
      const li = (disp >> 2) & 0xffffff;
      word = (18 << 26) | (li << 2) | (item.mnemo === 'bl' ? 1 : 0);
    } else if (item.mnemo === 'bc') {
      // bc BO, BI, target [, lk]
      const toks = splitOperands(item.args);
      if (toks.length < 3) throw new Error(`line ${item.lineno + 1}: bc needs BO, BI, target`);
      const bo = Number(toks[0]), bi = Number(toks[1]);
      const target = parseBranchTarget(toks[2], symbols);
      const disp = target - pc;
      if (disp < -0x8000 || disp >= 0x8000) {
        throw new Error(`line ${item.lineno + 1}: branch out of range (${disp} bytes)`);
      }
      const bd = ((disp >> 2) & 0x3fff) << 2;
      const lk = toks[3] === 'lk' ? 1 : 0;
      word = (16 << 26) | (bo << 21) | (bi << 16) | bd | lk;
    } else if (item.mnemo in encoders) {
      const resolved = ops;
      try {
        word = encoders[item.mnemo](resolved) >>> 0;
      } catch (e) {
        // The encoders report operand mistakes ("expected a floating-point
        // register"); the line number comes from here.
        throw new Error(`line ${item.lineno + 1}: ${e.message}`);
      }
    } else {
      throw new Error(`line ${item.lineno + 1}: unsupported instruction '${item.mnemo}'`);
    }
    view.setUint32(pc - base, word >>> 0, false);
  }

  return { bytes: out, base, size: out.length };
}

function linenoOf(item) { return item.lineno + 1; }

function splitOperands(argStr) {
  const parts = [];
  let depth = 0, cur = '', inQuote = false;
  for (const ch of argStr) {
    if (ch === '"') { inQuote = !inQuote; cur += ch; continue; }
    if (!inQuote) {
      if (ch === '(') depth++;
      else if (ch === ')') depth--;
      else if (ch === ',' && depth === 0) { parts.push(cur.trim()); cur = ''; continue; }
    }
    cur += ch;
  }
  if (cur.trim()) parts.push(cur.trim());
  return parts.map((p) => p.trim());
}

function stringDirectiveBytes(argStr, lineno, nul) {
  const q = /^"(.*)"$/.exec(argStr.trim());
  if (!q) throw new Error(`line ${lineno + 1}: string directive needs a quoted argument`);
  const bytes = [];
  const body = q[1];
  for (let i = 0; i < body.length; i++) {
    const ch = body[i];
    if (ch === '\\' && i + 1 < body.length) {
      const esc = body[++i];
      switch (esc) {
        case 'n': bytes.push(10); break;
        case 't': bytes.push(9); break;
        case 'r': bytes.push(13); break;
        case '0': bytes.push(0); break;
        case '\\': bytes.push(92); break;
        case '"': bytes.push(34); break;
        default: throw new Error(`line ${lineno + 1}: bad escape '\\${esc}'`);
      }
    } else {
      const code = body.codePointAt(i);
      if (code > 0x7f) throw new Error(`line ${lineno + 1}: non-ASCII byte in string literal`);
      bytes.push(code);
    }
  }
  if (nul) bytes.push(0);
  return bytes;
}

function resolveInstructionOperands(item, symbols) {
  const toks = splitOperands(item.args);
  if (toks.length === 0 || (toks.length === 1 && (item.mnemo === 'nop' || item.mnemo === 'blr' || item.mnemo === 'sc'))) {
    return [];
  }
  const out = [];
  for (let i = 0; i < toks.length; i++) {
    const tok = toks[i];
    // The branch mnemonics take an optional trailing `lk` keyword.
    if (tok.toLowerCase() === 'lk') continue;
    const mem = /^([^()]*)\(([^()]+)\)$/.exec(tok);
    if (mem) {
      const ra = parseRegister(mem[2].trim());
      const offTok = mem[1].trim();
      const offset = offTok === '' ? 0 : parseImmediate(offTok, symbols);
      out.push(ra, offset);
      continue;
    }
    const isRegister = /^([r][0-9]|[r][12][0-9]|[r]3[01]|lr|ctr|xer)$/.test(tok);
    if (isRegister) { out.push(parseRegister(tok)); continue; }
    const isFpRegister = /^f([0-9]|[12][0-9]|3[01])$/.test(tok);
    if (isFpRegister) { out.push({ fp: parseFpRegister(tok) }); continue; }
    // `cr0`..`cr7` name a condition-register field, but only the
    // instructions that actually take one accept that spelling.
    if (CR_FIELD_MNEMONICS.has(item.mnemo) && /^cr[0-7]$/.test(tok)) {
      out.push(parseCrField(tok));
      continue;
    }
    out.push(parseImmediate(tok, symbols));
  }
  return out;
}

function writeData(out, view, item, symbols, lineno, base) {
  const { dir, args } = item;
  const addr = item.addr - base;
  if (dir === 'bytes') {
    (args || []).forEach((b, i) => { out[addr + i] = b; });
    return;
  }
  if (dir === 'space') return; // already zeroed
  const toks = splitOperands(args);
  if (dir === 'byte') {
    toks.forEach((t, i) => { out[addr + i] = valueOf(t, symbols, lineno) & 0xff; });
  } else if (dir === 'word') {
    toks.forEach((t, i) => view.setUint32(addr + i * 4, valueOf(t, symbols, lineno) >>> 0, false));
  } else if (dir === 'dword') {
    toks.forEach((t, i) => {
      const txt = String(t).trim();
      let v;
      if (/^-?0x[0-9a-fA-F]+$/.test(txt) || /^-?\d+$/.test(txt)) v = BigInt(txt);
      else if (txt in symbols) v = BigInt(symbols[txt] >>> 0);
      else throw new Error(`line ${lineno}: cannot resolve '${txt}'`);
      view.setBigUint64(addr + i * 8, v & 0xffffffffffffffffn, false);
    });
  }
}

function valueOf(tok, symbols, lineno) {
  const t = String(tok).trim();
  if (/^-?0x[0-9a-fA-F]+$/.test(t)) return parseInt(t, 16);
  if (/^-?\d+$/.test(t)) return parseInt(t, 10);
  const m = /^'(.)'$/.exec(t);
  if (m) return m[1].charCodeAt(0);
  if (t in symbols) return symbols[t];
  throw new Error(`line ${lineno}: cannot resolve '${t}'`);
}
