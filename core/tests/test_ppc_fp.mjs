/**
 * Floating-point and compare execution tests.
 *
 * Each case assembles a tiny PPC64 program, recompiles it to WebAssembly and
 * runs it; the results are read back out of the guest memory (and the
 * condition register) to check that the decoder and the lifter agree with the
 * PowerPC ISA.
 *
 * Reference: IBM AIX Assembler Language Reference for the A-form operand
 * roles, and xenia's tools/ppc-instructions.xml for the opcode bases.
 */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { assemble } from '../../public/js/ppc_asm.js';
import { decodeInstruction } from '../../public/js/recomp/ppc_decode.js';
import { buildImage, runImage } from '../../public/js/recomp/recompiler.js';

const DATA = 0x20000;      // guest address of the data block
const OUT = 64;            // byte offset of the first result slot (relative to r30)

/** IEEE-754 bit patterns used by the fixtures. */
const BITS = {
  one: '0x3ff0000000000000',
  two: '0x4000000000000000',
  three: '0x4008000000000000',
  hundred: '0x4059000000000000',
  onePointOne: '0x3ff199999999999a',
  twoPowMinus30: '0x3e10000000000000',
  minusTwo: '0xc000000000000000',
  nan: '0x7ff8000000000000',
  u32Plus1: '0x0000000100000000',
  allOnes: '0xffffffffffffffff',
};

/**
 * Assemble + run a guest program.
 * @param body assembly lines; r30 points at the data block
 * @param data 64-bit data words (hex strings) placed at DATA
 */
async function runGuest(body, data = []) {
  const src = [
    '.org 0x10000',
    '  lis  r30, 0x0002',
    '  ori  r30, r30, 0x0000',
    body,
    'exit_door:',
    '  li    r9, 0',
    '  lis   r10, 0x00f0',
    '  ori   r10, r10, 0x0ffc',
    '  stb   r9, 0(r10)',
    '  b     exit_door',
    '.org 0x20000',
    ...data.map((w) => `.dword ${w}`),
  ].join('\n');
  const img = assemble(src);
  const built = buildImage('bin', null, img.bytes);
  const res = await runImage(built, {});
  assert.equal(res.exitCode, 0, 'guest exited through the exit door');
  const view = new DataView(res.memory.buffer);
  return {
    cr: res.exports.cr.value >>> 0,
    f64: (off) => view.getFloat64(DATA + off, false),
    u64: (off) => view.getBigUint64(DATA + off, false),
    bits: (off) => view.getBigUint64(DATA + off, false).toString(16).padStart(16, '0'),
  };
}

/** Condition-register field N (0..7). */
const crField = (cr, n) => (cr >>> (28 - 4 * n)) & 0xf;
// Compare result bits: LT=3, GT=2, EQ=1, SO=0 (inside a CR field).
const LT = 0b1000, GT = 0b0100, EQ = 0b0010, SO = 0b0001;

test('fadd/fsub/fdiv read FRA and FRB', async () => {
  const g = await runGuest(`
  lfd  f2, 0(r30)
  lfd  f3, 8(r30)
  lfd  f4, 16(r30)
  fadd f1, f2, f3
  stfd f1, ${OUT}(r30)
  fsub f1, f2, f3
  stfd f1, ${OUT + 8}(r30)
  fdiv f1, f4, f2
  stfd f1, ${OUT + 16}(r30)
`, [BITS.two, BITS.hundred, BITS.three]);
  assert.equal(g.f64(OUT), 102);
  assert.equal(g.f64(OUT + 8), -98);
  assert.equal(g.f64(OUT + 16), 1.5);
});

test('fmul multiplies FRA by FRC (FRB is reserved)', async () => {
  // 2.0 * 3.0 — the multiplier lives in the FRC field (bits 10-6). Reading
  // FRB instead would produce 2.0 * 100.0.
  const g = await runGuest(`
  lfd  f2, 0(r30)
  lfd  f3, 8(r30)
  lfd  f4, 16(r30)
  fmul f1, f2, f4
  stfd f1, ${OUT}(r30)
`, [BITS.two, BITS.hundred, BITS.three]);
  assert.equal(g.f64(OUT), 6);
});

test('fused multiply-adds compute (FRA * FRC) +/- FRB', async () => {
  const g = await runGuest(`
  lfd  f2, 0(r30)
  lfd  f3, 8(r30)
  lfd  f4, 16(r30)
  fmadd  f1, f2, f4, f3
  stfd f1, ${OUT}(r30)
  fmsub  f1, f2, f4, f3
  stfd f1, ${OUT + 8}(r30)
  fnmadd f1, f2, f4, f3
  stfd f1, ${OUT + 16}(r30)
  fnmsub f1, f2, f4, f3
  stfd f1, ${OUT + 24}(r30)
`, [BITS.two, BITS.hundred, BITS.three]);
  assert.equal(g.f64(OUT), 106);       // (2 * 3) + 100
  assert.equal(g.f64(OUT + 8), -94);    // (2 * 3) - 100
  // The negated forms negate the *completed* add/subtract (the AIX
  // reference: "identical to the fmadd instructions with the final result
  // negated"), and the rounding happens before the negation.
  assert.equal(g.f64(OUT + 16), -106);  // -((2 * 3) + 100)
  assert.equal(g.f64(OUT + 24), 94);    // -((2 * 3) - 100)
});

test('fsel picks FRC when FRA is not negative and FRB otherwise', async () => {
  const g = await runGuest(`
  lfd  f2, 0(r30)
  lfd  f3, 8(r30)
  lfd  f4, 16(r30)
  lfd  f5, 24(r30)
  fsel f1, f2, f4, f3
  stfd f1, ${OUT}(r30)
  fsel f1, f5, f4, f3
  stfd f1, ${OUT + 8}(r30)
`, [BITS.two, BITS.hundred, BITS.three, BITS.minusTwo]);
  assert.equal(g.f64(OUT), 3);      // FRA = 2.0 >= 0 -> FRC
  assert.equal(g.f64(OUT + 8), 100); // FRA = -2.0 < 0 -> FRB
});

test('fsel selects FRB for a NaN FRA (the comparison is unordered)', async () => {
  // IBM AIX: "If the value in FRA is less than zero or is a NaN, FRT is set
  // to FRB." xenia's fsel uses CompareSGE, which is false for a NaN.
  const g = await runGuest(`
  lfd  f2, 0(r30)
  lfd  f3, 8(r30)
  lfd  f4, 16(r30)
  fsel f1, f2, f4, f3
  stfd f1, ${OUT}(r30)
`, [BITS.nan, BITS.hundred, BITS.three]);
  assert.equal(g.f64(OUT), 100); // FRA = NaN -> FRB
});

test('fsel treats -0.0 as zero (the comparison ignores the sign of zero)', async () => {
  const g = await runGuest(`
  lfd  f2, 0(r30)
  lfd  f3, 8(r30)
  lfd  f4, 16(r30)
  fsel f1, f2, f4, f3
  stfd f1, ${OUT}(r30)
`, ['0x8000000000000000', BITS.hundred, BITS.three]);
  assert.equal(g.f64(OUT), 3); // FRA = -0.0 -> FRC
});

test('frsp rounds to single precision', async () => {
  const g = await runGuest(`
  lfd  f2, 0(r30)
  frsp f1, f2
  stfd f1, ${OUT}(r30)
`, [BITS.onePointOne]);
  assert.equal(g.f64(OUT), Math.fround(1.1));
  assert.notEqual(g.f64(OUT), 1.1);
});

test('single-precision forms round the completed result', async () => {
  // 1.0 + 2^-30 is not representable in single precision: fadds rounds it
  // back to 1.0 while fadd keeps the double-precision sum.
  const g = await runGuest(`
  lfd  f2, 0(r30)
  lfd  f3, 8(r30)
  fadd  f1, f2, f3
  stfd f1, ${OUT}(r30)
  fadds f1, f2, f3
  stfd f1, ${OUT + 8}(r30)
`, [BITS.one, BITS.twoPowMinus30]);
  assert.equal(g.f64(OUT), 1 + Math.pow(2, -30));
  assert.equal(g.f64(OUT + 8), 1);
});

test('fmr/fneg/fabs/fnabs read FRB', async () => {
  const g = await runGuest(`
  lfd  f2, 0(r30)
  fmr   f1, f2
  stfd f1, ${OUT}(r30)
  fneg  f1, f2
  stfd f1, ${OUT + 8}(r30)
  fabs  f1, f2
  stfd f1, ${OUT + 16}(r30)
  fnabs f1, f2
  stfd f1, ${OUT + 24}(r30)
`, [BITS.minusTwo]);
  assert.equal(g.f64(OUT), -2);
  assert.equal(g.f64(OUT + 8), 2);
  assert.equal(g.f64(OUT + 16), 2);
  assert.equal(g.f64(OUT + 24), -2);
});

test('fcmpu writes LT/GT/EQ into the requested CR field', async () => {
  const g = await runGuest(`
  lfd  f2, 0(r30)
  lfd  f3, 8(r30)
  fcmpu 1, f2, f3
  fcmpu 2, f3, f2
  fcmpu 3, f2, f2
`, [BITS.one, BITS.two]);
  assert.equal(crField(g.cr, 1), LT);
  assert.equal(crField(g.cr, 2), GT);
  assert.equal(crField(g.cr, 3), EQ);
});

test('fcmpu reports unordered for NaN operands', async () => {
  const g = await runGuest(`
  lfd  f2, 0(r30)
  lfd  f3, 8(r30)
  fcmpu 4, f2, f3
`, [BITS.nan, BITS.one]);
  assert.equal(crField(g.cr, 4), SO);
});

test('cmp honours the L bit (32-bit vs 64-bit compare)', async () => {
  // r3 = 2^32, r4 = 1: the 32-bit compare truncates r3 to 0 (less than 1),
  // the 64-bit compare sees 2^32 (greater than 1).
  const g = await runGuest(`
  ld   r3, 0(r30)
  li   r4, 1
  cmpd r3, r4, 1
  cmpw r3, r4, 2
`, [BITS.u32Plus1]);
  assert.equal(crField(g.cr, 1), GT);
  assert.equal(crField(g.cr, 2), LT);
});

test('cmpl compares unsigned while cmp compares signed', async () => {
  const g = await runGuest(`
  ld   r3, 0(r30)
  li   r4, 1
  cmpd  r3, r4, 1
  cmpld r3, r4, 2
`, [BITS.allOnes]);
  assert.equal(crField(g.cr, 1), LT);   // signed: -1 < 1
  assert.equal(crField(g.cr, 2), GT);   // unsigned: 0xffff... > 1
});

test('a compare does not disturb the other CR fields', async () => {
  const g = await runGuest(`
  li   r3, 5
  li   r4, 7
  cmpd r3, r4, 5
  cmpd r3, r4, 0
`, []);
  assert.equal(crField(g.cr, 5), LT);
  assert.equal(crField(g.cr, 0), LT);
  assert.equal(g.cr, ((LT << (28 - 4 * 5)) | (LT << 28)) >>> 0);
});

// ---------------------------------------------------------------------------
// The floating-point conversions and the round-to-integer instructions.
//
// The IBM AIX Assembler Language Reference gives the operand roles: both
// registers are floating-point ones ("fctiw FRT,FRB", "fcfid FRT,FRB"), the
// source sits in the frB field and the result in the frD field. The
// extended opcodes are the ones QEMU's insn32.decode lists.
// ---------------------------------------------------------------------------

/** mnemonic -> the encoding of "f1, f2" (opcode, FRT=1, FRB=2, XO). */
const CONV_ENCODINGS = [
  ['fctiw', 0xfc20101c],
  ['fctiwz', 0xfc20101e],
  ['fctiwu', 0xfc20111c],
  ['fctiwuz', 0xfc20111e],
  ['fctid', 0xfc20165c],
  ['fctidz', 0xfc20165e],
  ['fctidu', 0xfc20175c],
  ['fctiduz', 0xfc20175e],
  ['fcfid', 0xfc20169c],
  ['fcfidu', 0xfc20179c],
  ['fcfids', 0xec20169c],
  ['fcfidus', 0xec20179c],
  ['frin', 0xfc201310],
  ['friz', 0xfc201350],
  ['frip', 0xfc201390],
  ['frim', 0xfc2013d0],
];

/** The word a single assembled instruction encodes to. */
function asmWord(line) {
  const img = assemble('.org 0x10000\n  ' + line);
  const at = 0x10000 - img.base;
  const b = img.bytes;
  return ((b[at] << 24) | (b[at + 1] << 16) | (b[at + 2] << 8) | b[at + 3]) >>> 0;
}

test('the conversions assemble to the encodings the ISA gives them', () => {
  for (const [mnemo, want] of CONV_ENCODINGS) {
    assert.equal(asmWord(`${mnemo} f1, f2`), want >>> 0, mnemo);
  }
});

test('the decoder names the conversions and their FPR operands', () => {
  for (const [mnemo] of CONV_ENCODINGS) {
    const insn = decodeInstruction(asmWord(`${mnemo} f5, f9`), 0x10000);
    assert.equal(insn.name, mnemo);
    assert.equal(insn.FRT, 5, `${mnemo} destination`);
    assert.equal(insn.FRB, 9, `${mnemo} source`);
  }
});

test('a conversion refuses a general-purpose register', () => {
  // fcfid takes its source from an FPR, not from a GPR.
  assert.throws(() => assemble('  fcfid f1, r2'), /floating-point register/);
  assert.throws(() => assemble('  fctiw f1, r2'), /floating-point register/);
});

/**
 * The conversion vectors xenia-canary's hardware test file records
 * (src/xenia/cpu/ppc/testing/instr_fctixz.s, itself taken from dolphin's
 * hwtests): the FPR that goes in and the FPR that comes out, as raw bit
 * patterns.
 */
const FCTIWZ_VECTORS = [
  ['+0', '0x0000000000000000', '0000000000000000'],
  ['-0', '0x8000000000000000', '0000000000000000'],
  ['the smallest positive subnormal', '0x0000000000000001', '0000000000000000'],
  ['the largest subnormal', '0x000fffffffffffff', '0000000000000000'],
  ['+1', '0x3ff0000000000000', '0000000000000001'],
  ['-1', '0xbff0000000000000', 'ffffffffffffffff'],
  ['-(2^31)', '0xc1e0000000000000', 'ffffffff80000000'],
  ['2^31 - 1', '0x41dfffffffc00000', '000000007fffffff'],
  ['+infinity', '0x7ff0000000000000', '000000007fffffff'],
  ['-infinity', '0xfff0000000000000', 'ffffffff80000000'],
  ['a quiet NaN', '0xfff8000000000000', 'ffffffff80000000'],
  ['a signalling NaN', '0xfff4000000000000', 'ffffffff80000000'],
];

const FCTIDZ_VECTORS = [
  ['+0', '0x0000000000000000', '0000000000000000'],
  ['-0', '0x8000000000000000', '0000000000000000'],
  ['the smallest positive subnormal', '0x0000000000000001', '0000000000000000'],
  ['the largest subnormal', '0x000fffffffffffff', '0000000000000000'],
  ['+1', '0x3ff0000000000000', '0000000000000001'],
  ['-1', '0xbff0000000000000', 'ffffffffffffffff'],
  ['-(2^31)', '0xc1e0000000000000', 'ffffffff80000000'],
  ['2^31 - 1', '0x41dfffffffc00000', '000000007fffffff'],
  ['+infinity', '0x7ff0000000000000', '7fffffffffffffff'],
  ['-infinity', '0xfff0000000000000', '8000000000000000'],
  ['a quiet NaN', '0xfff8000000000000', '8000000000000000'],
  ['a signalling NaN', '0xfff4000000000000', '8000000000000000'],
];

/** Run one conversion over a table of vectors and collect the results. */
async function runConversion(mnemo, vectors) {
  const VEC = 512; // the results live past the input words
  const body = vectors.map((_, i) => `
  lfd  f2, ${i * 8}(r30)
  ${mnemo} f1, f2
  stfd f1, ${VEC + i * 8}(r30)`).join('\n');
  const g = await runGuest(body, vectors.map((v) => v[1]));
  return vectors.map((v, i) => [v[0], g.bits(VEC + i * 8), v[2]]);
}

test('fctiwz matches the hardware conversion vectors', async () => {
  for (const [name, got, want] of await runConversion('fctiwz', FCTIWZ_VECTORS)) {
    assert.equal(got, want, `fctiwz of ${name}`);
  }
});

test('fctidz matches the hardware conversion vectors', async () => {
  for (const [name, got, want] of await runConversion('fctidz', FCTIDZ_VECTORS)) {
    assert.equal(got, want, `fctidz of ${name}`);
  }
});

test('fctiw rounds with the FPSCR mode while fctiwz truncates', async () => {
  // The plain forms round to nearest with ties to even (the FPSCR's RN
  // mode), the "z" forms round toward zero.
  const VEC = 512;
  const g = await runGuest(`
  lfd  f2, 0(r30)
  lfd  f3, 8(r30)
  lfd  f4, 16(r30)
  lfd  f5, 24(r30)
  fctiw  f1, f2
  stfd  f1, ${VEC}(r30)
  fctiw  f1, f3
  stfd  f1, ${VEC + 8}(r30)
  fctiwz f1, f4
  stfd  f1, ${VEC + 16}(r30)
  fctiwz f1, f5
  stfd  f1, ${VEC + 24}(r30)
`, [
  '0x4004000000000000', // 2.5
  '0x400c000000000000', // 3.5
  '0xc004000000000000', // -2.5
  '0xc00c000000000000', // -3.5
]);
  assert.equal(g.bits(VEC), '0000000000000002');     // 2.5 -> 2 (ties to even)
  assert.equal(g.bits(VEC + 8), '0000000000000004'); // 3.5 -> 4 (ties to even)
  assert.equal(g.bits(VEC + 16), 'fffffffffffffffe'); // -2.5 -> -2 (toward zero)
  assert.equal(g.bits(VEC + 24), 'fffffffffffffffd'); // -3.5 -> -3 (toward zero)
});

test('frin breaks halfway cases away from zero', async () => {
  // WebAssembly's f64.nearest breaks ties to even; frin does not.
  const VEC = 512;
  const g = await runGuest(`
  lfd  f2, 0(r30)
  lfd  f3, 8(r30)
  lfd  f4, 16(r30)
  lfd  f5, 24(r30)
  frin f1, f2
  stfd f1, ${VEC}(r30)
  frin f1, f3
  stfd f1, ${VEC + 8}(r30)
  frin f1, f4
  stfd f1, ${VEC + 16}(r30)
  frin f1, f5
  stfd f1, ${VEC + 24}(r30)
`, [
  '0x4004000000000000', // 2.5
  '0x400c000000000000', // 3.5
  '0xc004000000000000', // -2.5
  '0xc00c000000000000', // -3.5
]);
  assert.equal(g.f64(VEC), 3);       // 2.5 -> 3 (away from zero)
  assert.equal(g.f64(VEC + 8), 4);   // 3.5 -> 4
  assert.equal(g.f64(VEC + 16), -3); // -2.5 -> -3 (away from zero)
  assert.equal(g.f64(VEC + 24), -4); // -3.5 -> -4
});

test('friz, frip and frim round toward zero, up and down', async () => {
  const VEC = 512;
  const g = await runGuest(`
  lfd  f2, 0(r30)
  lfd  f3, 8(r30)
  lfd  f4, 16(r30)
  friz f1, f2
  stfd f1, ${VEC}(r30)
  frip f1, f3
  stfd f1, ${VEC + 8}(r30)
  frim f1, f4
  stfd f1, ${VEC + 16}(r30)
`, [
    '0x4004000000000000', // 2.5
    '0xc004000000000000', // -2.5
    '0x4004000000000000', // 2.5
  ]);
  assert.equal(g.f64(VEC), 2);       // friz(2.5) = 2
  assert.equal(g.f64(VEC + 8), -2);  // frip(-2.5) = -2
  assert.equal(g.f64(VEC + 16), 2);  // frim(2.5) = 2
});

test('the unsigned conversions saturate and treat a NaN as zero', async () => {
  const VEC = 512;
  const g = await runGuest(`
  lfd  f2, 0(r30)
  lfd  f3, 8(r30)
  lfd  f4, 16(r30)
  lfd  f5, 24(r30)
  fctiwu  f1, f2
  stfd  f1, ${VEC}(r30)
  fctiwu  f1, f3
  stfd  f1, ${VEC + 8}(r30)
  fctiwu  f1, f4
  stfd  f1, ${VEC + 16}(r30)
  fctiwuz f1, f5
  stfd  f1, ${VEC + 24}(r30)
`, [
    '0x41efffffffe00000', // 2^32 - 1
    '0x41f0000000000000', // 2^32
    '0xfff8000000000000', // a NaN
    '0xbff0000000000000', // -1
  ]);
  assert.equal(g.bits(VEC), '00000000ffffffff');     // 2^32 - 1
  assert.equal(g.bits(VEC + 8), '00000000ffffffff'); // 2^32 saturates
  assert.equal(g.bits(VEC + 16), '0000000000000000'); // a NaN converts to 0
  assert.equal(g.bits(VEC + 24), '0000000000000000'); // -1 is out of range
});

test('the 64-bit unsigned conversion saturates at 2^64 - 1', async () => {
  const VEC = 512;
  const g = await runGuest(`
  lfd  f2, 0(r30)
  lfd  f3, 8(r30)
  fctidu  f1, f2
  stfd  f1, ${VEC}(r30)
  fctiduz f1, f3
  stfd  f1, ${VEC + 8}(r30)
`, [
    '0x43f0000000000000', // 2^64
    '0x43e0000000000000', // 2^63
  ]);
  assert.equal(g.bits(VEC), 'ffffffffffffffff');     // 2^64 saturates
  assert.equal(g.bits(VEC + 8), '8000000000000000'); // 2^63 fits
});

test('fcfid reads the integer out of an FPR', async () => {
  // "The 64-bit signed fixed-point operand in floating-point register
  // (FPR) FRB is converted" — the source is an FPR, not a GPR.
  const VEC = 512;
  const g = await runGuest(`
  lfd  f2, 0(r30)
  lfd  f3, 8(r30)
  lfd  f4, 16(r30)
  fcfid  f1, f2
  stfd  f1, ${VEC}(r30)
  fcfid  f1, f3
  stfd  f1, ${VEC + 8}(r30)
  fcfids f1, f4
  stfd  f1, ${VEC + 16}(r30)
`, [
    '0x0000000000000001',        // 1
    '0xffffffffffffffff',        // -1
    '0x0000000100000001',        // 2^32 + 1
  ]);
  assert.equal(g.f64(VEC), 1);
  assert.equal(g.f64(VEC + 8), -1);
  // The single-precision form rounds the result to single precision, so
  // 2^32 + 1 becomes 2^32.
  assert.equal(g.f64(VEC + 16), 4294967296);
});

test('fcfidu reads the integer as unsigned', async () => {
  const VEC = 512;
  const g = await runGuest(`
  lfd  f2, 0(r30)
  lfd  f3, 8(r30)
  fcfidu  f1, f2
  stfd  f1, ${VEC}(r30)
  fcfidus f1, f3
  stfd  f1, ${VEC + 8}(r30)
`, [
    '0xffffffffffffffff', // 2^64 - 1
    '0x0000000100000001', // 2^32 + 1
  ]);
  assert.equal(g.f64(VEC), 18446744073709551616);    // 2^64 - 1 rounds up to 2^64
  assert.equal(g.f64(VEC + 8), 4294967296);          // rounded to single precision
});

test('a converted integer can be lifted out of the FPR with a word load', async () => {
  // The classic PPC sequence: convert into an FPR, store the FPR and read
  // the integer back out of memory. It only works when the FPR holds the
  // raw bit pattern of the integer. The 32-bit result lives in the low 32
  // bits of the FPR (the IBM AIX Assembler Language Reference: "The result
  // is placed in bits 32-63 of FPR FRT", the FPR numbered from its most
  // significant bit), which a big-endian store puts in the second word.
  const VEC = 512;
  const g = await runGuest(`
  lfd  f2, 0(r30)
  fctiw f1, f2
  stfd f1, ${VEC}(r30)
  lwz  r3, ${VEC + 4}(r30)
  stw  r3, ${VEC + 8}(r30)
`, ['0x4045000000000000']); // 42.0
  // The word store puts the 32-bit value in the first half of the
  // doubleword slot.
  assert.equal(g.u64(VEC + 8) >> 32n, 42n);
});
