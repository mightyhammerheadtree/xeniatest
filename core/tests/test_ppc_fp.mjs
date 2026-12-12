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
