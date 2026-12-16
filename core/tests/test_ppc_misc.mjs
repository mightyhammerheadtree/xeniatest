/**
 * Tests for the remaining decoder-known instructions that had no lifting
 * implementation: lwarx, fres and frsqrte.
 *
 * The encodings come from the IBM AIX Assembler Language Reference
 * (Appendix F: PowerPC instructions) and from the Linux kernel's
 * ppc-opcode.h, which pins lwarx to the base encoding 0x7c000028.
 */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { assemble } from '../../public/js/ppc_asm.js';
import { decodeInstruction } from '../../public/js/recomp/ppc_decode.js';
import { buildImage, runImage } from '../../public/js/recomp/recompiler.js';

const DATA = 0x20000;
const OUT = 64;

function asmWord(line) {
  const img = assemble('.org 0x10000\n  ' + line);
  const bytes = img.bytes;
  const at = 0x10000 - img.base;
  return ((bytes[at] << 24) | (bytes[at + 1] << 16) | (bytes[at + 2] << 8) | bytes[at + 3]) >>> 0;
}

const dec = (line) => decodeInstruction(asmWord(line), 0x10000);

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
    u64: (off) => view.getBigUint64(DATA + off, false),
    f64: (off) => view.getFloat64(DATA + off, false),
  };
}

test('lwarx decodes with the documented fields', () => {
  const ins = dec('lwarx r3, r4, r5');
  assert.equal(ins.name, 'lwarx');
  assert.equal(ins.RT, 3);
  assert.equal(ins.RA, 4);
  assert.equal(ins.RB, 5);
  // The base encoding of lwarx is 0x7c000028.
  assert.equal(asmWord('lwarx r3, r4, r5') & 0xfc0007fe, 0x7c000028);
});

test('lwarx loads a word and sign-extends it', { timeout: 20000 }, async () => {
  const g = await runGuest(`
  lwarx r1, 0(r30)
  std  r1, ${OUT}(r30)
`, ['0xffffffff00000000']);
  // The guest is big-endian: the first four bytes are 0xffffffff, and
  // lwarx sign-extends them to 64 bits.
  assert.equal(g.u64(OUT), 0xffffffffffffffffn);
});

test('lwarx sign-extends a positive word', { timeout: 20000 }, async () => {
  const g = await runGuest(`
  lwarx r1, 0(r30)
  std  r1, ${OUT}(r30)
`, ['0x0000123400000000']);
  assert.equal(g.u64(OUT), 0x1234n);
});

test('fres and frsqrte decode with the documented operands', () => {
  const res = dec('fres f1, f2');
  assert.equal(res.name, 'fres');
  assert.equal(res.FRT, 1);
  assert.equal(res.FRB, 2);
  assert.equal(res.FRA, 0, 'fres reserves FRA');
  assert.equal(res.FRC, 0, 'fres reserves FRC');
  assert.equal(res.single, true, 'fres works in single precision');

  const rsq = dec('frsqrte f3, f4');
  assert.equal(rsq.name, 'frsqrte');
  assert.equal(rsq.FRT, 3);
  assert.equal(rsq.FRB, 4);
  assert.equal(rsq.single, false, 'frsqrte works in double precision');

  // The extended opcodes are 24 (fres) and 26 (frsqrte).
  assert.equal(asmWord('fres f1, f2') & 0x7c, 24 << 1);
  assert.equal(asmWord('frsqrte f1, f2') & 0x7c, 26 << 1);
});

test('fres computes the reciprocal in single precision', { timeout: 20000 }, async () => {
  const g = await runGuest(`
  lfd   f1, 0(r30)
  fres  f2, f1
  stfd  f2, ${OUT}(r30)
`, ['0x4010000000000000']); // 4.0
  // 1/4 = 0.25, rounded to single precision and stored back as a double.
  assert.equal(g.f64(OUT), 0.25);
});

test('frsqrte computes the reciprocal square root', { timeout: 20000 }, async () => {
  const g = await runGuest(`
  lfd   f1, 0(r30)
  frsqrte f2, f1
  stfd  f2, ${OUT}(r30)
`, ['0x4014000000000000']); // 5.0
  assert.ok(Math.abs(g.f64(OUT) - 1 / Math.sqrt(5)) < 1e-15);
});

test('frsqrte of 1.0 is 1.0', { timeout: 20000 }, async () => {
  const g = await runGuest(`
  lfd   f1, 0(r30)
  frsqrte f2, f1
  stfd  f2, ${OUT}(r30)
`, ['0x3ff0000000000000']); // 1.0
  assert.equal(g.f64(OUT), 1);
});

test('fres follows the documented special cases', { timeout: 20000 }, async () => {
  const cases = [
    ['0x0000000000000000', Infinity], // +0 -> +inf
    ['0x7ff0000000000000', 0], // +inf -> +0
    ['0xfff0000000000000', -0], // -inf -> -0
  ];
  for (const [operand, expected] of cases) {
    const g = await runGuest(`
  lfd   f1, 0(r30)
  fres  f2, f1
  stfd  f2, ${OUT}(r30)
`, [operand]);
    const v = g.f64(OUT);
    assert.ok(Object.is(v, expected), `fres(${operand}) = ${v}, expected ${expected}`);
  }
});

test('frsqrte follows the documented special cases', { timeout: 20000 }, async () => {
  const cases = [
    ['0x0000000000000000', Infinity], // +0 -> +inf
    ['0x7ff0000000000000', 0], // +inf -> +0
  ];
  for (const [operand, expected] of cases) {
    const g = await runGuest(`
  lfd   f1, 0(r30)
  frsqrte f2, f1
  stfd  f2, ${OUT}(r30)
`, [operand]);
    const v = g.f64(OUT);
    assert.ok(Object.is(v, expected), `frsqrte(${operand}) = ${v}, expected ${expected}`);
  }
  // A negative operand yields QNaN.
  const g = await runGuest(`
  lfd   f1, 0(r30)
  frsqrte f2, f1
  stfd  f2, ${OUT}(r30)
`, ['0xc010000000000000']); // -4.0
  assert.ok(Number.isNaN(g.f64(OUT)), 'frsqrte of a negative operand is NaN');
});

// ---------------------------------------------------------------------------
// D-form load/store coverage (IBM AIX Assembler Language Reference, App. F).
// The 'u' forms update the base register with the effective address.
// ---------------------------------------------------------------------------

const D_FORM = [
  // [mnemonic, D-form opcode]
  ['lwz', 32], ['lwzu', 33], ['lbz', 34], ['lbzu', 35],
  ['stw', 36], ['stwu', 37], ['stb', 38], ['stbu', 39],
  ['lhz', 40], ['lhzu', 41], ['lha', 42], ['lhau', 43],
  ['sth', 44], ['sthu', 45], ['lmw', 46], ['stmw', 47],
  ['lfs', 48], ['lfsu', 49], ['lfd', 50], ['lfdu', 51],
  ['stfs', 52], ['stfsu', 53], ['stfd', 54], ['stfdu', 55],
];

test('the D-form opcodes decode as documented', () => {
  // The floating-point loads and stores name an FPR, the others a GPR.
  const FP_D_FORM = new Set(['lfs', 'lfsu', 'lfd', 'lfdu',
                              'stfs', 'stfsu', 'stfd', 'stfdu']);
  for (const [mnemo, opcode] of D_FORM) {
    const line = FP_D_FORM.has(mnemo) ? `${mnemo} f1, 8(r5)` : `${mnemo} r3, 8(r5)`;
    const word = asmWord(line);
    assert.equal(word >>> 26, opcode, `${mnemo} is D-form opcode ${opcode}`);
    const ins = decodeInstruction(word, 0x10000);
    assert.equal(ins.name, mnemo, `${mnemo} decodes to itself`);
    assert.equal(ins.RA, 5);
    assert.equal(ins.SIMM, 8);
  }
});

test('the D-form update forms update the base register', { timeout: 20000 }, async () => {
  // lwzu loads from r30+8 and leaves r30 = r30+8. The results are stored
  // through r31 so the output addresses do not move with the update.
  const g = await runGuest(`
  lis  r31, 0x0002
  ori  r31, r31, 0x0000
  lwzu r1, 8(r30)
  std  r1, 64(r31)
  std  r30, 72(r31)
`, ['0x0000000000000000', '0x0000567800000000']);
  assert.equal(g.u64(64), 0x5678n, 'lwzu loaded the word at r30+8');
  assert.equal(g.u64(72), 0x20008n, 'lwzu updated the base register');
});

test('stbu stores a byte and updates the base register', { timeout: 20000 }, async () => {
  const g = await runGuest(`
  lis  r31, 0x0002
  ori  r31, r31, 0x0000
  li    r9, 0xab
  stbu r9, 8(r30)
  std  r30, 72(r31)
  ld   r1, 0(r30)
  std  r1, 64(r31)
`, ['0x0000000000000000', '0xab00000000000000']);
  assert.equal(g.u64(72), 0x20008n, 'stbu updated the base register');
  // The byte landed at r30+8 (big-endian: the most significant byte).
  assert.equal(g.u64(64) >> 56n, 0xabn, 'stbu wrote the byte');
});

test('lha sign-extends a halfword and lhau updates the base', { timeout: 20000 }, async () => {
  const g = await runGuest(`
  lis  r31, 0x0002
  ori  r31, r31, 0x0000
  lhau r1, 8(r30)
  std  r1, 64(r31)
  std  r30, 72(r31)
`, ['0x0000000000000000', '0x8000000000000000']);
  assert.equal(g.u64(64), 0xffffffffffff8000n, 'lha sign-extends the halfword');
  assert.equal(g.u64(72), 0x20008n, 'lhau updated the base register');
});

test('lfdu loads a double and updates the base register', { timeout: 20000 }, async () => {
  const g = await runGuest(`
  lis  r31, 0x0002
  ori  r31, r31, 0x0000
  lfdu f1, 8(r30)
  stfd f1, 64(r31)
  std  r30, 72(r31)
`, ['0x0000000000000000', '0x4008000000000000']); // 3.0
  assert.equal(g.f64(64), 3);
  assert.equal(g.u64(72), 0x20008n, 'lfdu updated the base register');
});

test('lmw loads a register range and stmw stores one', { timeout: 20000 }, async () => {
  const g = await runGuest(`
  lis  r31, 0x0002
  ori  r31, r31, 0x0000
  lis  r11, 0x0002
  ori  r11, r11, 0x0000
  lmw  r20, 0(r30)
  std  r20, 64(r11)
  std  r21, 72(r11)
  li   r9, 0x77
  stmw r9, 16(r30)
  ld   r1, 16(r30)
  std  r1, 80(r11)
`, ['0xaaaaaaaabbbbbbbb']);
  assert.equal(g.u64(64), 0xaaaaaaaan, 'lmw loaded the first word');
  assert.equal(g.u64(72), 0xbbbbbbbbn, 'lmw loaded the second word');
  assert.equal(g.u64(80) >> 32n, 0x77n, 'stmw stored the register range');
});

// ---------------------------------------------------------------------------
// The load-and-reserve / store-conditional pair. lwarx reserves the word
// it loads; stwcx. only stores while the reservation still holds and
// reports the outcome in CR0 (0b0010 on success, 0b0000 on failure).
// ---------------------------------------------------------------------------

test('stwcx. decodes with the documented fields', () => {
  const ins = dec('stwcx. r3, r4, r5');
  assert.equal(ins.name, 'stwcx.');
  assert.equal(ins.RT, 3);
  assert.equal(ins.RA, 4);
  assert.equal(ins.RB, 5);
  assert.equal(ins.Rc, 1);
  // XO 150 with Rc=1 gives the base encoding 0x7c00012d.
  assert.equal(asmWord('stwcx. r3, r4, r5') & 0xfc0007ff, 0x7c00012d);
});

test('stwcx. stores the word while the reservation holds', { timeout: 20000 }, async () => {
  const g = await runGuest(`
  lis  r31, 0x0002
  ori  r31, r31, 0x0000
  li   r9, 0x1234
  lwarx r1, 0(r30)
  stwcx. r9, 0(r30)
  bne  failed
  lwz  r2, 0(r30)
  std  r2, 64(r31)
  b    done
failed:
  li   r2, 0xdead
  std  r2, 64(r31)
done:
`, ['0xbbbbbbbb00000000']);
  assert.equal(g.u64(64), 0x1234n, 'the reserved word was stored');
});

test('stwcx. does not store without a reservation', { timeout: 20000 }, async () => {
  const g = await runGuest(`
  lis  r31, 0x0002
  ori  r31, r31, 0x0000
  li   r9, 0x1234
  stwcx. r9, 0(r30)
  bne  failed
  lwz  r2, 0(r30)
  std  r2, 64(r31)
  b    done
failed:
  li   r2, 0xdead
  std  r2, 64(r31)
  lwz  r3, 0(r30)
  std  r3, 72(r31)
done:
`, ['0xbbbbbbbb00000000']);
  // The failed store clears CR0's eq bit, so bne is taken.
  assert.equal(g.u64(64), 0xffffffffffffdeadn, 'the store failed and set CR0 eq to 0');
  assert.equal(g.u64(72), 0xbbbbbbbbn, 'the memory was left alone');
});

test('a store to the reserved word drops the reservation', { timeout: 20000 }, async () => {
  const g = await runGuest(`
  lis  r31, 0x0002
  ori  r31, r31, 0x0000
  li   r9, 0x1234
  lwarx r1, 0(r30)
  stw   r9, 0(r30)
  stwcx. r9, 0(r30)
  bne  failed
  lwz  r2, 0(r30)
  std  r2, 64(r31)
  b    done
failed:
  li   r2, 0xdead
  std  r2, 64(r31)
done:
`, ['0xbbbbbbbb00000000']);
  assert.equal(g.u64(64), 0xffffffffffffdeadn, 'the reservation was lost, so the store did not happen');
});

test('a store to another address keeps the reservation', { timeout: 20000 }, async () => {
  const g = await runGuest(`
  lis  r31, 0x0002
  ori  r31, r31, 0x0000
  li   r9, 0x1234
  lwarx r1, 0(r30)
  stw   r9, 8(r30)
  stwcx. r9, 0(r30)
  bne  failed
  lwz  r2, 0(r30)
  std  r2, 64(r31)
  b    done
failed:
  li   r2, 0xdead
  std  r2, 64(r31)
done:
`, ['0xbbbbbbbb00000000']);
  assert.equal(g.u64(64), 0x1234n, 'the reservation survived the unrelated store');
});
