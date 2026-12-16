/**
 * Runtime tests for the integer ALU, the condition-register instructions
 * and the indexed load/store forms.
 *
 * The expected values follow the IBM PowerPC ISA and QEMU's PowerPC
 * translator (target/ppc/translate/fixedpoint-impl.c.inc):
 *
 *   - the logical family (and/andc/or/nor/xor/eqv) writes its result into
 *     the rA field and reads its sources from the rS and rB fields
 *     (QEMU's do_logical2: `helper(gpr[ra], gpr[rt], gpr[rb])`),
 *   - the extend and count instructions write the rA field and read the
 *     rS field (QEMU's do_logical1: `helper(gpr[ra], gpr[rs])`),
 *   - andi./andis. always update CR0, while ori/oris/xori/xoris never do
 *     (QEMU's do_addi_ calls gen_set_Rc0, do_ori does not),
 *   - mtcrf numbers its mask from the most significant bit: FXM bit 7
 *     selects CR0 and bit 0 selects CR7, and the copied field keeps its
 *     position in the source register (QEMU's trans_MTCRF writes
 *     cpu_crf[7 - crn] from the source bits 4*crn..4*crn+3),
 *   - mcrxr puts XER[SO] into the field's bit 3, XER[OV] into bit 2 and
 *     XER[CA] into bit 1, clears the field's bit 0 and then clears the
 *     three summary bits of the XER,
 *   - a condition-register field holds SO in bit 0, EQ in bit 1, GT in
 *     bit 2 and LT in bit 3 (QEMU's CRF_SO_BIT/CRF_EQ_BIT/CRF_GT_BIT/
 *     CRF_LT_BIT in target/ppc/cpu.h); the branch instructions number
 *     the bits from the other end, which is why QEMU tests a BI field
 *     with the mask 0x08 >> (bi & 3),
 *   - the arithmetic shifts set XER[CA] when the source is negative and a
 *     one bit was shifted out; a shift of zero clears CA.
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
    cr: res.exports.cr.value >>> 0,
    u64: (off) => view.getBigUint64(DATA + off, false),
    s64: (off) => view.getBigInt64(DATA + off, false),
  };
}

/** The value of the condition-register field n (CR0 is the top nibble). */
const crField = (cr, n) => (cr >>> (28 - 4 * n)) & 0xf;

/**
 * The value of the condition-register *bit* n. The ISA numbers the bits of
 * a field from the most significant one (0 = LT, 1 = GT, 2 = EQ, 3 = SO),
 * so bit n sits at packed position 31 - n.
 */
const crBit = (cr, n) => (cr >>> (31 - n)) & 1;

/** XER[CA] is bit 29 of the 32-bit XER. */
const CA = 0x20000000;

// ---------------------------------------------------------------------
// Logical instructions
// ---------------------------------------------------------------------

const LOGIC_SETUP = [
  '  lis  r5, 0x0f0f',
  '  ori  r5, r5, 0x0f0f',   // r5 = 0x0f0f0f0f
  '  lis  r6, 0x00ff',
  '  ori  r6, r6, 0x00ff',   // r6 = 0x00ff00ff
];

test('the logical family writes the rA field and reads rS and rB', { timeout: 20000 }, async () => {
  const g = await runGuest([
    ...LOGIC_SETUP,
    '  and  r4, r5, r6',
    '  std  r4, 64(r30)',
    '  or   r7, r5, r6',
    '  std  r7, 72(r30)',
    '  xor  r8, r5, r6',
    '  std  r8, 80(r30)',
    '  nor  r9, r5, r6',
    '  std  r9, 88(r30)',
    '  andc r10, r5, r6',
    '  std  r10, 96(r30)',
    '  eqv  r11, r5, r6',
    '  std  r11, 104(r30)',
    '  orc  r12, r5, r6',
    '  std  r12, 112(r30)',
    '  nand r13, r5, r6',
    '  std  r13, 120(r30)',
  ].join('\n'));
  assert.equal(g.u64(64), 0x000f000fn);
  assert.equal(g.u64(72), 0x0fff0fffn);
  assert.equal(g.u64(80), 0x0ff00ff0n);
  assert.equal(g.u64(88), 0xfffffffff000f000n);
  assert.equal(g.u64(96), 0x0f000f00n);
  assert.equal(g.u64(104), 0xfffffffff00ff00fn);
  // orc: r5 | ~r6 and nand: ~(r5 & r6). The complement covers the whole
  // 64-bit register (QEMU's helper_orc complements the full target_ulong).
  assert.equal(g.u64(112), 0xffffffffff0fff0fn);
  assert.equal(g.u64(120), 0xfffffffffff0fff0n);
});

test('the logical immediates use the rA field as their destination', { timeout: 20000 }, async () => {
  const g = await runGuest([
    ...LOGIC_SETUP,
    '  ori   r4, r5, 0x1234',
    '  std   r4, 64(r30)',
    '  oris  r7, r5, 0x1234',
    '  std   r7, 72(r30)',
    '  xori  r8, r5, 0x1234',
    '  std   r8, 80(r30)',
    '  xoris r9, r5, 0x1234',
    '  std   r9, 88(r30)',
    '  andi. r10, r5, 0x1234',
    '  std   r10, 96(r30)',
    '  andis. r11, r5, 0x1234',
    '  std   r11, 104(r30)',
  ].join('\n'));
  assert.equal(g.u64(64), 0x0f0f1f3fn);
  assert.equal(g.u64(72), 0x1f3f0f0fn);
  assert.equal(g.u64(80), 0x0f0f1d3bn);
  assert.equal(g.u64(88), 0x1d3b0f0fn);
  assert.equal(g.u64(96), 0x00000204n);
  assert.equal(g.u64(104), 0x02040000n);
});

test('andi. updates CR0 but ori does not', { timeout: 20000 }, async () => {
  const g = await runGuest([
    ...LOGIC_SETUP,
    '  ori   r4, r5, 0x1234',   // no CR0 update
    '  andi. r4, r5, 0x1234',   // CR0 <- (r4 == 0)
    '  std   r4, 64(r30)',
  ].join('\n'));
  // r4 = 0x204, so CR0 is "greater than" (GT in bit 2 -> 0b0100).
  assert.equal(crField(g.cr, 0), 0b0100);
});

test('the extend instructions sign-extend into the rA field', { timeout: 20000 }, async () => {
  const g = await runGuest([
    '  li   r5, 0x0080',
    '  extsb r4, r5',
    '  std  r4, 64(r30)',
    '  li   r6, 0x8000',
    '  extsh r7, r6',
    '  std  r7, 72(r30)',
    '  lis  r8, 0x8000',
    '  extsw r9, r8',
    '  std  r9, 80(r30)',
  ].join('\n'));
  assert.equal(g.u64(64), 0xffffffffffffff80n);
  assert.equal(g.u64(72), 0xffffffffffff8000n);
  assert.equal(g.u64(80), 0xffffffff80000000n);
});

test('cntlzw counts the leading zeros of the low word', { timeout: 20000 }, async () => {
  const g = await runGuest([
    '  li   r5, 0x0001',
    '  cntlzw r4, r5',
    '  std  r4, 64(r30)',
    '  li   r6, 0x0000',
    '  cntlzw r7, r6',
    '  std  r7, 72(r30)',
  ].join('\n'));
  assert.equal(g.u64(64), 31n);
  assert.equal(g.u64(72), 32n);
});

test('neg complements and increments the rA field', { timeout: 20000 }, async () => {
  const g = await runGuest([
    '  li   r5, 5',
    '  neg  r4, r5',
    '  std  r4, 64(r30)',
    '  li   r6, 0',
    '  neg  r7, r6',
    '  std  r7, 72(r30)',
  ].join('\n'));
  assert.equal(g.s64(64), -5n);
  assert.equal(g.u64(72), 0n);
});

test('mr and not are the or and nor aliases', { timeout: 20000 }, async () => {
  const g = await runGuest([
    ...LOGIC_SETUP,
    '  mr   r4, r5',
    '  std  r4, 64(r30)',
    '  not  r7, r5',
    '  std  r7, 72(r30)',
  ].join('\n'));
  assert.equal(g.u64(64), 0x0f0f0f0fn);
  assert.equal(g.u64(72), 0xfffffffff0f0f0f0n);
});

// ---------------------------------------------------------------------
// Multiply and divide
// ---------------------------------------------------------------------

test('mullw multiplies the low words and sign-extends the result', { timeout: 20000 }, async () => {
  const g = await runGuest([
    '  lis  r5, 0x0001',
    '  ori  r5, r5, 0x0000',   // r5 = 0x00010000
    '  li   r6, 0x0010',      // r6 = 0x10
    '  mullw r4, r5, r6',
    '  std  r4, 64(r30)',
  ].join('\n'));
  assert.equal(g.u64(64), 0x100000n);
});

test('mulhw and mulhwu produce the high word of the product', { timeout: 20000 }, async () => {
  const g = await runGuest([
    '  lis  r5, 0x4000',
    '  ori  r5, r5, 0x0000',   // r5 = 0x40000000
    '  li   r6, 0x0004',      // r6 = 4
    '  mulhw r4, r5, r6',
    '  std  r4, 64(r30)',
    '  mulhwu r7, r5, r6',
    '  std  r7, 72(r30)',
  ].join('\n'));
  // 0x40000000 * 4 = 0x100000000 -> the high word is 1.
  assert.equal(g.u64(64), 1n);
  assert.equal(g.u64(72), 1n);
});

test('mulhd and mulhdu produce the high doubleword of the product', { timeout: 20000 }, async () => {
  const A = 0x0123456789abcdefn;
  const B = 0xfedcba9876543210n;
  const g = await runGuest([
    '  ld   r5, 0(r30)',
    '  ld   r6, 8(r30)',
    '  mulhd r4, r5, r6',
    '  std  r4, 64(r30)',
    '  mulhdu r7, r5, r6',
    '  std  r7, 72(r30)',
  ].join('\n'), ['0x0123456789abcdef', '0xfedcba9876543210']);
  // BigInt's >> is an arithmetic shift, so the signed product's high
  // word comes out sign-extended already.
  const signedHigh = (BigInt.asIntN(64, A) * BigInt.asIntN(64, B)) >> 64n;
  const unsignedHigh = (A * B) >> 64n;
  assert.equal(g.s64(64), signedHigh);
  assert.equal(g.u64(72), unsignedHigh);
});

test('mulld keeps the low doubleword of the product', { timeout: 20000 }, async () => {
  const A = 0x0123456789abcdefn;
  const B = 0xfedcba9876543210n;
  const g = await runGuest([
    '  ld   r5, 0(r30)',
    '  ld   r6, 8(r30)',
    '  mulld r4, r5, r6',
    '  std  r4, 64(r30)',
  ].join('\n'), ['0x0123456789abcdef', '0xfedcba9876543210']);
  assert.equal(g.u64(64), BigInt.asUintN(64, A * B));
});

test('the divide family divides the operands', { timeout: 20000 }, async () => {
  const g = await runGuest([
    '  li   r5, 100',
    '  li   r6, 7',
    '  divw  r4, r5, r6',
    '  std  r4, 64(r30)',
    '  divwu r7, r5, r6',
    '  std  r7, 72(r30)',
    '  ld   r8, 0(r30)',
    '  ld   r9, 8(r30)',
    '  divd  r10, r8, r9',
    '  std  r10, 80(r30)',
    '  divdu r11, r8, r9',
    '  std  r11, 88(r30)',
  ].join('\n'), ['0x0000000000000064', '0x0000000000000007']);
  assert.equal(g.u64(64), 14n);
  assert.equal(g.u64(72), 14n);
  assert.equal(g.u64(80), 14n);
  assert.equal(g.u64(88), 14n);
});

// ---------------------------------------------------------------------
// Indexed loads and stores
// ---------------------------------------------------------------------

test('the indexed loads read the effective address RA+RB', { timeout: 20000 }, async () => {
  const g = await runGuest([
    '  li   r5, 8',
    '  lbzx r4, r30, r5',
    '  std  r4, 64(r30)',
    '  lhzx r6, r30, r5',
    '  std  r6, 72(r30)',
    '  lwzx r7, r30, r5',
    '  std  r7, 80(r30)',
    '  ldx  r8, r30, r5',
    '  std  r8, 88(r30)',
  ].join('\n'), ['0x1122334455667788', '0x99aabbccddeeff00']);
  // The guest is big-endian, so the second word starts at offset 8 with
  // the byte 0x99, the halfword 0xbbcc and the word 0xddeeff00.
  assert.equal(g.u64(64), 0x99n);
  assert.equal(g.u64(72), 0x99aan);
  assert.equal(g.u64(80), 0x99aabbccn);
  assert.equal(g.u64(88), 0x99aabbccddeeff00n);
});

test('lhax and lwax sign-extend the halfword and the word', { timeout: 20000 }, async () => {
  const g = await runGuest([
    '  li   r5, 8',
    '  lhax r4, r30, r5',
    '  std  r4, 64(r30)',
    '  lwax r6, r30, r5',
    '  std  r6, 72(r30)',
  ].join('\n'), ['0x1122334480ff7788', '0x8000000000000000']);
  assert.equal(g.u64(64), 0xffffffffffff8000n);
  assert.equal(g.u64(72), 0xffffffff80000000n);
});

test('the indexed update forms write the effective address back into rA', { timeout: 20000 }, async () => {
  const g = await runGuest([
    '  lis  r3, 0x0002',
    '  ori  r3, r3, 0x0000',   // r3 = 0x20000
    '  li   r5, 8',
    '  lwzux r4, r3, r5',      // r3 becomes 0x20008
    '  std  r3, 64(r30)',
    '  std  r4, 72(r30)',
  ].join('\n'), ['0x1122334455667788', '0x99aabbccddeeff00']);
  assert.equal(g.u64(64), 0x20008n);
  assert.equal(g.u64(72), 0x99aabbccn);
});

test('the indexed stores write through RA+RB', { timeout: 20000 }, async () => {
  const g = await runGuest([
    '  li   r5, 16',
    '  li   r6, 0xab',
    '  stbx r6, r30, r5',
    '  lbzx r4, r30, r5',
    '  std  r4, 64(r30)',
    '  li   r7, 0x1234',
    '  sthx r7, r30, r5',
    '  lhzx r8, r30, r5',
    '  std  r8, 72(r30)',
    '  ld   r9, 0(r30)',
    '  stdx r9, r30, r5',
    '  ldx  r10, r30, r5',
    '  std  r10, 80(r30)',
  ].join('\n'), ['0x1122334455667788']);
  assert.equal(g.u64(64), 0xabn);
  assert.equal(g.u64(72), 0x1234n);
  assert.equal(g.u64(80), 0x1122334455667788n);
});

test('sync and lwsync are barriers the recompiler does not have to model', { timeout: 20000 }, async () => {
  // The recompiler runs one guest thread against coherent memory, so the
  // barriers have nothing to order (QEMU's trans_SYNC is a no-op too).
  const g = await runGuest([
    '  li   r5, 7',
    '  sync',
    '  li   r6, 9',
    '  lwsync',
    '  li   r7, 11',
    '  std  r5, 64(r30)',
    '  std  r6, 72(r30)',
    '  std  r7, 80(r30)',
  ].join('\n'));
  assert.equal(g.u64(64), 7n);
  assert.equal(g.u64(72), 9n);
  assert.equal(g.u64(80), 11n);
  // sync is the L=0 form and lwsync the L=1 form of the same opcode.
  assert.equal(dec('sync').name, 'sync');
  assert.equal(dec('lwsync').name, 'lwsync');
  assert.equal(dec('lwsync').word >>> 21 & 3, 1);
  assert.equal(dec('sync').word >>> 21 & 3, 0);
});

// ---------------------------------------------------------------------
// The condition register
// ---------------------------------------------------------------------

test('mfcr copies the packed condition register into a GPR', { timeout: 20000 }, async () => {
  const g = await runGuest([
    '  li   r5, 0',
    '  cmpwi r5, 0, 5',        // CR5 = EQ (0b0010)
    '  mfcr r4',
    '  std  r4, 64(r30)',
  ].join('\n'));
  // CR field 5 lives in bits 28-4*5 .. 31-4*5 of the packed CR.
  assert.equal(crField(g.cr, 5), 0b0010);
  assert.equal(g.u64(64) & 0xffffffffn, BigInt(0b0010 << (28 - 4 * 5)));
});

test('mcrf copies one condition-register field into another', { timeout: 20000 }, async () => {
  const g = await runGuest([
    '  li   r5, 1',
    '  cmpwi r5, 0, 5',        // 1 > 0 -> CR5 = GT
    '  mcrf cr3, cr5',         // CR3 <- CR5
    '  mfcr r4',
    '  std  r4, 64(r30)',
  ].join('\n'));
  assert.equal(crField(g.cr, 3), 0b0100);
  assert.equal(crField(g.cr, 5), 0b0100);
});

test('mtcrf numbers its mask from the most significant bit', { timeout: 20000 }, async () => {
  // mtcrf only looks at the low 32 bits of the source register, so
  // 0x0123456789abcdef contributes the nibbles of 0x89abcdef: the
  // nibble 7 is 0x8, the nibble 3 is 0xc and the nibble 0 is 0xf.
  const g = await runGuest([
    '  ld   r5, 0(r30)',
    '  mtcrf 0x80, r5',         // mask bit 7 selects CR0 and the nibble 7
    '  mfcr r4',
    '  std  r4, 64(r30)',
    '  mtcrf 0x01, r5',         // mask bit 0 selects CR7 and the nibble 0
    '  mfcr r6',
    '  std  r6, 72(r30)',
    '  mtcrf 0x08, r5',         // mask bit 3 selects CR4 and the nibble 3
    '  mfcr r7',
    '  std  r7, 80(r30)',
  ].join('\n'), ['0x0123456789abcdef']);
  assert.equal(crField(g.cr, 0), 0x8);
  assert.equal(crField(g.cr, 7), 0xf);
  assert.equal(crField(g.cr, 4), 0xc);
  // The first mfcr saw only CR0 updated.
  assert.equal(g.u64(64) & 0xffffffffn, 0x80000000n);
  // The second saw CR0 and CR7.
  assert.equal(g.u64(72) & 0xffffffffn, 0x8000000fn);
  // The third saw CR0, CR4 and CR7.
  assert.equal(g.u64(80) & 0xffffffffn, 0x8000c00fn);
});

test('the CR logical instructions combine single CR bits', { timeout: 20000 }, async () => {
  const g = await runGuest([
    '  li   r5, 1',
    '  cmpwi r5, 0, 0',        // 1 > 0 -> CR0 = GT (CR bit 1 is set)
    '  mfcr r6',
    '  std  r6, 64(r30)',
    // CR1: LT <- GT|LT, GT <- GT&EQ, EQ <- GT^EQ, SO <- GT&~EQ
    '  cror   4, 1, 0',
    '  crand  5, 1, 2',
    '  crxor  6, 1, 2',
    '  crandc 7, 1, 2',
    // CR2: LT <- GT|~EQ, GT <- ~(GT&EQ), EQ <- ~(GT|EQ), SO <- ~(GT^EQ)
    '  crorc  8, 1, 2',
    '  crnand 9, 1, 2',
    '  crnor  10, 1, 2',
    '  creqv  11, 1, 2',
    '  mfcr r7',
    '  std  r7, 72(r30)',
  ].join('\n'));
  // The compare left CR0 = GT, so CR0.LT, CR0.EQ and CR0.SO are clear.
  assert.equal(crField(g.cr, 0), 0b0100);
  // CR1 = LT | EQ | SO -> the internal field holds 0b1011.
  assert.equal(crField(g.cr, 1), 0b1011);
  // CR2 = LT | GT -> the internal field holds 0b1100.
  assert.equal(crField(g.cr, 2), 0b1100);
  assert.equal(g.u64(64) & 0xffffffffn, 0x40000000n);
  assert.equal(g.u64(72) & 0xffffffffn, 0x4bc00000n);
  // The bit numbering the instructions use: 0 = LT, 1 = GT, 2 = EQ, 3 = SO.
  assert.equal(crBit(g.cr, 0), 0);
  assert.equal(crBit(g.cr, 1), 1);
  assert.equal(crBit(g.cr, 2), 0);
  assert.equal(crBit(g.cr, 4), 1);
  assert.equal(crBit(g.cr, 5), 0);
  assert.equal(crBit(g.cr, 6), 1);
  assert.equal(crBit(g.cr, 7), 1);
  assert.equal(crBit(g.cr, 8), 1);
  assert.equal(crBit(g.cr, 9), 1);
  assert.equal(crBit(g.cr, 10), 0);
  assert.equal(crBit(g.cr, 11), 0);
});

test('mcrxr moves the XER summary bits into a CR field and clears them', { timeout: 20000 }, async () => {
  const g = await runGuest([
    '  li   r5, 0',
    '  li   r6, 1',
    '  addc r7, r5, r6',        // 0 + 1 -> no carry out, CA = 0
    '  li   r8, -1',
    '  addc r9, r8, r6',        // -1 + 1 -> carry out, CA = 1
    '  mfspr r10, 1',           // read the XER
    '  std  r10, 64(r30)',
    '  mcrxr cr5',              // CR5 <- the XER summary bits
    '  mfcr r11',
    '  std  r11, 72(r30)',
    '  mfspr r12, 1',           // the summary bits are cleared afterwards
    '  std  r12, 80(r30)',
  ].join('\n'));
  assert.ok((g.u64(64) & BigInt(CA)) !== 0n, 'XER[CA] is set by the carrying add');
  // CA lands in the field's bit 1; the field's bit 0 stays clear.
  assert.equal(crField(g.cr, 5), 0b0010);
  assert.equal(g.u64(80) & BigInt(CA), 0n, 'mcrxr clears XER[CA]');
});

// ---------------------------------------------------------------------
// The shift carry
// ---------------------------------------------------------------------

test('srawi sets the carry when a one bit is shifted out of a negative value', { timeout: 20000 }, async () => {
  const g = await runGuest([
    '  li   r5, -15',          // the low word is 0xfffffff1
    '  srawi r4, r5, 4',
    '  std  r4, 64(r30)',
    '  mfspr r6, 1',
    '  std  r6, 72(r30)',
  ].join('\n'));
  // 0xfffffff1 >> 4 is 0xfffffff, sign-extended to 64 bits.
  assert.equal(g.u64(64), 0xffffffffffffffffn);
  assert.ok((g.u64(72) & BigInt(CA)) !== 0n, 'XER[CA] is set');
});

test('srawi with a shift of zero clears the carry', { timeout: 20000 }, async () => {
  const g = await runGuest([
    '  li   r5, 0x000f',
    '  srawi r4, r5, 0',
    '  std  r4, 64(r30)',
    '  mfspr r6, 1',
    '  std  r6, 72(r30)',
  ].join('\n'));
  assert.equal(g.u64(64), 0xfn);
  assert.equal(g.u64(72) & BigInt(CA), 0n, 'XER[CA] is cleared');
});

test('sradi derives the carry from the 64-bit sign bit', { timeout: 20000 }, async () => {
  const g = await runGuest([
    '  ld   r5, 0(r30)',
    '  sradi r4, r5, 4',
    '  std  r4, 64(r30)',
    '  mfspr r6, 1',
    '  std  r6, 72(r30)',
  ].join('\n'), ['0x800000000000000f']);
  // 0x800000000000000f >> 4 (arithmetic) = 0xf800000000000000.
  assert.equal(g.u64(64), 0xf800000000000000n);
  assert.ok((g.u64(72) & BigInt(CA)) !== 0n, 'XER[CA] is set');
});

test('sradi with a shift of zero clears the carry', { timeout: 20000 }, async () => {
  const g = await runGuest([
    '  ld   r5, 0(r30)',
    '  sradi r4, r5, 0',
    '  std  r4, 64(r30)',
    '  mfspr r6, 1',
    '  std  r6, 72(r30)',
  ].join('\n'), ['0x800000000000000f']);
  assert.equal(g.u64(64), 0x800000000000000fn);
  assert.equal(g.u64(72) & BigInt(CA), 0n, 'XER[CA] is cleared');
});

// ---------------------------------------------------------------------
// Decoder and assembler agreement
// ---------------------------------------------------------------------

test('the condition-register instructions decode with the documented fields', () => {
  const m = dec('mcrf cr3, cr5');
  assert.equal(m.name, 'mcrf');
  assert.equal(m.CRFD, 3);
  assert.equal(m.CRFS, 5);

  const x = dec('mcrxr cr7');
  assert.equal(x.name, 'mcrxr');
  assert.equal(x.CRFD, 7);

  // mcrf is an XL form: the opcode is 19 and the extended opcode is 0.
  assert.equal(asmWord('mcrf cr3, cr5') & 0xfc0007ff, (19 << 26) | 0);
  // The destination field sits in bits 23-25 and the source field in
  // bits 18-20.
  assert.equal((asmWord('mcrf cr3, cr5') >>> 23) & 7, 3);
  assert.equal((asmWord('mcrf cr3, cr5') >>> 18) & 7, 5);
  // mcrxr is an X form with the extended opcode 512 and the field in
  // bits 23-25.
  assert.equal(asmWord('mcrxr cr7') & 0xfc0007fe, (31 << 26) | (512 << 1));
  assert.equal((asmWord('mcrxr cr7') >>> 23) & 7, 7);
});

test('sradi splits the shift amount over two fields', () => {
  const d = dec('sradi r5, r9, 37');
  assert.equal(d.name, 'sradi');
  assert.equal(d.RA, 5);
  assert.equal(d.RS, 9);
  assert.equal(d.SH, 37);
  // The low five bits of the shift ride in bits 11-15 and the sixth bit
  // in bit 1 (binutils' insert_sh6).
  assert.equal((asmWord('sradi r5, r9, 37') >>> 11) & 31, 5);
  assert.equal((asmWord('sradi r5, r9, 37') >>> 1) & 1, 1);
});

test('the assembler accepts the cr0..cr7 spelling', () => {
  // A CR field is not a GPR, so it must not be resolved as a symbol.
  assert.equal(asmWord('mcrxr cr0') & 0xfc0007fe, (31 << 26) | (512 << 1));
  assert.throws(() => assemble('.org 0x10000\n  mcrxr cr8'), /unknown symbol/);
});
