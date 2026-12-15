/**
 * 64-bit rotate-and-mask tests (rldicl / rldicr / rldic / rldimi / rldcl /
 * rldcr).
 *
 * The encodings follow the IBM AIX Assembler Language Reference bit tables
 * for the MD-form (opcode 30, immediate shift) and the MDS-form (opcode 30,
 * register shift); xenia's tools/ppc-instructions.xml lists the same base
 * opcodes (0x78000000 / 0x04 / 0x08 / 0x0c / 0x10 / 0x12).
 *
 * The execution cases compute the expected results by hand from the ISA
 * definitions so a regression in the lifter cannot hide behind a shared
 * helper.
 */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { assemble } from '../../public/js/ppc_asm.js';
import { decodeInstruction } from '../../public/js/recomp/ppc_decode.js';
import { buildImage, runImage } from '../../public/js/recomp/recompiler.js';

const DATA = 0x20000;
const OUT = 64;

/** Assemble one instruction and return its 32-bit word. */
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
  };
}

// A source value with every byte distinct: 0x0123456789abcdef.
const SRC = '0x0123456789abcdef';

test('the MD-form decodes the shift amount and the mask field', () => {
  // The MD-form keeps a 3-bit extended opcode in bits 2-4 and SH[5] in bit 1,
  // so a rotate of 32 or more bits must still decode as the right mnemonic.
  const icl = dec('rldicl r1, r2, 32, 40');
  assert.equal(icl.name, 'rldicl');
  assert.equal(icl.SH, 32);
  assert.equal(icl.MB, 40);
  assert.equal(icl.RA, 1);
  assert.equal(icl.RS, 2);

  const icr = dec('rldicr r3, r4, 63, 21');
  assert.equal(icr.name, 'rldicr');
  assert.equal(icr.SH, 63);
  assert.equal(icr.ME, 21);

  const ic = dec('rldic r5, r6, 8, 16');
  assert.equal(ic.name, 'rldic');
  assert.equal(ic.SH, 8);
  assert.equal(ic.MB, 16);

  const imi = dec('rldimi r7, r8, 12, 20');
  assert.equal(imi.name, 'rldimi');
  assert.equal(imi.SH, 12);
  assert.equal(imi.MB, 20);
});

test('the MDS-form decodes the shift-amount register and the mask field', () => {
  const cl = dec('rldcl r1, r2, r3, 40');
  assert.equal(cl.name, 'rldcl');
  assert.equal(cl.RB, 3);
  assert.equal(cl.MB, 40);
  assert.equal(cl.SH, undefined, 'the MDS-form has no immediate shift');

  const cr = dec('rldcr r4, r5, r6, 31');
  assert.equal(cr.name, 'rldcr');
  assert.equal(cr.RB, 6);
  assert.equal(cr.ME, 31);
});

test('the rotate opcodes are the ones the ISA assigns', () => {
  // MD-form: rldicl 0, rldicr 1, rldic 2, rldimi 3 (bits 2-4).
  // MDS-form: rldcl 8, rldcr 9 (bits 1-4).
  assert.equal(asmWord('rldicl r1, r2, 0, 0') & 0x1c, 0);
  assert.equal(asmWord('rldicr r1, r2, 0, 0') & 0x1c, 0x04);
  assert.equal(asmWord('rldic r1, r2, 0, 0') & 0x1c, 0x08);
  assert.equal(asmWord('rldimi r1, r2, 0, 0') & 0x1c, 0x0c);
  assert.equal(asmWord('rldcl r1, r2, r3, 0') & 0x1e, 0x10);
  assert.equal(asmWord('rldcr r1, r2, r3, 0') & 0x1e, 0x12);
});

test('rldicl rotates left and clears the high-order bits', async () => {
  const g = await runGuest(`
  ld   r2, 0(r30)
  rldicl r1, r2, 8, 32
  std  r1, ${OUT}(r30)
`, [SRC]);
  // rotl(0x0123456789abcdef, 8) = 0x23456789abcdef01; MB = 32 keeps the
  // low-order 32 bits (IBM bits 32..63) and clears the high-order 32.
  assert.equal(g.u64(OUT), 0xabcdef01n);
});

test('rldicr rotates left and clears the low-order bits', async () => {
  const g = await runGuest(`
  ld   r2, 0(r30)
  rldicr r1, r2, 8, 15
  std  r1, ${OUT}(r30)
`, [SRC]);
  // ME = 15 keeps IBM bits 0..15, the high-order 16 bits of the rotation.
  assert.equal(g.u64(OUT), 0x2345000000000000n);
});

test('rldic masks the field MB..63-SH', async () => {
  const g = await runGuest(`
  ld   r2, 0(r30)
  rldic r1, r2, 8, 16
  std  r1, ${OUT}(r30)
`, [SRC]);
  // IBM bits 16..55 of 0x23456789abcdef01, i.e. conventional bits 8..47.
  assert.equal(g.u64(OUT), 0x00006789abcdef00n);
});

test('rldimi inserts the masked bits into the target register', async () => {
  const g = await runGuest(`
  ld   r2, 0(r30)
  ld   r3, 8(r30)
  rldimi r3, r2, 8, 16
  std  r3, ${OUT}(r30)
`, [SRC, '0xffffffffffffffff']);
  // The masked field replaces the matching field of rA; the other bits of
  // rA (all ones here) are preserved.
  assert.equal(g.u64(OUT), 0xffff6789abcdefffn);
});

test('rldcl and rldcr take the shift amount from a register', async () => {
  const g = await runGuest(`
  ld   r2, 0(r30)
  li   r4, 8
  rldcl r1, r2, r4, 32
  std  r1, ${OUT}(r30)
  rldcr r5, r2, r4, 15
  std  r5, ${OUT + 8}(r30)
`, [SRC]);
  assert.equal(g.u64(OUT), 0xabcdef01n);        // rldcl: same mask as rldicl
  assert.equal(g.u64(OUT + 8), 0x2345000000000000n); // rldcr: same as rldicr
});

test('the rotate forms match the documented extended mnemonics', async () => {
  // AIX: sldi RA,RS,n = rldicr RA,RS,n,63-n and srdi RA,RS,n = rldicl
  // RA,RS,64-n,n. Both are plain logical shifts of the 64-bit value.
  const g = await runGuest(`
  ld   r2, 0(r30)
  rldicr r1, r2, 8, 55
  std  r1, ${OUT}(r30)
  rldicl r3, r2, 56, 8
  std  r3, ${OUT + 8}(r30)
`, [SRC]);
  assert.equal(g.u64(OUT), 0x23456789abcdef00n);   // SRC << 8
  assert.equal(g.u64(OUT + 8), 0x000123456789abcdn); // SRC >> 8
});

test('a rotate by 0 leaves the value untouched when the mask is full', async () => {
  const g = await runGuest(`
  ld   r2, 0(r30)
  rldicl r1, r2, 0, 0
  std  r1, ${OUT}(r30)
`, [SRC]);
  assert.equal(g.u64(OUT), 0x0123456789abcdefn);
});

test('the rotate forms set CR0 only when Rc is set', async () => {
  // Rc=0 (the default) must leave CR0 alone; the CR bit is the instruction's
  // bit 0, which the assembler exposes as a trailing '.' on the mnemonic.
  const g = await runGuest(`
  li   r3, 0
  cmpd r3, r3, 0        // CR0 = EQ
  ld   r2, 0(r30)
  rldicl r1, r2, 8, 32  // Rc = 0 -> CR0 untouched
  std  r1, ${OUT}(r30)
`, [SRC]);
  const cr0 = (g.cr >>> 28) & 0xf;
  assert.equal(cr0, 0b0010, 'CR0 still holds the earlier EQ result');
});

// ---------------------------------------------------------------------------
// 32-bit rotate-and-mask (rlwinm / rlwimi / rlwnm)
// ---------------------------------------------------------------------------
//
// MB and ME are IBM bit numbers, where bit 0 is the *most significant* bit
// of the register: the mask has 1s from MB through ME and wraps around when
// MB > ME (IBM AIX Assembler Language Reference, rlwinm). The 32-bit forms
// operate on the low 32 bits of the source register.

/** The low 32 bits of the test source value. */
const LOW32 = 0x89abcdefn;

test('the M-form decodes the rotate fields', () => {
  const m = dec('rlwinm r1, r2, 8, 16, 31');
  assert.equal(m.name, 'rlwinm');
  assert.equal(m.SH, 8);
  assert.equal(m.MB, 16);
  assert.equal(m.ME, 31);
  assert.equal(m.RA, 1, 'rA is the destination');
  assert.equal(m.RS, 2, 'rS is the source');

  // rlwnm is opcode 23 (opcode 22 is unused).
  const n = dec('rlwnm r1, r2, r3, 4, 20');
  assert.equal(n.name, 'rlwnm');
  assert.equal(n.RA, 1);
  assert.equal(n.RS, 2);
  assert.equal(n.RB, 3, 'rB holds the shift amount');
  assert.equal(n.MB, 4);
  assert.equal(n.ME, 20);
});

test('rlwinm masks the high-order bits when MB is set', async () => {
  // clrlwi r1,r2,16 = rlwinm r1,r2,0,16,31 keeps the low-order 16 bits.
  const g = await runGuest(`
  ld   r2, 0(r30)
  rlwinm r1, r2, 0, 16, 31
  std  r1, ${OUT}(r30)
`, [SRC]);
  assert.equal(g.u64(OUT), LOW32 & 0xffffn);
});

test('rlwinm masks the low-order bits when ME is set', async () => {
  // clrrwi r1,r2,16 = rlwinm r1,r2,0,0,15 keeps the high-order 16 bits.
  const g = await runGuest(`
  ld   r2, 0(r30)
  rlwinm r1, r2, 0, 0, 15
  std  r1, ${OUT}(r30)
`, [SRC]);
  assert.equal(g.u64(OUT), LOW32 & 0xffff0000n);
});

test('rlwinm wraps the mask when MB is past ME', async () => {
  // MB = 29, ME = 6: 1s in IBM bits 29..31 and 0..6, i.e. the mask
  // 0xfe000007 in the conventional bit order.
  const g = await runGuest(`
  ld   r2, 0(r30)
  rlwinm r1, r2, 0, 29, 6
  std  r1, ${OUT}(r30)
`, [SRC]);
  assert.equal(g.u64(OUT), LOW32 & 0xfe000007n);
});

test('rlwinm matches the documented slwi and srwi aliases', async () => {
  const g = await runGuest(`
  ld   r2, 0(r30)
  rlwinm r1, r2, 8, 0, 23
  std  r1, ${OUT}(r30)
  rlwinm r3, r2, 24, 8, 31
  std  r3, ${OUT + 8}(r30)
`, [SRC]);
  assert.equal(g.u64(OUT), (LOW32 << 8n) & 0xffffffffn, 'slwi is a left shift');
  assert.equal(g.u64(OUT + 8), LOW32 >> 8n, 'srwi is a right shift');
});

test('slwi and srwi assemble to the documented forms', () => {
  // slwi r1,r2,8 = rlwinm r1,r2,8,0,23
  assert.equal(asmWord('slwi r1, r2, 8'), asmWord('rlwinm r1, r2, 8, 0, 23'));
  // srwi r1,r2,8 = rlwinm r1,r2,24,8,31
  assert.equal(asmWord('srwi r1, r2, 8'), asmWord('rlwinm r1, r2, 24, 8, 31'));
});

test('rlwimi inserts the masked bits and keeps the rest', async () => {
  const g = await runGuest(`
  ld   r2, 0(r30)
  ld   r3, 8(r30)
  rlwimi r3, r2, 0, 16, 31
  std  r3, ${OUT}(r30)
`, [SRC, '0xffffffffffffffff']);
  // The masked field of r3 is replaced by the low 16 bits of r2; every
  // other bit of r3 keeps its value.
  assert.equal(g.u64(OUT), ((0xffffffffffffffffn & ~0xffffn) | (LOW32 & 0xffffn)));
});

test('rlwnm rotates by the register shift amount', async () => {
  const g = await runGuest(`
  ld   r2, 0(r30)
  li   r4, 8
  rlwnm r1, r2, r4, 0, 23
  std  r1, ${OUT}(r30)
`, [SRC]);
  // The same result as slwi r1,r2,8.
  assert.equal(g.u64(OUT), (LOW32 << 8n) & 0xffffffffn);
});
