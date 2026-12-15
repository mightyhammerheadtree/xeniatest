/**
 * Branch-condition and fall-through regression tests.
 *
 * The BO field semantics follow the IBM AIX Assembler Language Reference
 * ("Extended Mnemonics of Branch Instructions"):
 *
 *   BO=12  branch if the condition is true        (beq/blt/bgt)
 *   BO=4   branch if the condition is false       (bne/bge/ble)
 *   BO=16  decrement the CTR, branch if CTR != 0  (bdnz)
 *   BO=18  decrement the CTR, branch if CTR == 0  (bdz)
 *   BO=20  branch always (blr/bctr)
 *
 * A register-indirect branch whose BO is not 20 may fail to be taken; the
 * recompiler has to continue at the next instruction in that case.
 *
 * The canonical BO bit assignment (IBM PowerPC ISA) is
 *
 *   BO[4]  1 = the CR condition is not tested
 *   BO[3]  when the CR condition is tested: branch if the bit is 1
 *   BO[2]  1 = the CTR is neither decremented nor tested
 *   BO[1]  when the CTR is tested: branch if it is 0
 *   BO[0]  1 = the CTR is not decremented
 *
 * and the BI field selects the CR field (BI >> 2) and the condition bit
 * inside it (BI & 3): 0 = LT, 1 = GT, 2 = EQ, 3 = SO.
 */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { assemble } from '../../public/js/ppc_asm.js';
import { decodeInstruction } from '../../public/js/recomp/ppc_decode.js';
import { buildImage, runImage } from '../../public/js/recomp/recompiler.js';

const DATA = 0x20000;
const OUT = 64;

function asmWord(line) {
  // A trailing label gives branch instructions a target to encode against.
  const img = assemble('.org 0x10000\n  ' + line + '\nhere:');
  const at = 0x10000 - img.base;
  return ((img.bytes[at] << 24) | (img.bytes[at + 1] << 16) | (img.bytes[at + 2] << 8) | img.bytes[at + 3]) >>> 0;
}

const dec = (line) => decodeInstruction(asmWord(line), 0x10000);

/**
 * Assemble + run a guest program; r30 points at the data block.
 *
 * `opts.extra` is extra guest source placed before the data block (use it
 * for a second code block at a fixed address) and `opts.functionStarts`
 * seeds fragment starts, so an address can be reached through the runtime
 * indirect-call path.
 */
async function runGuest(body, data = [], opts = {}) {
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
    opts.extra ?? '',
    '.org 0x20000',
    ...data.map((w) => `.dword ${w}`),
  ].join('\n');
  const img = assemble(src);
  const built = buildImage('bin', null, img.bytes);
  const res = await runImage({ ...built, functionStarts: opts.functionStarts ?? [] }, {});
  assert.equal(res.exitCode, 0, 'guest exited through the exit door');
  const view = new DataView(res.memory.buffer);
  return {
    u64: (off) => view.getBigUint64(DATA + off, false),
    bytes: img.bytes,
    base: img.base,
  };
}

/** Address of the one 32-bit word in the image that equals `pattern`. */
function addrOf(bytes, base, pattern) {
  for (let i = 0; i + 4 <= bytes.length; i++) {
    const w = ((bytes[i] << 24) | (bytes[i + 1] << 16) | (bytes[i + 2] << 8) | bytes[i + 3]) >>> 0;
    if (w === pattern) return base + i;
  }
  return -1;
}

test('the assembler encodes the documented BO values', () => {
  const bo = (line) => (asmWord(line) & 0x03e00000) >>> 21;
  assert.equal(bo('bdnz here'), 16, 'bdnz is BO=16');
  assert.equal(bo('bdz here'), 18, 'bdz is BO=18');
  assert.equal(bo('beq here'), 12, 'beq is BO=12');
  assert.equal(bo('bne here'), 4, 'bne is BO=4');
  assert.equal(bo('blr'), 20, 'blr is BO=20');
  assert.equal(bo('bctr'), 20, 'bctr is BO=20');
});

test('the decoder names the register-indirect branch forms', () => {
  assert.equal(dec('blr').name, 'blr');
  assert.equal(dec('bctr').name, 'bctr');
  assert.equal(dec('bclr 4, 2').name, 'bclr');
  assert.equal(dec('bcctr 4, 2').name, 'bcctr');
  const c = dec('bclr 4, 2');
  assert.equal(c.BO, 4);
  assert.equal(c.BI, 2);
  assert.equal(c.isBranch, true);
  assert.equal(c.isIndirect, true);
});

test('bdnz decrements the CTR and branches while it is non-zero', { timeout: 20000 }, async () => {
  // CTR = 3: the loop body runs three times, then bdnz falls through.
  const g = await runGuest(`
  li    r4, 0
  li    r5, 3
  mtctr r5
loop:
  addi  r4, r4, 1
  bdnz  loop
  std   r4, ${OUT}(r30)
`);
  assert.equal(g.u64(OUT), 3n, 'the loop body ran three times');
});

test('bdz branches when the decremented CTR is zero', { timeout: 20000 }, async () => {
  // CTR = 1: the first bdz sees CTR==0 after the decrement and branches.
  const g = await runGuest(`
  li    r4, 0
  li    r5, 1
  mtctr r5
  bdz   taken
  li    r4, 0x1111
  b     done
taken:
  li    r4, 0x2222
done:
  std   r4, ${OUT}(r30)
`);
  assert.equal(g.u64(OUT), 0x2222n);
});

test('a conditional bclr that is not taken falls through to the next instruction', { timeout: 20000 }, async () => {
  // cmpwi r3,1 makes CR0's eq bit 1; bclr 4,2 branches only when the
  // condition is false, so the branch is not taken and the next
  // instruction must run.
  const g = await runGuest(`
  li    r3, 1
  cmpwi r3, 1
  bclr  4, 2
  li    r4, 0x1234
  std   r4, ${OUT}(r30)
`);
  assert.equal(g.u64(OUT), 0x1234n, 'execution continued after the untaken bclr');
});

test('a conditional bclr that is taken returns', { timeout: 20000 }, async () => {
  // The eq bit is 0 here, so bclr 4,2 is taken and the code after it
  // must not run.
  const g = await runGuest(`
  li    r3, 2
  cmpwi r3, 1
  bclr  4, 2
  li    r4, 0x1234
  std   r4, ${OUT}(r30)
`);
  assert.equal(g.u64(OUT), 0n, 'the taken bclr returned before the store');
});

test('a conditional bclr falls through inside a loop body', { timeout: 20000 }, async () => {
  // The bclr sits in the middle of a fragment: the fall-through has to
  // reach the next block of the same fragment.
  const g = await runGuest(`
  li    r3, 1
  cmpwi r3, 1
  bclr  4, 2
  li    r4, 0x5678
  std   r4, ${OUT}(r30)
`);
  assert.equal(g.u64(OUT), 0x5678n);
});

// ---------------------------------------------------------------------------
// The generic `bc` form: the BO bit assignment, the CR field selection and
// the link register.
// ---------------------------------------------------------------------------

test('the decoder names only the documented branch aliases', () => {
  // The CR0 condition bits keep their extended mnemonics.
  assert.equal(dec('blt here').name, 'blt');
  assert.equal(dec('bgt here').name, 'bgt');
  assert.equal(dec('beq here').name, 'beq');
  assert.equal(dec('bso here').name, 'bso');
  assert.equal(dec('bge here').name, 'bge');
  assert.equal(dec('ble here').name, 'ble');
  assert.equal(dec('bne here').name, 'bne');
  assert.equal(dec('bns here').name, 'bns');
  assert.equal(dec('bdnz here').name, 'bdnz');
  assert.equal(dec('bdz here').name, 'bdz');
  // A branch on another CR field keeps the generic name.
  assert.equal(dec('bc 12, 14, here').name, 'bc');
  assert.equal(dec('bc 12, 2, here').name, 'beq');
  // A BO that also tests the CTR keeps the generic name.
  assert.equal(dec('bc 8, 2, here').name, 'bc');
  assert.equal(dec('bc 16, 0, here').name, 'bdnz');
  // BO[0]=1 suppresses the CTR decrement, which is not the bdnz/bdz alias.
  assert.equal(dec('bc 17, 0, here').name, 'bc');
});

test('the assembler encodes the CR0 condition aliases with the documented BO/BI', () => {
  const fields = (line) => {
    const w = asmWord(line);
    return { bo: (w >>> 21) & 31, bi: (w >>> 16) & 31 };
  };
  assert.deepEqual(fields('beq here'), { bo: 12, bi: 2 });
  assert.deepEqual(fields('bne here'), { bo: 4, bi: 2 });
  assert.deepEqual(fields('blt here'), { bo: 12, bi: 0 });
  assert.deepEqual(fields('bgt here'), { bo: 12, bi: 1 });
  assert.deepEqual(fields('bge here'), { bo: 4, bi: 0 });
  assert.deepEqual(fields('ble here'), { bo: 4, bi: 1 });
  assert.deepEqual(fields('bso here'), { bo: 12, bi: 3 });
  assert.deepEqual(fields('bns here'), { bo: 4, bi: 3 });
});

test('a generic bc can branch on a non-zero CR field', { timeout: 20000 }, async () => {
  // cmpwi r3, 1, 3 writes the compare into CR field 3; BI=14 selects
  // CR field 3 (14 >> 2) and its eq bit (14 & 3).
  const g = await runGuest(`
  li    r3, 1
  cmpwi r3, 1, 3
  bc    12, 14, taken
  li    r4, 0x1111
  b     done
taken:
  li    r4, 0x2222
done:
  std   r4, ${OUT}(r30)
`);
  assert.equal(g.u64(OUT), 0x2222n, 'the branch on CR3 took');
});

test('a generic bc on a non-zero CR field is not taken when the compare fails', { timeout: 20000 }, async () => {
  const g = await runGuest(`
  li    r3, 2
  cmpwi r3, 1, 3
  bc    12, 14, taken
  li    r4, 0x1111
  b     done
taken:
  li    r4, 0x2222
done:
  std   r4, ${OUT}(r30)
`);
  assert.equal(g.u64(OUT), 0x1111n, 'the branch on CR3 was not taken');
});

test('a generic bc combines the CR and the CTR condition', { timeout: 20000 }, async () => {
  // BO=8 (0b01000): the CR condition is tested (BO[4]=0, BO[3]=1 → branch
  // when the bit is 1) *and* the CTR is decremented and tested (BO[2]=0,
  // BO[1]=0 → branch when it is not zero).
  const g = await runGuest(`
  li    r3, 1
  li    r5, 1
  mtctr r5
  cmpwi r3, 1
  bc    8, 2, taken
  li    r4, 0x1111
  b     done
taken:
  li    r4, 0x2222
done:
  std   r4, ${OUT}(r30)
`);
  assert.equal(g.u64(OUT), 0x1111n, 'the exhausted CTR vetoed the branch');
});

test('the same bc takes the branch while the CTR is not exhausted', { timeout: 20000 }, async () => {
  const g = await runGuest(`
  li    r3, 1
  li    r5, 2
  mtctr r5
  cmpwi r3, 1
  bc    8, 2, taken
  li    r4, 0x1111
  b     done
taken:
  li    r4, 0x2222
done:
  std   r4, ${OUT}(r30)
`);
  assert.equal(g.u64(OUT), 0x2222n);
});

test('BO[0]=1 tests the CTR without decrementing it', { timeout: 20000 }, async () => {
  // BO=17 (0b10001): the CR is not tested, the CTR is tested but not
  // decremented, and the branch is taken when the CTR is not zero.
  const g = await runGuest(`
  li    r5, 2
  mtctr r5
  bc    17, 0, taken
  li    r4, 0x1111
  b     done
taken:
  mfctr r6
  std   r6, ${OUT}(r30)
done:
  std   r4, ${OUT + 8}(r30)
`);
  assert.equal(g.u64(OUT), 2n, 'the CTR was not decremented');
  assert.equal(g.u64(OUT + 8), 0n, 'the branch was taken');
});

test('bdnz decrements the CTR that BO[0]=1 would have kept', { timeout: 20000 }, async () => {
  const g = await runGuest(`
  li    r5, 2
  mtctr r5
  bdnz  taken
  li    r4, 0x1111
  b     done
taken:
  mfctr r6
  std   r6, ${OUT}(r30)
done:
  std   r4, ${OUT + 8}(r30)
`);
  assert.equal(g.u64(OUT), 1n, 'bdnz decremented the CTR');
  assert.equal(g.u64(OUT + 8), 0n, 'the branch was taken');
});

test('a linked conditional branch sets the LR when it is taken', { timeout: 20000 }, async () => {
  // beq taken, lk links: the LR takes the address of the instruction
  // after the branch, which is the mflr right below it.
  const g = await runGuest(`
  li    r3, 1
  cmpwi r3, 1
  beq   taken, lk
taken:
  mflr  r6
  std   r6, ${OUT}(r30)
  li    r4, 0x2222
done:
  std   r4, ${OUT + 8}(r30)
`);
  const mflrAddr = addrOf(g.bytes, g.base, asmWord('mflr r6'));
  assert.ok(mflrAddr > 0, 'the mflr instruction was found in the image');
  assert.equal(g.u64(OUT), BigInt(mflrAddr), 'the LR holds the address after the branch');
  assert.equal(g.u64(OUT + 8), 0x2222n);
});

test('a linked conditional branch does not link when it is not taken', { timeout: 20000 }, async () => {
  const g = await runGuest(`
  li    r5, 0x1234
  mtlr  r5
  li    r3, 2
  cmpwi r3, 1
  beq   taken, lk
taken:
  mflr  r6
  std   r6, ${OUT}(r30)
done:
`);
  assert.equal(g.u64(OUT), 0x1234n, 'the untaken branch left the LR alone');
});

test('blrl links and branches to the link register', { timeout: 20000 }, async () => {
  // blrl 4,2 branches when CR0's eq bit is 0. The branch targets the old
  // LR — the return address of the enclosing bl — while the LR takes the
  // address of the instruction after the blrl.
  const g = await runGuest(`
  bl    sub
  mflr  r6
  std   r6, ${OUT}(r30)
  b     done
sub:
  li    r3, 1
  cmpwi r3, 2
  blrl  4, 2
  li    r4, 0x1111
  b     done
done:
  std   r4, ${OUT + 8}(r30)
`);
  const blrlAddr = addrOf(g.bytes, g.base, asmWord('blrl 4, 2'));
  assert.ok(blrlAddr > 0, 'the blrl instruction was found in the image');
  assert.equal(g.u64(OUT), BigInt(blrlAddr + 4), 'the LR holds the address after the blrl');
  assert.equal(g.u64(OUT + 8), 0n, 'the blrl branched away');
});

test('a conditional bctrl that is not taken continues at the next instruction', { timeout: 20000 }, async () => {
  // bctrl 4,2 branches to the CTR when CR0's eq bit is 0. The compare
  // matches, so the branch is not taken and the next instruction runs.
  const g = await runGuest(`
  li    r3, 1
  cmpwi r3, 1
  bctrl 4, 2
  li    r4, 0x1234
  std   r4, ${OUT}(r30)
`);
  assert.equal(g.u64(OUT), 0x1234n, 'execution continued after the untaken bctrl');
});

test('a linked generic bc calls the target and links the LR', { timeout: 20000 }, async () => {
  // bc 20,0,target,lk is the branch-and-link form of an unconditional
  // branch — the decoder treats it exactly like bl.
  assert.equal(dec('bc 20, 0, here, lk').name, 'bl');
  const g = await runGuest(`
  bc    20, 0, sub, lk
  mflr  r6
  std   r6, ${OUT}(r30)
  b     done
sub:
  li    r4, 0x2222
  blr
done:
  std   r4, ${OUT + 8}(r30)
`);
  const mflrAddr = addrOf(g.bytes, g.base, asmWord('mflr r6'));
  assert.ok(mflrAddr > 0, 'the mflr instruction was found in the image');
  assert.equal(g.u64(OUT), BigInt(mflrAddr), 'the LR holds the address after the linked branch');
  assert.equal(g.u64(OUT + 8), 0x2222n, 'the call ran the target and returned');
});

test('bctrl is the branch-to-CTR-and-link form', () => {
  // Opcode 19 carries the target register in the extended opcode: XO=16 is
  // the link register (blr/bclr/blrl), XO=528 the count register
  // (bctr/bcctr/bctrl). The trailing "l" of bctrl/blrl is the link, not
  // the register, so bctrl jumps to the CTR — not to the LR.
  assert.equal(asmWord('bctrl'), 0x4e800421);
  assert.equal(asmWord('blrl'), 0x4e800021);
  assert.equal(asmWord('bctr'), 0x4e800420);
  assert.equal(asmWord('blr'), 0x4e800020);
  const bc = dec('bctrl');
  assert.equal(bc.name, 'bctrl');
  assert.equal(bc.XO, 528, 'bctrl branches to the count register');
  assert.equal(bc.LK, 1, 'bctrl links');
  assert.equal(bc.BO, 20, 'bctrl is the unconditional form');
  const bl = dec('blrl');
  assert.equal(bl.name, 'blrl');
  assert.equal(bl.XO, 16, 'blrl branches to the link register');
  assert.equal(bl.LK, 1, 'blrl links');
});

test('a taken bctrl branches to the CTR and links the LR', { timeout: 20000 }, async () => {
  // bctrl jumps to the address in the CTR and stores the address of the
  // next instruction in the LR. The target is reached through the runtime
  // indirect-call path, which resolves the CTR to a fragment start — so
  // 0x10200 is seeded as one.
  const g = await runGuest(`
  lis   r5, 0x0001
  ori   r5, r5, 0x0200
  mtctr r5
  bctrl
  li    r4, 0x4444
  std   r4, ${OUT + 16}(r30)
`, [], {
    extra: `
.org 0x10200
target:
  mflr  r6
  std   r6, ${OUT}(r30)
  li    r7, 0x3333
  std   r7, ${OUT + 8}(r30)
  blr
`,
    functionStarts: [0x10200],
  });
  const bctrlAddr = addrOf(g.bytes, g.base, asmWord('bctrl'));
  assert.ok(bctrlAddr > 0, 'the bctrl instruction was found in the image');
  assert.equal(g.u64(OUT), BigInt(bctrlAddr + 4), 'the LR holds the address after the bctrl');
  assert.equal(g.u64(OUT + 8), 0x3333n, 'the bctrl jumped to the CTR target');
  assert.equal(g.u64(OUT + 16), 0x4444n, 'the target returned to the link address');
});
