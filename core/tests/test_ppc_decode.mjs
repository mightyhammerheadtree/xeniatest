/**
 * Decoder and assembler agreement tests for the scalar floating-point and
 * compare instructions.
 *
 * Every case pins an encoding that the IBM AIX Assembler Language Reference
 * documents (operand roles and extended opcodes) and xenia's
 * tools/ppc-instructions.xml agrees with, so a decoder change that silently
 * moves an operand between fields fails here instead of in a guest.
 */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { decodeInstruction } from '../../public/js/recomp/ppc_decode.js';
import { assemble } from '../../public/js/ppc_asm.js';

const dec = (word) => decodeInstruction(word >>> 0, 0x10000);

/** Assemble one instruction and return its 32-bit word. */
function asmWord(line) {
  const img = assemble('.org 0x10000\n  ' + line);
  const bytes = img.bytes;
  // The assembler returns the bytes from img.base; the instruction sits at
  // the .org offset.
  const at = 0x10000 - img.base;
  return ((bytes[at] << 24) | (bytes[at + 1] << 16) | (bytes[at + 2] << 8) | bytes[at + 3]) >>> 0;
}

test('A-form floating point decodes with a non-zero FRC field', () => {
  // fmadd f1, f2, f3, f4 — the multiplier is in FRC (bits 10-6).
  const word = asmWord('fmadd f1, f2, f3, f4');
  const insn = dec(word);
  assert.equal(insn.name, 'fmadd');
  assert.equal(insn.FRT, 1);
  assert.equal(insn.FRA, 2);
  assert.equal(insn.FRB, 4);
  assert.equal(insn.FRC, 3, 'FRC must survive the decode');
});

test('A-form operand roles follow the IBM AIX reference', () => {
  // fadd/fsub/fdiv read FRA and FRB; FRC is reserved.
  const add = dec(asmWord('fadd f1, f2, f3'));
  assert.equal(add.name, 'fadd');
  assert.equal(add.FRA, 2);
  assert.equal(add.FRB, 3);
  assert.equal(add.FRC, 0, 'FRC is reserved for fadd');

  // fmul reads FRA and FRC; FRB is reserved.
  const mul = dec(asmWord('fmul f1, f2, f3'));
  assert.equal(mul.name, 'fmul');
  assert.equal(mul.FRA, 2);
  assert.equal(mul.FRB, 0, 'FRB is reserved for fmul');
  assert.equal(mul.FRC, 3);

  // fsel takes its third operand from FRC (the "true" value) and its
  // fourth from FRB (the "false" value) — the IBM AIX syntax is
  // `fsel FRT, FRA, FRC, FRB`.
  const sel = dec(asmWord('fsel f1, f2, f3, f4'));
  assert.equal(sel.name, 'fsel');
  assert.equal(sel.FRA, 2);
  assert.equal(sel.FRC, 3);
  assert.equal(sel.FRB, 4);

  // The fused forms multiply FRA by FRC and add/subtract FRB.
  const madd = dec(asmWord('fmadd f1, f2, f3, f4'));
  assert.equal(madd.FRA, 2);
  assert.equal(madd.FRB, 4);
  assert.equal(madd.FRC, 3);
});

test('X-form floating point decodes with the right source field', () => {
  // fmr/fneg/fabs/fnabs/frsp/fsqrt read FRB.
  for (const [mnemonic, name] of [
    ['fmr f1, f2', 'fmr'],
    ['fneg f1, f2', 'fneg'],
    ['fabs f1, f2', 'fabs'],
    ['fnabs f1, f2', 'fnabs'],
    ['frsp f1, f2', 'frsp'],
    ['fsqrt f1, f2', 'fsqrt'],
  ]) {
    const insn = dec(asmWord(mnemonic));
    assert.equal(insn.name, name);
    assert.equal(insn.FRT, 1);
    assert.equal(insn.FRB, 2, `${name} must read FRB`);
  }
});

test('fp compares expose the CR field', () => {
  const insn = dec(asmWord('fcmpu 3, f1, f2'));
  assert.equal(insn.name, 'fcmpu');
  assert.equal(insn.CRFD, 3, 'CRFD lives in bits 23-25');
  assert.equal(insn.FRA, 1);
  assert.equal(insn.FRB, 2);
  const ordered = dec(asmWord('fcmpo 5, f1, f2'));
  assert.equal(ordered.name, 'fcmpo');
  assert.equal(ordered.CRFD, 5);
});

test('cmp/cmpl decode the L bit and the CR field', () => {
  const w = dec(asmWord('cmpw r3, r4, 1'));
  assert.equal(w.name, 'cmp');
  assert.equal(w.CRFD, 1);
  assert.equal(w.L, 0, 'L = 0 truncates to 32 bits');
  assert.equal(w.RA, 3);
  assert.equal(w.RB, 4);

  const d = dec(asmWord('cmpd r3, r4, 1'));
  assert.equal(d.name, 'cmp');
  assert.equal(d.L, 1, 'L = 1 compares the full 64 bits');

  const lu = dec(asmWord('cmpld r3, r4, 2'));
  assert.equal(lu.name, 'cmpl');
  assert.equal(lu.L, 1);
  assert.equal(lu.CRFD, 2);
});

test('cmp/cmpl decode a non-zero CR field', () => {
  const insn = dec(asmWord('cmpd r3, r4, 5'));
  assert.equal(insn.CRFD, 5, 'CRFD is bits 23-25, not the shifted form');
});

test('cmpi/cmpli decode the CR field and the L bit', () => {
  const insn = dec(asmWord('cmpwi r3, 1, 4'));
  assert.equal(insn.CRFD, 4);
  assert.equal(insn.L, 0);
  const d = dec(asmWord('cmpdi r3, 1, 4'));
  assert.equal(d.CRFD, 4);
  assert.equal(d.L, 1);
});

test('assembler and decoder agree on the FP encodings', () => {
  const cases = [
    ['fadd f1, f2, f3', 'fadd', { FRT: 1, FRA: 2, FRB: 3 }],
    ['fsub f1, f2, f3', 'fsub', { FRT: 1, FRA: 2, FRB: 3 }],
    ['fmul f1, f2, f3', 'fmul', { FRT: 1, FRA: 2, FRC: 3 }],
    ['fdiv f1, f2, f3', 'fdiv', { FRT: 1, FRA: 2, FRB: 3 }],
    ['fmadd f1, f2, f3, f4', 'fmadd', { FRT: 1, FRA: 2, FRB: 4, FRC: 3 }],
    ['fmsub f1, f2, f3, f4', 'fmsub', { FRT: 1, FRA: 2, FRB: 4, FRC: 3 }],
    ['fnmadd f1, f2, f3, f4', 'fnmadd', { FRT: 1, FRA: 2, FRB: 4, FRC: 3 }],
    ['fnmsub f1, f2, f3, f4', 'fnmsub', { FRT: 1, FRA: 2, FRB: 4, FRC: 3 }],
    ['fsel f1, f2, f3, f4', 'fsel', { FRT: 1, FRA: 2, FRC: 3, FRB: 4 }],
    ['fadds f1, f2, f3', 'fadds', { FRT: 1, FRA: 2, FRB: 3 }],
    ['fmuls f1, f2, f3', 'fmuls', { FRT: 1, FRA: 2, FRC: 3 }],
    ['fmr f1, f2', 'fmr', { FRT: 1, FRB: 2 }],
    ['fneg f1, f2', 'fneg', { FRT: 1, FRB: 2 }],
    ['fabs f1, f2', 'fabs', { FRT: 1, FRB: 2 }],
    ['fnabs f1, f2', 'fnabs', { FRT: 1, FRB: 2 }],
    ['frsp f1, f2', 'frsp', { FRT: 1, FRB: 2 }],
    ['fsqrt f1, f2', 'fsqrt', { FRT: 1, FRB: 2 }],
  ];
  for (const [line, name, fields] of cases) {
    const insn = dec(asmWord(line));
    assert.equal(insn.name, name, line);
    for (const [k, v] of Object.entries(fields)) assert.equal(insn[k], v, `${line}: ${k}`);
  }
});

test('assembler and decoder agree on the compare encodings', () => {
  const cases = [
    ['cmpw r3, r4, 1', 'cmp', { CRFD: 1, L: 0, RA: 3, RB: 4 }],
    ['cmpd r3, r4, 1', 'cmp', { CRFD: 1, L: 1, RA: 3, RB: 4 }],
    ['cmplw r3, r4, 2', 'cmpl', { CRFD: 2, L: 0, RA: 3, RB: 4 }],
    ['cmpld r3, r4, 2', 'cmpl', { CRFD: 2, L: 1, RA: 3, RB: 4 }],
    ['fcmpu 3, f1, f2', 'fcmpu', { CRFD: 3, FRA: 1, FRB: 2 }],
    ['fcmpo 5, f1, f2', 'fcmpo', { CRFD: 5, FRA: 1, FRB: 2 }],
  ];
  for (const [line, name, fields] of cases) {
    const insn = dec(asmWord(line));
    assert.equal(insn.name, name, line);
    for (const [k, v] of Object.entries(fields)) assert.equal(insn[k], v, `${line}: ${k}`);
  }
});
