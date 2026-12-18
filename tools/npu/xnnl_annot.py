#!/usr/bin/env python3
"""Annotate aarch64 disassembly of an ELF with resolved string/const addresses.

Usage: xnnl_annot.py ELF START END [--exports exports.txt]
Prints instructions with resolved adrp+add (and adr) targets shown as
  -> 0x... "string"  (escaping non-printables). Also resolves bl targets to
export names when given.
"""
import sys, struct, re
from capstone import Cs, CS_ARCH_ARM64, CS_MODE_ARM
from capstone.arm64 import ARM64_OP_REG, ARM64_OP_IMM

def load_elf(path):
    d = open(path, 'rb').read()
    phoff, = struct.unpack_from('<Q', d, 0x20)
    phentsize, phnum = struct.unpack_from('<HH', d, 0x36)
    segs = []
    for i in range(phnum):
        off = phoff + i * phentsize
        p_type, p_flags, p_offset, p_vaddr, p_paddr, p_filesz, p_memsz, p_align = struct.unpack_from('<IIQQQQQQ', d, off)
        if p_type == 1:
            segs.append((p_vaddr, p_vaddr + p_filesz, p_offset))
    return d, segs

def vread(d, segs, va, n=128):
    for a, b, off in segs:
        if a <= va < b:
            o = off + (va - a)
            return d[o:o + n]
    return b''

def cstr(d, segs, va):
    raw = vread(d, segs, va, 256)
    z = raw.find(b'\0')
    if z >= 0:
        raw = raw[:z]
    try:
        s = raw.decode('utf-8')
    except UnicodeDecodeError:
        s = raw.decode('latin1')
    return s

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('elf')
    ap.add_argument('start', type=lambda x: int(x, 0))
    ap.add_argument('end', type=lambda x: int(x, 0))
    ap.add_argument('--exports')
    ap.add_argument('--no-strings', action='store_true')
    a = ap.parse_args()
    d, segs = load_elf(a.elf)
    md = Cs(CS_ARCH_ARM64, CS_MODE_ARM)
    md.detail = True
    exp = {}
    if a.exports:
        for line in open(a.exports):
            p = line.split()
            if len(p) >= 3 and p[0].startswith('00'):
                try:
                    exp[int(p[0], 16)] = p[2]
                except ValueError:
                    pass
    # find file offset for start
    off = None
    for s0, s1, o in segs:
        if s0 <= a.start < s1:
            off = o + (a.start - s0)
            break
    if off is None:
        sys.exit('start not in LOAD segment')
    regs = {}
    for ins in md.disasm(d[off:off + (a.end - a.start)], a.start):
        note = ''
        m = ins.mnemonic
        ops = ins.operands
        if m in ('adrp',) and len(ops) == 2 and ops[0].type == ARM64_OP_REG and ops[1].type == ARM64_OP_IMM:
            regs[ins.reg_name(ops[0].reg)] = ops[1].imm & ~0xfff
        elif m == 'adr' and len(ops) == 2 and ops[0].type == ARM64_OP_REG and ops[1].type == ARM64_OP_IMM:
            va = ops[1].imm
            s = cstr(d, segs, va)
            if s and all(32 <= ord(c) < 127 or c in '\n\t' for c in s[:80]):
                note = f'  ; -> 0x{va:x} "{s[:100]}"'
            regs[ins.reg_name(ops[0].reg)] = va
        elif m in ('add', 'ldr', 'ldrb', 'ldrh', 'ldrsw') and len(ops) >= 2 and ops[0].type == ARM64_OP_REG and ops[1].type == ARM64_OP_REG:
            rn = ins.reg_name(ops[1].reg)
            imm = 0
            if len(ops) >= 3 and ops[2].type == ARM64_OP_IMM and not (ins.reg_name(ops[2].reg) if ops[2].type == ARM64_OP_REG else ''):
                imm = ops[2].imm
            if m == 'add' and rn in regs:
                va = regs[rn] + imm
                regs[ins.reg_name(ops[0].reg)] = va
                if not a.no_strings:
                    s = cstr(d, segs, va)
                    if s and all(32 <= ord(c) < 127 or c in '\n\t' for c in s[:120]):
                        note = f'  ; -> 0x{va:x} "{s[:120]}"'
                    elif 0x1000 <= va < 0x900000:
                        note = f'  ; -> 0x{va:x}'
        elif m == 'bl' and len(ops) == 1 and ops[0].type == ARM64_OP_IMM:
            t = ops[0].imm
            if t in exp:
                note = f'  ; -> {exp[t]}'
        out = f'{ins.address:08x}: {ins.mnemonic:8s} {ins.op_str}{note}'
        print(out)

if __name__ == '__main__':
    main()
