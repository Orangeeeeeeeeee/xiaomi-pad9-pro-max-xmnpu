#!/usr/bin/env python3
"""Fast single-pass ADRP+ADD / ADRP+(LDR|STR) cross-reference index for libxnnl.so.

The stock aarch64.Image.find_xrefs re-disassembles the whole .text for every
query; this builds the index once and caches it as JSON.
"""
import json, os, sys
from capstone import Cs, CS_ARCH_ARM64, CS_MODE_ARM
from capstone.arm64 import ARM64_OP_REG, ARM64_OP_IMM, ARM64_OP_MEM

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
LIB = os.environ.get("XNNL_SO", os.path.join(ROOT, "rom/vendor_root/lib64/libxnnl.so"))
CACHE = os.path.join(ROOT, "artifacts/xnnl/fastxref_index.json")


def build(lib=LIB, cache=CACHE):
    from elftools.elf.elffile import ELFFile
    md = Cs(CS_ARCH_ARM64, CS_MODE_ARM)
    md.detail = True
    idx = {}
    with open(lib, "rb") as f:
        elf = ELFFile(f)
        for s in elf.iter_sections():
            if not (s['sh_flags'] & 4) or s.name != '.text':
                continue
            data = s.data()
            base = s['sh_addr']
            adrp = {}  # reg -> page base
            last_adrp = {}  # reg -> va of adrp
            for ins in md.disasm(data, base):
                m = ins.mnemonic
                ops = ins.operands
                if m == 'adrp' and len(ops) == 2 and ops[0].type == ARM64_OP_REG and ops[1].type == ARM64_OP_IMM:
                    rn = ins.reg_name(ops[0].reg)
                    adrp[rn] = ops[1].imm
                    last_adrp[rn] = ins.address
                    continue
                if m == 'adr' and len(ops) == 2 and ops[0].type == ARM64_OP_REG and ops[1].type == ARM64_OP_IMM:
                    rn = ins.reg_name(ops[0].reg)
                    adrp[rn] = ops[1].imm
                    last_adrp[rn] = ins.address
                    continue
                tgt = None
                if m in ('add', 'adds') and len(ops) == 3 and ops[1].type == ARM64_OP_REG and ops[2].type == ARM64_OP_IMM:
                    rn = ins.reg_name(ops[1].reg)
                    if rn in adrp:
                        tgt = adrp[rn] + ops[2].imm
                elif m in ('ldr', 'ldrb', 'ldrh', 'ldrsw', 'str', 'strb', 'strh', 'ldp', 'stp') and len(ops) >= 2:
                    if ops[1].type == ARM64_OP_MEM:
                        rn = ins.reg_name(ops[1].mem.base)
                        if rn in adrp and ops[1].mem.index == 0:
                            tgt = adrp[rn] + ops[1].mem.disp
                if tgt is not None:
                    idx.setdefault(str(tgt), []).append([ins.address, m, ins.op_str])
    with open(cache, "w") as f:
        json.dump(idx, f)
    return idx


def load(lib=LIB, cache=CACHE):
    if os.path.exists(cache) and os.path.getmtime(cache) >= os.path.getmtime(lib):
        with open(cache) as f:
            return json.load(f)
    return build(lib, cache)


def xrefs(idx, va):
    return idx.get(str(va), [])


if __name__ == '__main__':
    idx = load()
    for a in sys.argv[1:]:
        va = int(a, 0)
        print(f"== target {va:#x}: {len(xrefs(idx, va))} refs")
        for va2, m, o in xrefs(idx, va)[:40]:
            print(f"  {va2:08x}: {m:6s} {o}")
