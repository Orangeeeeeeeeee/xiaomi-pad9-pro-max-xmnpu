#!/usr/bin/env python3
"""
xmnpu_isa.py -- first-pass static disassembler / encoding explorer for xmnpu
(XRing O3 NPU) kernel machine code (``.k_text.<kernel>`` sections).

Status: PATCHY / EVIDENCE-DRIVEN DRAFT (see notes/xmnpu-isa-draft.md).
It decodes the *fields* that are supported by corpus evidence (register index,
32/16-bit immediates, byte offsets, dtype/width bits, branch displacement) and
classifies instructions by major opcode family.  It does NOT yet know the
mnemonic of most opcodes -- names such as ``V_OP``/``S_ALU`` are family labels,
not verified instruction names.  Every guess carries a confidence tag.

Instruction word format (little endian, 8 bytes = one 64-bit word):

    bits 63..56  b7   major opcode / class           (e.g. 0x70, 0xd2, 0xd4)
    bits 55..52  b6h  sub-opcode / dtype flag nibble  (e.g. 0x702 vs 0x700 = fp32 vs other)
    bits 51..48  b6l  register[7:4]  (when b6h != 0xf)
    bits 47..44  b5h  register[3:0]  (or sub-op for branches)
    bits 43..40  b5l  aux nibble (almost always 0xf = "default/none")
    bits 39..32  b4   sub-op / mode byte
    bits 31..0   low  immediate / offset / packed fields (format depends on op)

Usage:
  python3 tools/xmnpu_isa.py ELF_OR_DIR                       # disassemble all kernels
  python3 tools/xmnpu_isa.py ELF --kernel copyKernel           # filter (substring)
  python3 tools/xmnpu_isa.py DIR --stats                       # corpus statistics
  python3 tools/xmnpu_isa.py DIR --fit                         # reg-space fit evidence
  python3 tools/xmnpu_isa.py DIR --diff unaryABSFloat unaryABSHalf
  python3 tools/xmnpu_isa.py DIR --suspicious                  # only anomalies
  python3 tools/xmnpu_isa.py DIR --list                        # kernel names + sizes
  python3 tools/xmnpu_isa.py ELF --json out.json               # machine readable
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import struct
import sys
from collections import Counter, defaultdict

try:
    from elftools.elf.elffile import ELFFile
except Exception:  # pragma: no cover
    ELFFile = None

SHT_K_ABI = 0x70000030
SHT_K_INFO = 0x70000031
SHT_K_ARG = 0x70000032

NOP_WORD = 0xD400000000000000
EXIT_WORD = 0xD400000100000000

DT_NAMES = {0: "u8", 1: "u16", 2: "u32", 3: "u64"}
MODE_NAMES = {0: "inline", 1: "mem"}


# --------------------------------------------------------------------------
# ELF loading
# --------------------------------------------------------------------------
def _decode_resource(w):
    return {
        "raw": w,
        "sreg": w & 0xFF,
        "vreg": (w >> 8) & 0x1FF,
        "dsmem": (w >> 17) & 0x7FF,
    }


def _decode_arg(u):
    return {
        "raw": u,
        "slot": u & 0xFF,
        "dtype": (u >> 8) & 0xF,
        "size": 1 << ((u >> 8) & 0x3),
        "dtype_name": DT_NAMES.get((u >> 8) & 0xF, "?%d" % ((u >> 8) & 0xF)),
        "mode": (u >> 12) & 0xF,
        "mode_name": MODE_NAMES.get((u >> 12) & 0xF, "?%d" % ((u >> 12) & 0xF)),
    }


def load_elf(path):
    """Return dict: elf, kernels{name: {words, raw, abi, info, args}}."""
    if ELFFile is None:
        raise SystemExit("pyelftools required: pip install pyelftools")
    with open(path, "rb") as f:
        elf = ELFFile(f)
        secs = {}
        abi, info, arg = {}, {}, {}
        try:
            allsecs = list(elf.iter_sections())
        except Exception as exc:
            print("skip %s: %s" % (path, exc), file=sys.stderr)
            return {"elf": path, "kernels": {}}
        for s in allsecs:
            nm = s.name
            d = s.data()
            if nm.startswith(".k_text."):
                secs[nm] = d
            elif nm.startswith(".k_abi."):
                abi[nm[len(".k_abi."):]] = d
            elif nm.startswith(".k_info."):
                info[nm[len(".k_info."):]] = d
            elif nm.startswith(".k_arg."):
                arg[nm[len(".k_arg."):]] = d
    kernels = {}
    for nm, data in secs.items():
        if not nm.startswith(".k_text."):
            continue
        kname = nm[len(".k_text."):]
        nw = len(data) // 8
        words = list(struct.unpack("<%dQ" % nw, data[: nw * 8]))
        a = abi.get(kname, b"")
        i = info.get(kname, b"")
        g = arg.get(kname, b"")
        k = {
            "raw": data,
            "words": words,
            "abi": list(struct.unpack("<%dI" % (len(a) // 4), a[: len(a) // 4 * 4])),
            "info": list(struct.unpack("<%dI" % (len(i) // 4), i[: len(i) // 4 * 4])),
            "args": [_decode_arg(u) for u in struct.unpack("<%dH" % (len(g) // 2), g[: len(g) // 2 * 2])],
        }
        if k["abi"]:
            k["resource"] = _decode_resource(k["abi"][0])
        else:
            k["resource"] = {"raw": 0, "sreg": 0, "vreg": 0, "dsmem": 0}
        if k["info"]:
            k["stack"] = k["info"][0]
            k["grid"] = k["info"][1] if len(k["info"]) > 1 else 0
            k["cache"] = k["info"][2] if len(k["info"]) > 2 else 0
        kernels[kname] = k
    return {"elf": path, "kernels": kernels}


def discover_targets(target):
    if os.path.isdir(target):
        return sorted(glob.glob(os.path.join(target, "*.elf")))
    return [target]


# --------------------------------------------------------------------------
# Word field decode
# --------------------------------------------------------------------------
def fields(w):
    b7 = (w >> 56) & 0xFF
    b6 = (w >> 48) & 0xFF
    b5 = (w >> 40) & 0xFF
    b4 = (w >> 32) & 0xFF
    low = w & 0xFFFFFFFF
    op = (b7 << 4) | (b6 >> 4)          # 12-bit opcode: b7 + high nibble of b6
    b6h = b6 >> 4
    b6l = b6 & 0xF
    b5h = b5 >> 4
    b5l = b5 & 0xF
    b4h = b4 >> 4
    b4l = b4 & 0xF
    reg = (b6l << 4) | b5h              # 8-bit register candidate
    return {
        "w": w, "word": w, "b7": b7, "b6": b6, "b5": b5, "b4": b4, "low": low,
        "op": op, "b6h": b6h, "b6l": b6l, "b5h": b5h, "b5l": b5l,
        "b4h": b4h, "b4l": b4l, "reg": reg,
    }


def s32(x):
    return x - 0x100000000 if x & 0x80000000 else x


def s20(x):
    x &= 0xFFFFF
    return x - 0x100000 if x & 0x80000 else x


def imm20_ok(low):
    return (low >> 20) == 0


# --------------------------------------------------------------------------
# Instruction classification (family level, with confidence)
# --------------------------------------------------------------------------
# family -> (mnemonic label, kind, confidence, note)
FAMILY = {
    0x700: ("V_OP", "vector", "med", "vector/scalar op, b6h=0 variant (fp16/other)"),
    0x702: ("V_OP", "vector", "med", "vector/scalar op, b6h=2 variant (fp32 or vreg-addr)"),
    0x704: ("V_OP", "vector", "low", "0x70 family b6h=4 (e.g. 7040901b.. b4=1a/1b = SFU/EXP-like)"),
    0x600: ("V_OP6", "vector", "low", "0x60 family b6h=0"),
    0x602: ("V_OP6", "vector", "low", "0x60 family b6h=2 (common)"),
    0x604: ("V_OP6", "vector", "low", "0x60 b6h=4"),
    0x606: ("V_OP6", "vector", "low", "0x60 b6h=6"),
    0x400: ("OP40", "misc", "low", "0x40 family b6h=0"),
    0x402: ("OP40", "misc", "low", "0x40 family b6h=2 (branch/block-ish)"),
    0x404: ("OP40", "misc", "low", "0x40 b6h=4"),
    0x404: ("OP40", "misc", "low", "0x40 b6h=4"),
    0x442: ("OP44", "misc", "low", "0x44 family"),
    0x460: ("OP46", "misc", "low", "0x46 family"),
    0x482: ("OP48", "misc", "low", "0x48 family"),
    0x4C2: ("OP4C", "misc", "low", "0x4c family (low = packed descriptor-ish)"),
    0x502: ("OP50", "misc", "low", "0x50 family"),
    0x512: ("OP51", "misc", "low", "0x51 family (low packed)"),
    0x522: ("OP52", "misc", "low", "0x52 family b6h=2"),
    0x524: ("OP52", "misc", "low", "0x52 family b6h=4"),
    0x526: ("OP52", "misc", "low", "0x52 family b6h=6"),
    0x532: ("OP53", "misc", "low", "0x53 family"),
    0x740: ("MISC74", "misc", "low", "0x74 family b6h=0"),
    0x742: ("MISC74", "misc", "low", "0x74 family b6h=2"),
    0x744: ("MISC74", "misc", "low", "0x74 family b6h=4"),
    0x750: ("MISC75", "misc", "low", "0x75 family b6h=0"),
    0x754: ("MISC75", "misc", "low", "0x75 family b6h=4"),
    0x756: ("MISC75", "misc", "low", "0x75 family b6h=6"),
    0x758: ("MISC75", "misc", "low", "0x75 family b6h=8"),
    0x800: ("VMEM", "memory", "med", "vector memory / VLSC op (low byte3 = elem bytes seen in diffs)"),
    0x820: ("VMEM", "memory", "med", "vector memory / VLSC op variant"),
    0xA00: ("AIE", "tensor/memory", "low", "tensor/TMA or vmem op; (b4h, low byte3) = (0,4),(5,2),(3,1),(1,8) width pairs"),
    0xA10: ("AIE", "tensor/memory", "low", "0xa1 family"),
    0xA20: ("AIE", "tensor/memory", "low", "0xa2 family"),
    0xA30: ("AIE", "tensor/memory", "low", "0xa3 family"),
    0xC00: ("DESC", "ctrl", "low", "descriptor/setup op (low multiples of 0x800/0x1000)"),
    0xD00: ("S_ALU", "scalar", "med", "scalar ALU/memory; b4 = sub-op"),
    0xD02: ("S_ALU", "scalar", "low", "0xd0 family b6h=2"),
    0xD20: ("S_IMM", "scalar", "med", "scalar immediate / mov; b4=1 => MOVI r, imm32"),
    0xD22: ("S_IMM", "scalar", "low", "0xd2 family b6h=2"),
    0xD30: ("S_CTRL", "scalar", "low", "0xd3 b6h=0"),
    0xD32: ("S_CTRL", "scalar", "low", "0xd3 b6h=2"),
    0xD34: ("S_CTRL", "scalar", "low", "0xd3 b6h=4 (common prologue)"),
    0xD36: ("S_CTRL", "scalar", "low", "0xd3 b6h=6"),
    0xD40: ("CTRL", "ctrl", "high", "0xd40: NOP (b4=0, low=0) / EXIT (b4=1, low=0)"),
    0xD44: ("BRANCH", "branch", "high", "branch; b4=2 cond branch (next-PC base), b4=4 other (low=-2401..)"),
    0xD4C: ("BRANCH", "branch", "high", "branch; b4=2 cond branch (PC base), b4=6 zero-arg control (d4c00f06)"),
    0xD54: ("BRANCH", "branch", "med", "0xd54 family; b4=2 branch-like (base tentative: next-PC)"),
    0xD60: ("SYNC", "sync", "high", "sync/barrier/wait family (b4=0/1/2; low = 0, small id, or 0x1000*k)"),
    0xE00: ("MISC_E", "misc", "low", "0xe0 family"),
    0xE40: ("MISC_E", "misc", "low", "0xe4 family b6h=0"),
    0xE41: ("MISC_E", "misc", "low", "0xe4 family b6h=1"),
    0xE42: ("MISC_E", "misc", "low", "0xe4 family b6h=2"),
    0xF00: ("CFG", "ctrl", "med", "config/sync with low imm only (f0000000000xxxxx)"),
    0xF10: ("CFG", "ctrl", "med", "config/sync with low imm only (f1000000000xxxxx)"),
    0xF20: ("CFG", "ctrl", "med", "0xf2 family"),
    0xF30: ("CFG", "ctrl", "med", "0xf3 family"),
}

# Known sub-op (b4) notes for families where a pattern was observed.
# key = (op, b4) -> (note, conf)
SUBOP = {
    (0x702, 0x02): ("ADDR/OFFSET: low = byte offset + bit16 flag (halves for 2B dtype; diff unaryABSFloat/Half)", "med"),
    (0x702, 0x01): ("V_MOVI/imm: reg = vreg, low = small int or 32-bit const (0x3f800000 etc)", "med"),
    (0x702, 0x0a): ("ELEMWISE cfg: b4 low nibble = element op id (0x0a = ABS; 0x1b = EXP), b6h bit = fp32", "med"),
    (0x702, 0x1b): ("ELEMWISE cfg (EXP variant)", "med"),
    (0x702, 0x0b): ("ELEMWISE cfg variant (per-element? extra imm 0x100*k)", "low"),
    (0x702, 0x04): ("low = 0x100*k+... (offset/index); vreg-like reg", "low"),
    (0x702, 0x15): ("low = packed nibbles (value+index)", "low"),
    (0x602, 0x30): ("low = 0x0000Y100 style packed (addr/size?)", "low"),
    (0x602, 0x31): ("low = 0x0000YY.. packed (addr/size?)", "low"),
    (0x602, 0x14): ("low = packed bytes (e.g. 0x1100, 0x2100, 0x1f0003)", "low"),
    (0x602, 0x16): ("low packed (e.g. 0x200a, 0x11028)", "low"),
    (0x602, 0x18): ("low packed (e.g. 0x300b, 0x11027)", "low"),
    (0xD20, 0x01): ("MOVI32: reg = sreg, low = imm32 (0x3f800000, -1, 0x10...)", "med-high"),
    (0xD20, 0x00): ("S_IMM16: low = 16-bit imm (0xf7, 7, 0x1a...)", "med"),
    (0xD20, 0x02): ("S_IMM16 variant: low = 16-bit imm (0x2c, 0x2e...)", "med"),
    (0xD20, 0x03): ("S_IMM", "low"),
    (0xD20, 0x06): ("S_IMM16 variant: low = 16-bit imm (0x26, 0x5...)", "med"),
    (0xD00, 0x00): ("S_ALU: low = packed (16-bit, nibbles 0-7/12-15)", "med"),
    (0xD00, 0x20): ("S_ALU: low = packed 4-bit fields (0x2005, 0x1000...) + dims", "med"),
    (0xD00, 0x21): ("S_MEM: low = packed (0x50f7, 0x10f7, 0x2001) - addr/stride?", "med"),
    (0xD00, 0x23): ("S_ALU: low = packed (0x1000, 0x2001, 0x5004)", "med"),
    (0xD00, 0x06): ("S_ALU: low = packed 5-nibble values (0x2d02e, 0x4005)", "med"),
    (0xD00, 0x13): ("S_ALU: low = mixed (0x1008, 0x2c02e, 0xa00b)", "med"),
    (0xD00, 0x29): ("S_ALU: low = (0x1101a, 0x1701b...) - stride/index?", "med"),
    (0xD60, 0x01): ("SYNC id: low = 0 or 0x1000*k (k=1..7); b5l varies", "med"),
    (0xD60, 0x02): ("SYNC id: low = small int (0..0xb)", "med"),
    (0xD60, 0x00): ("SYNC/NOP-like: low = 0", "med"),
    (0xD44, 0x02): ("COND BRANCH: target = pc + 8 + s20(low[0:20])*8 (verified: hits EXIT 408x, ABFloat 0x348)", "high"),
    (0xD4C, 0x02): ("COND BRANCH: target = pc + s20(low[0:20])*8 (verified: Rope 0x20 +59 -> EXIT 0x1f8)", "high"),
    (0xD4C, 0x06): ("ZERO-ARG CONTROL: low = 0 (d4c00f06), follows d6000302/d6000701", "med"),
    (0xD44, 0x04): ("BRANCH? low = s32 negative (-2401..-415), not 20-bit scaled", "low"),
    (0xD54, 0x02): ("BRANCH-like: target = pc + 8 + s20(low)*8 (tentative)", "low"),
}
# Sub-op table is keyed by (op, b4) -- fix keys above that used 0xD20 etc.
# (0xD20 etc. are 12-bit opcodes; the dict keys are already 12-bit.)

# For the two families with b6h=2 vs b6h=0 dtype variants, the dtype marker:
# unaryABSFloat (fp32) word 0x70201f0a.. vs unaryABSHalf 0x70001f0a..:
#   bit 53 (b6h bit 1) = 1 for fp32 in 0x70 family elementwise-op config
#   a0  b4=0x00, low byte3=4 (fp32)  vs  b4=0x50, low byte3=2 (fp16)
#   a2  same
#   rotate 800/820: b3 = 4 (fp32/int32), 2 (fp16/int16), 1 (int8)


def branch_target(f, pc):
    """Return (target or None, base_rule)."""
    op = f["op"]
    b4 = f["b4"]
    low = f["low"]
    if op == 0xD44 and b4 == 0x02:
        return pc + 8 + s20(low) * 8, "pc+8"
    if op == 0xD4C and b4 == 0x02:
        return pc + s20(low) * 8, "pc"
    if op == 0xD54 and b4 == 0x02:
        return pc + 8 + s20(low) * 8, "pc+8?"
    return None, None


def classify(f):
    """Return dict(kind, mnem, conf, note, target)."""
    w = f["w"]
    op, b4, b5l = f["op"], f["b4"], f["b5l"]
    if op == 0xD40 and f["low"] == 0 and f["b6l"] == 0:
        if b4 == 0x00:
            return {"kind": "pad", "mnem": "NOP", "conf": "high", "note": "d4000000 padding/NOP"}
        if b4 == 0x01:
            return {"kind": "exit", "mnem": "EXIT", "conf": "high", "note": "d4000001 end of kernel text"}
    if op in FAMILY:
        mnem, kind, conf, note = FAMILY[op]
    else:
        mnem, kind, conf, note = ("UNKNOWN", "unknown", "none", "unmapped opcode 0x%03x" % op)
    sub = SUBOP.get((op, b4))
    if sub:
        note = sub[0]
        try:
            conf = sub[1]
        except Exception:
            pass
    out = {"kind": kind, "mnem": mnem, "conf": conf, "note": note, "target": None}
    t, rule = branch_target(f, 0)
    if t is not None:
        out["target_rule"] = rule
        out["kind"] = "branch"
        out["mnem"] = "BR"
        # note is from SUBOP; keep it
    return out


# --------------------------------------------------------------------------
# Disassembly text
# --------------------------------------------------------------------------
def fmt_word(f, info, pc):
    """One text line (without address prefix) for a decoded word."""
    parts = []
    if info["mnem"] in ("NOP", "EXIT"):
        return info["mnem"]
    parts.append("%s" % info["mnem"])
    # branch target
    if info.get("target_rule"):
        t, rule = branch_target(f, pc)
        parts.append("->0x%x(%s)" % (t, rule))
    # reg / aux
    if f["b6l"] != 0xF:
        parts.append("r%d" % f["reg"])
    if f["b5l"] != 0xF:
        parts.append("aux=%x" % f["b5l"])
    parts.append("op=%03x b4=%02x" % (f["op"], f["b4"]))
    low = f["low"]
    if low:
        parts.append("low=0x%08x" % low)
    else:
        parts.append("low=0")
    parts.append("(%s)" % info["conf"])
    return " ".join(parts)


def disasm_kernel(kernel, kname, verbose=False, only_addr=None):
    words = kernel["words"]
    lines = []
    for i, w in enumerate(words):
        pc = i * 8
        if only_addr is not None and pc != only_addr:
            continue
        f = fields(w)
        info = classify(f)
        t = None
        if info.get("target_rule"):
            t = pc + 8 + s20(f["low"]) * 8 if info["target_rule"] == "pc+8" else pc + s20(f["low"]) * 8
        lines.append({
            "pc": pc, "word": w, "fields": f, "info": info, "target": t,
        })
    return lines


def validate_kernel(kernel, kname, lines):
    """Return list of suspicious findings (strings)."""
    out = []
    ws = kernel["words"]
    n = len(ws)
    text = n * 8
    res = kernel.get("resource", {})
    sreg, vreg = res.get("sreg", 0), res.get("vreg", 0)
    if text % 128 != 0:
        out.append("text size %d not multiple of 128" % text)
    if text != len(kernel["raw"]):
        out.append("text size %d != raw %d" % (text, len(kernel["raw"])))
    exits = [i * 8 for i, w in enumerate(ws) if w == EXIT_WORD]
    # Every kernel has exactly one d4000001 (EXIT) word.  It is *not* always
    # the last instruction: 452 kernels end with it, while 234 kernels end
    # with a d5400f02 branch-like word (loop back-edge; falling past the end
    # of .k_text finishes the kernel).  In those 234 kernels the EXIT word
    # sits mid-text and is only reached along an early-exit path.
    if not exits:
        out.append("no EXIT (0xd4000001) word")
    elif len(exits) > 1:
        out.append("multiple EXIT words at %s" % ",".join(hex(x) for x in exits))
    nonpad = [i for i, w in enumerate(ws) if w != NOP_WORD]
    if nonpad:
        lf = fields(ws[nonpad[-1]])
        ok_end = (ws[nonpad[-1]] == EXIT_WORD or
                  (lf["op"] in (0xd54, 0xd4c, 0xd44) and lf["b4"] == 2))
        if not ok_end:
            out.append("odd terminator @0x%x op=%03x b4=%02x" % (
                nonpad[-1] * 8, lf["op"], lf["b4"]))
    for ln in lines:
        f, info = ln["fields"], ln["info"]
        pc = ln["pc"]
        if info["kind"] == "unknown":
            out.append("0x%04x unknown opcode 0x%03x word=%016x" % (pc, f["op"], f["word"]))
        t = ln["target"]
        if t is not None:
            if t < 0 or t >= text:
                if t != text:
                    out.append("0x%04x branch target 0x%x out of text (0..0x%x)" % (pc, t, text))
                else:
                    out.append("0x%04x branch target == text end 0x%x" % (pc, t))
            elif t % 8:
                out.append("0x%04x branch target 0x%x unaligned" % (pc, t))
        if f["b5l"] not in (0xF,):
            # aux != 0xf is legal but worth noting only in verbose stats
            pass
    return out


# --------------------------------------------------------------------------
# Corpus stats
# --------------------------------------------------------------------------
def accumulate_stats(stats, kname, kernel, lines):
    for ln in lines:
        f, info = ln["fields"], ln["info"]
        stats["op"][f["op"]] += 1
        stats["op_b4"][(f["op"], f["b4"])] += 1
        stats["kind"][info["kind"]] += 1
        stats["b5l"][f["b5l"]] += 1
        if info["kind"] == "unknown":
            stats["unknown"][f["word"]] += 1
    stats["kernels"] += 1
    stats["words"] += len(kernel["words"])


def print_stats(stats):
    print("kernels=%d words=%d" % (stats["kernels"], stats["words"]))
    print("\n# top opcodes (b7 + b6hi)")
    for op, n in stats["op"].most_common(60):
        fam = FAMILY.get(op, ("UNKNOWN", "unknown", "none", ""))
        print("  %03x  %8d  %-6s %s" % (op, n, fam[0], fam[3]))
    print("\n# top (op,b4)")
    for (op, b4), n in stats["op_b4"].most_common(80):
        sub = SUBOP.get((op, b4))
        print("  %03x/%02x %8d  %s" % (op, b4, n, (sub[0][:80] if sub else "")))
    print("\n# kind")
    for k, n in stats["kind"].most_common():
        print("  %-14s %8d" % (k, n))
    print("\n# unknown words: %d distinct" % len(stats["unknown"]))
    for w, n in stats["unknown"].most_common(10):
        print("  %016x %d" % (w, n))


def fit_analysis(kernels):
    """Register-field space evidence: for (op,b4) combos, fraction of kernels
    where max observed reg+1 == sreg or == vreg (register file fully used)."""
    combos = defaultdict(lambda: {"n": 0, "maxreg": defaultdict(int), "kernels": 0})
    for kn, k in kernels.items():
        res = k.get("resource", {})
        sreg, vreg = res.get("sreg", 0), res.get("vreg", 0)
        seen = defaultdict(int)
        for w in k["words"]:
            f = fields(w)
            key = (f["op"], f["b4"])
            if f["b6l"] == 0xF:
                continue
            combos[key]["n"] += 1
            combos[key]["maxreg"][f["reg"]] = max(combos[key]["maxreg"].get(f["reg"], 0), 0)
            seen[key] = max(seen.get(key, 0), f["reg"])
        for key, mx in seen.items():
            if mx + 1 == sreg and sreg > 0:
                combos[key].setdefault("eq_sreg", 0)
                combos[key]["eq_sreg"] = combos[key].get("eq_sreg", 0) + 1
            if mx + 1 == vreg and vreg > 0:
                combos[key]["eq_vreg"] = combos[key].get("eq_vreg", 0) + 1
            combos[key]["kernels"] += 1
    rows = []
    for key, c in combos.items():
        if c["n"] < 200:
            continue
        rows.append((key, c["n"], c.get("eq_sreg", 0) / max(1, c["kernels"]),
                     c.get("eq_vreg", 0) / max(1, c["kernels"])))
    rows.sort(key=lambda r: -r[1])
    print("# reg-space fit for (op,b4) with n>=200  (frac kernels where maxreg+1 == sreg / vreg)")
    print("  op/b4        n     eq_sreg  eq_vreg")
    for (op, b4), n, fs, fv in rows[:70]:
        print("  %03x/%02x %8d   %5.2f    %5.2f" % (op, b4, n, fs, fv))


# --------------------------------------------------------------------------
# Diff mode
# --------------------------------------------------------------------------
def diff_kernels(ka, kb, na, nb):
    wa, wb = ka["words"], kb["words"]
    n = min(len(wa), len(wb))
    print("# diff %s (%d words) vs %s (%d words): common=%d" % (na, len(wa), nb, len(wb), n))
    same = 0
    for i in range(n):
        a, b = wa[i], wb[i]
        if a == b:
            same += 1
            continue
        fa, fb = fields(a), fields(b)
        nd = []
        for key in ("op", "b6", "b5", "b4", "low"):
            if fa[key] != fb[key]:
                nd.append("%s %x->%x" % (key, fa[key], fb[key]))
        print("  %04x  %016x  %016x  xor=%016x  [%s]" % (i * 8, a, b, a ^ b, "; ".join(nd)))
    if len(wa) != len(wb):
        print("  (lengths differ; extra words not compared)")
    print("  identical words: %d/%d" % (same, n))


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="xmnpu ISA first-pass disassembler/explorer")
    ap.add_argument("target", help="ELF file or directory of ELFs")
    ap.add_argument("--kernel", "-k", action="append", default=[], help="kernel name substring filter (repeatable)")
    ap.add_argument("--list", action="store_true", help="list kernels")
    ap.add_argument("--stats", action="store_true", help="corpus statistics")
    ap.add_argument("--fit", action="store_true", help="register-field fit evidence")
    ap.add_argument("--suspicious", action="store_true", help="only print anomalies")
    ap.add_argument("--diff", nargs=2, metavar=("KA", "KB"), help="diff two kernels (name substrings)")
    ap.add_argument("--json", metavar="PATH", help="write disassembly JSON")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    if args.diff:
        kmap = {}
        for elf in discover_targets(args.target):
            mod = load_elf(elf)
            for kn, k in mod["kernels"].items():
                kmap.setdefault(kn, k)
        def find(sub):
            for kn in kmap:
                if sub in kn:
                    return kn
            raise SystemExit("kernel not found: %s" % sub)
        na, nb = find(args.diff[0]), find(args.diff[1])
        diff_kernels(kmap[na], kmap[nb], na, nb)
        return

    stats = {"op": Counter(), "op_b4": Counter(), "kind": Counter(), "b5l": Counter(),
             "unknown": Counter(), "kernels": 0, "words": 0}
    fit_kernels = {}
    json_out = {}
    found = False

    def kernel_matches(kn):
        if not args.kernel:
            return True
        return any(s in kn for s in args.kernel)

    for elf in discover_targets(args.target):
        mod = load_elf(elf)
        for kn, k in mod["kernels"].items():
            if not kernel_matches(kn):
                continue
            found = True
            lines = disasm_kernel(k, kn)
            if args.list:
                print("%-16s %-50s %6d words  sreg=%3d vreg=%3d dsmem=%4d  nargs=%d" % (
                    os.path.basename(elf), kn, len(k["words"]),
                    k["resource"]["sreg"], k["resource"]["vreg"], k["resource"]["dsmem"],
                    len(k["args"])))
                continue
            if args.stats or args.fit:
                accumulate_stats(stats, kn, k, lines)
                fit_kernels[kn] = k
                continue
            susp = validate_kernel(k, kn, lines)
            if not args.quiet:
                print("=== %s : %s  (%d words, %d bytes)  sreg=%d vreg=%d dsmem=%d  nargs=%d" % (
                    os.path.basename(elf), kn, len(k["words"]), len(k["raw"]),
                    k["resource"]["sreg"], k["resource"]["vreg"], k["resource"]["dsmem"],
                    len(k["args"])))
                if args.suspicious:
                    for s in susp:
                        print("  ! " + s)
                else:
                    for ln in lines:
                        f = ln["fields"]
                        print("  %04x: %016x  %s" % (ln["pc"], ln["word"], fmt_word(f, ln["info"], ln["pc"])))
                    for s in susp:
                        print("  ! " + s)
            json_out[kn] = {
                "elf": os.path.basename(elf),
                "raw_len": len(k["raw"]),
                "resource": k["resource"],
                "args": k["args"],
                "suspicious": susp,
                "insns": [{
                    "pc": ln["pc"], "word": "%016x" % ln["word"], "op": ln["fields"]["op"],
                    "b4": ln["fields"]["b4"], "reg": ln["fields"]["reg"],
                    "low": ln["fields"]["low"], "mnem": ln["info"]["mnem"],
                    "kind": ln["info"]["kind"], "conf": ln["info"]["conf"],
                    "note": ln["info"]["note"], "target": ln["target"],
                } for ln in lines],
            }
    if not found:
        print("no matching kernel (use --list)", file=sys.stderr)
    if args.stats:
        print_stats(stats)
    if args.fit:
        fit_analysis(fit_kernels)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(json_out, f, indent=1)
        print("wrote %s (%d kernels)" % (args.json, len(json_out)))


if __name__ == "__main__":
    main()
