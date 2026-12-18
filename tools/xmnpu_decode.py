#!/usr/bin/env python3
"""
xmnpu_decode.py -- 玄戒 O3 NPU (xmnpu) ISA 解码器（kc-isa2 版，含真机验证后的字段语义）

相对 tools/xmnpu_isa.py 的修正/补充（依据 notes/xmnpu-isa-vmem-alu.md）：
  * 0x800 = VMEM load（全局内存 -> vreg），0x820 = VMEM store（vreg -> 全局内存）
      - reg 字段 = vreg 号
      - low[7:0] = 地址 sreg 号（该 sreg 内容为 VA；不是 arg slot）
      - low[31:24] = 元素字节数/宽度码；b4 = dtype/模式码（配套见 DTYPE_BY_B4）
      - b5l / low[15:8] 未解（打印原值）
  * 0x702/0x02 = MOVI vreg, imm32；0x702/0x01 = 读元素索引流（low=0 时 vreg=元素下标）
  * 0xd20/0x01 = MOVI sreg, imm32（仅普通 sreg < 0xf0）
    0xd20/0x00 = MOVI sreg, imm8（low<=0xf8；可写 0xf0+ 特殊 sreg）
  * 0xd44/0xd4c/0xd54 = 分支，基址均为 PC：target = PC + s20(low[19:0]) * 8
      d44 = 条件分支（reg=0xf7），d4c = 条件分支（reg=0xfa），d54 = 无条件跳转（reg=0）
  * 0xd40/0x01 = EXIT，0xd40/0x00 = NOP；每个 kernel 恰好 1 条 EXIT
  * 0xd60 = 同步/屏障（b4=0/1/2，b5l=作用域类，low=id/掩码）

用法：
  python3 tools/xmnpu_decode.py ELF_OR_DIR [--list] [--kernel SUBSTR]
        [--stats] [--vmem] [--diff KA KB] [--json PATH] [--only 0x800,BR]
  也可以 import：from xmnpu_decode import decode_word, disasm_kernel, VMEM_DTYPE
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import xmnpu_isa as XI  # noqa: E402

fields = XI.fields
s20 = XI.s20
s32 = XI.s32
load_elf = XI.load_elf
discover_targets = XI.discover_targets

NOP_WORD = 0xD400000000000000
EXIT_WORD = 0xD400000100000000

# b4 -> (名字, 元素字节数来自 low>>24 的观测值, 置信度, 说明)
VMEM_DTYPE = {
    0x00: ("f32/i32", 4, "high", "f32：low b3=4, b1=08, b5l=f, s6(0x80 imm)=4；copyKernel prologue 直接可用（probe8 f32s4a 拷 32B）"),
    0x08: ("special", 4, "low", "low[7:0] 恒 0x68、low[15:8]=0x?c；疑 mask/特殊寻址变体"),
    0x10: ("f64/i64", 8, "low", "8 字节"),
    0x20: ("16B-block", 16, "low", "16 字节块，b2 常为 0/1"),
    0x30: ("u8/i8", 1, "high", "u8：low b3=1, b1=08, b5l=f, s6=1；copy/fill 流式 1 字节模式"),
    0x40: ("bool/u8", 1, "low", "1 字节变体"),
    0x50: ("f16/u16", 2, "high", "f16：low b3=2, b1=08, b5l=f, s6=2；probe9 f16s2a 拷 16B"),
    0x60: ("f16/u16", 2, "low", "2 字节变体"),
}

# 0x702 一元向量函数（由 unaryABSFloat/Half 系列静态差分得到；未真机逐一验证）
UNARY_702 = {
    0x0A: "ABS", 0x0B: "?0b", 0x12: "COS", 0x14: "LOG", 0x16: "SQRT",
    0x18: "TANH", 0x1A: "SIGMOID", 0x1B: "EXP",
}

# 0xd44 / 0xd4c / 0xd54 分支：基址 = PC
BRANCH_BASE = {"pc"}  # 三种分支全部 PC 基址（d44/d4c/d54，真机 probe7 + lead 实验）


def branch_target(f, pc):
    """返回 (target_pc | None, 规则名)。三种分支均 PC 基址：target = pc + s20(low)*8。"""
    op, b4 = f["op"], f["b4"]
    if op in (0xD44, 0xD4C, 0xD54) and b4 == 0x02:
        return pc + s20(f["low"]) * 8, "pc"
    return None, None


def decode_word(w, pc=None):
    """返回 {w, fields, mnem, detail, target, kind, conf}。"""
    f = fields(w)
    op, b4, low, reg = f["op"], f["b4"], f["low"], f["reg"]
    b6l, b5h, b5l = f["b6l"], f["b5h"], f["b5l"]
    d = {"w": w, "fields": f, "mnem": "?", "detail": "", "target": None,
         "kind": "unknown", "conf": "none"}
    if w == NOP_WORD:
        d.update(mnem="NOP", kind="pad", conf="high")
        return d
    if w == EXIT_WORD:
        d.update(mnem="EXIT", kind="exit", conf="high")
        return d

    if op in (0x800, 0x820):
        load = op == 0x800
        dt = VMEM_DTYPE.get(b4)
        dtname, nb, dtconf, dtn = dt if dt else ("?", (low >> 24) & 0xFF, "low", "未知 b4")
        b0 = low & 0xFF
        addr_sreg = b0
        extra = []
        if b4 == 0x08:
            extra.append("b0=0x%02x(固定?)" % b0)
            addr_sreg = None
        if (low >> 16) & 0xFF:
            extra.append("b2=0x%02x" % ((low >> 16) & 0xFF))
        if (low >> 8) & 0xFF not in (0x08, 0x09, 0x0C, 0x1C, 0x2C, 0x3C, 0x4C, 0x48, 0x88, 0xC8, 0x19, 0x89, 0xA9, 0xC9, 0x50):
            extra.append("b1=0x%02x" % ((low >> 8) & 0xFF))
        if b5l not in (0xF, 0x0):
            extra.append("b5l=%x" % b5l)
        regname = "v%d" % reg
        if addr_sreg is not None:
            s = "s%d" % addr_sreg
            if b4 == 0x30 and ((low >> 24) & 0xFF) == 1:
                s += ""
            d.update(mnem="VMEM.LD" if load else "VMEM.ST", kind="vmem", conf=dtconf,
                     detail="%s %s, [%s]  b4=%02x(%s,%dB) b3=%d b1=%02x b2=%02x b5l=%x%s"
                     % (dtname, regname, s, b4, dtname, nb, (low >> 24) & 0xFF,
                        (low >> 8) & 0xFF, (low >> 16) & 0xFF, b5l,
                        ("  [" + ",".join(extra) + "]") if extra else ""))
        else:
            d.update(mnem="VMEM.LD" if load else "VMEM.ST", kind="vmem", conf="low",
                     detail="%s %s, [u? b0=%02x]  b4=%02x low=0x%08x 未解"
                     % (dtname, regname, b0, b4, low))
        return d

    if op == 0x702:
        if b4 == 0x02:
            d.update(mnem="MOVI.V", kind="vector", conf="high",
                     detail="v%d = 0x%x (每 lane 广播)" % (reg, low))
            return d
        if b4 == 0x01:
            if low == 0:
                d.update(mnem="VMEM.INDEX", kind="vector", conf="med",
                         detail="v%d = 元素下标 i" % reg)
            else:
                d.update(mnem="V_MOVI/idx?", kind="vector", conf="med",
                         detail="v%d = 0x%x (low=0 才是元素下标；其它值未验证)" % (reg, low))
            return d
        if b4 in UNARY_702:
            d.update(mnem="V_" + UNARY_702[b4], kind="vector", conf="med",
                     detail="v%d = f(v%d?) b4=%02x low=0x%x (一元向量函数；静态差分)" % (reg, reg, b4, low))
            return d
        if b4 == 0x04:
            d.update(mnem="V_IMM?", kind="vector", conf="low",
                     detail="r%d low=0x%x (0x100*k 形态；未解)" % (reg, low))
            return d
        d.update(mnem="V_OP", kind="vector", conf="low",
                 detail="reg=r%d b4=%02x low=0x%x" % (reg, b4, low))
        return d

    if op == 0xD20:
        if b4 == 0x01:
            d.update(mnem="MOVI.S", kind="scalar", conf="high",
                     detail="s%d = 0x%x (%d)" % (reg, low, s32(low)))
            if reg >= 0xF0:
                d["detail"] += "  [!] d20/01 语料中不写 0xf0+ 特殊 sreg"
            return d
        if b4 == 0x00:
            d.update(mnem="MOVI.S8", kind="scalar", conf="med",
                     detail="s%d = 0x%x (%d) (imm8%s)" % (reg, low, low,
                                                          ", 特殊 sreg" if reg >= 0xF0 else ""))
            return d
        d.update(mnem="S_IMM", kind="scalar", conf="low",
                 detail="r%d b4=%02x low=0x%x" % (reg, b4, low))
        return d

    if op == 0xD02 and b4 == 0x06:
        addr = low & 0xFFFF
        d.update(mnem="S_LD.ADDRSTREAM", kind="scalar", conf="med",
                 detail="s%d = [0x%04x]  (读参数/地址流；0x6000+2*slot=inline 槽；每轮读取推进)"
                 % (reg, addr))
        return d

    if op == 0xD40:
        if b4 == 0x00 and low == 0 and b6l == 0:
            d.update(mnem="NOP", kind="pad", conf="high")
            return d
        if b4 == 0x01 and low == 0 and b6l == 0:
            d.update(mnem="EXIT", kind="exit", conf="high")
            return d

    if op in (0xD44, 0xD4C, 0xD54) and b4 == 0x02:
        t, rule = branch_target(f, pc if pc is not None else 0)
        if op == 0xD44:
            cond = "s247!=?" if reg == 0xF7 else "s%d" % reg
            mn = "BR.EQ" if False else "BR.COND"
            note = "条件分支(reg=0x%02x；copyKernel: len==0 时跳)" % reg
        elif op == 0xD4C:
            mn, note = "BR.LOOP", "条件分支(reg=0x%02x；copyKernel: 循环回边)" % reg
        else:
            mn, note = "JMP", "无条件跳转(基本块布局/回边)"
        d.update(mnem=mn, kind="branch", conf="high",
                 detail="target=0x%x (pc+%+d*8; %s) %s" % (
                     t if pc is not None else 0, s20(low), rule, note))
        d["target"] = t
        return d

    if op == 0xD60:
        d.update(mnem="SYNC", kind="sync", conf="high",
                 detail="b4=%02x b5l=%x low=0x%x (流水线同步/屏障；精确作用域未决)"
                 % (b4, b5l, low))
        return d

    if op == 0x700 and b4 == 0x10:
        d.update(mnem="K_CFG", kind="ctrl", conf="low",
                 detail="reg=%d low=0x%x (kernel 入口配置，语义未解；可省)" % (reg, low))
        return d

    # 其余家族：沿用 xmnpu_isa 的家族表
    fam = XI.FAMILY.get(op)
    if fam:
        mnem, kind, conf, note = fam
        d.update(mnem=mnem, kind=kind, conf=conf,
                 detail="%s (r%d b4=%02x low=0x%08x b5l=%x)%s"
                 % (note, reg, b4, low, b5l, "" if b4 in (0x00,) or True else ""))
    else:
        d.update(mnem="UNKNOWN", detail="op=0x%03x b4=0x%02x low=0x%08x reg=0x%02x"
                 % (op, b4, low, reg))
    return d


def disasm_kernel(kernel, pc_base=0):
    """kernel dict -> list of decode_word dicts (with pc/offset)."""
    out = []
    words = kernel["words"] if isinstance(kernel, dict) else kernel
    for i, w in enumerate(words):
        pc = i * 8 + pc_base
        r = decode_word(w, pc)
        r["pc"] = pc
        r["idx"] = i
        out.append(r)
    return out


def fmt_line(r):
    f = r["fields"]
    extra = ""
    if r["kind"] in ("branch", "sync", "vmem", "scalar", "vector", "ctrl"):
        extra = "  ; " + r["detail"]
    return "  %04x: %016x  %-10s r=%-3d b4=%02x low=%08x%s" % (
        r["pc"], r["w"], r["mnem"], f["reg"], f["b4"], f["low"], extra)


def cmd_stats(elffiles, filt=None):
    ops = Counter(); op_b4 = Counter(); kcount = 0; wcount = 0
    for path in elffiles:
        mod = load_elf(path)
        for kn, k in mod["kernels"].items():
            if filt and not any(s in kn for s in filt):
                continue
            kcount += 1
            for w in k["words"]:
                wcount += 1
                f = fields(w)
                ops[f["op"]] += 1
                op_b4[(f["op"], f["b4"])] += 1
    print("kernels=%d words=%d ops=%d" % (kcount, wcount, len(ops)))
    for op, n in ops.most_common():
        sub = [(hex(b4), c) for (o, b4), c in op_b4.most_common() if o == op][:8]
        print("  %03x  n=%-6d  b4: %s" % (op, n, " ".join("%s:%d" % (a, b) for a, b in sub)))


def cmd_vmem(elffiles, filt=None):
    tab = defaultdict(Counter); b5 = defaultdict(Counter); b1 = defaultdict(Counter)
    for path in elffiles:
        mod = load_elf(path)
        for kn, k in mod["kernels"].items():
            if filt and not any(s in kn for s in filt):
                continue
            for w in k["words"]:
                f = fields(w)
                if f["op"] not in (0x800, 0x820):
                    continue
                low = f["low"]
                tab[(f["op"], f["b4"])][((low >> 24) & 0xFF, (low >> 16) & 0xFF, (low >> 8) & 0xFF)] += 1
                b5[f["b4"]][f["b5l"]] += 1
                b1[f["b4"]][(low >> 8) & 0xFF] += 1
    print("VMEM (op/b4): (b3,b2,b1) 计数")
    for key in sorted(tab):
        n = sum(tab[key].values())
        row = " ".join("(%02x,%02x,%02x):%d" % (a, b, c, m) for (a, b, c), m in tab[key].most_common(6))
        print("  %03x/%02x n=%-5d %s" % (key[0], key[1], n, row))
    print("b5l by b4:", {hex(k): dict(v.most_common(6)) for k, v in sorted(b5.items())})
    print("b1 by b4:", {hex(k): [(hex(x), c) for x, c in v.most_common(6)] for k, v in sorted(b1.items())})


def cmd_diff(elffiles, ka, kb):
    kmap = {}
    for path in elffiles:
        mod = load_elf(path)
        for kn, k in mod["kernels"].items():
            kmap.setdefault(kn, k)

    def find(sub):
        for kn in kmap:
            if sub == kn:
                return kn
        for kn in kmap:
            if sub in kn:
                return kn
        raise SystemExit("kernel not found: %s" % sub)

    na, nb = find(ka), find(kb)
    A, B = kmap[na]["words"], kmap[nb]["words"]
    print("# diff %s (%d words) vs %s (%d words)" % (na, len(A), nb, len(B)))
    n = max(len(A), len(B))
    nd = 0
    for i in range(n):
        a = A[i] if i < len(A) else 0
        b = B[i] if i < len(B) else 0
        if a != b:
            nd += 1
            fa, fb = fields(a), fields(b)
            print("  %04x: A %016x (%03x/%02x r%d low=%08x)  B %016x (%03x/%02x r%d low=%08x)"
                  % (i * 8, a, fa["op"], fa["b4"], fa["reg"], fa["low"],
                     b, fb["op"], fb["b4"], fb["reg"], fb["low"]))
    print("# %d/%d words differ" % (nd, n))


def main(argv=None):
    ap = argparse.ArgumentParser(description="xmnpu ISA decoder (kc-isa2 corrected semantics)")
    ap.add_argument("target", help="ELF file or directory of ELFs")
    ap.add_argument("--kernel", "-k", action="append", default=[], help="kernel name substring (repeatable)")
    ap.add_argument("--list", action="store_true", help="list kernels")
    ap.add_argument("--stats", action="store_true", help="corpus op stats")
    ap.add_argument("--vmem", action="store_true", help="VMEM field stats")
    ap.add_argument("--diff", nargs=2, metavar=("KA", "KB"), help="diff two kernels")
    ap.add_argument("--json", metavar="PATH", help="write disassembly JSON")
    ap.add_argument("--only", default="", help="comma-separated mnem/op filter for disasm, e.g. 0x800,BR,JMP")
    ap.add_argument("--no-disasm", action="store_true")
    args = ap.parse_args(argv)

    elffiles = discover_targets(args.target)
    if not elffiles:
        raise SystemExit("no ELF under %s" % args.target)
    if args.stats:
        cmd_stats(elffiles, args.kernel)
        return
    if args.vmem:
        cmd_vmem(elffiles, args.kernel)
        return
    if args.diff:
        cmd_diff(elffiles, args.diff[0], args.diff[1])
        return

    only = [s.strip().lower() for s in args.only.split(",") if s.strip()]
    jout = {}
    listed = 0
    for path in elffiles:
        mod = load_elf(path)
        for kn, k in mod["kernels"].items():
            if args.kernel and not any(s in kn for s in args.kernel):
                continue
            if args.list:
                print("%s  %s  %d words" % (os.path.basename(path), kn, len(k["words"])))
                listed += 1
                continue
            lines = disasm_kernel(k)
            if not args.no_disasm:
                print("== %s :: %s (%d words)" % (os.path.basename(path), kn, len(k["words"])))
                for r in lines:
                    if only:
                        f = r["fields"]
                        keys = [r["mnem"].lower(), "%03x" % f["op"], "%03x/%02x" % (f["op"], f["b4"])]
                        if not any(any(o in kk for kk in keys) for o in only):
                            continue
                    print(fmt_line(r))
            if args.json:
                jout["%s::%s" % (os.path.basename(path), kn)] = [
                    {"pc": r["pc"], "word": "0x%016x" % r["w"], "mnem": r["mnem"],
                     "reg": r["fields"]["reg"], "b4": r["fields"]["b4"],
                     "low": "0x%08x" % r["fields"]["low"], "detail": r["detail"],
                     "target": ("0x%x" % r["target"]) if r["target"] is not None else None}
                    for r in lines]
    if args.list and listed == 0:
        print("(no kernels)")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(jout, f, indent=1)
        print("wrote %s" % args.json)


if __name__ == "__main__":
    main()
