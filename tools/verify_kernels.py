#!/usr/bin/env python3
"""xmnpu 自写内核真机对拍脚本 (kc-asm).

流程:
  1. (默认) 运行 tools/xmnpu_kernels.py 重新生成 ELF 到 artifacts/xmnpu/kernels/
  2. adb push 到设备 /data/local/tmp/fsr4_npu/xmnpu/
  3. 在 flock 锁 + su -c + timeout 12 下逐个运行自有极简内核
     (--arg ptr:out:4096:out --arg ptr:in:4096:in --arg u64:LEN --dispatch 1 --block 128 --traversal 1)
  4. 拉回 out 4096B, 计算 fnv64/md5/changed_vs_0x55, 逐字节对拍期望输出
  5. 与 KERNEL_META 中已记录的真机结果对照, 打印表格; 任一失败退出码非 0

用法:
  python3 tools/verify_kernels.py                # build + push + 全量对拍
  python3 tools/verify_kernels.py --no-build     # 不重新生成 ELF
  python3 tools/verify_kernels.py --only copyKernel,memovKernel
  python3 tools/verify_kernels.py --local-dir /tmp/kc-asm-verify
安全: 只运行本脚本内置的内核/参数组合; 全部有界; 不改系统分区.
"""
import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import xmnpu_kernels as K  # noqa: E402

DEVICE = "192.168.233.158:5555"
REMOTE_DIR = "/data/local/tmp/fsr4_npu/xmnpu"
LOCK = "/data/local/tmp/fsr4_npu/.devlock"
LD_PATH = "/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64"
BUF_SIZE = 4096
SENTINEL = 0x55


def fnv64(data: bytes) -> int:
    h = 1469598103934665603
    for b in data:
        h ^= b
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


def in_pattern(n: int) -> bytes:
    """runner 的 in buffer 初值: byte[i] = (i*37+11) & 0xff."""
    return bytes((i * 37 + 11) & 0xFF for i in range(n))


def base_out() -> bytearray:
    return bytearray([SENTINEL] * BUF_SIZE)


def expect_copy(n: int) -> bytes:
    o = base_out()
    o[:n] = in_pattern(n)
    return bytes(o)


def expect_zero(n: int) -> bytes:
    o = base_out()
    o[:n] = b"\x00" * n
    return bytes(o)


def expect_fill(n: int, const: int) -> bytes:
    o = base_out()
    o[:n] = bytes([const & 0xFF]) * n
    return bytes(o)


def expect_stride(n: int, stride: int) -> bytes:
    """u8 s6=步长: 循环 len 次, 每次处理下标 k*stride (k=0..len-1)."""
    o = base_out()
    pat = in_pattern((n - 1) * stride + 1) if n else b""
    for k in range(n):
        o[k * stride] = pat[k * stride]
    return bytes(o)


def expect_typed_copy(n_elems: int, elem_bytes: int) -> bytes:
    nb = n_elems * elem_bytes
    o = base_out()
    o[:nb] = in_pattern(nb)
    return bytes(o)


def expect_memov(n_elems: int) -> bytes:
    """显式地址: out[0]=in[0] 若 len>0, 否则不动 (d44 早退)."""
    o = base_out()
    if n_elems > 0:
        o[0] = in_pattern(1)[0]
    return bytes(o)


def expect_abs_f32(n_elems: int) -> bytes:
    """f32 绝对值: 每个 4B lane 清符号位 (byte[4k+3] &= 0x7f)."""
    nb = n_elems * 4
    o = base_out()
    pat = bytearray(in_pattern(nb))
    for k in range(n_elems):
        pat[4 * k + 3] &= 0x7F
    o[:nb] = pat
    return bytes(o)


def expect_not_u8(n_elems: int) -> bytes:
    """u8 按位取反: out[i] = ~in[i] & 0xff."""
    o = base_out()
    o[:n_elems] = bytes((~b) & 0xFF for b in in_pattern(n_elems))
    return bytes(o)


def expect_add_u8(n: int) -> bytes:
    """u8 加 1 (0x602/14 int32 ADD, v1=1): out[i] = (in[i]+1) & 0xff."""
    o = base_out()
    o[:n] = bytes((b + 1) & 0xFF for b in in_pattern(n))
    return bytes(o)


def expect_sub_u8(n: int) -> bytes:
    """u8 减 1 (0x602/1a int32 SUB, v1=1): out[i] = (in[i]-1) & 0xff."""
    o = base_out()
    o[:n] = bytes((b - 1) & 0xFF for b in in_pattern(n))
    return bytes(o)


def expect_f32_const(n_elems: int, val: float) -> bytes:
    """忽略输入: out[0:len*4] = val (f32) 重复 len 次."""
    import struct
    o = base_out()
    o[:n_elems * 4] = struct.pack("<f", val) * n_elems
    return bytes(o)


# case: (case_id, kernel, elf, len, expect_fn)
def build_cases(only=None):
    cases = [
        ("copyKernel/len300", "copyKernel", "asm_copyKernel.elf", 300, lambda n: expect_copy(n)),
        ("zeroKernel/len300", "zeroKernel", "asm_kernels.elf", 300, lambda n: expect_zero(n)),
        ("fillKernelAB/len300", "fillKernelAB", "asm_kernels.elf", 300, lambda n: expect_fill(n, 0xAB)),
        ("fillKernelA5/len300", "fillKernelA5", "asm_kernels.elf", 300, lambda n: expect_fill(n, 0xA5)),
        ("stride2Kernel/len300", "stride2Kernel", "asm_kernels.elf", 300, lambda n: expect_stride(n, 2)),
        ("stride3Kernel/len300", "stride3Kernel", "asm_kernels.elf", 300, lambda n: expect_stride(n, 3)),
        ("branchKernel/len300", "branchKernel", "asm_kernels.elf", 300, lambda n: expect_copy(n)),
        ("copyF32Kernel/len300", "copyF32Kernel", "asm_kernels.elf", 300, lambda n: expect_typed_copy(n, 4)),
        ("copyF16Kernel/len300", "copyF16Kernel", "asm_kernels.elf", 300, lambda n: expect_typed_copy(n, 2)),
        ("memovKernel/len300", "memovKernel", "asm_kernels.elf", 300, lambda n: expect_memov(n)),
        ("absF32Kernel/len300", "absF32Kernel", "asm_kernels.elf", 300, lambda n: expect_abs_f32(n)),
        ("notU8Kernel/len300", "notU8Kernel", "asm_kernels.elf", 300, lambda n: expect_not_u8(n)),
        ("addU8Kernel/len300", "addU8Kernel", "asm_kernels.elf", 300, lambda n: expect_add_u8(n)),
        ("subU8Kernel/len300", "subU8Kernel", "asm_kernels.elf", 300, lambda n: expect_sub_u8(n)),
        ("addF32Kernel/len300", "addF32Kernel", "asm_kernels.elf", 300, lambda n: expect_f32_const(n, 5.0)),
        ("mulF32Kernel/len300", "mulF32Kernel", "asm_kernels.elf", 300, lambda n: expect_f32_const(n, 6.0)),
        # len 动态/边界: len=0 走 d44 早退 (不写), len=1/8 小循环
        ("copyKernel/len0", "copyKernel", "asm_copyKernel.elf", 0, lambda n: expect_copy(n)),
        ("copyKernel/len1", "copyKernel", "asm_copyKernel.elf", 1, lambda n: expect_copy(n)),
        ("copyKernel/len8", "copyKernel", "asm_copyKernel.elf", 8, lambda n: expect_copy(n)),
        ("zeroKernel/len0", "zeroKernel", "asm_kernels.elf", 0, lambda n: expect_zero(n)),
        ("fillKernelAB/len0", "fillKernelAB", "asm_kernels.elf", 0, lambda n: expect_fill(n, 0xAB)),
        ("fillKernelAB/len8", "fillKernelAB", "asm_kernels.elf", 8, lambda n: expect_fill(n, 0xAB)),
        ("stride2Kernel/len8", "stride2Kernel", "asm_kernels.elf", 8, lambda n: expect_stride(n, 2)),
        ("branchKernel/len0", "branchKernel", "asm_kernels.elf", 0, lambda n: expect_copy(n)),
        ("branchKernel/len8", "branchKernel", "asm_kernels.elf", 8, lambda n: expect_copy(n)),
        ("copyF32Kernel/len8", "copyF32Kernel", "asm_kernels.elf", 8, lambda n: expect_typed_copy(n, 4)),
        ("copyF32Kernel/len0", "copyF32Kernel", "asm_kernels.elf", 0, lambda n: expect_typed_copy(n, 4)),
        ("copyF16Kernel/len8", "copyF16Kernel", "asm_kernels.elf", 8, lambda n: expect_typed_copy(n, 2)),
        ("memovKernel/len0", "memovKernel", "asm_kernels.elf", 0, lambda n: expect_memov(n)),
        ("absF32Kernel/len0", "absF32Kernel", "asm_kernels.elf", 0, lambda n: expect_abs_f32(n)),
        ("absF32Kernel/len8", "absF32Kernel", "asm_kernels.elf", 8, lambda n: expect_abs_f32(n)),
        ("notU8Kernel/len0", "notU8Kernel", "asm_kernels.elf", 0, lambda n: expect_not_u8(n)),
        ("notU8Kernel/len8", "notU8Kernel", "asm_kernels.elf", 8, lambda n: expect_not_u8(n)),
        ("addU8Kernel/len0", "addU8Kernel", "asm_kernels.elf", 0, lambda n: expect_add_u8(n)),
        ("addU8Kernel/len8", "addU8Kernel", "asm_kernels.elf", 8, lambda n: expect_add_u8(n)),
        ("subU8Kernel/len0", "subU8Kernel", "asm_kernels.elf", 0, lambda n: expect_sub_u8(n)),
        ("addF32Kernel/len0", "addF32Kernel", "asm_kernels.elf", 0, lambda n: expect_f32_const(n, 5.0)),
        ("addF32Kernel/len8", "addF32Kernel", "asm_kernels.elf", 8, lambda n: expect_f32_const(n, 5.0)),
        ("mulF32Kernel/len0", "mulF32Kernel", "asm_kernels.elf", 0, lambda n: expect_f32_const(n, 6.0)),
        ("mulF32Kernel/len8", "mulF32Kernel", "asm_kernels.elf", 8, lambda n: expect_f32_const(n, 6.0)),
    ]
    if only:
        want = set(only)
        cases = [c for c in cases if c[0] in want or c[1] in want]
    return cases


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, **kw)


def adb(args, **kw):
    return run(["adb", "-s", DEVICE] + list(args), **kw)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--no-build", action="store_true", help="不重新生成 ELF")
    ap.add_argument("--only", default="", help="逗号分隔的 case_id 或 kernel 名")
    ap.add_argument("--local-dir", default="/tmp/kc-asm-verify")
    ap.add_argument("--outdir", default=os.path.join(ROOT, "artifacts/xmnpu/kernels"))
    args = ap.parse_args()
    only = [s for s in args.only.split(",") if s] or None

    if not args.no_build:
        r = run([sys.executable, os.path.join(HERE, "xmnpu_kernels.py"), "--outdir", args.outdir],
                text=True)
        if r.returncode != 0:
            print(r.stdout + r.stderr)
            return 2
        print(r.stdout.strip())

    # 检查设备
    st = adb(["get-state"], text=True)
    if st.returncode != 0 or st.stdout.strip() != "device":
        print("adb device not ready:", st.stdout, st.stderr)
        return 2

    cases = build_cases(only)
    if not cases:
        print("no cases matched --only")
        return 2

    # push 需要的 ELF
    for elf in sorted({c[2] for c in cases}):
        local = os.path.join(args.outdir, elf)
        if not os.path.exists(local):
            print("missing ELF:", local)
            return 2
        r = adb(["push", local, REMOTE_DIR + "/" + elf], text=True)
        if r.returncode != 0:
            print("push failed:", r.stdout, r.stderr)
            return 2

    os.makedirs(args.local_dir, exist_ok=True)

    # 远端命令 (无引号内的双引号; 仅内置常量)
    cmds = []
    for cid, kernel, elf, length, _ in cases:
        rbin = "vfy_%s.bin" % re.sub(r"[^A-Za-z0-9_]", "_", cid)
        cmds.append(
            "echo ====CASE:%s; timeout 12 ./xmnpu_elf_run --elf %s --kernel %s "
            "--arg ptr:out:4096:out --arg ptr:in:4096:in --arg u64:%d "
            "--dispatch 1 --block 128 --traversal 1 --out-file out:%s"
            % (cid, elf, kernel, length, rbin))
    inner = "( flock -x 0; cd %s; export LD_LIBRARY_PATH=%s; %s; ) 0< %s" % (
        REMOTE_DIR, LD_PATH, "; ".join(cmds), LOCK)
    shell_arg = 'su -c "%s"' % inner
    r = adb(["shell", shell_arg], text=True, timeout=300)
    out = r.stdout + "\n" + r.stderr
    blocks = {}
    cur = None
    for line in out.splitlines():
        m = re.match(r"====CASE:(\S+)\s*$", line)
        if m:
            cur = m.group(1)
            blocks[cur] = []
        elif cur is not None:
            blocks[cur].append(line)

    ok_all = True
    rows = []
    for cid, kernel, elf, length, exp_fn in cases:
        msgs = blocks.get(cid, [])
        text = "\n".join(msgs)
        rbin = "vfy_%s.bin" % re.sub(r"[^A-Za-z0-9_]", "_", cid)
        # 拉回输出
        p = adb(["exec-out", "su", "-c", "cat %s/%s" % (REMOTE_DIR, rbin)])
        data = p.stdout
        exp = exp_fn(length)
        problems = []
        if len(data) != BUF_SIZE:
            problems.append("pull size %d != %d" % (len(data), BUF_SIZE))
        else:
            if data != exp:
                first = next((i for i, (a, b) in enumerate(zip(data, exp)) if a != b), -1)
                problems.append("bytes mismatch at %d (got %02x want %02x)" % (
                    first, data[first], exp[first]))
        if "LaunchGraphAsync=0 StreamSync=0 DeviceSync=0" not in text:
            problems.append("sync/launch line not OK")
        m = re.search(r"buf out\s+va=0x[0-9a-f]+ size=\d+ fnv64=([0-9a-f]{16}) changed_vs_0x55=(\d+)", text)
        rep_fnv = rep_ch = None
        if not m:
            problems.append("runner fnv line missing")
        else:
            rep_fnv, rep_ch = m.group(1), int(m.group(2))
        lfnv = "%016x" % fnv64(data) if len(data) == BUF_SIZE else "-"
        lch = sum(1 for b in data if b != SENTINEL) if len(data) == BUF_SIZE else -1
        lmd5 = hashlib.md5(data).hexdigest() if len(data) == BUF_SIZE else "-"
        efnv = "%016x" % fnv64(exp)
        ech = sum(1 for b in exp if b != SENTINEL)
        emd5 = hashlib.md5(exp).hexdigest()
        if rep_fnv is not None and rep_fnv != lfnv:
            problems.append("runner fnv %s != local %s" % (rep_fnv, lfnv))
        if lfnv != efnv or lch != ech:
            problems.append("fnv/changed %s/%d != expected %s/%d" % (lfnv, lch, efnv, ech))
        # 与 KERNEL_META 对照 (len=300 主用例)
        meta = K.KERNEL_META.get(kernel)
        if meta is not None and length == 300:
            if lfnv != meta["fnv64"] or lch != meta["changed_vs_0x55"] or lmd5 != meta["out_md5"]:
                problems.append("meta mismatch (fnv %s/%s changed %d/%d md5 %s/%s)" % (
                    lfnv, meta["fnv64"], lch, meta["changed_vs_0x55"], lmd5, meta["out_md5"]))
        # 保存
        local_out = os.path.join(args.local_dir, rbin)
        if len(data) == BUF_SIZE:
            with open(local_out, "wb") as f:
                f.write(data)
        status = "PASS" if not problems else "FAIL"
        if problems:
            ok_all = False
        rows.append((status, cid, lfnv, lch, lmd5, rep_fnv or "-", rep_ch if rep_ch is not None else -1,
                     "; ".join(problems)))

    print("%-4s %-24s %-17s %-4s %-32s %s" % ("res", "case", "fnv64", "chg", "out_md5", "note"))
    for st, cid, lfnv, lch, lmd5, rfnv, rch, note in rows:
        print("%-4s %-24s %-17s %-4d %-32s %s" % (st, cid, lfnv, lch, lmd5, note))
    print("verify_kernels: %d/%d PASS" % (sum(1 for r in rows if r[0] == "PASS"), len(rows)))
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
