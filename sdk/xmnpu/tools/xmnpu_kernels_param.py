#!/usr/bin/env python3
"""xmnpu 运行期参数 (inline scalar) 内核生成 / 真机验证 (kc-asm).

核心发现 (真机 probe, 见 notes/xmnpu-param-abi.md):
  - 硬件在 kernel 第一条指令前把 inline 参数按 **sreg 槽号 == .k_arg word slot**
    预载进 s0..s7 (u64 占 2 个槽: slot s, s+1 -> s[s], s[s+1]; u32 占 1 槽)。
    slot >= 8 不预载 (读出来是硬件内部残值)。
  - 标准 copyKernel prologue 会把 s6/s7/s8 覆盖成 7/0/0xf7, 故参数需在
    pre_prologue (prologue 之前) 用 0x602/14 mode=0 (v = sreg + 0) 转存到 vreg。
  - len 必须放在 slot4 **u64** (占 word4, word5=0): prologue 的 d02/13
    s250<-0x6004 与循环尾 d02/13 s250<-0xc004 是 64-bit 计数; 实测 word5 非零
    (例如 u32 len 后面紧跟 scale) 会 StreamSync=14 挂死 (~5.5s)。loop 参数槽
    固定在 word4, 不能挪到 slot8 (StreamSync=14)。
  - 因 len 占 word4/5, 运行期标量只能放 **slot6, slot7** (u32; s6/s7 预载)。
  - 每轮 4B 元素: vmem_load b4=0x00 low=0x04000802, stride s6=4,
    vmem_store b4=0x00 low=0x04000800; f32 ALU: 602/00 MUL, 01 ADD, 02 MIN, 03 MAX.

内核 (统一 len 元素数; f32 时写出 len*4 字节):
  - fmaF32Kernel: args = out(u64 slot0), in(u64 slot2), len(u64 slot4),
      scale(u32 slot6, f32 bits), bias(u32 slot7, f32 bits)
      out[i] = f32(f32(in[i] * scale) + bias)
  - scaleF32U64Kernel: args = out(u64 0), in(u64 2), len(u64 4),
      scale(u64 slot6, 低 32 位=f32 bits, 高 32 位须 0)  (演示 u64 标量参数)
      out[i] = f32(in[i] * scale)
  - clampFmaF32Kernel: 同 fmaF32Kernel 参数, 输出 clamp(out, 0.0, 6.0) (固定界, vreg 常量)

用法:
  python3 tools/xmnpu_kernels_param.py --selftest
  python3 tools/xmnpu_kernels_param.py --build      # artifacts/xmnpu/kernels/asm_param.elf
  python3 tools/xmnpu_kernels_param.py --verify     # 真机对拍 (flock + timeout 12)
"""
import argparse
import hashlib
import math
import os
import struct
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import xmnpu_asm as A  # noqa: E402

SREG = 16
VREG = 16
DEVICE = "192.168.233.158:5555"
REMOTE_DIR = "/data/local/tmp/fsr4_npu/xmnpu"
LOCK = "/data/local/tmp/fsr4_npu/.devlock"
LD_PATH = "/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64"
OUTDIR = os.path.join(ROOT, "artifacts", "xmnpu", "kernels")
LOCAL_DIR = "/tmp/kc-asm-param"
ELF_NAME = "asm_param.elf"


def f2u(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def u2f(u):
    return struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]


# ---- .k_arg raw: slot | (dtype<<8), dtype 3=u64, 2=u32 ----------------------
ARGS_FMA = [0x0300, 0x0302, 0x0304, 0x0206, 0x0207]
ARGS_SCALE_U64 = [0x0300, 0x0302, 0x0304, 0x0306]


def _presave(same_slot):
    """在 prologue 之前把 sreg[slot] 转存到 vreg (v15=0, 602/14 mode=0)."""
    pre = [A.movi_v(15, 0), A.sync()]
    for dst, slot in same_slot:
        pre.append(A.vec_binary(0x14, reg=dst, src_a=slot, src_b=15, mode=0))
        pre.append(A.sync())
    return pre


def _fma_ops():
    # v0 = v0 * v2 ; v0 = v0 + v3
    return [A.vec_binary(0x00, reg=0, src_a=0, src_b=2), A.sync(),
            A.vec_binary(0x01, reg=0, src_a=0, src_b=3), A.sync()]


def _build_kernel(name, pre, post, flavor):
    a = A.copykernel_asm(pre_prologue=pre, post_sync=post, elem_bytes=4, stride=4)
    raw = {"fma": ARGS_FMA, "scale": ARGS_SCALE_U64}[flavor]
    return A.kernel_def(name, a, sreg=SREG, vreg=VREG, arg=A.make_arg_raw(raw))


def fma_f32_kernel(name="fmaF32Kernel"):
    """out[i] = in[i]*scale + bias (scale/bias 为 u32 f32 bits)."""
    pre = _presave([(2, 6), (3, 7)])
    return _build_kernel(name, pre, _fma_ops(), "fma")


def scale_f32_u64_kernel(name="scaleF32U64Kernel"):
    """out[i] = in[i]*scale; scale 为 u64(slot6, 低32位=f32 bits, 高32位=0)."""
    pre = _presave([(2, 6)])
    post = [A.vec_binary(0x00, reg=0, src_a=0, src_b=2), A.sync()]
    return _build_kernel(name, pre, post, "scale")


def clamp_fma_f32_kernel(name="clampFmaF32Kernel", lo=0.0, hi=6.0):
    """out[i] = clamp(in[i]*scale + bias, lo, hi) 固定界."""
    pre = _presave([(2, 6), (3, 7)])
    pre += [A.movi_v(4, f2u(lo)), A.movi_v(5, f2u(hi)), A.sync()]
    post = _fma_ops() + [A.vec_binary(0x03, reg=0, src_a=0, src_b=4), A.sync(),
                         A.vec_binary(0x02, reg=0, src_a=0, src_b=5), A.sync()]
    return _build_kernel(name, pre, post, "fma")


def kernel_set():
    return [fma_f32_kernel(), scale_f32_u64_kernel(), clamp_fma_f32_kernel()]


def build(outdir=None):
    outdir = outdir or OUTDIR
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, ELF_NAME)
    ks = kernel_set()
    A.write_elf(path, ks, module_name="xmnpu_param.mida")
    return path, [k.name for k in ks]


# ---- 真机验证 ---------------------------------------------------------------
VALS = [0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 2.0, 3.5, -123.25, 1e10, -1e10,
        1e-30, -1e-30, 1e20, -1e20, 3e38, -3e38, 65504.0, -65504.0,
        3.14159265, -2.7182818, 100.0, -999.5, 42.0]
NVAL = 300


def input_values(n=NVAL):
    return (VALS * ((n + len(VALS) - 1) // len(VALS)))[:n]


def round_f32(x):
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return x
    try:
        return struct.unpack("<f", struct.pack("<f", x))[0]
    except OverflowError:
        return math.copysign(math.inf, x)


def exp_fma(vals, scale, bias):
    out = []
    for x in vals:
        y = round_f32(round_f32(x * scale) + bias)
        out.append(y)
    return out


def exp_clamp(vals, lo, hi):
    out = []
    for y in vals:
        if y < lo:
            y = lo
        elif y > hi:
            y = hi
        out.append(y)
    return out


def pack_f32s(vals):
    b = bytearray()
    for v in vals:
        try:
            b += struct.pack("<f", v)
        except OverflowError:
            b += struct.pack("<f", math.copysign(math.inf, v))
    return bytes(b)


def adb(args, timeout=60):
    return subprocess.run(["adb", "-s", DEVICE] + args, capture_output=True,
                          text=True, timeout=timeout)


def sh(cmd, timeout=60):
    return adb(["shell", "su -c \"({ flock -x 0; cd %s; export LD_LIBRARY_PATH=%s; "
                "timeout 12 %s; } 0< %s)\"" % (REMOTE_DIR, LD_PATH, cmd, LOCK)],
               timeout=timeout)


def verify(only=None, outdir=None):
    os.makedirs(LOCAL_DIR, exist_ok=True)
    path, names = build(outdir)
    md5 = hashlib.md5(open(path, "rb").read()).hexdigest()
    print("ELF %s size=%d md5=%s kernels=%s" % (path, os.path.getsize(path), md5, names))
    inpath = os.path.join(LOCAL_DIR, "param_in.bin")
    vals = input_values()
    open(inpath, "wb").write(pack_f32s(vals))
    r = adb(["push", path, REMOTE_DIR + "/" + ELF_NAME])
    r2 = adb(["push", inpath, REMOTE_DIR + "/param_in.bin"])
    if r.returncode or r2.returncode:
        print("adb push failed:", r.stderr, r2.stderr)
        return 1
    cases = []
    for sc, bi in [(2.0, 1.0), (-1.5, 0.25), (0.5, -2.0)]:
        tag = "fma_s%g_b%g" % (sc, bi)
        ex = exp_fma(vals, sc, bi)
        cases.append(("fmaF32Kernel", tag, ["--arg", "u64:%d" % NVAL,
                      "--arg", "u32:%d" % f2u(sc), "--arg", "u32:%d" % f2u(bi)], ex))
    for sc in (2.0, -1.5):
        tag = "scale64_s%g" % sc
        ex = [round_f32(x * sc) for x in vals]
        # scale 为 u64 (slot6/7): 低 32 位 = f32 bits, 高 32 = 0
        cases.append(("scaleF32U64Kernel", tag, ["--arg", "u64:%d" % NVAL,
                      "--arg", "u64:%d" % f2u(sc)], ex))
    for sc, bi in [(2.0, 1.0), (-1.5, 0.25)]:
        tag = "clamp_s%g_b%g" % (sc, bi)
        ex = exp_clamp(exp_fma(vals, sc, bi), 0.0, 6.0)
        cases.append(("clampFmaF32Kernel", tag, ["--arg", "u64:%d" % NVAL,
                      "--arg", "u32:%d" % f2u(sc), "--arg", "u32:%d" % f2u(bi)], ex))
    if only:
        cases = [c for c in cases if c[0] in only]
    npass = 0
    for kern, tag, extra, ex in cases:
        outname = "param_out_%s_%s.bin" % (kern, tag)
        args = ["--elf", ELF_NAME, "--kernel", kern,
                "--arg", "ptr:out:4096:out", "--arg", "ptr:in:4096:in"] + extra + [
                "--in-file", "in:param_in.bin", "--out-file", "out:" + outname]
        cmd = "./xmnpu_elf_run " + " ".join(args)
        res = sh(cmd)
        txt = res.stdout + res.stderr
        sync_ok = "StreamSync=0 DeviceSync=0" in txt
        lp = os.path.join(LOCAL_DIR, outname)
        rr = adb(["pull", REMOTE_DIR + "/" + outname, lp])
        ok = False
        detail = ""
        if sync_ok and rr.returncode == 0 and os.path.exists(lp):
            out = open(lp, "rb").read()
            expb = pack_f32s(ex)
            exp_len = len(ex) * 4
            bad = sum(1 for i in range(exp_len) if out[i] != expb[i])
            tail = sum(1 for b in out[exp_len:] if b != 0x55)
            ok = (bad == 0 and tail == 0)
            detail = "mismatch_bytes=%d tail_changed=%d changed=%d" % (
                bad, tail, sum(1 for i in range(1200) if out[i] != 0x55))
        else:
            detail = "sync_ok=%s pull_rc=%d %s" % (sync_ok, rr.returncode,
                                                   txt.strip().splitlines()[-1] if txt.strip() else "")
        if ok:
            npass += 1
        print("[%s] %-24s %-24s %s" % ("PASS" if ok else "FAIL", kern, tag, detail))
    print("verify: %d/%d PASS" % (npass, len(cases)))
    return 0 if npass == len(cases) else 1


def _selftest():
    ks = kernel_set()
    assert len(ks) == 3
    for k in ks:
        ws = struct.unpack("<%dQ" % (len(k.text) // 8), k.text)
        assert len(ws) % 16 == 0, k.name
        assert len(k.arg) == len(k.arg)
        # 存在 EXIT
        assert any(w == A.exit_() for w in ws), k.name
    f = kernel_set()[0]
    ws = struct.unpack("<%dQ" % (len(f.text) // 8), f.text)
    # pre_prologue = 2 + 4 = 6 words: movi_v(15,0), sync, two (602/14, sync)
    assert ws[0] == A.movi_v(15, 0)
    assert ws[1] == A.sync()
    assert ws[2] == A.vec_binary(0x14, reg=2, src_a=6, src_b=15, mode=0)
    assert ws[4] == A.vec_binary(0x14, reg=3, src_a=7, src_b=15, mode=0)
    # 原版 prologue 从 idx6 开始
    assert ws[6] == A.COPY_KERNEL_WORDS[0]
    # 分支标签回填: 找 d44 分支, 目标应为 epilogue (d00/21 0x80f7)
    for i, w in enumerate(ws):
        fl = __import__("xmnpu_isa").fields(w)
        if fl["op"] == 0xD44:
            tgt = i + fl["low"]
            assert ws[tgt] == A.s_alu(0xD00, 0x21, 0x80F7, b6l=0xF, b5h=7), (i, tgt)
            break
    else:
        raise AssertionError("no d44")
    # 原版 copykernel_asm 默认仍逐字等价
    assert A.copykernel_asm().resolve() == A.COPY_KERNEL_WORDS
    # 期望值本机自检
    assert f2u(2.0) == 0x40000000 and f2u(-1.5) == 0xBFC00000
    assert exp_fma([1.0, -2.0], 2.0, 1.0) == [3.0, -3.0]
    assert exp_clamp([-1.0, 0.5, 9.0], 0.0, 6.0) == [0.0, 0.5, 6.0]
    # scaleU64 内核: pre_prologue 4 words 后紧接原版 prologue
    sk = kernel_set()[1]
    sws = struct.unpack("<%dQ" % (len(sk.text) // 8), sk.text)
    assert sws[0] == A.movi_v(15, 0) and sws[1] == A.sync()
    assert sws[2] == A.vec_binary(0x14, reg=2, src_a=6, src_b=15, mode=0)
    assert sws[4] == A.COPY_KERNEL_WORDS[0]
    print("xmnpu_kernels_param selftest OK (3 kernels)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--outdir", default=None)
    args = ap.parse_args()
    if args.selftest:
        _selftest()
        return 0
    if args.build:
        print(build(args.outdir))
        return 0
    if args.verify:
        only = set(args.only.split(",")) if args.only else None
        return verify(only, args.outdir)
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
