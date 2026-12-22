#!/usr/bin/env python3
"""xmnpu 元素算子真机 bit-exact 测试（kc-elem；2026-12-18）.

覆盖:
  1. f32 仿射+clamp 内核 `elem_affine_f32`（ElemAffineF32Kernel，含 ±inf clamp、
     自动零 b 缓冲、非 512 倍数尾部）与逐 lane 乘内核 `elem_mul_f32`。
  2. i8 管线: dense_s8_f32 -> elem_affine_f32 (residual add + ReLU/clamp) ->
     stock_quant_f32_i8（per-tensor scale/zp）：relu / requant / 残差加+ReLU /
     非零 bias+clamp+zp；形状覆盖 W=16/32, R=256..2560（含 64x40 C=16/32）。
  3. per-channel（两半 scale）量化: dense×2 -> elem add+relu -> elem_mul_f32
     (512 槽 per-channel 倒数向量常量缓冲) -> stock_quant_f32_i8(scale=1,zp=0)；
     数学上等价 RNE(y * (1/s_c))，bit-exact 对拍。

流程同 tools/test_xmnpu_dense_cvt.py：真机 adb + flock .devlock；push
xmnpu_kgraph_run / dense_cvt.elf / quant.elf / 测试用 union elem.elf，
逐 case push plan.xkg 与 --in-file 缓冲，执行后 pull --out-file 逐字节对比。

用法:
  python3 tools/test_xmnpu_elem.py --selftest      # CPU-only 对拍（不碰设备）
  python3 tools/test_xmnpu_elem.py --verify        # 真机 bit-exact
  python3 tools/test_xmnpu_elem.py --verify --only pc_   # 只跑名字含 pc_ 的
"""
import argparse
import hashlib
import os
import shutil
import subprocess
import sys

import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(WS, "tools"))
import xmnpu_kernels_elem as KE
import xmnpu_kernels_dense as KD
import xmnpu_elem_ops as AP
import xmnpu_dense as DN
import xmnpu_quant_stock_ops as SQ

ADB = os.environ.get("ADB", "/usr/bin/adb")
SERIAL = os.environ.get("SERIAL", "192.168.233.158:5555")
RUNNER = os.path.join(WS, "tools/npu/out/xmnpu_kgraph_run")
DEV_DIR = os.environ.get("ELEM_DEV_DIR", "/data/local/tmp/fsr4_npu/xmnpu/elemtest")
DEV_LOCK = "/data/local/tmp/fsr4_npu/.devlock"
TMP = "/tmp/xmnpu_elem_test"


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------
def pad_raw(raw, size):
    raw = bytes(raw)
    if len(raw) > size:
        raise ValueError("raw %d > size %d" % (len(raw), size))
    return raw + b"\x00" * (size - len(raw))


def f32b(v):
    return np.float32(v)


def rint_clip_i8(v, zp=0):
    """stock quant 的整数化: RNE -> int64 (+zp) -> clamp [-128,127]."""
    return np.clip(np.rint(v).astype(np.int64) + int(zp), -128, 127).astype(np.int8)


def quant_ref_f32(x, scale, zp):
    inv = np.float32(1.0) / np.float32(np.float32(scale))
    return rint_clip_i8(x.astype(np.float32) * inv, zp)


def rand_f32(rng, n, lo=-6.0, hi=6.0):
    return rng.uniform(lo, hi, size=n).astype(np.float32)


def rand_i8(rng, n):
    return rng.integers(-128, 128, size=n).astype(np.int8)


# ---------------------------------------------------------------------------
# case 构造: 每个 case 返回 (name, ir, feed, expected_bytes)
# ---------------------------------------------------------------------------
def elem_case(name, n, ka, kb, bias, lo, hi, seed=1, b_zero=False, mul=False,
              len_override=None):
    rng = np.random.default_rng(seed)
    L = int(len_override or n)
    R = max(1, (L + 511) // 512)
    N = R * 512
    a = rand_f32(rng, N)
    if b_zero:
        b = np.zeros(N, dtype=np.float32)
    else:
        b = rand_f32(rng, N)
    inputs = {"a": N * 4}
    feed = {"a": a.astype("<f4").tobytes()}
    if not b_zero:
        inputs["b"] = N * 4
        feed["b"] = b.astype("<f4").tobytes()
    if mul:
        node = {"op": "elem_mul_f32", "a": "a", "b": "b", "out": "y", "len": L,
                "bias": bias, "lo": lo, "hi": hi}
        s = (a * b) + f32b(bias)
    else:
        node = {"op": "elem_affine_f32", "a": "a", "out": "y", "len": L,
                "ka": ka, "kb": kb, "bias": bias, "lo": lo, "hi": hi}
        if not b_zero:
            node["b"] = "b"
        s = (a * f32b(ka) + b * f32b(kb)) + f32b(bias)
    y = np.minimum(np.maximum(s, f32b(lo)), f32b(hi)).astype("<f4")
    ir = {"inputs": inputs, "nodes": [node], "outputs": ["y"]}
    return name, ir, feed, y.tobytes()


def i8_case(name, a8, b8, W, R, ka, kb, bias, lo, hi, scale, zp, seed=7):
    """dense_s8_f32(a/b) -> elem_affine_f32 -> stock_quant_f32_i8."""
    n = len(a8)
    assert W * R == n, (W, R, n)
    assert n % 512 == 0
    af = a8.astype(np.float32)
    bf = b8.astype(np.float32)
    y = (af * f32b(ka) + bf * f32b(kb)) + f32b(bias)
    y = np.minimum(np.maximum(y, f32b(lo)), f32b(hi)).astype(np.float32)
    q = quant_ref_f32(y, scale, zp)
    ir = {
        "inputs": {"a": n, "b": n},
        "nodes": [
            {"op": "dense_s8_f32", "in": ["a"], "out": "af", "len": n},
            {"op": "dense_s8_f32", "in": ["b"], "out": "bf", "len": n},
            {"op": "elem_affine_f32", "a": "af", "b": "bf", "out": "y", "len": n,
             "ka": ka, "kb": kb, "bias": bias, "lo": lo, "hi": hi},
            {"op": "stock_quant_f32_i8", "input": "y", "out": "q", "W": W, "R": R,
             "scale": scale, "zp": zp},
        ],
        "outputs": ["q"],
    }
    feed = {"a": a8.tobytes(), "b": b8.tobytes()}
    return name, ir, feed, q.tobytes()


def unary_i8_case(name, x8, W, R, ka, lo, hi, scale, zp):
    """dense_s8_f32 -> elem_affine_f32 (b auto zero) -> stock_quant_f32_i8."""
    n = len(x8)
    assert W * R == n and n % 512 == 0
    y = x8.astype(np.float32) * f32b(ka) + f32b(0.0)  # b=0, kb=0, bias=0
    y = np.minimum(np.maximum(y, f32b(lo)), f32b(hi)).astype(np.float32)
    q = quant_ref_f32(y, scale, zp)
    ir = {
        "inputs": {"x": n},
        "nodes": [
            {"op": "dense_s8_f32", "in": ["x"], "out": "xf", "len": n},
            {"op": "elem_affine_f32", "a": "xf", "out": "y", "len": n,
             "ka": ka, "kb": 0.0, "bias": 0.0, "lo": lo, "hi": hi},
            {"op": "stock_quant_f32_i8", "input": "y", "out": "q", "W": W, "R": R,
             "scale": scale, "zp": zp},
        ],
        "outputs": ["q"],
    }
    return name, ir, {"x": x8.tobytes()}, q.tobytes()


def pc_twohalf_case(name, a8, b8, C, R, sa, sb, scale_lo, scale_hi, seed=11):
    """per-channel 两半 scale: 前 C/2 通道 scale_lo，后 C/2 通道 scale_hi."""
    n = len(a8)
    assert C * R == n and n % 512 == 0 and 512 % C == 0 and C % 2 == 0
    assert C <= 1024
    # 每 channel 的 f32 倒数（与 stock quant 相同公式 inv = 1.0f/scale32）
    inv = np.empty(C, dtype=np.float32)
    inv[:C // 2] = np.float32(1.0) / f32b(scale_lo)
    inv[C // 2:] = np.float32(1.0) / f32b(scale_hi)
    # 512 lane 常量向量（行内周期 C；C|512 ⇒ 每行相同）
    pat = np.tile(inv, 512 // C).astype("<f4")
    mvec = np.tile(pat, n // 512)
    assert len(mvec) == n
    af = a8.astype(np.float32)
    bf = b8.astype(np.float32)
    y = (af * f32b(sa) + bf * f32b(sb)) + f32b(0.0)
    y = np.minimum(np.maximum(y, f32b(0.0)), f32b(np.inf)).astype(np.float32)
    y2 = (y * mvec) + f32b(0.0)
    y2 = np.minimum(np.maximum(y2, f32b(-np.inf)), f32b(np.inf)).astype(np.float32)
    # quant: scale=1.0, zp=0 -> RNE(y2 * 1.0)
    inv_q = np.float32(1.0) / np.float32(1.0)
    q = rint_clip_i8(y2 * inv_q, 0)
    ir = {
        "inputs": {"a": n, "b": n, "mvec": n * 4},
        "nodes": [
            {"op": "dense_s8_f32", "in": ["a"], "out": "af", "len": n},
            {"op": "dense_s8_f32", "in": ["b"], "out": "bf", "len": n},
            {"op": "elem_affine_f32", "a": "af", "b": "bf", "out": "y", "len": n,
             "ka": sa, "kb": sb, "bias": 0.0, "lo": 0.0, "hi": float("inf")},
            {"op": "elem_mul_f32", "a": "y", "b": "mvec", "out": "y2", "len": n,
             "bias": 0.0, "lo": float("-inf"), "hi": float("inf")},
            {"op": "stock_quant_f32_i8", "input": "y2", "out": "q", "W": C, "R": R,
             "scale": 1.0, "zp": 0},
        ],
        "outputs": ["q"],
    }
    feed = {"a": a8.tobytes(), "b": b8.tobytes(), "mvec": mvec.tobytes()}
    return name, ir, feed, q.tobytes()


def make_cases():
    rng = np.random.default_rng(2026)
    cases = []

    # ---- f32 elem 内核单测 ----
    cases.append(elem_case("k_f32_R1", 512, 0.75, -0.5, 1.25, -3.5, 2.5, seed=1))
    cases.append(elem_case("k_f32_R8", 4096, 0.75, -0.5, 1.25, -3.5, 2.5, seed=2))
    cases.append(elem_case("k_f32_inf_autoB", 1024, 1.0, 0.25, 0.0,
                           float("-inf"), float("inf"), seed=3, b_zero=True))
    cases.append(elem_case("k_f32_tail1000", 1024, 1.5, 0.125, -0.25, 0.0, 4.0,
                           seed=4, len_override=1000))
    cases.append(elem_case("k_f32_mul", 512, 0.0, 0.0, 0.5, -2.0, 2.0, seed=5, mul=True))

    # ---- i8 单输入: relu / requant ----
    x = rand_i8(rng, 4096)
    cases.append(unary_i8_case("i8_relu_W16_R256", x, 16, 256, 1.0, 0.0,
                               float("inf"), 0.0625, 0))
    x = rand_i8(rng, 4096)
    cases.append(unary_i8_case("i8_relu_scale1_W16_R256", x, 16, 256, 1.0, 0.0,
                               float("inf"), 1.0, 0))
    x = rand_i8(rng, 4096)
    cases.append(unary_i8_case("i8_requant_W32_R128", x, 32, 128, 0.37,
                               float("-inf"), float("inf"), 0.73, 0))

    # ---- i8 残差加 + ReLU/重定量 (per-tensor) ----
    a = rand_i8(rng, 4096); b = rand_i8(rng, 4096)
    cases.append(i8_case("i8_resadd_relu_W16_R256", a, b, 16, 256,
                         0.05, 0.07, 0.0, 0.0, float("inf"), 0.1, 0))
    a = rand_i8(rng, 4096); b = rand_i8(rng, 4096)
    cases.append(i8_case("i8_resadd_bias_zp_W16_R256", a, b, 16, 256,
                         0.03, 0.02, -1.5, -10.0, 10.0, 0.05, -12))
    # 64x40 C=16: 2560*16 = 40960 elems (80 tile rows), W=16 R=2560
    n = 40960
    a = rand_i8(rng, n); b = rand_i8(rng, n)
    cases.append(i8_case("i8_resadd_relu_64x40_C16", a, b, 16, 2560,
                         0.05, 0.07, 0.0, 0.0, float("inf"), 0.1, 0))
    # W=32 R=960 (60 tile rows) 与 64x40 C=32: 81920 elems, W=32 R=2560
    n = 30720
    a = rand_i8(rng, n); b = rand_i8(rng, n)
    cases.append(i8_case("i8_resadd_relu_W32_R960", a, b, 32, 960,
                         0.05, 0.07, 0.0, 0.0, float("inf"), 0.1, 0))
    n = 81920
    a = rand_i8(rng, n); b = rand_i8(rng, n)
    cases.append(i8_case("i8_resadd_relu_64x40_C32", a, b, 32, 2560,
                         0.05, 0.07, 0.0, 0.0, float("inf"), 0.1, 0))
    # R=9600 行 (W=16, 153600 elems, 300 tile rows) 覆盖大 R 的 stock quant 几何
    n = 153600
    a = rand_i8(rng, n); b = rand_i8(rng, n)
    cases.append(i8_case("i8_resadd_relu_C16_R9600", a, b, 16, 9600,
                         0.05, 0.07, 0.0, 0.0, float("inf"), 0.1, 0))

    # ---- per-channel 两半 scale 原型 ----
    n = 1024
    a = rand_i8(rng, n); b = rand_i8(rng, n)
    cases.append(pc_twohalf_case("pc_twohalf_C16_R64", a, b, 16, 64,
                                 0.05, 0.07, 0.05, 0.12))
    n = 40960  # 64x40 C=16
    a = rand_i8(rng, n); b = rand_i8(rng, n)
    cases.append(pc_twohalf_case("pc_twohalf_C16_R2560", a, b, 16, 2560,
                                 0.05, 0.07, 0.05, 0.12))
    n = 30720  # W=32 R=960
    a = rand_i8(rng, n); b = rand_i8(rng, n)
    cases.append(pc_twohalf_case("pc_twohalf_C32_R960", a, b, 32, 960,
                                 0.05, 0.07, 0.05, 0.12))
    n = 61440  # W=64 R=960 (FSR4 C=64 body 两半)
    a = rand_i8(rng, n); b = rand_i8(rng, n)
    cases.append(pc_twohalf_case("pc_twohalf_C64_R960", a, b, 64, 960,
                                 0.05, 0.07, 0.05, 0.12))
    return cases


# ---------------------------------------------------------------------------
# CPU 自检 + ELF 构建
# ---------------------------------------------------------------------------
def all_configs(cases):
    cfgs = dict(KE.CANONICAL_CONFIGS)
    for name, ir, feed, exp in cases:
        cfgs.update(AP.elem_configs(ir))
    return cfgs


def build_test_elf(cases, path):
    cfgs = all_configs(cases)
    data = KE.build_elf_bytes(cfgs)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)
    return path, data, cfgs


def selftest_cpu(cases, elf_path):
    import xmnpu_elf
    data = open(elf_path, "rb").read()
    m = xmnpu_elf.MidaElf.parse(data)
    knames = {k.name for k in m.kernels}
    for name, ir, feed, exp in cases:
        c = AP.compile_graph(ir)
        env = AP.interpret(ir, c, feed)
        n = len(ir["outputs"])
        assert n >= 1
        for out in ir["outputs"]:
            got = env[out].tobytes()
            assert got == exp, "%s: interpret mismatch" % name
            assert len(got) == c["bufs"][out]["size"]
        for nd in c["nodes"]:
            if nd["elf"] == "elem.elf":
                assert nd["kernel"] in knames, "%s: kernel %s missing in union ELF" % (
                    name, nd["kernel"])
            elif nd["elf"] == DN.DENSE_ELF:
                assert nd["kernel"] in KD.KERNELS, "%s: kernel %s missing" % (
                    name, nd["kernel"])
            else:
                assert nd["elf"] == "quant.elf" and nd["kernel"] == SQ.kernel_name(
                    "f32", "f32", "i8"), "%s: odd elf %s" % (name, nd["elf"])
        # 每个输入/hex 缓冲都要能由 --in-file 提供且大小 = 声明
        for bname, b in c["bufs"].items():
            pinit = "in" if b["init"].startswith("hex:") else b["init"]
            if pinit != "in":
                continue
            if not b["init"].startswith("hex:"):
                assert bname in feed, "%s: no feed for %s" % (name, bname)
                assert len(feed[bname]) <= b["size"]
        print("  [%s] CPU OK: %s" % (name, " -> ".join(
            "%s:%s" % (nd["id"], nd["kernel"]) for nd in c["nodes"])))
    print("union elem.elf: %d kernels, %d B, md5 %s" % (
        len(knames), len(data), hashlib.md5(data).hexdigest()))


def selftest_r_guard():
    """R u16 上限守卫（MAX_ELEM_R=65535）：超限/负 len 显式报错，不静默截断."""
    for bad in (-1, 512 * (AP.MAX_ELEM_R + 1)):
        try:
            AP._elem_layout(bad)
            raise AssertionError("expected ValueError for len=%r" % (bad,))
        except ValueError:
            pass
    for fn, arg in ((AP.elem_tma_extra, 0), (AP.elem_tma_extra, AP.MAX_ELEM_R + 1),
                    (AP.elem_extra, 0), (AP.elem_extra, AP.MAX_ELEM_R + 1)):
        try:
            fn(arg)
            raise AssertionError("expected ValueError for %s(%r)" % (fn.__name__, arg))
        except ValueError:
            pass
    R, N = AP._elem_layout(512 * AP.MAX_ELEM_R)
    assert (R, N) == (AP.MAX_ELEM_R, 512 * AP.MAX_ELEM_R)
    assert AP.elem_tma_extra(AP.MAX_ELEM_R).endswith(":512,65535,1,1:512,1,1,1")
    # 图编译路径同样 fail-closed（len 超过 512*65535）
    ir = {"inputs": {"a": 4 * 512 * (AP.MAX_ELEM_R + 1)},
          "nodes": [{"op": "elem_affine_f32", "a": "a", "out": "y",
                     "len": 512 * (AP.MAX_ELEM_R + 1), "ka": 1.0, "kb": 0.0,
                     "bias": 0.0, "lo": float("-inf"), "hi": float("inf")}],
          "outputs": ["y"]}
    try:
        AP.compile_graph(ir)
        raise AssertionError("expected ValueError for elem len>512*65535")
    except ValueError:
        pass
    print("  [r_guard] OK: R<=65535 accepted; R>65535 / len<0 rejected (ValueError)")


# ---------------------------------------------------------------------------
# 真机
# ---------------------------------------------------------------------------
def adb(*a, check=True, timeout=180):
    try:
        r = subprocess.run([ADB, "-s", SERIAL, *a], capture_output=True, text=True,
                           timeout=timeout)
    except subprocess.TimeoutExpired:
        print("ADB TIMEOUT", a)
        return subprocess.CompletedProcess([ADB, *a], 124, "", "timeout")
    if check and r.returncode != 0:
        print("ADB FAIL", a, r.stdout[-400:], r.stderr[-400:])
    return r


def emit_in_files(c, d, feed):
    written = []
    for name, b in c["bufs"].items():
        init = b["init"]
        plan_in = "in" if init.startswith("hex:") else init
        if plan_in != "in":
            continue
        size = b["size"]
        if init.startswith("hex:"):
            raw = bytes.fromhex(init[4:])
        else:
            raw = feed[name]
        buf = pad_raw(raw, size)
        p = os.path.join(d, name + ".bin")
        with open(p, "wb") as f:
            f.write(buf)
        written.append((name, p))
    return written


def run_case(name, ir, feed, exp, tmp, dev=True):
    d = os.path.join(tmp, name)
    os.makedirs(d, exist_ok=True)
    c = AP.compile_graph(ir)
    # CPU 参考必须与给定 expected 一致（防止参考退化）
    env = AP.interpret(ir, c, feed)
    for out in ir["outputs"]:
        if env[out].tobytes() != exp:
            print("  [%s] INTERNAL ref mismatch for %s" % (name, out))
            return False
    open(os.path.join(d, "plan.xkg"), "w").write(c["plan"])
    infiles = emit_in_files(c, d, feed)
    if not dev:
        return True
    rem = DEV_DIR + "/" + name
    adb("shell", "mkdir -p " + rem, check=False)
    adb("push", os.path.join(d, "plan.xkg"), rem + "/plan.xkg")
    args = []
    for n, p in infiles:
        adb("push", p, rem + "/" + n + ".bin")
        args += ["--in-file", "%s:%s.bin" % (n, n)]
    for n in ir["outputs"]:
        args += ["--out-file", "%s:out_%s.bin" % (n, n)]
    sh = ('su -c "{ flock -x 0; cd %s && LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64 '
          'timeout 30 ../xmnpu_kgraph_run --plan plan.xkg --elf-dir .. %s; } 0< %s"'
          % (rem, " ".join(args), DEV_LOCK))
    r = adb("shell", sh, check=False)
    lines = [l for l in (r.stdout + r.stderr).splitlines() if l.strip()]
    ok = True
    for n in ir["outputs"]:
        gotp = os.path.join(d, "out_%s.bin" % n)
        if os.path.exists(gotp):
            os.remove(gotp)
        adb("pull", rem + "/out_%s.bin" % n, gotp, check=False)
        if not os.path.exists(gotp):
            print("  [%s] %s FAIL no out_%s.bin" % (name, n, n))
            ok = False
            continue
        got = open(gotp, "rb").read()
        e = exp
        if got == e:
            print("  [%s] %s PASS (%d B)" % (name, n, len(got)))
        else:
            ok = False
            ng = min(len(got), len(e))
            nd = sum(1 for x, y in zip(got[:ng], e[:ng]) if x != y)
            print("  [%s] %s FAIL len got=%d exp=%d ndiff=%d/%d" % (
                name, n, len(got), len(e), nd, ng))
            idx = np.flatnonzero(np.frombuffer(got[:ng], np.uint8) !=
                                 np.frombuffer(e[:ng], np.uint8))[:8]
            print("    first diff:", [int(i) for i in idx])
            print("    got head:", got[:32].hex())
            print("    exp head:", e[:32].hex())
    if not ok:
        print("  device rc=%d" % r.returncode)
        for l in lines[:25]:
            print("   |", l)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true", help="CPU-only 自检")
    ap.add_argument("--local-only", action="store_true")
    ap.add_argument("--verify", action="store_true", help="真机 bit-exact 测试")
    ap.add_argument("--only", default=None)
    ap.add_argument("--build", action="store_true", help="只构建 union elem.elf 到 TMP")
    a = ap.parse_args()
    cases = make_cases()
    if a.only:
        cases = [c for c in cases if a.only in c[0]]
        if not cases:
            print("no case matches %r" % a.only)
            return 1
    shutil.rmtree(TMP, ignore_errors=True)
    os.makedirs(TMP)
    elf_path, elf_data, cfgs = build_test_elf(cases, os.path.join(TMP, "elem.elf"))
    print("union elem.elf %s (%d B md5 %s, %d kernels)" % (
        elf_path, len(elf_data), hashlib.md5(elf_data).hexdigest(), len(cfgs)))
    selftest_cpu(cases, elf_path)
    selftest_r_guard()
    if a.build or a.selftest or a.local_only:
        return 0
    if not a.verify:
        print("pass --selftest or --verify")
        return 0
    # ---- device ----
    adb("shell", "mkdir -p " + DEV_DIR, check=False)
    adb("push", RUNNER, DEV_DIR + "/xmnpu_kgraph_run")
    adb("push", DN.DENSE_ELF_PATH, DEV_DIR + "/" + DN.DENSE_ELF)
    adb("push", elf_path, DEV_DIR + "/elem.elf")
    qelf = SQ.ELF_SRC if os.path.exists(SQ.ELF_SRC) else SQ.ELF_FALLBACK
    if not os.path.exists(qelf):
        print("missing stock quant ELF:", qelf)
        return 1
    adb("push", qelf, DEV_DIR + "/quant.elf")
    ok = 0
    for name, ir, feed, exp in cases:
        if run_case(name, ir, feed, exp, TMP, dev=True):
            ok += 1
    print("RESULT %d/%d" % (ok, len(cases)))
    return 0 if ok == len(cases) else 1


if __name__ == "__main__":
    sys.exit(main())
