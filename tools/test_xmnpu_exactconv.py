#!/usr/bin/env python3
"""kc-fsr402-exactconv 测试（纯离线指令级仿真，不碰设备）.

覆盖:
  1. xmnpu_exactconv_ops 结构/编码静态检查：body 的 SYNC 结构、ELF 对齐/元数据、
     TMA 描述符几何/窗口上限/buffer 大小。
  2. 随机数据下多组 spec 的指令级仿真 vs numpy 真 exact 参考逐位一致（f32 位相等 /
     f16 位相等），包含: P=1/2/4、phase_base、f16/s8/u8 输入、f16/s8/u8/f32
     权重、w_scale 常量、bias、post_scale、f16 输出、broadcast 权重模式、
     奇数 C、不同 OC/n_blocks。
  3. 真实 FSR4 pass p0/p3/p6 权重与输入（64x40 seed0；--full 追加 320x240 seed7；
     --extra-seed 追加随机输入）下，指令级仿真结果经 host 量化后与 fsr4_ref
     真 exact 参考（R.run_model）逐字节（int8）对拍，期望 0 mismatch。
  4. 整数精确部分和一致性: P=2(pb0)+P=2(pb2) 原始和 * w_scale == P=4 输出
     （仅对 s8 整数权重成立且位相等；f16 权重需顺序累加，不适用）。
  5. --device-plan: 打印设备解锁后真机验证的 runner 命令计划（不执行）。

用法:
  tools/mlvenv/bin/python tools/test_xmnpu_exactconv.py
  tools/mlvenv/bin/python tools/test_xmnpu_exactconv.py --full
  tools/mlvenv/bin/python tools/test_xmnpu_exactconv.py --device-plan
"""
from __future__ import annotations

import argparse
import os
import sys
import subprocess

import numpy as np

TOOLS = os.path.dirname(os.path.abspath(__file__))
if TOOLS not in sys.path:
    sys.path.insert(0, TOOLS)
import xmnpu_asm as A  # noqa: E402
import xmnpu_exactconv_ops as EO  # noqa: E402
import xmnpu_kernels_exactconv as KE  # noqa: E402

ROOT = os.path.dirname(TOOLS)


def _rand_inputs(rng, spec, n_pix):
    C, OC = spec.C, spec.OC
    if spec.in_kind == "f16":
        x = (rng.standard_normal((4, n_pix, C)) * 0.7).astype(np.float16)
    elif spec.in_kind == "s8":
        x = rng.integers(-120, 121, size=(4, n_pix, C), dtype=np.int16).astype(np.int8)
    else:
        x = rng.integers(0, 240, size=(4, n_pix, C), dtype=np.uint16).astype(np.uint8)
    ws = []
    for _ in range(spec.phases):
        if spec.w_kind == "f16":
            ws.append((rng.standard_normal((C, OC)) * 0.15).astype(np.float16))
        elif spec.w_kind == "s8":
            ws.append(rng.integers(-60, 61, size=(C, OC), dtype=np.int16).astype(np.int8))
        elif spec.w_kind == "u8":
            ws.append(rng.integers(0, 120, size=(C, OC), dtype=np.uint16).astype(np.uint8))
        else:
            ws.append((rng.standard_normal((C, OC)) * 0.15).astype(np.float32))
    bias = (rng.standard_normal(OC) * 0.2).astype(np.float16) if spec.bias else None
    return x, ws, bias


def _compare(spec, x, ws, bias):
    s = spec.norm()
    ref = EO.reference_exact(s, x, ws, bias)
    sim = EO.simulate_kernel(s, x, ws, bias)
    if s.out_kind == "f32":
        ok = np.array_equal(ref.view(np.uint32), sim.astype(np.float32).view(np.uint32))
        if not ok:
            bad = np.argwhere(ref.view(np.uint32) != sim.astype(np.float32).view(np.uint32))
            return False, "first %r ref=%r sim=%r (%d bad)" % (
                bad[0], ref[tuple(bad[0])], sim[tuple(bad[0])], len(bad))
        return True, ""
    ok = np.array_equal(ref.view(np.uint16), sim.view(np.uint16))
    if not ok:
        bad = np.argwhere(ref.view(np.uint16) != sim.view(np.uint16))
        return False, "first %r ref=%r sim=%r (%d bad)" % (
            bad[0], ref[tuple(bad[0])], sim[tuple(bad[0])], len(bad))
    return True, ""


def test_selftests():
    EO._selftest()
    KE._selftest()
    return True, "ops/kernels selftest"


def test_spec_matrix():
    rng = np.random.default_rng(20261218)
    specs = []
    # 基础 f16 输入
    for phases, pb, C, OC, bias, out, wmode in [
        (4, 0, 16, 16, True, "f32", "replicated"),
        (4, 0, 16, 32, True, "f32", "replicated"),
        (4, 0, 16, 16, True, "f16", "replicated"),
        (4, 0, 8, 8, False, "f32", "replicated"),
        (2, 0, 16, 16, False, "f32", "broadcast"),
        (2, 2, 16, 16, False, "f32", "replicated"),
        (1, 0, 16, 16, False, "f32", "replicated"),
        (1, 3, 16, 32, False, "f32", "replicated"),
        (4, 0, 7, 16, True, "f32", "replicated"),    # 奇数 C
        (4, 0, 1, 16, True, "f32", "replicated"),    # C=1
        (4, 0, 12, 64, False, "f32", "replicated"),
    ]:
        specs.append(EO.ExactConvSpec(in_kind="f16", w_kind="f16", out_kind=out,
                                      C=C, OC=OC, phases=phases, phase_base=pb,
                                      bias=bias, weight_mode=wmode))
    # s8/u8 输入 + w_scale
    specs += [
        EO.ExactConvSpec(in_kind="s8", w_kind="s8", out_kind="f32", C=16, OC=32,
                         phases=4, phase_base=0, bias=True, post_scale=0.021448098,
                         w_scale=0.003343969),
        EO.ExactConvSpec(in_kind="u8", w_kind="u8", out_kind="f32", C=8, OC=16,
                         phases=4, phase_base=0, bias=True, post_scale=0.5,
                         w_scale=0.01),
        EO.ExactConvSpec(in_kind="s8", w_kind="s8", out_kind="f16", C=16, OC=16,
                         phases=2, phase_base=2, w_scale=0.007,
                         weight_mode="broadcast"),
        EO.ExactConvSpec(in_kind="s8", w_kind="s8", out_kind="f32", C=32, OC=64,
                         phases=2, phase_base=0, w_scale=0.0033484115),
        EO.ExactConvSpec(in_kind="s8", w_kind="s8", out_kind="f32", C=32, OC=64,
                         phases=2, phase_base=2, w_scale=0.0033484115),
    ]
    # f32 权重（host 反量化）+ u8 输入 + 奇数 C
    specs += [
        EO.ExactConvSpec(in_kind="f16", w_kind="f32", out_kind="f32", C=8, OC=16,
                         phases=1, phase_base=0),
        EO.ExactConvSpec(in_kind="f16", w_kind="f32", out_kind="f32", C=5, OC=16,
                         phases=4, phase_base=0, bias=True, post_scale=1.5),
        EO.ExactConvSpec(in_kind="u8", w_kind="f32", out_kind="f16", C=9, OC=32,
                         phases=2, phase_base=0, weight_mode="broadcast"),
    ]
    n = 0
    for spec in specs:
        s = spec.norm()
        R = EO.TILE // s.OC
        for n_blocks in (1, 2, 3):
            x, ws, bias = _rand_inputs(rng, s, R * n_blocks)
            ok, msg = _compare(s, x, ws, bias)
            if not ok:
                return False, "%s n_blocks=%d: %s" % (EO.kernel_name(s), n_blocks, msg)
            n += 1
    return True, "%d spec/block 组合 sim==ref 位相等" % n


def test_tree_sum_consistency():
    rng = np.random.default_rng(99)
    sp4 = EO.ExactConvSpec(in_kind="s8", w_kind="s8", out_kind="f32", C=16, OC=16,
                           phases=4, phase_base=0, w_scale=0.003)
    sp2a = EO.ExactConvSpec(in_kind="s8", w_kind="s8", out_kind="f32", C=16, OC=16,
                            phases=2, phase_base=0, w_scale=0.003)
    sp2b = EO.ExactConvSpec(in_kind="s8", w_kind="s8", out_kind="f32", C=16, OC=16,
                            phases=2, phase_base=2, w_scale=0.003)
    n_pix = 4 * 32
    x = rng.integers(-120, 121, size=(4, n_pix, 16), dtype=np.int16).astype(np.int8)
    ws = [rng.integers(-60, 61, size=(16, 16), dtype=np.int16).astype(np.int8) for _ in range(4)]
    full = EO.simulate_kernel(sp4, x, ws, None)
    a = EO.simulate_kernel(sp2a, x, ws[:2], None)
    b = EO.simulate_kernel(sp2b, x, ws[2:], None)
    comb = ((a.astype(np.float32) + b.astype(np.float32)).astype(np.float32)
            * np.float32(0.003)).astype(np.float32)
    if not np.array_equal(comb.view(np.uint32), full.view(np.uint32)):
        return False, "s8 P2+P2 != P4"
    return True, "s8 (p01+p23)*ws == p4 bit 相等"


def test_geometry_and_elf():
    import xmnpu_elf
    for spec in KE.SPECS:
        s = spec.norm()
        R = EO.TILE // s.OC
        n_pix = R * 5
        g = EO.geometry(s, n_pix)
        assert g["n_blocks"] == 5
        args = EO.tma_arg_strings(s, n_pix)
        for a in args:
            parts = a.split(":")
            assert parts[0] == "tma" and len(parts) == 7, a
            for seg, nseg in ((parts[4], 3), (parts[5], 4), (parts[6], 4)):
                assert len(seg.split(",")) == nseg, a
        # A: fmt/gid/p1/p2/p3 与几何一致
        assert args[0].startswith("tma:A:%d:0:" % EO.FMT[s.in_kind])
        assert args[1].startswith("tma:B:%d:1:" % EO.FMT[s.w_kind])
        assert args[2].startswith("tma:C:%d:2:" % EO.FMT[s.out_kind])
        bb = EO.buf_bytes(s, n_pix)
        single = (s.phases == 1 and s.phase_base == 0)
        assert bb["A"] == (n_pix if single else 4 * n_pix) * s.C * EO.ELEM[s.in_kind]
        assert bb["C"] == n_pix * s.OC * EO.ELEM[s.out_kind]
        row_bytes = EO.ELEM[s.w_kind] * s.phases * s.C * s.OC + (2 * s.OC if s.bias else 0)
        assert bb["B"] == row_bytes * (1 if s.weight_mode == "broadcast" else 5)
        # body 长度合理、不越界
        assert len(EO.body_words(s)) > 10
        assert EO.TILE * EO.ELEM[s.out_kind] <= 8192
    data = KE.build_elf_bytes()
    m = xmnpu_elf.MidaElf.parse(data)
    assert [k.name for k in m.kernels] == KE.kernel_names()
    for k in m.kernels:
        assert len(k.text) % 128 == 0
        assert k.abi == EO.ABI and k.info == EO.INFO and k.arg == EO.ARG
        ws = EO.kernel_words(next(sp for sp in KE.SPECS if EO.kernel_name(sp) == k.name))
        assert len(ws) * 8 == len(k.text)
    import hashlib
    return True, "%d kernels ELF/几何/描述符 OK (md5 %s)" % (
        len(KE.SPECS), hashlib.md5(data).hexdigest())


def test_real_pass(npz_paths, verbose=True, extra_seed=None):
    results = {}
    for npz in npz_paths:
        r = KE.verify_real_passes(npz, verbose=verbose)
        if extra_seed is not None:
            rx = KE.verify_real_passes(npz, verbose=verbose, seed=extra_seed)
            for k, v in rx.items():
                r["seed%d_%s" % (extra_seed, k)] = v
        results[os.path.basename(npz)] = r
        for k, v in r.items():
            if v.get("mismatch", 1) != 0:
                return False, "%s %s mismatch=%d/%d" % (npz, k, v["mismatch"], v["total"])
    return True, "真实 FSR4 pass p0/p3/p6 仿真 vs fsr4_ref exact 全 0 mismatch (%s)" % ", ".join(
        "%s: %s" % (os.path.basename(npz), "/".join("%s=%d" % (k, v["mismatch"]) for k, v in r.items()))
        for npz, r in results.items())


def print_device_plan():
    print("""\
# 设备解锁后真机验证计划 (kc-fsr402-exactconv)
# 前提: 设备已解锁、KernelSU root 可用; 使用 flock 持锁; 仅小规模先测
# 1) 推 ELF 到设备:
#    adb -s 192.168.233.158:5555 push artifacts/xmnpu/kernels/exactconv.elf <DEV>/xmnpu/exactconv.elf
# 2) 生成最小真机数据 (tools/test_xmnpu_exactconv.py --device-emit /tmp/exactsim):
#    每个内核输出 A.bin / B.bin (replicated n_blocks 份!) / 参考 C.bin
# 3) runner 调用示例 (p0: f16 4-phase C16 OC16 bias -> f32, n_pix=640 R=32 n_blocks=20):
#    ./xmnpu_elf_run --elf exactconv.elf --kernel ExactConv_f16_wf16_p4_c16_o16_f32_biasKernel \\
#      --buf A:81920:zero --buf B:41600:zero --buf C:40960:out \\
#      --in-file A:A.bin --in-file B:B.bin \\
#      --arg tma:A:2:0:512,20,1:512,20,4,1:512,1,4,1 \\
#      --arg tma:B:2:1:1040,20,1:1040,20,1,1:1040,1,1,1 \\
#      --arg tma:C:3:2:512,20,1:512,20,1,1:512,1,1,1 \\
#      --arg u32:0 --arg u32:0 --arg u32:0 \\
#      --block 512 --dispatch 20 --shared 0x20000 --traversal 0 --out-file C:C.bin
#    (descriptor p1/p2/p3 与 EO.tma_arg_strings(spec, n_pix) 完全一致;
#     真实数值由真正的 A/B/C 描述符 p1/p2/p3 字符串替代上面示例)
# 4) 首测顺序: MIN(P=1 C=16 OC=16) -> p0(P=4 bias) -> p3(s8) -> p6(P=2 x2)
# 5) 对拍: 真机 C.bin vs EO.reference_exact / test --device-compare
# 6) 风险点 (见 notes/xmnpu-exact-conv.md §7): 多 load+SYNC 序列; B 权重
#    replicated vs broadcast(pitch=0 未验证); p6 B 行 4096B 窗口占用
""")


# ---------------------------------------------------------------------------
# 真机验证（2026-12-18 设备 root 恢复后新增）
# ---------------------------------------------------------------------------
ADB = os.environ.get("ADB", "/usr/bin/adb")
SERIAL = os.environ.get("SERIAL", "192.168.233.158:5555")
DEV_DIR = "/data/local/tmp/fsr4_npu/xmnpu"
DEV_LOCK = "/data/local/tmp/fsr4_npu/.devlock"
ELF_LOCAL = os.path.join(ROOT, "artifacts", "xmnpu", "kernels", "exactconv.elf")
ELF_REMOTE = DEV_DIR + "/exactconv.elf"
DEV_WORK = "/tmp/exactdev"


def _adb(*args, check=True):
    r = subprocess.run([ADB, "-s", SERIAL, *args], capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError("adb %r failed: %s %s" % (args, r.stdout[-400:], r.stderr[-400:]))
    return r


def _push_elf():
    _adb("shell", "mkdir -p " + DEV_DIR, check=False)
    _adb("push", ELF_LOCAL, ELF_REMOTE)


def _run_device_case(tag, spec, x_planes, w_phases, bias, timeout=20):
    """真机跑一个 exactconv 内核并与 EO.reference_exact 逐字节对拍."""
    s = spec.norm()
    n_pix = int(x_planes.shape[1])
    g = EO.geometry(s, n_pix)
    nb = g["n_blocks"]
    A_bytes = EO.pack_a(s, x_planes)
    B_bytes = EO.pack_b(s, w_phases, bias, nb)
    ref = EO.reference_exact(s, x_planes, w_phases, bias)
    ref_bytes = np.ascontiguousarray(ref).view(np.uint8).tobytes()
    local = os.path.join(DEV_WORK, tag)
    os.makedirs(local, exist_ok=True)
    with open(os.path.join(local, "A.bin"), "wb") as f:
        f.write(A_bytes)
    with open(os.path.join(local, "B.bin"), "wb") as f:
        f.write(B_bytes)
    rem = DEV_DIR + "/exactdev/" + tag
    _adb("shell", "mkdir -p " + rem, check=False)
    _adb("push", os.path.join(local, "A.bin"), rem + "/A.bin")
    _adb("push", os.path.join(local, "B.bin"), rem + "/B.bin")
    tma = EO.tma_arg_strings(s, n_pix)
    args = ["--elf", ELF_REMOTE, "--kernel", EO.kernel_name(s),
            "--buf", "A:%d:zero" % g["A"]["buf_bytes"],
            "--buf", "B:%d:zero" % g["B"]["buf_bytes"],
            "--buf", "C:%d:out" % g["C"]["buf_bytes"],
            "--in-file", "A:A.bin", "--in-file", "B:B.bin",
            "--arg", tma[0], "--arg", tma[1], "--arg", tma[2],
            "--arg", "u32:0", "--arg", "u32:0", "--arg", "u32:0",
            "--block", "512", "--dispatch", str(nb), "--shared", "0x20000",
            "--traversal", "0", "--out-file", "C:C.bin"]
    inner = ("{ flock -x 0; cd %s; export LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64; "
             "timeout %d %s/xmnpu_elf_run %s; } 0< %s"
             % (rem, timeout, DEV_DIR, " ".join(args), DEV_LOCK))
    r = _adb("shell", 'su -c "%s"' % inner.replace('"', '\\"'), check=False)
    log = (r.stdout + r.stderr).strip()
    gotp = os.path.join(local, "C.bin")
    if os.path.exists(gotp):
        os.remove(gotp)
    _adb("pull", rem + "/C.bin", gotp, check=False)
    if not os.path.exists(gotp):
        return None, "no C.bin; log=%s" % log[-600:]
    got = open(gotp, "rb").read()
    if got == ref_bytes:
        return ref, "C pass (%d B) blocks=%d" % (len(got), nb)
    if len(got) != len(ref_bytes):
        return None, "size got=%d want=%d log=%s" % (len(got), len(ref_bytes), log[-400:])
    elem = g["out_elem"]
    a = np.frombuffer(got, dtype=np.uint8).reshape(-1, elem)
    b = np.frombuffer(ref_bytes, dtype=np.uint8).reshape(-1, elem)
    bad = np.argwhere((a != b).any(axis=1)).reshape(-1)
    ex = []
    for idx in bad[:4]:
        ex.append("%d: got=%s ref=%s" % (idx, got[idx * elem:(idx + 1) * elem].hex(),
                                         ref_bytes[idx * elem:(idx + 1) * elem].hex()))
    return None, "mismatch %d/%d; %s; log=%s" % (len(bad), len(a), "; ".join(ex), log[-300:])


def test_device_synthetic(verbose=True):
    """小规模合成案例：仅用 ELF 内已编译的 6 个 canonical kernel (KE.SPECS)."""
    _push_elf()
    cases = []
    for n_pix in (32, 64):
        rng = np.random.default_rng(100 + n_pix)
        cases.append(("min_p1_%d" % n_pix, KE.MIN_SPEC, n_pix, rng))
    for tag, spec, n_pix in (
        ("p0_32", KE.P0_SPEC, 32),
        ("p0_64", KE.P0_SPEC, 64),
        ("p0_f16out_32", KE.P0_F16OUT_SPEC, 32),
        ("p3_16", KE.P3_SPEC, 16),
        ("p3_64", KE.P3_SPEC, 64),
        ("p6a_16", KE.P6_SPEC_A, 16),
        ("p6b_16", KE.P6_SPEC_B, 16),
    ):
        cases.append((tag, spec, n_pix, np.random.default_rng(7)))
    detail = []
    for tag, spec, n_pix, rng in cases:
        x, ws, bias = _rand_inputs(rng, spec.norm(), n_pix)
        got, msg = _run_device_case(tag, spec, x, ws, bias)
        if verbose:
            print("[%s] %-24s %s" % ("PASS" if got is not None else "FAIL", tag, msg))
        detail.append((tag, got is not None, msg))
    bad = [t for t, ok, _ in detail if not ok]
    if bad:
        return False, "synthetic FAIL: %s" % ", ".join(bad)
    return True, "%d synthetic device cases PASS" % len(detail)


def _real_pass_products(npz_path):
    """返回 p0/p3/p6 的真机参数与 host 量化参考（复用 KE.verify_real_passes 的取数逻辑）."""
    R, AP, model, base, x_in, res = KE._load_model_and_inputs(npz_path)
    out = {}
    # p0
    p = model["passes"][0]
    l = p["layers"][0]
    x16 = np.zeros(x_in.shape[:2] + (16,), dtype=np.float16)
    x16[..., :x_in.shape[2]] = x_in.astype(np.float16)
    x_planes0 = KE._phases_of(x16, 16)
    w = R.load_conv_weight(l["weights"], base)
    w16 = np.zeros((16, 2, 2, 16), dtype=np.float16)
    w16[:, :, :, :7] = w.astype(np.float16)
    w_phases0 = [np.ascontiguousarray(w16[:, ky, kx, :].T) for ky in range(2) for kx in range(2)]
    bias0 = R.load_bias(l, base).astype(np.float16)
    spec0 = EO.ExactConvSpec(in_kind="f16", w_kind="f16", out_kind="f32",
                             C=16, OC=16, phases=4, phase_base=0, bias=True)
    out["p0"] = dict(spec=spec0, x=x_planes0, w=w_phases0, bias=bias0, layer=l, p=p,
                     ins=[x_in], R=R, AP=AP, base=base, x_in=x_in, img_shape=x16.shape,
                     res=res)
    # p3
    p = model["passes"][3]
    l = p["layers"][0]
    ins = AP._exact_inputs(p, x_in, {i: res[i] for i in range(len(res))})
    x3 = ins[0]
    w3 = R.load_conv_weight(l["weights"], base)
    Cout3, Cin3 = w3.shape[0], w3.shape[3]
    w_phases3 = [np.ascontiguousarray(w3[:, ky, kx, :].T) for ky in range(2) for kx in range(2)]
    bias3 = R.load_bias(l, base).astype(np.float16)
    spec3 = EO.ExactConvSpec(in_kind="s8", w_kind="s8", out_kind="f32", C=Cin3, OC=Cout3,
                             phases=4, phase_base=0, bias=True,
                             post_scale=float(l["in_scale"]),
                             w_scale=float(l["weights"]["scale"]))
    out["p3"] = dict(spec=spec3, x=KE._phases_of(x3, x3.shape[2]), w=w_phases3, bias=bias3,
                     layer=l, p=p, ins=ins, R=R, AP=AP, base=base, x_in=x_in, img_shape=x3.shape,
                     res=res)
    # p6
    p = model["passes"][6]
    l = p["layers"][0]
    ins6 = AP._exact_inputs(p, x_in, {i: res[i] for i in range(len(res))})
    x6 = ins6[0]
    w6 = R.load_conv_weight(l["weights"], base)
    Cout6, Cin6 = w6.shape[0], w6.shape[3]
    w_phases6 = [np.ascontiguousarray(w6[:, ky, kx, :].T) for ky in range(2) for kx in range(2)]
    bias6 = R.load_bias(l, base).astype(np.float16)
    spec6a = EO.ExactConvSpec(in_kind="s8", w_kind="s8", out_kind="f32", C=Cin6, OC=Cout6,
                              phases=2, phase_base=0, w_scale=float(l["weights"]["scale"]))
    spec6b = EO.ExactConvSpec(in_kind="s8", w_kind="s8", out_kind="f32", C=Cin6, OC=Cout6,
                              phases=2, phase_base=2, w_scale=float(l["weights"]["scale"]))
    out["p6"] = dict(specs=(spec6a, spec6b), x=KE._phases_of(x6, x6.shape[2]), w=w_phases6,
                     bias=None, layer=l, p=p, ins6=ins6, bias6=bias6, x6=x6,
                     R=R, AP=AP, base=base, x_in=x_in, img_shape=x6.shape, res=res)
    return out


def test_device_real(npz_path=None, verbose=True):
    """真实 FSR4 pass p0/p3/p6 真机执行：C.bin 与 reference_exact 位相等 + host quant vs fsr4_ref exact."""
    _push_elf()
    if npz_path is None:
        npz_path = os.path.join(ROOT, "tools", "fsr4", "tests", "fsr4_ref_64x40_seed0.npz")
    d = _real_pass_products(npz_path)
    tagbase = os.path.basename(npz_path).replace(".npz", "")
    summary = {}
    bad = []
    R = d["p0"]["R"]
    AP = d["p0"]["AP"]
    base = d["p0"]["base"]
    x_in = d["p0"]["x_in"]
    res = d["p0"]["res"]

    # p0
    c = d["p0"]
    got, msg = _run_device_case(tagbase + "_p0", c["spec"], c["x"], c["w"], c["bias"], timeout=30)
    if got is None:
        bad.append("p0 device: " + msg)
    else:
        ims = c["img_shape"]
        v = np.asarray(got, dtype=np.float32).reshape(ims[0] // 2, ims[1] // 2, c["spec"].OC)
        inv = np.float32(1.0 / float(c["layer"]["out_scale"]))
        got0 = R.rint_s8(v * inv)
        ref0 = res[0]
        n0 = int((got0 != ref0).sum())
        summary["p0"] = (n0, int(got0.size), c["x"].shape[1], EO.kernel_name(c["spec"]))
        if verbose:
            print("[%s] p0 device-exact vs fsr4_ref exact: mismatch=%d/%d  C.bin-exact=OK" %
                  ("PASS" if n0 == 0 else "FAIL", n0, got0.size))
        if n0 != 0:
            bad.append("p0 exact mismatch %d/%d" % (n0, got0.size))
    # p3
    c = d["p3"]
    got, msg = _run_device_case(tagbase + "_p3", c["spec"], c["x"], c["w"], c["bias"], timeout=60)
    if got is None:
        bad.append("p3 device: " + msg)
    else:
        ims = c["img_shape"]
        v = np.asarray(got, dtype=np.float32).reshape(ims[0] // 2, ims[1] // 2, c["spec"].OC)
        l = c["layer"]
        if l.get("out_scale") is not None:
            got3 = R.rint_s8(v * np.float32(1.0 / float(l["out_scale"])))
        else:
            half = c["spec"].OC // 2
            got3 = np.empty(v.shape, dtype=np.int8)
            got3[..., :half] = R.rint_s8(v[..., :half] * np.float32(1.0 / float(c["p"]["scalars"]["quantOutputScale0"])))
            got3[..., half:] = R.rint_s8(v[..., half:] * np.float32(1.0 / float(c["p"]["scalars"]["quantOutputScale1"])))
        ref3 = res[3]
        n3 = int((got3 != ref3).sum())
        summary["p3"] = (n3, int(got3.size), c["x"].shape[1], EO.kernel_name(c["spec"]))
        if verbose:
            print("[%s] p3 device-exact vs fsr4_ref exact: mismatch=%d/%d  C.bin-exact=OK" %
                  ("PASS" if n3 == 0 else "FAIL", n3, got3.size))
        if n3 != 0:
            bad.append("p3 exact mismatch %d/%d" % (n3, got3.size))
    # p6
    c = d["p6"]
    ga, msga = _run_device_case(tagbase + "_p6a", c["specs"][0], c["x"], c["w"][:2], None, timeout=120)
    gb, msgb = _run_device_case(tagbase + "_p6b", c["specs"][1], c["x"], c["w"][2:], None, timeout=120)
    if ga is None or gb is None:
        bad.append("p6 device: a=%s b=%s" % (msga, msgb))
    else:
        sa = np.asarray(ga, dtype=np.float32)
        sb = np.asarray(gb, dtype=np.float32)
        tree6 = (sa + sb).astype(np.float32)
        # 真 exact 顺序: (acc * w_scale) * in_scale + bias（两次独立 f32 乘）
        v6 = (tree6 * np.float32(float(c["layer"]["weights"]["scale"]))).astype(np.float32)
        v6 = (v6 * np.float32(float(c["layer"]["in_scale"]))).astype(np.float32)
        v6 = (v6 + c["bias6"].astype(np.float32)[None, :]).astype(np.float32)
        v6 = v6.reshape(c["x6"].shape[0] // 2, c["x6"].shape[1] // 2, c["specs"][0].OC)
        l = c["layer"]
        if l.get("out_scale") is not None:
            got6 = R.rint_s8(v6 * np.float32(1.0 / float(l["out_scale"])))
        else:
            half = c["specs"][0].OC // 2
            got6 = np.empty(v6.shape, dtype=np.int8)
            got6[..., :half] = R.rint_s8(v6[..., :half] * np.float32(1.0 / float(c["p"]["scalars"]["quantOutputScale0"])))
            got6[..., half:] = R.rint_s8(v6[..., half:] * np.float32(1.0 / float(c["p"]["scalars"]["quantOutputScale1"])))
        ref6 = res[6]
        n6 = int((got6 != ref6).sum())
        summary["p6"] = (n6, int(got6.size), c["x"].shape[1],
                         EO.kernel_name(c["specs"][0]) + " + " + EO.kernel_name(c["specs"][1]))
        if verbose:
            print("[%s] p6 device-exact vs fsr4_ref exact: mismatch=%d/%d  both C.bin-exact=OK" %
                  ("PASS" if n6 == 0 else "FAIL", n6, got6.size))
        if n6 != 0:
            bad.append("p6 exact mismatch %d/%d" % (n6, got6.size))
    if bad:
        return False, "; ".join(bad)
    return True, "%s: %s" % (tagbase, ", ".join(
        "%s=%d/%d(n_pix=%d)" % (k, v[0], v[1], v[2]) for k, v in summary.items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="额外跑 320x240 参考 npz")
    ap.add_argument("--extra-seed", type=int, default=None,
                    help="离线 real 测试额外随机输入 seed（同 npz 分辨率, fsr4_ref exact）")
    ap.add_argument("--device-plan", action="store_true")
    ap.add_argument("--verify", action="store_true",
                    help="真机验证（synthetic + real p0/p3/p6, 64x40; --full 加 320x240）")
    ap.add_argument("--verify-only", default=None, help="仅跑真机某部分: synth/real")
    ap.add_argument("--only", default=None, help="仅跑某类: matrix/tree/real/elf")
    a = ap.parse_args()
    if a.device_plan:
        print_device_plan()
        return
    if a.verify:
        npass = nfail = 0
        if a.verify_only in (None, "synth"):
            try:
                ok, msg = test_device_synthetic()
            except Exception as e:  # noqa: BLE001
                ok, msg = False, "EXC %s: %s" % (type(e).__name__, e)
            print("[%s] synth %s" % ("PASS" if ok else "FAIL", msg))
            npass += 1 if ok else 0
            nfail += 0 if ok else 1
        if a.verify_only in (None, "real"):
            npzs = [os.path.join(ROOT, "tools", "fsr4", "tests", "fsr4_ref_64x40_seed0.npz")]
            if a.full:
                npzs.append(os.path.join(ROOT, "tools", "fsr4", "tests", "fsr4_ref_320x240_seed7.npz"))
            for p in npzs:
                try:
                    ok, msg = test_device_real(p)
                except Exception as e:  # noqa: BLE001
                    ok, msg = False, "EXC %s: %s" % (type(e).__name__, e)
                print("[%s] real %s" % ("PASS" if ok else "FAIL", msg))
                npass += 1 if ok else 0
                nfail += 0 if ok else 1
        print("RESULT: %d/%d PASS (device)" % (npass, npass + nfail))
        sys.exit(0 if nfail == 0 else 1)
    tests = [
        ("selftest", test_selftests),
        ("elf", test_geometry_and_elf),
        ("matrix", test_spec_matrix),
        ("tree", test_tree_sum_consistency),
    ]
    npass = 0
    for name, fn in tests:
        if a.only and a.only != name:
            continue
        try:
            ok, msg = fn()
        except Exception as e:  # noqa: BLE001
            ok, msg = False, "EXC %s: %s" % (type(e).__name__, e)
        print("[%s] %-8s %s" % ("PASS" if ok else "FAIL", name, msg))
        if ok:
            npass += 1
        else:
            print("RESULT: FAIL at", name)
            sys.exit(1)
    if not a.only or a.only == "real":
        npzs = [os.path.join(ROOT, "tools", "fsr4", "tests", "fsr4_ref_64x40_seed0.npz")]
        if a.full:
            npzs.append(os.path.join(ROOT, "tools", "fsr4", "tests", "fsr4_ref_320x240_seed7.npz"))
        try:
            ok, msg = test_real_pass(npzs, extra_seed=a.extra_seed)
        except Exception as e:  # noqa: BLE001
            ok, msg = False, "EXC %s: %s" % (type(e).__name__, e)
        print("[%s] %-8s %s" % ("PASS" if ok else "FAIL", "real", msg))
        if ok:
            npass += 1
        else:
            print("RESULT: FAIL at real")
            sys.exit(1)
    print("RESULT: %d/%d PASS (offline; use --verify for device verification)" % (npass, npass))


if __name__ == "__main__":
    main()
