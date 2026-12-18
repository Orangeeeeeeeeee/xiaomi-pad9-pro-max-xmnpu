#!/usr/bin/env python3
"""xmnpu 精确相位卷积内核模块 (kc-fsr402-exactconv, 2026-12-18).

在 tools/xmnpu_exactconv_ops.py 之上提供：
  * canonical 内核集合（p0 / p3 / p6 相位卷积 + 最小单相位 + f16 输出变体）
  * ELF 构建/写出: artifacts/xmnpu/kernels/exactconv.elf
  * 对真实 FSR4 pass 权重/输入的仿真验证入口（与 tools/fsr4/fsr4_ref.py 的
    真 exact 输出逐位对拍；纯离线，不碰设备）
  * CLI: --selftest / --build / --list / --dump / --sim-pass

内核列表（全部 512-lane tile、DemoAddKernel 模板替换 body、ABI/INFO/ARG 与
dense/phase 相同: sreg=32, vreg=16, dsmem=128, control=0x2630, mode=0x18,
info=[0,0,7], k_arg = 3 个 TMA 描述符 (slot 0/2/4) + 3 个 u32 (slot 6/7/8)）:
  累加顺序/舍入严格匹配 fsr4_ref 真 exact（非 approx f32sum 树和）：
    每相位内按通道成对 f32 乘加、相位按 0..3 顺序累加到单一 f32 累加器。
  p0: f16 输入 (4 相位平面) + f16 相位权重 + f16 bias -> f32
      epilogue: ((acc + bias) * f32(1/out_scale)) 由 host 做
  p3: s8 输入 + s8 相位权重 (原始 i8, 不预乘 w_scale) + f16 bias -> f32
      epilogue: (acc * w_scale) * in_scale + bias, 两次独立 f32 乘
  p6: s8 输入 + s8 相位权重 分两个 P=2 内核 (相位 0/1 与 2/3) -> f32 原始整数
      部分和; host 做法: sum = p01 + p23; v = (sum * w_scale) * in_scale + bias;
      两半 quant
  最小单相位: f16 -> f32 (P=1, C=16, OC=16)
  f16 输出变体: p0 配置但 out_kind=f16

用法:
  tools/mlvenv/bin/python tools/xmnpu_kernels_exactconv.py --selftest
  tools/mlvenv/bin/python tools/xmnpu_kernels_exactconv.py --sim-pass --extra-seed 1
  tools/mlvenv/bin/python tools/xmnpu_kernels_exactconv.py --build
  tools/mlvenv/bin/python tools/xmnpu_kernels_exactconv.py --list
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xmnpu_asm as A  # noqa: E402
import xmnpu_exactconv_ops as EO  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ELF_DIR = os.path.join(ROOT, "artifacts", "xmnpu", "kernels")
ELF_NAME = "exactconv.elf"
ELF_PATH = os.path.join(ELF_DIR, ELF_NAME)

SPECS = list(EO.CANONICAL_SPECS)
# 语义别名 (pass -> spec 列表)
P0_SPEC = SPECS[0]
P3_SPEC = SPECS[1]
P6_SPEC_A = SPECS[2]
P6_SPEC_B = SPECS[3]
MIN_SPEC = SPECS[4]
P0_F16OUT_SPEC = SPECS[5]

# --- fp8_no_scale 严格链 (task-34) 所需 f16 规格 ---------------------------
# p6 (C32 -> OC64, 2x2 stride2) 的 4 相位权重/偏置超过 8KB B 窗口，按
# phases=2 + phase_base 0/2 拆成两个单相位部分和内核（与 p6 s8 内核同一拆法）。
P6_F16_SPEC_A = EO.ExactConvSpec(
    in_kind="f16", w_kind="f16", out_kind="f32", C=32, OC=64,
    phases=2, phase_base=0, bias=False).norm()
P6_F16_SPEC_B = EO.ExactConvSpec(
    in_kind="f16", w_kind="f16", out_kind="f32", C=32, OC=64,
    phases=2, phase_base=2, bias=False).norm()

# fp8 全链用到的全部 exactconv f16 内核（独立 ELF，不改动既有 exactconv.elf).
FP8_SPECS = [
    EO.ExactConvSpec(in_kind="f16", w_kind="f16", out_kind="f32",
                     C=16, OC=16, phases=1, phase_base=0),
    EO.ExactConvSpec(in_kind="f16", w_kind="f16", out_kind="f32",
                     C=16, OC=32, phases=1, phase_base=0),
    EO.ExactConvSpec(in_kind="f16", w_kind="f16", out_kind="f32",
                     C=32, OC=16, phases=1, phase_base=0),
    EO.ExactConvSpec(in_kind="f16", w_kind="f16", out_kind="f32",
                     C=32, OC=64, phases=1, phase_base=0),
    EO.ExactConvSpec(in_kind="f16", w_kind="f16", out_kind="f32",
                     C=32, OC=128, phases=1, phase_base=0),
    EO.ExactConvSpec(in_kind="f16", w_kind="f16", out_kind="f32",
                     C=64, OC=32, phases=1, phase_base=0),
    EO.ExactConvSpec(in_kind="f16", w_kind="f16", out_kind="f32",
                     C=64, OC=64, phases=1, phase_base=0),
    EO.ExactConvSpec(in_kind="f16", w_kind="f16", out_kind="f32",
                     C=16, OC=16, phases=4, phase_base=0),
    EO.ExactConvSpec(in_kind="f16", w_kind="f16", out_kind="f32",
                     C=16, OC=32, phases=4, phase_base=0),
    P6_F16_SPEC_A,
    P6_F16_SPEC_B,
]
FP8_ELF_NAME = "exactconv_fp8.elf"
FP8_ELF_PATH = os.path.join(ELF_DIR, FP8_ELF_NAME)

# FSR4 pass 实际常量（来自 notes/xmnpu-fsr402-approx.md / manifest）
P0_OUT_SCALE = 0.012475206516683102
P3_IN_SCALE = 0.021448098123073578
P3_W_SCALE = 0.0033439691178500652
P6_IN_SCALE = 0.017254404723644257
P6_W_SCALE = 0.003348411526530981


def kernel_names():
    return [EO.kernel_name(s) for s in SPECS]


def kernel_words(name):
    for s in SPECS:
        if EO.kernel_name(s) == name:
            return EO.kernel_words(s)
    raise KeyError(name)


def kernel_text(name):
    for s in SPECS:
        if EO.kernel_name(s) == name:
            return EO.kernel_text(s)
    raise KeyError(name)


def make_kernel_defs():
    return EO.make_kernel_defs(SPECS)


def build_elf_bytes():
    return EO.build_elf_bytes(SPECS)


def write_elf(path=None):
    path = path or ELF_PATH
    data = build_elf_bytes()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)
    return path, data


def fp8_specs():
    """(sorted dedup) 内核名 -> ExactConvSpec 字典，供 fp8 链 ELF 构建设备使用."""
    out = {}
    for sp in FP8_SPECS:
        s = sp.norm()
        out[EO.kernel_name(s)] = s
    return out


def build_fp8_elf_bytes(specs=None):
    """构建 fp8 链专用 exactconv ELF（默认 FP8_SPECS；可传节点收集的 spec 列表）."""
    sl = list(FP8_SPECS) if specs is None else list(specs)
    # 去重并按内核名排序，保证多次构建字节一致
    uniq = {}
    for sp in sl:
        s = sp.norm()
        uniq[EO.kernel_name(s)] = s
    return EO.build_elf_bytes([uniq[k] for k in sorted(uniq)],
                              module_name="exactconv_fp8_kernel.mida")


def write_fp8_elf(path=None, specs=None):
    path = path or FP8_ELF_PATH
    data = build_fp8_elf_bytes(specs)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)
    return path, data


def run_args(spec, n_pix, scale_name="scale", zp_name="zp"):
    """返回 runner 的节点参数列表 (3 TMA + 3 u32), 供图编译器集成参考."""
    tma = EO.tma_arg_strings(spec, n_pix)
    return ["arg=" + tma[0], "arg=" + tma[1], "arg=" + tma[2],
            "arg=u32:0", "arg=u32:0", "arg=u32:0"]


def _load_model_and_inputs(npz_path=None):
    """加载 fsr4_ref 模型 + 指定 npz 的输入, 跑精确参考模型得到 p0/p3/p6 的输入."""
    fsr4 = os.path.join(ROOT, "tools", "fsr4")
    if fsr4 not in sys.path:
        sys.path.insert(0, fsr4)
    import fsr4_ref as R  # noqa: E402
    import xmnpu_fsr402_approx as AP  # noqa: E402
    model = json.load(open(AP.MODEL_PATH))
    base = AP.FSR4
    if npz_path is None:
        npz_path = os.path.join(base, "tests", "fsr4_ref_64x40_seed0.npz")
    z = np.load(npz_path)
    x_in = z["input"].astype(np.float16)
    res, sc, _ = R.run_model(model, base, x_in, verbose=False)
    return R, AP, model, base, x_in, res


def _phases_of(img, C):
    """(H,W,C) -> (4, n_pix, C) 相位平面, p=ky*2+kx."""
    H, Wd, _ = img.shape
    out = np.empty((4, (H // 2) * (Wd // 2), C), dtype=img.dtype)
    for ky in range(2):
        for kx in range(2):
            out[ky * 2 + kx] = img[ky::2, kx::2, :].reshape(-1, C)
    return out


def _quant_grouped(v, l, scalars, cout, R):
    """复刻 approx 脚本 _quant_halves (f32sum 路径)."""
    v32 = np.asarray(v, dtype=np.float32)
    if l.get("out_scale") is not None:
        s = float(l["out_scale"])
        return R.rint_s8(v32 * np.float32(1.0 / s)), [s]
    s0 = float(scalars["quantOutputScale0"])
    s1 = float(scalars["quantOutputScale1"])
    half = cout // 2
    out = np.empty(v32.shape, dtype=np.int8)
    out[..., :half] = R.rint_s8(v32[..., :half] * np.float32(1.0 / s0))
    out[..., half:] = R.rint_s8(v32[..., half:] * np.float32(1.0 / s1))
    return out, [s0, s1]


def verify_real_passes(npz_path=None, verbose=True, seed=None):
    """在真实 FSR4 pass p0/p3/p6 上，用指令级仿真结果对拍 fsr4_ref 真 exact 输出."""
    R, AP, model, base, x_in, res = _load_model_and_inputs(npz_path)
    if seed is not None:
        x_in = R.make_input(x_in.shape[1], x_in.shape[0], seed)
        res, _, _ = R.run_model(model, base, x_in, verbose=False)
    results = {}

    # ---------------- p0: f16 输入 f16 权重 + bias -> f32 (sum+bias) ----------------
    p = model["passes"][0]
    l = p["layers"][0]
    x16 = np.zeros(x_in.shape[:2] + (16,), dtype=np.float16)
    x16[..., :x_in.shape[2]] = x_in.astype(np.float16)
    x_planes0 = _phases_of(x16, 16)
    w = R.load_conv_weight(l["weights"], base)  # (16,2,2,7) f16
    w16 = np.zeros((16, 2, 2, 16), dtype=np.float16)
    w16[:, :, :, :7] = w.astype(np.float16)
    w_phases0 = [np.ascontiguousarray(w16[:, ky, kx, :].T) for ky in range(2) for kx in range(2)]
    bias0 = R.load_bias(l, base).astype(np.float16)
    sim0 = EO.simulate_kernel(P0_SPEC, x_planes0, w_phases0, bias0).reshape(x_in.shape[0] // 2, x_in.shape[1] // 2, 16)
    inv = np.float32(1.0 / float(l["out_scale"]))
    got0 = R.rint_s8(np.asarray(sim0, dtype=np.float32) * inv)
    ref0 = res[0]
    n0 = int((got0 != ref0).sum())
    results["p0"] = {"shape": list(got0.shape), "mismatch": n0, "total": int(got0.size),
                     "kernel": EO.kernel_name(P0_SPEC)}
    if verbose:
        print("p0 exact-sim vs fsr4_ref: mismatch=%d/%d shape=%s" % (n0, got0.size, got0.shape))

    # ---------------- p3: s8 输入 s8 权重 + bias + post in_scale -> f32 --------
    p = model["passes"][3]
    l = p["layers"][0]
    ins = AP._exact_inputs(p, x_in, {i: res[i] for i in range(len(res))})
    x3 = ins[0]
    x_planes3 = _phases_of(x3, x3.shape[2])
    w3 = R.load_conv_weight(l["weights"], base)  # (Cout,2,2,Cin) int8
    Cout3, Cin3 = w3.shape[0], w3.shape[3]
    w_phases3 = [np.ascontiguousarray(w3[:, ky, kx, :].T) for ky in range(2) for kx in range(2)]
    bias3 = R.load_bias(l, base).astype(np.float16)
    spec3 = EO.ExactConvSpec(in_kind="s8", w_kind="s8", out_kind="f32", C=Cin3, OC=Cout3,
                             phases=4, phase_base=0, bias=True,
                             post_scale=float(l["in_scale"]),
                             w_scale=float(l["weights"]["scale"]))
    sim3 = EO.simulate_kernel(spec3, x_planes3, w_phases3, bias3).reshape(
        x3.shape[0] // 2, x3.shape[1] // 2, Cout3)
    v3 = np.asarray(sim3, dtype=np.float32)
    if l.get("out_scale") is not None:
        got3 = R.rint_s8(v3 * np.float32(1.0 / float(l["out_scale"])))
    else:
        half = Cout3 // 2
        got3 = np.empty(v3.shape, dtype=np.int8)
        got3[..., :half] = R.rint_s8(v3[..., :half] * np.float32(1.0 / float(p["scalars"]["quantOutputScale0"])))
        got3[..., half:] = R.rint_s8(v3[..., half:] * np.float32(1.0 / float(p["scalars"]["quantOutputScale1"])))
    ref3 = res[3]
    n3 = int((got3 != ref3).sum())
    results["p3"] = {"shape": list(got3.shape), "mismatch": n3, "total": int(got3.size),
                     "kernel": EO.kernel_name(spec3)}
    if verbose:
        print("p3 exact-sim vs fsr4_ref: mismatch=%d/%d shape=%s" % (n3, got3.size, got3.shape))

    # ---------------- p6: s8 C=32 OC=64, 两个 P=2 部分和内核 + host epilogue --------
    p = model["passes"][6]
    l = p["layers"][0]
    ins6 = AP._exact_inputs(p, x_in, {i: res[i] for i in range(len(res))})
    x6 = ins6[0]
    x_planes6 = _phases_of(x6, x6.shape[2])
    w6 = R.load_conv_weight(l["weights"], base)  # (64,2,2,32) int8
    Cout6, Cin6 = w6.shape[0], w6.shape[3]
    w_phases6 = [np.ascontiguousarray(w6[:, ky, kx, :].T) for ky in range(2) for kx in range(2)]
    bias6 = R.load_bias(l, base).astype(np.float32)
    wsc6 = np.float32(float(l["weights"]["scale"]))
    isc6 = np.float32(float(l["in_scale"]))
    spec6a = EO.ExactConvSpec(in_kind="s8", w_kind="s8", out_kind="f32", C=Cin6, OC=Cout6,
                              phases=2, phase_base=0, w_scale=float(l["weights"]["scale"]))
    spec6b = EO.ExactConvSpec(in_kind="s8", w_kind="s8", out_kind="f32", C=Cin6, OC=Cout6,
                              phases=2, phase_base=2, w_scale=float(l["weights"]["scale"]))
    sa = EO.simulate_kernel(spec6a, x_planes6, w_phases6[:2])
    sb = EO.simulate_kernel(spec6b, x_planes6, w_phases6[2:])
    tree6 = (np.asarray(sa, dtype=np.float32) + np.asarray(sb, dtype=np.float32)).astype(np.float32)
    v6 = (tree6 * wsc6).astype(np.float32)
    v6 = (v6 * isc6).astype(np.float32)
    v6 = (v6 + bias6[None, :]).astype(np.float32)
    v6 = v6.reshape(x6.shape[0] // 2, x6.shape[1] // 2, Cout6)
    if l.get("out_scale") is not None:
        got6 = R.rint_s8(v6 * np.float32(1.0 / float(l["out_scale"])))
    else:
        half = Cout6 // 2
        got6 = np.empty(v6.shape, dtype=np.int8)
        got6[..., :half] = R.rint_s8(v6[..., :half] * np.float32(1.0 / float(p["scalars"]["quantOutputScale0"])))
        got6[..., half:] = R.rint_s8(v6[..., half:] * np.float32(1.0 / float(p["scalars"]["quantOutputScale1"])))
    ref6 = res[6]
    n6 = int((got6 != ref6).sum())
    results["p6"] = {"shape": list(got6.shape), "mismatch": n6, "total": int(got6.size),
                     "kernels": [EO.kernel_name(spec6a), EO.kernel_name(spec6b)]}
    if verbose:
        print("p6 exact-sim vs fsr4_ref: mismatch=%d/%d shape=%s" % (n6, got6.size, got6.shape))
    return results


def _selftest():
    import xmnpu_elf
    EO._selftest()
    for sp in SPECS:
        ws = EO.kernel_words(sp)
        assert len(ws) % 16 == 0
    data = build_elf_bytes()
    m = xmnpu_elf.MidaElf.parse(data)
    want = kernel_names()
    assert [k.name for k in m.kernels] == want, [k.name for k in m.kernels]
    for k in m.kernels:
        assert k.abi == EO.ABI and k.info == EO.INFO and k.arg == EO.ARG
        assert len(k.text) % 128 == 0
    print("xmnpu_kernels_exactconv selftest: OK (%d kernels, ELF %d B, md5 %s)" % (
        len(SPECS), len(data), hashlib.md5(data).hexdigest()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--dump", help="dump kernel words by name")
    ap.add_argument("--sim-pass", action="store_true",
                    help="在真实 FSR4 模型 pass p0/p3/p6 上仿真对拍 fsr4_ref 真 exact (离线)")
    ap.add_argument("--npz", default=None, help="可选参考 npz (默认 64x40 seed0)")
    ap.add_argument("--extra-seed", type=int, default=None,
                    help="额外随机输入 seed (同 npz 分辨率, 用 fsr4_ref 真 exact 对拍)")
    a = ap.parse_args()
    if a.list:
        for sp in SPECS:
            g = EO.geometry(sp, (512 // sp.OC) * 2)
            print("%-58s body=%d words  R=%d  A=%dB B=%dB C=%dB" % (
                EO.kernel_name(sp), len(EO.body_words(sp)), g["R"],
                g["A"]["buf_bytes"] // max(1, g["n_blocks"]),
                g["B"]["buf_bytes"] // max(1, g["n_blocks"]) if sp.weight_mode != "broadcast" else g["B"]["buf_bytes"],
                g["C"]["buf_bytes"] // max(1, g["n_blocks"])))
    if a.dump:
        for i, w in enumerate(kernel_words(a.dump)):
            print("%3d 0x%016X" % (i, w))
    if a.selftest or (not a.build and not a.list and not a.dump and not a.sim_pass):
        _selftest()
    if a.build:
        path, data = write_elf()
        print("wrote %s (%d B, md5 %s)" % (path, len(data), hashlib.md5(data).hexdigest()))
    if a.sim_pass or a.extra_seed is not None:
        res = verify_real_passes(a.npz, verbose=True)
        bad = {k: v for k, v in res.items() if v.get("mismatch", 0) != 0}
        if a.extra_seed is not None:
            res_x = verify_real_passes(a.npz, verbose=True, seed=a.extra_seed)
            bad_x = {k: v for k, v in res_x.items() if v.get("mismatch", 0) != 0}
            print("extra seed %d mismatch: p0=%d p3=%d p6=%d" % (
                a.extra_seed, res_x["p0"]["mismatch"], res_x["p3"]["mismatch"], res_x["p6"]["mismatch"]))
            bad.update({"seed%d_%s" % (a.extra_seed, k): v for k, v in res_x.items() if v.get("mismatch", 0) != 0})
        print("RESULT:", "ALL PASS (bit-exact vs fsr4_ref exact)" if not bad else ("MISMATCH %r" % bad))
        if bad:
            sys.exit(1)


if __name__ == "__main__":
    main()
