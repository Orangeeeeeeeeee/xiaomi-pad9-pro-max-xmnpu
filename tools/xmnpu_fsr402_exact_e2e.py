#!/usr/bin/env python3
"""FSR4 4.0.2 p0/p3/p6 真 exact 端到端图 (kc-fsr402-exact-e2e, task-15).

每个 pass 用自建内核拼成一张图编译器 IR 并编译成 kgraph plan，对拍 fsr4_ref
真 exact 输出 (不是 approx f32sum 诊断):

p0 (conv2d_k2s2b_fp16, 7->16; 输入 f16 NHWC, 7 通道 pad 到 16):
  x16 (H,W,16 f16)
    -> [64x40] phase_deint_f16 (phase_e*.elf, 自建 2x2 相位抽取)
       [W*C>2048 时无相位内核] host EO.pack_a -> A hex buffer
    -> exactconv P0_SPEC (exactconv.elf; f16 x/w, 单累加器按 ky/kx->成对 c 顺序,
       图内 epilogue v2 += bias_f16)
    -> elem_affine_f32 (elem ELF; ka=f32(1/out_scale), kb=0, bias=0, 无 clamp)
    -> stock_quant_f32_i8 (quant.elf; scale=1, zp=0 -> RNE+clamp)
    == fsr4_ref.res[0] (run_p0: (acc+bias)*f32(1/out_scale) RNE clamp)

p3 (conv2d_k2s2b_quantized_output, s8 16->32, 两半 per-channel output scale):
  x3 f16x? -> s8 相位平面 (host EO.pack_a, 无 s8 phase 内核)
    -> exactconv P3_SPEC (s8 x/s8 w, 图内 (((sum*ws)*in_scale)+bias_f16) 两次乘)
    -> elem_mul_f32 (elem.elf; b=mvec[oc]=f32(1/s0) | f32(1/s1), bias=0)
    -> stock_quant_f32_i8 (scale=1, zp=0)
    == fsr4_ref.res[3]

p6 (conv2d_k2s2b_quantized_output, s8 32->64, 两半 scale):
  x6 s8 相位平面 (host EO.pack_a)
    -> exactconv P6_SPEC_A (phases 0,1 原始整数和 f32) + exactconv P6_SPEC_B (phases 2,3)
    -> tile_add_f32 (demo_add_f32_add.elf; sa+sb, 整数和精确 < 2^24)
    -> elem_affine_f32 #1: ka=f32(w_scale) -> (acc*w_scale)
    -> elem_affine_f32 #2: a*in_scale + bias_buf*1.0 -> ((acc*w_scale)*in_scale)+bias
    -> elem_mul_f32 (b=mvec half scale, bias=0)
    -> stock_quant_f32_i8 (scale=1, zp=0)
    == fsr4_ref.res[6]

说明:
  * p3/p6 的输入取 fsr4_ref 模型对同分辨率输入跑出的上一级 pass 输出 (与
    tools/xmnpu_kernels_exactconv.py verify_real_passes 相同), 等价于把该 pass
    单独做端到端; 本模块不重跑整网。
  * p0 64x40 使用自建 phase_deint_f16 从 x16 现场抽相位; p0 320x240 因
    W*C=5120>2048 (8KB TMA 窗口) 用 host EO.pack_a 预打包 A。p3/p6 输入是 s8,
    当前 phase 内核仅 f16 且 s8 相位抽取由 host 预打包。
  * 所有中间 f32 操作逐步舍入, 严格对齐 fsr4_ref 的 ((sum*ws)*isc)+bias 与
    *(1/scale) 乘法 (不用除法; 顺序不可合并)。

用法:
  tools/mlvenv/bin/python tools/xmnpu_fsr402_exact_e2e.py --local-only
  tools/mlvenv/bin/python tools/xmnpu_fsr402_exact_e2e.py --verify --shape both
  tools/mlvenv/bin/python tools/xmnpu_fsr402_exact_e2e.py --verify --shape 64x40 --extra-seed 1
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FSR4 = os.path.join(WS, "tools/fsr4")
sys.path[:0] = [FSR4, os.path.join(WS, "tools")]

import fsr4_ref as R  # noqa: E402
import xmnpu_fsr402_approx as AP  # noqa: E402
import xmnpu_graph_compiler as GC  # noqa: E402
import xmnpu_exactconv_ops as EO  # noqa: E402
import xmnpu_kernels_exactconv as KX  # noqa: E402
import xmnpu_phase as PH  # noqa: E402

ADB = os.environ.get("ADB", "/usr/bin/adb")
SERIAL = os.environ.get("SERIAL", "192.168.233.158:5555")
RUNNER = os.path.join(WS, "tools/npu/out/xmnpu_kgraph_run")
DEV_DIR = "/data/local/tmp/fsr4_npu/xmnpu/fsr402_exacte2e"
DEV_LOCK = "/data/local/tmp/fsr4_npu/.devlock"
ART_DIR = os.path.join(WS, "artifacts/xmnpu/fsr402_exacte2e")
TMP = "/tmp/xmnpu_fsr402_exact_e2e"
RESULT_PATH = os.path.join(ART_DIR, "results.json")

ELFS = [
    ("xmnpu_kgraph_run", RUNNER),
    ("exactconv.elf", os.path.join(WS, "artifacts/xmnpu/kernels/exactconv.elf")),
    ("elem.elf", os.path.join(WS, "artifacts/xmnpu/kernels/elem.elf")),
    ("demo_add_f32_add.elf", os.path.join(WS, "artifacts/xmnpu/tile/elfs/demo_add_f32_add.elf")),
    ("quant.elf", os.path.join(WS, "artifacts/xmnpu/quantraw/quant.elf")),
]

SHAPES = {
    "64x40": os.path.join(FSR4, "tests", "fsr4_ref_64x40_seed0.npz"),
    "320x240": os.path.join(FSR4, "tests", "fsr4_ref_320x240_seed7.npz"),
}
PASSES = (0, 3, 6)


def spec_dict(spec):
    return {
        "in_kind": spec.in_kind, "w_kind": spec.w_kind, "out_kind": spec.out_kind,
        "C": spec.C, "OC": spec.OC, "phases": spec.phases, "phase_base": spec.phase_base,
        "bias": spec.bias, "post_scale": spec.post_scale, "w_scale": spec.w_scale,
        "weight_mode": spec.weight_mode,
    }


def load_case(shape_name, seed=None):
    """加载 npz 输入 + fsr4_ref 真 exact 各 pass 输出; seed 非 None 时重跑参考."""
    if shape_name not in SHAPES:
        raise SystemExit("unknown shape %r" % shape_name)
    R_, AP_, model, base, x_in, res = KX._load_model_and_inputs(SHAPES[shape_name])
    if seed is not None:
        x_in = R.make_input(x_in.shape[1], x_in.shape[0], seed)
        res, _, _ = R.run_model(model, base, x_in, verbose=False)
    return model, base, x_in, res


def _hex_buf(name, raw):
    raw = np.asarray(raw, dtype=np.uint8).tobytes() if not isinstance(raw, bytes) else raw
    return {"name": name, "bytes": len(raw), "init": "hex:" + raw.hex()}


def _tiled_vec(vec, N):
    """把每像素向量 pattern 平铺到 N 个元素 (N 为 OC 的整数倍)."""
    vec = np.asarray(vec, dtype=np.float32)
    if N % vec.size:
        raise SystemExit("elem buffer N=%d not divisible by OC=%d" % (N, vec.size))
    return np.tile(vec, N // vec.size).astype(np.float32)


def build_pass_ir(idx, model, base, x_in, res, shape_name=None):
    """构造 pass idx 的图 IR; 返回 dict(ir, out_name, out_nbytes, out_shape, ref, meta)."""
    p = model["passes"][idx]
    l = p["layers"][0]
    H, W = int(x_in.shape[0]), int(x_in.shape[1])
    inputs = []
    nodes = []
    meta = {"pass": idx, "name": p.get("name"), "op": p.get("op")}

    if idx == 0:
        x16 = np.zeros((H, W, 16), dtype=np.float16)
        x16[..., :x_in.shape[2]] = x_in.astype(np.float16)
        n_pix = (H // 2) * (W // 2)
        spec = KX.P0_SPEC.norm()
        g = EO.geometry(spec, n_pix)
        use_phase = (H % 2 == 0 and W % 2 == 0 and W * 16 <= 2048)
        if use_phase:
            inputs.append(_hex_buf("x16", x16.tobytes()))
            nodes.append({"op": "phase_deint_f16", "in": ["x16"], "out": "A0",
                          "H": H, "W": W, "C": 16})
            a_name = "A0"
        else:
            A = EO.pack_a(spec, KX._phases_of(x16, 16))
            inputs.append(_hex_buf("A0", A))
            a_name = "A0"
        meta["phase_deint"] = bool(use_phase)
        w = R.load_conv_weight(l["weights"], base)
        w16 = np.zeros((16, 2, 2, 16), dtype=np.float16)
        w16[:, :, :, :7] = w.astype(np.float16)
        w_ph = [np.ascontiguousarray(w16[:, ky, kx, :].T) for ky in range(2) for kx in range(2)]
        bias0 = R.load_bias(l, base).astype(np.float16)
        B = EO.pack_b(spec, w_ph, bias0, g["n_blocks"])
        inputs.append(_hex_buf("B0", B))
        inv = float(np.float32(1.0 / float(l["out_scale"])))
        L = n_pix * 16
        nodes += [
            {"op": "exactconv", "in": [a_name, "B0"], "out": "s0", "n_pix": n_pix,
             "spec": spec_dict(spec)},
            {"op": "elem_affine_f32", "in": ["s0"], "out": "v0", "len": L,
             "ka": inv, "kb": 0.0, "bias": 0.0, "lo": float("-inf"), "hi": float("inf")},
            {"op": "stock_quant_f32_i8", "in": ["v0"], "out": "y0", "W": 16, "R": n_pix,
             "scale": 1.0, "zp": 0, "scale_dtype": "f32"},
        ]
        out_name, out_n, out_shape = "y0", L, (H // 2, W // 2, 16)
        ref = np.asarray(res[0], dtype=np.int8)
        meta.update({"in_scale": None, "w_scale": None, "inv_scale": inv,
                     "kernel": EO.kernel_name(spec)})

    elif idx == 3:
        x3 = AP._exact_inputs(p, x_in, {i: res[i] for i in range(len(res))})[0]
        w3 = R.load_conv_weight(l["weights"], base)
        Cout, Cin = w3.shape[0], w3.shape[3]
        if x3.shape[2] != Cin:
            raise SystemExit("p3 input C=%d != weight Cin=%d" % (x3.shape[2], Cin))
        H3, W3 = int(x3.shape[0]), int(x3.shape[1])
        n_pix = (H3 // 2) * (W3 // 2)
        spec = EO.ExactConvSpec(
            in_kind="s8", w_kind="s8", out_kind="f32", C=Cin, OC=Cout,
            phases=4, phase_base=0, bias=True,
            post_scale=float(l["in_scale"]), w_scale=float(l["weights"]["scale"]),
        ).norm()
        g = EO.geometry(spec, n_pix)
        A = EO.pack_a(spec, KX._phases_of(x3, Cin))
        w_ph = [np.ascontiguousarray(w3[:, ky, kx, :].T) for ky in range(2) for kx in range(2)]
        bias3 = R.load_bias(l, base).astype(np.float16)
        B = EO.pack_b(spec, w_ph, bias3, g["n_blocks"])
        inputs += [_hex_buf("A3", A), _hex_buf("B3", B)]
        L = n_pix * Cout
        N = ((L + 511) // 512) * 512
        half = Cout // 2
        inv = np.empty(Cout, dtype=np.float32)
        inv[:half] = np.float32(1.0 / float(p["scalars"]["quantOutputScale0"]))
        inv[half:] = np.float32(1.0 / float(p["scalars"]["quantOutputScale1"]))
        mv = _tiled_vec(inv, N)
        inputs.append(_hex_buf("mvec3", mv.tobytes()))
        nodes += [
            {"op": "exactconv", "in": ["A3", "B3"], "out": "s3", "n_pix": n_pix,
             "spec": spec_dict(spec)},
            {"op": "elem_mul_f32", "in": ["s3", "mvec3"], "out": "vq3", "len": L,
             "bias": 0.0, "lo": float("-inf"), "hi": float("inf")},
            {"op": "stock_quant_f32_i8", "in": ["vq3"], "out": "y3", "W": Cout, "R": n_pix,
             "scale": 1.0, "zp": 0, "scale_dtype": "f32"},
        ]
        out_name, out_n, out_shape = "y3", L, (H3 // 2, W3 // 2, Cout)
        ref = np.asarray(res[3], dtype=np.int8)
        meta.update({"phase_deint": False, "in_scale": float(l["in_scale"]),
                     "w_scale": float(l["weights"]["scale"]),
                     "inv_scale": inv.tolist(), "kernel": EO.kernel_name(spec)})

    elif idx == 6:
        x6 = AP._exact_inputs(p, x_in, {i: res[i] for i in range(len(res))})[0]
        w6 = R.load_conv_weight(l["weights"], base)
        Cout, Cin = w6.shape[0], w6.shape[3]
        if x6.shape[2] != Cin:
            raise SystemExit("p6 input C=%d != weight Cin=%d" % (x6.shape[2], Cin))
        H6, W6 = int(x6.shape[0]), int(x6.shape[1])
        n_pix = (H6 // 2) * (W6 // 2)
        wsc = float(np.float32(float(l["weights"]["scale"])))
        isc = float(np.float32(float(l["in_scale"])))
        spec_a = EO.ExactConvSpec(in_kind="s8", w_kind="s8", out_kind="f32", C=Cin,
                                  OC=Cout, phases=2, phase_base=0, w_scale=wsc).norm()
        spec_b = EO.ExactConvSpec(in_kind="s8", w_kind="s8", out_kind="f32", C=Cin,
                                  OC=Cout, phases=2, phase_base=2, w_scale=wsc).norm()
        ga = EO.geometry(spec_a, n_pix)
        gb = EO.geometry(spec_b, n_pix)
        A = EO.pack_a(spec_a, KX._phases_of(x6, Cin))
        w_ph = [np.ascontiguousarray(w6[:, ky, kx, :].T) for ky in range(2) for kx in range(2)]
        B_a = EO.pack_b(spec_a, w_ph[:2], None, ga["n_blocks"])
        B_b = EO.pack_b(spec_b, w_ph[2:], None, gb["n_blocks"])
        bias6 = R.load_bias(l, base).astype(np.float32)
        L = n_pix * Cout
        N = ((L + 511) // 512) * 512
        biasv = np.zeros(N, dtype=np.float32)
        biasv[:L] = _tiled_vec(bias6, N)[:L]
        half = Cout // 2
        inv = np.empty(Cout, dtype=np.float32)
        inv[:half] = np.float32(1.0 / float(p["scalars"]["quantOutputScale0"]))
        inv[half:] = np.float32(1.0 / float(p["scalars"]["quantOutputScale1"]))
        mv = _tiled_vec(inv, N)
        inputs += [_hex_buf("A6", A), _hex_buf("Ba", B_a), _hex_buf("Bb", B_b),
                   _hex_buf("bias6", biasv.tobytes()), _hex_buf("mvec6", mv.tobytes())]
        nodes += [
            {"op": "exactconv", "in": ["A6", "Ba"], "out": "sa", "n_pix": n_pix,
             "spec": spec_dict(spec_a)},
            {"op": "exactconv", "in": ["A6", "Bb"], "out": "sb", "n_pix": n_pix,
             "spec": spec_dict(spec_b)},
            {"op": "tile_add_f32", "in": ["sa", "sb"], "out": "sum6", "len": L},
            {"op": "elem_affine_f32", "in": ["sum6"], "out": "ws6", "len": L,
             "ka": wsc, "kb": 0.0, "bias": 0.0, "lo": float("-inf"), "hi": float("inf")},
            {"op": "elem_affine_f32", "in": ["ws6", "bias6"], "out": "v6", "len": L,
             "ka": isc, "kb": 1.0, "bias": 0.0, "lo": float("-inf"), "hi": float("inf")},
            {"op": "elem_mul_f32", "in": ["v6", "mvec6"], "out": "vq6", "len": L,
             "bias": 0.0, "lo": float("-inf"), "hi": float("inf")},
            {"op": "stock_quant_f32_i8", "in": ["vq6"], "out": "y6", "W": Cout, "R": n_pix,
             "scale": 1.0, "zp": 0, "scale_dtype": "f32"},
        ]
        out_name, out_n, out_shape = "y6", L, (H6 // 2, W6 // 2, Cout)
        ref = np.asarray(res[6], dtype=np.int8)
        meta.update({"phase_deint": False, "in_scale": isc, "w_scale": wsc,
                     "inv_scale": inv.tolist(),
                     "kernels": [EO.kernel_name(spec_a), EO.kernel_name(spec_b)]})

    else:
        raise SystemExit("unsupported pass %r" % idx)

    if ref.shape != out_shape:
        raise SystemExit("pass %d ref shape %r != graph out shape %r" % (idx, ref.shape, out_shape))
    ir = {"inputs": inputs, "nodes": nodes, "outputs": [out_name]}
    return {"ir": ir, "out_name": out_name, "out_nbytes": out_n,
            "out_shape": out_shape, "ref": ref, "meta": meta}


def run_local_pass(idx, model, base, x_in, res, shape_name=None):
    b = build_pass_ir(idx, model, base, x_in, res, shape_name)
    comp = GC.compile_graph(b["ir"])
    env = GC.interpret(b["ir"], comp)
    raw = env[b["out_name"]][:b["out_nbytes"]].tobytes()
    got = np.frombuffer(raw, dtype=np.int8).reshape(b["out_shape"])
    b["comp"] = comp
    b["env"] = env
    b["got_host"] = got
    b["mismatch"] = int((got != b["ref"]).sum())
    b["total"] = int(got.size)
    return b


def run_local(shape_name="64x40", seed=None, passes=PASSES, verbose=True):
    model, base, x_in, res = load_case(shape_name, seed=seed)
    out = {"shape": shape_name, "seed": seed, "passes": {}}
    for idx in passes:
        t0 = time.time()
        b = run_local_pass(idx, model, base, x_in, res, shape_name)
        rec = {
            "mismatch": b["mismatch"], "total": b["total"],
            "shape": list(b["out_shape"]), "phase_deint": b["meta"].get("phase_deint"),
            "elem_elf": b["comp"].get("elem_elf"), "phase_elf": b["comp"].get("phase_elf"),
            "nodes": [n["op"] for n in b["ir"]["nodes"]],
            "output": b["out_name"],
        }
        out["passes"]["p%d" % idx] = rec
        if verbose:
            print("[%s%s] p%d local vs fsr4_ref exact: mismatch=%d/%d shape=%s nodes=%s"
                  % (shape_name, "" if seed is None else " seed%d" % seed, idx,
                     b["mismatch"], b["total"], tuple(b["out_shape"]),
                     "->".join(rec["nodes"])))
    return out


# ---------------------------------------------------------------------------
# 设备执行 (kgraph runner + flock .devlock)
# ---------------------------------------------------------------------------
def _adb(*a, check=True):
    r = subprocess.run([ADB, "-s", SERIAL, *a], capture_output=True, text=True)
    if check and r.returncode != 0:
        print("ADB FAIL", a, r.stdout[-400:], r.stderr[-400:])
    return r


def push_base_elfs():
    _adb("shell", "mkdir -p " + DEV_DIR, check=False)
    for name, path in ELFS:
        if not os.path.exists(path):
            raise SystemExit("missing ELF/runner: %s" % path)
        _adb("push", path, DEV_DIR + "/" + name)
    _adb("shell", "chmod 755 " + DEV_DIR + "/xmnpu_kgraph_run", check=False)
    print("[push] %s (runner + %d ELFs)" % (DEV_DIR, len(ELFS) - 1))


def emit_in_files(c, d):
    out = []
    for name, b in c["bufs"].items():
        if not b["init"].startswith("hex:"):
            continue
        raw = bytes.fromhex(b["init"][4:])
        if len(raw) > b["size"]:
            raise SystemExit("hex buffer %s raw %d > size %d" % (name, len(raw), b["size"]))
        p = os.path.join(d, name + ".bin")
        with open(p, "wb") as f:
            f.write(raw + b"\x00" * (b["size"] - len(raw)))
        out.append((name, p))
    return out


def _fnv64(data):
    h = 1469598103934665603
    for v in data:
        h ^= v
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return "%016x" % h


def verify_device(shape_name="64x40", seed=None, passes=PASSES, verbose=True):
    """在真机上跑 p0/p3/p6 图并逐字节对拍 host interpret 与 fsr4_ref exact."""
    model, base, x_in, res = load_case(shape_name, seed=seed)
    push_base_elfs()
    rec = {"shape": shape_name, "seed": seed, "passes": {}}
    for idx in passes:
        b = run_local_pass(idx, model, base, x_in, res, shape_name)
        comp = b["comp"]
        ir = b["ir"]
        tag = "%s%s_p%02d" % (shape_name, "" if seed is None else "_s%d" % seed, idx)
        d = os.path.join(TMP, tag)
        os.makedirs(d, exist_ok=True)
        plan_path = os.path.join(d, "plan.xkg")
        with open(plan_path, "w") as f:
            f.write(comp["plan"])
        infiles = emit_in_files(comp, d)
        extra_elfs = []
        if comp.get("elem_elf"):
            r = GC.write_elem_elf(comp, d)
            if r:
                extra_elfs.append((comp["elem_elf"], r[0]))
        if comp.get("phase_elf"):
            rp = PH.write_phase_elf(comp, d)
            if rp:
                extra_elfs.append((comp["phase_elf"], rp[0]))
        for en, ep in extra_elfs:
            _adb("push", ep, DEV_DIR + "/" + en)
        rem = DEV_DIR + "/" + tag
        _adb("shell", "mkdir -p " + rem, check=False)
        _adb("push", plan_path, rem + "/plan.xkg")
        args = []
        for n, fp in infiles:
            _adb("push", fp, rem + "/" + n + ".bin")
            args += ["--in-file", "%s:%s.bin" % (n, n)]
        for n in ir["outputs"]:
            args += ["--out-file", "%s:out_%s.bin" % (n, n)]
        sh = ('su -c "{ flock -x 0; cd %s && LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64 '
              'timeout 120 ../xmnpu_kgraph_run --plan plan.xkg --elf-dir .. %s; } 0< %s"'
              % (rem, " ".join(args), DEV_LOCK))
        r = _adb("shell", sh, check=False)
        log = (r.stdout or "") + (r.stderr or "")
        with open(os.path.join(d, "device.log"), "w") as f:
            f.write(log)
        dev = {}
        for n in ir["outputs"]:
            lp = os.path.join(d, "out_%s.bin" % n)
            _adb("pull", rem + "/out_%s.bin" % n, lp, check=False)
            if os.path.exists(lp):
                dev[n] = np.fromfile(lp, dtype=np.uint8)
        out_name = b["out_name"]
        if out_name not in dev:
            rec["passes"]["p%d" % idx] = {"error": "device output missing", "log": log[-400:]}
            if verbose:
                print("[%s] p%d DEVICE ERROR: no output (%s)" % (shape_name, idx, log[-200:]))
            continue
        host_raw = b["env"][out_name][:b["out_nbytes"]].tobytes()
        dev_raw = dev[out_name][:b["out_nbytes"]].tobytes()
        dev_vs_host = sum(1 for x, y in zip(dev_raw, host_raw) if x != y)
        dev_got = np.frombuffer(dev_raw, dtype=np.int8).reshape(b["out_shape"])
        dev_vs_ref = int((dev_got != b["ref"]).sum())
        pr = {
            "mismatch_vs_ref": dev_vs_ref, "total": b["total"],
            "device_vs_host_bytes": dev_vs_host,
            "device_vs_host_fnv64": _fnv64(dev_raw), "host_fnv64": _fnv64(host_raw),
            "shape": list(b["out_shape"]), "nodes": [n["op"] for n in ir["nodes"]],
            "elem_elf": comp.get("elem_elf"), "phase_elf": comp.get("phase_elf"),
            "plan_bytes": len(comp["plan"]), "incount": len(infiles),
        }
        rec["passes"]["p%d" % idx] = pr
        if verbose:
            print("[%s%s] p%d device: vs_ref=%d/%d dev_vs_host_bytes=%d fnv64=%s"
                  % (shape_name, "" if seed is None else " seed%d" % seed, idx,
                     dev_vs_ref, b["total"], dev_vs_host, pr["device_vs_host_fnv64"]))
    return rec


def _merge_results(new):
    os.makedirs(ART_DIR, exist_ok=True)
    data = {}
    if os.path.exists(RESULT_PATH):
        try:
            data = json.load(open(RESULT_PATH))
        except Exception:
            data = {}
    for shape, rec in new.items():
        old = data.setdefault(shape, {})
        if "passes" in rec:
            old.update(rec)
    json.dump(data, open(RESULT_PATH, "w"), indent=1)
    return data


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--local-only", action="store_true", default=True)
    ap.add_argument("--verify", action="store_true", help="上真机验证 (需要 adb 设备)")
    ap.add_argument("--shape", default="both", choices=("64x40", "320x240", "both"))
    ap.add_argument("--passes", default="0,3,6", help="逗号分隔 pass 索引 (默认 0,3,6)")
    ap.add_argument("--extra-seed", type=int, default=None, help="额外随机输入 seed")
    a = ap.parse_args(argv)
    shapes = ["64x40", "320x240"] if a.shape == "both" else [a.shape]
    passes = tuple(int(x) for x in a.passes.split(",") if x.strip() != "")
    os.makedirs(ART_DIR, exist_ok=True)
    results = {}
    for sh in shapes:
        for seed in ([None] + ([a.extra_seed] if a.extra_seed is not None else [])):
            key = sh if seed is None else "%s_seed%d" % (sh, seed)
            if a.verify:
                results[key] = verify_device(sh, seed=seed, passes=passes)
            else:
                results[key] = run_local(sh, seed=seed, passes=passes)
    # 汇总
    bad = []
    for key, rec in results.items():
        for pn, pr in rec["passes"].items():
            mm = pr.get("mismatch", pr.get("mismatch_vs_ref"))
            if pr.get("error") or mm != 0:
                bad.append((key, pn, pr.get("error") or mm))
    _merge_results(results)
    if a.verify:
        print("RESULT:", "ALL PASS (device bit-exact vs fsr4_ref exact)" if not bad else "FAIL %r" % bad)
    else:
        print("RESULT:", "ALL PASS (host interpret bit-exact vs fsr4_ref exact)" if not bad else "FAIL %r" % bad)
    if bad:
        sys.exit(1)


if __name__ == "__main__":
    main()
