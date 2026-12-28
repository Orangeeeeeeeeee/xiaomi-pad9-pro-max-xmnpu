#!/usr/bin/env python3
"""P1 lowering tests: tools/xmnpu_lowering.py (Graph IR v2 -> legacy xkg IR, f16/NHWC).

Covers: boundary layout helpers (pack_input/unpack_output), elementwise broadcast &
activation chain, Conv / depthwise Conv, MaxPool/AveragePool/GlobalAveragePool,
GAP+Flatten+Gemm full-window-conv fusion, pixel-shuffle pattern, unsupported-op
E_LOWERING diagnostics, xmnpu_compile integration (P1 engine + io_layout),
mnist golden accuracy, and PYTHONHASHSEED plan determinism.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

try:
    from onnx.reference import ReferenceEvaluator
except ImportError:
    ReferenceEvaluator = None


HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PY = sys.executable
CLI = os.path.join(HERE, "xmnpu_compile.py")
MNIST = os.path.join(ROOT, "models", "prepared", "mnist.onnx")
GOLDEN = os.path.join(ROOT, "models", "golden", "mnist.npz")
sys.path.insert(0, HERE)

from xmnpu_ir import Graph, XmnpuError  # noqa: E402
from xmnpu_onnx_importer import import_onnx  # noqa: E402
import xmnpu_graph_compiler as GC  # noqa: E402
import xmnpu_lowering as L  # noqa: E402
import xmnpu_compile as XC  # noqa: E402
import xmnpu_kernels_pool as PL  # noqa: E402

PASS = 0
FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"PASS  {name}")
    else:
        FAIL += 1
        print(f"FAIL  {name}  {detail}")


def sha256_file(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


# --------------------------------------------------------------------- models
def save_model(tmp, name, nodes, inputs, outputs, inits, opset=13):
    graph = helper.make_graph(
        nodes, name,
        [helper.make_tensor_value_info(n, dt, shp) for n, dt, shp in inputs],
        [helper.make_tensor_value_info(n, dt, shp) for n, dt, shp in outputs],
        [numpy_helper.from_array(np.asarray(arr), name=nm) for nm, arr in inits.items()],
    )
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    m.ir_version = 8
    onnx.checker.check_model(m)
    path = os.path.join(tmp, name + ".onnx")
    onnx.save(m, path)
    return path


def run_lowered(model_path, feeds, **imp_kw):
    """ONNX -> IR v2 -> P1 lowering -> legacy compile -> interpret with real inputs."""
    tile_backend = imp_kw.pop("tile_backend", None)
    g = import_onnx(model_path, fold_constants=imp_kw.pop("fold_constants", True),
                    verify=True, **imp_kw)
    res = L.lower_graph(g, precision="f16", tile_backend=tile_backend)
    ir = copy.deepcopy(res.legacy_ir)
    for name, arr in feeds.items():
        ent = res.io_layout["inputs"][name]
        raw = L.pack_input(ent, np.asarray(arr)).tobytes()
        hit = [it for it in ir["inputs"] if it["name"] == ent["buffer"]]
        assert len(hit) == 1, (name, ent, len(hit))
        hit[0]["init"] = "hex:" + raw.hex()
        hit[0]["bytes"] = len(raw)
    comp = GC.compile_graph(ir)
    env = GC.interpret(ir, comp)
    outs = {}
    for name, ent in res.io_layout["outputs"].items():
        outs[name] = L.unpack_output(ent, env[ent["buffer"]])
    return res, comp, outs


# --------------------------------------------------------------------- refs
def ref_conv(x, w, b=None, strides=(1, 1), pads=(0, 0, 0, 0), group=1, dil=(1, 1)):
    x = np.asarray(x, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    N, C, H, W = x.shape
    OC, Cin_g, KH, KW = w.shape
    sh, sw = strides
    pt, pl, pb, pr = pads
    dh, dw = dil
    OH = (H + pt + pb - dh * (KH - 1) - 1) // sh + 1
    OW = (W + pl + pr - dw * (KW - 1) - 1) // sw + 1
    out = np.zeros((N, OC, OH, OW), dtype=np.float64)
    for n in range(N):
        for oc in range(OC):
            g0 = (oc // (OC // group)) * (C // group)
            for oh in range(OH):
                for ow in range(OW):
                    s = 0.0
                    for ic in range(Cin_g):
                        for kh in range(KH):
                            ih = oh * sh - pt + kh * dh
                            if ih < 0 or ih >= H:
                                continue
                            for kw in range(KW):
                                iw = ow * sw - pl + kw * dw
                                if iw < 0 or iw >= W:
                                    continue
                                s += x[n, g0 + ic, ih, iw] * w[oc, ic, kh, kw]
                    out[n, oc, oh, ow] = s
    if b is not None:
        out += np.asarray(b, dtype=np.float64).reshape(1, OC, 1, 1)
    return out.astype(np.float32)


def ref_maxpool(x, k, s, pads=(0, 0, 0, 0)):
    x = np.asarray(x, dtype=np.float64)
    N, C, H, W = x.shape
    pt, pl, pb, pr = pads
    OH = (H + pt + pb - k[0]) // s[0] + 1
    OW = (W + pl + pr - k[1]) // s[1] + 1
    out = np.full((N, C, OH, OW), -np.inf)
    for oh in range(OH):
        for ow in range(OW):
            for kh in range(k[0]):
                ih = oh * s[0] - pt + kh
                if ih < 0 or ih >= H:
                    continue
                for kw in range(k[1]):
                    iw = ow * s[1] - pl + kw
                    if iw < 0 or iw >= W:
                        continue
                    out[:, :, oh, ow] = np.maximum(out[:, :, oh, ow], x[:, :, ih, iw])
    return out.astype(np.float32)


def ref_avgpool(x, k, s):
    x = np.asarray(x, dtype=np.float64)
    N, C, H, W = x.shape
    OH = (H - k[0]) // s[0] + 1
    OW = (W - k[1]) // s[1] + 1
    out = np.zeros((N, C, OH, OW))
    for oh in range(OH):
        for ow in range(OW):
            out[:, :, oh, ow] = x[:, :, oh * s[0]:oh * s[0] + k[0],
                                  ow * s[1]:ow * s[1] + k[1]].mean(axis=(2, 3))
    return out.astype(np.float32)


def ref_gap(x):
    return np.asarray(x, dtype=np.float64).mean(axis=(2, 3), keepdims=True).astype(np.float32)


def maxabs(a, b):
    return float(np.max(np.abs(np.asarray(a, dtype=np.float32) - np.asarray(b, dtype=np.float32))))


def main():
    tmp = tempfile.mkdtemp(prefix="xmnpu_lowering_test_")
    print("tmp:", tmp)
    rng = np.random.default_rng(7)

    # ---------------------------------------------------------------- 1) helpers
    check("align", [L._align(1), L._align(16), L._align(17), L._align(0)] == [16, 16, 32, 0])
    ent4 = {"logical_shape": [1, 3, 2, 2], "channel_pad": 16}
    arr4 = np.arange(12, dtype=np.float32).reshape(1, 3, 2, 2) / 4.0
    raw4 = L.pack_input(ent4, arr4)
    check("pack_shape", raw4.dtype == np.uint8 and raw4.size == 1 * 2 * 2 * 16 * 2)
    phys = np.frombuffer(raw4.tobytes(), dtype="<f2").reshape(1, 2, 2, 16)
    check("pack_pad_zero", np.all(phys[..., 3:] == 0)
          and np.allclose(phys[..., :3].transpose(0, 3, 1, 2).astype(np.float32), arr4))
    back = L.unpack_output(ent4, raw4)
    check("unpack_roundtrip4", back.shape == (1, 3, 2, 2)
          and np.array_equal(back, arr4.astype(np.float16).astype(np.float32)))
    ent_nhwc = {"logical_shape": [1, 2, 3, 5], "channel_pad": 16,
                "logical_layout": "NHWC"}
    arr_nhwc = np.arange(30, dtype=np.float32).reshape(1, 2, 3, 5) / 8.0
    raw_nhwc = L.pack_input(ent_nhwc, arr_nhwc)
    back_nhwc = L.unpack_output(ent_nhwc, raw_nhwc)
    check("unpack_nhwc_roundtrip",
          back_nhwc.shape == arr_nhwc.shape
          and np.array_equal(back_nhwc, arr_nhwc.astype(np.float16).astype(np.float32)))
    ent2 = {"logical_shape": [2, 5], "channel_pad": 16}
    arr2 = np.arange(10, dtype=np.float32).reshape(2, 5) + 0.5
    raw2 = L.pack_input(ent2, arr2)
    phys2 = np.frombuffer(raw2.tobytes(), dtype="<f2").reshape(2, 16)
    check("pack_rank2", raw2.size == 2 * 16 * 2 and np.all(phys2[:, 5:] == 0))
    check("unpack_rank2", np.array_equal(L.unpack_output(ent2, raw2), arr2))
    try:
        L.pack_input(ent4, np.zeros((1, 3, 2, 3), dtype=np.float32))
        check("pack_bad_shape_raises", False)
    except ValueError:
        check("pack_bad_shape_raises", True)

    # ---------------------------------------------------------------- 2) elementwise chain
    b = np.array([0.1, -0.2, 0.3], dtype=np.float32).reshape(1, 3, 1, 1)
    s = np.array([1.5, 0.5, -2.0], dtype=np.float32).reshape(1, 3, 1, 1)
    nodes = [
        helper.make_node("Add", ["x", "b"], ["a1"]),
        helper.make_node("Relu", ["a1"], ["a2"]),
        helper.make_node("Mul", ["a2", "s"], ["a3"]),
        helper.make_node("Clip", ["a3", "cmin", "cmax"], ["a4"]),
        helper.make_node("LeakyRelu", ["a4"], ["y"], alpha=0.1),
    ]
    inits = {"b": b, "s": s,
             "cmin": np.array(-0.5, dtype=np.float32),
             "cmax": np.array(0.5, dtype=np.float32)}
    mp = save_model(tmp, "elem", nodes,
                    [("x", TensorProto.FLOAT, [1, 3, 4, 4])],
                    [("y", TensorProto.FLOAT, [1, 3, 4, 4])], inits)
    x = rng.standard_normal((1, 3, 4, 4)).astype(np.float32)
    res, comp, outs = run_lowered(mp, {"x": x})
    ref = np.maximum(x + b, 0) * s
    ref = np.clip(ref, -0.5, 0.5)
    ref = np.where(ref < 0, ref * 0.1, ref)
    err = maxabs(outs["y"], ref.astype(np.float16).astype(np.float32))
    check("elem_chain_accuracy", err <= 2e-2, f"max_abs={err:.5f}")
    check("elem_stats_nodes", res.stats.get("tile_ops", 0) >= 5
          and res.stats.get("legacy_nodes", 0) >= 5, str(res.stats))
    check("elem_io_layout", res.io_layout["internal_layout"] == "NHWC"
          and res.io_layout["inputs"]["x"]["physical_shape"] == [1, 4, 4, 16]
          and res.io_layout["outputs"]["y"]["logical_shape"] == [1, 3, 4, 4])

    # ------------------------------------------------- 2b) Max/Min/Neg/Abs
    check("elem_ext_ops_table", all(k in L.LOWERING_OPS for k in ("Max", "Min", "Neg", "Abs"))
          and L.ELEMENTWISE.get("Max") == "max" and L.ELEMENTWISE.get("Min") == "min")

    xb = rng.standard_normal((1, 4, 2, 3)).astype(np.float32)
    yb = rng.standard_normal((1, 4, 2, 3)).astype(np.float32)
    mp = save_model(tmp, "max_min_r4", [
        helper.make_node("Max", ["x", "y"], ["mx"]),
        helper.make_node("Min", ["x", "y"], ["mn"]),
    ], [("x", TensorProto.FLOAT, [1, 4, 2, 3]), ("y", TensorProto.FLOAT, [1, 4, 2, 3])],
        [("mx", TensorProto.FLOAT, [1, 4, 2, 3]), ("mn", TensorProto.FLOAT, [1, 4, 2, 3])], {})
    res, comp, outs = run_lowered(mp, {"x": xb, "y": yb})
    x16 = xb.astype(np.float16).astype(np.float32)
    y16 = yb.astype(np.float16).astype(np.float32)
    err_mx = maxabs(outs["mx"], np.maximum(x16, y16))
    err_mn = maxabs(outs["mn"], np.minimum(x16, y16))
    check("max_min_r4_accuracy", err_mx == 0.0 and err_mn == 0.0,
          f"max_abs mx={err_mx:.5f} mn={err_mn:.5f}")
    check("max_min_r4_path", res.stats.get("tile_ops", 0) >= 2
          and res.stats.get("legacy_nodes", 0) >= 2, str(res.stats))

    cb = np.array([-0.75, 0.25, 1.5], dtype=np.float32).reshape(3, 1, 1)
    mp = save_model(tmp, "max_min_bcast", [
        helper.make_node("Max", ["x", "c"], ["mx"]),
        helper.make_node("Min", ["x", "c"], ["mn"]),
    ], [("x", TensorProto.FLOAT, [1, 3, 2, 3])],
        [("mx", TensorProto.FLOAT, [1, 3, 2, 3]), ("mn", TensorProto.FLOAT, [1, 3, 2, 3])],
        {"c": cb})
    res, comp, outs = run_lowered(mp, {"x": xb[:, :3]})
    xr = xb[:, :3].astype(np.float16).astype(np.float32)
    cr = np.broadcast_to(cb.astype(np.float16).astype(np.float32), xr.shape)
    err_mx = maxabs(outs["mx"], np.maximum(xr, cr))
    err_mn = maxabs(outs["mn"], np.minimum(xr, cr))
    check("max_min_const_broadcast", err_mx == 0.0 and err_mn == 0.0,
          f"max_abs mx={err_mx:.5f} mn={err_mn:.5f}")

    xu = np.array([-0.0, 0.0, -1.5, 2.25, -0.0625, 65504.0],
                  dtype=np.float32).reshape(1, 2, 1, 3)
    mp = save_model(tmp, "neg_abs_r4", [
        helper.make_node("Neg", ["x"], ["nx"]),
        helper.make_node("Abs", ["x"], ["ax"]),
    ], [("x", TensorProto.FLOAT, [1, 2, 1, 3])],
        [("nx", TensorProto.FLOAT, [1, 2, 1, 3]), ("ax", TensorProto.FLOAT, [1, 2, 1, 3])], {})
    res, comp, outs = run_lowered(mp, {"x": xu})
    x16 = xu.astype(np.float16).astype(np.float32)
    err_nx = maxabs(outs["nx"], -x16)
    err_ax = maxabs(outs["ax"], np.abs(x16))
    check("neg_abs_r4_accuracy", err_nx == 0.0 and err_ax == 0.0,
          f"max_abs neg={err_nx:.5f} abs={err_ax:.5f}")
    check("neg_abs_r4_path", res.stats.get("tile_ops", 0) >= 3
          and res.stats.get("legacy_nodes", 0) >= 3, str(res.stats))
    check("neg_abs_zero_sign",
          np.signbit(np.asarray(outs["nx"][0, 0, 0, 1])).item() is True
          and np.signbit(np.asarray(outs["ax"][0, 0, 0, 0])).item() is False,
          f"neg(+0)={outs['nx'][0,0,0,1]} abs(-0)={outs['ax'][0,0,0,0]}")

    # rank-3 NLC (pack/unpack rank3 + elementwise layout) and rank-2 NC
    ent3 = {"logical_shape": [1, 4, 3], "channel_pad": 16, "logical_layout": "linear"}
    a3 = rng.standard_normal((1, 4, 3)).astype(np.float32)
    a3 = a3.astype(np.float16).astype(np.float32)
    raw3 = L.pack_input(ent3, a3)
    rt3 = L.unpack_output(ent3, raw3)
    pad3 = np.frombuffer(raw3.tobytes(), dtype="<f2").reshape(1, 4, 16)[:, :, 3:]
    check("pack_unpack_rank3_bits",
          len(raw3) == 1 * 4 * 16 * 2 and np.array_equal(rt3, a3)
          and np.all(pad3 == 0), f"len={len(raw3)}")
    y3 = np.array([0.5, -0.5, 1.0], dtype=np.float32).reshape(3,)
    mp = save_model(tmp, "unary_r3", [
        helper.make_node("Max", ["x", "c"], ["mx"]),
        helper.make_node("Neg", ["x"], ["nx"]),
        helper.make_node("Abs", ["x"], ["ax"]),
    ], [("x", TensorProto.FLOAT, [1, 4, 3])],
        [("mx", TensorProto.FLOAT, [1, 4, 3]), ("nx", TensorProto.FLOAT, [1, 4, 3]),
         ("ax", TensorProto.FLOAT, [1, 4, 3])], {"c": y3})
    res, comp, outs = run_lowered(mp, {"x": a3})
    yr = y3.astype(np.float16).astype(np.float32)
    check("elem_r3_accuracy",
          maxabs(outs["mx"], np.maximum(a3, np.broadcast_to(yr, a3.shape))) == 0.0
          and maxabs(outs["nx"], -a3) == 0.0 and maxabs(outs["ax"], np.abs(a3)) == 0.0,
          str({k: float(np.max(np.abs(v))) for k, v in outs.items()}))
    check("elem_r3_io_layout",
          res.io_layout["inputs"]["x"]["physical_shape"] == [1, 4, 16]
          and res.io_layout["outputs"]["mx"]["physical_shape"] == [1, 4, 16]
          and res.io_layout["outputs"]["ax"]["physical_shape"] == [1, 4, 16])

    a2 = rng.standard_normal((3, 5)).astype(np.float32)
    a2 = a2.astype(np.float16).astype(np.float32)
    c2 = np.array([-1.0, 0.0, 0.5, -2.0, 3.0], dtype=np.float32)
    mp = save_model(tmp, "elem_r2", [
        helper.make_node("Min", ["x", "c"], ["mn"]),
        helper.make_node("Abs", ["x"], ["ax"]),
    ], [("x", TensorProto.FLOAT, [3, 5])],
        [("mn", TensorProto.FLOAT, [3, 5]), ("ax", TensorProto.FLOAT, [3, 5])], {"c": c2})
    res, comp, outs = run_lowered(mp, {"x": a2})
    c2r = c2.astype(np.float16).astype(np.float32)
    check("elem_r2_accuracy",
          maxabs(outs["mn"], np.minimum(a2, np.broadcast_to(c2r, a2.shape))) == 0.0
          and maxabs(outs["ax"], np.abs(a2)) == 0.0)
    check("elem_r2_io_layout",
          res.io_layout["inputs"]["x"]["physical_shape"] == [3, 16]
          and res.io_layout["outputs"]["mn"]["physical_shape"] == [3, 16])

    # non-constant broadcast is now supported (P1 LayerNorm lowering): [1,C,1,1] + [N,C,H,W].
    mp = save_model(tmp, "max_noconst_bcast", [
        helper.make_node("Max", ["x", "y"], ["z"]),
    ], [("x", TensorProto.FLOAT, [1, 3, 4, 4]), ("y", TensorProto.FLOAT, [1, 3, 1, 1])],
        [("z", TensorProto.FLOAT, [1, 3, 4, 4])], {})
    xbc = rng.standard_normal((1, 3, 4, 4)).astype(np.float16).astype(np.float32)
    ybc = rng.standard_normal((1, 3, 1, 1)).astype(np.float16).astype(np.float32)
    _r, _c, outs = run_lowered(mp, {"x": xbc, "y": ybc})
    ref_bc = np.maximum(xbc, ybc)
    max_bcast_ok = maxabs(outs["z"], ref_bc) <= 2e-3 and outs["z"].shape == (1, 3, 4, 4)
    check("max_nonconst_broadcast_supported", max_bcast_ok,
          f"max_abs={maxabs(outs['z'], ref_bc):.6f} shape={outs['z'].shape}")

    # variadic Max/Min (2+ inputs) -> left-to-right binary tile chain
    xv = rng.standard_normal((1, 4, 2, 3)).astype(np.float32)
    yv = rng.standard_normal((1, 4, 2, 3)).astype(np.float32)
    zv = rng.standard_normal((1, 4, 2, 3)).astype(np.float32)
    cv = rng.standard_normal((2, 3)).astype(np.float32)
    mp = save_model(tmp, "variadic_max_min", [
        helper.make_node("Max", ["x", "y", "z", "c"], ["mx"]),
        helper.make_node("Min", ["x", "y", "c"], ["mn"]),
    ], [("x", TensorProto.FLOAT, [1, 4, 2, 3]),
        ("y", TensorProto.FLOAT, [1, 4, 2, 3]),
        ("z", TensorProto.FLOAT, [1, 4, 2, 3])],
        [("mx", TensorProto.FLOAT, [1, 4, 2, 3]),
         ("mn", TensorProto.FLOAT, [1, 4, 2, 3])], {"c": cv})
    x16 = xv.astype(np.float16).astype(np.float32)
    y16 = yv.astype(np.float16).astype(np.float32)
    z16 = zv.astype(np.float16).astype(np.float32)
    c16 = np.broadcast_to(cv.astype(np.float16).astype(np.float32), x16.shape)
    ref_mx = np.maximum(np.maximum(np.maximum(x16, y16), z16), c16)
    ref_mn = np.minimum(np.minimum(x16, y16), c16)
    res, comp, outs = run_lowered(mp, {"x": xv, "y": yv, "z": zv})
    err_mx = maxabs(outs["mx"], ref_mx)
    err_mn = maxabs(outs["mn"], ref_mn)
    check("variadic_max_min_accuracy",
          err_mx == 0.0 and err_mn == 0.0,
          f"max_abs mx={err_mx:.5f} mn={err_mn:.5f}")
    check("variadic_max_min_chain_stats",
          res.stats.get("tile_ops", 0) >= 5 and res.stats.get("legacy_nodes", 0) >= 5,
          str(res.stats))
    res_t, comp_t, outs_t = run_lowered(mp, {"x": xv, "y": yv, "z": zv},
                                        tile_backend="tileir")
    err_mx_t = maxabs(outs_t["mx"], ref_mx)
    err_mn_t = maxabs(outs_t["mn"], ref_mn)
    check("variadic_max_min_tileir_accuracy",
          err_mx_t == 0.0 and err_mn_t == 0.0
          and res_t.stats.get("tileir_ops", 0) >= 5
          and res_t.stats.get("tileir_fallback", 0) == 0,
          f"max_abs mx={err_mx_t:.5f} mn={err_mn_t:.5f} stats={res_t.stats}")

    # ---------------------------------------------------------------- 3) conv (dense + depthwise)
    w = (rng.standard_normal((4, 3, 3, 3)) * 0.2).astype(np.float32)
    bc = (rng.standard_normal((4,)) * 0.1).astype(np.float32)
    mp = save_model(tmp, "conv_basic", [
        helper.make_node("Conv", ["x", "w", "b"], ["y"], pads=[1, 1, 1, 1],
                         strides=[1, 1], dilations=[1, 1], group=1)],
        [("x", TensorProto.FLOAT, [1, 3, 5, 5])],
        [("y", TensorProto.FLOAT, [1, 4, 5, 5])], {"w": w, "b": bc})
    x = rng.standard_normal((1, 3, 5, 5)).astype(np.float32)
    res, comp, outs = run_lowered(mp, {"x": x})
    ref = ref_conv(x, w, bc, strides=(1, 1), pads=(1, 1, 1, 1))
    err = maxabs(outs["y"], ref)
    conv_nodes = res.stats.get("conv_stock", 0) + res.stats.get("conv_convgen", 0) \
        + res.stats.get("conv_row_split", 0)
    check("conv_basic_accuracy", err <= 2e-2, f"max_abs={err:.5f}")
    check("conv_basic_path", conv_nodes >= 1 and res.stats.get("legacy_nodes", 0) >= 1,
          str(res.stats))
    check("conv_basic_shape", outs["y"].shape == (1, 4, 5, 5))

    wd = (rng.standard_normal((3, 1, 3, 3)) * 0.3).astype(np.float32)
    mp = save_model(tmp, "conv_dw", [
        helper.make_node("Conv", ["x", "w"], ["y"], pads=[1, 1, 1, 1],
                         strides=[2, 2], group=3)],
        [("x", TensorProto.FLOAT, [1, 3, 6, 6])],
        [("y", TensorProto.FLOAT, [1, 3, 3, 3])], {"w": wd})
    x = rng.standard_normal((1, 3, 6, 6)).astype(np.float32)
    res, comp, outs = run_lowered(mp, {"x": x})
    ref = ref_conv(x, wd, strides=(2, 2), pads=(1, 1, 1, 1), group=3)
    err = maxabs(outs["y"], ref)
    check("conv_dw_accuracy", err <= 2e-2, f"max_abs={err:.5f}")
    check("conv_dw_convgen", res.stats.get("conv_convgen", 0) >= 1, str(res.stats))

    # ---------------------------------------------------------------- 4) pools
    mp = save_model(tmp, "pools", [
        helper.make_node("MaxPool", ["x"], ["pm"], kernel_shape=[3, 3], strides=[2, 2],
                         pads=[1, 1, 1, 1]),
        helper.make_node("AveragePool", ["x"], ["pa"], kernel_shape=[2, 2], strides=[2, 2]),
        helper.make_node("GlobalAveragePool", ["x"], ["pg"]),
    ], [("x", TensorProto.FLOAT, [1, 5, 8, 8])],
        [("pm", TensorProto.FLOAT, [1, 5, 4, 4]), ("pa", TensorProto.FLOAT, [1, 5, 4, 4]),
         ("pg", TensorProto.FLOAT, [1, 5, 1, 1])], {})
    x = rng.standard_normal((1, 5, 8, 8)).astype(np.float32)
    res, comp, outs = run_lowered(mp, {"x": x})
    e_m = maxabs(outs["pm"], ref_maxpool(x, (3, 3), (2, 2), (1, 1, 1, 1)))
    e_a = maxabs(outs["pa"], ref_avgpool(x, (2, 2), (2, 2)))
    e_g = maxabs(outs["pg"], ref_gap(x))
    check("maxpool_accuracy", e_m <= 2e-2, f"max_abs={e_m:.5f}")
    check("avgpool_accuracy", e_a <= 2e-2, f"max_abs={e_a:.5f}")
    check("gap_accuracy", e_g <= 2e-2, f"max_abs={e_g:.5f}")
    pool_ev = res.stats.get("pool_node", 0) + res.stats.get("pool_fallback", 0)
    check("pool_stats", pool_ev >= 3 and any("GlobalAveragePool" in n for n in res.notes),
          f"stats={res.stats} notes={res.notes}")

    # ---------------------------------------------------------------- 5) GAP + Flatten + Gemm fusion
    wg = (rng.standard_normal((3, 4)) * 0.5).astype(np.float32)
    bg = (rng.standard_normal((4,)) * 0.1).astype(np.float32)
    mp = save_model(tmp, "gap_gemm", [
        helper.make_node("GlobalAveragePool", ["x"], ["g"]),
        helper.make_node("Flatten", ["g"], ["f"], axis=1),
        helper.make_node("Gemm", ["f", "w", "b"], ["y"], alpha=1.0, beta=1.0, transB=0),
    ], [("x", TensorProto.FLOAT, [1, 3, 6, 6])],
        [("y", TensorProto.FLOAT, [1, 4])], {"w": wg, "b": bg})
    x = rng.standard_normal((1, 3, 6, 6)).astype(np.float32)
    res, comp, outs = run_lowered(mp, {"x": x})
    g_in = x.mean(axis=(2, 3), keepdims=False)  # [1,3]
    ref = g_in @ wg + bg
    err = maxabs(outs["y"], ref)
    check("gap_gemm_accuracy", err <= 2e-2, f"max_abs={err:.5f}")
    check("gap_gemm_fused_conv", res.stats.get("gemm_fused_conv", 0) >= 1, str(res.stats))
    check("gap_gemm_io_rank2", outs["y"].shape == (1, 4)
          and res.io_layout["outputs"]["y"]["physical_shape"] == [1, 16]
          and res.io_layout["outputs"]["y"]["logical_layout"] == "NC")
    check("gap_gemm_notes", any("Gemm" in n or "full-window" in n for n in res.notes),
          str(res.notes))

    # ---------------------------------------------------------------- 6) pixel shuffle
    mp = save_model(tmp, "pixel_shuffle", [
        helper.make_node("Reshape", ["x", "r1"], ["a"]),
        helper.make_node("Transpose", ["a"], ["t"], perm=[0, 1, 4, 2, 5, 3]),
        helper.make_node("Reshape", ["t", "r2"], ["y"]),
    ], [("x", TensorProto.FLOAT, [1, 4, 3, 5])],
        [("y", TensorProto.FLOAT, [1, 1, 6, 10])],
        {"r1": np.array([1, 1, 2, 2, 3, 5], dtype=np.int64),
         "r2": np.array([1, 1, 6, 10], dtype=np.int64)})
    x = rng.standard_normal((1, 4, 3, 5)).astype(np.float32)
    res, comp, outs = run_lowered(mp, {"x": x})
    ref = x.reshape(1, 1, 2, 2, 3, 5).transpose(0, 1, 4, 2, 5, 3).reshape(1, 1, 6, 10)
    err = maxabs(outs["y"], ref)
    check("pixel_shuffle_accuracy", err <= 2e-2, f"max_abs={err:.5f}")
    check("pixel_shuffle_recognised",
          any("pixel_shuffle" in n for n in res.notes), str(res.notes))
    check("pixel_shuffle_io", res.io_layout["outputs"]["y"]["logical_shape"] == [1, 1, 6, 10]
          and res.io_layout["outputs"]["y"]["physical_shape"] == [1, 6, 10, 1]
          and res.io_layout["outputs"]["y"]["channel_pad"] == 1
          and res.io_layout["outputs"]["y"]["physical_layout"] == "NHWC")

    # ------------------------------------------- 6a) rank-4 channel-preserving transpose
    mp = save_model(tmp, "transpose_r4_hw", [
        helper.make_node("Transpose", ["x"], ["y"], perm=[0, 1, 3, 2]),
    ], [("x", TensorProto.FLOAT, [1, 2, 3, 4])],
        [("y", TensorProto.FLOAT, [1, 2, 4, 3])], {})
    x = rng.standard_normal((1, 2, 3, 4)).astype(np.float32)
    res, _c, outs = run_lowered(mp, {"x": x})
    ref = x.transpose(0, 1, 3, 2)
    err = maxabs(outs["y"], ref)
    check("transpose_r4_hw_accuracy", err <= 2e-2, f"max_abs={err:.5g}")
    check("transpose_r4_hw_notes",
          any("xmnpu_layout_ops.transpose" in n for n in res.notes), str(res.notes))
    check("transpose_r4_hw_io",
          res.io_layout["outputs"]["y"]["logical_shape"] == [1, 2, 4, 3]
          and res.io_layout["outputs"]["y"]["physical_shape"] == [1, 4, 3, 16]
          and res.io_layout["outputs"]["y"]["channel_pad"] == 16
          and res.io_layout["outputs"]["y"]["physical_layout"] == "NHWC")

    # 3-cycle on N/H/W via q=[1,2,0,3], with an internal Relu consumer
    mp = save_model(tmp, "transpose_r4_cycle_relu", [
        helper.make_node("Transpose", ["x"], ["t"], perm=[2, 1, 3, 0]),
        helper.make_node("Relu", ["t"], ["y"]),
    ], [("x", TensorProto.FLOAT, [2, 3, 4, 5])],
        [("y", TensorProto.FLOAT, [4, 3, 5, 2])], {})
    x = rng.standard_normal((2, 3, 4, 5)).astype(np.float32)
    res, _c, outs = run_lowered(mp, {"x": x})
    ref = np.maximum(x.transpose(2, 1, 3, 0), 0.0)
    err = maxabs(outs["y"], ref)
    check("transpose_r4_cycle_accuracy", err <= 2e-2, f"max_abs={err:.5g}")
    check("transpose_r4_cycle_stats",
          res.stats.get("layout_ops", 0) >= 1
          and any("xmnpu_layout_ops.transpose" in n for n in res.notes), str(res.stats))
    check("transpose_r4_cycle_io",
          res.io_layout["outputs"]["y"]["logical_shape"] == [4, 3, 5, 2]
          and res.io_layout["outputs"]["y"]["physical_shape"] == [4, 5, 2, 16]
          and res.io_layout["outputs"]["y"]["physical_layout"] == "NHWC")

    # Channel count outside the 16-alignment: Cp padding must stay consistent.
    mp = save_model(tmp, "transpose_r4_c5", [
        helper.make_node("Transpose", ["x"], ["y"], perm=[0, 1, 3, 2]),
    ], [("x", TensorProto.FLOAT, [2, 5, 3, 4])],
        [("y", TensorProto.FLOAT, [2, 5, 4, 3])], {})
    x = rng.standard_normal((2, 5, 3, 4)).astype(np.float32)
    res, _c, outs = run_lowered(mp, {"x": x})
    err = maxabs(outs["y"], x.transpose(0, 1, 3, 2))
    check("transpose_r4_c5_accuracy", err <= 2e-2, f"max_abs={err:.5g}")
    check("transpose_r4_c5_io",
          res.io_layout["outputs"]["y"]["logical_shape"] == [2, 5, 4, 3]
          and res.io_layout["outputs"]["y"]["physical_shape"] == [2, 4, 3, 16]
          and res.io_layout["outputs"]["y"]["channel_pad"] == 16,
          str(res.io_layout["outputs"]["y"]))

    # NCHW logical input -> NHWC layout through a non-view perm: the channel
    # moves to the logical last axis while the physical buffer keeps Cp.
    mp = save_model(tmp, "transpose_nchw_to_nhwc", [
        helper.make_node("Transpose", ["x"], ["nh"], perm=[0, 3, 2, 1]),
        helper.make_node("Transpose", ["nh"], ["t"], perm=[0, 3, 1, 2]),
        helper.make_node("Relu", ["t"], ["y"]),
    ], [("x", TensorProto.FLOAT, [2, 5, 3, 4])],
        [("y", TensorProto.FLOAT, [2, 5, 4, 3])], {})
    x = rng.standard_normal((2, 5, 3, 4)).astype(np.float32)
    res, _c, outs = run_lowered(mp, {"x": x})
    err = maxabs(outs["y"], np.maximum(x.transpose(0, 1, 3, 2), 0.0))
    check("transpose_nchw_to_nhwc_accuracy", err <= 2e-2, f"max_abs={err:.5g}")
    check("transpose_nchw_to_nhwc_stats",
          res.stats.get("layout_ops", 0) >= 1
          and any("xmnpu_layout_ops.transpose" in n for n in res.notes), str(res.stats))

    # NHWC logical input -> NCHW non-view perm (channel at output axis 1).
    mp = save_model(tmp, "transpose_nhwc_to_nchw", [
        helper.make_node("Transpose", ["x"], ["xnchw"], perm=[0, 3, 1, 2]),
        helper.make_node("Transpose", ["xnchw"], ["xnhwc"], perm=[0, 2, 3, 1]),
        helper.make_node("Transpose", ["xnhwc"], ["t"], perm=[0, 3, 2, 1]),
        helper.make_node("Relu", ["t"], ["y"]),
    ], [("x", TensorProto.FLOAT, [2, 3, 4, 5])],
        [("y", TensorProto.FLOAT, [2, 5, 4, 3])], {})
    x = rng.standard_normal((2, 3, 4, 5)).astype(np.float32)
    res, _c, outs = run_lowered(mp, {"x": x})
    err = maxabs(outs["y"], np.maximum(x.transpose(0, 3, 2, 1), 0.0))
    check("transpose_nhwc_to_nchw_accuracy", err <= 2e-2, f"max_abs={err:.5g}")
    check("transpose_nhwc_to_nchw_stats",
          res.stats.get("layout_ops", 0) >= 1
          and any("xmnpu_layout_ops.transpose" in n for n in res.notes), str(res.stats))
    check("transpose_nhwc_to_nchw_io",
          res.io_layout["outputs"]["y"]["logical_shape"] == [2, 5, 4, 3]
          and res.io_layout["outputs"]["y"]["physical_shape"] == [2, 4, 3, 16],
          str(res.io_layout["outputs"]["y"]))

    # NHWC logical input -> NHWC logical output (H/W swapped), emitted as a
    # graph output so the NHWC io_layout branch is exercised.
    mp = save_model(tmp, "transpose_nhwc_swap", [
        helper.make_node("Transpose", ["x"], ["xnchw"], perm=[0, 3, 1, 2]),
        helper.make_node("Transpose", ["xnchw"], ["xnhwc"], perm=[0, 2, 3, 1]),
        helper.make_node("Transpose", ["xnhwc"], ["y"], perm=[0, 2, 1, 3]),
    ], [("x", TensorProto.FLOAT, [2, 3, 4, 5])],
        [("y", TensorProto.FLOAT, [2, 4, 3, 5])], {})
    x = rng.standard_normal((2, 3, 4, 5)).astype(np.float32)
    res, _c, outs = run_lowered(mp, {"x": x})
    err = maxabs(outs["y"], x.transpose(0, 2, 1, 3))
    check("transpose_nhwc_swap_accuracy", err <= 2e-2, f"max_abs={err:.5g}")
    check("transpose_nhwc_swap_stats",
          res.stats.get("layout_ops", 0) >= 1
          and any("xmnpu_layout_ops.transpose" in n for n in res.notes), str(res.stats))
    check("transpose_nhwc_swap_io",
          res.io_layout["outputs"]["y"]["logical_shape"] == [2, 4, 3, 5]
          and res.io_layout["outputs"]["y"]["physical_shape"] == [2, 4, 3, 16]
          and res.io_layout["outputs"]["y"]["physical_layout"] == "NHWC",
          str(res.io_layout["outputs"]["y"]))

    # Rank-3 NLC with a channel-last perm (the only rank-3 family supported).
    mp = save_model(tmp, "transpose_nlc_nl", [
        helper.make_node("Transpose", ["x"], ["y"], perm=[1, 0, 2]),
    ], [("x", TensorProto.FLOAT, [2, 3, 8])],
        [("y", TensorProto.FLOAT, [3, 2, 8])], {})
    x = rng.standard_normal((2, 3, 8)).astype(np.float32)
    res, _c, outs = run_lowered(mp, {"x": x})
    err = maxabs(outs["y"], x.transpose(1, 0, 2))
    check("transpose_nlc_nl_accuracy", err <= 2e-2, f"max_abs={err:.5g}")
    check("transpose_nlc_nl_stats",
          res.stats.get("layout_ops", 0) >= 1
          and any("xmnpu_layout_ops.transpose" in n for n in res.notes), str(res.stats))
    check("transpose_nlc_nl_io",
          res.io_layout["outputs"]["y"]["logical_shape"] == [3, 2, 8]
          and res.io_layout["outputs"]["y"]["physical_shape"] == [3, 2, 16]
          and res.io_layout["outputs"]["y"].get("channel_pad") == 16,
          str(res.io_layout["outputs"]["y"]))

    # Rank-3 permutations that move the channel off the last axis stay
    # unsupported.  NOTE: perm=[0,2,1] (NLC<->NCL swap) is now SUPPORTED by the
    # Q15 NCL/NLC Transpose path (see test_xmnpu_onnx_transpose_ncl1d.py), so this
    # negative case uses perm=[2,1,0] (channel to the front axis), which no
    # physical NHWC/[N,L,Cp] buffer can represent here.
    mp = save_model(tmp, "transpose_nlc_bad", [
        helper.make_node("Transpose", ["x"], ["y"], perm=[2, 1, 0]),
    ], [("x", TensorProto.FLOAT, [2, 3, 8])],
        [("y", TensorProto.FLOAT, [8, 3, 2])], {})
    try:
        L.lower_graph(import_onnx(mp, fold_constants=True))
        check("transpose_nlc_nonlast_rejected", False, "no exception")
    except XmnpuError as exc:
        check("transpose_nlc_nonlast_rejected",
              exc.code == "E_LOWERING"
              and any(d.op == "Transpose" for d in exc.diagnostics),
              exc.format()[:200])

    # Missing layout helper must be a structured E_LOWERING, not AttributeError.
    _orig_lo = L.LO
    L.LO = None
    try:
        try:
            L.lower_graph(import_onnx(mp, fold_constants=True))
            check("transpose_r4_lo_missing_rejected", False, "no exception")
        except XmnpuError as exc:
            check("transpose_r4_lo_missing_rejected",
                  exc.code == "E_LOWERING" and "xmnpu_layout_ops" in str(exc),
                  exc.format()[:180])
    finally:
        L.LO = _orig_lo

    # A layout expansion rejected by LO (TMA stride / node cap) must become
    # E_LOWERING at lowering time, not a SystemExit later in compile_graph.
    mp_lim = save_model(tmp, "transpose_r4_lo_limit", [
        helper.make_node("Transpose", ["x"], ["y"], perm=[0, 1, 3, 2]),
    ], [("x", TensorProto.FLOAT, [1, 1, 4097, 4097])],
        [("y", TensorProto.FLOAT, [1, 1, 4097, 4097])], {})
    try:
        L.lower_graph(import_onnx(mp_lim, fold_constants=True))
        check("transpose_r4_lo_limit_rejected", False, "no exception")
    except XmnpuError as exc:
        check("transpose_r4_lo_limit_rejected",
              exc.code == "E_LOWERING" and "layout expansion rejected" in str(exc),
              exc.format()[:240])

    # A SystemExit during actual layout materialisation (after a successful
    # dry-run) must also surface as a structured E_LOWERING, not escape.
    mp_mat = save_model(tmp, "transpose_r4_lo_materialise", [
        helper.make_node("Transpose", ["x"], ["y"], perm=[0, 1, 3, 2]),
    ], [("x", TensorProto.FLOAT, [1, 1, 2, 2])],
        [("y", TensorProto.FLOAT, [1, 1, 2, 2])], {})
    _orig_transpose = L.LO.transpose
    try:
        def _raise_system_exit(*_a, **_k):
            raise SystemExit("simulated layout materialisation rejection")
        L.LO.transpose = _raise_system_exit
        try:
            L.lower_graph(import_onnx(mp_mat, fold_constants=True))
            check("transpose_r4_lo_materialise_rejected", False, "no exception")
        except XmnpuError as exc:
            check("transpose_r4_lo_materialise_rejected",
                  exc.code == "E_LOWERING"
                  and "layout materialisation rejected" in str(exc),
                  exc.format()[:240])
    finally:
        L.LO.transpose = _orig_transpose

    # ------------------------------------------- 6b) p7 smem limit + OC chunking
    sf = L.Lowerer._stock_conv_fits
    # notes/xmnpu-m1-report.md probe results: p5+p6+p7 < 0x80000 is the real
    # stock convSplitHW smem limit (p7 = weight buffer).
    check("stock_p7_limit",
          not sf(13, 224, 16, 64, 5, 5, 2)
          and sf(13, 224, 16, 32, 5, 5, 2)
          and sf(12, 224, 16, 64, 5, 5, 2))
    try:
        import onnxruntime as ort
        have_ort = True
    except ImportError:
        ort = None
        have_ort = False

    def ort_run(path, xin):
        sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        return sess.run(None, {"x": xin})[0]

    # oversized stride-1 Conv (resnet stage3 shape): stock p7=589824 -> OC chunks
    w = (rng.standard_normal((256, 128, 3, 3)) * 0.05).astype(np.float32)
    bc = (rng.standard_normal((256,)) * 0.05).astype(np.float32)
    mp = save_model(tmp, "conv_oc_chunk", [
        helper.make_node("Conv", ["x", "w", "b"], ["y"], pads=[1, 1, 1, 1],
                         strides=[1, 1], group=1)],
        [("x", TensorProto.FLOAT, [1, 128, 7, 7])],
        [("y", TensorProto.FLOAT, [1, 256, 7, 7])], {"w": w, "b": bc})
    x = rng.standard_normal((1, 128, 7, 7)).astype(np.float32)
    res, comp, outs = run_lowered(mp, {"x": x})
    if have_ort:
        err = maxabs(outs["y"], ort_run(mp, x))
        check("conv_oc_chunk_accuracy", err <= 2e-2, f"max_abs={err:.5f}")
    else:
        check("conv_oc_chunk_accuracy", outs["y"].shape == (1, 256, 7, 7),
              "onnxruntime unavailable; shape only")
    # stock/row-split cannot fit p7, so lowering falls back to a single
    # xmnpu_convgen call (its transparent OC chunking emits the conv nodes).
    check("conv_oc_chunk_path", res.stats.get("conv_convgen", 0) == 1
          and res.stats.get("conv_stock", 0) == 0
          and res.stats.get("conv_row_split", 0) == 0
          and any("lowered via xmnpu_convgen" in n for n in res.notes), str(res.stats))

    # oversized stride-2 depthwise Conv: stock impossible -> convgen OC chunks
    wd = (rng.standard_normal((192, 1, 3, 3)) * 0.1).astype(np.float32)
    mp = save_model(tmp, "convgen_oc_chunk", [
        helper.make_node("Conv", ["x", "w"], ["y"], pads=[1, 1, 1, 1],
                         strides=[2, 2], group=192)],
        [("x", TensorProto.FLOAT, [1, 192, 2, 2])],
        [("y", TensorProto.FLOAT, [1, 192, 1, 1])], {"w": wd})
    x = rng.standard_normal((1, 192, 2, 2)).astype(np.float32)
    res, comp, outs = run_lowered(mp, {"x": x})
    if have_ort:
        err = maxabs(outs["y"], ort_run(mp, x))
        check("convgen_oc_chunk_accuracy", err <= 2e-2, f"max_abs={err:.5f}")
    else:
        check("convgen_oc_chunk_accuracy", outs["y"].shape == (1, 192, 1, 1),
              "onnxruntime unavailable; shape only")
    check("convgen_oc_chunk_path", res.stats.get("conv_convgen", 0) == 1
          and any("lowered via xmnpu_convgen" in n for n in res.notes), str(res.stats))

    # GAP+Flatten+Gemm 1280->1000 head: full OC p7=2580480 -> stock OC chunks
    wg = (rng.standard_normal((1280, 1000)) * 0.03).astype(np.float32)
    bg = (rng.standard_normal((1000,)) * 0.05).astype(np.float32)
    mp = save_model(tmp, "gemm_oc_chunk", [
        helper.make_node("GlobalAveragePool", ["x"], ["g"]),
        helper.make_node("Flatten", ["g"], ["f"], axis=1),
        helper.make_node("Gemm", ["f", "w", "b"], ["y"], alpha=1.0, beta=1.0, transB=0),
    ], [("x", TensorProto.FLOAT, [1, 1280, 2, 2])],
        [("y", TensorProto.FLOAT, [1, 1000])], {"w": wg, "b": bg})
    x = rng.standard_normal((1, 1280, 2, 2)).astype(np.float32)
    res, comp, outs = run_lowered(mp, {"x": x})
    gy = x.mean(axis=(2, 3)) @ wg + bg
    err = maxabs(outs["y"], gy)
    check("gemm_oc_chunk_accuracy", err <= 2e-2, f"max_abs={err:.5f}")
    check("gemm_oc_chunk_path", res.stats.get("gemm_fused_conv", 0) >= 1
          and res.stats.get("conv_stock", 0) == 0
          and any("xmnpu_convgen.lower_gemm" in n for n in res.notes), str(res.stats))

    # ------------------------------------------- 6c) convSplitHW width-pad workaround
    # task-54: f16 K>=3 convs with OW>16 and OW%16!=0 are miscomputed by
    # stock convSplitHW (notes/xmnpu-conv-geometry.md).  Lowering must pad the
    # input width to align16(OW), run the conv on the physical width and slice
    # logical OW columns back, leaving no unsafe conv node in the plan.
    import xmnpu_conv_geometry as GEO
    wu = (rng.standard_normal((32, 32, 3, 3)) * 0.08).astype(np.float32)
    bu = (rng.standard_normal((32,)) * 0.05).astype(np.float32)
    mp = save_model(tmp, "conv_width_pad_unsafe", [
        helper.make_node("Conv", ["x", "w", "b"], ["y"], pads=[1, 1, 1, 1],
                         strides=[1, 1], group=1)],
        [("x", TensorProto.FLOAT, [1, 32, 8, 20])],
        [("y", TensorProto.FLOAT, [1, 32, 8, 20])], {"w": wu, "b": bu})
    xu = rng.standard_normal((1, 32, 8, 20)).astype(np.float32)
    res, comp, outs = run_lowered(mp, {"x": xu})
    if have_ort:
        err = maxabs(outs["y"], ort_run(mp, xu))
        check("conv_width_pad_accuracy", err <= 2e-2, f"max_abs={err:.5f}")
    else:
        check("conv_width_pad_accuracy", outs["y"].shape == (1, 32, 8, 20),
              "onnxruntime unavailable; shape only")
    unsafe_conv_nodes = []
    for line in comp["plan"].splitlines():
        if line.startswith("node ") and "convSplitHW" in line:
            geo, gerr = GEO.parse_conv_split_node_line(line)
            if gerr:
                unsafe_conv_nodes.append(gerr)
            else:
                gok, greason, _ = GEO.check_convsplit_geometry(
                    "f16", geo["H"], geo["W"], geo["C"], geo["OC"],
                    geo["KH"], geo["KW"], geo["pad"])
                if not gok:
                    unsafe_conv_nodes.append(greason)
    check("conv_width_pad_stats_and_guard",
          res.stats.get("conv_width_pad", 0) == 1
          and res.stats.get("conv_stock", 0) == 1
          and not unsafe_conv_nodes,
          f"stats={res.stats} unsafe={unsafe_conv_nodes[:2]}")
    # Small width K>=2 must be width-padded too: squeezenet11 conv21/conv24
    # (H13 W13 C64 OC256 K3 pads=1, OW=13) dumped Inf/NaN on device and
    # probe G2 failed while padded G3/G4 passed.  K5 OW=13 (pads=2) is
    # padded to align16(13)=16 and still computes exact logical columns.
    ws = (rng.standard_normal((16, 16, 5, 5)) * 0.06).astype(np.float32)
    bs = (rng.standard_normal((16,)) * 0.04).astype(np.float32)
    mps = save_model(tmp, "conv_width_pad_safe", [
        helper.make_node("Conv", ["x", "w", "b"], ["y"], pads=[2, 2, 2, 2],
                         strides=[1, 1], group=1)],
        [("x", TensorProto.FLOAT, [1, 16, 13, 13])],
        [("y", TensorProto.FLOAT, [1, 16, 13, 13])], {"w": ws, "b": bs})
    xs = rng.standard_normal((1, 16, 13, 13)).astype(np.float32)
    ress, comps, outss = run_lowered(mps, {"x": xs})
    errs = maxabs(outss["y"], ort_run(mps, xs)) if have_ort else 0.0
    check("conv_width_pad_small_k5_padded",
          ress.stats.get("conv_width_pad", 0) == 1
          and ress.stats.get("conv_stock", 0) == 1,
          str(ress.stats))
    if have_ort:
        check("conv_width_pad_small_k5_accuracy", errs <= 2e-2,
              f"max_abs={errs:.5f}")

    # graph compiler guards keep SystemExit; compile_model wraps as E_LOWERING
    _orig_cg = GC.compile_graph

    def _boom(_ir):
        raise SystemExit("simulated guard failure")

    GC.compile_graph = _boom
    try:
        try:
            XC.compile_model(MNIST, precision="f16", emit_plan=False)
            check("compile_systemexit_wrapped", False, "no exception")
        except XmnpuError as exc:
            check("compile_systemexit_wrapped",
                  exc.code == "E_LOWERING" and "simulated guard failure" in str(exc),
                  exc.format()[:160])
    finally:
        GC.compile_graph = _orig_cg

    # ---------------------------------------------------------------- 7) errors / E_LOWERING
    mp = save_model(tmp, "bad_transpose", [
        helper.make_node("Transpose", ["x"], ["y"], perm=[0, 2, 1, 3]),
    ], [("x", TensorProto.FLOAT, [1, 2, 3, 4])],
        [("y", TensorProto.FLOAT, [1, 3, 2, 4])], {})
    try:
        g = import_onnx(mp, fold_constants=True)
        L.lower_graph(g)
        check("lowering_error_raises", False)
    except XmnpuError as exc:
        check("lowering_error_raises", exc.code == "E_LOWERING"
              and any(d.op == "Transpose" for d in exc.diagnostics), exc.format()[:200])
    r = XC.compile_model(mp, precision="f16", lowering="p1")
    check("compile_lowering_unsupported", r.status == "lowering_unsupported"
          and r.report.get("lowering", {}).get("engine") == "p1"
          and r.report.get("lowering", {}).get("error", {}).get("code") == "E_LOWERING",
          str(r.report.get("lowering", {}))[:200])
    try:
        XC.compile_model(mp, precision="f16", lowering="p1", strict_lowering=True)
        check("compile_strict_lowering_raises", False)
    except XmnpuError as exc:
        check("compile_strict_lowering_raises", exc.code == "E_LOWERING")

    # ---------------------------------------------------------------- 8) compile_model P1 integration
    rm = XC.compile_model(MNIST, precision="f16", out_dir=os.path.join(tmp, "mnist_out"))
    check("compile_mnist_ok", rm.status == "ok" and rm.report["lowering"]["engine"] == "p1"
          and rm.report["precision"] == "f16" and rm.io_layout is not None
          and rm.plan_bytes > 0 and os.path.isfile(rm.plan_path), str(rm.status))
    check("compile_mnist_io_layout",
          rm.io_layout["inputs"]["Input3"]["logical_shape"] == [1, 1, 28, 28]
          and rm.io_layout["inputs"]["Input3"]["physical_shape"] == [1, 28, 28, 16]
          and rm.io_layout["outputs"]["Plus214_Output_0"]["logical_shape"] == [1, 10]
          and rm.io_layout["outputs"]["Plus214_Output_0"]["physical_shape"] == [1, 16])
    lres = L.lower_graph(import_onnx(MNIST, fold_constants=True), precision="f16")
    check("lowering_result_api", lres.legacy_ir["outputs"] == ["v_Plus214_Output_0"]
          and lres.stats["legacy_nodes"] == len(lres.legacy_ir["nodes"])
          and len(lres.legacy_ir["nodes"]) == len(rm.legacy_ir["nodes"])
          and lres.stats["legacy_inputs"] == len(lres.legacy_ir["inputs"])
          and lres.to_dict()["legacy_ir"]["node_count"] == len(lres.legacy_ir["nodes"])
          and lres.to_dict()["stats"]["emitted_nodes"] == len(lres.legacy_ir["nodes"])
          and rm.report["lowering"]["stats"]["legacy_nodes"] == lres.stats["legacy_nodes"]
          and len(rm.compiled["nodes"]) >= lres.stats["legacy_nodes"])
    # documented engine selection: precision=auto stays on the P0 compatibility path;
    # precision=f16 / lowering=p1 selects the P1 generic lowering (f16).
    bres = XC.compile_model(MNIST, precision="f16", lowering="auto")
    ares = XC.compile_model(MNIST, precision="auto")
    p0res = XC.compile_model(MNIST, precision="f16", lowering="p0")
    check("compile_auto_f16_uses_p1", bres.status == "ok"
          and bres.report["lowering"]["engine"] == "p1"
          and bres.report["precision"] == "f16"
          and ares.report.get("precision") == "auto"
          and ares.report["lowering"].get("engine") != "p1"
          and p0res.report["lowering"].get("engine") == "p0")

    # ---------------------------------------------------------------- 9) mnist golden (f16 vs ORT f32)
    z = np.load(GOLDEN, allow_pickle=False)
    gx = z["in::Input3"].astype(np.float32)
    gy = z["out::Plus214_Output_0"].astype(np.float32)
    res, comp, outs = run_lowered(MNIST, {"Input3": gx})
    out = outs["Plus214_Output_0"]
    err = maxabs(out, gy)
    check("mnist_golden_shape", out.shape == (1, 10), str(out.shape))
    check("mnist_golden_accuracy", err <= 2e-2, f"max_abs={err:.6f}")
    check("mnist_stats", res.stats["legacy_nodes"] == len(res.legacy_ir["nodes"])
          and len(comp["nodes"]) >= res.stats["legacy_nodes"]
          and res.stats.get("legacy_inputs") == len(res.legacy_ir["inputs"])
          and res.stats.get("legacy_inputs", 0) >= 1
          and res.stats.get("conv_stock", 0) + res.stats.get("conv_convgen", 0) >= 1,
          str(res.stats))

    # ---------------------------------------------------------------- 10) determinism across hash seeds
    shas = []
    for seed in ("0", "1", "12345"):
        bdir = os.path.join(tmp, "det_" + seed)
        env = dict(os.environ)
        env["PYTHONHASHSEED"] = seed
        rc = subprocess.run([PY, CLI, MNIST, "--precision", "f16", "--bundle-only",
                             "--bundle-dir", bdir], capture_output=True, text=True,
                            env=env, timeout=120)
        if rc.returncode != 0:
            check(f"determinism_seed_{seed}_rc", False, f"rc={rc.returncode} {rc.stderr[:200]}")
            break
        with open(os.path.join(bdir, "plan.xkg"), "rb") as fh:
            shas.append(hashlib.sha256(fh.read()).hexdigest())
    check("determinism_same_plan_sha", len(shas) == 3 and len(set(shas)) == 1, str(shas))
    if shas:
        m0 = json.load(open(os.path.join(tmp, "det_0", "manifest.json")))
        check("determinism_bundle_ok", m0["ok"] and m0["plan"]["sha256"] == shas[0]
              and json.load(open(os.path.join(tmp, "det_1", "manifest.json")))["plan"]["sha256"]
              == shas[0])

    # ---------------------------------------------------------------- 11) lowering CLI
    rc = subprocess.run([PY, os.path.join(HERE, "xmnpu_lowering.py"), MNIST],
                        capture_output=True, text=True, timeout=120)
    doc = None
    try:
        doc = json.loads(rc.stdout)
    except Exception:
        pass
    check("lowering_cli", rc.returncode == 0 and bool(doc)
          and doc["io_layout"]["inputs"]["Input3"]["physical_shape"] == [1, 28, 28, 16]
          and doc["legacy_ir"]["node_count"] >= 1
          and doc.get("diagnostics") == []
          and sum(doc["legacy_ir"].get("op_counts", {}).values()) == doc["legacy_ir"]["node_count"],
          rc.stderr[:200])

    # ---------------------------------------------------------------- 12) introspection / diagnostics
    ops_tbl = L.lowering_ops()
    check("lowering_ops_table",
          len(ops_tbl) >= 23 and L.lowering_supported_ops() == sorted(ops_tbl)
          and all("category" in v and "strategy" in v for v in ops_tbl.values())
          and {"Conv", "MatMul", "Gemm", "MaxPool", "AveragePool", "GlobalAveragePool",
               "BatchNormalization", "Transpose", "Concat", "Clip", "LeakyRelu"} <= set(ops_tbl),
          str(len(ops_tbl)))

    sm_path = os.path.join(tmp, "softmax_small.onnx")
    sm_node = helper.make_node("Transpose", ["x"], ["y"], perm=[0, 2, 1, 3])
    sm_model = helper.make_model(
        helper.make_graph([sm_node], "sm",
                          [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2, 3, 4])],
                          [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3, 2, 4])]),
        opset_imports=[helper.make_opsetid("", 13)])
    sm_model.ir_version = 7
    onnx.save(sm_model, sm_path)
    sm_graph = import_onnx(sm_model)
    probe_bad = L.probe_lowering(sm_graph)
    check("probe_lowering_unsupported",
          probe_bad["supported"] is False
          and probe_bad["engine"] == "p1"
          and probe_bad["unsupported_ops"] == ["Transpose"]
          and probe_bad["error"]["code"] == "E_LOWERING"
          and len(probe_bad["diagnostics"]) >= 1
          and probe_bad["ir_op_counts"] == {"Transpose": 1}
          and len(probe_bad["unsupported_nodes"]) == 1,
          str(probe_bad.get("error")))

    gmn = import_onnx(MNIST)
    probe_ok = L.probe_lowering(gmn)
    check("probe_lowering_supported",
          probe_ok["supported"] is True
          and probe_ok["legacy_ir_node_count"] == sum(probe_ok["legacy_op_counts"].values())
          and probe_ok["legacy_ir_node_count"] >= 1
          and "conv_stock" in probe_ok["stats"],
          str(probe_ok.get("error")))
    dd = L.lower_graph(gmn).to_dict()
    check("result_to_dict_diag_opcounts",
          dd["diagnostics"] == []
          and sum(dd["legacy_ir"]["op_counts"].values()) == dd["legacy_ir"]["node_count"])

    r_an = XC.compile_model(MNIST, precision="f16", analyze_only=True)
    check("analyze_only_probe_supported",
          r_an.status == "analyze_only"
          and r_an.report["lowering"]["supported"] is True
          and r_an.report["lowering"]["legacy_ir_node_count"] >= 1
          and r_an.report["lowering"]["legacy_op_counts"],
          str(r_an.report.get("lowering", {}).get("error")))
    r_an2 = XC.compile_model(sm_path, precision="f16", analyze_only=True)
    check("analyze_only_probe_unsupported",
          r_an2.status == "analyze_only"
          and r_an2.report["lowering"]["supported"] is False
          and r_an2.report["lowering"]["unsupported_ops"] == ["Transpose"],
          str(r_an2.report.get("lowering", {}).get("error")))
    r_bad = XC.compile_model(sm_path, precision="f16", strict_lowering=False)
    check("lowering_unsupported_report_nodes",
          r_bad.status == "lowering_unsupported"
          and r_bad.report["lowering"]["supported"] is False
          and r_bad.report["lowering"]["unsupported_ops"] == ["Transpose"]
          and len(r_bad.report["lowering"]["unsupported_nodes"]) == 1
          and r_bad.report["lowering"]["error"]["code"] == "E_LOWERING",
          str(r_bad.report.get("lowering")))
    r_ok = XC.compile_model(MNIST, precision="f16")
    check("lowering_supported_report_ops",
          r_ok.status == "ok"
          and "ir_ops" in r_ok.report["lowering"]
          and "legacy_ops" in r_ok.report["lowering"]
          and r_ok.report["lowering"]["supported"] is True,
          str(r_ok.report.get("lowering", {}).get("supported")))

    # ---------------------------------------------------------------- 13) B1 ops
    # Softmax (rank-2 NC, last axis)
    mp = save_model(tmp, "softmax2", [
        helper.make_node("Softmax", ["x"], ["y"], axis=1),
    ], [("x", TensorProto.FLOAT, [2, 8])], [("y", TensorProto.FLOAT, [2, 8])], {})
    x = rng.standard_normal((2, 8)).astype(np.float32) * 2.0
    res, _c, outs = run_lowered(mp, {"x": x})
    ex = np.exp(x - x.max(axis=1, keepdims=True))
    ref = ex / ex.sum(axis=1, keepdims=True)
    err = maxabs(outs["y"], ref)
    check("softmax_r2_accuracy", err <= 2e-2, f"max_abs={err:.6g}")
    check("softmax_r2_stats", res.stats.get("softmax_ops") == 1, str(res.stats))

    # Softmax rank-4 NCHW channel axis=1 (physical NLC returns per-pixel C)
    mp = save_model(tmp, "softmax4", [
        helper.make_node("Softmax", ["x"], ["y"], axis=1),
    ], [("x", TensorProto.FLOAT, [2, 7, 3, 4])], [("y", TensorProto.FLOAT, [2, 7, 3, 4])], {})
    x4 = rng.standard_normal((2, 7, 3, 4)).astype(np.float32) * 1.5
    res, _c, outs = run_lowered(mp, {"x": x4})
    xf = x4.astype(np.float64)
    ex = np.exp(xf - xf.max(axis=1, keepdims=True))
    ref = ex / ex.sum(axis=1, keepdims=True)
    err = maxabs(outs["y"], ref)
    check("softmax_r4_accuracy", err <= 2e-2, f"max_abs={err:.6g}")
    check("softmax_r4_stats",
          res.stats.get("softmax_ops") == 1 and outs["y"].shape == (2, 7, 3, 4),
          f"stats={res.stats} shape={outs['y'].shape}")
    # negative axis -3 resolves to channel axis=1
    mp_neg = save_model(tmp, "softmax4_negaxis", [
        helper.make_node("Softmax", ["x"], ["y"], axis=-3),
    ], [("x", TensorProto.FLOAT, [1, 5, 2, 2])], [("y", TensorProto.FLOAT, [1, 5, 2, 2])], {})
    x4n = rng.standard_normal((1, 5, 2, 2)).astype(np.float32)
    res, _c, outs = run_lowered(mp_neg, {"x": x4n})
    xf = x4n.astype(np.float64)
    ex = np.exp(xf - xf.max(axis=1, keepdims=True))
    ref = ex / ex.sum(axis=1, keepdims=True)
    check("softmax_r4_negaxis_accuracy", maxabs(outs["y"], ref) <= 2e-2,
          f"max_abs={maxabs(outs['y'], ref):.6g}")
    # non-channel rank-4 axis remains a controlled E_LOWERING
    mp_bad = save_model(tmp, "softmax4_axis3", [
        helper.make_node("Softmax", ["x"], ["y"], axis=3),
    ], [("x", TensorProto.FLOAT, [1, 4, 2, 2])], [("y", TensorProto.FLOAT, [1, 4, 2, 2])], {})
    try:
        run_lowered(mp_bad, {"x": rng.standard_normal((1, 4, 2, 2)).astype(np.float32)})
        check("softmax_r4_axis3_rejected", False)
    except XmnpuError as exc:
        check("softmax_r4_axis3_rejected",
              exc.code == "E_LOWERING" and "axis=1" in str(exc),
              exc.format()[:200])
    # NHWC-flagged input from the layout heuristic must not be silently read as NCHW
    mp_nhwc = save_model(tmp, "softmax4_nhwc_flag", [
        helper.make_node("Transpose", ["x"], ["t"], perm=[0, 3, 1, 2]),
        helper.make_node("Softmax", ["x"], ["y"], axis=1),
    ], [("x", TensorProto.FLOAT, [1, 8, 8, 8])],
        [("y", TensorProto.FLOAT, [1, 8, 8, 8])], {})
    try:
        run_lowered(mp_nhwc, {"x": rng.standard_normal((1, 8, 8, 8)).astype(np.float32)})
        check("softmax_r4_nhwc_flag_rejected", False)
    except XmnpuError as exc:
        check("softmax_r4_nhwc_flag_rejected",
              exc.code == "E_LOWERING" and "NHWC logical input" in str(exc),
              exc.format()[:200])

    # NHWC logical rank-4 output of a transpose: last-axis (C) softmax must
    # use the packed N*H*W rows/Cp buffer and ignore padded channels.
    mp_nhwc_ok = save_model(tmp, "softmax4_nhwc_ok", [
        helper.make_node("Transpose", ["x"], ["t"], perm=[0, 2, 3, 1]),
        helper.make_node("Softmax", ["t"], ["y"], axis=3),
    ], [("x", TensorProto.FLOAT, [1, 5, 2, 3])],
        [("y", TensorProto.FLOAT, [1, 2, 3, 5])], {})
    x4h = rng.standard_normal((1, 5, 2, 3)).astype(np.float32)
    res, _c, outs = run_lowered(mp_nhwc_ok, {"x": x4h})
    t_ref = np.transpose(x4h, (0, 2, 3, 1)).astype(np.float64)
    ex = np.exp(t_ref - t_ref.max(axis=-1, keepdims=True))
    ref = (ex / ex.sum(axis=-1, keepdims=True)).astype(np.float32)
    err = maxabs(outs["y"], ref)
    check("softmax_r4_nhwc_accuracy", err <= 2e-2, f"max_abs={err:.6g}")
    check("softmax_r4_nhwc_stats",
          res.stats.get("softmax_ops") == 1 and outs["y"].shape == (1, 2, 3, 5),
          f"stats={res.stats} shape={outs['y'].shape}")
    # axis=-1 is equivalent for NHWC; C=13 exercises padded channels (Cp=16).
    mp_nhwc_neg = save_model(tmp, "softmax4_nhwc_negaxis", [
        helper.make_node("Transpose", ["x"], ["t"], perm=[0, 2, 3, 1]),
        helper.make_node("Softmax", ["t"], ["y"], axis=-1),
    ], [("x", TensorProto.FLOAT, [2, 13, 2, 2])],
        [("y", TensorProto.FLOAT, [2, 2, 2, 13])], {})
    x4h2 = rng.standard_normal((2, 13, 2, 2)).astype(np.float32)
    res, _c, outs = run_lowered(mp_nhwc_neg, {"x": x4h2})
    t_ref = np.transpose(x4h2, (0, 2, 3, 1)).astype(np.float64)
    ex = np.exp(t_ref - t_ref.max(axis=-1, keepdims=True))
    ref = (ex / ex.sum(axis=-1, keepdims=True)).astype(np.float32)
    check("softmax_r4_nhwc_negaxis_accuracy", maxabs(outs["y"], ref) <= 2e-2,
          f"max_abs={maxabs(outs['y'], ref):.6g}")
    # Empty tensors must be a structured E_LOWERING, not a divide-by-zero.
    for tag, shape in (("rows", [0, 4]), ("cols", [2, 0])):
        mp_empty = save_model(tmp, f"softmax_zero_{tag}", [
            helper.make_node("Softmax", ["x"], ["y"], axis=1),
        ], [("x", TensorProto.FLOAT, shape)], [("y", TensorProto.FLOAT, shape)], {})
        try:
            run_lowered(mp_empty, {"x": np.zeros(shape, dtype=np.float32)})
            check(f"softmax_zero_{tag}_rejected", False)
        except XmnpuError as exc:
            check(f"softmax_zero_{tag}_rejected",
                  exc.code == "E_LOWERING" and "empty tensor" in str(exc),
                  exc.format()[:200])

    # Exp (rank-2)
    mp = save_model(tmp, "exp2", [
        helper.make_node("Exp", ["x"], ["y"]),
    ], [("x", TensorProto.FLOAT, [1, 8])], [("y", TensorProto.FLOAT, [1, 8])], {})
    x = rng.uniform(-1.0, 1.0, (1, 8)).astype(np.float32)
    res, _c, outs = run_lowered(mp, {"x": x})
    err = maxabs(outs["y"], np.exp(x))
    check("exp_r2_accuracy", err <= 2e-2, f"max_abs={err:.6g}")
    check("exp_r2_stats", res.stats.get("exp_ops") == 1 and res.stats.get("tile_ops", 0) >= 1)

    # ReduceMean spatial [2,3] keepdims=1
    mp = save_model(tmp, "rmean", [
        helper.make_node("ReduceMean", ["x"], ["y"], axes=[2, 3], keepdims=1),
    ], [("x", TensorProto.FLOAT, [1, 3, 6, 6])], [("y", TensorProto.FLOAT, [1, 3, 1, 1])],
        {})
    x = rng.standard_normal((1, 3, 6, 6)).astype(np.float32)
    res, _c, outs = run_lowered(mp, {"x": x})
    err = maxabs(outs["y"], x.mean(axis=(2, 3), keepdims=True))
    check("reduce_mean_accuracy", err <= 2e-2, f"max_abs={err:.6g}")
    check("reduce_mean_stats", res.stats.get("reduce_ops") == 1, str(res.stats))

    # ReduceSum spatial [2,3] keepdims=0 (opset-13 axes input)
    mp = save_model(tmp, "rsum_spatial", [
        helper.make_node("ReduceSum", ["x", "axes"], ["y"], keepdims=0),
    ], [("x", TensorProto.FLOAT, [1, 3, 6, 5])], [("y", TensorProto.FLOAT, [1, 3])],
        {"axes": np.array([2, 3], dtype=np.int64)})
    x = rng.uniform(-1.0, 1.0, (1, 3, 6, 5)).astype(np.float32)
    res, _c, outs = run_lowered(mp, {"x": x})
    err = maxabs(outs["y"], x.sum(axis=(2, 3)))
    check("reduce_sum_accuracy", err <= 2e-2, f"max_abs={err:.6g}")
    check("reduce_sum_stats", res.stats.get("reduce_ops") == 1, str(res.stats))

    # ReduceMax/Min spatial [2,3] keepdims=1; all-negative data catches a
    # padded-zero leak (outputs must never be clamped to zero).
    xneg = (-rng.uniform(0.5, 4.0, (1, 3, 4, 5))).astype(np.float32)
    for rop, ref in (("ReduceMax", xneg.max(axis=(2, 3), keepdims=True)),
                     ("ReduceMin", xneg.min(axis=(2, 3), keepdims=True))):
        mp = save_model(tmp, rop.lower() + "_neg", [
            helper.make_node(rop, ["x"], ["y"], axes=[2, 3], keepdims=1),
        ], [("x", TensorProto.FLOAT, [1, 3, 4, 5])],
            [("y", TensorProto.FLOAT, [1, 3, 1, 1])], {})
        res, _c, outs = run_lowered(mp, {"x": xneg})
        err = maxabs(outs["y"], ref)
        check(rop.lower() + "_accuracy", err <= 1e-3, f"max_abs={err:.6g}")
        check(rop.lower() + "_stats", res.stats.get("reduce_ops") == 1, str(res.stats))

    # Single-axis W ReduceMean keepdims=1 (outer=N*H, D=W, inner=Cp)
    mp = save_model(tmp, "rmean_w", [
        helper.make_node("ReduceMean", ["x"], ["y"], axes=[-1], keepdims=1),
    ], [("x", TensorProto.FLOAT, [1, 3, 4, 5])],
        [("y", TensorProto.FLOAT, [1, 3, 4, 1])], {})
    x = rng.uniform(-1.0, 1.0, (1, 3, 4, 5)).astype(np.float32)
    res, _c, outs = run_lowered(mp, {"x": x})
    err = maxabs(outs["y"], x.mean(axis=3, keepdims=True))
    check("reduce_mean_w_accuracy", err <= 1e-2, f"max_abs={err:.6g}")
    check("reduce_mean_w_stats", res.stats.get("reduce_ops") == 1, str(res.stats))

    # Single-axis H ReduceSum keepdims=1 (outer=N, D=H, inner=W*Cp)
    mp = save_model(tmp, "rsum_h", [
        helper.make_node("ReduceSum", ["x", "axes"], ["y"], keepdims=1),
    ], [("x", TensorProto.FLOAT, [1, 3, 4, 5])],
        [("y", TensorProto.FLOAT, [1, 3, 1, 5])],
        {"axes": np.array([2], dtype=np.int64)})
    res, _c, outs = run_lowered(mp, {"x": x})
    err = maxabs(outs["y"], x.sum(axis=2, keepdims=True))
    check("reduce_sum_h_accuracy", err <= 2e-2, f"max_abs={err:.6g}")
    check("reduce_sum_h_stats", res.stats.get("reduce_ops") == 1, str(res.stats))

    # Empty axes + noop_with_empty_axes=1 -> identity view, no reduce kernel
    mp = save_model(tmp, "rsum_noop", [
        helper.make_node("ReduceSum", ["x", "axes"], ["y"], keepdims=1,
                         noop_with_empty_axes=1),
    ], [("x", TensorProto.FLOAT, [1, 3, 4, 5])],
        [("y", TensorProto.FLOAT, [1, 3, 4, 5])],
        {"axes": np.array([], dtype=np.int64)})
    res, _c, outs = run_lowered(mp, {"x": x})
    err = maxabs(outs["y"], x)
    check("reduce_noop_identity", err <= 2e-3
          and res.stats.get("reduce_noop") == 1
          and res.stats.get("reduce_ops", 0) == 0,
          f"max_abs={err:.6g} stats={res.stats}")

    # Unsupported reductions raise clear lowering diagnostics
    mp = save_model(tmp, "rmean_axes", [
        helper.make_node("ReduceMean", ["x"], ["y"], axes=[1, 2], keepdims=1),
    ], [("x", TensorProto.FLOAT, [1, 2, 3, 4])],
        [("y", TensorProto.FLOAT, [1, 1, 1, 4])], {})
    pb = L.probe_lowering(import_onnx(mp))
    check("reduce_axes_diag", pb["supported"] is False
          and pb["error"]["code"] == "E_LOWERING"
          and "unsupported axes" in pb["error"]["message"], str(pb.get("error")))
    mp = save_model(tmp, "rmax_w_nk", [
        helper.make_node("ReduceMax", ["x"], ["y"], axes=[3], keepdims=0),
    ], [("x", TensorProto.FLOAT, [1, 2, 3, 4])],
        [("y", TensorProto.FLOAT, [1, 2, 3])], {})
    pb = L.probe_lowering(import_onnx(mp))
    check("reduce_single_nokeep_diag", pb["supported"] is False
          and pb["error"]["code"] == "E_LOWERING"
          and "keepdims=1" in pb["error"]["message"], str(pb.get("error")))
    # ReduceProd spatial [2,3] keepdims=1 (f32 pairwise product)
    mp = save_model(tmp, "rprod_spatial", [
        helper.make_node("ReduceProd", ["x"], ["y"], axes=[2, 3], keepdims=1),
    ], [("x", TensorProto.FLOAT, [1, 2, 3, 4])],
        [("y", TensorProto.FLOAT, [1, 2, 1, 1])], {})
    x = rng.uniform(0.7, 1.3, (1, 2, 3, 4)).astype(np.float32)
    res, _c, outs = run_lowered(mp, {"x": x})
    ref = np.prod(x.astype(np.float32), axis=(2, 3), keepdims=True)
    err = maxabs(outs["y"], ref)
    check("reduce_prod_accuracy", err <= 2e-2, f"max_abs={err:.6g}")
    check("reduce_prod_stats", res.stats.get("reduce_ops") == 1, str(res.stats))

    # ReduceProd single-axis W keepdims=1 (negative values, D=5, inner=Cp)
    mp = save_model(tmp, "rprod_w", [
        helper.make_node("ReduceProd", ["x"], ["y"], axes=[3], keepdims=1),
    ], [("x", TensorProto.FLOAT, [1, 2, 3, 5])],
        [("y", TensorProto.FLOAT, [1, 2, 3, 1])], {})
    x = rng.uniform(-1.2, -0.5, (1, 2, 3, 5)).astype(np.float32)
    res, _c, outs = run_lowered(mp, {"x": x})
    ref = np.prod(x.astype(np.float32), axis=3, keepdims=True)
    err = maxabs(outs["y"], ref)
    check("reduce_prod_w_accuracy", err <= 2e-2, f"max_abs={err:.6g}")
    check("reduce_prod_w_stats", res.stats.get("reduce_ops") == 1, str(res.stats))

    # rank-3 NLC ReduceSum over L axis (axis 1) keepdims=1, and ReduceMean
    # over axis -2 keepdims=0 (output rank-2 NC)
    x3 = rng.standard_normal((2, 5, 3)).astype(np.float32)
    mp = save_model(tmp, "rsum_nlc_axis1", [
        helper.make_node("ReduceSum", ["x", "axes"], ["y"], keepdims=1),
    ], [("x", TensorProto.FLOAT, [2, 5, 3])],
        [("y", TensorProto.FLOAT, [2, 1, 3])],
        {"axes": np.array([1], dtype=np.int64)})
    res, _c, outs = run_lowered(mp, {"x": x3})
    err = maxabs(outs["y"], x3.sum(axis=1, keepdims=True))
    check("reduce_sum_nlc_axis1_accuracy", err <= 2e-2, f"max_abs={err:.6g}")
    check("reduce_sum_nlc_axis1_stats", res.stats.get("reduce_ops") == 1
          and res.stats.get("reduce_noop", 0) == 0, str(res.stats))

    mp = save_model(tmp, "rmean_nlc_nokeep", [
        helper.make_node("ReduceMean", ["x"], ["y"], axes=[-2], keepdims=0),
    ], [("x", TensorProto.FLOAT, [2, 5, 3])],
        [("y", TensorProto.FLOAT, [2, 3])], {})
    res, _c, outs = run_lowered(mp, {"x": x3})
    err = maxabs(outs["y"], x3.mean(axis=1))
    check("reduce_mean_nlc_axis1_nokeep_accuracy", err <= 2e-2,
          f"max_abs={err:.6g}")
    check("reduce_mean_nlc_axis1_nokeep_stats", res.stats.get("reduce_ops") == 1,
          str(res.stats))

    mp = save_model(tmp, "rsum_nlc_noop", [
        helper.make_node("ReduceSum", ["x", "axes"], ["y"], keepdims=1,
                         noop_with_empty_axes=1),
    ], [("x", TensorProto.FLOAT, [2, 5, 3])],
        [("y", TensorProto.FLOAT, [2, 5, 3])],
        {"axes": np.array([], dtype=np.int64)})
    res, _c, outs = run_lowered(mp, {"x": x3})
    err = maxabs(outs["y"], x3)
    check("reduce_sum_nlc_noop_identity", err <= 2e-3
          and res.stats.get("reduce_noop") == 1
          and res.stats.get("reduce_ops", 0) == 0,
          f"max_abs={err:.6g} stats={res.stats}")

    mp = save_model(tmp, "rsum_nlc_empty_reject", [
        helper.make_node("ReduceSum", ["x", "axes"], ["y"], keepdims=1),
    ], [("x", TensorProto.FLOAT, [2, 5, 3])],
        [("y", TensorProto.FLOAT, [1, 1, 1])],
        {"axes": np.array([], dtype=np.int64)})
    pb = L.probe_lowering(import_onnx(mp))
    check("reduce_nlc_empty_axes_diag", pb["supported"] is False
          and pb["error"]["code"] == "E_LOWERING",
          str(pb.get("error")))

    # Batch-axis reductions: rank-4 {0}, {0,2}, {0,2,3} keepdims=1
    xb = rng.uniform(0.5, 1.5, (2, 3, 2, 2)).astype(np.float32)
    mp = save_model(tmp, "rmean_batch", [
        helper.make_node("ReduceMean", ["x"], ["y"], axes=[0], keepdims=1),
    ], [("x", TensorProto.FLOAT, [2, 3, 2, 2])],
        [("y", TensorProto.FLOAT, [1, 3, 2, 2])], {})
    res, _c, outs = run_lowered(mp, {"x": xb})
    err = maxabs(outs["y"], xb.mean(axis=0, keepdims=True))
    check("reduce_mean_batch_accuracy", err <= 2e-2, f"max_abs={err:.6g}")
    check("reduce_mean_batch_stats", res.stats.get("reduce_ops") == 1, str(res.stats))

    mp = save_model(tmp, "rsum_batch_h", [
        helper.make_node("ReduceSum", ["x", "axes"], ["y"], keepdims=1),
    ], [("x", TensorProto.FLOAT, [2, 3, 2, 2])],
        [("y", TensorProto.FLOAT, [1, 3, 1, 2])],
        {"axes": np.array([0, 2], dtype=np.int64)})
    res, _c, outs = run_lowered(mp, {"x": xb})
    err = maxabs(outs["y"], xb.sum(axis=(0, 2), keepdims=True))
    check("reduce_sum_batch_h_accuracy", err <= 2e-2, f"max_abs={err:.6g}")
    check("reduce_sum_batch_h_stats", res.stats.get("reduce_ops") == 1, str(res.stats))

    mp = save_model(tmp, "rprod_batch_hw", [
        helper.make_node("ReduceProd", ["x"], ["y"], axes=[0, 2, 3], keepdims=1),
    ], [("x", TensorProto.FLOAT, [2, 3, 2, 2])],
        [("y", TensorProto.FLOAT, [1, 3, 1, 1])], {})
    res, _c, outs = run_lowered(mp, {"x": xb})
    ref = np.prod(xb.astype(np.float32), axis=(0, 2, 3), keepdims=True)
    err = maxabs(outs["y"], ref)
    check("reduce_prod_batch_hw_accuracy", err <= 2e-2, f"max_abs={err:.6g}")
    check("reduce_prod_batch_hw_stats", res.stats.get("reduce_ops") == 1, str(res.stats))

    # rank-3 NLC batch axis 0 (keepdims 0/1) and {0,1} keepdims=1
    xn3 = (-rng.uniform(0.5, 2.0, (2, 5, 3))).astype(np.float32)
    mp = save_model(tmp, "rmax_nlc_batch", [
        helper.make_node("ReduceMax", ["x"], ["y"], axes=[0], keepdims=1),
    ], [("x", TensorProto.FLOAT, [2, 5, 3])],
        [("y", TensorProto.FLOAT, [1, 5, 3])], {})
    res, _c, outs = run_lowered(mp, {"x": xn3})
    err = maxabs(outs["y"], xn3.max(axis=0, keepdims=True))
    check("reduce_max_nlc_batch_accuracy", err <= 1e-3, f"max_abs={err:.6g}")
    check("reduce_max_nlc_batch_stats", res.stats.get("reduce_ops") == 1, str(res.stats))

    mp = save_model(tmp, "rmean_nlc_batch_nokeep", [
        helper.make_node("ReduceMean", ["x"], ["y"], axes=[0], keepdims=0),
    ], [("x", TensorProto.FLOAT, [2, 5, 3])],
        [("y", TensorProto.FLOAT, [5, 3])], {})
    res, _c, outs = run_lowered(mp, {"x": x3})
    err = maxabs(outs["y"], x3.mean(axis=0))
    check("reduce_mean_nlc_batch_nokeep_accuracy", err <= 2e-2, f"max_abs={err:.6g}")
    check("reduce_mean_nlc_batch_nokeep_stats", res.stats.get("reduce_ops") == 1, str(res.stats))

    mp = save_model(tmp, "rsum_nlc_batch_l", [
        helper.make_node("ReduceSum", ["x", "axes"], ["y"], keepdims=1),
    ], [("x", TensorProto.FLOAT, [2, 5, 3])],
        [("y", TensorProto.FLOAT, [1, 1, 3])],
        {"axes": np.array([0, 1], dtype=np.int64)})
    res, _c, outs = run_lowered(mp, {"x": x3})
    err = maxabs(outs["y"], x3.sum(axis=(0, 1), keepdims=True))
    check("reduce_sum_nlc_batch_l_accuracy", err <= 2e-2, f"max_abs={err:.6g}")
    check("reduce_sum_nlc_batch_l_stats", res.stats.get("reduce_ops") == 1, str(res.stats))

    # rank-2 NC batch axis 0 keepdims=1
    x2 = rng.uniform(-1.0, 1.0, (4, 3)).astype(np.float32)
    mp = save_model(tmp, "rmean_nc_batch", [
        helper.make_node("ReduceMean", ["x"], ["y"], axes=[0], keepdims=1),
    ], [("x", TensorProto.FLOAT, [4, 3])],
        [("y", TensorProto.FLOAT, [1, 3])], {})
    res, _c, outs = run_lowered(mp, {"x": x2})
    err = maxabs(outs["y"], x2.mean(axis=0, keepdims=True))
    check("reduce_mean_nc_batch_accuracy", err <= 2e-2, f"max_abs={err:.6g}")
    check("reduce_mean_nc_batch_stats", res.stats.get("reduce_ops") == 1, str(res.stats))

    # Remaining unsupported batch/channel combinations raise clear diagnostics
    mp = save_model(tmp, "rmax_nlc_axis02", [
        helper.make_node("ReduceMax", ["x"], ["y"], axes=[0, 2], keepdims=1),
    ], [("x", TensorProto.FLOAT, [2, 5, 3])],
        [("y", TensorProto.FLOAT, [1, 5, 1])], {})
    pb = L.probe_lowering(import_onnx(mp))
    check("reduce_nlc_axis02_diag", pb["supported"] is False
          and pb["error"]["code"] == "E_LOWERING"
          and "unsupported rank-3 axes" in pb["error"]["message"], str(pb.get("error")))

    mp = save_model(tmp, "rmean_batch_nokeep", [
        helper.make_node("ReduceMean", ["x"], ["y"], axes=[0], keepdims=0),
    ], [("x", TensorProto.FLOAT, [2, 3, 2, 2])],
        [("y", TensorProto.FLOAT, [3, 2, 2])], {})
    pb = L.probe_lowering(import_onnx(mp))
    check("reduce_batch_nokeep_diag", pb["supported"] is False
          and pb["error"]["code"] == "E_LOWERING"
          and "keepdims=1" in pb["error"]["message"], str(pb.get("error")))

    # Channel-axis rank-2 ReduceMean keepdims=1 is now supported (P1 LayerNorm lowering).
    mp = save_model(tmp, "rmean_nc_channel", [
        helper.make_node("ReduceMean", ["x"], ["y"], axes=[1], keepdims=1),
    ], [("x", TensorProto.FLOAT, [4, 3])],
        [("y", TensorProto.FLOAT, [4, 1])], {})
    xnc = rng.standard_normal((4, 3)).astype(np.float16).astype(np.float32)
    res_nc, _c, outs_nc = run_lowered(mp, {"x": xnc})
    err_nc = maxabs(outs_nc["y"], xnc.mean(axis=1, keepdims=True))
    check("reduce_nc_channel_supported", err_nc <= 2e-3 and outs_nc["y"].shape == (4, 1),
          f"max_abs={err_nc:.6g} shape={outs_nc['y'].shape}")

    mp = save_model(tmp, "rh_inner_limit", [
        helper.make_node("ReduceMax", ["x"], ["y"], axes=[2], keepdims=1),
    ], [("x", TensorProto.FLOAT, [1, 1024, 2, 64])],
        [("y", TensorProto.FLOAT, [1, 1024, 1, 64])], {})
    pb = L.probe_lowering(import_onnx(mp))
    check("reduce_inner_limit_diag", pb["supported"] is False
          and pb["error"]["code"] == "E_LOWERING"
          and "MAX_DIM" in pb["error"]["message"], str(pb.get("error")))

    mp = save_model(tmp, "rmean_batch_inner_limit", [
        helper.make_node("ReduceMean", ["x"], ["y"], axes=[0], keepdims=1),
    ], [("x", TensorProto.FLOAT, [2, 1, 256, 65])],
        [("y", TensorProto.FLOAT, [1, 1, 256, 65])], {})
    pb = L.probe_lowering(import_onnx(mp))
    check("reduce_batch_inner_limit_diag", pb["supported"] is False
          and pb["error"]["code"] == "E_LOWERING"
          and "MAX_DIM" in pb["error"]["message"], str(pb.get("error")))

    # Split channel axis (uneven [3,5])
    mp = save_model(tmp, "split_ch", [
        helper.make_node("Split", ["x", "s"], ["y0", "y1"], axis=1),
    ], [("x", TensorProto.FLOAT, [1, 8, 3, 3])],
        [("y0", TensorProto.FLOAT, [1, 3, 3, 3]), ("y1", TensorProto.FLOAT, [1, 5, 3, 3])],
        {"s": np.array([3, 5], dtype=np.int64)})
    x = rng.standard_normal((1, 8, 3, 3)).astype(np.float32)
    res, _c, outs = run_lowered(mp, {"x": x})
    e0 = maxabs(outs["y0"], x[:, :3])
    e1 = maxabs(outs["y1"], x[:, 3:])
    check("split_ch_accuracy", max(e0, e1) <= 1e-3, f"max_abs={e0:.6g},{e1:.6g}")
    check("split_ch_stats", res.stats.get("split_ops") == 1, str(res.stats))

    # Slice single axis (channel step=1)
    mp = save_model(tmp, "slice_ch", [
        helper.make_node("Slice", ["x", "st", "en", "ax", "sp"], ["y"]),
    ], [("x", TensorProto.FLOAT, [1, 8, 3, 3])], [("y", TensorProto.FLOAT, [1, 5, 3, 3])],
        {"st": np.array([2], dtype=np.int64), "en": np.array([7], dtype=np.int64),
         "ax": np.array([1], dtype=np.int64), "sp": np.array([1], dtype=np.int64)})
    x = rng.standard_normal((1, 8, 3, 3)).astype(np.float32)
    res, _c, outs = run_lowered(mp, {"x": x})
    err = maxabs(outs["y"], x[:, 2:7])
    check("slice_ch_accuracy", err <= 1e-3, f"max_abs={err:.6g}")
    check("slice_ch_stats", res.stats.get("slice_ops") == 1, str(res.stats))

    # Concat channel axis
    mp = save_model(tmp, "concat_ch", [
        helper.make_node("Concat", ["a", "b"], ["y"], axis=1),
    ], [("a", TensorProto.FLOAT, [1, 3, 3, 3]), ("b", TensorProto.FLOAT, [1, 5, 3, 3])],
        [("y", TensorProto.FLOAT, [1, 8, 3, 3])], {})
    a = rng.standard_normal((1, 3, 3, 3)).astype(np.float32)
    b = rng.standard_normal((1, 5, 3, 3)).astype(np.float32)
    res, _c, outs = run_lowered(mp, {"a": a, "b": b})
    err = maxabs(outs["y"], np.concatenate([a, b], axis=1))
    check("concat_ch_accuracy", err <= 1e-3, f"max_abs={err:.6g}")

    # Slice single axis: batch / height / width (multi-channel, Cp=16)
    x = rng.standard_normal((2, 3, 4, 6)).astype(np.float32)
    for tag, axis, st, en in (
            ("slice_n", 0, 1, 2), ("slice_h", 2, 1, 3), ("slice_w", 3, 1, 5)):
        oshp = list(x.shape)
        oshp[axis] = en - st
        mp = save_model(tmp, tag, [
            helper.make_node("Slice", ["x", "st", "en", "ax", "sp"], ["y"]),
        ], [("x", TensorProto.FLOAT, list(x.shape))], [("y", TensorProto.FLOAT, oshp)],
            {"st": np.array([st], dtype=np.int64), "en": np.array([en], dtype=np.int64),
             "ax": np.array([axis], dtype=np.int64), "sp": np.array([1], dtype=np.int64)})
        res, _c, outs = run_lowered(mp, {"x": x})
        sl = [slice(None)] * 4
        sl[axis] = slice(st, en)
        err = maxabs(outs["y"], x[tuple(sl)])
        check(f"{tag}_accuracy", err <= 1e-3, f"max_abs={err:.6g}")
        check(f"{tag}_stats", res.stats.get("slice_ops") == 1, str(res.stats))

    # Slice positive steps on non-channel axes: rank-4 N/H/W, rank-3 N/L, rank-2 N
    xs4 = rng.standard_normal((3, 3, 5, 6)).astype(np.float32)
    xs3 = rng.standard_normal((2, 5, 3)).astype(np.float32)
    xs2 = rng.standard_normal((5, 3)).astype(np.float32)
    for x_src, cases in (
            (xs4, (("slice_n_s2", 0, 1, 3, 2),
                   ("slice_h_s2", 2, 0, 5, 2),
                   ("slice_w_s2", 3, 1, 6, 2),
                   ("slice_h_s2_neg", 2, -4, -1, 2))),
            (xs3, (("slice_r3_n_s2", 0, 0, 2, 2),
                   ("slice_r3_l_s2", 1, 1, 5, 2))),
            (xs2, (("slice_r2_n_s2", 0, 1, 5, 2),))):
        for tag, axis, st, en, sp in cases:
            sl = [slice(None)] * x_src.ndim
            sl[axis] = slice(st, en, sp)
            ref = x_src[tuple(sl)]
            mp = save_model(tmp, tag, [
                helper.make_node("Slice", ["x", "st", "en", "ax", "sp"], ["y"]),
            ], [("x", TensorProto.FLOAT, list(x_src.shape))],
                [("y", TensorProto.FLOAT, list(ref.shape))],
                {"st": np.array([st], dtype=np.int64), "en": np.array([en], dtype=np.int64),
                 "ax": np.array([axis], dtype=np.int64), "sp": np.array([sp], dtype=np.int64)})
            res, _c, outs = run_lowered(mp, {"x": x_src})
            err = maxabs(outs["y"], ref)
            check(f"{tag}_accuracy", err <= 1e-3, f"max_abs={err:.6g}")
            check(f"{tag}_stats", res.stats.get("slice_ops") == 1, str(res.stats))

    # Channel-axis positive step and negative steps stay clearly rejected
    for tag, axis, st, en, sp, oshape, needle in (
            ("slice_ch_step_reject", 1, 0, 8, 2, [1, 4, 3, 3], "channel axis"),
            ("slice_neg_step_reject", 3, 2, -4, -2, [1, 8, 3, 2], "negative steps")):
        mp = save_model(tmp, tag, [
            helper.make_node("Slice", ["x", "st", "en", "ax", "sp"], ["y"]),
        ], [("x", TensorProto.FLOAT, [1, 8, 3, 3])], [("y", TensorProto.FLOAT, oshape)],
            {"st": np.array([st], dtype=np.int64), "en": np.array([en], dtype=np.int64),
             "ax": np.array([axis], dtype=np.int64), "sp": np.array([sp], dtype=np.int64)})
        try:
            run_lowered(mp, {"x": rng.standard_normal((1, 8, 3, 3)).astype(np.float32)})
            check(f"{tag}_diag", False, "no exception")
        except XmnpuError as exc:
            check(f"{tag}_diag", exc.code == "E_LOWERING" and needle in str(exc),
                  exc.format()[:200])

    # Strided Slice copy2d call-count cap (4096) is fail-closed
    for tag, shape, axis, st, en, sp, oshape in (
            ("slice_n_step_cap", [8193, 1, 1, 1], 0, 0, 8193, 2, [4097, 1, 1, 1]),
            ("slice_h_step_cap", [2050, 1, 3, 2], 2, 0, 3, 2, [2050, 1, 2, 2]),
            ("slice_w_step_cap", [2050, 1, 1, 3], 3, 0, 3, 2, [2050, 1, 1, 2]),
            ("slice_r3_l_step_cap", [2050, 3, 1], 1, 0, 3, 2, [2050, 2, 1]),
            ("slice_r3_n_step_cap", [8193, 1, 1], 0, 0, 8193, 2, [4097, 1, 1]),
            ("slice_r2_n_step_cap", [8193, 1], 0, 0, 8193, 2, [4097, 1])):
        mp = save_model(tmp, tag, [
            helper.make_node("Slice", ["x", "st", "en", "ax", "sp"], ["y"]),
        ], [("x", TensorProto.FLOAT, shape)], [("y", TensorProto.FLOAT, oshape)],
            {"st": np.array([st], dtype=np.int64), "en": np.array([en], dtype=np.int64),
             "ax": np.array([axis], dtype=np.int64), "sp": np.array([sp], dtype=np.int64)})
        try:
            run_lowered(mp, {"x": np.zeros(shape, dtype=np.float32)})
            check(f"{tag}_diag", False, "no exception")
        except XmnpuError as exc:
            check(f"{tag}_diag", exc.code == "E_LOWERING" and "copy2d nodes" in str(exc)
                  and "cap" in str(exc), exc.format()[:200])

    # Concat rank-4 axes 0 (N), 2 (H), 3 (W)
    for tag, axis, sha, shb in (
            ("concat_n", 0, (1, 3, 2, 2), (2, 3, 2, 2)),
            ("concat_h", 2, (2, 3, 1, 2), (2, 3, 2, 2)),
            ("concat_w", 3, (2, 3, 2, 1), (2, 3, 2, 3))):
        oshp = list(sha)
        oshp[axis] += shb[axis]
        mp = save_model(tmp, tag, [
            helper.make_node("Concat", ["a", "b"], ["y"], axis=axis),
        ], [("a", TensorProto.FLOAT, list(sha)), ("b", TensorProto.FLOAT, list(shb))],
            [("y", TensorProto.FLOAT, oshp)], {})
        a = rng.standard_normal(sha).astype(np.float32)
        b = rng.standard_normal(shb).astype(np.float32)
        res, _c, outs = run_lowered(mp, {"a": a, "b": b})
        err = maxabs(outs["y"], np.concatenate([a, b], axis=axis))
        check(f"{tag}_accuracy", err <= 1e-3, f"max_abs={err:.6g}")

    # Split rank-4 axes 0 (N), 2 (H), 3 (W) (uneven splits where applicable)
    x = rng.standard_normal((2, 3, 4, 6)).astype(np.float32)
    for tag, axis, split in (
            ("split_n", 0, [1, 1]), ("split_h", 2, [1, 3]), ("split_w", 3, [2, 4])):
        oshps = []
        for part in split:
            oshp = list(x.shape)
            oshp[axis] = part
            oshps.append(oshp)
        mp = save_model(tmp, tag, [
            helper.make_node("Split", ["x", "s"], ["y0", "y1"], axis=axis),
        ], [("x", TensorProto.FLOAT, list(x.shape))],
            [("y0", TensorProto.FLOAT, oshps[0]), ("y1", TensorProto.FLOAT, oshps[1])],
            {"s": np.array(split, dtype=np.int64)})
        res, _c, outs = run_lowered(mp, {"x": x})
        refs = np.split(x, np.cumsum(split)[:-1], axis=axis)
        errs = [maxabs(outs[f"y{i}"], refs[i]) for i in range(2)]
        check(f"{tag}_accuracy", max(errs) <= 1e-3, f"max_abs={errs}")
        check(f"{tag}_stats", res.stats.get("split_ops") == 1, str(res.stats))

    # Rank-3 concat axis 0 and split axes 0/1; rank-2 split axis 0
    a = rng.standard_normal((1, 2, 3)).astype(np.float32)
    b = rng.standard_normal((2, 2, 3)).astype(np.float32)
    mp = save_model(tmp, "concat_r3_n", [
        helper.make_node("Concat", ["a", "b"], ["y"], axis=0),
    ], [("a", TensorProto.FLOAT, [1, 2, 3]), ("b", TensorProto.FLOAT, [2, 2, 3])],
        [("y", TensorProto.FLOAT, [3, 2, 3])], {})
    res, _c, outs = run_lowered(mp, {"a": a, "b": b})
    err = maxabs(outs["y"], np.concatenate([a, b], axis=0))
    check("concat_r3_n_accuracy", err <= 1e-3, f"max_abs={err:.6g}")

    x3 = rng.standard_normal((2, 4, 3)).astype(np.float32)
    for tag, axis, split in (
            ("split_r3_n", 0, [1, 1]), ("split_r3_l", 1, [1, 3])):
        oshps = []
        for part in split:
            oshp = list(x3.shape)
            oshp[axis] = part
            oshps.append(oshp)
        mp = save_model(tmp, tag, [
            helper.make_node("Split", ["x", "s"], ["y0", "y1"], axis=axis),
        ], [("x", TensorProto.FLOAT, list(x3.shape))],
            [("y0", TensorProto.FLOAT, oshps[0]), ("y1", TensorProto.FLOAT, oshps[1])],
            {"s": np.array(split, dtype=np.int64)})
        res, _c, outs = run_lowered(mp, {"x": x3})
        refs = np.split(x3, np.cumsum(split)[:-1], axis=axis)
        errs = [maxabs(outs[f"y{i}"], refs[i]) for i in range(2)]
        check(f"{tag}_accuracy", max(errs) <= 1e-3, f"max_abs={errs}")

    x2 = rng.standard_normal((4, 3)).astype(np.float32)
    mp = save_model(tmp, "split_r2_n", [
        helper.make_node("Split", ["x", "s"], ["y0", "y1"], axis=0),
    ], [("x", TensorProto.FLOAT, [4, 3])],
        [("y0", TensorProto.FLOAT, [1, 3]), ("y1", TensorProto.FLOAT, [3, 3])],
        {"s": np.array([1, 3], dtype=np.int64)})
    res, _c, outs = run_lowered(mp, {"x": x2})
    e0 = maxabs(outs["y0"], x2[:1])
    e1 = maxabs(outs["y1"], x2[1:])
    check("split_r2_n_accuracy", max(e0, e1) <= 1e-3, f"max_abs={e0:.6g},{e1:.6g}")

    # ShuffleNet channel shuffle (Reshape->Transpose[0,2,1,3,4]->Reshape)
    mp = save_model(tmp, "channel_shuffle", [
        helper.make_node("Reshape", ["x", "s5"], ["r5"]),
        helper.make_node("Transpose", ["r5"], ["t5"], perm=[0, 2, 1, 3, 4]),
        helper.make_node("Reshape", ["t5", "s4"], ["y"]),
    ], [("x", TensorProto.FLOAT, [1, 8, 4, 4])], [("y", TensorProto.FLOAT, [1, 8, 4, 4])],
        {"s5": np.array([1, 2, 4, 4, 4], dtype=np.int64),
         "s4": np.array([1, 8, 4, 4], dtype=np.int64)})
    x = rng.standard_normal((1, 8, 4, 4)).astype(np.float32)
    res, _c, outs = run_lowered(mp, {"x": x})
    ref = x.reshape(1, 2, 4, 4, 4).transpose(0, 2, 1, 3, 4).reshape(1, 8, 4, 4)
    err = maxabs(outs["y"], ref)
    check("channel_shuffle_accuracy", err <= 1e-3, f"max_abs={err:.6g}")
    check("channel_shuffle_stats", res.stats.get("channel_shuffle") == 1, str(res.stats))

    # NHWC logical input (TF stem style) -> Transpose NCHW -> Relu -> NCHW output
    mp = save_model(tmp, "nhwc_input", [
        helper.make_node("Transpose", ["x"], ["t"], perm=[0, 3, 1, 2]),
        helper.make_node("Relu", ["t"], ["y"]),
    ], [("x", TensorProto.FLOAT, [1, 6, 6, 4])], [("y", TensorProto.FLOAT, [1, 4, 6, 6])], {})
    x = rng.standard_normal((1, 6, 6, 4)).astype(np.float32)
    res, _c, outs = run_lowered(mp, {"x": x})
    ref = np.maximum(x.transpose(0, 3, 1, 2), 0.0)
    err = maxabs(outs["y"], ref)
    check("nhwc_input_accuracy", err <= 1e-3, f"max_abs={err:.6g}")
    check("nhwc_input_layout", res.stats.get("nhwc_inputs") == 1
          and res.io_layout["inputs"]["x"]["logical_layout"] == "NHWC"
          and res.io_layout["inputs"]["x"]["physical_shape"] == [1, 6, 6, 16],
          str(res.io_layout["inputs"]["x"]))

    # Pad constant zero (rank-4 spatial pads)
    mp = save_model(tmp, "pad_zero", [
        helper.make_node("Pad", ["x", "pads"], ["y"], mode="constant"),
    ], [("x", TensorProto.FLOAT, [1, 3, 4, 4])], [("y", TensorProto.FLOAT, [1, 3, 6, 6])],
        {"pads": np.array([0, 0, 1, 2, 0, 0, 1, 0], dtype=np.int64)})
    x = rng.standard_normal((1, 3, 4, 4)).astype(np.float32)
    res, _c, outs = run_lowered(mp, {"x": x})
    ref = np.pad(x, ((0, 0), (0, 0), (1, 1), (2, 0)), mode="constant")
    err = maxabs(outs["y"], ref)
    check("pad_zero_accuracy", err <= 1e-3, f"max_abs={err:.6g}")
    check("pad_zero_stats", res.stats.get("pad_ops") == 1, str(res.stats))

    # Pad constant zero with batch + channel + spatial pads (four dimensions)
    mp = save_model(tmp, "pad_zero_all_dims", [
        helper.make_node("Pad", ["x", "pads"], ["y"], mode="constant"),
    ], [("x", TensorProto.FLOAT, [1, 3, 2, 2])], [("y", TensorProto.FLOAT, [4, 6, 3, 5])],
        {"pads": np.array([1, 2, 1, 1, 2, 1, 0, 2], dtype=np.int64)})
    x = rng.standard_normal((1, 3, 2, 2)).astype(np.float32)
    res, _c, outs = run_lowered(mp, {"x": x})
    ref = np.pad(x, ((1, 2), (2, 1), (1, 0), (1, 2)), mode="constant")
    err = maxabs(outs["y"], ref)
    check("pad_zero_all_dims_accuracy", err <= 1e-3, f"max_abs={err:.6g}")
    check("pad_zero_all_dims_shape", outs["y"].shape == (4, 6, 3, 5)
          and res.io_layout["outputs"]["y"]["channel_pad"] == 16,
          f"{outs['y'].shape} {res.io_layout['outputs']['y']}")

    # Channel pad that grows the physical C alignment (input Cp=16 -> output Cp=32)
    mp = save_model(tmp, "pad_zero_channel_restride", [
        helper.make_node("Pad", ["x", "pads"], ["y"], mode="constant"),
    ], [("x", TensorProto.FLOAT, [1, 16, 2, 2])], [("y", TensorProto.FLOAT, [1, 19, 4, 4])],
        {"pads": np.array([0, 1, 1, 1, 0, 2, 1, 1], dtype=np.int64)})
    x = rng.standard_normal((1, 16, 2, 2)).astype(np.float32)
    res, _c, outs = run_lowered(mp, {"x": x})
    ref = np.pad(x, ((0, 0), (1, 2), (1, 1), (1, 1)), mode="constant")
    err = maxabs(outs["y"], ref)
    check("pad_zero_channel_restride_accuracy", err <= 1e-3, f"max_abs={err:.6g}")
    check("pad_zero_channel_restride_layout", outs["y"].shape == (1, 19, 4, 4)
          and res.io_layout["outputs"]["y"]["channel_pad"] == 32,
          f"{outs['y'].shape} {res.io_layout['outputs']['y']}")

    # Batch-only pads keep the spatial fast copy path
    mp = save_model(tmp, "pad_zero_batch", [
        helper.make_node("Pad", ["x", "pads"], ["y"], mode="constant"),
    ], [("x", TensorProto.FLOAT, [2, 3, 2, 2])], [("y", TensorProto.FLOAT, [4, 3, 2, 2])],
        {"pads": np.array([1, 0, 0, 0, 1, 0, 0, 0], dtype=np.int64)})
    x = rng.standard_normal((2, 3, 2, 2)).astype(np.float32)
    res, _c, outs = run_lowered(mp, {"x": x})
    ref = np.pad(x, ((1, 1), (0, 0), (0, 0), (0, 0)), mode="constant")
    err = maxabs(outs["y"], ref)
    check("pad_zero_batch_accuracy", err <= 1e-3, f"max_abs={err:.6g}")
    check("pad_zero_batch_shape", outs["y"].shape == (4, 3, 2, 2), str(outs["y"].shape))

    # Pad constant zero rank-3 NLC (N and L pads, no channel pad)
    mp = save_model(tmp, "pad_r3_zero_nl", [
        helper.make_node("Pad", ["x", "pads"], ["y"], mode="constant"),
    ], [("x", TensorProto.FLOAT, [2, 3, 4])], [("y", TensorProto.FLOAT, [4, 7, 4])],
        {"pads": np.array([1, 2, 0, 1, 2, 0], dtype=np.int64)})
    x = rng.standard_normal((2, 3, 4)).astype(np.float32)
    res, _c, outs = run_lowered(mp, {"x": x})
    ref = np.pad(x, ((1, 1), (2, 2), (0, 0)), mode="constant")
    err = maxabs(outs["y"], ref)
    check("pad_r3_zero_nl_accuracy", err <= 1e-3, f"max_abs={err:.6g}")
    check("pad_r3_zero_nl_shape", outs["y"].shape == (4, 7, 4)
          and res.stats.get("pad_ops") == 1, str(outs["y"].shape))

    # Pad constant zero rank-3 NLC with channel padding (Cp 4 -> 8)
    mp = save_model(tmp, "pad_r3_zero_channel", [
        helper.make_node("Pad", ["x", "pads"], ["y"], mode="constant"),
    ], [("x", TensorProto.FLOAT, [2, 3, 4])], [("y", TensorProto.FLOAT, [2, 5, 7])],
        {"pads": np.array([0, 1, 1, 0, 1, 2], dtype=np.int64)})
    x = rng.standard_normal((2, 3, 4)).astype(np.float32)
    res, _c, outs = run_lowered(mp, {"x": x})
    ref = np.pad(x, ((0, 0), (1, 1), (1, 2)), mode="constant")
    err = maxabs(outs["y"], ref)
    check("pad_r3_zero_channel_accuracy", err <= 1e-3, f"max_abs={err:.6g}")
    check("pad_r3_zero_channel_shape", outs["y"].shape == (2, 5, 7)
          and res.io_layout["outputs"]["y"]["channel_pad"] == 16
          and res.stats.get("pad_ops") == 1,
          f"{outs['y'].shape} {res.io_layout['outputs']['y']}")

    # Pad constant zero rank-2 NC (N and C pads, Cp 4 -> 8)
    mp = save_model(tmp, "pad_r2_zero_nc", [
        helper.make_node("Pad", ["x", "pads"], ["y"], mode="constant"),
    ], [("x", TensorProto.FLOAT, [3, 4])], [("y", TensorProto.FLOAT, [5, 7])],
        {"pads": np.array([1, 1, 1, 2], dtype=np.int64)})
    x = rng.standard_normal((3, 4)).astype(np.float32)
    res, _c, outs = run_lowered(mp, {"x": x})
    ref = np.pad(x, ((1, 1), (1, 2)), mode="constant")
    err = maxabs(outs["y"], ref)
    check("pad_r2_zero_nc_accuracy", err <= 1e-3, f"max_abs={err:.6g}")
    check("pad_r2_zero_nc_shape", outs["y"].shape == (5, 7)
          and res.io_layout["outputs"]["y"]["channel_pad"] == 16
          and res.stats.get("pad_ops") == 1,
          f"{outs['y'].shape} {res.io_layout['outputs']['y']}")

    # Rank-3/rank-2 reflect and invalid Pad diagnostics
    for nm, shp, oshp, pads in [
        ("pad_r3_reflect_diag", [2, 3, 4], [2, 5, 4], [0, 1, 0, 0, 1, 0]),
        ("pad_r2_reflect_diag", [3, 4], [3, 4], [0, 0, 0, 0]),
    ]:
        mode = "reflect"
        mp = save_model(tmp, nm, [
            helper.make_node("Pad", ["x", "pads"], ["y"], mode=mode),
        ], [("x", TensorProto.FLOAT, shp)], [("y", TensorProto.FLOAT, oshp)],
            {"pads": np.array(pads, dtype=np.int64)})
        pb = L.probe_lowering(import_onnx(mp))
        check(nm, pb["supported"] is False
              and pb["unsupported_ops"] == ["Pad"]
              and pb["error"]["code"] == "E_LOWERING"
              and "reflect" in pb["error"]["message"],
              str(pb.get("error")))
    for nm, shp, oshp, pads in [
        ("pad_r3_neg_diag", [2, 3, 4], [2, 5, 4], [-1, 1, 0, 0, 1, 0]),
        ("pad_r2_neg_diag", [3, 4], [4, 4], [-1, 0, 0, 0]),
    ]:
        mp = save_model(tmp, nm, [
            helper.make_node("Pad", ["x", "pads"], ["y"], mode="constant"),
        ], [("x", TensorProto.FLOAT, shp)], [("y", TensorProto.FLOAT, oshp)],
            {"pads": np.array(pads, dtype=np.int64)})
        try:
            g = import_onnx(mp, fold_constants=True)
            L.lower_graph(g)
            check(nm, False, "negative pads accepted")
        except XmnpuError as exc:
            check(nm, exc.code == "E_ATTR_VALUE" and "negative pads" in str(exc),
                  str(exc))
    for nm, shp, oshp, pads in [
        ("pad_r3_shape_diag", [2, 3, 4], [2, 4, 4], [0, 1, 0, 0, 1, 0]),
        ("pad_r2_shape_diag", [3, 4], [3, 5], [0, 0, 0, 0]),
    ]:
        mp = save_model(tmp, nm, [
            helper.make_node("Pad", ["x", "pads"], ["y"], mode="constant"),
        ], [("x", TensorProto.FLOAT, shp)], [("y", TensorProto.FLOAT, oshp)],
            {"pads": np.array(pads, dtype=np.int64)})
        try:
            g = import_onnx(mp, fold_constants=True)
            L.lower_graph(g)
            check(nm, False, "shape mismatch accepted")
        except XmnpuError as exc:
            check(nm, exc.code == "E_SHAPE_INFER", str(exc))
    for nm, shp, oshp, pads in [
        ("pad_r3_empty_diag", [2, 0, 4], [2, 2, 4], [0, 1, 0, 0, 1, 0]),
        ("pad_r2_empty_diag", [0, 4], [2, 4], [1, 0, 1, 0]),
    ]:
        mp = save_model(tmp, nm, [
            helper.make_node("Pad", ["x", "pads"], ["y"], mode="constant"),
        ], [("x", TensorProto.FLOAT, shp)], [("y", TensorProto.FLOAT, oshp)],
            {"pads": np.array(pads, dtype=np.int64)})
        pb = L.probe_lowering(import_onnx(mp))
        check(nm, pb["supported"] is False
              and pb["unsupported_ops"] == ["Pad"]
              and pb["error"]["code"] == "E_LOWERING"
              and "empty" in pb["error"]["message"],
              str(pb.get("error")))

    # Reflect still rejects batch/channel pads instead of silently copying
    mp = save_model(tmp, "pad_reflect_batch_diag", [
        helper.make_node("Pad", ["x", "pads"], ["y"], mode="reflect"),
    ], [("x", TensorProto.FLOAT, [1, 2, 4, 4])], [("y", TensorProto.FLOAT, [2, 2, 4, 4])],
        {"pads": np.array([1, 0, 0, 0, 0, 0, 0, 0], dtype=np.int64)})
    pb = L.probe_lowering(import_onnx(mp))
    check("pad_reflect_batch_diag", pb["supported"] is False
          and pb["unsupported_ops"] == ["Pad"]
          and pb["error"]["code"] == "E_LOWERING"
          and "reflect" in pb["error"]["message"],
          str(pb.get("error")))

    # Empty tensors are rejected clearly instead of crashing in layout/GC.
    for nm, shp, pads, oshp in [
        ("pad_empty_h", [1, 3, 0, 2], [0, 1, 0, 0, 0, 2, 0, 0], [1, 6, 0, 2]),
        ("pad_empty_n", [0, 3, 2, 2], [1, 0, 0, 0, 1, 0, 0, 0], [2, 3, 2, 2]),
    ]:
        mp = save_model(tmp, nm, [
            helper.make_node("Pad", ["x", "pads"], ["y"], mode="constant"),
        ], [("x", TensorProto.FLOAT, shp)], [("y", TensorProto.FLOAT, oshp)],
            {"pads": np.array(pads, dtype=np.int64)})
        pb = L.probe_lowering(import_onnx(mp))
        check(nm + "_diag", pb["supported"] is False
              and pb["unsupported_ops"] == ["Pad"]
              and pb["error"]["code"] == "E_LOWERING"
              and "empty" in pb["error"]["message"],
              str(pb.get("error")))

    # Channel pads are limited to N*H <= 4096 copy2d nodes.
    mp = save_model(tmp, "pad_channel_cap_over", [
        helper.make_node("Pad", ["x", "pads"], ["y"], mode="constant"),
    ], [("x", TensorProto.FLOAT, [1, 1, 4097, 1])], [("y", TensorProto.FLOAT, [1, 2, 4097, 1])],
        {"pads": np.array([0, 1, 0, 0, 0, 0, 0, 0], dtype=np.int64)})
    pb = L.probe_lowering(import_onnx(mp))
    check("pad_channel_cap_over_diag", pb["supported"] is False
          and pb["unsupported_ops"] == ["Pad"]
          and pb["error"]["code"] == "E_LOWERING"
          and "4096" in pb["error"]["message"],
          str(pb.get("error")))
    mp = save_model(tmp, "pad_channel_cap_4096", [
        helper.make_node("Pad", ["x", "pads"], ["y"], mode="constant"),
    ], [("x", TensorProto.FLOAT, [1, 1, 4096, 1])], [("y", TensorProto.FLOAT, [1, 2, 4096, 1])],
        {"pads": np.array([0, 1, 0, 0, 0, 0, 0, 0], dtype=np.int64)})
    res = L.lower_graph(import_onnx(mp))
    check("pad_channel_cap_4096_lowers", res.stats.get("legacy_nodes") == 4096
          and res.stats.get("pad_ops") == 1, str(res.stats))

    # Pad reflect
    mp = save_model(tmp, "pad_reflect", [
        helper.make_node("Pad", ["x", "pads"], ["y"], mode="reflect"),
    ], [("x", TensorProto.FLOAT, [1, 3, 6, 6])], [("y", TensorProto.FLOAT, [1, 3, 9, 10])],
        {"pads": np.array([0, 0, 2, 2, 0, 0, 1, 2], dtype=np.int64)})
    x = rng.standard_normal((1, 3, 6, 6)).astype(np.float32)
    res, _c, outs = run_lowered(mp, {"x": x})
    ref = np.pad(x, ((0, 0), (0, 0), (2, 1), (2, 2)), mode="reflect")
    err = maxabs(outs["y"], ref)
    check("pad_reflect_accuracy", err <= 1e-3, f"max_abs={err:.6g}")
    check("pad_reflect_stats", res.stats.get("pad_ops") == 1, str(res.stats))

    # Pad mode diagnostics: edge / nonzero constant now supported for spatial-only
    # pads; N/C pads with these modes remain fail-closed (rank-4 NCHW, Q14).
    mp = save_model(tmp, "pad_edge", [
        helper.make_node("Pad", ["x", "pads"], ["y"], mode="edge"),
    ], [("x", TensorProto.FLOAT, [1, 2, 4, 4])], [("y", TensorProto.FLOAT, [2, 2, 6, 6])],
        {"pads": np.array([1, 0, 1, 1, 0, 0, 1, 1], dtype=np.int64)})
    pb = L.probe_lowering(import_onnx(mp))
    check("pad_edge_diag", pb["supported"] is False
          and pb["unsupported_ops"] == ["Pad"]
          and pb["error"]["code"] == "E_LOWERING"
          and "N/C pads must be 0" in pb["error"]["message"],
          str(pb.get("error")))
    mp = save_model(tmp, "pad_cval", [
        helper.make_node("Pad", ["x", "pads", "cv"], ["y"], mode="constant"),
    ], [("x", TensorProto.FLOAT, [1, 2, 4, 4])], [("y", TensorProto.FLOAT, [2, 2, 6, 6])],
        {"pads": np.array([1, 0, 1, 1, 0, 0, 1, 1], dtype=np.int64),
         "cv": np.array(2.5, dtype=np.float32)})
    pb = L.probe_lowering(import_onnx(mp))
    check("pad_cval_diag", pb["supported"] is False
          and pb["unsupported_ops"] == ["Pad"]
          and pb["error"]["code"] == "E_LOWERING"
          and "N/C pads must be 0" in pb["error"]["message"],
          str(pb.get("error")))

    # Resize nearest (asymmetric + floor), scales 2x
    mp = save_model(tmp, "resize_nearest", [
        helper.make_node("Resize", ["x", "roi", "scales"], ["y"],
                         mode="nearest", coordinate_transformation_mode="asymmetric",
                         nearest_mode="floor"),
    ], [("x", TensorProto.FLOAT, [1, 4, 3, 3])], [("y", TensorProto.FLOAT, [1, 4, 6, 6])],
        {"roi": np.array([], dtype=np.float32),
         "scales": np.array([1.0, 1.0, 2.0, 2.0], dtype=np.float32)})
    x = rng.standard_normal((1, 4, 3, 3)).astype(np.float32)
    res, _c, outs = run_lowered(mp, {"x": x})
    ref = np.repeat(np.repeat(x, 2, axis=2), 2, axis=3)
    err = maxabs(outs["y"], ref)
    check("resize_nearest_accuracy", err <= 1e-3, f"max_abs={err:.6g}")
    check("resize_nearest_stats", res.stats.get("resize_ops") == 1, str(res.stats))

    # Resize unsupported mode (linear) -> clear E_LOWERING
    mp = save_model(tmp, "resize_linear", [
        helper.make_node("Resize", ["x", "roi", "scales"], ["y"],
                         mode="linear", coordinate_transformation_mode="half_pixel"),
    ], [("x", TensorProto.FLOAT, [1, 4, 3, 3])], [("y", TensorProto.FLOAT, [1, 4, 6, 6])],
        {"roi": np.array([], dtype=np.float32),
         "scales": np.array([1.0, 1.0, 2.0, 2.0], dtype=np.float32)})
    pb = L.probe_lowering(import_onnx(mp))
    check("resize_linear_diag", pb["supported"] is False
          and pb["unsupported_ops"] == ["Resize"]
          and pb["error"]["code"] == "E_LOWERING"
          and "nearest" in pb["error"]["message"],
          str(pb.get("error")))

    # InstanceNormalization (B2): rank-4 NCHW, non-trivial constant scale/bias, C not 16-aligned
    mp = save_model(tmp, "instnorm", [
        helper.make_node("InstanceNormalization", ["x", "sc", "bi"], ["y"], epsilon=1e-3),
    ], [("x", TensorProto.FLOAT, [2, 8, 3, 5])], [("y", TensorProto.FLOAT, [2, 8, 3, 5])],
        {"sc": np.linspace(0.5, 1.5, 8, dtype=np.float32),
         "bi": np.linspace(-0.4, 0.4, 8, dtype=np.float32)})
    x = rng.standard_normal((2, 8, 3, 5)).astype(np.float32) * 2 + 0.3
    res, _c, outs = run_lowered(mp, {"x": x})
    xf = x.astype(np.float64)
    mu = xf.mean(axis=(2, 3), keepdims=True)
    var = ((xf - mu) ** 2).mean(axis=(2, 3), keepdims=True)
    ref = ((xf - mu) / np.sqrt(var + 1e-3)
           * np.linspace(0.5, 1.5, 8).reshape(1, 8, 1, 1)
           + np.linspace(-0.4, 0.4, 8).reshape(1, 8, 1, 1))
    err = maxabs(outs["y"], ref)
    check("instnorm_accuracy", err <= 2e-2, f"max_abs={err:.6g}")
    check("instnorm_stats", res.stats.get("instance_norm_ops") == 1, str(res.stats))

    # InstanceNormalization epsilon=0 -> clear E_LOWERING
    mp = save_model(tmp, "instnorm_eps0", [
        helper.make_node("InstanceNormalization", ["x", "sc", "bi"], ["y"], epsilon=0.0),
    ], [("x", TensorProto.FLOAT, [1, 4, 2, 2])], [("y", TensorProto.FLOAT, [1, 4, 2, 2])],
        {"sc": np.ones(4, dtype=np.float32), "bi": np.zeros(4, dtype=np.float32)})
    pb = L.probe_lowering(import_onnx(mp))
    check("instnorm_eps0_diag", pb["supported"] is False
          and pb["unsupported_ops"] == ["InstanceNormalization"]
          and pb["error"]["code"] == "E_LOWERING"
          and "epsilon" in pb["error"]["message"],
          str(pb.get("error")))

    # LRN (B3): size=3, beta=0.75, C=10 (padded to Cp=16)
    mp = save_model(tmp, "lrn", [
        helper.make_node("LRN", ["x"], ["y"], size=3, alpha=1e-3, beta=0.75, bias=1.0),
    ], [("x", TensorProto.FLOAT, [1, 10, 3, 4])], [("y", TensorProto.FLOAT, [1, 10, 3, 4])], {})
    x = rng.standard_normal((1, 10, 3, 4)).astype(np.float32)
    res, _c, outs = run_lowered(mp, {"x": x})
    xf = x.astype(np.float64)
    lo_i = np.maximum(np.arange(10) - 1, 0)
    hi_i = np.minimum(np.arange(10) + 2, 10)
    pref = np.concatenate([np.zeros_like(xf[:, :1]), np.cumsum(xf * xf, axis=1)], axis=1)
    den = 1.0 + (1e-3 / 3.0) * (pref[:, hi_i] - pref[:, lo_i])
    ref = xf / np.power(den, 0.75)
    err = maxabs(outs["y"], ref)
    check("lrn_accuracy", err <= 2e-2, f"max_abs={err:.6g}")
    check("lrn_stats", res.stats.get("lrn_ops") == 1, str(res.stats))

    # LRN unsupported beta -> clear E_LOWERING
    mp = save_model(tmp, "lrn_beta", [
        helper.make_node("LRN", ["x"], ["y"], size=3, alpha=1e-3, beta=0.3, bias=1.0),
    ], [("x", TensorProto.FLOAT, [1, 4, 2, 2])], [("y", TensorProto.FLOAT, [1, 4, 2, 2])], {})
    pb = L.probe_lowering(import_onnx(mp))
    check("lrn_beta_diag", pb["supported"] is False
          and pb["unsupported_ops"] == ["LRN"]
          and pb["error"]["code"] == "E_LOWERING"
          and "beta" in pb["error"]["message"],
          str(pb.get("error")))

    # Row-split halo copy for pad=0 K>1 convs: input rows needed per band are
    # rows_out + KH - 1 (not rows_out + 2*pad); regression for candy/mosaic Conv 9x9
    # pad0 where trailing KH-1 rows of every band were zero-fed.
    mp = save_model(tmp, "row_split_halo", [
        helper.make_node("Conv", ["x", "w"], ["y"], kernel_shape=[3, 3], pads=[0, 0, 0, 0]),
    ], [("x", TensorProto.FLOAT, [1, 16, 256, 40])], [("y", TensorProto.FLOAT, [1, 16, 254, 38])],
        {"w": (rng.standard_normal((16, 16, 3, 3)) * 0.2).astype(np.float32)})
    x = rng.standard_normal((1, 16, 256, 40)).astype(np.float32)
    res, _c, outs = run_lowered(mp, {"x": x})
    # fast f64 reference: 9 shifted GEMMs
    xf = x.astype(np.float64)
    m = onnx.load(mp)
    wf = numpy_helper.to_array(m.graph.initializer[0]).astype(np.float64)
    ref = np.zeros((1, 16, 254, 38), dtype=np.float64)
    for kh in range(3):
        for kw in range(3):
            patch = xf[:, :, kh:kh + 254, kw:kw + 38].transpose(0, 2, 3, 1)
            ref += (patch @ wf[:, :, kh, kw].T).transpose(0, 3, 1, 2)
    err = maxabs(outs["y"], ref)
    check("row_split_halo_accuracy", err <= 0.05, f"max_abs={err:.6g}")
    check("row_split_halo_stats", res.stats.get("conv_row_split") == 1, str(res.stats))

    # Pool fallback gather K hard limit: stock gatherHalfTmaSt is K<=64
    # (block=32,K,1; K=16/32/64 PASS, K=65/128 FAIL with rc=8 StreamSync=10).
    # tinyyolov2 25dc0034 had _POOL_GATHER_K_MAX=112 (derived from the ABI
    # quota only), so the big MaxPool fallback emitted 1928 gatherHalfTmaSt
    # nodes with block=32,112,1 and device segment0 hung.  Keep the lowering
    # cap aligned with xmnpu_kernels_pool.MAX_GATHER_K and check the emitted
    # plan blocks.
    check("pool_gather_k_const",
          L._POOL_GATHER_K_MAX <= 64 and PL.MAX_GATHER_K == 64
          and L._POOL_GATHER_K_MAX == PL.MAX_GATHER_K,
          f"lowering={L._POOL_GATHER_K_MAX} pool={PL.MAX_GATHER_K}")
    mp = save_model(tmp, "pool_fallback_k64", [
        helper.make_node("MaxPool", ["x"], ["y"], kernel_shape=[2, 2], strides=[2, 2]),
    ], [("x", TensorProto.FLOAT, [1, 16, 6, 130])],
        [("y", TensorProto.FLOAT, [1, 16, 3, 65])], {})
    x = rng.standard_normal((1, 16, 6, 130)).astype(np.float32)
    res, comp, outs = run_lowered(mp, {"x": x})
    ref = x.reshape(1, 16, 3, 2, 65, 2).max(axis=(3, 5))
    err = maxabs(outs["y"], ref)
    check("pool_fallback_k64_accuracy", err <= 1e-3, f"max_abs={err:.6g}")
    gs = [n for n in res.legacy_ir["nodes"] if n.get("op") == "gather"]
    gks = [int(n.get("K", 0)) for n in gs]
    check("pool_fallback_k64_gathers",
          res.stats.get("pool_fallback") == 1 and res.stats.get("pool_node", 0) == 0
          and len(gs) == 16 and max(gks) == 64 and min(gks) == 3
          and all(k <= 64 for k in gks)
          and res.stats.get("gather_nodes") == 16,
          f"stats={res.stats} K={sorted(set(gks))}")
    plan_gather_blocks = []
    plan = comp.get("plan", "")
    for line in plan.splitlines():
        if not line.startswith("node ") or " gatherHalfTmaSt " not in line:
            continue
        for tok in line.split():
            if tok.startswith("block="):
                plan_gather_blocks.append(
                    [int(v) for v in tok.split("=", 1)[1].split(",")])
    check("pool_fallback_k64_plan",
          len(plan_gather_blocks) == 16
          and all(b[0] == 32 and b[1] <= 64 and b[2] == 1 for b in plan_gather_blocks)
          and [32, 64, 1] in plan_gather_blocks
          and "block=32,112,1" not in plan,
          f"blocks={sorted(set(map(tuple, plan_gather_blocks)))}")

    # AveragePool with nonzero pads + count_include_pad=0/1 (inceptionv1):
    # 6x6 input, 7x7 kernel, pads=[0,0,1,1] -> 1x1 output; cip=0 divides by
    # the 36 valid elements, cip=1 by the full 49-element kernel window.
    xp = rng.standard_normal((1, 8, 6, 6)).astype(np.float32)
    for cip, tag in ((0, "avgpool_pad_cip0"), (1, "avgpool_pad_cip1")):
        mp = save_model(tmp, tag, [
            helper.make_node("AveragePool", ["x"], ["y"], kernel_shape=[7, 7],
                             pads=[0, 0, 1, 1], count_include_pad=cip),
        ], [("x", TensorProto.FLOAT, [1, 8, 6, 6])],
            [("y", TensorProto.FLOAT, [1, 8, 1, 1])], {})
        res, _c, outs = run_lowered(mp, {"x": xp})
        if cip == 0:
            ref = xp.astype(np.float64).mean(axis=(2, 3), keepdims=True)
        else:
            ref = xp.astype(np.float64).sum(axis=(2, 3), keepdims=True) / 49.0
        err = maxabs(outs["y"], ref)
        check(tag + "_accuracy", err <= 2e-2,
              f"max_abs={err:.6g} stats={res.stats}")

    # efficientnet_lite4 A-plan depthwise chunk fallback: C=672 K=5 dense
    # block-diagonal expansion needs p7=537600 per 16-OC chunk (>0x80000), so
    # convgen raises ConvGenError; lowering must split into 16-channel chunks.
    wdw = (rng.standard_normal((672, 1, 5, 5)) * 0.05).astype(np.float32)
    mp = save_model(tmp, "conv_dw_chunk_fallback", [
        helper.make_node("Conv", ["x", "w"], ["y"], pads=[0, 0, 0, 0],
                         strides=[1, 1], group=672)],
        [("x", TensorProto.FLOAT, [1, 672, 6, 6])],
        [("y", TensorProto.FLOAT, [1, 672, 2, 2])], {"w": wdw})
    xdw = rng.standard_normal((1, 672, 6, 6)).astype(np.float32)
    res, comp, outs = run_lowered(mp, {"x": xdw})
    ref = ref_conv(xdw, wdw, group=672)
    err = maxabs(outs["y"], ref)
    check("conv_dw_chunk_fallback_accuracy", err <= 2e-2, f"max_abs={err:.5g}")
    check("conv_dw_chunk_fallback_path",
          res.stats.get("conv_convgen", 0) == 1
          and res.stats.get("conv_stock", 0) == 0
          and any("depthwise 16-channel chunk fallback" in n for n in res.notes),
          str(res.stats))

    # ---------------------------------------------------------------- Cast f16<->f32
    # P1 internal compute is always f16; float f16/f32 casts alias their input
    # (no node emitted), while non-float casts retain a structured E_LOWERING.
    xcast = rng.standard_normal((1, 4, 5, 6)).astype(np.float32)
    mp = save_model(tmp, "cast_f16_f32_alias", [
        helper.make_node("Cast", ["x"], ["h"], to=TensorProto.FLOAT16),
        helper.make_node("Mul", ["h", "c"], ["m"]),
        helper.make_node("Cast", ["m"], ["y"], to=TensorProto.FLOAT),
    ], [("x", TensorProto.FLOAT, [1, 4, 5, 6])],
        [("y", TensorProto.FLOAT, [1, 4, 5, 6])],
        {"c": np.asarray(0.5, dtype=np.float16)})
    res, _c, outs = run_lowered(mp, {"x": xcast})
    pref = (xcast.astype(np.float16) * np.float16(0.5)).astype(np.float16)
    err = maxabs(outs["y"], pref)
    check("cast_f16_f32_alias_accuracy", err == 0.0,
          f"max_abs={err:.6g} stats={res.stats}")

    # Cast must preserve an NHWC zero-copy view flag so a following Transpose
    # back to NCHW stays a view (no physical repack / extra nodes).
    mp = save_model(tmp, "cast_nhwc_view_alias", [
        helper.make_node("Transpose", ["x"], ["nh"], perm=[0, 2, 3, 1]),
        helper.make_node("Cast", ["nh"], ["nhf"], to=TensorProto.FLOAT16),
        helper.make_node("Transpose", ["nhf"], ["y"], perm=[0, 3, 1, 2]),
    ], [("x", TensorProto.FLOAT, [1, 2, 3, 4])],
        [("y", TensorProto.FLOAT16, [1, 2, 3, 4])], {})
    xv = rng.standard_normal((1, 2, 3, 4)).astype(np.float32)
    res, _c, outs = run_lowered(mp, {"x": xv})
    err = maxabs(outs["y"], xv.astype(np.float16))
    check("cast_nhwc_view_alias_accuracy", err == 0.0,
          f"max_abs={err:.6g} stats={res.stats}")

    mp = save_model(tmp, "cast_f64_unsupported", [
        helper.make_node("Cast", ["x"], ["y"], to=TensorProto.DOUBLE),
    ], [("x", TensorProto.FLOAT, [1, 1, 1, 4])],
        [("y", TensorProto.DOUBLE, [1, 1, 1, 4])], {})
    try:
        g = import_onnx(mp, fold_constants=True)
        L.lower_graph(g)
        check("cast_unsupported_raises", False, "no exception")
    except XmnpuError as exc:
        check("cast_unsupported_raises",
              exc.code == "E_LOWERING"
              and any(d.op == "Cast" for d in exc.diagnostics),
              exc.format()[:200])

    # Zero-sized Concat must fail closed with a structured diagnostic instead
    # of handing illegal copy2d geometry (rows/copy/src_row=0) to the compiler.
    try:
        mp = save_model(tmp, "concat_zero_input_rejected", [
            helper.make_node("Concat", ["a", "b"], ["y"], axis=3),
        ], [("a", TensorProto.FLOAT, [1, 2, 2, 0]),
            ("b", TensorProto.FLOAT, [1, 2, 2, 3])],
            [("y", TensorProto.FLOAT, [1, 2, 2, 3])], {})
        run_lowered(mp, {
            "a": np.zeros((1, 2, 2, 0), dtype=np.float32),
            "b": rng.standard_normal((1, 2, 2, 3)).astype(np.float32),
        })
        check("concat_zero_input_rejected", False, "no exception")
    except XmnpuError as exc:
        check("concat_zero_input_rejected",
              exc.code == "E_SHAPE_INFER"
              and any(d.op == "Concat" for d in exc.diagnostics),
              exc.format()[:200])

    # fold_constants=False keeps constants as IR values; a Reshaped constant
    # is a const_alias view and must be materializable by layout consumers.
    arr = np.arange(8, dtype=np.float32).reshape(2, 2, 2)
    mp = save_model(tmp, "fold_false_const_alias", [
        helper.make_node("Reshape", ["x", "sh"], ["r"]),
        helper.make_node("Slice", ["r", "st", "en", "ax", "sp"], ["y"]),
    ], [("x", TensorProto.FLOAT, [2, 2, 2])],
        [("y", TensorProto.FLOAT, [2, 1, 2])],
        {"x": arr, "sh": np.array([2, 2, 2], dtype=np.int64),
         "st": np.array([0], dtype=np.int64), "en": np.array([1], dtype=np.int64),
         "ax": np.array([1], dtype=np.int64), "sp": np.array([1], dtype=np.int64)})
    try:
        g = import_onnx(mp, fold_constants=False)
        res = L.lower_graph(g)
        check("fold_false_const_alias_materialized", True,
              f"legacy_nodes={res.stats.get('legacy_nodes')}")
    except XmnpuError as exc:
        check("fold_false_const_alias_materialized", False, exc.format()[:200])

    # HardSigmoid/HardSwish: f32 computed activations with one final f16 cast.
    xh = (rng.standard_normal((1, 3, 2, 4)) * 1.5).astype(np.float32)
    mp = save_model(tmp, "hard_activations_r4", [
        helper.make_node("HardSigmoid", ["x"], ["hs"]),
        helper.make_node("HardSwish", ["x"], ["hw"]),
    ], [("x", TensorProto.FLOAT, [1, 3, 2, 4])],
        [("hs", TensorProto.FLOAT, [1, 3, 2, 4]),
         ("hw", TensorProto.FLOAT, [1, 3, 2, 4])], {}, opset=14)
    res, _c, outs = run_lowered(mp, {"x": xh})
    x16 = xh.astype(np.float16).astype(np.float32)
    ref_hs = np.clip(np.float32(0.2) * x16 + np.float32(0.5),
                     0.0, 1.0).astype(np.float16).astype(np.float32)
    ref_hw = (x16 * np.clip(x16 * np.float32(1.0 / 6.0) + np.float32(0.5),
                            0.0, 1.0)).astype(np.float16).astype(np.float32)
    err_hs = maxabs(outs["hs"], ref_hs)
    err_hw = maxabs(outs["hw"], ref_hw)
    check("hard_activations_r4_accuracy", err_hs <= 2e-3 and err_hw <= 2e-3,
          f"hs={err_hs:.6g} hw={err_hw:.6g} stats={res.stats}")
    check("hard_activations_r4_stats",
          res.stats.get("tile_ops", 0) >= 9 and res.stats.get("dense_cvt") == 4,
          f"stats={res.stats}")
    check("hard_activations_in_ops_table",
          "HardSigmoid" in L.LOWERING_OPS and "HardSwish" in L.LOWERING_OPS)

    # Non-default attributes and rank-3 NLC / rank-2 NC shapes.
    x3 = (rng.standard_normal((2, 3, 5)) * 1.5).astype(np.float32)
    x2 = (rng.standard_normal((3, 5)) * 1.5).astype(np.float32)
    mp = save_model(tmp, "hard_activations_r3_r2", [
        helper.make_node("HardSigmoid", ["x3"], ["hs3"], alpha=0.25, beta=-0.1),
        helper.make_node("HardSwish", ["x3"], ["hw3"]),
        helper.make_node("HardSwish", ["x2"], ["hw2"]),
    ], [("x3", TensorProto.FLOAT, [2, 3, 5]),
        ("x2", TensorProto.FLOAT, [3, 5])],
        [("hs3", TensorProto.FLOAT, [2, 3, 5]),
         ("hw3", TensorProto.FLOAT, [2, 3, 5]),
         ("hw2", TensorProto.FLOAT, [3, 5])], {}, opset=14)
    res, _c, outs = run_lowered(mp, {"x3": x3, "x2": x2})
    x316 = x3.astype(np.float16).astype(np.float32)
    x216 = x2.astype(np.float16).astype(np.float32)
    ref_hs3 = np.clip(np.float32(0.25) * x316 + np.float32(-0.1),
                      0.0, 1.0).astype(np.float16).astype(np.float32)
    ref_hw3 = (x316 * np.clip(x316 * np.float32(1.0 / 6.0) + np.float32(0.5),
                              0.0, 1.0)).astype(np.float16).astype(np.float32)
    ref_hw2 = (x216 * np.clip(x216 * np.float32(1.0 / 6.0) + np.float32(0.5),
                              0.0, 1.0)).astype(np.float16).astype(np.float32)
    errs = [maxabs(outs["hs3"], ref_hs3), maxabs(outs["hw3"], ref_hw3),
            maxabs(outs["hw2"], ref_hw2)]
    check("hard_activations_r3_r2_accuracy", all(e <= 2e-3 for e in errs),
          f"errs={[round(float(e), 7) for e in errs]} stats={res.stats}")

    # NHWC logical layout must propagate through both activations so the
    # trailing Transpose back to NCHW can still be a zero-copy view.
    xa = (rng.standard_normal((1, 2, 3, 5)) * 1.5).astype(np.float32)
    mp = save_model(tmp, "hard_activations_nhwc_chain", [
        helper.make_node("Transpose", ["x"], ["t"], perm=[0, 2, 3, 1]),
        helper.make_node("HardSwish", ["t"], ["hw"]),
        helper.make_node("Transpose", ["hw"], ["y"], perm=[0, 3, 1, 2]),
        helper.make_node("HardSigmoid", ["t"], ["hs"]),
        helper.make_node("Transpose", ["hs"], ["ys"], perm=[0, 3, 1, 2]),
    ], [("x", TensorProto.FLOAT, [1, 2, 3, 5])],
        [("y", TensorProto.FLOAT, [1, 2, 3, 5]),
         ("ys", TensorProto.FLOAT, [1, 2, 3, 5])], {}, opset=14)
    res, _c, outs = run_lowered(mp, {"x": xa})
    xa16 = xa.astype(np.float16).astype(np.float32)
    ref_hw = (xa16 * np.clip(xa16 * np.float32(1.0 / 6.0) + np.float32(0.5),
                             0.0, 1.0)).astype(np.float16).astype(np.float32)
    ref_hs = np.clip(np.float32(0.2) * xa16 + np.float32(0.5),
                     0.0, 1.0).astype(np.float16).astype(np.float32)
    err_hw = maxabs(outs["y"], ref_hw)
    err_hs = maxabs(outs["ys"], ref_hs)
    check("hard_activations_nhwc_chain_accuracy", err_hw <= 2e-3 and err_hs <= 2e-3,
          f"hw={err_hw:.6g} hs={err_hs:.6g} stats={res.stats}")

    # TileIR backend generated pointwise hooks for HardSwish (f32 compute) and
    # LeakyRelu (f16 compute): one generated node each. HardSwish is bitwise
    # identical; LeakyRelu is numerically equal with bitwise equality except
    # for the sign of zero possibly differing (TileIR min/max semantics).
    # Both include channel padding (C=5 -> Cp=16).
    xt = (rng.standard_normal((1, 5, 2, 3)) * 2.0).astype(np.float16).astype(np.float32)
    xt[0, 0, 0, 0] = 0.0
    xt[0, 0, 0, 1] = -0.0
    xt[0, 1, 0, 0] = 6.0
    xt[0, 1, 0, 1] = -6.0
    mp = save_model(tmp, "hard_activations_tileir", [
        helper.make_node("HardSwish", ["x"], ["hw"]),
        helper.make_node("LeakyRelu", ["hw"], ["lr"], alpha=0.2),
    ], [("x", TensorProto.FLOAT, [1, 5, 2, 3])],
        [("hw", TensorProto.FLOAT, [1, 5, 2, 3]),
         ("lr", TensorProto.FLOAT, [1, 5, 2, 3])], {}, opset=14)
    _rl, _cl, out_legacy = run_lowered(mp, {"x": xt})
    res_tl, _ct, out_tileir = run_lowered(mp, {"x": xt}, tile_backend="tileir")
    hw_a = np.asarray(out_legacy["hw"], dtype=np.float16)
    hw_b = np.asarray(out_tileir["hw"], dtype=np.float16)
    lr_a = np.asarray(out_legacy["lr"], dtype=np.float16)
    lr_b = np.asarray(out_tileir["lr"], dtype=np.float16)
    hw_bits = np.array_equal(hw_a.view(np.uint16), hw_b.view(np.uint16))
    lr_bits_a = lr_a.view(np.uint16)
    lr_bits_b = lr_b.view(np.uint16)
    lr_only_zero_sign = all(
        (int(x) | int(y)) == 0x8000
        for x, y in zip(lr_bits_a.reshape(-1), lr_bits_b.reshape(-1))
        if x != y
    )
    check("hard_activations_tileir_parity",
          hw_bits and np.array_equal(lr_a, lr_b) and lr_only_zero_sign,
          f"stats={res_tl.stats}")
    check("hard_activations_tileir_stats",
          res_tl.stats.get("tileir_ops") == 2
          and res_tl.stats.get("tileir_fallback") == 0
          and res_tl.stats.get("tileir_nodes") == 2,
          f"stats={res_tl.stats}")

    # TileIR HardSigmoid hook: f32 affine + [0,1] clamp, one node; C=5 uses
    # an f16 channel mask as B input so padding channels stay zero.  Default
    # alpha/beta and non-default constants are both covered.
    xh = (rng.standard_normal((1, 5, 2, 3)) * 4.0).astype(np.float16).astype(np.float32)
    xh[0, 0, 0, 0] = 0.0
    xh[0, 0, 0, 1] = -0.0
    xh[0, 1, 0, 0] = 6.0
    xh[0, 1, 0, 1] = -6.0
    xh[0, 2, 0, 0] = -2.5
    xh[0, 2, 0, 1] = 2.5
    mp = save_model(tmp, "hardsigmoid_tileir", [
        helper.make_node("HardSigmoid", ["x"], ["y"], alpha=0.2, beta=0.5),
        helper.make_node("HardSigmoid", ["y"], ["z"], alpha=0.25, beta=0.6),
    ], [("x", TensorProto.FLOAT, [1, 5, 2, 3])],
        [("y", TensorProto.FLOAT, [1, 5, 2, 3]),
         ("z", TensorProto.FLOAT, [1, 5, 2, 3])], {}, opset=14)
    _rl, _cl, out_legacy = run_lowered(mp, {"x": xh})
    res_tl, _ct, out_tileir = run_lowered(mp, {"x": xh}, tile_backend="tileir")
    hs_bits = True
    for nm in ("y", "z"):
        a16 = np.asarray(out_legacy[nm], dtype=np.float16).view(np.uint16)
        b16 = np.asarray(out_tileir[nm], dtype=np.float16).view(np.uint16)
        hs_bits = hs_bits and np.array_equal(a16, b16)
    check("hardsigmoid_tileir_parity", hs_bits,
          f"stats={res_tl.stats}")
    check("hardsigmoid_tileir_stats",
          res_tl.stats.get("tileir_ops") == 2
          and res_tl.stats.get("tileir_nodes") == 2
          and res_tl.stats.get("tileir_fallback") == 0,
          f"stats={res_tl.stats}")

    # C=16 needs no B mask: one-input f32 node, bitwise equal.
    x16 = (rng.standard_normal((1, 16, 2, 2)) * 4.0).astype(np.float16).astype(np.float32)
    x16[0, 0, 0, 0] = 0.0
    mp = save_model(tmp, "hardsigmoid_tileir_c16", [
        helper.make_node("HardSigmoid", ["x"], ["y"], alpha=0.2, beta=0.5),
    ], [("x", TensorProto.FLOAT, [1, 16, 2, 2])],
        [("y", TensorProto.FLOAT, [1, 16, 2, 2])], {}, opset=14)
    _rl, _cl, out_legacy = run_lowered(mp, {"x": x16})
    res_tl, _ct, out_tileir = run_lowered(mp, {"x": x16}, tile_backend="tileir")
    a16 = np.asarray(out_legacy["y"], dtype=np.float16).view(np.uint16)
    b16 = np.asarray(out_tileir["y"], dtype=np.float16).view(np.uint16)
    check("hardsigmoid_tileir_c16_parity",
          np.array_equal(a16, b16)
          and res_tl.stats.get("tileir_ops") == 1
          and res_tl.stats.get("tileir_nodes") == 1
          and res_tl.stats.get("tileir_fallback") == 0,
          f"stats={res_tl.stats}")

    # NHWC (masked channel), rank-3 NLC and rank-2 NC layouts all preserve
    # the ready metadata and bits through the hook.
    x4 = (rng.standard_normal((1, 5, 2, 3)) * 2.0).astype(np.float16).astype(np.float32)
    x3 = (rng.standard_normal((2, 3, 5)) * 2.0).astype(np.float16).astype(np.float32)
    x2 = (rng.standard_normal((2, 5)) * 2.0).astype(np.float16).astype(np.float32)
    mp = save_model(tmp, "hardsigmoid_tileir_layouts", [
        helper.make_node("Transpose", ["x4"], ["t"], perm=[0, 2, 3, 1]),
        helper.make_node("HardSigmoid", ["t"], ["h"], alpha=0.2, beta=0.5),
        helper.make_node("Transpose", ["h"], ["y4"], perm=[0, 3, 1, 2]),
        helper.make_node("HardSigmoid", ["x3"], ["y3"], alpha=0.2, beta=0.5),
        helper.make_node("HardSigmoid", ["x2"], ["y2"], alpha=0.2, beta=0.5),
    ], [("x4", TensorProto.FLOAT, [1, 5, 2, 3]),
        ("x3", TensorProto.FLOAT, [2, 3, 5]),
        ("x2", TensorProto.FLOAT, [2, 5])],
        [("y4", TensorProto.FLOAT, [1, 5, 2, 3]),
         ("y3", TensorProto.FLOAT, [2, 3, 5]),
         ("y2", TensorProto.FLOAT, [2, 5])], {}, opset=14)
    feeds = {"x4": x4, "x3": x3, "x2": x2}
    _rl, _cl, out_legacy = run_lowered(mp, feeds)
    res_tl, _ct, out_tileir = run_lowered(mp, feeds, tile_backend="tileir")
    lay_bits = True
    for nm in ("y4", "y3", "y2"):
        la = np.asarray(out_legacy[nm], dtype=np.float16).view(np.uint16)
        lb = np.asarray(out_tileir[nm], dtype=np.float16).view(np.uint16)
        lay_bits = lay_bits and np.array_equal(la, lb)
    check("hardsigmoid_tileir_layouts_parity",
          lay_bits
          and res_tl.stats.get("tileir_ops") == 3
          and res_tl.stats.get("tileir_nodes") == 3
          and res_tl.stats.get("tileir_fallback") == 0,
          f"stats={res_tl.stats}")

    # LeakyRelu layout generalization: rank-4 NHWC/NCHW, rank-3 NLC and
    # rank-2 NC all work in legacy and TileIR hook paths. The only permitted
    # bitwise difference is the sign of zero (TileIR min/max semantics).
    x4 = (rng.standard_normal((1, 5, 2, 3)) * 2.0).astype(np.float16).astype(np.float32)
    x3 = (rng.standard_normal((2, 3, 5)) * 2.0).astype(np.float16).astype(np.float32)
    x2 = (rng.standard_normal((2, 5)) * 2.0).astype(np.float16).astype(np.float32)
    mp = save_model(tmp, "leakyrelu_tileir_layouts", [
        helper.make_node("Transpose", ["x4"], ["t"], perm=[0, 2, 3, 1]),
        helper.make_node("LeakyRelu", ["t"], ["h"], alpha=0.2),
        helper.make_node("Transpose", ["h"], ["y4"], perm=[0, 3, 1, 2]),
        helper.make_node("LeakyRelu", ["x3"], ["y3"], alpha=0.2),
        helper.make_node("LeakyRelu", ["x2"], ["y2"], alpha=0.2),
    ], [("x4", TensorProto.FLOAT, [1, 5, 2, 3]),
        ("x3", TensorProto.FLOAT, [2, 3, 5]),
        ("x2", TensorProto.FLOAT, [2, 5])],
        [("y4", TensorProto.FLOAT, [1, 5, 2, 3]),
         ("y3", TensorProto.FLOAT, [2, 3, 5]),
         ("y2", TensorProto.FLOAT, [2, 5])], {}, opset=14)
    feeds = {"x4": x4, "x3": x3, "x2": x2}
    _rl, _cl, out_legacy = run_lowered(mp, feeds)
    res_tl, _ct, out_tileir = run_lowered(mp, feeds, tile_backend="tileir")
    lrelu_parity = True
    lrelu_acc = True
    for nm, xx in (("y4", x4), ("y3", x3), ("y2", x2)):
        la = np.asarray(out_legacy[nm], dtype=np.float16)
        lb = np.asarray(out_tileir[nm], dtype=np.float16)
        ba = la.view(np.uint16).reshape(-1)
        bb = lb.view(np.uint16).reshape(-1)
        only_zero_sign = all(
            (int(x) | int(y)) == 0x8000
            for x, y in zip(ba, bb) if x != y
        )
        lrelu_parity = lrelu_parity and bool(np.array_equal(la, lb)) and only_zero_sign
        ref = (np.maximum(xx, np.float32(0.0))
               + np.minimum(xx, np.float32(0.0)) * np.float32(0.2)).astype(np.float16)
        lrelu_acc = lrelu_acc and maxabs(la, ref) <= 1e-3 and maxabs(lb, ref) <= 1e-3
    check("leakyrelu_tileir_layouts_parity",
          lrelu_parity
          and res_tl.stats.get("tileir_ops") == 3
          and res_tl.stats.get("tileir_nodes") == 3
          and res_tl.stats.get("tileir_fallback") == 0,
          f"stats={res_tl.stats}")
    check("leakyrelu_tileir_layouts_accuracy", lrelu_acc,
          f"stats={res_tl.stats}")

    # Neg/Abs layout generalization (P1): rank-4 NHWC (via Transpose chain),
    # rank-4 NCHW, rank-3 NLC and rank-2 NC in legacy and TileIR hook paths.
    x4 = (rng.standard_normal((1, 5, 2, 3)) * 2.0).astype(np.float16).astype(np.float32)
    x3 = (rng.standard_normal((2, 3, 5)) * 2.0).astype(np.float16).astype(np.float32)
    x2 = (rng.standard_normal((2, 5)) * 2.0).astype(np.float16).astype(np.float32)
    mp = save_model(tmp, "negabs_tileir_layouts", [
        helper.make_node("Transpose", ["x4"], ["t"], perm=[0, 2, 3, 1]),
        helper.make_node("Neg", ["t"], ["tn"]),
        helper.make_node("Abs", ["t"], ["ta"]),
        helper.make_node("Transpose", ["tn"], ["ny4"], perm=[0, 3, 1, 2]),
        helper.make_node("Transpose", ["ta"], ["ay4"], perm=[0, 3, 1, 2]),
        helper.make_node("Neg", ["x3"], ["ny3"]),
        helper.make_node("Abs", ["x3"], ["ay3"]),
        helper.make_node("Neg", ["x2"], ["ny2"]),
        helper.make_node("Abs", ["x2"], ["ay2"]),
    ], [("x4", TensorProto.FLOAT, [1, 5, 2, 3]),
        ("x3", TensorProto.FLOAT, [2, 3, 5]),
        ("x2", TensorProto.FLOAT, [2, 5])],
        [("ny4", TensorProto.FLOAT, [1, 5, 2, 3]),
         ("ay4", TensorProto.FLOAT, [1, 5, 2, 3]),
         ("ny3", TensorProto.FLOAT, [2, 3, 5]),
         ("ay3", TensorProto.FLOAT, [2, 3, 5]),
         ("ny2", TensorProto.FLOAT, [2, 5]),
         ("ay2", TensorProto.FLOAT, [2, 5])], {}, opset=14)
    feeds = {"x4": x4, "x3": x3, "x2": x2}
    _rl, _cl, out_legacy = run_lowered(mp, feeds)
    res_tl, _ct, out_tileir = run_lowered(mp, feeds, tile_backend="tileir")
    na_parity = True
    na_acc = True
    pairs = [("ny4", x4, "neg"), ("ay4", x4, "abs"),
             ("ny3", x3, "neg"), ("ay3", x3, "abs"),
             ("ny2", x2, "neg"), ("ay2", x2, "abs")]
    for nm, xx, kind in pairs:
        la = np.asarray(out_legacy[nm], dtype=np.float16)
        lb = np.asarray(out_tileir[nm], dtype=np.float16)
        na_parity = na_parity and bool(np.array_equal(la, lb))
        if kind == "neg":
            ref = (-xx).astype(np.float16)
        else:
            ref = np.abs(xx).astype(np.float16)
        na_acc = na_acc and maxabs(la, ref) == 0.0 and maxabs(lb, ref) == 0.0
    check("negabs_tileir_layouts_parity",
          na_parity
          and res_tl.stats.get("tileir_fallback", 1) == 0,
          f"stats={res_tl.stats}")
    check("negabs_tileir_layouts_accuracy", na_acc,
          f"stats={res_tl.stats}")
    print("  negabs tileir stats:", res_tl.stats)

    # NaN / signed-zero semantics for Neg/Abs (rank-4 NCHW).
    xu = np.array([-0.0, 0.0, -1.5, 2.25, float("nan"), 65504.0],
                  dtype=np.float32).reshape(1, 2, 1, 3)
    mp = save_model(tmp, "negabs_nan_zero", [
        helper.make_node("Neg", ["x"], ["nx"]),
        helper.make_node("Abs", ["x"], ["ax"]),
    ], [("x", TensorProto.FLOAT, [1, 2, 1, 3])],
        [("nx", TensorProto.FLOAT, [1, 2, 1, 3]), ("ax", TensorProto.FLOAT, [1, 2, 1, 3])], {})
    res, comp, outs = run_lowered(mp, {"x": xu})
    x16 = xu.astype(np.float16).astype(np.float32)
    check("negabs_nan_zero_accuracy", (np.isnan(outs["nx"]).any() and np.isnan(outs["ax"]).any())
          and np.signbit(np.asarray(outs["nx"][0, 0, 0, 1])).item() is True
          and np.signbit(np.asarray(outs["ax"][0, 0, 0, 0])).item() is False,
          f"neg(+0)={outs['nx'][0,0,0,1]} abs(-0)={outs['ax'][0,0,0,0]}")
    print("  negabs nan/zero stats:", res.stats)

    # Empty tensor rejection (structured E_LOWERING).
    mp_empty = save_model(tmp, "negabs_empty", [
        helper.make_node("Neg", ["x"], ["nx"]),
    ], [("x", TensorProto.FLOAT, [0, 2, 1, 3])],
        [("nx", TensorProto.FLOAT, [0, 2, 1, 3])], {})
    try:
        g = import_onnx(mp_empty, fold_constants=True, verify=True)
        L.lower_graph(g, precision="f16")
        negabs_empty_rejected = False
    except XmnpuError as exc:
        negabs_empty_rejected = (exc.code == "E_LOWERING")
    except Exception as exc:
        negabs_empty_rejected = "empty" in str(exc).lower() or "E_LOWERING" in str(exc)
    check("negabs_empty_rejected", negabs_empty_rejected)

    # Existing NCHW/rank3/rank2 regression (unchanged behavior).
    xu2 = np.array([-0.0, 0.0, -1.5, 2.25], dtype=np.float32).reshape(1, 2, 1, 2)
    mp2 = save_model(tmp, "negabs_nchw_r4b", [
        helper.make_node("Neg", ["x"], ["nx"]),
        helper.make_node("Abs", ["x"], ["ax"]),
    ], [("x", TensorProto.FLOAT, [1, 2, 1, 2])],
        [("nx", TensorProto.FLOAT, [1, 2, 1, 2]), ("ax", TensorProto.FLOAT, [1, 2, 1, 2])], {})
    res2, comp2, outs2 = run_lowered(mp2, {"x": xu2})
    x162 = xu2.astype(np.float16).astype(np.float32)
    check("negabs_nchw_r4b_accuracy",
          maxabs(outs2["nx"], -x162) == 0.0 and maxabs(outs2["ax"], np.abs(x162)) == 0.0)
    # ----------------------------------------------------------------- Relu
    # Relu layout generalization: rank-4 NHWC (Transpose chain), rank-3 NLC
    # and rank-2 NC in both the legacy and TileIR hook paths.
    x4 = (rng.standard_normal((1, 5, 2, 3)) * 2.0).astype(np.float16).astype(np.float32)
    x3 = (rng.standard_normal((2, 3, 5)) * 2.0).astype(np.float16).astype(np.float32)
    x2 = (rng.standard_normal((2, 5)) * 2.0).astype(np.float16).astype(np.float32)
    mp = save_model(tmp, "relu_tileir_layouts", [
        helper.make_node("Transpose", ["x4"], ["t"], perm=[0, 2, 3, 1]),
        helper.make_node("Relu", ["t"], ["h"]),
        helper.make_node("Transpose", ["h"], ["y4"], perm=[0, 3, 1, 2]),
        helper.make_node("Relu", ["x3"], ["y3"]),
        helper.make_node("Relu", ["x2"], ["y2"]),
    ], [("x4", TensorProto.FLOAT, [1, 5, 2, 3]),
        ("x3", TensorProto.FLOAT, [2, 3, 5]),
        ("x2", TensorProto.FLOAT, [2, 5])],
        [("y4", TensorProto.FLOAT, [1, 5, 2, 3]),
         ("y3", TensorProto.FLOAT, [2, 3, 5]),
         ("y2", TensorProto.FLOAT, [2, 5])], {}, opset=14)
    feeds = {"x4": x4, "x3": x3, "x2": x2}
    _rl, _cl, out_legacy = run_lowered(mp, feeds)
    res_tl, _ct, out_tileir = run_lowered(mp, feeds, tile_backend="tileir")
    relu_parity = True
    relu_acc = True
    for nm, xx in (("y4", x4), ("y3", x3), ("y2", x2)):
        la = np.asarray(out_legacy[nm], dtype=np.float16)
        lb = np.asarray(out_tileir[nm], dtype=np.float16)
        ba = la.view(np.uint16).reshape(-1)
        bb = lb.view(np.uint16).reshape(-1)
        only_zero_sign = all((int(a) | int(b)) == 0x8000
                             for a, b in zip(ba, bb) if a != b)
        relu_parity = relu_parity and bool(np.array_equal(la, lb)) and only_zero_sign
        ref = np.maximum(xx, np.float32(0.0)).astype(np.float16)
        relu_acc = (relu_acc and maxabs(la, ref) <= 1e-3
                    and maxabs(lb, ref) <= 1e-3)
    check("relu_tileir_layouts_parity",
          relu_parity
          and res_tl.stats.get("tileir_ops") == 3
          and res_tl.stats.get("tileir_nodes") == 3
          and res_tl.stats.get("tileir_fallback") == 0,
          f"stats={res_tl.stats}")
    check("relu_tileir_layouts_accuracy", relu_acc, f"stats={res_tl.stats}")

    # Relu NCHW regression (legacy only): direct rank-4/rank-2 shapes.
    xr4 = (rng.standard_normal((1, 4, 2, 3)) * 2.0).astype(np.float16).astype(np.float32)
    xr2 = (rng.standard_normal((3, 4)) * 2.0).astype(np.float16).astype(np.float32)
    mp = save_model(tmp, "relu_nchw_regression", [
        helper.make_node("Relu", ["x4"], ["y4"]),
        helper.make_node("Relu", ["x2"], ["y2"]),
    ], [("x4", TensorProto.FLOAT, [1, 4, 2, 3]),
        ("x2", TensorProto.FLOAT, [3, 4])],
        [("y4", TensorProto.FLOAT, [1, 4, 2, 3]),
         ("y2", TensorProto.FLOAT, [3, 4])], {}, opset=14)
    feeds = {"x4": xr4, "x2": xr2}
    _rl, _cl, out_legacy = run_lowered(mp, feeds)
    check("relu_nchw_regression_accuracy",
          maxabs(np.asarray(out_legacy["y4"], dtype=np.float16),
                 np.maximum(xr4, np.float32(0.0)).astype(np.float16)) <= 1e-3
          and maxabs(np.asarray(out_legacy["y2"], dtype=np.float16),
                     np.maximum(xr2, np.float32(0.0)).astype(np.float16)) <= 1e-3,
          "max_abs error")

    # Relu rejection: empty tensor is a structured E_LOWERING.
    mp = save_model(tmp, "relu_empty_rejected", [
        helper.make_node("Relu", ["x"], ["y"]),
    ], [("x", TensorProto.FLOAT, [0, 4])],
        [("y", TensorProto.FLOAT, [0, 4])], {})
    try:
        L.lower_graph(import_onnx(mp, fold_constants=True))
        check("relu_empty_rejected", False, "no exception")
    except XmnpuError as exc:
        check("relu_empty_rejected", exc.code == "E_LOWERING", exc.format()[:120])

    # ----------------------------------------------------------------- Clip
    # Clip layout generalization with both bounds.
    x4 = (rng.standard_normal((1, 5, 2, 3)) * 2.0).astype(np.float16).astype(np.float32)
    x3 = (rng.standard_normal((2, 3, 5)) * 2.0).astype(np.float16).astype(np.float32)
    x2 = (rng.standard_normal((2, 5)) * 2.0).astype(np.float16).astype(np.float32)
    mp = save_model(tmp, "clip_tileir_layouts", [
        helper.make_node("Transpose", ["x4"], ["t"], perm=[0, 2, 3, 1]),
        helper.make_node("Clip", ["t", "cmin", "cmax"], ["h"]),
        helper.make_node("Transpose", ["h"], ["y4"], perm=[0, 3, 1, 2]),
        helper.make_node("Clip", ["x3", "cmin", "cmax"], ["y3"]),
        helper.make_node("Clip", ["x2", "cmin", "cmax"], ["y2"]),
    ], [("x4", TensorProto.FLOAT, [1, 5, 2, 3]),
        ("x3", TensorProto.FLOAT, [2, 3, 5]),
        ("x2", TensorProto.FLOAT, [2, 5])],
        [("y4", TensorProto.FLOAT, [1, 5, 2, 3]),
         ("y3", TensorProto.FLOAT, [2, 3, 5]),
         ("y2", TensorProto.FLOAT, [2, 5])],
        {"cmin": np.asarray([-0.5], dtype=np.float32),
         "cmax": np.asarray([0.5], dtype=np.float32)}, opset=14)
    feeds = {"x4": x4, "x3": x3, "x2": x2}
    _rl, _cl, out_legacy = run_lowered(mp, feeds)
    res_tl, _ct, out_tileir = run_lowered(mp, feeds, tile_backend="tileir")
    clip_parity = True
    clip_acc = True
    for nm, xx in (("y4", x4), ("y3", x3), ("y2", x2)):
        la = np.asarray(out_legacy[nm], dtype=np.float16)
        lb = np.asarray(out_tileir[nm], dtype=np.float16)
        clip_parity = clip_parity and bool(np.array_equal(la, lb))
        ref = np.clip(xx, -0.5, 0.5).astype(np.float16)
        clip_acc = (clip_acc and maxabs(la, ref) <= 1e-3
                    and maxabs(lb, ref) <= 1e-3)
    check("clip_tileir_layouts_parity",
          clip_parity
          and res_tl.stats.get("tileir_ops") == 3
          and res_tl.stats.get("tileir_nodes") == 3
          and res_tl.stats.get("tileir_fallback") == 0,
          f"stats={res_tl.stats}")
    check("clip_tileir_layouts_accuracy", clip_acc, f"stats={res_tl.stats}")

    # Clip lo/hi one-sided bounds and no-bounds (zero-copy) regression.
    xn = (rng.standard_normal((2, 4)) * 2.0).astype(np.float16).astype(np.float32)
    mp = save_model(tmp, "clip_bounds_variants", [
        helper.make_node("Clip", ["x", "cmin_lo"], ["ylo"]),
        helper.make_node("Clip", ["x", "", "cmax_hi"], ["yhi"]),
        helper.make_node("Clip", ["x"], ["yno"]),
    ], [("x", TensorProto.FLOAT, [2, 4])],
        [("ylo", TensorProto.FLOAT, [2, 4]),
         ("yhi", TensorProto.FLOAT, [2, 4]),
         ("yno", TensorProto.FLOAT, [2, 4])],
        {"cmin_lo": np.asarray([0.0], dtype=np.float32),
         "cmax_hi": np.asarray([0.0], dtype=np.float32)}, opset=14)
    feeds = {"x": xn}
    _rl, _cl, outs = run_lowered(mp, feeds)
    check("clip_lo_only_accuracy",
          maxabs(np.asarray(outs["ylo"], dtype=np.float16),
                 np.clip(xn, 0.0, None).astype(np.float16)) <= 1e-3,
          "lo-only")
    check("clip_hi_only_accuracy",
          maxabs(np.asarray(outs["yhi"], dtype=np.float16),
                 np.clip(xn, None, 0.0).astype(np.float16)) <= 1e-3,
          "hi-only")
    check("clip_no_bounds_zero_copy",
          np.array_equal(np.asarray(outs["yno"], dtype=np.float16),
                         xn.astype(np.float16)),
          "no-bounds")

    # Clip input-form bounds (ONNX Clip inputs) and TileIR parity.
    cmin = np.asarray([-0.25], dtype=np.float32)
    cmax = np.asarray([0.25], dtype=np.float32)
    mp = save_model(tmp, "clip_input_bounds", [
        helper.make_node("Clip", ["x", "cmin", "cmax"], ["y"]),
    ], [("x", TensorProto.FLOAT, [2, 4])],
        [("y", TensorProto.FLOAT, [2, 4])],
        {"cmin": cmin, "cmax": cmax}, opset=14)
    feeds = {"x": xn}
    _rl, _cl, out_legacy = run_lowered(mp, feeds)
    res_tl, _ct, out_tileir = run_lowered(mp, feeds, tile_backend="tileir")
    check("clip_input_bounds_parity",
          np.array_equal(np.asarray(out_legacy["y"], dtype=np.float16),
                         np.asarray(out_tileir["y"], dtype=np.float16))
          and res_tl.stats.get("tileir_ops") == 1
          and res_tl.stats.get("tileir_nodes") == 1
          and res_tl.stats.get("tileir_fallback") == 0,
          f"stats={res_tl.stats}")

    # Clip rejection: empty tensor is a structured E_LOWERING.
    mp = save_model(tmp, "clip_empty_rejected", [
        helper.make_node("Clip", ["x"], ["y"]),
    ], [("x", TensorProto.FLOAT, [0, 4])],
        [("y", TensorProto.FLOAT, [0, 4])], {})
    try:
        L.lower_graph(import_onnx(mp, fold_constants=True))
        check("clip_empty_rejected", False, "no exception")
    except XmnpuError as exc:
        check("clip_empty_rejected", exc.code == "E_LOWERING", exc.format()[:120])

    # ------------------------------------------- P1 LayerNorm host lowering
    # Channel-axis ReduceMean (axis=-1/C, keepdims 0/1) + non-const broadcast.
    # Rank-2 [N,C] keepdims=1: mean shape [N,1], rows=N scalars.
    x2 = rng.standard_normal((2, 5)).astype(np.float16).astype(np.float32)
    mp = save_model(tmp, "reducemean_c_r2_keep1", [
        helper.make_node("ReduceMean", ["x"], ["y"], axes=[1], keepdims=1),
    ], [("x", TensorProto.FLOAT, [2, 5])], [("y", TensorProto.FLOAT, [2, 1])], {})
    _r, _c, outs = run_lowered(mp, {"x": x2})
    ref = x2.mean(axis=1, keepdims=True).astype(np.float16).astype(np.float32)
    err = maxabs(outs["y"], ref)
    check("reducemean_c_rank2_keep1", err <= 2e-3 and outs["y"].shape == (2, 1),
          f"max_abs={err:.6f} shape={outs['y'].shape}")

    # Rank-3 [N,L,C] keepdims=1 and keepdims=0 (channel axis=2).
    x3 = rng.standard_normal((2, 3, 5)).astype(np.float16).astype(np.float32)
    mp = save_model(tmp, "reducemean_c_r3_keep1", [
        helper.make_node("ReduceMean", ["x"], ["y"], axes=[2], keepdims=1),
    ], [("x", TensorProto.FLOAT, [2, 3, 5])], [("y", TensorProto.FLOAT, [2, 3, 1])], {})
    _r, _c, outs = run_lowered(mp, {"x": x3})
    ref = x3.mean(axis=2, keepdims=True).astype(np.float16).astype(np.float32)
    err = maxabs(outs["y"], ref)
    check("reducemean_c_rank3_keep1", err <= 2e-3 and outs["y"].shape == (2, 3, 1),
          f"max_abs={err:.6f} shape={outs['y'].shape}")
    mp = save_model(tmp, "reducemean_c_r3_keep0", [
        helper.make_node("ReduceMean", ["x"], ["y"], axes=[-1], keepdims=0),
    ], [("x", TensorProto.FLOAT, [2, 3, 5])], [("y", TensorProto.FLOAT, [2, 3])], {})
    _r, _c, outs = run_lowered(mp, {"x": x3})
    ref = x3.mean(axis=-1, keepdims=False).astype(np.float16).astype(np.float32)
    err = maxabs(outs["y"], ref)
    check("reducemean_c_rank3_keep0", err <= 2e-3 and outs["y"].shape == (2, 3),
          f"max_abs={err:.6f} shape={outs['y'].shape}")

    # Rank-4 [N,C,H,W] channel-axis keepdims=1 (ONNX axis=1). Rows=N*H*W scalars.
    x4 = rng.standard_normal((1, 5, 2, 2)).astype(np.float16).astype(np.float32)
    mp = save_model(tmp, "reducemean_c_r4_keep1", [
        helper.make_node("ReduceMean", ["x"], ["y"], axes=[1], keepdims=1),
    ], [("x", TensorProto.FLOAT, [1, 5, 2, 2])], [("y", TensorProto.FLOAT, [1, 1, 2, 2])], {})
    _r, _c, outs = run_lowered(mp, {"x": x4})
    ref = x4.mean(axis=1, keepdims=True).astype(np.float16).astype(np.float32)
    err = maxabs(outs["y"], ref)
    check("reducemean_c_rank4_keep1", err <= 3e-3 and outs["y"].shape == (1, 1, 2, 2),
          f"max_abs={err:.6f} shape={outs['y'].shape}")

    # Unsupported: rank-2 channel-axis keepdims=0 would produce rank-1 carrier.
    mp = save_model(tmp, "reducemean_c_r2_keep0_rej", [
        helper.make_node("ReduceMean", ["x"], ["y"], axes=[1], keepdims=0),
    ], [("x", TensorProto.FLOAT, [2, 5])], [("y", TensorProto.FLOAT, [2])], {})
    try:
        L.lower_graph(import_onnx(mp, fold_constants=True))
        check("reducemean_c_rank2_keep0_rejected", False, "no exception")
    except XmnpuError as exc:
        check("reducemean_c_rank2_keep0_rejected", exc.code == "E_LOWERING",
              exc.format()[:160])

    # Non-const elementwise broadcast: [1,C]+[N,C], [N,1]+[N,C], [1,C,1,1]+[N,C,H,W].
    a = rng.standard_normal((1, 5)).astype(np.float16).astype(np.float32)
    b = rng.standard_normal((2, 5)).astype(np.float16).astype(np.float32)
    mp = save_model(tmp, "bc_r2_1c", [helper.make_node("Add", ["a", "b"], ["y"])],
                    [("a", TensorProto.FLOAT, [1, 5]), ("b", TensorProto.FLOAT, [2, 5])],
                    [("y", TensorProto.FLOAT, [2, 5])], {})
    _r, _c, outs = run_lowered(mp, {"a": a, "b": b})
    check("broadcast_r2_1c_add", maxabs(outs["y"], a + b) <= 1e-3,
          f"max_abs={maxabs(outs['y'], a+b):.6f}")
    a1 = rng.standard_normal((2, 1)).astype(np.float16).astype(np.float32)
    mp = save_model(tmp, "bc_r2_n1", [helper.make_node("Mul", ["a", "b"], ["y"])],
                    [("a", TensorProto.FLOAT, [2, 1]), ("b", TensorProto.FLOAT, [2, 5])],
                    [("y", TensorProto.FLOAT, [2, 5])], {})
    _r, _c, outs = run_lowered(mp, {"a": a1, "b": b})
    check("broadcast_r2_n1_mul", maxabs(outs["y"], a1 * b) <= 1e-3,
          f"max_abs={maxabs(outs['y'], a1*b):.6f}")
    a4 = rng.standard_normal((1, 3, 1, 1)).astype(np.float16).astype(np.float32)
    b4 = rng.standard_normal((2, 3, 4, 4)).astype(np.float16).astype(np.float32)
    mp = save_model(tmp, "bc_r4_c", [helper.make_node("Sub", ["b", "a"], ["y"])],
                    [("a", TensorProto.FLOAT, [1, 3, 1, 1]), ("b", TensorProto.FLOAT, [2, 3, 4, 4])],
                    [("y", TensorProto.FLOAT, [2, 3, 4, 4])], {})
    _r, _c, outs = run_lowered(mp, {"a": a4, "b": b4})
    check("broadcast_r4_c_sub", maxabs(outs["y"], b4 - a4) <= 2e-3,
          f"max_abs={maxabs(outs['y'], b4-a4):.6f}")

    # Rank-4 scalar non-const broadcast [1,1,1,1] -> [N,C,H,W] (claimed supported; was dead code path).
    as4 = rng.standard_normal((1, 1, 1, 1)).astype(np.float16).astype(np.float32)
    b4s = rng.standard_normal((2, 3, 2, 2)).astype(np.float16).astype(np.float32)
    mp = save_model(tmp, "bc_r4_scalar", [helper.make_node("Add", ["a", "b"], ["y"])],
                    [("a", TensorProto.FLOAT, [1, 1, 1, 1]), ("b", TensorProto.FLOAT, [2, 3, 2, 2])],
                    [("y", TensorProto.FLOAT, [2, 3, 2, 2])], {})
    _r, _c, outs = run_lowered(mp, {"a": as4, "b": b4s})
    check("broadcast_r4_scalar_1111_add", maxabs(outs["y"], as4 + b4s) <= 2e-3,
          f"max_abs={maxabs(outs['y'], as4+b4s):.6f}")

    # Rank-2 scalar non-const broadcast [1,1] -> [N,C].
    as2 = rng.standard_normal((1, 1)).astype(np.float16).astype(np.float32)
    b2s = rng.standard_normal((2, 5)).astype(np.float16).astype(np.float32)
    mp = save_model(tmp, "bc_r2_scalar", [helper.make_node("Mul", ["a", "b"], ["y"])],
                    [("a", TensorProto.FLOAT, [1, 1]), ("b", TensorProto.FLOAT, [2, 5])],
                    [("y", TensorProto.FLOAT, [2, 5])], {})
    _r, _c, outs = run_lowered(mp, {"a": as2, "b": b2s})
    check("broadcast_r2_scalar_11_mul", maxabs(outs["y"], as2 * b2s) <= 1e-3,
          f"max_abs={maxabs(outs['y'], as2*b2s):.6f}")


    # Fail-closed semantics (lead review): dynamic non-const Div denominator must NOT be
    # silently accepted when not provably positive (old behavior was E_LOWERING).
    mp = save_model(tmp, "div_dynamic_nonpositive_rej", [helper.make_node("Div", ["a", "b"], ["y"])],
                    [("a", TensorProto.FLOAT, [2, 5]), ("b", TensorProto.FLOAT, [2, 5])],
                    [("y", TensorProto.FLOAT, [2, 5])], {})
    try:
        L.lower_graph(import_onnx(mp, fold_constants=True))
        check("div_dynamic_nonpositive_rejected", False, "no exception")
    except XmnpuError as exc:
        check("div_dynamic_nonpositive_rejected", exc.code == "E_LOWERING", exc.format()[:180])

    # Sqrt of non-provably-positive input must be rejected (ONNX negative sqrt is NaN).
    mp = save_model(tmp, "sqrt_unknown_sign_rej", [helper.make_node("Sqrt", ["x"], ["y"])],
                    [("x", TensorProto.FLOAT, [2, 5])], [("y", TensorProto.FLOAT, [2, 5])], {})
    try:
        L.lower_graph(import_onnx(mp, fold_constants=True))
        check("sqrt_unknown_sign_rejected", False, "no exception")
    except XmnpuError as exc:
        check("sqrt_unknown_sign_rejected", exc.code == "E_LOWERING", exc.format()[:180])

    # Real ONNX LayerNormalization end-to-end (importer -> lowering -> interpret) vs ReferenceEvaluator.
    # Covers rank2 [2,5] axis=1/-1, rank3 [2,3,4] axis=-1, f16, with/without bias, eps=1e-5.
    def _run_ln_case(name, xshape, axis, with_bias, eps=1e-5):
        if ReferenceEvaluator is None:
            check(name + "_skipped_no_ref", False, "onnx.reference.ReferenceEvaluator unavailable")
            return
        C = xshape[axis]
        x = rng.standard_normal(xshape).astype(np.float16).astype(np.float32)
        scale = (rng.standard_normal((C,)).astype(np.float16).astype(np.float32) * 0.1 + 1.0)
        bias = (rng.standard_normal((C,)).astype(np.float16).astype(np.float32) * 0.01) if with_bias else None
        ins = [("x", TensorProto.FLOAT, list(xshape)),
               ("scale", TensorProto.FLOAT, [C])]
        inits = {"scale": scale}
        input_names = ["x", "scale"]
        if with_bias:
            ins.append(("bias", TensorProto.FLOAT, [C]))
            inits["bias"] = bias
            input_names.append("bias")
        node = helper.make_node("LayerNormalization", input_names, ["y"], axis=axis, epsilon=eps)
        mp = save_model(tmp, name, [node], ins, [("y", TensorProto.FLOAT, list(xshape))], inits, opset=17)
        # Reference
        ref_sess = ReferenceEvaluator(mp)
        feed = {"x": x, "scale": scale}
        if with_bias:
            feed["bias"] = bias
        ref_y = np.asarray(ref_sess.run(None, feed)[0]).astype(np.float32)
        # Our path (importer -> lowering -> compile/interpret)
        g_ln = import_onnx(mp, fold_constants=True)
        res = L.lower_graph(g_ln, precision="f16")
        ir = copy.deepcopy(res.legacy_ir)
        # Only pack runtime graph inputs (scale/bias are initializers/consts -> folded).
        for iname, ent in res.io_layout["inputs"].items():
            assert iname in feed, (iname, list(feed.keys()))
            raw = L.pack_input(ent, np.asarray(feed[iname])).tobytes()
            hit = [it for it in ir["inputs"] if it["name"] == ent["buffer"]]
            assert len(hit) == 1, (iname, ent)
            hit[0]["init"] = "hex:" + raw.hex()
            hit[0]["bytes"] = len(raw)
        comp = GC.compile_graph(ir)
        env = GC.interpret(ir, comp)
        got = L.unpack_output(res.io_layout["outputs"]["y"], env[res.io_layout["outputs"]["y"]["buffer"]]).astype(np.float32)
        err = float(np.max(np.abs(got - ref_y))) if got.size else 0.0
        # f16 LN: bound must catch wrong axis/broadcast (O(0.1)+) but allow f16 rounding.
        # Report actual error; do not loosen to mask bugs.
        ok = (got.shape == ref_y.shape) and (err <= 3e-2)
        check(name, ok, f"max_abs={err:.6f} shape={got.shape} ref_shape={ref_y.shape}")

    _run_ln_case("ln_onnx_r2_axis_neg1_bias", (2, 5), -1, True)
    _run_ln_case("ln_onnx_r2_axis_neg1_nobias", (2, 5), -1, False)
    _run_ln_case("ln_onnx_r2_axis1_bias", (2, 5), 1, True)
    _run_ln_case("ln_onnx_r3_axis_neg1_bias", (2, 3, 4), -1, True)
    _run_ln_case("ln_onnx_r3_axis_neg1_nobias", (2, 3, 4), -1, False)
    # LayerNorm-like end-to-end graph (standard axis=-1/C, f16): mean/var -> norm -> affine.
    # Covers: ReduceMean(channel axis), Sub/Mul with non-const broadcast, Pow(const=2),
    # Add(const eps), Sqrt, Div(non-const positive denom via rsqrt path), Add/Mul affine.
    eps = np.array([1e-5], dtype=np.float32)
    scale = np.ones((1, 5), dtype=np.float32) * 1.1
    bias = np.full((1, 5), 0.05, dtype=np.float32)
    two = np.array([2.0], dtype=np.float32)
    xln = rng.standard_normal((2, 5)).astype(np.float16).astype(np.float32)
    mp = save_model(tmp, "layernorm_like_r2", [
        helper.make_node("ReduceMean", ["x"], ["mean"], axes=[-1], keepdims=1),
        helper.make_node("Sub", ["x", "mean"], ["xc"]),
        helper.make_node("Pow", ["xc", "two"], ["sq"]),
        helper.make_node("ReduceMean", ["sq"], ["var"], axes=[-1], keepdims=1),
        helper.make_node("Add", ["var", "eps"], ["var_eps"]),
        helper.make_node("Sqrt", ["var_eps"], ["std"]),
        helper.make_node("Div", ["xc", "std"], ["norm"]),
        helper.make_node("Mul", ["norm", "scale"], ["scaled"]),
        helper.make_node("Add", ["scaled", "bias"], ["y"]),
    ], [("x", TensorProto.FLOAT, [2, 5])],
        [("y", TensorProto.FLOAT, [2, 5])],
        {"eps": eps, "scale": scale, "bias": bias, "two": two})
    res_ln, _c, outs = run_lowered(mp, {"x": xln})
    mean = xln.mean(axis=-1, keepdims=True)
    var = ((xln - mean) ** 2).mean(axis=-1, keepdims=True)
    ref_ln = ((xln - mean) / np.sqrt(var + eps)) * scale + bias
    err = maxabs(outs["y"], ref_ln.astype(np.float16).astype(np.float32))
    # f16 LN accumulates error across mean/var/rsqrt/div/affine; bound is loose but
    # catches wrong-axis/wrong-broadcast regressions (those give O(0.1+) or shape errors).
    check("layernorm_like_r2_accuracy", err <= 5e-2 and outs["y"].shape == (2, 5),
          f"max_abs={err:.6f} shape={outs['y'].shape}")
    check("layernorm_like_r2_lowered_ops",
          all(op in L.LOWERING_OPS for op in ("Pow", "Sqrt", "Div", "ReduceMean")),
          f"LOWERING_OPS missing")

    # Rank-3 LayerNorm-like [N,L,C] (common transformer shape) exercises rank-3
    # channel-axis reduce keepdims0/1 and [1,1,C]/[N,L,1] broadcast.
    xln3 = rng.standard_normal((2, 3, 4)).astype(np.float16).astype(np.float32)
    scale3 = np.ones((1, 1, 4), dtype=np.float32) * 0.9
    bias3 = np.zeros((1, 1, 4), dtype=np.float32)
    mp = save_model(tmp, "layernorm_like_r3", [
        helper.make_node("ReduceMean", ["x"], ["mean"], axes=[-1], keepdims=1),
        helper.make_node("Sub", ["x", "mean"], ["xc"]),
        helper.make_node("Pow", ["xc", "two"], ["sq"]),
        helper.make_node("ReduceMean", ["sq"], ["var"], axes=[-1], keepdims=1),
        helper.make_node("Add", ["var", "eps"], ["var_eps"]),
        helper.make_node("Sqrt", ["var_eps"], ["std"]),
        helper.make_node("Div", ["xc", "std"], ["norm"]),
        helper.make_node("Mul", ["norm", "scale"], ["scaled"]),
        helper.make_node("Add", ["scaled", "bias"], ["y"]),
    ], [("x", TensorProto.FLOAT, [2, 3, 4])],
        [("y", TensorProto.FLOAT, [2, 3, 4])],
        {"eps": eps, "scale": scale3, "bias": bias3, "two": two})
    _r, _c, outs = run_lowered(mp, {"x": xln3})
    mean = xln3.mean(axis=-1, keepdims=True)
    var = ((xln3 - mean) ** 2).mean(axis=-1, keepdims=True)
    ref_ln3 = ((xln3 - mean) / np.sqrt(var + eps)) * scale3 + bias3
    err = maxabs(outs["y"], ref_ln3.astype(np.float16).astype(np.float32))
    check("layernorm_like_r3_accuracy", err <= 6e-2 and outs["y"].shape == (2, 3, 4),
          f"max_abs={err:.6f} shape={outs['y'].shape}")

    print(f"\nSUMMARY {PASS} passed, {FAIL} failed")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
