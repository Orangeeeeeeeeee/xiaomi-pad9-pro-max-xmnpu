#!/usr/bin/env python3
"""P1 Stage D: ONNX ConvTranspose rank-4 NCHW batch N>1 host-lowering regression.

Scope: ConvTranspose rank-4 NCHW [N,C,H,W], f16, **N>1** (N=2/3), static shape,
const weights/bias, auto_pad=NOTSET.  Geometries covered: stride1 basic, stride2
upsampling, output_padding, dilation, group, depthwise (group=C), asymmetric
pads, bias/no-bias, plus an N=1 regression guard and a rank-3 ConvTranspose1d
fail-closed guard.  N>1 is lowered per-batch: the CT stride zero-insertion
(upsampling) and the equivalent grouped Conv both run per batch and the results
are concatenated back, so each batch is numerically identical to an independent
N=1 run (verified by the per-batch-independence case).  N=1 behaviour is
byte-identical to the pre-batch single-image path.

rank-3 ConvTranspose1d N>1 remains fail-closed (E_LOWERING, structured
diagnostic) — it is NOT silently passed through an unverified path.

Numeric reference is an independent numpy fp64 scatter-add ConvTranspose
(not a Conv reference); comparison runs through the lowered legacy xkg IR
interpreted by xmnpu_graph_compiler (f16 path).  Tolerance accounts for f16
rounding (atol 2e-2, depthwise 3e-2); actual max errors are printed.

No device, no NPU, no guard/preflight/ELF/kernel-lib changes.
"""
from __future__ import annotations

import copy
import os
import sys
import tempfile

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from xmnpu_ir import XmnpuError  # noqa: E402
from xmnpu_onnx_importer import import_onnx  # noqa: E402
import xmnpu_graph_compiler as GC  # noqa: E402
import xmnpu_lowering as L  # noqa: E402

PASS = 0
FAIL = 0
ATOL = 2e-2
DW_ATOL = 3e-2


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"PASS  {name}")
    else:
        FAIL += 1
        print(f"FAIL  {name}  {detail}")
    return bool(cond)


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


def run_lowered(model_path, feeds):
    """ONNX -> IR v2 -> P1 lowering -> legacy compile -> interpret."""
    g = import_onnx(model_path, fold_constants=True, verify=True)
    res = L.lower_graph(g, precision="f16")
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


def ct_out_shape(x_shape, w_shape, strides, pads, dilations, output_padding, group):
    n, _, h, w = x_shape
    _, ocg, kh, kw = w_shape
    sh, sw = strides
    dh, dw = dilations
    pt, pl, pb, pr = pads
    oph, opw = output_padding
    oh = sh * (h - 1) + oph + dh * (kh - 1) + 1 - pt - pb
    ow = sw * (w - 1) + opw + dw * (kw - 1) + 1 - pl - pr
    return (n, ocg * group, oh, ow)


def ref_convtranspose(x, w, b=None, strides=(1, 1), pads=(0, 0, 0, 0),
                      dilations=(1, 1), group=1, output_padding=(0, 0)):
    """Direct ONNX ConvTranspose reference (fp64 accumulate), scatter-add."""
    x = np.asarray(x, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    n, cin, h, ww = x.shape
    cin_w, ocg, kh, kw = w.shape
    assert cin_w == cin and cin % group == 0
    sh, sw = strides
    dh, dw = dilations
    pt, pl, pb, pr = pads
    oph, opw = output_padding
    oh = sh * (h - 1) + oph + dh * (kh - 1) + 1 - pt - pb
    ow = sw * (ww - 1) + opw + dw * (kw - 1) + 1 - pl - pr
    oc = ocg * group
    icg = cin // group
    out = np.zeros((n, oc, oh, ow), dtype=np.float64)
    for ni in range(n):
        for g in range(group):
            c0 = g * icg
            o0 = g * ocg
            for ic in range(icg):
                for iy in range(h):
                    for ix in range(ww):
                        xv = x[ni, c0 + ic, iy, ix]
                        for ky in range(kh):
                            oy = iy * sh - pt + ky * dh
                            if oy < 0 or oy >= oh:
                                continue
                            for kx in range(kw):
                                ox = ix * sw - pl + kx * dw
                                if ox < 0 or ox >= ow:
                                    continue
                                out[ni, o0:o0 + ocg, oy, ox] += xv * w[c0 + ic, :, ky, kx]
    if b is not None:
        out += np.asarray(b, dtype=np.float64).reshape(1, oc, 1, 1)
    return out.astype(np.float32)


def maxabs(a, b):
    return float(np.max(np.abs(np.asarray(a, dtype=np.float32)
                               - np.asarray(b, dtype=np.float32))))


def ct_model(tmp, name, x_shape, w, bias=None, *, strides=(1, 1), pads=(0, 0, 0, 0),
             dilations=(1, 1), group=1, output_padding=(0, 0), node_name=None):
    w = np.asarray(w, dtype=np.float32)
    out_shape = ct_out_shape(x_shape, w.shape, strides, pads, dilations, output_padding, group)
    ins = ["x", "w"] + (["b"] if bias is not None else [])
    inits = {"w": w}
    if bias is not None:
        inits["b"] = np.asarray(bias, dtype=np.float32)
    node = helper.make_node(
        "ConvTranspose", ins, ["y"], name=node_name or name,
        strides=list(strides), pads=list(pads), dilations=list(dilations),
        group=int(group), output_padding=list(output_padding),
        kernel_shape=list(w.shape[2:]),
    )
    return save_model(tmp, name, [node],
                      [("x", TensorProto.FLOAT, list(x_shape))],
                      [("y", TensorProto.FLOAT, list(out_shape))], inits)


def check_case(name, path, feeds, ref, tol=ATOL):
    """Lower + interpret, check shape and accuracy; return max_abs."""
    res, _comp, outs = run_lowered(path, feeds)
    got = outs["y"]
    shape_ok = tuple(got.shape) == tuple(ref.shape)
    err = maxabs(got, ref) if shape_ok else float("inf")
    check(name + "_shape", shape_ok, f"got={got.shape} expected={ref.shape}")
    check(name + "_accuracy", err <= tol, f"max_abs={err:.6g} (tol={tol:g})")
    print(f"    {name}: max_abs={err:.6g} shape={tuple(got.shape)}")
    return err


def main():
    rng = np.random.default_rng(20261225)
    with tempfile.TemporaryDirectory() as tmp:
        # 1) N=2 stride1 basic (with bias)
        x = rng.standard_normal((2, 3, 5, 5), dtype=np.float32) * 0.5
        w = rng.standard_normal((3, 4, 3, 3), dtype=np.float32) * 0.2
        b = rng.standard_normal((4,), dtype=np.float32) * 0.1
        p = ct_model(tmp, "ct_n2_s1", x.shape, w, b, strides=(1, 1), pads=(0, 0, 0, 0))
        ref = ref_convtranspose(x, w, b, strides=(1, 1))
        check_case("ct_batch N=2 stride1 basic", p, {"x": x}, ref)

        # 2) N=3 stride1 with pad1 (same-size output)
        x = rng.standard_normal((3, 2, 4, 4), dtype=np.float32) * 0.5
        w = rng.standard_normal((2, 3, 3, 3), dtype=np.float32) * 0.2
        b = rng.standard_normal((3,), dtype=np.float32) * 0.1
        p = ct_model(tmp, "ct_n3_s1p1", x.shape, w, b, strides=(1, 1), pads=(1, 1, 1, 1))
        ref = ref_convtranspose(x, w, b, strides=(1, 1), pads=(1, 1, 1, 1))
        check_case("ct_batch N=3 stride1 pad1", p, {"x": x}, ref)

        # 3) N=2 stride2 upsampling
        x = rng.standard_normal((2, 3, 4, 5), dtype=np.float32) * 0.5
        w = rng.standard_normal((3, 4, 3, 3), dtype=np.float32) * 0.2
        b = rng.standard_normal((4,), dtype=np.float32) * 0.1
        p = ct_model(tmp, "ct_n2_s2", x.shape, w, b, strides=(2, 2), pads=(1, 1, 1, 1))
        ref = ref_convtranspose(x, w, b, strides=(2, 2), pads=(1, 1, 1, 1))
        check_case("ct_batch N=2 stride2", p, {"x": x}, ref)

        # 4) N=2 output_padding
        x = rng.standard_normal((2, 2, 4, 4), dtype=np.float32) * 0.5
        w = rng.standard_normal((2, 3, 3, 3), dtype=np.float32) * 0.2
        b = rng.standard_normal((3,), dtype=np.float32) * 0.1
        p = ct_model(tmp, "ct_n2_opad", x.shape, w, b, strides=(2, 2), pads=(1, 1, 1, 1),
                     output_padding=(1, 1))
        ref = ref_convtranspose(x, w, b, strides=(2, 2), pads=(1, 1, 1, 1),
                                output_padding=(1, 1))
        check_case("ct_batch N=2 output_padding", p, {"x": x}, ref)

        # 5) N=2 dilation
        x = rng.standard_normal((2, 2, 4, 4), dtype=np.float32) * 0.5
        w = rng.standard_normal((2, 3, 3, 3), dtype=np.float32) * 0.2
        b = rng.standard_normal((3,), dtype=np.float32) * 0.1
        p = ct_model(tmp, "ct_n2_dil", x.shape, w, b, strides=(1, 1), pads=(1, 1, 1, 1),
                     dilations=(2, 2))
        ref = ref_convtranspose(x, w, b, strides=(1, 1), pads=(1, 1, 1, 1), dilations=(2, 2))
        check_case("ct_batch N=2 dilation", p, {"x": x}, ref)

        # 6) N=2 group=2
        x = rng.standard_normal((2, 4, 5, 5), dtype=np.float32) * 0.5
        w = rng.standard_normal((4, 2, 3, 3), dtype=np.float32) * 0.2  # C=4 OC=4 G=2 -> OCg=2
        b = rng.standard_normal((4,), dtype=np.float32) * 0.1
        p = ct_model(tmp, "ct_n2_g2", x.shape, w, b, strides=(1, 1), group=2)
        ref = ref_convtranspose(x, w, b, strides=(1, 1), group=2)
        check_case("ct_batch N=2 group2", p, {"x": x}, ref)

        # 7) N=2 depthwise (group=C)
        x = rng.standard_normal((2, 2, 5, 5), dtype=np.float32) * 0.5
        w = rng.standard_normal((2, 1, 3, 3), dtype=np.float32) * 0.2  # C=2 OC=2 G=2 -> OCg=1
        b = rng.standard_normal((2,), dtype=np.float32) * 0.1
        p = ct_model(tmp, "ct_n2_dw", x.shape, w, b, strides=(1, 1), pads=(1, 1, 1, 1), group=2)
        ref = ref_convtranspose(x, w, b, strides=(1, 1), pads=(1, 1, 1, 1), group=2)
        check_case("ct_batch N=2 depthwise", p, {"x": x}, ref, tol=DW_ATOL)

        # 8) N=2 asymmetric pads
        x = rng.standard_normal((2, 2, 5, 5), dtype=np.float32) * 0.5
        w = rng.standard_normal((2, 3, 3, 3), dtype=np.float32) * 0.2
        b = rng.standard_normal((3,), dtype=np.float32) * 0.1
        p = ct_model(tmp, "ct_n2_asym", x.shape, w, b, strides=(1, 1), pads=(1, 2, 0, 1))
        ref = ref_convtranspose(x, w, b, strides=(1, 1), pads=(1, 2, 0, 1))
        check_case("ct_batch N=2 asym-pad", p, {"x": x}, ref)

        # 9) N=2 no bias
        x = rng.standard_normal((2, 3, 5, 5), dtype=np.float32) * 0.5
        w = rng.standard_normal((3, 4, 3, 3), dtype=np.float32) * 0.2
        p = ct_model(tmp, "ct_n2_nobias", x.shape, w, None, strides=(1, 1))
        ref = ref_convtranspose(x, w, None, strides=(1, 1))
        check_case("ct_batch N=2 no-bias", p, {"x": x}, ref)

        # 10) N=1 regression guard — pre-batch single-image behaviour unchanged
        x = rng.standard_normal((1, 3, 5, 5), dtype=np.float32) * 0.5
        w = rng.standard_normal((3, 4, 3, 3), dtype=np.float32) * 0.2
        b = rng.standard_normal((4,), dtype=np.float32) * 0.1
        p = ct_model(tmp, "ct_n1_sanity", x.shape, w, b, strides=(1, 1))
        ref = ref_convtranspose(x, w, b, strides=(1, 1))
        check_case("ct_batch N=1 sanity", p, {"x": x}, ref)

        # 11) rank-3 ConvTranspose1d N>1 remains fail-closed (not silently passed)
        try:
            x3 = rng.standard_normal((2, 2, 4), dtype=np.float32)
            w3 = rng.standard_normal((2, 2, 3), dtype=np.float32)
            node = helper.make_node("ConvTranspose", ["x", "w"], ["y"], kernel_shape=[3],
                                    pads=[1, 1], strides=[1])
            graph = helper.make_graph([node], "g",
                                      [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 2, 4])],
                                      [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 2, 4])],
                                      [numpy_helper.from_array(w3, "w")])
            m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)]); m.ir_version = 8
            onnx.checker.check_model(m)
            p3 = os.path.join(tmp, "ct1d.onnx"); onnx.save(m, p3)
            L.lower_graph(import_onnx(p3), precision="f16")
            check("ct1d rank3 N>1 rejected", False, "no exception")
        except XmnpuError as e:
            check("ct1d rank3 N>1 rejected E_LOWERING",
                  e.code == "E_LOWERING" and "Stage A supports ConvTranspose1d N=1 only" in str(e),
                  f"code={e.code} msg={e}")

        # 12) per-batch independence: N=2 output[n] == independent N=1 run on x[n:n+1]
        x = rng.standard_normal((2, 3, 5, 5), dtype=np.float32) * 0.5
        w = rng.standard_normal((3, 4, 3, 3), dtype=np.float32) * 0.2
        b = rng.standard_normal((4,), dtype=np.float32) * 0.1
        p2 = ct_model(tmp, "ct_indep_n2", (2, 3, 5, 5), w, b, strides=(1, 1))
        _, _c2, outs2 = run_lowered(p2, {"x": x})
        got2 = outs2["y"]
        p1 = ct_model(tmp, "ct_indep_n1", (1, 3, 5, 5), w, b, strides=(1, 1))
        _, _c1a, outs1a = run_lowered(p1, {"x": x[0:1]})
        _, _c1b, outs1b = run_lowered(p1, {"x": x[1:2]})
        e0 = maxabs(got2[0], outs1a["y"])
        e1 = maxabs(got2[1], outs1b["y"])
        check("ct_batch per-batch independence (max_abs=%.4g / %.4g)" % (e0, e1),
              e0 <= ATOL and e1 <= ATOL, f"e0={e0} e1={e1}")

        # 13) N=3 stride2 group=2 combination
        x = rng.standard_normal((3, 4, 4, 4), dtype=np.float32) * 0.5
        w = rng.standard_normal((4, 2, 3, 3), dtype=np.float32) * 0.2  # C=4 OC=4 G=2 -> OCg=2
        b = rng.standard_normal((4,), dtype=np.float32) * 0.1
        p = ct_model(tmp, "ct_n3_s2g2", x.shape, w, b, strides=(2, 2), pads=(1, 1, 1, 1), group=2)
        ref = ref_convtranspose(x, w, b, strides=(2, 2), pads=(1, 1, 1, 1), group=2)
        check_case("ct_batch N=3 stride2 group2", p, {"x": x}, ref)

    print(f"\nRESULT: {PASS} passed, {FAIL} failed")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())