#!/usr/bin/env python3
"""P1 lowering ConvTranspose (stride=1) host-only tests.

ONNX ConvTranspose (rank-4 NCHW, N>=1 f16 compute, constant w/bias; N>1 is
lowered per-batch) is mapped to an equivalent Conv: spatial-flipped grouped
weights [OC, Cin/G, KH, KW]
and Conv pads = effK - 1 - pads_ct per side.  ONNX ``auto_pad`` SAME_* is
resolved by the importer into pads (stride=1 still required), while direct IR
attributes with auto_pad != NOTSET are rejected.  Tests compare lowering +
GC.compile_graph + GC.interpret against a direct numpy ConvTranspose reference
(not a Conv reference), and verify unsupported cases produce E_LOWERING.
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

from xmnpu_ir import Graph  # noqa: E402
from xmnpu_onnx_importer import import_onnx  # noqa: E402
import xmnpu_graph_compiler as GC  # noqa: E402
import xmnpu_lowering as L  # noqa: E402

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
    """ONNX -> IR v2 -> P1 lowering -> legacy compile -> interpret."""
    g = import_onnx(model_path, fold_constants=imp_kw.pop("fold_constants", True),
                    verify=True, **imp_kw)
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
    """Direct ONNX ConvTranspose reference, loop over scatter-add positions."""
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


def probe_model(path):
    return L.probe_lowering(import_onnx(path, fold_constants=True, verify=True))


def check_case(name, path, feeds, ref, tol=2e-2):
    res, _comp, outs = run_lowered(path, feeds)
    got = outs["y"]
    shape_ok = tuple(got.shape) == tuple(ref.shape)
    err = maxabs(got, ref) if shape_ok else float("inf")
    check(name + "_shape", shape_ok, f"got={got.shape} expected={ref.shape}")
    check(name + "_accuracy", err <= tol, f"max_abs={err:.6g} (tol={tol:g})")
    print(f"    {name}: max_abs={err:.6g} shape={tuple(got.shape)}")


def check_diag(name, pb, needle, code="E_LOWERING"):
    err = pb.get("error") or {}
    msg = str(err.get("message", ""))
    diagnostics = pb.get("diagnostics") or []
    ok = (
        pb.get("supported") is False
        and err.get("code") == code
        and needle in msg
        and err.get("op") == "ConvTranspose"
        and bool(err.get("node"))
        and bool(err.get("hint"))
        and "ConvTranspose" in (pb.get("unsupported_ops") or [])
        and len(diagnostics) >= 1
    )
    check(name, ok, f"error={err} unsupported={pb.get('unsupported_ops')}")


def main():
    tmp = tempfile.mkdtemp(prefix="xmnpu_ct_test_")
    print("tmp:", tmp)
    rng = np.random.default_rng(20261224)

    # 1) square kernel + asymmetric pads + bias
    x = (rng.standard_normal((1, 3, 5, 5)) * 0.5).astype(np.float32)
    w = (rng.standard_normal((3, 4, 3, 3)) * 0.2).astype(np.float32)
    b = (rng.standard_normal((4,)) * 0.1).astype(np.float32)
    pads = (1, 2, 0, 1)
    mp = ct_model(tmp, "ct_square_asym_pads", x.shape, w, b, pads=pads)
    ref = ref_convtranspose(x, w, b, pads=pads)
    check_case("ct_square_asym_pads", mp, {"x": x}, ref)

    # 2) non-square kernel + dilation (2,1), asymmetric pads
    x = (rng.standard_normal((1, 2, 4, 5)) * 0.5).astype(np.float32)
    w = (rng.standard_normal((2, 3, 2, 3)) * 0.2).astype(np.float32)
    pads = (1, 0, 0, 1)
    dil = (2, 1)
    mp = ct_model(tmp, "ct_rect_dil", x.shape, w, pads=pads, dilations=dil)
    ref = ref_convtranspose(x, w, pads=pads, dilations=dil)
    check_case("ct_rect_dil", mp, {"x": x}, ref)

    # 3) group=2 + bias
    x = (rng.standard_normal((1, 4, 4, 4)) * 0.5).astype(np.float32)
    w = (rng.standard_normal((4, 3, 2, 2)) * 0.2).astype(np.float32)
    b = (rng.standard_normal((6,)) * 0.1).astype(np.float32)
    mp = ct_model(tmp, "ct_group2", x.shape, w, b, group=2)
    ref = ref_convtranspose(x, w, b, group=2)
    check_case("ct_group2", mp, {"x": x}, ref)

    # 4) 1x1 kernel + bias, pad=0
    x = (rng.standard_normal((1, 3, 4, 4)) * 0.5).astype(np.float32)
    w = (rng.standard_normal((3, 5, 1, 1)) * 0.2).astype(np.float32)
    b = (rng.standard_normal((5,)) * 0.1).astype(np.float32)
    mp = ct_model(tmp, "ct_1x1_bias", x.shape, w, b)
    ref = ref_convtranspose(x, w, b)
    check_case("ct_1x1_bias", mp, {"x": x}, ref)

    # 5) 2x2 kernel, pad=0, no bias
    x = (rng.standard_normal((1, 2, 3, 3)) * 0.5).astype(np.float32)
    w = (rng.standard_normal((2, 4, 2, 2)) * 0.2).astype(np.float32)
    mp = ct_model(tmp, "ct_k2_pad0", x.shape, w)
    ref = ref_convtranspose(x, w)
    check_case("ct_k2_pad0", mp, {"x": x}, ref)

    # 6) ONNX auto_pad SAME_UPPER / SAME_LOWER (importer resolves to pads)
    x = (rng.standard_normal((1, 2, 4, 4)) * 0.5).astype(np.float32)
    w = (rng.standard_normal((2, 3, 4, 4)) * 0.2).astype(np.float32)
    for ap, pads_c, tag in (("SAME_UPPER", (1, 1, 2, 2), "same_upper"),
                            ("SAME_LOWER", (2, 2, 1, 1), "same_lower")):
        mp = save_model(tmp, "ct_" + tag, [
            helper.make_node("ConvTranspose", ["x", "w"], ["y"], name="ct_" + tag,
                             strides=[1, 1], auto_pad=ap, dilations=[1, 1],
                             group=1, kernel_shape=[4, 4]),
        ], [("x", TensorProto.FLOAT, list(x.shape))],
            [("y", TensorProto.FLOAT, [1, 3, 4, 4])], {"w": w})
        ref = ref_convtranspose(x, w, pads=pads_c)
        check_case("ct_" + tag, mp, {"x": x}, ref)

    # ------------------------------------------------------------------ diags
    # invalid stride (direct IR; importer rejects stride<1 before lowering)
    g = Graph(name="ct_diag_stride")
    g.add_input("x", "f32", (1, 2, 4, 4))
    g.add_const("w", "f32", (2, 3, 3, 3),
                (rng.standard_normal((2, 3, 3, 3)) * 0.2).astype(np.float32))
    g.add_value("y", "f32", (1, 3, 9, 9))
    g.add_node("ConvTranspose", ["x", "w"], ["y"], name="ct_bad_stride", attrs={
        "strides": [0, 2], "pads": [0, 0, 0, 0], "dilations": [1, 1],
        "group": 1, "kernel_shape": [3, 3], "output_padding": [0, 0],
    })
    g.add_output("y")
    check_diag("diag_stride", L.probe_lowering(g), "stride")

    # valid strided ConvTranspose (stride=2) is now supported
    x = (rng.standard_normal((1, 2, 4, 5)) * 0.5).astype(np.float32)
    w = (rng.standard_normal((2, 3, 3, 3)) * 0.2).astype(np.float32)
    b = (rng.standard_normal((3,)) * 0.1).astype(np.float32)
    pads = (1, 2, 0, 1)
    strides = (2, 2)
    mp = ct_model(tmp, "ct_stride2", x.shape, w, b, strides=strides, pads=pads)
    ref = ref_convtranspose(x, w, b, strides=strides, pads=pads)
    check_case("ct_stride2", mp, {"x": x}, ref)

    # valid strided ConvTranspose (stride=3)
    x = (rng.standard_normal((1, 2, 5, 5)) * 0.5).astype(np.float32)
    w = (rng.standard_normal((2, 4, 2, 3)) * 0.2).astype(np.float32)
    strides = (3, 2)
    pads = (0, 1, 1, 0)
    mp = ct_model(tmp, "ct_stride3", x.shape, w, strides=strides, pads=pads)
    ref = ref_convtranspose(x, w, strides=strides, pads=pads)
    check_case("ct_stride3", mp, {"x": x}, ref)

    # invalid output_padding (direct IR; importer rejects out_pad >= max(stride,dilation))
    g = Graph(name="ct_diag_outpad")
    g.add_input("x", "f32", (1, 2, 3, 3))
    g.add_const("w", "f32", (2, 3, 3, 3),
                (rng.standard_normal((2, 3, 3, 3)) * 0.2).astype(np.float32))
    g.add_value("y", "f32", (1, 3, 8, 5))
    g.add_node("ConvTranspose", ["x", "w"], ["y"], name="ct_bad_outpad", attrs={
        "strides": [1, 1], "pads": [0, 0, 0, 0], "dilations": [1, 1],
        "group": 1, "kernel_shape": [3, 3], "output_padding": [1, 0],
    })
    g.add_output("y")
    check_diag("diag_output_padding", L.probe_lowering(g), "output_padding")

    # valid nonzero output_padding
    x = (rng.standard_normal((1, 2, 3, 3)) * 0.5).astype(np.float32)
    w = (rng.standard_normal((2, 3, 3, 3)) * 0.2).astype(np.float32)
    strides = (2, 2)
    pads = (0, 0, 0, 0)
    out_pad = (1, 1)
    mp = ct_model(tmp, "ct_outpad", x.shape, w, strides=strides, pads=pads,
                  output_padding=out_pad)
    ref = ref_convtranspose(x, w, strides=strides, pads=pads, output_padding=out_pad)
    check_case("ct_outpad", mp, {"x": x}, ref)

    # strided + output_padding + dilation + group
    x = (rng.standard_normal((1, 4, 4, 4)) * 0.5).astype(np.float32)
    w = (rng.standard_normal((4, 3, 2, 2)) * 0.2).astype(np.float32)
    b = (rng.standard_normal((6,)) * 0.1).astype(np.float32)
    strides = (2, 1)
    pads = (1, 0, 0, 1)
    dil = (1, 2)
    out_pad = (1, 0)
    mp = ct_model(tmp, "ct_combo", x.shape, w, b, strides=strides, pads=pads,
                  dilations=dil, group=2, output_padding=out_pad)
    ref = ref_convtranspose(x, w, b, strides=strides, pads=pads, dilations=dil,
                            group=2, output_padding=out_pad)
    check_case("ct_combo", mp, {"x": x}, ref)

    # ONNX-accepted combination that ORT 1.32 runtime rejects for Col2im consistency:
    # stride=(1,1), dilation=(2,1), output_padding=(1,0).  The ONNX upper bound is
    # output_padding < max(stride,dilation) (=2 here), so it is accepted by the
    # importer/lowering; the independent NumPy reference is used because ORT 1.32
    # rejects this geometry at runtime.  Expected shape OH=8, OW=5.
    x = (rng.standard_normal((1, 2, 3, 3)) * 0.5).astype(np.float32)
    w = (rng.standard_normal((2, 3, 3, 3)) * 0.2).astype(np.float32)
    strides = (1, 1)
    dil = (2, 1)
    out_pad = (1, 0)
    pads = (0, 0, 0, 0)
    mp = ct_model(tmp, "ct_outpad_dil_stride1", x.shape, w, strides=strides, pads=pads,
                  dilations=dil, output_padding=out_pad)
    ref = ref_convtranspose(x, w, strides=strides, pads=pads, dilations=dil,
                            output_padding=out_pad)
    check_case("ct_outpad_dil_stride1", mp, {"x": x}, ref)

    # auto_pad != NOTSET (IR attribute; note ONNX importer resolves auto_pad)
    x = (rng.standard_normal((1, 2, 4, 4)) * 0.5).astype(np.float32)
    w = (rng.standard_normal((2, 3, 3, 3)) * 0.2).astype(np.float32)
    mp = ct_model(tmp, "ct_diag_autopad", x.shape, w, pads=(1, 1, 1, 1))
    g = import_onnx(mp, fold_constants=True, verify=True)
    g.nodes[0].attrs["auto_pad"] = "SAME_UPPER"
    check_diag("diag_auto_pad", L.probe_lowering(g), "auto_pad")

    # negative equivalent Conv pad
    mp = save_model(tmp, "ct_diag_negpad", [
        helper.make_node("ConvTranspose", ["x", "w"], ["y"], name="ct_bad_negpad",
                         strides=[1, 1], pads=[2, 0, 0, 0], dilations=[1, 1],
                         group=1, kernel_shape=[2, 2]),
    ], [("x", TensorProto.FLOAT, [1, 2, 4, 4])],
        [("y", TensorProto.FLOAT, [1, 3, 3, 5])],
        {"w": (rng.standard_normal((2, 3, 2, 2)) * 0.2).astype(np.float32)})
    check_diag("diag_negative_equiv_pad", probe_model(mp), "equivalent Conv pads")

    # rank-3 (1-D ConvTranspose) N=1 now lowers (Stage A ConvTranspose1d support;
    # was E_LOWERING "rank-3 NCL output unsupported" before).
    mp = save_model(tmp, "ct_diag_rank3", [
        helper.make_node("ConvTranspose", ["x", "w"], ["y"], name="ct_ok_rank3",
                         strides=[1], pads=[0, 0], dilations=[1],
                         group=1, kernel_shape=[3]),
    ], [("x", TensorProto.FLOAT, [1, 2, 4])],
        [("y", TensorProto.FLOAT, [1, 3, 6])],
        {"w": (rng.standard_normal((2, 3, 3)) * 0.2).astype(np.float32)})
    pb = probe_model(mp)
    check("diag_rank3_lowers_N1", pb.get("supported") is True and not pb.get("error"),
          "probe=%s" % (pb.get("error"),))

    # non-4D weight with rank-4 input/output (defensive direct-IR check)
    g = Graph(name="ct_diag_weight_rank3")
    g.add_input("x", "f32", (1, 2, 4, 4))
    g.add_const("w", "f32", (2, 3, 3), (rng.standard_normal((2, 3, 3)) * 0.2).astype(np.float32))
    g.add_value("y", "f32", (1, 3, 6, 6))
    g.add_node("ConvTranspose", ["x", "w"], ["y"], name="ct_bad_wrank", attrs={
        "strides": [1, 1], "pads": [0, 0, 0, 0], "dilations": [1, 1],
        "group": 1, "kernel_shape": [3, 3],
    })
    g.add_output("y")
    # rank-3 weight with rank-4 input is a shape-consistency rejection (E_SHAPE_INFER),
    # not an unsupported-feature rejection; expectation updated to match the actual
    # (correct) diagnostic. Was stale: expected the old E_LOWERING "rank=3" path that
    # predates the Stage-A input/weight rank-consistency check.
    check_diag("diag_weight_rank3", L.probe_lowering(g), "does not match weight rank",
               code="E_SHAPE_INFER")

    # dynamic weight (graph input, not initializer)
    mp = save_model(tmp, "ct_diag_dyn_weight", [
        helper.make_node("ConvTranspose", ["x", "w"], ["y"], name="ct_bad_dynw",
                         strides=[1, 1], pads=[0, 0, 0, 0], dilations=[1, 1],
                         group=1, kernel_shape=[3, 3]),
    ], [("x", TensorProto.FLOAT, [1, 2, 4, 4]), ("w", TensorProto.FLOAT, [2, 3, 3, 3])],
        [("y", TensorProto.FLOAT, [1, 3, 6, 6])], {})
    check_diag("diag_dynamic_weight", probe_model(mp), "constant initializer")

    # batch N=2 (per-batch decomposition; stride=1, pad=0) — was a fail-closed
    # diagnostic before batch-N lowering landed; now a positive numeric case.
    x = (rng.standard_normal((2, 2, 4, 4)) * 0.5).astype(np.float32)
    w = (rng.standard_normal((2, 3, 3, 3)) * 0.2).astype(np.float32)
    mp = ct_model(tmp, "ct_batch2", x.shape, w, strides=(1, 1), pads=(0, 0, 0, 0))
    ref = ref_convtranspose(x, w, strides=(1, 1), pads=(0, 0, 0, 0))
    check_case("ct_batch2", mp, {"x": x}, ref)

    print(f"\nSUMMARY {PASS} passed, {FAIL} failed")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
