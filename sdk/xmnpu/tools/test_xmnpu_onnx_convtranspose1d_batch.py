#!/usr/bin/env python3
"""P1 Stage B (CT1d): ONNX ConvTranspose1d (rank-3 NCL, N>1) host-lowering regression.

Scope: ConvTranspose rank-3 NCL [N,C,L], f16, **N>1** (N=2/3), static shape,
const weights [C, M/group, K] / optional bias, auto_pad=NOTSET (ONNX auto_pad
SAME_* is resolved by the importer into pads).  Lowering lifts H=1 into the
existing 2-D ConvTranspose path (exact stride zero-insertion upsampling +
spatially flipped equivalent Conv); the stride zero-insertion and the equivalent
Conv both run per batch, so N>1 reuses the proven per-batch decomposition
(copy2d extract -> single-image CT -> copy2d assemble -> single bias broadcast)
on the lifted H=1, W=L geometry.  stride/dilation/asymmetric pads/output_padding/
group/depthwise semantics are shared with the proven rank-4 CT path; bias is
added exactly once per batch.  No new ELF/kernel/runtime and no N=1 behavior
change (an N=1 sanity case guards this).  rank>3 still fails closed with
E_LOWERING (no silent wrong numerics).

Numeric reference is an independent numpy fp64 scatter-add ConvTranspose1d
(out[n,m,ix*s - pl + k*d] += x[n,c,ix] * w[c,m,k]); comparison runs through
the lowered legacy xkg IR interpreted by xmnpu_graph_compiler (f16 path), so
tolerance accounts for f16 rounding: atol 2e-2 (depthwise 3e-2), matching the
CT 2-D / Conv1d batch suites.  Actual max errors are printed per case.

Graph I/O is real NCL: inputs are staged as physical NHWC [N,1,L,Cp] and
outputs unpacked back to NCL [N,M,OL] (asserted per case).  A per-batch
independence case verifies N=2 output[n] equals an independent N=1 run on
x[n:n+1] (bias added once per batch, no cross-batch leakage).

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
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import xmnpu_graph_compiler as GC  # noqa: E402
import xmnpu_lowering as L  # noqa: E402
from xmnpu_onnx_importer import import_onnx  # noqa: E402

PASS = 0
FAIL = 0
ATOL = 2e-2
DW_ATOL = 3e-2


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("PASS  %s" % name)
    else:
        FAIL += 1
        print("FAIL  %s  %s" % (name, detail))
    return bool(cond)


def _save_model(path, nodes, inputs, outputs, inits, opset=13):
    graph = helper.make_graph(
        nodes, "g",
        [helper.make_tensor_value_info(n, dt, shp) for n, dt, shp in inputs],
        [helper.make_tensor_value_info(n, dt, shp) for n, dt, shp in outputs],
        [numpy_helper.from_array(np.asarray(arr), name=nm) for nm, arr in inits.items()],
    )
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    m.ir_version = 8
    onnx.checker.check_model(m)
    onnx.save(m, path)
    return path


def _ct1d_out_shape(x_shape, w_shape, strides, pads, dilations, output_padding, group):
    n, _, Lx = x_shape
    _, ocg, K = w_shape
    s, = strides
    d, = dilations
    pl, pr = pads
    op, = output_padding
    OL = s * (Lx - 1) + op + d * (K - 1) + 1 - pl - pr
    return (n, ocg * group, OL)


def _ref_ct1d(x, w, b=None, *, strides=(1,), pads=(0, 0), dilations=(1,),
              group=1, output_padding=(0,)):
    """Independent ONNX ConvTranspose1d reference (fp64 scatter-add).

    out[n, m, ix*s - pl + k*d] += x[n, c, ix] * w[c, m, k]  (per group).
    """
    x = np.asarray(x, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    n, cin, Lx = x.shape
    cin_w, ocg, K = w.shape
    assert cin_w == cin and cin % group == 0
    s, = strides
    d, = dilations
    pl, pr = pads
    op, = output_padding
    OL = s * (Lx - 1) + op + d * (K - 1) + 1 - pl - pr
    oc = ocg * group
    icg = cin // group
    out = np.zeros((n, oc, OL), dtype=np.float64)
    for ni in range(n):
        for g in range(group):
            c0 = g * icg
            o0 = g * ocg
            for ic in range(icg):
                for ix in range(Lx):
                    xv = x[ni, c0 + ic, ix]
                    for kx in range(K):
                        ox = ix * s - pl + kx * d
                        if ox < 0 or ox >= OL:
                            continue
                        out[ni, o0:o0 + ocg, ox] += xv * w[c0 + ic, :, kx]
    if b is not None:
        out += np.asarray(b, dtype=np.float64).reshape(1, oc, 1)
    return out.astype(np.float32)


def _make_ct1d_model(tmp, *, x_shape, w, b=None, strides=(1,), pads=(0, 0),
                     dilations=(1,), group=1, output_padding=(0,), name="ct1d",
                     auto_pad=None):
    w = np.asarray(w, dtype=np.float32)
    out_shape = _ct1d_out_shape(x_shape, w.shape, strides, pads, dilations,
                                output_padding, group)
    ins = ["x", "w"] + (["b"] if b is not None else [])
    inits = {"w": w}
    if b is not None:
        inits["b"] = np.asarray(b, dtype=np.float32)
    kw = {}
    if auto_pad is not None:
        kw["auto_pad"] = auto_pad
    node = helper.make_node(
        "ConvTranspose", ins, ["y"], name=name,
        strides=list(strides), pads=list(pads), dilations=list(dilations),
        group=int(group), output_padding=list(output_padding),
        kernel_shape=list(w.shape[2:]), **kw,
    )
    return _save_model(os.path.join(tmp, name + ".onnx"), [node],
                       [("x", TensorProto.FLOAT, list(x_shape))],
                       [("y", TensorProto.FLOAT, list(out_shape))], inits)


def _run_ct1d(model_path, x):
    """ONNX -> IR v2 -> P1 lowering -> legacy compile -> interpret.

    Stages the real NCL graph input into physical NHWC [N,1,L,Cp] and unpacks
    the NCL output; asserts the io_layout NCL/NHWC contract.
    """
    g = import_onnx(model_path, fold_constants=True, verify=True)
    res = L.lower_graph(g, precision="f16")
    inp = res.io_layout["inputs"]["x"]
    out_ent = list(res.io_layout["outputs"].values())[0]
    assert inp["logical_layout"] == "NCL", inp
    assert inp["physical_layout"] == "NHWC", inp
    assert out_ent["logical_layout"] == "NCL", out_ent
    assert out_ent["physical_layout"] == "NHWC", out_ent
    N, C, Lx = [int(d) for d in inp["logical_shape"]]
    Cp = int(inp["channel_pad"])
    phys = np.zeros((N, 1, Lx, Cp), dtype=np.float16)
    phys[:, 0, :, :C] = np.asarray(x, dtype=np.float16).transpose(0, 2, 1)
    ir = copy.deepcopy(res.legacy_ir)
    for it in ir["inputs"]:
        if it["name"] == inp["buffer"]:
            it["init"] = "hex:" + phys.tobytes().hex()
    comp = GC.compile_graph(ir)
    env = GC.interpret(ir, comp)
    ob = env[out_ent["buffer"]]
    out_arr = np.frombuffer(ob, dtype=np.float16).astype(np.float32)
    No, Co, Lo = [int(d) for d in out_ent["logical_shape"]]
    CpO = int(out_ent["channel_pad"])
    out_phys = out_arr[:No * 1 * Lo * CpO].reshape(No, 1, Lo, CpO)
    out_ncl = out_phys[:, 0, :, :Co].transpose(0, 2, 1).reshape(No, Co, Lo)
    return out_ncl, res, inp, out_ent


def _probe(path):
    return L.probe_lowering(import_onnx(path, fold_constants=True, verify=True))


def check_case(name, path, feeds, ref, tol=ATOL):
    got, res, inp, out_ent = _run_ct1d(path, feeds["x"])
    shape_ok = tuple(got.shape) == tuple(ref.shape)
    err = float(np.max(np.abs(got - ref))) if shape_ok else float("inf")
    check(name + "_shape", shape_ok, "got=%s expected=%s" % (got.shape, ref.shape))
    check(name + "_accuracy (max_abs=%.6g tol=%g)" % (err, tol), err <= tol,
          "max_abs=%g" % err)
    print("    %s: max_abs=%.6g shape=%s" % (name, err, tuple(got.shape)))
    return got, res, inp, out_ent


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
    check(name, ok, "error=%s unsupported=%s" % (err, pb.get("unsupported_ops")))


def main():
    tmp = tempfile.mkdtemp(prefix="xmnpu_ct1d_batch_test_")
    print("tmp:", tmp)
    rng = np.random.default_rng(20261226)

    # 1) N=2 basic stride=1 K=3 pad=[1,1] + explicit NCL/NHWC layout contract
    x = (rng.standard_normal((2, 2, 5)) * 0.5).astype(np.float32)
    w = (rng.standard_normal((2, 3, 3)) * 0.2).astype(np.float32)
    mp = _make_ct1d_model(tmp, x_shape=x.shape, w=w, name="ct1db_basic_n2",
                          strides=(1,), pads=(1, 1))
    ref = _ref_ct1d(x, w, strides=(1,), pads=(1, 1))
    got, res, inp, out_ent = check_case("ct1db_basic_n2", mp, {"x": x}, ref)
    check("ct1db_basic_n2_input_layout NCL->NHWC",
          inp["logical_layout"] == "NCL" and inp["physical_layout"] == "NHWC"
          and list(inp["logical_shape"]) == [2, 2, 5]
          and list(inp["physical_shape"]) == [2, 1, 5, int(inp["channel_pad"])],
          "inp=%s" % inp)
    check("ct1db_basic_n2_output_layout NCL->NHWC",
          out_ent["logical_layout"] == "NCL" and out_ent["physical_layout"] == "NHWC"
          and list(out_ent["logical_shape"]) == [2, 3, 5],
          "out=%s" % out_ent)

    # 2) N=3 basic no bias (C=4, M=5, L=6)
    x = (rng.standard_normal((3, 4, 6)) * 0.5).astype(np.float32)
    w = (rng.standard_normal((4, 5, 3)) * 0.2).astype(np.float32)
    mp = _make_ct1d_model(tmp, x_shape=x.shape, w=w, name="ct1db_n3_basic",
                          strides=(1,), pads=(1, 1))
    ref = _ref_ct1d(x, w, strides=(1,), pads=(1, 1))
    check_case("ct1db_n3_basic", mp, {"x": x}, ref)

    # 3) N=2 bias, K=3, pad=0
    x = (rng.standard_normal((2, 3, 4)) * 0.5).astype(np.float32)
    w = (rng.standard_normal((3, 4, 3)) * 0.2).astype(np.float32)
    b = (rng.standard_normal((4,)) * 0.1).astype(np.float32)
    mp = _make_ct1d_model(tmp, x_shape=x.shape, w=w, b=b, name="ct1db_n2_bias",
                          strides=(1,), pads=(0, 0))
    ref = _ref_ct1d(x, w, b, strides=(1,), pads=(0, 0))
    check_case("ct1db_n2_bias", mp, {"x": x}, ref)

    # 4) N=2 stride=2 K=3 pad=[1,1] (zero-insertion upsampling per batch)
    x = (rng.standard_normal((2, 2, 5)) * 0.5).astype(np.float32)
    w = (rng.standard_normal((2, 3, 3)) * 0.2).astype(np.float32)
    mp = _make_ct1d_model(tmp, x_shape=x.shape, w=w, name="ct1db_n2_stride2",
                          strides=(2,), pads=(1, 1))
    ref = _ref_ct1d(x, w, strides=(2,), pads=(1, 1))
    check_case("ct1db_n2_stride2", mp, {"x": x}, ref)

    # 5) N=3 stride=2 K=2 pad=[0,1] + bias (asymmetric equiv pads per batch)
    x = (rng.standard_normal((3, 3, 6)) * 0.5).astype(np.float32)
    w = (rng.standard_normal((3, 4, 2)) * 0.2).astype(np.float32)
    b = (rng.standard_normal((4,)) * 0.1).astype(np.float32)
    mp = _make_ct1d_model(tmp, x_shape=x.shape, w=w, b=b, name="ct1db_n3_stride2_k2_bias",
                          strides=(2,), pads=(0, 1))
    ref = _ref_ct1d(x, w, b, strides=(2,), pads=(0, 1))
    check_case("ct1db_n3_stride2_k2_bias", mp, {"x": x}, ref)

    # 6) N=2 dilation=2 K=3 pad=[1,2] stride=1
    x = (rng.standard_normal((2, 2, 5)) * 0.5).astype(np.float32)
    w = (rng.standard_normal((2, 3, 3)) * 0.2).astype(np.float32)
    mp = _make_ct1d_model(tmp, x_shape=x.shape, w=w, name="ct1db_n2_dilation2",
                          strides=(1,), pads=(1, 2), dilations=(2,))
    ref = _ref_ct1d(x, w, strides=(1,), pads=(1, 2), dilations=(2,))
    check_case("ct1db_n2_dilation2", mp, {"x": x}, ref)

    # 7) N=2 asymmetric pads [2,1] K=3 stride=1
    x = (rng.standard_normal((2, 2, 5)) * 0.5).astype(np.float32)
    w = (rng.standard_normal((2, 3, 3)) * 0.2).astype(np.float32)
    mp = _make_ct1d_model(tmp, x_shape=x.shape, w=w, name="ct1db_n2_asym_pads",
                          strides=(1,), pads=(2, 1))
    ref = _ref_ct1d(x, w, strides=(1,), pads=(2, 1))
    check_case("ct1db_n2_asym_pads", mp, {"x": x}, ref)

    # 8) N=2 output_padding=1 stride=2 K=3 pad=[1,1]
    x = (rng.standard_normal((2, 2, 5)) * 0.5).astype(np.float32)
    w = (rng.standard_normal((2, 3, 3)) * 0.2).astype(np.float32)
    mp = _make_ct1d_model(tmp, x_shape=x.shape, w=w, name="ct1db_n2_output_padding",
                          strides=(2,), pads=(1, 1), output_padding=(1,))
    ref = _ref_ct1d(x, w, strides=(2,), pads=(1, 1), output_padding=(1,))
    check_case("ct1db_n2_output_padding", mp, {"x": x}, ref)

    # 9) N=2 group=2 (C=4 -> M=4, ocg=2) K=3 stride=1 pad=[1,1]
    x = (rng.standard_normal((2, 4, 5)) * 0.5).astype(np.float32)
    w = (rng.standard_normal((4, 2, 3)) * 0.2).astype(np.float32)
    mp = _make_ct1d_model(tmp, x_shape=x.shape, w=w, name="ct1db_n2_group2",
                          strides=(1,), pads=(1, 1), group=2)
    ref = _ref_ct1d(x, w, strides=(1,), pads=(1, 1), group=2)
    check_case("ct1db_n2_group2", mp, {"x": x}, ref)

    # 10) N=2 depthwise group=4 stride=2 K=3 pad=[1,1] (DW tolerance)
    x = (rng.standard_normal((2, 4, 5)) * 0.5).astype(np.float32)
    w = (rng.standard_normal((4, 1, 3)) * 0.2).astype(np.float32)
    mp = _make_ct1d_model(tmp, x_shape=x.shape, w=w, name="ct1db_n2_depthwise",
                          strides=(2,), pads=(1, 1), group=4)
    ref = _ref_ct1d(x, w, strides=(2,), pads=(1, 1), group=4)
    check_case("ct1db_n2_depthwise", mp, {"x": x}, ref, tol=DW_ATOL)

    # 11) N=3 K=1 stride=1 pad=0 (stock 1x1 path per batch)
    x = (rng.standard_normal((3, 3, 5)) * 0.5).astype(np.float32)
    w = (rng.standard_normal((3, 5, 1)) * 0.2).astype(np.float32)
    mp = _make_ct1d_model(tmp, x_shape=x.shape, w=w, name="ct1db_n3_k1",
                          strides=(1,), pads=(0, 0))
    ref = _ref_ct1d(x, w, strides=(1,), pads=(0, 0))
    check_case("ct1db_n3_k1", mp, {"x": x}, ref)

    # 12) N=2 combined stride=2 dilation=2 output_padding=1 K=3 pad=[1,1]
    x = (rng.standard_normal((2, 2, 5)) * 0.5).astype(np.float32)
    w = (rng.standard_normal((2, 3, 3)) * 0.2).astype(np.float32)
    mp = _make_ct1d_model(tmp, x_shape=x.shape, w=w, name="ct1db_n2_stride2_dil2_opad",
                          strides=(2,), pads=(1, 1), dilations=(2,), output_padding=(1,))
    ref = _ref_ct1d(x, w, strides=(2,), pads=(1, 1), dilations=(2,), output_padding=(1,))
    check_case("ct1db_n2_stride2_dil2_opad", mp, {"x": x}, ref)

    # 13) N=1 sanity regression — pre-batch single-image behaviour unchanged
    x = (rng.standard_normal((1, 2, 5)) * 0.5).astype(np.float32)
    w = (rng.standard_normal((2, 3, 3)) * 0.2).astype(np.float32)
    mp = _make_ct1d_model(tmp, x_shape=x.shape, w=w, name="ct1db_n1_sanity",
                          strides=(1,), pads=(1, 1))
    ref = _ref_ct1d(x, w, strides=(1,), pads=(1, 1))
    check_case("ct1db_n1_sanity", mp, {"x": x}, ref)

    # 14) per-batch independence WITH bias: N=2 output[n] == independent N=1 run
    #     on x[n:n+1] (bias added exactly once per batch, no cross-batch leakage)
    x = (rng.standard_normal((2, 3, 5)) * 0.5).astype(np.float32)
    w = (rng.standard_normal((3, 4, 3)) * 0.2).astype(np.float32)
    b = (rng.standard_normal((4,)) * 0.1).astype(np.float32)
    p2 = _make_ct1d_model(tmp, x_shape=x.shape, w=w, b=b, name="ct1db_indep_n2",
                          strides=(1,), pads=(1, 1))
    got2, _, _, _ = _run_ct1d(p2, x)
    p1 = _make_ct1d_model(tmp, x_shape=(1, 3, 5), w=w, b=b, name="ct1db_indep_n1",
                          strides=(1,), pads=(1, 1))
    ref0, _, _, _ = _run_ct1d(p1, x[0:1])
    ref1, _, _, _ = _run_ct1d(p1, x[1:2])
    e0 = float(np.max(np.abs(got2[0] - ref0[0])))
    e1 = float(np.max(np.abs(got2[1] - ref1[0])))
    check("ct1db_per_batch_bias_independence batch0 (max_abs=%.6g)" % e0,
          e0 <= ATOL, "e0=%g" % e0)
    check("ct1db_per_batch_bias_independence batch1 (max_abs=%.6g)" % e1,
          e1 <= ATOL, "e1=%g" % e1)
    print("    per-batch independence: e0=%.6g e1=%.6g" % (e0, e1))

    # ------------------------------------------------------------- negatives
    # 15) rank-5 ConvTranspose fail-closed (rank>3 unsupported)
    g5 = helper.make_graph(
        [helper.make_node("ConvTranspose", ["x", "w"], ["y"], name="ct1db_neg_rank5",
                          strides=[1, 1, 1], pads=[0, 0, 0, 0, 0, 0],
                          dilations=[1, 1, 1], group=1, kernel_shape=[3, 3, 3])],
        "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 2, 3, 3, 3])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 3, 5, 5, 5])],
        [numpy_helper.from_array((rng.standard_normal((2, 3, 3, 3, 3)) * 0.2).astype(np.float32), "w")],
    )
    m5 = helper.make_model(g5, opset_imports=[helper.make_opsetid("", 13)])
    m5.ir_version = 8
    onnx.checker.check_model(m5)
    p5 = os.path.join(tmp, "ct1db_neg_rank5.onnx")
    onnx.save(m5, p5)
    pb5 = _probe(p5)
    err5 = pb5.get("error") or {}
    check("ct1db_neg_rank5_rejected",
          pb5.get("supported") is False and err5.get("code") == "E_LOWERING"
          and "rank 5" in str(err5.get("message", "")),
          "error=%s" % err5)

    # 16) dynamic weight (graph input, not initializer) fail-closed (N=2)
    mp = _save_model(os.path.join(tmp, "ct1db_neg_dynw.onnx"),
                     [helper.make_node("ConvTranspose", ["x", "w"], ["y"],
                                       name="ct1db_neg_dynw", strides=[1],
                                       pads=[1, 1], dilations=[1], group=1,
                                       kernel_shape=[3])],
                     [("x", TensorProto.FLOAT, [2, 2, 5]),
                      ("w", TensorProto.FLOAT, [2, 3, 3])],
                     [("y", TensorProto.FLOAT, [2, 3, 5])], {})
    check_diag("ct1db_neg_dyn_weight_rejected", _probe(mp), "constant initializer")

    # 17) output_padding >= max(stride,dilation) fail-closed (importer E_ATTR_VALUE)
    x = (rng.standard_normal((2, 2, 5)) * 0.5).astype(np.float32)
    w = (rng.standard_normal((2, 3, 3)) * 0.2).astype(np.float32)
    mp = _make_ct1d_model(tmp, x_shape=x.shape, w=w, name="ct1db_neg_opad",
                          strides=(1,), pads=(1, 1), output_padding=(1,))
    try:
        import_onnx(mp, fold_constants=True, verify=True)
        check("ct1db_neg_opad_rejected", False, "importer accepted invalid output_padding")
    except Exception as e:
        check("ct1db_neg_opad_rejected",
              "output_padding" in str(e) and "E_ATTR_VALUE" in str(e),
              "unexpected error: %s" % e)

    # 18) negative equivalent Conv pads fail-closed at lowering (pads=(3,0): output
    #     dim positive but equiv pad = eff_kw-1-pl = -1 < 0), N=2
    x = (rng.standard_normal((2, 2, 5)) * 0.5).astype(np.float32)
    w = (rng.standard_normal((2, 3, 3)) * 0.2).astype(np.float32)
    mp = _make_ct1d_model(tmp, x_shape=x.shape, w=w, name="ct1db_neg_negpad",
                          strides=(1,), pads=(3, 0))
    check_diag("ct1db_neg_negpad_rejected", _probe(mp), "negative equivalent Conv pads")

    # 19) direct-IR auto_pad != NOTSET fail-closed (importer resolves ONNX auto_pad)
    x = (rng.standard_normal((2, 2, 5)) * 0.5).astype(np.float32)
    w = (rng.standard_normal((2, 3, 3)) * 0.2).astype(np.float32)
    mp = _make_ct1d_model(tmp, x_shape=x.shape, w=w, name="ct1db_neg_autopad",
                          strides=(1,), pads=(1, 1))
    g = import_onnx(mp, fold_constants=True, verify=True)
    g.nodes[0].attrs["auto_pad"] = "SAME_UPPER"
    check_diag("ct1db_neg_autopad_rejected", L.probe_lowering(g), "auto_pad")

    print("\nRESULT: %d passed, %d failed" % (PASS, FAIL))
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())