#!/usr/bin/env python3
"""P1 lowering coverage: rank-3 NLC graph IO and Gather(axis=0).

Covers the two P4 non-CNN model gaps closed in kc-lower:
  * rank-3 [N,S,C] graph inputs/outputs, physical [N,S,Cp] rows, through
    encode_input/decode_output bitwise and real compile+interpret;
  * Gather(axis=0) on materialized tables with constant indices (idx_hex)
    and runtime int32 indices (in=[data, idx]), plus the explicit
    E_LOWERING diagnostics that remain (runtime int64 indices, axis!=0,
    K>64).

Run:  tools/mlvenv/bin/python tools/test_xmnpu_p1_lowering_extra.py
"""
import argparse
import os
import sys
import tempfile
import warnings

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import xmnpu_compile as XC  # noqa: E402
import xmnpu_e2e_model as E  # noqa: E402

passed = 0
failed = 0


def check(name, cond, detail=""):
    global passed, failed
    if cond:
        passed += 1
        print("PASS  %s" % name)
    else:
        failed += 1
        print("FAIL  %s  %s" % (name, detail))
    return bool(cond)


def _model(nodes, inputs, outputs, inits=(), opset=13):
    g = helper.make_graph(nodes, "p1_lowering_extra", inputs, outputs,
                          initializer=list(inits))
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", opset)])
    m.ir_version = 8
    return m


def _vi(name, shape, dt):
    return helper.make_tensor_value_info(name, dt, shape)


def _initializer(name, arr):
    return helper.make_tensor(name, numpy_helper.from_array(arr).data_type,
                              arr.shape, arr.tobytes(), raw=True)


def compile_model(model, mid, workdir):
    path = os.path.join(workdir, mid + ".onnx")
    onnx.save(model, path)
    res = XC.compile_model(path, out_dir=os.path.join(workdir, "out_" + mid),
                           precision="f16", lowering="p1")
    lo = res.report.get("lowering") or {}
    return res, path, lo


def compile_interpret(model, mid, workdir, golden_inputs, golden_outputs):
    res, path, lo = compile_model(model, mid, workdir)
    if res.status != "ok":
        msg = str((lo.get("error") or {}).get("message") or "")
        return res, None, msg
    work = os.path.join(workdir, "work_" + mid)
    parts = E.extract_compile_parts(res, path, work)
    contract = E.build_io_contract(parts["io_layout"], golden_inputs,
                                   golden_outputs, precision="f16")
    binding = E.bind_io_buffers(contract, parts["compiled"], parts["legacy_ir"])
    rr = E.run_local(contract, golden_inputs, golden_outputs, binding,
                     parts["compiled"], parts["legacy_ir"], precision="f16",
                     model_id=mid)
    return res, (contract, parts, rr), ""


def _spec(contract, section, name):
    for sp in contract[section]:
        if sp["name"] == name:
            return sp
    raise KeyError("%s %r not in contract" % (section, name))


# ---------------------------------------------------------------- rank-3 IO
def test_rank3_io(workdir):
    rng = np.random.default_rng(20261223)
    # f16-exact values so the round trip is bitwise except for padding
    x = (rng.integers(-64, 64, size=(1, 16, 8)).astype(np.float16) / 8.0)
    x32 = x.astype(np.float32)
    y = x.astype(np.float32)
    model = _model([helper.make_node("Identity", ["X"], ["Y"])],
                   [_vi("X", [1,16,8], TensorProto.FLOAT)],
                   [_vi("Y", [1,16,8], TensorProto.FLOAT)])
    res, parts, err = compile_interpret(model, "rank3_identity", workdir,
                                        {"X": x32}, {"Y": y})
    ok = res.status == "ok" and parts is not None and parts[2]["ran"]
    check("rank3 identity: compile+interpret ok", ok,
          "status=%s err=%s" % (res.status, err))
    if not ok:
        return
    contract, cparts, rr = parts
    io = cparts["io_layout"]
    in_ent = (io.get("inputs") or {}).get("X") or {}
    out_ent = (io.get("outputs") or {}).get("Y") or {}
    check("rank3 io_layout input logical/physical shape",
          list(in_ent.get("logical_shape") or []) == [1,16,8]
          and list(in_ent.get("physical_shape") or []) == [1,16,16]
          and int(in_ent.get("channel_pad", -1)) == 16, in_ent)
    check("rank3 io_layout output logical/physical shape",
          list(out_ent.get("logical_shape") or []) == [1,16,8]
          and list(out_ent.get("physical_shape") or []) == [1,16,16]
          and int(out_ent.get("channel_pad", -1)) == 16, out_ent)
    check("rank3 io_layout internal dtype/layout",
          io.get("internal_dtype") == "f16" and io.get("internal_layout") == "NHWC",
          io)
    check("rank3 interpret tolerance(ok, max_abs==0)",
          bool(rr["ok"]) and rr["max_abs"] == 0,
          "ok=%s max_abs=%r max_ulp=%r" % (rr["ok"], rr["max_abs"], rr["max_ulp"]))

    # pack_input bitwise: logical [1,16,8] f16 -> physical [1,16,16] f16 with
    # zero padding; decode_output strips the padding and is bitwise identical.
    sp_in = _spec(contract, "inputs", "X")
    sp_out = _spec(contract, "outputs", "Y")
    raw = E.encode_input(x32, sp_in)
    exp = np.zeros((1, 16, 16), dtype=np.float16)
    exp[..., :8] = x
    check("rank3 pack_input bitwise (zero pad to Cp=16)",
          raw == exp.tobytes(), "raw=%d bytes" % len(raw))
    check("rank3 pack_input payload bytes", len(raw) == 1 * 16 * 16 * 2,
          len(raw))
    dec = E.decode_output(raw, sp_out)
    check("rank3 unpack_output bitwise (strip padding)",
          dec.tobytes() == x.tobytes(), "dtype=%s shape=%s" % (dec.dtype, dec.shape))


# ------------------------------------------------------------------- Gather
def _gather_model(data_shape, idx_shape, data_dt, idx_dt, axis=0,
                  idx_init=False, data_init=None, idx_arr=None):
    dvi = _vi("D", list(data_shape), data_dt)
    nodes = []
    inits = []
    inits.append(_initializer("I", idx_arr))
    if data_init is not None:
        inits.append(_initializer("T", data_init))
        data_in = "T"
    else:
        data_in = "D"
    nodes.append(helper.make_node("Gather", [data_in, "I"], ["Y"], axis=axis))
    return data_in, dvi, nodes, inits


def test_gather_constant_indices(workdir):
    rng = np.random.default_rng(77)
    table = rng.normal(0.0, 1.0, size=(10, 8)).astype(np.float16).astype(np.float32)
    idx = np.array([[-1, 0, 9, 3]], dtype=np.int64)
    data_in, dvi, nodes, inits = _gather_model(
        (10, 8), (1, 4), TensorProto.FLOAT, TensorProto.INT64,
        idx_init=True, idx_arr=idx)
    model = _model(nodes, [dvi], [_vi("Y", [1,4,8], TensorProto.FLOAT)], inits)
    expected = table.astype(np.float16)[idx[0]].reshape(1, 4, 8).astype(np.float32)
    res, parts, err = compile_interpret(model, "gather_const_idx", workdir,
                                        {"D": table}, {"Y": expected})
    ok = res.status == "ok" and parts is not None and parts[2]["ran"]
    check("Gather(axis=0) f32 table + constant int64 indices (incl. -1): "
          "compile+interpret ok", ok, "status=%s err=%s" % (res.status, err))
    if not ok:
        return
    contract, cparts, rr = parts
    # Verify through the returned local run comparison and the legacy IR node.
    out_spec = _spec(contract, "outputs", "Y")
    check("Gather constant-indices output physical rank-3 shape",
          list(out_spec["physical_shape"]) == [1, 4, 16]
          and out_spec["channel_pad"] == 16, out_spec)
    ops = [nd.get("op") for nd in (cparts["legacy_ir"].get("nodes") or [])]
    check("Gather constant-indices lowered via idx_hex gather node",
          any("gather" in str(o).lower() for o in ops) and bool(rr["ok"]),
          "ops=%r ok=%s max_abs=%r" % (ops, rr["ok"], rr["max_abs"]))
    check("Gather constant-indices max_abs==0", rr["max_abs"] == 0,
          "max_abs=%r max_ulp=%r" % (rr["max_abs"], rr["max_ulp"]))


def test_gather_embedding_equivalent_constant_indices(workdir):
    """embedding_lookup shape: f32 table [64,8] + constant int64 indices [1,8]
    -> [1,8,8].  This is the degraded-path equivalent of embedding_lookup
    (its real model has runtime int64 indices, see test_gather_gap_diagnostics)."""
    rng = np.random.default_rng(101)
    table = rng.normal(0.0, 1.0, size=(64, 8)).astype(np.float16).astype(np.float32)
    idx = np.array([[0, 63, 7, 12, 31, 45, 2, 19]], dtype=np.int64)
    model = _model([helper.make_node("Gather", ["T", "I"], ["Y"], axis=0)],
                   [_vi("T", [64, 8], TensorProto.FLOAT)],
                   [_vi("Y", [1, 8, 8], TensorProto.FLOAT)],
                   [_initializer("I", idx)])
    expected = np.take(table.astype(np.float16), idx, axis=0).astype(np.float32)
    res, parts, err = compile_interpret(model, "gather_embedding_const_idx", workdir,
                                        {"T": table}, {"Y": expected})
    ok = res.status == "ok" and parts is not None and parts[2]["ran"]
    check("Gather embedding_lookup-equivalent (f32 [64,8] + const int64 [1,8]) ok",
          ok, "status=%s err=%s" % (res.status, err))
    if ok:
        contract, cparts, rr = parts
        y_spec = _spec(contract, "outputs", "Y")
        ops = [nd.get("op") for nd in (cparts["legacy_ir"].get("nodes") or [])]
        check("embedding-equivalent output contract [1,8,Cp] and idx_hex gather",
              list(y_spec["physical_shape"]) == [1, 8, 16]
              and y_spec["channel_pad"] == 16
              and any("gather" in str(o).lower() for o in ops), y_spec)
        check("embedding-equivalent max_abs==0", rr["max_abs"] == 0,
              "max_abs=%r max_ulp=%r" % (rr["max_abs"], rr["max_ulp"]))


def test_gather_runtime_int32_indices(workdir):
    rng = np.random.default_rng(88)
    table = rng.normal(0.0, 1.0, size=(6, 4)).astype(np.float16).astype(np.float32)
    idx = np.array([[0, 5, 2], [1, 1, 4]], dtype=np.int32)
    model = _model([helper.make_node("Gather", ["T", "I"], ["Y"], axis=0)],
                   [_vi("T", [6,4], TensorProto.FLOAT),
                    _vi("I", [2,3], TensorProto.INT32)],
                   [_vi("Y", [2,3,4], TensorProto.FLOAT)])
    expected = np.take(table.astype(np.float16), idx, axis=0).astype(np.float32)
    res, parts, err = compile_interpret(model, "gather_runtime_i32", workdir,
                                        {"T": table, "I": idx}, {"Y": expected})
    ok = res.status == "ok" and parts is not None and parts[2]["ran"]
    check("Gather(axis=0) f32 table + runtime int32 indices: compile+interpret ok",
          ok, "status=%s err=%s" % (res.status, err))
    if not ok:
        return
    contract, cparts, rr = parts
    idx_spec = _spec(contract, "inputs", "I")
    check("Gather runtime i32 index input contract (no channel padding)",
          idx_spec["dtype"] == "int32"
          and list(idx_spec["logical_shape"]) == [2, 3]
          and list(idx_spec["physical_shape"]) == [2, 3]
          and int(idx_spec["payload_bytes"]) == 24, idx_spec)
    raw_idx = E.encode_input(idx, idx_spec)
    check("Gather runtime i32 index payload is exact int32 bytes",
          raw_idx == np.ascontiguousarray(idx).tobytes(), len(raw_idx))
    ops = [nd.get("op") for nd in (cparts["legacy_ir"].get("nodes") or [])]
    check("Gather runtime i32 indices lowered via in=[data, idx] gather node",
          any("gather" in str(o).lower() for o in ops) and bool(rr["ok"]),
          "ops=%r ok=%s" % (ops, rr["ok"]))
    check("Gather runtime i32 indices max_abs==0",
          rr["max_abs"] == 0, "max_abs=%r max_ulp=%r" % (rr["max_abs"], rr["max_ulp"]))
    out_spec = _spec(contract, "outputs", "Y")
    check("Gather runtime i32 indices output physical shape [2,3,16]",
          list(out_spec["physical_shape"]) == [2, 3, 16]
          and out_spec["channel_pad"] == 16, out_spec)


def test_gather_const_table_variants(workdir):
    rng = np.random.default_rng(99)
    # i8 constant table, runtime int32 indices: stays int8 end-to-end (raw
    # byte table + int8 output buffer, no f16 conversion)
    table_i8 = rng.integers(-8, 8, size=(8, 4)).astype(np.int8)
    idx = np.array([[7, 1]], dtype=np.int32)
    model = _model([helper.make_node("Gather", ["T", "I"], ["Y"], axis=0)],
                   [_vi("I", [1,2], TensorProto.INT32)],
                   [_vi("Y", [1,2,4], TensorProto.INT8)],
                   [_initializer("T", table_i8)])
    expected = np.take(table_i8, idx, axis=0)
    res, parts, err = compile_interpret(model, "gather_i8_table", workdir,
                                        {"I": idx}, {"Y": expected})
    ok = res.status == "ok" and parts is not None and parts[2]["ran"]
    check("Gather i8 constant table + runtime int32 indices: compile+interpret ok",
          ok, "status=%s err=%s" % (res.status, err))
    if ok:
        contract, cparts, rr = parts
        y_spec = _spec(contract, "outputs", "Y")
        check("Gather i8 output contract dtype=int8 physical [1,2,16]",
              y_spec["dtype"] == "int8"
              and list(y_spec["physical_shape"]) == [1, 2, 16]
              and int(y_spec["channel_pad"]) == 16, y_spec)
        check("Gather i8 constant table max_abs==0", parts[2]["max_abs"] == 0,
              "max_abs=%r max_ulp=%r" % (parts[2]["max_abs"], parts[2]["max_ulp"]))

    # i8 runtime table input (raw padded bytes [8,8] int8), constant indices
    idx3 = np.array([[5, 0]], dtype=np.int32)
    model = _model([helper.make_node("Gather", ["T", "I"], ["Y"], axis=0)],
                   [_vi("T", [8,4], TensorProto.INT8)],
                   [_vi("Y", [1,2,4], TensorProto.INT8)],
                   [_initializer("I", idx3)])
    expected = np.take(table_i8, idx3, axis=0)
    res, parts, err = compile_interpret(model, "gather_i8_input", workdir,
                                        {"T": table_i8}, {"Y": expected})
    ok = res.status == "ok" and parts is not None and parts[2]["ran"]
    check("Gather i8 runtime table input + constant indices: compile+interpret ok",
          ok, "status=%s err=%s" % (res.status, err))
    if ok:
        contract, cparts, rr = parts
        t_spec = _spec(contract, "inputs", "T")
        check("Gather i8 table input contract dtype=int8 physical [8,16] ch_pad 16",
              t_spec["dtype"] == "int8"
              and list(t_spec["logical_shape"]) == [8, 4]
              and list(t_spec["physical_shape"]) == [8, 16]
              and int(t_spec["channel_pad"]) == 16, t_spec)
        raw = E.encode_input(table_i8, t_spec)
        exp = np.zeros((8, 16), dtype=np.int8)
        exp[:, :4] = table_i8
        check("Gather i8 table input pack_input bitwise (zero pad)",
              raw == exp.tobytes(), "raw=%d bytes" % len(raw))
        check("Gather i8 input max_abs==0", parts[2]["max_abs"] == 0,
              "max_abs=%r max_ulp=%r" % (parts[2]["max_abs"], parts[2]["max_ulp"]))

    # f16 runtime table, rank-2 constant int32 indices -> [2,2,8]
    table_f16 = rng.normal(0.0, 1.0, size=(8, 8)).astype(np.float16)
    idx2 = np.array([[0, 3], [7, 2]], dtype=np.int32)
    model = _model([helper.make_node("Gather", ["T", "I"], ["Y"], axis=0)],
                   [_vi("T", [8,8], TensorProto.FLOAT16)],
                   [_vi("Y", [2,2,8], TensorProto.FLOAT16)],
                   [_initializer("I", idx2)])
    expected = np.take(table_f16, idx2, axis=0)
    res, parts, err = compile_interpret(model, "gather_f16_table", workdir,
                                        {"T": table_f16.astype(np.float32)},
                                        {"Y": expected})
    ok = res.status == "ok" and parts is not None and parts[2]["ran"]
    check("Gather f16 runtime table + rank-2 constant indices: compile+interpret ok",
          ok, "status=%s err=%s" % (res.status, err))
    if ok:
        check("Gather f16 table max_abs==0", parts[2]["max_abs"] == 0,
              "max_abs=%r max_ulp=%r" % (parts[2]["max_abs"], parts[2]["max_ulp"]))


def test_gather_gap_diagnostics(workdir):
    # runtime int64 indices: embedding_lookup's exact blocker
    model = _model([helper.make_node("Gather", ["T", "I"], ["Y"], axis=0)],
                   [_vi("T", [8,8], TensorProto.FLOAT),
                    _vi("I", [1,2], TensorProto.INT64)],
                   [_vi("Y", [1,2,8], TensorProto.FLOAT)])
    res, _path, lo = compile_model(model, "gap_i64_idx", workdir)
    msg = str((lo.get("error") or {}).get("message") or "")
    check("Gather runtime int64 indices is explicit E_LOWERING (not crash)",
          res.status == "lowering_unsupported" and "int64" in msg
          and "Gather" in msg, "status=%s msg=%s" % (res.status, msg))

    # axis != 0
    idx = np.array([0, 1], dtype=np.int64)
    model = _model([helper.make_node("Gather", ["T", "I"], ["Y"], axis=1)],
                   [_vi("T", [4,8], TensorProto.FLOAT)],
                   [_vi("Y", [4,2], TensorProto.FLOAT)],
                   [_initializer("I", idx)])
    res, _path, lo = compile_model(model, "gap_axis1", workdir)
    msg = str((lo.get("error") or {}).get("message") or "")
    check("Gather axis=1 is explicit E_LOWERING (axis=0 only)",
          res.status == "lowering_unsupported" and "axis=1" in msg,
          "status=%s msg=%s" % (res.status, msg))

    # K > 64
    idx = np.arange(65, dtype=np.int64).reshape(1, 65) % 4
    model = _model([helper.make_node("Gather", ["T", "I"], ["Y"], axis=0)],
                   [_vi("T", [4,8], TensorProto.FLOAT)],
                   [_vi("Y", [1,65,8], TensorProto.FLOAT)],
                   [_initializer("I", idx)])
    res, _path, lo = compile_model(model, "gap_k65", workdir)
    msg = str((lo.get("error") or {}).get("message") or "")
    check("Gather K=65 is explicit E_LOWERING (stock gather K<=64)",
          res.status == "lowering_unsupported" and "K=65" in msg,
          "status=%s msg=%s" % (res.status, msg))


def main(argv=None):
    ap = argparse.ArgumentParser(description="P1 lowering rank-3 IO + Gather tests")
    ap.parse_args(argv)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    with tempfile.TemporaryDirectory(prefix="xmnpu_p1_extra_") as workdir:
        test_rank3_io(workdir)
        test_gather_constant_indices(workdir)
        test_gather_embedding_equivalent_constant_indices(workdir)
        test_gather_runtime_int32_indices(workdir)
        test_gather_const_table_variants(workdir)
        test_gather_gap_diagnostics(workdir)
    print("SUMMARY  %d passed, %d failed" % (passed, failed))
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
