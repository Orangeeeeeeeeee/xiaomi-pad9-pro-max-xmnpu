#!/usr/bin/env python3
"""P1 lowering coverage: rank-3 NLC graph IO and Gather(axis=0).

Covers the P4 non-CNN model gaps closed in kc-lower:
  * rank-3 [N,S,C] graph inputs/outputs, physical [N,S,Cp] rows, through
    encode_input/decode_output bitwise and real compile+interpret;
  * Gather(axis=0) on materialized tables with constant indices (idx_hex)
    and runtime int32 indices (in=[data, idx]);
  * Gather(axis=0) with runtime int64 indices: each 8-byte little-endian
    index is converted to its low 4-byte int32 word by a verified u8 copy2d
    node (rows=K, copy=4, src_row=8, dst_row=4) and fed as in=[data, conv];
    the lowering advertises a Gather index-range contract in io_layout, and
    the host (build_io_contract / encode_input / run_local) rejects negative,
    >=D and high-32-bit-nonzero int64 index values with E_INPUT_INDEX_RANGE
    (no silent low-word truncation, no interpret run); the real
    embedding_lookup model compiles and interprets bit-exactly against its
    f16 reference;
  * the explicit E_LOWERING diagnostics that remain (axis!=0, K>64).

Run:  tools/mlvenv/bin/python tools/test_xmnpu_p1_lowering_extra.py
"""
import argparse
import hashlib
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
import xmnpu_model_lib as ML  # noqa: E402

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
    -> [1,8,8].  Degraded-path equivalent with constant indices (idx_hex);
    the real model with runtime int64 indices is covered by
    test_gather_runtime_int64_embedding_model."""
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


def test_gather_runtime_int64_indices(workdir):
    rng = np.random.default_rng(97)
    table = (rng.integers(-64, 64, size=(6, 4)).astype(np.float16) / 8.0).astype(np.float32)
    table_f16 = table.astype(np.float16)
    idx = np.array([[0, 5, 2], [1, 1, 4]], dtype=np.int64)
    model = _model([helper.make_node("Gather", ["T", "I"], ["Y"], axis=0)],
                   [_vi("T", [6, 4], TensorProto.FLOAT),
                    _vi("I", [2, 3], TensorProto.INT64)],
                   [_vi("Y", [2, 3, 4], TensorProto.FLOAT)])
    expected = np.take(table_f16, idx, axis=0).astype(np.float32)
    res, parts, err = compile_interpret(model, "gather_runtime_i64", workdir,
                                        {"T": table, "I": idx}, {"Y": expected})
    ok = res.status == "ok" and parts is not None and parts[2]["ran"]
    check("Gather(axis=0) f32 table + runtime int64 indices: compile+interpret ok",
          ok, "status=%s err=%s" % (res.status, err))
    if not ok:
        return
    contract, cparts, rr = parts
    idx_spec = _spec(contract, "inputs", "I")
    check("Gather runtime i64 index input contract (dtype int64, linear [2,3], 48 bytes)",
          idx_spec["dtype"] == "int64"
          and list(idx_spec["logical_shape"]) == [2, 3]
          and list(idx_spec["physical_shape"]) == [2, 3]
          and int(idx_spec["payload_bytes"]) == 48, idx_spec)
    raw_idx = E.encode_input(idx, idx_spec)
    check("Gather runtime i64 index payload is exact little-endian int64 bytes",
          raw_idx == np.ascontiguousarray(idx).astype("<i8").tobytes()
          and len(raw_idx) == 48, len(raw_idx))
    cons = idx_spec.get("index_constraints") or []
    check("Gather runtime i64 contract carries index_constraints kind=gather_index_i64 axis=0 D=6 K=6",
          len(cons) == 1 and cons[0].get("kind") == "gather_index_i64"
          and cons[0].get("axis") == 0 and cons[0].get("D") == 6
          and cons[0].get("K") == 6, cons)
    nodes = cparts["legacy_ir"].get("nodes") or []
    conv = [nd for nd in nodes if nd.get("op") == "copy2d"]
    gath = [nd for nd in nodes if nd.get("op") == "gather"]
    check("Gather runtime i64 lowers to u8 copy2d(rows=6,copy=4,src_row=8,dst_row=4) -> gather(in=[T,conv])",
          len(conv) == 1 and len(gath) == 1
          and conv[0].get("dtype") == "u8"
          and conv[0].get("rows") == 6 and conv[0].get("copy") == 4
          and conv[0].get("src_row") == 8 and conv[0].get("dst_row") == 4
          and conv[0].get("src_off") == 0 and conv[0].get("dst_off") == 0
          and len(gath[0].get("in") or []) == 2
          and gath[0]["in"][1] == conv[0].get("out")
          and gath[0].get("K") == 6,
          "conv=%r gather=%r" % (conv, gath))
    check("Gather runtime i64 indices interpret max_abs==0 (vs f16 table reference)",
          rr["max_abs"] == 0, "max_abs=%r max_ulp=%r" % (rr["max_abs"], rr["max_ulp"]))
    exp_meta = [(m["name"], m["sha256"], m["payload_bytes"]) for m in rr["outputs"]]
    exp_sha = hashlib.sha256(
        np.take(table_f16, idx, axis=0).astype(np.float16).tobytes()).hexdigest()
    check("Gather runtime i64 index output sha256 matches f16 take() reference",
          len(rr["outputs"]) == 1 and rr["outputs"][0]["name"] == "Y"
          and rr["outputs"][0]["sha256"] == exp_sha
          and int(rr["outputs"][0]["payload_bytes"]) == 2 * 3 * 16 * 2,
          "meta=%r exp_sha=%s" % (exp_meta, exp_sha))
    # Host-side runtime range check: 2**32+1 would silently truncate to the
    # valid low word 1, 2**40 to the valid low word 0; both must be rejected
    # instead.  -1 and D (6) are out of ONNX Gather range as well.
    binding = E.bind_io_buffers(contract, cparts["compiled"], cparts["legacy_ir"])
    bad_cases = (
        ("high32", np.array([[0, 2**32 + 1, 2], [1, 1, 4]], dtype=np.int64), 2**32 + 1),
        ("high40", np.array([[0, 2**40, 2], [1, 1, 4]], dtype=np.int64), 2**40),
        ("oob", np.array([[0, 6, 2], [1, 1, 4]], dtype=np.int64), 6),
        ("neg", np.array([[0, -1, 2], [1, 1, 4]], dtype=np.int64), -1),
    )
    errs = {}
    for tag, bad, val in bad_cases:
        rec = {"val": val}
        try:
            E.encode_input(bad, idx_spec)
            rec["encode"] = None
        except E.ModelE2EError as exc:
            rec["encode"] = exc
        try:
            E.build_io_contract(cparts["io_layout"], {"T": table, "I": bad},
                                {"Y": expected}, precision="f16")
            rec["contract"] = None
        except E.ModelE2EError as exc:
            rec["contract"] = exc
        try:
            E.run_local(contract, {"T": table, "I": bad}, {"Y": expected},
                        binding, cparts["compiled"], cparts["legacy_ir"],
                        precision="f16", model_id="gather_runtime_i64_" + tag)
            rec["run"] = None
        except E.ModelE2EError as exc:
            rec["run"] = exc
        errs[tag] = rec
    for tag, bad, val in bad_cases:
        rec = errs[tag]
        for path, label in (("encode", "encode_input"),
                            ("contract", "build_io_contract"),
                            ("run", "run_local(contract)")):
            exc = rec[path]
            msg = exc.message if exc is not None else ""
            check("Gather runtime i64 %s index %d raises E_INPUT_INDEX_RANGE via %s "
                  "(input name/position/value/D, no interpret)" % (tag, val, label),
                  exc is not None and exc.code == "E_INPUT_INDEX_RANGE"
                  and "input 'I'" in msg and "(0, 1)" in msg and "flat 1" in msg
                  and ("= %d" % val) in msg and "Gather(axis=0, D=6)" in msg
                  and (exc.details or {}).get("value") == val
                  and (exc.details or {}).get("position") == [0, 1]
                  and (exc.details or {}).get("D") == 6
                  and "E_INTERPRET" not in msg,
                  "exc=%r msg=%r details=%r" % (
                      type(exc).__name__ if exc is not None else None, msg,
                      (exc.details if exc is not None else None)))


def test_gather_runtime_int64_embedding_model(workdir):
    raw = os.path.join(ROOT, "models", "prepared", "embedding_lookup.onnx")
    golden_path = os.path.join(ROOT, "models", "golden", "embedding_lookup.npz")
    if not (os.path.exists(raw) and os.path.exists(golden_path)):
        check("embedding_lookup prepared model + golden present", False,
              "raw=%s golden=%s" % (raw, golden_path))
        return
    z = np.load(golden_path)
    gold_in = {"token_ids": z["in::token_ids"]}
    gold_out = {"embeddings": z["out::embeddings"]}
    res = XC.compile_model(raw, out_dir=os.path.join(workdir, "out_embedding_lookup"),
                           precision="f16", lowering="p1")
    lo = res.report.get("lowering") or {}
    ok = res.status == "ok"
    check("embedding_lookup runtime int64 Gather: P1 compile ok (no longer lowering_unsupported)",
          ok, "status=%s err=%s" % (res.status, (lo.get("error") or {}).get("message")))
    if not ok:
        return
    check("embedding_lookup lowering ops = [copy2d, gather]; i64_idx_convert_nodes=1, gather_nodes=1",
          lo.get("legacy_ops") == ["copy2d", "gather"]
          and (lo.get("stats") or {}).get("i64_idx_convert_nodes") == 1
          and (lo.get("stats") or {}).get("gather_nodes") == 1,
          "ops=%s stats=%r" % (lo.get("legacy_ops"), lo.get("stats")))
    check("embedding_lookup lowering note records runtime int64 low-word copy2d conversion",
          any("Gather" in str(n) and "int64" in str(n) and "copy2d" in str(n)
              for n in (lo.get("notes") or [])), lo.get("notes"))
    parts = E.extract_compile_parts(res, raw, os.path.join(workdir, "work_embedding_lookup"))
    contract = E.build_io_contract(parts["io_layout"], gold_in, gold_out, precision="f16")
    binding = E.bind_io_buffers(contract, parts["compiled"], parts["legacy_ir"])
    rr = E.run_local(contract, gold_in, gold_out, binding, parts["compiled"],
                     parts["legacy_ir"], precision="f16", model_id="embedding_lookup")
    check("embedding_lookup GC.interpret ok: ran, fail_count=0, max_abs<=1e-3 (f16 vs ORT f32)",
          rr["ran"] and rr["ok"] and rr.get("fail_count") == 0
          and rr["max_abs"] is not None and rr["max_abs"] <= 1e-3,
          "ran=%s ok=%s fail=%s max_abs=%r max_ulp=%r"
          % (rr["ran"], rr["ok"], rr.get("fail_count"), rr["max_abs"], rr["max_ulp"]))
    idx_spec = _spec(contract, "inputs", "token_ids")
    check("embedding_lookup token_ids contract: int64 logical/physical [1,8], 64 bytes",
          idx_spec["dtype"] == "int64"
          and list(idx_spec["logical_shape"]) == [1, 8]
          and list(idx_spec["physical_shape"]) == [1, 8]
          and int(idx_spec["payload_bytes"]) == 64, idx_spec)
    emb_cons = idx_spec.get("index_constraints") or []
    check("embedding_lookup token_ids contract carries index_constraints axis=0 D=64 K=8",
          len(emb_cons) == 1 and emb_cons[0].get("kind") == "gather_index_i64"
          and emb_cons[0].get("axis") == 0 and emb_cons[0].get("D") == 64
          and emb_cons[0].get("K") == 8, emb_cons)
    bad_tok = gold_in["token_ids"].astype(np.int64).copy()
    flat_tok = bad_tok.reshape(-1)
    orig_tok = int(flat_tok[2])
    flat_tok[2] = (1 << 32) + orig_tok  # low word stays a valid token id
    emb_err = None
    try:
        E.encode_input(bad_tok, idx_spec)
    except E.ModelE2EError as exc:
        emb_err = exc
    check("embedding_lookup token_ids with high-32-bit bits set raises E_INPUT_INDEX_RANGE "
          "(no silent low-word truncation to token %d)" % orig_tok,
          emb_err is not None and emb_err.code == "E_INPUT_INDEX_RANGE"
          and "input 'token_ids'" in emb_err.message
          and "(0, 2)" in emb_err.message and "flat 2" in emb_err.message
          and ("= %d" % ((1 << 32) + orig_tok)) in emb_err.message
          and "Gather(axis=0, D=64)" in emb_err.message,
          "err=%r" % (emb_err,))
    m = onnx.load(raw)
    table = None
    for init in m.graph.initializer:
        if init.name == "embedding_table":
            table = numpy_helper.to_array(init)
    idx = gold_in["token_ids"]
    expected = np.take(table.astype(np.float16), idx, axis=0).astype(np.float16)
    exp_bytes = expected.tobytes()
    gold_f16 = gold_out["embeddings"].astype(np.float16)
    check("embedding_lookup f16 reference == ORT f32 golden cast to f16 (0 mismatches)",
          exp_bytes == gold_f16.tobytes(), "table is None" if table is None else "")
    out_meta = rr["outputs"]
    check("embedding_lookup GC.interpret output sha256 matches f16 take() reference "
          "(231f16cc...e5a5)",
          len(out_meta) == 1 and out_meta[0]["name"] == "embeddings"
          and out_meta[0]["sha256"] == hashlib.sha256(exp_bytes).hexdigest()
          and out_meta[0]["sha256"].startswith("231f16cc8f2a4b6e")
          and out_meta[0]["sha256"].endswith("554ad736e5a5")
          and list(out_meta[0]["physical_shape"]) == [1, 8, 16]
          and int(out_meta[0]["payload_bytes"]) == 256,
          "out=%r exp_sha=%s" % (out_meta, hashlib.sha256(exp_bytes).hexdigest()))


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


def test_gather_runtime_int64_run_case_precheck(workdir):
    """run_case rejects bad runtime int64 Gather golden indices before compile.

    compile_model is value-blind and writes plan.xkg/ir_v2.json into its
    out_dir; run_case must derive the lowering index constraints and raise
    E_INPUT_INDEX_RANGE *before* compile so no plan exists / nothing runs.
    """
    raw = os.path.join(ROOT, "models", "prepared", "embedding_lookup.onnx")
    golden_path = os.path.join(ROOT, "models", "golden", "embedding_lookup.npz")
    if not (os.path.exists(raw) and os.path.exists(golden_path)):
        check("embedding_lookup model + golden present for run_case precheck", False,
              "raw=%s golden=%s" % (raw, golden_path))
        return
    gold = ML.load_golden_npz(golden_path)
    ids = np.asarray(gold["inputs"]["token_ids"]).astype(np.int64)
    meta = dict(gold.get("meta") or {})
    meta["id"] = "embedding_lookup_precheck"
    meta["prepared_sha256"] = ML.sha256_file(raw)
    cases = (
        ("high32", 2**32 + 1, "high 32 bits nonzero"),
        ("high40", 2**40, "high 32 bits nonzero"),
        ("oob", 64, "index >= D"),
        ("neg", -1, "negative index"),
    )
    for tag, val, reason in cases:
        bad = ids.copy().reshape(-1)
        pos = 2
        bad[pos] = val
        bad = bad.reshape(ids.shape)
        case_dir = os.path.join(workdir, "precheck_" + tag)
        bad_path = os.path.join(case_dir, "bad.npz")
        ML.save_golden_npz(bad_path, {"token_ids": bad}, gold["outputs"], meta)
        case = E.Case(id=meta["id"], model_path=raw, golden_path=bad_path)
        wd = os.path.join(case_dir, "work")
        rep = E.run_case(case, mode="local", precision="f16", work_dir=wd,
                         report_dir=None, write_report=False)
        blockers = [b for b in (rep.get("blockers") or [])
                    if b.get("code") == "E_INPUT_INDEX_RANGE"]
        msg = str(blockers[0].get("message") or "") if blockers else ""
        check("run_case precompile rejects token_ids[0,2]=%d (%s) with "
              "E_INPUT_INDEX_RANGE before compile, no plan/IR written, nothing executed"
              % (val, tag),
              rep.get("status") == "fail" and rep.get("ok") is False
              and len(blockers) == 1
              and "input 'token_ids'" in msg and "(0, 2)" in msg
              and ("= %d" % val) in msg and "Gather(axis=0, D=64)" in msg
              and reason in msg
              and not os.path.exists(os.path.join(wd, "plan.xkg"))
              and not os.path.exists(os.path.join(wd, "ir_v2.json"))
              and not (rep.get("checks") or {}).get("compile", {}).get("ran")
              and not (rep.get("checks") or {}).get("local", {}).get("ran")
              and not (rep.get("checks") or {}).get("device", {}).get("ran"),
              "status=%s blockers=%r files=%r checks=%r" % (
                  rep.get("status"), blockers,
                  sorted(os.listdir(wd)) if os.path.isdir(wd) else None,
                  {k: v for k, v in (rep.get("checks") or {}).items()
                   if k in ("compile", "local", "device")}))
    # Positive: in-range [0, 64) indices pass the precompile validation.
    ok_pos = False
    try:
        E._precheck_golden_index_constraints(
            E.Case(id=meta["id"], model_path=raw, golden_path=golden_path),
            {"token_ids": ids}, precision="f16")
        ok_pos = True
    except Exception as exc:  # noqa: BLE001
        ok_pos = False
        check("_precheck_golden_index_constraints valid [0,D) indices", False, repr(exc))
    if ok_pos:
        check("_precheck_golden_index_constraints valid [0,D) indices pass", True)


def main(argv=None):
    ap = argparse.ArgumentParser(description="P1 lowering rank-3 IO + Gather tests")
    ap.parse_args(argv)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    with tempfile.TemporaryDirectory(prefix="xmnpu_p1_extra_") as workdir:
        test_rank3_io(workdir)
        test_gather_constant_indices(workdir)
        test_gather_embedding_equivalent_constant_indices(workdir)
        test_gather_runtime_int32_indices(workdir)
        test_gather_runtime_int64_indices(workdir)
        test_gather_runtime_int64_embedding_model(workdir)
        test_gather_const_table_variants(workdir)
        test_gather_gap_diagnostics(workdir)
        test_gather_runtime_int64_run_case_precheck(workdir)
    print("SUMMARY  %d passed, %d failed" % (passed, failed))
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
