#!/usr/bin/env python3
"""P0 CLI tests: tools/xmnpu_compile.py（导入/诊断/legacy lowering/plan）."""
from __future__ import annotations

import json
import hashlib
import os
import subprocess
import sys
import tempfile

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PY = sys.executable
CLI = os.path.join(HERE, "xmnpu_compile.py")
sys.path.insert(0, HERE)

from xmnpu_ir import Graph, XmnpuError  # noqa: E402
from xmnpu_onnx_importer import import_onnx, lowerable_diagnostics  # noqa: E402
import xmnpu_compile as XC  # noqa: E402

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


def make_conv_relu(path, dynamic=False):
    rng = np.random.default_rng(0)
    w = (rng.standard_normal((16, 16, 3, 3)) * 0.001).astype(np.float16)
    b = (rng.standard_normal((16,)) * 0.001).astype(np.float16)
    shape = ["N", 16, 8, 8] if dynamic else [1, 16, 8, 8]
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT16, shape)
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT16, [1, 16, 8, 8] if not dynamic else ["N", 16, 8, 8])
    w_init = numpy_helper.from_array(w, name="w")
    b_init = numpy_helper.from_array(b, name="b")
    conv = helper.make_node("Conv", ["x", "w", "b"], ["c"], pads=[1, 1, 1, 1], strides=[1, 1])
    relu = helper.make_node("Relu", ["c"], ["y"])
    g = helper.make_graph([conv, relu], "conv_relu", [x], [y], [w_init, b_init])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 7
    onnx.checker.check_model(m)
    onnx.save(m, path)
    return path


def make_pool(path):
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, 8, 8])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1, 4, 4])
    pool = helper.make_node("MaxPool", ["x"], ["y"], kernel_shape=[2, 2], strides=[2, 2])
    g = helper.make_graph([pool], "pool_only", [x], [y])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 7
    onnx.checker.check_model(m)
    onnx.save(m, path)
    return path


def run(args, **kw):
    env = dict(os.environ)
    env["PYTHONPATH"] = HERE + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run([PY, CLI] + args, capture_output=True, text=True, cwd=ROOT, env=env, **kw)


def main():
    tmp = tempfile.mkdtemp(prefix="xmnpu_cli_test_")
    dyn = os.path.join(tmp, "dyn_conv_relu.onnx")
    pool = os.path.join(tmp, "pool.onnx")
    make_conv_relu(dyn, dynamic=True)
    make_pool(pool)

    # 1) API: dynamic model requires shape binding
    try:
        import_onnx(dyn)
        check("dynamic_requires_binding", False, "no exception")
    except XmnpuError as exc:
        check("dynamic_requires_binding", exc.code == "E_DYNAMIC_SHAPE", exc.format())

    # 2) API: shape-bound import via CLI compile_model
    out1 = os.path.join(tmp, "out1")
    res = XC.compile_model(dyn, shape={"x": [1, 16, 8, 8]}, out_dir=out1, run_reference=True)
    check("api_compile_ok", res.status == "ok", res.status)
    check("api_plan_written", bool(res.plan_path) and os.path.isfile(res.plan_path))
    check("api_ir_written", bool(res.ir_path) and os.path.isfile(res.ir_path))
    check("api_ref_outputs", "y" in res.outputs_fnv64, str(res.outputs_fnv64))
    with open(res.ir_path) as f:
        irj = json.load(f)
    g2 = Graph.from_dict(irj)
    g2.verify()
    check("ir_roundtrip_via_cli_file", len(g2.nodes) == len(res.graph.nodes))

    # 3) CLI success path (--shape + --out + --reference + --json)
    out2 = os.path.join(tmp, "out2")
    r = run([dyn, "--shape", "x=1x16x8x8", "--out", out2, "--reference", "--json"])
    ok = r.returncode == 0
    rep = None
    try:
        rep = json.loads(r.stdout)
    except Exception:
        pass
    check("cli_success_exit0", ok, f"rc={r.returncode} stderr={r.stderr[:300]}")
    check("cli_success_json_status", bool(rep) and rep.get("status") == "ok", str(r.stdout)[:200])
    check("cli_success_plan_file", os.path.isfile(os.path.join(out2, "plan.xkg")))
    check("cli_success_report_file", os.path.isfile(os.path.join(out2, "compile_report.json")))
    check("off_tile_elf_none", bool(rep) and rep.get("tile_elf") is None,
          str(rep.get("tile_elf") if rep else None))
    check("off_no_elfs_dir", not os.path.isdir(os.path.join(out2, "elfs")))

    # 3b) P2 TileIR materialization: API + CLI 都落盘 out_dir/elfs/tile_<12hex>.elf 并写 report
    out_tile = os.path.join(tmp, "out_tile")
    res_t = XC.compile_model(dyn, shape={"x": [1, 16, 8, 8]}, lowering="p1",
                             tile_backend="tileir", out_dir=out_tile)
    te = res_t.report.get("tile_elf") or {}
    tpath = te.get("path") or ""
    check("tileir_api_ok", res_t.status == "ok", res_t.status)
    check("tileir_elf_written",
          bool(tpath) and os.path.isfile(tpath)
          and os.path.dirname(os.path.abspath(tpath)) == os.path.abspath(os.path.join(out_tile, "elfs")),
          tpath)
    check("tileir_elf_name", str(te.get("name", "")).startswith("tile_") and tpath.endswith(te.get("name", "~")),
          str(te))
    check("tileir_elf_attr_consistent",
          res_t.tile_elf_path == tpath and bool(res_t.tile_elf_sha256)
          and res_t.tile_elf_sha256 == te.get("sha256"), str(te))
    tdata = open(tpath, "rb").read() if tpath and os.path.isfile(tpath) else b""
    check("tileir_elf_sha_bytes",
          len(tdata) > 0 and len(tdata) == te.get("bytes"),
          f"len={len(tdata)} info={te}")
    check("tileir_elf_sha_match",
          hashlib.sha256(tdata).hexdigest() == te.get("sha256"), te.get("sha256"))
    out4 = os.path.join(tmp, "out4")
    r4 = run([dyn, "--shape", "x=1x16x8x8", "--lowering", "p1", "--tile-backend", "tileir",
              "--out", out4, "--json"])
    rep4 = None
    try:
        rep4 = json.loads(r4.stdout)
    except Exception:
        pass
    te4 = (rep4 or {}).get("tile_elf") or {}
    check("tileir_cli_exit0", r4.returncode == 0, f"rc={r4.returncode} stderr={r4.stderr[:300]}")
    check("tileir_cli_elf_written",
          bool(te4.get("path")) and os.path.isfile(te4["path"])
          and os.path.dirname(os.path.abspath(te4["path"])) == os.path.abspath(os.path.join(out4, "elfs")),
          str(te4))
    with open(os.path.join(out4, "compile_report.json")) as f:
        rep4_file = json.load(f)
    check("tileir_cli_report_has_elf",
          (rep4_file.get("tile_elf") or {}).get("sha256") == te4.get("sha256") and bool(te4), str(te4))

    # 4) CLI unsupported op -> exit 3 with E_LOWERING
    out3 = os.path.join(tmp, "out3")
    r = run([pool, "--out", out3, "--json"])
    rep3 = None
    try:
        rep3 = json.loads(r.stdout)
    except Exception:
        pass
    check("cli_unsupported_exit3", r.returncode == 3, f"rc={r.returncode} out={r.stdout[:200]} err={r.stderr[:200]}")
    check("cli_unsupported_diag",
          bool(rep3) and rep3.get("status") == "lowering_unsupported"
          and any(d.get("op") == "MaxPool" for d in rep3.get("diagnostics", [])),
          str(r.stdout)[:300])
    # strict -> exit 2
    r = run([pool, "--strict-lowering", "--json"])
    check("cli_strict_exit2", r.returncode == 2, f"rc={r.returncode}")

    # 5) analyze-only: unsupported op still exit 0
    r = run([pool, "--analyze-only", "--json"])
    rep5 = None
    try:
        rep5 = json.loads(r.stdout)
    except Exception:
        pass
    check("cli_analyze_only_exit0", r.returncode == 0 and bool(rep5) and rep5.get("status") == "analyze_only",
          f"rc={r.returncode}")

    # 6) dynamic dim unbound -> exit 2 with E_DYNAMIC_SHAPE
    r = run([dyn, "--json"])
    err6 = None
    try:
        err6 = json.loads(r.stdout)
    except Exception:
        pass
    check("cli_dynamic_exit2", r.returncode == 2, f"rc={r.returncode} out={r.stdout[:200]}")
    check("cli_dynamic_code", bool(err6) and err6.get("error", {}).get("code") == "E_DYNAMIC_SHAPE",
          str(r.stdout)[:200])

    # 7) missing file -> exit 2 E_MODEL_PARSE
    r = run([os.path.join(tmp, "nope.onnx"), "--json"])
    err7 = None
    try:
        err7 = json.loads(r.stdout)
    except Exception:
        pass
    check("cli_missing_exit2", r.returncode == 2 and bool(err7) and err7.get("error", {}).get("code") == "E_MODEL_PARSE",
          f"rc={r.returncode}")

    # 8) API: unwritable segment report is a typed E_REPORT (not E_INTERNAL)
    seg_dir = os.path.join(tmp, "seg_report_is_dir")
    os.makedirs(seg_dir, exist_ok=True)
    try:
        XC.compile_model(dyn, shape={"x": [1, 16, 8, 8]}, precision="f16",
                         segment_report=seg_dir)
        check("api_segment_report_dir", False, "no exception")
    except XmnpuError as exc:
        check("api_segment_report_dir", exc.code == "E_REPORT", exc.format())

    # 9) API: auto-segmentation summary write failure is a typed E_REPORT
    out_seg = os.path.join(tmp, "out_seg_fail")
    os.makedirs(os.path.join(out_seg, "segmentation.json"), exist_ok=True)
    orig_seg = XC.compute_plan_segmentation
    try:
        XC.compute_plan_segmentation = lambda plan_text, split_nodes=0: {
            "schema": XC.PLAN_SEGMENTATION_SCHEMA, "triggered": True,
            "split_nodes": int(split_nodes or 0), "segment_count": 1,
            "plan_nodes": 1, "segments": [],
        }
        try:
            XC.compile_model(dyn, shape={"x": [1, 16, 8, 8]}, precision="f16",
                             out_dir=out_seg)
            check("api_segmentation_summary_dir", False, "no exception")
        except XmnpuError as exc:
            check("api_segmentation_summary_dir", exc.code == "E_REPORT", exc.format())
    finally:
        XC.compute_plan_segmentation = orig_seg

    # 10) API: float Cast f16<->f32 goes through the public P1 compile path.
    cast_path = os.path.join(tmp, "cast_f16_f32.onnx")
    xc = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 4, 4])
    yc = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 4, 4])
    gc = helper.make_graph([
        helper.make_node("Cast", ["x"], ["h"], to=TensorProto.FLOAT16),
        helper.make_node("Relu", ["h"], ["r"]),
        helper.make_node("Cast", ["r"], ["y"], to=TensorProto.FLOAT),
    ], "cast_f16_f32", [xc], [yc])
    mc = helper.make_model(gc, opset_imports=[helper.make_opsetid("", 17)])
    mc.ir_version = 8
    onnx.checker.check_model(mc)
    onnx.save(mc, cast_path)
    out_cast = os.path.join(tmp, "out_cast")
    res_cast = XC.compile_model(cast_path, precision="f16", lowering="p1",
                                out_dir=out_cast, run_reference=True)
    check("p1_cast_compile_ok", res_cast.status == "ok", res_cast.status)
    check("p1_cast_reference_outputs", "y" in res_cast.outputs_fnv64,
          str(res_cast.outputs_fnv64))

    print(f"\nSUMMARY {PASS} passed, {FAIL} failed")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
