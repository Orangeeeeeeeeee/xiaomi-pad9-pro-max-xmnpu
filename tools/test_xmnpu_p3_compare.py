#!/usr/bin/env python3
"""Host-only tests for tools/xmnpu_p3_compare.py (no device access).

Run: tools/mlvenv/bin/python tools/test_xmnpu_p3_compare.py
     tools/mlvenv/bin/python tools/test_xmnpu_p3_compare.py --quick   # skip full compiles
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import xmnpu_ir as IR  # noqa: E402
import xmnpu_compile as XC  # noqa: E402
import xmnpu_passes as P  # noqa: E402
import xmnpu_p3_compare as C  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PREPARED = os.path.join(REPO, "models", "prepared")

REQUIRED_RESULT_KEYS = (
    "id", "mode", "status", "error", "plan_sha256", "plan_bytes",
    "plan_nodes", "plan_node_count", "plan_edges", "plan_bufs",
    "plan_subbufs", "compile_ms", "outputs_fnv64", "bitwise_equal_to_base",
    "local", "optimization", "memplan",
)

SAMPLE_PLAN = """# xmnpu plan v2
buf x 16384 in
buf w 64 hex:0000000000000000
buf y 256 out
node n0 convSplitHW.elf convSplitHW arg=va5:abc:in_x:16384:0:0:0:0:0:0:0:0:0:0:0:1:1:1:1:1:1:1:1:1:1 arg=raw:0000:1 arg=u32:32768 arg=u32:16384 arg=ptr:0 arg=u64:0 block=0 dispatch=0
node n1 tile_add_f16.elf tile_add_f16 arg=tma:111:2:0:0:0:0:0:0:0:0:0:0:0:0:0:0:0:0:0:0:0:0:0:0:0:0:0:0:0:0:0:0 arg=tma:222:2:1:0:0:0:0:0:0:0:0:0:0:0:0:0:0:0:0:0:0:0:0:0:0:0:0:0:0:0:0:0 arg=tma:333:2:2:0:0:0:0:0:0:0:0:0:0:0:0:0:0:0:0:0:0:0:0:0:0:0:0:0:0:0:0:0
edge n0 n1
"""


# ---------------------------------------------------------------- unit tests
def test_modes_and_models_parsing():
    assert C.parse_modes() == C.DEFAULT_MODES
    assert C.parse_modes("base,opt,affine") == ["base", "opt", "affine"]
    assert C.parse_modes(["base", "base", "memplan"]) == ["base", "memplan"]
    for bad in ("nope", "base,bogus"):
        try:
            C.parse_modes(bad)
        except IR.XmnpuError as exc:
            assert exc.code == "E_ATTR_VALUE"
            assert "valid modes" in exc.hint
        else:
            raise AssertionError("expected E_ATTR_VALUE for %r" % bad)
    assert C.parse_models("mnist,super_resolution") == ["mnist", "super_resolution"]
    assert C.parse_models("all") == C.M1_MODELS
    assert len(C.parse_models("all")) == 15
    assert C.parse_models("default") == C.DEFAULT_MODELS
    assert "affine" in C.MODES and "memplan" in C.MODES and "opt_memplan" in C.MODES
    assert "autosplit" in C.MODES
    for m in C.MODES:
        spec = C.resolve_mode(m)
        assert spec["name"] == m
        assert spec["description"]
    assert C.resolve_tile_backend("densenet121") == "tileir"
    assert C.resolve_tile_backend("googlenet") == "tileir"
    assert C.resolve_tile_backend("mnist") == "off"
    assert C.resolve_tile_backend("mnist", "tileir") == "tileir"
    assert C.resolve_tile_backend("densenet121", "off") == "off"
    try:
        C.resolve_tile_backend("mnist", "bogus")
    except IR.XmnpuError as exc:
        assert exc.code == "E_ATTR_VALUE"
    else:
        raise AssertionError("expected E_ATTR_VALUE")
    try:
        C.parse_models("../etc/passwd")
    except IR.XmnpuError as exc:
        assert exc.code == "E_INPUT"
    else:
        raise AssertionError("expected E_INPUT")
    try:
        C.parse_models(" , ")
    except IR.XmnpuError as exc:
        assert exc.code == "E_INPUT"
    else:
        raise AssertionError("expected E_INPUT")


def test_compile_mode_options_mapping():
    """compile_mode maps each mode to the right opt-in compile_model kwargs."""
    calls = []
    orig = XC.compile_model

    def fake(path, **kw):
        calls.append((path, kw))
        return object()

    XC.compile_model = fake
    try:
        C.compile_mode("m.onnx", "base", precision="f16", default_batch=1,
                       run_reference=False, tile_backend="off")
        C.compile_mode("m.onnx", "opt")
        C.compile_mode("m.onnx", "affine")
        C.compile_mode("m.onnx", "memplan")
        C.compile_mode("m.onnx", "opt_memplan")
        C.compile_mode("m.onnx", "affine_memplan")
        C.compile_mode("m.onnx", "autosplit")
    finally:
        XC.compile_model = orig
    base = calls[0][1]
    assert "optimize" not in base and "memplan" not in base and "passes" not in base
    assert base["precision"] == "f16" and base["run_reference"] is False
    opt = calls[1][1]
    assert opt["optimize"] is True and "passes" not in opt and "memplan" not in opt
    affine = calls[2][1]
    assert affine["optimize"] is True and affine["passes"] == list(P.AFFINE_PASSES)
    assert "memplan" not in affine
    mp = calls[3][1]
    assert mp["memplan"] is True and "optimize" not in mp and "passes" not in mp
    om = calls[4][1]
    assert om["optimize"] is True and om["memplan"] is True and "passes" not in om
    am = calls[5][1]
    assert am["optimize"] is True and am["memplan"] is True
    assert am["passes"] == list(P.AFFINE_PASSES)
    auto = calls[6][1]
    assert "optimize" not in auto and "memplan" not in auto and "passes" not in auto
    assert auto["precision"] == "f16"


def test_autosplit_manifest_and_declared_nonbitwise():
    """autosplit mode + plan manifest + declared non-bitwise accounting."""
    def _e(mode, sha, seg=None, opt=None, expectation="bitwise", fnv=None):
        return {
            "id": "m", "mode": mode, "status": "ok", "error": None,
            "plan_sha256": sha, "plan_bytes": 100, "plan_nodes": 10,
            "plan_node_count": 10, "plan_edges": 4, "plan_bufs": 5,
            "plan_subbufs": 0, "plan_buf_bytes": 1000,
            "plan_arg_bytes_est": 500, "compile_ms": 1.0,
            "tile_backend": "tileir",
            "outputs_fnv64": fnv if fnv is not None else {"o": "aa"},
            "bitwise_equal_to_base": None, "bitwise_source": None,
            "ir_bitwise_equal_to_base": None,
            "optimization": None, "optimization_summary": opt,
            "bitwise_expectation": expectation,
            "bitwise_declared_non_bitwise": None,
            "bitwise_unexpected": None,
            "memplan": None, "graph": {"ir_nodes": 12}, "local": None,
            "segmentation": seg, "delta_vs_base": None,
        }
    seg_split = {"triggered": True, "split_nodes": 3000, "segment_count": 3,
                 "reason": ["nodes"], "clamped": False, "ok": True,
                 "max_segment_nodes": 3000,
                 "max_segment_arg_bytes_est": 900000,
                 "runner_args": ["--split-nodes", "3000", "--no-inspect"],
                 "issues": []}
    entries = {
        "base": _e("base", "a" * 64, seg_split),
        "affine": _e("affine", "b" * 64, seg_split,
                     opt={"applied": ["conv_affine"], "affine_folded_groups": 59,
                          "affine_removed_nodes": 177},
                     expectation="non_bitwise_allowed", fnv={"o": "bb"}),
        "opt": _e("opt", "c" * 64, seg_split, fnv={"o": "aa"}),
        "autosplit": _e("autosplit", "a" * 64, seg_split),
    }
    entries["autosplit"]["local"] = {"outputs_sha256": {"o": "s1"}}
    entries["base"]["local"] = {"outputs_sha256": {"o": "s1"}}
    entries["affine"]["local"] = {"ok": True, "fail_count": 0,
                                  "outputs_sha256": {"o": "s2"}}
    C._compare_to_base(entries)
    assert entries["opt"]["bitwise_equal_to_base"] is True
    assert entries["opt"]["bitwise_unexpected"] is False
    assert entries["affine"]["bitwise_equal_to_base"] is False
    assert entries["affine"]["bitwise_declared_non_bitwise"] is True
    assert entries["affine"]["bitwise_unexpected"] is False
    rows = [dict(e, id="m") for e in entries.values()]
    sm = C._summarize(rows, ["base", "opt", "affine", "autosplit"])["by_mode"]
    assert sm["opt"]["bitwise_unexpected"] == []
    assert sm["affine"]["bitwise_declared_non_bitwise"] == ["m"]
    assert sm["affine"]["bitwise_unexpected"] == []
    assert sm["opt"]["autosplit_triggered"] == ["m"]
    assert sm["opt"]["max_segment_arg_bytes_est"] == 900000
    rep = {
        "schema": C.SCHEMA, "generated_at": "2026-01-01T00:00:00Z",
        "precision": "f16", "default_batch": 1, "tile_backend": "auto",
        "modes": [{"name": m, "description": "d"} for m in
                  ("base", "opt", "affine", "autosplit")],
        "models": ["m"],
        "models_meta": [{
            "id": "m", "tile_backend": "tileir",
            "modes": ["base", "opt", "affine", "autosplit"],
            "runner_args": {m: seg_split["runner_args"] for m in
                            ("base", "opt", "affine", "autosplit")},
            "segment_count": {m: 3 for m in
                              ("base", "opt", "affine", "autosplit")},
        }],
        "results": rows,
        "summary": {"models_total": 1, "by_mode": sm},
    }
    md = C.render_markdown(rep)
    assert "NO (declared)" in md
    assert "## Declared non-bitwise modes / autosplit" in md
    assert "--split-nodes 3000" in md
    man = C.build_plan_manifest(rep)
    assert man["schema"] == "xmnpu.p3.plan_manifest.v1"
    assert man["device_access"] is False
    assert man["frozen_base_plan_sha256"] == {"m": "a" * 64}
    mref = man["models"]["m"]
    assert mref["base"]["plan_sha256"] == "a" * 64
    assert mref["base"]["plan_bytes"] == 100
    assert mref["modes"]["opt"]["plan_sha256"] == "c" * 64
    assert mref["runner_args"]["autosplit"] == seg_split["runner_args"]
    assert mref["bitwise_declared_non_bitwise"]["affine"] is True


def test_plan_metrics():
    pm = C.plan_metrics(SAMPLE_PLAN)
    assert pm["plan_bytes"] == len(SAMPLE_PLAN.encode("utf-8"))
    assert pm["plan_sha256"] == __import__("hashlib").sha256(
        SAMPLE_PLAN.encode("utf-8")).hexdigest()
    assert pm["plan_nodes"] == 2 and pm["plan_node_count"] == 2
    assert pm["plan_edges"] == 1
    assert pm["plan_bufs"] == 3 and pm["plan_subbufs"] == 0
    assert pm["plan_buf_bytes"] == 16384 + 64 + 256
    # arg byte estimate (16-byte xparam overhead + payload):
    # n0: va5 17 + raw 18 + u32 20 + u32 20 + ptr 24 + u64 24 = 123
    # n1: 3 tma * 80 = 240
    assert pm["plan_arg_bytes_est"] == 123 + 240
    assert pm["max_node_arg_bytes_est"] == 240
    assert XC._plan_node_arg_bytes("arg=raw:0000:1") == 16 + 2
    assert XC._plan_node_arg_bytes("arg=u32:32768") == 16 + 4
    assert XC._plan_node_arg_bytes("arg=ptr:0") == 16 + 8
    assert XC._plan_node_arg_bytes("arg=tma:" + ":".join(["0"] * 33)) == 16 + 64
    assert XC._plan_node_arg_bytes(
        "arg=va5:abc:in_x:16384:0:0:0:0:0:0:0:0:0:0:0:1:1:1:1:1:1:1:1:1:1") == 16 + 1


def test_compare_and_summarize_unit():
    entries = {
        "base": {"id": "m", "mode": "base", "status": "ok",
                 "plan_sha256": "a" * 64, "plan_bytes": 100, "plan_nodes": 10,
                 "plan_node_count": 10, "plan_bufs": 5, "plan_edges": 4,
                 "plan_subbufs": 0, "plan_buf_bytes": 1000,
                 "outputs_fnv64": {"out": "0123456789abcdef"},
                 "local": None, "bitwise_equal_to_base": None},
        "opt": {"id": "m", "mode": "opt", "status": "ok",
                "plan_sha256": "b" * 64, "plan_bytes": 80, "plan_nodes": 8,
                "plan_node_count": 8, "plan_bufs": 5, "plan_edges": 3,
                "plan_subbufs": 0, "plan_buf_bytes": 900,
                "outputs_fnv64": {"out": "0123456789abcdef"},
                "local": None, "bitwise_equal_to_base": None},
        "memplan": {"id": "m", "mode": "memplan", "status": "ok",
                    "plan_sha256": "c" * 64, "plan_bytes": 120, "plan_nodes": 10,
                    "plan_node_count": 10, "plan_bufs": 2, "plan_edges": 5,
                    "plan_subbufs": 4, "plan_buf_bytes": 2000,
                    "outputs_fnv64": {"out": "fedcba9876543210"},
                    "local": None, "bitwise_equal_to_base": None},
        "bad": {"id": "m", "mode": "bad", "status": "error", "error": {"code": "E"},
                "plan_sha256": None, "plan_bytes": None, "plan_nodes": None,
                "plan_bufs": None, "plan_edges": None, "plan_subbufs": None},
    }
    C._compare_to_base(entries)
    assert entries["base"]["bitwise_equal_to_base"] is None
    assert entries["opt"]["bitwise_equal_to_base"] is True
    assert entries["opt"]["bitwise_source"] == "outputs_fnv64"
    assert entries["opt"]["delta_vs_base"]["plan_bytes"] == -20
    assert entries["opt"]["delta_vs_base"]["plan_nodes"] == -2
    assert entries["memplan"]["bitwise_equal_to_base"] is False
    assert entries["memplan"]["delta_vs_base"]["plan_bufs"] == -3
    assert entries["bad"]["bitwise_equal_to_base"] is None
    assert entries["bad"]["delta_vs_base"] is None
    # local-sha fallback when outputs_fnv64 missing
    entries2 = {
        "base": {"id": "m", "mode": "base", "status": "ok", "plan_sha256": "a",
                 "plan_bytes": 1, "plan_nodes": 1, "plan_node_count": 1,
                 "plan_bufs": 1, "plan_edges": 0, "plan_subbufs": 0,
                 "plan_buf_bytes": 1, "outputs_fnv64": {},
                 "local": {"outputs_sha256": {"o": "xx"}}},
        "affine": {"id": "m", "mode": "affine", "status": "ok", "plan_sha256": "a",
                   "plan_bytes": 1, "plan_nodes": 1, "plan_node_count": 1,
                   "plan_bufs": 1, "plan_edges": 0, "plan_subbufs": 0,
                   "plan_buf_bytes": 1, "outputs_fnv64": {},
                   "local": {"outputs_sha256": {"o": "xx"}}},
    }
    C._compare_to_base(entries2)
    assert entries2["affine"]["bitwise_equal_to_base"] is True
    assert entries2["affine"]["bitwise_source"] == "local_outputs_sha256"
    # local plan-output sha takes precedence over IR-level fnv64 when both exist
    entries3 = {
        "base": {"id": "m", "mode": "base", "status": "ok", "plan_sha256": "a",
                 "plan_bytes": 1, "plan_nodes": 1, "plan_node_count": 1,
                 "plan_bufs": 1, "plan_edges": 0, "plan_subbufs": 0,
                 "plan_buf_bytes": 1, "outputs_fnv64": {"o": "same"},
                 "local": {"outputs_sha256": {"o": "sha_base"}}},
        "affine": {"id": "m", "mode": "affine", "status": "ok", "plan_sha256": "a",
                   "plan_bytes": 1, "plan_nodes": 1, "plan_node_count": 1,
                   "plan_bufs": 1, "plan_edges": 0, "plan_subbufs": 0,
                   "plan_buf_bytes": 1, "outputs_fnv64": {"o": "same"},
                   "local": {"outputs_sha256": {"o": "sha_other"}}},
    }
    C._compare_to_base(entries3)
    assert entries3["affine"]["bitwise_equal_to_base"] is False
    assert entries3["affine"]["bitwise_source"] == "local_outputs_sha256"
    assert entries3["affine"]["ir_bitwise_equal_to_base"] is True
    rows = [dict(entries["base"], id="m1"), dict(entries["opt"], id="m1"),
            dict(entries["memplan"], id="m1"), dict(entries["bad"], id="m1"),
            dict(entries["opt"], id="m2", plan_bytes=10, plan_nodes=1)]
    sm = C._summarize(rows, ["base", "opt", "memplan", "bad"])
    assert sm["models_total"] == 2
    bm = sm["by_mode"]
    assert bm["base"]["ok"] == 1 and bm["base"]["bitwise_equal_to_base"] is None
    assert bm["opt"]["ok"] == 2 and bm["opt"]["error"] == 0
    assert bm["opt"]["bitwise_equal_to_base"] == ["m1", "m2"]
    assert bm["opt"]["bitwise_not_equal_to_base"] == []
    assert bm["opt"]["plan_bytes_total"] == 80 + 10
    assert bm["memplan"]["bitwise_not_equal_to_base"] == ["m1"]
    assert bm["bad"]["error"] == 1 and bm["bad"]["error_models"] == ["m1"]


def test_markdown_and_error_helpers():
    entry = {
        "id": "m", "mode": "base", "status": "ok", "error": None,
        "plan_sha256": "a" * 64, "plan_bytes": 10, "plan_nodes": 2,
        "plan_node_count": 2, "plan_edges": 1, "plan_bufs": 3,
        "plan_subbufs": 0, "plan_buf_bytes": 100, "plan_arg_bytes_est": 10,
        "max_node_arg_bytes_est": 10, "compile_ms": 1.5,
        "outputs_fnv64": {"o": "0011223344556677"}, "bitwise_equal_to_base": None,
        "bitwise_source": None, "local": None, "optimization": None,
        "memplan": None, "graph": {"ir_nodes": 4}, "segmentation": None,
        "delta_vs_base": None,
    }
    rep = {
        "schema": C.SCHEMA, "generated_at": "2026-01-01T00:00:00Z",
        "precision": "f16", "default_batch": 1, "tile_backend": "off",
        "modes": [{"name": "base", "description": "d"}],
        "results": [entry],
        "summary": {"models_total": 1, "by_mode": {"base": {
            "ok": 1, "error": 0, "plan_bytes_total": 10, "plan_nodes_total": 2,
            "bitwise_equal_to_base": None, "local_golden_ok": []}}},
    }
    md = C.render_markdown(rep)
    assert "| m | base | ok | 10 |" in md
    assert "device_access: **false**" in md
    err = C._error_entry("opt", RuntimeError("boom"))
    for k in REQUIRED_RESULT_KEYS:
        assert k in err, k
    assert err["status"] == "error" and err["error"]["code"] == "RuntimeError"
    err2 = C._error_entry("opt", IR.XmnpuError("E_X", "bad"))
    assert err2["error"]["code"] == "E_X"
    le = C._local_error(IR.XmnpuError("E_Y", "nope"))
    assert le["ok"] is False and le["error"]["code"] == "E_Y"
    # host-only module never imports subprocess/socket (no device access)
    assert not hasattr(C, "subprocess") and not hasattr(C, "socket")


def test_missing_model_is_error_entry():
    rep = C.build_report(["no_such_model_xyz"], ["base", "opt"],
                         run_reference=False, generated_at="2026-01-01T00:00:00Z")
    assert len(rep["results"]) == 2
    for e in rep["results"]:
        assert e["id"] == "no_such_model_xyz"
        assert e["status"] == "error"
        assert e["error"]["code"] == "E_MODEL_MISSING"
        for k in REQUIRED_RESULT_KEYS:
            assert k in e, k
    assert rep["summary"]["by_mode"]["base"]["error"] == 1
    assert rep["device_access"] is False


# ---------------------------------------------------------------- compile tests
def test_mnist_modes_report_and_manifest_fields():
    """Full compile of mnist across all modes; checks schema + invariants."""
    rep = C.build_report(
        ["mnist"], ["base", "opt", "affine", "memplan", "opt_memplan"],
        run_reference=True, generated_at="2026-01-01T00:00:00Z")
    assert rep["schema"] == "xmnpu.p3.compare.v1"
    assert rep["device_access"] is False
    assert rep["precision"] == "f16"
    assert rep["models"] == ["mnist"]
    for e in rep["results"]:
        for k in REQUIRED_RESULT_KEYS:
            assert k in e, k
        assert e["id"] == "mnist"
        assert e["status"] == "ok", e.get("error")
        assert len(e["plan_sha256"]) == 64
        assert e["plan_node_count"] == e["plan_nodes"]
        assert e["compile_ms"] > 0
        assert e["outputs_fnv64"], "mnist should produce reference outputs"
    by_mode = {e["mode"]: e for e in rep["results"]}
    base = by_mode["base"]
    # frozen M1 base plan sha for mnist (must not drift)
    assert base["plan_sha256"].startswith("5c650c473905")
    assert base["plan_bytes"] == 26354
    assert base["bitwise_equal_to_base"] is None
    # opt on mnist changes nothing (no fusable float chain) -> identical plan
    assert by_mode["opt"]["plan_sha256"] == base["plan_sha256"]
    assert by_mode["opt"]["bitwise_equal_to_base"] is True
    # affine folds BN into conv (opt-in only); outputs bitwise equal
    assert by_mode["affine"]["plan_sha256"] != base["plan_sha256"]
    assert by_mode["affine"]["plan_bytes"] < base["plan_bytes"]
    assert by_mode["affine"]["bitwise_equal_to_base"] is True
    # memplan rewrites buffers/arena but preserves nodes and bitwise outputs
    for m in ("memplan", "opt_memplan"):
        e = by_mode[m]
        assert e["plan_sha256"] != base["plan_sha256"]
        assert e["plan_nodes"] == base["plan_nodes"]
        assert e["plan_bufs"] < base["plan_bufs"]
        assert e["plan_subbufs"] > 0
        assert e["bitwise_equal_to_base"] is True
        assert isinstance(e["memplan"], dict)
        assert e["memplan"]["stats"]["saved_bytes"] > 0
        assert e["memplan"]["stats"]["buf_lines_after"] < 63
        assert e["delta_vs_base"]["plan_bytes"] is not None
    assert by_mode["opt_memplan"]["plan_sha256"] == by_mode["memplan"]["plan_sha256"]
    sm = rep["summary"]["by_mode"]
    assert sm["base"]["ok"] == 1
    assert sm["opt"]["bitwise_equal_to_base"] == ["mnist"]
    assert sm["affine"]["bitwise_equal_to_base"] == ["mnist"]
    assert sm["memplan"]["bitwise_equal_to_base"] == ["mnist"]
    assert sm["base"]["bitwise_equal_to_base"] is None
    # generated_at deterministic when pinned
    assert rep["generated_at"] == "2026-01-01T00:00:00Z"


def test_mnist_local_golden_no_reference():
    """--no-reference + --local-golden: bitwise comparison via local sha256."""
    rep = C.build_report(
        ["mnist"], ["base", "affine", "memplan"],
        run_reference=False, local_golden=True,
        generated_at="2026-01-01T00:00:00Z")
    for e in rep["results"]:
        assert e["status"] == "ok", e.get("error")
        assert e["outputs_fnv64"] == {}
        loc = e["local"]
        assert isinstance(loc, dict) and "error" not in loc, loc
        assert loc["fail_count"] == 0 and loc["ok"] is True
        assert isinstance(loc["max_abs"], float) and loc["max_abs"] >= 0
        assert isinstance(loc["max_ulp"], (int, float))
        assert loc["outputs_sha256"]
    by_mode = {e["mode"]: e for e in rep["results"]}
    assert by_mode["base"]["bitwise_equal_to_base"] is None
    for m in ("affine", "memplan"):
        assert by_mode[m]["bitwise_equal_to_base"] is True
        assert by_mode[m]["bitwise_source"] == "local_outputs_sha256"
    assert rep["summary"]["by_mode"]["affine"]["local_golden_ok"] == ["mnist"]
    assert rep["summary"]["by_mode"]["memplan"]["local_golden_ok"] == ["mnist"]


def test_frozen_base_plan_shas_default6():
    """base mode with default tile_backend=auto matches frozen M1 plan shas."""
    for mid in C.DEFAULT_MODELS:
        path = os.path.join(REPO, "models", "reports", "m1_%s.json" % mid)
        if not os.path.isfile(path):
            continue
        frozen = json.load(open(path, encoding="utf-8"))
        want = (frozen.get("summary") or {}).get("plan_sha256") \
            or frozen.get("plan_sha256")
        if not want:
            continue
        rep = C.build_report([mid], ["base"], run_reference=False,
                             generated_at="2026-01-01T00:00:00Z")
        e = rep["results"][0]
        assert e["status"] == "ok", (mid, e.get("error"))
        assert e["tile_backend"] == C.FROZEN_TILE_BACKEND.get(mid, "off")
        assert e["plan_sha256"] == want, (mid, e["plan_sha256"], want)


def test_cli_roundtrip_and_exit_codes():
    with tempfile.TemporaryDirectory(prefix="p3cmp_test_") as td:
        jpath = os.path.join(td, "rep.json")
        mpath = os.path.join(td, "rep.md")
        manpath = os.path.join(td, "manifest.json")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = C.main(["--models", "mnist", "--modes", "base,opt",
                         "--json-out", jpath, "--md-out", mpath,
                         "--manifest-out", manpath])
        assert rc == 0, buf.getvalue()
        rep = json.load(open(jpath, encoding="utf-8"))
        assert rep["schema"] == C.SCHEMA
        assert [e["mode"] for e in rep["results"]] == ["base", "opt"]
        assert all(e["status"] == "ok" for e in rep["results"])
        assert "xmnpu.p3.compare.v1" in open(mpath, encoding="utf-8").read()
        man = json.load(open(manpath, encoding="utf-8"))
        assert man["schema"] == "xmnpu.p3.plan_manifest.v1"
        assert man["frozen_base_plan_sha256"]["mnist"] == \
            rep["results"][0]["plan_sha256"]
        assert man["models"]["mnist"]["base"]["plan_bytes"] == \
            rep["results"][0]["plan_bytes"]
        # invalid mode -> exit 2, no report needed
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc2 = C.main(["--models", "mnist", "--modes", "bogus",
                          "--json-out", jpath, "--md-out", mpath])
        assert rc2 == 2
        assert "E_ATTR_VALUE" in err.getvalue()
        # missing model -> report written with error entry, exit 0
        j2 = os.path.join(td, "rep2.json")
        m2 = os.path.join(td, "rep2.md")
        with contextlib.redirect_stdout(io.StringIO()):
            rc3 = C.main(["--models", "no_such_model_xyz", "--modes", "base",
                          "--json-out", j2, "--md-out", m2, "--no-reference"])
        assert rc3 == 0
        rep3 = json.load(open(j2, encoding="utf-8"))
        assert rep3["results"][0]["status"] == "error"
        assert rep3["results"][0]["error"]["code"] == "E_MODEL_MISSING"
        # --print-json emits parseable JSON
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc4 = C.main(["--models", "mnist", "--modes", "base",
                          "--json-out", j2, "--md-out", m2, "--print-json"])
        assert rc4 == 0


def test_fsr4_1080p_route_and_safe_device_path():
    """Offline 1080p route report + safe 1080p verify options (no adb)."""
    import subprocess
    from unittest import mock
    import xmnpu_fsr402_full as F

    # shape-dependent defaults: 1080p auto-split/3600s/golden-only; 64-960 unchanged
    assert F.verify_options("1920x1080") == {
        "auto_split": True, "timeout_s": 3600, "host_compare": False}
    assert F.verify_options("960x544") == {
        "auto_split": False, "timeout_s": 1800, "host_compare": True}
    assert F.verify_options("64x40") == {
        "auto_split": False, "timeout_s": 600, "host_compare": True}
    assert F.verify_options("1920x1080", auto_split=False, timeout_s=1800,
                            host_compare=True) == {
        "auto_split": False, "timeout_s": 1800, "host_compare": True}

    route_path = os.path.join(REPO, "models", "reports", "p3_fsr4_1080p_route.json")
    if os.path.exists(route_path):
        rep = json.load(open(route_path, encoding="utf-8"))
        assert rep["schema"] == "xmnpu.p3.fsr4_1080p_route.v1"
        assert rep["device_access"] is False
        rec = rep["record"]
        assert rec["shape"] == "1920x1080"
        assert (rec["nodes"], rec["inputs"], rec["plan_bytes"],
                rec["plan_bytes_arena"], rec["plan_nodes"], rec["plan_edges"]) == (
            128698, 12019, 99051566, 116545542, 185541, 537496)
        auto = rep["route"]["auto_segmentation"]
        assert auto["ok"] is True and auto["triggered"] is True
        assert auto["split_nodes"] == 3000 and auto["segment_count"] == 62
        assert auto["max_segment_nodes"] == 3000
        assert auto["max_segment_arg_bytes_est"] <= auto["arg_bytes_limit"]
        assert auto["runner_args"] == ["--split-nodes", "3000", "--no-inspect"]
        assert auto["issues"] == []
        mem = rep["route"]["memory"]
        assert mem["arena_total_bytes"] == 2056097616
        assert mem["logical_buf_bytes"] == 37971880720
        assert mem["reduction_factor"] > 18.0
        dc = rep["route"]["device_command"]
        assert "--device-verify-1080p" in dc["lead_approved_host_command"]
        stage = dc["staging_dry_run_verified"]
        assert stage["device_access"] is False and stage["verified_locally"] is True
        assert stage["in_list_entries"] == 63102 and stage["out_list_entries"] == 14
        assert len(stage["elfs"]) == 13
        assert rep["route"]["host_local_full_interpret"]["run"] is False

    # stage-only path never touches adb (patched _adb raises)
    with mock.patch.object(F, "_adb", side_effect=AssertionError("adb must not be called")):
        info = F.verify_device("64x40", verbose=False, stage_only=True)
    assert info["stage_only"] is True and info["device_access"] is False
    assert info["hex_files"] > 0 and info["out_list_entries"] == 14
    assert info["auto_split"] is False and info["timeout_s"] == 600
    assert info["runner_extra_args"] == ""

    # CLI guard: plain --verify on 1920x1080 still refused without the opt-in flag
    r = subprocess.run([sys.executable,
                        os.path.join(REPO, "tools", "xmnpu_fsr402_full.py"),
                        "--shape", "1920x1080", "--verify"],
                       capture_output=True, text=True, timeout=60, cwd=REPO)
    assert r.returncode != 0
    assert "device-verify-1080p" in (r.stdout + r.stderr)


def test_fsr4_1080p_device_preflight_and_report():
    """Offline mock-adb tests for 1080p preflight, fail-stop report, no-overwrite."""
    import subprocess
    import tempfile
    from unittest import mock
    import xmnpu_fsr402_full as F

    def fake_ok(*a, check=True, timeout=300):
        a = list(a)
        cmd = a[0]
        if cmd == "get-state":
            return subprocess.CompletedProcess(a, 0, "device\n", "")
        if cmd == "shell":
            sh = a[1]
            if "su -c id" in sh:
                return subprocess.CompletedProcess(a, 0, "uid=0(root)\n", "")
            if "boot_id" in sh:
                return subprocess.CompletedProcess(a, 0, "boot-abc\n", "")
            if "/proc/uptime" in sh:
                return subprocess.CompletedProcess(a, 0, "373395.12 9.0\n", "")
            if "/proc/meminfo" in sh:
                return subprocess.CompletedProcess(a, 0, "MemAvailable: 8900000 kB\n", "")
            if "df -k" in sh:
                return subprocess.CompletedProcess(
                    a, 0, "Filesystem 1K-blocks Used Available Use% Mounted on\n"
                          "/dev/x 190000000 1000 189000000 1% /data\n", "")
            if ".devlock" in sh:
                return subprocess.CompletedProcess(a, 0, "LOCK_OK\n", "")
            if "test -d /data/local/tmp/fsr4_npu" in sh:
                return subprocess.CompletedProcess(a, 0, "DIR_OK\n", "")
            if "pidof xmnpu_kgraph_run" in sh:
                return subprocess.CompletedProcess(a, 1, "", "")
            return subprocess.CompletedProcess(a, 0, "", "")
        raise AssertionError("unexpected adb call: %r" % (a,))

    with mock.patch.object(F, "_adb", side_effect=fake_ok):
        pf = F.device_preflight_1080p()
    assert pf["ok"] is True and pf["issues"] == []
    c = pf["checks"]
    assert (c["adb_state"], c["root_ok"], c["boot_id"], c["mem_available_kb"],
            c["data_free_kb"], c["devlock_exists"], c["remote_dir_ok"],
            c["other_runner_pids"], c["host_runner_ok"]) == (
        "device", True, "boot-abc", 8900000, 189000000, True, True, [], True)
    assert pf["thresholds"]["mem_available_kb"] == 3 * 1024 * 1024
    assert pf["thresholds"]["data_free_kb"] == 5 * 1024 * 1024

    def fake_bad(*a, check=True, timeout=300):
        a = list(a)
        cmd = a[0]
        if cmd == "get-state":
            return subprocess.CompletedProcess(a, 0, "device\n", "")
        sh = a[1]
        if "su -c id" in sh:
            return subprocess.CompletedProcess(a, 0, "uid=2000(shell)\n", "")
        if "boot_id" in sh:
            return subprocess.CompletedProcess(a, 1, "", "denied")
        if "/proc/uptime" in sh:
            return subprocess.CompletedProcess(a, 0, "10.0 1.0\n", "")
        if "/proc/meminfo" in sh:
            return subprocess.CompletedProcess(a, 0, "MemAvailable: 2048 kB\n", "")
        if "df -k" in sh:
            return subprocess.CompletedProcess(
                a, 0, "Filesystem 1K-blocks Used Available Use% Mounted on\n"
                      "/dev/x 100 50 52428 99% /data\n", "")
        if ".devlock" in sh:
            return subprocess.CompletedProcess(a, 0, "LOCK_MISSING\n", "")
        if "test -d /data/local/tmp/fsr4_npu" in sh:
            return subprocess.CompletedProcess(a, 0, "DIR_MISSING\n", "")
        if "pidof xmnpu_kgraph_run" in sh:
            return subprocess.CompletedProcess(a, 0, "4242 99\n", "")
        raise AssertionError("unexpected adb call: %r" % (a,))

    with mock.patch.object(F, "_adb", side_effect=fake_bad):
        pf2 = F.device_preflight_1080p()
    assert pf2["ok"] is False
    blob = " | ".join(pf2["issues"])
    for needle in ("root lost", "cannot read boot_id", "low MemAvailable",
                   "low /data free space", ".devlock missing",
                   "remote dir /data/local/tmp/fsr4_npu missing",
                   "another xmnpu_kgraph_run"):
        assert needle in blob, (needle, blob)
    assert pf2["checks"]["other_runner_pids"] == ["4242", "99"]

    # verify_device refuses before compile when preflight is not ok (no adb call)
    with mock.patch.object(F, "_adb", side_effect=AssertionError("adb must not be called")):
        try:
            F.verify_device("1920x1080", verbose=False,
                            preflight={"ok": False, "issues": ["boom"]})
            raise AssertionError("expected DevicePreflightError")
        except F.DevicePreflightError as exc:
            assert exc.preflight["issues"] == ["boom"]

    # fail-stop evaluator: exit/timeout/segment/output failures accumulate
    rows_ok = [{"pass": i, "element_mismatch": 0, "bytes_mismatch": 0,
                "size_ok": True} for i in range(3)]
    base = {"device_segments": 3, "launch_count": 3, "runner_rc": 0}
    assert F.evaluate_1080p_run(dict(base), "RUNNER_EXIT=0\n", rows_ok,
                               {"segment_count": 3}, False, 0) == []
    iss = F.evaluate_1080p_run(dict(base), "RUNNER_EXIT=1\n", rows_ok,
                               {"segment_count": 3}, False, 0)
    assert any("runner exit code=1" in s for s in iss)
    iss = F.evaluate_1080p_run(dict(base), "no marker\n", rows_ok,
                               {"segment_count": 3}, False, 0)
    assert any("RUNNER_EXIT missing" in s for s in iss)
    iss = F.evaluate_1080p_run(dict(base), "", rows_ok,
                               {"segment_count": 3}, True, None)
    assert any("host timeout" in s for s in iss)
    bad_rows = rows_ok[:2] + [{"pass": 2, "error": "device output missing"}]
    iss = F.evaluate_1080p_run(dict(base), "RUNNER_EXIT=0\n", bad_rows,
                               {"segment_count": 3}, False, 0)
    assert any("passes [2]" in s for s in iss)
    recm = {"device_segments": 2, "launch_count": 2, "runner_rc": 1}
    iss = F.evaluate_1080p_run(recm, "RUNNER_EXIT=0\n", rows_ok[:3],
                               {"segment_count": 3}, False, 1)
    assert any("adb shell rc=1" in s for s in iss)
    assert any("segment count mismatch" in s for s in iss)
    assert any("launch count mismatch" in s for s in iss)

    # post-check catches boot_id change / root loss
    def fake_post(*a, check=True, timeout=300):
        a = list(a)
        if a[0] == "get-state":
            return subprocess.CompletedProcess(a, 0, "device\n", "")
        sh = a[1]
        if "su -c id" in sh:
            return subprocess.CompletedProcess(a, 0, "uid=0(root)\n", "")
        if "boot_id" in sh:
            return subprocess.CompletedProcess(a, 0, "boot-new\n", "")
        if "/proc/uptime" in sh:
            return subprocess.CompletedProcess(a, 0, "100.0 1.0\n", "")
        if "/proc/meminfo" in sh:
            return subprocess.CompletedProcess(a, 0, "MemAvailable: 8000000 kB\n", "")
        raise AssertionError("unexpected adb call: %r" % (a,))
    with mock.patch.object(F, "_adb", side_effect=fake_post):
        post = F.device_postcheck_1080p({"checks": {"boot_id": "boot-old"}})
    assert post["ok"] is False and post["boot_id_unchanged"] is False
    assert any("boot_id changed" in s for s in post["issues"])

    # aborted preflight still yields a standalone report + evidence, never touching results.json
    with tempfile.TemporaryDirectory() as td:
        def fake_offline(*a, check=True, timeout=300):
            a = list(a)
            if a[0] == "get-state":
                return subprocess.CompletedProcess(a, 1, "", "device offline")
            raise AssertionError("unexpected adb call: %r" % (a,))
        with mock.patch.object(F, "_adb", side_effect=fake_offline):
            rec = F.run_device_verify_1080p(
                report_path=os.path.join(td, "report.json"),
                evidence_root=os.path.join(td, "evidence"), verbose=False)
        assert rec["ok"] is False and rec["status"] == "aborted_preflight"
        assert "device offline" in rec["abort_reason"] or "adb state" in rec["abort_reason"]
        assert rec["preflight"]["ok"] is False
        assert os.path.exists(rec["report_path"])
        assert os.path.isdir(rec["evidence_dir"])
        assert os.path.exists(os.path.join(rec["evidence_dir"], "report.json"))

        # no-overwrite: same target path twice -> _2 suffix, first content unchanged
        r1 = {"run_ts": "20990101_000001", "status": "pass", "ok": True,
              "passes": [], "plan_bytes": 1, "nodes": 1, "inputs": 1}
        p = os.path.join(td, "dev.json")
        with open(p, "w") as f:
            f.write("OLD")
        out = F.write_1080p_device_report(dict(r1), report_path=p,
                                          evidence_root=os.path.join(td, "ev"),
                                          verbose=False)
        assert out["report_path"] != p and out["report_path"].endswith("_2.json")
        assert open(p).read() == "OLD"
        r2 = dict(r1)
        r2["status"] = "fail"
        r2["passes"] = [{"pass": 0, "out_name": "o0", "error": "device output missing"}]
        out2 = F.write_1080p_device_report(r2, report_path=out["report_path"],
                                           evidence_root=os.path.join(td, "ev"),
                                           verbose=False)
        assert out2["report_path"].endswith("_2_2.json")
        md = open(out2["report_md_path"]).read()
        assert "device output missing" in md and "ERROR" in md


# ---------------------------------------------------------------- runner
def test_fsr4_full_pack_in_buffers_optin():
    import xmnpu_fsr402_full as F
    base = F.evaluate_compile_only("64x40", verbose=False,
                                   include_segmentation=True)
    packed = F.evaluate_compile_only(
        "64x40", verbose=False, include_segmentation=True,
        pack_in_buffers=True, pack_pool_bytes=4 * 1024 * 1024, pack_align=4096)
    # Default off: no pack_in / plan_bytes_packed keys, plan untouched.
    assert "pack_in" not in base and "plan_bytes_packed" not in base
    assert base["plan_bytes_arena"] > 0
    pin = packed["pack_in"]
    assert pin["ok"] is True and pin["applied"] is True
    assert pin["packed_bufs"] > 0 and pin["pool_count"] >= 1
    assert pin["packed_bufs"] == pin["in_bufs"]
    assert packed["plan_bytes_packed"] == pin["plan_bytes_after"]
    assert packed["plan_bytes_packed"] > packed["plan_bytes_arena"]
    assert packed["plan_buf_lines"] < base["plan_buf_lines"]
    assert packed["plan_nodes"] == base["plan_nodes"]
    assert packed["plan_edges"] == base["plan_edges"]
    assert packed["plan_subbuf_lines"] > base["plan_subbuf_lines"]
    assert packed["segmentation_auto"]["ok"] is True
    assert packed["segmentation_auto"]["segment_count"] == \
        base["segmentation_auto"]["segment_count"]
    assert pin["plan_bytes_after"] == pin["plan_bytes_before"] + (
        packed["plan_bytes_packed"] - packed["plan_bytes_arena"])


def test_fsr4_pool_in_files_and_cache_helpers():
    import tarfile
    import types
    import xmnpu_fsr402_full as F
    import xmnpu_fsr402_exact_ct2d as EC
    import xmnpu_graph_compiler as GC
    import xmnpu_memplan as MP
    model, base_path, x_in, res = EC.load_case("64x40", seed=0)
    ir, cur, shapes, pass_outs = F.build_full_ir(model, x_in, base_path)
    comp = GC.compile_graph(ir)
    GC.pack_arena(comp, pin_names=set(pass_outs.values()) |
                  set(ir.get("outputs", [])))
    pres = MP.pack_in_buffers(comp, pool_bytes=4 * 1024 * 1024, align=4096,
                              apply=True, include_members=True)
    assert pres.pool_count >= 1 and pres.packed_bufs > 0
    d = tempfile.mkdtemp(prefix="kc_p3_pool_")
    pool_files = F.emit_pool_in_files(comp, pres, d)
    assert len(pool_files) == pres.pool_count
    per = dict(EC.emit_in_files(comp, d))
    for pm in pres.pools:
        raw = open(os.path.join(d, pm["name"] + ".bin"), "rb").read()
        assert len(raw) == pm["size"]
        for m in pm["members"]:
            assert raw[m["off"]:m["off"] + m["size"]] == \
                open(per[m["name"]], "rb").read()
            assert open(per[m["name"]], "rb").read() == \
                F._buf_hex_payload(comp, m["name"])
    # _cache_plan dedupes identical files by content
    a = os.path.join(d, "a.bin")
    b = os.path.join(d, "b.bin")
    c = os.path.join(d, "c.bin")
    with open(a, "wb") as f:
        f.write(b"x" * 100)
    with open(b, "wb") as f:
        f.write(b"x" * 100)
    with open(c, "wb") as f:
        f.write(b"y" * 50)
    cp = F._cache_plan([("a", a), ("b", b), ("c", c)])
    assert cp["files"] == 3 and cp["unique_files"] == 2
    assert cp["total_bytes"] == 250 and cp["unique_bytes"] == 150
    assert cp["duplicate_bytes"] == 100
    # missing member metadata -> fail closed
    pres_nm = types.SimpleNamespace(
        pools=[{k: v for k, v in p.items() if k != "members"}
               for p in pres.pools])
    try:
        F.emit_pool_in_files(comp, pres_nm, d)
    except SystemExit:
        pass
    else:
        raise AssertionError("expected SystemExit for missing pool members")
    # pull-tar extraction: valid member extracted, corrupt/missing tar fails
    outs = [(i, "out%d" % i, os.path.join(d, "out_p%02d.bin" % i))
            for i in range(2)]
    tp = os.path.join(d, "outputs.tar")
    with tarfile.open(tp, "w") as tf:
        tf.add(a, arcname="out_p00.bin")
    ok, err = F._extract_output_tar(tp, outs)
    assert ok and err is None and os.path.exists(outs[0][2])
    bad = os.path.join(d, "bad.tar")
    with open(bad, "wb") as f:
        f.write(b"not a tar")
    ok2, err2 = F._extract_output_tar(bad, outs)
    assert not ok2 and err2
    ok3, err3 = F._extract_output_tar(os.path.join(d, "nope.tar"), outs)
    assert not ok3 and err3


def test_fsr4_stage_only_io_flags():
    import xmnpu_fsr402_full as F
    base = F.verify_device("64x40", stage_only=True)
    assert base["io"] == {"pool_in_files": False, "io_cache": False,
                          "pull_tar": False}
    assert base["device_access"] is False
    pool = F.verify_device("64x40", stage_only=True, pool_in_files=True,
                           io_cache=True, pull_tar=True)
    io = pool["io"]
    assert io["pool_in_files"] and io["io_cache"] and io["pull_tar"]
    assert io["pool_files"] == pool["in_list_entries"] == pool["hex_files"]
    assert io["pool_bytes_verified"] is True
    assert io["cache_plan"]["unique_files"] >= 1
    assert "pack_in" in pool and "members" not in pool["pack_in"]["pools"][0]
    assert pool["device_access"] is False


def test_fsr4_cache_shell_quoting():
    import types
    import xmnpu_fsr402_full as F
    calls = {"shell": [], "adb": []}
    orig_sc, orig_adb, orig_tmp = F._shell_capture, F._adb, F.TMP
    d = tempfile.mkdtemp(prefix="kc_p3_q_")
    p = os.path.join(d, "x.bin")
    with open(p, "wb") as f:
        f.write(b"z" * 10)
    sha = F._sha256_file(p)

    state = {"n": 0}

    def fake_sc(sh, timeout=120):
        calls["shell"].append(sh)
        state["n"] += 1
        if state["n"] == 2:
            return "", "", 0  # cache empty before the upload
        return "%s.bin %d\n" % (sha, os.path.getsize(p)), "", 0

    def fake_adb(*a, **kw):
        calls["adb"].append(a)
        return types.SimpleNamespace(stdout="CACHE_TAR_RC=0", stderr="",
                                     returncode=0)

    try:
        F._shell_capture, F._adb = fake_sc, fake_adb
        F.TMP = os.path.join(d, "tmp")
        sizes, _out, _err, rc = F._device_cache_sizes(F.DEV_CACHE_DIR)
        assert rc == 0 and sizes == {sha: 10}
        sh = calls["shell"][0]
        # Single-quoted su script: outer device shell must not expand $f or $().
        assert sh.startswith("su -c '") and sh.endswith("'")
        assert "$f" in sh and "$(wc -c < \"$f\")" in sh
        info, entries = F._prepare_device_cache([("x", p)])
        assert info["uploaded_files"] == 1 and info["uploaded_bytes"] == 10
        assert info["verified"] is True and info["upload_tar_bytes"] > 0
        assert entries == [("x", F.DEV_CACHE_DIR + "/" + sha + ".bin")]
        ext = [a[1] for a in calls["adb"] if a and a[0] == "shell"
               and "CACHE_TAR_RC" in a[1]]
        assert ext and ext[0].startswith("su -c '") and ext[0].endswith("'")
        assert "rc=$?" in ext[0] and "CACHE_TAR_RC=$rc" in ext[0]
    finally:
        F._shell_capture, F._adb, F.TMP = orig_sc, orig_adb, orig_tmp


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="skip compile-heavy tests")
    args = ap.parse_args(argv)
    tests = [
        test_modes_and_models_parsing,
        test_compile_mode_options_mapping,
        test_autosplit_manifest_and_declared_nonbitwise,
        test_plan_metrics,
        test_compare_and_summarize_unit,
        test_markdown_and_error_helpers,
        test_missing_model_is_error_entry,
        test_fsr4_1080p_route_and_safe_device_path,
        test_fsr4_1080p_device_preflight_and_report,
        test_fsr4_full_pack_in_buffers_optin,
        test_fsr4_pool_in_files_and_cache_helpers,
        test_fsr4_cache_shell_quoting,
        test_fsr4_stage_only_io_flags,
    ]
    heavy = [
        test_mnist_modes_report_and_manifest_fields,
        test_mnist_local_golden_no_reference,
        test_frozen_base_plan_shas_default6,
        test_cli_roundtrip_and_exit_codes,
    ]
    if not args.quick:
        tests.extend(heavy)
    else:
        tests.append(test_cli_roundtrip_and_exit_codes)
    failed = 0
    t0 = __import__("time").time()
    for fn in tests:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            failed += 1
            import traceback
            print("FAIL %s: %s: %s" % (fn.__name__, type(exc).__name__, exc))
            traceback.print_exc()
        else:
            print("ok   %s" % fn.__name__)
    print("xmnpu_p3_compare tests: %d/%d pass in %.2fs"
          % (len(tests) - failed, len(tests), __import__("time").time() - t0))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
