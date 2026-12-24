#!/usr/bin/env python3
"""P4 subprocess robustness / diagnostics checks for the xmnpu CLI front door.

Every case runs a real child process and asserts:
  * non-zero exit code (or the expected code),
  * no Python traceback leaks to stdout/stderr,
  * a structured error code (E_*) or clear argparse diagnostic is emitted,
  * JSON outputs (where requested) remain parseable.

It covers bad ONNX, unsupported opset/op, dynamic shape, malformed flags,
unsupported lowering, bad bundle invocation, unwritable --report, and
malformed plan/ELF through guard/preflight.  No device access.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PY = sys.executable
COMPILE = os.path.join(HERE, "xmnpu_compile.py")
PREFLIGHT = os.path.join(HERE, "xmnpu_preflight.py")
GUARD = os.path.join(HERE, "xmnpu_guard.py")
TOOL = "test_xmnpu_robustness"
VERSION = "1.0"
DEFAULT_OUT = os.path.join(ROOT, "models", "reports", "p4_robustness.json")


def _run(argv: Sequence[str], timeout: int = 120) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.run(
        list(argv), cwd=ROOT, capture_output=True, text=True, timeout=timeout, env=env
    )


def _make_models(tmp: str) -> Dict[str, str]:
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    def save(model, name: str) -> str:
        path = os.path.join(tmp, name)
        onnx.save(model, path)
        return path

    def simple_model(op: str, *, opset: int = 13, dyn: bool = False) -> Any:
        x = helper.make_tensor_value_info("x", TensorProto.FLOAT, ["N", 3, 8, 8] if dyn else [1, 3, 8, 8])
        y = helper.make_tensor_value_info("y", TensorProto.FLOAT, None)
        node = helper.make_node(op, ["x"], ["y"])
        g = helper.make_graph([node], "g", [x], [y])
        m = helper.make_model(g, opset_imports=[helper.make_opsetid("", opset)])
        m.ir_version = 8
        return m

    paths: Dict[str, str] = {}
    dyn = save(simple_model("Add", dyn=True), "dyn.onnx")
    paths["dyn"] = dyn
    paths["fakeop"] = save(simple_model("FakeOp"), "fakeop.onnx")
    paths["sin"] = save(simple_model("Sin"), "sin.onnx")
    paths["opset9"] = save(simple_model("Add", opset=9), "opset9.onnx")
    # Valid 2-input Add model for paths that must reach post-import stages.
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 8, 8])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, None)
    node = helper.make_node("Add", ["x", "x"], ["y"])
    g = helper.make_graph([node], "g", [x], [y])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    paths["valid_add"] = save(m, "valid_add.onnx")
    paths["badonnx"] = os.path.join(tmp, "bad.onnx")
    with open(paths["badonnx"], "wb") as f:
        f.write(b"garbage\x00\xff\x01not-a-protobuf")
    paths["emptyonnx"] = os.path.join(tmp, "empty.onnx")
    open(paths["emptyonnx"], "wb").close()
    paths["missing"] = os.path.join(tmp, "missing.onnx")

    # Conv weight spatial dims [2,2] disagree with kernel_shape=[3,3].
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 8, 8])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, None)
    w = numpy_helper.from_array(np.zeros((4, 3, 2, 2), np.float32), "w")
    b = numpy_helper.from_array(np.zeros((4,), np.float32), "b")
    node = helper.make_node("Conv", ["x", "w", "b"], ["y"], kernel_shape=[3, 3], pads=[1, 1, 1, 1])
    g = helper.make_graph([node], "g", [x], [y], initializer=[w, b])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    paths["badconv"] = save(m, "badconv.onnx")

    # Node input references an undefined value 'ghost'.
    node = helper.make_node("Add", ["x", "ghost"], ["y"])
    g = helper.make_graph([node], "g", [x], [y])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    paths["ghost"] = save(m, "ghost.onnx")
    return paths


def _case(
    name: str,
    argv: Sequence[str],
    *,
    expected_rc: Any = 2,
    expected_codes: Sequence[str] = (),
    parse_json_stdout: bool = False,
    json_ok_false: bool = False,
    must_contain: Sequence[str] = (),
    timeout: int = 120,
) -> Dict[str, Any]:
    rec: Dict[str, Any] = {
        "name": name,
        "argv": list(argv),
        "expected_rc": expected_rc if isinstance(expected_rc, int) else list(expected_rc),
        "expected_codes": list(expected_codes),
        "checks": {},
    }
    try:
        r = _run(argv, timeout=timeout)
    except Exception as exc:
        rec.update(ok=False, error=f"launch failed: {type(exc).__name__}: {exc}")
        return rec
    combined = (r.stdout or "") + "\n" + (r.stderr or "")
    rec.update(
        rc=r.returncode,
        stdout_head=(r.stdout or "")[:300],
        stderr_head=(r.stderr or "")[:300],
    )
    checks = rec["checks"]
    if isinstance(expected_rc, int):
        checks["rc_expected"] = r.returncode == expected_rc
    else:
        checks["rc_expected"] = r.returncode in expected_rc
    checks["rc_nonzero"] = r.returncode != 0
    checks["no_traceback"] = "Traceback (most recent call last)" not in combined
    if expected_codes:
        checks["expected_code"] = any(
            (c in combined) or (f'"{c}"' in combined) for c in expected_codes
        )
    if must_contain:
        checks["must_contain"] = all(s in combined for s in must_contain)
    if parse_json_stdout:
        try:
            obj = json.loads(r.stdout)
            checks["json_stdout"] = isinstance(obj, (dict, list))
            checks["no_null_optional_error_fields"] = _no_null_optional_fields(obj)
            if json_ok_false:
                checks["json_ok_false"] = isinstance(obj, dict) and obj.get("ok") is False
            if expected_codes and isinstance(obj, dict) and ("error" in obj or "ok" in obj):
                # Structured compile/preflight uses error.code or ok=false;
                # guard uses reports/counts. Keep the substring check as the
                # common contract, and record structured codes when obvious.
                err = obj.get("error")
                if isinstance(err, dict) and err.get("code"):
                    checks["json_error_code"] = err["code"] in expected_codes or err["code"] in combined
        except Exception as exc:
            checks["json_stdout"] = False
            rec["json_parse_error"] = f"{type(exc).__name__}: {exc}"
    rec["ok"] = bool(all(checks.values()) if checks else True) and bool(checks)
    return rec


def _no_null_optional_fields(obj: Any) -> bool:
    """Optional diagnostic fields must be omitted rather than serialized as null."""
    if not isinstance(obj, dict):
        return True
    blocks = [obj.get("error")]
    diags = obj.get("diagnostics")
    if isinstance(diags, list):
        blocks.extend(diags)
    for block in blocks:
        if isinstance(block, dict) and any(
            k in block and block[k] is None for k in ("node", "op", "hint")
        ):
            return False
    return True


def _fuzz_case(name: str, argv: Sequence[str], mutation: str) -> Dict[str, Any]:
    """Deterministic malformed-ONNX case: no crash/hang, JSON-only diagnostics."""
    rec: Dict[str, Any] = {
        "name": name,
        "kind": "fuzz",
        "argv": list(argv),
        "mutation": mutation,
        "checks": {},
    }
    try:
        r = _run(argv, timeout=20)
    except Exception as exc:
        rec.update(ok=False, error=f"launch failed: {type(exc).__name__}: {exc}")
        return rec
    combined = (r.stdout or "") + "\n" + (r.stderr or "")
    rec.update(
        rc=r.returncode,
        stdout_head=(r.stdout or "")[:300],
        stderr_head=(r.stderr or "")[:300],
    )
    checks = rec["checks"]
    checks["rc_contract"] = r.returncode in (0, 2)
    checks["no_traceback"] = "Traceback (most recent call last)" not in combined
    try:
        obj = json.loads(r.stdout or "")
        checks["json_stdout"] = isinstance(obj, dict)
        checks["no_null_optional_error_fields"] = _no_null_optional_fields(obj)
        if r.returncode == 0 and isinstance(obj, dict):
            checks["analysis_status"] = obj.get("status") == "analyze_only"
        elif r.returncode == 2 and isinstance(obj, dict):
            err = obj.get("error")
            checks["structured_error"] = (
                isinstance(err, dict)
                and isinstance(err.get("code"), str)
                and err["code"].startswith("E_")
            )
            diags = obj.get("diagnostics")
            checks["diagnostics"] = isinstance(diags, list) and len(diags) > 0
    except Exception as exc:
        checks["json_stdout"] = False
        rec["json_parse_error"] = f"{type(exc).__name__}: {exc}"
    rec["ok"] = bool(checks) and all(checks.values())
    return rec


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--version", action="version", version=f"%(prog)s {VERSION}")
    ap.add_argument("--json-out", default=DEFAULT_OUT)
    ap.add_argument("--no-write", action="store_true")
    ap.add_argument("--keep", action="store_true")
    args = ap.parse_args(argv)

    tmp = tempfile.mkdtemp(prefix="xmnpu_robust_")
    try:
        paths = _make_models(tmp)
        bad_plan = os.path.join(tmp, "bad.plan")
        bad_elf = os.path.join(tmp, "bad.elf")
        with open(bad_plan, "wb") as f:
            f.write(b"NOT_A_PLAN\x00\xff\n")
        with open(bad_elf, "wb") as f:
            f.write(b"NOT_AN_ELF\x00\xff\n")
        report_dir = os.path.join(tmp, "report_is_dir")
        os.makedirs(report_dir, exist_ok=True)
        report_out_dir = os.path.join(tmp, "report_out_dir")
        os.makedirs(os.path.join(report_out_dir, "compile_report.json"), exist_ok=True)
        C = lambda *a: [PY, COMPILE, *a]
        cases: List[Dict[str, Any]] = [
            _case("missing_model", C(paths["missing"], "--precision", "f16", "--json"),
                  expected_codes=("E_MODEL_PARSE",), parse_json_stdout=True),
            _case("corrupt_onnx", C(paths["badonnx"], "--precision", "f16", "--json"),
                  expected_codes=("E_MODEL_PARSE",), parse_json_stdout=True),
            _case("empty_onnx", C(paths["emptyonnx"], "--precision", "f16", "--json"),
                  expected_codes=("E_MODEL_PARSE",), parse_json_stdout=True),
            _case("unsupported_opset_9", C(paths["opset9"], "--precision", "f16", "--json"),
                  expected_codes=("E_UNSUPPORTED_OPSET",), parse_json_stdout=True),
            _case("dynamic_shape", C(paths["dyn"], "--precision", "f16", "--json"),
                  expected_codes=("E_DYNAMIC_SHAPE",), parse_json_stdout=True),
            _case("unsupported_op", C(paths["fakeop"], "--precision", "f16", "--json"),
                  expected_codes=("E_UNSUPPORTED_OP",), parse_json_stdout=True),
            _case("unsupported_lowering", C(paths["sin"], "--precision", "f16", "--json"),
                  expected_rc=3, expected_codes=("E_LOWERING",), parse_json_stdout=True),
            _case("conv_bad_weight_shape", C(paths["badconv"], "--precision", "f16", "--json"),
                  expected_codes=("E_SHAPE_INFER",), parse_json_stdout=True),
            _case("undefined_tensor", C(paths["ghost"], "--precision", "f16", "--json"),
                  expected_codes=("E_SSA",), parse_json_stdout=True),
            _case("malformed_shape", C(paths["dyn"], "--shape", "x=abc", "--precision", "f16"),
                  expected_codes=("E_SHAPE_INFER",)),
            _case("unknown_shape_key", C(paths["dyn"], "--shape", "nope=1x3x8x8", "--precision", "f16"),
                  expected_codes=("E_SHAPE_INFER",)),
            _case("duplicate_shape", C(paths["dyn"], "--shape", "x=1x3x8x8", "--shape", "x=1x3x8x8",
                                       "--precision", "f16"), expected_codes=("E_SHAPE_INFER",)),
            _case("malformed_default_dims", C(paths["dyn"], "--default-dims", "N=x", "--precision", "f16"),
                  expected_codes=("E_SHAPE_INFER",)),
            _case("invalid_precision_arg", C(paths["dyn"], "--precision", "f64"),
                  expected_codes=("usage:", "invalid choice")),
            _case("unsupported_out_dir_flag", C(paths["dyn"], "--out-dir", tmp),
                  expected_codes=("usage:", "unrecognized arguments")),
            _case("unsupported_local_only_flag", C(paths["dyn"], "--local-only"),
                  expected_codes=("usage:", "unrecognized arguments")),
            # Non-quantized graphs still require f16 for explicit P1 lowering.
            # (Quantized int8/u8 graphs take the separate P1 f32 `quant_route`;
            # see tools/xmnpu_compile.py::_has_quantized_route.)  Use the valid
            # Add model here so the precision gate is reached; `dyn` is a
            # deliberately arity-invalid Add used by the shape-flag cases and
            # now fails earlier with E_GRAPH.
            _case("p1_requires_f16", C(paths["valid_add"], "--precision", "f32",
                                       "--lowering", "p1", "--json"),
                  expected_codes=("E_DTYPE",), parse_json_stdout=True),
            _case("bundle_only_missing_dir", C(paths["dyn"], "--shape", "x=1x3x8x8",
                                               "--precision", "f16", "--bundle-only"),
                  expected_codes=("E_BUNDLE",)),
            _case("tileir_with_p0", C(paths["dyn"], "--shape", "x=1x3x8x8", "--precision", "f16",
                                      "--lowering", "p0", "--tile-backend", "tileir", "--json"),
                  expected_codes=("E_LOWERING",), parse_json_stdout=True),
            _case("report_path_is_directory", C(paths["valid_add"], "--precision", "f16",
                                                "--report", report_dir, "--json"),
                  expected_codes=("E_REPORT",), parse_json_stdout=True),
            _case("segment_report_path_is_directory",
                  C(paths["valid_add"], "--precision", "f16",
                    "--segment-report", report_dir, "--json"),
                  expected_codes=("E_REPORT",), parse_json_stdout=True),
            _case("compile_report_path_is_directory",
                  C(paths["valid_add"], "--precision", "f16", "--out",
                    report_out_dir, "--json"),
                  expected_codes=("E_REPORT",), parse_json_stdout=True),
            _case("malformed_plan_preflight", [PY, PREFLIGHT, bad_plan, "--json"],
                  expected_rc=1, expected_codes=("PLAN_PARSE",), parse_json_stdout=True,
                  json_ok_false=True),
            _case("malformed_plan_guard", [PY, GUARD, "plan", bad_plan, "--json"],
                  expected_rc=1, parse_json_stdout=True, json_ok_false=True),
            _case("malformed_elf_guard", [PY, GUARD, "elf", bad_elf, "--json"],
                  expected_rc=1, parse_json_stdout=True, json_ok_false=True),
        ]
        base = open(paths["valid_add"], "rb").read()
        rng = random.Random(0x584D4E5055)
        variants = [
            ("trunc_50", base[: max(1, len(base) // 2)]),
            ("trunc_75", base[: max(1, 3 * len(base) // 4)]),
            ("drop_last_byte", base[:-1]),
            ("append_ff16", base + b"\xff" * 16),
            ("append_zero32", base + b"\x00" * 32),
        ]
        for i in range(10):
            buf = bytearray(base)
            pos = rng.randrange(len(buf))
            buf[pos] ^= 1 + rng.randrange(255)
            variants.append((f"flip_{i}_{pos}", bytes(buf)))
        for i, (nm, data) in enumerate(variants):
            path = os.path.join(tmp, f"fuzz_{i:02d}_{nm}.onnx")
            with open(path, "wb") as fh:
                fh.write(data)
            rec = _fuzz_case(
                f"fuzz_{nm}",
                C(path, "--analyze-only", "--precision", "f16", "--json"),
                nm,
            )
            rec["bytes"] = len(data)
            cases.append(rec)
    finally:
        if not args.keep:
            shutil.rmtree(tmp, ignore_errors=True)
    passed = sum(1 for c in cases if c.get("ok"))
    failed = [c for c in cases if not c.get("ok")]
    fuzz_recs = [c for c in cases if c.get("kind") == "fuzz"]
    obj = {
        "schema": "xmnpu.p4_robustness.v1",
        "tool": TOOL,
        "version": VERSION,
        "kind": "subprocess_negative_diagnostics",
        "device_access": False,
        "cases_total": len(cases),
        "cases_passed": passed,
        "cases_failed": len(failed),
        "ok": len(failed) == 0,
        "fuzz": {
            "seed": "0x584D4E5055",
            "cases": len(fuzz_recs),
            "passed": sum(1 for c in fuzz_recs if c.get("ok")),
        },
        "cases": cases,
    }
    if not args.no_write:
        try:
            os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
            with open(args.json_out, "w", encoding="utf-8") as f:
                json.dump(obj, f, ensure_ascii=False, indent=2)
                f.write("\n")
        except Exception as exc:
            print(f"cannot write {args.json_out}: {exc}", file=sys.stderr)
    for c in cases:
        mark = "PASS" if c.get("ok") else "FAIL"
        bad = [k for k, v in c.get("checks", {}).items() if not v]
        print(f"[{mark}] {c['name']:28s} rc={c.get('rc')} {('bad=' + ','.join(bad)) if bad else ''}")
    print(f"robustness: {passed}/{len(cases)} PASS")
    return 0 if len(failed) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
