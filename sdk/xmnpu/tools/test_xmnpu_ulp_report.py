#!/usr/bin/env python3
"""Host-only tests for tools/xmnpu_ulp_report.py (read-only, no device/network).

Covers: exact / 1 ULP / 2 ULP / 3 ULP (atol-pass vs strict-fail distinction),
subnormal + subnormal<->normal boundary + +/-0, NaN/Inf handling (no fabricated
ULP), shape mismatch, missing file, non-float dtype, empty array, directory
batch with unmatched files, .npz single/multi/key, meta + CLI policy overrides,
JSON/Markdown byte-stability, exit codes, read-only guarantees, py_compile, and
a conditional real-repo smoke (skipped when the repo holds no .npy/.npz).

Run:
  tools/mlvenv/bin/python tools/test_xmnpu_ulp_report.py
"""
from __future__ import annotations

import hashlib
import json
import os
import py_compile
import shutil
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "xmnpu_ulp_report.py"
TMPDIR = os.environ.get("TMPDIR") or None

_failures: list[str] = []


def _run(args, expect_rc=None):
    proc = subprocess.run([sys.executable, str(TOOL)] + args,
                          cwd=str(ROOT), capture_output=True, text=True, check=False)
    if expect_rc is not None and proc.returncode != expect_rc:
        raise AssertionError("rc=%d expected %d; stderr=%s" % (proc.returncode, expect_rc, proc.stderr))
    return proc


@contextmanager
def _tmpdir():
    d = Path(tempfile.mkdtemp(prefix="xmnpu_ulp_test_", dir=TMPDIR))
    try:
        yield d
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _check(name, fn):
    try:
        fn()
        print("PASS %s" % name)
    except Exception as exc:  # noqa: BLE001
        _failures.append(name)
        print("FAIL %s: %s" % (name, exc))


# ---------------------------------------------------------------------------
# helpers writing synthetic arrays into a temp dir
# ---------------------------------------------------------------------------

def _write_pair(tmp: Path, ref: np.ndarray, out: np.ndarray):
    ref_path = tmp / "ref.npy"
    out_path = tmp / "out.npy"
    np.save(ref_path, ref)
    np.save(out_path, out)
    return ref_path, out_path


def _single_report(tmp: Path, ref: np.ndarray, out: np.ndarray, extra_args=None):
    ref_path, out_path = _write_pair(tmp, ref, out)
    json_path = tmp / "report.json"
    md_path = tmp / "report.md"
    args = ["--ref", str(ref_path), "--out", str(out_path),
            "--json", str(json_path), "--md", str(md_path)]
    if extra_args:
        args += extra_args
    proc = _run(args, expect_rc=0)
    report = json.loads(json_path.read_text(encoding="utf-8"))
    return proc, report, report["pairs"][0], md_path


# ---------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------

def test_exact():
    with _tmpdir() as tmp:
        x = np.array([1.0, -2.5, 0.0, 65504.0], dtype=np.float16)
        _, _, p, _ = _single_report(Path(tmp), x, x.copy())
        assert p["status"] == "ok", p
        assert p["max_ulp"] == 0.0
        assert p["max_ulp_nonzero"] == 0.0
        assert p["bitwise_exact"] is True
        assert p["max_abs_error"] == 0.0
        assert p["atol_pass"] is True
        assert p["strict_ulp_pass"] is True
        assert p["non_finite_count"] == 0
        assert p["n_elements"] == 4


def test_one_ulp():
    with _tmpdir() as tmp:
        ref = np.array([1.0], dtype=np.float16)
        out = np.nextafter(ref, np.float16(2.0))  # 0x3C01
        _, _, p, _ = _single_report(Path(tmp), ref, out)
        assert p["max_ulp"] == 1.0, p
        assert p["max_ulp_nonzero"] == 1.0
        assert p["strict_ulp_pass"] is True  # target 2
        assert p["atol_pass"] is True
        assert p["ulp_histogram"]["1"] == 1


def test_two_ulp():
    with _tmpdir() as tmp:
        ref = np.array([1.0], dtype=np.float16)
        out = np.nextafter(np.nextafter(ref, np.float16(2.0)), np.float16(2.0))  # 0x3C02
        _, _, p, _ = _single_report(Path(tmp), ref, out)
        assert p["max_ulp"] == 2.0, p
        assert p["strict_ulp_pass"] is True  # boundary: <= 2 passes
        assert p["ulp_histogram"]["2"] == 1


def test_three_ulp_atol_pass_but_strict_fail():
    """The core distinction: atol gate passes while strict <=2 ULP fails."""
    with _tmpdir() as tmp:
        ref = np.array([1.0], dtype=np.float16)
        out = np.nextafter(np.nextafter(np.nextafter(ref, np.float16(2.0)),
                                        np.float16(2.0)), np.float16(2.0))  # 0x3C03
        _, _, p, _ = _single_report(Path(tmp), ref, out)
        assert p["max_ulp"] == 3.0, p
        assert p["strict_ulp_pass"] is False
        assert p["atol_pass"] is True  # 3 * 2^-10 ~= 0.0029 < 0.02
        assert p["ulp_nonzero_gt_target_count"] == 1


def test_subnormal_and_boundary():
    with _tmpdir() as tmp:
        tiny = np.float16(2.0 ** -24)          # smallest subnormal 0x0001
        tiny2 = np.float16(2.0 ** -23)         # 0x0002
        max_sub = np.float16(1023 * 2.0 ** -24)  # largest subnormal 0x03FF
        min_norm = np.float16(2.0 ** -14)      # smallest normal 0x0400
        ref = np.array([tiny, max_sub, 0.0], dtype=np.float16)
        out = np.array([tiny2, min_norm, -0.0], dtype=np.float16)
        _, _, p, _ = _single_report(Path(tmp), ref, out)
        assert p["max_ulp"] == 1.0, p  # subnormal step, subnormal<->normal step, -0 vs +0 = 0
        assert p["subnormal_ref"] == 2
        assert p["subnormal_out"] == 1
        assert p["non_finite_count"] == 0
        # subnormals are all |x| < 1e-3, so the strict nonzero domain is empty
        # -> strict_ulp_pass is None (undecidable), by design
        assert p["strict_ulp_pass"] is None
        assert p["max_ulp_nonzero"] is None
        assert p["atol_pass"] is True


def test_nan_inf_no_fabricated_ulp():
    with _tmpdir() as tmp:
        ref = np.array([1.0, np.nan, np.inf, -np.inf, np.nan], dtype=np.float16)
        out = np.array([1.0, 2.0, np.inf, np.inf, np.nan], dtype=np.float16)
        _, _, p, _ = _single_report(Path(tmp), ref, out)
        # element 0 exact; element 1 one-sided NaN; element 2 +inf/+inf same sign;
        # element 3 -inf/+inf opposite sign; element 4 both NaN
        assert p["non_finite_count"] == 4, p
        assert p["nan_ref"] == 2 and p["nan_out"] == 1 and p["nan_both"] == 1 and p["nan_mismatch"] == 1
        assert p["inf_ref"] == 2 and p["inf_out"] == 2 and p["inf_same_sign"] == 1 and p["inf_mismatch"] == 1
        assert p["max_ulp"] == 0.0  # only finite element 0 participates; no ULP fabricated
        assert p["strict_ulp_pass"] is False  # non-finite present
        assert p["atol_pass"] is False  # one-sided NaN fails the gate


def test_nan_both_and_inf_same_sign_close_but_strict_false():
    with _tmpdir() as tmp:
        ref = np.array([np.nan, np.inf], dtype=np.float16)
        out = np.array([np.nan, np.inf], dtype=np.float16)
        _, _, p, _ = _single_report(Path(tmp), ref, out)
        assert p["nan_both"] == 1 and p["inf_same_sign"] == 1
        assert p["atol_pass"] is True  # repo convention: NaN/NaN and same-sign Inf close
        assert p["strict_ulp_pass"] is False  # non-finite present -> never strict-clean
        assert p["max_ulp"] is None  # no finite elements -> no ULP reported


def test_opposite_inf_fails_gate():
    with _tmpdir() as tmp:
        ref = np.array([np.inf], dtype=np.float16)
        out = np.array([-np.inf], dtype=np.float16)
        _, _, p, _ = _single_report(Path(tmp), ref, out)
        assert p["inf_mismatch"] == 1
        assert p["atol_pass"] is False
        assert p["strict_ulp_pass"] is False


def test_shape_mismatch():
    with _tmpdir() as tmp:
        ref = np.ones((4,), dtype=np.float16)
        out = np.ones((5,), dtype=np.float16)
        ref_path, out_path = _write_pair(Path(tmp), ref, out)
        proc = _run(["--ref", str(ref_path), "--out", str(out_path)], expect_rc=2)
        rep = json.loads(proc.stdout)
        p = rep["pairs"][0]
        assert p["status"] == "error"
        assert p["error"]["code"] == "shape_mismatch"
        assert rep["summary"]["n_error"] == 1


def test_missing_file():
    with _tmpdir() as tmp:
        ref = np.ones((4,), dtype=np.float16)
        ref_path = tmp / "ref.npy"
        np.save(ref_path, ref)
        proc = _run(["--ref", str(ref_path), "--out", str(tmp / "missing.npy")], expect_rc=2)
        rep = json.loads(proc.stdout)
        p = rep["pairs"][0]
        assert p["status"] == "error"
        assert p["error"]["code"] == "file_not_found"


def test_non_float_dtype():
    with _tmpdir() as tmp:
        ref = np.ones((4,), dtype=np.int32)
        out = np.ones((4,), dtype=np.int32)
        ref_path, out_path = _write_pair(Path(tmp), ref, out)
        proc = _run(["--ref", str(ref_path), "--out", str(out_path)], expect_rc=2)
        rep = json.loads(proc.stdout)
        assert rep["pairs"][0]["error"]["code"] == "non_float_dtype"


def test_empty_array():
    with _tmpdir() as tmp:
        e = np.zeros((0,), dtype=np.float16)
        _, _, p, _ = _single_report(Path(tmp), e, e.copy())
        assert p["status"] == "ok"
        assert p["n_elements"] == 0
        assert p["atol_pass"] is True
        assert p["strict_ulp_pass"] is None
        assert p["note"] is not None


def test_f32_ref_vs_f16_out():
    with _tmpdir() as tmp:
        ref = np.array([1.0, 1.0004], dtype=np.float32)
        out = np.array([1.0, 1.0], dtype=np.float16)
        _, _, p, _ = _single_report(Path(tmp), ref, out)
        assert p["ref_cast_to"] == "float16"
        assert p["max_ulp"] == 0.0  # both round to the same f16
        assert p["max_abs_error"] > 0.0  # f64 abs error still reported


def test_directory_batch():
    with _tmpdir() as tmp:
        ref_dir = tmp / "ref"
        out_dir = tmp / "out"
        ref_dir.mkdir()
        out_dir.mkdir()
        a = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float16)
        np.save(ref_dir / "a.npy", a)
        np.save(ref_dir / "b.npy", a)          # no out counterpart
        np.save(out_dir / "a.npy", a.copy())   # exact
        np.save(out_dir / "c.npy", a)          # no ref counterpart
        json_path = tmp / "r.json"
        proc = _run(["--ref-dir", str(ref_dir), "--out-dir", str(out_dir),
                     "--json", str(json_path)], expect_rc=2)
        rep = json.loads(json_path.read_text(encoding="utf-8"))
        names = [p["name"] for p in rep["pairs"]]
        assert names == ["a", "b", "c"], names
        by = {p["name"]: p for p in rep["pairs"]}
        assert by["a"]["status"] == "ok" and by["a"]["max_ulp"] == 0.0
        assert by["b"]["error"]["code"] == "out_file_not_found"
        assert by["c"]["error"]["code"] == "ref_file_not_found"
        assert rep["summary"]["n_ok"] == 1 and rep["summary"]["n_error"] == 2


def test_npz_modes():
    with _tmpdir() as tmp:
        x = np.array([1.0, 2.0], dtype=np.float16)
        np.savez(tmp / "single.npz", arr=x)
        np.savez(tmp / "multi.npz", arr=x, other=x + 1.0)
        # single-array npz works
        proc = _run(["--ref", str(tmp / "single.npz"), "--out", str(tmp / "single.npz")], expect_rc=0)
        assert json.loads(proc.stdout)["pairs"][0]["max_ulp"] == 0.0
        # multi-array without key -> structured error
        proc = _run(["--ref", str(tmp / "multi.npz"), "--out", str(tmp / "single.npz")], expect_rc=2)
        assert json.loads(proc.stdout)["pairs"][0]["error"]["code"] == "npz_ambiguous_key"
        # with key -> works (key applies to every .npz load, so use the same file)
        proc = _run(["--ref", str(tmp / "multi.npz"), "--out", str(tmp / "multi.npz"),
                     "--npz-key", "other"], expect_rc=0)
        rep = json.loads(proc.stdout)
        assert rep["pairs"][0]["status"] == "ok"
        assert rep["pairs"][0]["max_ulp"] == 0.0
        # bad key -> structured error
        proc = _run(["--ref", str(tmp / "multi.npz"), "--out", str(tmp / "single.npz"),
                     "--npz-key", "nope"], expect_rc=2)
        assert json.loads(proc.stdout)["pairs"][0]["error"]["code"] == "npz_key_not_found"


def test_meta_and_cli_policy_overrides():
    with _tmpdir() as tmp:
        ref = np.array([1.0], dtype=np.float16)
        out = np.float16(1.5)  # abs error 0.5: fails default atol=0.02, passes atol=1.0
        ref_path, out_path = _write_pair(Path(tmp), ref, np.array([1.5], dtype=np.float16))
        meta_path = tmp / "meta.json"
        meta_path.write_text(json.dumps({"atol": 1.0, "name": "demo"}), encoding="utf-8")
        jp = tmp / "r.json"
        proc = _run(["--ref", str(ref_path), "--out", str(out_path),
                     "--meta", str(meta_path), "--json", str(jp)], expect_rc=0)
        rep = json.loads(jp.read_text(encoding="utf-8"))
        p = rep["pairs"][0]
        assert p["atol_pass"] is True  # meta atol=1.0
        assert rep["policy"]["atol"] == 1.0 and rep["policy_source"]["atol"] == "meta"
        assert rep["name"] == "demo"
        # CLI overrides meta
        jp2 = tmp / "r2.json"
        _run(["--ref", str(ref_path), "--out", str(out_path),
              "--meta", str(meta_path), "--atol", "0.02", "--json", str(jp2)], expect_rc=0)
        rep2 = json.loads(jp2.read_text(encoding="utf-8"))
        assert rep2["pairs"][0]["atol_pass"] is False
        assert rep2["policy_source"]["atol"] == "cli"


def test_bad_meta_is_fatal():
    with _tmpdir() as tmp:
        ref = np.array([1.0], dtype=np.float16)
        ref_path, out_path = _write_pair(Path(tmp), ref, ref.copy())
        meta_path = tmp / "bad.json"
        meta_path.write_text(json.dumps({"atol": 1.0, "bogus": 3}), encoding="utf-8")
        _run(["--ref", str(ref_path), "--out", str(out_path), "--meta", str(meta_path)], expect_rc=1)


def test_json_md_stability():
    with _tmpdir() as tmp:
        x = np.array([1.0, np.nan, 2.0, -0.0], dtype=np.float16)
        y = np.array([1.0, 1.0, 3.0, 0.0], dtype=np.float16)
        ref_path, out_path = _write_pair(Path(tmp), x, y)
        j1, m1 = tmp / "j1.json", tmp / "m1.md"
        j2, m2 = tmp / "j2.json", tmp / "m2.md"
        _run(["--ref", str(ref_path), "--out", str(out_path),
              "--json", str(j1), "--md", str(m1)], expect_rc=0)
        _run(["--ref", str(ref_path), "--out", str(out_path),
              "--json", str(j2), "--md", str(m2)], expect_rc=0)
        assert j1.read_bytes() == j2.read_bytes(), "JSON not byte-stable"
        assert m1.read_bytes() == m2.read_bytes(), "Markdown not byte-stable"
        rep = json.loads(j1.read_text(encoding="utf-8"))
        for key in ("max_ulp", "mean_ulp", "max_abs_error", "mean_abs_error",
                    "non_finite_count", "nan_ref", "nan_out", "inf_ref", "inf_out",
                    "subnormal_ref", "subnormal_out", "n_elements",
                    "strict_ulp_pass", "atol_pass", "error"):
            assert key in rep["pairs"][0], key
        md = m1.read_text(encoding="utf-8")
        assert "strict_ulp_pass" in md and "atol_pass" in md
        assert "independent" in md  # gate_note present


def test_inputs_read_only():
    with _tmpdir() as tmp:
        ref = np.array([1.0, 2.0], dtype=np.float16)
        ref_path, out_path = _write_pair(Path(tmp), ref, ref.copy())
        h_ref, h_out = _hash(ref_path), _hash(out_path)
        jp = tmp / "r.json"
        _run(["--ref", str(ref_path), "--out", str(out_path), "--json", str(jp)], expect_rc=0)
        assert _hash(ref_path) == h_ref and _hash(out_path) == h_out
        # refusing to write an output onto an input path
        _run(["--ref", str(ref_path), "--out", str(out_path),
              "--json", str(ref_path)], expect_rc=1)
        assert _hash(ref_path) == h_ref


def test_stdout_json_mode():
    with _tmpdir() as tmp:
        ref = np.array([1.0], dtype=np.float16)
        ref_path, out_path = _write_pair(Path(tmp), ref, ref.copy())
        proc = _run(["--ref", str(ref_path), "--out", str(out_path)], expect_rc=0)
        rep = json.loads(proc.stdout)
        assert rep["tool"] == "xmnpu_ulp_report"
        assert rep["mode"] == "single"


def test_fatal_usage():
    with _tmpdir() as tmp:
        _run([], expect_rc=1)  # no input mode
        _run(["--ref", str(tmp / "x.npy")], expect_rc=1)  # half pair


def test_py_compile():
    proc = subprocess.run([sys.executable, "-m", "py_compile",
                           str(TOOL), str(Path(__file__).resolve())],
                          cwd=str(ROOT), capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_real_repo_smoke():
    """Read-only smoke against real repo arrays; skipped when none exist.

    Multi-key .npz files are self-compared on a deterministic key ("input"
    when present, else the lexicographically first key) via --npz-key;
    non-float/empty/unreadable candidates are skipped.  The CLI itself is
    unchanged: ambiguous multi-key npz still requires --npz-key (rc=2).
    """
    found = []
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [d for d in dirnames if d not in ("mlvenv", ".git", "node_modules")]
        for fn in filenames:
            if fn.endswith(".npy") or fn.endswith(".npz"):
                found.append(Path(dirpath) / fn)
                if len(found) >= 5:
                    break
        if len(found) >= 5:
            break
    if not found:
        print("SKIP real_repo_smoke: no .npy/.npz in repo (gap recorded in notes/xmnpu-p4-ulp-diag.md)")
        return
    target = None
    npz_key = None
    for cand in found:
        try:
            if cand.suffix == ".npz":
                with np.load(cand, allow_pickle=False) as z:
                    keys = sorted(z.files)
                    if not keys:
                        continue
                    key = "input" if "input" in keys else keys[0]
                    arr = np.asarray(z[key])
                if arr.dtype.kind != "f" or arr.size == 0:
                    continue
                target = cand
                npz_key = key if len(keys) > 1 else None
                break
            arr = np.load(cand, allow_pickle=False)
            if arr.dtype.kind != "f" or arr.size == 0:
                continue
            target = cand
            break
        except Exception:  # noqa: BLE001 - unreadable/pickled candidate: try next
            continue
    if target is None:
        print("SKIP real_repo_smoke: %d .npy/.npz candidate(s) found but none is a "
              "non-empty float array" % len(found))
        return
    if npz_key is not None:
        print("INFO real_repo_smoke: multi-key npz %s -> --npz-key %s" % (target.name, npz_key))
    with _tmpdir() as tmp:
        jp = tmp / "r.json"
        args = ["--ref", str(target), "--out", str(target), "--json", str(jp)]
        if npz_key is not None:
            args += ["--npz-key", npz_key]
        proc = _run(args, expect_rc=0)
        rep = json.loads(jp.read_text(encoding="utf-8"))
        p = rep["pairs"][0]
        assert p["status"] == "ok"
        assert p["max_ulp"] == 0.0  # self-comparison must be exact


def main():
    tests = [
        test_exact, test_one_ulp, test_two_ulp, test_three_ulp_atol_pass_but_strict_fail,
        test_subnormal_and_boundary, test_nan_inf_no_fabricated_ulp,
        test_nan_both_and_inf_same_sign_close_but_strict_false, test_opposite_inf_fails_gate,
        test_shape_mismatch, test_missing_file, test_non_float_dtype, test_empty_array,
        test_f32_ref_vs_f16_out, test_directory_batch, test_npz_modes,
        test_meta_and_cli_policy_overrides, test_bad_meta_is_fatal,
        test_json_md_stability, test_inputs_read_only, test_stdout_json_mode,
        test_fatal_usage, test_py_compile, test_real_repo_smoke,
    ]
    for t in tests:
        _check(t.__name__, t)
    if _failures:
        print("FAILED: %d/%d (%s)" % (len(_failures), len(tests), ", ".join(_failures)))
        return 1
    print("PASS %d/%d" % (len(tests), len(tests)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
