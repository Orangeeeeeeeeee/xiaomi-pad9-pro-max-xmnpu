#!/usr/bin/env python3
"""xmnpu_ulp_report.py — reproducible strict-ULP diagnostic for f16 outputs.

Host-only and read-only: loads array files (.npy/.npz), computes the ULP
distance of a candidate output against a reference, and emits JSON + Markdown.
It does NOT touch devices/network, does NOT modify gates/thresholds/acceptance
criteria, and never writes to any input path.

Purpose (P4 correctness closure): clearly separate "the atol/rtol gate passes"
from "strict <=1-2 ULP is met".  Passing atol does NOT imply strict ULP.

ULP definition (deterministic, documented):
  * Floats are mapped to a monotonic ordered-integer key per dtype width (the
    IEEE-754 ordered-uint representation, same basis as
    tools/xmnpu_model_lib.ulp_diff "ieee_ordered_uint"):
      key = (~bits & mask) if the sign bit is set else (bits | sign_bit);
      +/-0 is normalized to the positive-zero key.
  * ULP distance = |key_ref - key_out|.  Adjacent representable values differ
    by exactly 1, including the subnormal<->normal boundary, so subnormals are
    handled natively (no epsilon games).
  * NaN/Inf on either side get NO ULP: they are excluded from ULP statistics
    and counted under non_finite_count (with nan/inf breakdown).  No ULP is
    fabricated for non-finite values.
  * The ULP basis is the OUTPUT dtype (f16 for NPU outputs).  If ref dtype !=
    out dtype, ref is cast to out dtype for the ULP basis ("ref_cast_to",
    repo convention); absolute error is computed in float64.

Tolerance status (independent diagnostics, never conflated):
  * atol_pass: |out-ref| <= atol + rtol*|ref| for every finite pair (float64);
    NaN/NaN and same-sign Inf count as close (repo convention,
    tools/xmnpu_model_lib.compare_arrays); one-sided NaN/Inf or opposite-sign
    Inf fail.  atol_mismatch_count is reported.
  * strict_ulp_pass: requires non_finite_count == 0 AND max_ulp_nonzero <=
    ulp_target, where the nonzero domain is finite elements with
    |ref| >= ulp_domain_min_abs.  It is None (undecidable) when the nonzero
    domain is empty, and False whenever any non-finite element is present.
  * Defaults mirror tools/xmnpu_e2e_model.py: atol=rtol=2e-2 (f16 default),
    ulp_target=2 (ULP_TARGET), ulp_domain_min_abs=1e-3 (ULP_NONZERO_ABS_MIN).

Modes:
  * single pair:  --ref PATH --out PATH [--meta JSON]
  * directory:    --ref-dir DIR --out-dir DIR [--pattern GLOB] [--npz-key KEY]
    Files are paired by relative stem path (suffix may differ between .npy and
    .npz; unmatched files become structured error entries).  Unmatched ref/out
    files are reported, not silently dropped.

Outputs: --json PATH and/or --md PATH (deterministic: no timestamps, byte-stable
for identical inputs); if neither is given, JSON goes to stdout.  Output paths
colliding with any input path are rejected (inputs stay read-only).

Exit codes: 0 = all pairs comparable; 1 = fatal usage/IO/meta error;
2 = at least one pair has a structured structural error (shape/dtype/missing/
ambiguous/non-finite handling is still reported per pair).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

TOOL_VERSION = 1

# Defaults mirror tools/xmnpu_e2e_model.py (ULP_TARGET=2, ULP_NONZERO_ABS_MIN=1e-3)
# and the f16 atol/rtol default (2e-2) used by the P4 gates.
DEFAULT_ATOL = 2e-2
DEFAULT_RTOL = 2e-2
DEFAULT_ULP_TARGET = 2
DEFAULT_ULP_DOMAIN_MIN_ABS = 1e-3

POLICY_KEYS = ("atol", "rtol", "ulp_target", "ulp_domain_min_abs")

ULP_DEFINITION_NOTE = (
    "ULP basis: IEEE-754 ordered-integer (monotonic) key per output dtype width "
    "(same basis as tools/xmnpu_model_lib.ulp_diff 'ieee_ordered_uint'): "
    "key = (~bits & mask) if the sign bit is set else (bits | sign_bit); +/-0 is "
    "normalized to the positive-zero key. ULP distance = |key_ref - key_out|; "
    "adjacent representable values differ by exactly 1, including the "
    "subnormal<->normal boundary. NaN/Inf on either side get NO ULP: they are "
    "excluded from ULP statistics and counted under non_finite_count (nan/inf "
    "breakdown given). The ULP basis is the output dtype; if ref dtype != out "
    "dtype, ref is cast to out dtype for the ULP basis ('ref_cast_to'); absolute "
    "error is computed in float64."
)

GATE_NOTE = (
    "atol_pass and strict_ulp_pass are independent diagnostics: passing atol does "
    "NOT imply strict <=1-2 ULP, and failing strict_ulp_pass does not imply the "
    "atol gate fails. strict_ulp_pass requires non_finite_count == 0 and "
    "max_ulp_nonzero <= ulp_target on finite elements with |ref| >= "
    "ulp_domain_min_abs; it is None (undecidable) when the nonzero domain is empty."
)

FIELDS_NOTE = (
    "max_ulp covers ALL finite elements (near-zero/subnormal inflation is "
    "diagnostic); max_ulp_nonzero covers the finite nonzero domain "
    "|ref| >= ulp_domain_min_abs (the strict-gate domain). max_abs_error / "
    "mean_abs_error are float64 over finite pairs only."
)


class FatalError(Exception):
    """Usage/IO/meta error -> exit code 1."""


# ---------------------------------------------------------------------------
# ULP core
# ---------------------------------------------------------------------------

def _ordered_keys(arr: np.ndarray) -> np.ndarray:
    """Monotonic ordered-integer keys for a float array (per dtype width).

    +/-0 normalized to the positive-zero key so -0 vs +0 is 0 ULP.
    """
    a = np.ascontiguousarray(arr)
    itemsize = a.dtype.itemsize
    if itemsize == 2:
        u = a.view(np.uint16).astype(np.int64)
        sign_bit = np.int64(0x8000)
        mask = np.int64(0xFFFF)
    elif itemsize == 4:
        u = a.view(np.uint32).astype(np.int64)
        sign_bit = np.int64(0x80000000)
        mask = np.int64(0xFFFFFFFF)
    elif itemsize == 8:
        u = a.view(np.uint64)
        sign_bit = np.uint64(1 << 63)
        mask = np.uint64((1 << 64) - 1)
    else:
        raise FatalError("unsupported float width: %d bytes" % itemsize)
    keys = np.where((u & sign_bit) != 0, (~u) & mask, u | sign_bit)
    keys = np.where(a == 0, sign_bit, keys)
    return keys


def _ulp_distance(kr: np.ndarray, ko: np.ndarray) -> np.ndarray:
    """|key_ref - key_out| as float64 (uint64-safe for f64 keys)."""
    if kr.dtype == np.uint64:
        return np.where(kr >= ko, kr - ko, ko - kr).astype(np.float64)
    return np.abs(kr - ko).astype(np.float64)


def _subnormal_count(x: np.ndarray) -> int:
    """Nonzero values with |x| < smallest normal of x.dtype."""
    xf = np.asarray(x, dtype=np.float64)
    tiny = np.finfo(np.asarray(x).dtype).tiny
    return int(np.count_nonzero((xf != 0.0) & (np.abs(xf) < tiny)))


def ulp_stats(ref: np.ndarray, out: np.ndarray, policy: Dict[str, Any]) -> Dict[str, Any]:
    """Compute ULP/error/tolerance metrics for one comparable pair.

    Assumes shapes equal and both dtypes floating.  Returns the metrics dict
    (no file paths / status fields).
    """
    atol = float(policy["atol"])
    rtol = float(policy["rtol"])
    ulp_target = int(policy["ulp_target"])
    domain_min = float(policy["ulp_domain_min_abs"])

    a = ref.astype(np.float64)
    b = out.astype(np.float64)
    nan_r = np.isnan(a)
    nan_o = np.isnan(b)
    inf_r = np.isinf(a)
    inf_o = np.isinf(b)
    nan_both = nan_r & nan_o
    nan_mismatch = nan_r ^ nan_o
    inf_same = inf_r & inf_o & (np.signbit(a) == np.signbit(b))
    inf_mismatch = (inf_r | inf_o) & ~inf_same
    finite = np.isfinite(a) & np.isfinite(b)
    non_finite_count = int(np.count_nonzero(nan_r | nan_o | inf_r | inf_o))

    abs_diff = np.abs(a - b)
    finite_abs = np.where(finite, abs_diff, 0.0)
    max_abs_error = float(finite_abs.max()) if finite.any() else None
    mean_abs_error = float(finite_abs.mean()) if finite.any() else None

    # atol/rtol gate (repo convention: NaN/NaN and same-sign Inf count as close)
    thresh = atol + rtol * np.abs(a)
    close = np.where(nan_both | inf_same, True,
                     np.where(finite, abs_diff <= thresh, False))
    atol_mismatch_count = int(np.count_nonzero(~close))
    atol_pass = bool(atol_mismatch_count == 0)

    # ULP basis: output dtype; ref cast when dtypes differ (repo convention)
    ulp_basis = "ieee_ordered_uint"
    ref_cast_to: Optional[str] = None
    r = ref
    if ref.dtype != out.dtype:
        r = ref.astype(out.dtype)
        ref_cast_to = str(out.dtype)
    ulp = _ulp_distance(_ordered_keys(r), _ordered_keys(out))

    ulp_fin = np.where(finite, ulp, np.nan)
    max_ulp = float(np.nanmax(ulp_fin)) if finite.any() else None
    mean_ulp = float(np.nanmean(ulp_fin)) if finite.any() else None
    if finite.any():
        uf = ulp_fin[finite]
        ulp_histogram = {
            "0": int(np.count_nonzero(uf == 0)),
            "1": int(np.count_nonzero(uf == 1)),
            "2": int(np.count_nonzero(uf == 2)),
            ">2": int(np.count_nonzero(uf > 2)),
        }
        ulp_le_1_frac = float(np.mean(uf <= 1))
        ulp_le_2_frac = float(np.mean(uf <= 2))
    else:
        ulp_histogram = {"0": 0, "1": 0, "2": 0, ">2": 0}
        ulp_le_1_frac = None
        ulp_le_2_frac = None

    # strict-gate domain: finite elements with |ref| >= domain_min
    nz = finite & (np.abs(a) >= domain_min)
    n_nonzero_domain = int(np.count_nonzero(nz))
    if n_nonzero_domain:
        ulp_nz = ulp[nz]
        max_ulp_nonzero = float(ulp_nz.max())
        ulp_nonzero_gt_target_count = int(np.count_nonzero(ulp_nz > ulp_target))
    else:
        max_ulp_nonzero = None
        ulp_nonzero_gt_target_count = None

    if non_finite_count > 0:
        strict_ulp_pass = False
    elif max_ulp_nonzero is None:
        strict_ulp_pass = None  # empty nonzero domain: undecidable
    else:
        strict_ulp_pass = bool(max_ulp_nonzero <= ulp_target + 1e-9)

    bitwise_exact = bool(ref.dtype == out.dtype
                         and ref.tobytes() == out.tobytes())

    return {
        "ref_dtype": str(ref.dtype),
        "out_dtype": str(out.dtype),
        "ref_shape": [int(x) for x in ref.shape],
        "out_shape": [int(x) for x in out.shape],
        "shape_ok": bool(ref.shape == out.shape),
        "n_elements": int(ref.size),
        "ulp_basis": ulp_basis,
        "ref_cast_to": ref_cast_to,
        "bitwise_exact": bitwise_exact,
        "max_ulp": max_ulp,
        "mean_ulp": mean_ulp,
        "max_ulp_nonzero": max_ulp_nonzero,
        "n_nonzero_domain": n_nonzero_domain,
        "ulp_nonzero_gt_target_count": ulp_nonzero_gt_target_count,
        "ulp_histogram": ulp_histogram,
        "ulp_le_1_frac": ulp_le_1_frac,
        "ulp_le_2_frac": ulp_le_2_frac,
        "max_abs_error": max_abs_error,
        "mean_abs_error": mean_abs_error,
        "non_finite_count": non_finite_count,
        "nan_ref": int(np.count_nonzero(nan_r)),
        "nan_out": int(np.count_nonzero(nan_o)),
        "nan_both": int(np.count_nonzero(nan_both)),
        "nan_mismatch": int(np.count_nonzero(nan_mismatch)),
        "inf_ref": int(np.count_nonzero(inf_r)),
        "inf_out": int(np.count_nonzero(inf_o)),
        "inf_same_sign": int(np.count_nonzero(inf_same)),
        "inf_mismatch": int(np.count_nonzero(inf_mismatch)),
        "subnormal_ref": _subnormal_count(ref),
        "subnormal_out": _subnormal_count(out),
        "atol_pass": atol_pass,
        "atol_mismatch_count": atol_mismatch_count,
        "strict_ulp_pass": strict_ulp_pass,
    }


# ---------------------------------------------------------------------------
# Loading / pairing
# ---------------------------------------------------------------------------

def load_array(path: Path, npz_key: Optional[str] = None) -> Tuple[Optional[np.ndarray], Optional[Dict[str, str]]]:
    """Load one array file read-only.  Returns (array, None) or (None, error)."""
    if not path.exists():
        return None, {"code": "file_not_found", "message": "missing file: %s" % path}
    if path.suffix == ".npz":
        try:
            with np.load(path) as z:
                keys = sorted(z.files)
                if npz_key is not None:
                    if npz_key not in keys:
                        return None, {
                            "code": "npz_key_not_found",
                            "message": "%s has no key %r (available: %s)" % (path, npz_key, keys),
                        }
                    return np.asarray(z[npz_key]), None
                if len(keys) == 1:
                    return np.asarray(z[keys[0]]), None
                return None, {
                    "code": "npz_ambiguous_key",
                    "message": "%s contains %d arrays %s; pass --npz-key" % (path, len(keys), keys),
                }
        except FatalError:
            raise
        except Exception as exc:  # noqa: BLE001 - structured diagnostic
            return None, {"code": "load_error", "message": "%s: %s" % (path, exc)}
    try:
        return np.load(path), None
    except FatalError:
        raise
    except Exception as exc:  # noqa: BLE001 - structured diagnostic
        return None, {"code": "load_error", "message": "%s: %s" % (path, exc)}


def _stem_key(rel: Path) -> str:
    return str(rel.with_suffix(""))


def collect_dir_pairs(ref_dir: Path, out_dir: Path, pattern: str,
                      npz_key: Optional[str]) -> List[Dict[str, Any]]:
    """Pair files in ref_dir/out_dir by relative stem; unmatched -> error entries."""
    pairs: List[Dict[str, Any]] = []
    ref_files = sorted(p for p in ref_dir.rglob(pattern) if p.is_file())
    out_files = sorted(p for p in out_dir.rglob("*") if p.is_file())
    out_by_stem: Dict[str, List[Path]] = {}
    for p in out_files:
        out_by_stem.setdefault(_stem_key(p.relative_to(out_dir)), []).append(p)
    ref_stems = set()
    for rp in ref_files:
        rel = rp.relative_to(ref_dir)
        stem = _stem_key(rel)
        ref_stems.add(stem)
        candidates = out_by_stem.get(stem, [])
        entry: Dict[str, Any] = {
            "name": stem,
            "ref_path": str(rp),
            "out_path": str(candidates[0]) if candidates else None,
            "status": "ok",
            "error": None,
        }
        if not candidates:
            entry["status"] = "error"
            entry["error"] = {"code": "out_file_not_found",
                              "message": "no out file for ref stem %r in %s" % (stem, out_dir)}
            pairs.append(entry)
        elif len(candidates) > 1:
            entry["status"] = "error"
            entry["error"] = {"code": "out_ambiguous",
                              "message": "ref stem %r matches out files %s" % (stem, [str(c) for c in candidates])}
            pairs.append(entry)
        else:
            pairs.append(entry)
    # unmatched out files
    for p in out_files:
        stem = _stem_key(p.relative_to(out_dir))
        if stem not in ref_stems:
            pairs.append({
                "name": stem,
                "ref_path": None,
                "out_path": str(p),
                "status": "error",
                "error": {"code": "ref_file_not_found",
                          "message": "no ref file for out stem %r in %s" % (stem, ref_dir)},
            })
    pairs.sort(key=lambda e: e["name"])
    return pairs


# ---------------------------------------------------------------------------
# Per-pair analysis
# ---------------------------------------------------------------------------

METRIC_KEYS = (
    "ref_dtype", "out_dtype", "ref_shape", "out_shape", "shape_ok", "n_elements",
    "ulp_basis", "ref_cast_to", "bitwise_exact",
    "max_ulp", "mean_ulp", "max_ulp_nonzero", "n_nonzero_domain",
    "ulp_nonzero_gt_target_count", "ulp_histogram", "ulp_le_1_frac", "ulp_le_2_frac",
    "max_abs_error", "mean_abs_error",
    "non_finite_count", "nan_ref", "nan_out", "nan_both", "nan_mismatch",
    "inf_ref", "inf_out", "inf_same_sign", "inf_mismatch",
    "subnormal_ref", "subnormal_out",
    "atol_pass", "atol_mismatch_count", "strict_ulp_pass",
)


def analyze_pair(entry: Dict[str, Any], policy: Dict[str, Any],
                 npz_key: Optional[str]) -> Dict[str, Any]:
    """Fill one pair entry with metrics, or a structured error.  Never raises."""
    res = dict(entry)
    for k in METRIC_KEYS:
        res.setdefault(k, None)
    res.setdefault("note", None)

    if res["status"] == "error":
        return res  # pairing error already recorded

    ref_path = Path(res["ref_path"])
    out_path = Path(res["out_path"])
    ref, err = load_array(ref_path, npz_key)
    if err:
        res["status"] = "error"
        res["error"] = err
        return res
    out, err = load_array(out_path, npz_key)
    if err:
        res["status"] = "error"
        res["error"] = err
        return res
    res["ref_dtype"] = str(ref.dtype)
    res["out_dtype"] = str(out.dtype)
    res["ref_shape"] = [int(x) for x in ref.shape]
    res["out_shape"] = [int(x) for x in out.shape]
    res["shape_ok"] = bool(ref.shape == out.shape)
    res["n_elements"] = int(ref.size)
    if not res["shape_ok"]:
        res["status"] = "error"
        res["error"] = {"code": "shape_mismatch",
                        "message": "ref shape %s != out shape %s" % (res["ref_shape"], res["out_shape"])}
        return res
    if ref.dtype.kind != "f" or out.dtype.kind != "f":
        res["status"] = "error"
        res["error"] = {"code": "non_float_dtype",
                        "message": "ULP requires float dtypes; got ref=%s out=%s" % (ref.dtype, out.dtype)}
        return res
    if ref.size == 0:
        res["note"] = "empty array; metrics vacuous (atol_pass=true, strict_ulp_pass=undecidable)"
        res["atol_pass"] = True
        res["strict_ulp_pass"] = None
        return res
    metrics = ulp_stats(ref, out, policy)
    res.update(metrics)
    return res


# ---------------------------------------------------------------------------
# Report assembly
# ---------------------------------------------------------------------------

def summarize(pairs: List[Dict[str, Any]]) -> Dict[str, Any]:
    ok = [p for p in pairs if p["status"] == "ok"]
    err = [p for p in pairs if p["status"] == "error"]

    def worst(key: str) -> Tuple[Optional[float], Optional[str]]:
        best_val, best_name = None, None
        for p in ok:
            v = p.get(key)
            if v is None:
                continue
            if best_val is None or v > best_val:
                best_val, best_name = float(v), p["name"]
        return best_val, best_name

    worst_ulp, worst_ulp_name = worst("max_ulp")
    worst_nz, worst_nz_name = worst("max_ulp_nonzero")
    return {
        "n_pairs": len(pairs),
        "n_ok": len(ok),
        "n_error": len(err),
        "n_atol_pass": sum(1 for p in ok if p.get("atol_pass") is True),
        "n_atol_fail": sum(1 for p in ok if p.get("atol_pass") is False),
        "n_strict_ulp_pass": sum(1 for p in ok if p.get("strict_ulp_pass") is True),
        "n_strict_ulp_fail": sum(1 for p in ok if p.get("strict_ulp_pass") is False),
        "n_strict_ulp_undecided": sum(1 for p in ok if p.get("strict_ulp_pass") is None),
        "worst_max_ulp": worst_ulp,
        "worst_max_ulp_pair": worst_ulp_name,
        "worst_max_ulp_nonzero": worst_nz,
        "worst_max_ulp_nonzero_pair": worst_nz_name,
        "total_non_finite": sum(int(p.get("non_finite_count") or 0) for p in ok),
        "total_elements": sum(int(p.get("n_elements") or 0) for p in ok),
    }


def build_report(mode: str, pairs: List[Dict[str, Any]], policy: Dict[str, Any],
                 policy_source: Dict[str, str], meta_name: Optional[str],
                 meta_notes: Optional[str], pattern: Optional[str]) -> Dict[str, Any]:
    report: Dict[str, Any] = {
        "tool": "xmnpu_ulp_report",
        "tool_version": TOOL_VERSION,
        "mode": mode,
        "ulp_definition": ULP_DEFINITION_NOTE,
        "gate_note": GATE_NOTE,
        "fields_note": FIELDS_NOTE,
        "policy": dict(policy),
        "policy_source": dict(policy_source),
        "pairs": pairs,
        "summary": summarize(pairs),
    }
    if pattern is not None:
        report["pattern"] = pattern
    if meta_name:
        report["name"] = meta_name
    if meta_notes:
        report["notes"] = meta_notes
    return report


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------

def _fmt(v: Any) -> str:
    if v is None:
        return "-"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return "%.6g" % v
    return str(v)


def _fmt_pass(v: Optional[bool]) -> str:
    if v is True:
        return "PASS"
    if v is False:
        return "FAIL"
    return "n/a"


def render_markdown(report: Dict[str, Any]) -> str:
    pol = report["policy"]
    lines: List[str] = []
    lines.append("# xmnpu ULP report (strict-ULP diagnostic)")
    lines.append("")
    lines.append("- tool: `tools/xmnpu_ulp_report.py` v%d (read-only, host-only)" % report["tool_version"])
    lines.append("- mode: %s" % report["mode"])
    lines.append("- policy: atol=%s, rtol=%s, ulp_target=%d, ulp_domain_min_abs=%s"
                 % (_fmt(pol["atol"]), _fmt(pol["rtol"]), pol["ulp_target"], _fmt(pol["ulp_domain_min_abs"])))
    if report.get("notes"):
        lines.append("- notes: %s" % report["notes"])
    lines.append("")
    lines.append("> %s" % report["gate_note"])
    lines.append("")
    lines.append("| pair | status | dtype | shape | n | max_ulp | max_ulp_nonzero | max_abs_error | non_finite | atol_pass | strict_ulp_pass |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for p in report["pairs"]:
        dtype = "%s/%s" % (p.get("ref_dtype") or "?", p.get("out_dtype") or "?")
        shape = p.get("ref_shape") if p.get("shape_ok") else "%s vs %s" % (p.get("ref_shape"), p.get("out_shape"))
        lines.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            p["name"], p["status"], dtype,
            _fmt(shape) if not isinstance(shape, list) else str(shape),
            _fmt(p.get("n_elements")),
            _fmt(p.get("max_ulp")), _fmt(p.get("max_ulp_nonzero")),
            _fmt(p.get("max_abs_error")), _fmt(p.get("non_finite_count")),
            _fmt_pass(p.get("atol_pass")), _fmt_pass(p.get("strict_ulp_pass")),
        ))
    errors = [p for p in report["pairs"] if p["status"] == "error"]
    if errors:
        lines.append("")
        lines.append("## Structured errors")
        lines.append("")
        for p in errors:
            err = p.get("error") or {}
            lines.append("- %s: `%s` - %s" % (p["name"], err.get("code", "?"), err.get("message", "")))
    s = report["summary"]
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append("- pairs: %d (ok %d, error %d)" % (s["n_pairs"], s["n_ok"], s["n_error"]))
    lines.append("- atol_pass: %d/%d ok-pairs; strict_ulp_pass: %d/%d ok-pairs (%d undecided)"
                 % (s["n_atol_pass"], s["n_ok"], s["n_strict_ulp_pass"], s["n_ok"], s["n_strict_ulp_undecided"]))
    lines.append("- worst max_ulp: %s (%s); worst max_ulp_nonzero: %s (%s)"
                 % (_fmt(s["worst_max_ulp"]), s["worst_max_ulp_pair"] or "-",
                    _fmt(s["worst_max_ulp_nonzero"]), s["worst_max_ulp_nonzero_pair"] or "-"))
    lines.append("- total elements (ok pairs): %d; total non-finite: %d"
                 % (s["total_elements"], s["total_non_finite"]))
    lines.append("")
    lines.append("> %s" % report["ulp_definition"])
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Reproducible strict-ULP diagnostic for f16 outputs (read-only, host-only).",
        epilog="Exit codes: 0 = all pairs comparable; 1 = fatal usage/IO/meta error; "
               "2 = at least one structured structural error.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    g1 = p.add_argument_group("single pair")
    g1.add_argument("--ref", help="reference array file (.npy/.npz)")
    g1.add_argument("--out", help="candidate output array file (.npy/.npz)")
    g1.add_argument("--meta", help="optional metadata JSON (atol/rtol/ulp_target/ulp_domain_min_abs/name/notes)")
    g2 = p.add_argument_group("directory batch")
    g2.add_argument("--ref-dir", help="directory of reference arrays")
    g2.add_argument("--out-dir", help="directory of candidate outputs (paired by relative stem)")
    g2.add_argument("--pattern", default="*.npy", help="glob for ref-dir files (default: *.npy)")
    g2.add_argument("--npz-key", default=None, help="array key when an .npz holds several arrays")
    g3 = p.add_argument_group("policy (defaults mirror tools/xmnpu_e2e_model.py)")
    g3.add_argument("--atol", type=float, default=None)
    g3.add_argument("--rtol", type=float, default=None)
    g3.add_argument("--ulp-target", type=int, default=None)
    g3.add_argument("--ulp-domain-min-abs", type=float, default=None)
    g4 = p.add_argument_group("outputs")
    g4.add_argument("--json", help="write JSON report to PATH (stdout if omitted)")
    g4.add_argument("--md", help="write Markdown report to PATH")
    return p


def load_meta(path: Path) -> Dict[str, Any]:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            meta = json.load(fh)
    except Exception as exc:  # noqa: BLE001
        raise FatalError("meta JSON unreadable: %s: %s" % (path, exc))
    if not isinstance(meta, dict):
        raise FatalError("meta JSON must be an object: %s" % path)
    allowed = set(POLICY_KEYS) | {"name", "notes"}
    unknown = sorted(set(meta) - allowed)
    if unknown:
        raise FatalError("meta JSON unknown keys %s (allowed: %s)" % (unknown, sorted(allowed)))
    for k in ("atol", "rtol", "ulp_domain_min_abs"):
        if k in meta:
            v = meta[k]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v) or v < 0:
                raise FatalError("meta %s must be a finite non-negative number, got %r" % (k, v))
    if "ulp_target" in meta:
        v = meta["ulp_target"]
        if isinstance(v, bool) or not isinstance(v, int) or v < 0:
            raise FatalError("meta ulp_target must be a non-negative int, got %r" % v)
    for k in ("name", "notes"):
        if k in meta and not isinstance(meta[k], str):
            raise FatalError("meta %s must be a string" % k)
    return meta


def resolve_policy(meta: Dict[str, Any], args: argparse.Namespace) -> Tuple[Dict[str, Any], Dict[str, str]]:
    policy: Dict[str, Any] = {
        "atol": DEFAULT_ATOL, "rtol": DEFAULT_RTOL,
        "ulp_target": DEFAULT_ULP_TARGET, "ulp_domain_min_abs": DEFAULT_ULP_DOMAIN_MIN_ABS,
    }
    source = {k: "default" for k in POLICY_KEYS}
    for k in POLICY_KEYS:
        if k in meta:
            policy[k] = meta[k]
            source[k] = "meta"
    cli = {"atol": args.atol, "rtol": args.rtol, "ulp_target": args.ulp_target,
           "ulp_domain_min_abs": args.ulp_domain_min_abs}
    for k, v in cli.items():
        if v is not None:
            policy[k] = v
            source[k] = "cli"
    for k in ("atol", "rtol", "ulp_domain_min_abs"):
        if policy[k] < 0:
            raise FatalError("%s must be non-negative, got %r" % (k, policy[k]))
    if policy["ulp_target"] < 0:
        raise FatalError("ulp_target must be non-negative, got %r" % policy["ulp_target"])
    return policy, source


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        single = bool(args.ref or args.out)
        batch = bool(args.ref_dir or args.out_dir)
        if single == batch:
            raise FatalError("provide exactly one input mode: (--ref --out) or (--ref-dir --out-dir)")
        if single and not (args.ref and args.out):
            raise FatalError("--ref and --out must be given together")
        if batch and not (args.ref_dir and args.out_dir):
            raise FatalError("--ref-dir and --out-dir must be given together")

        meta: Dict[str, Any] = {}
        meta_path = Path(args.meta) if args.meta else None
        if meta_path is not None:
            meta = load_meta(meta_path)
        policy, policy_source = resolve_policy(meta, args)

        input_paths = set()
        if meta_path is not None:
            input_paths.add(meta_path.resolve())
        if single:
            ref_path, out_path = Path(args.ref), Path(args.out)
            input_paths.add(ref_path.resolve())
            input_paths.add(out_path.resolve())
            pairs = [{"name": str(meta.get("name") or out_path.stem),
                      "ref_path": str(ref_path), "out_path": str(out_path),
                      "status": "ok", "error": None}]
            mode = "single"
            pattern = None
        else:
            ref_dir, out_dir = Path(args.ref_dir), Path(args.out_dir)
            if not ref_dir.is_dir() or not out_dir.is_dir():
                raise FatalError("--ref-dir/--out-dir must be existing directories")
            pairs = collect_dir_pairs(ref_dir, out_dir, args.pattern, args.npz_key)
            for p in pairs:
                if p.get("ref_path"):
                    input_paths.add(Path(p["ref_path"]).resolve())
                if p.get("out_path"):
                    input_paths.add(Path(p["out_path"]).resolve())
            mode = "dir"
            pattern = args.pattern

        pairs = [analyze_pair(p, policy, args.npz_key) for p in pairs]
        report = build_report(mode, pairs, policy, policy_source,
                              meta.get("name"), meta.get("notes"), pattern)

        json_text = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
        md_text = render_markdown(report)

        out_targets = []
        if args.json:
            out_targets.append((Path(args.json), json_text))
        if args.md:
            out_targets.append((Path(args.md), md_text))
        for path, _ in out_targets:
            if path.resolve() in input_paths:
                raise FatalError("refusing to overwrite input file: %s" % path)
        for path, text in out_targets:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(text)
            print("wrote %s" % path)

        if not out_targets:
            sys.stdout.write(json_text)
        else:
            s = report["summary"]
            print("pairs=%d ok=%d error=%d atol_pass=%d strict_ulp_pass=%d undecided=%d"
                  % (s["n_pairs"], s["n_ok"], s["n_error"], s["n_atol_pass"],
                     s["n_strict_ulp_pass"], s["n_strict_ulp_undecided"]))
            if s["worst_max_ulp"] is not None:
                print("worst max_ulp=%s (%s); worst max_ulp_nonzero=%s (%s)"
                      % (_fmt(s["worst_max_ulp"]), s["worst_max_ulp_pair"],
                         _fmt(s["worst_max_ulp_nonzero"]), s["worst_max_ulp_nonzero_pair"]))
        return 2 if report["summary"]["n_error"] else 0
    except FatalError as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())