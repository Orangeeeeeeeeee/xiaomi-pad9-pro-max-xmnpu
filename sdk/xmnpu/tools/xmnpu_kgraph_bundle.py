#!/usr/bin/env python3
"""xmnpu_kgraph_bundle.py — self-contained runtime bundle exporter (P1, task-38 follow-up).

Given a successful ``xmnpu_compile.CompileResult`` (or an equivalent dict), write a
runtime bundle that a device runner / QA / e2e harness can push as one directory:

    <out_dir>/
      plan.xkg              plan text (``buf``/``subbuf``/``node``/``edge`` lines)
      io_layout.json        host <-> plan IO contract (P1 lowering; may be omitted for P0)
      manifest.json         bundle manifest: plan hashes, io descriptions, consts, elfs,
                            guard/preflight summary, runner arg templates
      preflight.json        full xmnpu_preflight JSON report (when preflight ran)
      consts/<buf>.bin      every non-input ``in`` plan buffer that came from a compiled
                            ``hex:`` init, raw bytes zero-padded to the plan buffer size
      elfs/<token...>       every ELF referenced by plan node lines (dynamic elem/phase
                            ELFs freshly built from ``compiled``; static stock ELFs copied)

The plan writer lowers every ``hex:`` init buffer to ``buf NAME SIZE in``; such buffers
are NOT model inputs and must be passed with ``--in-file`` on device (otherwise the
runner fills them with a synthetic pattern and kernels read garbage).  The manifest's
``unbound_in_buffers`` is always empty for a valid bundle; a plan ``in`` buffer that is
neither a model input nor a compiled hex constant is refused (fail-closed).

Failure mode: all validation / ELF resolution / preflight steps are fail-closed.  A
structured ``XmnpuError(code="E_BUNDLE", ...)`` is raised; when artifacts were written
the error message points at the manifest and ``exc.bundle_manifest`` carries the dict.

API:
    from xmnpu_kgraph_bundle import export_runtime_bundle
    manifest = export_runtime_bundle(result, out_dir, preflight=True,
                                     strict_preflight=True, allow_waiver=True)
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from xmnpu_ir import XmnpuError  # noqa: E402

SCHEMA = "xmnpu.runtime_bundle.v1"
TOOL_VERSION = "0.1"

ROOT = os.path.dirname(_HERE)
ARTIFACTS_DIR = os.path.join(ROOT, "artifacts", "xmnpu")
STOCK_KERNELS_DIR = os.path.join(ROOT, "artifacts", "mac-analysis", "kernels")

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_.\-]+$")
_SAFE_REL_RE = re.compile(r"^[A-Za-z0-9_.\-/]+$")
_ELF_TOKEN_RE = re.compile(r"([A-Za-z0-9_.\-/]+\.elf)\b")
_DTYPE_BYTES = {"f16": 2, "f32": 4, "i8": 1, "u8": 1, "fp8": 1}


# --------------------------------------------------------------------- helpers
def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json_safe(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): _json_safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_json_safe(v) for v in o]
    if isinstance(o, (bytes, bytearray)):
        return bytes(o).hex()
    if hasattr(o, "item"):
        try:
            return o.item()
        except Exception:
            pass
    if hasattr(o, "tolist"):
        try:
            return o.tolist()
        except Exception:
            pass
    if isinstance(o, (str, int, float, bool)) or o is None:
        return o
    return str(o)


def _write_json(path: str, obj: Any) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(_json_safe(obj), fh, indent=2, ensure_ascii=False, sort_keys=True)
        fh.write("\n")


def _e_bundle(message: str, *, hint: Optional[str] = None,
              node: Optional[str] = None) -> XmnpuError:
    return XmnpuError("E_BUNDLE", message, hint=hint, node=node)


def _reset_subdir(path: str, root: str) -> None:
    """Remove a known subdirectory of root (never outside root)."""
    ap = os.path.abspath(path)
    ar = os.path.abspath(root)
    if os.path.commonpath([ap, ar]) != ar or ap == ar:
        raise _e_bundle("refusing to reset directory outside bundle root: %r" % (path,))
    if os.path.isdir(ap):
        shutil.rmtree(ap)
    os.makedirs(ap, exist_ok=True)


def _safe_name(name: str, what: str = "buffer") -> str:
    if not isinstance(name, str) or not name or not _SAFE_ID_RE.match(name) or ".." in name:
        raise _e_bundle("unsupported characters in %s name %r" % (what, name))
    return name


def _file_name_for(name: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.\-]", "_", str(name))
    if not safe or safe in (".", ".."):
        safe = "io"
    return safe


# --------------------------------------------------------------------- plan parse
def parse_plan(plan_text: str) -> Dict[str, Any]:
    """Parse the subset of xkg plan text needed for bundle export."""
    buffers: Dict[str, Dict[str, Any]] = {}
    nodes: List[Dict[str, Any]] = []
    errors: List[str] = []
    for ln, raw in enumerate(plan_text.splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        toks = line.split()
        kw = toks[0]
        if kw == "buf":
            if len(toks) < 3:
                errors.append("line %d: short buf line" % ln)
                continue
            try:
                size = int(toks[2])
            except ValueError:
                errors.append("line %d: bad buffer size %r" % (ln, toks[2]))
                continue
            if size < 0:
                errors.append("line %d: negative buffer size %d" % (ln, size))
                continue
            buffers[toks[1]] = {"size": size, "init": toks[3] if len(toks) > 3 else "zero",
                                "line": ln}
        elif kw == "node":
            if len(toks) < 4:
                errors.append("line %d: short node line" % ln)
                continue
            nodes.append({"id": toks[1], "elf": toks[2], "kernel": toks[3], "line": ln})
    return {"buffers": buffers, "nodes": nodes, "errors": errors}


def plan_elf_tokens(plan_text: str, parsed: Optional[Dict[str, Any]] = None) -> List[str]:
    parsed = parsed or parse_plan(plan_text)
    toks: List[str] = []
    if parsed["nodes"]:
        for nd in parsed["nodes"]:
            if nd["elf"] not in toks:
                toks.append(nd["elf"])
    else:
        for m in _ELF_TOKEN_RE.finditer(plan_text):
            if m.group(1) not in toks:
                toks.append(m.group(1))
    return toks


# --------------------------------------------------------------------- ELF materialization
def _safe_elf_token(token: str) -> str:
    tok = str(token).replace("\\", "/")
    if not tok or os.path.isabs(tok) or any(p == ".." for p in tok.split("/")) \
            or not _SAFE_REL_RE.match(tok):
        raise _e_bundle("unsafe ELF token %r" % (token,))
    return tok


def _static_elf_candidates(base: str, artifacts_dir: str,
                           stock_kernels_dir: str) -> List[str]:
    aliases = {
        "convSplitHW.elf": os.path.join(artifacts_dir, "conv_raw",
                                        "conv_16x16_c16_oc16_3x3_f16.elf"),
        # task-127: int8 plan token split; stock Quant_* ELF (quantraw/quant.elf)
        # is pushed under a distinct basename from kernels/quant.elf.
        "quant_stock.elf": os.path.join(artifacts_dir, "quantraw", "quant.elf"),
        "int8_quant_dd.elf": os.path.join(artifacts_dir, "kernels", "int8_quant_dd.elf"),
    }
    cands: List[str] = []
    if base in aliases:
        cands.append(aliases[base])
    for root in (artifacts_dir, stock_kernels_dir):
        for sub in ("kernels", "quantraw", "tile/elfs", "tile", "conv_raw"):
            cands.append(os.path.join(root, *sub.split("/"), base))
        cands.append(os.path.join(root, base))
        if os.path.isdir(root):
            for dirpath, dirnames, filenames in os.walk(root):
                dirnames.sort()
                if base in filenames:
                    cands.append(os.path.join(dirpath, base))
    seen: List[str] = []
    for p in cands:
        if p not in seen:
            seen.append(p)
    return seen


def materialize_elfs(plan_text: str, compiled: Optional[Dict[str, Any]], elf_dir: str,
                     *, artifacts_dir: Optional[str] = None,
                     stock_kernels_dir: Optional[str] = None) -> Dict[str, Any]:
    """Build/copy every ELF referenced by ``plan_text`` into ``elf_dir``.

    Dynamic elem/phase ELFs are generated from ``compiled`` when recorded there;
    remaining tokens are resolved from static artifacts.  Returns a JSON-safe dict.
    """
    art = os.path.abspath(artifacts_dir) if artifacts_dir else ARTIFACTS_DIR
    stock = os.path.abspath(stock_kernels_dir) if stock_kernels_dir else STOCK_KERNELS_DIR
    elf_dir = os.path.abspath(elf_dir)
    os.makedirs(elf_dir, exist_ok=True)
    errors: List[str] = []
    dynamic: List[Dict[str, Any]] = []
    resolved: List[Dict[str, Any]] = []
    missing: List[Dict[str, Any]] = []
    parsed = parse_plan(plan_text)
    tokens = plan_elf_tokens(plan_text, parsed)

    if compiled:
        if compiled.get("elem_configs"):
            try:
                import xmnpu_graph_compiler as GC
                r = GC.write_elem_elf(compiled, elf_dir)
                if r:
                    p, data = r
                    dynamic.append({"kind": "elem", "file": os.path.basename(p),
                                    "bytes": len(data), "sha256": sha256_bytes(data)})
            except Exception as exc:
                errors.append("write_elem_elf failed: %s: %s" % (type(exc).__name__, exc))
        if compiled.get("phase_elf") or compiled.get("phase_configs"):
            try:
                import xmnpu_phase as PH
                r = PH.write_phase_elf(compiled, elf_dir)
                if r:
                    p, data = r
                    dynamic.append({"kind": "phase", "file": os.path.basename(p),
                                    "bytes": len(data), "sha256": sha256_bytes(data)})
            except Exception as exc:
                errors.append("write_phase_elf failed: %s: %s" % (type(exc).__name__, exc))
        if compiled.get("tile_funcs"):
            try:
                import xmnpu_tileir_ops as TO
                r = TO.write_tile_elf(compiled, elf_dir)
                if r:
                    p, data = r
                    dynamic.append({"kind": "tile", "file": os.path.basename(p),
                                    "bytes": len(data), "sha256": sha256_bytes(data)})
            except Exception as exc:
                errors.append("write_tile_elf failed: %s: %s" % (type(exc).__name__, exc))

    for token in tokens:
        try:
            rel = _safe_elf_token(token)
        except XmnpuError as exc:
            errors.append(exc.message)
            missing.append({"token": token, "reason": "unsafe_token", "candidates": []})
            continue
        base = os.path.basename(rel)
        dst = os.path.join(elf_dir, *rel.split("/"))
        if os.path.isfile(dst) and os.path.getsize(dst) > 0:
            data = open(dst, "rb").read()
            resolved.append({"token": token, "file": rel, "source": "compiled_dynamic",
                             "bytes": len(data), "sha256": sha256_bytes(data)})
            continue
        dyn_base = os.path.join(elf_dir, base)
        if rel != base and os.path.isfile(dyn_base) and os.path.getsize(dyn_base) > 0:
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copyfile(dyn_base, dst)
            data = open(dst, "rb").read()
            resolved.append({"token": token, "file": rel, "source": "compiled_dynamic",
                             "bytes": len(data), "sha256": sha256_bytes(data)})
            continue
        cands = [p for p in _static_elf_candidates(base, art, stock) if os.path.isfile(p)]
        if not cands:
            missing.append({"token": token, "reason": "not_found", "candidates": []})
            continue
        src = cands[0]
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(src, dst)
        data = open(dst, "rb").read()
        entry = {"token": token, "file": rel, "source": src, "bytes": len(data),
                 "sha256": sha256_bytes(data)}
        if len(cands) > 1:
            shas = set()
            for c in cands:
                try:
                    shas.add(sha256_bytes(open(c, "rb").read()))
                except OSError:
                    pass
            if len(shas) > 1:
                entry["ambiguous_candidates"] = cands
        resolved.append(entry)

    return {"dir": "elfs", "referenced": tokens, "resolved": resolved,
            "dynamic": dynamic, "missing": missing, "errors": errors}


# --------------------------------------------------------------------- guard preflight
def run_preflight(plan_path: str, elf_dir: Optional[str] = None,
                  full_json_path: Optional[str] = None, *,
                  strict: bool = True, allow_waiver: bool = True,
                  fail_on_warn: bool = False) -> Dict[str, Any]:
    """Run xmnpu_preflight (by default strict + waivers allowed) and summarize."""
    try:
        import xmnpu_preflight as PF
    except Exception as exc:
        return {"ran": False, "tool": "xmnpu_preflight", "ok": False,
                "error": "%s: %s" % (type(exc).__name__, exc)}
    paths: List[str] = [plan_path]
    if elf_dir and os.path.isdir(elf_dir):
        for dirpath, dirnames, filenames in os.walk(elf_dir):
            dirnames.sort()
            for fn in sorted(filenames):
                if fn.endswith(".elf"):
                    paths.append(os.path.join(dirpath, fn))
    t0 = time.perf_counter()
    try:
        res = PF.preflight(paths, strict=strict, allow_waiver=allow_waiver,
                           elf_root=elf_dir, fail_on_warn=fail_on_warn)
    except Exception as exc:
        return {"ran": True, "tool": "xmnpu_preflight", "ok": False,
                "error": "%s: %s" % (type(exc).__name__, exc)}
    elapsed = time.perf_counter() - t0
    full = res.to_dict(show_info=False)
    if full_json_path:
        _write_json(full_json_path, full)

    def _brief(f: Dict[str, Any]) -> Dict[str, Any]:
        keys = ("severity", "code", "message", "target", "path", "line", "kernel",
                "count", "waived", "origin", "elf")
        return {k: _json_safe(f[k]) for k in keys if k in f}

    counts = res.counts()
    ok = bool(res.ok) and int(counts.get("errors", 0)) == 0 \
        and int(counts.get("missing_unwaived", 0)) == 0
    return {
        "ran": True, "tool": "xmnpu_preflight", "ok": ok,
        "strict": bool(res.strict), "allow_waiver": bool(res.allow_waiver),
        "fail_on_warn": bool(res.fail_on_warn),
        "counts": _json_safe(counts),
        "error_codes": _json_safe(res.codes("ERROR")),
        "warning_codes": _json_safe(res.codes("WARN")),
        "errors": [_brief(f) for f in res.errors[:20]],
        "warnings": [_brief(f) for f in res.warnings[:10]],
        "missing": [_brief(m) for m in res.missing[:20]],
        "missing_count": len(res.missing),
        "errors_total": len(res.errors),
        "warnings_total": len(res.warnings),
        "elapsed_s": round(elapsed, 4),
        "full_report": "preflight.json" if full_json_path else None,
    }


# --------------------------------------------------------------------- IO descriptors
def _payload_bytes_for_phys(phys_shape: Sequence[int], dtype: str) -> int:
    n = 1
    for v in phys_shape:
        n *= int(v)
    return n * _DTYPE_BYTES.get(str(dtype), 2)


def _io_descriptors(io_layout: Optional[Dict[str, Any]],
                    legacy_ir: Optional[Dict[str, Any]],
                    plan_buffers: Dict[str, Dict[str, Any]]
                    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[str]]:
    """Return (inputs, outputs, notes). Fall back to legacy_ir for P0 results."""
    inputs: List[Dict[str, Any]] = []
    outputs: List[Dict[str, Any]] = []
    notes: List[str] = []
    if isinstance(io_layout, dict) and io_layout.get("inputs") is not None:
        for name, ent in io_layout.get("inputs", {}).items():
            ent = dict(ent)
            buf = ent.get("buffer")
            if buf not in plan_buffers:
                raise _e_bundle("io_layout input %r references buffer %r missing from plan"
                                % (name, buf))
            phys = list(ent.get("physical_shape") or ent.get("logical_shape") or [])
            dtype = ent.get("dtype", "f16")
            payload = _payload_bytes_for_phys(phys, dtype)
            size = int(plan_buffers[buf]["size"])
            if payload > size:
                raise _e_bundle("io_layout input %r payload %d B > plan buffer %r size %d B"
                                % (name, payload, buf, size))
            fname = _file_name_for(name)
            entry = dict(ent)
            entry.update({
                "name": name, "buffer": buf, "dtype": dtype,
                "payload_bytes": payload, "buffer_size": size,
                "file": "inputs/%s.bin" % fname,
                "hex_file": "hex/%s.hex" % fname,
                "in_file_arg": "--in-file %s:%s" % (buf, "inputs/%s.bin" % fname),
            })
            inputs.append(entry)
        for name, ent in io_layout.get("outputs", {}).items():
            ent = dict(ent)
            buf = ent.get("buffer")
            if buf not in plan_buffers:
                raise _e_bundle("io_layout output %r references buffer %r missing from plan"
                                % (name, buf))
            phys = list(ent.get("physical_shape") or ent.get("logical_shape") or [])
            dtype = ent.get("dtype", "f16")
            payload = _payload_bytes_for_phys(phys, dtype)
            size = int(plan_buffers[buf]["size"])
            if payload > size:
                raise _e_bundle("io_layout output %r payload %d B > plan buffer %r size %d B"
                                % (name, payload, buf, size))
            fname = _file_name_for(name)
            entry = dict(ent)
            entry.update({
                "name": name, "buffer": buf, "dtype": dtype,
                "payload_bytes": payload, "buffer_size": size,
                "file": "outputs/%s.bin" % fname,
                "out_file_arg": "--out-file %s:%s" % (buf, "outputs/%s.bin" % fname),
            })
            outputs.append(entry)
        return inputs, outputs, notes

    # P0 legacy path: no io_layout; describe raw buffers only.
    notes.append("io_layout unavailable (P0 legacy path): inputs/outputs are raw buffer descriptors")
    for it in (legacy_ir or {}).get("inputs", []):
        name = it.get("name")
        if it.get("init") != "in":
            continue
        buf = name
        if buf not in plan_buffers:
            continue
        fname = _file_name_for(buf)
        size = int(plan_buffers[buf]["size"])
        inputs.append({
            "name": name, "buffer": buf, "dtype": "raw", "file": "inputs/%s.bin" % fname,
            "hex_file": "hex/%s.hex" % fname, "payload_bytes": int(it.get("bytes", size)),
            "buffer_size": size,
            "in_file_arg": "--in-file %s:%s" % (buf, "inputs/%s.bin" % fname),
        })
    for i, out in enumerate((legacy_ir or {}).get("outputs", [])):
        if out not in plan_buffers:
            continue
        fname = _file_name_for(str(out))
        outputs.append({
            "name": str(out), "buffer": out, "dtype": "raw",
            "file": "outputs/out_%d_%s.bin" % (i, fname),
            "buffer_size": int(plan_buffers[out]["size"]),
            "out_file_arg": "--out-file %s:%s" % (out, "outputs/out_%d_%s.bin" % (i, fname)),
        })
    return inputs, outputs, notes


# --------------------------------------------------------------------- main exporter
def _unpack_result(result: Any) -> Dict[str, Any]:
    if isinstance(result, dict):
        d = dict(result)
        report = d.get("report") or {}
    else:
        report = getattr(result, "report", None) or {}
        d = {
            "model": getattr(result, "model", None),
            "status": getattr(result, "status", None),
            "precision": getattr(result, "precision", None),
            "compiled": getattr(result, "compiled", None),
            "legacy_ir": getattr(result, "legacy_ir", None),
            "io_layout": getattr(result, "io_layout", None),
            "plan_path": getattr(result, "plan_path", None),
            "plan_bytes": getattr(result, "plan_bytes", 0),
            "out_dir": getattr(result, "out_dir", None),
            "report": report,
        }
    if d.get("io_layout") is None and isinstance(report, dict):
        d["io_layout"] = report.get("io_layout")
    return d


def export_runtime_bundle(
    result: Any,
    out_dir: str,
    *,
    preflight: bool = True,
    strict: bool = True,
    strict_preflight: bool = True,
    allow_waiver: bool = True,
    fail_on_warn: bool = False,
    artifacts_dir: Optional[str] = None,
    stock_kernels_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Export a self-contained runtime bundle for a compiled result.

    Parameters
    ----------
    result : CompileResult | dict
        Must have ``status == "ok"`` (not ``analyze_only``) and a compiled dict with
        ``plan`` text.  Reads ``compiled``, ``legacy_ir``, ``io_layout``.
    out_dir : str
        Bundle directory (created).  Existing ``consts/`` and ``elfs/`` subdirs are
        cleared; other user files in out_dir are left alone.
    preflight : bool
        Run ``xmnpu_preflight`` (strict, allow_waiver=True) and embed summary in
        ``manifest.json`` + full report in ``preflight.json``.
    strict : bool
        If True (default), raise ``XmnpuError(E_BUNDLE)`` after writing when the
        bundle is incomplete (unbound ``in`` buffer, missing ELF, failed preflight).
        Set False to always return the manifest (inspect ``manifest["ok"]``).
    strict_preflight : bool
        Only controls whether a failed preflight raises (with strict True);
        ELF/missing-buffer problems always raise under strict=True.

    Returns
    -------
    dict : manifest (also written to ``<out_dir>/manifest.json``).
    """
    d = _unpack_result(result)
    status = d.get("status")
    if status != "ok":
        raise _e_bundle("cannot export runtime bundle: compile status is %r (need 'ok')"
                        % (status,),
                        hint="run compile_model(..., analyze_only=False) until status == 'ok'")
    compiled = d.get("compiled")
    if not isinstance(compiled, dict) or not isinstance(compiled.get("plan"), str):
        raise _e_bundle("cannot export runtime bundle: compiled plan text is missing",
                        hint="use compile_model(..., emit_plan=True) / lowering p1")
    legacy_ir = d.get("legacy_ir") if isinstance(d.get("legacy_ir"), dict) else None
    io_layout = d.get("io_layout") if isinstance(d.get("io_layout"), dict) else None
    plan_text = compiled["plan"]
    parsed = parse_plan(plan_text)
    if parsed["errors"]:
        raise _e_bundle("plan parse errors: %s" % "; ".join(parsed["errors"][:5]))
    plan_buffers = parsed["buffers"]
    if not plan_buffers:
        raise _e_bundle("cannot export runtime bundle: plan has no buf lines")

    out_dir = os.path.abspath(os.fspath(out_dir))
    os.makedirs(out_dir, exist_ok=True)
    consts_dir = os.path.join(out_dir, "consts")
    elfs_dir = os.path.join(out_dir, "elfs")
    _reset_subdir(consts_dir, out_dir)
    _reset_subdir(elfs_dir, out_dir)

    # ---- plan
    plan_path = os.path.join(out_dir, "plan.xkg")
    with open(plan_path, "w", encoding="utf-8") as fh:
        fh.write(plan_text)
    plan_sha = sha256_bytes(plan_text.encode("utf-8"))

    # ---- io descriptors
    inputs, outputs, notes = _io_descriptors(io_layout, legacy_ir, plan_buffers)
    if io_layout is not None:
        _write_json(os.path.join(out_dir, "io_layout.json"), io_layout)

    # ---- constants: every non-input plan "in" buffer must have a compiled hex init
    input_buffers = {str(e["buffer"]) for e in inputs}
    compiled_bufs = compiled.get("bufs") or {}
    consts: List[Dict[str, Any]] = []
    unbound_in: List[str] = []
    const_errors: List[str] = []
    for name in sorted(plan_buffers):
        b = plan_buffers[name]
        if b.get("init") != "in" or name in input_buffers:
            continue
        try:
            _safe_name(name, "constant buffer")
        except XmnpuError as exc:
            unbound_in.append(name)
            const_errors.append(exc.message)
            continue
        cb = compiled_bufs.get(name) if isinstance(compiled_bufs, dict) else None
        init = cb.get("init") if isinstance(cb, dict) else None
        if not isinstance(init, str) or not init.startswith("hex:"):
            unbound_in.append(name)
            continue
        try:
            raw = bytes.fromhex(init[4:])
        except ValueError as exc:
            unbound_in.append(name)
            const_errors.append("plan buffer %r has malformed compiled hex init: %s" % (name, exc))
            continue
        size = int(b["size"])
        if len(raw) > size:
            unbound_in.append(name)
            const_errors.append("plan buffer %r compiled hex init is %d B, exceeds plan buffer "
                                "size %d B" % (name, len(raw), size))
            continue
        padded = raw + b"\x00" * (size - len(raw))
        rel = "consts/%s.bin" % name
        with open(os.path.join(out_dir, "consts", "%s.bin" % name), "wb") as fh:
            fh.write(padded)
        consts.append({
            "name": name, "buffer": name, "file": rel, "source": "compiled.hex",
            "payload_bytes": len(raw), "buffer_size": size, "padded_bytes": len(padded),
            "sha256": sha256_bytes(padded), "payload_sha256": sha256_bytes(raw),
            "in_file_arg": "--in-file %s:%s" % (name, rel),
        })
    # sanity: model input buffers must actually exist in the plan
    for e in inputs:
        if e["buffer"] not in plan_buffers:
            raise _e_bundle("input %r buffer %r missing from plan buffers"
                            % (e["name"], e["buffer"]))
        if plan_buffers[e["buffer"]].get("init") != "in":
            raise _e_bundle("input %r buffer %r is not an 'in' plan buffer (init=%r)"
                            % (e["name"], e["buffer"], plan_buffers[e["buffer"]].get("init")))
    stray_consts = [c["buffer"] for c in consts if c["buffer"] in input_buffers]
    if stray_consts:  # defensive
        raise _e_bundle("internal error: constant list overlaps inputs: %r" % (stray_consts,))

    # ---- ELFs
    elf_info = materialize_elfs(plan_text, compiled, elfs_dir,
                                artifacts_dir=artifacts_dir,
                                stock_kernels_dir=stock_kernels_dir)

    # ---- guard preflight
    guard: Dict[str, Any] = {"ran": False, "ok": not preflight}
    if preflight:
        guard = run_preflight(plan_path, elfs_dir,
                              full_json_path=os.path.join(out_dir, "preflight.json"),
                              strict=True, allow_waiver=allow_waiver,
                              fail_on_warn=fail_on_warn)

    lock_issues: List[str] = []
    if unbound_in:
        lock_issues.append("unbound in-buffer(s): %s" % ", ".join(unbound_in))
    if const_errors:
        lock_issues.extend(const_errors)
    if elf_info.get("missing"):
        lock_issues.append("missing ELF(s): %s"
                           % ", ".join(m["token"] for m in elf_info["missing"]))
    if elf_info.get("errors"):
        lock_issues.extend(elf_info["errors"])
    guard_ok = bool(guard.get("ok")) if preflight else True
    bundle_ok = (not lock_issues) and guard_ok

    runner_args_consts: List[str] = []
    for c in consts:
        runner_args_consts.extend(["--in-file", "%s:%s" % (c["buffer"], c["file"])])

    manifest: Dict[str, Any] = {
        "schema": SCHEMA,
        "tool": "xmnpu_compile",
        "version": TOOL_VERSION,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": d.get("model"),
        "status": status,
        "precision": d.get("precision"),
        "tile_backend": (d.get("report") or {}).get("tile_backend", "off"),
        "tile_elf": None,
        "ok": bool(bundle_ok),
        "issues": lock_issues,
        "plan": {"path": "plan.xkg", "bytes": len(plan_text.encode("utf-8")),
                 "sha256": plan_sha},
        "io_layout_present": io_layout is not None,
        "io_layout": io_layout,
        "io_layout_file": "io_layout.json" if io_layout is not None else None,
        "inputs": inputs,
        "outputs": outputs,
        "consts": consts,
        "unbound_in_buffers": unbound_in,
        "const_errors": const_errors,
        "runner_args_consts": runner_args_consts,
        "elfs": elf_info,
        "guard": guard,
        "notes": notes,
    }
    tile_name = compiled.get("tile_elf") if compiled else None
    if tile_name:
        tile_entry = next((e for e in elf_info.get("resolved", [])
                           if e.get("file") == tile_name), None)
        manifest["tile_elf"] = {
            "name": tile_name,
            "file": tile_name,
            "path": os.path.join("elfs", tile_name),
            "bytes": tile_entry.get("bytes") if tile_entry else None,
            "sha256": tile_entry.get("sha256") if tile_entry else None,
        }
    manifest_path = os.path.join(out_dir, "manifest.json")
    _write_json(manifest_path, manifest)

    if strict and not bundle_ok:
        hint = ("inspect %s / %s" % (manifest_path,
                                    "preflight.json" if preflight else "plan.xkg"))
        exc = _e_bundle("runtime bundle is not runnable: %s"
                        % ("; ".join(lock_issues) if lock_issues else "guard preflight failed"),
                        hint=hint)
        exc.bundle_manifest = manifest
        exc.bundle_dir = out_dir
        raise exc
    if strict and preflight and not guard_ok:
        exc = _e_bundle("guard preflight failed for runtime bundle", hint=manifest_path)
        exc.bundle_manifest = manifest
        exc.bundle_dir = out_dir
        raise exc
    return manifest


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Export a runtime bundle for a compiled ONNX model")
    ap.add_argument("model", help="input .onnx model path")
    ap.add_argument("--out", required=True, help="bundle output directory")
    ap.add_argument("--shape", action="append", default=[])
    ap.add_argument("--default-batch", type=int, default=None)
    ap.add_argument("--shape-dims", action="append", default=[])
    ap.add_argument("--precision", default="f16", choices=("f16", "auto"))
    ap.add_argument("--lowering", default="auto", choices=("auto", "p1", "p0"))
    ap.add_argument("--tile-backend", default="off", choices=("off", "tileir"),
                    help="P2 tile backend (tileir requires --lowering p1)")
    ap.add_argument("--no-preflight", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    import xmnpu_compile as XC
    try:
        res = XC.compile_model(args.model, shape=args.shape or None,
                               default_batch=args.default_batch,
                               default_dims=args.shape_dims or None,
                               precision=args.precision, lowering=args.lowering,
                               out_dir=args.out, emit_ir=False, emit_plan=False,
                               tile_backend=args.tile_backend)
        manifest = export_runtime_bundle(res, args.out, preflight=not args.no_preflight)
    except XmnpuError as exc:
        print(exc.format(), file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(manifest, indent=2, ensure_ascii=False))
    else:
        print("[bundle] ok=%s dir=%s plan=%s consts=%d elfs=%d inputs=%d outputs=%d guard=%s"
              % (manifest["ok"], args.out, manifest["plan"]["sha256"][:12],
                 len(manifest["consts"]), len(manifest["elfs"]["resolved"]),
                 len(manifest["inputs"]), len(manifest["outputs"]),
                 manifest["guard"].get("ok")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
