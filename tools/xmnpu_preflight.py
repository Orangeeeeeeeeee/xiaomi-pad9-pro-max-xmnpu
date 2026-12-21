#!/usr/bin/env python3
"""xmnpu_preflight.py -- strict pre-device static gate for xmnpu plan/ELF sets.

P1-GUARD (task-43).  Thin orchestration/aggregation layer on top of
``xmnpu_guard`` (P0-GUARD): it takes a set of plan / ELF files (or
directories), validates every target with the guard, resolves and lists
*all* ELF references made by plans, reports missing references, and
returns one pass/fail decision plus JSON.

Safety policy
-------------
* No device access of any kind (pure host, stdlib only).
* By default ``allow_waiver=False``: guard's SHA-256 baseline exemptions
  are disabled, so every policy finding is an ERROR.
* ``allow_waiver=True`` / ``--allow-waiver`` enables the guard's pinned
  SHA-256 baseline exemptions.  Only byte-identical stock artifacts can be
  waived; any new/edited ELF or a new plan has no waiver and is checked
  strictly.  Hard hazards are never waivable.
* Fatal pre-device condition: any unwaived ERROR (or unwaived missing ELF
  reference), any unreadable/missing input path, or any unwaived WARN when
  ``fail_on_warn=True``.  Waived findings are listed (and counted) but do
  not fail the gate.  ``missing`` always lists every unresolved reference
  together with its ``waived`` flag.

Python API
----------
    from xmnpu_preflight import preflight
    res = preflight([plan_path], allow_waiver=True, strict=True,
                    elf_root=None, fail_on_warn=False)
    if not res.ok:
        ...
    res.to_dict()   # JSON-serialisable aggregated report
    res.text()      # human-readable summary

    res.ok          bool
    res.errors      list of unwaived ERROR dicts (targets' plans/ELFs)
    res.warnings    list of unwaived WARN dicts
    res.missing     list of unresolved ELF refs {plan,line,node,elf,kernel,
                    reason,waived}
    res.plans       per-plan dicts (with resolved elf_refs)
    res.elfs        per-ELF dicts (requested and/or referenced)
    res.counts      summary counters

CLI
---
    tools/mlvenv/bin/python tools/xmnpu_preflight.py PLAN [PLAN_OR_ELF ...]
        [--allow-waiver] [--lax] [--elf-root DIR] [--fail-on-warn]
        [--json] [--json-out FILE] [--summary] [--show-info]

Exit codes: 0 = PASS, 1 = FAIL, 2 = CLI usage error.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import xmnpu_guard as guard

VERSION = "1.0"
EXIT_PASS = 0
EXIT_FAIL = 1
EXIT_USAGE = 2

ELF_EXTS = (".elf", ".mida")
PLAN_EXTS = (".plan", ".xkg")
MISSING_PLAN_CODES = ("PLAN_ELF_UNRESOLVED", "PLAN_KERNEL_MISSING")

_REPO_ROOT = os.path.dirname(_HERE)
# Exact name aliases used by stock device scripts / e2e materialization
# (e.g. convSplitHW.elf is pushed as the conv_16x16... image).  The resolved
# file is still fully validated; for policy waivers its sha256 must match a
# pinned baseline digest.  Pass elf_aliases={} to preflight() to disable.
PINNED_ELF_ALIASES: Dict[str, str] = {
    k: os.path.join(_REPO_ROOT, v) for k, v in guard.KNOWN_ELF_ALIASES.items()
}


def _abs(path: str) -> str:
    return os.path.abspath(os.path.expanduser(path))


def _sha256(path: str) -> Optional[str]:
    try:
        import hashlib
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def _input_kind(path: str) -> str:
    low = path.lower()
    if low.endswith(ELF_EXTS):
        return "elf"
    if low.endswith(PLAN_EXTS):
        return "plan"
    try:
        with open(path, "rb") as fh:
            if fh.read(4) == b"\x7fELF":
                return "elf"
    except OSError:
        pass
    return "plan"


def _expand_paths(paths: Sequence[str]) -> Tuple[List[Tuple[str, str]], List[str]]:
    """Return ([(path, kind)], [missing_input_paths]) preserving input order."""
    expanded: List[Tuple[str, str]] = []
    bad: List[str] = []
    for raw in paths:
        p = os.fspath(raw)
        if os.path.isdir(p):
            found: List[str] = []
            for dirpath, dirnames, filenames in os.walk(p):
                dirnames.sort()
                for fn in sorted(filenames):
                    if fn.lower().endswith(ELF_EXTS + PLAN_EXTS):
                        found.append(os.path.join(dirpath, fn))
            for fp in found:
                expanded.append((fp, _input_kind(fp)))
        elif os.path.isfile(p):
            expanded.append((p, _input_kind(p)))
        else:
            bad.append(p)
    # de-duplicate by absolute path, keep first spelling/order
    out: List[Tuple[str, str]] = []
    seen: Set[str] = set()
    for p, kind in expanded:
        ap = _abs(p)
        if ap in seen:
            continue
        seen.add(ap)
        out.append((p, kind))
    return out, bad


def _finding_dict(origin: str, target: str, f: guard.Finding) -> Dict[str, Any]:
    d = f.to_dict()
    d["origin"] = origin
    d["target"] = target
    d["path_abs"] = _abs(f.path) if f.path else _abs(target)
    return d


def _report_counts(rep: guard.Report) -> Dict[str, Any]:
    errs = rep.errors
    unwaived_warn = [f for f in rep.warnings if not f.waived]
    waived_warns = [f for f in rep.warnings if f.waived]
    return {
        "ok": rep.ok,
        "strict": rep.strict,
        "errors": sum(f.count for f in errs),
        "unwaived_errors": len(errs),
        "warnings": sum(f.count for f in rep.warnings),
        "unwaived_warnings": len(unwaived_warn),
        "waived_warnings": len(waived_warns),
        "waived": rep.waived_count,
        "waiver_reason": rep.waiver_reason,
        "waivers": rep.waivers,
        "codes": rep.codes(),
        "findings": [f.to_dict() for f in rep.findings if f.severity != "INFO"],
        "info": [f.to_dict() for f in rep.infos],
    }


def _extract_plan_nodes(plan_path: str) -> List[Tuple[int, str, str, str]]:
    """Extract (line_no, node_id, elf_token, kernel) from node lines."""
    try:
        with open(plan_path, "rb") as fh:
            text = fh.read().decode("utf-8", errors="replace")
    except OSError:
        return []
    out: List[Tuple[int, str, str, str]] = []
    for ln, raw in enumerate(text.splitlines(), 1):
        s = raw.split("#", 1)[0].strip()
        if not s:
            continue
        toks = s.split()
        if toks[0] == "node" and len(toks) >= 4:
            out.append((ln, toks[1], toks[2], toks[3]))
    return out


def _resolve_ref(plan_path: str, elf_tok: str, kernel: str,
                 elf_root: Optional[str], strict: bool,
                 elf_aliases: Optional[Dict[str, str]] = None
                 ) -> Tuple[Optional[str], Optional[str]]:
    # Reuse the guard's exact resolution semantics (plan dir, elf_root,
    # artifacts index, kernel filter, nearest-path tie break).
    tmp = guard.Report(plan_path, "plan", strict)
    try:
        return guard._resolve_elf_for_node(
            elf_tok, kernel, plan_path, elf_root, tmp,
            elf_aliases=elf_aliases)
    except Exception:
        return None, "not_found"


def _missing_reason_code(reason: str) -> str:
    return ("PLAN_KERNEL_MISSING" if reason == "kernel_missing"
            else "PLAN_ELF_UNRESOLVED")


@dataclass
class PreflightResult:
    ok: bool = False
    strict: bool = True
    allow_waiver: bool = False
    fail_on_warn: bool = False
    elf_root: Optional[str] = None
    targets: List[Dict[str, str]] = field(default_factory=list)
    plans: List[Dict[str, Any]] = field(default_factory=list)
    elfs: List[Dict[str, Any]] = field(default_factory=list)
    missing: List[Dict[str, Any]] = field(default_factory=list)
    errors: List[Dict[str, Any]] = field(default_factory=list)
    warnings: List[Dict[str, Any]] = field(default_factory=list)
    path_errors: List[str] = field(default_factory=list)
    reports: List[guard.Report] = field(default_factory=list)
    elapsed_s: float = 0.0
    warning: str = ""

    # -- counters ---------------------------------------------------------
    def counts(self) -> Dict[str, int]:
        return {
            "targets": len(self.targets),
            "plans": len(self.plans),
            "elfs": len(self.elfs),
            "missing": len(self.missing),
            "missing_unwaived": sum(1 for m in self.missing if not m["waived"]),
            "errors": len(self.errors),
            "warnings": len(self.warnings),
            "waived": sum(int(p.get("waived", 0)) for p in self.plans)
            + sum(int(e.get("waived", 0)) for e in self.elfs
                  if e.get("requested")),
        }

    def codes(self, severity: str = "ERROR") -> Dict[str, int]:
        src = self.errors if severity == "ERROR" else self.warnings
        out: Dict[str, int] = {}
        for f in src:
            c = f["code"]
            out[c] = out.get(c, 0) + int(f.get("count", 1))
        return out

    def to_dict(self, show_info: bool = False,
                include_findings: bool = True) -> Dict[str, Any]:
        def maybe(d: Dict[str, Any]) -> Dict[str, Any]:
            o = dict(d)
            if not include_findings:
                o.pop("findings", None)
                o.pop("info", None)
            elif not show_info:
                o.pop("info", None)
            return o
        return {
            "tool": "xmnpu_preflight",
            "version": VERSION,
            "ok": self.ok,
            "strict": self.strict,
            "allow_waiver": self.allow_waiver,
            "fail_on_warn": self.fail_on_warn,
            "elf_root": self.elf_root,
            "counts": self.counts(),
            "error_codes": self.codes("ERROR"),
            "warning_codes": self.codes("WARN"),
            "errors": self.errors,
            "warnings": self.warnings,
            "missing": self.missing,
            "plans": [maybe(p) for p in self.plans],
            "elfs": [maybe(e) for e in self.elfs],
            "path_errors": list(self.path_errors),
            "elapsed_s": round(self.elapsed_s, 4),
        }

    # -- text -------------------------------------------------------------
    def text(self, show_info: bool = False, summary: bool = False,
             max_findings: int = 30) -> str:
        c = self.counts()
        lines: List[str] = []
        lines.append(
            "== XNPU PREFLIGHT: %s (strict=%s, allow_waiver=%s, "
            "fail_on_warn=%s) ==" % (
                "PASS" if self.ok else "FAIL", self.strict,
                self.allow_waiver, self.fail_on_warn))
        lines.append(
            "targets=%d (plans=%d elfs=%d) unwaived_errors=%d "
            "unwaived_warnings=%d waived=%d missing=%d (unwaived=%d)" % (
                c["targets"], c["plans"], c["elfs"], c["errors"],
                c["warnings"], c["waived"], c["missing"],
                c["missing_unwaived"]))
        for pe in self.path_errors:
            lines.append("  INPUT ERROR: %s" % pe)
        for p in self.plans:
            lines.append(
                "  [PLAN] %s  sha=%s  %s  errors=%d warnings=%d(u=%d) "
                "waived=%d elf_refs=%d missing=%d" % (
                    p["target"], (p.get("sha256") or "-")[:16],
                    "PASS" if p.get("ok") else "FAIL",
                    p.get("unwaived_errors", 0),
                    p.get("warnings", 0), p.get("unwaived_warnings", 0),
                    p.get("waived", 0), len(p.get("elf_refs", [])),
                    len(p.get("missing", []))))
            if p.get("waiver_reason"):
                lines.append("      waiver: %s" % p["waiver_reason"])
            if not summary:
                for r in p.get("elf_refs", []):
                    status = r["status"]
                    if r.get("resolved"):
                        status += " sha=%s" % (r.get("sha256") or "-")[:12]
                    lines.append(
                        "      ref node=%s line=%d elf=%s kernel=%s -> %s [%s]"
                        % (r["node"], r["line"], r["elf"], r["kernel"],
                           r.get("resolved") or "-", status))
                for m in p.get("missing", []):
                    lines.append(
                        "      MISSING node=%s line=%d elf=%s kernel=%s "
                        "reason=%s waivable_waived=%s" % (
                            m["node"], m["line"], m["elf"], m["kernel"],
                            m["reason"], m["waived"]))
        for e in self.elfs:
            lines.append(
                "  [ELF]  %s  sha=%s  %s  errors=%d warnings=%d(u=%d) "
                "waived=%d requested=%s refs=%d" % (
                    e["path"], (e.get("sha256") or "-")[:16],
                    "PASS" if e.get("ok") else "FAIL",
                    e.get("unwaived_errors", 0), e.get("warnings", 0),
                    e.get("unwaived_warnings", 0), e.get("waived", 0),
                    e.get("requested"), len(e.get("referenced_by", []))))
            if e.get("waiver_reason") and not summary:
                lines.append("      waiver: %s" % e["waiver_reason"])
        if self.missing and not summary:
            lines.append("  Missing ELF references: %d (unwaived %d)" % (
                len(self.missing),
                sum(1 for m in self.missing if not m["waived"])))
        if self.errors:
            lines.append("  Unwaived ERROR codes: %s" % ", ".join(
                "%s x%d" % kv for kv in sorted(self.codes("ERROR").items())))
            if not summary:
                for f in self.errors[:max_findings]:
                    loc = f.get("path") or f.get("target") or ""
                    if f.get("line") is not None:
                        loc += ":%d" % f["line"]
                    if f.get("kernel"):
                        loc += " kernel=%s" % f["kernel"]
                    lines.append("    ERROR %s %s: %s" % (
                        f["code"], loc, f["message"]))
                if len(self.errors) > max_findings:
                    lines.append("    ... %d more ERROR findings (use --json)"
                                 % (len(self.errors) - max_findings))
        if self.warnings:
            lines.append("  Unwaived WARN codes: %s" % ", ".join(
                "%s x%d" % kv for kv in sorted(self.codes("WARN").items())))
            if not summary:
                for f in self.warnings[:max_findings]:
                    loc = f.get("path") or f.get("target") or ""
                    if f.get("line") is not None:
                        loc += ":%d" % f["line"]
                    if f.get("kernel"):
                        loc += " kernel=%s" % f["kernel"]
                    lines.append("    WARN %s %s: %s" % (
                        f["code"], loc, f["message"]))
                if len(self.warnings) > max_findings:
                    lines.append("    ... %d more WARN findings (use --json)"
                                 % (len(self.warnings) - max_findings))
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.text()


def preflight(paths: Sequence[str], *, allow_waiver: bool = False,
              strict: bool = True, elf_root: Optional[str] = None,
              fail_on_warn: bool = False,
              show_info: bool = False,
              elf_aliases: Optional[Dict[str, str]] = None,
              template_policy: bool = False) -> PreflightResult:
    """Run the strict pre-device gate over plan/ELF files or directories.

    Returns a :class:`PreflightResult`; never raises for bad inputs.
    ``elf_aliases=None`` enables the pinned stock aliases in
    ``PINNED_ELF_ALIASES`` (exact mapping, never a wildcard); pass ``{}`` to
    disable.
    """
    t0 = time.time()
    if isinstance(paths, (str, bytes, os.PathLike)):
        paths = [os.fspath(paths)]  # type: ignore[list-item]
    path_list = [os.fspath(p) for p in paths]
    res = PreflightResult(strict=bool(strict), allow_waiver=bool(allow_waiver),
                          fail_on_warn=bool(fail_on_warn),
                          elf_root=_abs(elf_root) if elf_root else None)
    aliases = dict(PINNED_ELF_ALIASES if elf_aliases is None
                   else elf_aliases)

    expanded, bad_inputs = _expand_paths(path_list)
    res.path_errors.extend("input path not found: %s" % p for p in bad_inputs)
    if not expanded and not bad_inputs:
        res.path_errors.append(
            "no plan/ELF targets found in: %s" % ", ".join(path_list))

    # accumulate reports; elf entries keyed by abs path
    elf_entries: Dict[str, Dict[str, Any]] = {}
    elf_reports: Dict[str, guard.Report] = {}
    plan_reports: List[Tuple[str, guard.Report]] = []
    direct_elf_abs: Set[str] = set()
    target_reports: List[Tuple[str, str, guard.Report]] = []  # (origin, target, rep)
    plan_entries: List[Dict[str, Any]] = []

    def ensure_elf(abs_path: str, requested: bool,
                   ref: Optional[Dict[str, Any]] = None) -> guard.Report:
        rep = elf_reports.get(abs_path)
        if rep is None:
            rep = guard.validate_elf(abs_path, strict=strict,
                                     waiver=allow_waiver,
                                     template_policy=template_policy)
            elf_reports[abs_path] = rep
            entry = {
                "kind": "elf",
                "path": abs_path,
                "target": rep.target,
                "sha256": rep.sha256 or _sha256(abs_path),
                "requested": False,
                "referenced_by": [],
            }
            entry.update(_report_counts(rep))
            entry.pop("codes", None)
            entry["codes"] = rep.codes()
            elf_entries[abs_path] = entry
        entry = elf_entries[abs_path]
        if requested:
            entry["requested"] = True
            direct_elf_abs.add(abs_path)
        if ref is not None:
            entry["referenced_by"].append(ref)
        return rep

    # Validate in input order; plans and ELFs may be mixed.
    for p, kind in expanded:
        ap = _abs(p)
        res.targets.append({"path": ap, "kind": kind})
        if kind == "elf":
            rep = ensure_elf(ap, requested=True)
            target_reports.append(("elf", ap, rep))
            res.reports.append(rep)
            continue

        # ---- plan -------------------------------------------------------
        rep = guard.validate_plan(p, strict=strict, waiver=allow_waiver,
                                  elf_root=res.elf_root,
                                  elf_aliases=aliases,
                                  template_policy=template_policy)
        plan_reports.append((ap, rep))
        target_reports.append(("plan", ap, rep))
        res.reports.append(rep)
        plan_entry: Dict[str, Any] = {
            "kind": "plan",
            "target": ap,
            "path": ap,
            "sha256": rep.sha256 or _sha256(ap),
            "elf_refs": [],
            "missing": [],
        }
        plan_entry.update(_report_counts(rep))
        plan_entry.pop("codes", None)
        plan_entry["codes"] = rep.codes()
        plan_entry["target"] = ap
        # Resolve every node's (elf token, kernel) exactly as the guard did.
        local_missing: List[Dict[str, Any]] = []
        for ln, node_id, elf_tok, kernel in _extract_plan_nodes(p):
            resolved, failure = _resolve_ref(
                p, elf_tok, kernel, res.elf_root, strict, aliases)
            if resolved is None:
                code = _missing_reason_code(failure or "not_found")
                # waiver is plan-level in the guard: an unwaived ERROR of
                # this code for this plan means the ref was not waived.
                waived = bool(rep.waiver_reason) and any(
                    f.code == code and f.waived for f in rep.findings)
                m = {
                    "plan": ap, "line": ln, "node": node_id,
                    "elf": elf_tok, "kernel": kernel,
                    "reason": failure or "not_found",
                    "waived": waived,
                }
                local_missing.append(m)
                res.missing.append(m)
                plan_entry["missing"].append(m)
                plan_entry["elf_refs"].append({
                    "node": node_id, "line": ln, "elf": elf_tok,
                    "kernel": kernel, "resolved": None, "sha256": None,
                    "status": m["reason"], "waived": waived,
                })
                continue
            rap = _abs(resolved)
            erep = ensure_elf(
                rap, requested=False,
                ref={"plan": ap, "node": node_id, "line": ln,
                     "kernel": kernel})
            ref_entry = {
                "node": node_id, "line": ln, "elf": elf_tok,
                "kernel": kernel, "resolved": rap,
                "sha256": erep.sha256 or _sha256(rap),
                "status": "ok", "waived": False,
            }
            alias_src = aliases.get(elf_tok) or aliases.get(
                os.path.basename(elf_tok))
            if alias_src and _abs(alias_src) == rap:
                ref_entry["alias"] = True
                ref_entry["alias_of"] = os.path.basename(rap)
            plan_entry["elf_refs"].append(ref_entry)
        plan_entries.append(plan_entry)

    # ---- build top-level findings (unwaived only), de-duplicated ----------
    def _collect(items: Iterable[Tuple[str, str, guard.Report]]
                 ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        errs: List[Dict[str, Any]] = []
        warns: List[Dict[str, Any]] = []
        seen_e: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
        seen_w: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
        for origin, target, rep in items:
            for f in rep.findings:
                if f.severity == "INFO":
                    continue
                if f.severity == "WARN" and f.waived:
                    continue
                d = _finding_dict(origin, target, f)
                key = (d["code"], d["path_abs"], d.get("line"),
                       d.get("kernel") or "", d.get("addr") or "")
                if f.severity == "ERROR":
                    if key not in seen_e:
                        seen_e[key] = d
                        errs.append(d)
                else:
                    if key not in seen_w:
                        seen_w[key] = d
                        warns.append(d)
        return errs, warns

    # include plan reports, direct ELF reports, and referenced ELF reports
    all_items: List[Tuple[str, str, guard.Report]] = list(target_reports)
    for ap, entry in elf_entries.items():
        if ap in direct_elf_abs:
            continue  # already present as a direct target report
        all_items.append(("elf-ref", ap, elf_reports[ap]))
    errs, warns = _collect(all_items)

    # make sure every unwaived missing reference has at least one ERROR entry
    for m in res.missing:
        if m["waived"]:
            continue
        covered = any(
            e["path_abs"] == m["plan"]
            and e["code"] in MISSING_PLAN_CODES
            for e in errs)
        if not covered:
            e = {
                "origin": "plan", "target": m["plan"], "path": m["plan"],
                "path_abs": m["plan"], "line": m["line"],
                "code": "PREFLIGHT_MISSING_ELF",
                "severity": "ERROR",
                "message": "node %s references missing ELF %r "
                           "(kernel %s): %s" % (
                               m["node"], m["elf"], m["kernel"],
                               m["reason"]),
                "count": 1,
            }
            errs.append(e)

    for pe in res.path_errors:
        errs.append({
            "origin": "input", "target": pe, "path": pe,
            "path_abs": pe, "code": "PREFLIGHT_INPUT_ERROR",
            "severity": "ERROR", "message": pe, "count": 1,
        })
    res.errors = errs
    res.warnings = warns
    res.plans = plan_entries
    res.elfs = sorted(elf_entries.values(),
                      key=lambda e: (not e["requested"], e["path"]))

    any_unwaived_missing = any(not m["waived"] for m in res.missing)
    ok = (not errs and not any_unwaived_missing
          and (not fail_on_warn or not warns))
    res.ok = ok
    res.elapsed_s = time.time() - t0
    return res


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="xmnpu_preflight.py",
        description="Strict pre-device static gate for xmnpu plans/ELFs "
                    "(P1-GUARD). No device access.")
    p.add_argument("--version", action="version",
                   version="xmnpu_preflight " + VERSION)
    p.add_argument("paths", nargs="+",
                   help="plan/ELF files or directories to validate")
    p.add_argument("--allow-waiver", action="store_true",
                   help="honor guard's SHA-256 baseline exemptions "
                        "(default: no waivers at all)")
    p.add_argument("--template-policy", action="store_true",
                   help="opt-in TileIR v1 pointwise structural contract "
                        "(task-55; see notes/xmnpu-guard.md §9.15); other "
                        "ELFs keep existing policy")
    p.add_argument("--lax", action="store_true",
                   help="non-strict guard mode (policy findings -> WARN)")
    p.add_argument("--elf-root", default=None,
                   help="directory used to resolve plan ELF basenames "
                        "(default: <repo>/artifacts)")
    p.add_argument("--fail-on-warn", action="store_true",
                   help="also fail when any unwaived WARN is present")
    p.add_argument("--json", action="store_true",
                   help="emit JSON to stdout")
    p.add_argument("--json-out", default=None, metavar="FILE",
                   help="write JSON report to FILE (in addition to stdout)")
    p.add_argument("--summary", action="store_true",
                   help="text output: per-target lines only")
    p.add_argument("--show-info", action="store_true",
                   help="include INFO findings in JSON")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else EXIT_USAGE
    res = preflight(args.paths, allow_waiver=args.allow_waiver,
                    strict=not args.lax, elf_root=args.elf_root,
                    fail_on_warn=args.fail_on_warn,
                    show_info=args.show_info,
                    template_policy=args.template_policy)
    obj = res.to_dict(show_info=args.show_info)
    if args.json_out:
        try:
            out_dir = os.path.dirname(os.path.abspath(args.json_out))
            if out_dir and not os.path.isdir(out_dir):
                os.makedirs(out_dir, exist_ok=True)
            with open(args.json_out, "w", encoding="utf-8") as fh:
                json.dump(obj, fh, indent=2, ensure_ascii=False)
                fh.write("\n")
        except OSError as exc:
            print("xmnpu_preflight: cannot write --json-out %s: %s"
                  % (args.json_out, exc), file=sys.stderr)
            return EXIT_FAIL
    if args.json:
        print(json.dumps(obj, indent=2, ensure_ascii=False))
    else:
        print(res.text(show_info=args.show_info, summary=args.summary))
    return EXIT_PASS if res.ok else EXIT_FAIL


if __name__ == "__main__":
    sys.exit(main())
