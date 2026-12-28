#!/usr/bin/env python3
"""Host-only preflight for xmnpu_kgraph_run reuse/stream/subgraph execution.

This module does not touch devices, adb, NPU, ELF, or the runner binary.  It reuses
``xmnpu_compile.compute_plan_segmentation`` for plan sizing and emits a deterministic
JSON report plus a runner command template.  Handle-budget checks mirror the runner's
``reuse_handle_preflight`` estimate; on the host the current device fd count is
unknown unless the caller supplies it, so a missing count is reported as
``not_checked`` rather than silently treated as zero.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional

_TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

from xmnpu_compile import (  # noqa: E402
    PLAN_SINGLE_INSTANTIATE_MAX_NODES,
    compute_plan_segmentation,
    summarize_plan_for_segmentation,
)

SCHEMA = "xmnpu.runner_preflight.v1"
DEFAULT_HANDLE_CAP = 32768
DEFAULT_HANDLE_RESERVE = 64
GRAPH_HANDLE_FACTOR = 4
GRAPH_HANDLE_RESERVE = 16
SUBGRAPH_HANDLE_NEED = 64
MAX_FRAMES = 1000000


class RunnerPreflightError(ValueError):
    """Raised for invalid preflight inputs."""


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _load_plan_text(value: Any) -> str:
    """Accept plan text, a compiled-plan dict, a report dict, or a file path."""
    if isinstance(value, (bytes, bytearray)):
        value = value.decode("utf-8", errors="replace")
    if isinstance(value, dict):
        for key in ("plan", "plan_text", "plan_xkg"):
            if isinstance(value.get(key), str):
                return value[key]
        compiled = value.get("compiled")
        if isinstance(compiled, dict) and isinstance(compiled.get("plan"), str):
            return compiled["plan"]
        report = value.get("report")
        if isinstance(report, dict):
            nested_compiled = report.get("compiled")
            if isinstance(nested_compiled, dict) and isinstance(nested_compiled.get("plan"), str):
                return nested_compiled["plan"]
            if isinstance(report.get("plan"), str):
                return report["plan"]
        # Last resort: first string that looks like plan text.
        for item in value.values():
            if isinstance(item, str) and ("node " in item or "buf " in item or item.lstrip().startswith(("node", "buf"))):
                return item
        raise RunnerPreflightError("input dict contains no plan text")
    if not isinstance(value, str):
        raise RunnerPreflightError("plan input must be text, dict, bytes, or a path")
    if os.path.isfile(value):
        with open(value, "r", encoding="utf-8") as fh:
            text = fh.read()
        if value.lower().endswith(".json"):
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError as exc:
                raise RunnerPreflightError("invalid JSON report: %s" % exc) from exc
            return _load_plan_text(parsed)
        return text
    return value


def _normalize_name_path(item: Any, default_name: Optional[str] = None) -> str:
    if isinstance(item, dict):
        name = item.get("name") or item.get("id") or default_name
        path = item.get("path") or item.get("file") or item.get("template")
        if not name or not path:
            raise RunnerPreflightError("in-file/out-file entries need name and path/template")
        return "%s:%s" % (name, path)
    if isinstance(item, (tuple, list)) and len(item) >= 2:
        return "%s:%s" % (item[0], item[1])
    if not isinstance(item, str):
        raise RunnerPreflightError("in-file/out-file entries must be 'name:path' strings or mappings")
    if ":" not in item:
        if default_name is None:
            raise RunnerPreflightError("entry %r lacks ':name:path' separator" % item)
        return "%s:%s" % (default_name, item)
    return item


def _default_out_template(out_dir: str, name: str) -> str:
    directory = out_dir if out_dir not in ("", None) else "."
    return os.path.join(directory, "%s_{frame}.bin" % name)


def _compute_reuse_fd_budget(rlimit_nofile: Optional[int] = None,
                    reuse_fd_budget: Optional[int] = None) -> int:
    """Mirror runner reuse_fd_budget() (host-side estimate).

    The C++ runner (``tools/npu/src/xmnpu_kgraph_run.cpp``) treats an explicit
    ``reuse_fd_budget`` of 0 as unset: ``if (o.reuse_fd_budget > 0) return ...;``
    otherwise it falls back to ``min(RLIMIT_NOFILE, 32768)`` minus a 64-fd
    reserve (``cap / 2`` when ``cap <= 128``).  An explicit 0 here therefore
    means "unset" and follows the rlimit/default path; negative or non-integer
    values are rejected as invalid input.
    """
    if reuse_fd_budget is not None:
        if not _is_int(reuse_fd_budget) or reuse_fd_budget < 0:
            raise RunnerPreflightError(
                "reuse_fd_budget must be 0 (unset) or a positive integer")
        if reuse_fd_budget > 0:
            return int(reuse_fd_budget)
        # reuse_fd_budget == 0: C++ semantics treat it as unset -> rlimit/default fallback
    cap = DEFAULT_HANDLE_CAP
    if rlimit_nofile is not None:
        if not _is_int(rlimit_nofile) or rlimit_nofile <= 0:
            raise RunnerPreflightError("rlimit_nofile must be a positive integer")
        if rlimit_nofile < cap:
            cap = rlimit_nofile
    if cap > 128:
        return cap - DEFAULT_HANDLE_RESERVE
    return cap // 2


reuse_fd_budget = _compute_reuse_fd_budget


def check_handle_budget(seg_len: int, *,
                       reuse_subgraph: bool = False,
                       open_fds: Optional[int] = None,
                       rlimit_nofile: Optional[int] = None,
                       reuse_fd_budget: Optional[int] = None) -> Dict[str, Any]:
    """Return a JSON-serializable handle-budget check.

    ``open_fds=None`` means the host cannot know the device process fd count; the
    check is then ``not_checked`` and does not fail the preflight.
    """
    if not _is_int(seg_len) or seg_len < 0:
        raise RunnerPreflightError("seg_len must be a non-negative integer")
    if open_fds is not None and (not _is_int(open_fds) or open_fds < -1):
        raise RunnerPreflightError("open_fds must be a non-negative integer or -1")
    budget = _compute_reuse_fd_budget(rlimit_nofile, reuse_fd_budget)
    if reuse_subgraph:
        need = SUBGRAPH_HANDLE_NEED
        mode = "reuse_subgraph"
    else:
        need = int(seg_len) * GRAPH_HANDLE_FACTOR + GRAPH_HANDLE_RESERVE
        mode = "graph"
    result: Dict[str, Any] = {
        "mode": mode,
        "segment_nodes": int(seg_len),
        "need": int(need),
        "budget": int(budget),
        "open_fds": None if open_fds is None or open_fds < 0 else int(open_fds),
        "remaining": None,
        "ok": True,
        "rc": 0,
        "status": "not_checked",
    }
    if result["open_fds"] is None:
        return result
    total = result["open_fds"] + need
    result["remaining"] = budget - total
    if total > budget:
        result["ok"] = False
        result["rc"] = 12
        result["status"] = "budget_exceeded"
    else:
        result["status"] = "ok"
    return result


def _validate_frames(frames: Any) -> int:
    if not _is_int(frames):
        raise RunnerPreflightError("frames must be an integer")
    if frames < 1 or frames > MAX_FRAMES:
        raise RunnerPreflightError("frames must be in [1, %d]" % MAX_FRAMES)
    return frames


def _validate_split_nodes(split_nodes: Any) -> Optional[int]:
    if split_nodes is None:
        return None
    if not _is_int(split_nodes) or split_nodes < 0:
        raise RunnerPreflightError("split_nodes must be a non-negative integer or None")
    return split_nodes


def preflight(plan_input: Any, *,
              split_nodes: Optional[int] = None,
              frames: int = 1,
              frame_seed: Optional[int] = None,
              reuse_stream: bool = True,
              reuse_subgraph: bool = False,
              reuse_fd_budget: Optional[int] = None,
              rlimit_nofile: Optional[int] = None,
              open_fds: Optional[int] = None,
              elf_dir: str = "elfs",
              plan_name: str = "plan.xkg",
              in_files: Optional[List[Any]] = None,
              outputs: Optional[List[str]] = None,
              out_files: Optional[List[Any]] = None,
              out_template: Optional[str] = None,
              out_dir: str = ".",
              **kwargs: Any) -> Dict[str, Any]:
    """Build a host-only runner preflight report."""
    issues: List[str] = []
    notes: List[str] = []

    try:
        frames_i = _validate_frames(frames)
    except RunnerPreflightError as exc:
        issues.append(str(exc))
        frames_i = 1
    try:
        split_nodes_i = _validate_split_nodes(split_nodes)
    except RunnerPreflightError as exc:
        issues.append(str(exc))
        split_nodes_i = None
    if reuse_fd_budget is not None:
        try:
            _compute_reuse_fd_budget(rlimit_nofile, reuse_fd_budget)
        except RunnerPreflightError as exc:
            issues.append(str(exc))
    if rlimit_nofile is not None:
        try:
            _compute_reuse_fd_budget(rlimit_nofile, None)
        except RunnerPreflightError as exc:
            issues.append(str(exc))
    if open_fds is not None and (not _is_int(open_fds) or open_fds < -1):
        issues.append("open_fds must be a non-negative integer or -1")
    if not isinstance(elf_dir, str) or not elf_dir:
        issues.append("elf_dir must be a non-empty string")
    if not isinstance(plan_name, str) or not plan_name:
        issues.append("plan_name must be a non-empty string")
    if not isinstance(out_dir, str):
        issues.append("out_dir must be a string")
    if reuse_stream and reuse_subgraph:
        issues.append("reuse_stream and reuse_subgraph are mutually exclusive")
    if frame_seed is not None and not _is_int(frame_seed):
        issues.append("frame_seed must be an integer")
    if frame_seed is not None and frames_i < 1:
        issues.append("frame_seed requires frames >= 1")

    # Normalize input/output file specifications before loading the plan so that
    # invalid CLI-like entries fail closed.
    normalized_in: List[str] = []
    for idx, item in enumerate(in_files or []):
        try:
            normalized_in.append(_normalize_name_path(item, None if ":" in str(item) else "in%d" % idx))
        except RunnerPreflightError as exc:
            issues.append(str(exc))
    normalized_out: List[str] = []
    if out_files:
        for idx, item in enumerate(out_files):
            try:
                normalized_out.append(_normalize_name_path(item, None if ":" in str(item) else "out%d" % idx))
            except RunnerPreflightError as exc:
                issues.append(str(exc))
    elif outputs:
        for name in outputs:
            if not isinstance(name, str) or not name:
                issues.append("output names must be non-empty strings")
                continue
            template = out_template if out_template is not None else _default_out_template(out_dir, name)
            if out_template is not None:
                template = template.replace("{name}", name)
            normalized_out.append("%s:%s" % (name, template))
    else:
        template = out_template if out_template is not None else _default_out_template(out_dir, "output")
        normalized_out.append("output:%s" % template)

    # Ensure every output template contains a frame placeholder when multiple
    # frames are requested.  A missing placeholder is not fatal for one frame,
    # but it would silently overwrite outputs for frames>1.
    if frames_i > 1:
        for entry in normalized_out:
            if "{frame}" not in entry:
                issues.append("output template %r lacks {frame} placeholder for frames=%d" % (entry, frames_i))

    # Load plan text.
    plan_text = ""
    try:
        plan_text = _load_plan_text(plan_input)
    except RunnerPreflightError as exc:
        issues.append(str(exc))

    segmentation: Dict[str, Any] = {}
    if plan_text and not issues:
        try:
            segmentation = compute_plan_segmentation(plan_text, split_nodes=split_nodes_i)
        except Exception as exc:  # pragma: no cover - defensive
            issues.append("segmentation failed: %s" % exc)
    elif plan_text:
        try:
            segmentation = summarize_plan_for_segmentation(plan_text)
        except Exception as exc:  # pragma: no cover - defensive
            issues.append("plan scan failed: %s" % exc)

    summary = segmentation if "plan_nodes" in segmentation else {}
    if not summary and plan_text:
        try:
            summary = summarize_plan_for_segmentation(plan_text)
        except Exception:
            summary = {}
    if "issues" in segmentation:
        issues.extend(str(x) for x in segmentation.get("issues", []) if str(x) not in issues)

    segments = segmentation.get("segments", []) if isinstance(segmentation, dict) else []
    if segments:
        seg_len = max(int(s.get("nodes", 0)) for s in segments)
    else:
        seg_len = int(summary.get("plan_nodes", 0) or 0)

    budget = check_handle_budget(
        seg_len,
        reuse_subgraph=reuse_subgraph,
        open_fds=open_fds,
        rlimit_nofile=rlimit_nofile,
        reuse_fd_budget=reuse_fd_budget,
    )
    if not budget["ok"]:
        issues.append("reuse handle budget exceeded: open_fds=%s need=%d budget=%d"
                      % (budget["open_fds"], budget["need"], budget["budget"]))

    # Build runner argv.  Keep this conservative and explicit; defaults are not
    # changed and all reuse modes remain opt-in via the supplied flags.
    argv: List[str] = ["xmnpu_kgraph_run", "--plan", plan_name, "--elf-dir", elf_dir]
    runner_args = segmentation.get("runner_args", []) if isinstance(segmentation, dict) else []
    argv.extend(runner_args)
    if reuse_stream:
        argv.append("--reuse-stream")
    if reuse_subgraph:
        argv.append("--reuse-subgraph")
    if frames_i != 1 or frame_seed is not None:
        argv.extend(["--frames", str(frames_i)])
    if frame_seed is not None:
        argv.extend(["--frame-seed", str(frame_seed)])
    for entry in normalized_in:
        argv.extend(["--in-file", entry])
    for entry in normalized_out:
        argv.extend(["--out-file", entry])

    if frames_i > 1 and frame_seed is None:
        notes.append("frames>1 without --frame-seed: runner resets/reloads the same input each frame")
    if not segments and int(summary.get("plan_nodes", 0) or 0) > 0:
        notes.append("segmentation not triggered; single instantiate path")
    if reuse_subgraph:
        notes.append("reuse_subgraph requires a runner binary that supports --reuse-subgraph")
    if budget["status"] == "not_checked":
        notes.append("handle budget not checked: device open_fd count was not supplied")

    rc = 0
    if issues:
        rc = 12 if any("handle budget exceeded" in x for x in issues) else 2
    if not budget["ok"]:
        rc = 12

    report = {
        "schema": SCHEMA,
        "ok": (not issues) and budget["ok"],
        "rc": rc,
        "issues": issues,
        "notes": notes,
        "plan": {
            "path": plan_name,
            "nodes": int(summary.get("plan_nodes", 0) or 0),
            "edges": int(summary.get("plan_edges", 0) or 0),
            "bufs": int(summary.get("plan_bufs", 0) or 0),
            "subbufs": int(summary.get("plan_subbufs", 0) or 0),
            "buf_bytes": int(summary.get("plan_buf_bytes", 0) or 0),
            "arg_bytes_est": int(summary.get("plan_arg_bytes_est", 0) or 0),
            "max_node_arg_bytes_est": int(summary.get("max_node_arg_bytes_est", 0) or 0),
        },
        "segmentation": segmentation,
        "segments": segments,
        "segment_count": int(segmentation.get("segment_count", (1 if segments else (1 if (summary.get("plan_nodes", 0) or 0) else 0))) if isinstance(segmentation, dict) else 0),
        "frames": frames_i,
        "frame_seed": frame_seed,
        "reuse_stream": bool(reuse_stream),
        "reuse_subgraph": bool(reuse_subgraph),
        "elf_dir": elf_dir,
        "in_files": normalized_in,
        "out_files": normalized_out,
        "runner_args": runner_args,
        "runner_argv": argv,
        "runner_command": " ".join(argv),
        "handle_budget": budget,
    }
    return report


# Compatibility aliases for callers/tests.
runner_preflight = preflight
build_runner_preflight = preflight
preflight_runner = preflight
run_preflight = preflight
analyze = preflight


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Host-only xmnpu_kgraph_run preflight")
    parser.add_argument("plan", help="plan.xkg text, compiled plan dict file, or report JSON")
    parser.add_argument("--split-nodes", type=int, default=None, metavar="N")
    parser.add_argument("--frames", type=int, default=1)
    parser.add_argument("--frame-seed", type=int, default=None)
    parser.add_argument("--reuse-stream", dest="reuse_stream", action="store_true", default=True)
    parser.add_argument("--no-reuse-stream", dest="reuse_stream", action="store_false")
    parser.add_argument("--reuse-subgraph", action="store_true", default=False)
    parser.add_argument("--reuse-fd-budget", type=int, default=None,
                        help="override reuse fd budget; 0 means unset (rlimit/default fallback)")
    parser.add_argument("--rlimit-nofile", type=int, default=None)
    parser.add_argument("--open-fds", type=int, default=None)
    parser.add_argument("--elf-dir", default="elfs")
    parser.add_argument("--plan-name", default="plan.xkg")
    parser.add_argument("--out-dir", default=".")
    parser.add_argument("--out-template", default=None, help="template containing {frame} and optionally {name}")
    parser.add_argument("--output", action="append", default=None, help="output buffer name")
    parser.add_argument("--out-file", action="append", default=None, help="NAME:TEMPLATE entry")
    parser.add_argument("--in-file", action="append", default=None, help="NAME:PATH entry")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--out", default=None, help="write JSON report to this path")
    args = parser.parse_args(argv)

    outputs = args.output
    out_files = args.out_file
    if outputs and not out_files:
        out_files = None
    if args.out_template is not None and outputs:
        out_files = ["%s:%s" % (name, args.out_template.replace("{name}", name)) for name in outputs]
    elif args.out_template is not None and not outputs and not out_files:
        out_files = ["output:%s" % args.out_template]

    report = preflight(
        args.plan,
        split_nodes=args.split_nodes,
        frames=args.frames,
        frame_seed=args.frame_seed,
        reuse_stream=args.reuse_stream,
        reuse_subgraph=args.reuse_subgraph,
        reuse_fd_budget=args.reuse_fd_budget,
        rlimit_nofile=args.rlimit_nofile,
        open_fds=args.open_fds,
        elf_dir=args.elf_dir,
        plan_name=args.plan_name,
        in_files=args.in_file,
        outputs=outputs if (outputs and out_files is None) else None,
        out_files=out_files,
        out_template=args.out_template,
        out_dir=args.out_dir,
    )

    text = json.dumps(report, indent=2, sort_keys=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
    if args.json or args.out:
        print(text)
    else:
        print(report["runner_command"])
        print("ok=%s rc=%d" % (report["ok"], report["rc"]))
    return int(report["rc"]) if report["rc"] in (0, 2, 12) else 1


if __name__ == "__main__":
    raise SystemExit(main())
