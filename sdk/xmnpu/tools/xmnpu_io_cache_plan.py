#!/usr/bin/env python3
"""Host-only IO cache planning and safe output-tar extraction.

This module intentionally does not import or call adb, su, NPU, ELF, or runner code.
It re-implements the small host-side helpers from ``xmnpu_fsr402_full.py``
(``_cache_plan`` and ``_extract_output_tar``) in a reusable form and adds stricter
validation for corrupt/missing archives and unsafe member names.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tarfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCHEMA = "xmnpu.io_cache_plan.v1"


class IOCachePlanError(ValueError):
    """Raised when host-side IO cache planning or extraction cannot proceed."""


def sha256_file(path: str) -> str:
    if not isinstance(path, str) or not path:
        raise IOCachePlanError("path must be a non-empty string")
    h = hashlib.sha256()
    try:
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                h.update(chunk)
    except OSError as exc:
        raise IOCachePlanError("cannot read %r: %s" % (path, exc)) from exc
    return h.hexdigest()


def _normalize_infile(item: Any) -> Tuple[str, str]:
    if isinstance(item, dict):
        name = item.get("name") or item.get("id")
        path = item.get("path") or item.get("file")
    elif isinstance(item, (tuple, list)) and len(item) >= 2:
        name, path = item[0], item[1]
    elif isinstance(item, str):
        if ":" not in item:
            raise IOCachePlanError("in-file entry must be 'NAME:PATH'")
        name, path = item.split(":", 1)
    else:
        raise IOCachePlanError("in-file entry must be a mapping, tuple, or 'NAME:PATH' string")
    if not isinstance(name, str) or not name:
        raise IOCachePlanError("in-file name must be a non-empty string")
    if not isinstance(path, str) or not path:
        raise IOCachePlanError("in-file path must be a non-empty string")
    if "\n" in path or "\r" in path:
        raise IOCachePlanError("in-file path must be single-line")
    return name, path


def cache_plan(infiles: Sequence[Any]) -> Dict[str, Any]:
    """Return a content-deduplication plan (host-only, no device access)."""
    by_sha: Dict[str, Dict[str, Any]] = {}
    total_bytes = 0
    seen_names = set()
    for item in infiles:
        name, path = _normalize_infile(item)
        if name in seen_names:
            raise IOCachePlanError("duplicate in-file name: %s" % name)
        seen_names.add(name)
        try:
            size = os.path.getsize(path)
        except OSError as exc:
            raise IOCachePlanError("cannot stat in-file %r: %s" % (path, exc)) from exc
        total_bytes += int(size)
        sha = sha256_file(path)
        if sha in by_sha:
            if by_sha[sha]["size"] != size:
                raise IOCachePlanError("sha %s size mismatch: %d != %d"
                                     % (sha, by_sha[sha]["size"], size))
            by_sha[sha]["names"].append(name)
        else:
            by_sha[sha] = {"path": path, "size": int(size), "names": [name]}
    unique_bytes = sum(int(v["size"]) for v in by_sha.values())
    return {
        "schema": SCHEMA,
        "files": len(infiles),
        "total_bytes": int(total_bytes),
        "unique_files": len(by_sha),
        "unique_bytes": int(unique_bytes),
        "duplicate_bytes": int(total_bytes - unique_bytes),
        "by_sha": by_sha,
    }


def _normalize_out_entry(item: Any, index: int) -> Tuple[int, str, str]:
    if isinstance(item, dict):
        idx = item.get("index", item.get("i", index))
        name = item.get("name", item.get("nm"))
        dest = item.get("dest", item.get("path", item.get("file")))
    elif isinstance(item, (tuple, list)):
        if len(item) == 3:
            idx, name, dest = item
        elif len(item) == 2:
            idx, dest = index, item[1]
            name = item[0]
        else:
            raise IOCachePlanError("out entry tuple must have 2 or 3 items")
    else:
        raise IOCachePlanError("out entry must be a mapping or tuple/list")
    if not _is_int(idx) or idx < 0:
        raise IOCachePlanError("out entry index must be a non-negative integer")
    if not isinstance(name, str) or not name:
        raise IOCachePlanError("out entry name must be a non-empty string")
    if not isinstance(dest, str) or not dest:
        raise IOCachePlanError("out entry destination must be a non-empty string")
    if "\n" in dest or "\r" in dest:
        raise IOCachePlanError("out entry destination must be single-line")
    # Guard against obvious traversal in caller-supplied destinations.
    parts = dest.replace("\\", "/").split("/")
    if ".." in parts:
        raise IOCachePlanError("out entry destination contains parent traversal: %r" % dest)
    return int(idx), name, dest


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def extract_output_tar(local_tar: Any, out_entries: Sequence[Any],
                       *, strict: bool = True) -> Tuple[bool, Optional[str]]:
    """Safely extract ``out_pNN.bin`` members from ``local_tar``.

    Returns ``(True, None)`` on success.  A missing/empty/corrupt archive or an
    unsafe member name returns ``(False, message)``.  When ``strict=True``,
    every requested entry that has a corresponding ``out_pNN.bin`` member must be
    present; missing members are a failure.  With ``strict=False`` missing
    members are skipped, matching the historical helper.
    """
    if not isinstance(local_tar, str) or not local_tar:
        return False, "local tar path must be a non-empty string"
    if not os.path.exists(local_tar):
        return False, "outputs.tar pull failed or empty"
    try:
        if os.path.getsize(local_tar) <= 0:
            return False, "outputs.tar pull failed or empty"
    except OSError as exc:
        return False, "%s: %s" % (type(exc).__name__, exc)

    try:
        entries = [_normalize_out_entry(item, i) for i, item in enumerate(out_entries)]
    except IOCachePlanError as exc:
        return False, str(exc)

    expected = {"out_p%02d.bin" % idx: (idx, name, dest) for idx, name, dest in entries}
    found_members = set()
    try:
        with tarfile.open(local_tar, "r") as tf:
            members = tf.getmembers()
            member_names = {m.name for m in members}
            # Reject any member whose normalized name is not exactly an expected
            # basename or which is not a regular file.
            for member in members:
                if member.name not in expected:
                    # Extra members are allowed, but unsafe/traversal names are not.
                    norm = member.name.replace("\\", "/")
                    if norm != os.path.basename(norm) or ".." in norm.split("/"):
                        return False, "unsafe tar member: %r" % member.name
                    if not member.isfile():
                        return False, "non-file tar member: %r" % member.name
                    continue
                member_names.add(member.name)
            # Strict mode: every requested member must exist.
            if strict:
                missing = [fn for fn in expected if fn not in member_names]
                if missing:
                    return False, "missing tar member(s): %s" % ", ".join(sorted(missing))
            for member_name, (idx, name, dest) in expected.items():
                if member_name not in member_names:
                    continue
                src = tf.extractfile(member_name)
                if src is None:
                    return False, "cannot read tar member: %s" % member_name
                dest_dir = os.path.dirname(os.path.abspath(dest))
                if dest_dir and not os.path.isdir(dest_dir):
                    try:
                        os.makedirs(dest_dir, exist_ok=True)
                    except OSError as exc:
                        return False, "%s: %s" % (type(exc).__name__, exc)
                try:
                    with open(dest, "wb") as out:
                        while True:
                            chunk = src.read(1024 * 1024)
                            if not chunk:
                                break
                            out.write(chunk)
                except OSError as exc:
                    return False, "%s: %s" % (type(exc).__name__, exc)
                found_members.add(member_name)
        return True, None
    except (tarfile.TarError, OSError, EOFError, ValueError) as exc:
        return False, "%s: %s" % (type(exc).__name__, exc)


# Compatibility aliases matching the historical helper names.
_cache_plan = cache_plan
_extract_output_tar = extract_output_tar
_sha256_file = sha256_file


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Host-only IO cache plan helper")
    parser.add_argument("--cache-plan", action="store_true", help="read NAME:PATH entries from stdin or --in-file")
    parser.add_argument("--in-file", action="append", default=None, help="NAME:PATH")
    parser.add_argument("--extract-tar", default=None, help="tar archive to extract")
    parser.add_argument("--out", default=None, help="destination for JSON output")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    if args.cache_plan:
        entries = args.in_file or []
        if not entries:
            # Read newline-delimited NAME:PATH entries from stdin.
            for line in sys.stdin:
                line = line.strip()
                if line:
                    entries.append(line)
        try:
            report = cache_plan(entries)
        except IOCachePlanError as exc:
            report = {"ok": False, "rc": 2, "error": str(exc)}
            text = json.dumps(report, indent=2, sort_keys=True)
            if args.out:
                with open(args.out, "w", encoding="utf-8") as fh:
                    fh.write(text + "\n")
            print(text)
            return 2
        text = json.dumps(report, indent=2, sort_keys=True)
        if args.out:
            with open(args.out, "w", encoding="utf-8") as fh:
                fh.write(text + "\n")
        if args.json or args.out:
            print(text)
        return 0

    if args.extract_tar:
        # Destinations are supplied as NAME:DEST after --; keep this simple and
        # require --out-file NAME:DEST entries.
        parser.error("--extract-tar requires --out-file NAME:DEST entries")
    print("nothing to do; use --cache-plan")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
