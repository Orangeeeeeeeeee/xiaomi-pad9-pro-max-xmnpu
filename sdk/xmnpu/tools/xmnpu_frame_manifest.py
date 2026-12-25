#!/usr/bin/env python3
"""Host-only frame manifest and seeded-input validation for xmnpu_kgraph_run.

The seeded-input bytes reproduce the runner's splitmix64 rewrite exactly
(``tools/npu/src/xmnpu_kgraph_run.cpp::load_in_files_frame_seeded`` and the
matching ``seeded_in_bytes`` helper in ``tools/test_xmnpu_kgraph_runner_cli.py``).
No device, adb, ELF, or runner binary is touched.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from typing import Any, Dict, List, Optional

_TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

MASK64 = (1 << 64) - 1
MAX_FRAMES = 1000000


class FrameManifestError(ValueError):
    """Raised for invalid frame-manifest inputs."""


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def fnv64_bytes(data: bytes) -> int:
    h = 1469598103934665603
    for x in data:
        h = ((h ^ x) * 1099511628211) & MASK64
    return h


def splitmix64_next(state: int) -> int:
    state = (state + 0x9E3779B97F4A7C15) & MASK64
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return (z ^ (z >> 31)) & MASK64


def seeded_input_bytes(seed: int, path: str, length: int) -> bytes:
    """Return the exact bytes the runner writes for one seeded in-file."""
    if length < 0:
        raise FrameManifestError("length must be non-negative")
    state = ((seed * 0x9E3779B97F4A7C15) & MASK64) ^ fnv64_bytes(path.encode("utf-8")) ^ 0xD1B54A32D192ED03
    out = bytearray()
    st = ((seed * 0x9E3779B97F4A7C15) & MASK64) ^ fnv64_bytes(path.encode("utf-8")) ^ 0xD1B54A32D192ED03
    while len(out) < length:
        st = (st + 0x9E3779B97F4A7C15) & MASK64
        z = st
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        value = (z ^ (z >> 31)) & MASK64
        out.extend(value.to_bytes(8, "little"))
    return bytes(out[:length])


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def seeded_sha256(seed: int, path: str, length: int) -> str:
    h = hashlib.sha256()
    # Hash in the same 8-byte chunks produced by seeded_input_bytes, without
    # materializing the entire buffer.
    st = ((seed * 0x9E3779B97F4A7C15) & MASK64) ^ fnv64_bytes(path.encode("utf-8")) ^ 0xD1B54A32D192ED03
    remaining = length
    while remaining > 0:
        st = (st + 0x9E3779B97F4A7C15) & MASK64
        z = st
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        value = (z ^ (z >> 31)) & MASK64
        chunk = value.to_bytes(8, "little")
        take = min(remaining, len(chunk))
        h.update(chunk[:take])
        remaining -= take
    return h.hexdigest()


def _normalize_in_file(item: Any, buffer_sizes: Optional[Dict[str, int]] = None) -> Dict[str, Any]:
    if isinstance(item, dict):
        name = item.get("name") or item.get("id")
        path = item.get("path") or item.get("file")
        buffer_size = item.get("buffer_size", item.get("size"))
    elif isinstance(item, (tuple, list)) and len(item) >= 2:
        name, path = item[0], item[1]
        buffer_size = item[2] if len(item) > 2 else None
    elif isinstance(item, str):
        if ":" not in item:
            raise FrameManifestError("in-file entry must be 'NAME:PATH'")
        name, path = item.split(":", 1)
        buffer_size = None
    else:
        raise FrameManifestError("in-file entry must be a mapping, tuple, or 'NAME:PATH' string")
    if not isinstance(name, str) or not name or ":" in name:
        raise FrameManifestError("in-file name must be a non-empty string without ':'")
    if not isinstance(path, str) or not path or "\n" in path or "\r" in path:
        raise FrameManifestError("in-file path must be a non-empty single-line string")
    if buffer_sizes and name in buffer_sizes:
        buffer_size = buffer_sizes[name]
    if buffer_size is not None and (not _is_int(buffer_size) or buffer_size < 0):
        raise FrameManifestError("buffer_size must be a non-negative integer")
    try:
        file_size = os.path.getsize(path)
    except OSError as exc:
        raise FrameManifestError("cannot stat in-file %r: %s" % (path, exc)) from exc
    effective_size = file_size if buffer_size is None else min(file_size, int(buffer_size))
    return {
        "name": name,
        "path": path,
        "file_size": int(file_size),
        "buffer_size": None if buffer_size is None else int(buffer_size),
        "effective_size": int(effective_size),
        "sha256": sha256_file(path),
    }


def _normalize_out_file(item: Any) -> Dict[str, str]:
    if isinstance(item, dict):
        name = item.get("name") or item.get("id")
        template = item.get("template") or item.get("path") or item.get("file")
    elif isinstance(item, (tuple, list)) and len(item) >= 2:
        name, template = item[0], item[1]
    elif isinstance(item, str):
        if ":" not in item:
            raise FrameManifestError("out-file entry must be 'NAME:TEMPLATE'")
        name, template = item.split(":", 1)
    else:
        raise FrameManifestError("out-file entry must be a mapping, tuple, or 'NAME:TEMPLATE' string")
    if not isinstance(name, str) or not name or ":" in name:
        raise FrameManifestError("out-file name must be a non-empty string without ':'")
    if not isinstance(template, str) or not template or "\n" in template or "\r" in template:
        raise FrameManifestError("out-file template must be a non-empty single-line string")
    return {"name": name, "template": template}


def _validate_frames(frames: Any) -> int:
    if not _is_int(frames) or frames < 1 or frames > MAX_FRAMES:
        raise FrameManifestError("frames must be an integer in [1, %d]" % MAX_FRAMES)
    return frames


def _validate_frame_seed(frame_seed: Any) -> Optional[int]:
    if frame_seed is None:
        return None
    if not _is_int(frame_seed):
        raise FrameManifestError("frame_seed must be an integer")
    return frame_seed


def validate_out_templates(out_files: List[Dict[str, str]], frames: int) -> List[str]:
    issues: List[str] = []
    seen_names = set()
    seen_paths = set()
    for entry in out_files:
        name = entry["name"]
        template = entry["template"]
        if name in seen_names:
            issues.append("duplicate out-file name: %s" % name)
        seen_names.add(name)
        if frames > 1 and "{frame}" not in template:
            issues.append("out-file template %r lacks {frame} placeholder for frames=%d" % (template, frames))
        # Resolve a representative path for collision detection.
        try:
            sample = template.format(frame=0, name=name)
        except (KeyError, ValueError, IndexError) as exc:
            issues.append("invalid out-file template %r: %s" % (template, exc))
            continue
        if sample in seen_paths:
            issues.append("duplicate resolved out-file path: %s" % sample)
        seen_paths.add(sample)
        if ".." in sample.split(os.sep):
            issues.append("out-file template %r contains parent traversal" % template)
    return issues


def validate_frame_list(frames_present: List[int], expected_frames: int) -> List[str]:
    issues: List[str] = []
    if sorted(frames_present) != list(range(expected_frames)):
        issues.append("frame list must contain exactly frames 0..%d" % (expected_frames - 1))
    if len(frames_present) != len(set(frames_present)):
        issues.append("duplicate frame index")
    return issues


def build_frame_manifest(frames: Any, *,
                         in_files: Optional[List[Any]] = None,
                         frame_seed: Optional[int] = None,
                         out_files: Optional[List[Any]] = None,
                         buffer_sizes: Optional[Dict[str, int]] = None,
                         **kwargs: Any) -> Dict[str, Any]:
    """Build a host-only frame manifest.

    ``in_files`` entries may be ``"NAME:PATH"`` strings, ``(name, path)`` tuples,
    or mappings with ``name``/``path`` (and optional ``buffer_size``).
    """
    issues: List[str] = []
    try:
        frames_i = _validate_frames(frames)
    except FrameManifestError as exc:
        issues.append(str(exc))
        frames_i = 1
    try:
        seed_base = _validate_frame_seed(frame_seed)
    except FrameManifestError as exc:
        issues.append(str(exc))
        seed_base = None

    normalized_inputs: List[Dict[str, Any]] = []
    seen_input_names = set()
    for idx, item in enumerate(in_files or []):
        try:
            info = _normalize_in_file(item, buffer_sizes)
        except FrameManifestError as exc:
            issues.append(str(exc))
            continue
        if info["name"] in seen_input_names:
            issues.append("duplicate in-file name: %s" % info["name"])
        seen_input_names.add(info["name"])
        normalized_inputs.append(info)

    normalized_outputs: List[Dict[str, str]] = []
    seen_output_names = set()
    for idx, item in enumerate(out_files or []):
        try:
            info = _normalize_out_file(item)
        except FrameManifestError as exc:
            issues.append(str(exc))
            continue
        if info["name"] in seen_output_names:
            issues.append("duplicate out-file name: %s" % info["name"])
        seen_output_names.add(info["name"])
        normalized_outputs.append(info)

    if frames_i > 0:
        issues.extend(validate_out_templates(normalized_outputs, frames_i))

    frame_entries: List[Dict[str, Any]] = []
    total_input_bytes = 0
    unique_paths = set()
    for k in range(frames_i if not issues or frames_i > 0 else 0):
        seed = None if seed_base is None else seed_base + k
        input_entries: List[Dict[str, Any]] = []
        for info in normalized_inputs:
            entry = dict(info)
            entry["frame"] = k
            if seed is None:
                entry["seed"] = None
                entry["expected_sha256"] = info["sha256"]
                entry["seeded"] = False
            else:
                entry["seed"] = seed
                entry["expected_sha256"] = seeded_sha256(seed, info["path"], info["effective_size"])
                entry["seeded"] = True
            input_entries.append(entry)
            total_input_bytes += info["effective_size"]
            unique_paths.add(info["path"])
        output_entries: List[Dict[str, Any]] = []
        for info in normalized_outputs:
            try:
                resolved = info["template"].format(frame=k, name=info["name"])
            except (KeyError, ValueError, IndexError) as exc:
                issues.append("cannot resolve out-file template %r for frame %d: %s" % (info["template"], k, exc))
                resolved = info["template"]
            output_entries.append({
                "name": info["name"],
                "template": info["template"],
                "path": resolved,
                "frame": k,
            })
        frame_entries.append({
            "frame": k,
            "seed": seed,
            "inputs": input_entries,
            "outputs": output_entries,
        })

    # If validation failed before frame generation, keep an empty frame list.
    if issues and not frame_entries:
        frame_entries = []

    manifest = {
        "schema": "xmnpu.frame_manifest.v1",
        "ok": not issues,
        "rc": 2 if issues else 0,
        "issues": issues,
        "frames": frames_i if not issues else frames_i,
        "frame_seed_base": seed_base,
        "seeded": seed_base is not None,
        "input_count": len(normalized_inputs),
        "output_count": len(normalized_outputs),
        "total_input_bytes": int(total_input_bytes),
        "unique_input_paths": len(unique_paths),
        "inputs": normalized_inputs,
        "outputs": normalized_outputs,
        "frame_entries": frame_entries,
    }
    return manifest


def validate_manifest(manifest: Dict[str, Any]) -> List[str]:
    issues: List[str] = []
    if not isinstance(manifest, dict):
        return ["manifest must be an object"]
    if manifest.get("schema") != "xmnpu.frame_manifest.v1":
        issues.append("unexpected manifest schema: %r" % manifest.get("schema"))
    frames = manifest.get("frames")
    if not _is_int(frames) or frames < 1:
        issues.append("frames must be a positive integer")
        return issues
    entries = manifest.get("frame_entries")
    if not isinstance(entries, list):
        issues.append("frame_entries must be a list")
        return issues
    present = []
    for entry in entries:
        if not isinstance(entry, dict) or not _is_int(entry.get("frame")):
            issues.append("invalid frame entry")
            continue
        present.append(entry["frame"])
    issues.extend(validate_frame_list(present, frames))
    if manifest.get("ok") is not True and not manifest.get("issues"):
        issues.append("manifest ok flag inconsistent with issues")
    if manifest.get("issues"):
        issues.extend(str(x) for x in manifest["issues"] if str(x) not in issues)
    return issues


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Host-only frame manifest generator/validator")
    parser.add_argument("--frames", type=int, default=None)
    parser.add_argument("--frame-seed", type=int, default=None)
    parser.add_argument("--in-file", action="append", default=None, help="NAME:PATH")
    parser.add_argument("--buffer-size", action="append", default=None, help="NAME=SIZE")
    parser.add_argument("--out-file", action="append", default=None, help="NAME:TEMPLATE")
    parser.add_argument("--validate-manifest", default=None, help="validate an existing manifest JSON")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    if args.validate_manifest:
        if args.frames is None:
            args.frames = 1
        with open(args.validate_manifest, "r", encoding="utf-8") as fh:
            manifest = json.load(fh)
        issues = validate_manifest(manifest)
        report = {"ok": not issues, "rc": 2 if issues else 0, "issues": issues}
        text = json.dumps(report, indent=2, sort_keys=True)
        print(text)
        return int(report["rc"])

    buffer_sizes: Dict[str, int] = {}
    for item in args.buffer_size or []:
        if "=" not in item:
            raise SystemExit("buffer-size entry must be NAME=SIZE")
        name, size = item.split("=", 1)
        buffer_sizes[name] = int(size)

    manifest = build_frame_manifest(
        args.frames,
        in_files=args.in_file,
        frame_seed=args.frame_seed,
        out_files=args.out_file,
        buffer_sizes=buffer_sizes,
    )
    text = json.dumps(manifest, indent=2, sort_keys=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
    if args.json or args.out:
        print(text)
    else:
        print("frames=%d ok=%s rc=%d" % (manifest["frames"], manifest["ok"], manifest["rc"]))
    return int(manifest["rc"])


if __name__ == "__main__":
    raise SystemExit(main())
