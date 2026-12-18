#!/usr/bin/env python3
"""Re-extract the 78 FSR4 4.0.2 INT8 ML-model weights and verify them byte-for-byte.

The parser `parse_hlsl.py` already extracts weights while producing model.json.
This tool is the standalone, verifiable entry point:

  * re-parses the HLSL pass files of a chosen variant/resolution,
  * re-slices every weight/bias from its source (embedded uint32 dword array in
    the pass HLSL, or a slice of internal/shaders/<variant>/initializers.bin),
  * writes `weights/pNN_<role>.bin` (exact source bytes: int8 or fp16 LE) plus
    `weights/manifest.json` with sha256, byte size, dtype, per-tensor scale,
    logical shape, memory order and origin,
  * `--verify` re-extracts into a temporary directory and compares sha256/bytes
    against an existing manifest without touching the workspace.

Usage:
  python3 tools/fsr4/extract_weights.py                 # extract + write manifest
  python3 tools/fsr4/extract_weights.py --verify        # verify existing files
  python3 tools/fsr4/extract_weights.py --list          # print the 78 entries
  python3 tools/fsr4/extract_weights.py --variant fsr4_model_v07_i8_balanced \
          --resolution 1080 --weights-dir tools/fsr4/weights
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import parse_hlsl as P  # noqa: E402


def load_source(variant: str, res: int):
    parsed = P.parse_variant(variant, res)
    shader_dir = P.SHADER_ROOT / variant
    init_path = shader_dir / "initializers.bin"
    init_bytes = init_path.read_bytes() if init_path.exists() else None
    hlsl_sha = hashlib.sha256(parsed["hlsl_path"].read_bytes()).hexdigest()
    init_sha = hashlib.sha256(init_bytes).hexdigest() if init_bytes is not None else None
    return parsed, init_bytes, hlsl_sha, init_sha


def build_manifest(variant: str, res: int, hlsl_sha: str, init_bytes, init_sha: str,
                   entries: list[dict]) -> dict:
    total = sum(e["bytes"] for e in entries)
    return dict(
        schema="fsr4-weights/1",
        variant=variant,
        resolution=res,
        source=dict(
            shader_dir=str(P.SHADER_ROOT / variant),
            passes=f"passes_{res}.hlsl",
            hlsl_sha256=hlsl_sha,
            initializers_bin="initializers.bin",
            initializers_bytes=len(init_bytes) if init_bytes is not None else None,
            initializers_sha256=init_sha,
            initializers_note=("bytes 0..9855 are an unreferenced prefix; slices below are contiguous "
                               "from 9856 to EOF"),
        ),
        count=len(entries),
        total_bytes=total,
        weights=entries,
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--variant", default=P.DEFAULT_VARIANT)
    ap.add_argument("--resolution", type=int, default=P.DEFAULT_RES, choices=[1080, 2160, 4320])
    ap.add_argument("--weights-dir", type=Path, default=P.DEFAULT_WEIGHTS_DIR)
    ap.add_argument("--manifest", type=Path, default=None,
                    help="manifest path (default: <weights-dir>/manifest.json)")
    ap.add_argument("--verify", action="store_true",
                    help="verify existing files + manifest against a fresh extraction (no writes)")
    ap.add_argument("--list", action="store_true", help="print the manifest entries")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    manifest_path = args.manifest or (args.weights_dir / "manifest.json")
    parsed, init_bytes, hlsl_sha, init_sha = load_source(args.variant, args.resolution)

    if args.verify:
        if not args.weights_dir.exists() or not manifest_path.exists():
            print(f"error: {args.weights_dir} / {manifest_path} not found; run without --verify first",
                  file=sys.stderr)
            return 2
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory(prefix="fsr4_weights_") as tmp:
            tmpdir = Path(tmp)
            fresh = P.extract_weights(parsed["passes"], init_bytes, tmpdir, args.variant)
            fresh_manifest = build_manifest(args.variant, args.resolution, hlsl_sha, init_bytes,
                                            init_sha, fresh)
            errors = []
            if old.get("count") != fresh_manifest["count"]:
                errors.append(f"count {old.get('count')} != {fresh_manifest['count']}")
            old_by_file = {e["file"]: e for e in old.get("weights", [])}
            for e in fresh_manifest["weights"]:
                o = old_by_file.get(e["file"])
                if o is None:
                    errors.append(f"{e['file']}: missing from manifest")
                    continue
                for k in ("sha256", "bytes", "dtype", "pass_idx", "role", "scale", "logical"):
                    if o.get(k) != e.get(k):
                        errors.append(f"{e['file']}: {k} {o.get(k)!r} != {e.get(k)!r}")
                disk = args.weights_dir / e["file"]
                if not disk.exists():
                    errors.append(f"{e['file']}: missing on disk")
                elif hashlib.sha256(disk.read_bytes()).hexdigest() != e["sha256"]:
                    errors.append(f"{e['file']}: disk sha256 mismatch")
            for f in old_by_file:
                if f not in {e["file"] for e in fresh_manifest["weights"]}:
                    errors.append(f"{f}: extra entry in old manifest")
            if errors:
                for e in errors:
                    print(f"VERIFY FAIL: {e}", file=sys.stderr)
                return 1
            if hlsl_sha != old.get("source", {}).get("hlsl_sha256"):
                print("WARN: hlsl sha256 differs from manifest source", file=sys.stderr)
            if not args.quiet:
                print(f"OK: {len(fresh_manifest['weights'])} weights, {fresh_manifest['total_bytes']} bytes, "
                      f"sha256/bytes/scale/shape all match {manifest_path}")
            return 0

    args.weights_dir.mkdir(parents=True, exist_ok=True)
    entries = P.extract_weights(parsed["passes"], init_bytes, args.weights_dir, args.variant)
    manifest = build_manifest(args.variant, args.resolution, hlsl_sha, init_bytes, init_sha, entries)
    manifest_path.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    # keep model.json weights_manifest in sync when it exists
    if not args.quiet:
        print(f"extracted {manifest['count']} weights ({manifest['total_bytes']} bytes) -> {args.weights_dir}")
        print(f"wrote {manifest_path}")
        if args.list:
            for e in entries:
                print(f"  {e['file']:32s} {e['dtype']:8s} {str(e['logical']):18s} "
                      f"scale={e['scale']} origin={e['origin']}")
    elif args.list:
        for e in entries:
            print(f"  {e['file']:32s} {e['dtype']:8s} {str(e['logical']):18s} "
                  f"scale={e['scale']} origin={e['origin']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
