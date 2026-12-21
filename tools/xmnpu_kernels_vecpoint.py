#!/usr/bin/env python3
"""Fixed 512-lane f32 pointwise TileIR kernels for large fma_f32 / scale_f32.

Task-74 Phase 1 (notes/xmnpu-tileir-vecpoint.md):
  GC routes existing IR ops `fma_f32` / `scale_f32` with len > 4096 to the
  two fixed kernels in `tile_pointwise_f32.elf` (artifacts/xmnpu/kernels/):
    tile_6d9f40a85c : y = f32(f32(a * p6) + p7)   (p6=scale bits, p7=bias bits)
    tile_ed0fe47577 : y = f32(a * p6)             (p6=scale bits; signed zero kept)
  Phase 2 (routing `_fma32_par` large lengths back to `fma_f32` instead of
  elem_affine_f32) is deferred by lead.

The ELF bytes are a deterministic function of xmnpu_tileir.pointwise +
xmnpu_tileir.elf_bytes_for_funcs(module_name="tile_pointwise_f32.mida").
The fixed kernel names are those generated at R=1 (n=512) and are reused for
every R: the generated kernel texts are byte-identical across R, and R is
carried by the plan's TMA descriptors (P1={512,R,1}, P2={512,R,1,1}).

Plan/TMA contract for every routed node:
  a/out buffers : R*512*4 bytes (R=ceil(L/512), 1<=R<=65535)
  3 TMA descd.  : gid0=a (fmt3 f32), gid1=a dummy (kernel only loads a),
                  gid2=out (fmt3), P1={512,R,1}, P2={512,R,1,1}, P3={512,1,1,1}
  3 u32 args    : p6=scale bits, p7=bias bits (affine) / 0 (scale), p8=0
  extra         : block=512 dispatch=R traversal=0 shared=0x20000
Tails (L % 512 != 0): each lane is independent; only the first L output
elements are meaningful. Input padding lanes may hold arbitrary bytes; output
tail lanes are not part of the logical result.
"""
import argparse
import hashlib
import json
import os
import sys

_TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)
import xmnpu_tileir as T  # noqa: E402

ELF_NAME = "tile_pointwise_f32.elf"
MODULE_NAME = "tile_pointwise_f32.mida"
DEFAULT_PATH = os.path.join(os.path.dirname(_TOOLS_DIR), "artifacts", "xmnpu",
                            "kernels", ELF_NAME)

WIDTH = 512
THRESHOLD = 4096          # route iff len > THRESHOLD (matches XOPS._FMA32_PAR_MIN_LEN)
MAX_ROWS = 65535          # TMA shape u16 limit
ELEM_BYTES = 4

KERNEL_AFFINE = "tile_6d9f40a85c"   # y = f32(f32(a*p6) + p7)
KERNEL_SCALE = "tile_ed0fe47577"    # y = f32(a*p6)

ELF_SIZE = 3936
ELF_SHA256 = "192de77ff9f2509bf8570653a846f87ff57660a6ed2562672e9bbea93ee34cfb"
ELF_MD5 = "46b967f676c5bf53d2b417231f7c44bd"

_EXPR_AFFINE = T.add(T.mul(T.ld("a"), T.param(6)), T.param(7))
_EXPR_SCALE = T.mul(T.ld("a"), T.param(6))


def affine_func():
    """TileIR v1 pointwise function for y=f32(a*scale+bias), p6=scale p7=bias."""
    return T.pointwise("tile_affine_f32", "f32", WIDTH, _EXPR_AFFINE,
                       width=WIDTH, in_dtype="f32", out_dtype="f32",
                       compute="f32", params=[6, 7])


def scale_func():
    """TileIR v1 pointwise function for y=f32(a*scale), p6=scale (no bias)."""
    return T.pointwise("tile_scale_f32", "f32", WIDTH, _EXPR_SCALE,
                       width=WIDTH, in_dtype="f32", out_dtype="f32",
                       compute="f32", params=[6])


def build_funcs():
    return affine_func(), scale_func()


def build_info():
    """Return {elf, bytes, sha256, md5, kernels, expected_kernels, words...}."""
    fa, fs = build_funcs()
    names = [T.func_kernel_name(fa), T.func_kernel_name(fs)]
    data = T.elf_bytes_for_funcs([fa, fs], module_name=MODULE_NAME)
    wa = T.kernel_words(fa)
    ws = T.kernel_words(fs)
    return {
        "elf": ELF_NAME,
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "md5": hashlib.md5(data).hexdigest(),
        "kernels": names,
        "expected_kernels": [KERNEL_AFFINE, KERNEL_SCALE],
        "words": [len(wa[0]), len(ws[0])],
        "data": data,
    }


def build_elf_bytes():
    info = build_info()
    if info["kernels"] != [KERNEL_AFFINE, KERNEL_SCALE]:
        raise RuntimeError("unexpected kernel names: %r" % (info["kernels"],))
    return info["data"]


def write_elf(path=None):
    """Write the deterministic ELF (default artifacts/xmnpu/kernels/) and return info."""
    path = path or DEFAULT_PATH
    info = build_info()
    data = info.pop("data")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as fp:
        fp.write(data)
    info["path"] = path
    return info


def verify_file(path=None):
    """Byte-exact provenance check: candidate must equal the builder's ELF bytes."""
    path = path or DEFAULT_PATH
    info = build_info()
    data = info.pop("data")
    try:
        with open(path, "rb") as fp:
            got = fp.read()
    except OSError as exc:
        return {"path": path, "ok": False, "error": str(exc)}
    got_sha = hashlib.sha256(got).hexdigest()
    return {
        "path": path,
        "ok": bool(got == data and len(got) == ELF_SIZE and got_sha == ELF_SHA256),
        "bytes": len(got),
        "sha256": got_sha,
        "size_match": len(got) == ELF_SIZE,
        "sha_match": got_sha == ELF_SHA256,
        "byte_exact": got == data,
        "kernels": info["kernels"],
        "kernel_names_match": info["kernels"] == [KERNEL_AFFINE, KERNEL_SCALE],
    }


def should_route(op, nd):
    """True iff GC should route this node to the fixed TileIR ELF (Phase 1)."""
    if op not in ("fma_f32", "scale_f32"):
        return False
    try:
        length = int(nd.get("len", 1))
    except (TypeError, ValueError):
        return False
    return length > THRESHOLD


def route_geometry(length):
    """Validate logical length and return (R, need_bytes)."""
    if int(length) <= 0:
        raise ValueError("len must be > 0, got %r" % (length,))
    R = (int(length) + WIDTH - 1) // WIDTH
    if R > MAX_ROWS:
        raise ValueError("len=%d needs R=%d rows > TMA u16 limit %d"
                         % (int(length), R, MAX_ROWS))
    return R, R * WIDTH * ELEM_BYTES


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--write", nargs="?", const=DEFAULT_PATH, metavar="PATH",
                    help="write builder ELF (default: artifacts/xmnpu/kernels/%s)" % ELF_NAME)
    ap.add_argument("--check", nargs="?", const=DEFAULT_PATH, metavar="PATH",
                    help="byte-exact verify an ELF (default artifact path)")
    ns = ap.parse_args()
    if ns.write is not None:
        print(json.dumps(write_elf(ns.write), indent=2))
    if ns.check is not None:
        res = verify_file(ns.check)
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 1
    info = build_info()
    info.pop("data")
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
