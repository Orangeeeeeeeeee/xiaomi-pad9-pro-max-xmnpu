#!/usr/bin/env python3
"""xmnpu_fp8_decode.py -- FP8 format utilities for FSR 4.1.0 / 4.0.2 weight analysis.

Documented formats (pure Python, stdlib only):
  * e4m3fn : OCP FP8 E4M3FN (bias 7, exp=15 mant=7 -> NaN, no Inf, max 448). This is
             the format used by RDNA4/AMD WMMA DataFormat_FP8 and by most ML FP8
             toolchains (torch.float8_e4m3fn).
  * e5m2   : OCP FP8 E5M2 (bias 15, exp=31 mant=0 -> Inf, mant!=0 -> NaN).
  * e4m3_ext : analytical E4M3 without NaN (exp=15 finite, max 480). Provided only to
             test the "4.1.0 uses all 256 codes including 0x7f/0xff" hypothesis.
  * e4m3fnuz : OCP E4M3FNUZ (bias 8, 0x80 NaN, max 240; no negative zero).

The tool is read-only and deterministic; it is used by notes/xmnpu-fp8-analysis.md.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

FORMATS = ("e4m3fn", "e5m2", "e4m3_ext", "e4m3fnuz")


def _build_table(fmt: str) -> list[float]:
    if fmt not in FORMATS:
        raise ValueError(f"unknown fp8 format: {fmt} (choose {FORMATS})")
    out: list[float] = []
    for code in range(256):
        sign = -1.0 if (code & 0x80) else 1.0
        if fmt == "e4m3fn":
            exp = (code >> 3) & 0x0F
            man = code & 0x07
            if exp == 15 and man == 7:
                val = float("nan")
            elif exp == 0:
                val = math.ldexp(man / 8.0, -6)
            else:
                val = math.ldexp(1.0 + man / 8.0, exp - 7)
        elif fmt == "e4m3_ext":
            exp = (code >> 3) & 0x0F
            man = code & 0x07
            if exp == 0:
                val = math.ldexp(man / 8.0, -6)
            else:
                val = math.ldexp(1.0 + man / 8.0, exp - 7)
        elif fmt == "e4m3fnuz":
            exp = (code >> 3) & 0x0F
            man = code & 0x07
            if code == 0x80:
                val = float("nan")
            elif exp == 0:
                val = math.ldexp(man / 8.0, -7)
            else:
                val = math.ldexp(1.0 + man / 8.0, exp - 8)
        else:  # e5m2
            exp = (code >> 2) & 0x1F
            man = code & 0x03
            if exp == 31:
                val = float("inf") if man == 0 else float("nan")
            elif exp == 0:
                val = math.ldexp(man / 4.0, -14)
            else:
                val = math.ldexp(1.0 + man / 4.0, exp - 15)
        out.append(math.copysign(val, sign) if not math.isnan(val) else val)
    return out


_TABLES = {fmt: _build_table(fmt) for fmt in FORMATS}


def fp8_table(fmt: str = "e4m3fn") -> list[float]:
    """Return the 256-entry decode table for fmt."""
    return list(_TABLES[fmt])


def fp8_decode(data: bytes | bytearray | memoryview, fmt: str = "e4m3fn") -> list[float]:
    """Decode packed FP8 bytes to a list of Python floats."""
    table = _TABLES[fmt]
    return [table[b] for b in data]


def fp8_encode(values, fmt: str = "e4m3fn", saturate: bool = True) -> bytes:
    """Round-to-nearest-even encode of floats to FP8 codes (finite saturation)."""
    table = _TABLES[fmt]
    finite_codes = [c for c, v in enumerate(table) if math.isfinite(v)]
    finite_pairs = [(v, c) for c in finite_codes for v in (table[c],)]
    nan_code = 0x7F if fmt in ("e4m3fn", "e5m2") else 0x80
    out = bytearray()
    for x in values:
        x = float(x)
        if math.isnan(x):
            out.append(nan_code)
            continue
        if math.isinf(x):
            if fmt == "e5m2":
                out.append(0x7C if x > 0 else 0xFC)
            else:
                out.append(0x7E if x > 0 else 0xFE)
            continue
        # Exact representation: prefer the matching code (handles -0.0 via sign).
        best_code = None
        best_val = None
        best_key = None
        for code in finite_codes:
            v = table[code]
            if math.copysign(1.0, v) != math.copysign(1.0, x) and x != 0.0:
                continue
            if x == 0.0:
                # +0 -> 0x00, -0 -> 0x80 (if present), never a subnormal for zero
                if v == 0.0 and math.copysign(1.0, v) == math.copysign(1.0, x):
                    cand = (0.0, code & 1, code)
                    if best_key is None or cand < best_key:
                        best_key, best_code, best_val = cand, code, v
                continue
            err = abs(v - x)
            # nearest value, ties -> even code (prefer even mantissa)
            cand = (err, code & 1, code)
            if best_key is None or cand < best_key:
                best_key, best_code, best_val = cand, code, v
        if best_code is None:
            best_code = 0x00 if x == 0.0 and math.copysign(1.0, x) > 0 else (0x80 if x == 0.0 else 0x00)
        out.append(best_code)
    return bytes(out)


def fp8_zone(path: str | Path, offset: int = 7208, size: int = 122880) -> bytes:
    data = Path(path).read_bytes()
    return data[offset:offset + size]


def fp8_stats(data: bytes | bytearray, fmt: str = "e4m3fn") -> dict:
    vals = fp8_decode(data, fmt)
    codes = list(data)
    finite = [v for v in vals if math.isfinite(v)]
    nan = sum(1 for v in vals if math.isnan(v))
    inf = sum(1 for v in vals if math.isinf(v))
    uniq = sorted(set(codes))
    counts: dict[int, int] = {}
    for c in codes:
        counts[c] = counts.get(c, 0) + 1
    top = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:8]
    return {
        "bytes": len(data),
        "fmt": fmt,
        "unique_codes": len(uniq),
        "missing_codes": [c for c in range(256) if c not in counts],
        "zero_codes": counts.get(0, 0) + counts.get(0x80, 0),
        "nan": nan,
        "inf": inf,
        "finite": len(finite),
        "min": min(finite) if finite else None,
        "max": max(finite) if finite else None,
        "abs_max": max((abs(v) for v in finite), default=None),
        "mean": (sum(finite) / len(finite)) if finite else None,
        "std": (statistics.pstdev(finite)) if finite else None,
        "top_codes": [{"code": c, "hex": f"0x{c:02x}", "count": n,
                       "value": fp8_table(fmt)[c]} for c, n in top],
    }


def _selftest() -> int:
    ok = 0
    for fmt in FORMATS:
        table = _TABLES[fmt]
        assert len(table) == 256, fmt
        # sign symmetry for non-NaN values
        for c in range(128):
            a, b = table[c], table[c | 0x80]
            if fmt == "e4m3fnuz" and c == 0:
                continue  # 0x80 is NaN in FNUZ, no negative zero
            if math.isnan(a):
                assert math.isnan(b), (fmt, c)
            else:
                assert a == -b, (fmt, c, a, b)
        # roundtrip all finite codes through encode(decode)
        vals = [v for v in table if math.isfinite(v)]
        enc = fp8_encode(vals, fmt)
        dec = [table[c] for c in enc]
        for v, c, d in zip(vals, enc, dec):
            if v != d:
                # tolerate signed zero only
                assert v == 0.0 and d == 0.0, (fmt, v, c, d)
        ok += 1
    # Known canonical values.
    t = _TABLES["e4m3fn"]
    known = {0x00: 0.0, 0x01: 2.0 ** -9, 0x08: 2.0 ** -6, 0x38: 1.0, 0x7E: 448.0,
             0xB8: -1.0, 0x80: -0.0, 0x7F: float("nan"), 0xFF: float("nan")}
    for c, v in known.items():
        if math.isnan(v):
            assert math.isnan(t[c]), (hex(c), t[c])
        else:
            assert t[c] == v, (hex(c), t[c], v)
    t5 = _TABLES["e5m2"]
    known5 = {0x00: 0.0, 0x01: 2.0 ** -16, 0x3C: 1.0, 0x7C: float("inf"),
              0x7D: float("nan"), 0x7B: 57344.0, 0xFC: float("-inf")}
    for c, v in known5.items():
        if math.isnan(v):
            assert math.isnan(t5[c]), (hex(c), t5[c])
        else:
            assert t5[c] == v, (hex(c), t5[c], v)
    print(f"xmnpu_fp8_decode selftest PASS: {len(FORMATS)} formats, 256 codes, "
          f"known values, encode/decode roundtrip")
    return 0


def _parse_zone(spec: str) -> tuple[str, int, int]:
    parts = spec.split(":")
    path = parts[0]
    off = int(parts[1], 0) if len(parts) > 1 else 7208
    size = int(parts[2], 0) if len(parts) > 2 else 122880
    return path, off, size


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    st = sub.add_parser("stats")
    st.add_argument("blob", help="path, or path:offset:size")
    st.add_argument("--fmt", default="e4m3fn", choices=FORMATS)
    sub.add_parser("table").add_argument("--fmt", default="e4m3fn", choices=FORMATS)
    a = ap.parse_args(argv)
    if a.cmd == "selftest":
        return _selftest()
    if a.cmd == "table":
        for c, v in enumerate(fp8_table(a.fmt)):
            print(f"0x{c:02x} {c:3d} {v!r}")
        return 0
    path, off, size = _parse_zone(a.blob)
    data = fp8_zone(path, off, size)
    print(json.dumps(fp8_stats(data, a.fmt), indent=2))
    return 0


if __name__ == "__main__":
    if len(sys.argv) == 1:
        sys.exit(_selftest())
    sys.exit(main())
