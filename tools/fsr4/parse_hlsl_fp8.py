#!/usr/bin/env python3
"""Parser for the FidelityFX FSR4 fp8_no_scale ML2Code shader.

Parses ``fsr4_model_v07_fp8_no_scale_passes_1080.hlsl`` (binary solver SDK
2.0.0) into a small IR describing the 14 main model passes:

    {"passes": {idx: {"index", "op", "template", "scales", "input", "skip",
                       "weights", "biases", "output", "args"}},
     "tensors": {name: meta}}

Each tensor meta is a plain dict:
    {"name", "type", "dtype", "logical", "strides", "offset", "scale",
     "storage", "buffer"}

``dtype`` is one of ``fp8``, ``f16``, ``f32``, ``i8``, ``i32``.
Weight / bias tensors live in the concatenated ``initializers.bin`` blob
(``InitializerBuffer``); activation tensors live in the scratch buffer and
are described only for shape/dtype (offsets are informative).

The parser deliberately understands only the small C++ subset used by the
ML2Code output: field-labelled aggregate initialisers and the helper-variable
form used for scratch slices.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SDK_SHADER_DIR = (ROOT / "artifacts/web/fsr4/fsr4-sdk-2.0.0/Kits/FidelityFX/"
                  "upscalers/fsr4/internal/shaders")
PASSES_PATH = SDK_SHADER_DIR / "fsr4_model_v07_fp8_no_scale_passes_1080.hlsl"
PRESET_PREFIX = "fsr4_model_v07_fp8_no_scale_"
# The SDK ships 6 fp8 variant directories. Note: the lead's brief said "dr"
# does not exist; the actual DRS directory is spelled "drs" and does exist.
PRESETS = ("balanced", "drs", "native", "performance", "quality", "ultraperf")

OPS = (
    "Conv2D_k2s2b",
    "ConvNextBlock",
    "FusedConv2D_k2s2b_QuantizedOutput",
    "FasterNetBlock",
    "FNB_CT2D_ADD",
    "CNB_CT2D",
)

# number of tensors following the leading float scale arguments for each op
OP_LAYOUT = {
    "Conv2D_k2s2b": ("in", "w0", "b0", "out"),
    "ConvNextBlock": ("in", "w0", "b0", "w1", "b1", "w2", "b2", "out"),
    "FusedConv2D_k2s2b_QuantizedOutput": ("in", "w0", "b0", "out"),
    "FasterNetBlock": ("in", "w0", "b0", "w1", "b1", "w2", "b2", "out"),
    "FNB_CT2D_ADD": ("in", "skip", "w0", "b0", "w1", "b1", "w2", "b2",
                      "w3", "b3", "out"),
    "CNB_CT2D": ("in", "w0", "b0", "w1", "b1", "w2", "b2", "w3", "b3", "out"),
}

_FLOAT_RE = re.compile(r"^[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?[fF]?$")
_UINT_RE = re.compile(r"^(uint[234]|int[234])\(([^)]*)\)$")


def initializer_path(preset: str = "balanced") -> Path:
    if preset not in PRESETS:
        raise ValueError("unknown fp8 preset %r (choose from %s)"
                         % (preset, ", ".join(PRESETS)))
    return SDK_SHADER_DIR / (PRESET_PREFIX + preset) / "initializers.bin"


def load_initializers(preset: str = "balanced") -> bytes:
    return initializer_path(preset).read_bytes()


def _parse_pairs(body: str):
    """Field-labelled aggregate body -> {field: expr}."""
    out = {}
    for line in body.splitlines():
        line = line.strip()
        if not line:
            continue
        m = re.match(r"^(.*?),\s*//\s*(\w+)\s*$", line)
        if not m:
            continue
        expr = m.group(1).strip()
        field = m.group(2)
        if expr.startswith("+") or expr.endswith("+"):
            continue
        out[field] = expr
    return out


def _eval_ints(expr: str):
    expr = expr.strip()
    m = _UINT_RE.match(expr)
    if m:
        return [int(x.strip()) for x in m.group(2).split(",") if x.strip()]
    if re.match(r"^[+-]?\d+$", expr):
        return int(expr)
    raise ValueError("cannot eval integer expr %r" % expr)


def _dtype_of(type_name: str) -> str:
    t = type_name.replace("QuantizedTensor", "Tensor")
    if "Tensor4f8" in t or "Tensor3f8" in t:
        return "fp8"
    if "Tensor3h" in t or "Tensor4h" in t or "Tensor1h" in t:
        return "f16"
    if "Tensor4f" in t or "Tensor3f" in t or "Tensor1f" in t:
        return "f32"
    if "Tensor3i8" in t or "Tensor4i8" in t or "Tensor1i8" in t:
        return "i8"
    if "Tensor3i32" in t or "Tensor1i32" in t:
        return "i32"
    raise ValueError("unknown tensor type %r" % type_name)


def _slice_pass_blocks(text: str):
    """Yield (index, is_post, block_text) for every MLSR_PASS_* block."""
    lines = text.splitlines()
    starts = []
    for i, line in enumerate(lines):
        m = re.match(r"#ifdef\s+MLSR_PASS_(\d+)(_POST)?\s*$", line.strip())
        if m:
            starts.append((i, int(m.group(1)), bool(m.group(2))))
    for n, (i, idx, post) in enumerate(starts):
        j = starts[n + 1][0] if n + 1 < len(starts) else len(lines)
        yield idx, post, "\n".join(lines[i:j])


def _parse_block_tensors(block: str, tensors: dict):
    # helper scalar/vector variables (scratch activation slices etc.)
    helpers = {}
    for m in re.finditer(r"const\s+(uint[234]|int[234])\s+(logicalSize|storageSize|"
                         r"tensorByteStrides|groupSize|paddingBegin|paddingEnd)_(\w+)\s*=\s*"
                         r"(?:uint[234]|int[234])\(([^)]*)\)\s*;", block):
        _, kind, name, vals = m.groups()
        if kind == "logicalSize":
            helpers.setdefault(name, {})["logical"] = [int(x) for x in vals.split(",")]
        elif kind == "tensorByteStrides":
            helpers.setdefault(name, {})["strides"] = [int(x) for x in vals.split(",")]
        elif kind == "storageSize":
            helpers.setdefault(name, {})["storage"] = [int(x) for x in vals.split(",")]
    # base offset of threadGroupByteOffsetInTensor_<name>
    for m in re.finditer(r"const\s+int\s+threadGroupByteOffsetInTensor_(\w+)\s*=\s*"
                         r"dot\([^;]*?\)\s*\+\s*(\d+)\s*;", block):
        helpers.setdefault(m.group(1), {})["offset_base"] = int(m.group(2))
    for m in re.finditer(r"const\s+int\s+threadGroupByteOffsetInTensor_(\w+)\s*=\s*"
                         r"dot\([^;]*?\)\s*;", block):
        helpers.setdefault(m.group(1), {}).setdefault("offset_base", 0)
    # quantization scales
    for m in re.finditer(r"const\s+float\s+quantizationScale_(\w+)\s*=\s*([^;]+);", block):
        try:
            helpers.setdefault(m.group(1), {})["scale"] = float(m.group(2))
        except ValueError:
            pass
    # buffers
    for m in re.finditer(r"const\s+(?:RW)?BufferStorage\s+storage_(\w+)\s*=\s*\{\s*(\w+)\s*\};", block):
        helpers.setdefault(m.group(1), {})["buffer"] = m.group(2)

    # 1) field-labelled struct declarations
    for m in re.finditer(r"const\s+((?:Quantized)?Tensor\w+)\s*(?:<[^>]*>)?\s+"
                         r"(\w+)\s*=\s*\{(.*?)\}\s*;", block, re.S):
        typ, name, body = m.group(1), m.group(2), m.group(3)
        if "//" not in body:
            continue  # helper-variable form, handled below
        fields = _parse_pairs(body)
        if "logicalSize" not in fields:
            continue
        meta = {"name": name, "type": typ, "dtype": _dtype_of(typ), "buffer": None}
        for key in ("logicalSize", "storageSize", "storageByteStrides"):
            if key in fields:
                v = _eval_ints(fields[key])
                dst = {"logicalSize": "logical", "storageSize": "storage",
                       "storageByteStrides": "strides"}[key]
                meta[dst] = v
        if "threadGroupStorageByteOffset" in fields:
            f = fields["threadGroupStorageByteOffset"]
            try:
                meta["offset"] = _eval_ints(f)
            except ValueError:
                meta["offset"] = None
        if "quantizationScale" in fields:
            try:
                meta["scale"] = float(fields["quantizationScale"].rstrip("fF"))
            except ValueError:
                pass
        else:
            meta["scale"] = None
        # storage var: last body line refers to storage_xxx (possibly with braces)
        sm = re.search(r"storage_(\w+)\s*,?\s*$", fields.get("storage", "")
                       if "storage" in fields else body.strip().splitlines()[-1])
        if not sm:
            body_lines = [x.strip() for x in body.strip().splitlines() if x.strip()]
            sm = re.search(r"storage_(\w+)", body_lines[-1]) if body_lines else None
        if sm:
            meta["storage_var"] = sm.group(1)
            meta["buffer"] = helpers.get(sm.group(1), {}).get("buffer")
        tensors[name] = meta

    # 2) helper-variable struct declarations (activation slices)
    for m in re.finditer(r"const\s+((?:Quantized)?Tensor\w+)\s*(?:<[^>]*>)?\s+"
                         r"(\w+)\s*=\s*\{(.*?)\}\s*;", block, re.S):
        typ, name, body = m.group(1), m.group(2), m.group(3)
        if "//" in body:
            continue
        args = [x.strip() for x in re.split(r",(?![^()]*\))", " ".join(body.split())) if x.strip()]
        if not args:
            continue
        fields = None
        # first token is logicalSize_<name>
        if args[0].startswith("logicalSize_"):
            suffix = args[0][len("logicalSize_"):]
            h = helpers.get(suffix, {})
            if "logical" not in h:
                continue
            fields = h
        # fallback: field-labelled may be split with trailing spaces; skip otherwise
        if fields is None:
            continue
        meta = {"name": name, "type": typ, "dtype": _dtype_of(typ),
                "logical": fields.get("logical"),
                "strides": fields.get("strides"),
                "storage": fields.get("storage"),
                "offset": fields.get("offset_base"),
                "scale": fields.get("scale"),
                "buffer": None}
        # storage is the arg mentioning storage_<name>
        for a in args:
            sm = re.search(r"storage_(\w+)", a)
            if sm:
                meta["storage_var"] = sm.group(1)
                meta["buffer"] = helpers.get(sm.group(1), {}).get("buffer")
        # explicit constant offset in args (e.g. threadGroupByteOffset... + 16684928)
        for a in args:
            mm = re.search(r"\+\s*(\d+)\s*$", a)
            if mm and meta["offset"] is not None:
                meta["offset"] = meta["offset"] + int(mm.group(1))
                break
        tensors[name] = meta


def _split_args(s: str):
    out, depth, cur = [], 0, []
    for ch in s:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == "," and depth == 0:
            out.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if "".join(cur).strip():
        out.append("".join(cur).strip())
    return out


def parse_file(path: str | os.PathLike | None = None) -> dict:
    """Parse the HLSL file into {'passes': ..., 'tensors': ...}."""
    path = Path(path or PASSES_PATH)
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    passes = {}
    tensors = {}
    blocks = list(_slice_pass_blocks(text))
    # process all blocks first so tensors defined in a pass are available to
    # that pass's calls (each pass block is self contained anyway).
    for idx, post, block in blocks:
        _parse_block_tensors(block, tensors)
        if post:
            continue
        calls = []
        for m in re.finditer(r"^\s*([A-Za-z_]\w*)\s*(?:<([^>\n]*)>)?\s*\(([^;]*?)\)\s*;",
                             block, re.M | re.S):
            name, tmpl, argstr = m.group(1), m.group(2), m.group(3)
            if name not in OPS:
                continue
            # calls in ML2Code are single line; guard against newline spans
            if "\n" in argstr:
                continue
            raw = _split_args(argstr)
            scales = []
            rest = []
            for a in raw:
                if not rest and _FLOAT_RE.match(a):
                    scales.append(float(a.rstrip("fF")))
                else:
                    rest.append(a)
            # drop trailing computeShaderParams
            if rest and rest[-1] == "computeShaderParams":
                rest = rest[:-1]
            calls.append({"op": name, "template": [x.strip() for x in tmpl.split(",")]
                          if tmpl else [], "scales": scales, "tensor_names": rest})
        # there should be exactly one model op call per main pass
        if len(calls) != 1:
            # allow multiple identical? report clearly
            raise ValueError("pass %d: expected 1 op call, got %d (%s)"
                             % (idx, len(calls), [c["op"] for c in calls]))
        c = calls[0]
        layout = OP_LAYOUT[c["op"]]
        if len(c["tensor_names"]) != len(layout):
            raise ValueError("pass %d op %s: %d tensors for layout %s"
                             % (idx, c["op"], len(c["tensor_names"]), layout))
        named = []
        for n in c["tensor_names"]:
            if n not in tensors:
                raise ValueError("pass %d op %s: unknown tensor %r"
                                 % (idx, c["op"], n))
            named.append(tensors[n])
        entry = {"index": idx, "op": c["op"], "template": c["template"],
                 "scales": c["scales"], "tensor_names": c["tensor_names"]}
        for key, nm in zip(layout, named):
            entry[key] = nm
        entry["input"] = entry.pop("in")
        entry["output"] = entry.pop("out")
        entry["weights"] = []
        entry["biases"] = []
        for i in range(16):
            wk, bk = "w%d" % i, "b%d" % i
            if wk in entry:
                entry["weights"].append(entry.pop(wk))
            if bk in entry:
                entry["biases"].append(entry.pop(bk))
        passes[idx] = entry
    return {"passes": passes, "tensors": tensors}


def extract_tensor(meta: dict, init_buf: bytes):
    """Extract a tensor's values from initializers.bin as a NumPy array.

    FP8 tensors are returned as raw uint8 (caller decodes with
    xmnpu_fp8_decode); f16/f32 are returned as float16/float32.
    Shapes follow the HLSL ``logicalSize`` order.
    """
    import numpy as np
    import xmnpu_fp8_decode as F8

    logical = meta["logical"]
    shape = (int(logical),) if isinstance(logical, int) else tuple(int(x) for x in logical)
    strides = [int(meta["strides"])] if isinstance(meta["strides"], int) else \
        [int(x) for x in meta["strides"]]
    base = int(meta["offset"] or 0)
    raw = np.frombuffer(init_buf, dtype=np.uint8)
    coords = np.indices(shape, dtype=np.int64)
    offs = np.full(shape, base, dtype=np.int64)
    for i in range(len(shape)):
        offs = offs + coords[i] * strides[i]
    if offs.max() >= len(raw) or offs.min() < 0:
        raise ValueError("tensor %s offset out of range (%d..%d / %d)"
                         % (meta["name"], offs.min(), offs.max(), len(raw)))
    dt = meta["dtype"]
    if dt == "fp8":
        return raw[offs]
    if dt == "i8":
        return raw[offs].view(np.int8)
    if dt == "f16":
        b = np.stack([raw[offs + k] for k in range(2)], axis=-1)
        return np.ascontiguousarray(b).view(np.float16).reshape(shape)
    if dt == "f32":
        b = np.stack([raw[offs + k] for k in range(4)], axis=-1)
        return np.ascontiguousarray(b).view(np.float32).reshape(shape)
    raise ValueError("unsupported dtype %r" % dt)


if __name__ == "__main__":
    import sys
    p = parse_file(sys.argv[1] if len(sys.argv) > 1 else None)
    print("passes:", len(p["passes"]), "tensors:", len(p["tensors"]))
    for i in sorted(p["passes"]):
        e = p["passes"][i]
        print("pass%-2d %-35s tmpl=%-7s scales=%s in=%s out=%s outdtype=%s weights=%d biases=%d"
              % (i, e["op"], e["template"], e["scales"],
                 e["input"]["logical"], e["output"]["logical"],
                 e["output"]["dtype"], len(e["weights"]), len(e["biases"])))
        if "skip" in e:
            print("        skip=%s" % (e["skip"]["logical"],))
