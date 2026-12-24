#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""xmnpu_onnx_min.py - minimal ONNX (protobuf) frontend for the self-hosted
xmnpu graph compiler (tools/xmnpu_graph_compiler.py).

No third-party `onnx` package is needed: this file contains a tiny protobuf
wire decoder (and encoder for the selftest model).

Supported ONNX ops (tensors treated as flat contiguous buffers):
  Add, Sub, Mul, Min, Max   (f32 elementwise; input element counts must match)
  Relu, Neg, Abs, Identity  (f32)
  QuantizeLinear(x, scale[, zp]) -> u8   (per-tensor; y = clamp(rint(x/scale)+zp))
  DequantizeLinear(x, scale[, zp]) -> f32

Layout notes / limits (also in notes/xmnpu-onnx-frontend.md):
  * f32 tensors are packed little-endian 4-byte elements.
  * u8 quantized tensors use the xmnpu "4-byte lane" layout produced by our
    quant_u8 kernel: element i lives in byte 4*i (other 3 lane bytes padding).
  * QuantizeLinear needs numel <= 1365: the graph compiler sizes the quant_u8
    output buffer as len+4096 bytes (it expects the sparse layout for small
    graphs; a larger deviceless test is not covered by that buffer formula).
  * Conv (f16, symmetric pads, strides=1, dilations=1, square kernel) and
    QLinearConv (i8 symmetric per-tensor/per-channel) are supported; see
    notes/xmnpu-onnx-frontend.md and notes/xmnpu-conv-raw.md for device-probed
    C/OC constraints.  MatMul/Reshape/reductions are not supported.
  * IR inputs with init "hex:<bytes>" are constants (ONNX initializers).
    The device plan writer downgrades hex to "in"; emit `--emit-in-files DIR`
    and pass `xmnpu_kgraph_run --in-file NAME:DIR/NAME.bin` on device.
    (The emitted files are zero-padded to the compiled buffer size.)
"""
import argparse, json, os, struct, sys
import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xmnpu_graph_compiler as GC

DT_F32 = 1


# ---------------------------------------------------------------- protobuf wire
def _rv(b, i):
    r = 0; s = 0
    while True:
        c = b[i]; i += 1
        r |= (c & 0x7F) << s
        if c < 0x80:
            return r, i
        s += 7


def _fields(b):
    i = 0; out = []
    while i < len(b):
        k, i = _rv(b, i); f = k >> 3; w = k & 7
        if w == 0:
            v, i = _rv(b, i)
        elif w == 1:
            v = b[i:i+8]; i += 8
        elif w == 2:
            l, i = _rv(b, i); v = b[i:i+l]; i += l
        elif w == 5:
            v = b[i:i+4]; i += 4
        else:
            raise ValueError("unsupported protobuf wire type %d" % w)
        out.append((f, w, v))
    return out


def _ev(v):
    v = int(v) & 0xFFFFFFFFFFFFFFFF
    o = bytearray()
    while True:
        c = v & 0x7F; v >>= 7
        if v:
            o.append(c | 0x80)
        else:
            o.append(c); return bytes(o)


def _fv(f, v):
    return _ev((f << 3) | 0) + _ev(v)


def _fb(f, b):
    return _ev((f << 3) | 2) + _ev(len(b)) + b


def _unpack_i64(b):
    out = []; i = 0
    while i < len(b):
        v, i = _rv(b, i); out.append(v)
    return out


def parse_tensor(msg):
    t = {"dims": [], "dtype": 0, "name": "", "raw": b"", "fdata": [], "idata": []}
    packed_dims = []
    for f, w, v in _fields(msg):
        if f == 1:
            if w == 0:
                t["dims"].append(v)
            else:
                packed_dims += _unpack_i64(v)
        elif f == 2:
            t["dtype"] = v
        elif f == 4:
            if w == 2:
                t["fdata"] += list(struct.unpack("<%df" % (len(v) // 4), v))
            else:
                t["fdata"].append(struct.unpack("<f", v)[0])
        elif f == 5:
            if w == 2:
                t["idata"] += _unpack_i64(v)
            else:
                t["idata"].append(v)
        elif f == 7:
            if w == 2:
                t["idata"] += _unpack_i64(v)
            else:
                t["idata"].append(v)
        elif f == 8:
            t["name"] = v.decode("utf-8", "replace")
        elif f == 9:
            t["raw"] = bytes(v)
    if packed_dims:
        t["dims"] = packed_dims
    return t


def tensor_bytes(t):
    """(dtype, raw bytes or list of ints, numel) for supported initializers."""
    dt = t["dtype"]
    if dt == DT_F32:
        raw = t["raw"] if t["raw"] else np.array(t["fdata"], dtype=np.float32).tobytes()
        return dt, raw, len(raw) // 4
    if dt == 2:
        raw = t["raw"] if t["raw"] else bytes(x & 0xFF for x in t["idata"])
        return dt, raw, len(raw)
    if dt == 10:
        if t["raw"]:
            raw = t["raw"]
        elif t["idata"]:
            raw = np.array([x & 0xFFFF for x in t["idata"]], dtype='<u2').tobytes()
        else:
            raw = np.array(t["fdata"], dtype=np.float16).tobytes()
        return dt, raw, len(raw) // 2
    if dt == 3:
        if t["raw"]:
            raw = t["raw"]
        else:
            raw = bytes(x & 0xFF for x in t["idata"])
        return dt, raw, len(raw)
    if dt in (6, 7):
        if t["raw"]:
            raw = t["raw"]
            if dt == 7 and len(raw) % 8 == 0:
                vals = list(struct.unpack("<%dq" % (len(raw) // 8), raw))
            elif dt == 6 and len(raw) % 4 == 0:
                vals = list(struct.unpack("<%di" % (len(raw) // 4), raw))
            else:
                vals = list(raw)
        else:
            vals = list(t["idata"])
        return dt, vals, len(vals)
    raise ValueError("unsupported initializer dtype %r (%s)" % (dt, t["name"]))


def _s64(v):
    v = int(v) & 0xFFFFFFFFFFFFFFFF
    return v - (1 << 64) if v >= (1 << 63) else v


def parse_attr(msg):
    at = {"name": "", "i": None, "f": None, "s": None, "ints": [], "floats": [],
          "t": None, "type": 0}
    for f, w, v in _fields(msg):
        if f == 1:
            at["name"] = v.decode()
        elif f == 2:
            at["f"] = struct.unpack("<f", v)[0] if w == 5 else float(v)
        elif f == 3:
            at["i"] = _s64(v)
        elif f == 4:
            at["s"] = v.decode("utf-8", "replace")
        elif f == 5:
            at["t"] = parse_tensor(v)
        elif f == 7:
            if w == 2:
                at["floats"] += list(struct.unpack("<%df" % (len(v) // 4), v))
            else:
                at["floats"].append(struct.unpack("<f", v)[0])
        elif f == 8:
            if w == 2:
                at["ints"] += [_s64(x) for x in _unpack_i64(v)]
            else:
                at["ints"].append(_s64(v))
        elif f == 20:
            at["type"] = v
    return at


def parse_node(msg):
    nd = {"inputs": [], "outputs": [], "name": "", "op_type": "", "attrs": {}}
    for f, w, v in _fields(msg):
        if f == 1:
            nd["inputs"].append(v.decode())
        elif f == 2:
            nd["outputs"].append(v.decode())
        elif f == 3:
            nd["name"] = v.decode()
        elif f == 4:
            nd["op_type"] = v.decode()
        elif f == 5:
            at = parse_attr(v)
            val = None
            if at["i"] is not None:
                val = at["i"]
            elif at["f"] is not None:
                val = at["f"]
            elif at["s"] is not None:
                val = at["s"]
            elif at["ints"]:
                val = at["ints"]
            elif at["floats"]:
                val = at["floats"]
            elif at["t"] is not None:
                val = at["t"]
            if val is not None:
                nd["attrs"][at["name"]] = val
    return nd


def _vi_name(msg):
    for f, w, v in _fields(msg):
        if f == 1:
            return v.decode()
    return ""


def _parse_shape(msg):
    dims = []
    for f, w, v in _fields(msg):
        if f == 1:
            dv = None
            for f2, w2, v2 in _fields(v):
                if f2 == 1:
                    dv = _s64(v2)
            dims.append(dv)
    return dims


def _vi_info(msg):
    """ValueInfoProto -> (name, dims or None, elem_type or None)."""
    name = ""
    dims = None
    et = None
    for f, w, v in _fields(msg):
        if f == 1:
            name = v.decode()
        elif f == 2:
            for f2, w2, v2 in _fields(v):
                if f2 == 1:  # TypeProto.tensor_type
                    for f3, w3, v3 in _fields(v2):
                        if f3 == 1:
                            et = v3
                        elif f3 == 2:
                            dims = _parse_shape(v3)
    return name, dims, et


def parse_model(data):
    graph = None
    for f, w, v in _fields(data):
        if f == 7:
            graph = v
    if graph is None:
        raise ValueError("ONNX ModelProto has no graph (field 7)")
    g = {"nodes": [], "initializers": [], "inputs": [], "outputs": [], "name": "",
         "input_dims": {}, "input_dtype": {}, "output_dims": {}}
    for f, w, v in _fields(graph):
        if f == 1:
            g["nodes"].append(parse_node(v))
        elif f == 2:
            g["name"] = v.decode()
        elif f == 5:
            g["initializers"].append(parse_tensor(v))
        elif f == 11:
            name, dims, et = _vi_info(v)
            g["inputs"].append(name)
            if dims is not None:
                g["input_dims"][name] = dims
            if et is not None:
                g["input_dtype"][name] = et
        elif f == 12:
            name, dims, et = _vi_info(v)
            g["outputs"].append(name)
            if dims is not None:
                g["output_dims"][name] = dims
    return g


def _san(s):
    out = "".join(c if (c.isalnum() or c == "_") else "_" for c in s)
    if not out or out[0].isdigit():
        out = "t_" + out
    return out


# ---------------------------------------------------------------- ONNX -> IR
class Frontend:
    def __init__(self, g, in_n, in_hex=None):
        self.g = g
        self.in_n = dict(in_n)
        self.in_hex = dict(in_hex or {})
        self.init = {}
        for t in g["initializers"]:
            dt, raw, n = tensor_bytes(t)
            if dt == DT_F32:
                self.init[t["name"]] = {"dt": "f32", "raw": raw, "n": n, "dims": t["dims"]}
            elif dt == 2:
                self.init[t["name"]] = {"dt": "u8", "raw": raw, "n": n, "dims": t["dims"]}
            elif dt == 10:
                self.init[t["name"]] = {"dt": "f16", "raw": raw, "n": n, "dims": t["dims"]}
            elif dt == 3:
                self.init[t["name"]] = {"dt": "i8", "raw": raw, "n": n, "dims": t["dims"]}
            elif dt in (6, 7):
                vals = [int(v) for v in raw] if isinstance(raw, (list, tuple)) else [int(raw[0])] if raw else []
                self.init[t["name"]] = {"dt": "int", "val": vals[0] if vals else 0,
                                        "vals": vals, "n": n, "dims": t["dims"]}
            else:
                self.init[t["name"]] = {"dt": "int", "val": int(raw[0]) if raw else 0, "n": 1,
                                        "dims": t["dims"]}
        self.input_dims = g.get("input_dims", {})
        self.input_dtype = g.get("input_dtype", {})
        self.meta = {}
        self.nm_map = {}
        self.ir = {"inputs": [], "nodes": [], "outputs": []}
        self.declared = {}
        self.zero_declared = False

    def nm(self, name):
        if name not in self.nm_map:
            self.nm_map[name] = _san(name)
        return self.nm_map[name]

    def declare(self, name, nbytes, init):
        key = self.nm(name)
        if key in self.declared:
            return key
        self.ir["inputs"].append({"name": key, "bytes": int(nbytes), "init": init})
        self.declared[key] = {"name": name, "init": init, "raw": None}
        return key

    def zero(self):
        key = self.declare("__zero", 4096, "zero")
        return "__zero__"

    def need_f32(self, name):
        """Declare a data tensor buffer (graph input, initializer or constant)."""
        if name in self.meta:
            m = self.meta[name]
            if m["dt"] != "f32":
                raise SystemExit("tensor %r is %s, expected f32" % (name, m["dt"]))
            return self.nm(name)
        if name in self.init:
            e = self.init[name]
            if e["dt"] != "f32":
                raise SystemExit("tensor %r is %s, expected f32" % (name, e["dt"]))
            if self.in_hex and name in self.in_hex:
                raw = bytes.fromhex(self.in_hex[name])
                self.declare(name, len(raw) + 4096, "hex:" + raw.hex())
                self.meta[name] = {"dt": "f32", "n": len(raw) // 4}
            else:
                self.declare(name, e["n"] * 4 + 4096, "hex:" + e["raw"].hex())
                self.meta[name] = {"dt": "f32", "n": e["n"]}
        else:
            # graph input that is not an initializer
            if name in self.in_hex:
                raw = bytes.fromhex(self.in_hex[name])
                self.declare(name, len(raw) + 4096, "hex:" + raw.hex())
                self.meta[name] = {"dt": "f32", "n": len(raw) // 4}
            else:
                if name not in self.in_n:
                    raise SystemExit("missing --input-n for graph input %r" % name)
                self.declare(name, self.in_n[name] * 4 + 4096, "in")
                self.meta[name] = {"dt": "f32", "n": self.in_n[name]}
        return self.nm(name)

    def need_u8(self, name):
        if name in self.meta:
            m = self.meta[name]
            if m["dt"] != "u8":
                raise SystemExit("tensor %r is %s, expected u8 from QuantizeLinear" % (name, m["dt"]))
            return self.nm(name)
        if name in self.init:
            e = self.init[name]
            self.declare(name, e["n"] + 4096, "hex:" + e["raw"].hex())
            self.meta[name] = {"dt": "u8", "n": e["n"]}
            return self.nm(name)
        if name in self.in_hex:
            raw = bytes.fromhex(self.in_hex[name])
            self.declare(name, len(raw) + 4096, "hex:" + raw.hex())
            self.meta[name] = {"dt": "u8", "n": len(raw) // 4}
            return self.nm(name)
        if name in self.in_n:
            self.declare(name, self.in_n[name] * 4 + 4096, "in")
            self.meta[name] = {"dt": "u8", "n": self.in_n[name]}
            return self.nm(name)
        raise SystemExit("u8 tensor %r has unknown size" % name)

    def dt_of(self, name):
        if name in self.meta:
            return self.meta[name]["dt"]
        if name in self.init:
            return self.init[name]["dt"]
        if name in self.input_dtype:
            return {1: "f32", 2: "u8", 3: "i8", 10: "f16"}.get(self.input_dtype[name])
        if name in self.in_n or name in self.in_hex:
            return "f32"
        return None

    def buf(self, name):
        m = self.meta.get(name)
        if m and m.get("buf"):
            return m["buf"]
        return self.nm(name)

    def _in_nhwc(self, name):
        m = self.meta.get(name)
        return bool(m and m.get("nhwc"))

    def need_f16(self, name):
        if name in self.meta:
            m = self.meta[name]
            if m["dt"] != "f16":
                raise SystemExit("tensor %r is %s, expected f16" % (name, m["dt"]))
            return self.buf(name)
        if name in self.init:
            e = self.init[name]
            if e["dt"] != "f16":
                raise SystemExit("tensor %r is %s, expected f16" % (name, e["dt"]))
            raw = bytes.fromhex(self.in_hex[name]) if (self.in_hex and name in self.in_hex) else e["raw"]
            self.declare(name, len(raw) + 4096, "hex:" + raw.hex())
            self.meta[name] = {"dt": "f16", "n": len(raw) // 2, "dims": e.get("dims"),
                               "nhwc": False, "buf": self.nm(name)}
            return self.nm(name)
        if name in self.in_hex:
            raw = bytes.fromhex(self.in_hex[name])
            self.declare(name, len(raw) + 4096, "hex:" + raw.hex())
            self.meta[name] = {"dt": "f16", "n": len(raw) // 2,
                               "dims": self.input_dims.get(name), "nhwc": False,
                               "buf": self.nm(name)}
            return self.nm(name)
        if name in self.in_n:
            self.declare(name, self.in_n[name] * 2 + 4096, "in")
            self.meta[name] = {"dt": "f16", "n": self.in_n[name],
                               "dims": self.input_dims.get(name), "nhwc": False,
                               "buf": self.nm(name)}
            return self.nm(name)
        raise SystemExit("f16 tensor %r has unknown size" % name)

    def conv_input(self, name):
        """Conv X: returns (buf_name, H, W, C) with buffer in NHWC order.

        Constant/hex overrides are treated as ONNX NCHW [1,C,H,W] and transposed
        on the host to NHWC.  A pure runtime graph input without in-hex is
        assumed to be supplied to the device buffer already NHWC (N=1).
        """
        if name in self.meta:
            m = self.meta[name]
            if m["dt"] != "f16":
                raise SystemExit("Conv input %r is %s, expected f16" % (name, m["dt"]))
            if not m.get("nhwc") or not m.get("dims") or len(m["dims"]) != 4:
                raise SystemExit("Conv input %r: need NHWC shape metadata" % name)
            _, H, W, C = [int(v) for v in m["dims"]]
            return self.buf(name), H, W, C
        dims = None
        if name in self.init:
            e = self.init[name]
            if e["dt"] != "f16":
                raise SystemExit("Conv input %r is %s, expected f16" % (name, e["dt"]))
            dims = e.get("dims")
        if dims is None:
            dims = self.input_dims.get(name)
        if dims is None or len(dims) != 4 or any(d is None for d in dims):
            raise SystemExit("Conv input %r: unknown NCHW shape (give model input dims)" % name)
        N, C, H, W = [int(d) for d in dims]
        if N != 1:
            raise SystemExit("Conv input %r: batch N=%d not supported (N must be 1)" % (name, N))
        if name in self.in_hex:
            raw = bytes.fromhex(self.in_hex[name])
        elif name in self.init:
            raw = self.init[name]["raw"]
        else:
            # pure runtime graph input: device buffer must already be NHWC
            if name not in self.in_n:
                raise SystemExit("Conv input %r missing --input-n/--input-hex" % name)
            self.declare(name, H * W * C * 2 + 4096, "in")
            self.meta[name] = {"dt": "f16", "n": H * W * C, "dims": [1, H, W, C],
                               "nhwc": True, "buf": self.nm(name)}
            return self.nm(name), H, W, C
        if len(raw) != N * C * H * W * 2:
            raise SystemExit("Conv input %r: raw bytes %d != %d" % (name, len(raw), N * C * H * W * 2))
        arr = np.frombuffer(raw, dtype="<f2").reshape(N, C, H, W).transpose(0, 2, 3, 1)
        nhwc = np.ascontiguousarray(arr).tobytes()
        bufname = self.nm(name) + "__nhwc"
        self.declare(bufname, len(nhwc) + 4096, "hex:" + nhwc.hex())
        self.meta[name] = {"dt": "f16", "n": N * C * H * W, "dims": [1, H, W, C],
                           "nhwc": True, "buf": bufname}
        return bufname, H, W, C

    def conv_weight(self, name):
        """Conv W initializer f16 [OC,C,KH,KW] -> (logical [OC,KH,KW,C] bytes,
        OC, C, KH, KW)."""
        if name in self.init:
            e = self.init[name]
            if e["dt"] != "f16":
                raise SystemExit("Conv weight %r is %s, expected f16" % (name, e["dt"]))
            dims = e["dims"]
            raw = bytes.fromhex(self.in_hex[name]) if (self.in_hex and name in self.in_hex) else e["raw"]
        elif name in self.in_hex:
            if name not in self.input_dims:
                raise SystemExit("Conv weight %r: in-hex without dims" % name)
            dims = self.input_dims[name]
            raw = bytes.fromhex(self.in_hex[name])
        else:
            raise SystemExit("Conv weight %r must be a constant f16 initializer" % name)
        if len(dims) != 4:
            raise SystemExit("Conv weight %r dims %r != [OC,C,KH,KW]" % (name, dims))
        OC, C, KH, KW = [int(d) for d in dims]
        if len(raw) != OC * C * KH * KW * 2:
            raise SystemExit("Conv weight %r: raw %d != %d" % (name, len(raw), OC * C * KH * KW * 2))
        w = np.frombuffer(raw, dtype="<f2").reshape(OC, C, KH, KW)
        logical = np.ascontiguousarray(w.transpose(0, 2, 3, 1))
        return logical.tobytes(), OC, C, KH, KW

    def conv_weight_group(self, name, Cin, group):
        """Grouped/depthwise Conv W [OC,Cg,KH,KW] (Cg=Cin/group) -> expanded
        block-diagonal logical [OC,KH,KW,Cin] bytes, OC, Cin, KH, KW."""
        if name in self.init:
            e = self.init[name]
            if e["dt"] != "f16":
                raise SystemExit("Conv weight %r is %s, expected f16" % (name, e["dt"]))
            dims = e["dims"]
            raw = bytes.fromhex(self.in_hex[name]) if (self.in_hex and name in self.in_hex) else e["raw"]
        elif name in self.in_hex:
            if name not in self.input_dims:
                raise SystemExit("Conv weight %r: in-hex without dims" % name)
            dims = self.input_dims[name]
            raw = bytes.fromhex(self.in_hex[name])
        else:
            raise SystemExit("Conv weight %r must be a constant f16 initializer" % name)
        if len(dims) != 4:
            raise SystemExit("Conv weight %r dims %r != [OC,Cg,KH,KW]" % (name, dims))
        OC, Cg, KH, KW = [int(d) for d in dims]
        if group < 1 or Cin % group or OC % group:
            raise SystemExit("Conv group=%d: C=%d OC=%d must be divisible by group" %
                             (group, Cin, OC))
        if Cg != Cin // group:
            raise SystemExit("Conv group=%d: weight C=%d != C/group=%d" %
                             (group, Cg, Cin // group))
        if len(raw) != OC * Cg * KH * KW * 2:
            raise SystemExit("Conv weight %r: raw %d != %d" %
                             (name, len(raw), OC * Cg * KH * KW * 2))
        w = np.frombuffer(raw, dtype="<f2").reshape(OC, Cg, KH, KW)
        we = np.zeros((OC, Cin, KH, KW), dtype=np.float16)
        OCg = OC // group
        for gi in range(group):
            we[gi * OCg:(gi + 1) * OCg, gi * Cg:(gi + 1) * Cg] = w[gi * OCg:(gi + 1) * OCg]
        logical = np.ascontiguousarray(we.transpose(0, 2, 3, 1))
        return logical.tobytes(), OC, Cin, KH, KW

    def conv_bias(self, name, OC):
        if name in self.init:
            e = self.init[name]
            if e["dt"] != "f16":
                raise SystemExit("Conv bias %r is %s, expected f16" % (name, e["dt"]))
            raw = bytes.fromhex(self.in_hex[name]) if (self.in_hex and name in self.in_hex) else e["raw"]
        elif name in self.in_hex:
            raw = bytes.fromhex(self.in_hex[name])
        else:
            raise SystemExit("Conv bias %r must be a constant f16 initializer" % name)
        b = np.frombuffer(raw, dtype="<f2")
        if b.size != OC:
            raise SystemExit("Conv bias %r: %d elems != OC %d" % (name, b.size, OC))
        return b

    def need_i8(self, name):
        """Declare a plain (flat/NCHW) int8 tensor buffer."""
        if name in self.meta:
            m = self.meta[name]
            if m["dt"] != "i8":
                raise SystemExit("tensor %r is %s, expected i8" % (name, m["dt"]))
            return self.buf(name)
        if name in self.init:
            e = self.init[name]
            if e["dt"] != "i8":
                raise SystemExit("tensor %r is %s, expected i8" % (name, e["dt"]))
            raw = bytes.fromhex(self.in_hex[name]) if (self.in_hex and name in self.in_hex) else e["raw"]
            self.declare(name, len(raw) + 4096, "hex:" + raw.hex())
            self.meta[name] = {"dt": "i8", "n": len(raw), "dims": e.get("dims")}
            return self.nm(name)
        if name in self.in_hex:
            raw = bytes.fromhex(self.in_hex[name])
            self.declare(name, len(raw) + 4096, "hex:" + raw.hex())
            self.meta[name] = {"dt": "i8", "n": len(raw),
                               "dims": self.input_dims.get(name)}
            return self.nm(name)
        if name in self.in_n:
            self.declare(name, self.in_n[name] + 4096, "in")
            self.meta[name] = {"dt": "i8", "n": self.in_n[name],
                               "dims": self.input_dims.get(name)}
            return self.nm(name)
        raise SystemExit("i8 tensor %r has unknown size" % name)

    def qconv_input(self, name):
        """QLinearConv X (int8): returns (buf_name, H, W, C) in NHWC order."""
        if name in self.meta:
            m = self.meta[name]
            if m["dt"] != "i8":
                raise SystemExit("QLinearConv input %r is %s, expected i8" % (name, m["dt"]))
            if m.get("nhwc") and m.get("dims") and len(m["dims"]) == 4:
                _, H, W, C = [int(v) for v in m["dims"]]
                return self.buf(name), H, W, C
            raise SystemExit("QLinearConv input %r: need NHWC i8 metadata" % name)
        dims = None
        if name in self.init:
            e = self.init[name]
            if e["dt"] != "i8":
                raise SystemExit("QLinearConv input %r is %s, expected i8" % (name, e["dt"]))
            dims = e.get("dims")
        if dims is None:
            dims = self.input_dims.get(name)
        if dims is None or len(dims) != 4 or any(d is None for d in dims):
            raise SystemExit("QLinearConv input %r: unknown NCHW shape" % name)
        N, C, H, W = [int(d) for d in dims]
        if N != 1:
            raise SystemExit("QLinearConv input %r: batch N=%d not supported" % (name, N))
        if name in self.in_hex:
            raw = bytes.fromhex(self.in_hex[name])
        elif name in self.init:
            raw = self.init[name]["raw"]
        else:
            if name not in self.in_n:
                raise SystemExit("QLinearConv input %r missing --input-n/--input-hex" % name)
            # pure runtime input: device buffer is expected as NHWC int8
            self.declare(name, H * W * C + 4096, "in")
            self.meta[name] = {"dt": "i8", "n": H * W * C, "dims": [1, H, W, C],
                               "nhwc": True, "buf": self.nm(name)}
            return self.nm(name), H, W, C
        if len(raw) != N * C * H * W:
            raise SystemExit("QLinearConv input %r: raw bytes %d != %d" %
                             (name, len(raw), N * C * H * W))
        arr = np.frombuffer(raw, dtype=np.int8).reshape(N, C, H, W).transpose(0, 2, 3, 1)
        hx = np.ascontiguousarray(arr).tobytes().hex()
        bufname = self.nm(name) + "__nhwc"
        self.declare(bufname, len(bytes.fromhex(hx)) + 4096, "hex:" + hx)
        self.meta[name] = {"dt": "i8", "n": N * C * H * W, "dims": [1, H, W, C],
                           "nhwc": True, "buf": bufname}
        return bufname, H, W, C

    def init_scalar(self, name, what):
        if name not in self.init:
            raise SystemExit("QLinearConv %s %r must be a constant initializer" % (what, name))
        e = self.init[name]
        if e["n"] != 1:
            raise SystemExit("QLinearConv %s %r must be a scalar (n=%d)" % (what, name, e["n"]))
        if e["dt"] == "f32":
            return float(np.frombuffer(e["raw"], dtype="<f4")[0])
        if e["dt"] == "f16":
            return float(np.frombuffer(e["raw"], dtype="<f2")[0])
        if e["dt"] == "i8":
            return int(np.frombuffer(e["raw"], dtype=np.int8)[0])
        if e["dt"] == "u8":
            return int(e["raw"][0])
        raise SystemExit("QLinearConv %s %r: unsupported dtype %s" % (what, name, e["dt"]))

    def scalar(self, name):
        if name == "":
            return None
        if name in self.init:
            e = self.init[name]
            if e["dt"] == "f32":
                return float(np.frombuffer(e["raw"], dtype="<f4")[0])
            if e["dt"] == "int":
                return int(e["val"])
            if e["dt"] == "u8":
                return int(e["raw"][0])
            if e["dt"] == "i8":
                return int(np.frombuffer(e["raw"], dtype=np.int8)[0]) if e["n"] else 0
            if e["dt"] == "f16":
                return float(np.frombuffer(e["raw"], dtype="<f2")[0])
        raise SystemExit("parameter %r is not a constant initializer" % name)

    def n_of(self, name):
        """Element count of a tensor after it is known."""
        if name in self.meta:
            return self.meta[name]["n"]
        if name in self.init:
            return self.init[name]["n"]
        if name in self.in_n:
            return self.in_n[name]
        if name in self.in_hex:
            return len(bytes.fromhex(self.in_hex[name])) // 4
        return None

    def emit(self, op, ins, out, **kw):
        self.ir["nodes"].append(dict(op=op, **{"in": ins}, out=self.nm(out), **kw))

    def _emit_gather_k64(self, out, buf, dims, axis, idxv, dt):
        """Emit a constant-index Gather with K > 64 as chunked stock gathers.

        Stock gather kernels are verified only for K <= 64 (block y=K,
        threads=32*K).  For K > 64, transpose the gather axis to the last
        physical axis, split the indices into <=64-element chunks, gather
        each chunk (every emitted gather K <= 64), merge them with
        layout_channel_concat, and transpose back if needed.  K <= 64 stays
        on the original single-node path and never reaches this helper.
        """
        rank = len(dims)
        K = len(idxv)
        if K <= 64:
            raise SystemExit("internal: chunked Gather called with K=%d <= 64" % K)
        if K > 65535:
            raise SystemExit(
                "Gather %r: K=%d exceeds 65535 (layout_channel_concat dst_c "
                "TMA u16 limit); K>65535 is unsupported" % (out, K))
        if any(int(d) < 1 for d in dims):
            raise SystemExit("Gather %r: non-positive data dims %r" % (out, dims))
        last = rank - 1
        if axis != last:
            if rank > 5:
                raise SystemExit(
                    "Gather %r: K=%d axis=%d rank=%d needs layout_transpose "
                    "(rank<=5); non-last-axis Gather with rank>5 unsupported"
                    % (out, K, axis, rank))
            perm = [i for i in range(rank) if i != axis] + [axis]
            tdims = [dims[i] for i in perm]
        else:
            perm = None
            tdims = list(dims)
        outer = int(np.prod(tdims[:-1])) if rank > 1 else 1
        chunks = [idxv[i:i + 64] for i in range(0, K, 64)]
        src = buf
        if perm is not None:
            t_out = out + "__gk64_t"
            self.emit("layout_transpose", [src], t_out, dims=list(dims),
                      perm=perm, dtype=dt)
            src = self.nm(t_out)
        parts = []
        for ci, ch in enumerate(chunks):
            g_out = out + "__gk64_g%d" % ci
            self.emit("gather", [src], g_out, dims=list(tdims), axis=last,
                      K=len(ch), dtype=dt,
                      idx_hex=np.asarray(ch, dtype="<i4").tobytes().hex())
            parts.append(self.nm(g_out))
        c_out = out if perm is None else out + "__gk64_c"
        self.emit("layout_channel_concat", parts, c_out,
                  n=1, h=1, w=outer, cs=[len(ch) for ch in chunks],
                  src_cs=[len(ch) for ch in chunks], dst_c=K, dtype=dt)
        if perm is not None:
            inv = [perm.index(k) for k in range(rank)]
            cdims = [dims[i] for i in perm[:-1]] + [K]
            self.emit("layout_transpose", [self.nm(c_out)], out,
                      dims=cdims, perm=inv, dtype=dt)

    def run(self):
        for nd in self.g["nodes"]:
            op = nd["op_type"]
            ins = nd["inputs"]
            outs = nd["outputs"]
            if len(outs) != 1:
                raise SystemExit("node %r: only single-output ops supported" % nd.get("name", op))
            out = outs[0]
            if op in ("Add", "Sub", "Mul", "Min", "Max"):
                dta = self.dt_of(ins[0]); dtb = self.dt_of(ins[1])
                if dta == "f16" or dtb == "f16":
                    if dta != "f16" or dtb != "f16":
                        raise SystemExit("node %r: mixed f16/%s not supported" % (op, (dta, dtb)))
                    a = self.need_f16(ins[0]); b = self.need_f16(ins[1])
                    n = self.n_of(ins[0])
                    if n != self.n_of(ins[1]):
                        raise SystemExit("node %r: broadcast not supported (%r vs %r)" %
                                         (op, self.n_of(ins[0]), self.n_of(ins[1])))
                    self.emit("tile_%s_f16" % op.lower(), [a, b], out, len=n)
                    src = self.meta.get(ins[0], {})
                    self.meta[out] = {"dt": "f16", "n": n, "dims": src.get("dims"),
                                      "nhwc": bool(src.get("nhwc"))}
                else:
                    a = self.need_f32(ins[0]); b = self.need_f32(ins[1])
                    n = self.n_of(ins[0])
                    if n != self.n_of(ins[1]):
                        raise SystemExit("node %r: broadcast not supported (%r vs %r)" %
                                         (op, self.n_of(ins[0]), self.n_of(ins[1])))
                    self.emit("tile_%s_f32" % op.lower(), [a, b], out, len=n)
                    self.meta[out] = {"dt": "f32", "n": n}
            elif op == "Relu":
                if self.dt_of(ins[0]) == "f16":
                    a = self.need_f16(ins[0]); n = self.n_of(ins[0])
                    z = self.declare("__zero", 4096, "zero")
                    self.zero_declared = True
                    self.emit("tile_max_f16", [a, z], out, len=n)
                    src = self.meta.get(ins[0], {})
                    self.meta[out] = {"dt": "f16", "n": n, "dims": src.get("dims"),
                                      "nhwc": bool(src.get("nhwc"))}
                else:
                    a = self.need_f32(ins[0]); n = self.n_of(ins[0])
                    z = self.need_f32("__zero") if False else self.declare("__zero", 4096, "zero")
                    self.zero_declared = True
                    self.emit("tile_max_f32", [a, z], out, len=n)
                    self.meta[out] = {"dt": "f32", "n": n}
            elif op == "Neg":
                a = self.need_f32(ins[0]); n = self.n_of(ins[0])
                self.emit("neg_f32", [a], out, len=n)
                self.meta[out] = {"dt": "f32", "n": n}
            elif op == "Abs":
                a = self.need_f32(ins[0]); n = self.n_of(ins[0])
                self.emit("abs_f32", [a], out, len=n)
                self.meta[out] = {"dt": "f32", "n": n}
            elif op == "Identity":
                if self.dt_of(ins[0]) == "f16":
                    a = self.need_f16(ins[0]); n = self.n_of(ins[0])
                    self.emit("copy", [a], out, len=n * 2)
                    src = self.meta.get(ins[0], {})
                    self.meta[out] = {"dt": "f16", "n": n, "dims": src.get("dims"),
                                      "nhwc": bool(src.get("nhwc"))}
                else:
                    a = self.need_f32(ins[0]); n = self.n_of(ins[0])
                    self.emit("copy", [a], out, len=n * 4)
                    self.meta[out] = {"dt": "f32", "n": n}
            elif op == "Gather":
                attrs = nd.get("attrs", {})
                axis = int(attrs.get("axis", 0))
                if len(ins) < 2 or not ins[0] or not ins[1]:
                    raise SystemExit("Gather needs data and indices inputs")
                dname, iname = ins[0], ins[1]
                dt = self.dt_of(dname)
                if dt not in ("i8", "f16"):
                    raise SystemExit("Gather data %r dtype %r unsupported (i8/f16 only)" % (dname, dt))
                # Resolve data buffer + physical dims (NHWC for f16/i8 tensors produced
                # by our Conv/QLinearConv nodes).
                m = self.meta.get(dname)
                if dt == "i8":
                    if m is not None:
                        if m["dt"] != "i8":
                            raise SystemExit("Gather data %r is %s, expected i8" % (dname, m["dt"]))
                        b = self.buf(dname)
                        dims = m.get("dims") or self.input_dims.get(dname)
                        nhwc = bool(m.get("nhwc"))
                    elif dname in self.init and self.init[dname]["dt"] == "i8":
                        e = self.init[dname]
                        dims = e.get("dims") or self.input_dims.get(dname)
                        nhwc = False
                        b = self.need_i8(dname)
                    else:
                        dims = self.input_dims.get(dname)
                        nhwc = False
                        b = self.need_i8(dname)
                else:
                    if m is not None:
                        if m["dt"] != "f16":
                            raise SystemExit("Gather data %r is %s, expected f16" % (dname, m["dt"]))
                        b = self.buf(dname)
                        dims = m.get("dims") or self.input_dims.get(dname)
                        nhwc = bool(m.get("nhwc"))
                    elif dname in self.init and self.init[dname]["dt"] == "f16":
                        e = self.init[dname]
                        dims = e.get("dims") or self.input_dims.get(dname)
                        nhwc = False
                        b = self.need_f16(dname)
                    else:
                        dims = self.input_dims.get(dname)
                        nhwc = False
                        b = self.need_f16(dname)
                if dims is None or any(d is None for d in dims):
                    raise SystemExit("Gather data %r: unknown shape (need dims)" % dname)
                dims = [int(v) for v in dims]
                rank = len(dims)
                if axis < 0:
                    axis += rank
                if not (0 <= axis < rank):
                    raise SystemExit("Gather %r: axis=%d out of range rank=%d" % (iname, axis, rank))
                # ONNX logical layout is NCHW; our NHWC-flagged rank-4 tensors are
                # physically [N,H,W,C].
                if nhwc and rank == 4:
                    phys = {0: 0, 1: 3, 2: 1, 3: 2}[axis]
                else:
                    phys = axis
                ie = self.init.get(iname)
                if ie is None or ie["dt"] != "int" or "vals" not in ie:
                    raise SystemExit("Gather indices %r must be an int32/int64 constant initializer" % iname)
                if len(ie.get("dims") or []) != 1:
                    raise SystemExit("Gather indices %r: only 1-D indices supported (dims=%r)" %
                                     (iname, ie.get("dims")))
                idxv = ie["vals"]
                K = len(idxv)
                D = dims[phys]
                if K < 1:
                    raise SystemExit("Gather indices %r empty" % iname)
                if any(v < 0 or v >= D for v in idxv):
                    raise SystemExit("Gather indices %r out of range [0,%d): %r" % (iname, D, idxv))
                odims = list(dims)
                odims[phys] = K
                nout = int(np.prod(odims))
                if K <= 64:
                    self.emit("gather", [b], out, dims=dims, axis=phys, K=K,
                              dtype=dt,
                              idx_hex=np.asarray(idxv, dtype="<i4").tobytes().hex())
                else:
                    self._emit_gather_k64(out, b, dims, phys, idxv, dt)
                self.meta[out] = {"dt": dt, "n": nout, "dims": odims, "nhwc": nhwc,
                                  "buf": self.nm(out)}
            elif op == "Slice":
                if len(ins) < 2 or not ins[0]:
                    raise SystemExit("Slice needs data and starts/ends")
                dname = ins[0]
                m = self.meta.get(dname)
                if m is not None:
                    dt = m["dt"]
                    if dt not in ("f16", "i8"):
                        raise SystemExit("Slice data %r dtype %r unsupported (f16/i8 only)" %
                                         (dname, dt))
                    b = self.buf(dname)
                    dims = m.get("dims") or self.input_dims.get(dname)
                    nhwc = bool(m.get("nhwc"))
                else:
                    dt = self.dt_of(dname)
                    if dt not in ("f16", "i8"):
                        raise SystemExit("Slice data %r dtype %r unsupported (f16/i8 only)" %
                                         (dname, dt))
                    b = self.need_f16(dname) if dt == "f16" else self.need_i8(dname)
                    dims = self.input_dims.get(dname)
                    nhwc = False
                if dims is None or any(d is None for d in dims):
                    raise SystemExit("Slice data %r: unknown shape (need dims)" % dname)
                dims = [int(v) for v in dims]
                rank = len(dims)

                def slice_ints(name, what):
                    if name is None or name == "":
                        return None
                    e = self.init.get(name)
                    if e is None or e["dt"] != "int" or "vals" not in e:
                        raise SystemExit("Slice %s %r must be an int constant initializer" %
                                         (what, name))
                    if len(e.get("dims") or []) != 1:
                        raise SystemExit("Slice %s %r: only 1-D supported" % (what, name))
                    return [int(v) for v in e["vals"]]

                starts = slice_ints(ins[1] if len(ins) > 1 else None, "starts")
                ends = slice_ints(ins[2] if len(ins) > 2 else None, "ends")
                if starts is None or ends is None:
                    raise SystemExit("Slice %r: starts and ends required" % out)
                axes = slice_ints(ins[3] if len(ins) > 3 else None, "axes")
                steps = slice_ints(ins[4] if len(ins) > 4 else None, "steps")
                if axes is None:
                    axes = list(range(len(starts)))
                if steps is None:
                    steps = [1] * len(starts)
                if not (len(starts) == len(ends) == len(axes) == len(steps)):
                    raise SystemExit("Slice %r: starts/ends/axes/steps length mismatch" % out)
                # ONNX logical layout is NCHW; NHWC-flagged rank-4 tensors are
                # physically [N,H,W,C].  Collect changed axes, then chain Gather.
                cur_dims = list(dims)
                changes = []
                for s0, e0, ax0, st in zip(starts, ends, axes, steps):
                    if st == 0:
                        raise SystemExit("Slice %r: step=0 unsupported" % out)
                    ax = int(ax0)
                    if ax < 0:
                        ax += rank
                    if not (0 <= ax < rank):
                        raise SystemExit("Slice %r: axis %d out of range rank=%d" %
                                         (out, ax, rank))
                    phys = {0: 0, 1: 3, 2: 1, 3: 2}[ax] if (nhwc and rank == 4) else ax
                    D = cur_dims[phys]
                    idx = list(range(*slice(int(s0), int(e0), int(st)).indices(D)))
                    if not idx:
                        raise SystemExit("Slice %r: empty result on axis %d" % (out, ax))
                    if idx == list(range(D)):
                        continue
                    changes.append((phys, idx))
                    cur_dims[phys] = len(idx)
                bpp = 2 if dt == "f16" else 1
                nout = int(np.prod(cur_dims))
                if not changes:
                    self.emit("copy", [b], out, len=nout * bpp)
                else:
                    dcur = list(dims)
                    cur_buf = b
                    for j, (phys, idx) in enumerate(changes):
                        nxt = out if j == len(changes) - 1 else out + "__sl%d" % j
                        self.emit("gather", [cur_buf], nxt, dims=list(dcur), axis=phys,
                                  K=len(idx), dtype=dt,
                                  idx_hex=np.asarray(idx, dtype="<i4").tobytes().hex())
                        dcur[phys] = len(idx)
                        cur_buf = self.nm(nxt)
                        if j != len(changes) - 1:
                            self.meta[nxt] = {"dt": dt, "n": int(np.prod(dcur)),
                                              "dims": list(dcur), "nhwc": nhwc,
                                              "buf": cur_buf}
                self.meta[out] = {"dt": dt, "n": nout, "dims": list(cur_dims),
                                  "nhwc": nhwc, "buf": self.nm(out)}
            elif op == "QuantizeLinear":
                a = self.need_f32(ins[0]); n = self.n_of(ins[0])
                s = self.scalar(ins[1])
                zp = self.scalar(ins[2]) if len(ins) > 2 else 0
                if not s:
                    raise SystemExit("QuantizeLinear scale must be non-zero")
                if n > 1365:
                    print("WARNING: numel=%d > 1365; quant_u8 buffer sizing in graph compiler is too small" % n,
                          file=sys.stderr)
                tmp = out + "__pre"
                self.emit("fma_f32", [a], tmp, len=n, scale=1.0 / float(s), bias=float(zp))
                self.emit("quant_u8", [self.nm(tmp)], out, len=n)
                self.meta[tmp] = {"dt": "f32", "n": n}
                self.meta[out] = {"dt": "u8", "n": n}
            elif op == "DequantizeLinear":
                a = self.need_u8(ins[0]); n = self.n_of(ins[0])
                s = self.scalar(ins[1])
                zp = self.scalar(ins[2]) if len(ins) > 2 else 0
                tmp = out + "__cv"
                self.emit("cvt_u8_f32", [a], tmp, len=n)
                self.emit("fma_f32", [self.nm(tmp)], out, len=n, scale=float(s),
                          bias=float(-int(zp) * float(s)))
                self.meta[tmp] = {"dt": "f32", "n": n}
                self.meta[out] = {"dt": "f32", "n": n}
            elif op == "Conv":
                attrs = nd.get("attrs", {})
                auto_pad = attrs.get("auto_pad", "NOTSET")
                if auto_pad not in ("NOTSET", "", None):
                    raise SystemExit("Conv auto_pad=%r not supported" % (auto_pad,))
                strides = list(attrs.get("strides", [1, 1]))
                dil = list(attrs.get("dilations", [1, 1]))
                group = int(attrs.get("group", 1))
                if strides != [1, 1]:
                    raise SystemExit("Conv strides=%r not supported (only [1,1])" % (strides,))
                if dil != [1, 1]:
                    raise SystemExit("Conv dilations=%r not supported (only [1,1])" % (dil,))
                pads = list(attrs.get("pads", [0, 0, 0, 0]))
                if len(pads) != 4 or len(set(pads)) != 1:
                    raise SystemExit("Conv pads=%r not supported (only symmetric [p,p,p,p])" % (pads,))
                pad = int(pads[0])
                if pad < 0:
                    raise SystemExit("Conv negative pads not supported")
                if len(ins) < 2 or not ins[0] or not ins[1]:
                    raise SystemExit("Conv needs inputs X,W")
                xbuf, H, W, C = self.conv_input(ins[0])
                if group == 1:
                    wraw, OC, Wc, KH, KW = self.conv_weight(ins[1])
                    if Wc != C:
                        raise SystemExit("Conv weight C=%d != input C=%d" % (Wc, C))
                else:
                    # grouped/depthwise: expand to block-diagonal dense weights so
                    # the stock convSplitHW (group=1 only) can execute it exactly.
                    wraw, OC, Wc, KH, KW = self.conv_weight_group(ins[1], C, group)
                GC._conv_shape_check("f16", C, OC, KH, KW)
                if "kernel_shape" in attrs and list(attrs["kernel_shape"]) != [KH, KW]:
                    raise SystemExit("Conv kernel_shape %r != weight %r" %
                                     (attrs["kernel_shape"], [KH, KW]))
                OH = H + 2 * pad - KH + 1
                OW = W + 2 * pad - KW + 1
                if OH <= 0 or OW <= 0:
                    raise SystemExit("Conv output size invalid OH=%d OW=%d" % (OH, OW))
                bias = None
                if len(ins) > 2 and ins[2]:
                    bias = self.conv_bias(ins[2], OC)
                nout = OH * OW * OC
                if bias is None:
                    self.emit("conv", [xbuf], out, H=H, W=W, C=C, OC=OC, KH=KH, KW=KW,
                              pad=pad, dtype="f16", w_hex=wraw.hex())
                else:
                    ytmp = out + "__conv"
                    self.emit("conv", [xbuf], ytmp, H=H, W=W, C=C, OC=OC, KH=KH, KW=KW,
                              pad=pad, dtype="f16", w_hex=wraw.hex())
                    # add per-channel bias expanded to [OH,OW,OC] via tile_add_f16
                    bexp = np.tile(bias.astype(np.float16), OH * OW)
                    bname = self.nm(out) + "__bias"
                    self.declare(bname, nout * 2, "hex:" + bexp.tobytes().hex())
                    self.meta[bname] = {"dt": "f16", "n": nout}
                    self.emit("tile_add_f16", [ytmp, bname], out, len=nout)
                self.meta[out] = {"dt": "f16", "n": nout, "dims": [1, OH, OW, OC],
                                  "nhwc": True, "buf": self.nm(out)}
            elif op == "QLinearConv":
                attrs = nd.get("attrs", {})
                auto_pad = attrs.get("auto_pad", "NOTSET")
                if auto_pad not in ("NOTSET", "", None):
                    raise SystemExit("QLinearConv auto_pad=%r not supported" % (auto_pad,))
                strides = list(attrs.get("strides", [1, 1]))
                dil = list(attrs.get("dilations", [1, 1]))
                group = int(attrs.get("group", 1))
                if strides != [1, 1]:
                    raise SystemExit("QLinearConv strides=%r not supported (only [1,1])" % (strides,))
                if dil != [1, 1]:
                    raise SystemExit("QLinearConv dilations=%r not supported (only [1,1])" % (dil,))
                pads = list(attrs.get("pads", [0, 0, 0, 0]))
                if len(pads) != 4 or len(set(pads)) != 1:
                    raise SystemExit("QLinearConv pads=%r not supported (only symmetric)" % (pads,))
                pad = int(pads[0])
                if pad < 0:
                    raise SystemExit("QLinearConv negative pads not supported")
                if len(ins) < 8 or any(not x for x in ins[:8]):
                    raise SystemExit("QLinearConv needs 8 inputs (X,x_scale,x_zp,W,w_scale,w_zp,y_scale,y_zp)")
                xbuf, H, W, C = self.qconv_input(ins[0])
                w_name = ins[3]
                if w_name not in self.init or self.init[w_name]["dt"] != "i8":
                    raise SystemExit("QLinearConv weight %r must be an int8 initializer" % w_name)
                we = self.init[w_name]
                wd = we.get("dims") or []
                if len(wd) != 4:
                    raise SystemExit("QLinearConv weight %r dims %r != [OC,C,KH,KW]" % (w_name, wd))
                OC, Wc, KH, KW = [int(d) for d in wd]
                GC._conv_shape_check("i8", C, OC, KH, KW)
                wraw_i = bytes.fromhex(self.in_hex[w_name]) if (self.in_hex and w_name in self.in_hex) else we["raw"]
                if len(wraw_i) != OC * Wc * KH * KW:
                    raise SystemExit("QLinearConv weight %r raw %d != %d" %
                                     (w_name, len(wraw_i), OC * Wc * KH * KW))
                if group == 1:
                    if Wc != C:
                        raise SystemExit("QLinearConv weight C=%d != input C=%d" % (Wc, C))
                else:
                    if group < 1 or C % group or OC % group:
                        raise SystemExit("QLinearConv group=%d: C=%d OC=%d must be divisible by group" %
                                         (group, C, OC))
                    if Wc != C // group:
                        raise SystemExit("QLinearConv group=%d: weight C=%d != C/group=%d" %
                                         (group, Wc, C // group))
                    wg = np.frombuffer(wraw_i, dtype=np.int8).reshape(OC, Wc, KH, KW)
                    we = np.zeros((OC, C, KH, KW), dtype=np.int8)
                    OCg = OC // group
                    for gi in range(group):
                        we[gi * OCg:(gi + 1) * OCg, gi * Wc:(gi + 1) * Wc] = \
                            wg[gi * OCg:(gi + 1) * OCg]
                    wraw_i = np.ascontiguousarray(we).tobytes()
                    Wc = C
                if "kernel_shape" in attrs and list(attrs["kernel_shape"]) != [KH, KW]:
                    raise SystemExit("QLinearConv kernel_shape %r != weight %r" %
                                     (attrs["kernel_shape"], [KH, KW]))
                w = np.frombuffer(wraw_i, dtype=np.int8).reshape(OC, Wc, KH, KW)
                wraw = np.ascontiguousarray(w.transpose(0, 2, 3, 1)).tobytes()
                x_scale = self.init_scalar(ins[1], "x_scale")
                x_zp = self.init_scalar(ins[2], "x_zero_point")
                w_zp_name = ins[5]
                if w_zp_name not in self.init:
                    raise SystemExit("QLinearConv w_zero_point %r must be a constant initializer" % w_zp_name)
                wze = self.init[w_zp_name]
                if wze["dt"] == "i8":
                    wzp = np.frombuffer(wze["raw"], dtype=np.int8)
                elif wze["dt"] == "u8":
                    wzp = np.frombuffer(wze["raw"], dtype=np.uint8)
                else:
                    raise SystemExit("QLinearConv w_zero_point dtype %s not supported" % wze["dt"])
                if wze["n"] not in (1, OC):
                    raise SystemExit("QLinearConv w_zero_point n=%d not scalar or OC" % wze["n"])
                y_scale = self.init_scalar(ins[6], "y_scale")
                y_zp = self.init_scalar(ins[7], "y_zero_point")
                if x_zp != 0 or np.any(wzp != 0) or y_zp != 0:
                    raise SystemExit("QLinearConv only symmetric zero points supported (x_zp=w_zp=y_zp=0)")
                if x_scale <= 0 or y_scale <= 0:
                    raise SystemExit("QLinearConv scales must be positive")
                wse = self.init.get(ins[4])
                if wse is None or wse["dt"] != "f32":
                    raise SystemExit("QLinearConv w_scale %r must be an f32 initializer" % ins[4])
                ws = np.frombuffer(wse["raw"], dtype="<f4").astype(np.float64)
                if ws.size == 1:
                    per_tensor = True
                    xs = float(x_scale * float(ws[0]))
                elif ws.size == OC:
                    per_tensor = False
                    xs = [float(x_scale * float(v)) for v in ws]
                else:
                    raise SystemExit("QLinearConv w_scale n=%d != 1 or OC=%d" % (ws.size, OC))
                # Optional bias input[8]: ONNX int32/int64 initializer [OC] (or [1]).
                # QLinearConv: y = quantize(acc*(x_scale*w_scale[o]) + bias[o]*x_scale*w_scale[o])
                # SDP folds it into xb: ac-domain value; per-channel w_scale makes even a
                # scalar bias per-output-channel (xb array).
                bias_vals = None
                if len(ins) > 8 and ins[8]:
                    bn = ins[8]
                    be = self.init.get(bn)
                    if be is None or be.get("dt") != "int":
                        raise SystemExit("QLinearConv bias %r must be a constant int32 initializer" % bn)
                    bv = be.get("vals")
                    if not bv:
                        bv = [be.get("val", 0)]
                    bv = [int(v) for v in bv]
                    if len(bv) not in (1, OC):
                        raise SystemExit("QLinearConv bias %r n=%d != 1 or OC=%d" % (bn, len(bv), OC))
                    bias_vals = bv
                xb = 0.0
                if bias_vals is not None:
                    # SDP computes real = acc*xs + xb, so xb is the ONNX bias
                    # itself (real domain), not bias*xs.
                    xb = float(bias_vals[0]) if len(bias_vals) == 1 else [float(v) for v in bias_vals]
                if isinstance(xs, list) and isinstance(xb, list):
                    p17 = 8
                elif isinstance(xs, list):
                    p17 = 7
                elif isinstance(xb, list):
                    p17 = 6
                else:
                    p17 = 5
                per_tensor = (p17 == 5)
                OH = H + 2 * pad - KH + 1
                OW = W + 2 * pad - KW + 1
                if OH <= 0 or OW <= 0:
                    raise SystemExit("QLinearConv output size invalid OH=%d OW=%d" % (OH, OW))
                nout = OH * OW * OC
                self.emit("conv", [xbuf], out, H=H, W=W, C=C, OC=OC, KH=KH, KW=KW,
                          pad=pad, dtype="i8", per_tensor=per_tensor, xs=xs,
                          xb=xb, cs=1.0 / float(y_scale), cb=0.0, p17=p17, p18=5,
                          w_hex=wraw.hex())
                self.meta[out] = {"dt": "i8", "n": nout, "dims": [1, OH, OW, OC],
                                  "nhwc": True, "buf": self.nm(out)}
            else:
                raise SystemExit("unsupported ONNX op %r (node %r)" % (op, nd.get("name", "")))
        # all graph inputs must be declared
        for name in self.g["inputs"]:
            if name in self.init:
                e = self.init[name]
                # initializer not referenced by any node: still declare if data tensor
                if e["dt"] == "f32" and name not in self.declared and self.nm(name) not in self.declared:
                    self.need_f32(name)
                elif e["dt"] == "f16" and name not in self.declared and self.nm(name) not in self.declared:
                    self.need_f16(name)
            elif name not in self.meta:
                if self.dt_of(name) == "i8":
                    self.need_i8(name)
                elif self.dt_of(name) == "f16":
                    self.need_f16(name)
                elif self.dt_of(name) in (None, "f32"):
                    self.need_f32(name)
                else:
                    raise SystemExit("graph input %r: unsupported dtype %s" %
                                     (name, self.dt_of(name)))
        self.ir["outputs"] = [self.nm(o) for o in self.g["outputs"]]
        for o in self.g["outputs"]:
            if o not in self.meta:
                if o in self.init:
                    # output is a constant initializer
                    e = self.init[o]
                    copyname = o + "__out"
                    n = self.n_of(o)
                    if e["dt"] == "f16":
                        self.need_f16(o)
                        self.emit("copy", [self.nm(o)], copyname, len=n * 2)
                        self.meta[copyname] = {"dt": "f16", "n": n}
                    else:
                        self.need_f32(o)
                        self.emit("copy", [self.nm(o)], copyname, len=n * 4)
                        self.meta[copyname] = {"dt": "f32", "n": n}
                    self.ir["outputs"] = [self.nm(copyname) if x == self.nm(o) else x
                                          for x in self.ir["outputs"]]
                else:
                    raise SystemExit("graph output %r was never produced" % o)
        return self.ir


# ---------------------------------------------------------------- ONNX encoder (selftest)
def enc_tensor_f32(name, vals, dims=None):
    raw = np.array(vals, dtype=np.float32).tobytes()
    dims = dims if dims is not None else [len(vals)]
    return b"".join([b"".join(_fv(1, d) for d in dims), _fv(2, DT_F32),
                     _fb(8, name.encode()), _fb(9, raw)])


def enc_tensor_u8(name, val):
    return b"".join([_fv(1, 1), _fv(2, 2), _fb(8, name.encode()), _fb(9, bytes([val & 0xFF]))])


def enc_node(op, ins, outs, name=""):
    b = [b"".join(_fb(1, x.encode()) for x in ins),
         b"".join(_fb(2, x.encode()) for x in outs)]
    if name:
        b.append(_fb(3, name.encode()))
    b.append(_fb(4, op.encode()))
    return b"".join(b)


def enc_vi(name):
    # ValueInfoProto: name(1) + type(2/TypeProto with tensor_type(1)/elem_type(1)=f32)
    ttype = _fb(1, _fv(1, DT_F32))
    return _fb(1, name.encode()) + _fb(2, ttype)


def enc_model(nodes, inits, inputs, outputs, name="xmnpu_onnx_selftest"):
    g = b"".join([b"".join(_fb(1, n) for n in nodes), _fb(2, name.encode()),
                  b"".join(_fb(5, t) for t in inits),
                  b"".join(_fb(11, enc_vi(x)) for x in inputs),
                  b"".join(_fb(12, enc_vi(x)) for x in outputs)])
    return _fv(1, 8) + _fb(7, g)


def build_selftest_model():
    # Add/Sub/Mul/Relu/Neg/Abs/Quantize/Dequantize chain, 8 f32 elements
    w = [0.5, -1.0, 2.0, 0.25, -0.75, 1.5, -2.0, 1.0]
    nodes = [
        enc_node("Add", ["x0", "x1"], ["a"]),
        enc_node("Mul", ["a", "w"], ["b"]),
        enc_node("Relu", ["b"], ["c"]),
        enc_node("Neg", ["c"], ["d"]),
        enc_node("Abs", ["d"], ["e"]),
        enc_node("QuantizeLinear", ["e", "scale", "zp"], ["q"]),
        enc_node("DequantizeLinear", ["q", "scale", "zp"], ["dq"]),
    ]
    inits = [enc_tensor_f32("w", w), enc_tensor_f32("scale", [0.5], []),
             enc_tensor_u8("zp", 3)]
    return enc_model(nodes, inits, ["x0", "x1"], ["dq"])


ST_X0 = [1.0, -2.5, 0.0, 3.0, -0.5, 7.0, -1.0, 2.0]
ST_X1 = [0.5, 2.0, -1.0, 0.25, -3.0, -2.0, 0.75, 1.0]
ST_W = [0.5, -1.0, 2.0, 0.25, -0.75, 1.5, -2.0, 1.0]


def _hex_f32(vals):
    return np.array(vals, dtype="<f4").tobytes().hex()


def reference_selftest():
    """Direct numpy reference on 512 lanes matching graph compiler buffers."""
    x0 = np.zeros(512, dtype=np.float32); x0[:8] = ST_X0
    x1 = np.zeros(512, dtype=np.float32); x1[:8] = ST_X1
    w = np.zeros(512, dtype=np.float32); w[:8] = ST_W
    a = (x0 + x1).astype(np.float32)
    b = (a * w).astype(np.float32)
    relu = np.maximum(b, np.float32(0.0)).astype(np.float32)
    e = np.abs(-relu).astype(np.float32)
    # our graph: fma_f32(x, 1/scale, zp) -> f32; quant_u8 rint+clip
    t = (e * np.float32(2.0)).astype(np.float32) + np.float32(3.0)
    q = np.clip(np.rint(t.astype(np.float64)), 0, 255).astype(np.uint8)
    # dequant: cvt_u8_f32 -> fma_f32(q, 0.5, -1.5)
    dq2 = (q.astype(np.float32) * np.float32(0.5)).astype(np.float32) + np.float32(-1.5)
    return dq2.astype(np.float32)


def selftest(onnx_path=None):
    data = build_selftest_model()
    if onnx_path:
        open(onnx_path, "wb").write(data)
    g = parse_model(data)
    fe = Frontend(g, {"x0": 8, "x1": 8},
                  in_hex={"x0": _hex_f32(ST_X0), "x1": _hex_f32(ST_X1)})
    ir = fe.run()
    c = GC.compile_graph(ir)
    env = GC.interpret(ir, c)
    out = env[ir["outputs"][0]]
    got = np.frombuffer(out[:512 * 4].tobytes(), dtype=np.float32)
    ref = reference_selftest()
    # only the first 8 elements are real; tail lanes of out buffers are the
    # runner's 0x55 sentinel (kernels run with len=8, not the full 512 lanes)
    nd = np.sum(got[:8].view(np.uint32) != ref[:8].view(np.uint32))
    print("selftest nodes=%d bufs=%d out0=%s" % (len(ir["nodes"]), len(ir["inputs"]), ir["outputs"][0]))
    print("first8 numpy:", np.round(ref[:8].astype(np.float64), 6).tolist())
    print("first8 interp:", np.round(got[:8].astype(np.float64), 6).tolist())
    print("bit mismatches over first 8 elements: %d" % int(nd))
    if nd:
        print("ref hex:", ref[nd != (got.view(np.uint32) == ref.view(np.uint32))][:8])
        return 1
    return 0


# ---------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser(description="minimal ONNX frontend for xmnpu graph compiler")
    ap.add_argument("model", nargs="?", help="ONNX model file (.onnx)")
    ap.add_argument("--ir", help="write JSON IR")
    ap.add_argument("--plan", help="write kgraph plan")
    ap.add_argument("--expected", help="write expected JSON (fnv64/hex) for runner")
    ap.add_argument("--input-n", action="append", default=[], metavar="NAME=N",
                    help="element count for graph input (f32)")
    ap.add_argument("--input-hex", action="append", default=[], metavar="NAME=HEX",
                    help="override input/initializer bytes (hex) for host simulation")
    ap.add_argument("--emit-in-files", metavar="DIR",
                    help="write zero-padded buffer files for hex buffers (for kgraph_run --in-file)")
    ap.add_argument("--selftest", action="store_true", help="build + run offline selftest")
    ap.add_argument("--write-selftest-onnx", metavar="PATH", help="write selftest .onnx")
    args = ap.parse_args()
    if args.selftest:
        sys.exit(selftest(args.write_selftest_onnx))
    if not args.model:
        ap.error("model is required (or use --selftest)")
    g = parse_model(open(args.model, "rb").read())
    in_n = {}
    for s in args.input_n:
        k, v = s.split("=", 1); in_n[k] = int(v)
    in_hex = {}
    for s in args.input_hex:
        k, v = s.split("=", 1); in_hex[k] = v
    fe = Frontend(g, in_n, in_hex)
    ir = fe.run()
    c = GC.compile_graph(ir)
    if args.ir:
        json.dump(ir, open(args.ir, "w"), indent=1); print("wrote", args.ir)
    if args.plan:
        open(args.plan, "w").write(c["plan"]); print("wrote", args.plan, len(c["plan"]), "bytes")
    if args.emit_in_files:
        os.makedirs(args.emit_in_files, exist_ok=True)
        for name, b in c["bufs"].items():
            init = b["init"]
            if not init.startswith("hex:"):
                continue
            raw = bytes.fromhex(init[4:])
            size = b["size"]
            pad = raw + b"\x00" * max(0, size - len(raw))
            p = os.path.join(args.emit_in_files, name + ".bin")
            open(p, "wb").write(pad)
            print("in-file %s:%s (%d B raw, %d B padded)" % (name, p, len(raw), size))
    if args.expected:
        env = GC.interpret(ir, c)
        exp = {}
        for name in ir["outputs"]:
            data = env[name].tobytes()
            exp[name] = {"size": len(data), "fnv64": GC.fnv64(data), "hex64": data[:64].hex()}
            print("%s fnv64=%s" % (name, exp[name]["fnv64"]))
        json.dump(exp, open(args.expected, "w"), indent=1)
        print("wrote", args.expected)


if __name__ == "__main__":
    main()
