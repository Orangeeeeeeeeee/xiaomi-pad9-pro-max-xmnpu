#!/usr/bin/env python3
"""xnnlc.py - host-side compiler for XRing O3 NPU (xnnl) graph plans.

Compiles a neural network IR into a self-contained binary plan (.xplan) which is
executed on-device by tools/npu/src/xnnl_rt.cpp (xnnl_rt) using libxnnl/libxnumd.

Two front-ends:
  * lite : FSR 4.1.2 Lite int8 U-Net (15 convs + integer glue ops), weights from a
           LITEW1 file (tools/npu/export_lite_weights.py).
  * ir   : generic JSON IR (see --help / notes/xnnl-compiler.md).

Plan format (little-endian, magic "XNNLC1\\0\\0"):
  header: u32 version(=1), n_convs, n_ops, n_tensors, input_id, output_id, blob_size
  convs[n_convs]: u32 ic,oc,kh,kw,stride,pad,shift,
                  u32 w_off,w_len,b_off,b_len, in_t, out_t,
                  u32 name_len, name bytes (padded to 4 with zeros)
  tensors[n_tensors]: u32 id, u32 C
  ops[n_ops]: u32 kind, a, b, out, p0, p1, p2, p3
  blob: raw weights (int8 [oc][kh][kw][ic], 4-byte aligned) + int32 bias

Op kinds:
  1 CONV      a=conv_idx, out=out_tensor
  2 RELU      a=tensor (in-place)
  3 ADD_SHIFT out = clamp(rne((a*2^ea + b*2^eb) / 2^eo)); p0=ea,p1=eb,p2=eo
  4 CONCAT    out = concat_c(a, b); p0=ca,p1=cb (informational)
  5 D2S_ADD   out(2H,2W,OC) = clamp(depth_to_space2_dcr(a) + b); a.C=4*OC, b.C=OC
"""
import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

MAGIC = b"XNNLC1\x00\x00"
OP_CONV, OP_RELU, OP_ADD_SHIFT, OP_CONCAT, OP_D2S_ADD = 1, 2, 3, 4, 5
OP_NAMES = {1: "CONV", 2: "RELU", 3: "ADD_SHIFT", 4: "CONCAT", 5: "D2S_ADD"}


class Program:
    def __init__(self, name="model"):
        self.name = name
        self.tensors = []      # list of channels, index = tensor id
        self.convs = []        # dicts: name, ic, oc, kh, kw, stride, pad, shift, w(np.int8), bias(np.int32), in_t, out_t
        self.ops = []          # tuples (kind, a, b, out, p0, p1, p2, p3)
        self.input_id = None
        self.output_id = None

    def tensor(self, name=None, channels=None):
        tid = len(self.tensors)
        self.tensors.append(channels)
        return tid

    def add_conv(self, conv, in_t, out_t):
        conv = dict(conv)
        conv["in_t"] = in_t
        conv["out_t"] = out_t
        self.convs.append(conv)
        return len(self.convs) - 1

    def op(self, kind, a=0, b=0, out=0, p0=0, p1=0, p2=0, p3=0):
        self.ops.append((kind, a, b, out, p0, p1, p2, p3))

    def validate(self):
        if self.input_id is None or self.output_id is None:
            raise ValueError("input/output tensor not set")
        assert len(self.tensors) == len(set(range(len(self.tensors))))
        assert all(c is not None for c in self.tensors), "tensor with unknown channels"
        for i, c in enumerate(self.convs):
            assert c["w"].dtype == np.int8 and c["w"].size == c["oc"] * c["kh"] * c["kw"] * c["ic"], i
            assert c["bias"].dtype == np.int32 and c["bias"].size == c["oc"], i
            assert self.tensors[c["in_t"]] == c["ic"], (i, "in ch mismatch")
            assert self.tensors[c["out_t"]] == c["oc"], (i, "out ch mismatch")
        # simple shape simulation (symbolic H,W) to check divisibility & channel consistency
        shape = {self.input_id: ("H", "W", self.tensors[self.input_id])}
        for (kind, a, b, out, p0, p1, p2, p3) in self.ops:
            if kind == OP_CONV:
                c = self.convs[a]
                H, W, C = shape[c["in_t"]]
                assert C == c["ic"]
                if H != "H" or W != "W":
                    pass
                shape[c["out_t"]] = (H, W, c["oc"]) if c["stride"] == 1 else ("H/2", "W/2", c["oc"])
            elif kind == OP_RELU:
                pass
            elif kind == OP_ADD_SHIFT:
                assert shape[a] == shape[b], ("add_shift shape", a, b, shape[a], shape[b])
                shape[out] = shape[a]
            elif kind == OP_CONCAT:
                sa, sb = shape[a], shape[b]
                assert sa[0] == sb[0] and sa[1] == sb[1]
                shape[out] = (sa[0], sa[1], sa[2] + sb[2])
                assert self.tensors[out] == sa[2] + sb[2]
            elif kind == OP_D2S_ADD:
                su, sr = shape[a], shape[b]
                oc = su[2] // 4
                assert su[2] % 4 == 0 and sr[2] == oc and self.tensors[out] == oc


def read_litew1(path):
    data = Path(path).read_bytes()
    assert data[:6] == b"LITEW1", "bad LITEW1 magic"
    off = 6
    (n,) = struct.unpack_from("<I", data, off); off += 4
    convs = {}
    for _ in range(n):
        (nl,) = struct.unpack_from("<I", data, off); off += 4
        name = data[off:off + nl].decode(); off += nl
        meta = struct.unpack_from("<8I", data, off); off += 32
        oc, ic, kh, kw, shift, stride, pad = meta[:7]
        wn = oc * ic * kh * kw
        w = np.frombuffer(data, dtype=np.int8, count=wn, offset=off).copy(); off += wn
        b = np.frombuffer(data, dtype="<i4", count=oc, offset=off).copy(); off += oc * 4
        convs[name] = dict(name=name, oc=oc, ic=ic, kh=kh, kw=kw, shift=shift,
                           stride=stride, pad=pad, w=w, bias=b)
    assert off == len(data), (off, len(data))
    return convs


def compile_lite(weights_path):
    """Front-end: FSR 4.1.2 Lite int8 U-Net (mirrors tools/npu/lite_ref.py)."""
    W = read_litew1(weights_path)
    p = Program("fsr412_lite")
    expected = ["l1_c3", "l1_e", "l1_f", "l1_d_lo", "l1_d_hi", "l2_c3", "l2_e",
                "l2_f_lo", "l2_f_hi", "l3_c3", "l3_e", "l3_f_lo", "l3_f_hi",
                "l3_up_lo", "l3_up_hi"]
    missing = [n for n in expected if n not in W]
    if missing:
        raise SystemExit("weights missing convs: %s" % missing)

    names = {}
    def t(name, C):
        tid = p.tensor(name, C); names[name] = tid; return tid
    def conv(name, in_t, out_name):
        c = W[name]
        out_t = t(out_name, c["oc"])
        ci = p.add_conv(c, in_t, out_t)
        p.op(OP_CONV, a=ci, out=out_t)
        return out_t
    def relu(tid):
        p.op(OP_RELU, a=tid, out=tid)
        return tid
    def add_shift(a, ea, b, eb, eo, out_name, C):
        out_t = t(out_name, C)
        p.op(OP_ADD_SHIFT, a=a, b=b, out=out_t, p0=ea, p1=eb, p2=eo)
        return out_t
    def concat(a, b, out_name, C):
        out_t = t(out_name, C)
        p.op(OP_CONCAT, a=a, b=b, out=out_t, p0=p.tensors[a], p1=p.tensors[b])
        return out_t
    def d2s_add(up, r, out_name, OC):
        out_t = t(out_name, OC)
        p.op(OP_D2S_ADD, a=up, b=r, out=out_t)
        return out_t

    x0 = t("x0", 16); p.input_id = x0
    h1 = conv("l1_c3", x0, "h1")          # 16 ch
    m1 = conv("l1_e", h1, "m1")           # 32 ch
    relu(m1)
    f1 = conv("l1_f", m1, "f1")           # 16 ch
    r = add_shift(f1, 1, x0, 0, 1, "r", 16)
    d0_lo = conv("l1_d_lo", r, "d0_lo")   # 16 ch, stride 2
    d0_hi = conv("l1_d_hi", r, "d0_hi")   # 16 ch, stride 2
    h2 = conv("l2_c3", d0_lo, "h2")       # 16 ch
    c2 = concat(h2, d0_hi, "c2", 32)
    m2 = conv("l2_e", c2, "m2")           # 64 ch
    relu(m2)
    f2_lo = conv("l2_f_lo", m2, "f2_lo")  # 16
    f2_hi = conv("l2_f_hi", m2, "f2_hi")  # 16
    e0_lo = add_shift(f2_lo, 1, d0_lo, 0, 1, "e0_lo", 16)
    e0_hi = add_shift(f2_hi, 1, d0_hi, 0, 1, "e0_hi", 16)
    h3 = conv("l3_c3", e0_lo, "h3")       # 16
    c3 = concat(h3, e0_hi, "c3", 32)
    m3 = conv("l3_e", c3, "m3")           # 64
    relu(m3)
    f3_lo = conv("l3_f_lo", m3, "f3_lo")  # 16
    f3_hi = conv("l3_f_hi", m3, "f3_hi")  # 16
    z3_lo = add_shift(f3_lo, 1, e0_lo, 1, 1, "z3_lo", 16)
    z3_hi = add_shift(f3_hi, 0, e0_hi, 1, 0, "z3_hi", 16)
    up_lo = conv("l3_up_lo", z3_lo, "up_lo")   # 64
    up_hi = conv("l3_up_hi", z3_hi, "up_hi")   # 64
    up_sum = add_shift(up_lo, 1, up_hi, 1, 1, "up_sum", 64)
    out = d2s_add(up_sum, r, "out", 16)
    p.output_id = out
    p.validate()
    return p


def compile_ir(path):
    """Front-end: generic JSON IR. Tensor channels inferred from ops; weights/bias raw files."""
    ir_path = Path(path)
    ir = json.loads(ir_path.read_text())
    p = Program(ir.get("name", ir_path.stem))
    tids = {}
    def get_t(name, C=None):
        if name not in tids:
            tids[name] = p.tensor(name, C)
        elif C is not None:
            if p.tensors[tids[name]] is None:
                p.tensors[tids[name]] = C
            else:
                assert p.tensors[tids[name]] == C, ("tensor %s channels %s != %s" % (name, p.tensors[tids[name]], C))
        return tids[name]
    cin = ir.get("input_channels") or ir.get("tensors", {}).get(ir["input"])
    if cin is None:
        raise SystemExit("IR needs input_channels (or tensors.<input>)")
    get_t(ir["input"], int(cin))
    for k, v in ir.get("tensors", {}).items():
        get_t(k, int(v))
    convs = {}
    for ci in ir.get("convs", []):
        c = dict(ci)
        wpath = (ir_path.parent / c["weights"]).resolve()
        bpath = (ir_path.parent / c["bias"]).resolve() if c.get("bias") else None
        b = np.fromfile(bpath, dtype="<i4") if bpath else np.zeros(c["oc"], dtype=np.int32)
        w = np.fromfile(wpath, dtype=np.int8)
        c["w"] = w; c["bias"] = b.astype(np.int32)
        convs[c["name"]] = c
    for op in ir.get("ops", []):
        k = op["op"]
        if k == "conv":
            c = convs[op["conv"]]
            in_t = get_t(op["in"], c["ic"])
            out_t = get_t(op["out"], c["oc"])
            ci = p.add_conv(c, in_t, out_t)
            p.op(OP_CONV, a=ci, out=out_t)
        elif k == "relu":
            tid = get_t(op["t"])
            p.op(OP_RELU, a=tid, out=tid)
        elif k == "add_shift":
            a = get_t(op["a"]); b = get_t(op["b"])
            out = get_t(op["out"])
            p.op(OP_ADD_SHIFT, a=a, b=b, out=out,
                 p0=int(op.get("ea", 0)), p1=int(op.get("eb", 0)), p2=int(op.get("eo", 0)))
        elif k == "concat":
            a = get_t(op["a"]); b = get_t(op["b"])
            if p.tensors[a] is not None and p.tensors[b] is not None:
                out = get_t(op["out"], p.tensors[a] + p.tensors[b])
            else:
                out = get_t(op["out"])
            p.op(OP_CONCAT, a=a, b=b, out=out, p0=p.tensors[a] or 0, p1=p.tensors[b] or 0)
        elif k == "d2s_add":
            up = get_t(op["up"]); r = get_t(op["r"])
            out = get_t(op["out"])
            p.op(OP_D2S_ADD, a=up, b=r, out=out)
        else:
            raise SystemExit("unknown op %r" % k)
    # infer remaining tensor channels by shape-free simulation
    ch = {p.input_id: p.tensors[p.input_id]}
    def dest(x):
        return ch.get(x, p.tensors[x])
    def setch(x, v):
        if ch.get(x) is None:
            ch[x] = v
        else:
            assert ch[x] == v, ("channel mismatch", x, ch[x], v)
    while len(ch) < len(p.tensors):
        progressed = False
        for (kind, a, b, out, p0, p1, p2, p3) in p.ops:
            if kind == OP_CONV:
                c = p.convs[a]
                if c["in_t"] not in ch:
                    continue
                assert ch[c["in_t"]] == c["ic"]
                setch(c["out_t"], c["oc"]); progressed = True
            elif kind == OP_RELU:
                if a in ch:
                    setch(out, ch[a]); progressed = True
            elif kind == OP_ADD_SHIFT:
                if a in ch and b in ch:
                    assert ch[a] == ch[b]
                    setch(out, ch[a]); progressed = True
            elif kind == OP_CONCAT:
                if a in ch and b in ch:
                    setch(out, ch[a] + ch[b]); progressed = True
            elif kind == OP_D2S_ADD:
                if a in ch and b in ch:
                    assert ch[a] % 4 == 0 and ch[b] == ch[a] // 4
                    setch(out, ch[b]); progressed = True
        if not progressed:
            break
    for tid in range(len(p.tensors)):
        if p.tensors[tid] is None:
            if tid in ch: p.tensors[tid] = ch[tid]
            else: raise SystemExit("cannot infer channels of tensor %d" % tid)
    p.input_id = get_t(ir["input"])
    p.output_id = get_t(ir["output"])
    p.validate()
    return p


def write_plan(p, out_path):
    p.validate()
    blob = bytearray()
    conv_meta = []
    for c in p.convs:
        woff = len(blob)
        wb = np.ascontiguousarray(c["w"], dtype=np.int8).tobytes()
        blob += wb
        while len(blob) % 4: blob += b"\x00"
        boff = len(blob)
        bb = np.ascontiguousarray(c["bias"], dtype="<i4").tobytes()
        blob += bb
        while len(blob) % 4: blob += b"\x00"
        conv_meta.append((c, woff, len(wb), boff, len(bb)))
    out = bytearray()
    out += MAGIC
    out += struct.pack("<7I", 1, len(p.convs), len(p.ops), len(p.tensors),
                       p.input_id, p.output_id, len(blob))
    for (c, woff, wlen, boff, blen) in conv_meta:
        nb = c["name"].encode()
        out += struct.pack("<13I", c["ic"], c["oc"], c["kh"], c["kw"], c["stride"], c["pad"], c["shift"],
                           woff, wlen, boff, blen, c["in_t"], c["out_t"])
        out += struct.pack("<I", len(nb)) + nb
        while len(out) % 4: out += b"\x00"
    for tid, C in enumerate(p.tensors):
        out += struct.pack("<2I", tid, C)
    for op in p.ops:
        out += struct.pack("<8I", *op)
    out += blob
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_bytes(out)
    return len(out), len(blob)


def read_plan(path):
    d = Path(path).read_bytes()
    assert d[:8] == MAGIC, "bad plan magic"
    ver, nconvs, nops, ntens, in_id, out_id, blob_size = struct.unpack_from("<7I", d, 8)
    off = 8 + 28
    convs = []
    for _ in range(nconvs):
        vals = struct.unpack_from("<13I", d, off); off += 52
        ic, oc, kh, kw, stride, pad, shift, woff, wlen, boff, blen, in_t, out_t = vals
        (nl,) = struct.unpack_from("<I", d, off); off += 4
        name = d[off:off + nl].decode(); off += nl
        while off % 4: off += 1
        convs.append(dict(ic=ic, oc=oc, kh=kh, kw=kw, stride=stride, pad=pad, shift=shift,
                          woff=woff, wlen=wlen, boff=boff, blen=blen, in_t=in_t, out_t=out_t, name=name))
    tensors = []
    for _ in range(ntens):
        tid, C = struct.unpack_from("<2I", d, off); off += 8
        tensors.append((tid, C))
    ops = []
    for _ in range(nops):
        ops.append(struct.unpack_from("<8I", d, off)); off += 32
    blob = d[off:off + blob_size]
    assert off + blob_size == len(d), (off, blob_size, len(d))
    return dict(version=ver, input_id=in_id, output_id=out_id, convs=convs, tensors=tensors, ops=ops, blob=blob)


def cmd_info(args):
    pl = read_plan(args.plan)
    print("xnnlc plan: version=%d input=%d output=%d convs=%d ops=%d tensors=%d blob=%d B" % (
        pl["version"], pl["input_id"], pl["output_id"], len(pl["convs"]), len(pl["ops"]),
        len(pl["tensors"]), len(pl["blob"])))
    for i, c in enumerate(pl["convs"]):
        print("  conv%-2d %-10s ic=%-2d oc=%-2d k=%dx%d s=%d p=%d shift=%d w=%dB b=%dB in=t%d out=t%d" % (
            i, c["name"], c["ic"], c["oc"], c["kh"], c["kw"], c["stride"], c["pad"], c["shift"],
            c["wlen"], c["blen"], c["in_t"], c["out_t"]))
    print("  tensors:", " ".join("t%d:%dch" % (t, C) for t, C in pl["tensors"]))
    for i, (kind, a, b, out, p0, p1, p2, p3) in enumerate(pl["ops"]):
        extra = ""
        if kind == OP_CONV: extra = "conv=%d(%s)" % (a, pl["convs"][a]["name"])
        elif kind == OP_ADD_SHIFT: extra = "ea=%d eb=%d eo=%d" % (p0, p1, p2)
        elif kind == OP_CONCAT: extra = "ca=%d cb=%d" % (p0, p1)
        print("  op%-2d %-9s a=%d b=%d out=%d %s" % (i, OP_NAMES.get(kind, str(kind)), a, b, out, extra))


def main():
    ap = argparse.ArgumentParser(description="xnnlc: XRing O3 xnnl graph compiler (host)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c1 = sub.add_parser("compile", help="compile model to .xplan")
    c1.add_argument("frontend", choices=["lite", "ir"])
    c1.add_argument("model", nargs="?", help="LITEW1 file (lite) or IR json (ir)")
    c1.add_argument("--weights", help="LITEW1 weights file for lite front-end")
    c1.add_argument("-o", "--output", required=True, help="output .xplan")
    c1.add_argument("--emit-ir", help="also write the internal IR as JSON (debug)")
    sub.add_parser("info", help="inspect .xplan").add_argument("plan")
    args = ap.parse_args()
    if args.cmd == "compile":
        if args.frontend == "lite":
            wpath = args.weights or args.model
            if not wpath: ap.error("lite front-end needs --weights or positional LITEW1 path")
            p = compile_lite(wpath)
        else:
            if not args.model: ap.error("ir front-end needs model.json")
            p = compile_ir(args.model)
        n, nb = write_plan(p, args.output)
        print("xnnlc: compiled %s -> %s (%d B plan, %d convs, %d ops, %d tensors, weights blob %d B)" % (
            p.name, args.output, n, len(p.convs), len(p.ops), len(p.tensors), nb))
        if args.emit_ir:
            ir = {
                "name": p.name, "input_id": p.input_id, "output_id": p.output_id,
                "tensors": [{"id": i, "channels": c} for i, c in enumerate(p.tensors)],
                "convs": [{"name": c["name"], "ic": c["ic"], "oc": c["oc"], "kh": c["kh"], "kw": c["kw"],
                           "stride": c["stride"], "pad": c["pad"], "shift": c["shift"],
                           "in_t": c["in_t"], "out_t": c["out_t"]} for c in p.convs],
                "ops": [{"kind": OP_NAMES.get(o[0], o[0]), **dict(zip(
                    ["a", "b", "out", "p0", "p1", "p2", "p3"], o[1:]))} for o in p.ops],
            }
            Path(args.emit_ir).write_text(json.dumps(ir, indent=1))
            print("wrote IR", args.emit_ir)
    elif args.cmd == "info":
        cmd_info(args)


if __name__ == "__main__":
    main()
