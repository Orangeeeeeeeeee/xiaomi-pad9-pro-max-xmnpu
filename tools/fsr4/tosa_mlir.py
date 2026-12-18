"""Minimal TOSA 1.1-draft MLIR text emitter for the Arm model-converter (LLVM 23).

Verified syntax notes (probed against tools/model-converter 0.10.0):
  * generic op syntax: "tosa.op"(%a, %b) <{prop = value}> : (tys) -> ty
  * func must carry attributes {tf.entry_function = {inputs = "a,b", outputs = "out"}}
  * tosa.const:  %c = "tosa.const"() <{values = dense<..> : tensor<..>}> : () -> tensor<..>
  * tosa.const_shape: "tosa.const_shape"() <{values = dense<[1,2,3]> : tensor<3xindex>}> : () -> !tosa.shape<3>
  * rescale rounding_mode = #tosa.rounding_mode<SINGLE_ROUND>  (or DOUBLE_ROUND / INEXACT_ROUND)
  * mul takes 3 operands (a, b, shift i8 scalar tensor)
  * conv2d weight layout OHWI [C_out, KH, KW, C_in], depthwise [KH, KW, C_in, M],
    transpose_conv2d weight [C_out, KH, KW, C_in]
  * pad op padding shape is per-dim pairs [b0,e0,b1,e1,...]; conv2d `pad` is [top,bottom,left,right]
  * clamp does not accept i32 (SPIR-V lowering) -> use tosa.maximum/minimum
  * tosa.resize does not accept i32 -> use reshape+concat for 2x nearest upsample
"""
import math
import numpy as np


def fmt_shape(shape):
    return "x".join(str(int(d)) for d in shape)


def tensor_ty(dtype, shape):
    if isinstance(shape, int):
        shape = (shape,)
    return f"tensor<{fmt_shape(shape)}x{dtype}>"


def _lit(v, dtype):
    if dtype.startswith("i") or dtype.startswith("ui"):
        return str(int(v))
    if dtype == "f16":
        f = float(v)
        # hex float literal keeps exact f16 value
        h = np.float16(f)
        return f"{float(h):.9g}"
    return repr(float(v))


def dense_attr(values, dtype, shape):
    arr = np.asarray(values)
    if arr.size == 1:
        return f"dense<{_lit(arr.reshape(-1)[0], dtype)}> : {tensor_ty(dtype, shape)}"
    flat = arr.reshape(-1)
    if np.all(flat == flat[0]):
        return f"dense<{_lit(flat[0], dtype)}> : {tensor_ty(dtype, shape)}"
    body = ", ".join(_lit(v, dtype) for v in flat)
    return f"dense<[{body}]> : {tensor_ty(dtype, shape)}"


def mult_shift(scale, max_shift=62):
    """Represent positive real scale as multiplier * 2^-shift with multiplier in [2^30, 2^31)."""
    s = float(scale)
    if s == 0.0:
        return 0, 0
    if s < 0:
        raise ValueError(f"negative rescale not supported directly: {scale}")
    k = 30 - math.floor(math.log2(s))
    m = int(math.floor(s * (2.0 ** k) + 0.5))
    if m >= (1 << 31):
        k -= 1
        m = int(math.floor(s * (2.0 ** k) + 0.5))
    elif m < (1 << 30):
        k += 1
        m = int(math.floor(s * (2.0 ** k) + 0.5))
    if k > max_shift:
        # keep multiplier 31-bit normalized, clamp shift (only for extremely small scales)
        k = max_shift
        m = int(math.floor(s * (2.0 ** k) + 0.5))
    if k < 0:
        raise ValueError(f"scale too large for rescale: {scale}")
    return m, k


class Graph:
    def __init__(self, args):
        """args: list of (name, dtype, shape) for function inputs (in binding order)."""
        self.args = [(n, d, tuple(s)) for n, d, s in args]
        self.lines = []
        self.n = 0
        self.names = {n: f"%{n}" for n, _, _ in self.args}

    # ---------- infra ----------
    def tmp(self, hint="t"):
        self.n += 1
        return f"%{hint}{self.n}"

    def const(self, values, dtype="i32", shape=None, hint="c"):
        v = self.tmp(hint)
        arr = np.asarray(values)
        if shape is None:
            shape = arr.shape if arr.ndim > 0 else (1,)
        ty = tensor_ty(dtype, shape)
        self.lines.append(
            f'    {v} = "tosa.const"() <{{values = {dense_attr(arr, dtype, shape)}}}> : () -> {ty}'
        )
        return v, dtype, tuple(shape)

    def const_shape(self, values, hint="s"):
        v = self.tmp(hint)
        body = ", ".join(str(int(x)) for x in values)
        self.lines.append(
            f'    {v} = "tosa.const_shape"() <{{values = dense<[{body}]> : tensor<{len(values)}xindex>}}> : () -> !tosa.shape<{len(values)}>'
        )
        return v

    def op(self, opname, operands, out_dtype, out_shape, props=None, hint=None):
        """operands: list of (var, dtype, shape) or raw strings ('raw' gets entries as-is)."""
        v = self.tmp(hint or opname.split(".")[-1][:3])
        ty = tensor_ty(out_dtype, out_shape)
        opnd = []
        tys = []
        for o in operands:
            if isinstance(o, str):
                opnd.append(o)
            else:
                var, dt, sh = o
                opnd.append(var)
                tys.append(tensor_ty(dt, sh))
        props_s = ""
        if props:
            ps = []
            for k, val in props.items():
                ps.append(f"{k} = {val}")
            props_s = " <{" + ", ".join(ps) + "}>"
        self.lines.append(
            f'    {v} = "{opname}"({", ".join(opnd)}){props_s} : ({", ".join(tys)}) -> {ty}'
        )
        return v, out_dtype, tuple(out_shape)

    def call(self, x, hint=None):
        """Use an input arg as an operand."""
        name = x
        for n, d, s in self.args:
            if n == name:
                return (self.names[n], d, s)
        raise KeyError(name)

    # ---------- TOSA ops ----------
    def conv2d(self, x, w, bias, pad=(1, 1, 1, 1), stride=(1, 1), izp=0, wzp=0):
        xv, xd, xs = x
        wv, wd, ws = w
        bv, bd, bs = bias
        N, H, W, C = xs
        CO, KH, KW, CI = ws
        pt, pb, pl, pr = pad
        sy, sx = stride
        OH = (H + pt + pb - KH) // sy + 1
        OW = (W + pl + pr - KW) // sx + 1
        iz = self.const([izp], "i8")
        wz = self.const([wzp], "i8")
        props = dict(
            pad=f"array<i64: {pt}, {pb}, {pl}, {pr}>",
            stride=f"array<i64: {sy}, {sx}>",
            dilation="array<i64: 1, 1>",
            acc_type="i32",
        )
        return self.op("tosa.conv2d", [x, w, bias, iz, wz], "i32", (N, OH, OW, CO), props)

    def dwconv(self, x, w, bias, pad=(1, 1, 1, 1), stride=(1, 1), izp=0, wzp=0):
        xv, xd, xs = x
        wv, wd, ws = w
        N, H, W, C = xs
        KH, KW, CI, M = ws
        pt, pb, pl, pr = pad
        sy, sx = stride
        OH = (H + pt + pb - KH) // sy + 1
        OW = (W + pl + pr - KW) // sx + 1
        assert CI == C and M == 1
        iz = self.const([izp], "i8")
        wz = self.const([wzp], "i8")
        props = dict(
            pad=f"array<i64: {pt}, {pb}, {pl}, {pr}>",
            stride=f"array<i64: {sy}, {sx}>",
            dilation="array<i64: 1, 1>",
            acc_type="i32",
        )
        return self.op(
            "tosa.depthwise_conv2d", [x, w, bias, iz, wz], "i32", (N, OH, OW, C * M), props
        )

    def transpose_conv2d(self, x, w, bias, out_pad=(0, 0, 0, 0), stride=(2, 2), izp=0, wzp=0):
        xv, xd, xs = x
        N, H, W, C = xs
        CO, KH, KW, CI = w[2]
        pt, pb, pl, pr = out_pad
        sy, sx = stride
        OH = (H - 1) * sy + KH + pt + pb
        OW = (W - 1) * sx + KW + pl + pr
        iz = self.const([izp], "i8")
        wz = self.const([wzp], "i8")
        props = dict(
            out_pad=f"array<i64: {pt}, {pb}, {pl}, {pr}>",
            stride=f"array<i64: {sy}, {sx}>",
            acc_type="i32",
        )
        return self.op(
            "tosa.transpose_conv2d", [x, w, bias, iz, wz], "i32", (N, OH, OW, CO), props
        )

    def add(self, a, b):
        assert a[2] == b[2] or True
        shape = tuple(np.broadcast_shapes(a[2], b[2])) if a[2] != b[2] else a[2]
        return self.op("tosa.add", [a, b], "i32", shape)

    def sub(self, a, b):
        shape = a[2] if a[2] == b[2] else tuple(np.broadcast_shapes(a[2], b[2]))
        return self.op("tosa.sub", [a, b], "i32", shape)

    def maximum(self, a, b):
        shape = a[2] if a[2] == b[2] else tuple(np.broadcast_shapes(a[2], b[2]))
        return self.op("tosa.maximum", [a, b], "i32", shape)

    def minimum(self, a, b):
        shape = a[2] if a[2] == b[2] else tuple(np.broadcast_shapes(a[2], b[2]))
        return self.op("tosa.minimum", [a, b], "i32", shape)

    def mul(self, a, b, shift=0):
        s = self.const([shift], "i8")
        shape = a[2] if a[2] == b[2] else tuple(np.broadcast_shapes(a[2], b[2]))
        return self.op("tosa.mul", [a, b, s], "i32", shape)

    def rescale(
        self,
        x,
        scale,
        input_zp=0,
        output_zp=0,
        out_dtype="i8",
        rounding="SINGLE_ROUND",
        per_channel=False,
    ):
        """x: (var, 'i32', shape). scale: scalar float or per-channel list (len == last dim)."""
        xd = x[1]
        shape = x[2]
        if np.isscalar(scale):
            m, k = mult_shift(scale)
            mult = self.const([m], "i32", (1,))
            shift = self.const([k], "i8", (1,))
            pc = False
        else:
            sc = np.asarray(scale, dtype=np.float64).reshape(-1)
            ms = [mult_shift(s) for s in sc]
            mult = self.const([m for m, _ in ms], "i32", (len(sc),))
            shift = self.const([k for _, k in ms], "i8", (len(sc),))
            pc = True
        izp = self.const([input_zp], xd, (1,)) if xd.startswith("i") else self.const([input_zp], xd, (1,))
        ozp = self.const([output_zp], out_dtype, (1,))
        props = dict(
            scale32="true",
            rounding_mode=f"#tosa.rounding_mode<{rounding}>",
            per_channel="true" if pc else "false",
            input_unsigned="false",
            output_unsigned="false",
        )
        return self.op(
            "tosa.rescale", [x, mult, shift, izp, ozp], out_dtype, shape, props
        )

    def concat(self, xs, axis):
        shape = list(xs[0][2])
        shape[axis] = sum(x[2][axis] for x in xs)
        return self.op(
            "tosa.concat", list(xs), xs[0][1], tuple(shape), dict(axis=f"{axis} : i32")
        )

    def pad(self, x, pads_per_dim, pad_const=0):
        """pads_per_dim: list of (before, after) for each dim."""
        flat = [p for pair in pads_per_dim for p in pair]
        s = self.const_shape(flat)
        c = self.const([pad_const], x[1], (1,))
        out_shape = tuple(d + b + a for d, (b, a) in zip(x[2], pads_per_dim))
        return self.op("tosa.pad", [x, s, c], x[1], out_shape)

    def reshape(self, x, new_shape):
        s = self.const_shape(list(new_shape))
        return self.op("tosa.reshape", [x, s], x[1], tuple(new_shape))

    def cast(self, x, out_dtype, input_unsigned=False):
        props = dict(input_unsigned="true") if input_unsigned else None
        return self.op("tosa.cast", [x], out_dtype, x[2], props)

    def splat(self, value, shape, dtype="i32", hint="s"):
        """Splat constant of the given shape (dense<value>)."""
        return self.const([value], dtype, tuple(shape), hint=hint)

    def relu(self, x):
        z = self.splat(0, x[2], x[1])
        return self.maximum(x, z)

    def matmul(self, a, b, azp=0, bzp=0):
        assert a[1] == "i8" and b[1] == "i8"
        az = self.const([azp], "i8", (1,))
        bz = self.const([bzp], "i8", (1,))
        shape = tuple(a[2][:-1]) + (b[2][-1],)
        return self.op("tosa.matmul", [a, b, az, bz], "i32", shape)

    def upsample2x_nearest(self, x):
        """2x nearest upsample via reshape+concat (works for i32 and i8)."""
        v, dt, (N, H, W, C) = x
        r1 = self.reshape(x, (N, H, 1, W, C))
        c1 = self.concat([r1, r1], axis=2)
        r2 = self.reshape(c1, (N, H * 2, W, C))
        r3 = self.reshape(r2, (N, H * 2, W, 1, C))
        c2 = self.concat([r3, r3], axis=3)
        r4 = self.reshape(c2, (N, H * 2, W * 2, C))
        return r4

    # ---------- output ----------
    def text(self, result):
        names = []
        for n, _, _ in self.args:
            names.append(n)
        sig = ", ".join(f"%{n}: {tensor_ty(d, s)}" for n, d, s in self.args)
        inputs_s = ",".join(names)
        self.lines.append(f'    return {result[0]} : {tensor_ty(result[1], result[2])}')
        body = "\n".join(self.lines)
        return (
            "module {\n"
            f'  func.func @main({sig}) -> {tensor_ty(result[1], result[2])} '
            f'attributes {{tf.entry_function = {{inputs = "{inputs_s}", outputs = "out"}}}} {{\n'
            f"{body}\n"
            "  }\n"
            "}\n"
        )
