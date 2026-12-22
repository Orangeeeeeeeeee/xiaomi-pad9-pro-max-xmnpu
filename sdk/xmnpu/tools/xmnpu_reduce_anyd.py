#!/usr/bin/env python3
"""P2 N0：任意 D 的行内归约 `reduce_anyd_v1`（组合式，GC IR；离线本地）。

设计见 `notes/xmnpu-p2-reduce-gemm-design.md` §2；本模块新增文件，不改
`xmnpu_graph_compiler.py` / `xmnpu_tileir*.py` / guard。图由已有 tile 原语组合：

    X[R,D] --copy2d (每 chunk 512 列)--> Xc[R,512] --tile_reduce--> Pc[R] -> 平衡树 combine -> Y[R]

- D%512!=0 时，尾 chunk 的 [w,512) 列用身份元填充：
  sum/mean=0，max=-finfo.max，min=+finfo.max（有限常数；NaN/Inf 输入不支持）。
  实现：一个 tile_pointwise 节点把身份元填进 ident[R,t]（sum/mean 尾部零也可省，
  但统一物化零初始化 copy2d 缓冲 + 身份元拷贝，语义显式且边明确），再用 copy2d 把它
  拷进尾 chunk 的 [w,512)。边：fill→tail_copy←valid_copy、reduce←copy、combine←reduce。
- stage1 每 chunk 一个 `tile_reduce`（rows=R, stride_a=512, stride_c=1, compute=f32,
  kind=sum/max/min；mean 用 sum 在合并后一次乘 f32(1/D)）。partial 缓冲长度 n_pad=Rb*512
  （Rb=ceil(R/512)），只前 R 个标量有效。
- combine：C-1 个 `tile_pointwise`（rows=Rb, width=512, stride_a=512, stride_b=512,
  stride_c=512；expr=add/max/min(ld a, ld b)），按相邻配对、奇数轮空（carry）的固定
  平衡树；最后节点（out y）expr=ld a 或 mean 时 mul(ld a, c(f32(1/D)))。
  参考语义必须按完全相同的树序（块内 9 级相邻配对 fold，块间平衡树，mean 末乘）。

几何限制（TMA u16，见 notes/xmnpu-tileir-v1.md:58 / xmnpu-layout-ops.md:96）：
- R ∈ 1..65535；D ∈ 1..262144（C≤512）。
- R>1：copy2d/reduce 行主序走 TMA，行跨度/形状字段为 u16 → 要求 stride_a≤65535
  （因此连续输入时 D≤65535）；超出报 `E_STRIDE_U16`（不做静默截断）。R==1 时不跨行，
  copy 按单行分段（src_off=c*512, src_row=512 忽略），支持 D≤262144。
- 输入行跨度 stride_a≥D；超出 D 的列不读取。输入值必须有限（默认检查）。
- 输出缓冲长度 Rb*512*eo，只有前 R 个值为结果；语义与实现都只保证这 R 个。
- **尾恒等元对齐（E_ALIGN）**：max/min 且 tail>0 时 tail copy2d 的 dst_off=w_last，
  GC 生成 subbuf 别名使 TMA 描述符基址 = parent_va + w_last*ea。runner 只做 va+off
  无对齐检查（xmnpu_kgraph_run.cpp:1236-1240），而现有真机证据只覆盖 16B 对齐的
  a/c 行别名和 8B 步长 p 行参（notes/xmnpu-p2-rowfallback.md §6.1/§6.2）。未证实前
  validate()（make_ir/compile/run_local/emit 全走）对 `(w_last*ea)%16 != 0` 确定性
  拒绝并报 `E_ALIGN`（含 w_last/ea/字节偏移细节）；reference() 纯数学不检查该对齐
  （内部 validate(check_tail_align=False)），可用于任意 shape 的参考对拍。

注意 canonical key 含 rows/stride，因此不同的 (R, 尾宽 t, dtype/kind/out) 会生成
不同的 tile ELF（方案 A：per-shape 精确 SHA，旧 14 个 ELF 不变）；纯 512 对齐的
不同 D 在同 R 下共享同一 ELF（ELF 大小固定为 ≤4 个内核）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import xmnpu_tileir as T            # noqa: E402
import xmnpu_tileir_ops as TO       # noqa: E402
import xmnpu_graph_compiler as GC   # noqa: E402

VERSION = "reduce_anyd_v1"
W = 512
MAX_C = 512
MAX_D = W * MAX_C            # 262144
MAX_ROWS = 65535
MAX_TMA_U16 = 65535
TAIL_ALIGN = 16              # TMA 描述符基址保守对齐要求（见 validate E_ALIGN 说明）
MAX_R_PER_NODE = 7           # 生成内核单节点行数上限：真机实证仅 R<=7 的 tile_reduce 多行 fold 通过
BAND_ROWS = 4                # 行带大小（<= MAX_R_PER_NODE；4 行 f32 partial 拼接 = 16B 对齐）
DT = {"f16": np.float16, "f32": np.float32}
EA = {"f16": 2, "f32": 4}
KINDS = ("sum", "mean", "max", "min")
OUT_DTYPES = ("f16", "f32")


class ReduceAnydError(ValueError):
    """带诊断码的 reduce_anyd 错误（消息格式: reduce_anyd[E_xxx]: ...）."""


def _fail(code, msg):
    raise ReduceAnydError("reduce_anyd[%s]: %s" % (code, msg))


def _as_int(v, name, code):
    if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
        _fail(code, "%s must be an integer (got %r)" % (name, v))
    return int(v)


def identity_value(dtype, kind):
    """chunk 尾部恒等元（f32/f16 输入 dtype 下可精确表示）."""
    if kind in ("sum", "mean"):
        return 0.0
    if dtype not in DT:
        _fail("E_DTYPE", "dtype must be one of %s (got %r)" % (list(DT), dtype))
    mx = float(np.finfo(DT[dtype]).max)
    return -mx if kind == "max" else mx


def validate(R, D, dtype="f32", kind="sum", out_dtype=None, stride_a=None,
             check_tail_align=True):
    """校验几何/类型，返回规范化几何 dict（失败抛 ReduceAnydError）.

    check_tail_align=False 仅供纯参考（reference）绕过尾恒等元子缓冲 16B 对齐拒绝，
    不用于编译/emit 路径.
    """
    R = _as_int(R, "R", "E_R")
    D = _as_int(D, "D", "E_D")
    if not (1 <= R <= MAX_ROWS):
        _fail("E_R", "R=%d out of range 1..%d (TMA rows u16 limit)" % (R, MAX_ROWS))
    if not (1 <= D <= MAX_D):
        _fail("E_D", "D=%d out of range 1..%d (C=ceil(D/512) must be <= %d)"
              % (D, MAX_D, MAX_C))
    if dtype not in DT:
        _fail("E_DTYPE", "dtype must be one of %s (got %r)" % (list(DT), dtype))
    if kind not in KINDS:
        _fail("E_KIND", "kind must be one of %s (got %r)" % (list(KINDS), kind))
    if out_dtype is None:
        out_dtype = dtype
    if out_dtype not in OUT_DTYPES:
        _fail("E_OUT", "out_dtype must be one of %s (got %r)" % (list(OUT_DTYPES), out_dtype))
    if stride_a is None:
        stride_a = D
    stride_a = _as_int(stride_a, "stride_a", "E_STRIDE")
    if stride_a < D:
        _fail("E_STRIDE", "stride_a=%d must be >= D=%d" % (stride_a, D))
    copy_mode = "single_row" if R == 1 else "row_strided"
    if copy_mode == "row_strided" and stride_a > MAX_TMA_U16:
        _fail("E_STRIDE_U16",
              "R=%d > 1 且 stride_a=%d > %d：copy2d/tile_reduce 的行跨度走 TMA u16 "
              "字段（notes/xmnpu-layout-ops.md:96），无法表示；N0 仅支持 R==1 时 D 到 "
              "%d，或 R>1 时 stride_a<=%d（连续输入即 D<=%d）。大 D 多行需行带/逐行 "
              "展开或等 TMA-in-loop（不在 N0 范围）"
              % (R, stride_a, MAX_TMA_U16, MAX_D, MAX_TMA_U16, MAX_TMA_U16))
    C = (D + W - 1) // W
    Dp = C * W
    tail = Dp - D
    w_last = D - (C - 1) * W
    Rb = (R + W - 1) // W
    has_ident = tail > 0 and kind in ("max", "min")
    ident = identity_value(dtype, kind) if has_ident else None
    ea = EA[dtype]
    banded = R > MAX_R_PER_NODE
    num_bands = (R + BAND_ROWS - 1) // BAND_ROWS if banded else 0
    combine_final_row_fallback = Rb > MAX_R_PER_NODE
    if banded:
        # 逐行带：stock 块拷贝 C + 每带 (ident fill + tail copy + 3C) + combine(C-1) + final
        num_nodes = (C + num_bands * (3 * C + (2 if has_ident else 0))
                     + max(0, C - 1) + 1)
    else:
        num_nodes = 3 * C + (2 if has_ident else 0)
    # plan 节点数：Rb>7 时 combine(C-1)+final 节点以 row_fallback 展开为 Rb 个单行节点
    num_plan_nodes = (num_nodes + C * (Rb - 1)
                      if combine_final_row_fallback else num_nodes)
    tail_off_bytes = w_last * ea if has_ident else None
    tail_aligned = (tail_off_bytes % TAIL_ALIGN == 0) if has_ident else True
    if check_tail_align and has_ident and not tail_aligned:
        _fail("E_ALIGN",
              "max/min 且 tail=%d>0：尾恒等元 copy2d 写到 x__c%d 的 dst_off=w_last=%d "
              "元素 → subbuf 基址偏移 w_last*ea=%d*%d=%d bytes，%d %% %d = %d != 0，"
              "非 16B 对齐。GC copy2d 对 dst_off>0 生成 subbuf 别名，runner 仅 "
              "va+off 无对齐检查（xmnpu_kgraph_run.cpp:1236-1240），TMA 描述符基址"
              "对齐目前仅验证过 16B 对齐的 a/c 行别名与 8B 步长 p 行参"
              "（notes/xmnpu-p2-rowfallback.md §6.1/§6.2）；未证实前编译期拒绝。"
              "对齐要求：w_last*ea %% %d == 0（f32: w_last%%4==0；f16: w_last%%8==0）；"
              "可改用对齐的 D（如 D%%512==0 走无尾路径）或 sum/mean（尾零由缓冲 "
              "init=zero，不建 tail copy），或待单节点探针证实后放宽"
              % (tail, C - 1, w_last, w_last, ea, tail_off_bytes,
                 tail_off_bytes, TAIL_ALIGN, tail_off_bytes % TAIL_ALIGN,
                 TAIL_ALIGN))
    nbytes_in = ((R - 1) * stride_a + D) * ea
    nbytes_out = R * EA[out_dtype]
    return dict(
        version=VERSION, R=R, D=D, dtype=dtype, out_dtype=out_dtype, kind=kind,
        stride_a=stride_a, C=C, Dp=Dp, tail=tail, w_last=w_last, Rb=Rb,
        ident=ident, has_ident=has_ident, copy_mode=copy_mode,
        tail_dst_off_bytes=tail_off_bytes, tail_dst_aligned=tail_aligned,
        num_nodes=num_nodes,
        num_plan_nodes=num_plan_nodes,
        banded=banded, num_bands=num_bands, band_rows=BAND_ROWS,
        max_r_per_node=MAX_R_PER_NODE,
        stage1_rows_per_node=(BAND_ROWS if banded else R),
        combine_final_rows=Rb,
        combine_final_row_fallback=combine_final_row_fallback,
        stock_copy_dispatch=R,
        nbytes_in=nbytes_in, nbytes_out=nbytes_out,
    )


def _rows_from_raw(raw, geo):
    """从紧凑前缀输入缓冲抽 (R,D) 有效元素（dtype=输入 dtype）."""
    npdt = DT[geo["dtype"]]
    R, D, sa = geo["R"], geo["D"], geo["stride_a"]
    flat = np.frombuffer(raw, dtype=npdt)
    if sa == D or R == 1:
        return flat[:R * D].reshape(R, D).copy()
    idx = (np.arange(R, dtype=np.int64)[:, None] * sa
           + np.arange(D, dtype=np.int64)[None, :])
    return flat[idx].copy()


def x_to_buffer(x, geo, check_finite=True):
    """把 x（numpy / bytes）规范为紧凑前缀缓冲 bytes 与 (R,D) 值数组.

    缓冲长度 = ((R-1)*stride_a + D)*elem；行 r 的列 0..D-1 在偏移 r*stride_a 处。
    ndarray 可为 (R,D) 或（stride_a>D 时）(R,stride_a)，按输入 dtype 转换后取有效列；
    bytes 必须 >= 该长度（多出的尾部忽略）。
    """
    R, D, dtype, sa = geo["R"], geo["D"], geo["dtype"], geo["stride_a"]
    npdt = DT[dtype]
    need = geo["nbytes_in"]
    if isinstance(x, np.ndarray):
        arr = np.asarray(x)
        ok_shape = (arr.shape == (R, D)) or (sa > D and arr.shape == (R, sa))
        if not ok_shape:
            _fail("E_XSHAPE", "x shape %r incompatible with R=%d D=%d stride_a=%d"
                  % (arr.shape, R, D, sa))
        rows = np.asarray(arr[:, :D], dtype=npdt)
        if sa == D:
            raw = rows.tobytes()
        else:
            buf = np.zeros((R, sa), dtype=npdt)
            buf[:, :D] = rows
            raw = buf.reshape(-1).tobytes()[:need]
    elif isinstance(x, (bytes, bytearray, memoryview)):
        raw = bytes(x)
        if len(raw) < need:
            _fail("E_XBYTES", "x buffer has %d bytes, need %d (((R-1)*stride_a+D)*elem)"
                  % (len(raw), need))
        if len(raw) > need:
            raw = raw[:need]
        rows = _rows_from_raw(raw, geo)
    else:
        _fail("E_XTYPE", "x must be numpy.ndarray or bytes-like (got %s)"
              % type(x).__name__)
    if check_finite and not np.isfinite(rows).all():
        _fail("E_NONFINITE", "input x contains NaN/Inf (finite inputs only; identity "
              "padding assumes finite values)")
    return raw, rows


def _pair_fold(chunk, kind):
    """对 (R,512) f32 按相邻配对 9 级树 fold（与硬件/reduce 参考一致）."""
    a = chunk
    if kind in ("sum", "mean"):
        while a.shape[1] > 1:
            a = (a[:, 0::2] + a[:, 1::2]).astype(np.float32)
    elif kind == "max":
        while a.shape[1] > 1:
            a = np.maximum(a[:, 0::2], a[:, 1::2]).astype(np.float32)
    else:  # min
        while a.shape[1] > 1:
            a = np.minimum(a[:, 0::2], a[:, 1::2]).astype(np.float32)
    return a[:, 0].astype(np.float32)


def reference(x, R, D, dtype="f32", kind="sum", out_dtype=None, stride_a=None,
              check_finite=True):
    """reduce_anyd_v1 的独立 numpy 参考（固定树序），返回 (R,) out_dtype 数组."""
    geo = validate(R, D, dtype=dtype, kind=kind, out_dtype=out_dtype,
                   stride_a=stride_a, check_tail_align=False)
    _, rows = x_to_buffer(x, geo, check_finite=check_finite)
    rows32 = rows.astype(np.float32)
    Rr, C, tail = geo["R"], geo["C"], geo["tail"]
    ident = geo["ident"]
    Dd = geo["D"]
    partials = []
    for c in range(C):
        start = c * W
        w = min(W, Dd - start)
        if w == W:
            chunk = rows32[:, start:start + W].copy()
        else:
            chunk = np.empty((Rr, W), dtype=np.float32)
            chunk[:, :w] = rows32[:, start:start + w]
            chunk[:, w:] = np.float32(ident if ident is not None else 0.0)
        partials.append(_pair_fold(chunk, kind))
    cur = partials
    while len(cur) > 1:
        nxt = []
        for i in range(0, len(cur), 2):
            if i + 1 >= len(cur):
                nxt.append(cur[i])
                continue
            a, b = cur[i], cur[i + 1]
            if kind in ("sum", "mean"):
                r = (a + b).astype(np.float32)
            elif kind == "max":
                r = np.maximum(a, b).astype(np.float32)
            else:
                r = np.minimum(a, b).astype(np.float32)
            nxt.append(r)
        cur = nxt
    res = cur[0].astype(np.float32)
    if kind == "mean":
        res = (res * np.float32(1.0 / np.float64(Dd))).astype(np.float32)
    return res.astype(DT[geo["out_dtype"]])


def _check_name(name, what):
    if not isinstance(name, str) or not name or not all(
            ch.isalnum() or ch == "_" for ch in name):
        _fail("E_NAME", "%s=%r must match [A-Za-z0-9_]+" % (what, name))


def make_ir(R, D, dtype="f32", kind="sum", out_dtype=None, stride_a=None, x=None,
            input_name="x", output_name="y", check_finite=True):
    """构造 GC IR（tile 原语组合）。返回 (ir, info). x=None 时不带 hex 输入."""
    geo = validate(R, D, dtype=dtype, kind=kind, out_dtype=out_dtype, stride_a=stride_a)
    _check_name(input_name, "input_name")
    _check_name(output_name, "output_name")
    if input_name == output_name:
        _fail("E_NAME", "input_name and output_name must differ")
    xbytes = None
    if x is not None:
        xbytes, _rows = x_to_buffer(x, geo, check_finite=check_finite)
    R, D, dt = geo["R"], geo["D"], geo["dtype"]
    C, tail, w_last, Rb = geo["C"], geo["tail"], geo["w_last"], geo["Rb"]
    out_dt, kind = geo["out_dtype"], geo["kind"]
    ea = EA[dt]
    chunk_bytes = R * W * ea
    nodes = []
    ident_name = output_name + "__ident"
    dummy_name = output_name + "__dummy"
    has_ident = geo["ident"] is not None
    banded = geo["banded"]
    num_bands = geo["num_bands"]
    red_kind = "sum" if kind == "mean" else kind

    if not banded:
        # 1) identity tail fill (tile_pointwise writing ident[R,tail]) -- first so it is
        #    a producer of ident for the tail copy edge fill -> tail_copy.
        if has_ident:
            ident_val = geo["ident"]
            fill_expr = T.add(T.ld("a"), T.c(float(ident_val)))
            nodes.append({
                "op": "tile_pointwise", "in": [dummy_name], "out": ident_name,
                "in_dtype": dt, "out_dtype": dt, "rows": R, "width": tail,
                "stride_a": tail, "stride_c": tail, "expr": fill_expr,
            })

        # 2) valid chunk copies: X row r cols [c*512, c*512+w) -> chunk_c row r [0,w)
        src_row = W if geo["copy_mode"] == "single_row" else geo["stride_a"]
        for c in range(C):
            start = c * W
            w = min(W, D - start)
            xcn = "%s__c%d" % (input_name, c)
            nodes.append({
                "op": "copy2d", "in": [input_name], "out": xcn, "dtype": dt,
                "src_off": start, "dst_off": 0, "rows": R, "copy": w,
                "src_row": src_row, "dst_row": W, "out_bytes": chunk_bytes,
            })

        # 3) identity tail copy into last chunk row r cols [w_last, 512)
        if has_ident:
            xct = "%s__c%d" % (input_name, C - 1)
            nodes.append({
                "op": "copy2d", "in": [ident_name], "out": xct, "dtype": dt,
                "src_off": 0, "dst_off": w_last, "rows": R, "copy": tail,
                "src_row": tail, "dst_row": W, "out_bytes": chunk_bytes,
            })

        # 4) stage-1 chunk reductions (rows=R, stride_a=512, compact f32 [R])
        for c in range(C):
            xcn = "%s__c%d" % (input_name, c)
            pcn = "%s__p%d" % (output_name, c)
            nodes.append({
                "op": "tile_reduce", "in": [xcn], "out": pcn,
                "in_dtype": dt, "out_dtype": "f32", "kind": red_kind,
                "compute": "f32", "rows": R, "stride_a": W, "stride_c": 1,
                "n": R * W,
            })
    else:
        # R > MAX_R_PER_NODE：保守行带 lowering（rb2 真机 R=600 FAIL 后新增）.
        #  - stock 块拷贝 X->Xc 仍为单节点（未改动的 stock DemoAddKernel；rb2 n0 在
        #    R=600 真机逐字节正确；大 dispatch 另有 notes §7.1 R<=8192 证据）；
        #  - 所有生成内核（tile_reduce/tile_pointwise）每节点 rows<=BAND_ROWS(4)<=7：
        #    Xc band 提取 (src_off=r0*512, 16B 对齐) -> band reduce (rows=rg) ->
        #    f32 partial copy2d 拼到 P_c[dst_off=r0]（4*4=16B 对齐）；
        #  - tail ident fill/copy 同按 band 切分；max/min 恒等元只填 tail 列；
        #  - band 间无共享状态；最终 combine/final 仍用已验证 pointwise v1（Rb<=7），
        #    Rb>7 时节点加 row_fallback=True（逐行单行视图，dispatch=1）.
        src_row = W if geo["copy_mode"] == "single_row" else geo["stride_a"]
        for c in range(C):
            start = c * W
            w = min(W, D - start)
            xcn = "%s__c%d" % (input_name, c)
            nodes.append({
                "op": "copy2d", "in": [input_name], "out": xcn, "dtype": dt,
                "src_off": start, "dst_off": 0, "rows": R, "copy": w,
                "src_row": src_row, "dst_row": W, "out_bytes": chunk_bytes,
            })
        p_bytes = Rb * W * 4
        ident_val = geo["ident"]
        fill_expr = T.add(T.ld("a"), T.c(float(ident_val))) if has_ident else None
        for g in range(num_bands):
            r0 = g * BAND_ROWS
            rg = min(BAND_ROWS, R - r0)
            if has_ident:
                ident_g = "%s__b%d_ident" % (output_name, g)
                nodes.append({
                    "op": "tile_pointwise", "in": [dummy_name], "out": ident_g,
                    "in_dtype": dt, "out_dtype": dt, "rows": rg, "width": tail,
                    "stride_a": tail, "stride_c": tail, "expr": fill_expr,
                })
            xb_names = []
            for c in range(C):
                w = min(W, D - c * W)
                xcn = "%s__c%d" % (input_name, c)
                xbn = "%s__b%d_c%d" % (input_name, g, c)
                xb_names.append(xbn)
                nodes.append({
                    "op": "copy2d", "in": [xcn], "out": xbn, "dtype": dt,
                    "src_off": r0 * W, "dst_off": 0, "rows": rg, "copy": w,
                    "src_row": W, "dst_row": W, "out_bytes": rg * W * ea,
                })
            if has_ident:
                nodes.append({
                    "op": "copy2d", "in": [ident_g], "out": xb_names[C - 1],
                    "dtype": dt, "src_off": 0, "dst_off": w_last, "rows": rg,
                    "copy": tail, "src_row": tail, "dst_row": W,
                    "out_bytes": rg * W * ea,
                })
            pb_names = []
            for c in range(C):
                pbn = "%s__b%d_p%d" % (output_name, g, c)
                pb_names.append(pbn)
                nodes.append({
                    "op": "tile_reduce", "in": [xb_names[c]], "out": pbn,
                    "in_dtype": dt, "out_dtype": "f32", "kind": red_kind,
                    "compute": "f32", "rows": rg, "stride_a": W, "stride_c": 1,
                    "n": rg * W,
                })
            for c in range(C):
                pcn = "%s__p%d" % (output_name, c)
                nodes.append({
                    "op": "copy2d", "in": [pb_names[c]], "out": pcn,
                    "dtype": "f32", "src_off": 0, "dst_off": r0, "rows": 1,
                    "copy": rg, "src_row": rg, "dst_row": rg,
                    "out_bytes": p_bytes,
                })

    # 5) balanced pairwise combine tree (odd element carried unchanged to next round)
    rf = {"row_fallback": True} if geo["combine_final_row_fallback"] else {}
    cur = ["%s__p%d" % (output_name, c) for c in range(C)]
    if len(cur) > 1:
        if kind in ("sum", "mean"):
            comb_expr = T.add(T.ld("a"), T.ld("b"))
        elif kind == "max":
            comb_expr = T.max_(T.ld("a"), T.ld("b"))
        else:
            comb_expr = T.min_(T.ld("a"), T.ld("b"))
        rnd = 0
        while len(cur) > 1:
            nxt = []
            for i in range(0, len(cur), 2):
                if i + 1 >= len(cur):
                    nxt.append(cur[i])
                    continue
                outn = "%s__m%d_%d" % (output_name, rnd, i // 2)
                nodes.append({
                    "op": "tile_pointwise", "in": [cur[i], cur[i + 1]],
                    "out": outn, "in_dtype": "f32", "out_dtype": "f32",
                    "rows": Rb, "width": W, "stride_a": W, "stride_b": W,
                    "stride_c": W, "expr": comb_expr, **rf,
                })
                nxt.append(outn)
            cur = nxt
            rnd += 1

    # 6) final cast (+ mean multiply once by f32(1/D) in f32)
    last = cur[0]
    if kind == "mean":
        final_expr = T.mul(T.ld("a"), T.c(float(np.float32(1.0 / float(D)))))
    else:
        final_expr = T.ld("a")
    nodes.append({
        "op": "tile_pointwise", "in": [last], "out": output_name,
        "in_dtype": "f32", "out_dtype": out_dt, "rows": Rb, "width": W,
        "stride_a": W, "stride_c": W, "expr": final_expr, **rf,
    })

    inp = {
        "name": input_name, "dtype": dt, "shape": [R, D],
        "bytes": geo["nbytes_in"],
        "init": ("hex:" + xbytes.hex()) if xbytes is not None else "in",
    }
    ir = {"inputs": [inp], "outputs": [output_name], "nodes": nodes}
    info = dict(geo)
    info.update({
        "num_nodes": len(nodes),
        "num_chunks": C,
        "num_combine_nodes": max(0, C - 1),
        "has_ident": has_ident,
        "input_name": input_name,
        "output_name": output_name,
    })
    return ir, info


def compile_ir(ir):
    """GC.compile_graph 的薄封装（完整校验 + 节点/边/别名/ELF 名）."""
    return GC.compile_graph(ir)


def run_local(R, D, x=None, dtype="f32", kind="sum", out_dtype=None, stride_a=None,
              input_name="x", output_name="y", check_finite=True):
    """本地闭环：make_ir → GC.compile_graph → GC.interpret → 与 reference 逐字节对拍.

    返回 dict（info/compiled/ir/match/out_bytes/ref_bytes/out/ref/plan/elf_bytes）.
    """
    ir, info = make_ir(R, D, dtype=dtype, kind=kind, out_dtype=out_dtype,
                       stride_a=stride_a, x=x, input_name=input_name,
                       output_name=output_name, check_finite=check_finite)
    compiled = compile_ir(ir)
    # 合并/最终节点按 Rb*512 lanes 计算；未使用 lane 来自 partial 缓冲的 init=0x55
    # （f32 ~1.2e13），f16 输出转换时它们可能溢出告警。前 R 个结果不受影响；这里仅
    # 屏蔽这些与结果无关的 overflow/invalid 告警（不影响值）。
    with np.errstate(over="ignore", invalid="ignore"):
        env = GC.interpret(ir, compiled)
    out_buf = bytes(env[output_name])
    out_ea = EA[info["out_dtype"]]
    nout = R * out_ea
    out_bytes = out_buf[:nout]
    ref = reference(x, R, D, dtype=dtype, kind=kind, out_dtype=out_dtype,
                    stride_a=stride_a, check_finite=check_finite)
    ref_bytes = ref.astype(DT[info["out_dtype"]]).tobytes()
    plan = compiled["plan"]
    info = dict(info)
    info["plan_sha256"] = hashlib.sha256(plan.encode("utf-8")).hexdigest()
    info["plan_bytes"] = len(plan)
    info["elf_name"] = compiled.get("tile_elf")
    funcs = compiled.get("tile_funcs") or {}
    info["elf_kernels"] = sorted(T.func_kernel_name(f) for f in funcs.values())
    if compiled.get("tile_elf"):
        info["elf_bytes"] = len(TO.elf_bytes(funcs))
        info["elf_sha256"] = hashlib.sha256(TO.elf_bytes(funcs)).hexdigest()
    return {
        "info": info, "compiled": compiled, "ir": ir,
        "out": np.frombuffer(out_bytes, dtype=DT[info["out_dtype"]]).copy(),
        "out_bytes": out_bytes, "ref": ref, "ref_bytes": ref_bytes,
        "match": out_bytes == ref_bytes,
        "out_buf": out_buf, "plan": plan,
    }


def emit(R, D, out_dir, x=None, dtype="f32", kind="sum", out_dtype=None, stride_a=None,
         input_name="x", output_name="y", check_finite=True, tag=None,
         eof_ok=False):
    """本地生成可后续入册的 plan/ELF/input/expected 并校验 bit-exact.

    写 <tag>.xkg / tile_<hash>.elf(+recipe) / <input>.bin（pad 到 buf size）/
    <tag>.expected.bin / <tag>.meta.json；返回路径与 sha 值.
    """
    if x is None:
        _fail("E_EMIT", "emit requires x (input data) to write input/expected files")
    r = run_local(R, D, x=x, dtype=dtype, kind=kind, out_dtype=out_dtype,
                  stride_a=stride_a, input_name=input_name, output_name=output_name,
                  check_finite=check_finite)
    if not r["match"] and not eof_ok:
        _fail("E_MISMATCH", "local interpret vs reference mismatch; refusing to emit")
    info = r["info"]
    compiled = r["compiled"]
    os.makedirs(out_dir, exist_ok=True)
    base = tag or ("reduce_anyd_%s_%s_to_%s_R%d_D%d%s" % (
        kind, dtype, info["out_dtype"], R, D,
        "" if info["stride_a"] == D else "_s%d" % info["stride_a"]))
    plan_path = os.path.join(out_dir, base + ".xkg")
    with open(plan_path, "w") as fp:
        fp.write(r["plan"])
    elf_path, elf_data = TO.write_tile_elf(compiled, out_dir)
    xbuf, _ = x_to_buffer(x, info, check_finite=check_finite)
    in_size = compiled["bufs"][input_name]["size"]
    in_path = os.path.join(out_dir, base + ".in.bin")
    with open(in_path, "wb") as fp:
        fp.write(xbuf + b"\x00" * max(0, in_size - len(xbuf)))
    exp_path = os.path.join(out_dir, base + ".expected.bin")
    with open(exp_path, "wb") as fp:
        fp.write(r["ref_bytes"])
    meta = dict(info)
    meta.update({
        "match": r["match"],
        "plan": os.path.basename(plan_path),
        "elf": os.path.basename(elf_path),
        "input_bin": os.path.basename(in_path),
        "input_bin_bytes": in_size,
        "expected_bin": os.path.basename(exp_path),
        "expected_bytes": len(r["ref_bytes"]),
        "plan_sha256": hashlib.sha256(r["plan"].encode("utf-8")).hexdigest(),
        "elf_sha256": hashlib.sha256(elf_data).hexdigest(),
        "input_sha256": hashlib.sha256(xbuf).hexdigest(),
        "expected_sha256": hashlib.sha256(r["ref_bytes"]).hexdigest(),
    })
    meta_path = os.path.join(out_dir, base + ".meta.json")
    with open(meta_path, "w") as fp:
        json.dump(meta, fp, indent=1, sort_keys=True)
    return {
        "meta": meta, "plan": plan_path, "elf": elf_path,
        "input_bin": in_path, "expected_bin": exp_path, "meta_json": meta_path,
        "match": r["match"],
    }


def _cli():
    ap = argparse.ArgumentParser(description="reduce_anyd_v1 local closed loop (offline)")
    ap.add_argument("--R", type=int, default=4)
    ap.add_argument("--D", type=int, default=1000)
    ap.add_argument("--dtype", default="f32", choices=list(DT))
    ap.add_argument("--kind", default="sum", choices=list(KINDS))
    ap.add_argument("--out-dtype", default=None, choices=list(OUT_DTYPES))
    ap.add_argument("--stride-a", type=int, default=None)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--emit-dir", default=None)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    x = rng.standard_normal((args.R, args.D)).astype(DT[args.dtype])
    if args.emit_dir:
        r = emit(args.R, args.D, args.emit_dir, x=x, dtype=args.dtype,
                 kind=args.kind, out_dtype=args.out_dtype, stride_a=args.stride_a)
        print(json.dumps(r["meta"], indent=1, sort_keys=True))
        print("files:", r["plan"], r["elf"], r["input_bin"], r["expected_bin"])
        if not r["match"]:
            sys.exit(1)
    else:
        r = run_local(args.R, args.D, x=x, dtype=args.dtype, kind=args.kind,
                      out_dtype=args.out_dtype, stride_a=args.stride_a)
        info = r["info"]
        print(json.dumps({k: info[k] for k in (
            "version", "R", "D", "dtype", "out_dtype", "kind", "stride_a", "C",
            "Dp", "tail", "Rb", "num_nodes", "plan_bytes", "plan_sha256",
            "elf_name", "elf_kernels")}, indent=1, sort_keys=True))
        print("match:", r["match"])
        if not r["match"]:
            diffs = np.nonzero(np.asarray(r["out"]).view(np.uint8)
                               != np.asarray(r["ref"].astype(DT[info["out_dtype"]])).view(np.uint8))[0]
            print("first byte diffs:", diffs[:16], "out[:4]=", r["out"][:4],
                  "ref[:4]=", r["ref"][:4])
            sys.exit(1)


if __name__ == "__main__":
    _cli()
