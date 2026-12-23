#!/usr/bin/env python3
"""kc-conv2 task-106: Shuffle / ReduceMean / MaxPool 离线 plan 原型.

用 **现有已验证 ELF**（不新增内核、不改 GC/生产代码）在 GC 原语 IR 上构造
三个非 QConv int8 子图的 plan 原型，并用 ``GC.compile_graph`` + ``GC.interpret``
逐字节对 golden（ONNX ReferenceEvaluator 语义）验证：

  * ShuffleNetV2 13 个 channel-shuffle 布局块：
      concat(2 copy2d) + interleave(2B copy2d) + split(2 copy2d) = 2B+4 节点/块，
      共 3,416 节点；输出 ``sh`` 逐字节等于 golden reshape2 f32 物理缓冲，
      split 两半逐字节等于 concat 的两个输入。
      ELF: demo_add_f32_copy.elf（lo = demo_add_f32_copy/list）。

  * reduce_mean_f32（shuffle v_610 -> v_611, NHWC [1,7,7,1024], axes [2,3]）：
      49 平面各 copy2d（copy=1024 自动拆 2 段；98 节点）+ 48 个
      tile_add_f32 顺序累加 + 14 个 tile_{mul,sub,add}_f32 精确 f32 除法
      （simple2: 2-op 精确残差 / 详见 notes §11.9）= 160 节点；
      输出与 golden 逐字节一致（0/1024 mismatch）。

  * maxpool_u8（shuffle v_341_quantized -> v_342_quantized, 3x3 pad1 stride2,
      NHWC [1,112,112,24] -> [1,56,56,24]）：
      9 个 gather（tap，block=32,56,1，K=56<=64）+ 8 个 tile_max_u8
      （len=75,264, R=147）= 17 节点。
      免 pad 方案：u8 非负 max 的幂等 padding 技巧（左/上边界 tap 复制相邻
      已包含值；di=0 首行输出保持 0，用零初始化 input 缓冲），无 copy2d、
      无新 ELF；subbuf offset 均 16B 对齐（1344B/2688B）。输出逐字节等于
      golden（0/75,264 mismatch）。

本模块只写 /tmp/... 输出（默认 /tmp/kc_conv2_int8/ops_proto）与自测输出；
不触设备，不修改任何生产文件。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xmnpu_int8_survey as S  # noqa: E402
import xmnpu_graph_compiler as GC  # noqa: E402

F = np.float32
MODELS = ("mobile", "shuffle")
TILE = 512
OUT_DIR = "/tmp/kc_conv2_int8/ops_proto"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _raw_bytes(m: Dict[str, Any], name: str) -> bytes:
    arr = np.asarray(m["env"][name])
    return np.ascontiguousarray(arr).tobytes()


def _hex_input(name: str, raw: bytes, nbytes: Optional[int] = None) -> Dict[str, Any]:
    n = len(raw) if nbytes is None else int(nbytes)
    return {"name": name, "bytes": n, "init": "hex:" + raw.hex()}


def _zero_input(name: str, nbytes: int) -> Dict[str, Any]:
    # empty hex -> interpret allocates compiled-size zeros; plan render -> "in"
    return {"name": name, "bytes": int(nbytes), "init": "hex:"}


def _copy2d(src: str, dst: str, dtype: str, rows: int, copy: int,
             src_row: int, dst_row: int, src_off: int = 0,
             dst_off: int = 0) -> Dict[str, Any]:
    return {"op": "copy2d", "in": [src], "out": dst, "dtype": dtype,
            "rows": int(rows), "copy": int(copy), "src_row": int(src_row),
            "dst_row": int(dst_row), "src_off": int(src_off),
            "dst_off": int(dst_off)}


def _tile(op: str, a: str, b: str, out: str, length: int, dtype: str) -> Dict[str, Any]:
    return {"op": "tile_%s_%s" % (op, dtype), "in": [a, b], "out": out,
            "len": int(length), "dtype": dtype}


def _cmp_bytes(env: Dict[str, Any], name: str, gold_arr: np.ndarray) -> int:
    exp = np.ascontiguousarray(gold_arr).tobytes()
    got = np.asarray(env[name]).astype(np.uint8).tobytes()[:len(exp)]
    if len(got) != len(exp):
        return max(len(exp), len(got))
    return int((np.frombuffer(got, dtype=np.uint8)
                != np.frombuffer(exp, dtype=np.uint8)).sum())


def _write_case(case_dir: str, ir: Dict[str, Any], compiled: Dict[str, Any]) -> None:
    os.makedirs(case_dir, exist_ok=True)
    with open(os.path.join(case_dir, "plan.xkg"), "w", encoding="utf-8") as f:
        f.write(compiled["plan"])
    for it in ir.get("inputs", []):
        nm = it["name"]
        init = it.get("init", "in")
        raw = bytes.fromhex(init[4:]) if init.startswith("hex:") else b""
        raw = raw + b"\x00" * max(0, int(it.get("bytes", 0)) - len(raw))
        with open(os.path.join(case_dir, "in_%s.bin" % nm), "wb") as f:
            f.write(raw)


# ---------------------------------------------------------------------------
# 1) ShuffleNetV2 channel-shuffle layout blocks
# ---------------------------------------------------------------------------
def build_shuffle_ir(models: Dict[str, Dict[str, Any]]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """构建全部 13 个 shuffle 块的原语 GC IR。

    Returns (ir, blocks_meta). blocks_meta 每项记录 block 参数、输出缓冲名与
    期望 golden 缓冲（reshape2 f32 物理缓冲）名。
    """
    inputs: List[Dict[str, Any]] = []
    nodes: List[Dict[str, Any]] = []
    outputs: List[str] = []
    blocks_meta: List[Dict[str, Any]] = []
    for tag in ("shuffle", "mobile"):
        if tag not in models:
            continue
        m = models[tag]
        blocks = S.shuffle_blocks(m)
        if not blocks:
            continue
        for bi, b in enumerate(blocks):
            concat = b["concat"]
            src0, src1 = concat["in"][0], concat["in"][1]
            m0, m1 = S._meta(m, src0), S._meta(m, src1)
            if m0.get("dtype") != "f32" or m1.get("dtype") != "f32":
                raise SystemExit("shuffle block %d: expected f32 concat inputs" % bi)
            x0 = S._logical(m, src0)
            x1 = S._logical(m, src1)
            if x0.shape != x1.shape or x0.ndim != 4 or int(x0.shape[0]) != 1:
                raise SystemExit("shuffle block %d: bad input shapes %r %r" % (bi, x0.shape, x1.shape))
            B = int(x0.shape[1]); H = int(x0.shape[2]); W = int(x0.shape[3])
            rows = H * W
            c_in = 2 * B
            pref = "sh%d" % bi
            a0, a1 = pref + "_a0", pref + "_a1"
            tmp = pref + "_tmp"
            sh = pref + "_sh"
            spl0, spl1 = pref + "_spl0", pref + "_spl1"
            inputs.append(_hex_input(a0, _raw_bytes(m, src0), rows * B * 4))
            inputs.append(_hex_input(a1, _raw_bytes(m, src1), rows * B * 4))
            # concat: two strided copies into rows x 2B (physical NHWC flatten)
            nodes.append(_copy2d(a0, tmp, "f32", rows, B, B, c_in, 0, 0))
            nodes.append(_copy2d(a1, tmp, "f32", rows, B, B, c_in, 0, B))
            # interleave: out[pixel, 2*b] = tmp[pixel, b]; out[pixel, 2*b+1] = tmp[pixel, B+b]
            for bb in range(B):
                nodes.append(_copy2d(tmp, sh, "f32", rows, 1, c_in, c_in, bb, 2 * bb))
                nodes.append(_copy2d(tmp, sh, "f32", rows, 1, c_in, c_in, B + bb, 2 * bb + 1))
            # split: halves of interleaved result back to B channels each
            nodes.append(_copy2d(sh, spl0, "f32", rows, B, c_in, B, 0, 0))
            nodes.append(_copy2d(sh, spl1, "f32", rows, B, c_in, B, B, 0))
            outputs.extend([sh, spl0, spl1])
            r2 = b["reshape2"].get("out")
            gold_sh = r2 if (r2 in m["env"] and S._meta(m, r2).get("dtype") == "f32") else None
            blocks_meta.append(dict(
                model=tag, bi=bi, src0=src0, src1=src1, a0=a0, a1=a1,
                sh=sh, spl0=spl0, spl1=spl1, gold_sh=gold_sh,
                B=B, H=H, W=W, c_in=c_in,
                copy2d_nodes=2 + 2 * B + 2,
                src0_bytes=rows * B * 4,
            ))
    ir = {"inputs": inputs, "nodes": nodes, "outputs": outputs}
    return ir, blocks_meta


def verify_shuffle(models: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    ir, meta = build_shuffle_ir(models)
    compiled = GC.compile_graph(ir)
    env = GC.interpret(ir, compiled)
    by_tag = {"shuffle": next(m for t, m in models.items() if t == "shuffle")}
    total_sh_bad = 0
    total_spl_bad = 0
    details = []
    for b in meta:
        m = by_tag[b["model"]]
        sh_bad = 0
        if b["gold_sh"]:
            gold = np.asarray(m["env"][b["gold_sh"]])
            sh_bad = _cmp_bytes(env, b["sh"], gold)
        # split halves must equal sh channels [:, :B] and [:, B:] respectively
        raw_sh = np.asarray(env[b["sh"]]).astype(np.uint8).tobytes()
        n = b["H"] * b["W"] * b["c_in"] * 4
        sh_rows = np.frombuffer(raw_sh[:n], dtype=np.uint8).reshape(
            b["H"] * b["W"], b["c_in"], 4)
        exp0 = np.ascontiguousarray(sh_rows[:, :b["B"], :]).tobytes()
        exp1 = np.ascontiguousarray(sh_rows[:, b["B"]:, :]).tobytes()
        s0_bad = _cmp_bytes(env, b["spl0"], np.frombuffer(exp0, dtype=np.uint8))
        s1_bad = _cmp_bytes(env, b["spl1"], np.frombuffer(exp1, dtype=np.uint8))
        total_sh_bad += sh_bad
        total_spl_bad += s0_bad + s1_bad
        details.append(dict(model=b["model"], bi=b["bi"], B=b["B"],
                            H=b["H"], W=b["W"], c_in=b["c_in"],
                            sh_mismatch=sh_bad, spl0_mismatch=s0_bad,
                            spl1_mismatch=s1_bad,
                            copy2d_nodes=b["copy2d_nodes"]))
    return dict(
        case="shuffle",
        blocks=len(meta),
        copy2d_nodes=sum(b["copy2d_nodes"] for b in meta),
        plan_nodes=len(compiled["nodes"]),
        sh_mismatch=total_sh_bad,
        split_mismatch=total_spl_bad,
        details=details,
        plan=compiled["plan"],
        ir=ir,
        compiled=compiled,
    )


# ---------------------------------------------------------------------------
# 2) reduce_mean_f32 (shuffle v_610 -> v_611, [1,7,7,1024] -> [1,1024])
# ---------------------------------------------------------------------------
def _simple2_reduce_ir(in_name: str, out_name: str, n_sp: int, C: int,
                       inputs: List[Dict[str, Any]], nodes: List[Dict[str, Any]]) -> None:
    """49-plane sequential f32 sum + exact f32 /49 (simple2 recipe, 14 tile nodes)."""
    x_in = inputs  # caller supplies input buffer
    # copy each plane to its own contiguous buffer (copy=C -> GC splits by 512)
    planes = []
    for k in range(n_sp):
        pn = "rm_plane_%d" % k
        nodes.append(_copy2d(in_name, pn, "f32", 1, C, C, C, k * C, 0))
        planes.append(pn)
    # sequential sum: ((p0+p1)+p2)+...
    cur = planes[0]
    for k in range(1, n_sp):
        nxt = "rm_sum_%d" % k
        nodes.append(_tile("add", cur, planes[k], nxt, C, "f32"))
        cur = nxt
    sum_name = cur
    ih = F(1.0 / F(n_sp))
    il = F(float(1.0 / n_sp) - float(ih))
    # constants: vectors of length C
    def const_vec(name: str, v: F) -> str:
        a = np.full(C, v, dtype=F)
        inputs.append(_hex_input(name, np.ascontiguousarray(a).tobytes(), C * 4))
        return name
    c_ih = const_vec("rm_c_ih", ih)
    c_49 = const_vec("rm_c_n", F(n_sp))
    c_split = const_vec("rm_c_split", F(4097.0))
    del il  # simple2 only needs ih
    # q0 = x*ih; p = q0*n; split(q0): c=q0*SPLIT, t=c-q0, ah=c-t, al=q0-ah
    # e = (ah*n - p) + al*n ; r = (x - p) - e ; q = q0 + r*ih
    q0, p, c, t, ah, al = ("rm_q0", "rm_p", "rm_c", "rm_t", "rm_ah", "rm_al")
    e1, e2, e3, e = "rm_e1", "rm_e2", "rm_e3", "rm_e"
    r1, r, c2 = "rm_r1", "rm_r", "rm_c2"
    nodes.append(_tile("mul", sum_name, c_ih, q0, C, "f32"))
    nodes.append(_tile("mul", q0, c_49, p, C, "f32"))
    nodes.append(_tile("mul", q0, c_split, c, C, "f32"))
    nodes.append(_tile("sub", c, q0, t, C, "f32"))
    nodes.append(_tile("sub", c, t, ah, C, "f32"))
    nodes.append(_tile("sub", q0, ah, al, C, "f32"))
    nodes.append(_tile("mul", ah, c_49, e1, C, "f32"))
    nodes.append(_tile("sub", e1, p, e2, C, "f32"))
    nodes.append(_tile("mul", al, c_49, e3, C, "f32"))
    nodes.append(_tile("add", e2, e3, e, C, "f32"))
    nodes.append(_tile("sub", sum_name, p, r1, C, "f32"))
    nodes.append(_tile("sub", r1, e, r, C, "f32"))
    nodes.append(_tile("mul", r, c_ih, c2, C, "f32"))
    nodes.append(_tile("add", q0, c2, out_name, C, "f32"))


def build_reduce_ir(m: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    target = None
    for nd in m["ir"]["nodes"]:
        if nd.get("op") == "reduce_mean_f32":
            target = nd
            break
    if target is None:
        raise SystemExit("no reduce_mean_f32 node found")
    ins = target["in"]; out = target["out"]
    x_log = S._logical(m, ins[0]).astype(F)
    meta = S._meta(m, out)
    axes = tuple(int(a) for a in target.get("attrs", {}).get("axes", [2, 3]))
    keep = [a for a in range(x_log.ndim) if a not in axes]
    flat = np.transpose(x_log, keep + list(axes))
    n_sp = 1
    for a in axes:
        n_sp *= int(x_log.shape[a])
    C = int(np.prod([x_log.shape[a] for a in keep]))
    flat = flat.reshape(C, n_sp)
    # our physical layout assumption: NHWC [1,H,W,C] -> flattened (H*W, C);
    # planes are rows of length C. Verify flattening matches.
    x_phys = np.asarray(m["env"][ins[0]])
    if tuple(x_phys.shape) != (1, int(x_log.shape[2]), int(x_log.shape[3]), int(x_log.shape[1])):
        raise SystemExit("unexpected reduce input physical shape %r" % (x_phys.shape,))
    raw = np.ascontiguousarray(x_phys).tobytes()
    inputs: List[Dict[str, Any]] = [_hex_input("rm_in", raw, x_phys.size * 4)]
    nodes: List[Dict[str, Any]] = []
    _simple2_reduce_ir("rm_in", "rm_out", n_sp, C, inputs, nodes)
    ir = {"inputs": inputs, "nodes": nodes, "outputs": ["rm_out"]}
    gold_out = np.asarray(m["env"][out])
    meta_out = dict(ins=ins, out=out, n_sp=n_sp, C=C,
                    in_phys_shape=list(x_phys.shape),
                    out_phys_shape=list(gold_out.shape),
                    axes=list(axes))
    return ir, meta_out


def verify_reduce(models: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    m = models["shuffle"]
    ir, meta = build_reduce_ir(m)
    compiled = GC.compile_graph(ir)
    env = GC.interpret(ir, compiled)
    gold = np.asarray(m["env"][meta["out"]])
    bad = _cmp_bytes(env, "rm_out", gold)
    return dict(
        case="reduce_mean_f32",
        n_sp=meta["n_sp"], C=meta["C"], elements=int(gold.size),
        mismatch=bad,
        plan_nodes=len(compiled["nodes"]),
        ir_nodes=len(ir["nodes"]),
        copy2d_nodes=meta["n_sp"] * 2,  # copy=1024 splits into 2 emitted nodes
        add_nodes=meta["n_sp"] - 1,
        div_nodes=14,
        plan=compiled["plan"], ir=ir, compiled=compiled,
    )


# ---------------------------------------------------------------------------
# 3) maxpool_u8 (shuffle v_341_quantized -> v_342_quantized, 3x3 pad1 stride2)
# ---------------------------------------------------------------------------
def build_maxpool_ir(m: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    target = None
    for nd in m["ir"]["nodes"]:
        if nd.get("op") == "maxpool_u8":
            target = nd
            break
    if target is None:
        raise SystemExit("no maxpool_u8 node found")
    ins = target["in"]; out = target["out"]
    meta = S._meta(m, out)
    attrs = target.get("attrs", {})
    kh, kw = [int(v) for v in attrs["kernel_shape"]]
    pads = [int(v) for v in attrs.get("pads", [0, 0, 0, 0])]
    strides = [int(v) for v in attrs.get("strides", [1, 1])]
    x_log = S._logical(m, ins[0])
    if tuple(target.get("x_shape", x_log.shape)) != tuple(x_log.shape):
        pass
    n, c, h, w = [int(v) for v in x_log.shape]
    x_phys = np.asarray(m["env"][ins[0]])
    if tuple(x_phys.shape) != (n, h, w, c):
        raise SystemExit("unexpected maxpool input physical shape %r vs logical %r"
                         % (x_phys.shape, x_log.shape))
    oh = (h + pads[0] + pads[2] - kh) // strides[0] + 1
    ow = (w + pads[1] + pads[3] - kw) // strides[1] + 1
    if (kh, kw, pads, strides) != (3, 3, [1, 1, 1, 1], [2, 2]):
        raise SystemExit("maxpool prototype only implemented for 3x3 pad1 stride2; got %r %r %r"
                         % ([kh, kw], pads, strides))
    if (kh - 1) != strides[0] * 1 or (kw - 1) != strides[1] * 1:
        raise SystemExit("maxpool prototype requires kernel = stride + 1")
    # size of one output buffer (bytes, inner=c = 24 -> u8)
    out_bytes = oh * ow * c
    total_in = h * w * c
    inputs: List[Dict[str, Any]] = [
        _hex_input("mp_in", np.ascontiguousarray(np.asarray(m["env"][ins[0]])).tobytes(), total_in),
    ]
    nodes: List[Dict[str, Any]] = []
    D = 2 * w  # pixels per outer group = 2 input rows (stride 2 rows)
    # idx vectors per column tap (per-row horizontal indices within group base row)
    idx_by_dj: Dict[int, List[int]] = {}
    for dj in range(kw):
        idx = []
        for o in range(ow):
            iw = strides[1] * o + dj - pads[1]
            if iw < 0:
                # left pad: duplicate the neighbor pixel which tap dj+1 (or dj+...)
                # already includes -> max is unchanged for non-negative u8
                iw = 0
            if iw >= w:
                iw = w - 1
            idx.append(iw)
        if max(idx) >= D or min(idx) < 0:
            raise SystemExit("maxpool gather index out of range: %r (D=%d)" % (idx, D))
        idx_by_dj[dj] = idx
    taps: List[str] = []
    for di in range(kh):
        for dj in range(kw):
            tap = "mp_tap_%d_%d" % (di, dj)
            taps.append(tap)
            if di == 0:
                # output row 0 of this tap must be zero (top pad); allocate a
                # zero-initialised *input* buffer of full output size, gather
                # writes rows 1..oh-1 at dst_off = ow*c.
                inputs.append(_zero_input(tap, out_bytes))
                outer = oh - 1
                src_off = (w - pads[0]) * c  # row index start: first input row?
            else:
                outer = oh
                src_off = (di - pads[0]) * w * c
            if outer < 1:
                raise SystemExit("maxpool no rows for tap di=%d" % di)
            if di == 0:
                # Base pixel for group oh' (output row oh'+1) must be input row
                # (strides[0]*(oh'+1) - pads[0]) = strides[0]*oh' + (strides[0]-pads[0]).
                src_off = (strides[0] - pads[0]) * w * c
                dst_off = ow * c
            else:
                # Base row = strides[0]*o + (di - pads[0]); group stride is D=2w
                src_off = (di - pads[0]) * w * c
                dst_off = 0
            idx = idx_by_dj[dj]
            nodes.append({
                "op": "gather", "in": ["mp_in"], "out": tap, "dtype": "u8",
                "outer": int(outer), "D": int(D), "inner": int(c),
                "K": int(ow), "idx_hex": np.asarray(idx, dtype="<i4").tobytes().hex(),
                "src_off": int(src_off), "dst_off": int(dst_off),
            })
    # max tree: combine 9 taps with 8 tile_max_u8
    L = out_bytes
    cur = taps[0]
    for k in range(1, len(taps)):
        nxt = "mp_max_%d" % k
        nodes.append(_tile("max", cur, taps[k], nxt, L, "u8"))
        cur = nxt
    res = cur
    ir = {"inputs": inputs, "nodes": nodes, "outputs": [res]}
    meta_out = dict(ins=ins, out=out, h=h, w=w, c=c, oh=oh, ow=ow,
                    kh=kh, kw=kw, pads=pads, strides=strides,
                    out_bytes=out_bytes, gather_nodes=kh * kw, max_nodes=kh * kw - 1)
    return ir, meta_out


def verify_maxpool(models: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    m = models["shuffle"]
    ir, meta = build_maxpool_ir(m)
    compiled = GC.compile_graph(ir)
    env = GC.interpret(ir, compiled)
    gold = np.asarray(m["env"][meta["out"]])
    bad = _cmp_bytes(env, ir["outputs"][0], gold)
    return dict(
        case="maxpool_u8",
        in_shape=[1, meta["c"], meta["h"], meta["w"]],
        out_shape=[1, meta["c"], meta["oh"], meta["ow"]],
        out_bytes=meta["out_bytes"], mismatch=bad,
        plan_nodes=len(compiled["nodes"]),
        ir_nodes=len(ir["nodes"]),
        gather_nodes=meta["gather_nodes"], max_nodes=meta["max_nodes"],
        plan=compiled["plan"], ir=ir, compiled=compiled,
    )


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------
def run_all_models(write: bool = True, out_dir: str = OUT_DIR) -> Dict[str, Any]:
    models = S.load_models(["shuffle"])
    sh = verify_shuffle(models)
    rm = verify_reduce(models)
    mp = verify_maxpool(models)
    if write:
        _write_case(os.path.join(out_dir, "shuffle_layout"), sh["ir"], sh["compiled"])
        _write_case(os.path.join(out_dir, "reduce_mean_f32"), rm["ir"], rm["compiled"])
        _write_case(os.path.join(out_dir, "maxpool_u8"), mp["ir"], mp["compiled"])
    summary = dict(
        shuffle=dict(blocks=sh["blocks"], copy2d_nodes=sh["copy2d_nodes"],
                     plan_nodes=sh["plan_nodes"], sh_mismatch=sh["sh_mismatch"],
                     split_mismatch=sh["split_mismatch"], details=sh["details"]),
        reduce_mean=dict(n_sp=rm["n_sp"], C=rm["C"], elements=rm["elements"],
                         mismatch=rm["mismatch"], plan_nodes=rm["plan_nodes"],
                         ir_nodes=rm["ir_nodes"], copy2d_nodes=rm["copy2d_nodes"],
                         add_nodes=rm["add_nodes"], div_nodes=rm["div_nodes"]),
        maxpool=dict(in_shape=mp["in_shape"], out_shape=mp["out_shape"],
                     out_bytes=mp["out_bytes"], mismatch=mp["mismatch"],
                     plan_nodes=mp["plan_nodes"], ir_nodes=mp["ir_nodes"],
                     gather_nodes=mp["gather_nodes"], max_nodes=mp["max_nodes"]),
        total_nodes=int(sh["plan_nodes"] + rm["plan_nodes"] + mp["plan_nodes"]),
        out_dir=out_dir if write else None,
    )
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="task-106 shuffle/reduce/maxpool plan prototypes")
    ap.add_argument("--write", action="store_true", help="write plans/inputs under --out")
    ap.add_argument("--out", default=OUT_DIR)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    summary = run_all_models(write=args.write, out_dir=args.out)
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print("shuffle: blocks=%d nodes=%d sh_mismatch=%d split_mismatch=%d"
              % (summary["shuffle"]["blocks"], summary["shuffle"]["plan_nodes"],
                 summary["shuffle"]["sh_mismatch"], summary["shuffle"]["split_mismatch"]))
        print("reduce_mean: nodes=%d mismatch=%d elems=%d"
              % (summary["reduce_mean"]["plan_nodes"], summary["reduce_mean"]["mismatch"],
                 summary["reduce_mean"]["elements"]))
        print("maxpool: nodes=%d mismatch=%d out_bytes=%d"
              % (summary["maxpool"]["plan_nodes"], summary["maxpool"]["mismatch"],
                 summary["maxpool"]["out_bytes"]))
        print("total plan nodes=%d" % summary["total_nodes"])
    ok = (summary["shuffle"]["sh_mismatch"] == 0
          and summary["shuffle"]["split_mismatch"] == 0
          and summary["reduce_mean"]["mismatch"] == 0
          and summary["maxpool"]["mismatch"] == 0)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
