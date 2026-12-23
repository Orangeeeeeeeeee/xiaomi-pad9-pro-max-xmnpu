#!/usr/bin/env python3
"""kc-conv2: int8 算子 exact-first 离线 GC.interpret 原型.

用 **现有已验证 ELF**（不新增内核、不改 GC/生产代码）在 GC 原语 IR 上构造
int8 语义子图的 plan 原型，并用 ``GC.compile_graph`` + ``GC.interpret``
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

  * qlinear_add_u8（mobile 11 层 + shuffle 1 层，共 12 层）：
      dense_u8_f32(a/b) -> elem 减 zp -> DD two_prod(scalar 权重) -> DD add
      -> DD mul(1/csc 两项) -> DD add czp -> magic-number RNE -> stock_quant
      (scale=1, zp=0)。DD 配方与 ``xmnpu_int8_qadd.dd_qadd`` 逐条指令一致，
      仅把 numpy f32 指令换成 GC 原语节点（tile_{add,sub,mul}_f32 /
      elem_affine_f32）。每层穷举 65,536 (a,b) 对 + 模型实际激活，均 0 mismatch。

  * qconv_i8（mobile 52 层 + shuffle 56 层，共 108 层）：
      复用 ``xmnpu_int8_device.build_plan`` 的 copy2d A 打包 / xpad /
      exactconv 分块（u8 x s8 -> f32 部分和，TMA 8KB 窗口内），然后用现有
      f32 原语做 exact-first 合并与 requant：
        DD 合并所有 K 分块部分和（int 精确） -> DD 加 B_i32（Bh+Bl 两项）
        -> DD 乘 r32（Dekker two_prod）-> DD 加 yzp -> magic RNE
        -> stock_quant(scale=1, zp=0, W=512) -> copy2d 按 span 回填输出。
      int32 合并内核（未落地的新内核）被 DD 精确整数和取代；int32 wrap 语义
      未建模（见 notes/xmnpu-int8-ops-proto.md §5，两个模型输出逐字节 0 mismatch）。

本模块只写 /tmp/... 输出（默认 /tmp/kc_conv2_int8/ops_proto）与自测输出；
不触设备，不修改任何生产文件。
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xmnpu_int8_survey as S  # noqa: E402
import xmnpu_graph_compiler as GC  # noqa: E402
import xmnpu_int8_qadd as QA  # noqa: E402
import xmnpu_int8_device as D  # noqa: E402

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
def _find_shuffle_blocks(m: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Locate concat→reshape→transpose→reshape→split blocks.

    Tolerant of native QDQ nodes inserted between reshape2 and split by the
    lowering (e.g. elem_affine_f32 + quant_u8 + copy2d, split consumes
    ``<reshape2_out>_quantized``), unlike a fixed +3 window.  The prototype
    only needs concat / reshape2 / split references (f32 physical buffers).
    """
    nodes = m["ir"]["nodes"]
    idx = {id(n): i for i, n in enumerate(nodes)}
    out: List[Dict[str, Any]] = []
    for nd in nodes:
        if nd.get("op") != "concat_f32":
            continue
        seq = [nd]
        cur = nd
        ok = True
        for want in ("reshape_f32", "transpose_f32", "reshape_f32", "split_f32"):
            nxt = None
            cur_out = str(cur.get("out", ""))
            i0 = idx[id(cur)]
            for j in range(i0 + 1, min(i0 + 9, len(nodes))):
                cand = nodes[j]
                if cand.get("op") == "concat_f32":
                    break
                if cand.get("op") != want:
                    continue
                in0 = cand["in"][0]
                if in0 in (cur_out, cur_out + "_quantized"):
                    nxt = cand
                    break
            if nxt is None:
                ok = False
                break
            seq.append(nxt)
            cur = nxt
        if ok and len(seq) == 5:
            out.append(dict(concat=seq[0], reshape1=seq[1], transpose=seq[2],
                            reshape2=seq[3], split=seq[4]))
    return out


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
        blocks = _find_shuffle_blocks(m)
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
# DD f32 primitive builder (GC IR)
# ---------------------------------------------------------------------------
MAGIC = F(12582912.0)          # 2^23 * 1.5: f32 RNE rounding magic number
SPLIT = F(4097.0)              # Dekker split for 24-bit f32


def _split_const_f32(b: float) -> Tuple[float, float]:
    """Dekker split of one f32 scalar (same f32 op order as QA._two_prod)."""
    b = F(b)
    c = F(SPLIT * b)
    t = F(c - b)
    bh = F(c - t)
    bl = F(b - bh)
    return float(bh), float(bl)


class _DdB:
    """Build GC f32 primitive nodes for double-double arithmetic.

    Every node is one of the already-verified f32 primitives:
      * ``tile_{add,sub,mul}_f32`` (512-lane demo_add kernel; IEEE f32)
      * ``elem_affine_f32`` (single-rounding f32 multiply + scalar bias)

    The op order mirrors ``xmnpu_int8_qadd`` (``_two_sum``/``_two_prod``/
    ``_dd_add``/``_dd_mul``/``_rint_dd``) and ``xmnpu_int8_device``
    (``two_prod``/``two_sum``/``quick_two_sum``/``dd_add``) instruction by
    instruction, so the interpreter result is bit-identical to the numpy
    prototypes.
    """

    def __init__(self, nodes: List[Dict[str, Any]], prefix: str, zero: str,
                 length: int) -> None:
        self.nodes = nodes
        self.prefix = prefix
        self.zero = zero
        self.L = int(length)
        self.k = 0

    def _n(self, tag: str) -> str:
        self.k += 1
        return "%s_%s%d" % (self.prefix, tag, self.k)

    def aff(self, a: str, ka: float = 1.0, bias: float = 0.0) -> str:
        out = self._n("e")
        self.nodes.append({"op": "elem_affine_f32", "in": [a], "out": out,
                           "len": self.L, "ka": float(ka), "kb": 0.0,
                           "bias": float(bias)})
        return out

    def add(self, a: str, b: str) -> str:
        out = self._n("a")
        self.nodes.append(_tile("add", a, b, out, self.L, "f32"))
        return out

    def sub(self, a: str, b: str) -> str:
        out = self._n("s")
        self.nodes.append(_tile("sub", a, b, out, self.L, "f32"))
        return out

    def mul(self, a: str, b: str) -> str:
        out = self._n("m")
        self.nodes.append(_tile("mul", a, b, out, self.L, "f32"))
        return out

    def split(self, a: str) -> Tuple[str, str]:
        """Dekker split of a f32 buffer: a = ah + al exactly."""
        c = self.aff(a, ka=float(SPLIT))
        t = self.sub(c, a)
        ah = self.sub(c, t)
        al = self.sub(a, ah)
        return ah, al

    def two_prod_const(self, a: str, b: float) -> Tuple[str, str]:
        """p + e = a * b exactly (b f32 scalar), e computed Dekker-style."""
        bh, bl = _split_const_f32(b)
        ah, al = self.split(a)
        p = self.aff(a, ka=float(F(b)))
        e = self.sub(self.aff(ah, ka=bh), p)
        e = self.add(e, self.aff(ah, ka=bl))
        e = self.add(e, self.aff(al, ka=bh))
        e = self.add(e, self.aff(al, ka=bl))
        return p, e

    def two_prod_buf(self, a: str, b: str) -> Tuple[str, str]:
        """p + e = a * b exactly (both f32 buffers)."""
        bh, bl = self.split(b)
        ah, al = self.split(a)
        p = self.mul(a, b)
        e = self.sub(self.mul(ah, bh), p)
        e = self.add(e, self.mul(ah, bl))
        e = self.add(e, self.mul(al, bh))
        e = self.add(e, self.mul(al, bl))
        return p, e

    def two_sum(self, a: str, b: str) -> Tuple[str, str]:
        s = self.add(a, b)
        bb = self.sub(s, a)
        t1 = self.sub(s, bb)
        t2 = self.sub(a, t1)
        t3 = self.sub(b, bb)
        e = self.add(t2, t3)
        return s, e

    def quick_two_sum(self, a: str, b: str) -> Tuple[str, str]:
        s = self.add(a, b)
        d = self.sub(s, a)
        e = self.sub(b, d)
        return s, e

    def dd_add_qadd(self, ah: str, al: str, bh: str, bl: str) -> Tuple[str, str]:
        """QA._dd_add: two_sum(ah,bh); e += (al + bl); two_sum(s, e)."""
        s, e = self.two_sum(ah, bh)
        t = self.add(al, bl)
        e2 = self.add(e, t)
        return self.two_sum(s, e2)

    def dd_add_d(self, ah: str, al: str, bh: str, bl: str) -> Tuple[str, str]:
        """D.dd_add: two_sum(ah,bh); e = (e + al) + bl; quick_two_sum(s, e)."""
        s, e = self.two_sum(ah, bh)
        t = self.add(e, al)
        e2 = self.add(t, bl)
        return self.quick_two_sum(s, e2)

    def dd_mul_const(self, ah: str, al: str, bh: float, bl: float) -> Tuple[str, str]:
        """QA._dd_mul for scalar DD (bh, bl)."""
        ph, pl = self.two_prod_const(ah, bh)
        x1h, x1l = self.two_prod_const(ah, bl)
        x2h, x2l = self.two_prod_const(al, bh)
        ph, pl = self.dd_add_qadd(ph, pl, x1h, x1l)
        ph, pl = self.dd_add_qadd(ph, pl, x2h, x2l)
        last = self.aff(al, ka=float(F(bl)))
        zsign = self.aff(al, ka=0.0)     # mirrors al * F(0) signed zero
        return self.dd_add_qadd(ph, pl, last, zsign)

    def rint(self, h: str, l: str) -> str:
        """QA._rint_dd: magic-number RNE of the DD sum (h + l)."""
        q0 = self.aff(self.aff(h, bias=float(MAGIC)), bias=-float(MAGIC))
        rem = self.add(self.sub(h, q0), l)
        d = self.aff(self.aff(rem, bias=float(MAGIC)), bias=-float(MAGIC))
        return self.add(q0, d)


# ---------------------------------------------------------------------------
# 4) qlinear_add_u8 (DD f32 pipeline on GC primitives)
# ---------------------------------------------------------------------------
def build_qadd_ir(layer: "QA.QAddLayer", a_raw: bytes, b_raw: bytes,
                  length: Optional[int] = None) -> Dict[str, Any]:
    """Build GC IR for one QLinearAdd layer (u8 x u8 -> u8, DD exact-first).

    a_raw/b_raw are the flat physical u8 input buffers (length ``layer.n``).
    Output buffer ``qa_y`` has ``ceil(n/512)*512`` u8 bytes (tail = 0); the
    first ``layer.n`` bytes are the exact result.
    """
    n = int(layer.n if length is None else length)
    R = max(1, (n + TILE - 1) // TILE)
    N = R * TILE
    if len(a_raw) != n or len(b_raw) != n:
        raise SystemExit("qadd %s: input bytes %d/%d != n=%d"
                         % (layer.out, len(a_raw), len(b_raw), n))
    inputs: List[Dict[str, Any]] = [
        _hex_input("qa_a", a_raw + b"\x00" * (N - n), N),
        _hex_input("qa_b", b_raw + b"\x00" * (N - n), N),
        _zero_input("qa_zero", N * 4),
    ]
    if int(layer.czp) != 0:
        z = np.full(N, F(layer.czp), dtype=F)
        inputs.append(_hex_input("qa_czp", np.ascontiguousarray(z).tobytes(), N * 4))
        czp_buf = "qa_czp"
    else:
        czp_buf = "qa_zero"
    nodes: List[Dict[str, Any]] = [
        {"op": "dense_u8_f32", "in": ["qa_a"], "out": "qa_af", "len": n},
        {"op": "dense_u8_f32", "in": ["qa_b"], "out": "qa_bf", "len": n},
    ]
    dd = _DdB(nodes, "qa", "qa_zero", n)
    xa = dd.aff("qa_af", bias=-float(layer.azp))
    xb = dd.aff("qa_bf", bias=-float(layer.bzp))
    pa, qa = dd.two_prod_const(xa, float(layer.asc))
    pb, qb = dd.two_prod_const(xb, float(layer.bsc))
    nh, nl = dd.dd_add_qadd(pa, qa, pb, qb)
    inv = 1.0 / float(F(layer.csc))
    ih = F(inv)
    il = F(inv - float(ih))
    qh, ql = dd.dd_mul_const(nh, nl, float(ih), float(il))
    rh, rl = dd.dd_add_qadd(qh, ql, czp_buf, "qa_zero")
    r = dd.rint(rh, rl)
    nodes.append({"op": "stock_quant_f32_u8", "in": [r], "out": "qa_y",
                  "len": N, "W": TILE, "R": R, "scale": 1.0, "zp": 0,
                  # int8 路径绑定 stock_quant 内核所在 ELF（见 quant_stock.elf）。
                  "elf": "quant_stock.elf"})
    return {"inputs": inputs, "nodes": nodes, "outputs": ["qa_y"]}


def verify_qadd(models: Dict[str, Dict[str, Any]],
                exhaustive: bool = True) -> Dict[str, Any]:
    """Verify all QLinearAdd layers: exhaustive (a,b) pairs + model activations."""
    a_pairs, b_pairs = QA.all_pairs()
    pair_bytes = a_pairs.size
    total_bad = 0
    total_exh_bad = 0
    total_elems = 0
    total_nodes = 0
    total_ir_nodes = 0
    details: List[Dict[str, Any]] = []
    for tag in MODELS:
        if tag not in models:
            continue
        m = models[tag]
        layers = QA.qadd_layers(m["ir"], model=tag, ce=m["ce"])
        for layer in layers:
            # 1) actual model activations
            a_raw = _raw_bytes(m, layer.a)
            b_raw = _raw_bytes(m, layer.b)
            ir = build_qadd_ir(layer, a_raw, b_raw)
            comp = GC.compile_graph(ir)
            env = GC.interpret(ir, comp)
            gold = np.asarray(m["env"][layer.out])
            bad = _cmp_bytes(env, "qa_y", gold)
            exh_bad = 0
            exh_nodes = 0
            if exhaustive:
                ir2 = build_qadd_ir(layer, a_pairs.tobytes(), b_pairs.tobytes(),
                                    length=pair_bytes)
                comp2 = GC.compile_graph(ir2)
                env2 = GC.interpret(ir2, comp2)
                ref = QA.ref_qadd(a_pairs, b_pairs, layer.asc, layer.bsc,
                                  layer.csc, layer.azp, layer.bzp, layer.czp)
                exh_bad = _cmp_bytes(env2, "qa_y", ref)
                exh_nodes = len(comp2["nodes"])
            total_bad += bad
            total_exh_bad += exh_bad
            total_elems += int(gold.size)
            total_nodes += len(comp["nodes"])
            total_ir_nodes += len(ir["nodes"])
            details.append(dict(
                model=tag, out=layer.out, n=int(layer.n),
                shape=list(layer.shape), mismatch=bad,
                exhaustive_pairs=pair_bytes if exhaustive else 0,
                exhaustive_mismatch=exh_bad,
                plan_nodes=len(comp["nodes"]),
                exhaustive_plan_nodes=exh_nodes,
                asc=layer.asc, bsc=layer.bsc, csc=layer.csc,
                azp=layer.azp, bzp=layer.bzp, czp=layer.czp,
            ))
    return dict(
        case="qlinear_add_u8",
        layers=len(details),
        elements=total_elems,
        mismatch=total_bad,
        exhaustive_pairs_per_layer=pair_bytes if exhaustive else 0,
        exhaustive_mismatch=total_exh_bad,
        plan_nodes=total_nodes,
        ir_nodes=total_ir_nodes,
        details=details,
        ir=ir,
        compiled=comp,
    )


# ---------------------------------------------------------------------------
# 5) qconv_i8 (exactconv chunks + DD merge/bias/mul/round + stock_quant)
# ---------------------------------------------------------------------------
def _gc_copy(recipe: Dict[str, Any]) -> Dict[str, Any]:
    """Convert a D-plan copy2d recipe (src/dst fields) to a GC copy2d node."""
    return _copy2d(recipe["src"], recipe["dst"], recipe.get("dtype", "u8"),
                   int(recipe["rows"]), int(recipe["copy"]),
                   int(recipe["src_row"]), int(recipe["dst_row"]),
                   int(recipe.get("src_off", 0)), int(recipe.get("dst_off", 0)))


def build_qconv_ir(m: Dict[str, Any], nd: Dict[str, Any],
                   consts: Dict[str, np.ndarray],
                   metas: Dict[str, Dict[str, Any]],
                   w_mode: str = "replicated") -> Tuple[Dict[str, Any], Any]:
    """Build GC IR for one qconv_i8 node using the D-plan decomposition.

    Inputs (IR-level): ``x`` (physical NHWC u8 activation), optional
    ``<out>_xpad`` zero buffer + small ``<out>_pad_{tb,l,r}`` const strips,
    non-alias A buffers (zero), packed B buffers (hex), per-span
    ``r32``/``bh``/``bl`` vectors and shared ``qzero``/``qyzp``.  Output:
    buffer named ``nd["out"]``
    (NHWC u8, ``n_pix * OC`` bytes).
    """
    out = nd["out"]
    plan = D.build_plan(nd, consts, metas, w_mode=w_mode)
    g = plan.geom
    x_name = nd["in"][0]
    x_raw = np.ascontiguousarray(np.asarray(m["env"][x_name])).tobytes()
    inputs: List[Dict[str, Any]] = [_hex_input("x", x_raw, len(x_raw))]
    nodes: List[Dict[str, Any]] = []
    if plan.xpad is not None:
        xp = plan.xpad
        for pc in xp["pad_consts"]:
            pad_raw = bytes([int(xp["pad_byte"])]) * int(pc["len"])
            inputs.append(_hex_input(pc["buf"], pad_raw, int(pc["len"])))
        inputs.append(_zero_input(xp["buf"], int(xp["bytes"])))
        for r in xp["nodes"]:
            nodes.append(_gc_copy(r))
    for a in plan.a_chunks:
        if a.alias_x:
            if a.buf != "x":
                raise SystemExit("qconv %s: alias_x chunk buf=%r != x" % (out, a.buf))
            continue
        inputs.append(_zero_input(a.buf, int(plan.virt[a.buf]["bytes"])))
        for r in a.recipes:
            nodes.append(_gc_copy(r))
    w = np.asarray(consts[nd["in"][3]], dtype=np.int8).reshape(
        g.OC, g.Cg, g.KH, g.KW)
    for ch in plan.exact_chunks:
        braw = D.pack_chunk_b(plan, ch, w)
        inputs.append(_hex_input(ch.b_buf, braw, len(braw)))
        nodes.append({"op": "exactconv", "in": [ch.a_buf, ch.b_buf],
                      "out": ch.c_buf, "spec": dataclasses.asdict(ch.spec),
                      "n_pix": int(ch.n_pad),
                      # int8 规格必须显式指向 exactconv_int8.elf；GC 对未设置
                      # elf 的节点默认用 stock exactconv.elf（仅 f16 内核）。
                      "elf": "exactconv_int8.elf"})
    max_n = max(int(sp.n_pad) * int(sp.oc) for sp in plan.spans)
    inputs.append(_zero_input("qzero", max_n * 4))
    yzp_vec = np.full(max_n, F(plan.yzp), dtype=F)
    inputs.append(_hex_input("qyzp", np.ascontiguousarray(yzp_vec).tobytes(),
                             max_n * 4))
    yzp_name = "qyzp" if float(F(plan.yzp)) != 0.0 else "qzero"
    sq_op = "stock_quant_f32_%s" % g.out_dtype
    for sp in plan.spans:
        o0, ocs = int(sp.o0), int(sp.oc)
        n_pad = int(sp.n_pad)
        L = n_pad * ocs
        p = "%s_s%d" % (out, int(sp.span_idx))
        rv = np.tile(plan.r32[o0:o0 + ocs].astype(F), n_pad)
        inputs.append(_hex_input(p + "_r32", np.ascontiguousarray(rv).tobytes(), L * 4))
        bv = np.tile(plan.B_i32[o0:o0 + ocs].astype(np.int64), n_pad)
        bh = bv.astype(F)
        bl = (bv.astype(np.float64) - bh.astype(np.float64)).astype(F)
        inputs.append(_hex_input(p + "_bh", np.ascontiguousarray(bh).tobytes(), L * 4))
        if np.any(bl != 0):
            inputs.append(_hex_input(p + "_bl", np.ascontiguousarray(bl).tobytes(), L * 4))
            bl_name = p + "_bl"
        else:
            bl_name = "qzero"
        dd = _DdB(nodes, p, "qzero", L)
        chs = sp.chunks
        sh, sl = chs[0].c_buf, "qzero"
        for ch in chs[1:]:
            sh, sl = dd.dd_add_d(sh, sl, ch.c_buf, "qzero")
        th, tl = dd.dd_add_d(sh, sl, p + "_bh", bl_name)
        ph, pl = dd.two_prod_buf(th, p + "_r32")
        xh, xl = dd.two_prod_buf(tl, p + "_r32")
        mh, ml = dd.dd_add_d(ph, pl, xh, xl)
        yh, yl = dd.dd_add_d(mh, ml, yzp_name, "qzero")
        r = dd.rint(yh, yl)
        nodes.append({"op": sq_op, "in": [r], "out": p + "_y", "len": L,
                      "W": TILE, "R": L // TILE, "scale": 1.0, "zp": 0,
                      # int8 路径绑定 stock_quant 内核所在 ELF（见 quant_stock.elf）。
                      "elf": "quant_stock.elf"})
        nodes.append(_copy2d(p + "_y", out, "u8", int(sp.n_pix), int(sp.out_copy),
                             ocs, int(g.OC), 0, int(sp.out_dst_off)))
    ir = {"inputs": inputs, "nodes": nodes, "outputs": [out]}
    return ir, plan


def verify_qconv(models: Dict[str, Dict[str, Any]],
                 w_mode: str = "replicated",
                 tags: Sequence[str] = ("mobile", "shuffle"),
                 limit: Optional[int] = None) -> Dict[str, Any]:
    """Verify every qconv_i8 node of the selected models (GC.interpret vs golden)."""
    per: List[Dict[str, Any]] = []
    total_bad = 0
    total_elems = 0
    total_nodes = 0
    total_ir_nodes = 0
    total_exact = 0
    total_copy2d = 0
    total_spans = 0
    for tag in tags:
        if tag not in models:
            continue
        m = models[tag]
        ir_model = m["ir"]
        consts = m["ce"]
        metas = ir_model["buffers"]
        qcs = [nd for nd in ir_model["nodes"] if nd.get("op") == "qconv_i8"]
        if limit is not None:
            qcs = qcs[:int(limit)]
        for nd in qcs:
            ir, plan = build_qconv_ir(m, nd, consts, metas, w_mode=w_mode)
            comp = GC.compile_graph(ir)
            env = GC.interpret(ir, comp)
            gold = np.asarray(m["env"][nd["out"]])
            bad = _cmp_bytes(env, nd["out"], gold)
            per.append(dict(
                model=tag, out=nd["out"], shape=list(gold.shape),
                elements=int(gold.size), mismatch=bad,
                plan_nodes=len(comp["nodes"]), ir_nodes=len(ir["nodes"]),
                exact_nodes=plan.exact_n_nodes(),
                copy2d_nodes=plan.copy2d_n_nodes(),
                spans=len(plan.spans),
                xpad=plan.xpad is not None,
                oc_chunks=plan.stats.get("oc_chunks"),
                Ktot=int(plan.Ktot),
            ))
            total_bad += bad
            total_elems += int(gold.size)
            total_nodes += len(comp["nodes"])
            total_ir_nodes += len(ir["nodes"])
            total_exact += plan.exact_n_nodes()
            total_copy2d += plan.copy2d_n_nodes()
            total_spans += len(plan.spans)
    return dict(
        case="qconv_i8",
        w_mode=w_mode,
        layers=len(per),
        elements=total_elems,
        mismatch=total_bad,
        plan_nodes=total_nodes,
        ir_nodes=total_ir_nodes,
        exact_nodes=total_exact,
        copy2d_nodes=total_copy2d,
        spans=total_spans,
        details=per,
        ir=ir,
        compiled=comp,
    )


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------
def run_all_models(write: bool = True, out_dir: str = OUT_DIR,
                   qadd: bool = True, qconv: bool = True,
                   qconv_limit: Optional[int] = None,
                   qconv_w_mode: str = "replicated") -> Dict[str, Any]:
    models = S.load_models(["mobile", "shuffle"])
    sh = verify_shuffle(models)
    rm = verify_reduce(models)
    mp = verify_maxpool(models)
    qa = verify_qadd(models) if qadd else None
    qc = (verify_qconv(models, w_mode=qconv_w_mode, limit=qconv_limit)
          if qconv else None)
    if write:
        _write_case(os.path.join(out_dir, "shuffle_layout"), sh["ir"], sh["compiled"])
        _write_case(os.path.join(out_dir, "reduce_mean_f32"), rm["ir"], rm["compiled"])
        _write_case(os.path.join(out_dir, "maxpool_u8"), mp["ir"], mp["compiled"])
        if qa is not None:
            _write_case(os.path.join(out_dir, "qlinear_add_u8"), qa["ir"], qa["compiled"])
        if qc is not None:
            _write_case(os.path.join(out_dir, "qconv_i8"), qc["ir"], qc["compiled"])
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
        qadd=(dict(layers=qa["layers"], elements=qa["elements"],
                   mismatch=qa["mismatch"],
                   exhaustive_pairs_per_layer=qa["exhaustive_pairs_per_layer"],
                   exhaustive_mismatch=qa["exhaustive_mismatch"],
                   plan_nodes=qa["plan_nodes"], ir_nodes=qa["ir_nodes"],
                   details=qa["details"]) if qa is not None else None),
        qconv=(dict(w_mode=qc["w_mode"], layers=qc["layers"],
                    elements=qc["elements"], mismatch=qc["mismatch"],
                    plan_nodes=qc["plan_nodes"], ir_nodes=qc["ir_nodes"],
                    exact_nodes=qc["exact_nodes"],
                    copy2d_nodes=qc["copy2d_nodes"], spans=qc["spans"],
                    details=qc["details"]) if qc is not None else None),
        total_nodes=int(sh["plan_nodes"] + rm["plan_nodes"] + mp["plan_nodes"]
                        + (qa["plan_nodes"] if qa is not None else 0)
                        + (qc["plan_nodes"] if qc is not None else 0)),
        out_dir=out_dir if write else None,
    )
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="task-106 shuffle/reduce/maxpool plan prototypes")
    ap.add_argument("--write", action="store_true", help="write plans/inputs under --out")
    ap.add_argument("--out", default=OUT_DIR)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--no-qadd", action="store_true", help="skip QLinearAdd layers")
    ap.add_argument("--no-qconv", action="store_true", help="skip QConv layers")
    ap.add_argument("--qconv-limit", type=int, default=None,
                    help="verify only the first N qconv nodes per model")
    ap.add_argument("--qconv-w-mode", default="replicated",
                    choices=("replicated", "broadcast"))
    args = ap.parse_args(argv)
    summary = run_all_models(write=args.write, out_dir=args.out,
                             qadd=not args.no_qadd, qconv=not args.no_qconv,
                             qconv_limit=args.qconv_limit,
                             qconv_w_mode=args.qconv_w_mode)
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
        if summary["qadd"] is not None:
            qa = summary["qadd"]
            print("qlinear_add: layers=%d nodes=%d mismatch=%d exhaustive_mismatch=%d"
                  % (qa["layers"], qa["plan_nodes"], qa["mismatch"],
                     qa["exhaustive_mismatch"]))
        if summary["qconv"] is not None:
            qc = summary["qconv"]
            print("qconv: layers=%d nodes=%d mismatch=%d elems=%d"
                  % (qc["layers"], qc["plan_nodes"], qc["mismatch"], qc["elements"]))
        print("total plan nodes=%d" % summary["total_nodes"])
    ok = (summary["shuffle"]["sh_mismatch"] == 0
          and summary["shuffle"]["split_mismatch"] == 0
          and summary["reduce_mean"]["mismatch"] == 0
          and summary["maxpool"]["mismatch"] == 0
          and (summary["qadd"] is None or (summary["qadd"]["mismatch"] == 0
                                           and summary["qadd"]["exhaustive_mismatch"] == 0))
          and (summary["qconv"] is None or summary["qconv"]["mismatch"] == 0))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
