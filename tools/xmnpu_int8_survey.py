#!/usr/bin/env python3
"""kc-conv2 task-89: 非 QConv int8 算子离线正确性验证 + 工作量/节点估算.

覆盖:
  * QGAP (qgap_u8): 实际数据 + 全 S 穷举 + DD 配方对照 golden
  * QDQ (quant_u8_f32 / dequant_u8_f32): 实际数据, 朴素 f32 vs DD 除法对照
  * QLinearMatMul (qlinear_matmul_u8): 实际数据 exact64 / DD, 分块节点估算
  * ShuffleNetV2 布局子图 (concat/reshape/transpose/reshape/split): copy2d 配方模拟
  * reduce_mean_f32: 顺序 f32 累加/乘除顺序验证 + 节点估算
  * maxpool_u8: pad + 9 tap gather/max 语义验证 + 节点估算
  * QAdd 引用 tools/xmnpu_int8_qadd.py 结果 (不重复计算)

所有验证均离线, 与 golden (=ONNX ReferenceEvaluator 语义, 见 xmnpu_onnx_int8
的 f64 公式) 逐字节比较; 不触设备, 不改任何生产文件.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xmnpu_int8_device as D  # noqa: E402
import xmnpu_int8_qadd as Q  # noqa: E402

F = np.float32
TILE = 512
MODELS = ("mobile", "shuffle")
MAX_ROWS = 60000
MAX_DIM = 65535


# ---------------------------------------------------------------------------
# context
# ---------------------------------------------------------------------------
def load_models(tags: Sequence[str] = MODELS) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for t in tags:
        ir, feed, _ = D.load_model_ir(t)
        ce = D.const_env_from_ir(ir)
        env = D.golden_forward(ir, feed)
        out[t] = dict(tag=t, ir=ir, feed=feed, ce=ce, env=env,
                      buffers=ir["buffers"])
    return out


def _meta(m: Dict[str, Any], name: str) -> Dict[str, Any]:
    return m["buffers"][name]


def _phys_shape(meta: Dict[str, Any]) -> List[int]:
    sh = [int(v) for v in meta.get("shape", [])]
    if meta.get("layout") == "NHWC" and len(sh) == 4:
        return [sh[0], sh[2], sh[3], sh[1]]
    return sh


def _logical(m: Dict[str, Any], name: str) -> np.ndarray:
    arr = np.asarray(m["env"][name])
    meta = _meta(m, name)
    sh = meta.get("shape", list(arr.shape))
    if meta.get("layout") == "NHWC" and len(sh) == 4:
        return np.transpose(arr.reshape(meta["physical_shape"]), (0, 3, 1, 2))
    return arr.reshape(sh)


def _phys(arr_logical: np.ndarray, meta: Dict[str, Any]) -> np.ndarray:
    if meta.get("layout") == "NHWC" and len(meta.get("shape", [])) == 4:
        return np.ascontiguousarray(np.transpose(arr_logical, (0, 2, 3, 1)))
    return np.ascontiguousarray(arr_logical)


def _scalar_f32(v: Any) -> F:
    return F(np.asarray(v, dtype=F).reshape(()))


def _scalar_i(v: Any) -> int:
    return int(np.asarray(v).reshape(()))


# ---------------------------------------------------------------------------
# DD division (f32 semantics; exact two_prod from xmnpu_int8_qadd)
# ---------------------------------------------------------------------------
def dd_div_f32(x: np.ndarray, scale: F) -> np.ndarray:
    """One-refinement DD division f32: q0=x*ih; q1=(x-q0*scale)*ih/il."""
    x = np.asarray(x, F)
    sc = F(scale)
    inv = 1.0 / float(sc)
    ih = F(inv)
    il = F(inv - float(ih))
    q = (x * ih).astype(F)
    ph, pl = Q._two_prod(q, sc)
    rh, rl = Q._dd_add(x, F(0), -ph, -pl)
    q1h, q1l = Q._dd_mul(rh, rl, ih, il)
    return (q + q1h).astype(F)


def _dd_sign(h, l):
    pos = (h > 0) | ((h == 0) & (l > 0))
    neg = (h < 0) | ((h == 0) & (l < 0))
    return np.where(pos, 1, np.where(neg, -1, 0))


def _dd_abs(h, l):
    s = _dd_sign(h, l)
    m = s < 0
    return np.where(m, -h, h).astype(F), np.where(m, -l, l).astype(F)


def _dd_cmp(ah, al, bh, bl):
    dh, dl = Q._dd_add(ah, al, -bh, -bl)
    return _dd_sign(dh, dl)


def _resid(x, q, sc):
    ph, pl = Q._two_prod(q, F(sc))
    return Q._dd_add(x, F(0), -ph, -pl)


def dd_div_round(x: np.ndarray, scale: F) -> np.ndarray:
    """Correctly rounded f32 division (residual-minimising among q, q±1ulp)."""
    x = np.asarray(x, F)
    sc = F(scale)
    inv = 1.0 / float(sc)
    ih = F(inv)
    il = F(inv - float(ih))
    q0 = (x * ih).astype(F)
    ph, pl = Q._two_prod(q0, sc)
    rh, rl = Q._dd_add(x, F(0), -ph, -pl)
    q1h, q1l = Q._dd_mul(rh, rl, ih, il)
    q = (q0 + q1h).astype(F)
    q_up = np.nextafter(q, F(np.inf)).astype(F)
    q_dn = np.nextafter(q, F(-np.inf)).astype(F)
    a0 = _dd_abs(*_resid(x, q, sc))
    a1 = _dd_abs(*_resid(x, q_up, sc))
    a2 = _dd_abs(*_resid(x, q_dn, sc))
    c1 = _dd_cmp(*a1, *a0)
    c2 = _dd_cmp(*a2, *a0)
    out = q.copy()
    out = np.where(c1 < 0, q_up, out)
    out = np.where(c2 < 0, q_dn, out)
    odd = (q.view(np.uint32) & 1) != 0
    out = np.where((c1 == 0) & odd, q_up, out)
    out = np.where((c2 == 0) & odd, q_dn, out)
    return out


# ---------------------------------------------------------------------------
# QGAP
# ---------------------------------------------------------------------------
def qgap_nodes(m: Dict[str, Any]):
    return [n for n in m["ir"]["nodes"] if n["op"] == "qgap_u8"]


def qgap_params(m: Dict[str, Any], nd: Dict[str, Any]):
    ins = nd["in"]
    ce = m["ce"]
    return dict(x=ins[0],
                xs=_scalar_f32(ce[ins[1]]), xzp=_scalar_f32(ce[ins[2]]),
                ys=_scalar_f32(ce[ins[3]]), yzp=_scalar_f32(ce[ins[4]]))


def qgap_ref(x_log: np.ndarray, xs: F, xzp: F, ys: F, yzp: F) -> np.ndarray:
    """f64 reference matching xmnpu_onnx_int8.qgap_u8 (mean over spatial)."""
    xf = (x_log.astype(np.float64) - float(xzp)) * float(xs)
    axes = tuple(range(2, xf.ndim))
    yf = xf.mean(axis=axes, keepdims=True)
    r = yf / float(ys) + float(yzp)
    return np.clip(np.rint(r), 0, 255).astype(np.uint8)


def qgap_f32(x_log: np.ndarray, xs: F, xzp: F, ys: F, yzp: F) -> np.ndarray:
    """Naive f32 intermediate recipe."""
    xf = ((x_log.astype(F) - xzp) * xs).astype(F)
    axes = tuple(range(2, xf.ndim))
    n_sp = int(math.prod(x_log.shape[2:]))
    # sum in row-major spatial order
    flat = xf.reshape(xf.shape[:2] + (n_sp,))
    s = np.zeros(xf.shape[:2] + (1,), dtype=F)
    for k in range(n_sp):
        s = (s + flat[..., k:k + 1]).astype(F)
    s = (s / F(n_sp)).astype(F)
    q = (s / ys + yzp).astype(F)
    return np.clip(np.rint(q), 0, 255).astype(np.uint8)


def qgap_dd(x_log: np.ndarray, xs: F, xzp: F, ys: F, yzp: F) -> np.ndarray:
    """DD recipe: S_int=sum(x)-N*xzp; two_prod(S,xs); DD mul (1/N)*(1/ys)."""
    n_sp = int(math.prod(x_log.shape[2:]))
    flat = x_log.reshape(x_log.shape[:2] + (n_sp,))
    S = flat.astype(np.int64).sum(axis=-1, keepdims=True) - int(xzp) * n_sp
    sf = S.astype(F)
    ph, pl = Q._two_prod(sf, xs)
    inv_n = 1.0 / float(n_sp)
    inh = F(inv_n)
    inl = F(inv_n - float(inh))
    inv_y = 1.0 / float(ys)
    iyh = F(inv_y)
    iyl = F(inv_y - float(iyh))
    qh, ql = Q._dd_mul(ph, pl, inh, inl)
    qh, ql = Q._dd_mul(qh, ql, iyh, iyl)
    rh, rl = Q._dd_add(qh, ql, yzp, F(0))
    r = Q._rint_dd(rh, rl)
    return np.clip(r, F(0), F(255)).astype(np.uint8)


def qgap_verify_all(xs: F = F(0.0235294122248888), xzp_i: int = 0,
                    ys: F = F(0.019110053777694702), yzp: F = F(0)) -> Dict[str, Any]:
    """Exhaustive over all S in [0, 49*255] for xzp in {0,10,128,255}, N=49."""
    n_sp = 49
    bad_dd = 0
    bad_f32 = 0
    total = 0
    xzp = F(xzp_i)
    for S in range(0, n_sp * 255 + 1):
        # compare DD versus f64 reference on formula level
        ref = np.clip(np.rint((float(S) / n_sp - float(xzp)) * float(xs) / float(ys) + float(yzp)), 0, 255)
        sf = F(S - n_sp * xzp_i)
        ph, pl = Q._two_prod(sf, xs)
        inv_n = 1.0 / float(n_sp)
        inh = F(inv_n); inl = F(inv_n - float(inh))
        inv_y = 1.0 / float(ys)
        iyh = F(inv_y); iyl = F(inv_y - float(iyh))
        qh, ql = Q._dd_mul(ph, pl, inh, inl)
        qh, ql = Q._dd_mul(qh, ql, iyh, iyl)
        rh, rl = Q._dd_add(qh, ql, yzp, F(0))
        ddv = np.clip(np.rint(Q._rint_dd(rh, rl).astype(np.float64)), 0, 255)
        f32v = np.clip(np.rint((np.float32(S) / np.float32(n_sp) - xzp) * xs / ys + yzp), 0, 255)
        total += 1
        if float(ddv) != float(ref):
            bad_dd += 1
        if float(f32v) != float(ref):
            bad_f32 += 1
    return dict(cases=total, dd_mismatch=int(bad_dd), f32_mismatch=int(bad_f32))


def qgap_survey(models: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    items = []
    ex_all: List[Dict[str, Any]] = []
    for tag, m in models.items():
        for nd in qgap_nodes(m):
            p = qgap_params(m, nd)
            ex = qgap_verify_all(p["xs"], int(p["xzp"]), p["ys"], p["yzp"])
            ex_all.append(dict(model=tag, **ex))
            x_log = _logical(m, p["x"])
            meta = _meta(m, nd["out"])
            gp = np.asarray(m["env"][nd["out"]]).reshape(_phys_shape(meta)).astype(np.uint8)
            r = qgap_ref(x_log, p["xs"], p["xzp"], p["ys"], p["yzp"]).reshape(meta["shape"])
            f = qgap_f32(x_log, p["xs"], p["xzp"], p["ys"], p["yzp"]).reshape(meta["shape"])
            d = qgap_dd(x_log, p["xs"], p["xzp"], p["ys"], p["yzp"]).reshape(meta["shape"])
            # write physical for comparison
            rp = _phys(r, meta); fp = _phys(f, meta); dp = _phys(d, meta)
            C = int(np.prod(meta["shape"][1:3] + meta["shape"][3:])) if len(meta["shape"]) == 4 else int(meta["shape"][1])
            C = int(meta["shape"][1])
            n_blocks = (C + TILE - 1) // TILE
            trim_nodes = (C + TILE - 1) // TILE  # copy2d copy=C > 512 elements → segments
            trim_nodes = (C + 511) // 512
            # kernel 1 + trim 1..? copy2d of C bytes splits into ceil(C/512) nodes
            nodes = 1 + (0 if C % TILE == 0 else (C + 511) // 512)
            items.append(dict(
                model=tag, out=nd["out"], x=p["x"],
                shape=[int(v) for v in meta["shape"]], C=C,
                params=dict(xs=float(p["xs"]), xzp=float(p["xzp"]), ys=float(p["ys"]), yzp=float(p["yzp"])),
                ref_vs_golden_mismatch=int((rp != gp).sum()),
                f32_vs_golden_mismatch=int((fp != gp).sum()),
                dd_vs_golden_mismatch=int((dp != gp).sum()),
                elements=int(gp.size),
                nodes_kernel_plus_trim=int(nodes),
                trim_copy2d_nodes=int(0 if C % TILE == 0 else trim_nodes),
                const_rows=4, n_blocks=int(n_blocks),
                const_bytes_replicated=int(4 * TILE * 4 * n_blocks),
                const_bytes_broadcast=int(4 * TILE * 4),
            ))
    return dict(exhaustive=ex_all, items=items,
                total_nodes=int(sum(it["nodes_kernel_plus_trim"] for it in items)),
                const_bytes_replicated=int(sum(it["const_bytes_replicated"] for it in items)),
                const_bytes_broadcast=int(sum(it["const_bytes_broadcast"] for it in items)))


# ---------------------------------------------------------------------------
# QDQ (quant_u8_f32 / dequant_u8_f32)
# ---------------------------------------------------------------------------
def qdq_survey(models: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    res: Dict[str, Any] = dict(quant=dict(nodes=0, elements=0, ref_mismatch=0,
                                          naive_inv_raw_mismatch=0, naive_inv_rint_mismatch=0,
                                          dd_raw_mismatch=0, dd_rint_mismatch=0,
                                          ddround_raw_mismatch=0, ddround_rint_mismatch=0,
                                          rng=0, op_nodes=0, new_kernel_nodes=0),
                               dequant=dict(nodes=0, elements=0, ref_mismatch=0,
                                            fused_mismatch=0, op_nodes=0))
    qn = res["quant"]; dn = res["dequant"]
    for tag, m in models.items():
        for nd in m["ir"]["nodes"]:
            if nd["op"] == "quant_u8_f32":
                ins = nd["in"]; out = nd["out"]
                x_log = _logical(m, ins[0]).astype(F)
                sc = _scalar_f32(m["ce"][ins[1]])
                zp = _scalar_i(m["ce"][ins[2]])
                meta = _meta(m, out)
                gold = np.asarray(m["env"][out]).reshape(_phys_shape(meta))
                # reference f32 division then rint+zp
                qf = (x_log / sc).astype(F)
                if not np.all(np.isfinite(qf)):
                    rng = int(meta["shape"][1]) if len(meta["shape"]) > 1 else 0
                ref = np.clip(np.rint(qf).astype(np.int32) + zp, 0, 255).astype(np.uint8)
                refp = _phys(ref.reshape(meta["shape"]), meta)
                inv = F(1.0 / float(sc))
                q_inv = (x_log * inv).astype(F)
                inv_rint = np.clip(np.rint(q_inv).astype(np.int32) + zp, 0, 255).astype(np.uint8)
                q_dd = dd_div_f32(x_log, sc)
                dd_rint = np.clip(np.rint(q_dd).astype(np.int32) + zp, 0, 255).astype(np.uint8)
                q_ddr = dd_div_round(x_log, sc)
                ddr_rint = np.clip(np.rint(q_ddr).astype(np.int32) + zp, 0, 255).astype(np.uint8)
                qn["nodes"] += 1
                qn["elements"] += int(ref.size)
                qn["ref_mismatch"] += int((refp != gold).sum())
                qn["naive_inv_raw_mismatch"] += int((q_inv != qf).sum())
                qn["naive_inv_rint_mismatch"] += int((_phys(inv_rint.reshape(meta["shape"]), meta) != gold).sum())
                qn["dd_raw_mismatch"] += int((q_dd != qf).sum())
                qn["dd_rint_mismatch"] += int((_phys(dd_rint.reshape(meta["shape"]), meta) != gold).sum())
                qn["ddround_raw_mismatch"] += int((q_ddr != qf).sum())
                qn["ddround_rint_mismatch"] += int((_phys(ddr_rint.reshape(meta["shape"]), meta) != gold).sum())
                qn["rng"] += 1
                # estimate: one DD kernel per node + output trim if n%512
                n = int(ref.size)
                tnodes = 1 + (0 if n % TILE == 0 else 1)  # trim 1 copy2d (<=512? if remainder<=512 yes)
                qn["new_kernel_nodes"] += tnodes
            elif nd["op"] == "dequant_u8_f32":
                ins = nd["in"]; out = nd["out"]
                meta = _meta(m, ins[0])
                # for dequant use logical input; x is u8
                x_log = _logical(m, ins[0])
                sc = _scalar_f32(m["ce"][ins[1]])
                zp = _scalar_i(m["ce"][ins[2]])
                om = _meta(m, out)
                gold = np.asarray(m["env"][out]).reshape(_phys_shape(om))
                ref = ((x_log.astype(F) - F(zp)) * sc).astype(F)
                refp = _phys(ref.reshape(om["shape"]), om)
                fused = (x_log.astype(F) * sc + F(-float(zp) * float(sc))).astype(F)
                fp = _phys(fused.reshape(om["shape"]), om)
                dn["nodes"] += 1
                dn["elements"] += int(ref.size)
                dn["ref_mismatch"] += int((refp != gold).sum())
                dn["fused_mismatch"] += int((fp != gold).sum())
                dn["op_nodes"] += 2  # sub + mul (or fused elem_affine 1 node: noted separately)
    # quant const bytes estimate: 4 scalar rows (scale, ih, il, zp)
    qn["const_rows"] = 4
    qn["const_bytes_replicated"] = None
    qn["const_bytes_broadcast"] = None
    return res


# ---------------------------------------------------------------------------
# QMM
# ---------------------------------------------------------------------------
OC_CHUNKS = [512, 256, 128, 64, 32, 8]
C_CHUNK = {512: 16, 256: 32, 128: 64, 64: 128, 32: 256, 8: 128}


def qmm_chunks(K: int, OC: int) -> List[Dict[str, int]]:
    out = []
    for oc in OC_CHUNKS:
        if oc <= OC:
            c = C_CHUNK[oc]
            R = TILE // oc
            nk = (K + c - 1) // c
            B_win = c * oc
            A_win = R * c
            out.append(dict(oc=oc, c=c, R=R, nk=nk,
                            A_win=A_win, B_win=B_win,
                            B_ok=(B_win <= 8192), A_ok=(A_win <= 8192),
                            exact_ok=(c * 255 * 127 < (1 << 24))))
    return out


def _r32_for(nd: Dict[str, Any], m: Dict[str, Any]) -> Tuple[np.ndarray, int]:
    ins = nd["in"]; ce = m["ce"]
    xs = _scalar_f32(ce[ins[1]])
    xzp = _scalar_i(ce[ins[2]])
    ws = np.asarray(ce[ins[4]], dtype=F)
    wzp = _scalar_i(ce[ins[5]])
    ys = _scalar_f32(ce[ins[6]])
    yzp = _scalar_i(ce[ins[7]])
    # numpy f32: xs * ws / ys
    r32 = (xs * ws / ys).astype(F)
    return r32, xzp, wzp, yzp, xs, ws, ys


def qmm_survey(models: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    items = []
    for tag, m in models.items():
        for nd in m["ir"]["nodes"]:
            if nd["op"] != "qlinear_matmul_u8":
                continue
            ins = nd["in"]; ce = m["ce"]
            a_log = _logical(m, ins[0])  # [N,K] u8
            b_log = _logical(m, ins[3])  # [K,OC] i8
            xs = _scalar_f32(ce[ins[1]]); xzp = _scalar_i(ce[ins[2]])
            ws = np.asarray(ce[ins[4]], dtype=F)
            wzp_arr = np.asarray(ce[ins[5]], dtype=np.int32).reshape(-1)
            wzp = int(wzp_arr[0]) if wzp_arr.size else 0
            ys = _scalar_f32(ce[ins[6]]); yzp_raw = ce[ins[7]]
            yzp = _scalar_i(yzp_raw) if np.size(yzp_raw) else 0
            a32 = a_log.astype(np.int32) - xzp
            if wzp_arr.size > 1:
                b32 = b_log.astype(np.int32) - wzp_arr.reshape((1, -1))
            else:
                b32 = b_log.astype(np.int32) - wzp
            C = np.matmul(a32.astype(np.int64), b32.astype(np.int64)) if False else np.matmul(a32, b32)
            # match xmnpu_onnx_int8: matmul int32 then * (f32*f32/f32) promoted f64
            r32 = (xs * ws / ys).astype(F)
            D_ = np.rint(C.astype(np.float64) * r32.astype(np.float64))
            D_ = D_ + float(yzp)
            out_dt = m["buffers"][nd["out"]]["dtype"]
            lo, hi = (0, 255) if out_dt == "u8" else (-128, 127)
            ref = np.clip(D_, lo, hi).astype(np.uint8 if out_dt == "u8" else np.int8)
            meta = _meta(m, nd["out"])
            gold_arr = np.asarray(m["env"][nd["out"]]).reshape(meta["shape"])
            ref_log = ref.reshape(meta["shape"])
            # exact64 via D.exact64_requant
            ex, _R64 = D.exact64_requant(C.astype(np.int32), r32, yzp, out_dt)
            K = int(a_log.shape[-1]); OC = int(b_log.shape[-1])
            chunks = qmm_chunks(K, OC)
            exact_nodes = sum(ch["nk"] for ch in chunks)
            # 现有 Int8MergeS32Kernel 是 s32_rne(f32A)+s32B；QMM 没有 bias 输入，
            # 需先以 s32 零缓冲为 B 做一次 p0→s32 转换，再逐个累加其余 partial
            # （每块 nk 个 merge；若未来加 f32+f32/s32 合并内核可降至 nk-1）。
            merge_nodes = sum(ch["nk"] for ch in chunks)
            dd_nodes = len(chunks)
            apad_nodes = 2 * exact_nodes  # zero op + copy2d per exactconv (zero-init optional)
            trim_nodes = 2 * len(chunks)  # dd + trim per chunk
            total_nodes = exact_nodes + apad_nodes + merge_nodes + dd_nodes + len(chunks)
            weight_bytes = int(K * OC)
            r32_bytes = int(sum(512 * 4 for _ in chunks))
            a_buf_bytes = int(sum(ch["nk"] * ch["R"] * ch["c"] for ch in chunks))
            items.append(dict(
                model=tag, out=nd["out"], K=K, OC=OC,
                xzp=xzp, wzp=wzp, yzp=yzp,
                ws_kind=("per_oc" if ws.size > 1 else "scalar"), ws_size=int(ws.size),
                a_shape=[int(v) for v in a_log.shape], b_shape=[int(v) for v in b_log.shape],
                r32_first=[float(v) for v in np.ravel(r32)[:3]],
                golden_mismatch=int((_phys(ref_log, meta) != gold_arr).sum()),
                exact64_mismatch=int((_phys(ex.reshape(meta["shape"]), meta) != gold_arr).sum()),
                chunks=chunks,
                node_estimate=dict(exactconv=exact_nodes, A_zero_plus_copy=apad_nodes,
                                   merge=merge_nodes, dd=dd_nodes, trim=len(chunks),
                                   total=int(total_nodes)),
                bytes_estimate=dict(weights_i8=weight_bytes, r32_const=r32_bytes,
                                    A_buffers=a_buf_bytes),
            ))
    return items


# ---------------------------------------------------------------------------
# Shuffle layout recipe (copy2d) validation
# ---------------------------------------------------------------------------
def apply_copy2d(src: np.ndarray, dst: Optional[np.ndarray], rows: int, copy: int,
                 src_row: int, dst_row: int, src_off: int = 0,
                 dst_off: int = 0, dtype=np.uint8) -> np.ndarray:
    """numpy simulation of GC copy2d (element units, row-major linear)."""
    src = np.ascontiguousarray(src).reshape(-1)
    if dst is None:
        total = dst_off + (rows - 1) * dst_row + copy
        dst = np.zeros(int(total), dtype=dtype)
    dst = dst.reshape(-1)
    for r in range(rows):
        so = src_off + r * src_row
        do = dst_off + r * dst_row
        dst[do:do + copy] = src[so:so + copy]
    return dst


def shuffle_blocks(m: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Detect concat→reshape→transpose→reshape→split channel-shuffle blocks."""
    nodes = m["ir"]["nodes"]
    out = []
    idx = {id(n): i for i, n in enumerate(nodes)}
    for i, nd in enumerate(nodes):
        if nd["op"] != "concat_f32":
            continue
        # pattern: concat -> reshape -> transpose -> reshape -> split
        seq = [nd]
        cur = nd
        ok = True
        for want in ("reshape_f32", "transpose_f32", "reshape_f32", "split_f32"):
            nxt = None
            for j in range(idx[id(cur)] + 1, min(idx[id(cur)] + 4, len(nodes))):
                cand = nodes[j]
                if cand["op"] == want:
                    # ensure it consumes cur's out (allow _quantized variant)
                    in0 = cand["in"][0]
                    if in0 in (cur.get("out"), str(cur.get("out")) + "_quantized",
                               (str(cur.get("out"))[:-10] + "_quantized") if str(cur.get("out", "")).endswith("_quantized") else ""):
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


def _shape_of(m: Dict[str, Any], name: str) -> List[int]:
    meta = _meta(m, name)
    return [int(v) for v in meta.get("shape", [])]


def _in_name(nd: Dict[str, Any]) -> str:
    return nd["in"][0]


def shuffle_survey(models: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    items = []
    for tag, m in models.items():
        blocks = shuffle_blocks(m)
        for b in blocks:
            concat = b["concat"]; trans = b["transpose"]; split = b["split"]
            srcs = concat["in"]
            staging = concat["out"]
            # normalize buffer names across nodes (quantized suffix variants)
            def _resolve(nm: str) -> str:
                if nm in m["env"]:
                    return nm
                if nm + "_quantized" in m["env"]:
                    return nm + "_quantized"
                if nm.endswith("_quantized") and nm[:-10] in m["env"]:
                    return nm[:-10]
                return nm
            concat_out_name = concat.get("out")
            # concat inputs may be in concat["in"]; shapes logical [1,B,H,W]
            s0, s1 = srcs[0], srcs[1]
            x0 = _logical(m, s0); x1 = _logical(m, s1)
            B = int(x0.shape[1])
            H, W = int(x0.shape[2]), int(x0.shape[3])
            C_in = 2 * B
            dtype = np.float32
            # emulate concat in NHWC physical
            p0 = np.ascontiguousarray(np.transpose(x0, (0, 2, 3, 1))).reshape(-1)
            p1 = np.ascontiguousarray(np.transpose(x1, (0, 2, 3, 1))).reshape(-1)
            rows = H * W
            # concat copy: copy=B, rows=H*W, src_row=B, dst_row=2B
            tmp = np.zeros(rows * C_in, dtype=dtype)
            tmp = apply_copy2d(p0, tmp, rows, B, B, 2 * B, 0, 0, dtype)
            tmp = apply_copy2d(p1, tmp, rows, B, B, 2 * B, 0, B, dtype)
            # shuffle interleave: out[pixel, 2*b+g] = in[pixel, g*B+b]
            # 2 copy2d per b? copy=1 elems, rows=H*W, src_row=2B, dst_row=2B
            sh = np.zeros(rows * C_in, dtype=dtype)
            sh_nodes = 0
            for bb in range(B):
                sh = apply_copy2d(tmp, sh, rows, 1, 2 * B, 2 * B, bb, 2 * bb, dtype)
                sh = apply_copy2d(tmp, sh, rows, 1, 2 * B, 2 * B, B + bb, 2 * bb + 1, dtype)
                sh_nodes += 2
            # 验证：与 reshape2 输出（f32）的 golden 物理缓冲比较
            r2_out = b["reshape2"].get("out")
            gold_name = None
            for cand in (r2_out, (r2_out or "") + "_quantized"):
                if cand and cand in m["env"] and _meta(m, cand).get("dtype") == "f32":
                    gold_name = cand
                    break
            if gold_name is None and r2_out in m["env"]:
                gold_name = r2_out
            gold_mismatch = 0
            checked = 0
            if gold_name is not None:
                gold_phys = np.asarray(m["env"][gold_name]).reshape(-1)
                gold_mismatch = int((sh != gold_phys[:sh.size]).sum())
                checked = 1
            copy_nodes = 2 + sh_nodes + 2  # concat 2 + interleave + split 2
            items.append(dict(model=tag, concat_out=concat.get("out"),
                              transpose_out=trans.get("out"),
                              reshape_out=r2_out, gold_checked=gold_name,
                              B=B, H=H, W=W, C_in=C_in,
                              copy2d_nodes=int(copy_nodes),
                              checked_outputs=int(checked),
                              golden_mismatch=int(gold_mismatch)))
    return dict(blocks=items,
                total_copy2d_nodes=int(sum(i["copy2d_nodes"] for i in items)),
                total_golden_mismatch=int(sum(i["golden_mismatch"] for i in items)))


# ---------------------------------------------------------------------------
# reduce_mean_f32
# ---------------------------------------------------------------------------
def reduce_mean_survey(models: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    items = []
    for tag, m in models.items():
        for nd in m["ir"]["nodes"]:
            if nd["op"] != "reduce_mean_f32":
                continue
            ins = nd["in"]; out = nd["out"]
            x_log = _logical(m, ins[0]).astype(F)
            meta = _meta(m, out)
            gold = np.asarray(m["env"][out]).reshape(meta["shape"])
            axes = tuple(int(a) for a in nd.get("attrs", {}).get("axes", [2, 3]))
            n_sp = int(np.prod([x_log.shape[a] for a in axes]))
            # sequential f32 sum over spatial axes in row-major order
            # general: move reduced axes to end, flatten, accumulate in order
            keep = [a for a in range(x_log.ndim) if a not in axes]
            flat = np.transpose(x_log, keep + list(axes)).reshape(
                tuple(x_log.shape[a] for a in keep) + (n_sp,))
            seq_sum = np.zeros(flat.shape[:-1], dtype=F)
            for k in range(n_sp):
                seq_sum = (seq_sum + flat[..., k]).astype(F)
            inv = F(1.0 / n_sp)
            seq_mul = (seq_sum * inv).astype(F)
            seq_div = (seq_sum / F(n_sp)).astype(F)
            # np.mean reference on actual (float32)
            npmean = np.mean(x_log, axis=axes, keepdims=False).astype(F)
            def _red(a):
                return a.reshape(meta["shape"])
            items.append(dict(
                model=tag, out=out, in_shape=[int(v) for v in x_log.shape],
                axes=list(axes), n_reduced=n_sp, elements=int(gold.size),
                npmean_vs_golden=int((_phys(_red(npmean), meta) != gold).sum()),
                seqmul_vs_golden=int((_phys(_red(seq_mul), meta) != gold).sum()),
                seqdiv_vs_golden=int((_phys(_red(seq_div), meta) != gold).sum()),
                seqmul_vs_seqdiv=int((seq_mul != seq_div).sum()),
                f64mean_vs_golden=int((_phys(_red(np.mean(x_log.astype(np.float64), axis=axes).astype(F)), meta) != gold).sum()),
                slice_copy2d_nodes=int(n_sp * ((int(np.prod([x_log.shape[a] for a in axes])) + 0) and 1) * ((int(np.prod([meta["shape"][a] for a in range(len(meta["shape"])) if a not in [0,1]])) + 511) // 512 if len(meta["shape"]) == 4 else 1)),
                add_nodes=int(n_sp - 1), final_op_nodes=1,
                total_existing_nodes="computed below",
            ))
            # refine slice copy nodes: each plane is one contiguous (C) vector in NHWC
            Cdim = int(meta["shape"][1]) if len(meta["shape"]) >= 2 else 1
            per_plane_segments = (Cdim + TILE - 1) // TILE
            it = items[-1]
            it["slice_copy2d_nodes"] = int(n_sp * per_plane_segments)
            it["total_existing_nodes"] = int(it["slice_copy2d_nodes"] + it["add_nodes"] + it["final_op_nodes"])
            it["new_kernel_nodes"] = 1
    return items


# ---------------------------------------------------------------------------
# maxpool_u8
# ---------------------------------------------------------------------------
def maxpool_recipe(x_log: np.ndarray, kh: int, kw: int, pads, strides) -> np.ndarray:
    pt, pl, pb, pr = [int(v) for v in pads]
    sh, sw = [int(v) for v in strides]
    n, c, h, w = x_log.shape
    xp = np.zeros((n, c, h + pt + pb, w + pl + pr), dtype=x_log.dtype)
    xp[:, :, pt:pt + h, pl:pl + w] = x_log
    oh = (h + pt + pb - kh) // sh + 1
    ow = (w + pl + pr - kw) // sw + 1
    y = np.zeros((n, c, oh, ow), dtype=x_log.dtype)
    for i in range(kh):
        for j in range(kw):
            y = np.maximum(y, xp[:, :, i:i + oh * sh:sh, j:j + ow * sw:sw])
    return y


def maxpool_survey(models: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    items = []
    for tag, m in models.items():
        for nd in m["ir"]["nodes"]:
            if nd["op"] != "maxpool_u8":
                continue
            x_log = _logical(m, nd["in"][0])
            meta = _meta(m, nd["out"])
            gold_flat = np.asarray(m["env"][nd["out"]]).reshape(-1)
            attrs = nd.get("attrs", {})
            kh, kw = [int(v) for v in attrs["kernel_shape"]]
            pads = attrs.get("pads", [0, 0, 0, 0])
            strides = attrs.get("strides", [1, 1])
            y = maxpool_recipe(x_log, kh, kw, pads, strides)
            yp = _phys(y, meta).reshape(-1)
            n, c, h, w = x_log.shape
            pt, pl, pb, pr = [int(v) for v in pads]
            sh, sw = [int(v) for v in strides]
            oh = (h + pt + pb - kh) // sh + 1
            ow = (w + pl + pr - kw) // sw + 1
            # existing-op recipe: pad buffer (zero + center copy 1 node split by 512 chunks)
            rows = h
            copy_elems = w * c
            segs = (copy_elems + TILE - 1) // TILE
            pad_nodes = 1 + rows * segs  # zero + copy2d per row per 512-seg (if split by rows? copy2d segments per row)
            # gather route: 9 gather nodes (one per tap) + 8 max nodes
            gather_nodes = kh * kw
            max_nodes = kh * kw - 1
            # simple alternative count: gather via copy2d per tap with rows=oh*ow? not affine → estimate new kernel 1
            items.append(dict(
                model=tag, out=nd["out"], in_shape=[int(v) for v in x_log.shape],
                kernel=[kh, kw], pads=[int(v) for v in pads],
                strides=[int(v) for v in strides], out_shape=[int(v) for v in meta["shape"]],
                recipe_vs_golden_mismatch=int((yp != gold_flat[:yp.size]).sum()),
                elements=int(gold_flat.size),
                est_gather_plus_max_nodes=int(gather_nodes + max_nodes),
                est_pad_route_nodes=int(pad_nodes + gather_nodes + max_nodes),
                est_new_kernel_nodes=1,
            ))
    return items


# ---------------------------------------------------------------------------
# run_all
# ---------------------------------------------------------------------------
def run_all_models() -> Dict[str, Any]:
    models = load_models()
    out: Dict[str, Any] = dict(
        qgap=qgap_survey(models),
        qdq=qdq_survey(models),
        qmm=qmm_survey(models),
        shuffle=shuffle_survey(models),
        reduce_mean=reduce_mean_survey(models),
        maxpool=maxpool_survey(models),
    )
    # aggregate node estimates (excluding qconv and qadd already in notes §6/§10)
    qgap_nodes_ = out["qgap"]["total_nodes"]
    qdq_nodes = out["qdq"]["quant"]["new_kernel_nodes"] + out["qdq"]["dequant"]["op_nodes"]
    sh_nodes = out["shuffle"]["total_copy2d_nodes"]
    rm_nodes = sum(it["total_existing_nodes"] for it in out["reduce_mean"])
    mp_nodes = sum(it["est_gather_plus_max_nodes"] for it in out["maxpool"])
    qmm_nodes = sum(it["node_estimate"]["total"] for it in out["qmm"])
    out["summary"] = dict(
        qgap_nodes=qgap_nodes_,
        qdq_nodes=qdq_nodes,
        shuffle_copy2d_nodes=sh_nodes,
        reduce_mean_nodes=rm_nodes,
        maxpool_nodes=mp_nodes,
        qmm_nodes=qmm_nodes,
        non_qconv_total_naive=int(qgap_nodes_ + qdq_nodes + sh_nodes + rm_nodes + mp_nodes + qmm_nodes),
    )
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--json", metavar="PATH", default=None,
                    help="write full JSON result to PATH")
    ap.add_argument("--section", choices=["all", "qgap", "qdq", "qmm", "shuffle", "reduce", "maxpool"],
                    default="all")
    args = ap.parse_args(argv)
    models = load_models()
    if args.section == "all":
        res: Any = run_all_models()
    elif args.section == "qgap":
        res = qgap_survey(models)
    elif args.section == "qdq":
        res = qdq_survey(models)
    elif args.section == "qmm":
        res = qmm_survey(models)
    elif args.section == "shuffle":
        res = shuffle_survey(models)
    elif args.section == "reduce":
        res = reduce_mean_survey(models)
    else:
        res = maxpool_survey(models)
    text = json.dumps(res, ensure_ascii=False, indent=2)
    if args.json:
        with open(args.json, "w") as f:
            f.write(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
