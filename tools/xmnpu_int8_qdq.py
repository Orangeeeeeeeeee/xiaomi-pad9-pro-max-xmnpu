#!/usr/bin/env python3
"""QDQ (quant_u8_f32 / dequant_u8_f32) 离线切片原型（task-89, kc-conv2）.

目标：不新增手写汇编内核、不触设备、不改生产文件，把 MobileNetV2 int8 与
ShuffleNetV2 int8 的全部 QDQ 节点映射到现有内核 + 一个动态 Elem ELF：

  quant:   elem_affine_f32(ka=inv_hi, kb=inv_lo, bias=zp, lo=0, hi=255)
             -> quant_u8(quant.elf, rint, 1B@4i 稀疏输出)
  dequant: dense_u8_f32(dense_cvt.elf) -> (zp!=0 ? elem_affine(bias=-zp):)
           elem_affine(ka=scale, kb=0, bias=0, lo=-inf, hi=inf)

数值语义（已对拍 golden，ONNX ReferenceEvaluator）：
  quant:   y = clip(rint(f32(x / scale)) + zp, 0, 255)
  dequant: y = f32(f32(x - zp) * scale)
动态 Elem ELF 由既有 xmnpu_kernels_elem 构建器生成，文件名遵循 guard 的
elem_<md5(sorted kernel names)[:8]>.elf 约定（见 xmnpu_guard elem provenance）。

切片以物理字节序（NHWC/NC 与 golden env 相同）处理，尾部补齐到 512 的倍数
（R*512）；输出缓冲保留完整 tile，逻辑结果在宿主侧裁剪（与 QGAP 切片一致：
原型不改动 GC 计划输出语义）。生产化所需的 trim copy2d 节点数在估计中给出。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xmnpu_int8_survey as S  # noqa: E402
import xmnpu_kernels_elem as KE  # noqa: E402

F = np.float32
TILE = 512
DENSE_ELF = "dense_cvt.elf"
DENSE_KERNEL = "DenseU8ToF32Kernel"
QUANT_ELF = "quant.elf"
QUANT_KERNEL = "quant_u8"
MAX_ROWS = 65535


# ---------------------------------------------------------------------------
# elem config helpers
# ---------------------------------------------------------------------------
def _cfg_affine(ka: float, kb: float, bias: float, lo: float, hi: float) -> Dict[str, Any]:
    return KE.norm_cfg(ka, kb, bias, lo, hi, mode="affine")


def _f32(x: Any) -> F:
    return np.float32(x)


def quant_cfg(scale: float, zp: int) -> Dict[str, Any]:
    """y = clamp(f32(f32(f32(x*ih)+f32(x*il)) + zp), 0, 255)."""
    sc = float(_f32(scale))
    inv64 = 1.0 / sc
    ih = float(_f32(inv64))
    il = float(_f32(inv64 - ih))
    return _cfg_affine(ih, il, float(zp), 0.0, 255.0)


def dequant_sub_cfg(zp: int) -> Dict[str, Any]:
    """y = f32(x + (-zp)) = x - zp (exact for u8 integer x)."""
    return _cfg_affine(1.0, 0.0, float(-int(zp)), float("-inf"), float("inf"))


def dequant_mul_cfg(scale: float) -> Dict[str, Any]:
    return _cfg_affine(float(scale), 0.0, 0.0, float("-inf"), float("inf"))


def _tma_te(R: int) -> str:
    return "512,1,1:512,%d,1,1:512,1,1,1" % R


def _elem_args(a: str, b: str, out: str, R: int) -> str:
    te = _tma_te(R)
    return " ".join([
        "arg=tma:%s:3:0:%s" % (a, te),
        "arg=tma:%s:3:1:%s" % (b, te),
        "arg=tma:%s:3:2:%s" % (out, te),
        "arg=u32:0", "arg=u32:0", "arg=u32:0",
    ])


def _dense_args(inp: str, b: str, out: str, R: int) -> str:
    te = _tma_te(R)
    return " ".join([
        "arg=tma:%s:1:0:%s" % (inp, te),
        "arg=tma:%s:1:1:%s" % (b, te),
        "arg=tma:%s:3:2:%s" % (out, te),
        "arg=u32:0", "arg=u32:0", "arg=u32:0",
    ])


def _elem_extra(R: int) -> str:
    return "block=512 dispatch=%d traversal=0 shared=0x20000" % R


# ---------------------------------------------------------------------------
# gather QDQ nodes
# ---------------------------------------------------------------------------
def _phys_shape(meta: Dict[str, Any]) -> List[int]:
    return S._phys_shape(meta)


def load_qdq_models() -> Dict[str, Dict[str, Any]]:
    return S.load_models()


def collect_nodes(models: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    """按模型/IR 顺序收集全部 QDQ 节点，附带物理输入/输出字节."""
    out: List[Dict[str, Any]] = []
    for tag, m in models.items():
        for idx, nd in enumerate(m["ir"]["nodes"]):
            op = nd["op"]
            if op not in ("quant_u8_f32", "dequant_u8_f32"):
                continue
            ins = nd["in"]
            out_nm = nd["out"]
            im = m["buffers"][ins[0]]
            om = m["buffers"][out_nm]
            x_phys = np.asarray(m["env"][ins[0]]).reshape(_phys_shape(im))
            g_phys = np.asarray(m["env"][out_nm]).reshape(_phys_shape(om))
            sc = float(S._scalar_f32(m["ce"][ins[1]]))
            zp = int(S._scalar_i(m["ce"][ins[2]]))
            n = int(x_phys.size)
            if int(g_phys.size) != n:
                raise AssertionError("%s %s: in/out size %d != %d" % (
                    tag, out_nm, n, g_phys.size))
            N = ((n + TILE - 1) // TILE) * TILE
            R = N // TILE
            rec = dict(tag=tag, idx=idx, op=op, out=out_nm, in_name=ins[0],
                       n=n, N=N, R=R, scale=sc, zp=zp,
                       x_phys_bytes=np.ascontiguousarray(x_phys).tobytes(),
                       gold_phys_bytes=np.ascontiguousarray(g_phys).tobytes(),
                       gold_dtype="u8" if op == "quant_u8_f32" else "f32")
            out.append(rec)
    return out


# ---------------------------------------------------------------------------
# numeric simulation of one node (instruction-level f32 semantics)
# ---------------------------------------------------------------------------
def sim_quant(x: np.ndarray, scale: float, zp: int) -> np.ndarray:
    """elem_affine(ih,il,zp,0,255) -> quant_u8 (f32 clamp, 756/0c rint, u8)."""
    x = np.asarray(x, dtype=F)
    sc = float(_f32(scale))
    inv64 = 1.0 / sc
    ih = _f32(inv64)
    il = _f32(inv64 - float(ih))
    t1 = (x * ih).astype(F)
    t2 = (x * il).astype(F)
    s = (t1 + t2).astype(F)
    s = (s + F(zp)).astype(F)
    s = np.maximum(s, F(0.0)).astype(F)
    s = np.minimum(s, F(255.0)).astype(F)
    # quant_u8: clamp f32, rint (RNE), store 1B
    q = np.clip(np.rint(s.astype(np.float64)), 0.0, 255.0)
    return q.astype(np.uint8)


def sim_dequant(x_u8: np.ndarray, scale: float, zp: int) -> np.ndarray:
    """dense_u8_f32 -> (zp!=0 ? sub) -> mul."""
    v = np.asarray(x_u8, dtype=np.uint8).astype(F)
    if zp != 0:
        v = (v + F(-np.float32(zp))).astype(F)   # ka=1,kb=0,bias=-zp, t2=0
    v = (v * F(np.float32(scale))).astype(F)
    return v


# ---------------------------------------------------------------------------
# build aggregate slice plan
# ---------------------------------------------------------------------------
def build_slice(models: Optional[Dict[str, Dict[str, Any]]] = None) -> Dict[str, Any]:
    if models is None:
        models = load_qdq_models()
    nodes_in = collect_nodes(models)

    # collect unique elem configs first (deterministic name set)
    cfgs: Dict[str, Dict[str, Any]] = {}
    plans: List[Dict[str, Any]] = []
    for i, rec in enumerate(nodes_in):
        op = rec["op"]
        cfgs_used: List[Tuple[str, Dict[str, Any]]] = []
        if op == "quant_u8_f32":
            c = quant_cfg(rec["scale"], rec["zp"])
            cfgs_used.append(("elem", c))
        else:
            if rec["zp"] != 0:
                cfgs_used.append(("sub", dequant_sub_cfg(rec["zp"])))
            cfgs_used.append(("mul", dequant_mul_cfg(rec["scale"])))
        for _, c in cfgs_used:
            cfgs[KE.kernel_name(c)] = c
        plans.append(dict(rec=rec, i=i, cfgs=cfgs_used))

    # dynamic Elem ELF: sorted kernel names -> filename hash per guard rule
    names_sorted = sorted(cfgs)
    elem_elf_name = "elem_%s.elf" % hashlib.md5(
        ",".join(names_sorted).encode("utf-8")).hexdigest()[:8]
    elem_elf_bytes = KE.build_elf_bytes({nm: cfgs[nm] for nm in names_sorted})

    bufs: List[List[Any]] = []
    files: Dict[str, bytes] = {}
    node_lines: List[str] = []
    edges: List[Tuple[str, str]] = []

    def add_buf(name: str, size: int, init: str, data: Optional[bytes] = None) -> None:
        bufs.append([name, int(size), init])
        if data is not None:
            files[name] = bytes(data)

    # shared zero u8 buffer for dense B dummy input (size = max N across nodes)
    max_N = max((p["rec"]["N"] for p in plans), default=TILE)
    add_buf("zero_u8", max_N, "zero")

    node_results: List[Dict[str, Any]] = []
    for p in plans:
        rec = p["rec"]; i = p["i"]
        tag = rec["tag"]; op = rec["op"]; n = rec["n"]; N = rec["N"]; R = rec["R"]
        x = np.frombuffer(rec["x_phys_bytes"], dtype=np.uint8 if op == "dequant_u8_f32" else np.float32)
        pad_n = N - n
        if op == "quant_u8_f32":
            xpad = np.zeros(N, dtype=np.float32)
            xpad[:n] = x
            xb = xpad.astype("<f4").tobytes()
            x_in = "q%d_%s_x" % (i, tag)
            z_buf = "q%d_%s_z" % (i, tag)
            qsp = "q%d_%s_qsp" % (i, tag)
            add_buf(x_in, N * 4, "in", xb)
            add_buf(z_buf, N * 4, "zero")
            add_buf(qsp, N * 4, "out")
            cfg = p["cfgs"][0][1]
            kname = KE.kernel_name(cfg)
            nid1 = "n%d_q%d_%s_elem" % (len(node_lines), i, tag)
            node_lines.append("node %s %s %s %s %s" % (
                nid1, elem_elf_name, kname,
                _elem_args(x_in, x_in, z_buf, R), _elem_extra(R)))
            nid2 = "n%d_q%d_%s_quant" % (len(node_lines), i, tag)
            node_lines.append("node %s %s %s arg=ptr:%s arg=ptr:%s arg=u64:%d" % (
                nid2, QUANT_ELF, QUANT_KERNEL, qsp, z_buf, N))
            edges.append((nid1, nid2))
            # sim
            y_z = sim_quant(xpad, rec["scale"], rec["zp"])       # logical compact N
            dense = np.zeros(N, dtype=np.uint8)
            dense[:n] = y_z[:n]
            # sparse buffer 4 bytes stride (only low byte stored)
            sp = np.zeros((N, 4), dtype=np.uint8)
            sp[:, 0] = y_z
            sp_bytes = sp.tobytes()
            y_compact = np.frombuffer(sp_bytes, dtype=np.uint8)[0::4][:n].tobytes()
            node_results.append(dict(
                tag=tag, out=rec["out"], op=op, index=i, n=n, N=N, R=R,
                mismatches=int(sum(a != b for a, b in zip(y_compact, rec["gold_phys_bytes"]))),
                out_sha=hashlib.sha256(y_compact).hexdigest(),
                gold_sha=hashlib.sha256(rec["gold_phys_bytes"]).hexdigest(),
                out_buf=qsp, expected=sp_bytes,
                node_ids=[nid1, nid2], core_nodes=2,
                trim_nodes=int(math.ceil(n / MAX_ROWS)),
            ))
        else:  # dequant
            xpad = np.zeros(N, dtype=np.uint8)
            xpad[:n] = x
            xb = xpad.tobytes()
            x_in = "d%d_%s_x" % (i, tag)
            f_buf = "d%d_%s_f" % (i, tag)
            add_buf(x_in, N, "in", xb)
            add_buf(f_buf, N * 4, "zero")
            nid_d = "n%d_d%d_%s_dense" % (len(node_lines), i, tag)
            node_lines.append("node %s %s %s %s %s" % (
                nid_d, DENSE_ELF, DENSE_KERNEL,
                _dense_args(x_in, "zero_u8", f_buf, R), _elem_extra(R)))
            prev = nid_d
            cur = f_buf
            ids = [nid_d]
            if rec["zp"] != 0:
                s_buf = "d%d_%s_s" % (i, tag)
                add_buf(s_buf, N * 4, "zero")
                cfg = p["cfgs"][0][1]; kname = KE.kernel_name(cfg)
                nid_s = "n%d_d%d_%s_sub" % (len(node_lines), i, tag)
                node_lines.append("node %s %s %s %s %s" % (
                    nid_s, elem_elf_name, kname,
                    _elem_args(cur, cur, s_buf, R), _elem_extra(R)))
                edges.append((prev, nid_s)); prev = nid_s; cur = s_buf; ids.append(nid_s)
            y_buf = "d%d_%s_y" % (i, tag)
            add_buf(y_buf, N * 4, "out")
            cfg = p["cfgs"][-1][1]; kname = KE.kernel_name(cfg)
            nid_m = "n%d_d%d_%s_mul" % (len(node_lines), i, tag)
            node_lines.append("node %s %s %s %s %s" % (
                nid_m, elem_elf_name, kname,
                _elem_args(cur, cur, y_buf, R), _elem_extra(R)))
            edges.append((prev, nid_m)); ids.append(nid_m)
            # sim
            v = np.frombuffer(xpad.tobytes(), dtype=np.uint8).astype(F)
            if rec["zp"] != 0:
                v = (v + F(-np.float32(rec["zp"]))).astype(F)
            v = (v * F(np.float32(rec["scale"]))).astype(F)
            y_pad_bytes = v.astype("<f4").tobytes()
            y_compact = y_pad_bytes[: n * 4]
            node_results.append(dict(
                tag=tag, out=rec["out"], op=op, index=i, n=n, N=N, R=R,
                mismatches=int(y_compact != rec["gold_phys_bytes"]),
                out_sha=hashlib.sha256(y_compact).hexdigest(),
                gold_sha=hashlib.sha256(rec["gold_phys_bytes"]).hexdigest(),
                out_buf=y_buf, expected=y_pad_bytes,
                node_ids=ids, core_nodes=len(ids),
                trim_nodes=int(math.ceil(n / MAX_ROWS)),
            ))

    lines = ["# xmnpu QDQ off-line slice plan (task-89 kc-conv2)"]
    lines.append("# elem ELF %s: %d kernel(s)" % (elem_elf_name, len(cfgs)))
    for name, size, init in bufs:
        lines.append("buf %s %d %s" % (name, size, init))
    lines.extend(node_lines)
    for a, b in edges:
        lines.append("edge %s %s" % (a, b))
    plan_text = "\n".join(lines) + "\n"

    total_bad = sum(r["mismatches"] for r in node_results)
    by_op = {}
    for op in ("quant_u8_f32", "dequant_u8_f32"):
        rs = [r for r in node_results if r["op"] == op]
        by_op[op] = dict(nodes=len(rs), bad=sum(r["mismatches"] for r in rs),
                         elements=sum(r["n"] for r in rs),
                         core_nodes=sum(r["core_nodes"] for r in rs),
                         trim_nodes=sum(r["trim_nodes"] for r in rs))
    return dict(
        plan=plan_text, files=files, bufs=bufs,
        elem_elf_name=elem_elf_name, elem_elf_bytes=elem_elf_bytes,
        elem_kernels=len(cfgs),
        node_results=node_results, total_bad=total_bad, by_op=by_op,
        nodes=sum(r["core_nodes"] for r in node_results),
        plans=len(node_results),
        bytes_in=sum(len(v) for v in files.values()),
    )


def _summary(r: Dict[str, Any]) -> Dict[str, Any]:
    drop = ("plan", "files", "elem_elf_bytes", "plans_nodes")
    out = {k: v for k, v in r.items() if k not in drop}
    out = dict(out)
    out["node_results"] = [
        {k: v for k, v in x.items()
         if k not in ("node_ids", "expected", "out_buf")}
        for x in r["node_results"]
    ]
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="")
    ap.add_argument("--plan-out", default="")
    ap.add_argument("--bundle-dir", default="")
    args = ap.parse_args(argv)
    r = build_slice()
    s = _summary(r)
    print(json.dumps(s, indent=2, ensure_ascii=False))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(s, f, indent=2, ensure_ascii=False)
    if args.plan_out:
        with open(args.plan_out, "w") as f:
            f.write(r["plan"])
    if args.bundle_dir:
        os.makedirs(args.bundle_dir, exist_ok=True)
        with open(os.path.join(args.bundle_dir, "plan.xkg"), "w") as f:
            f.write(r["plan"])
        with open(os.path.join(args.bundle_dir, r["elem_elf_name"]), "wb") as f:
            f.write(r["elem_elf_bytes"])
        in_dir = os.path.join(args.bundle_dir, "in")
        os.makedirs(in_dir, exist_ok=True)
        for nm, data in r["files"].items():
            with open(os.path.join(in_dir, nm + ".bin"), "wb") as f:
                f.write(data)
    return 0 if r["total_bad"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
