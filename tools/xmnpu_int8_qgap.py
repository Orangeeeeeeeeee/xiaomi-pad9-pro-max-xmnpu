#!/usr/bin/env python3
"""Offline QGAP (int8 global average pool) slice prototype on existing ELFs.

QGAP_u8(x, xs, xzp, ys, yzp):
    y[c] = clip(rint(mean_{h,w} (x[c,h,w] - xzp) * xs) / ys + yzp, 0, 255)
         = clip(rint(S[c] * (xs / (N*ys)) + yzp, 0, 255)
    S[c] = sum_{h,w} (x[c,h,w] - xzp)         (N = H*W = 49)

Decomposition (4 nodes, NO new kernel; existing plan ELFs only):
  1. exactconv (u8 x s8 -> f32, phases=1, C=2N=98, OC=8, n_pix=1280):
       A row c = [x[c, 0..48], xzp repeated 49] (u8), B = [+1 x49, -1 x49]
       repeated over 8 output columns -> p[c, 0..7] = S[c] (exact f32 int,
       |S| <= 49*255 = 12495 << 2^24), n_blocks = 20.
  2. merge (Int8MergeS32Kernel, dispatch=20): s32_rne(f32(S)) + zero_s32
       -> S in int32 bit form (20 blocks x 512 f32 lanes).
  3. dd (Int8DdRequantU8Kernel, dispatch=20): acc=S (s32), r32 = xs/(N*ys)
       (f32, replicated 20 blocks x 512 lanes), yzp inline f32 -> 10,240 u8
       (8 duplicate columns per channel, layout [1280 channels, 8]).
  4. copy2d (demo_add_u8_copy.elf, dispatch=1280 rows):
       rows=1280, copy=1, src_row=8, dst_row=1 -> compact y[1280] (u8).

Host-only (numpy + EO reference + K.simulate). No device, no GC edits.
Run: tools/mlvenv/bin/python tools/xmnpu_int8_qgap.py [--json FILE]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import xmnpu_exactconv_ops as EO  # noqa: E402
import xmnpu_int8_device as D  # noqa: E402
import xmnpu_int8_kernels as K  # noqa: E402
import xmnpu_int8_plan as IP  # noqa: E402
import xmnpu_int8_survey as S  # noqa: E402

F = np.float32
TILE = EO.TILE
COPY_ELF = "demo_add_u8_copy.elf"
COPY_KERNEL = "DemoAddKernel"


def load_qgap(tag: str = "mobile") -> Dict[str, Any]:
    """Load the model's QGAP node, logical NCHW input and golden output."""
    m = S.load_models([tag])[tag]
    nds = S.qgap_nodes(m)
    if len(nds) != 1:
        raise ValueError("%s: expected 1 qgap node, got %d" % (tag, len(nds)))
    nd = nds[0]
    p = S.qgap_params(m, nd)
    x_log = S._logical(m, p["x"])
    xs = F(p["xs"]); ys = F(p["ys"])
    xzp = int(round(float(p["xzp"])))
    yzp = F(p["yzp"])
    if x_log.ndim != 4:
        raise ValueError("qgap input must be 4D NCHW, got %r" % (x_log.shape,))
    C = int(x_log.shape[1])
    n_sp = int(x_log.shape[2] * x_log.shape[3])
    gold = np.asarray(m["env"][nd["out"]]).reshape(-1).astype(np.uint8)
    if gold.size != C:
        raise ValueError("golden size %d != C %d" % (gold.size, C))
    return dict(tag=tag, out=nd["out"], x_name=p["x"], x_log=x_log,
                C=C, n_sp=n_sp, xs=xs, xzp=xzp, ys=ys, yzp=yzp,
                gold=gold, layout=m["buffers"][p["x"]].get("layout", "NCHW"))


def build_spec(n_sp: int) -> EO.ExactConvSpec:
    # C = 2*n_sp (49 real + 49 xzp-correction lanes), OC = 8 minimum allowed
    C = 2 * n_sp
    spec = EO.ExactConvSpec(in_kind="u8", w_kind="s8", out_kind="f32",
                            C=C, OC=8, phases=1, phase_base=0, bias=False,
                            post_scale=None, w_scale=1.0,
                            weight_mode="replicated")
    EO.validate_spec(spec)
    return spec


def build_slice(tag: str = "mobile") -> Dict[str, Any]:
    d = load_qgap(tag)
    C = d["C"]; n_sp = d["n_sp"]
    spec = build_spec(n_sp)
    Ck = 2 * n_sp
    OC = 8
    R = TILE // OC                       # 64 channels per block
    n_pix = (C + R - 1) // R * R
    if n_pix != C:
        raise ValueError("C=%d not divisible by R=%d" % (C, R))
    n_blocks = n_pix // R
    g = EO.geometry(spec, n_pix)
    assert g["n_blocks"] == n_blocks and g["R"] == R

    # A[c, 0:49] = x[c, spatial] (u8 logical NCHW); A[c, 49:98] = xzp
    x_flat = d["x_log"].reshape(C, n_sp).astype(np.uint8)
    A = np.concatenate([x_flat,
                        np.full((C, n_sp), d["xzp"], dtype=np.uint8)],
                       axis=1).astype(np.uint8)
    A_planes = A.reshape(1, n_pix, Ck)
    Bw = np.concatenate([np.ones((n_sp, OC), dtype=np.int8),
                         -np.ones((n_sp, OC), dtype=np.int8)], axis=0)
    assert Bw.shape == (Ck, OC)
    A_bytes = EO.pack_a(spec, A_planes)
    B_bytes = EO.pack_b(spec, [Bw], None, n_blocks)
    n_pad = n_pix - C
    if n_pad:
        raise AssertionError("unexpected padded channels %d" % n_pad)

    # r32 = f32(xs / (N*ys)); one scalar per-tensor for all 1280 channels
    r32 = F(float(d["xs"]) / (float(n_sp) * float(d["ys"])))
    r32_block = np.full((n_blocks, TILE), r32, dtype=F)
    yzp_bits = K.f32_bits(float(d["yzp"]))

    files: Dict[str, bytes] = {}
    bufs: List[List[Any]] = []
    nodes: List[Dict[str, Any]] = []
    edges: List[tuple] = []

    def add_buf(name, size, init, data=None):
        bufs.append([name, int(size), init])
        if data is not None:
            files[name] = bytes(data)

    def push_node(nid, elf, kernel, args, extra, in_name, out):
        nodes.append(dict(id=nid, elf=elf, kernel=kernel, args=args,
                          extra=extra, in_name=in_name, out=out))

    # ---- node 0: exactconv (20 blocks, A u8 x B s8 -> p f32) ----
    tma = EO.tma_arg_strings(spec, n_pix)
    a_nm, b_nm, p_nm = "a_x", "b_w", "p_f32"
    add_buf(a_nm, len(A_bytes), "in", A_bytes)
    add_buf(b_nm, len(B_bytes), "in", B_bytes)
    add_buf(p_nm, g["C"]["buf_bytes"], "zero")
    args = [tma[0].replace("tma:A:", "tma:%s:" % a_nm, 1),
            tma[1].replace("tma:B:", "tma:%s:" % b_nm, 1),
            tma[2].replace("tma:C:", "tma:%s:" % p_nm, 1)]
    args_s = " ".join(args + ["arg=u32:0", "arg=u32:0", "arg=u32:0"])
    push_node("n0_qgap_ec", IP.EXACTCONV_ELF, EO.kernel_name(spec), args_s,
              "block=512 dispatch=%d traversal=0 shared=0x20000" % n_blocks,
              "qgap", p_nm)
    n_ec = "n0_qgap_ec"

    # ---- node 1: merge (s32_rne(f32(p)) + zero s32 -> t s32) ----
    z_nm, t_nm = "z_s32", "t_s32"
    add_buf(z_nm, n_blocks * TILE * 4, "zero")
    add_buf(t_nm, n_blocks * TILE * 4, "zero")
    args = " ".join([
        IP._tma_1d(p_nm, 3, n_blocks, 0),
        IP._tma_1d(z_nm, 3, n_blocks, 1),
        IP._tma_1d(t_nm, 3, n_blocks, 2),
        "arg=u32:0", "arg=u32:0", "arg=u32:0",
    ])
    push_node("n1_qgap_merge", IP.INT8_KERNELS_ELF, K.MERGE_NAME, args,
              "block=512 dispatch=%d traversal=0 shared=0x20000" % n_blocks,
              p_nm, t_nm)
    edges.append((n_ec, "n1_qgap_merge"))

    # ---- node 2: dd requant (s32 t * r32 + yzp -> dup u8) ----
    r_nm, yd_nm = "r32_p", "y_dup"
    add_buf(r_nm, n_blocks * TILE * 4, "in",
            r32_block.astype("<f4").tobytes())
    add_buf(yd_nm, n_blocks * TILE, "zero")
    args = " ".join([
        IP._tma_1d(t_nm, 3, n_blocks, 0),
        IP._tma_1d(r_nm, 3, n_blocks, 1),
        IP._tma_1d(yd_nm, 1, n_blocks, 2),
        "arg=u32:%d" % yzp_bits, "arg=u32:0", "arg=u32:0",
    ])
    push_node("n2_qgap_dd", IP.INT8_KERNELS_ELF, K.DD_NAME, args,
              "block=512 dispatch=%d traversal=0 shared=0x20000" % n_blocks,
              t_nm, yd_nm)
    edges.append(("n1_qgap_merge", "n2_qgap_dd"))

    # ---- node 3: copy2d trim every 8th byte (1280 rows) ----
    y_nm = "y_out"
    add_buf(y_nm, C, "out")
    rows = C
    src_tma = "8,%d,1:8,%d,1,1:1,1,1,1" % (rows, rows)
    dst_tma = "1,%d,1:1,%d,1,1:1,1,1,1" % (rows, rows)
    args = " ".join([
        "arg=tma:%s:1:0:%s" % (yd_nm, src_tma),
        "arg=tma:%s:1:1:%s" % (yd_nm, src_tma),
        "arg=tma:%s:1:2:%s" % (y_nm, dst_tma),
        "arg=u32:0", "arg=u32:0", "arg=u32:0",
    ])
    push_node("n3_qgap_trim", COPY_ELF, COPY_KERNEL, args,
              "block=512 dispatch=%d traversal=0 shared=0x20000" % rows,
              yd_nm, y_nm)
    edges.append(("n2_qgap_dd", "n3_qgap_trim"))

    # ---------------- host simulation ----------------
    # exactconv reference -> p (n_pix, OC), exact f32 integers
    pf = EO.reference_exact(spec, A_planes, [Bw]).astype(F)
    S_expect = x_flat.astype(np.int64).sum(axis=1) - n_sp * d["xzp"]
    p_bits = pf.reshape(n_blocks, TILE).view(np.uint32)
    mregs = K.simulate(K.merge_prog(), p_bits,
                       np.zeros((n_blocks, TILE), dtype=np.uint32))
    tot_bits = mregs[1].copy()
    tot_i32 = tot_bits.view(np.int32).reshape(n_pix, OC)
    tot_dup_bad = int((tot_i32 != S_expect[:, None].astype(np.int32)).sum())
    r0_bad = int((tot_i32[:, 0] != S_expect.astype(np.int32)).sum())
    dregs = K.simulate(K.dd_requant_prog(), tot_bits,
                       r32_block.view(np.uint32), yzp_f32=float(d["yzp"]))
    y_dup = (dregs[10] & 0xFF).astype(np.uint8).reshape(n_pix, OC)
    dup_consistent = int((y_dup != y_dup[:, :1]).sum())
    y_out = y_dup[:, 0].copy()
    gold_bad = int((y_out != d["gold"]).sum())
    # sanity: exactconv partials must be exact integers (S[c]) in f32
    pf_int_bad = int((pf != S_expect[:, None].astype(F)).sum())

    lines = ["# xmnpu QGAP off-line slice plan (%s; exactconv->merge->dd->copy2d)" % tag]
    for name, size, init in bufs:
        lines.append("buf %s %d %s" % (name, size, init))
    for nd in nodes:
        lines.append("node %s %s %s %s %s" % (nd["id"], nd["elf"], nd["kernel"],
                                              nd["args"], nd["extra"]))
    for a, b in edges:
        lines.append("edge %s %s" % (a, b))
    plan_text = "\n".join(lines) + "\n"

    return dict(tag=tag, plan=plan_text, files=files, bufs=bufs,
                out_paths=[y_nm], out=y_out, gold=d["gold"],
                gold_bad=gold_bad, pc_bad=pf_int_bad, tot_bad=tot_dup_bad,
                r0_bad=r0_bad, dup_inconsistent=dup_consistent,
                nodes=len(nodes),
                node_breakdown=dict(exact=1, merge=1, dd=1, trim=1),
                gold_sha=hashlib.sha256(d["gold"].tobytes()).hexdigest(),
                out_sha=hashlib.sha256(y_out.tobytes()).hexdigest(),
                spec=dict(C=C, Ck=Ck, OC=OC, R=R, n_blocks=n_blocks,
                          n_pix=n_pix, r32=float(r32),
                          xzp=d["xzp"], yzp=float(d["yzp"]),
                          xs=float(d["xs"]), ys=float(d["ys"]),
                          n_sp=n_sp),
                bytes_in=sum(len(v) for v in files.values()),
                const_bytes_bw=len(B_bytes), const_bytes_r32=len(r32_block.tobytes()),
                zero_bytes=n_blocks * TILE * 4)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="")
    ap.add_argument("--plan-out", default="")
    args = ap.parse_args()
    r = build_slice("mobile")
    drop = ("plan", "files", "out", "gold")
    summary = {k: v for k, v in r.items() if k not in drop}
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if args.json:
        Path(args.json).write_text(json.dumps(
            {k: v for k, v in r.items() if k not in ("files", "out", "gold")},
            indent=2,
            ensure_ascii=False), encoding="utf-8")
    if args.plan_out:
        Path(args.plan_out).write_text(r["plan"], encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
