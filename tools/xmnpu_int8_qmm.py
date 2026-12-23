#!/usr/bin/env python3
"""Offline QLinearMatMul (int8) slice prototype on existing int8 primitives.

Builds a complete plan for the final QLinearMatMul layer of MobileNetV2-int8
and ShuffleNetV2-int8 using only already-planned kernels:

    exactconv_int8_kernel (u8 x s8 -> f32 partial, EO.ExactConvSpec, phases=1)
    Int8MergeS32Kernel    (s32_rne(f32 partial) + s32 accumulator)
    Int8DdRequantU8Kernel (s32 total + r32 + yzp -> u8, DD exact)

Per OC chunk (OC in 512,256,128,64,32,8; K chunk c = 16,32,64,128,256,128):
  nk exactconv nodes produce partial rows (R = 512/OC, n_blocks = 1)
  nk merge nodes: first converts partial_0 f32 -> s32 with zero base, then
  each remaining partial is added as s32_rne(f32(partial)) + acc (int32 wrap)
  one dd node requantises the 512-element row; the output row is the first
  OC bytes.  The six chunk outputs are stitched host-side for this slice
  prototype; trim copy2d nodes are added when the slice joins GC/IR output.

Everything runs host-only (numpy + instruction-level kernel simulators).  No
device, no GC edits, no artifact writes.

Run: tools/mlvenv/bin/python tools/xmnpu_int8_qmm.py [--json FILE]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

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


def load_qmm(tag: str) -> Dict[str, Any]:
    """Load one model's QLinearMatMul node, golden input row, weights, r32."""
    ir, feed, _ = D.load_model_ir(tag)
    consts = D.const_env_from_ir(ir)
    env = D.golden_forward(ir, feed)
    nd = next(n for n in ir["nodes"] if n["op"] == "qlinear_matmul_u8")
    ins = nd["in"]
    a_name, xs_name, xzp_name, w_name, ws_name, wzp_name, ys_name, yzp_name = ins
    a_meta = ir["buffers"][a_name]
    Kdim = int(np.prod(a_meta["shape"]))
    x_row = np.asarray(env[a_name], dtype=np.uint8).reshape(Kdim).copy()
    w = np.asarray(consts[w_name]).reshape(Kdim, -1).astype(np.int8)
    OC = int(w.shape[1])
    xzp = int(np.asarray(consts[xzp_name]).reshape(-1)[0])
    wzp_arr = np.asarray(consts[wzp_name]).reshape(-1)
    if xzp != 0 or np.any(wzp_arr != 0):
        raise ValueError("QMM slice prototype expects xzp=wzp=0, got xzp=%d wzp=%r"
                         % (xzp, wzp_arr[:4]))
    xs = F(np.asarray(consts[xs_name]).reshape(-1)[0])
    ys = F(np.asarray(consts[ys_name]).reshape(-1)[0])
    ws = np.asarray(consts[ws_name], dtype=F).reshape(-1)
    r32 = (xs * ws / ys).astype(F)
    if r32.size == 1:
        r32 = np.full(OC, F(r32.reshape(-1)[0]), dtype=F)
    yzp = int(np.asarray(consts[yzp_name]).reshape(-1)[0])
    gold = np.asarray(env[nd["out"]], dtype=np.uint8).reshape(OC).copy()
    return dict(tag=tag, ir=ir, node=nd, out_name=nd["out"], K=Kdim, OC=OC,
                x_row=x_row, w=w, r32=r32, yzp=yzp, gold=gold,
                ws_kind=("per_oc" if np.asarray(consts[ws_name]).size > 1 else "scalar"))


def _spec(c: int, oc: int, w_mode: str) -> Any:
    spec = EO.ExactConvSpec(in_kind="u8", w_kind="s8", out_kind="f32",
                            C=int(c), OC=int(oc), phases=1, phase_base=0,
                            bias=False, post_scale=None, w_scale=1.0,
                            weight_mode=w_mode).norm()
    EO.validate_spec(spec)
    return spec


def build_slice(tag: str, w_mode: str = "replicated") -> Dict[str, Any]:
    """Build QMM slice: plan text, input files, exact/merge/dd simulation."""
    if w_mode != "replicated":
        raise ValueError("slice prototype uses replicated B only (broadcast unverified)")
    d = load_qmm(tag)
    x = d["x_row"]; w = d["w"]; r32 = d["r32"]; yzp = d["yzp"]
    Kdim, OC = d["K"], d["OC"]
    chunks = S.qmm_chunks(Kdim, OC)
    files: Dict[str, bytes] = {}
    bufs: List[Tuple[str, int, str]] = []
    nodes: List[Dict[str, str]] = []
    edges: List[Tuple[str, str]] = []
    files_z = None

    def add_buf(name: str, size: int, init: str, data: bytes | None = None):
        bufs.append((name, int(size), init))
        if data is not None:
            files[name] = data

    add_buf("z_s32", TILE * 4, "zero", np.zeros(TILE, dtype="<i4").tobytes())

    out_chunks: List[Tuple[int, int, np.ndarray]] = []  # (o0, oc, bytes[R,oc])
    out_expected: Dict[str, bytes] = {}
    sim_merge_bad = 0
    sim_dd_bad = 0
    sim_total_bad = 0
    node_ids: List[str] = []

    def push_node(nid, elf, kernel, args, nb=1):
        nodes.append(dict(id=nid, elf=elf, kernel=kernel, args=args,
                          extra="block=512 dispatch=%d traversal=0 shared=0x20000" % nb))
        node_ids.append(nid)

    o0 = 0
    for ci, ch in enumerate(chunks):
        oc, c, R, nk = ch["oc"], ch["c"], ch["R"], ch["nk"]
        assert o0 + oc <= OC, (o0, oc, OC)
        spec = _spec(c, oc, w_mode)
        tma = EO.tma_arg_strings(spec, R)
        assert len(tma) == 3
        exact_ids: List[str] = []
        p_f32: List[np.ndarray] = []
        for j in range(nk):
            k0 = j * c; k1 = k0 + c
            A = np.zeros((R, c), dtype=np.uint8)
            A[0, :] = x[k0:k1]
            Wc = np.ascontiguousarray(w[k0:k1, o0:o0 + oc], dtype=np.int8)
            assert Wc.shape == (c, oc)
            A_bytes = EO.pack_a(spec, A[None, :, :])
            B_bytes = EO.pack_b(spec, [Wc], None, 1)
            p = EO.reference_exact(spec, A[None, :, :], [Wc], None).astype(np.float32)
            pint = A.astype(np.int64) @ Wc.astype(np.int64)
            if p.shape != (R, oc) or not np.array_equal(
                    p.reshape(-1).astype(np.float64), pint.reshape(-1).astype(np.float64)):
                raise AssertionError("EO.reference_exact mismatch chunk %d/%d" % (ci, j))
            p_f32.append(p.reshape(-1).copy())
            a_nm = "a_q%d_%d" % (ci, j)
            b_nm = "b_q%d_%d" % (ci, j)
            p_nm = "p_q%d_%d" % (ci, j)
            add_buf(a_nm, A_bytes.__len__(), "in", bytes(A_bytes))
            add_buf(b_nm, len(B_bytes), "in", bytes(B_bytes))
            add_buf(p_nm, TILE * 4, "zero")
            args = [t.format() if callable(t) else str(t) for t in tma]
            args = [args[0].replace("tma:A:", "tma:%s:" % a_nm, 1),
                    args[1].replace("tma:B:", "tma:%s:" % b_nm, 1),
                    args[2].replace("tma:C:", "tma:%s:" % p_nm, 1)]
            args_s = " ".join(args + ["arg=u32:0", "arg=u32:0", "arg=u32:0"])
            nid = "n%d_ec_q%d_%d" % (len(nodes), ci, j)
            push_node(nid, IP.EXACTCONV_ELF, EO.kernel_name(spec), args_s)
            exact_ids.append(nid)
            if len(node_ids) >= 2:
                edges.append((node_ids[-2], nid))

        # merge chain: m_j = s32_rne(f32(p_j)) + (j==0 ? 0 : m_{j-1})
        prev_tot_bits = None
        prev_m = "z_s32"
        for j in range(nk):
            p_nm = "p_q%d_%d" % (ci, j)
            m_nm = "m_q%d_%d" % (ci, j)
            add_buf(m_nm, TILE * 4, "zero")
            args = " ".join([
                IP._tma_1d(p_nm, 3, 1, 0),
                IP._tma_1d(prev_m, 3, 1, 1),
                IP._tma_1d(m_nm, 3, 1, 2),
                "arg=u32:0", "arg=u32:0", "arg=u32:0",
            ])
            nid = "n%d_merge_q%d_%d" % (len(nodes), ci, j)
            push_node(nid, IP.INT8_KERNELS_ELF, K.MERGE_NAME, args)
            edges.append((node_ids[-2], nid))
            # simulate merge kernel on this step
            p_bits = p_f32[j].view(np.uint32).reshape(1, TILE)
            if j == 0:
                b_bits = np.zeros((1, TILE), dtype=np.uint32)
            else:
                b_bits = prev_tot_bits
            regs = K.simulate(K.merge_prog(), p_bits, b_bits)
            tot_bits = regs[1].copy()
            prev_tot_bits = tot_bits
            prev_m = m_nm
        # dd requant
        r_nm = "r_q%d" % ci
        y_nm = "y_q%d" % ci
        r_row = np.tile(r32[o0:o0 + oc].astype(F), R)
        add_buf(r_nm, TILE * 4, "in", r_row.astype("<f4").tobytes())
        add_buf(y_nm, TILE, "out")
        args = " ".join([
            IP._tma_1d(prev_m, 3, 1, 0),
            IP._tma_1d(r_nm, 3, 1, 1),
            IP._tma_1d(y_nm, 1, 1, 2),
            "arg=u32:%d" % K.f32_bits(float(yzp)),
            "arg=u32:0", "arg=u32:0",
        ])
        nid = "n%d_dd_q%d" % (len(nodes), ci)
        push_node(nid, IP.INT8_KERNELS_ELF, K.DD_NAME, args)
        edges.append((node_ids[-2], nid))
        dd_regs = K.simulate(K.dd_requant_prog(), prev_tot_bits.reshape(1, TILE),
                             np.broadcast_to(r_row.astype(F).view(np.uint32),
                                             (1, TILE)), yzp_f32=float(yzp))
        y512 = (dd_regs[10] & 0xFF).astype(np.uint8).reshape(512)
        out_expected[y_nm] = bytes(y512.tobytes())
        row = y512[:oc].copy()
        out_chunks.append((o0, oc, row))
        # exact merge checks
        p_int = [np.asarray(p, dtype=np.float64).astype(np.int64)
                 .reshape(-1) for p in p_f32]
        tot_int = np.zeros(TILE, dtype=np.int64)
        for p in p_int:
            tot_int = (tot_int + p) & 0xFFFFFFFF
        tot_int = np.where(tot_int >= (1 << 31), tot_int - (1 << 32), tot_int).astype(np.int32)
        sim_total_bad += int((prev_tot_bits.reshape(TILE).view(np.int32) != tot_int).sum())
        ex64, _ = D.exact64_requant(tot_int.reshape(R, oc), r32[o0:o0 + oc], yzp, "u8")
        sim_dd_bad += int((y512.reshape(R, oc) != ex64).sum())

        assert len(exact_ids) == nk
        o0 += oc

    out_row = np.concatenate([row for _, _, row in out_chunks])
    if out_row.size != OC:
        raise AssertionError("stitched size %d != OC %d" % (out_row.size, OC))
    gold_bad = int((out_row != d["gold"]).sum())
    # exact64 check of full matrix via numpy int32 matmul (for cross-check)
    a32 = x.astype(np.int32) - 0
    b32 = w.astype(np.int32)
    Cmat = np.matmul(a32.astype(np.int32).reshape(1, Kdim), b32)
    ex_full, _ = D.exact64_requant(Cmat.astype(np.int32), r32, yzp, "u8")
    ex_full_bad = int((out_row != ex_full.reshape(OC)).sum())

    lines = ["# xmnpu QMM off-line slice plan (%s; exactconv->merge->dd, host-verified)" % tag]
    for name, size, init in bufs:
        lines.append("buf %s %d %s" % (name, size, init))
    for nd in nodes:
        lines.append("node %s %s %s %s %s" % (nd["id"], nd["elf"], nd["kernel"],
                                              nd["args"], nd["extra"]))
    for a, b in edges:
        lines.append("edge %s %s" % (a, b))
    plan_text = "\n".join(lines) + "\n"

    out_paths = ["y_q%d" % ci for ci in range(len(chunks))]
    return dict(tag=tag, plan=plan_text, files=files, bufs=bufs,
                out_paths=out_paths, out_chunks=out_chunks,
                out_row=out_row, gold_bad=gold_bad, exact64_bad=ex_full_bad,
                sim_total_bad=sim_total_bad, sim_dd_bad=sim_dd_bad,
                out_expected=out_expected,
                nodes=len(nodes),
                node_breakdown=dict(exact=sum(ch["nk"] for ch in chunks),
                                    merge=sum(ch["nk"] for ch in chunks),
                                    dd=len(chunks)),
                gold_sha=hashlib.sha256(d["gold"].tobytes()).hexdigest(),
                out_sha=hashlib.sha256(out_row.tobytes()).hexdigest(),
                yzp=yzp, K=Kdim, OC=OC,
                bytes_in=sum(len(v) for v in files.values()))


def run_model(tag: str) -> Dict[str, Any]:
    r = build_slice(tag)
    if r["gold_bad"] or r["exact64_bad"] or r["sim_total_bad"] or r["sim_dd_bad"]:
        raise AssertionError("%s mismatch: gold=%d exact64=%d merge=%d dd=%d"
                             % (tag, r["gold_bad"], r["exact64_bad"],
                                r["sim_total_bad"], r["sim_dd_bad"]))
    return {k: v for k, v in r.items()
            if k not in ("files", "plan", "out_row", "out_chunks", "out_expected")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None, help="write JSON summary to this path")
    ap.add_argument("--write-dir", default=None,
                    help="optional directory to materialize plan+inputs (use /tmp only)")
    args = ap.parse_args(argv)
    results = {}
    for tag in ("mobile", "shuffle"):
        r = build_slice(tag)
        if args.write_dir:
            outd = Path(args.write_dir) / tag
            outd.mkdir(parents=True, exist_ok=True)
            (outd / "plan.xkg").write_text(r["plan"])
            for name, data in r["files"].items():
                (outd / name).write_bytes(data)
        results[tag] = {k: v for k, v in r.items()
                        if k not in ("files", "plan", "out_row", "out_chunks",
                                     "out_expected")}
    print(json.dumps(results, indent=2))
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=2))
    return 0 if all(v["gold_bad"] == 0 for v in results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
