#!/usr/bin/env python3
"""Static f16 GEMM/MatMul node / plan-byte / MAC budget tool (host-only).

Scope: the stock 1x1-conv lowering of rank-2 f16 MatMul/Gemm
(``xmnpu_lowering._lower_gemm`` / ``xmnpu_convgen.lower_gemm(rows=True)`` and
``gemm_f16``), static shape (M, K, N), no TMA loop, no new kernel/ELF.

Two views per shape:

* **estimate** (no model build): ``xmnpu_convgen.estimate_conv_f16`` with the
  lowering's physical layout (H=M, W=1, C=K, OC=N, KH=KW=1, OC_pad=align16(N))
  reports the OC/row chunk plan, an IR-node estimate (``plan_nodes_est``),
  padded weight bytes, scratch bytes and true vs executable MACs.
  The lowering forces ``OC_pad = align16(N)`` (physical row width), so the
  budget models the lowering path; standalone ``gemm_f16`` may use a smaller
  ``oc_pad(N)`` for N<=8 (see ``xmnpu_convgen.gemm_f16_limits``).
* **measure** (optional, ``--measure`` default on): builds a minimal MatMul
  ONNX model (A input ``[M,K]``, const B ``rng(seed)`` ``[K,N]``), runs
  import -> ``lower_graph(precision="f16")`` -> ``compile_graph`` and reads
  the actual IR node count, compiled plan node count, plan text bytes
  (UTF-8) and weight-init bytes.  No interpreter/device is involved.

The numeric estimate is deliberately a *budget/bound*: ``ir_nodes_est`` is
the convgen guard estimate (conservative, >= actual IR nodes in the default
table), while plan nodes/bytes are measured exactly from the generated plan
(plan bytes depend on the compiled sub-buffer/edge expansion and are not
predicted analytically here).

Examples::

  tools/mlvenv/bin/python tools/xmnpu_p2_gemm_budget.py --table
  tools/mlvenv/bin/python tools/xmnpu_p2_gemm_budget.py --shape 8 1024 256 --json
  tools/mlvenv/bin/python tools/xmnpu_p2_gemm_budget.py --table \\
      --out notes/xmnpu-p2-gemm-budget-report.md
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import xmnpu_convgen as CG  # noqa: E402

STOCK_SMEM_LIMIT = 0x80000

# Fixed typical shapes (static, M>1 rows and/or large K/N for OC chunking;
# the last two are expected to be diagnosed, not lowered).
#   (M, K, N, comment)
DEFAULT_SHAPES = [
    (1, 16, 4, "tiny M=1 stock conv"),
    (4, 64, 32, "small M>1 stock conv"),
    (8, 1024, 256, "M>1 overflow: row bands + OC chunking"),
    (32, 512, 512, "M>1 rows + OC chunking"),
    (64, 1024, 1000, "M>1 rows + OC chunking (non-multiple N)"),
    (128, 1280, 1000, "M>>1 rows + OC chunking"),
    (4, 4096, 64, "K-heavy, OC chunking to 16/32"),
    (2, 8000, 16, "near K limit (N>=9, 16-channel OC chunk)"),
    (2, 10000, 3, "K>limit for N<=8: diagnosed (lowering OC_pad=16)"),
    (2, 8192, 16, "K one step past the N>=9 limit: diagnosed"),
]


def _align16(n: int) -> int:
    return CG.align16(int(n))


def stock_conv_fits(M: int, K: int, N: int) -> bool:
    """Mirror Lowerer._stock_conv_fits for a GEMM mapped to H=M,W=1,C=Cp.

    xmnpu_lowering.py `_emit_stock_conv` is called with
    (H=M, W=1, Cp=align16(K), OCp=align16(N), KH=KW=1, pad=0); stock conv
    needs Cp%16==0 and OCp%16==0 (both hold) and p5+p6+p7 < 0x80000:
    p5 = M*Cp*align16(1)*2, p6 = M*align(OCp*2,512), p7 = OCp*Cp*2.
    """
    M, K, N = int(M), int(K), int(N)
    if M <= 0 or K <= 0 or N <= 0:
        return False
    Cp, OCp = _align16(K), _align16(N)
    p5 = M * Cp * 16 * 2
    p6 = M * ((OCp * 2 + 511) // 512) * 512
    p7 = OCp * Cp * 2
    return p5 + p6 + p7 < STOCK_SMEM_LIMIT


def _policy_label(policy: str) -> str:
    return policy


def estimate_shape(M: int, K: int, N: int,
                   oc_chunk_policy: str = "balanced") -> dict:
    """Pre-build budget estimate for GEMM [M,K] x [K,N] (lowering layout)."""
    M, K, N = int(M), int(K), int(N)
    out = {
        "shape": [M, K, N],
        "oc_chunk_policy": oc_chunk_policy,
        "stock_conv_smem_fits": stock_conv_fits(M, K, N),
        "ok": False,
    }
    try:
        g = CG.estimate_conv_f16(
            M, 1, K, N, 1, 1, stride=1, dilation=1, pads=0, group=1,
            OC_pad=_align16(N), oc_chunk_policy=oc_chunk_policy)
    except CG.ConvGenError as exc:
        out["error"] = "%s" % (exc,)
        out["diagnostic"] = (
            "GEMM [M=%d,K=%d,N=%d] (lowering layout OC_pad=%d, C_pad=%d) not "
            "representable by the stock 1x1-conv smem budget: %s"
            % (M, K, N, _align16(N), _align16(K), exc))
        return out
    oc_chunks = g["oc_chunks"]
    fits = stock_conv_fits(M, K, N)
    out.update({
        "ok": True,
        "stock_conv_path": fits,
        "C_pad": g["C_pad"],
        "OC_pad": g["OC_pad"],
        "width_pad": g.get("width_pad"),
        "oc_chunk_policy_applied": g.get("oc_chunk_policy"),
        "n_oc_chunks": g["n_oc_chunks"],
        "oc_chunk_widths": [c["oc_pad"] for c in oc_chunks],
        "n_row_chunks": g["n_chunks"],
        "n_conv_nodes": g["n_chunks"],
        "n_row_bands_per_oc_chunk": [c["n_row_chunks"] for c in oc_chunks],
        # Stock-conv path (single conv node, weight embedded in the node) is
        # what the lowering actually emits when `_stock_conv_fits` holds;
        # otherwise the convgen chunk plan (row/OC chunks + copies) applies.
        "ir_nodes_est": 1 if fits else g["plan_nodes_est"],
        "convgen_ir_nodes_est": g["plan_nodes_est"],
        "stock_conv_weight_embedded": fits,
        "max_chunk_p5p6p7": g["max_chunk_p5p6p7"],
        "max_weight_chunk_bytes": g["max_weight_chunk_bytes"],
        "weight_bytes": g["weight_bytes"],
        "weight_pack_bytes": g["weight_pack_bytes"],
        "scratch_bytes": g["scratch_bytes"],
        "scratch_bufs": g["scratch_bufs"],
        "output_bytes": g["output_bytes"],
        "true_macs": g["true_macs"],
        "exec_macs": g["exec_macs"],
        "expansion_ratio": g["expansion_ratio"],
    })
    return out


def measure_shape(M: int, K: int, N: int,
                  oc_chunk_policy: str = "balanced", seed: int = 0) -> dict:
    """Lower + compile a minimal MatMul ONNX model; report actual plan stats."""
    M, K, N = int(M), int(K), int(N)
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    import xmnpu_graph_compiler as GC
    import xmnpu_lowering as L
    from xmnpu_ir import XmnpuError
    from xmnpu_onnx_importer import import_onnx

    rng = np.random.default_rng(seed)
    W = rng.uniform(-0.5, 0.5, size=(K, N)).astype(np.float32)
    node = helper.make_node("MatMul", ["a", "w"], ["y"])
    graph = helper.make_graph(
        [node], "gemm_budget",
        [helper.make_tensor_value_info("a", TensorProto.FLOAT, [M, K])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [M, N])],
        [numpy_helper.from_array(W, name="w")])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    os.makedirs(os.path.join(tempfile.gettempdir(), "xmnpu_p2_gemm_budget"),
                exist_ok=True)
    fd, path = tempfile.mkstemp(suffix=".onnx", prefix="gemm_budget_",
                                dir=os.path.join(tempfile.gettempdir(),
                                                 "xmnpu_p2_gemm_budget"))
    os.close(fd)
    try:
        onnx.save(model, path)
        g = import_onnx(path, fold_constants=True, verify=True)
        res = L.lower_graph(g, precision="f16")
        ir = res.legacy_ir
        comp = GC.compile_graph(ir)
        plan = comp["plan"]
        weight_init_bytes = sum(int(it["bytes"]) for it in ir["inputs"]
                                if str(it.get("init", "")).startswith("hex:"))
        # Stock conv embeds the aligned weight as `w_hex` inside the conv node.
        weight_embedded_bytes = sum(len(str(nd["w_hex"])) // 2
                                    for nd in ir["nodes"] if "w_hex" in nd)
        out = {
            "ok": True,
            "ir_nodes_actual": len(ir["nodes"]),
            "plan_nodes_actual": len(comp["nodes"]),
            "plan_bytes": len(plan.encode("utf-8")),
            "ir_inputs": len(ir["inputs"]),
            "ir_input_bytes": sum(int(it["bytes"]) for it in ir["inputs"]),
            "weight_init_bytes": weight_init_bytes,
            "weight_embedded_bytes": weight_embedded_bytes,
            "weight_total_bytes": weight_init_bytes + weight_embedded_bytes,
            "plan_bufs_bytes": (
                sum(int(v.get("size", 0)) for v in comp["bufs"].values())
                if isinstance(comp.get("bufs"), dict) else None),
            "stats": {k: int(res.stats.get(k, 0)) for k in (
                "gemm_fused_conv", "conv_stock", "conv_convgen",
                "conv_row_split", "conv_width_pad")},
            "convgen_notes": [n for n in res.notes if "convgen" in n],
        }
    except XmnpuError as exc:
        out = {
            "ok": False,
            "error_code": getattr(exc, "code", ""),
            "error": str(exc),
        }
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass
    return out


def budget_row(M: int, K: int, N: int, *,
               oc_chunk_policy: str = "balanced", seed: int = 0,
               measure: bool = True, note: str = "") -> dict:
    row = {
        "shape": [int(M), int(K), int(N)],
        "note": note,
        "estimate": estimate_shape(M, K, N, oc_chunk_policy),
    }
    if measure:
        row["measured"] = measure_shape(M, K, N, oc_chunk_policy, seed)
    # Cross-check flags (estimate vs actual).
    e, m = row["estimate"], row.get("measured") or {}
    if e.get("ok") and m.get("ok"):
        row["check"] = {
            "ir_nodes_est_ge_actual": e["ir_nodes_est"] >= m["ir_nodes_actual"],
            "ir_nodes_delta": m["ir_nodes_actual"] - e["ir_nodes_est"],
            "weight_bytes_match": e["weight_bytes"] == m.get("weight_total_bytes"),
            "used_stock_conv": m["stats"].get("conv_stock", 0) > 0,
        }
    elif (not e.get("ok")) and (not m.get("ok")):
        row["check"] = {"both_rejected": True}
    else:
        row["check"] = {"consistent": False,
                        "reason": "estimate/measure mismatch (one ok, one not)"}
    return row


def _fmt_int(v) -> str:
    if v is None:
        return "-"
    return str(v)


def rows_to_markdown(rows, title="静态 f16 GEMM/MatMul 预算报告") -> str:
    lines = []
    lines.append("# %s" % title)
    lines.append("")
    lines.append("估算 = `xmnpu_convgen.estimate_conv_f16(H=M,W=1,C=K,OC=N,"
                 "KH=KW=1,OC_pad=align16(N))`（lowering 物理布局，无模型构建）；"
                 "实测 = MatMul ONNX → `lower_graph(precision=\"f16\")` → "
                 "`compile_graph`（主机离线，无设备/无解释执行）。")
    lines.append("")
    lines.append("| M,K,N | policy | path | OC chunks (widths) | row bands | conv nodes | "
                 "IR nodes est/act | plan nodes | plan bytes | weight B est/act | "
                 "scratch B | true MACs | exec MACs | expansion |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        M, K, N = r["shape"]
        e = r["estimate"]
        m = r.get("measured") or {}
        pol = e.get("oc_chunk_policy", "-")
        if e.get("ok"):
            path = "stock conv" if e["stock_conv_smem_fits"] else "convgen row/OC"
            oc = "%d (%s)" % (e["n_oc_chunks"], ",".join(str(w) for w in e["oc_chunk_widths"]))
            rb = _fmt_int(e["n_row_chunks"])
            cn = _fmt_int(e["n_conv_nodes"])
            irn = "%s/%s" % (e["ir_nodes_est"], _fmt_int(m.get("ir_nodes_actual")))
            pn = _fmt_int(m.get("plan_nodes_actual"))
            pb = _fmt_int(m.get("plan_bytes"))
            wb = "%d/%s%s" % (e["weight_bytes"], _fmt_int(m.get("weight_total_bytes")),
                              "*" if m.get("weight_embedded_bytes") else "")
            sc = _fmt_int(e["scratch_bytes"])
            tm = _fmt_int(e["true_macs"])
            em = _fmt_int(e["exec_macs"])
            ex = "%.1f" % e["expansion_ratio"]
        else:
            path = "REJECTED"
            oc = rb = cn = irn = pn = pb = wb = sc = tm = em = ex = "-"
        lines.append("| %d,%d,%d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |"
                     % (M, K, N, pol, path, oc, rb, cn, irn, pn, pb, wb, sc, tm, em, ex))
    lines.append("")
    lines.append("说明：IR nodes est = stock conv 路径为单 conv 节点（1），"
                 "convgen row/OC 路径为 `plan_nodes_est`（保守上界，实测 IR 节点数 ≤ est）；"
                 "plan nodes/plan bytes 由编译后的 plan 精确计数（plan bytes = plan 文本 UTF-8 字节数，"
                 "`xmnpu_compile.py` 同口径）；weight B = convgen 估计的 padded 权重字节 vs 实际权重字节"
                 "（IR `hex:` 常数输入字节 + conv 节点内嵌 `w_hex` 字节；`*` 表示权重内嵌在 stock conv "
                 "节点中）；scratch B 为 convgen 估计；MAC 为逻辑 true M*K*N 与可执行 "
                 "exec = M*16*C_pad*OC_pad（宽度 1→16 填充导致约 16× 膨胀）。"
                 "路径 = stock conv（`_stock_conv_fits` 成立，单 conv 节点）或 convgen row/OC 分块。")
    rej = [r for r in rows if not r["estimate"].get("ok")]
    if rej:
        lines.append("")
        lines.append("## 诊断（未支持形状，清晰报错）")
        lines.append("")
        for r in rej:
            M, K, N = r["shape"]
            lines.append("- **M=%d,K=%d,N=%d**: `%s`" % (M, K, N,
                                                         r["estimate"].get("diagnostic", "")))
    lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--shape", nargs=3, type=int, action="append", metavar=("M", "K", "N"),
                    help="shape to budget (repeatable)")
    ap.add_argument("--table", action="store_true", help="use the fixed typical shape table")
    ap.add_argument("--policy", choices=list(CG._OC_CHUNK_POLICIES), default="balanced",
                    help="OC chunk policy for the convgen overflow path (default balanced)")
    ap.add_argument("--seed", type=int, default=0, help="measure-mode weight seed")
    ap.add_argument("--no-measure", action="store_true",
                    help="estimate only (no ONNX model / plan build)")
    ap.add_argument("--json", action="store_true", help="print JSON instead of markdown")
    ap.add_argument("--out", default=None, help="write markdown report to PATH")
    args = ap.parse_args(argv)

    shapes = []
    if args.table or not args.shape:
        shapes.extend(DEFAULT_SHAPES)
    if args.shape:
        for s in args.shape:
            shapes.append((int(s[0]), int(s[1]), int(s[2]), ""))

    rows = []
    for M, K, N, note in shapes:
        row = budget_row(M, K, N, oc_chunk_policy=args.policy, seed=args.seed,
                         measure=not args.no_measure, note=note)
        rows.append(row)

    if args.json:
        print(json.dumps(rows, indent=2, sort_keys=True))
    else:
        md = rows_to_markdown(rows)
        print(md)
        if args.out:
            os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
            with open(args.out, "w", encoding="utf-8") as fh:
                fh.write(md)
            print("wrote %s" % args.out, file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
