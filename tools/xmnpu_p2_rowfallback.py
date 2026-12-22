#!/usr/bin/env python3
"""P2 多行/row-param 回退：每行独立单 pass TileIR v1 节点（task-75，离线）.

背景（notes/xmnpu-p2-probes.md §4.5/§5/§6）：
  - P-L1-pack v1（两 pass、两段 sync7/sync3）**真机 FAIL**（07:05）：pass1 未生效，
    输出全为 f0。
  - P-L1-pack-v2（pass0 无中段 sync、仅末段 a20;sync7;sync3 接 stock suffix）
    **真机 FAIL**（08:32）：输出与 v1 逐字节相同（sha e5c991de..），pass1 仍未生效。
  - 单核多 pass 路线已停用（guard fail-closed，v1/v2 ELF/plan 记入设备失败）。
回退路线（本模块，lead 2026-12-22 08:38 指示“每行独立单 pass 节点”）：
  每行 1 个独立 node，单 pass（无中段 sync，无多 pass），复用已验证的
  TileIR v1 单行 pointwise 结构（TMA 3 描述符 + u32 槽 6/7，block=512
  dispatch=1,1,1 traversal=0 shared=0x20000）。几何：P-L1 原几何
  rows=4, width=256, f32 -> f32；x/y 行区间用 plan `subbuf` 别名
  （offset r*1024, size 1024）。行语义：
      row 2k   : y = (x * p6) + p7
      row 2k+1 : y = (x * p7) + p6
  与 P-L1 expected 字节相同（sha 5dd41c78..）。
  A) scalar 模式：单行内核 `expr = a*p6 + p7`（params [6,7] 运行时 u32）；
     每行 node 传不同 u32 槽（奇数行互换 p6/p7）。
  B) rowparam 模式：单行内核 `expr = a*rowparam(0) + rowparam(1)`；
     父 P 缓冲 [4,2] f32（32B），每行 8B 别名经 desc1 (fmt=3, gid=1, box=2)
     载入；说明“每行参数来自参数数组/别名”的通用形态（kW 可扩展）。
两模式均**新产出 ELF**（sha 不同），必须经 kc-guard2 复核/入册（device NOT RUN），
本模块不触设备、不改 guard/GC/elem 生产工具。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys

import numpy as np

_TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

import xmnpu_tileir as T  # noqa: E402
import xmnpu_tileir_ops as TO  # noqa: E402
import xmnpu_kernels_p2probe as KP  # noqa: E402

FALLBACK_ROWS = 4
FALLBACK_WIDTH = 256
FALLBACK_ELEM = 4
FALLBACK_BUF_BYTES = FALLBACK_ROWS * FALLBACK_WIDTH * FALLBACK_ELEM  # 4096
P6_BITS = KP.PL1_P6_BITS      # 0x3FC00000 = 1.5
P7_BITS = KP.PL1_P7_BITS      # 0xBE800000 = -0.25
MODE_SCALAR = "scalar"
MODE_ROWP = "rowparam"
MODES = (MODE_SCALAR, MODE_ROWP)

ELFS = {
    MODE_SCALAR: "row_affine_f32_w256.elf",
    MODE_ROWP: "row_param_affine_f32_w256.elf",
}
PLANS = {
    MODE_SCALAR: "pl1_row_scalar.xkg",
    MODE_ROWP: "pl1_row_param.xkg",
}
P_FILE = "pl1_row_param.p.bin"
MODULE_NAME = "row_fallback_p2.mida"


class RowFallbackError(ValueError):
    pass


def _f32_bits(bits):
    return KP.bits_to_f32(bits)


def _row_nd(mode, r, x_name, y_name, p_name, p6_val, p7_val, width=FALLBACK_WIDTH):
    """构造第 r 行 node 描述（tile_pointwise，单行，单 pass）."""
    if mode == MODE_SCALAR:
        expr = T.add(T.mul(T.ld("a"), T.param(6)), T.param(7))
        return {"op": "tile_pointwise", "in": [x_name], "out": y_name,
                "in_dtype": "f32", "out_dtype": "f32",
                "width": int(width), "rows": 1, "expr": expr,
                "p6": float(p6_val), "p7": float(p7_val)}
    if mode == MODE_ROWP:
        if p_name is None:
            raise RowFallbackError("rowparam mode requires p_name")
        expr = T.add(T.mul(T.ld("a"), T.rowparam(0)), T.rowparam(1))
        return {"op": "tile_pointwise", "in": [x_name, p_name], "out": y_name,
                "in_dtype": "f32", "out_dtype": "f32",
                "width": int(width), "rows": 1, "expr": expr}
    raise RowFallbackError("unknown mode %r" % (mode,))


def _alias_names(r):
    x_name = "x" if r == 0 else "x__r%d" % r
    y_name = "y" if r == 0 else "y__r%d" % r
    p_name = "p" if r == 0 else "p__r%d" % r
    return x_name, y_name, p_name


def build_plan(mode, rows=FALLBACK_ROWS, width=FALLBACK_WIDTH,
               p6_bits=P6_BITS, p7_bits=P7_BITS, out_dir=None, write=True):
    """生成每行独立单 pass 回退 plan/ELF；返回 meta（含 plan 文本/elf bytes/sha）."""
    if mode not in MODES:
        raise RowFallbackError("mode must be one of %s (got %r)" % (MODES, mode))
    rows = int(rows)
    width = int(width)
    if rows < 2 or rows % 2:
        raise RowFallbackError("rows must be even >= 2 (got %d)" % rows)
    if width < 1 or width > 512:
        raise RowFallbackError("width must be 1..512 (got %d)" % width)
    if width != FALLBACK_WIDTH:
        raise RowFallbackError("fallback probe is fixed at width=%d (got %d)"
                               % (FALLBACK_WIDTH, width))
    buf_bytes = rows * width * FALLBACK_ELEM
    p6 = _f32_bits(p6_bits)
    p7 = _f32_bits(p7_bits)
    elf_name = ELFS[mode]
    rid_nodes = []
    funcs = {}
    kname = None
    for r in range(rows):
        x_name, y_name, p_name = _alias_names(r)
        if mode == MODE_SCALAR:
            if r % 2 == 0:
                v6, v7 = p6, p7
            else:
                v6, v7 = p7, p6
            nd = _row_nd(mode, r, x_name, y_name, None, v6, v7, width)
        else:
            nd = _row_nd(mode, r, x_name, y_name, p_name, p6, p7, width)
        lay = TO.node_layout(nd)
        k = lay["kname"]
        if kname is None:
            kname = k
        elif kname != k:
            raise RowFallbackError("row kernels differ: %s vs %s" % (kname, k))
        funcs.setdefault(k, lay["func"])
        tns = TO.node_nodes(nd, "row%d" % r, elf_name)
        if len(tns) != 1:
            raise RowFallbackError("row node width must be <=512")
        tn = tns[0]
        rid_nodes.append((r, nd, tn))
    if len(funcs) != 1:
        raise RowFallbackError("expected one shared row kernel, got %d" % len(funcs))
    func = next(iter(funcs.values()))
    elf_bytes = T.elf_bytes_for_funcs([func], module_name=MODULE_NAME)
    elf_sha = hashlib.sha256(elf_bytes).hexdigest()
    rows_meta = []
    for r, nd, tn in rid_nodes:
        rows_meta.append({
            "row": r,
            "id": "row%d" % r,
            "kernel": tn["kernel"],
            "args": list(tn["args"]),
            "extra": tn["extra"],
            "x_name": tn["a_name"],
            "p_name": tn["p_name"],
            "out_name": tn["out"],
            "params": tn["params"],
            "cfg": {k: tn["cfg"][k] for k in
                    ("W", "R", "sa", "sb", "sc", "uses_a", "uses_b",
                     "uses_rowparam", "kW", "buf_bytes_a", "buf_bytes_c",
                     "buf_bytes_p", "dispatch")},
        })
    # plan 文本
    lines = ["# xmnpu p2 row-fallback plan (task-75; offline local-verified, device NOT RUN)",
             "# mode=%s rows=%d width=%d elf=%s kernel=%s"
             % (mode, rows, width, elf_name, kname),
             "buf x %d zero" % buf_bytes,
             "buf y %d zero" % buf_bytes]
    if mode == MODE_ROWP:
        lines.append("buf p %d zero" % (rows * 2 * 4))
    for r in range(1, rows):
        x_name, y_name, p_name = _alias_names(r)
        off = r * width * FALLBACK_ELEM
        lines.append("subbuf %s x %d %d" % (x_name, off, width * FALLBACK_ELEM))
        lines.append("subbuf %s y %d %d" % (y_name, off, width * FALLBACK_ELEM))
        if mode == MODE_ROWP:
            lines.append("subbuf %s p %d %d" % (p_name, r * 2 * 4, 2 * 4))
    for r, nd, tn in rid_nodes:
        parts = ["node", "row%d" % r, elf_name, tn["kernel"]]
        parts.extend(tn["args"])
        parts.extend(tn["extra"].split())
        lines.append(" ".join(parts))
    for r in range(rows - 1):
        lines.append("edge row%d row%d" % (r, r + 1))
    plan = "\n".join(lines) + "\n"
    # 行参数缓冲（rowparam 模式）
    p_vals = []
    for r in range(rows):
        p_vals.extend([p6, p7] if r % 2 == 0 else [p7, p6])
    p_bytes = np.asarray(p_vals, dtype="<f4").tobytes()
    if write and out_dir:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, elf_name), "wb") as fh:
            fh.write(elf_bytes)
        with open(os.path.join(out_dir, PLANS[mode]), "w") as fh:
            fh.write(plan)
        if mode == MODE_ROWP:
            with open(os.path.join(out_dir, P_FILE), "wb") as fh:
                fh.write(p_bytes)
    meta = {
        "probe": "P-L1-rows-" + mode,
        "mode": mode,
        "elf": elf_name,
        "elf_sha256": elf_sha,
        "elf_bytes_len": len(elf_bytes),
        "plan": PLANS[mode],
        "plan_sha256": hashlib.sha256(plan.encode()).hexdigest(),
        "plan_text": plan,
        "kernel": kname,
        "rows": rows,
        "width": width,
        "buf_bytes": buf_bytes,
        "dispatch": 1,
        "block": 512,
        "shared": 0x20000,
        "traversal": 0,
        "params": {"p6_bits": int(p6_bits), "p7_bits": int(p7_bits)},
        "p_bytes": p_bytes if mode == MODE_ROWP else b"",
        "p_sha256": hashlib.sha256(p_bytes).hexdigest() if mode == MODE_ROWP else "",
        "row_nodes": rows_meta,
        "elf_bytes": elf_bytes,
        "single_pass": True,
        "device_status": "NOT RUN (awaiting kc-guard2 review/SHA enrollment + lead window)",
    }
    return meta


def interpret(mode, x_bytes, p_bytes=None, rows=FALLBACK_ROWS,
              width=FALLBACK_WIDTH, p6_bits=P6_BITS, p7_bits=P7_BITS):
    """按行节点语义（TO.node_ref，即 TileIR v1 解释器）算 x → y 字节."""
    if mode not in MODES:
        raise RowFallbackError("unknown mode %r" % (mode,))
    xb = bytes(x_bytes)
    if len(xb) != rows * width * 4:
        raise RowFallbackError("x_bytes len %d != %d" % (len(xb), rows * width * 4))
    p6 = _f32_bits(p6_bits)
    p7 = _f32_bits(p7_bits)
    if mode == MODE_ROWP:
        pb = bytes(p_bytes or b"")
        if len(pb) != rows * 2 * 4:
            raise RowFallbackError("p_bytes len %d != %d" % (len(pb), rows * 2 * 4))
    out = bytearray(rows * width * 4)
    for r in range(rows):
        x_name, y_name, p_name = _alias_names(r)
        xs = xb[r * width * 4:(r + 1) * width * 4]
        if mode == MODE_SCALAR:
            v6, v7 = (p6, p7) if r % 2 == 0 else (p7, p6)
            nd = _row_nd(mode, r, x_name, y_name, None, v6, v7, width)
            bufs = {x_name: xs}
        else:
            ps = pb[r * 2 * 4:(r + 1) * 2 * 4]
            nd = _row_nd(mode, r, x_name, y_name, p_name, p6, p7, width)
            bufs = {x_name: xs, p_name: ps}
        rb = TO.node_ref(nd, lambda n: np.frombuffer(bufs[n], dtype=np.uint8))
        if len(rb) != width * 4:
            raise RowFallbackError("row output bytes %d != %d" % (len(rb), width * 4))
        out[r * width * 4:(r + 1) * width * 4] = rb
    return bytes(out)


def default_io(rows=FALLBACK_ROWS, width=FALLBACK_WIDTH):
    """确定性输入/期望（与 P-L1 pack_io 完全一致；种子 20261222）."""
    rng = np.random.default_rng(20261222)
    x = rng.standard_normal((int(rows), int(width))).astype(np.float32)
    p6 = _f32_bits(P6_BITS)
    p7 = _f32_bits(P7_BITS)
    y = KP.ref_pl1_pack_f32(x, p6, p7, width=width)
    return x.astype("<f4").tobytes(), y.astype("<f4").tobytes()


def default_p_bytes(rows=FALLBACK_ROWS, p6_bits=P6_BITS, p7_bits=P7_BITS):
    p6 = _f32_bits(p6_bits)
    p7 = _f32_bits(p7_bits)
    vals = []
    for r in range(int(rows)):
        vals.extend([p6, p7] if r % 2 == 0 else [p7, p6])
    return np.asarray(vals, dtype="<f4").tobytes()


def selftest():
    out = {}
    xb, yb = default_io()
    for mode in MODES:
        meta = build_plan(mode, write=False)
        y = interpret(mode, xb, meta["p_bytes"], p6_bits=meta["params"]["p6_bits"],
                      p7_bits=meta["params"]["p7_bits"])
        out[mode] = {
            "elf_sha256": meta["elf_sha256"],
            "plan_sha256": meta["plan_sha256"],
            "kernel": meta["kernel"],
            "expected_match": y == yb,
            "elf_len": meta["elf_bytes_len"],
            "rows": meta["rows"],
            "width": meta["width"],
        }
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--emit", metavar="DIR", help="写出 fallback ELF/plan/params 到 DIR")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    if args.emit:
        os.makedirs(args.emit, exist_ok=True)
        xb, yb = default_io()
        with open(os.path.join(args.emit, "pl1_row_fallback.input.bin"), "wb") as fh:
            fh.write(xb)
        with open(os.path.join(args.emit, "pl1_row_fallback.expected.bin"), "wb") as fh:
            fh.write(yb)
        for mode in MODES:
            meta = build_plan(mode, out_dir=args.emit, write=True)
            print(mode, meta["elf"], meta["elf_sha256"], meta["plan"], meta["plan_sha256"])
        return 0
    res = selftest()
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if all(v["expected_match"] for v in res.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
