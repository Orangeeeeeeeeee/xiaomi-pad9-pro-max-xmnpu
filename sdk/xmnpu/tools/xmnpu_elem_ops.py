#!/usr/bin/env python3
"""xmnpu 图级元素算子组合（kc-elem；2026-12-18）.

独立的小型 plan 生成器 + numpy bit-exact 参考（不修改
`xmnpu_graph_compiler.py`），支持 4 类节点，覆盖 i8 残差加 / ReLU / 重定量 与
per-channel（两半 scale）量化：

  * `dense_<in>_<out>` (DENSE_CVT_OPS: dense_s8_f32 / dense_f16_f32 / ...):
      512-lane 稠密转换（复用 `xmnpu_dense.dense_parse/dense_args/dense_extra/dense_ref`）。
  * `elem_affine_f32`（本任务新增，ELF `elem.elf`）:
      y = clamp(a*ka + b*kb + bias, lo, hi)，f32 双输入 512-lane tile 内核
      （`xmnpu_kernels_elem`）；ka/kb/bias/lo/hi 为编译期 f32 常量，每个常量
      组合对应一个 `ElemAffineF32Kernel_<8hex>` 内核；b 缺省时用全 0 缓冲。
  * `elem_mul_f32`（本任务新增，ELF `elem.elf`）:
      y = clamp(a*b + bias, lo, hi)，逐 lane 乘（b 可为 512 槽常量向量缓冲），
      用于 per-channel scale/zp 的 f32 重标定；内核 `ElemMulF32Kernel_<8hex>`。
  * `stock_quant_f32_i8`（stock Quant_In__float_Scale__float_Outint8_t_Gen）:
      f32 -> i8，per-tensor 标量 scale/zp（`xmnpu_quant_stock_ops.quant_ref`
      公式：scale 窄化->f32，inv=1.0f/scale，x*inv，RNE，+zp，clamp）。W*R==len。
  * 可选 `tile_add_f32` 等（TC.TILE_OPS 的 f32 节点，走 demo_add_f32_add.elf），
      本模块未默认启用（见 `ENABLE_TILE_OPS`）。

IR 结构（dict）:
    {
      "inputs": {name: size_bytes, ...},          # 图输入/常量缓冲（通过 --in-file 提供）
      "nodes": [ {op, ...}, ... ],
      "outputs": [name, ...],                     # 缺省 = 最后一个节点 out
    }

节点字段:
    dense_*:        {"op": "dense_s8_f32", "in": [name], "out": name, "len": L}
    elem_affine_f32:{"op": "elem_affine_f32", "a": name, "b": name, "out": name,
                     "len": L, "ka":..,"kb":..,"bias":..,"lo":..,"hi":..}
                    （也接受 "in": [a, b]；"b" 省略/None 时自动加零缓冲）
    elem_mul_f32:   {"op": "elem_mul_f32", "a": name, "b": name, "out": name,
                     "len": L, "bias":..,"lo":..,"hi":..}
    stock_quant_f32_i8: {"op": "stock_quant_f32_i8", "input": name, "out": name,
                     "W": W, "R": R, "scale": s, "zp": z}
                    （input 缓冲必须恰为 W*R*4 字节；scale/zp 自动生成 256B 常量缓冲）

`compile_graph(ir)` 返回 compiled:
    {"bufs": OrderedDict(name -> {"size", "init"}), "nodes": [...], "edges": [...],
     "plan": plan_text, "outputs": [...], "elem_configs": {kernel_name: cfg}}
其中 init ∈ {"in", "out", "zero", "hex:..."}；plan 文本里 hex 缓冲与 "in" 一样
写成 `buf NAME SIZE in`，由调用者通过 `--in-file NAME:NAME.bin` 提供（与
`xmnpu_graph_compiler.py` 约定一致）。`interpret(ir, compiled, feed)` 按同样语义
逐节点 numpy 计算，返回 {buffer_name: uint8 ndarray}。

用法（自检）:
  python3 tools/xmnpu_elem_ops.py --selftest
"""
import argparse
import os
import sys
import collections

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import xmnpu_dense as DN
import xmnpu_quant_stock_ops as SQ
import xmnpu_kernels_elem as KE

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ELEM_ELF = "elem.elf"
QUANT_ELF = "quant.elf"
DENSE_ELF = DN.DENSE_ELF
TILE = 512
QUANT_SZ = 256

ELEM_OP = "elem_affine_f32"
ELEM_MUL_OP = "elem_mul_f32"
ELEM_OPS = (ELEM_OP, ELEM_MUL_OP)
QUANT_OP = "stock_quant_f32_i8"

# 需要把 hex 初始化内容作为 --in-file 提供的缓冲（与 GC 约定一致）
def _is_hex(init):
    return init.startswith("hex:")


def pad_raw(raw, size):
    raw = bytes(raw)
    if len(raw) > size:
        raise ValueError("raw %d > size %d" % (len(raw), size))
    return raw + b"\x00" * (size - len(raw))


# ---------------------------------------------------------------------------
# 节点参数/参考
# ---------------------------------------------------------------------------
MAX_ELEM_R = 65535          # TMA p1[1]/p2[1] 为 u16；R 超限会被静默截断


def _check_r(R):
    R = int(R)
    if R < 1 or R > MAX_ELEM_R:
        raise ValueError(
            "elem: R=%d out of range 1..%d (TMA u16 row field; max len=%d)"
            % (R, MAX_ELEM_R, TILE * MAX_ELEM_R))
    return R


def _elem_layout(L):
    """len -> (R, N); len<0 或 R>65535 显式报错（不截断）。"""
    L = int(L)
    if L < 0:
        raise ValueError("elem: len=%d < 0" % L)
    R = _check_r(max(1, (L + TILE - 1) // TILE))
    return R, R * TILE


def elem_tma_extra(R):
    R = _check_r(R)
    return "512,1,1:512,%d,1,1:512,1,1,1" % R


def elem_extra(R):
    R = _check_r(R)
    return "block=512 dispatch=%d traversal=0 shared=0x20000" % R


def elem_args(a_name, b_name, out, R):
    te = elem_tma_extra(R)
    return ["arg=tma:%s:3:0:%s" % (a_name, te),
            "arg=tma:%s:3:1:%s" % (b_name, te),
            "arg=tma:%s:3:2:%s" % (out, te),
            "arg=u32:0", "arg=u32:0", "arg=u32:0"]


def elem_ref(cfg, raw_a, raw_b, n_elems):
    """elem_affine_f32 / elem_mul_f32 参考：f32 逐运算舍入，见 xmnpu_kernels_elem."""
    nb = n_elems * 4
    a = np.frombuffer(pad_raw(raw_a, nb), dtype="<f4", count=n_elems)
    b = np.frombuffer(pad_raw(raw_b, nb), dtype="<f4", count=n_elems)
    f = lambda k: np.float32(KE.bits_f32(cfg[k]))
    if cfg.get("mode", "affine") == "mul":
        s = (a * b) + f("bias")
    else:
        t1 = a * f("ka")
        t2 = b * f("kb")
        s = (t1 + t2) + f("bias")
    y = np.minimum(np.maximum(s, f("lo")), f("hi"))
    return y.astype("<f4").tobytes()


def _cfg_of(nd):
    mode = "mul" if nd.get("op") == ELEM_MUL_OP else nd.get("mode", "affine")
    return KE.norm_cfg(nd.get("ka", 1.0), nd.get("kb", 0.0), nd.get("bias", 0.0),
                       nd.get("lo", float("-inf")), nd.get("hi", float("inf")),
                       mode=mode)


def _node_ins(nd):
    if "in" in nd and nd["in"] is not None:
        return list(nd["in"])
    return []


# ---------------------------------------------------------------------------
# plan 编译
# ---------------------------------------------------------------------------
class _Bufs:
    def __init__(self):
        self.order = []
        self.d = {}

    def add(self, name, size, init):
        if name in self.d:
            b = self.d[name]
            if b["size"] != size:
                raise SystemExit("buffer %s size conflict: %d vs %d" % (
                    name, b["size"], size))
            if b["init"] != init and not (init == "out" and b["init"] == "out"):
                # 输入/常量被节点当输出复用属错误；中间缓冲 init 应一致
                if not (b["init"] in ("out",) and init == "out"):
                    raise SystemExit("buffer %s init conflict: %s vs %s" % (
                        name, b["init"], init))
            return
        self.order.append(name)
        self.d[name] = {"size": int(size), "init": init}

    def has(self, name):
        return name in self.d

    def init_of(self, name):
        return self.d[name]["init"] if name in self.d else None


def compile_graph(ir):
    inputs = ir.get("inputs", {}) or {}
    bufs = _Bufs()
    for name, size in inputs.items():
        if isinstance(size, dict):
            size = size["size"]
        bufs.add(name, int(size), "in")
    producers = {}
    nodes = []
    edges = []
    outputs = list(ir.get("outputs", []))
    elem_cfgs = {}

    for idx, nd in enumerate(ir["nodes"]):
        op = nd.get("op")
        if op in DN.DENSE_CVT_OPS:
            ds = DN.dense_parse(op, nd)
            in_name, out, R, N = ds["in_name"], ds["out"], ds["R"], ds["N"]
            spec = ds["spec"]
            if not bufs.has(in_name):
                raise SystemExit("node %d %s: input buffer %r not defined" % (idx, op, in_name))
            if bufs.init_of(in_name) != "in" and in_name not in producers:
                raise SystemExit("node %d %s: input %r has no producer" % (idx, op, in_name))
            bufs.add(in_name, ds["in_n"], "in" if bufs.init_of(in_name) == "in" else "out")
            b_name = out + "__b"
            bufs.add(b_name, ds["in_n"], "zero")
            bufs.add(out, ds["out_n"], "out")
            args = DN.dense_args(in_name, b_name, out, spec, R)
            nid = "n%d_%s" % (idx, op)
            srcs = [in_name]
            for src in srcs:
                if src in producers:
                    edges.append((producers[src], nid))
            producers[out] = nid
            nodes.append(dict(id=nid, elf=nd.get("elf", DENSE_ELF), kernel=spec["kernel"],
                              args=args, op=op, in_name=in_name, out=out,
                              length=ds["N"], dtype=spec["out_kind"], R=R,
                              extra=DN.dense_extra(R), kind="dense"))
            continue

        if op in ELEM_OPS:
            a_name = nd.get("a") or (_node_ins(nd) + [None])[0]
            if not a_name:
                raise SystemExit("node %d elem_affine_f32: missing a" % idx)
            ins = _node_ins(nd)
            b_name = nd.get("b")
            if b_name is None and len(ins) > 1:
                b_name = ins[1]
            out = nd.get("out")
            if not out:
                raise SystemExit("node %d elem_affine_f32: missing out" % idx)
            R, N = _elem_layout(nd.get("len", TILE))
            need = N * 4
            if not bufs.has(a_name):
                raise SystemExit("node %d elem_affine_f32: a buffer %r not defined" % (idx, a_name))
            if bufs.init_of(a_name) != "in" and a_name not in producers:
                raise SystemExit("node %d elem: buffer %r has no producer" % (idx, a_name))
            auto_zero_b = False
            if b_name is None:
                b_name = out + "__zb"
                auto_zero_b = True
            elif not bufs.has(b_name):
                raise SystemExit("node %d elem_affine_f32: b buffer %r not defined" % (idx, b_name))
            elif bufs.init_of(b_name) != "in" and b_name not in producers:
                raise SystemExit("node %d elem: b buffer %r has no producer" % (idx, b_name))
            for nm in (a_name, b_name):
                if nm in producers:
                    bufs.add(nm, need, "out")
            if auto_zero_b:
                bufs.add(b_name, need, "zero")
            bufs.add(out, need, "out")
            cfg = _cfg_of(nd)
            kname = KE.kernel_name(cfg)
            elem_cfgs[kname] = cfg
            te = elem_tma_extra(R)
            args = elem_args(a_name, b_name, out, R)
            nid = "n%d_%s" % (idx, op)
            for src in (a_name, b_name):
                if src in producers:
                    edges.append((producers[src], nid))
            producers[out] = nid
            nodes.append(dict(id=nid, elf=nd.get("elf", ELEM_ELF), kernel=kname,
                              args=args, op=op, a_name=a_name, b_name=b_name,
                              out=out, length=N, R=R, cfg=cfg,
                              extra=elem_extra(R), kind="elem"))
            continue

        if op == QUANT_OP:
            in_name = nd.get("input") or nd.get("in", [None])[0]
            out = nd.get("out")
            if not in_name or not out:
                raise SystemExit("node %d stock_quant_f32_i8: need input/out" % idx)
            W, R = int(nd["W"]), int(nd["R"])
            if W > 1024:
                raise SystemExit("node %d stock_quant: W=%d > 1024" % (idx, W))
            n = W * R
            if not bufs.has(in_name):
                raise SystemExit("node %d stock_quant: input %r not defined" % (idx, in_name))
            if bufs.d[in_name]["size"] != n * 4:
                raise SystemExit("node %d stock_quant: input %r size %d != W*R*4=%d" % (
                    idx, in_name, bufs.d[in_name]["size"], n * 4))
            bufs.add(out, n, "out")
            scale = float(nd.get("scale", 1.0))
            zp = int(nd.get("zp", 0))
            sb, zb = SQ.make_scale_zp(scale, zp, "f32", "i8", buf_bytes=QUANT_SZ)
            sc_name, zp_name = out + "__scale", out + "__zp"
            bufs.add(sc_name, len(sb), "hex:" + sb.hex())
            bufs.add(zp_name, len(zb), "hex:" + zb.hex())
            kname = SQ.kernel_name("f32", "f32", "i8")
            args = [
                "arg=tma:%s:%d:2:%d,%d,1:%d,%d,1,1:%d,1,1,1" % (out, SQ._TMA_FMT["i8"], W, R, W, R, W),
                "arg=tma:%s:%d:1:%d,%d,1:%d,%d,1,1:%d,1,1,1" % (in_name, SQ._TMA_FMT["f32"], W, R, W, R, W),
                "arg=u32:0", "arg=u32:%d" % SQ.geometry(W, R)[0], "arg=u32:%d" % W,
                "arg=u32:0", "arg=u32:%d" % R,
                "arg=va:%s" % sc_name, "arg=va:%s" % zp_name,
            ]
            rpb, block, disp = SQ.geometry(W, R)
            shared = int(nd.get("shared", 0x20000))
            traversal = int(nd.get("traversal", 2))
            nid = "n%d_%s" % (idx, QUANT_OP)
            if in_name in producers:
                edges.append((producers[in_name], nid))
            producers[out] = nid
            nodes.append(dict(id=nid, elf=nd.get("elf", QUANT_ELF), kernel=kname,
                              args=args, op=op, in_name=in_name, out=out,
                              scale_name=sc_name, zp_name=zp_name, W=W, R=R,
                              length=n, scale=scale, zp=zp, kind="quant",
                              extra=("block=%d,1,1 dispatch=%d,1,1 grid=%d,1,1 shared=0x%x "
                                     "interleave=1 traversal=%d subgrid=0 gridid=0" % (
                                         block, disp, disp, shared, traversal))))
            continue

        raise SystemExit("unsupported op %r" % (op,))

    if not outputs:
        outputs = [nodes[-1]["out"]]
    for o in outputs:
        if o not in bufs.d:
            raise SystemExit("output %r not defined" % o)

    lines = ["# xmnpu elem plan (xmnpu_elem_ops.py)"]
    for name in bufs.order:
        b = bufs.d[name]
        init = "in" if _is_hex(b["init"]) else b["init"]
        lines.append("buf %s %d %s" % (name, b["size"], init))
    for n in nodes:
        lines.append("node %s %s %s %s %s" % (
            n["id"], n["elf"], n["kernel"], " ".join(n["args"]), n["extra"]))
    for a, b in edges:
        lines.append("edge %s %s" % (a, b))
    compiled = {
        "bufs": collections.OrderedDict((k, dict(bufs.d[k])) for k in bufs.order),
        "nodes": nodes,
        "edges": edges,
        "plan": "\n".join(lines) + "\n",
        "outputs": outputs,
        "elem_configs": elem_cfgs,
    }
    return compiled


def elem_configs(ir):
    """独立提取 IR 中所有 elem_affine_f32 节点配置 {kernel_name: cfg}（不编译）."""
    out = {}
    for nd in ir["nodes"]:
        if nd.get("op") in ELEM_OPS:
            cfg = _cfg_of(nd)
            out[KE.kernel_name(cfg)] = cfg
    return out


# ---------------------------------------------------------------------------
# numpy 参考解释器
# ---------------------------------------------------------------------------
def interpret(ir, compiled, feed=None):
    """按 compiled 的缓冲大小/初始化逐节点计算，返回 {name: uint8 ndarray}."""
    feed = feed or {}
    env = {}

    def getbuf(name):
        if name in env:
            return env[name]
        b = compiled["bufs"][name]
        n = b["size"]
        init = b["init"]
        if init == "in":
            if name not in feed:
                raise SystemExit("interpret: missing feed for input %r" % name)
            raw = pad_raw(feed[name], n)
            arr = np.frombuffer(raw, dtype=np.uint8).copy()
        elif _is_hex(init):
            raw = bytes.fromhex(init[4:])
            arr = np.zeros(n, dtype=np.uint8)
            arr[:len(raw)] = np.frombuffer(pad_raw(raw, len(raw)), dtype=np.uint8)[:len(raw)]
        elif init == "out":
            arr = np.full(n, 0x55, dtype=np.uint8)
        else:
            arr = np.zeros(n, dtype=np.uint8)
        env[name] = arr
        return arr

    for nd in ir["nodes"]:
        op = nd["op"]
        if op in DN.DENSE_CVT_OPS:
            ds = DN.dense_parse(op, nd)
            src = getbuf(ds["in_name"])
            raw = src[:ds["in_n"]].tobytes()
            raw_out = DN.dense_ref(op, raw, ds["N"])
            size = compiled["bufs"][ds["out"]]["size"]
            out = np.full(size, 0x55, dtype=np.uint8)
            out[:len(raw_out)] = np.frombuffer(raw_out, dtype=np.uint8)
            env[ds["out"]] = out
            continue
        if op in ELEM_OPS:
            ninfo = next(n for n in compiled["nodes"] if n["kind"] == "elem" and n["out"] == nd["out"])
            a = getbuf(ninfo["a_name"])
            b = getbuf(ninfo["b_name"])
            raw_out = elem_ref(ninfo["cfg"], a.tobytes(), b.tobytes(), ninfo["length"])
            size = compiled["bufs"][nd["out"]]["size"]
            out = np.full(size, 0x55, dtype=np.uint8)
            out[:len(raw_out)] = np.frombuffer(raw_out, dtype=np.uint8)
            env[nd["out"]] = out
            continue
        if op == QUANT_OP:
            q = next(n for n in compiled["nodes"] if n["kind"] == "quant" and n["out"] == nd["out"])
            src = getbuf(q["in_name"])
            x = np.frombuffer(src[:q["length"] * 4].tobytes(), dtype="<f4")
            raw_out = SQ.quant_ref(x, q["scale"], q["zp"], "i8", "f32", "f32").tobytes()
            size = compiled["bufs"][nd["out"]]["size"]
            out = np.full(size, 0x55, dtype=np.uint8)
            out[:len(raw_out)] = np.frombuffer(raw_out, dtype=np.uint8)
            env[nd["out"]] = out
            continue
        raise SystemExit("interpret: unsupported op %r" % op)
    return env


# ---------------------------------------------------------------------------
# selftest
# ---------------------------------------------------------------------------
def _selftest():
    # elem_ref 简单值
    name, cfg = KE.make_cfg(2.0, 3.0, 0.5, 0.0, 100.0)
    a = np.array([1.0, -2.0, 0.25, 10.0], dtype=np.float32)
    b = np.array([0.5, 1.0, 2.0, -40.0], dtype=np.float32)
    y = np.frombuffer(elem_ref(cfg, a.tobytes(), b.tobytes(), 4), dtype="<f4")
    exp = np.clip(a * np.float32(2.0) + b * np.float32(3.0) + np.float32(0.5),
                  np.float32(0.0), np.float32(100.0))
    assert y.tobytes() == exp.astype(np.float32).tobytes(), (y, exp)

    # 小图: dense_s8_f32(a), dense_s8_f32(b) -> elem -> quant
    L = 512
    a8 = np.arange(-32, 32, dtype=np.int8).reshape(2, 32)
    b8 = np.flipud(a8).copy()
    a8_full = np.tile(a8, (L // a8.size + 1, 1)).reshape(-1)[:L].astype(np.int8)
    b8_full = np.tile(b8, (L // b8.size + 1, 1)).reshape(-1)[:L].astype(np.int8)
    ir = {
        "inputs": {"a": L, "b": L},
        "nodes": [
            {"op": "dense_s8_f32", "in": ["a"], "out": "af", "len": L},
            {"op": "dense_s8_f32", "in": ["b"], "out": "bf", "len": L},
            {"op": "elem_affine_f32", "a": "af", "b": "bf", "out": "y", "len": L,
             "ka": 0.03125, "kb": 0.015625, "bias": 0.0, "lo": 0.0, "hi": float("inf")},
            {"op": "stock_quant_f32_i8", "input": "y", "out": "q", "W": 16, "R": 32,
             "scale": 0.25, "zp": 0},
        ],
        "outputs": ["q"],
    }
    c = compile_graph(ir)
    env = interpret(ir, c, {"a": a8_full.tobytes(), "b": b8_full.tobytes()})
    ref = np.clip(np.rint(np.clip(
        a8_full.astype(np.float32) * np.float32(0.03125) +
        b8_full.astype(np.float32) * np.float32(0.015625),
        np.float32(0.0), np.float32(np.inf)) * np.float32(1.0) / np.float32(0.25)),
        0, 127).astype(np.int8)
    assert env["q"].tobytes() == ref.tobytes()
    assert "elem.elf" in c["plan"] and "quant.elf" in c["plan"]
    assert len(c["elem_configs"]) == 1
    print("xmnpu_elem_ops selftest: OK (plan %d lines, bufs %d)" % (
        len(c["plan"].splitlines()), len(c["bufs"])))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        _selftest()
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
