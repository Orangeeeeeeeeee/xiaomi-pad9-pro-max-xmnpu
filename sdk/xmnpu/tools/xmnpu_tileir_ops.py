"""Tile IR v1 GC 适配层（kc-elem task-48）.

把 graph IR 里的 `tile_pointwise` 节点映射到自研生成式内核 `xmnpu_tileir`
（任意 f32/f16/u8/i8 dtype 组合、运行时参数槽、2D stride、确定性命名 ELF），
并提供 GC 需要的几何/参考解释/ELF 生成函数。

节点格式（plan IR / JSON）::

    {"op": "tile_pointwise", "in": ["a"] 或 ["a", "b"], "out": "y",
     "in_dtype": "f32"|"f16"|"u8"|"i8", "out_dtype": ...,
     "compute": "f32"|"f16"|"int"|"auto",
     "expr": <Tile IR 表达式 dict, 见 xmnpu_tileir.Expr>,
     "width": 1..512 (默认 512),
     "n": 元素数 或 "rows": 行数（二者至少一个；都给时 n=rows*width）,
     "stride_a"/"stride_b"/"stride_c": 行跨度（元素，默认 width，<=65535），
     "p6"/"p7" 或 "params":{"6":值,"7":值}: 运行时 f32 参数（仅 compute=f32）}

语义：R 行（R=ceil(n/width) 或 rows），每行处理 width 个元素：
  out[r*stride_c + j] = f(in_a[r*stride_a + j], in_b[r*stride_b + j], p6, p7)
  (j < width；读取输入行时行内不足按 0 处理)
参考语义见 xmnpu_tileir.interpret_rows / interpret_buffer。

ELF 命名：确定性 per-graph `tile_<md5[:12]>.elf`（包含图内全部 tile_pointwise
内核，按 canonical_func_key 排序打包；内核名 `tile_<md5[:10]>` 同样确定性）。
可用 `--emit-elf DIR` 由 GC main 写出；节点也可用 `"elf": "相对或绝对路径"` 覆盖。

reduce 节点（task-56，`tile_reduce`；512-lane 行内归约 → 每行 1 个标量）::

    {"op": "tile_reduce", "in": ["x"], "out": "y",
     "in_dtype": "f32"|"f16", "out_dtype": "f32"|"f16",
     "kind": "sum"|"max"|"min"|"mean",          # 也接受 reduce_kind/mode 别名
     "compute": "f32"|"f16"|"auto",
     "rows": R (或 "n": R*512),                 # 输入每行必须 512 元素（caller 负责尾部
                                                # 用恒等值填充：sum/mean 0、max -inf、min +inf）
     "stride_a": 行跨度（元素，默认 512，>=512，<=65535）,
     "stride_c": 输出行跨度（元素，默认 1=紧凑 [R]，<=65535）,
     "p6" / "params":{"6": 1/denominator}: mean 必须给 p6（f32 标量）}

  语义：out[r*stride_c] = reduce_kind(in[r*stride_a + j], j=0..511)（mean 先求和再乘 p6）。
  参考语义见 xmnpu_tileir.interpret_reduce_rows / interpret_reduce_buffer。
"""
from __future__ import annotations

import hashlib
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xmnpu_tileir as T

TILE_POINTWISE_OPS = ("tile_pointwise",)
TILE_REDUCE_OPS = ("tile_reduce",)
TILE_OPS = TILE_POINTWISE_OPS + TILE_REDUCE_OPS
ELEM_ALIASES = {"f32": "f32", "f16": "f16", "u8": "u8", "i8": "i8"}
REDUCE_ALIASES = {"sum": "sum", "max": "max", "min": "min", "mean": "mean"}
ROW_FALLBACK_MAX_ROWS = 512  # per-row 展开（row_fallback=True）行数上限


class TileOpError(ValueError):
    pass


def _sanitize(name):
    s = re.sub(r"[^A-Za-z0-9_]", "_", str(name or "out"))
    if not s or not (s[0].isalpha() or s[0] == "_"):
        s = "k_" + s
    return s


def _expr_dict(nd):
    expr = nd.get("expr")
    if expr is None:
        raise TileOpError("tile_pointwise %r: missing 'expr'" % (nd.get("out"),))
    if isinstance(expr, dict):
        return expr
    if hasattr(expr, "to_dict"):
        return expr.to_dict()
    raise TileOpError("tile_pointwise %r: expr must be a Tile IR expression dict"
                      % (nd.get("out"),))


def _node_inputs(nd):
    op = nd.get("op") or "tile_pointwise"
    ins = nd.get("in")
    if ins is None:
        raise TileOpError("%s %r: missing 'in'" % (op, nd.get("out")))
    if isinstance(ins, str):
        ins = [ins]
    if not isinstance(ins, (list, tuple)) or not 1 <= len(ins) <= 2:
        raise TileOpError("%s %r: in must be 1 or 2 buffer names"
                          % (op, nd.get("out")))
    return [str(x) for x in ins]


def _node_params_raw(nd):
    op = nd.get("op") or "tile_pointwise"
    out = {}
    if "params" in nd and nd["params"] is not None:
        p = nd["params"]
        if not isinstance(p, dict):
            raise TileOpError("%s %r: params must be a dict"
                              % (op, nd.get("out")))
        for k, v in p.items():
            slot = int(k)
            if slot not in (6, 7):
                raise TileOpError("%s %r: only runtime param slots 6/7 "
                                  "exist (got %r)" % (op, nd.get("out"), k))
            out[slot] = v
    for key, slot in (("p6", 6), ("p7", 7)):
        if key in nd and nd[key] is not None:
            out[slot] = nd[key]
    for k, v in out.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise TileOpError("%s %r: param slot %d must be a number, got %r"
                              % (op, nd.get("out"), k, v))
    return out


def _reduce_node_func(nd):
    """tile_reduce 节点 → 校验后的 TileFunc（v1，kind=reduce）."""
    out = nd.get("out")
    if not out:
        raise TileOpError("tile_reduce: missing 'out'")
    ins = _node_inputs(nd)
    if len(ins) != 1:
        raise TileOpError("tile_reduce %r: exactly 1 input buffer required (got %d)"
                          % (out, len(ins)))
    if nd.get("expr") is not None:
        raise TileOpError("tile_reduce %r: reduce node must not have 'expr'" % (out,))
    in_dt = nd.get("in_dtype", nd.get("dtype", "f32"))
    out_dt = nd.get("out_dtype", in_dt)
    if in_dt not in ("f32", "f16"):
        raise TileOpError("tile_reduce %r: in_dtype must be f32/f16 (got %r)" % (out, in_dt))
    if out_dt not in ("f32", "f16"):
        raise TileOpError("tile_reduce %r: out_dtype must be f32/f16 (got %r)" % (out, out_dt))
    kind = nd.get("kind", nd.get("reduce_kind", nd.get("mode")))
    if kind not in REDUCE_ALIASES:
        raise TileOpError("tile_reduce %r: kind must be one of %s (got %r)"
                          % (out, list(REDUCE_ALIASES), kind))
    rows = nd.get("rows")
    n = nd.get("n")
    if rows is None and n is None:
        raise TileOpError("tile_reduce %r: needs 'rows' or 'n'" % (out,))
    if rows is not None:
        rows = int(rows)
        if rows < 1:
            raise TileOpError("tile_reduce %r: rows must be positive" % (out,))
        n = rows * 512
    else:
        n = int(n)
        if n < 1 or n % 512 != 0:
            raise TileOpError("tile_reduce %r: n must be a positive multiple of 512 "
                              "(got %r); pad rows on the caller side" % (out, n))
        rows = None
    params_raw = _node_params_raw(nd)
    params = sorted(params_raw)
    if kind == "mean" and 6 not in params_raw:
        raise TileOpError("tile_reduce %r: mean requires p6 (1/denominator, f32)"
                          % (out,))
    if nd.get("width") not in (None, "", 512):
        raise TileOpError("tile_reduce %r: width must be 512 (got %r); v1 reduce is "
                          "512-lane only" % (out, nd.get("width")))
    if nd.get("stride_b") is not None:
        raise TileOpError("tile_reduce %r: stride_b is not used" % (out,))
    if nd.get("row_tiles") not in (None, "", 1):
        raise TileOpError("tile_reduce %r: row_tiles=%r not supported (v1 reduce: one row per block, dispatch=R)"
                          % (out, nd.get("row_tiles")))
    kw = {"params": params}
    if nd.get("compute") not in (None, ""):
        kw["compute"] = nd["compute"]
    for k in ("stride_a", "stride_c"):
        if nd.get(k) is not None:
            v = nd[k]
            if isinstance(v, bool) or not isinstance(v, int) or v < 1:
                raise TileOpError("tile_reduce %r: %s must be positive int" % (out, k))
            kw[k] = int(v)
    return T.reduce_v2(_sanitize(out), in_dt, out_dt, kind, n, rows=rows, **kw)


def node_func(nd):
    """节点 → 校验后的 TileFunc（v1，kind=pointwise）."""
    op = nd.get("op")
    if op in TILE_REDUCE_OPS:
        return _reduce_node_func(nd)
    if op not in TILE_POINTWISE_OPS:
        raise TileOpError("not a tile_pointwise/tile_reduce node: op=%r" % (op,))
    out = nd.get("out")
    if not out:
        raise TileOpError("tile_pointwise: missing 'out'")
    ins = _node_inputs(nd)
    in_dt = nd.get("in_dtype", nd.get("dtype", "f32"))
    out_dt = nd.get("out_dtype", in_dt)
    if in_dt not in ELEM_ALIASES:
        raise TileOpError("tile_pointwise %r: bad in_dtype %r" % (out, in_dt))
    if out_dt not in ELEM_ALIASES:
        raise TileOpError("tile_pointwise %r: bad out_dtype %r" % (out, out_dt))
    width = int(nd.get("width", 512))
    rows = nd.get("rows")
    n = nd.get("n")
    if rows is None and n is None:
        raise TileOpError("tile_pointwise %r: needs 'n' or 'rows'" % (out,))
    if rows is not None:
        rows = int(rows)
        if rows < 1:
            raise TileOpError("tile_pointwise %r: rows must be positive" % (out,))
        n = rows * width
    else:
        n = int(n)
        if n < 1:
            raise TileOpError("tile_pointwise %r: n must be positive" % (out,))
        rows = None
    params_raw = _node_params_raw(nd)
    params = sorted(params_raw)
    for k in ("stride_a", "stride_b", "stride_c"):
        if nd.get(k) is not None:
            v = nd[k]
            if isinstance(v, bool) or not isinstance(v, int) or v < 1:
                raise TileOpError("tile_pointwise %r: %s must be positive int"
                                  % (out, k))
    kw = {}
    if nd.get("compute") not in (None, ""):
        kw["compute"] = nd["compute"]
    for k in ("stride_a", "stride_b", "stride_c"):
        if nd.get(k) is not None:
            kw[k] = int(nd[k])
    rpb = nd.get("row_tiles")
    if rpb not in (None, ""):
        if isinstance(rpb, bool) or not isinstance(rpb, int):
            raise TileOpError("tile_pointwise %r: row_tiles must be int (got %r)"
                              % (out, rpb))
        kw["row_tiles"] = int(rpb)
    f = T.pointwise(_sanitize(out), in_dt, n, _expr_dict(nd), width=width,
                    rows=rows, in_dtype=in_dt, out_dtype=out_dt,
                    params=params, **kw)
    cfg = T.v1_config(f)
    if cfg.get("uses_rowparam"):
        exp_in = int(cfg["uses_a"]) + 1
        if len(ins) != exp_in:
            raise TileOpError("tile_pointwise %r: rowparam expr needs %d input buffer(s), "
                              "order %s; got in=%r"
                              % (out, exp_in,
                                 "['a', 'p']" if cfg["uses_a"] else "['p']", ins))
    else:
        if cfg["uses_b"] and len(ins) < 2:
            raise TileOpError("tile_pointwise %r: expr loads tensor 'b' but in has only %d buffer(s)"
                              % (out, len(ins)))
        if not cfg["uses_a"] and len(ins) > 1 and not cfg["uses_b"]:
            # 允许 in=[a,b] 但表达式只用 a（b 作为 dummy 不加载）——明确拒绝以免混淆
            raise TileOpError("tile_pointwise %r: second input %r given but expr never loads 'b'"
                              % (out, ins[1]))
    return f


def node_params(nd):
    """节点运行时参数槽 → {slot: float}（传给 T.runner_args / 参考解释）."""
    raw = _node_params_raw(nd)
    return {int(k): float(v) for k, v in raw.items()}


def node_layout(nd):
    """编译/解释共用布局信息."""
    f = node_func(nd)
    cfg = T.v1_config(f)
    ins = _node_inputs(nd)
    out = nd["out"]
    params = node_params(nd)
    if cfg["params"] and not params:
        raise TileOpError("%s %r: func needs params %s but none given"
                          % (nd.get("op"), out, cfg["params"]))
    for slot in cfg["params"]:
        if slot not in params:
            raise TileOpError("%s %r: missing runtime param slot %d (params %s)"
                              % (nd.get("op"), out, slot, sorted(params)))
    return dict(func=f, cfg=cfg, ins=ins, out=out,
                a_name=ins[0] if cfg["uses_a"] else None,
                b_name=ins[1] if cfg["uses_b"] else None,
                p_name=(ins[-1] if cfg.get("uses_rowparam") else None),
                kname=T.func_kernel_name(f), params=params)


def node_inputs_all(nd):
    """节点引用的全部外部 buffer（含 dummy b，用于 GC 边）."""
    return _node_inputs(nd)


def node_ref(nd, getbuf):
    """numpy 参考：返回输出缓冲 bytes（长度 = buf_bytes_c，按 stride_c 摆放行）."""
    lay = node_layout(nd)
    f, cfg, ins = lay["func"], lay["cfg"], lay["ins"]
    if f.kind == "reduce":
        need = cfg["buf_bytes_a"]
        raw = np.asarray(getbuf(ins[0]), dtype=np.uint8)
        inputs = {"a": raw[:need].tobytes()}
        raw_out = T.interpret_reduce_buffer(f, inputs, lay["params"] or None, fill=0x55)
        return raw_out.tobytes()
    R, W = cfg["R"], cfg["W"]
    ea = cfg["ea"]
    inputs = {}
    if cfg["uses_a"]:
        need = ((R - 1) * cfg["sa"] + W) * ea
        raw = np.asarray(getbuf(ins[0]), dtype=np.uint8)
        inputs["a"] = raw[:need].tobytes()
    if cfg["uses_b"]:
        need = ((R - 1) * cfg["sb"] + W) * ea
        raw = np.asarray(getbuf(ins[1]), dtype=np.uint8)
        inputs["b"] = raw[:need].tobytes()
    if cfg.get("uses_rowparam"):
        need = R * cfg["kW"] * 4
        raw = np.asarray(getbuf(lay["p_name"]), dtype=np.uint8)
        inputs["param"] = raw[:need].tobytes()
    raw_out = T.interpret_buffer(f, inputs, lay["params"] or None, fill=0x55)
    return raw_out.tobytes()


def _row_fallback_requested(nd):
    return bool(nd.get("row_fallback"))


def _row_view_nd(nd):
    """row_fallback 节点 → 单行视图（rows=1, width=W, stride_*=W 元素）

    返回 (row_nd, orig_layout, row_func, row_cfg)。仅支持 tile_pointwise v1、
    rows=R∈[2, ROW_FALLBACK_MAX_ROWS]、width<=512、紧凑行（stride_*=width 元素）；
    W>512 的列向 tile 与行回退组合暂不支持（显式拒绝）。
    """
    op = nd.get("op")
    out = nd.get("out")
    if op not in TILE_POINTWISE_OPS:
        raise TileOpError("row_fallback %r: only tile_pointwise v1 is supported "
                          "(op=%r)" % (out, op))
    if nd.get("row_tiles") not in (None, ""):
        raise TileOpError("row_fallback %r: row_tiles is not supported" % (out,))
    if nd.get("row_params") not in (None, "", False):
        raise TileOpError("row_fallback %r: per-row scalar row_params is not "
                          "implemented" % (out,))
    rows_raw = nd.get("rows")
    if rows_raw is None:
        raise TileOpError("row_fallback %r: explicit 'rows' is required" % (out,))
    if isinstance(rows_raw, bool):
        raise TileOpError("row_fallback %r: bad rows %r" % (out, rows_raw))
    try:
        rows = int(rows_raw)
    except (TypeError, ValueError):
        raise TileOpError("row_fallback %r: bad rows %r" % (out, rows_raw))
    if rows < 2:
        raise TileOpError("row_fallback %r: requires rows>=2 (got %d)"
                          % (out, rows))
    if rows > ROW_FALLBACK_MAX_ROWS:
        raise TileOpError("row_fallback %r: rows=%d exceeds limit %d"
                          % (out, rows, ROW_FALLBACK_MAX_ROWS))
    width_raw = nd.get("width", 512)
    if isinstance(width_raw, bool):
        raise TileOpError("row_fallback %r: bad width %r" % (out, width_raw))
    try:
        width = int(width_raw)
    except (TypeError, ValueError):
        raise TileOpError("row_fallback %r: bad width %r" % (out, width_raw))
    if width < 1 or width > 512:
        raise TileOpError("row_fallback %r: width=%d must be 1..512 "
                          "(column tiling + row fallback is not implemented)"
                          % (out, width))
    if nd.get("n") is not None:
        try:
            n = int(nd["n"])
        except (TypeError, ValueError):
            raise TileOpError("row_fallback %r: bad n %r" % (out, nd["n"]))
        if n != rows * width:
            raise TileOpError("row_fallback %r: n=%d must equal rows*width=%d"
                              % (out, n, rows * width))
    orig = node_layout(nd)
    cfg = orig["cfg"]
    if cfg["W"] != width or cfg["R"] != rows:
        raise TileOpError("row_fallback %r: inconsistent geometry (W=%d R=%d)"
                          % (out, cfg["W"], cfg["R"]))
    for key, used in (("stride_a", cfg["uses_a"]), ("stride_b", cfg["uses_b"])):
        if used and nd.get(key) is not None:
            try:
                sv = int(nd[key])
            except (TypeError, ValueError):
                raise TileOpError("row_fallback %r: bad %s %r"
                                  % (out, key, nd[key]))
            if sv != width:
                raise TileOpError("row_fallback %r: %s=%r must equal width %d "
                                  "(element units) for per-row view"
                                  % (out, key, nd[key], width))
    if nd.get("stride_c") is not None:
        try:
            scv = int(nd["stride_c"])
        except (TypeError, ValueError):
            raise TileOpError("row_fallback %r: bad stride_c %r"
                              % (out, nd["stride_c"]))
        if scv != width:
            raise TileOpError("row_fallback %r: stride_c=%r must equal width %d "
                              "(element units) for per-row view"
                              % (out, nd["stride_c"], width))
    row_nd = dict(nd)
    row_nd.pop("row_fallback", None)
    row_nd.pop("n", None)
    row_nd["rows"] = 1
    if cfg["uses_a"]:
        row_nd["stride_a"] = width
    if cfg["uses_b"]:
        row_nd["stride_b"] = width
    row_nd["stride_c"] = width
    row_f = node_func(row_nd)
    row_cfg = T.v1_config(row_f)
    if row_cfg["R"] != 1 or row_cfg["W"] != width:
        raise TileOpError("row_fallback %r: inconsistent row view geometry"
                          % (out,))
    # 行别名（r>=1）基址对齐校验：subbuf 只是地址视图，TMA 描述符基址可能要求
    # 16B 对齐。真机仅验证过 W=256 f32 / W=128 f16->u8 的 a/c 偏移（16B 对齐）与
    # 8B 步长的 p 行参别名（pl1_row_param PASS）；对未验证的 a/c 行别名拒绝非 16B
    # 对齐组合（如 W=7 f32 行 28B）避免未知硬件行为。p 的行参别名仍由调用方/guard
    # 按已验证据决定（见 notes/xmnpu-p2-rowfallback.md §6.1）。
    row_bytes_a = width * row_cfg["ea"]
    row_bytes_c = width * row_cfg["ec"]
    if (row_cfg["uses_a"] or row_cfg["uses_b"]) and (row_bytes_a % 16):
        raise TileOpError(
            "E_ROW_ALIGN row_fallback %r: input row-alias offset %d bytes "
            "(width=%d * in_elem=%d) is not 16B aligned"
            % (out, row_bytes_a, width, row_cfg["ea"]))
    if row_bytes_c % 16:
        raise TileOpError(
            "E_ROW_ALIGN row_fallback %r: output row-alias offset %d bytes "
            "(width=%d * out_elem=%d) is not 16B aligned"
            % (out, row_bytes_c, width, row_cfg["ec"]))
    return row_nd, orig, row_f, row_cfg


def _elf_func(nd):
    """collect_funcs/ELF 用的函数：row_fallback 用单行视图，否则原语义函数."""
    if _row_fallback_requested(nd):
        return _row_view_nd(nd)[2]
    return node_func(nd)


def collect_funcs(nodes):
    """图内全部 tile_pointwise 节点 → {kernel_name: TileFunc}（去重，按 key 排序）."""
    funcs = {}
    for nd in nodes:
        if nd.get("op") not in TILE_OPS:
            continue
        f = _elf_func(nd)
        kname = T.func_kernel_name(f)
        if kname in funcs:
            k0 = T.canonical_func_key(funcs[kname])
            k1 = T.canonical_func_key(f)
            if k0 != k1:
                raise TileOpError("tile kernel name collision %s: %r vs %r"
                                  % (kname, k0, k1))
        else:
            funcs[kname] = f
    return funcs


def elf_name_for(funcs):
    """图内 tile 内核集合 → 确定性 ELF 文件名."""
    return T.elf_name_for_funcs(list(funcs.values()))


def elf_bytes(funcs):
    """图内 tile 内核集合 → 单 ELF 字节."""
    return T.elf_bytes_for_funcs(list(funcs.values()))


def write_tile_elf(compiled, out_dir):
    """GC main --emit-elf 用：写出 compiled["tile_elf"]；无 tile 节点返回 None."""
    funcs = compiled.get("tile_funcs") or {}
    if not funcs:
        return None
    data = elf_bytes(funcs)
    name = compiled["tile_elf"]
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, name)
    with open(path, "wb") as fp:
        fp.write(data)
    # task-77: 动态 tile ELF 的 recipe 清单（guard 侧重放 provenance；与 ELF 同目录）。
    try:
        import xmnpu_tileir_provenance as TP
        TP.write_tile_recipe_for_compiled(compiled, out_dir, data)
    except Exception:
        # 不留下没有清单的半成品 ELF。
        try:
            os.unlink(path)
        except OSError:
            pass
        raise
    return path, data


def node_nodes(nd, nid, tile_elf):
    """编译节点表条目列表（GC compile_graph 用；width<=512 恰 1 条，行为同旧 node_node）.

    每条 dict：id/elf/kernel/args/extra + GC 元数据 a_name/b_name/p_name/out（父缓冲名）/
    in_names（父缓冲，供依赖边）/aliases[(alias, parent, off_bytes)]/cfg/R/W(tile 宽)/
    length/f/params；args 里的 TMA 引用 tile 别名（无别名时即父缓冲名）。
    TMA 布局：P1={stride, R, 1}, P2={stride, R, 1, 1}, P3={Wt, 1, 1, 1}；
    desc0=A(或 B/dummy), desc1=B 或 P(rowparam), desc2=C(out)。
    v1 pointwise 宽行 width>512（task-59 ①）：按 512 列切列 tile，t>0 的 A/B/C 经
    plan `subbuf` 别名（off=t*512*elem）指向父缓冲，尾块 box=Wt 截断 load/store；
    多行 box（v2c）已被真机否定，此处不做行内多 tile（notes/xmnpu-tileir-v2.md §7）。
    row_fallback=True 节点请用 node_rows()（逐行展开）。
    """
    if _row_fallback_requested(nd):
        raise TileOpError("node_nodes: row_fallback nodes expand per row; use "
                          "node_rows()")
    lay = node_layout(nd)
    cfg, ins, out = lay["cfg"], lay["ins"], lay["out"]
    f = lay["func"]
    W, R = cfg["W"], cfg["R"]
    sa, sb, sc = cfg["sa"], cfg["sb"], cfg["sc"]
    fmt_i = T.IO_DT[cfg["in_dt"]]["tma_fmt"]
    fmt_o = T.IO_DT[cfg["out_dt"]]["tma_fmt"]
    a_name = ins[0] if cfg["uses_a"] else None
    b_name = ins[1] if cfg["uses_b"] else None
    p_name = ins[-1] if cfg.get("uses_rowparam") else None
    if f.kind == "reduce":
        # reduce v1：desc0=A 输入（base 512 宽行），desc1=A（未用但必须合法），
        # desc2=C 输出（box=1，紧凑行 stride_c）
        p1a = "%d,%d,1" % (sa, R)
        p2a = "%d,%d,1,1" % (sa, R)
        p3a = "512,1,1,1"
        p1c = "%d,%d,1" % (sc, R)
        p2c = "%d,%d,1,1" % (sc, R)
        p3c = "1,1,1,1"
        args = [
            "arg=tma:%s:%d:0:%s:%s:%s" % (a_name, fmt_i, p1a, p2a, p3a),
            "arg=tma:%s:%d:1:%s:%s:%s" % (a_name, fmt_i, p1a, p2a, p3a),
            "arg=tma:%s:%d:2:%s:%s:%s" % (out, fmt_o, p1c, p2c, p3c),
        ]
        pv = lay["params"]
        for slot in (6, 7):
            bits = T.param_bits(pv.get(slot, 0.0))
            args.append("arg=u32:%d" % bits)
        args.append("arg=u32:0")
        return [dict(id=nid, kernel=lay["kname"], elf=tile_elf, args=args,
                     extra="block=512 dispatch=%d traversal=0 shared=0x20000" % R,
                     cfg=cfg, a_name=a_name, b_name=None, p_name=None, out=out,
                     in_names=[a_name] if a_name else [],
                     length=cfg["buf_bytes_c"], R=R, W=W, f=f, params=lay["params"],
                     aliases=[], a_arg=a_name, b_arg=None, p_arg=None, out_arg=out)]
    tiles = [(0, W)] if W <= 512 else [(off, min(512, W - off)) for off in range(0, W, 512)]
    result = []
    for ti, (off_el, Wt) in enumerate(tiles):
        a_arg, b_arg, c_arg, aliases = a_name, b_name, out, []
        if off_el:
            # 列向子视图：只对 t>0 建 subbuf 别名（t=0 直接用父缓冲，与旧计划一致）
            if a_name:
                a_arg = "%s__t%d_a" % (nid, ti)
                aliases.append((a_arg, a_name, off_el * cfg["ea"]))
            if b_name:
                b_arg = "%s__t%d_b" % (nid, ti)
                aliases.append((b_arg, b_name, off_el * cfg["ea"]))
            c_arg = "%s__t%d_c" % (nid, ti)
            aliases.append((c_arg, out, off_el * cfg["ec"]))
        # 3 个 TMA 描述符：未用的 desc 指向已有 buffer（kernel 不访问，但 desc 必须合法）
        if p_name:
            # v2 rowparam：desc1 = P 缓冲 [R,kW] f32（box=kW），B 窗口 0x2000
            kw = cfg["kW"]
            d0 = (a_arg, sa, fmt_i, Wt) if a_arg else (c_arg, sc, fmt_o, Wt)
            d1 = (p_name, kw, 3, kw)
            d2 = (c_arg, sc, fmt_o, Wt)
        else:
            d0 = ((a_arg, sa, fmt_i, Wt) if a_arg else
                  ((b_arg, sb, fmt_i, Wt) if b_arg else (c_arg, sc, fmt_o, Wt)))
            d1 = ((b_arg, sb, fmt_i, Wt) if b_arg else
                  ((a_arg, sa, fmt_i, Wt) if a_arg else (c_arg, sc, fmt_o, Wt)))
            d2 = (c_arg, sc, fmt_o, Wt)
        args = []
        for gid, (buf, st, fmt, box) in enumerate((d0, d1, d2)):
            p1 = "%d,%d,1" % (st, R)
            p2 = "%d,%d,1,1" % (st, R)
            p3 = "%d,1,1,1" % box
            args.append("arg=tma:%s:%d:%d:%s:%s:%s" % (buf, fmt, gid, p1, p2, p3))
        pv = lay["params"]
        for slot in (6, 7):
            bits = T.param_bits(pv.get(slot, 0.0))
            args.append("arg=u32:%d" % bits)
        args.append("arg=u32:0")
        node_id = nid if len(tiles) == 1 else "%s_t%d" % (nid, ti)
        result.append(dict(
            id=node_id, kernel=lay["kname"], elf=tile_elf, args=args,
            extra="block=512 dispatch=%d traversal=0 shared=0x20000" % R,
            cfg=cfg, a_name=a_name, b_name=b_name, p_name=p_name, out=out,
            in_names=[x for x in (a_name, b_name, p_name) if x],
            length=cfg["buf_bytes_c"], R=R, W=Wt, f=f, params=lay["params"],
            aliases=aliases, a_arg=a_arg, b_arg=b_arg, p_arg=p_name, out_arg=c_arg))
    return result


def node_node(nd, nid, tile_elf):
    """单节点条目（旧入口，width<=512）；宽行（>512）请用 node_nodes 取全部列 tile."""
    if _row_fallback_requested(nd):
        raise TileOpError("node_node: row_fallback nodes expand per row; use "
                          "node_rows()")
    tns = node_nodes(nd, nid, tile_elf)
    if len(tns) != 1:
        raise TileOpError("node_node: width=%d expands to %d column tiles; use node_nodes()"
                          % (node_layout(nd)["cfg"]["W"], len(tns)))
    return tns[0]


def node_rows(nd, nid, tile_elf):
    """GC 节点表条目：默认等同 node_nodes()；row_fallback=True 时逐行展开.

    显式 opt-in：仅 `row_fallback: True` 的 tile_pointwise v1 节点（rows=R>=2,
    width<=512, 紧凑行 stride_*=width 元素）展开为 R 个单行单 pass 节点：
      - 单共享 row-view ELF/kernel（rows=1,width=W,stride_*=W；collect_funcs 同步）；
      - r=0 直接用父缓冲；r>=1 建行视图别名
        `<nid>__r{r}_a/_b/_p/_c`（off=r*W*ea/ec、p: r*kW*4，size=单行字节数）；
      - TMA P1=(st,1,1)、P2=(st,1,1,1)、P3=(box,1,1,1)，rowparam desc1=(p,kW,3,box=kW)；
      - extra `block=512 dispatch=1 traversal=0 shared=0x20000`；
      - in_names 仅 r=0 列父输入（producer→row0），由 GC 串行边 row{r}→row{r+1}；
      - cfg 保留原 rows=R 的父缓冲字节数（GC 注册父缓冲/add_buf 用），row_cfg 为
        单行视图 cfg；length=原输出缓冲字节数。
    """
    if not _row_fallback_requested(nd):
        return node_nodes(nd, nid, tile_elf)
    row_nd, orig, row_f, row_cfg = _row_view_nd(nd)
    lay = node_layout(row_nd)
    cfg = lay["cfg"]
    orig_cfg = orig["cfg"]
    rows = orig_cfg["R"]
    W = cfg["W"]
    sa, sb, sc = cfg["sa"], cfg["sb"], cfg["sc"]
    fmt_i = T.IO_DT[cfg["in_dt"]]["tma_fmt"]
    fmt_o = T.IO_DT[cfg["out_dt"]]["tma_fmt"]
    a_name, b_name, p_name = orig["a_name"], orig["b_name"], orig["p_name"]
    out = orig["out"]
    ea, ec = cfg["ea"], cfg["ec"]
    kw = cfg.get("kW") or 0
    result = []
    for r in range(rows):
        a_arg, b_arg, p_arg, c_arg = a_name, b_name, p_name, out
        aliases = []
        if r:
            if a_name:
                a_arg = "%s__r%d_a" % (nid, r)
                aliases.append((a_arg, a_name, r * W * ea, W * ea))
            if b_name:
                b_arg = "%s__r%d_b" % (nid, r)
                aliases.append((b_arg, b_name, r * W * ea, W * ea))
            if p_name:
                p_arg = "%s__r%d_p" % (nid, r)
                aliases.append((p_arg, p_name, r * kw * 4, kw * 4))
            c_arg = "%s__r%d_c" % (nid, r)
            aliases.append((c_arg, out, r * W * ec, W * ec))
        if p_name:
            d0 = (a_arg, sa, fmt_i, W) if a_arg else (c_arg, sc, fmt_o, W)
            d1 = (p_arg, kw, 3, kw)
            d2 = (c_arg, sc, fmt_o, W)
        else:
            d0 = ((a_arg, sa, fmt_i, W) if a_arg else
                  ((b_arg, sb, fmt_i, W) if b_arg else (c_arg, sc, fmt_o, W)))
            d1 = ((b_arg, sb, fmt_i, W) if b_arg else
                  ((a_arg, sa, fmt_i, W) if a_arg else (c_arg, sc, fmt_o, W)))
            d2 = (c_arg, sc, fmt_o, W)
        args = []
        for gid, (buf, st, fmt, box) in enumerate((d0, d1, d2)):
            p1 = "%d,%d,1" % (st, 1)
            p2 = "%d,%d,1,1" % (st, 1)
            p3 = "%d,1,1,1" % box
            args.append("arg=tma:%s:%d:%d:%s:%s:%s"
                        % (buf, fmt, gid, p1, p2, p3))
        pv = lay["params"]
        for slot in (6, 7):
            args.append("arg=u32:%d" % T.param_bits(pv.get(slot, 0.0)))
        args.append("arg=u32:0")
        in_names = [x for x in (a_name, b_name, p_name) if x] if r == 0 else []
        result.append(dict(
            id="%s__r%d" % (nid, r), kernel=lay["kname"], elf=tile_elf,
            args=args, extra="block=512 dispatch=1 traversal=0 shared=0x20000",
            cfg=orig_cfg, row_cfg=cfg, a_name=a_name, b_name=b_name,
            p_name=p_name, out=out, in_names=in_names,
            length=orig_cfg["buf_bytes_c"], R=1, W=W, f=row_f,
            params=lay["params"], aliases=aliases, a_arg=a_arg, b_arg=b_arg,
            p_arg=p_arg, out_arg=c_arg, row=r, row_count=rows))
    return result


if __name__ == "__main__":
    # 简单自检：构造一个节点，打印 ELF hash 与参考结果
    node = {"op": "tile_pointwise", "in": ["a"], "out": "y",
            "in_dtype": "f32", "out_dtype": "f16", "width": 64, "rows": 4,
            "expr": T.clamp(T.add(T.mul(T.ld("a"), T.param(6)), T.c(1.5)),
                            0.0, 6.0),
            "p6": 0.5}
    f = node_func(node)
    print("func", f.name, T.func_kernel_name(f), T.canonical_func_key(f)[:40])
    print("elf", elf_name_for({T.func_kernel_name(f): f}))
