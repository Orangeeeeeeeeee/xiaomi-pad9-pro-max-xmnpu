#!/usr/bin/env python3
"""P1: ONNX Gemm transA=1 动态 A（非常量）主机 lowering（运行时物化 A^T，复用 rank-2 Gemm 路径）。

范围：Gemm transA=1 且 A 为动态张量（图输入或上游 op 输出，逻辑 shape [K,M]、f16、
静态、rank-2）× B 常量 rank-2 [K,N]（transB=0）或 [N,K]（transB=1）→ 输出 rank-2
[M,N]，f16。动态 A 的 ready rank-2 buffer [N=K, Cp=_align(M)] 在 lowering 中经每输出行
一个 copy2d 节点转置为物理 [M, Cp=_align(K)] f16（通道零填充，零初始化 scratch），随后
复用现有 rank-2 Gemm 1x1-conv GEMM 路径——不引入新 kernel/ELF/ABI，不触设备路径。
alpha/beta/C 广播规则与 transA=0 / 常量 transA=1 完全一致；transA=0、MatMul、常量
transA=1 路径行为不变（回归：gemm_transa / gemm_rank2_m / matmul_rank2_m / matmul_batch）。

fail-closed：A 非 rank2、非 f16（f32/f64）、view 操作数、动态 B、transA∉{0,1}、非法 C、
rank-3/4 动态 A 等保留结构化诊断（E_LOWERING / E_SHAPE_INFER / E_ATTR_VALUE），不静默把
transA=1 当 0。

数值参考：独立 numpy fp64 累加 Gemm（显式 row/col/k 循环，不调用 numpy.matmul），操作数
先量化为 f16（与 NPU f16 路径一致），并与 numpy-matmul Gemm 及
onnx.reference.ReferenceEvaluator 交叉验证参考自身。容差 atol/rtol 2e-2（f16 操作数 +
累加舍入）；实际最大误差打印。上游 op（Add/Mul）情形参考按 f16 算术复现中间值。

仅主机/离线：不触设备/adb/su/NPU；不改 guard/preflight/ELF/内核库/plan ABI。
"""
from __future__ import annotations

import copy
import os
import sys
import tempfile

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import xmnpu_graph_compiler as GC  # noqa: E402
import xmnpu_lowering as L  # noqa: E402
from xmnpu_ir import XmnpuError  # noqa: E402
from xmnpu_onnx_importer import import_onnx  # noqa: E402

PASS = 0
FAIL = 0
ATOL = 2e-2
RTOL = 2e-2


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("PASS  %s" % name)
    else:
        FAIL += 1
        print("FAIL  %s  %s" % (name, detail))
    return bool(cond)


def _save_model(path, nodes, inputs, outputs, inits, opset=13, do_check=True):
    graph = helper.make_graph(
        nodes, "g",
        [helper.make_tensor_value_info(n, dt, shp) for n, dt, shp in inputs],
        [helper.make_tensor_value_info(n, dt, shp) for n, dt, shp in outputs],
        [numpy_helper.from_array(np.asarray(arr), name=nm) for nm, arr in inits.items()],
    )
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    m.ir_version = 8
    if do_check:
        onnx.checker.check_model(m)
    onnx.save(m, path)
    return path


def _ref_gemm2(a, w, c=None, alpha=1.0, beta=1.0, transA=0, transB=0):
    # Y = alpha * A' * B' + beta * C, fp64 accumulation, explicit row/col/k
    # loops (does NOT call numpy.matmul).  Operands are quantized to f16 first
    # (matching the NPU f16 path) then widened to fp64 for accumulation.
    af = np.asarray(a, dtype=np.float16).astype(np.float64)
    wf = np.asarray(w, dtype=np.float16).astype(np.float64)
    if transA:
        af = af.T
    if transB:
        wf = wf.T
    M, K = af.shape
    K2, N = wf.shape
    assert K == K2, (K, K2)
    y = np.zeros((M, N), dtype=np.float64)
    for m in range(M):
        for n in range(N):
            s = 0.0
            for k in range(K):
                s += af[m, k] * wf[k, n]
            y[m, n] = alpha * s
    if c is not None:
        cf = np.asarray(c, dtype=np.float16).astype(np.float64)
        bc = np.broadcast_to(cf, (M, N))
        y = y + beta * bc
    return y.astype(np.float32)


def _ref_gemm2_np(a, w, c=None, alpha=1.0, beta=1.0, transA=0, transB=0):
    # numpy-matmul Gemm used ONLY to cross-validate _ref_gemm2.
    x = np.asarray(a, dtype=np.float16).astype(np.float64)
    y = np.asarray(w, dtype=np.float16).astype(np.float64)
    if transA:
        x = x.T
    if transB:
        y = y.T
    out = alpha * (x @ y)
    if c is not None:
        out = out + beta * np.broadcast_to(np.asarray(c, dtype=np.float16).astype(np.float64), out.shape)
    return out.astype(np.float32)


def _ref_gemm2_refeval(model_path, feed):
    # onnx.reference.ReferenceEvaluator cross-check with dynamic f16 graph inputs.
    from onnx.reference import ReferenceEvaluator
    m = onnx.load(model_path)
    ref = ReferenceEvaluator(m)
    feed16 = {k: np.asarray(v, dtype=np.float16) for k, v in feed.items()}
    out = ref.run(None, feed16)
    if isinstance(out, dict):
        out = out["y"]
    else:
        out = out[0]
    return np.asarray(out, dtype=np.float32)


def _run_dyn_a(model_path, feed):
    # Dynamic-A Gemm: supply f16 graph inputs via hex buffers, interpret, read output.
    # feed: dict {graph_input_name: np.ndarray} with logical shapes per io_layout.
    g = import_onnx(model_path, fold_constants=True, verify=True)
    res = L.lower_graph(g, precision="f16")
    ir = copy.deepcopy(res.legacy_ir)
    for iname, arr in feed.items():
        inp = res.io_layout["inputs"][iname]
        assert inp["logical_layout"] == "NC", inp["logical_layout"]
        assert inp["physical_layout"] == "NC", inp["physical_layout"]
        N_, K_ = [int(d) for d in inp["logical_shape"]]
        Cp = int(inp["channel_pad"])
        phys = np.zeros((N_, Cp), dtype=np.float16)
        phys[:, :K_] = np.asarray(arr, dtype=np.float16)
        hit = False
        for it in ir["inputs"]:
            if it["name"] == inp["buffer"]:
                it["init"] = "hex:" + phys.tobytes().hex()
                hit = True
        assert hit, "input buffer %r not found in IR" % inp["buffer"]
    out_ent = list(res.io_layout["outputs"].values())[0]
    assert out_ent["logical_layout"] == "NC", out_ent["logical_layout"]
    assert out_ent["physical_layout"] == "NC", out_ent["physical_layout"]
    comp = GC.compile_graph(ir)
    env = GC.interpret(ir, comp)
    ob = env[out_ent["buffer"]]
    out_arr = np.frombuffer(ob, dtype=np.float16).astype(np.float32)
    Mo, No = [int(d) for d in out_ent["logical_shape"]]
    CpO = int(out_ent["channel_pad"])
    out_nc = out_arr[:Mo * CpO].reshape(Mo, CpO)[:, :No]
    return out_nc, res, out_ent


def _make_c(rng, kind, M, N):
    if kind == "omit":
        return None
    if kind == "scalar":
        return np.float16(rng.standard_normal() * 0.1)          # 0-d
    if kind == "vec":
        return (rng.standard_normal((N,)) * 0.1).astype(np.float16)
    if kind == "row1":
        return (rng.standard_normal((1, N)) * 0.1).astype(np.float16)
    if kind == "full":
        return (rng.standard_normal((M, N)) * 0.1).astype(np.float16)
    if kind == "rowm":
        return (rng.standard_normal((M, 1)) * 0.1).astype(np.float16)
    raise ValueError(kind)


def _make_dyn_a_model(tmp, *, a_shape, w, c=None, name="gtd.onnx", alpha=1.0, beta=1.0,
                      transB=0, a_source="input", up_const=None):
    # a_shape = [K, M] (stored form, transA=1).  w is [N,K] if transB else [K,N].
    # a_source:
    #   "input" -> A is graph input "a" [K,M] f16
    #   "add"   -> A = Add(x, y), x/y graph inputs [K,M] f16
    #   "mul"   -> A = Mul(x, kc), x graph input [K,M] f16, kc initializer [K,M] f16
    K, M = [int(d) for d in a_shape]
    N = int(np.asarray(w).shape[0]) if transB else int(np.asarray(w).shape[1])
    attrs = {"transA": 1}
    if transB:
        attrs["transB"] = transB
    if alpha != 1.0:
        attrs["alpha"] = alpha
    if beta != 1.0:
        attrs["beta"] = beta
    inits = {"w": np.asarray(w, np.float16)}
    if c is not None:
        inits["c"] = np.asarray(c, np.float16)
    nodes = []
    gemm_inputs = ["a", "w"] + (["c"] if c is not None else [])
    if a_source == "input":
        graph_inputs = [("a", TensorProto.FLOAT16, [K, M])]
    elif a_source == "add":
        graph_inputs = [("xa", TensorProto.FLOAT16, [K, M]), ("xb", TensorProto.FLOAT16, [K, M])]
        nodes.append(helper.make_node("Add", ["xa", "xb"], ["a"]))
    elif a_source == "mul":
        inits["kc"] = np.asarray(up_const, np.float16)
        graph_inputs = [("xa", TensorProto.FLOAT16, [K, M])]
        nodes.append(helper.make_node("Mul", ["xa", "kc"], ["a"]))
    else:
        raise ValueError(a_source)
    nodes.append(helper.make_node("Gemm", gemm_inputs, ["y"], **attrs))
    return _save_model(
        os.path.join(tmp, name), nodes, graph_inputs,
        [("y", TensorProto.FLOAT16, [M, N])], inits,
    )


def main():
    tmp = tempfile.mkdtemp(prefix="xmnpu_gemm_transa_dyn_")
    rng = np.random.default_rng(0)
    worst = 0.0
    worst_name = ""

    # 0) Reference self-check: explicit-loop fp64(f16 operands) == numpy-matmul ==
    #    ReferenceEvaluator, for transA=1 across transB / alpha / beta / C kinds.
    A0 = rng.standard_normal((3, 5), dtype=np.float32).astype(np.float16)   # [K=3, M=5]
    N0 = 4
    combos = [
        (0, 1.0, 1.0, None),
        (0, 0.5, 2.0, (rng.standard_normal((N0,)) * 0.1).astype(np.float16)),
        (1, 2.0, 1.0, np.float16(0.3)),
        (1, 0.5, 2.0, (rng.standard_normal((5, N0)) * 0.1).astype(np.float16)),
        (0, 1.0, 1.0, (rng.standard_normal((5, N0)) * 0.1).astype(np.float16)),
    ]
    ok_ref = True
    worst_np = 0.0
    worst_refe = 0.0
    for i, (tb, al, be, cc) in enumerate(combos):
        w0 = rng.standard_normal((N0, 3) if tb else (3, N0), dtype=np.float32).astype(np.float16)
        p = _make_dyn_a_model(tmp, a_shape=(3, 5), w=w0, c=cc, name="sc%d.onnx" % i,
                              alpha=al, beta=be, transB=tb, a_source="input")
        ref = _ref_gemm2(A0, w0, cc, alpha=al, beta=be, transA=1, transB=tb)
        refn = _ref_gemm2_np(A0, w0, cc, alpha=al, beta=be, transA=1, transB=tb)
        refe = _ref_gemm2_refeval(p, {"a": A0})
        e_np = float(np.max(np.abs(ref.astype(np.float64) - refn.astype(np.float64))))
        e_re = float(np.max(np.abs(refe.astype(np.float64) - ref.astype(np.float64))))
        worst_np = max(worst_np, e_np)
        worst_refe = max(worst_refe, e_re)
        if e_np >= 1e-5 or e_re >= 1e-2:
            ok_ref = False
    check("ref self-check explicit-loop Gemm(transA=1,f16) == numpy == ReferenceEvaluator",
          ok_ref, "worst_np=%.4g worst_refe=%.4g" % (worst_np, worst_refe))
    print("  [info] self-check worst: numpy=%.4g refeval=%.4g" % (worst_np, worst_refe))

    # Positive Gemm transA=1 dynamic A: (M, K, N, transB, alpha, beta, c_kind, a_source)
    # covering M=1/2/5, aligned/unaligned K (K=16, K=1, K=3), N=1/4/16, transB=0/1,
    # alpha/beta in {1/1, 0.5/2, 2/1}, C in {omit, scalar, [N], [1,N], full [M,N],
    # [M,1]} (respecting the M==1 column-bias-only restriction), A from graph input
    # and from upstream Add / Mul(const).
    cases = [
        # M, K, N, transB, alpha, beta, c_kind, a_source
        (1, 16, 4, 0, 1.0, 1.0, "omit", "input"),    # K=16 aligned, M=1
        (1, 16, 4, 1, 0.5, 2.0, "vec", "input"),     # transB=1, M=1
        (2, 16, 4, 0, 1.0, 1.0, "full", "input"),    # full [M,N] C
        (2, 3, 4, 0, 2.0, 1.0, "scalar", "input"),   # unaligned K=3, scalar C
        (2, 3, 1, 1, 1.0, 1.0, "omit", "input"),     # N=1, transB=1
        (5, 16, 16, 0, 0.5, 2.0, "row1", "input"),   # K/N=16 aligned
        (5, 1, 4, 0, 1.0, 1.0, "omit", "input"),     # K=1 edge
        (5, 16, 4, 1, 2.0, 1.0, "rowm", "input"),    # [M,1] row C, transB=1
        (3, 16, 4, 0, 1.0, 1.0, "vec", "add"),       # A = Add(x,y)
        (3, 16, 4, 1, 0.5, 2.0, "full", "add"),      # A = Add, transB=1, full C
        (2, 3, 4, 0, 1.0, 1.0, "omit", "mul"),       # A = Mul(x, const)
        (4, 16, 1, 0, 2.0, 1.0, "vec", "mul"),       # N=1, A = Mul
        (1, 3, 4, 0, 1.0, 1.0, "row1", "mul"),       # M=1, A = Mul, [1,N] C
        (5, 16, 4, 0, 0.5, 2.0, "full", "mul"),      # full C, A = Mul
    ]
    for idx, (M, K, N, tb, al, be, ck, src) in enumerate(cases):
        A = rng.standard_normal((K, M), dtype=np.float32).astype(np.float16)   # [K,M]
        w = rng.standard_normal((N, K) if tb else (K, N), dtype=np.float32).astype(np.float16)
        c = _make_c(rng, ck, M, N)
        up_const = None
        if src == "add":
            x = rng.standard_normal((K, M), dtype=np.float32).astype(np.float16)
            y = rng.standard_normal((K, M), dtype=np.float32).astype(np.float16)
            A = (x.astype(np.float16) + y.astype(np.float16))   # f16 Add reference
            feed = {"xa": x, "xb": y}
        elif src == "mul":
            x = rng.standard_normal((K, M), dtype=np.float32).astype(np.float16)
            up_const = rng.standard_normal((K, M), dtype=np.float32).astype(np.float16)
            A = (x.astype(np.float16) * up_const.astype(np.float16))  # f16 Mul reference
            feed = {"xa": x}
        else:
            feed = {"a": A}
        p = _make_dyn_a_model(tmp, a_shape=(K, M), w=w, c=c, name="pos%d.onnx" % idx,
                              alpha=al, beta=be, transB=tb, a_source=src, up_const=up_const)
        ref = _ref_gemm2(A, w, c, alpha=al, beta=be, transA=1, transB=tb)
        out, res, out_ent = _run_dyn_a(p, feed)
        e = float(np.max(np.abs(out.astype(np.float64) - ref.astype(np.float64))))
        scale = float(np.max(np.abs(ref))) if ref.size else 1.0
        ok = e <= ATOL + RTOL * scale
        if e > worst:
            worst = e
            worst_name = "M=%d,K=%d,N=%d,tb=%d,al=%g,be=%g,C=%s,src=%s" % (M, K, N, tb, al, be, ck, src)
        check("dyn A Gemm transA=1 M=%d K=%d N=%d transB=%d alpha=%g beta=%g C=%s src=%s"
              % (M, K, N, tb, al, be, ck, src), ok, "max_err=%.4g scale=%.4g" % (e, scale))

    print("  [info] worst positive max_err=%.4g (%s)" % (worst, worst_name))

    # Negative / fail-closed cases: (name, builder, expected_code, expected_substr)
    def neg_a_rank3():
        p = _save_model(os.path.join(tmp, "n_rank3.onnx"),
                        [helper.make_node("Gemm", ["a", "w"], ["y"], transA=1)],
                        [("a", TensorProto.FLOAT16, [2, 3, 2])],
                        [("y", TensorProto.FLOAT16, [3, 4])],
                        {"w": rng.standard_normal((3, 4), dtype=np.float32).astype(np.float16)},
                        do_check=False)
        return p
    def neg_a_rank4():
        p = _save_model(os.path.join(tmp, "n_rank4.onnx"),
                        [helper.make_node("Gemm", ["a", "w"], ["y"], transA=1)],
                        [("a", TensorProto.FLOAT16, [1, 2, 3, 2])],
                        [("y", TensorProto.FLOAT16, [2, 4])],
                        {"w": rng.standard_normal((3, 4), dtype=np.float32).astype(np.float16)},
                        do_check=False)
        return p
    def neg_dyn_b():
        p = _save_model(os.path.join(tmp, "n_dynb.onnx"),
                        [helper.make_node("Gemm", ["a", "b"], ["y"], transA=1)],
                        [("a", TensorProto.FLOAT16, [3, 2]), ("b", TensorProto.FLOAT16, [3, 4])],
                        [("y", TensorProto.FLOAT16, [2, 4])], {})
        return p
    def neg_transa2():
        p = _save_model(os.path.join(tmp, "n_ta2.onnx"),
                        [helper.make_node("Gemm", ["a", "w"], ["y"], transA=2)],
                        [("a", TensorProto.FLOAT16, [3, 2])],
                        [("y", TensorProto.FLOAT16, [2, 4])],
                        {"w": rng.standard_normal((3, 4), dtype=np.float32).astype(np.float16)},
                        do_check=False)
        return p
    def neg_transa_neg1():
        p = _save_model(os.path.join(tmp, "n_tam1.onnx"),
                        [helper.make_node("Gemm", ["a", "w"], ["y"], transA=-1)],
                        [("a", TensorProto.FLOAT16, [3, 2])],
                        [("y", TensorProto.FLOAT16, [2, 4])],
                        {"w": rng.standard_normal((3, 4), dtype=np.float32).astype(np.float16)},
                        do_check=False)
        return p
    def neg_bad_c():
        # M>1 with C shape [K] (not broadcastable to [M,N])
        p = _save_model(os.path.join(tmp, "n_badc.onnx"),
                        [helper.make_node("Gemm", ["a", "w", "c"], ["y"], transA=1)],
                        [("a", TensorProto.FLOAT16, [3, 2])],
                        [("y", TensorProto.FLOAT16, [2, 4])],
                        {"w": rng.standard_normal((3, 4), dtype=np.float32).astype(np.float16),
                         "c": rng.standard_normal((3,), dtype=np.float32).astype(np.float16)})
        return p
    def neg_f32_a():
        # f32 dynamic A with transA=1 -> must fail closed (contains transA=1 + constant)
        p = _save_model(os.path.join(tmp, "n_f32a.onnx"),
                        [helper.make_node("Gemm", ["a", "w"], ["y"], transA=1)],
                        [("a", TensorProto.FLOAT, [3, 2])],
                        [("y", TensorProto.FLOAT, [2, 4])],
                        {"w": rng.standard_normal((3, 4), dtype=np.float32)})
        return p
    def neg_matmul_transa():
        # MatMul does not accept transA -> importer check_attrs rejects
        p = _save_model(os.path.join(tmp, "n_mm_ta.onnx"),
                        [helper.make_node("MatMul", ["a", "b"], ["y"], transA=1)],
                        [("a", TensorProto.FLOAT16, [2, 3]), ("b", TensorProto.FLOAT16, [3, 4])],
                        [("y", TensorProto.FLOAT16, [2, 4])], {}, do_check=False)
        return p

    negs = [
        ("A rank3 rejected", neg_a_rank3, ("E_SHAPE_INFER", "E_LOWERING"), "2-D"),
        ("A rank4 rejected", neg_a_rank4, ("E_SHAPE_INFER", "E_LOWERING"), "2-D"),
        ("dynamic B rejected", neg_dyn_b, ("E_LOWERING",), "constant"),
        ("transA=2 rejected", neg_transa2, ("E_ATTR_VALUE", "E_LOWERING"), "transA"),
        ("transA=-1 rejected", neg_transa_neg1, ("E_ATTR_VALUE", "E_LOWERING"), "transA"),
        ("invalid C rejected", neg_bad_c, ("E_SHAPE_INFER",), "C"),
        ("f32 dynamic A rejected", neg_f32_a, ("E_LOWERING",), "constant"),
        ("MatMul+transA rejected", neg_matmul_transa, ("E_ATTR_VALUE", "E_LOWERING"), "transA"),
    ]
    for name, builder, codes, substr in negs:
        p = builder()
        try:
            g = import_onnx(p, fold_constants=True, verify=True)
            L.lower_graph(g, precision="f16")
            check("neg %s" % name, False, "expected failure, got success")
        except XmnpuError as exc:
            ok = (exc.code in codes) and (substr in str(exc))
            check("neg %s (%s: %s)" % (name, exc.code, substr), ok,
                  "code=%s msg=%s" % (exc.code, str(exc)[:120]))
        except Exception as exc:  # noqa: BLE001
            check("neg %s" % name, False, "unexpected %r: %s" % (type(exc), exc))

    print("RESULT: %d passed, %d failed; worst positive max_err=%.4g" % (PASS, FAIL, worst))
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())