#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P1 rank-3 NCL [N,C,L] f16 Pad —— mode="edge" 与 mode="constant"(constant_value!=0)
主机 lowering 回归测试（Q13）。

自包含：独立 numpy fp32 参考 + GC legacy-IR interpret 对拍；另附 ONNX
ReferenceEvaluator 交叉验证（少量用例）。复用 test_xmnpu_onnx_pad1d 的
numpy 参考与 staging/interpret helper（lower_and_run/check/expect_err/...）。

覆盖
- edge（L 轴）：单侧/双侧、pad=0 回归、C=5/8/16/17（对齐/非对齐）、L=1/3/7、N=2；
  并逐用例校验 pad 区与对应有效行逐位一致（纯复制应 0 误差）。
- constant_value!=0（L 轴）：cv=+1.5/-2.0/0（回归）、正负非对称 pad、N=2；
  校验 pad 区逐位等于 cv（f16 可精确表示的常量应 0 误差）。
- 链式：Conv1d→Pad→Relu / →Add / →BN1d（edge 与 nonzero），图输出 IO NCL/NHWC。
- 负例 fail-closed 并断言错误码：edge/nonzero 带 N/C pad（rank-3 NCL 与
  rank-4 NCHW）、rank-3 NLC edge/nonzero、rank-2 edge、rank-5、f64、
  负 pads、constant_value 多元素/f64 dtype、edge 节点超限、nonzero pad 超限。

仅主机/离线；不触设备/adb/su/NPU；无新 ELF/kernel/runtime/plan ABI；
不改 guard/preflight/默认行为；不改 rank-4/rank-2/NLC 与 constant-0/reflect 语义。
f16 容差：与 fp32 参考最大绝对误差 <= 2e-2（conv 累加 + f16 舍入）；
纯 pad 区（edge 复制 / nonzero 常量填充）应逐位 0 误差，逐用例打印实测。
"""

import os
import sys
import tempfile
import zlib

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import test_xmnpu_onnx_pad1d as T          # noqa: E402  (helpers + numpy refs)
import xmnpu_lowering as L                 # noqa: E402
from xmnpu_ir import XmnpuError            # noqa: E402
from xmnpu_onnx_importer import import_onnx  # noqa: E402

try:
    from onnx.reference import ReferenceEvaluator
    HAS_REF = True
except Exception:                          # pragma: no cover
    HAS_REF = False

TOL = 2e-2          # f16 vs fp32 参考容差（conv 累加 + 舍入）
EXACT = 1e-6        # 纯 pad 区逐位一致容差（f16->fp32 为精确转换）
tmp = None          # 模型/临时文件目录，main() 中设置


# ---------------------------------------------------------------- 独立参考
def ref_pad_mode(x, pads, mode, cv=0.0):
    """NCL [N,C,L] pad，pads=[n0,c0,l0,n1,c1,l1]（NCL 顺序）。
    mode='edge' -> np.pad edge；mode='constant' -> constant_values=cv。"""
    n0, c0, l0, n1, c1, l1 = pads
    x = np.asarray(x, np.float32)
    if mode == "edge":
        return np.pad(x, ((n0, n1), (c0, c1), (l0, l1)), mode="edge").astype(np.float32)
    return np.pad(x, ((n0, n1), (c0, c1), (l0, l1)),
                  mode="constant", constant_values=cv).astype(np.float32)


def conv_out_len(Lx, K, pl=1, pr=1, stride=1):
    """Conv1d 输出长度（与 lowering/模型一致）：(L+pl+pr-K)//stride+1。"""
    return (Lx + pl + pr - K) // stride + 1


# ---------------------------------------------------------------- 模型构造
def build_conv_pad(tmp, tag, x, w, b, pads, mode, cv=None):
    """Conv1d(pads=(1,1)) -> Pad(pads, mode[, cv])。文件名按 tag 唯一（避免 hash 冲突）。"""
    N, C, Lx = x.shape
    OC, Ci, K = w.shape
    inits = {"w": np.asarray(w, np.float32), "b": np.asarray(b, np.float32),
             "pads": np.asarray(pads, np.int64)}
    inputs = ["conv", "pads"]
    if cv is not None:
        inits["cv"] = np.asarray(cv, np.float32)
        inputs.append("cv")
    node2 = helper.make_node("Pad", inputs, ["y"], mode=mode)
    path = os.path.join(tmp, "cp_%s.onnx" % tag)
    T.save_model(path, [T._conv1d_node("x", "w", "b", "conv", K, (1, 1)), node2],
                 [("x", TensorProto.FLOAT, [N, C, Lx])],
                 [("y", TensorProto.FLOAT, [None, None, None])], inits)
    return path


def run_pad_case(name, N, C, Lx, OC, K, pads, mode, cv=None, tol=TOL,
                 exact_pad=False):
    """Conv1d -> Pad；与 fp32 参考对拍。exact_pad=True 时额外校验 pad 区逐位一致。
    返回实测最大误差。种子用 crc32(name) 固定（跨进程可复现，不依赖 PYTHONHASHSEED）。"""
    seed = zlib.crc32(name.encode("utf-8"))
    x = np.random.default_rng(seed).standard_normal(
        (N, C, Lx), dtype=np.float32)
    w = np.random.default_rng(zlib.crc32((name + "|w").encode("utf-8"))).standard_normal(
        (OC, C, K), dtype=np.float32)
    b = np.random.default_rng(zlib.crc32((name + "|b").encode("utf-8"))).standard_normal(
        (OC,), dtype=np.float32)
    path = build_conv_pad(tmp, name, x, w, b, pads, mode, cv)
    got, out_ent, res = T.lower_and_run(tmp, path, x)
    T.check("%s: out io NCL/NHWC" % name,
            out_ent["logical_layout"] == "NCL" and out_ent["physical_layout"] == "NHWC",
            "out=%s" % out_ent)
    ref_conv = T.ref_conv1d(x, w, b, pads=(1, 1))
    ref = ref_pad_mode(ref_conv, pads, mode, cv=0.0 if cv is None else cv)
    err = float(np.max(np.abs(got - ref))) if got.shape == ref.shape else float("inf")
    T.MAX_ERR = max(T.MAX_ERR, err)
    T.check("%s: shape %s" % (name, list(ref.shape)), got.shape == ref.shape,
            "got %s ref %s" % (got.shape, ref.shape))
    T.check("%s: max abs err %.6f <= %.4f" % (name, err, tol), err <= tol,
            "err=%.6f" % err)
    if exact_pad:
        n0, c0, l0, n1, c1, l1 = pads
        OL = ref.shape[2]
        maxdev = 0.0
        if mode == "edge":
            if l0 > 0:   # 前端 pad 复制首个有效行（L 位置 l0）
                maxdev = max(maxdev, float(np.max(np.abs(got[:, :, :l0] - got[:, :, l0:l0 + 1]))))
            if l1 > 0:   # 后端 pad 复制末个有效行（L 位置 OL-l1-1）
                maxdev = max(maxdev, float(np.max(np.abs(got[:, :, OL - l1:] - got[:, :, OL - l1 - 1:OL - l1]))))
        else:            # nonzero：pad 区逐位等于 cv
            if l0 > 0:
                maxdev = max(maxdev, float(np.max(np.abs(got[:, :, :l0] - cv))))
            if l1 > 0:
                maxdev = max(maxdev, float(np.max(np.abs(got[:, :, OL - l1:] - cv))))
        T.MAX_ERR = max(T.MAX_ERR, maxdev)
        T.check("%s: pad region bitwise-exact maxdev %.2e <= %.0e" % (name, maxdev, EXACT),
                maxdev <= EXACT, "maxdev=%.3e" % maxdev)
    return err


def run_chain_case(name, make):
    """make() -> (model_path, input_x, fp32_reference)。对拍 + IO 校验。"""
    path, x, ref = make()
    got, out_ent, res = T.lower_and_run(tmp, path, x)
    T.check("%s: out io NCL/NHWC" % name,
            out_ent["logical_layout"] == "NCL" and out_ent["physical_layout"] == "NHWC",
            "out=%s" % out_ent)
    ref = np.asarray(ref, np.float32)
    err = float(np.max(np.abs(got - ref))) if got.shape == ref.shape else float("inf")
    T.MAX_ERR = max(T.MAX_ERR, err)
    T.check("%s: shape %s" % (name, list(ref.shape)), got.shape == ref.shape,
            "got %s ref %s" % (got.shape, ref.shape))
    T.check("%s: max abs err %.6f <= %.4f" % (name, err, TOL), err <= TOL, "err=%.6f" % err)


def expect_lower_err(name, build, code_substr):
    """build() 构造模型并 import+lower；断言抛出含 code_substr 的 XmnpuError。"""
    def fn():
        path = build()
        g = import_onnx(path, fold_constants=True, verify=True)
        L.lower_graph(g, precision="f16")
    T.expect_err(name, fn, code_substr)


def main():
    global tmp
    tmp = tempfile.mkdtemp(prefix="xmnpu_pad1d_modes_")

    print("== 1) edge 模式（L 轴）正例 ==")
    # 单侧前 pad
    run_pad_case("edge_L_front", 1, 4, 5, 4, 3, [0, 0, 2, 0, 0, 0], "edge", exact_pad=True)
    # 单侧后 pad
    run_pad_case("edge_L_back", 1, 4, 5, 4, 3, [0, 0, 0, 0, 0, 3], "edge", exact_pad=True)
    # 双侧非对称
    run_pad_case("edge_L_both_asym", 1, 5, 6, 5, 3, [0, 0, 1, 0, 0, 2], "edge", exact_pad=True)
    # pad=0 回归（恒等，验证 edge 路径不破坏零 pad）
    run_pad_case("edge_pad0_identity", 1, 4, 5, 4, 3, [0, 0, 0, 0, 0, 0], "edge")
    # C 对齐/非对齐：5/8/16/17
    run_pad_case("edge_C5", 1, 5, 5, 5, 3, [0, 0, 1, 0, 0, 1], "edge", exact_pad=True)
    run_pad_case("edge_C8", 1, 8, 5, 8, 3, [0, 0, 1, 0, 0, 1], "edge", exact_pad=True)
    run_pad_case("edge_C16", 1, 16, 5, 16, 3, [0, 0, 1, 0, 0, 1], "edge", exact_pad=True)
    run_pad_case("edge_C17", 1, 17, 5, 17, 3, [0, 0, 1, 0, 0, 1], "edge", exact_pad=True)
    # L=1/3/7
    run_pad_case("edge_L1", 1, 4, 1, 4, 3, [0, 0, 1, 0, 0, 1], "edge", exact_pad=True)
    run_pad_case("edge_L3", 1, 4, 3, 4, 3, [0, 0, 1, 0, 0, 1], "edge", exact_pad=True)
    run_pad_case("edge_L7", 1, 4, 7, 4, 3, [0, 0, 2, 0, 0, 1], "edge", exact_pad=True)
    # N=2 批量
    run_pad_case("edge_N2", 2, 4, 5, 4, 3, [0, 0, 1, 0, 0, 2], "edge", exact_pad=True)

    print("== 2) constant_value!=0（L 轴）正例 ==")
    run_pad_case("nonzero_cv_p1.5", 1, 4, 5, 4, 3, [0, 0, 2, 0, 0, 1], "constant",
                 cv=1.5, exact_pad=True)
    run_pad_case("nonzero_cv_m2.0", 1, 4, 5, 4, 3, [0, 0, 1, 0, 0, 2], "constant",
                 cv=-2.0, exact_pad=True)
    # cv=0 回归（走 zero 路径，语义不变）
    run_pad_case("nonzero_cv0_regression", 1, 4, 5, 4, 3, [0, 0, 1, 0, 0, 1], "constant",
                 cv=0.0)
    # 非对称正负 pad + N=2
    run_pad_case("nonzero_asym_N2", 2, 5, 6, 5, 3, [0, 0, 3, 0, 0, 2], "constant",
                 cv=1.5, exact_pad=True)
    # 仅前 pad / 仅后 pad
    run_pad_case("nonzero_front_only", 1, 4, 5, 4, 3, [0, 0, 4, 0, 0, 0], "constant",
                 cv=-2.0, exact_pad=True)
    run_pad_case("nonzero_back_only", 1, 4, 5, 4, 3, [0, 0, 0, 0, 0, 4], "constant",
                 cv=1.5, exact_pad=True)

    print("== 3) 链式（edge / nonzero 下游） ==")

    def make_conv_pad_relu_edge():
        N, C, Lx = 1, 4, 5
        x = np.random.default_rng(101).standard_normal((N, C, Lx), dtype=np.float32)
        w = np.random.default_rng(102).standard_normal((5, C, 3), dtype=np.float32)
        b = np.random.default_rng(103).standard_normal((5,), dtype=np.float32)
        pads = [0, 0, 1, 0, 0, 2]
        path = build_conv_pad(tmp, "chain_relu_edge", x, w, b, pads, "edge")
        # 重建带 Relu 的图
        inits = {"w": w, "b": b, "pads": np.asarray(pads, np.int64)}
        nodes = [T._conv1d_node("x", "w", "b", "c1", 3, (1, 1)),
                 helper.make_node("Pad", ["c1", "pads"], ["p"], mode="edge"),
                 helper.make_node("Relu", ["p"], ["y"])]
        path = os.path.join(tmp, "chain_conv_pad_relu_edge.onnx")
        T.save_model(path, nodes, [("x", TensorProto.FLOAT, [N, C, Lx])],
                     [("y", TensorProto.FLOAT, [None, None, None])], inits)
        c1 = T.ref_conv1d(x, w, b, pads=(1, 1))
        ref = T.ref_relu(ref_pad_mode(c1, pads, "edge"))
        return path, x, ref

    def make_conv_pad_add_nonzero():
        N, C, Lx = 1, 4, 5
        x = np.random.default_rng(201).standard_normal((N, C, Lx), dtype=np.float32)
        w = np.random.default_rng(202).standard_normal((4, C, 3), dtype=np.float32)
        b = np.random.default_rng(203).standard_normal((4,), dtype=np.float32)
        addv = np.random.default_rng(204).standard_normal((1, 4, 1), dtype=np.float32)
        pads = [0, 0, 1, 0, 0, 1]
        cv = 1.5
        inits = {"w": w, "b": b, "pads": np.asarray(pads, np.int64),
                 "cv": np.asarray(cv, np.float32), "addv": addv}
        nodes = [T._conv1d_node("x", "w", "b", "c1", 3, (1, 1)),
                 helper.make_node("Pad", ["c1", "pads", "cv"], ["p"], mode="constant"),
                 helper.make_node("Add", ["p", "addv"], ["y"])]
        path = os.path.join(tmp, "chain_conv_pad_add_nonzero.onnx")
        T.save_model(path, nodes, [("x", TensorProto.FLOAT, [N, C, Lx])],
                     [("y", TensorProto.FLOAT, [None, None, None])], inits)
        c1 = T.ref_conv1d(x, w, b, pads=(1, 1))
        ref = ref_pad_mode(c1, pads, "constant", cv) + addv
        return path, x, ref

    def make_conv_pad_bn_nonzero():
        N, C, Lx = 1, 4, 5
        x = np.random.default_rng(301).standard_normal((N, C, Lx), dtype=np.float32)
        w = np.random.default_rng(302).standard_normal((6, C, 3), dtype=np.float32)
        b = np.random.default_rng(303).standard_normal((6,), dtype=np.float32)
        OC = 6
        pads = [0, 0, 1, 0, 0, 1]
        cv = -2.0
        scale = np.random.default_rng(304).standard_normal((OC,), dtype=np.float32)
        bias = np.random.default_rng(305).standard_normal((OC,), dtype=np.float32)
        mean = np.random.default_rng(306).standard_normal((OC,), dtype=np.float32)
        var = np.abs(np.random.default_rng(307).standard_normal((OC,), dtype=np.float32)) + 0.5
        inits = {"w": w, "b": b, "pads": np.asarray(pads, np.int64),
                 "cv": np.asarray(cv, np.float32),
                 "scale": scale, "bias": bias, "mean": mean, "var": var}
        nodes = [T._conv1d_node("x", "w", "b", "c1", 3, (1, 1)),
                 helper.make_node("Pad", ["c1", "pads", "cv"], ["p"], mode="constant"),
                 helper.make_node("BatchNormalization", ["p", "scale", "bias", "mean", "var"],
                                  ["y"], epsilon=1e-5)]
        path = os.path.join(tmp, "chain_conv_pad_bn_nonzero.onnx")
        T.save_model(path, nodes, [("x", TensorProto.FLOAT, [N, C, Lx])],
                     [("y", TensorProto.FLOAT, [None, None, None])], inits)
        c1 = T.ref_conv1d(x, w, b, pads=(1, 1))
        ref = T.ref_bn1d(ref_pad_mode(c1, pads, "constant", cv), scale, bias, mean, var, eps=1e-5)
        return path, x, ref

    run_chain_case("Conv1d_PadEdge_Relu", make_conv_pad_relu_edge)
    run_chain_case("Conv1d_PadNonzero_Add", make_conv_pad_add_nonzero)
    run_chain_case("Conv1d_PadNonzero_BN1d", make_conv_pad_bn_nonzero)

    print("== 4) ONNX ReferenceEvaluator 交叉验证（静态 shape） ==")
    if HAS_REF:
        def re_cross(name, N, C, Lx, OC, K, pads, mode, cv=None):
            x = np.random.default_rng(900).standard_normal((N, C, Lx), dtype=np.float32)
            w = np.random.default_rng(901).standard_normal((OC, C, K), dtype=np.float32)
            b = np.random.default_rng(902).standard_normal((OC,), dtype=np.float32)
            convOL = conv_out_len(Lx, K)
            OL = convOL + pads[2] + pads[5]
            inits = {"w": w, "b": b, "pads": np.asarray(pads, np.int64)}
            inputs = ["conv", "pads"]
            if cv is not None:
                inits["cv"] = np.asarray(cv, np.float32)
                inputs.append("cv")
            nodes = [T._conv1d_node("x", "w", "b", "conv", K, (1, 1)),
                     helper.make_node("Pad", inputs, ["y"], mode=mode)]
            path = os.path.join(tmp, "re_%s.onnx" % name)
            T.save_model(path, nodes, [("x", TensorProto.FLOAT, [N, C, Lx])],
                         [("y", TensorProto.FLOAT, [N, OC, OL])], inits)
            ref_eval = ReferenceEvaluator(path)
            re_out = ref_eval.run(None, {"x": x})[0]
            np_ref = ref_pad_mode(T.ref_conv1d(x, w, b, pads=(1, 1)), pads, mode,
                                  cv=0.0 if cv is None else cv)
            err = float(np.max(np.abs(re_out - np_ref))) if re_out.shape == np_ref.shape else float("inf")
            T.MAX_ERR = max(T.MAX_ERR, err)
            T.check("RE %s: shape %s" % (name, list(np_ref.shape)),
                    re_out.shape == np_ref.shape, "re %s ref %s" % (re_out.shape, np_ref.shape))
            T.check("RE %s: max abs err %.6f <= %.4f" % (name, err, TOL), err <= TOL,
                    "err=%.6f" % err)

        re_cross("edge", 1, 4, 5, 4, 3, [0, 0, 1, 0, 0, 2], "edge")
        re_cross("nonzero", 1, 4, 5, 4, 3, [0, 0, 2, 0, 0, 1], "constant", cv=1.5)
    else:
        print("  (onnx.reference 不可用，跳过 ReferenceEvaluator 交叉验证)")

    print("== 5) 负例 fail-closed ==")

    def _mk_conv_pad(pads, mode, cv=None, N=1, C=4, Lx=5, OC=4, K=3, tag="neg"):
        x = np.random.default_rng(7).standard_normal((N, C, Lx), dtype=np.float32)
        w = np.random.default_rng(8).standard_normal((OC, C, K), dtype=np.float32)
        b = np.random.default_rng(9).standard_normal((OC,), dtype=np.float32)
        inits = {"w": w, "b": b, "pads": np.asarray(pads, np.int64)}
        inputs = ["c1", "pads"]
        if cv is not None:
            inits["cv"] = np.asarray(cv, np.float32)
            inputs.append("cv")
        nodes = [T._conv1d_node("x", "w", "b", "c1", K, (1, 1)),
                 helper.make_node("Pad", inputs, ["y"], mode=mode)]
        path = os.path.join(tmp, "%s.onnx" % tag)
        T.save_model(path, nodes, [("x", TensorProto.FLOAT, [N, C, Lx])],
                     [("y", TensorProto.FLOAT, [None, None, None])], inits)
        return path

    # rank-3 NCL：edge/nonzero 带 N/C pad -> E_LOWERING
    expect_lower_err("neg: edge N pad (NCL) -> E_LOWERING",
                     lambda: _mk_conv_pad([1, 0, 1, 0, 0, 1], "edge", tag="neg_edge_N"),
                     "E_LOWERING")
    expect_lower_err("neg: edge C pad (NCL) -> E_LOWERING",
                     lambda: _mk_conv_pad([0, 1, 1, 0, 0, 1], "edge", tag="neg_edge_C"),
                     "E_LOWERING")
    expect_lower_err("neg: nonzero N pad (NCL) -> E_LOWERING",
                     lambda: _mk_conv_pad([1, 0, 1, 0, 0, 1], "constant", cv=1.5, tag="neg_nz_N"),
                     "E_LOWERING")
    expect_lower_err("neg: nonzero C pad (NCL) -> E_LOWERING",
                     lambda: _mk_conv_pad([0, 1, 1, 0, 0, 1], "constant", cv=1.5, tag="neg_nz_C"),
                     "E_LOWERING")

    # rank-4 NCHW：Q14 已支持 H/W 轴 edge/nonzero；N/C pad 仍 fail-closed（行为不变）
    def _mk_rank4_badpad(mode, pads, out_shape, cv=None, tag="neg_r4"):
        inits = {"pads": np.asarray(pads, np.int64)}
        inputs = ["x", "pads"]
        if cv is not None:
            inits["cv"] = np.asarray(cv, np.float32)
            inputs.append("cv")
        nodes = [helper.make_node("Pad", inputs, ["y"], mode=mode)]
        path = os.path.join(tmp, "%s.onnx" % tag)
        T.save_model(path, nodes, [("x", TensorProto.FLOAT, [1, 3, 4, 4])],
                     [("y", TensorProto.FLOAT, out_shape)], inits)
        return path

    expect_lower_err("neg: rank-4 edge N pad -> E_LOWERING",
                     lambda: _mk_rank4_badpad("edge", [1, 0, 0, 0, 1, 0, 1, 0],
                                              [3, 3, 5, 4], tag="neg_r4_edge_N"),
                     "E_LOWERING")
    expect_lower_err("neg: rank-4 nonzero C pad -> E_LOWERING",
                     lambda: _mk_rank4_badpad("constant", [0, 1, 1, 0, 1, 0, 1, 0],
                                              [2, 4, 6, 4], cv=1.5, tag="neg_r4_nz_C"),
                     "E_LOWERING")

    # rank-3 NLC（裸 [N,L,C] 输入）：edge/nonzero 仍 fail-closed
    def _mk_nlc(mode, cv=None, tag="neg_nlc"):
        pads = [0, 1, 0, 0, 1, 0]  # NLC 顺序：L pad
        inits = {"pads": np.asarray(pads, np.int64)}
        inputs = ["x", "pads"]
        if cv is not None:
            inits["cv"] = np.asarray(cv, np.float32)
            inputs.append("cv")
        nodes = [helper.make_node("Pad", inputs, ["y"], mode=mode)]
        path = os.path.join(tmp, "%s.onnx" % tag)
        T.save_model(path, nodes, [("x", TensorProto.FLOAT, [1, 4, 3])],
                     [("y", TensorProto.FLOAT, [1, 6, 3])], inits)
        return path

    expect_lower_err("neg: rank-3 NLC edge -> E_LOWERING",
                     lambda: _mk_nlc("edge", tag="neg_nlc_edge"), "E_LOWERING")
    expect_lower_err("neg: rank-3 NLC nonzero -> E_LOWERING",
                     lambda: _mk_nlc("constant", cv=1.5, tag="neg_nlc_nz"), "E_LOWERING")

    # rank-2 NC：edge 仍 fail-closed
    def _mk_rank2(tag="neg_r2"):
        pads = [0, 1, 0, 1]
        inits = {"pads": np.asarray(pads, np.int64)}
        nodes = [helper.make_node("Pad", ["x", "pads"], ["y"], mode="edge")]
        path = os.path.join(tmp, "%s.onnx" % tag)
        T.save_model(path, nodes, [("x", TensorProto.FLOAT, [1, 4])],
                     [("y", TensorProto.FLOAT, [1, 6])], inits)
        return path

    expect_lower_err("neg: rank-2 edge -> E_LOWERING",
                     lambda: _mk_rank2(), "E_LOWERING")

    # rank-5 -> E_LOWERING
    def _mk_rank5():
        pads = [0, 0, 0, 1, 0, 0, 0, 1, 0, 0]
        inits = {"pads": np.asarray(pads, np.int64)}
        nodes = [helper.make_node("Pad", ["x", "pads"], ["y"], mode="constant")]
        path = os.path.join(tmp, "neg_rank5.onnx")
        T.save_model(path, nodes, [("x", TensorProto.FLOAT, [1, 2, 1, 3, 1])],
                     [("y", TensorProto.FLOAT, [None] * 5)], inits)
        return path

    expect_lower_err("neg: rank-5 -> E_LOWERING", lambda: _mk_rank5(), "E_LOWERING")

    # f64 (DOUBLE) -> fail-closed
    def _mk_f64():
        pads = [0, 0, 1, 0, 0, 1]
        inits = {"pads": np.asarray(pads, np.int64)}
        nodes = [helper.make_node("Pad", ["x", "pads"], ["y"], mode="edge")]
        path = os.path.join(tmp, "neg_f64.onnx")
        T.save_model(path, nodes, [("x", TensorProto.DOUBLE, [1, 4, 5])],
                     [("y", TensorProto.DOUBLE, [None, None, None])], inits)
        return path

    expect_lower_err("neg: f64 edge -> fail-closed", lambda: _mk_f64(), "E_")

    # 负 pads -> E_ATTR_VALUE（importer 捕获）
    def _mk_negpads():
        return _mk_conv_pad([0, 0, -1, 0, 0, 1], "constant", tag="neg_negpads")

    expect_lower_err("neg: negative pads -> E_ATTR_VALUE", lambda: _mk_negpads(), "E_ATTR_VALUE")

    # constant_value 多元素 -> E_SHAPE_INFER（importer 捕获）
    def _mk_cv_multi():
        x = np.random.default_rng(11).standard_normal((1, 4, 5), dtype=np.float32)
        w = np.random.default_rng(12).standard_normal((4, 4, 3), dtype=np.float32)
        b = np.random.default_rng(13).standard_normal((4,), dtype=np.float32)
        inits = {"w": w, "b": b, "pads": np.asarray([0, 0, 1, 0, 0, 1], np.int64),
                 "cv": np.asarray([1.5, 2.0], np.float32)}
        nodes = [T._conv1d_node("x", "w", "b", "c1", 3, (1, 1)),
                 helper.make_node("Pad", ["c1", "pads", "cv"], ["y"], mode="constant")]
        path = os.path.join(tmp, "neg_cv_multi.onnx")
        T.save_model(path, nodes, [("x", TensorProto.FLOAT, [1, 4, 5])],
                     [("y", TensorProto.FLOAT, [None, None, None])], inits)
        return path

    expect_lower_err("neg: constant_value multi-element -> E_SHAPE_INFER",
                     lambda: _mk_cv_multi(), "E_SHAPE_INFER")

    # constant_value f64 dtype 不匹配 -> E_DTYPE
    def _mk_cv_f64():
        x = np.random.default_rng(14).standard_normal((1, 4, 5), dtype=np.float32)
        w = np.random.default_rng(15).standard_normal((4, 4, 3), dtype=np.float32)
        b = np.random.default_rng(16).standard_normal((4,), dtype=np.float32)
        inits = {"w": w, "b": b, "pads": np.asarray([0, 0, 1, 0, 0, 1], np.int64),
                 "cv": np.asarray(1.5, np.float64)}
        nodes = [T._conv1d_node("x", "w", "b", "c1", 3, (1, 1)),
                 helper.make_node("Pad", ["c1", "pads", "cv"], ["y"], mode="constant")]
        path = os.path.join(tmp, "neg_cv_f64.onnx")
        T.save_model(path, nodes, [("x", TensorProto.FLOAT, [1, 4, 5])],
                     [("y", TensorProto.FLOAT, [None, None, None])], inits)
        return path

    expect_lower_err("neg: constant_value f64 dtype -> E_DTYPE",
                     lambda: _mk_cv_f64(), "E_DTYPE")

    # edge 节点超限（N=2000, OL=100 -> bands*(N+1)>4096）-> E_LOWERING
    def _mk_edge_overlimit():
        x = np.random.default_rng(17).standard_normal((2000, 4, 5), dtype=np.float32)
        w = np.random.default_rng(18).standard_normal((4, 4, 3), dtype=np.float32)
        b = np.random.default_rng(19).standard_normal((4,), dtype=np.float32)
        inits = {"w": w, "b": b, "pads": np.asarray([0, 0, 40, 0, 0, 55], np.int64)}
        nodes = [T._conv1d_node("x", "w", "b", "c1", 3, (1, 1)),
                 helper.make_node("Pad", ["c1", "pads"], ["y"], mode="edge")]
        path = os.path.join(tmp, "neg_edge_overlimit.onnx")
        T.save_model(path, nodes, [("x", TensorProto.FLOAT, [2000, 4, 5])],
                     [("y", TensorProto.FLOAT, [2000, 4, 100])], inits)
        return path

    expect_lower_err("neg: edge node over-limit -> E_LOWERING",
                     lambda: _mk_edge_overlimit(), "E_LOWERING")

    # nonzero pad 超限（pl0+pl1=70000>65535）-> E_LOWERING
    def _mk_nz_overlimit():
        x = np.random.default_rng(20).standard_normal((1, 4, 5), dtype=np.float32)
        w = np.random.default_rng(21).standard_normal((4, 4, 3), dtype=np.float32)
        b = np.random.default_rng(22).standard_normal((4,), dtype=np.float32)
        inits = {"w": w, "b": b, "pads": np.asarray([0, 0, 40000, 0, 0, 30000], np.int64),
                 "cv": np.asarray(1.5, np.float32)}
        nodes = [T._conv1d_node("x", "w", "b", "c1", 3, (1, 1)),
                 helper.make_node("Pad", ["c1", "pads", "cv"], ["y"], mode="constant")]
        path = os.path.join(tmp, "neg_nz_overlimit.onnx")
        T.save_model(path, nodes, [("x", TensorProto.FLOAT, [1, 4, 5])],
                     [("y", TensorProto.FLOAT, [1, 4, 70005])], inits)
        return path

    expect_lower_err("neg: nonzero pad over-limit -> E_LOWERING",
                     lambda: _mk_nz_overlimit(), "E_LOWERING")

    print("\n实测最大绝对误差（全部用例，含 pad 区逐位偏差）: %.6f" % T.MAX_ERR)
    print("RESULT: %d passed, %d failed" % (T.PASS, T.FAIL))
    return 0 if T.FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
