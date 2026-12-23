#!/usr/bin/env python3
"""导出一批控制流无关、非 CNN 的小型 ONNX 模型（xmnpu v1.0 P4 真实性补齐）。

这些模型完全在本仓库内用固定种子生成，不包含任何第三方权重；ONNX 计算图
使用 opset 13、全静态 shape、无 If/Loop/Scan/动态维度。用途：
  * 覆盖 MLP / 纯注意力池化 / 序列标注（rank-3）/ embedding 等非 CNN 家族与
    非 NCHW 4D 形状；
  * 作为 xmnpu 编译器“通用性”的客观模型库成员（manifest/models.json/golden）。

来源与许可：
  * 生成脚本即来源（models/export_noncnn_models.py），权重由 NumPy 默认 RNG
    按固定 seed 产生；
  * 模型为仓库内原始合成模型，无第三方数据/模型/权重；本仓库未附 LICENSE 文件，
    因此不对这些合成模型另行授予许可（与仓库现有许可状态一致）。

用法：
  tools/mlvenv/bin/python models/export_noncnn_models.py [--only id,id] [--out-dir models/onnx]
  tools/mlvenv/bin/python models/export_noncnn_models.py --list
"""
import argparse
import json
import os
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_OUT = os.path.join(ROOT, "models", "onnx")
OPSET = 13
IR_VERSION = 7
LICENSE = ("in-repo generated (original synthetic ONNX; deterministic seeded weights; "
           "no third-party data/model/weights); repository has no LICENSE file "
           "(no separate license granted)")
SOURCE_SCRIPT = "models/export_noncnn_models.py"


def _f32(name, arr):
    return numpy_helper.from_array(np.asarray(arr, dtype=np.float32), name=name)


def _linear(rng, fan_in, fan_out, *, gain=1.0):
    return (rng.standard_normal((fan_in, fan_out)) *
            gain / np.sqrt(max(1, fan_in))).astype(np.float32)


def _gemm_weight(rng, fan_in, fan_out, *, gain=1.0):
    """Gemm(transB=1) 的 B 形状为 [fan_out, fan_in]（ONNX 约定 B 转置后乘 A）。"""
    return (rng.standard_normal((fan_out, fan_in)) *
            gain / np.sqrt(max(1, fan_in))).astype(np.float32)


def _gemm_node(name, a, weight, bias, out):
    return helper.make_node("Gemm", [a, weight, bias], [out], name=name,
                            alpha=1.0, beta=1.0, transA=0, transB=1)


def _model(graph_name, nodes, inputs, outputs, initializers, doc_string):
    graph = helper.make_graph(nodes, graph_name, inputs, outputs, initializer=initializers)
    model = helper.make_model(
        graph,
        producer_name="xmnpu-noncnn-export",
        producer_version="1.0",
        domain="",
        model_version=1,
        doc_string=doc_string,
        opset_imports=[helper.make_opsetid("", OPSET)],
        ir_version=IR_VERSION,
    )
    onnx.checker.check_model(model)
    return model


def build_mlp_tabular(seed=20261223, **_kw):
    """2 隐藏层 MLP 表格分类器：rank-2 [1,32] -> [1,10] 概率。

    32 -> 64 -> 32 -> 10，Gemm(transB=1) + Relu + Softmax(axis=1)。
    """
    rng = np.random.default_rng(seed)
    inits = [
        _f32("W1", _gemm_weight(rng, 32, 64)), _f32("b1", np.zeros(64, np.float32)),
        _f32("W2", _gemm_weight(rng, 64, 32)), _f32("b2", np.zeros(32, np.float32)),
        _f32("W3", _gemm_weight(rng, 32, 10, gain=0.5)), _f32("b3", np.zeros(10, np.float32)),
    ]
    nodes = [
        _gemm_node("gemm1", "features", "W1", "b1", "h1"),
        helper.make_node("Relu", ["h1"], ["a1"], name="relu1"),
        _gemm_node("gemm2", "a1", "W2", "b2", "h2"),
        helper.make_node("Relu", ["h2"], ["a2"], name="relu2"),
        _gemm_node("gemm3", "a2", "W3", "b3", "logits"),
        helper.make_node("Softmax", ["logits"], ["probs"], name="softmax", axis=1),
    ]
    inputs = [helper.make_tensor_value_info("features", TensorProto.FLOAT, [1, 32])]
    outputs = [helper.make_tensor_value_info("probs", TensorProto.FLOAT, [1, 10])]
    return _model("mlp_tabular", nodes, inputs, outputs, inits,
                  "P4 non-CNN: 2-hidden-layer tabular MLP classifier (rank-2 IO).")


def build_attn_pool(seed=20261224, **_kw):
    """固定键/值的注意力池化 + 残差：rank-2 [1,16] -> [1,16]。

    score = query @ K^T (K 固定 [16,16]) -> Softmax(axis=1) -> @ V
    out = Relu(query + context)。所有特征维均为 16（避免 padding 语义歧义）。
    """
    rng = np.random.default_rng(seed)
    inits = [
        _f32("K", _gemm_weight(rng, 16, 16)), _f32("V", _gemm_weight(rng, 16, 16)),
        _f32("zero_bias_16", np.zeros(16, np.float32)),
    ]
    nodes = [
        _gemm_node("score_gemm", "query", "K", "zero_bias_16", "scores"),
        helper.make_node("Softmax", ["scores"], ["attn"], name="attn_softmax", axis=1),
        _gemm_node("ctx_gemm", "attn", "V", "zero_bias_16", "context"),
        helper.make_node("Add", ["query", "context"], ["sum"], name="residual_add"),
        helper.make_node("Relu", ["sum"], ["embedding"], name="out_relu"),
    ]
    inputs = [helper.make_tensor_value_info("query", TensorProto.FLOAT, [1, 16])]
    outputs = [helper.make_tensor_value_info("embedding", TensorProto.FLOAT, [1, 16])]
    return _model("attn_pool", nodes, inputs, outputs, inits,
                  "P4 non-CNN: fixed-key/value attention pooling + residual (rank-2 IO).")


def build_seq_tagging_mlp(seed=20261225, **_kw):
    """定长 token 标注 MLP：rank-3 [1,16,8] -> [1,16,2] 标签 logits。

    Flatten(axis=1) [1,128] -> Gemm [128,64] -> Relu -> Gemm [64,32] -> Reshape [1,16,2]。
    """
    rng = np.random.default_rng(seed)
    inits = [
        _f32("W1", _gemm_weight(rng, 128, 64)), _f32("b1", np.zeros(64, np.float32)),
        _f32("W2", _gemm_weight(rng, 64, 32, gain=0.5)), _f32("b2", np.zeros(32, np.float32)),
        numpy_helper.from_array(np.asarray([1, 16, 2], dtype=np.int64), name="out_shape"),
    ]
    nodes = [
        helper.make_node("Flatten", ["token_emb"], ["flat"], name="flatten", axis=1),
        _gemm_node("gemm1", "flat", "W1", "b1", "h1"),
        helper.make_node("Relu", ["h1"], ["a1"], name="relu1"),
        _gemm_node("gemm2", "a1", "W2", "b2", "logits_flat"),
        helper.make_node("Reshape", ["logits_flat", "out_shape"], ["logits"], name="reshape"),
    ]
    inputs = [helper.make_tensor_value_info("token_emb", TensorProto.FLOAT, [1, 16, 8])]
    outputs = [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 16, 2])]
    return _model("seq_tagging_mlp", nodes, inputs, outputs, inits,
                  "P4 non-CNN: fixed-length token tagging MLP (rank-3 inputs).")


def build_wide_deep_rec(seed=20261227, **_kw):
    """Wide & Deep 多任务推荐排序器：rank-2 [1,48] -> [1,16] logits。

    wide 分支 Gemm [48,16]；deep 分支 Gemm [48,32] -> Relu -> Gemm [32,16]；
    两分支 Add。无卷积、无控制流，全部维度为 16 的倍数。
    """
    rng = np.random.default_rng(seed)
    inits = [
        _f32("W_wide", _gemm_weight(rng, 48, 16)),
        _f32("b_wide", np.zeros(16, np.float32)),
        _f32("W_deep1", _gemm_weight(rng, 48, 32)),
        _f32("b_deep1", np.zeros(32, np.float32)),
        _f32("W_deep2", _gemm_weight(rng, 32, 16, gain=0.5)),
        _f32("b_deep2", np.zeros(16, np.float32)),
    ]
    nodes = [
        _gemm_node("wide_gemm", "user_features", "W_wide", "b_wide", "wide"),
        _gemm_node("deep_gemm1", "user_features", "W_deep1", "b_deep1", "deep_h"),
        helper.make_node("Relu", ["deep_h"], ["deep_a"], name="deep_relu"),
        _gemm_node("deep_gemm2", "deep_a", "W_deep2", "b_deep2", "deep"),
        helper.make_node("Add", ["wide", "deep"], ["logits"], name="wide_deep_add"),
    ]
    inputs = [helper.make_tensor_value_info("user_features", TensorProto.FLOAT, [1, 48])]
    outputs = [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 16])]
    return _model("wide_deep_rec", nodes, inputs, outputs, inits,
                  "P4 non-CNN: wide & deep multi-task recommender ranker (rank-2 IO).")


def build_embedding_lookup(seed=20261226, **_kw):
    """int64 token id 嵌入查表：Gather(axis=0) [64,8] -> [1,8,8]。

    该模型覆盖非浮点输入与 Gather 原语。实测当前 P0 旧前端拒绝其 f32 表
    （Gather 仅支持 i8/f16 data），P1 lowering 尚无 Gather，因此两层都给出
    可复现缺口证据（见 notes/xmnpu-p4-noncnn.md）。
    """
    rng = np.random.default_rng(seed)
    inits = [_f32("embedding_table", _linear(rng, 64, 8))]
    nodes = [
        helper.make_node("Gather", ["embedding_table", "token_ids"], ["embeddings"],
                         name="gather_embedding", axis=0),
    ]
    inputs = [helper.make_tensor_value_info("token_ids", TensorProto.INT64, [1, 8])]
    outputs = [helper.make_tensor_value_info("embeddings", TensorProto.FLOAT, [1, 8, 8])]
    return _model("embedding_lookup", nodes, inputs, outputs, inits,
                  "P4 non-CNN: int64 token embedding lookup (Gather); P1 lowering gap evidence.")


BUILDERS = {
    "mlp_tabular": build_mlp_tabular,
    "attn_pool": build_attn_pool,
    "wide_deep_rec": build_wide_deep_rec,
    "seq_tagging_mlp": build_seq_tagging_mlp,
    "embedding_lookup": build_embedding_lookup,
}


def export_models(only=None, out_dir=DEFAULT_OUT):
    """导出指定（或全部）模型，返回 {id: {path, sha256, size}}。"""
    os.makedirs(out_dir, exist_ok=True)
    ids = [m for m in BUILDERS if not only or m in only]
    out = {}
    import hashlib
    for mid in ids:
        model = BUILDERS[mid]()
        path = os.path.join(out_dir, mid + ".onnx")
        tmp = path + ".tmp.%d" % os.getpid()
        onnx.save_model(model, tmp)
        os.replace(tmp, path)
        with open(path, "rb") as f:
            sha = hashlib.sha256(f.read()).hexdigest()
        out[mid] = {"path": path, "sha256": sha, "size": os.path.getsize(path),
                    "opset": OPSET, "license": LICENSE, "source_script": SOURCE_SCRIPT}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", default="", help="逗号分隔模型 id")
    ap.add_argument("--out-dir", default=DEFAULT_OUT)
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    if args.list:
        print(json.dumps({mid: {"desc": (BUILDERS[mid].__doc__ or "").strip().splitlines()[0],
                                "license": LICENSE} for mid in BUILDERS},
                         ensure_ascii=False, indent=2))
        return 0
    only = [x.strip() for x in args.only.split(",") if x.strip()] or None
    if only:
        unknown = sorted(set(only) - set(BUILDERS))
        if unknown:
            print("unknown model id(s): %s" % ", ".join(unknown), file=sys.stderr)
            return 2
    res = export_models(only=only, out_dir=args.out_dir)
    for mid, info in res.items():
        print("EXPORT %-20s %8d %s" % (mid, info["size"], info["sha256"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
