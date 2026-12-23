#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""xmnpu_model_lib.py - P0 模型库工具（prepare / op 清单 / golden /
误差比较 / 报告 JSON / models.json）。

口径见 notes/xmnpu-v1-spec.md §2/§3 与 notes/xmnpu-model-library.md：
  * 输入模型：models/onnx/<id>.onnx（models/sources.json 的 18 个 ONNX Model Zoo 模型，
    models/download_models.py 下载并由 models/manifest.json 记录 sha256）。
  * prepare：opset 升级到 13（失败则保留原 opset 并记录）、动态 batch 静态化为 1、
    可选默认静态 shape 绑定（DEFAULT_STATIC_SHAPES）、initializer 名从 graph.input 移除、
    shape inference；保存 models/prepared/<id>.onnx。
  * ORacle：非量化模型用 onnxruntime CPUExecutionProvider；量化模型（op_counts 含
    QLinear*/QuantizeLinear/DequantizeLinear）用 onnx.reference.ReferenceEvaluator
    （default opset 副本升级到 19 + 自定义 com.microsoft 量化算子），canonical golden 为
    `models/golden/<id>.ref.npz`（alias `<id>.npz` 同内容；旧 ORT golden 保存为 `<id>.ort.npz`）。
    输入按固定 seed=0 规则生成（默认 f32/f16 uniform[-1,1]，整数 randint，布尔 randint[0,1]）。
  * 误差比较：max_abs/mean_abs/max_rel/逐元素 close、ULP（IEEE 单调序，f16 目标 ≤2 ULP）、
    逐位一致；量化/整数走逐位一致。
  * 报告：models/reports/<id>.json；清单：models/models.json。

用法（统一 tools/mlvenv/bin/python）：
  tools/mlvenv/bin/python tools/xmnpu_model_lib.py --verify-download
  tools/mlvenv/bin/python tools/xmnpu_model_lib.py --build [--only id,id] [--force]
  tools/mlvenv/bin/python tools/xmnpu_model_lib.py --oracle [--only id,id] [--seed 0]
  tools/mlvenv/bin/python tools/xmnpu_model_lib.py --all [--only id,id] [--force]
  tools/mlvenv/bin/python tools/xmnpu_model_lib.py --list
  tools/mlvenv/bin/python tools/xmnpu_model_lib.py --info models/prepared/mnist.onnx
  tools/mlvenv/bin/python tools/xmnpu_model_lib.py --compare REF.npz CAND.npz [--precision auto|f32|f16|exact]
  tools/mlvenv/bin/python tools/xmnpu_model_lib.py --verify-golden [--only id,id]
"""
import argparse
import hashlib
import json
import os
import re
import resource
import shutil
import sys
import time
import traceback
import warnings
from collections import Counter

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper
from onnx.reference import ReferenceEvaluator
from onnx.reference.op_run import OpRun

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(ROOT, "models")
SOURCES_PATH = os.path.join(MODELS_DIR, "sources.json")
MANIFEST_PATH = os.path.join(MODELS_DIR, "manifest.json")
MODELS_JSON_PATH = os.path.join(MODELS_DIR, "models.json")
ONNX_DIR = os.path.join(MODELS_DIR, "onnx")
PREPARED_DIR = os.path.join(MODELS_DIR, "prepared")
GOLDEN_DIR = os.path.join(MODELS_DIR, "golden")
REPORTS_DIR = os.path.join(MODELS_DIR, "reports")

TARGET_OPSET = 13
DEFAULT_SEED = 0
DEFAULT_PRECISION = "f32"
REFERENCE_GOLDEN_SOURCE = "onnx.reference.ReferenceEvaluator/int32"
REFERENCE_BACKEND = "onnx.reference.ReferenceEvaluator"
REFERENCE_DEFAULT_OPSET = 19
SOURCE_REPO = "https://github.com/onnx/models"
LICENSE_NOTE = ("ONNX Model Zoo (https://github.com/onnx/models)；模型来自公开研究/基准项目，"
                "按仓库说明用于研究/互操作；详见 models/README.md")

# prepare 时对动态输入维的默认静态绑定（只绑定 models.json/spec 记录的图像默认分辨率；
# 其余动态输入维保留并在 models.json 中标记 needs_shape）。
DEFAULT_STATIC_SHAPES = {
    "tinyyolov2": {"image": [1, 3, 416, 416]},
    "tinyyolov3": {"input_1": [1, 3, 416, 416], "image_shape": [1, 2]},
}

# ---- 当前 xmnpu 编译器算子基线（notes/xmnpu-toolchain-status.md §16 / xmnpu_onnx_min.py）----
CURRENT_FRONTEND_OPS = {
    "Conv", "QLinearConv", "Add", "Sub", "Mul", "Min", "Max", "Relu",
    "Neg", "Abs", "Identity", "QuantizeLinear", "DequantizeLinear",
    "Gather", "Slice",
}

# ---- v1.0 规格 §1 目标算子族（尚未实现的部分即 P1 缺口）----
V1_SPEC_OPS = {
    "Conv", "QLinearConv", "ConvTranspose", "MatMul", "Gemm",
    "Reshape", "Flatten", "Transpose", "Squeeze", "Unsqueeze", "Concat",
    "Split", "Pad", "Slice", "Gather", "Scatter", "ScatterND", "ScatterElements",
    "Add", "Sub", "Mul", "Div", "Min", "Max", "Pow", "Relu", "Relu6",
    "LeakyRelu", "Sigmoid", "Tanh", "Exp", "Log", "Sqrt", "Neg", "Abs",
    "Clip", "Where",
    "ReduceSum", "ReduceMean", "ReduceMax", "GlobalAveragePool", "GlobalMaxPool",
    "AdaptiveAvgPool", "Softmax", "LayerNormalization", "BatchNormalization",
    "MaxPool", "AveragePool", "Resize", "DepthToSpace", "SpaceToDepth",
    "QuantizeLinear", "DequantizeLinear", "Cast", "Dropout",
}

# 规格 §1 未列但模型库常见/必需的 ONNX 算子（=[ext] P1 扩展建议）
EXTENSION_OPS = {
    "Constant", "ConstantOfShape", "Shape", "Size", "Tile", "Expand", "Range",
    "Equal", "Greater", "GreaterOrEqual", "Less", "LessOrEqual", "And", "Or", "Not",
    "Floor", "Ceil", "Round", "Erf", "Sign", "Reciprocal", "Mod",
    "LRN", "InstanceNormalization", "PRelu", "Elu", "Selu",
    "HardSigmoid", "HardSwish", "Swish", "Sigmoid",
    "QLinearMatMul", "QLinearAdd", "QLinearGlobalAveragePool",
    "QLinearAveragePool", "QLinearConcat", "QLinearSigmoid", "MatMulInteger",
    "DynamicQuantizeLinear", "ArgMax", "ArgMin", "TopK",
}

# 控制流/后处理（v1.0 非目标；仅诊断，不静默忽略）
OUT_OF_SCOPE_OPS = {
    "If", "Loop", "Scan", "NonMaxSuppression", "NonZero", "Where",  # Where 由 V1_SPEC_OPS 优先
}
# Where 属于 v1.0 规格，避免被 out_of_scope 抢先分类
OUT_OF_SCOPE_OPS.discard("Where")

OP_CLASSES = ("supported", "v1_target", "extension", "custom", "out_of_scope")
OP_CLASS_LABEL = {
    "supported": "当前前端已支持（基线子集）",
    "v1_target": "v1.0 规格目标（待 P1 实现）",
    "extension": "规格外扩展（模型库需要，P1 建议补齐）",
    "custom": "自定义域算子（需别名/组合实现或声明不支持）",
    "out_of_scope": "v1.0 非目标（控制流/后处理）",
}

DTYPE_NAMES = {
    TensorProto.FLOAT: "float32",
    TensorProto.UINT8: "uint8",
    TensorProto.INT8: "int8",
    TensorProto.UINT16: "uint16",
    TensorProto.INT16: "int16",
    TensorProto.INT32: "int32",
    TensorProto.INT64: "int64",
    TensorProto.STRING: "string",
    TensorProto.BOOL: "bool",
    TensorProto.FLOAT16: "float16",
    TensorProto.DOUBLE: "float64",
    TensorProto.UINT32: "uint32",
    TensorProto.UINT64: "uint64",
    TensorProto.FLOAT8E4M3FN: "float8e4m3fn",
    TensorProto.FLOAT8E4M3FNUZ: "float8e4m3fnuz",
    TensorProto.FLOAT8E5M2: "float8e5m2",
}
NAME_TO_NP = {
    "float32": np.float32, "float16": np.float16, "float64": np.float64,
    "int8": np.int8, "uint8": np.uint8, "int16": np.int16, "uint16": np.uint16,
    "int32": np.int32, "uint32": np.uint32, "int64": np.int64, "uint64": np.uint64,
    "bool": np.bool_,
}
FLOAT_DTYPES = ("float32", "float16", "float64")

TOLERANCES = {
    # spec §2.2：f32 atol=rtol=1e-4；f16 atol=rtol=2e-2 且 max_ulp<=2
    "f32": {"atol": 1e-4, "rtol": 1e-4, "max_ulp": None},
    "f16": {"atol": 2e-2, "rtol": 2e-2, "max_ulp": 2},
    # 量化/逻辑/lookup 输出：逐位一致
    "exact": {"atol": 0.0, "rtol": 0.0, "max_ulp": 0},
}


class ModelLibError(RuntimeError):
    pass


# ---------------------------------------------------------------- generic utils
def _now_utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_array(a):
    a = np.ascontiguousarray(a)
    return hashlib.sha256(a.tobytes()).hexdigest()


def load_json(path, default=None):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def save_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp.%d" % os.getpid()
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def rel_path(path):
    try:
        return os.path.relpath(os.path.abspath(path), ROOT)
    except Exception:
        return path


def format_shape(shape):
    return "x".join("?" if (d is None or isinstance(d, str)) else str(d) for d in shape)


def parse_shape_arg(s):
    """解析 --shape name=1x3x224x224,name2=1x2 或 1x3x224x224（单输入默认绑定）。"""
    out = {}
    s = (s or "").strip()
    if not s:
        return out
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" in part:
            name, dims = part.split("=", 1)
            name = name.strip()
        else:
            name, dims = None, part
        vals = []
        for d in re.split(r"[xX*]", dims.strip()):
            d = d.strip()
            if not d:
                continue
            if not re.fullmatch(r"\d+", d):
                raise ModelLibError("invalid shape dim %r in %r" % (d, part))
            vals.append(int(d))
        if not vals:
            raise ModelLibError("empty shape in %r" % part)
        out[name] = vals
    return out


def _apply_shape_overrides(shape_overrides, real_inputs):
    """把 {name:[...]} 或 {None:[...]} 规范化为 {input_name: [dims]}。"""
    if not shape_overrides:
        return {}
    norm = {}
    for k, v in shape_overrides.items():
        if k is None:
            if len(real_inputs) == 1:
                norm[real_inputs[0].name] = list(v)
            else:
                raise ModelLibError("untargeted shape override but model has %d inputs" % len(real_inputs))
        else:
            norm[k] = list(v)
    return norm


# ---------------------------------------------------------------- op classification
def _split_qualified(qname):
    if "::" in qname:
        dom, op = qname.rsplit("::", 1)
        return dom, op
    return "", qname


def classify_op(domain, op_type):
    if domain not in ("", "ai.onnx"):
        return "custom"
    if op_type in CURRENT_FRONTEND_OPS:
        return "supported"
    if op_type in OUT_OF_SCOPE_OPS:
        return "out_of_scope"
    if op_type in V1_SPEC_OPS:
        return "v1_target"
    return "extension"


def op_gap_for(op_counts):
    classes = {c: [] for c in OP_CLASSES}
    for qname, cnt in sorted(op_counts.items()):
        dom, op = _split_qualified(qname)
        cls = classify_op(dom, op)
        classes[cls].append({"op": qname, "count": int(cnt), "class": cls})
    return classes


# ---------------------------------------------------------------- model inspection
def _iter_nodes(graph):
    for n in graph.node:
        yield n
        for attr in n.attribute:
            if attr.type == onnx.AttributeProto.GRAPH:
                yield from _iter_nodes(attr.g)
            elif attr.type == onnx.AttributeProto.GRAPHS:
                for g in attr.graphs:
                    yield from _iter_nodes(g)


def _shape_from_value_info(vi):
    tt = vi.type.tensor_type
    dims = []
    for d in tt.shape.dim:
        if d.HasField("dim_value") and d.dim_value > 0:
            dims.append(int(d.dim_value))
        elif d.HasField("dim_value"):
            dims.append(int(d.dim_value))  # 0 维/空张量保留 0
        elif d.HasField("dim_param") and d.dim_param:
            dims.append(d.dim_param)
        else:
            dims.append(None)
    return dims


def _vi_info(vi):
    tt = vi.type.tensor_type
    return {
        "name": vi.name,
        "dtype": DTYPE_NAMES.get(tt.elem_type, "unknown(%d)" % tt.elem_type),
        "shape": _shape_from_value_info(vi),
    }


def _dtype_itemsize(t):
    try:
        return onnx.helper.tensor_dtype_to_np_dtype(t.data_type).itemsize
    except Exception:
        return 4


def _tensor_bytes(t):
    n = 1
    for d in t.dims:
        n *= max(int(d), 0)
    return n * _dtype_itemsize(t)


def _opset_dict(model):
    out = {}
    for o in model.opset_import:
        dom = o.domain or "ai.onnx"
        out[dom] = int(o.version)
    return out


def _ai_opset_version(model):
    for o in model.opset_import:
        if (o.domain or "") in ("", "ai.onnx"):
            return int(o.version)
    return 0


def inspect_model(model_or_path):
    """返回 op 清单/输入输出/opset/节点数/initializer 等统计。"""
    if isinstance(model_or_path, str):
        model = onnx.load(model_or_path, load_external_data=False)
    else:
        model = model_or_path
    g = model.graph
    init_names = {t.name for t in g.initializer}
    nodes = list(_iter_nodes(g))
    op_counts = Counter()
    domain_counts = Counter()
    for n in nodes:
        dom = n.domain or ""
        domain_counts[dom or "ai.onnx"] += 1
        qname = n.op_type if dom in ("", "ai.onnx") else "%s::%s" % (dom, n.op_type)
        op_counts[qname] += 1
    op_counts = dict(sorted(op_counts.items()))
    real_inputs = [_vi_info(vi) for vi in g.input if vi.name not in init_names]
    dropped_inputs = [vi.name for vi in g.input if vi.name in init_names]
    outputs = [_vi_info(vi) for vi in g.output]
    custom_ops = sorted({q for q in op_counts if _split_qualified(q)[0] not in ("", "ai.onnx")})
    gap = op_gap_for(op_counts)
    info = {
        "ir_version": int(model.ir_version),
        "producer_name": model.producer_name or "",
        "opsets": _opset_dict(model),
        "opset": _ai_opset_version(model),
        "nodes": len(g.node),
        "nodes_total": len(nodes),
        "has_subgraphs": len(nodes) != len(g.node),
        "op_counts": op_counts,
        "domain_counts": dict(sorted(domain_counts.items())),
        "op_gap": gap,
        "custom_ops": custom_ops,
        "initializers": len(g.initializer),
        "initializer_bytes": int(sum(_tensor_bytes(t) for t in g.initializer)),
        "initializer_input_inputs": dropped_inputs,
        "inputs": real_inputs,
        "outputs": outputs,
        "input_names": [x["name"] for x in real_inputs],
        "output_names": [x["name"] for x in outputs],
    }
    return info


# ---------------------------------------------------------------- prepare
def _drop_initializer_inputs(model):
    init_names = {t.name for t in model.graph.initializer}
    dropped = []
    keep = []
    for vi in model.graph.input:
        if vi.name in init_names:
            dropped.append(vi.name)
        else:
            keep.append(vi)
    if dropped:
        model.graph.ClearField("input")
        model.graph.input.extend(keep)
    return dropped


def _staticize_graph(model, batch=1, shape_overrides=None):
    """将输入动态维静态化：dim0 -> batch；shape_overrides 指定完整静态 shape。"""
    inits = {t.name for t in model.graph.initializer}
    overrides = _apply_shape_overrides(shape_overrides, [vi for vi in model.graph.input if vi.name not in inits])
    changes = []
    for vi in model.graph.input:
        if vi.name in inits:
            continue
        tt = vi.type.tensor_type
        dims = tt.shape.dim
        before = _shape_from_value_info(vi)
        if vi.name in overrides:
            vals = overrides[vi.name]
            if len(vals) != len(dims):
                raise ModelLibError(
                    "shape override for input %r has %d dims but graph has %d"
                    % (vi.name, len(vals), len(dims)))
            for d, v in zip(dims, vals):
                d.ClearField("dim_param")
                d.dim_value = int(v)
        else:
            for idx, d in enumerate(dims):
                if idx == 0 and (not d.HasField("dim_value") or d.dim_value <= 0):
                    d.ClearField("dim_param")
                    d.dim_value = int(batch)
        after = _shape_from_value_info(vi)
        if before != after:
            changes.append({"input": vi.name, "before": before, "after": after})
    return changes, overrides


def _infer_shapes(model, warnings_list):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return onnx.shape_inference.infer_shapes(
                model, check_type=False, strict_mode=False, data_prop=False)
    except Exception as e:  # noqa: BLE001
        warnings_list.append("shape_inference: %s: %s" % (type(e).__name__, str(e)[:200]))
        return model


def _dynamic_dims_of(info_tensors):
    out = []
    for t in info_tensors:
        if any((d is None or isinstance(d, str)) for d in t["shape"]):
            out.append({"tensor": t["name"], "dtype": t["dtype"], "shape": t["shape"]})
    return out


def prepare_model(src_path, out_path, target_opset=TARGET_OPSET, batch=1,
                  shape_overrides=None, drop_initializer_inputs=True):
    """prepare 单个 ONNX 模型。返回结果 dict（status: ok|needs_shape|failed）。"""
    res = {
        "status": "failed",
        "source": rel_path(src_path),
        "output": None,
        "target_opset": int(target_opset),
        "opset_original": None,
        "opset": None,
        "converted_opset": False,
        "ir_version_original": None,
        "ir_version": None,
        "staticized": [],
        "shape_overrides": {},
        "dropped_initializer_inputs": [],
        "dynamic_inputs": [],
        "dynamic_outputs": [],
        "self_check": {"onnx_checker": False, "ort_loadable": False},
        "warnings": [],
        "errors": [],
        "source_sha256": None,
        "source_size": None,
        "output_sha256": None,
        "output_size": None,
        "nodes_original": None,
        "op_counts_original": None,
    }
    try:
        if not os.path.exists(src_path):
            raise ModelLibError("source model not found: %s" % src_path)
        res["source_size"] = os.path.getsize(src_path)
        res["source_sha256"] = sha256_file(src_path)
        model = onnx.load(src_path)
        res["opset_original"] = _opset_dict(model)
        res["ir_version_original"] = int(model.ir_version)
        orig_info = inspect_model(model)
        res["nodes_original"] = orig_info["nodes"]
        res["op_counts_original"] = orig_info["op_counts"]
        orig_ai = _ai_opset_version(model)

        init_input_names = [vi.name for vi in model.graph.input
                            if vi.name in {t.name for t in model.graph.initializer}]
        if drop_initializer_inputs and int(model.ir_version) >= 4:
            dropped = _drop_initializer_inputs(model)
            res["dropped_initializer_inputs"] = dropped
            res["initializer_inputs"] = dropped
        elif init_input_names:
            # IR<4 时 checker 要求 initializer 必须出现在 graph.input；保留但输入清单会过滤
            res["initializer_inputs"] = init_input_names
            res["warnings"].append(
                "ir_version=%d < 4: kept %d initializer-name graph inputs (ONNX checker requirement; "
                "filtered from inputs list)" % (int(model.ir_version), len(init_input_names)))

        changes, applied_overrides = _staticize_graph(model, batch=batch, shape_overrides=shape_overrides)
        res["shape_overrides"] = applied_overrides
        model = _infer_shapes(model, res["warnings"])

        if orig_ai < target_opset:
            try:
                model = onnx.version_converter.convert_version(model, int(target_opset))
                res["converted_opset"] = True
            except Exception as e:  # noqa: BLE001
                res["warnings"].append("opset_convert_%d_to_%d_failed: %s: %s"
                                       % (orig_ai, target_opset, type(e).__name__, str(e)[:200]))
        elif orig_ai > 17:
            res["warnings"].append("original opset %d > 17 kept" % orig_ai)

        # 转换可能新增 initializer/改变输入，再静态化一次（幂等）
        changes2, overrides2 = _staticize_graph(model, batch=batch, shape_overrides=shape_overrides)
        seen = {c["input"] for c in changes}
        for c in changes2:
            if c["input"] not in seen:
                changes.append(c)
        if not res["shape_overrides"]:
            res["shape_overrides"] = overrides2
        res["staticized"] = changes
        model = _infer_shapes(model, res["warnings"])

        res["opset"] = _opset_dict(model)
        res["ir_version"] = int(model.ir_version)
        res["opset_converted_from"] = int(orig_ai) if res["converted_opset"] else None

        # checker 校验
        try:
            onnx.checker.check_model(model, full_check=False)
            res["self_check"]["onnx_checker"] = True
        except Exception as e:  # noqa: BLE001
            res["errors"].append("onnx_checker: %s: %s" % (type(e).__name__, str(e)[:300]))

        # ORT 可加载性（仅建 session，不执行；避免把大模型推理混进 prepare）
        try:
            so = ort.SessionOptions()
            so.log_severity_level = 3
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _sess = ort.InferenceSession(model.SerializeToString(), sess_options=so,
                                             providers=["CPUExecutionProvider"])
            res["self_check"]["ort_loadable"] = True
            del _sess
        except Exception as e:  # noqa: BLE001
            res["errors"].append("ort_load: %s: %s" % (type(e).__name__, str(e)[:300]))

        info = inspect_model(model)
        dyn_in = _dynamic_dims_of(info["inputs"])
        dyn_out = _dynamic_dims_of(info["outputs"])
        res["dynamic_inputs"] = dyn_in
        res["dynamic_outputs"] = dyn_out

        if res["errors"]:
            res["status"] = "failed"
        elif dyn_in:
            res["status"] = "needs_shape"
        else:
            res["status"] = "ok"

        if res["status"] in ("ok", "needs_shape"):
            os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
            onnx.save_model(model, out_path)
            res["output"] = rel_path(out_path)
            res["output_size"] = os.path.getsize(out_path)
            res["output_sha256"] = sha256_file(out_path)
    except Exception as e:  # noqa: BLE001
        res["status"] = "failed"
        res["errors"].append("%s: %s" % (type(e).__name__, str(e)))
        res["warnings"].append("traceback: " + traceback.format_exc(limit=3).replace("\n", " | "))
    return res


# ---------------------------------------------------------------- inputs & oracle
def default_input_rule(dtype):
    if dtype in FLOAT_DTYPES:
        return "uniform[-1,1]"
    if dtype == "uint8":
        return "randint[0,255]"
    if dtype == "int8":
        return "randint[-128,127]"
    if dtype in ("int32", "int64"):
        return "randint[0,9]"
    if dtype == "bool":
        return "randint[0,1]"
    raise ModelLibError("no default input rule for dtype %r" % dtype)


def build_input_spec(info, seed=DEFAULT_SEED, overrides=None):
    """由模型 info 生成输入规格（写入 models.json；可被已有 models.json 保留覆盖）。"""
    spec = []
    overrides = overrides or {}
    for inp in info["inputs"]:
        name = inp["name"]
        ov = overrides.get(name, {}) if isinstance(overrides.get(name, {}), dict) else {}
        shape = ov.get("shape", inp["shape"])
        dtype = ov.get("dtype", inp["dtype"])
        rule = ov.get("rule") or default_input_rule(dtype)
        spec.append({
            "name": name,
            "shape": list(shape),
            "dtype": dtype,
            "rule": rule,
            "seed": int(ov.get("seed", seed)),
        })
    return spec


def _gen_values(rng, shape, dtype, rule):
    if dtype not in NAME_TO_NP:
        raise ModelLibError("unsupported input dtype %r (rule %r)" % (dtype, rule))
    np_dt = np.dtype(NAME_TO_NP[dtype])
    m = re.fullmatch(r"uniform\[(-?[0-9.eE+-]+),(-?[0-9.eE+-]+)\]", rule)
    if m:
        lo, hi = float(m.group(1)), float(m.group(2))
        vals = rng.uniform(lo, hi, size=shape)
        return vals.astype(np_dt)
    m = re.fullmatch(r"randint\[(-?\d+),(-?\d+)\]", rule)
    if m:
        lo, hi = int(m.group(1)), int(m.group(2))
        if dtype == "bool":
            lo, hi = 0, 1
        vals = rng.integers(lo, hi + 1, size=shape)
        return vals.astype(np_dt)
    raise ModelLibError("unknown input rule %r" % rule)


def make_inputs(input_spec, seed=DEFAULT_SEED):
    """按输入规格生成确定性 numpy 输入（dict name->array）；seed 参数覆盖 spec 的 seed 元数据。"""
    rng = np.random.default_rng(int(seed))
    feeds = {}
    for sp in input_spec:
        shape = []
        for d in sp["shape"]:
            if isinstance(d, str) or d is None or int(d) <= 0:
                raise ModelLibError("input %r has non-static shape %r" % (sp["name"], sp["shape"]))
            shape.append(int(d))
        feeds[sp["name"]] = _gen_values(rng, tuple(shape), sp["dtype"], sp["rule"])
    return feeds


def save_golden_npz(path, inputs, outputs, meta):
    """保存 golden：in::<name>, out::<name>, __meta__（JSON 字符串）。"""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    meta = dict(meta or {})
    meta["input_order"] = list(inputs.keys())
    meta["output_order"] = list(outputs.keys())
    arrs = {}
    for k, v in inputs.items():
        arrs["in::" + k] = np.ascontiguousarray(v)
    for k, v in outputs.items():
        arrs["out::" + k] = np.ascontiguousarray(v)
    arrs["__meta__"] = np.array(json.dumps(meta, ensure_ascii=False))
    tmp = path + ".tmp.%d.npz" % os.getpid()
    np.savez_compressed(tmp, **arrs)
    os.replace(tmp, path)
    return path


def load_golden_npz(path):
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["__meta__"].item())) if "__meta__" in z else {}
        inputs, outputs = {}, {}
        in_order = meta.get("input_order") or sorted(k[4:] for k in z.files if k.startswith("in::"))
        out_order = meta.get("output_order") or sorted(k[5:] for k in z.files if k.startswith("out::"))
        for k in in_order:
            inputs[k] = np.array(z["in::" + k])
        for k in out_order:
            outputs[k] = np.array(z["out::" + k])
    return {"inputs": inputs, "outputs": outputs, "meta": meta}


def _np_dtype_from_ort(ort_type):
    """'tensor(float)' -> 'float32' 等；仅用于报告/校验。"""
    m = {
        "tensor(float)": "float32", "tensor(float16)": "float16", "tensor(double)": "float64",
        "tensor(int8)": "int8", "tensor(uint8)": "uint8",
        "tensor(int16)": "int16", "tensor(uint16)": "uint16",
        "tensor(int32)": "int32", "tensor(uint32)": "uint32",
        "tensor(int64)": "int64", "tensor(uint64)": "uint64",
        "tensor(bool)": "bool", "tensor(string)": "string",
    }
    return m.get(ort_type, ort_type)


def _output_summary(name, arr):
    a = np.asarray(arr)
    s = {
        "name": name,
        "shape": [int(x) for x in a.shape],
        "dtype": str(a.dtype),
        "n_elements": int(a.size),
        "sha256": sha256_array(a),
    }
    if a.size and a.dtype.kind in "fc":
        finite = np.isfinite(a)
        if finite.any():
            af = a[finite].astype(np.float64)
            s["min"] = float(af.min())
            s["max"] = float(af.max())
            s["mean"] = float(af.mean())
        s["nonfinite"] = int((~finite).sum())
    elif a.size and a.dtype.kind in "biu":
        s["min"] = int(a.min())
        s["max"] = int(a.max())
    return s


# ---------------------------------------------------------------- reference (quant) oracle
def _is_quant_op_name(name):
    name = str(name)
    return ("QLinear" in name) or ("QuantizeLinear" in name) or ("DequantizeLinear" in name)


def uses_reference_golden(entry_or_model):
    """量化模型（QLinear*/QDQ）改用 ONNX ReferenceEvaluator 规范 golden。

    entry_or_model 可为 models.json entry（含 op_counts）、模型路径或 ModelProto。
    """
    if isinstance(entry_or_model, dict):
        counts = entry_or_model.get("op_counts") or {}
        return any(_is_quant_op_name(k) for k in counts)
    if isinstance(entry_or_model, onnx.ModelProto):
        return any(_is_quant_op_name(n.op_type) or n.domain == "com.microsoft"
                   for n in entry_or_model.graph.node)
    info = inspect_model(str(entry_or_model))
    return any(_is_quant_op_name(k) for k in (info.get("op_counts") or {}))


def golden_paths_for_model(model_id, golden_dir=None):
    """返回 golden 路径约定：canonical `.ref.npz`（量化参考）/alias `.npz` /旧 `.ort.npz`。"""
    gd = golden_dir or GOLDEN_DIR
    return {
        "alias": os.path.join(gd, model_id + ".npz"),
        "reference": os.path.join(gd, model_id + ".ref.npz"),
        "legacy_ort": os.path.join(gd, model_id + ".ort.npz"),
    }


def preferred_golden_path(model_id, golden_dir=None):
    ps = golden_paths_for_model(model_id, golden_dir)
    return ps["reference"] if os.path.exists(ps["reference"]) else ps["alias"]


def _reference_round_sat(v, dtype):
    r = np.rint(v)
    if dtype == np.uint8:
        r = np.clip(r, 0, 255)
    elif dtype == np.int8:
        r = np.clip(r, -128, 127)
    return r.astype(dtype)


class QLinearAdd(OpRun):
    """com.microsoft::QLinearAdd 规范参考（float64 计算 scale 组合，round-half-even+saturate）。"""
    op_domain = "com.microsoft"

    def _run(self, A, A_scale, A_zero_point, B, B_scale, B_zero_point,
             C_scale, C_zero_point):
        a64 = A.astype(np.int64) - np.asarray(A_zero_point, dtype=np.int64)
        b64 = B.astype(np.int64) - np.asarray(B_zero_point, dtype=np.int64)
        r = (a64.astype(np.float64) * np.asarray(A_scale, dtype=np.float64)
             + b64.astype(np.float64) * np.asarray(B_scale, dtype=np.float64))
        r = r / np.asarray(C_scale, dtype=np.float64) + np.asarray(C_zero_point, dtype=np.float64)
        return (_reference_round_sat(r, A.dtype),)


class QLinearGlobalAveragePool(OpRun):
    """com.microsoft::QLinearGlobalAveragePool 规范参考（channels_last=0 为 NCHW 空间均值）。"""
    op_domain = "com.microsoft"

    def _run(self, X, x_scale, x_zero_point, y_scale, y_zero_point, channels_last=None):
        x = np.asarray(X)
        cl = 0 if channels_last is None else int(np.asarray(channels_last).reshape(-1)[0])
        axes = tuple(range(1, x.ndim - 1)) if cl else tuple(range(2, x.ndim))
        xf = ((x.astype(np.float64) - np.asarray(x_zero_point, dtype=np.float64))
              * np.asarray(x_scale, dtype=np.float64))
        yf = xf.mean(axis=axes, keepdims=True)
        r = yf / np.asarray(y_scale, dtype=np.float64) + np.asarray(y_zero_point, dtype=np.float64)
        return (_reference_round_sat(r, x.dtype),)


_REFERENCE_CUSTOM_OPS = [QLinearAdd, QLinearGlobalAveragePool]


def _reference_model_copy(model_or_path):
    """复制模型并把 default-domain opset 提升到 >=19（仅评估副本，prepared 原文件不动）。"""
    if isinstance(model_or_path, onnx.ModelProto):
        m = onnx.ModelProto()
        m.CopyFrom(model_or_path)
    else:
        m = onnx.load(str(model_or_path))
    overrides = []
    for oi in m.opset_import:
        if oi.domain == "" and oi.version < REFERENCE_DEFAULT_OPSET:
            overrides.append({"domain": "", "from": int(oi.version), "to": REFERENCE_DEFAULT_OPSET})
            oi.version = REFERENCE_DEFAULT_OPSET
    return m, overrides


def build_reference_evaluator(model_or_path):
    """构建 ONNX ReferenceEvaluator（升级评估副本 default opset、注册 com.microsoft 量化算子）。"""
    m, overrides = _reference_model_copy(model_or_path)
    ev = ReferenceEvaluator(m, new_ops=_REFERENCE_CUSTOM_OPS)
    return ev, m, overrides


def run_reference_oracle(model_path, feeds, repeat=2, save_golden=None, meta=None):
    """规范量化 oracle：ONNX ReferenceEvaluator（含 QLinearAdd/QLGAP）替代 ORT QLinearConv。

    注意：ReferenceEvaluator 的 QLinearConv 用 int32 卷积 + float32 scale 舍入；与直接
    int64/float64 精确公式在极少数 half-way 边界可差 1 个量化级（实测首层 2/401408）。
    """
    t0 = time.perf_counter()
    ev, m, overrides = build_reference_evaluator(model_path)
    load_ms = (time.perf_counter() - t0) * 1000.0
    init_names = {i.name for i in m.graph.initializer}
    sess_inputs = [i.name for i in m.graph.input if i.name not in init_names]
    missing = [n for n in sess_inputs if n not in feeds]
    if missing:
        raise ModelLibError("missing feeds for inputs: %s" % missing)
    feed = {k: feeds[k] for k in sess_inputs}
    out_names = [o.name for o in m.graph.output]

    def _run_timed():
        t = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            outs = ev.run(out_names, feed)
        return {n: np.asarray(a) for n, a in zip(out_names, outs)}, (time.perf_counter() - t) * 1000.0

    outputs, run_ms = _run_timed()
    repeat_outputs = []
    repeat_ms = []
    for _ in range(max(0, int(repeat) - 1)):
        o2, ms2 = _run_timed()
        repeat_outputs.append(o2)
        repeat_ms.append(ms2)
    self_check = {"repeat": int(repeat), "runs": 1 + len(repeat_outputs), "bitwise_exact": True,
                  "max_abs": 0.0, "max_ulp": 0}
    for o2 in repeat_outputs:
        for n in out_names:
            a, b = outputs[n], o2[n]
            if n not in o2 or a.shape != b.shape or a.dtype != b.dtype or a.tobytes() != b.tobytes():
                self_check["bitwise_exact"] = False
                if n in o2 and a.shape == b.shape:
                    cmp = compare_arrays(a, b, precision="auto")
                    self_check["max_abs"] = max(self_check["max_abs"], cmp["max_abs"])
                    self_check["max_ulp"] = max(self_check["max_ulp"], cmp["max_ulp"] or 0)
    out_summary = []
    for n in out_names:
        s = _output_summary(n, outputs[n])
        s["declared_dtype"] = str(outputs[n].dtype)
        s["declared_shape"] = [int(x) for x in outputs[n].shape]
        out_summary.append(s)
    result = {
        "provider": "ReferenceEvaluator",
        "reference_backend": REFERENCE_BACKEND,
        "onnx_version": onnx.__version__,
        "golden_source": REFERENCE_GOLDEN_SOURCE,
        "opset_override": overrides,
        "load_ms": round(load_ms, 3),
        "run_ms": round(run_ms, 3),
        "repeat_run_ms": [round(x, 3) for x in repeat_ms],
        "process_maxrss_kb": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "inputs": [{"name": k, "shape": list(v.shape), "dtype": str(v.dtype),
                    "sha256": sha256_array(v)} for k, v in feed.items()],
        "outputs": out_summary,
        "self_check": self_check,
        "golden": None,
    }
    if save_golden:
        gm = dict(meta or {})
        gm.update({"seed": gm.get("seed", DEFAULT_SEED), "provider": "ReferenceEvaluator",
                   "golden_source": REFERENCE_GOLDEN_SOURCE,
                   "reference_backend": REFERENCE_BACKEND,
                   "onnx_version": onnx.__version__,
                   "opset_override": overrides})
        save_golden_npz(save_golden, feed, outputs, gm)
        result["golden"] = {
            "path": rel_path(save_golden),
            "sha256": sha256_file(save_golden),
            "size": os.path.getsize(save_golden),
        }
    result["_outputs"] = outputs
    return result


def _ensure_legacy_ort_backup(model_id, golden_dir=None):
    """归档旧 ORT golden 到 `.ort.npz`（仅当 alias 还不是 reference golden 时复制一次）。"""
    ps = golden_paths_for_model(model_id, golden_dir)
    if os.path.exists(ps["legacy_ort"]):
        return ps["legacy_ort"], "existing"
    if not os.path.exists(ps["alias"]):
        return None, "no_alias"
    try:
        g = load_golden_npz(ps["alias"])
        src = str((g.get("meta") or {}).get("golden_source") or "")
    except Exception:  # noqa: BLE001
        src = ""
    if "ReferenceEvaluator" in src:
        return None, "alias_is_reference"
    shutil.copyfile(ps["alias"], ps["legacy_ort"])
    return ps["legacy_ort"], "copied"


def _golden_diff_stats(model_id, old_golden_path, ref_outputs):
    """比较新 ReferenceEvaluator 输出 vs 旧 ORT golden，生成可落盘差异统计。"""
    if not old_golden_path or not os.path.exists(old_golden_path):
        return None
    old = load_golden_npz(old_golden_path)
    old_out = old.get("outputs") or {}
    per = {}
    total_diff = 0
    for name in sorted(set(ref_outputs) | set(old_out)):
        if name not in ref_outputs or name not in old_out:
            per[name] = {"missing": True}
            continue
        a = np.asarray(ref_outputs[name])
        b = np.asarray(old_out[name])
        row = {"shape_equal": list(a.shape) == list(b.shape),
               "dtype_ref": str(a.dtype), "dtype_old": str(b.dtype)}
        if a.shape != b.shape:
            per[name] = row
            continue
        if a.dtype.kind in "fc" and b.dtype.kind in "fc":
            af = a.astype(np.float64)
            bf = b.astype(np.float64)
            finite = np.isfinite(af) & np.isfinite(bf)
            diff = af - bf
            n_diff = int(np.count_nonzero(diff != 0))
            row.update({
                "equal": bool(n_diff == 0 and np.array_equal(np.isnan(af), np.isnan(bf))),
                "diff_count": n_diff, "n_elements": int(a.size),
                "diff_fraction": round(n_diff / max(1, a.size), 8),
                "max_abs": float(np.max(np.abs(diff[finite]))) if finite.any() else None,
                "mean_abs": float(np.mean(np.abs(diff[finite]))) if finite.any() else None,
                "ref_min": float(np.min(af[finite])) if finite.any() else None,
                "ref_max": float(np.max(af[finite])) if finite.any() else None,
                "old_min": float(np.min(bf[finite])) if finite.any() else None,
                "old_max": float(np.max(bf[finite])) if finite.any() else None,
            })
            if finite.any():
                row["diff_quantiles"] = [round(float(x), 8) for x in
                                         np.quantile(diff[finite], [0, .01, .1, .5, .9, .99, 1])]
            total_diff += n_diff
        else:
            n_diff = int(np.count_nonzero(a != b))
            row.update({"equal": bool(n_diff == 0), "diff_count": n_diff,
                        "n_elements": int(a.size)})
            total_diff += n_diff
        per[name] = row
    return {
        "old_path": rel_path(old_golden_path),
        "old_sha256": sha256_file(old_golden_path),
        "old_meta": old.get("meta") or {},
        "outputs": per,
        "total_diff_count": total_diff,
    }


def run_oracle(model_path, feeds, repeat=2, save_golden=None, meta=None,
               providers=None, golden_dir=None):
    """运行 ONNX Runtime CPU oracle；可选保存 golden npz；重复运行做确定性自检。"""
    providers = providers or ["CPUExecutionProvider"]
    so = ort.SessionOptions()
    so.log_severity_level = 3
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sess = ort.InferenceSession(str(model_path), sess_options=so, providers=providers)
    load_ms = (time.perf_counter() - t0) * 1000.0
    sess_inputs = [i.name for i in sess.get_inputs()]
    missing = [n for n in sess_inputs if n not in feeds]
    if missing:
        raise ModelLibError("missing feeds for inputs: %s" % missing)
    feed = {k: feeds[k] for k in sess_inputs}
    out_meta = [(o.name, _np_dtype_from_ort(o.type), list(o.shape)) for o in sess.get_outputs()]
    out_names = [o.name for o in sess.get_outputs()]

    def _run_timed():
        t = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            outs = sess.run(out_names, feed)
        return {n: np.asarray(a) for n, a in zip(out_names, outs)}, (time.perf_counter() - t) * 1000.0

    outputs, run_ms = _run_timed()
    repeat_outputs = []
    repeat_ms = []
    for _ in range(max(0, int(repeat) - 1)):
        o2, ms2 = _run_timed()
        repeat_outputs.append(o2)
        repeat_ms.append(ms2)

    # 确定性自检：重复运行与首次运行逐位比较
    self_check = {"repeat": int(repeat), "runs": 1 + len(repeat_outputs), "bitwise_exact": True,
                  "max_abs": 0.0, "max_ulp": 0}
    for o2 in repeat_outputs:
        for n in out_names:
            if n not in o2:
                self_check["bitwise_exact"] = False
                continue
            a, b = outputs[n], o2[n]
            if a.shape != b.shape or a.dtype != b.dtype or a.tobytes() != b.tobytes():
                self_check["bitwise_exact"] = False
                if shape_ok := (a.shape == b.shape):
                    cmp = compare_arrays(a, b, precision="auto")
                    self_check["max_abs"] = max(self_check["max_abs"], cmp["max_abs"])
                    self_check["max_ulp"] = max(self_check["max_ulp"], cmp["max_ulp"] or 0)

    out_summary = []
    for n, dt, declared in out_meta:
        s = _output_summary(n, outputs[n])
        s["declared_dtype"] = dt
        s["declared_shape"] = declared
        out_summary.append(s)

    result = {
        "provider": providers[0],
        "ort_version": ort.__version__,
        "load_ms": round(load_ms, 3),
        "run_ms": round(run_ms, 3),
        "repeat_run_ms": [round(x, 3) for x in repeat_ms],
        "process_maxrss_kb": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "inputs": [{"name": k, "shape": list(v.shape), "dtype": str(v.dtype),
                    "sha256": sha256_array(v)} for k, v in feed.items()],
        "outputs": out_summary,
        "self_check": self_check,
        "golden": None,
    }
    if save_golden:
        gm = dict(meta or {})
        gm.update({"seed": gm.get("seed", DEFAULT_SEED), "provider": providers[0],
                   "ort_version": ort.__version__})
        save_golden_npz(save_golden, feed, outputs, gm)
        result["golden"] = {
            "path": rel_path(save_golden),
            "sha256": sha256_file(save_golden),
            "size": os.path.getsize(save_golden),
        }
    result["_outputs"] = outputs  # 内存数组，写 JSON 前移除
    return result


# ---------------------------------------------------------------- compare / ULP
def _ordered_float_keys(a):
    """IEEE 浮点按单调无符号整数映射：相邻可表示值差 1；+0/-0 映射相同。"""
    a = np.asarray(a)
    dt = a.dtype
    if dt == np.float16:
        ut, sign = np.uint16, np.uint16(1 << 15)
        bits = a.view(np.uint16).astype(np.uint64)
        sb = np.uint64(sign)
        mask = np.uint64(0xFFFF)
    elif dt == np.float32:
        bits = a.view(np.uint32).astype(np.uint64)
        sb = np.uint64(1 << 31)
        mask = np.uint64(0xFFFFFFFF)
    elif dt == np.float64:
        bits = a.view(np.uint64).copy()
        sb = np.uint64(1) << np.uint64(63)
        mask = np.uint64(0xFFFFFFFFFFFFFFFF)
    else:
        raise ModelLibError("not a float dtype: %s" % dt)
    neg = (bits & sb) != 0
    keys = np.where(neg, (~bits) & mask, bits | sb).astype(np.uint64)
    # +0 与 -0 归一：key 设为 sb（正零）
    keys = np.where(a == 0, sb, keys).astype(np.uint64)
    return keys


def ulp_diff(ref, test):
    """返回 (ulp_distance_float64 数组 or None, info dict)。

    - 浮点：双方同 dtype 或一方/双方为浮点：若 dtype 不同，ref 先 cast 到 test dtype（f16 输出量化口径）；
      映射到单调整数后求 |key1-key2|；NaN 双方均 NaN 记 0，单边 NaN 记 max(2^32, ...) 并标记。
    - 整数/布尔：|int64(a)-int64(b)|（离散步数）。
    """
    ref = np.asarray(ref)
    test = np.asarray(test)
    info = {"ref_dtype": str(ref.dtype), "test_dtype": str(test.dtype), "ulp_basis": None,
            "cast_ref_to": None, "nan_ref": 0, "nan_test": 0, "nan_mismatch": 0}
    if ref.shape != test.shape:
        return None, info
    if ref.dtype.kind == "f" or test.dtype.kind == "f":
        if test.dtype.kind != "f":
            info["ulp_basis"] = "ref_cast_to_test"
        elif ref.dtype != test.dtype:
            ref = ref.astype(test.dtype)
            info["cast_ref_to"] = str(test.dtype)
        info["ulp_basis"] = "ieee_ordered_uint"
        ra = np.asarray(ref)
        ta = np.asarray(test)
        nan_r = np.isnan(ra)
        nan_t = np.isnan(ta)
        info["nan_ref"] = int(nan_r.sum())
        info["nan_test"] = int(nan_t.sum())
        info["nan_mismatch"] = int((nan_r ^ nan_t).sum())
        both_nan = nan_r & nan_t
        valid = ~(nan_r | nan_t)
        d = np.zeros(ra.shape, dtype=np.float64)
        if valid.any():
            kr = _ordered_float_keys(ra[valid])
            kt = _ordered_float_keys(ta[valid])
            diff = np.where(kr >= kt, kr - kt, kt - kr).astype(np.float64)
            d[valid] = diff
        if info["nan_mismatch"]:
            # 单边 NaN 视为无限 ULP（用可表示的最大差值表示）
            d[nan_r ^ nan_t] = float(2 ** 53)
        if both_nan.any():
            d[both_nan] = 0.0
        return d, info
    if ref.dtype.kind in "biu" and test.dtype.kind in "biu":
        info["ulp_basis"] = "integer_abs_diff"
        a = ref.astype(np.float64)
        b = test.astype(np.float64)
        return np.abs(a - b), info
    info["ulp_basis"] = "incomparable"
    return None, info


def compare_arrays(ref, test, precision="auto", atol=None, rtol=None, max_ulp=None,
                   name=None):
    """按 spec §2 比较参考数组 ref 与候选数组 test。

    precision: auto|f32|f16|exact（或 i8/u8/quant 别名 exact）；显式 atol/rtol/max_ulp 覆盖默认。
    pass 规则：shape/dtype 一致 && 所有元素 close (|a-b|<=atol+rtol*|ref|) && ULP <= max_ulp（若定义）。
    """
    ref = np.asarray(ref)
    test = np.asarray(test)
    p = (precision or "auto").lower()
    if p == "auto":
        if ref.dtype.kind in "biu" or test.dtype.kind in "biu":
            p = "exact"
        elif test.dtype == np.float16 or ref.dtype == np.float16:
            p = "f16"
        else:
            p = "f32"
    if p in ("i8", "u8", "quant", "int", "bool"):
        p = "exact"
    if p not in TOLERANCES:
        raise ModelLibError("unknown precision %r" % precision)
    tol = dict(TOLERANCES[p])
    if atol is not None:
        tol["atol"] = float(atol)
    if rtol is not None:
        tol["rtol"] = float(rtol)
    if max_ulp is not None:
        tol["max_ulp"] = int(max_ulp)

    res = {
        "name": name,
        "precision": p,
        "atol": tol["atol"],
        "rtol": tol["rtol"],
        "max_ulp_allowed": tol["max_ulp"],
        "ref_dtype": str(ref.dtype),
        "test_dtype": str(test.dtype),
        "ref_shape": [int(x) for x in ref.shape],
        "test_shape": [int(x) for x in test.shape],
        "shape_ok": bool(ref.shape == test.shape),
        "dtype_ok": bool(ref.dtype == test.dtype),
        "n_elements": int(ref.size) if ref.shape == test.shape else 0,
        "pass": False,
    }
    if not res["shape_ok"]:
        res["error"] = "shape mismatch"
        return res
    if ref.size == 0:
        res.update({"max_abs": 0.0, "mean_abs": 0.0, "max_rel": 0.0,
                    "mismatch_count": 0, "close_count": 0, "bitwise_exact": True,
                    "max_ulp": 0.0, "mean_ulp": 0.0, "ulp_le_2_frac": 1.0,
                    "pass": True})
        return res

    bitwise = bool(ref.dtype == test.dtype and ref.tobytes() == test.tobytes())
    res["bitwise_exact"] = bitwise
    if ref.dtype == test.dtype:
        ra = np.ascontiguousarray(ref).view(np.uint8)
        ta = np.ascontiguousarray(test).view(np.uint8)
        res["bitwise_mismatch_count"] = int(np.count_nonzero(ra != ta))
    else:
        res["bitwise_mismatch_count"] = -1

    # 数值对比（float64 计算；整数保持精确）
    if ref.dtype.kind in "f" or test.dtype.kind in "f":
        a = ref.astype(np.float64)
        b = test.astype(np.float64)
    else:
        if ref.dtype.kind in "iu" and test.dtype.kind in "iu":
            a = ref.astype(np.int64).astype(np.float64)
            b = test.astype(np.int64).astype(np.float64)
        else:
            a = ref.astype(np.float64)
            b = test.astype(np.float64)
    abs_diff = np.abs(a - b)
    with np.errstate(invalid="ignore", divide="ignore"):
        rel = abs_diff / np.maximum(np.abs(a), 1e-12)
    nan_both = np.isnan(a) & np.isnan(b)
    inf_same = np.isinf(a) & np.isinf(b) & (np.sign(a) == np.sign(b))
    finite = np.isfinite(a) & np.isfinite(b)
    thresh = tol["atol"] + tol["rtol"] * np.abs(a)
    close = np.where(nan_both | inf_same, True,
                     np.where(finite, abs_diff <= thresh, False))
    mismatch = ~close
    finite_abs = np.where(finite, abs_diff, 0.0)
    finite_rel = np.where(finite, rel, 0.0)
    res.update({
        "max_abs": float(finite_abs.max()) if finite.any() else 0.0,
        "mean_abs": float(finite_abs.mean()),
        "max_rel": float(finite_rel.max()) if finite.any() else 0.0,
        "mismatch_count": int(mismatch.sum()),
        "close_count": int(close.sum()),
        "close_frac": float(close.mean()),
        "nan_ref": int(np.isnan(a).sum()),
        "nan_test": int(np.isnan(b).sum()),
        "nonfinite_mismatch": int((~close & ~finite).sum()),
    })
    res["pass_atol_rtol"] = bool(mismatch.sum() == 0)
    res["pass"] = res["pass_atol_rtol"]

    d, uinfo = ulp_diff(ref, test)
    res["ulp"] = uinfo
    if d is not None:
        res["max_ulp"] = float(np.nanmax(d)) if d.size else 0.0
        res["mean_ulp"] = float(np.nanmean(d)) if d.size else 0.0
        res["ulp_le_1_frac"] = float(np.mean(d <= 1))
        res["ulp_le_2_frac"] = float(np.mean(d <= 2))
        hist = {"0": int((d == 0).sum()), "1": int((d == 1).sum()),
                "2": int((d == 2).sum()), ">2": int((d > 2).sum())}
        res["ulp_histogram"] = hist
        if tol["max_ulp"] is not None:
            res["pass_ulp"] = bool(res["max_ulp"] <= tol["max_ulp"] + 1e-9)
            res["pass"] = bool(res["pass_atol_rtol"] and res["pass_ulp"])
        else:
            res["pass_ulp"] = None
    if p == "exact":
        res["pass"] = bool(bitwise)
    return res


def compare_outputs(ref_outputs, test_outputs, precision="auto", atol=None, rtol=None,
                    max_ulp=None):
    """ref_outputs/test_outputs: dict name->array 或 (names, arrays) 列表。"""
    if not isinstance(ref_outputs, dict):
        ref_outputs = {str(i): np.asarray(a) for i, a in enumerate(ref_outputs)}
    if not isinstance(test_outputs, dict):
        test_outputs = {str(i): np.asarray(a) for i, a in enumerate(test_outputs)}
    names = list(ref_outputs.keys())
    missing = [n for n in names if n not in test_outputs]
    extra = [n for n in test_outputs.keys() if n not in ref_outputs]
    per = []
    all_pass = not missing and not extra
    for n in names:
        if n not in test_outputs:
            per.append({"name": n, "pass": False, "error": "missing in test outputs"})
            continue
        c = compare_arrays(ref_outputs[n], test_outputs[n], precision=precision,
                           atol=atol, rtol=rtol, max_ulp=max_ulp, name=n)
        per.append(c)
        all_pass = all_pass and bool(c["pass"])
    return {
        "pass": bool(all_pass),
        "precision": precision,
        "outputs": per,
        "missing_outputs": missing,
        "extra_outputs": extra,
        "max_abs": max([o.get("max_abs", 0.0) for o in per if "max_abs" in o] or [0.0]),
        "max_ulp": max([o.get("max_ulp", 0.0) for o in per if "max_ulp" in o] or [0.0]),
    }


# ---------------------------------------------------------------- downloads / manifest
def download_status(only=None):
    """检查本地下载状态（对照 manifest.json 的 sha256）。只读，不联网。"""
    src = load_json(SOURCES_PATH, {"models": []}) or {"models": []}
    man = load_json(MANIFEST_PATH, {"models": {}}) or {"models": {}}
    rows = []
    for m in src.get("models", []):
        mid = m["id"]
        if only and mid not in only:
            continue
        path = os.path.join(ONNX_DIR, mid + ".onnx")
        part_glob = [f for f in os.listdir(ONNX_DIR) if f.startswith(mid + ".onnx.part.")] if os.path.isdir(ONNX_DIR) else []
        row = {"id": mid, "path": rel_path(path), "state": "missing", "size": None,
               "sha256": None, "manifest_sha256": (man.get("models", {}).get(mid) or {}).get("sha256"),
               "part_files": part_glob}
        if os.path.exists(path) and os.path.getsize(path) > 0:
            row["size"] = os.path.getsize(path)
            row["sha256"] = sha256_file(path)
            if row["manifest_sha256"] and row["manifest_sha256"] != row["sha256"]:
                row["state"] = "sha256_mismatch"
            elif row["manifest_sha256"]:
                row["state"] = "ok"
            else:
                row["state"] = "unverified_no_manifest"
        elif part_glob:
            row["state"] = "downloading"
            row["size"] = sum(os.path.getsize(os.path.join(ONNX_DIR, f)) for f in part_glob)
        rows.append(row)
    return rows


# ---------------------------------------------------------------- models.json build
def _op_gap_summary(models, entries):
    agg = {c: Counter() for c in OP_CLASSES}
    agg_by_model = {c: [] for c in OP_CLASSES}
    for m in models:
        e = entries.get(m["id"], {})
        gap = (e.get("op_gap") or {})
        for c in OP_CLASSES:
            if gap.get(c):
                agg_by_model[c].append(m["id"])
                for item in gap[c]:
                    agg[c][item["op"]] += item["count"]
    return {
        "classes": {c: {"models": agg_by_model[c],
                        "ops": dict(sorted(agg[c].items())),
                        "total_occurrences": int(sum(agg[c].values()))}
                    for c in OP_CLASSES},
        "labels": OP_CLASS_LABEL,
    }


def build_models_json(only=None, force=False, shape_overrides=None, seed=DEFAULT_SEED,
                      quiet=False):
    """扫描 sources/prepared，必要时执行 prepare，生成/更新 models.json。"""
    src = load_json(SOURCES_PATH)
    if not src or "models" not in src:
        raise ModelLibError("cannot read sources.json: %s" % SOURCES_PATH)
    old = load_json(MODELS_JSON_PATH, {"models": {}}) or {"models": {}}
    old_models = old.get("models", {}) if isinstance(old.get("models"), dict) else {}
    entries = dict(old_models)
    only_set = set(only) if only else None
    if shape_overrides and all(isinstance(v, list) for v in shape_overrides.values()):
        # CLI --shape name=... 形式：套用到本次选择的所有模型
        shape_overrides = {m["id"]: shape_overrides for m in src["models"]
                           if not only_set or m["id"] in only_set}
    for m in src["models"]:
        mid = m["id"]
        if only_set and mid not in only_set:
            continue
        prev = entries.get(mid, {}) if isinstance(entries.get(mid), dict) else {}
        entry = {
            "id": mid,
            "category": m.get("category", ""),
            "priority": m.get("priority", ""),
            "desc": m.get("desc", ""),
            "license": m.get("license", LICENSE_NOTE),
            "source": {
                "repo": m.get("source_repo", src.get("source_repo", SOURCE_REPO)),
                "path": m.get("path", ""),
                "url": m.get("url", ""),
            },
            "raw_path": rel_path(os.path.join(ONNX_DIR, mid + ".onnx")),
            "status": "not_downloaded",
        }
        if m.get("origin"):
            entry["source"]["origin"] = m["origin"]
        if m.get("generator"):
            entry["source"]["generator"] = m["generator"]
            if m.get("generator_function"):
                entry["source"]["generator_function"] = m["generator_function"]
            if m.get("seed") is not None:
                entry["source"]["seed"] = m["seed"]
        raw_path = os.path.join(ONNX_DIR, mid + ".onnx")
        prepared_path = os.path.join(PREPARED_DIR, mid + ".onnx")
        if not os.path.exists(raw_path):
            part = [f for f in os.listdir(ONNX_DIR) if f.startswith(mid + ".onnx.part.")] if os.path.isdir(ONNX_DIR) else []
            entry["status"] = "downloading" if part else "not_downloaded"
            if part:
                entry["part_files"] = part
            entries[mid] = entry
            if not quiet:
                print("SKIP  %-20s %s" % (mid, entry["status"]))
            continue

        raw_sha = sha256_file(raw_path)
        raw_size = os.path.getsize(raw_path)
        entry["raw_sha256"] = raw_sha
        entry["raw_size"] = raw_size
        so = shape_overrides.get(mid) if shape_overrides else None
        if so is None:
            so = DEFAULT_STATIC_SHAPES.get(mid)

        prev_prep = prev.get("prepare") if isinstance(prev, dict) else None
        need_prep = (force or not os.path.exists(prepared_path)
                     or not isinstance(prev_prep, dict)
                     or prev_prep.get("source_sha256") != raw_sha
                     or (prev_prep.get("shape_overrides") or {}) != (so or {}))
        # 没有 shape_overrides 且上次 needs_shape 时，若本次提供了 override 也重跑
        if not need_prep and prev_prep and prev_prep.get("status") == "needs_shape" and so:
            need_prep = True

        if need_prep:
            prep = prepare_model(raw_path, prepared_path, target_opset=TARGET_OPSET,
                                 batch=1, shape_overrides=so)
            if prep["status"] in ("ok", "needs_shape") or force:
                pass
        else:
            prep = prev_prep

        entry["prepare"] = prep
        if prep.get("status") in ("ok", "needs_shape") and os.path.exists(prepared_path):
            actual_sha = sha256_file(prepared_path)
            if prep.get("output_sha256") and prep["output_sha256"] != actual_sha:
                # prepared 文件被外部改动：重跑 prepare 保持一致
                prep = prepare_model(raw_path, prepared_path, target_opset=TARGET_OPSET,
                                     batch=1, shape_overrides=so)
                entry["prepare"] = prep
            if os.path.exists(prepared_path):
                info = inspect_model(prepared_path)
                entry["prepared"] = {
                    "path": rel_path(prepared_path),
                    "sha256": sha256_file(prepared_path),
                    "size": os.path.getsize(prepared_path),
                    "opset": info["opset"],
                    "opsets": info["opsets"],
                    "ir_version": info["ir_version"],
                    "nodes": info["nodes"],
                    "nodes_total": info["nodes_total"],
                    "has_subgraphs": info["has_subgraphs"],
                    "initializers": info["initializers"],
                    "initializer_bytes": info["initializer_bytes"],
                }
                entry["opset"] = info["opset"]
                entry["op_counts"] = info["op_counts"]
                entry["op_gap"] = info["op_gap"]
                entry["custom_ops"] = info["custom_ops"]
                entry["inputs"] = info["inputs"]
                entry["outputs"] = info["outputs"]
                entry["input_names"] = info["input_names"]
                entry["output_names"] = info["output_names"]
                # 保留已有 input_spec（若输入名/shape 匹配）；否则按默认规则重建
                old_spec = prev.get("input_spec") if isinstance(prev, dict) else None
                spec = None
                if (not force and isinstance(old_spec, list)
                        and [s.get("name") for s in old_spec] == info["input_names"]
                        and all(s.get("shape") == info["inputs"][i]["shape"]
                                for i, s in enumerate(old_spec))
                        and all(s.get("dtype") == info["inputs"][i]["dtype"]
                                for i, s in enumerate(old_spec))):
                    spec = old_spec
                if spec is None:
                    spec = build_input_spec(info, seed=seed)
                entry["input_spec"] = spec
                entry["status"] = ("prepared" if prep["status"] == "ok" else prep["status"])
            else:
                entry["status"] = "prepare_failed"
        else:
            entry["status"] = "prepare_failed"
            entry.pop("op_gap", None)

        # 保留 oracle/golden 仅当 prepared sha 没变
        prev_prep_sha = (prev.get("prepared") or {}).get("sha256") if isinstance(prev, dict) else None
        new_prep_sha = (entry.get("prepared") or {}).get("sha256")
        if prev_prep_sha and prev_prep_sha == new_prep_sha:
            for k in ("oracle", "golden", "report", "status"):
                if k in prev and (k != "status" or prev.get(k) in ("oracle_ok", "oracle_failed")):
                    if k == "status" and prev.get("status") == "oracle_ok":
                        entry["status"] = "oracle_ok"
                    elif k != "status":
                        entry[k] = prev[k]
        entries[mid] = entry
        if not quiet:
            st = entry["status"]
            nodes = entry.get("prepared", {}).get("nodes", "-")
            ops = len(entry.get("op_counts", {}))
            print("PREP  %-20s %-12s opset=%s nodes=%s ops=%s"
                  % (mid, st, entry.get("opset", "-"), nodes, ops))
            if entry.get("prepare", {}).get("errors"):
                for e in entry["prepare"]["errors"]:
                    print("      error: %s" % e)

    all_models = src["models"]
    src_ids = {m["id"] for m in all_models}
    status_counts = Counter()
    for mid, e in entries.items():
        if mid in src_ids:
            status_counts[e.get("status", "unknown")] += 1
    doc = {
        "generated_at": _now_utc(),
        "spec": "notes/xmnpu-v1-spec.md",
        "target_opset": TARGET_OPSET,
        "default_seed": DEFAULT_SEED,
        "source_repo": src.get("source_repo", SOURCE_REPO),
        "license": src.get("license", LICENSE_NOTE),
        "model_count": len(all_models),
        "status_counts": dict(sorted(status_counts.items())),
        "op_gap_summary": _op_gap_summary(all_models, entries),
        "models": {m["id"]: entries[m["id"]] for m in all_models if m["id"] in entries},
    }
    # 顶层可能有其他工具/阶段维护的登记字段（如 excluded_models、p1_dispositions、
    # local_pass_models_21_50、e2e_summary 等）。重建本工具的核心字段时原样保留未知键，
    # 避免仅执行 --only 重建就把这些历史/权威字段抹掉。
    for key, value in old.items():
        if key not in doc:
            doc[key] = value
    save_json(MODELS_JSON_PATH, doc)
    return doc


# ---------------------------------------------------------------- oracle over models
def run_oracle_for_models(only=None, seed=DEFAULT_SEED, repeat=2, save_golden=True,
                          shape_overrides=None, quiet=False, rebuild=True):
    if rebuild or not os.path.exists(MODELS_JSON_PATH):
        build_models_json(only=only, shape_overrides=shape_overrides, seed=seed, quiet=quiet)
    doc = load_json(MODELS_JSON_PATH)
    src = load_json(SOURCES_PATH)
    only_set = set(only) if only else None
    os.makedirs(GOLDEN_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)
    t_all = time.perf_counter()
    for m in src["models"]:
        mid = m["id"]
        if only_set and mid not in only_set:
            continue
        entry = doc["models"].get(mid)
        if not entry:
            continue
        if entry.get("status") in ("not_downloaded", "downloading"):
            if not quiet:
                print("SKIP  %-20s %s" % (mid, entry["status"]))
            continue
        if entry.get("status") == "prepare_failed" or not entry.get("prepared"):
            if not quiet:
                print("SKIP  %-20s prepare_failed" % mid)
            continue
        if (entry.get("prepare") or {}).get("status") == "needs_shape":
            entry["oracle"] = {"status": "skipped_needs_shape",
                               "dynamic_inputs": (entry.get("prepare") or {}).get("dynamic_inputs")}
            entry["status"] = "needs_shape"
            if not quiet:
                print("SKIP  %-20s needs_shape" % mid)
            continue
        prepared_path = os.path.join(ROOT, entry["prepared"]["path"])
        use_reference = uses_reference_golden(entry)
        gpaths = golden_paths_for_model(mid)
        golden_path = gpaths["reference"] if use_reference else gpaths["alias"]
        legacy_path = None
        legacy_action = None
        try:
            feeds = make_inputs(entry["input_spec"], seed=seed)
            base_meta = {"id": mid, "seed": seed, "model": entry["prepared"]["path"],
                         "prepared_sha256": entry["prepared"]["sha256"],
                         "input_spec": entry["input_spec"],
                         "created_at": _now_utc()}
            legacy_diff = None
            if use_reference:
                legacy_path, legacy_action = _ensure_legacy_ort_backup(mid)
                oracle = run_reference_oracle(
                    prepared_path, feeds, repeat=repeat, save_golden=None, meta=base_meta)
                outputs = oracle.pop("_outputs")
                if legacy_path:
                    legacy_diff = _golden_diff_stats(mid, legacy_path, outputs)
                if save_golden:
                    gm = dict(base_meta)
                    gm.update({"seed": seed, "provider": "ReferenceEvaluator",
                               "golden_source": REFERENCE_GOLDEN_SOURCE,
                               "reference_backend": REFERENCE_BACKEND,
                               "onnx_version": onnx.__version__,
                               "opset_override": oracle.get("opset_override") or []})
                    if legacy_diff:
                        gm["legacy_ort_golden"] = {"path": rel_path(legacy_path),
                                                   "sha256": sha256_file(legacy_path)}
                        gm["legacy_ort_diff"] = legacy_diff
                    save_golden_npz(golden_path, feeds, outputs, gm)
                    shutil.copyfile(golden_path, gpaths["alias"])
                    oracle["golden"] = {
                        "path": rel_path(golden_path),
                        "sha256": sha256_file(golden_path),
                        "size": os.path.getsize(golden_path),
                        "golden_source": REFERENCE_GOLDEN_SOURCE,
                        "aliases": {"canonical_npz": rel_path(gpaths["alias"])},
                    }
                    if legacy_path:
                        oracle["golden"]["legacy_ort"] = rel_path(legacy_path)
                        oracle["golden"]["legacy_ort_sha256"] = sha256_file(legacy_path)
                oracle["legacy_ort_diff"] = legacy_diff
                oracle["legacy_ort_golden"] = rel_path(legacy_path) if legacy_path else None
                oracle["legacy_ort_backup_action"] = legacy_action
            else:
                oracle = run_oracle(
                    prepared_path, feeds, repeat=repeat,
                    save_golden=golden_path if save_golden else None,
                    meta=base_meta)
                outputs = oracle.pop("_outputs")
            report = {
                "id": mid,
                "generated_at": _now_utc(),
                "seed": int(seed),
                "precision_default": DEFAULT_PRECISION,
                "spec": "notes/xmnpu-v1-spec.md §2",
                "prepared": entry["prepared"],
                "input_spec": entry["input_spec"],
                "outputs": entry["outputs"],
                "op_counts": entry["op_counts"],
                "op_gap": entry["op_gap"],
                "golden_source": oracle.get("golden_source", "onnxruntime"),
                "golden": oracle.get("golden"),
                "legacy_ort_diff": oracle.get("legacy_ort_diff"),
                "oracle": oracle,
                "self_check": oracle["self_check"],
                "status": "ok" if oracle["self_check"]["bitwise_exact"] or repeat <= 1 else "nondeterministic",
            }
            report_path = os.path.join(REPORTS_DIR, mid + ".json")
            save_json(report_path, report)
            entry["oracle"] = {k: v for k, v in oracle.items() if k != "outputs"}
            entry["oracle"]["outputs"] = oracle["outputs"]
            entry["golden"] = oracle.get("golden") or {"path": rel_path(golden_path),
                                                       "sha256": sha256_file(golden_path) if save_golden and os.path.exists(golden_path) else None}
            if use_reference:
                entry["golden_source"] = REFERENCE_GOLDEN_SOURCE
                if oracle.get("legacy_ort_diff") is not None:
                    entry["golden"]["legacy_ort_diff"] = oracle["legacy_ort_diff"]
            entry["report"] = rel_path(report_path)
            entry["status"] = "oracle_ok"
            if not quiet:
                oc = oracle
                print("ORAC  %-20s load=%7.2fms run=%7.2fms outs=%d self_check=%s golden=%s"
                      % (mid, oc["load_ms"], oc["run_ms"], len(oc["outputs"]),
                         "exact" if oc["self_check"]["bitwise_exact"] else "DIFF",
                         (oc.get("golden") or {}).get("path", "-")))
        except Exception as e:  # noqa: BLE001
            entry["oracle"] = {"status": "failed", "error": "%s: %s" % (type(e).__name__, str(e))}
            entry["status"] = "oracle_failed"
            if not quiet:
                print("FAIL  %-20s %s: %s" % (mid, type(e).__name__, str(e)[:240]))
    # 更新状态统计与 op gap summary（按全部 entries）
    all_entries = doc.get("models", {})
    doc["generated_at"] = _now_utc()
    doc["status_counts"] = dict(sorted(Counter(e.get("status", "unknown") for e in all_entries.values()).items()))
    doc["op_gap_summary"] = _op_gap_summary(src["models"], all_entries)
    doc["oracle_run"] = {"finished_at": _now_utc(), "seed": int(seed), "repeat": int(repeat),
                         "elapsed_s": round(time.perf_counter() - t_all, 2)}
    save_json(MODELS_JSON_PATH, doc)
    # 小型索引报告（便于汇总/检索，不重复保存大数组）；bench_reports 等非模型
    # 登记字段由其他工具维护，重建模型索引时原样保留并更新计数。
    index_path = os.path.join(REPORTS_DIR, "index.json")
    previous_index = load_json(index_path, {}) or {}
    idx = {
        "generated_at": _now_utc(),
        "seed": int(seed),
        "models": {
            mid: {
                "status": e.get("status"),
                "prepared": (e.get("prepared") or {}).get("path"),
                "nodes": (e.get("prepared") or {}).get("nodes"),
                "opset": e.get("opset"),
                "oracle": e.get("oracle"),
                "golden": e.get("golden"),
                "report": e.get("report"),
            }
            for mid, e in doc.get("models", {}).items()
        },
    }
    if isinstance(previous_index.get("bench_reports"), dict):
        idx["bench_reports"] = previous_index["bench_reports"]
        bench = previous_index["bench_reports"]
        n_models = len(doc.get("models", {}))
        n_bench = int(bench.get("count") or len(bench.get("items") or []))
        idx["report_counts"] = {"models": n_models, "bench_reports": n_bench,
                                "total": n_models + n_bench}
    save_json(index_path, idx)
    return doc


def verify_golden(only=None, seed=DEFAULT_SEED, precision="auto"):
    """重跑 oracle 并与已保存 golden npz 比较（量化模型用 ReferenceEvaluator，其余 ORT）。"""
    doc = load_json(MODELS_JSON_PATH, {"models": {}}) or {"models": {}}
    src = load_json(SOURCES_PATH, {"models": []}) or {"models": []}
    only_set = set(only) if only else None
    rows = []
    for m in src["models"]:
        mid = m["id"]
        if only_set and mid not in only_set:
            continue
        entry = doc.get("models", {}).get(mid)
        if not entry or not entry.get("prepared"):
            rows.append({"id": mid, "status": "skip_no_prepared"})
            continue
        use_reference = uses_reference_golden(entry)
        golden_path = preferred_golden_path(mid)
        if not os.path.exists(golden_path):
            rows.append({"id": mid, "status": "skip_no_golden"})
            continue
        try:
            g = load_golden_npz(golden_path)
            feeds = make_inputs(entry["input_spec"], seed=seed)
            # 校验 golden 中保存的输入与当前生成输入一致
            in_ok = (g["inputs"].keys() == feeds.keys()
                     and all(np.array_equal(g["inputs"][k], feeds[k]) for k in feeds))
            if use_reference:
                orc = run_reference_oracle(os.path.join(ROOT, entry["prepared"]["path"]), feeds,
                                           repeat=1, save_golden=None)
                gs = REFERENCE_GOLDEN_SOURCE
            else:
                orc = run_oracle(os.path.join(ROOT, entry["prepared"]["path"]), feeds,
                                 repeat=1, save_golden=None)
                gs = str((g["meta"] or {}).get("golden_source") or "onnxruntime")
            outs = orc.pop("_outputs")
            cmp = compare_outputs(g["outputs"], outs, precision=precision)
            rows.append({"id": mid, "status": "ok" if cmp["pass"] and in_ok else "mismatch",
                         "inputs_reproduced": bool(in_ok), "pass": bool(cmp["pass"]),
                         "golden_source": gs, "golden_path": rel_path(golden_path),
                         "precision": cmp["precision"], "max_abs": cmp["max_abs"],
                         "max_ulp": cmp["max_ulp"],
                         "outputs": [{k: o.get(k) for k in (
                             "name", "pass", "precision", "max_abs", "max_ulp",
                             "bitwise_exact", "mismatch_count")} for o in cmp["outputs"]]})
        except Exception as e:  # noqa: BLE001
            rows.append({"id": mid, "status": "error", "error": "%s: %s" % (type(e).__name__, str(e))})
    return rows


# ---------------------------------------------------------------- CLI
def _print_list(doc):
    print("%-20s %-8s %-14s %-6s %-6s %-6s %s" % ("id", "prio", "status", "opset", "nodes", "ops", "inputs"))
    for mid, e in doc.get("models", {}).items():
        ins = e.get("inputs") or []
        ins_s = "; ".join("%s:%s[%s]" % (i["name"], i["dtype"], format_shape(i["shape"])) for i in ins) or "-"
        print("%-20s %-8s %-14s %-6s %-6s %-6s %s" % (
            mid, e.get("priority", ""), e.get("status", ""), e.get("opset", "-"),
            (e.get("prepared") or {}).get("nodes", "-"),
            len(e.get("op_counts") or {}), ins_s))


def _print_summary(doc):
    print("models=%d status=%s" % (doc.get("model_count", 0), doc.get("status_counts")))
    gap = doc.get("op_gap_summary", {}).get("classes", {})
    for c in OP_CLASSES:
        g = gap.get(c, {})
        print("  [%-12s] models=%d ops=%d: %s" % (
            c, len(g.get("models", [])), len(g.get("ops", {})),
            ", ".join("%s:%d" % (k, v) for k, v in (g.get("ops") or {}).items())))


def main(argv=None):
    ap = argparse.ArgumentParser(description="xmnpu 模型库工具（prepare / oracle / compare / 报告）")
    ap.add_argument("--list", action="store_true", help="列出 models.json 中模型状态")
    ap.add_argument("--summary", action="store_true", help="打印 models.json 汇总与 op 缺口")
    ap.add_argument("--verify-download", action="store_true", help="校验已下载 onnx 与 manifest sha256")
    ap.add_argument("--build", action="store_true", help="prepare 缺失/变更模型并生成 models.json")
    ap.add_argument("--prepare", action="store_true", help="同 --build（别名）")
    ap.add_argument("--oracle", action="store_true", help="对 prepared 模型运行 oracle（量化为 ReferenceEvaluator）+ golden + 报告")
    ap.add_argument("--all", action="store_true", help="--build + --oracle + 校验 golden")
    ap.add_argument("--verify-golden", action="store_true", help="重跑 oracle 并与 golden npz 比较")
    ap.add_argument("--info", metavar="MODEL", help="检查单个 ONNX 文件（op 清单/输入输出）")
    ap.add_argument("--compare", nargs=2, metavar=("REF_NPZ", "CAND_NPZ"),
                    help="比较两个 npz（out::<name> 数组，或 golden npz）")
    ap.add_argument("--only", default="", help="逗号分隔模型 id 过滤")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--precision", default="auto", help="auto|f32|f16|exact")
    ap.add_argument("--atol", type=float, default=None)
    ap.add_argument("--rtol", type=float, default=None)
    ap.add_argument("--max-ulp", type=float, default=None)
    ap.add_argument("--shape", default="", help="prepare 形状覆盖：name=1x3x224x224[,...]")
    ap.add_argument("--force", action="store_true", help="强制重新 prepare")
    ap.add_argument("--no-golden", action="store_true", help="--oracle 不保存 golden npz")
    ap.add_argument("--json", action="store_true", help="机器可读输出到 stdout")
    args = ap.parse_args(argv)
    only = [x.strip() for x in args.only.split(",") if x.strip()] or None
    shape_override = parse_shape_arg(args.shape) if args.shape else None

    try:
        if args.info:
            info = inspect_model(args.info)
            info["file"] = rel_path(args.info)
            info["size"] = os.path.getsize(args.info)
            info["sha256"] = sha256_file(args.info)
            print(json.dumps(info, ensure_ascii=False, indent=2))
            return 0

        if args.compare:
            ref_path, cand_path = args.compare
            ref = _load_outputs_npz(ref_path)
            cand = _load_outputs_npz(cand_path)
            cmp = compare_outputs(ref, cand, precision=args.precision,
                                  atol=args.atol, rtol=args.rtol, max_ulp=args.max_ulp)
            print(json.dumps(cmp, ensure_ascii=False, indent=2))
            return 0 if cmp["pass"] else 1

        if args.verify_download:
            rows = download_status(set(only) if only else None)
            if args.json:
                print(json.dumps(rows, ensure_ascii=False, indent=2))
            else:
                for r in rows:
                    print("%-14s %-20s %10s  %s" % (
                        r["state"], r["id"], r["size"] if r["size"] is not None else "-",
                        r["sha256"] or ""))
                ok_n = sum(1 for r in rows if r["state"] == "ok")
                print("download_verify: %d/%d ok" % (ok_n, len(rows)))
            return 0 if all(r["state"] == "ok" for r in rows) else 1

        if args.all:
            build_models_json(only=only, force=args.force, shape_overrides=shape_override,
                              seed=args.seed)
            run_oracle_for_models(only=only, seed=args.seed, repeat=args.repeat,
                                  save_golden=not args.no_golden,
                                  shape_overrides=shape_override, rebuild=False)
            rows = verify_golden(only=only, seed=args.seed, precision=args.precision)
            doc = load_json(MODELS_JSON_PATH)
            _print_summary(doc)
            if args.json:
                print(json.dumps(rows, ensure_ascii=False, indent=2))
            else:
                print("golden_verify: %s" % json.dumps(
                    [{k: r.get(k) for k in ("id", "status", "pass", "max_abs", "max_ulp")} for r in rows],
                    ensure_ascii=False))
            return 0

        if args.build or args.prepare:
            doc = build_models_json(only=only, force=args.force,
                                    shape_overrides=shape_override, seed=args.seed)
            if args.json:
                print(json.dumps(doc, ensure_ascii=False, indent=2))
            else:
                _print_summary(doc)
            return 0

        if args.oracle:
            doc = run_oracle_for_models(only=only, seed=args.seed, repeat=args.repeat,
                                        save_golden=not args.no_golden,
                                        shape_overrides=shape_override, rebuild=True)
            if args.json:
                print(json.dumps(doc, ensure_ascii=False, indent=2))
            else:
                _print_summary(doc)
            return 0

        if args.verify_golden:
            rows = verify_golden(only=only, seed=args.seed, precision=args.precision)
            if args.json:
                print(json.dumps(rows, ensure_ascii=False, indent=2))
            else:
                for r in rows:
                    print("%-16s %-20s %s" % (r["status"], r["id"],
                                              {k: r.get(k) for k in ("pass", "max_abs", "max_ulp")} if r.get("pass") is not None else r.get("error", "")))
            return 0 if all(r["status"] in ("ok", "skip_no_prepared", "skip_no_golden") for r in rows) else 1

        doc = load_json(MODELS_JSON_PATH)
        if not doc:
            print("models.json 不存在，先运行 --build", file=sys.stderr)
            return 2
        if args.list or not (args.summary or args.json):
            _print_list(doc)
        if args.summary or args.json:
            if args.json:
                print(json.dumps(doc, ensure_ascii=False, indent=2))
            else:
                _print_summary(doc)
        return 0
    except ModelLibError as e:
        print("ERROR: %s" % e, file=sys.stderr)
        return 2


def _load_outputs_npz(path):
    """加载 golden npz（out:: 前缀）或普通 npz（全部数组）。"""
    with np.load(path, allow_pickle=False) as z:
        keys = list(z.files)
        if any(k.startswith("out::") for k in keys):
            return {k[5:]: np.array(z[k]) for k in keys if k.startswith("out::")}
        if "__meta__" in keys and "output_order" in str(z["__meta__"].item()):
            meta = json.loads(str(z["__meta__"].item()))
            return {k: np.array(z["out::" + k]) for k in meta.get("output_order", [])}
        return {k: np.array(z[k]) for k in keys if k != "__meta__"}


if __name__ == "__main__":
    sys.exit(main())
