#!/usr/bin/env python3
"""xmnpu_e2e_model.py -- M1 end-to-end model validation harness.

Pipeline (all host-side except the final guarded device step):

    prepared ONNX + golden npz
      -> xmnpu_compile.compile_model(..., precision=f16)
      -> physical NHWC/f16 plan + ELF materialization
      -> local xmnpu_graph_compiler.interpret() with host NCHW-f32 -> NHWC-f16 inputs
      -> xmnpu_preflight (strict, 0 unwaived ERROR) gate
      -> adb push plan + padded input hex/bin + ELFs, run xmnpu_kgraph_run under
         flock(.devlock) + timeout, pull outputs
      -> NHWC-f16 -> NCHW-f32 decode and golden compare (f16 tolerance)

Modes (--dry-run | --local-only | default device):
  dry_run : compile + IO contract only (no interpret / guard / device).
  local   : compile + local interpret + guard preflight + device artifact staging.
  device  : local + guard, then guarded single-shot device run (only if all gates
            pass).  A failed gate never touches the device.

Runner pass-through (opt-in; default device command unchanged):
  --runner-timing / --runner-iters N / --runner-reuse N / --runner-frames N /
  --runner-reuse-stream / --runner-quiet forward the safe xmnpu_kgraph_run
  subset (TIMING line, iteration count, resident frames, R2 stream reuse, quiet
  logs) for same-precision perf A/B.  Experimental runner flags
  (--reuse-subgraph*, --reuse-fd-budget, ...) are deliberately not exposed.

IO layout contract
------------------
The plan works in physical NHWC f16.  Lowering returns ``CompileResult.io_layout``
(also ``report["io_layout"]``) as agreed with kc-ir:

    {"version": 1, "internal_layout": "NHWC", "internal_dtype": "f16",
     "channel_align": 16,
     "inputs":  {name: {"logical_layout": "NCHW", "physical_layout": "NHWC",
                        "dtype": "f16", "logical_shape": [N,C,H,W],
                        "physical_shape": [N,H,W,Cp], "channel_pad": Cp}},
     "outputs": {...}}

If lowering has not emitted ``io_layout`` yet (P0 legacy path), the harness
infers NCHW -> NHWC physical layout with no channel padding from the golden
shapes.  Inputs are cast f32 -> f16 (round-to-nearest-even) before layout
conversion; input channel padding is zero filled.  Outputs take the first
``C_logical`` channels of every NHWC row and transpose back to NCHW.

Device safety: all remote writes stay under ``/data/local/tmp/fsr4_npu``
(default ``.../xmnpu/m1_e2e``), the runner is invoked through ``su -c`` with
``flock -x 0`` on ``/data/local/tmp/fsr4_npu/.devlock`` and ``timeout``; no
system partition is touched.  If root is missing the run is blocked, not
retried.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import xmnpu_model_lib as ML  # noqa: E402

SCHEMA = "xmnpu.m1.e2e.v1"
TOOL_VERSION = "1.0"
TARGET_MODELS = ["mnist", "super_resolution", "mobilenetv2", "squeezenet11", "resnet18_v2"]
# Full 23-model registry (manifest order from models/models.json: original 18 +
# 5 P4 non-CNN models).  M1's five device-approved targets remain the default
# CLI selection; the other 18 are registered as suite "extended" for local-only
# / dry-run driving.  Device execution remains gated separately and the 5 P4
# non-CNN models are NOT part of the original 18-model device matrix.
ALL_MODELS = [
    "mnist", "super_resolution", "candy", "mosaic", "ultraface_rfb320",
    "mobilenetv2", "mobilenetv2_int8", "squeezenet11", "shufflenetv2",
    "shufflenetv2_int8", "googlenet", "inceptionv1", "densenet121",
    "emotion_ferplus", "tinyyolov2", "tinyyolov3", "efficientnet_lite4",
    "resnet18_v2",
    "mlp_tabular", "attn_pool", "wide_deep_rec", "seq_tagging_mlp",
    "embedding_lookup",
]
# P4 non-CNN host-registry models (2026-12-24); they use suite "extended" so
# the existing extended-device gate stays in force, and keep their own
# host+device evidence/declaration and separate device gate.
P4_NONCNN_MODELS = [
    "mlp_tabular", "attn_pool", "wide_deep_rec", "seq_tagging_mlp",
    "embedding_lookup",
]
EXTENDED_MODELS = [m for m in ALL_MODELS if m not in TARGET_MODELS]
DEFAULT_PRECISION = "f16"
MODELS_DIR = os.path.join(ROOT, "models")
PREPARED_DIR = os.path.join(MODELS_DIR, "prepared")
GOLDEN_DIR = os.path.join(MODELS_DIR, "golden")
REPORTS_DIR = os.path.join(MODELS_DIR, "reports")
ARTIFACTS_DIR = os.path.join(ROOT, "artifacts", "xmnpu")
STOCK_KERNELS_DIR = os.path.join(ROOT, "artifacts", "mac-analysis", "kernels")
DEFAULT_WORK_ROOT = "/tmp/xmnpu_m1_e2e"
DEFAULT_REMOTE_ROOT = "/data/local/tmp/fsr4_npu/xmnpu/m1_e2e"
DEVICE_LOCK = "/data/local/tmp/fsr4_npu/.devlock"
DEVICE_LD_LIBRARY_PATH = "/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64"
DEFAULT_RUNNER = os.path.join(ROOT, "tools", "npu", "out", "xmnpu_kgraph_run")
DEFAULT_SERIAL = "192.168.233.158:5555"
REPORT_PREFIX = "m1_"
PRECISION_TO_DTYPE = {"f16": "float16", "f32": "float32"}
# M1 tolerance policy (lead decision 2026-12-21, notes/xmnpu-v1-spec.md §2):
#   default gate: per-element |a-b| <= atol + rtol*|ref| (f16 atol=rtol=2e-2);
#   ULP target: max_ulp <= 2 on |ref| >= 1e-3 is reported, and is a hard gate
#   only in --strict-ulp mode.  All-element ULP is still reported (max_ulp_all)
#   but is not a gate because near-zero/subnormal f16 values inflate it.
ULP_TARGET = 2
ULP_NONZERO_ABS_MIN = 1e-3

# Per-model declared M1 tolerances (lead tolerance ruling 2026-12-21, synced with kc-ir).
# Every M1 report records atol/rtol/gate plus `f16_reference_note`; ULP / per-op
# diagnostics are retained unchanged and the declared tolerance never rewrites them.
DEFAULT_F16_REFERENCE_NOTE = (
    "M1 default f16 gate (notes/xmnpu-v1-spec.md §2): per-element |a-b| <= atol + rtol*|ref| "
    "with atol=rtol=2e-2 vs ORT CPU golden; all-element and |ref|>=1e-3 ULP metrics are "
    "reported in parallel and --strict-ulp additionally requires nonzero-domain max_ulp<=2."
)
_MOBILEV2_F16_NOTE = (
    "M1 lead tolerance ruling 2026-12-21 (synced with kc-ir), mobilenetv2 only: this ~100-node "
    "deep f16 model accumulates layer-wise f16 rounding, plus device conv writes f16 then "
    "tile_add_f16 adds bias (second rounding), giving a noise floor ~0.04. kc-ir's ORT "
    "f16-storage reference simulation measured max_abs=0.0365 (other 4 M1 models unchanged, "
    "0 failures); not a lowering bug. Declared tolerance atol=0.05, rtol=0.02; per-op purity "
    "and all ULP metrics are still reported without relaxation."
)
MODEL_TOLERANCE_OVERRIDES: Dict[str, Dict[str, Any]] = {
    "mobilenetv2": {
        "atol": 0.05, "rtol": 0.02,
        "gate": "atol_rtol",
        "ruling": "lead tolerance ruling 2026-12-21 (synced with kc-ir)",
        "basis_detail": "declared per-model f16 tolerance",
        "f16_reference_note": _MOBILEV2_F16_NOTE,
        "kc_ir_f16_reference": {
            "method": "ORT f16-storage simulation (kc-ir)",
            "max_abs": 0.0365,
            "other_m1_models_failures": 0,
            "noise_floor_estimate": 0.04,
            "conclusion": "f16 rounding accumulation, not a lowering bug",
        },
    },
    "mnist": {"atol": 2e-2, "rtol": 2e-2, "f16_reference_note": DEFAULT_F16_REFERENCE_NOTE},
    "super_resolution": {"atol": 2e-2, "rtol": 2e-2,
                         "f16_reference_note": DEFAULT_F16_REFERENCE_NOTE},
    "squeezenet11": {"atol": 2e-2, "rtol": 2e-2,
                     "f16_reference_note": DEFAULT_F16_REFERENCE_NOTE},
    "resnet18_v2": {"atol": 2e-2, "rtol": 2e-2,
                    "f16_reference_note": DEFAULT_F16_REFERENCE_NOTE},
}

# Extended-model tolerance declarations (lead P1 instruction 2026-12-21).
EXTENDED_F16_NOTE = (
    "Extended model f16 gate declaration (notes/xmnpu-v1-spec.md §2): per-element "
    "|a-b| <= atol + rtol*|ref| with atol=rtol=2e-2 vs ORT CPU golden; all-element and "
    "|ref|>=1e-3 ULP metrics are reported in parallel and --strict-ulp additionally "
    "requires nonzero-domain max_ulp<=2. This model is newly registered for local-only "
    "driving (no local/device evidence yet); the tolerance is provisional and any change "
    "requires a lead tolerance ruling."
)
# Per-model extended tolerance overrides. Lead tolerance ruling 2026-12-22 (synced with
# kc-ir): candy/mosaic only use atol=0.6/rtol=0.02 (default gate metrics are retained).
_CANDY_MOSAIC_F16_NOTE = (
    "Lead tolerance ruling 2026-12-22 (synced with kc-ir), candy/mosaic only: deep f16 "
    "accumulation (9x9 conv etc.) vs ORT CPU f32 golden, not a lowering bug. Default "
    "extended gate atol=rtol=2e-2 fails 407/150528 (candy, max_abs=0.687) and 368/150528 "
    "(mosaic, max_abs=1.333); failures are almost all at |ref|<10, relative error for "
    "|ref|>=100 is <=0.53%/1.14%, corr>0.999998. Declared tolerance atol=0.6, rtol=0.02 "
    "(basis notes/xmnpu-candy-mosaic-f16-tolerance.md); default-gate and all ULP metrics "
    "are reported unchanged; other models are not relaxed. TODO P2/P3: add an f32 "
    "accumulation path to restore the default 2e-2 gate."
)
EXTENDED_TOLERANCE_OVERRIDES: Dict[str, Dict[str, Any]] = {
    "candy": {
        "atol": 0.6, "rtol": 0.02,
        "ruling": "lead tolerance ruling 2026-12-22 (synced with kc-ir)",
        "basis_detail": "declared per-model f16 tolerance (notes/xmnpu-candy-mosaic-f16-tolerance.md)",
        "f16_reference_note": _CANDY_MOSAIC_F16_NOTE,
        "kc_ir_f16_reference": {
            "method": "local f16 lowering e2e vs ORT CPU f32 golden (kc-ir)",
            "default_atol": 0.02, "default_rtol": 0.02,
            "default_fail_count": 407, "total_elements": 150528,
            "max_abs": 0.68718,
            "max_rel_abs_ge_100": 0.00527,
            "min_atol_for_rtol_002": 0.43826,
            "conclusion": "f16 deep accumulation, not a lowering bug",
            "restore_default_todo": "TODO P2/P3: f32 accumulation path to restore default 2e-2 gate",
        },
    },
    "mosaic": {
        "atol": 0.6, "rtol": 0.02,
        "ruling": "lead tolerance ruling 2026-12-22 (synced with kc-ir)",
        "basis_detail": "declared per-model f16 tolerance (notes/xmnpu-candy-mosaic-f16-tolerance.md)",
        "f16_reference_note": _CANDY_MOSAIC_F16_NOTE,
        "kc_ir_f16_reference": {
            "method": "local f16 lowering e2e vs ORT CPU f32 golden (kc-ir)",
            "default_atol": 0.02, "default_rtol": 0.02,
            "default_fail_count": 368, "total_elements": 150528,
            "max_abs": 1.33270,
            "max_rel_abs_ge_100": 0.01137,
            "min_atol_for_rtol_002": 0.52050,
            "conclusion": "f16 deep accumulation, not a lowering bug",
            "restore_default_todo": "TODO P2/P3: f32 accumulation path to restore default 2e-2 gate",
        },
    },
}
P4_NONCNN_F16_NOTE = (
    "P4 non-CNN f16 gate declaration (notes/xmnpu-p4-noncnn.md §10/§11; "
    "notes/xmnpu-v1-spec.md §2): per-element |a-b| <= atol + rtol*|ref| with "
    "atol=rtol=2e-2 vs ORT CPU golden. Host compile+interpret and the separate "
    "device gate both pass 5/5 under this default gate (2026-12-24); all-element "
    "and |ref|>=1e-3 ULP metrics remain diagnostic only and --strict-ulp is not "
    "claimed (host max_ulp diagnostics: mlp_tabular=1, attn_pool=1, "
    "wide_deep_rec=119, seq_tagging_mlp=16, embedding_lookup=0). These models are "
    "registered as suite=extended for host compile/interpret/dry-run metadata only; "
    "they are not in the original 18-model device matrix and keep the separate "
    "device gate tools/xmnpu_noncnn_device.py."
)
P4_NONCNN_ULP_DIAGNOSTIC: Dict[str, float] = {
    "mlp_tabular": 1.0,
    "attn_pool": 1.0,
    "wide_deep_rec": 119.0,
    "seq_tagging_mlp": 16.0,
    "embedding_lookup": 0.0,
}


def _p4_noncnn_tolerance_decl(model_id: str) -> Dict[str, Any]:
    return {
        "precision": "f16",
        "gate": "atol_rtol",
        "atol": 2e-2,
        "rtol": 2e-2,
        "ulp_target": ULP_TARGET,
        "ulp_domain_min_abs": ULP_NONZERO_ABS_MIN,
        "strict_ulp_required": False,
        "basis": "atol_rtol",
        "declared": True,
        "f16_reference_note": P4_NONCNN_F16_NOTE,
        "ulp_metrics_retained": True,
        "quantized": False,
        "source": ("notes/xmnpu-v1-spec.md §2 + notes/xmnpu-p4-noncnn.md §10/§11 "
                   "(P4 non-CNN declaration 2026-12-24)"),
        "provisional": False,
        "ruling": ("P4 non-CNN default f16 gate 2026-12-24 (atol=rtol=2e-2; "
                   "max_ulp diagnostic only)"),
        "evidence": {
            "host_compile_interpret": "5/5 PASS",
            "device_default_gate": ("5/5 PASS (separate gate; not the original "
                                    "18-model device matrix)"),
            "strict_ulp_passed": False,
            "max_ulp_diagnostic": P4_NONCNN_ULP_DIAGNOSTIC.get(model_id),
        },
    }


QUANT_TOLERANCE_NOTE = (
    "Quantized (QLinear int8/u8) model declaration (notes/xmnpu-v1-spec.md §2): quantized "
    "outputs must match the reference bit-for-bit, so the gate is exact bitwise equality "
    "rather than an f16 atol/rtol band. Note: the exported ONNX graph returns f32 "
    "(dequantized) tensors and golden is f32; kc-ir's quant lowering route must preserve "
    "exact reference semantics end-to-end. f16/ULP diagnostics are retained but are not "
    "the gate for this model."
)
INT32_EXACT_NOTE = (
    "Integer output declared bitwise exact per spec §2 (int/quant/logical outputs are not "
    "subject to f16 atol/rtol)."
)


def _io(name: str, shape: Sequence[Any], dtype: str = "float32",
        layout: Optional[str] = None, onnx_shape: Optional[Sequence[Any]] = None,
        **extra: Any) -> Dict[str, Any]:
    dims = [int(x) for x in shape]
    if layout is None:
        layout = "NCHW" if len(dims) == 4 else ("NC" if len(dims) == 2 else "linear")
    row: Dict[str, Any] = {"name": name, "shape": dims, "dtype": dtype, "layout": layout}
    if onnx_shape is not None:
        row["onnx_shape"] = list(onnx_shape)
    if extra:
        row.update(extra)
    return row


def _m1_tolerance_decl(model_id: str) -> Dict[str, Any]:
    ov = MODEL_TOLERANCE_OVERRIDES[model_id]
    tol: Dict[str, Any] = {
        "precision": "f16",
        "gate": "atol_rtol",
        "atol": float(ov["atol"]),
        "rtol": float(ov["rtol"]),
        "ulp_target": ULP_TARGET,
        "ulp_domain_min_abs": ULP_NONZERO_ABS_MIN,
        "strict_ulp_required": False,
        "basis": "atol_rtol",
        "declared": True,
        "f16_reference_note": ov.get("f16_reference_note", DEFAULT_F16_REFERENCE_NOTE),
        "ulp_metrics_retained": True,
        "quantized": False,
        "source": ("notes/xmnpu-v1-spec.md §2 + lead M1 tolerance decision 2026-12-21"
                   " + per-model declaration"),
        # Internal declaration aid (mirrors make_tolerance_policy fields).
        "_override": dict(ov),
    }
    return tol


def _extended_f16_tolerance_decl(model_id: str) -> Dict[str, Any]:
    tol: Dict[str, Any] = {
        "precision": "f16",
        "gate": "atol_rtol",
        "atol": 2e-2,
        "rtol": 2e-2,
        "ulp_target": ULP_TARGET,
        "ulp_domain_min_abs": ULP_NONZERO_ABS_MIN,
        "strict_ulp_required": False,
        "basis": "atol_rtol",
        "declared": True,
        "f16_reference_note": EXTENDED_F16_NOTE,
        "ulp_metrics_retained": True,
        "quantized": False,
        "source": ("notes/xmnpu-v1-spec.md §2 + P1 18-model registration declaration "
                   "2026-12-21 (provisional until first local evidence)"),
        "provisional": True,
    }
    ov = EXTENDED_TOLERANCE_OVERRIDES.get(model_id)
    if ov:
        tol.update({
            "atol": float(ov["atol"]),
            "rtol": float(ov["rtol"]),
            "f16_reference_note": ov["f16_reference_note"],
            "ruling": ov["ruling"],
            "basis_detail": ov["basis_detail"],
            "kc_ir_f16_reference": dict(ov["kc_ir_f16_reference"]),
            "provisional": False,
            "source": ("notes/xmnpu-v1-spec.md §2 + lead tolerance ruling 2026-12-22 "
                       "(synced with kc-ir) + notes/xmnpu-candy-mosaic-f16-tolerance.md"),
            "todo": ov["kc_ir_f16_reference"]["restore_default_todo"],
        })
    return tol


def _exact_quant_tolerance_decl(model_id: str) -> Dict[str, Any]:
    return {
        "precision": "exact",
        "gate": "bitwise_exact",
        "atol": 0.0,
        "rtol": 0.0,
        "ulp_target": 0,
        "ulp_domain_min_abs": ULP_NONZERO_ABS_MIN,
        "strict_ulp_required": False,
        "basis": "bitwise_exact",
        "declared": True,
        "f16_reference_note": QUANT_TOLERANCE_NOTE,
        "ulp_metrics_retained": True,
        "source": ("notes/xmnpu-v1-spec.md §2 (quantized int8/u8 bitwise exact) + "
                   "P1 18-model registration declaration 2026-12-21"),
        "quantized": True,
        "quant_domain": "int8/u8",
        "provisional": True,
        "quant_note": ("external ONNX/golden tensors are f32 dequantized; exact bitwise "
                       "gate applies to end-to-end output bytes once kc-ir quant lowering lands"),
    }


# Complete 23-model registry metadata (names/shapes/dtypes/layouts as exported by
# each prepared ONNX and confirmed by golden; shapes are the static batch=1
# golden shapes, onnx_shape is recorded when ONNX itself keeps a dynamic dim).
_MODEL_ROWS: Dict[str, Dict[str, Any]] = {
    "mnist": {
        "category": "classification", "suite": "M1",
        "inputs": [_io("Input3", [1, 1, 28, 28])],
        "outputs": [_io("Plus214_Output_0", [1, 10])],
    },
    "super_resolution": {
        "category": "image_to_image", "suite": "M1",
        "inputs": [_io("input", [1, 1, 224, 224])],
        "outputs": [_io("output", [1, 1, 672, 672])],
    },
    "candy": {
        "category": "style_transfer", "suite": "extended",
        "inputs": [_io("input1", [1, 3, 224, 224])],
        "outputs": [_io("output1", [1, 3, 224, 224])],
        "notes": "style transfer; needs InstanceNormalization/Pad/Resize/Cast/Floor/Div etc.",
    },
    "mosaic": {
        "category": "style_transfer", "suite": "extended",
        "inputs": [_io("input1", [1, 3, 224, 224])],
        "outputs": [_io("output1", [1, 3, 224, 224])],
        "notes": "style transfer; same graph family as candy.",
    },
    "ultraface_rfb320": {
        "category": "detection", "suite": "extended",
        "inputs": [_io("input", [1, 3, 240, 320])],
        "outputs": [
            _io("scores", [1, 4420, 2], layout="linear"),
            _io("boxes", [1, 4420, 4], layout="linear"),
        ],
        "notes": "two rank-3 outputs (scores/boxes); needs Softmax/Exp/Div/Gather etc.",
    },
    "mobilenetv2": {
        "category": "classification", "suite": "M1",
        "inputs": [_io("input", [1, 3, 224, 224])],
        "outputs": [_io("output", [1, 1000], onnx_shape=["batch_size", 1000])],
    },
    "mobilenetv2_int8": {
        "category": "classification_quant", "suite": "extended",
        "inputs": [_io("input", [1, 3, 224, 224])],
        "outputs": [_io("output", [1, 1000], onnx_shape=["batch_size", 1000])],
        "quantized": True,
        "notes": ("QLinearConv/QLinearMatMul + com.microsoft::QLinearAdd/QLinearGlobalAveragePool; "
                  "requires kc-ir quant lowering (exact bitwise route)."),
    },
    "squeezenet11": {
        "category": "classification", "suite": "M1",
        "inputs": [_io("data", [1, 3, 224, 224])],
        "outputs": [_io("squeezenet0_flatten0_reshape0", [1, 1000])],
    },
    "shufflenetv2": {
        "category": "classification", "suite": "extended",
        "inputs": [_io("input", [1, 3, 224, 224])],
        "outputs": [_io("output", [1, 1000])],
        "notes": "needs Split/ReduceMean etc. for local lowering.",
    },
    "shufflenetv2_int8": {
        "category": "classification_quant", "suite": "extended",
        "inputs": [_io("input", [1, 3, 224, 224])],
        "outputs": [_io("output", [1, 1000])],
        "quantized": True,
        "notes": "QLinearConv/QLinearMatMul + Quantize/Dequantize + com.microsoft::QLinearAdd.",
    },
    "googlenet": {
        "category": "classification", "suite": "extended",
        "inputs": [_io("data_0", [1, 3, 224, 224])],
        "outputs": [_io("prob_1", [1, 1000])],
        "notes": "needs LRN/Softmax etc. for local lowering.",
    },
    "inceptionv1": {
        "category": "classification", "suite": "extended",
        "inputs": [_io("data_0", [1, 3, 224, 224])],
        "outputs": [_io("prob_1", [1, 1000])],
        "notes": "same family as googlenet; needs LRN/Softmax etc.",
    },
    "densenet121": {
        "category": "classification", "suite": "extended",
        "inputs": [_io("data_0", [1, 3, 224, 224])],
        "outputs": [_io("fc6_1", [1, 1000, 1, 1])],
        "notes": ("non-standard rank-4 NCHW classification output [1,1000,1,1]; "
                  "121 conv/BN layers, 32.7 MB weights."),
    },
    "emotion_ferplus": {
        "category": "classification", "suite": "extended",
        "inputs": [_io("Input3", [1, 1, 64, 64])],
        "outputs": [_io("Plus692_Output_0", [1, 8])],
        "notes": "grayscale 64x64; ONNX has 31 initializer-style inputs; golden has 1 real input.",
    },
    "tinyyolov2": {
        "category": "detection", "suite": "extended",
        "inputs": [_io("image", [1, 3, 416, 416])],
        "outputs": [_io("grid", [1, 125, 13, 13])],
        "notes": "63.5 MB weights; needs kc-ir local-drive cooperation.",
    },
    "tinyyolov3": {
        "category": "detection", "suite": "extended",
        "inputs": [
            _io("input_1", [1, 3, 416, 416]),
            _io("image_shape", [1, 2], layout="linear"),
        ],
        "outputs": [
            _io("yolonms_layer_1", [1, 2535, 4], layout="linear",
                onnx_shape=[1, None, 4]),
            _io("yolonms_layer_1:1", [1, 80, 2535], layout="linear",
                onnx_shape=[1, 80, None]),
            _io("yolonms_layer_1:2", [1, 0, 3], dtype="int32", layout="linear",
                onnx_shape=[1, "unk__23", 3]),
        ],
        "output_overrides": {
            "yolonms_layer_1:2": {
                "precision": "exact",
                "gate": "bitwise_exact",
                "dtype": "int32",
                "basis": "integer_output_bitwise_exact",
                "note": INT32_EXACT_NOTE,
            },
        },
        "notes": ("2 inputs (input_1 + image_shape [1,2]) and 3 outputs including empty "
                  "int32 tensor [1,0,3] (golden shape); graph has Loop/NonMaxSuppression "
                  "control flow, non-goal for v1.0 compiler; expected blocked/unsupported."),
    },
    "efficientnet_lite4": {
        "category": "classification", "suite": "extended",
        "inputs": [_io("images:0", [1, 224, 224, 3], layout="NHWC")],
        "outputs": [_io("Softmax:0", [1, 1000])],
        "notes": ("logical input is rank-4 NHWC [1,224,224,3] (unlike other models); "
                  "needs kc-ir NHWC io_layout + Softmax lowering."),
    },
    "resnet18_v2": {
        "category": "classification", "suite": "M1",
        "inputs": [_io("data", [1, 3, 224, 224])],
        "outputs": [_io("resnetv22_dense0_fwd", [1, 1000])],
    },
    "mlp_tabular": {
        "category": "tabular_mlp", "suite": "extended",
        "inputs": [_io("features", [1, 32])],
        "outputs": [_io("probs", [1, 10])],
        "notes": ("P4 synthetic tabular MLP (Gemm/Relu/Softmax, opset 13, static); "
                  "host compile/interpret/dry-run registry only, not the original "
                  "18-model device matrix; separate device gate "
                  "tools/xmnpu_noncnn_device.py; f16 atol=rtol=2e-2; max_ulp=1 "
                  "diagnostic."),
    },
    "attn_pool": {
        "category": "attention_pooling", "suite": "extended",
        "inputs": [_io("query", [1, 16])],
        "outputs": [_io("embedding", [1, 16])],
        "notes": ("P4 synthetic attention-pooling block (Gemm/Softmax/Add/Relu, "
                  "opset 13, static); host registry only, not the original 18-model "
                  "device matrix; separate device gate "
                  "tools/xmnpu_noncnn_device.py; f16 atol=rtol=2e-2; max_ulp=1 "
                  "diagnostic."),
    },
    "wide_deep_rec": {
        "category": "recommendation", "suite": "extended",
        "inputs": [_io("user_features", [1, 48])],
        "outputs": [_io("logits", [1, 16])],
        "notes": ("P4 synthetic Wide & Deep recommendation MLP (Gemm/Relu/Add, "
                  "opset 13, static); host registry only, not the original 18-model "
                  "device matrix; separate device gate "
                  "tools/xmnpu_noncnn_device.py; f16 atol=rtol=2e-2; max_ulp=119 "
                  "diagnostic, strict_ulp not passed/claimed."),
    },
    "seq_tagging_mlp": {
        "category": "sequence_tagging", "suite": "extended",
        "inputs": [_io("token_emb", [1, 16, 8], layout="linear")],
        "outputs": [_io("logits", [1, 16, 2], layout="linear")],
        "notes": ("P4 synthetic fixed-length sequence tagging MLP (rank-3 input, "
                  "Flatten/Gemm/Relu/Reshape, opset 13, static); host registry only, "
                  "not the original 18-model device matrix; separate device gate "
                  "tools/xmnpu_noncnn_device.py; f16 atol=rtol=2e-2; max_ulp=16 "
                  "diagnostic, strict_ulp not passed/claimed."),
    },
    "embedding_lookup": {
        "category": "embedding", "suite": "extended",
        "inputs": [_io("token_ids", [1, 8], dtype="int64", layout="linear")],
        "outputs": [_io("embeddings", [1, 8, 8], layout="linear")],
        "golden_input_rule": "randint[0,9], numpy default_rng(seed=0), int64",
        "notes": ("P4 synthetic int64 embedding lookup (Gather, opset 13, static); "
                  "rank-2 token_ids is linear (no NC padding); host registry only, "
                  "not the original 18-model device matrix; separate device gate "
                  "tools/xmnpu_noncnn_device.py; f16 atol=rtol=2e-2; max_ulp=0."),
    },
}


def _build_model_spec(model_id: str, row: Dict[str, Any]) -> Dict[str, Any]:
    suite = str(row["suite"])
    if model_id in P4_NONCNN_MODELS:
        tol = _p4_noncnn_tolerance_decl(model_id)
    elif suite == "M1":
        tol = _m1_tolerance_decl(model_id)
        # Keep declaration dictionary JSON/report friendly; the override fields
        # themselves are read through MODEL_TOLERANCE_OVERRIDES below.
        tol.pop("_override", None)
    elif row.get("quantized"):
        tol = _exact_quant_tolerance_decl(model_id)
    else:
        tol = _extended_f16_tolerance_decl(model_id)
    if row.get("output_overrides"):
        tol = dict(tol)
        tol["output_overrides"] = row["output_overrides"]
    inputs = [dict(x) for x in row["inputs"]]
    outputs = [dict(x) for x in row["outputs"]]
    spec: Dict[str, Any] = {
        "id": model_id,
        "suite": suite,
        "category": row.get("category", "unknown"),
        "model_rel": os.path.join("prepared", model_id + ".onnx").replace(os.sep, "/"),
        "golden_rel": os.path.join("golden", model_id + ".npz").replace(os.sep, "/"),
        "model_path": "models/prepared/%s.onnx" % model_id,
        "golden_path": "models/golden/%s.npz" % model_id,
        "inputs": inputs,
        "outputs": outputs,
        "input_names": [x["name"] for x in inputs],
        "output_names": [x["name"] for x in outputs],
        "tolerance": tol,
        "precision_route": "exact" if tol.get("precision") == "exact" else "f16",
        "quantized": bool(row.get("quantized")),
        "golden_input_rule": row.get(
            "golden_input_rule",
            "uniform[-1,1], numpy default_rng(seed=0), float32"),
        "notes": row.get("notes", ""),
    }
    return spec


MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    mid: _build_model_spec(mid, _MODEL_ROWS[mid]) for mid in ALL_MODELS
}


def get_model_spec(model_id: str) -> Optional[Dict[str, Any]]:
    return MODEL_SPECS.get(str(model_id))


def registry_rows() -> List[Dict[str, Any]]:
    """Compact registry table for --list-models / reports."""
    rows: List[Dict[str, Any]] = []
    for mid in ALL_MODELS:
        s = MODEL_SPECS[mid]
        tol = s["tolerance"]
        rows.append({
            "id": mid,
            "suite": s["suite"],
            "category": s["category"],
            "inputs": [{"name": x["name"], "shape": x["shape"], "dtype": x["dtype"],
                        "layout": x["layout"]} for x in s["inputs"]],
            "outputs": [{"name": x["name"], "shape": x["shape"], "dtype": x["dtype"],
                         "layout": x["layout"]} for x in s["outputs"]],
            "tolerance": {
                "precision": tol.get("precision"),
                "gate": tol.get("gate"),
                "atol": tol.get("atol"),
                "rtol": tol.get("rtol"),
                "declared": True,
                "provisional": bool(tol.get("provisional")),
                "quantized": bool(tol.get("quantized")),
                "output_overrides": dict(tol.get("output_overrides") or {}),
            },
            "model_path": s["model_path"],
            "golden_path": s["golden_path"],
            "precision_route": s["precision_route"],
            "notes": s.get("notes", ""),
        })
    return rows


_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_.\-]+$")
# Complete runner arguments (including buf:relfile pairs) embedded in the remote command.
_SAFE_ARG_RE = re.compile(r"^[A-Za-z0-9_.\-/:]+$")
# Relative input/output paths and ELF tokens (no colon).
_SAFE_FILE_RE = re.compile(r"^[A-Za-z0-9_.\-/]+$")
_SAFE_REMOTE_RE = re.compile(r"^/data/local/tmp/fsr4_npu(/[A-Za-z0-9_.\-/]+)?$")
_ELF_TOKEN_RE = re.compile(r"([A-Za-z0-9_.\-/]+\.elf)\b")


class ModelE2EError(Exception):
    """Structured harness error (does not touch the device)."""

    def __init__(self, code: str, message: str, *, hint: Optional[str] = None,
                 details: Optional[Dict[str, Any]] = None):
        super().__init__("%s: %s" % (code, message))
        self.code = str(code)
        self.message = str(message)
        self.hint = hint
        self.details = details or {}

    def to_dict(self) -> Dict[str, Any]:
        out = {"code": self.code, "message": self.message}
        if self.hint:
            out["hint"] = self.hint
        if self.details:
            out["details"] = _json_safe(self.details)
        return out


# ------------------------------------------------------------------ small helpers
def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _display_path(path: Optional[str]) -> Optional[str]:
    if path is None:
        return None
    ap = os.path.abspath(str(path))
    try:
        rel = os.path.relpath(ap, ROOT)
    except ValueError:
        return ap
    if not rel.startswith(".." + os.sep) and rel != "..":
        return rel.replace(os.sep, "/")
    return ap


def _safe_id(text: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_.\-]", "_", str(text))
    return s or "model"


def _abs(path: str) -> str:
    return os.path.abspath(os.path.expanduser(str(path)))


def _reset_dir(path: str) -> None:
    ap = _abs(path)
    if ap == os.sep or ap in (ROOT, HERE, _abs(MODELS_DIR), _abs(REPORTS_DIR)):
        raise ValueError("refusing to clear protected directory: %r" % ap)
    if os.path.isdir(ap):
        shutil.rmtree(ap)
    elif os.path.exists(ap):
        os.remove(ap)
    os.makedirs(ap, exist_ok=True)


def _json_safe(obj: Any) -> Any:
    """Convert numpy / non-finite values into strict-JSON-safe Python objects."""
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    if isinstance(obj, (str, int, bool)) or obj is None:
        return obj
    return str(obj)


def _write_json(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp.%d" % os.getpid()
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(_json_safe(obj), fh, ensure_ascii=False, indent=1, sort_keys=False)
        fh.write("\n")
    os.replace(tmp, path)


def _write_text(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)


def _exc_dict(exc: BaseException) -> Dict[str, Any]:
    if hasattr(exc, "to_dict"):
        try:
            d = exc.to_dict()
            if isinstance(d, dict):
                return d
        except Exception:
            pass
    out = {"type": type(exc).__name__, "message": str(exc)}
    for key in ("code", "hint", "details"):
        val = getattr(exc, key, None)
        if val:
            out[key] = _json_safe(val)
    return out


# ------------------------------------------------------------------ cases / golden
@dataclass
class Case:
    id: str
    model_path: str
    golden_path: str
    precision: str = DEFAULT_PRECISION
    spec: Optional[Dict[str, Any]] = None


def default_case(model_id: str, models_dir: str = MODELS_DIR) -> Case:
    if model_id not in ALL_MODELS:
        raise ModelE2EError(
            "E_UNKNOWN_MODEL",
            "unknown registered model %r" % model_id,
            hint="valid models: " + ", ".join(ALL_MODELS))
    model_path = os.path.join(models_dir, "prepared", model_id + ".onnx")
    golden_path = os.path.join(models_dir, "golden", model_id + ".ref.npz")
    if not os.path.isfile(golden_path):
        golden_path = os.path.join(models_dir, "golden", model_id + ".npz")
    missing = [p for p in (model_path, golden_path) if not os.path.isfile(p)]
    if missing:
        raise ModelE2EError(
            "E_CASE_FILES_MISSING",
            "missing model files: " + ", ".join(missing),
            hint="run tools/xmnpu_model_lib.py prepare / oracle for this model")
    return Case(id=model_id, model_path=model_path, golden_path=golden_path,
                spec=get_model_spec(model_id))


def load_golden_checked(case: Case) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Load golden npz and verify model sha256 / id metadata.

    Returns (golden, info).  Raises ModelE2EError on hard mismatch.
    """
    if not os.path.isfile(case.golden_path):
        raise ModelE2EError("E_GOLDEN_MISSING", "golden file not found: %s" % case.golden_path)
    if not os.path.isfile(case.model_path):
        raise ModelE2EError("E_MODEL_MISSING", "prepared model not found: %s" % case.model_path)
    try:
        golden = ML.load_golden_npz(case.golden_path)
    except Exception as exc:
        raise ModelE2EError("E_GOLDEN_LOAD", "cannot load golden %s: %s: %s" % (
            case.golden_path, type(exc).__name__, exc))
    meta = dict(golden.get("meta") or {})
    model_sha = sha256_file(case.model_path)
    golden_sha = sha256_file(case.golden_path)
    info: Dict[str, Any] = {
        "path": _display_path(case.golden_path),
        "sha256": golden_sha,
        "model_sha256": model_sha,
        "meta": {
            k: meta[k] for k in (
                "id", "seed", "created_at", "ort_version", "provider",
                "golden_source", "reference_backend", "onnx_version",
                "quant_semantics", "prepared_sha256", "input_spec")
            if k in meta
        },
        "golden_source": meta.get("golden_source", "onnxruntime"),
        "input_names": list(golden["inputs"].keys()),
        "output_names": list(golden["outputs"].keys()),
        "sha_match": None,
        "warnings": [],
    }
    if meta.get("id") is not None and str(meta["id"]) != case.id:
        raise ModelE2EError(
            "E_GOLDEN_ID_MISMATCH",
            "golden id %r != case id %r" % (str(meta["id"]), case.id),
            details={"golden_meta_id": meta.get("id"), "case_id": case.id})
    if meta.get("prepared_sha256"):
        info["sha_match"] = (str(meta["prepared_sha256"]) == model_sha)
        if not info["sha_match"]:
            raise ModelE2EError(
                "E_GOLDEN_MODEL_MISMATCH",
                "prepared model sha256 does not match golden metadata "
                "(model=%s golden=%s)" % (model_sha[:16], str(meta["prepared_sha256"])[:16]),
                hint="regenerate golden with tools/xmnpu_model_lib.py oracle <id> after prepare")
    if meta.get("seed") is not None and int(meta["seed"]) != 0:
        info["warnings"].append("golden meta seed=%r (spec default is 0)" % meta.get("seed"))
    # Validate golden tensors against the registered metadata (23-model registry).
    spec = case.spec if case.spec is not None else get_model_spec(case.id)
    if spec is not None:
        spec_in = {x["name"]: x for x in spec["inputs"]}
        spec_out = {x["name"]: x for x in spec["outputs"]}
        if set(spec_in) != set(golden["inputs"]):
            raise ModelE2EError(
                "E_GOLDEN_SPEC_MISMATCH",
                "golden inputs %r != registered %r for %r" % (
                    sorted(golden["inputs"]), sorted(spec_in), case.id))
        if set(spec_out) != set(golden["outputs"]):
            raise ModelE2EError(
                "E_GOLDEN_SPEC_MISMATCH",
                "golden outputs %r != registered %r for %r" % (
                    sorted(golden["outputs"]), sorted(spec_out), case.id))
        for kind, arrs, want in (("input", golden["inputs"], spec_in),
                                 ("output", golden["outputs"], spec_out)):
            for name, arr in arrs.items():
                arr = np.asarray(arr)
                exp_shape = [int(x) for x in want[name]["shape"]]
                exp_dtype = str(want[name].get("dtype") or "float32")
                if list(arr.shape) != exp_shape or np.dtype(arr.dtype) != np.dtype(exp_dtype):
                    raise ModelE2EError(
                        "E_GOLDEN_SPEC_MISMATCH",
                        "%s %r: golden shape/dtype %r/%s != registered %r/%s for %r" % (
                            kind, name, list(arr.shape), arr.dtype, exp_shape, exp_dtype,
                            case.id))
        info["spec_id"] = case.id
        info["spec_checked"] = True
    return golden, info


# ------------------------------------------------------------------ IO contract
_LAYOUT_ALIASES = {
    "nchw": "NCHW", "nhwc": "NHWC", "nc": "NC", "linear": "linear",
    "flat": "linear", "none": "linear", "": "linear",
}
_DTYPE_ALIASES = {
    "f16": "float16", "float16": "float16", "half": "float16",
    "f32": "float32", "float32": "float32", "float": "float32",
    "f64": "float64", "float64": "float64", "double": "float64",
}


def _canon_layout(value: Any, rank: int, *, default: bool = True) -> str:
    if value is None or str(value).strip() == "":
        if not default:
            return ""
        return "NCHW" if rank == 4 else ("NC" if rank == 2 else "linear")
    s = str(value).strip().lower()
    if s in _LAYOUT_ALIASES:
        return _LAYOUT_ALIASES[s]
    return str(value).strip().upper()


def _canon_dtype(value: Any, default: str) -> str:
    if value is None or str(value).strip() == "":
        return default
    s = str(value).strip().lower()
    if s in _DTYPE_ALIASES:
        return _DTYPE_ALIASES[s]
    if s in ("int8", "uint8", "int32", "int64", "bool"):
        return s
    raise ModelE2EError("E_IO_DTYPE", "unsupported io_layout dtype %r" % (value,))


def _io_section_map(section: Any) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    if isinstance(section, dict):
        for key, val in section.items():
            if isinstance(val, dict):
                out[str(key)] = dict(val)
    elif isinstance(section, list):
        for ent in section:
            if not isinstance(ent, dict):
                continue
            nm = ent.get("name") or ent.get("logical_name")
            if nm is not None:
                out[str(nm)] = dict(ent)
    return out


def _lookup_io_entry(entries: Dict[str, Dict[str, Any]], name: str
                     ) -> Optional[Dict[str, Any]]:
    if name in entries:
        return entries[name]
    for key, ent in entries.items():
        for alias in ("name", "logical_name", "tensor", "value"):
            if ent.get(alias) is not None and str(ent[alias]) == name:
                return ent
        if key == name:
            return ent
    return None


def _entry_buffer_name(name: str, ent: Dict[str, Any]) -> str:
    for key in ("buffer", "buffer_name", "plan_buffer", "legacy_name", "ir_name"):
        val = ent.get(key)
        if val:
            return str(val)
    return name


def _shape_ints(shape: Any, what: str, *, allow_zero: bool = False) -> List[int]:
    try:
        out = [int(x) for x in shape]
    except Exception as exc:
        raise ModelE2EError("E_IO_SHAPE", "%s: bad shape %r (%s)" % (what, shape, exc))
    if any(x < 0 for x in out) or (not allow_zero and any(x == 0 for x in out)):
        raise ModelE2EError("E_IO_SHAPE", "%s: non-static shape %r" % (what, out))
    return out


def _canon_index_constraints(raw: Any, what: str) -> List[Dict[str, Any]]:
    """Normalize lowering ``index_constraints`` (runtime int64 Gather indices)."""
    if raw is None:
        return []
    if not isinstance(raw, (list, tuple)):
        raise ModelE2EError(
            "E_IO_LAYOUT", "%s: index_constraints must be a list, got %s" % (
                what, type(raw).__name__))
    out: List[Dict[str, Any]] = []
    for k, c in enumerate(raw):
        if not isinstance(c, dict):
            raise ModelE2EError(
                "E_IO_LAYOUT", "%s: index_constraints[%d] must be a dict" % (what, k))
        kind = str(c.get("kind") or "gather_index_i64")
        if kind != "gather_index_i64":
            raise ModelE2EError(
                "E_IO_LAYOUT", "%s: unsupported index_constraints[%d] kind %r" % (
                    what, k, kind))
        try:
            axis = int(c.get("axis", 0))
            d = int(c.get("D"))
            kval = int(c.get("K")) if c.get("K") is not None else None
        except Exception as exc:
            raise ModelE2EError(
                "E_IO_LAYOUT", "%s: bad index_constraints[%d] numbers: %s" % (what, k, exc))
        if axis != 0:
            raise ModelE2EError(
                "E_IO_LAYOUT", "%s: index_constraints[%d]: unsupported Gather axis=%d "
                "(only axis=0 has the runtime int64 path)" % (what, k, axis))
        if d <= 0:
            raise ModelE2EError(
                "E_IO_LAYOUT", "%s: index_constraints[%d]: Gather D=%d must be > 0" % (
                    what, k, d))
        if kval is not None and kval <= 0:
            raise ModelE2EError(
                "E_IO_LAYOUT", "%s: index_constraints[%d]: Gather K=%d must be > 0" % (
                    what, k, kval))
        ent = {"kind": kind, "axis": axis, "D": d}
        if kval is not None:
            ent["K"] = kval
        out.append(ent)
    return out


def _validate_input_index_constraints(array: np.ndarray, spec: Dict[str, Any],
                                      constraints: Optional[List[Dict[str, Any]]] = None
                                      ) -> None:
    """Reject runtime int64 Gather indices that would truncate or go out of range.

    P1 lowering packs a runtime int64 Gather index element's low 32 bits
    (little-endian) into the int32 gather index buffer via ``copy2d``.  The host
    therefore requires every element to have zero high 32 bits and to lie in
    ``[0, D)`` for its Gather node (ONNX Gather indices are in range; negative
    indices are not wrapped).  Raising here (and in ``build_io_contract``)
    prevents silent low-word truncation and avoids producing an input payload
    or running a plan for bad evidence.
    """
    cons = spec.get("index_constraints") if constraints is None else constraints
    if not cons:
        return
    name = str(spec.get("name") if spec.get("name") is not None else "?")
    arr = np.asarray(array)
    if arr.dtype.kind in ("i", "u"):
        values = [int(v) for v in arr.ravel().tolist()]
    else:
        try:
            with np.errstate(invalid="ignore", over="ignore"):
                flat = arr.astype(np.int64).ravel()
        except Exception as exc:
            raise ModelE2EError(
                "E_INPUT_INDEX_RANGE",
                "input %r: cannot interpret runtime Gather indices (dtype %s) as int64: %s" % (
                    name, arr.dtype, exc))
        values = [int(v) for v in flat.tolist()]
    shape = tuple(int(d) for d in arr.shape)
    for c in cons:
        d = int(c["D"])
        axis = int(c.get("axis", 0))
        for pos, v in enumerate(values):
            reason = None
            if v < 0:
                reason = "negative index (runtime negative indices are not normalized)"
            elif v > 0xFFFFFFFF:
                reason = ("high 32 bits nonzero (value does not fit the int32 "
                          "low-word gather index; silent truncation is not allowed)")
            elif v >= d:
                reason = "index >= D (out of range)"
            if reason is None:
                continue
            coord = tuple(int(x) for x in np.unravel_index(pos, shape)) if shape else ()
            coord_s = "(" + ", ".join(str(x) for x in coord) + ")"
            raise ModelE2EError(
                "E_INPUT_INDEX_RANGE",
                "input %r index at %s (flat %d) = %d is invalid for runtime int64 "
                "Gather(axis=%d, D=%d): %s" % (name, coord_s, pos, v, axis, d, reason),
                hint=("runtime int64 Gather index elements must satisfy 0 <= index < D and "
                      "index < 2**32 (high 32 bits zero); P1 lowering copies the low 32-bit "
                      "word into the int32 gather index"),
                details={"input": name, "position": list(coord), "flat_index": int(pos),
                         "value": int(v), "axis": axis, "D": d,
                         "kind": str(c.get("kind")), "reason": reason})


def _precheck_golden_index_constraints(
        case: Any, golden_inputs: Dict[str, np.ndarray], *,
        precision: str = DEFAULT_PRECISION, tile_backend: str = "off") -> None:
    """Validate runtime int64 Gather golden indices before compile_model writes.

    ``compile_model`` is value-blind (its inputs are the ONNX path, not golden
    tensors) and writes ``plan.xkg``/``ir_v2.json`` into ``out_dir`` before
    ``build_io_contract`` can inspect golden values.  For the P1 f16 path we
    therefore derive the lowering ``io_layout.index_constraints`` in memory
    first and run the same ``E_INPUT_INDEX_RANGE`` validation.  Best-effort:
    models without a runtime int64 Gather index input, non-P1 routes, or
    import/lowering failures are left to the normal compile path and the
    contract validation after compile.
    """
    if str(precision).lower() != "f16":
        return
    try:
        from xmnpu_onnx_importer import import_onnx
        from xmnpu_lowering import lower_graph
        graph = import_onnx(case.model_path, default_batch=1, fold_constants=True,
                            verify=True)
    except Exception:  # noqa: BLE001 - normal compile reports parse/lowering errors
        return
    has_runtime_i64_idx = False
    for nd in graph.nodes:
        if nd.op != "Gather" or len(nd.inputs) < 2:
            continue
        idx_name = nd.inputs[1]
        if idx_name not in graph.inputs:
            continue
        iv = graph.values.get(idx_name)
        if iv is not None and str(iv.dtype) == "i64":
            has_runtime_i64_idx = True
            break
    if not has_runtime_i64_idx:
        return
    try:
        lres = lower_graph(
            graph, precision="f16",
            tile_backend=("tileir" if tile_backend == "tileir" else None))
    except Exception:  # noqa: BLE001 - compile_model emits the E_LOWERING diagnostics
        return
    layout = getattr(lres, "io_layout", None) or {}
    for name, ent in (layout.get("inputs") or {}).items():
        cons = _canon_index_constraints(
            ent.get("index_constraints"), "io_layout.inputs[%r]" % name)
        if cons and name in golden_inputs:
            _validate_input_index_constraints(golden_inputs[name], {"name": name}, cons)


def build_io_contract(io_layout: Optional[Dict[str, Any]],
                      golden_inputs: Dict[str, np.ndarray],
                      golden_outputs: Dict[str, np.ndarray],
                      precision: str = DEFAULT_PRECISION,
                      spec: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Build the host<->plan IO contract from lowering metadata or golden shapes.

    ``spec`` is the registered 23-model metadata (input/output logical layout,
    dtype and shape).  Registry layout hints are needed for tensors whose
    logical layout cannot be inferred from the rank alone: efficientnet_lite4
    has a logical NHWC rank-4 input, and tinyyolov3 has rank-2/rank-3 "linear"
    tensors (image_shape [1,2], detection outputs) that must not receive the
    rank-2 NC channel padding.
    """
    if precision not in PRECISION_TO_DTYPE:
        raise ModelE2EError("E_PRECISION", "unsupported precision %r" % (precision,),
                            hint="supported: " + ", ".join(PRECISION_TO_DTYPE))
    default_dtype = PRECISION_TO_DTYPE[precision]
    spec_inputs = {str(x.get("name")): x for x in ((spec or {}).get("inputs") or [])}
    spec_outputs = {str(x.get("name")): x for x in ((spec or {}).get("outputs") or [])}
    layout = dict(io_layout or {})
    source = "io_layout" if layout else "inferred"
    explicit_dtype = layout.get("internal_dtype")
    internal_dtype = _canon_dtype(explicit_dtype, default_dtype)
    if explicit_dtype is not None and internal_dtype != default_dtype:
        raise ModelE2EError(
            "E_IO_PRECISION_MISMATCH",
            "io_layout internal_dtype=%r != precision %r (%s)" % (
                explicit_dtype, precision, default_dtype))
    align_default = 1
    if layout.get("channel_align") is not None:
        try:
            align_default = int(layout["channel_align"])
        except Exception:
            raise ModelE2EError("E_IO_LAYOUT", "bad channel_align %r" % (layout["channel_align"],))
        if align_default < 1:
            raise ModelE2EError("E_IO_LAYOUT", "channel_align must be >= 1")
    internal_layout = str(layout.get("internal_layout") or "NHWC") if source == "io_layout" else "NHWC"
    entries_in = _io_section_map(layout.get("inputs"))
    entries_out = _io_section_map(layout.get("outputs"))
    warnings: List[str] = []

    def build_one(kind: str, name: str, arr: np.ndarray,
                  entries: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        what = "%s %r" % (kind, name)
        allow_zero = (kind == "output")
        shape = _shape_ints(list(np.asarray(arr).shape), what + " golden",
                            allow_zero=allow_zero)
        hint = (spec_inputs if kind == "input" else spec_outputs).get(name) or {}
        hint_layout = hint.get("layout")
        hint_shape = hint.get("shape")
        ent = _lookup_io_entry(entries, name)
        ent = dict(ent or {})
        index_constraints: List[Dict[str, Any]] = []
        if kind == "input":
            index_constraints = _canon_index_constraints(
                ent.get("index_constraints"), what)
            if index_constraints:
                _validate_input_index_constraints(arr, {"name": name}, index_constraints)
        logical_shape = _shape_ints(ent.get("logical_shape", shape),
                                    what + " logical_shape", allow_zero=allow_zero)
        if logical_shape != shape:
            raise ModelE2EError(
                "E_IO_SHAPE_MISMATCH",
                "%s: io_layout logical_shape %r != golden shape %r" % (
                    what, logical_shape, shape),
                hint="golden may be stale; regenerate or fix lowering io_layout")
        if hint_shape is not None and logical_shape != list(hint_shape):
            raise ModelE2EError(
                "E_IO_SHAPE_MISMATCH",
                "%s: logical_shape / golden shape %r != registered layout shape %r" % (
                    what, logical_shape, list(hint_shape)),
                hint="the registered model spec and prepared model/golden disagree")
        rank = len(logical_shape)
        explicit_logical = ent.get("logical_layout")
        if explicit_logical is not None and str(explicit_logical).strip() != "":
            logical_layout = _canon_layout(explicit_logical, rank)
            if hint_layout is not None:
                hint_canon = _canon_layout(hint_layout, rank)
                if logical_layout != hint_canon:
                    raise ModelE2EError(
                        "E_IO_LAYOUT",
                        "%s: lowering logical_layout %r conflicts with registered layout %r" % (
                            what, logical_layout, hint_canon),
                        hint="fix lowering io_layout (registry declares the ONNX tensor layout)")
        elif hint_layout is not None:
            logical_layout = _canon_layout(hint_layout, rank)
        else:
            logical_layout = _canon_layout(None, rank)
        phys_raw = ent.get("physical_layout")
        if phys_raw is None or str(phys_raw).strip() == "":
            # P0 legacy IR (and the default internal representation) stores
            # rank-4 feature maps as NHWC; kc-ir's io_layout states this
            # explicitly, while older plans/golden only carry shapes.
            if rank == 4:
                physical_layout = internal_layout if internal_layout in ("NCHW", "NHWC") else "NHWC"
            elif rank == 2:
                physical_layout = "linear" if logical_layout == "linear" else "NC"
            else:
                physical_layout = "linear"
        else:
            physical_layout = _canon_layout(phys_raw, rank)
        raw_dtype = ent.get("dtype")
        golden_dtype = np.asarray(arr).dtype.name
        if raw_dtype is None or str(raw_dtype).strip() == "":
            # Integer/logical outputs stay integer in the plan/device buffer
            # (e.g. tinyyolov3 yolonms_layer_1:2 int32 [1,0,3]); float outputs
            # default to the internal compute dtype (f16).
            if kind == "output" and golden_dtype in (
                    "int8", "uint8", "int32", "int64", "bool"):
                dtype = golden_dtype
            else:
                dtype = internal_dtype
        else:
            dtype = _canon_dtype(raw_dtype, internal_dtype)
        buf_name = _entry_buffer_name(name, ent)
        ent_align = ent.get("channel_align", align_default)
        try:
            ent_align = int(ent_align)
        except Exception:
            raise ModelE2EError("E_IO_LAYOUT", "%s: bad channel_align %r" % (what, ent_align))
        if ent_align < 1:
            raise ModelE2EError("E_IO_LAYOUT", "%s: channel_align must be >= 1" % what)

        channel_pad = 0
        pad_extra = 0
        phys_in = ent.get("physical_shape")
        phys_in = (_shape_ints(phys_in, what + " physical_shape", allow_zero=allow_zero)
                   if phys_in is not None else None)
        pad_decl = ent.get("channel_pad")
        decl: Optional[int] = None
        if pad_decl is not None:
            try:
                decl = int(pad_decl)
            except Exception:
                raise ModelE2EError("E_IO_LAYOUT", "%s: bad channel_pad %r" % (what, pad_decl))
            if decl < 0:
                raise ModelE2EError("E_IO_LAYOUT", "%s: negative channel_pad %d" % (what, decl))

        def _resolve_cp(logical_c: int, axis: int, *, auto_align: bool,
                        other_axes: Optional[Sequence[int]] = None) -> int:
            """Resolve padded channel count Cp.

            kc-ir lowering emits ``channel_pad == Cp`` (total padded channel
            count, matching ``physical_shape[axis]``).  For robustness we also
            accept the legacy harness spelling ``channel_pad == Cp - C`` when
            physical_shape disambiguates it, and normalize the contract to Cp.
            """
            if phys_in is not None:
                if len(phys_in) != rank:
                    raise ModelE2EError(
                        "E_IO_LAYOUT", "%s: physical_shape must be rank %d" % (what, rank))
                expected_other = (list(other_axes) if other_axes is not None
                                  else [d for i, d in enumerate(logical_shape) if i != axis])
                actual_other = [d for i, d in enumerate(phys_in) if i != axis]
                for pd, ld in zip(actual_other, expected_other):
                    if pd != ld:
                        raise ModelE2EError(
                            "E_IO_SHAPE_MISMATCH",
                            "%s: physical_shape %r non-channel axes %r != expected %r "
                            "(only pixel/channel axis %d may pad)" % (
                                what, phys_in, actual_other, expected_other, axis))
                cp = phys_in[axis]
                if cp < logical_c:
                    raise ModelE2EError(
                        "E_IO_LAYOUT",
                        "%s: physical channel count %d < logical C=%d" % (what, cp, logical_c))
                if decl is not None and decl not in (cp, cp - logical_c):
                    raise ModelE2EError(
                        "E_IO_LAYOUT",
                        "%s: channel_pad=%d matches neither total Cp=%d nor extra Cp-C=%d" % (
                            what, decl, cp, cp - logical_c))
                return cp
            if decl is not None:
                if decl == 0:
                    return logical_c
                if decl < logical_c:
                    raise ModelE2EError(
                        "E_IO_LAYOUT",
                        "%s: channel_pad=%d is smaller than logical C=%d (field must be total Cp)" % (
                            what, decl, logical_c))
                return decl
            if auto_align and ent_align > 1:
                return ((logical_c + ent_align - 1) // ent_align) * ent_align
            return logical_c

        if rank == 4 and logical_layout == "NCHW" and physical_layout == "NHWC":
            n, c, h, w = logical_shape
            channel_pad = _resolve_cp(c, 3, auto_align=True, other_axes=[n, h, w])
            expected_phys = [n, h, w, channel_pad]
            if phys_in is not None:
                if phys_in != expected_phys:
                    raise ModelE2EError(
                        "E_IO_LAYOUT",
                        "%s: physical_shape %r != expected %r (channel_pad=Cp=%d)" % (
                            what, phys_in, expected_phys, channel_pad))
            physical_shape = expected_phys
            c_logical = c
            pad_extra = channel_pad - c
            if channel_pad > c:
                host_convert = "NCHW_f32->f16->NHWC (zero_pad_to_C=%d)" % channel_pad
            else:
                host_convert = "NCHW_f32->f16->NHWC"
            if kind == "output":
                host_convert = "NHWC_f16(Cp=%d)->take_C=%d->NCHW_f32" % (channel_pad, c)
        else:
            if logical_layout != physical_layout:
                raise ModelE2EError(
                    "E_IO_LAYOUT_UNSUPPORTED",
                    "%s: unsupported layout conversion %s -> %s (only NCHW->NHWC rank 4)" % (
                        what, logical_layout, physical_layout))
            if rank == 4 and logical_layout == "NCHW":
                # NCHW->NCHW: identity shape only (no channel padding in this
                # path; kc-ir uses NCHW->NHWC for rank-4 feature maps).
                if decl not in (None, 0, logical_shape[1]):
                    raise ModelE2EError(
                        "E_IO_LAYOUT_UNSUPPORTED",
                        "%s: channel_pad=%r unsupported for NCHW->NCHW" % (what, pad_decl))
                if phys_in is not None and list(phys_in) != logical_shape:
                    raise ModelE2EError(
                        "E_IO_SHAPE_MISMATCH",
                        "%s: physical_shape %r != logical_shape %r for NCHW->NCHW" % (
                            what, phys_in, logical_shape))
                physical_shape = list(logical_shape)
                channel_pad = logical_shape[1]
                c_logical = logical_shape[1]
                pad_extra = 0
                host_convert = "NCHW_f32->f16" if dtype == "float16" else "identity"
            elif rank >= 2:
                # Same-layout tensors may still pad the channel axis:
                #   NHWC rank-4 (e.g. efficientnet_lite4 input at green image),
                #   NC rank-2 (mnist logits [1,10] -> [1,16]),
                #   linear rank-3 / rank-2 outputs (ultraface boxes/scores,
                #   tinyyolov3 rank-3 outputs, including zero-size tensors).
                if rank == 4 and logical_layout == "NHWC":
                    axis = 3
                    auto = True
                elif rank == 2 and logical_layout == "NC":
                    axis = 1
                    auto = True
                else:
                    axis = rank - 1
                    auto = (decl is not None or phys_in is not None)
                c_logical = logical_shape[axis]
                channel_pad = _resolve_cp(c_logical, axis, auto_align=auto)
                expected_phys = list(logical_shape)
                expected_phys[axis] = channel_pad
                if phys_in is not None and phys_in != expected_phys:
                    raise ModelE2EError(
                        "E_IO_SHAPE_MISMATCH",
                        "%s: physical_shape %r != expected %r (Cp=%d at axis %d)" % (
                            what, phys_in, expected_phys, channel_pad, axis))
                physical_shape = expected_phys
                pad_extra = channel_pad - c_logical
                if pad_extra > 0:
                    if kind == "input":
                        host_convert = "%s_f32->f16 (zero_pad_last_to_C=%d)" % (
                            logical_layout if rank >= 2 else "linear", channel_pad)
                    else:
                        host_convert = "%s_%s(Cp=%d,take_C=%d)->logical" % (
                            logical_layout, dtype, channel_pad, c_logical)
                else:
                    host_convert = "identity_f32->f16" if (
                        kind == "input" and dtype == "float16") else "identity"
            else:
                # rank < 2: no channel axis; no padding.
                if decl not in (None, 0):
                    raise ModelE2EError(
                        "E_IO_LAYOUT_UNSUPPORTED",
                        "%s: channel_pad=%r supported only for rank>=2 tensors" % (
                            what, pad_decl))
                if phys_in is not None and list(phys_in) != logical_shape:
                    raise ModelE2EError(
                        "E_IO_SHAPE_MISMATCH",
                        "%s: physical_shape %r != logical_shape %r" % (
                            what, phys_in, logical_shape))
                physical_shape = list(logical_shape)
                channel_pad = 0
                c_logical = 1
                pad_extra = 0
                host_convert = "identity"
        # (NCHW->NHWC and same-layout paths converge here.)
        payload_bytes = int(np.prod(physical_shape, dtype=np.int64)) * int(np.dtype(dtype).itemsize)
        spec_out = {
            "name": name,
            "buffer": buf_name,
            "logical_layout": logical_layout,
            "physical_layout": physical_layout,
            "logical_shape": logical_shape,
            "physical_shape": physical_shape,
            "dtype": dtype,
            "itemsize": int(np.dtype(dtype).itemsize),
            "channel_pad": int(channel_pad),
            "pad_extra": int(pad_extra),
            "channel_align": int(ent_align),
            "payload_bytes": payload_bytes,
            "host_convert": host_convert,
        }
        if index_constraints:
            spec_out["index_constraints"] = index_constraints
        return spec_out

    inputs = [build_one("input", n, golden_inputs[n], entries_in) for n in golden_inputs]
    outputs = [build_one("output", n, golden_outputs[n], entries_out) for n in golden_outputs]
    extra_in = sorted(set(entries_in) - set(golden_inputs))
    extra_out = sorted(set(entries_out) - set(golden_outputs))
    if extra_in or extra_out:
        raise ModelE2EError(
            "E_IO_EXTRA_ENTRY",
            "io_layout has entries missing from golden (inputs=%r outputs=%r)" % (extra_in, extra_out))
    return {
        "source": source,
        "version": layout.get("version"),
        "internal_layout": internal_layout,
        "internal_dtype": internal_dtype,
        "channel_align": align_default,
        "inputs": inputs,
        "outputs": outputs,
        "warnings": warnings,
    }


def encode_input(array: np.ndarray, spec: Dict[str, Any]) -> bytes:
    """Logical golden input -> physical plan bytes (layout transpose + zero pad)."""
    arr = np.asarray(array)
    lshape = list(spec["logical_shape"])
    if list(arr.shape) != lshape:
        raise ModelE2EError(
            "E_INPUT_SHAPE",
            "input %r shape %r != contract logical_shape %r" % (
                spec["name"], list(arr.shape), lshape))
    if spec.get("index_constraints"):
        _validate_input_index_constraints(arr, spec, spec["index_constraints"])
    dtype = np.dtype(spec["dtype"])
    try:
        with np.errstate(over="ignore", invalid="ignore"):
            x = arr.astype(dtype)
    except Exception as exc:
        raise ModelE2EError("E_INPUT_CONVERT",
                            "input %r: cannot cast %s -> %s: %s" % (
                                spec["name"], arr.dtype, dtype, exc))
    logical = spec["logical_layout"]
    physical = spec["physical_layout"]
    rank = len(lshape)
    if rank == 4 and logical == "NCHW" and physical == "NHWC":
        x = np.transpose(x, (0, 2, 3, 1))
        ch_axis = 3
        c = lshape[1]
    elif rank == 4 and logical == "NHWC" and physical == "NHWC":
        # Logical NHWC input (efficientnet_lite4 images:0 [1,224,224,3]):
        # channel axis is the LAST axis, not axis 1.
        ch_axis = 3
        c = lshape[3]
    elif rank == 4 and logical == "NCHW" and physical == "NCHW":
        ch_axis = 1
        c = lshape[1]
    elif rank in (2, 3) and logical == physical:
        ch_axis = rank - 1
        c = lshape[-1]
    else:
        raise ModelE2EError(
            "E_IO_LAYOUT_UNSUPPORTED",
            "input %r: no host encoder for %s -> %s" % (
                spec["name"], logical, physical))
    cp = int(spec["channel_pad"])
    if cp == 0:
        cp = c
    if cp < c:
        raise ModelE2EError(
            "E_IO_LAYOUT",
            "input %r: channel_pad=%d (Cp) < logical C=%d" % (spec["name"], cp, c))
    if x.shape[ch_axis] != cp:
        new_shape = list(x.shape)
        new_shape[ch_axis] = cp
        padded = np.zeros(tuple(new_shape), dtype=dtype)
        if ch_axis == 1:
            padded[:, :c] = x
        else:
            padded[..., :c] = x
        x = padded
    if list(x.shape) != list(spec["physical_shape"]):
        raise ModelE2EError(
            "E_INPUT_SHAPE",
            "input %r: encoded shape %r != physical_shape %r" % (
                spec["name"], list(x.shape), spec["physical_shape"]))
    return np.ascontiguousarray(x).tobytes()


def decode_output(raw: bytes, spec: Dict[str, Any]) -> np.ndarray:
    """Physical plan output bytes -> logical array (strip padding / NHWC->NCHW)."""
    payload = int(spec["payload_bytes"])
    if raw is None or len(raw) < payload:
        raise ModelE2EError(
            "E_OUTPUT_SHORT",
            "output %r: buffer has %d bytes, need payload %d bytes (physical_shape=%r)" % (
                spec["name"], len(raw) if raw is not None else 0, payload,
                spec["physical_shape"]))
    dtype = np.dtype(spec["dtype"])
    phys = list(spec["physical_shape"])
    arr = np.frombuffer(bytes(raw[:payload]), dtype=dtype).reshape(tuple(phys))
    logical = spec["logical_layout"]
    physical = spec["physical_layout"]
    rank = len(phys)
    lshape = list(spec["logical_shape"])
    if rank == 4 and logical == "NCHW" and physical == "NHWC":
        c = int(lshape[1])
        if arr.shape[-1] < c:
            raise ModelE2EError(
                "E_OUTPUT_SHAPE",
                "output %r: physical channel count %d < logical C=%d" % (
                    spec["name"], arr.shape[-1], c))
        arr = np.transpose(arr[..., :c], (0, 3, 1, 2))
    elif rank == 4 and logical == "NCHW" and physical == "NCHW":
        c = int(lshape[1])
        if arr.shape[1] < c:
            raise ModelE2EError(
                "E_OUTPUT_SHAPE",
                "output %r: physical channel count %d < logical C=%d" % (
                    spec["name"], arr.shape[1], c))
        arr = arr[:, :c]
    elif rank == 4 and logical == "NHWC" and physical == "NHWC":
        c = int(lshape[3])
        if arr.shape[-1] < c:
            raise ModelE2EError(
                "E_OUTPUT_SHAPE",
                "output %r: physical channel count %d < logical C=%d" % (
                    spec["name"], arr.shape[-1], c))
        arr = arr[..., :c]
    elif rank in (2, 3) and logical == physical:
        # NC / linear rank-2/3 outputs may carry a padded last axis
        # (repeat/take/slice tensors such as ultraface boxes/scores or
        # tinyyolov3 yolonms outputs).
        c = int(lshape[-1])
        if arr.shape[-1] < c:
            raise ModelE2EError(
                "E_OUTPUT_SHAPE",
                "output %r: physical channel count %d < logical C=%d" % (
                    spec["name"], arr.shape[-1], c))
        arr = arr[..., :c]
    out = np.ascontiguousarray(arr)
    if list(out.shape) != lshape:
        raise ModelE2EError(
            "E_OUTPUT_SHAPE",
            "output %r: decoded shape %r != logical_shape %r" % (
                spec["name"], list(out.shape), lshape))
    return out


# ------------------------------------------------------------------ plan / ELF
def parse_plan(plan_text: str) -> Dict[str, Any]:
    """Parse the subset of xkg plan text needed for staging/ELF discovery."""
    buffers: Dict[str, Dict[str, Any]] = {}
    nodes: List[Dict[str, Any]] = []
    errors: List[str] = []
    for ln, raw in enumerate(plan_text.splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        toks = line.split()
        kw = toks[0]
        if kw == "buf":
            if len(toks) < 3:
                errors.append("line %d: short buf line" % ln)
                continue
            try:
                size = int(toks[2])
            except ValueError:
                errors.append("line %d: bad buffer size %r" % (ln, toks[2]))
                continue
            buffers[toks[1]] = {"size": size, "init": toks[3] if len(toks) > 3 else "zero",
                                "line": ln}
        elif kw == "node":
            if len(toks) < 4:
                errors.append("line %d: short node line" % ln)
                continue
            nodes.append({"id": toks[1], "elf": toks[2], "kernel": toks[3], "line": ln})
    return {"buffers": buffers, "nodes": nodes, "errors": errors}


def plan_elf_tokens(plan_text: str, parsed: Optional[Dict[str, Any]] = None) -> List[str]:
    parsed = parsed or parse_plan(plan_text)
    toks: List[str] = []
    if parsed["nodes"]:
        for nd in parsed["nodes"]:
            if nd["elf"] not in toks:
                toks.append(nd["elf"])
    else:
        for m in _ELF_TOKEN_RE.finditer(plan_text):
            if m.group(1) not in toks:
                toks.append(m.group(1))
    return toks


def _safe_elf_token(token: str) -> str:
    tok = str(token).replace("\\", "/")
    if not tok or os.path.isabs(tok) or any(p == ".." for p in tok.split("/")):
        raise ModelE2EError("E_UNSAFE_ELF_TOKEN", "unsafe ELF token %r" % (token,))
    return tok


def _static_elf_candidates(base: str) -> List[str]:
    aliases = {
        "convSplitHW.elf": os.path.join(ARTIFACTS_DIR, "conv_raw",
                                        "conv_16x16_c16_oc16_3x3_f16.elf"),
        "quant_stock.elf": os.path.join(ARTIFACTS_DIR, "quantraw", "quant.elf"),
        "int8_quant_dd.elf": os.path.join(ARTIFACTS_DIR, "kernels", "int8_quant_dd.elf"),
    }
    cands: List[str] = []
    if base in aliases:
        cands.append(aliases[base])
    search_roots = [ARTIFACTS_DIR, STOCK_KERNELS_DIR]
    for root in search_roots:
        for sub in ("kernels", "quantraw", "tile/elfs", "tile", "conv_raw"):
            cands.append(os.path.join(root, *sub.split("/"), base))
        cands.append(os.path.join(root, base))
    if os.path.isdir(ARTIFACTS_DIR):
        for dirpath, dirnames, filenames in os.walk(ARTIFACTS_DIR):
            dirnames.sort()
            if base in filenames:
                cands.append(os.path.join(dirpath, base))
    if os.path.isdir(STOCK_KERNELS_DIR):
        for dirpath, dirnames, filenames in os.walk(STOCK_KERNELS_DIR):
            dirnames.sort()
            if base in filenames:
                cands.append(os.path.join(dirpath, base))
    seen: List[str] = []
    for p in cands:
        if p not in seen:
            seen.append(p)
    return seen


def materialize_elfs(plan_path: Optional[str], plan_text: str,
                     compiled: Optional[Dict[str, Any]], elf_dir: str,
                     *, artifacts_dir: Optional[str] = None) -> Dict[str, Any]:
    """Create a self-contained ELF directory for a plan (dynamic + static)."""
    global ARTIFACTS_DIR
    saved_artifacts = ARTIFACTS_DIR
    if artifacts_dir is not None:
        ARTIFACTS_DIR = _abs(artifacts_dir)
    try:
        elf_dir = _abs(elf_dir)
        _reset_dir(elf_dir)
        errors: List[str] = []
        dynamic: List[Dict[str, Any]] = []
        resolved: List[Dict[str, Any]] = []
        missing: List[Dict[str, Any]] = []
        parsed = parse_plan(plan_text)
        tokens = plan_elf_tokens(plan_text, parsed)

        if compiled:
            if compiled.get("elem_configs"):
                try:
                    import xmnpu_graph_compiler as GC
                    r = GC.write_elem_elf(compiled, elf_dir)
                    if r:
                        p, data = r
                        dynamic.append({"kind": "elem", "path": _display_path(p),
                                        "file": os.path.basename(p), "bytes": len(data),
                                        "sha256": sha256_bytes(data)})
                except Exception as exc:
                    errors.append("write_elem_elf failed: %s: %s" % (type(exc).__name__, exc))
            if compiled.get("phase_elf") or compiled.get("phase_configs"):
                try:
                    import xmnpu_phase as PH
                    r = PH.write_phase_elf(compiled, elf_dir)
                    if r:
                        p, data = r
                        dynamic.append({"kind": "phase", "path": _display_path(p),
                                        "file": os.path.basename(p), "bytes": len(data),
                                        "sha256": sha256_bytes(data)})
                except Exception as exc:
                    errors.append("write_phase_elf failed: %s: %s" % (type(exc).__name__, exc))
            if compiled.get("tile_funcs"):
                try:
                    import xmnpu_tileir_ops as TO
                    r = TO.write_tile_elf(compiled, elf_dir)
                    if r:
                        p, data = r
                        dynamic.append({"kind": "tile", "path": _display_path(p),
                                        "file": os.path.basename(p), "bytes": len(data),
                                        "sha256": sha256_bytes(data)})
                except Exception as exc:
                    errors.append("write_tile_elf failed: %s: %s" % (type(exc).__name__, exc))

        for token in tokens:
            try:
                rel = _safe_elf_token(token)
            except ModelE2EError as exc:
                errors.append(exc.message)
                missing.append({"token": token, "reason": exc.code, "candidates": []})
                continue
            base = os.path.basename(rel)
            dst = os.path.join(elf_dir, *rel.split("/"))
            if os.path.isfile(dst) and os.path.getsize(dst) > 0:
                data = open(dst, "rb").read()
                resolved.append({"token": token, "file": rel, "path": _display_path(dst),
                                 "source": "compiled_dynamic", "bytes": len(data),
                                 "sha256": sha256_bytes(data)})
                continue
            # dynamic writes use basename; copy to token path if it differs.
            dyn_base = os.path.join(elf_dir, base)
            if rel != base and os.path.isfile(dyn_base) and os.path.getsize(dyn_base) > 0:
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copyfile(dyn_base, dst)
                data = open(dst, "rb").read()
                resolved.append({"token": token, "file": rel, "path": _display_path(dst),
                                 "source": "compiled_dynamic", "bytes": len(data),
                                 "sha256": sha256_bytes(data)})
                continue
            cands = [p for p in _static_elf_candidates(base) if os.path.isfile(p)]
            if not cands:
                missing.append({"token": token, "reason": "not_found", "candidates": []})
                continue
            src = cands[0]
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copyfile(src, dst)
            data = open(dst, "rb").read()
            entry = {
                "token": token, "file": rel, "path": _display_path(dst),
                "source": _display_path(src), "bytes": len(data),
                "sha256": sha256_bytes(data),
            }
            if len(cands) > 1:
                shas = {sha256_file(c) for c in cands}
                if len(shas) > 1:
                    entry["ambiguous_candidates"] = [_display_path(c) for c in cands]
            resolved.append(entry)

        return {
            "elf_dir": _display_path(elf_dir),
            "elf_dir_abs": elf_dir,
            "referenced": tokens,
            "resolved": resolved,
            "dynamic": dynamic,
            "missing": missing,
            "errors": errors,
        }
    finally:
        ARTIFACTS_DIR = saved_artifacts


def run_guard_preflight(plan_path: str, elf_dir: Optional[str] = None,
                        elf_paths: Optional[Sequence[str]] = None,
                        full_json_path: Optional[str] = None) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    """Run xmnpu_preflight (strict, allow_waiver=True) on plan + ELF set."""
    try:
        import xmnpu_preflight as PF
    except Exception as exc:
        return {"ran": False, "tool": "xmnpu_preflight", "ok": False,
                "error": "%s: %s" % (type(exc).__name__, exc)}, None
    paths: List[str] = [plan_path]
    if elf_paths is None and elf_dir and os.path.isdir(elf_dir):
        for dirpath, dirnames, filenames in os.walk(elf_dir):
            dirnames.sort()
            for fn in sorted(filenames):
                if fn.endswith(".elf"):
                    paths.append(os.path.join(dirpath, fn))
    elif elf_paths:
        paths.extend(elf_paths)
    t0 = time.perf_counter()
    try:
        res = PF.preflight(paths, strict=True, allow_waiver=True,
                           elf_root=elf_dir, fail_on_warn=False)
    except Exception as exc:
        return {"ran": True, "tool": "xmnpu_preflight", "ok": False,
                "error": "%s: %s" % (type(exc).__name__, exc)}, None
    elapsed = time.perf_counter() - t0
    full = res.to_dict(show_info=False)
    if full_json_path:
        try:
            _write_json(full_json_path, full)
        except Exception:
            pass

    def _brief(f: Dict[str, Any]) -> Dict[str, Any]:
        keys = ("severity", "code", "message", "target", "path", "line", "kernel",
                "count", "waived", "origin", "elf")
        return {k: _json_safe(f[k]) for k in keys if k in f}

    counts = res.counts()
    ok = bool(res.ok) and int(counts.get("errors", 0)) == 0 \
        and int(counts.get("missing_unwaived", 0)) == 0
    summary = {
        "ran": True,
        "tool": "xmnpu_preflight",
        "ok": ok,
        "strict": bool(res.strict),
        "allow_waiver": bool(res.allow_waiver),
        "fail_on_warn": bool(res.fail_on_warn),
        "counts": counts,
        "error_codes": res.codes("ERROR"),
        "warning_codes": res.codes("WARN"),
        "errors": [_brief(f) for f in res.errors[:20]],
        "warnings": [_brief(f) for f in res.warnings[:10]],
        "missing": [_brief(m) for m in res.missing[:20]],
        "missing_count": len(res.missing),
        "errors_total": len(res.errors),
        "warnings_total": len(res.warnings),
        "elapsed_s": round(elapsed, 4),
        "full_report_path": _display_path(full_json_path),
    }
    return summary, full


# ------------------------------------------------------------------ compile / bind / local
def extract_compile_parts(res: Any, model_path: str, work_dir: str) -> Dict[str, Any]:
    """Return compiled/legacy_ir/io_layout from CompileResult (with P0 fallback)."""
    report = getattr(res, "report", None) or {}
    compiled = getattr(res, "compiled", None)
    legacy_ir = getattr(res, "legacy_ir", None)
    io_layout = getattr(res, "io_layout", None)
    if io_layout is None:
        io_layout = report.get("io_layout")
    source = "result_attrs" if (compiled is not None and legacy_ir is not None) else "none"
    if (compiled is None or legacy_ir is None) and str(getattr(res, "status", "")) == "ok":
        try:
            import xmnpu_compile as XC
            import xmnpu_graph_compiler as GC
            legacy_ir = XC.to_legacy_ir(res.graph, onnx_source=model_path)
            compiled = GC.compile_graph(legacy_ir)
            source = "legacy_rebuild"
        except Exception as exc:
            raise ModelE2EError(
                "E_COMPILE_ARTIFACT",
                "compile returned ok but compiled/legacy_ir are missing and legacy rebuild failed: "
                "%s: %s" % (type(exc).__name__, exc))
    return {
        "compiled": compiled,
        "legacy_ir": legacy_ir,
        "io_layout": io_layout if isinstance(io_layout, dict) else None,
        "source": source,
    }


def ensure_plan_file(res: Any, compiled: Optional[Dict[str, Any]], work_dir: str
                     ) -> Tuple[Optional[str], Optional[str]]:
    """Return (plan_path, plan_text); writes plan.xkg if compile did not."""
    plan_path = getattr(res, "plan_path", None) or (getattr(res, "report", None) or {}).get("plan_path")
    if (not plan_path or not os.path.isfile(plan_path)) and compiled and compiled.get("plan"):
        plan_path = os.path.join(work_dir, "plan.xkg")
        _write_text(plan_path, compiled["plan"])
    if not plan_path or not os.path.isfile(plan_path):
        return None, None
    with open(plan_path, "r", encoding="utf-8", errors="replace") as fh:
        return plan_path, fh.read()


def _sanitize_tensor_name(name: str) -> str:
    try:
        from xmnpu_onnx_min import _san
        return str(_san(name))
    except Exception:
        return re.sub(r"[^A-Za-z0-9_]", "_", str(name))


def bind_io_buffers(contract: Dict[str, Any], compiled: Dict[str, Any],
                    legacy_ir: Dict[str, Any]) -> Dict[str, Any]:
    """Bind logical golden tensor names to legacy IR/compiled buffer names."""
    bufs = compiled.get("bufs") or {}
    ir_inputs = [it.get("name") for it in (legacy_ir.get("inputs") or [])]
    ir_out = legacy_ir.get("outputs") or []
    ir_in_set = set(ir_inputs)
    bindings_in: Dict[str, Any] = {}
    bindings_out: Dict[str, Any] = {}

    def candidates(spec: Dict[str, Any]) -> List[str]:
        out: List[str] = []
        for c in (spec.get("buffer"), spec.get("name"),
                  _sanitize_tensor_name(spec.get("buffer", "")),
                  _sanitize_tensor_name(spec.get("name", ""))):
            if c and c not in out:
                out.append(c)
        return out

    for spec in contract["inputs"]:
        cands = candidates(spec)
        chosen = None
        for c in cands:
            if c in ir_in_set and c in bufs:
                chosen = c
                break
        if chosen is None:
            raise ModelE2EError(
                "E_INPUT_UNBOUND",
                "cannot bind input %r to a legacy IR input buffer (candidates=%r, "
                "ir_inputs=%r, in_compiled_bufs=%r)" % (
                    spec["name"], cands, ir_inputs[:10],
                    [c for c in cands if c in bufs]),
                details={"input": spec["name"], "candidates": cands,
                         "ir_inputs": ir_inputs[:16],
                         "physical_shape": spec["physical_shape"]})
        bindings_in[spec["name"]] = {"buffer": chosen, "spec": spec}
    for spec in contract["outputs"]:
        cands = candidates(spec)
        chosen = None
        for c in cands:
            if c in bufs:
                chosen = c
                break
        if chosen is None:
            raise ModelE2EError(
                "E_OUTPUT_UNBOUND",
                "cannot bind output %r to a compiled output buffer (candidates=%r, "
                "legacy_outputs=%r)" % (spec["name"], cands, list(ir_out)[:10]),
                details={"output": spec["name"], "candidates": cands,
                         "legacy_outputs": list(ir_out)[:16]})
        bindings_out[spec["name"]] = {"buffer": chosen, "spec": spec}
    return {"inputs": bindings_in, "outputs": bindings_out,
            "ir_input_names": ir_inputs, "ir_output_names": list(ir_out)}


def make_tolerance_policy(precision: str = DEFAULT_PRECISION, *, strict_ulp: bool = False,
                          atol: Optional[float] = None, rtol: Optional[float] = None,
                          ulp_target: int = ULP_TARGET,
                          ulp_domain_min_abs: float = ULP_NONZERO_ABS_MIN,
                          model_id: Optional[str] = None) -> Dict[str, Any]:
    """Build the declared tolerance policy for an M1 or extended model."""
    mid = str(model_id or "")
    spec = MODEL_SPECS.get(mid)
    spec_tol = dict(spec.get("tolerance") or {}) if spec else {}
    override: Dict[str, Any] = dict(MODEL_TOLERANCE_OVERRIDES.get(mid, {}))
    for k, v in spec_tol.items():
        if k == "output_overrides":
            if v:
                override["output_overrides"] = v
        elif k not in override and v is not None:
            override[k] = v
    exact = (str(override.get("precision") or "").lower() == "exact"
             or override.get("gate") == "bitwise_exact")
    p = str(precision or DEFAULT_PRECISION).lower()
    if exact:
        p = "exact"
    defaults = {"atol": 2e-2, "rtol": 2e-2}
    try:
        base = ML.TOLERANCES.get(p) if hasattr(ML, "TOLERANCES") else None
        if isinstance(base, dict):
            defaults = {"atol": float(base.get("atol", 2e-2)),
                        "rtol": float(base.get("rtol", 2e-2))}
    except Exception:
        pass
    if override:
        if "atol" in override:
            defaults["atol"] = float(override["atol"])
        if "rtol" in override:
            defaults["rtol"] = float(override["rtol"])
    if atol is None and "atol" in override:
        atol = override["atol"]
    if rtol is None and "rtol" in override:
        rtol = override["rtol"]
    if exact:
        atol = 0.0 if atol is None else 0.0
        rtol = 0.0 if rtol is None else 0.0
        ulp_target = 0
    elif "ulp_target" in override and ulp_target == ULP_TARGET:
        ulp_target = int(override["ulp_target"])
    if "ulp_domain_min_abs" in override:
        ulp_domain_min_abs = float(override["ulp_domain_min_abs"])
    if exact:
        basis = "bitwise_exact"
        gate = "bitwise_exact"
        close_rule = "exact byte equality (bitwise); shape and dtype must match"
        ulp_scope = "not applicable (bitwise exact gate)"
        near_zero_note = (
            "output is declared bitwise-exact (spec §2); f16 ULP metrics are retained "
            "as diagnostics but are not the gate")
    else:
        basis = "atol_rtol+strict_ulp" if strict_ulp else "atol_rtol"
        gate = ("atol_rtol AND max_ulp(|ref|>=%.0e)<=%d" % (
            ulp_domain_min_abs, ulp_target) if strict_ulp else "atol_rtol")
        close_rule = "|a-b| <= atol + rtol*|ref|"
        ulp_scope = "|ref| >= ulp_domain_min_abs (ULP target); all-element ULP is diagnostic only"
        near_zero_note = (
            "all-elements max ULP is inflated by near-zero/subnormal f16 values and is not a hard gate; "
            "ULP>target is counted on |ref|>=%.0e (hard gate only with --strict-ulp)" % ulp_domain_min_abs)
    source = override.get("source") or (
        "notes/xmnpu-v1-spec.md §2 + lead M1 tolerance decision 2026-12-21"
        + (" + per-model declaration" if override else ""))
    out = {
        "schema": "xmnpu.m1.tolerance.v1",
        "precision": p,
        "model": model_id or "default",
        "basis": basis,
        "gate": gate,
        "atol": float(defaults["atol"] if atol is None else atol),
        "rtol": float(defaults["rtol"] if rtol is None else rtol),
        "close_rule": close_rule,
        "strict_ulp": bool(strict_ulp),
        "ulp_target": int(ulp_target),
        "ulp_domain_min_abs": float(ulp_domain_min_abs),
        "ulp_target_scope": ulp_scope,
        "near_zero_ulp_note": near_zero_note,
        "f16_reference_note": override.get("f16_reference_note", DEFAULT_F16_REFERENCE_NOTE),
        "declared": bool(spec is not None or override),
        "ruling": override.get("ruling"),
        "kc_ir_f16_reference": override.get("kc_ir_f16_reference"),
        "provisional": bool(override.get("provisional", False)),
        "quantized": bool((spec or {}).get("quantized", override.get("quantized", False))),
        "output_overrides": dict(override.get("output_overrides") or {}),
        "source": source,
    }
    return out


def _array_nonfinite_counts(arr: Any) -> Dict[str, int]:
    """Return nan/inf/finite element counts without emitting NumPy warnings."""
    a = np.asarray(arr)
    if a.size == 0:
        return {"nan": 0, "posinf": 0, "neginf": 0, "inf": 0, "finite": 0}
    if a.dtype.kind == "f":
        nan = int(np.isnan(a).sum())
        posinf = int(np.isposinf(a).sum())
        neginf = int(np.isneginf(a).sum())
        inf = posinf + neginf
        finite = int(np.isfinite(a).sum())
    else:
        nan = posinf = neginf = inf = 0
        finite = int(a.size)
    return {"nan": nan, "posinf": posinf, "neginf": neginf,
            "inf": inf, "finite": finite}


def _finite_minmax(arr: Any) -> Tuple[Optional[float], Optional[float]]:
    """Min/max over finite values only; return (None, None) when none exist."""
    a = np.asarray(arr)
    if a.size == 0:
        return None, None
    if a.dtype.kind == "f":
        vals = a[np.isfinite(a)]
    else:
        vals = a.reshape(-1)
    if vals.size == 0:
        return None, None
    return float(vals.min()), float(vals.max())


def _nonfinite_summary(cmp: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not isinstance(cmp, dict):
        return None
    return {
        "ref": {"nan": int(cmp.get("nan_ref") or 0),
                "inf": int(cmp.get("inf_ref") or 0)},
        "test": {"nan": int(cmp.get("nan_test") or 0),
                 "inf": int(cmp.get("inf_test") or 0)},
        "finite_count": int(cmp.get("finite_count") or 0),
        "nonfinite_count": int(cmp.get("nonfinite_count") or 0),
        "nan_mismatch": int(cmp.get("nan_mismatch") or 0),
        "nonfinite_mismatch": int(cmp.get("nonfinite_mismatch") or 0),
    }


def compare_outputs_policy(ref_outputs: Dict[str, np.ndarray],
                           test_outputs: Dict[str, np.ndarray],
                           policy: Dict[str, Any]) -> Dict[str, Any]:
    """Compare outputs under the declared per-model / per-output tolerance policy.

    Default: pass iff shape/close rule (atol/rtol) passes for every element of every output.
    --strict-ulp: additionally requires max_ulp <= ulp_target on |ref| >= ulp_domain_min_abs.
    Always reports (a) all-element ULP, (b) nonzero-domain ULP + >target count,
    (c) near-zero domain ULP and why it is diagnostic only.
    Output entries in policy["output_overrides"] replace the gate for that output
    (e.g. tinyyolov3 int32 yolonms_layer_1:2 -> bitwise_exact).
    """
    precision = str(policy.get("precision") or DEFAULT_PRECISION)
    strict = bool(policy.get("strict_ulp"))
    ulp_target = int(policy.get("ulp_target", ULP_TARGET))
    min_abs = float(policy.get("ulp_domain_min_abs", ULP_NONZERO_ABS_MIN))
    atol = policy.get("atol")
    rtol = policy.get("rtol")
    out_overrides = dict(policy.get("output_overrides") or {})
    missing = [n for n in ref_outputs if n not in test_outputs]
    extra = [n for n in test_outputs if n not in ref_outputs]
    per: List[Dict[str, Any]] = []
    all_atol = not missing and not extra
    all_ulp_nonzero = all_atol
    all_ulp_all = all_atol
    any_valid = False
    any_ulp_output = False
    for name in ref_outputs:
        if name not in test_outputs:
            per.append({"name": name, "pass": False, "shape_ok": False,
                        "error": "missing in test outputs",
                        "fail_count": None, "mismatch_count": None})
            all_atol = all_ulp_nonzero = all_ulp_all = False
            continue
        ov = out_overrides.get(name) if isinstance(out_overrides.get(name), dict) else {}
        eff_p = str(ov.get("precision") or precision).lower()
        eff_atol = ov.get("atol", atol)
        eff_rtol = ov.get("rtol", rtol)
        eff_ulp_target = int(ov.get("ulp_target", ulp_target))
        if eff_p == "exact":
            eff_atol, eff_rtol, eff_ulp_target = 0.0, 0.0, 0
        try:
            o = dict(ML.compare_arrays(
                ref_outputs[name], test_outputs[name], precision=eff_p,
                atol=eff_atol, rtol=eff_rtol, max_ulp=eff_ulp_target, name=name))
        except Exception as exc:
            per.append({"name": name, "pass": False, "shape_ok": True,
                        "error": "%s: %s" % (type(exc).__name__, exc),
                        "fail_count": None})
            all_atol = all_ulp_nonzero = all_ulp_all = False
            continue
        if "pass_atol_rtol" not in o:
            # ML.compare_arrays empty-array early return omits this field.
            if o.get("shape_ok"):
                o["pass_atol_rtol"] = bool(o.get("dtype_ok"))
                o.setdefault("fail_count", 0)
                o.setdefault("mismatch_count", 0)
            else:
                o["pass_atol_rtol"] = False
        o["policy_precision"] = eff_p
        o["policy_gate"] = ("bitwise_exact" if eff_p == "exact"
                            else ("atol_rtol+strict_ulp" if strict else "atol_rtol"))
        o["policy_atol"] = float(eff_atol) if eff_atol is not None else None
        o["policy_rtol"] = float(eff_rtol) if eff_rtol is not None else None
        o["gate"] = o["policy_gate"]
        if "shape_ok" not in o or not o.get("shape_ok"):
            o["pass"] = False
            o["fail_count"] = o.get("mismatch_count")
            per.append(o)
            all_atol = all_ulp_nonzero = all_ulp_all = False
            continue
        any_valid = True
        ra = np.asarray(ref_outputs[name])
        ta = np.asarray(test_outputs[name])
        d, uinfo = ML.ulp_diff(ra, ta)
        ref_nf = _array_nonfinite_counts(ra)
        test_nf = _array_nonfinite_counts(ta)
        if ra.dtype.kind in "biuf" and ta.dtype.kind in "biuf":
            fa = ra.astype(np.float64)
            fb = ta.astype(np.float64)
            finite_pairs = np.isfinite(fa) & np.isfinite(fb)
            finite_count = int(finite_pairs.sum())
            nan_mismatch = int((np.isnan(fa) ^ np.isnan(fb)).sum()) \
                if (ra.dtype.kind == "f" or ta.dtype.kind == "f") else 0
            inf_mismatch = int((np.isinf(fa) ^ np.isinf(fb)).sum()) \
                if (ra.dtype.kind == "f" or ta.dtype.kind == "f") else 0
        else:
            finite_pairs = np.zeros(ra.shape, dtype=bool)
            finite_count = int(ra.size)
            nan_mismatch = 0
            inf_mismatch = 0
        total_count = int(ra.size)
        nonfinite_count = int(total_count - finite_count)
        all_nonfinite = bool(total_count > 0 and finite_count == 0)
        o.update({
            "nan_ref": ref_nf["nan"], "nan_test": test_nf["nan"],
            "inf_ref": ref_nf["inf"], "inf_test": test_nf["inf"],
            "posinf_ref": ref_nf["posinf"], "posinf_test": test_nf["posinf"],
            "neginf_ref": ref_nf["neginf"], "neginf_test": test_nf["neginf"],
            "finite_ref": ref_nf["finite"], "finite_test": test_nf["finite"],
            "finite_count": finite_count, "nonfinite_count": nonfinite_count,
            "total_count": total_count,
            "nan_mismatch": nan_mismatch, "inf_mismatch": inf_mismatch,
            "nonfinite_mismatch": int(o.get("nonfinite_mismatch") or 0),
            "nonfinite": {
                "ref": {"nan": ref_nf["nan"], "inf": ref_nf["inf"],
                        "posinf": ref_nf["posinf"], "neginf": ref_nf["neginf"],
                        "finite": ref_nf["finite"]},
                "test": {"nan": test_nf["nan"], "inf": test_nf["inf"],
                         "posinf": test_nf["posinf"], "neginf": test_nf["neginf"],
                         "finite": test_nf["finite"]},
                "pairs": {"finite": finite_count, "nonfinite": nonfinite_count,
                          "nan_mismatch": nan_mismatch,
                          "nonfinite_mismatch": int(o.get("nonfinite_mismatch") or 0)},
            },
        })
        raw_ulp_ml = o.get("max_ulp")
        if all_nonfinite:
            # No finite comparison pair exists: aggregate scalars are undefined.
            # Keep the raw NaN/Inf counts (above) and report None instead of 0.0.
            o["max_abs"] = None
            o["mean_abs"] = None
            o["max_rel"] = None
            o["max_ulp"] = None
            o["max_ulp_all"] = None
            o["mean_ulp"] = None
            # A numeric gate cannot pass when there are zero finite pairs:
            # NaN==NaN or NaN on both sides is not evidence of correct values.
            o["no_finite_pairs"] = True
            o["pass_atol_rtol"] = False
        if not all_nonfinite:
            max_ulp_all = float(o.get("max_ulp", 0.0)) if o.get("max_ulp") is not None else 0.0
            o["max_ulp_all"] = max_ulp_all
        else:
            max_ulp_all = (float(raw_ulp_ml)
                           if isinstance(raw_ulp_ml, (int, float)) else 0.0)
        o["ulp_target"] = eff_ulp_target
        o["ulp_domain_min_abs"] = min_abs
        o["fail_count"] = int(o.get("mismatch_count", 0))
        o["pass_atol_rtol"] = bool(o.get("pass_atol_rtol"))
        is_exact_output = (eff_p == "exact" or ov.get("gate") == "bitwise_exact")
        o["ulp_gate_applies"] = not is_exact_output
        if d is not None:
            d2 = np.asarray(d, dtype=np.float64)
            ref64 = np.abs(ra.astype(np.float64))
            finite = np.isfinite(ra.astype(np.float64)) & np.isfinite(ta.astype(np.float64))
            nz_mask = finite & (ref64 >= min_abs)
            near_mask = finite & ~nz_mask
            nz_d = d2[nz_mask]
            near_d = d2[near_mask]
            if nz_d.size:
                nz_max = float(np.nanmax(nz_d))
                nz_mean = float(np.nanmean(nz_d))
                gt = int((nz_d > eff_ulp_target + 1e-9).sum())
                le = int((nz_d <= eff_ulp_target + 1e-9).sum())
            else:
                nz_max, nz_mean, gt, le = (None, None, 0, 0) if all_nonfinite else (0.0, 0.0, 0, 0)
            pass_ulp_nonzero = bool(gt == 0) and not all_nonfinite
            pass_ulp_all = bool(max_ulp_all <= eff_ulp_target + 1e-9) and not all_nonfinite
            o["ulp_nonzero"] = {
                "abs_ref_min": min_abs,
                "count": int(nz_d.size),
                "max_ulp": nz_max,
                "mean_ulp": nz_mean,
                "gt_target_count": gt,
                "le_target_count": le,
                "gt_target_frac": ((float(gt) / float(nz_d.size))
                                   if nz_d.size else (None if all_nonfinite else 0.0)),
                "target": eff_ulp_target,
                "pass": pass_ulp_nonzero,
            }
            o["ulp_near_zero"] = {
                "abs_ref_lt": min_abs,
                "count": int(near_d.size),
                "max_ulp": (float(np.nanmax(near_d)) if near_d.size
                            else (None if all_nonfinite else 0.0)),
                "note": policy.get("near_zero_ulp_note"),
            }
            o["max_ulp_nonzero"] = nz_max
            o["pass_ulp_all"] = pass_ulp_all
            o["pass_ulp_nonzero"] = pass_ulp_nonzero
            o["pass_ulp"] = pass_ulp_nonzero  # ULP target status on the meaningful domain
            o["ulp_domain_note"] = (
                "max_ulp/max_ulp_all covers all elements (near-zero/subnormal inflation, diagnostic only); "
                "max_ulp_nonzero and ulp_nonzero.gt_target_count cover |ref|>=%.0e (hard gate only in --strict-ulp)"
                % min_abs)
            if uinfo:
                o["ulp"] = {**(o.get("ulp") or {}), **uinfo}
            if all_nonfinite:
                # Keep ML's raw sentinel ULP in `ulp.max_ulp_raw` (diagnostic),
                # but top-level max_ulp was reset to None above.
                o["ulp_raw_max_ulp"] = float(max_ulp_all)
            if not is_exact_output:
                any_ulp_output = True
                all_ulp_nonzero = all_ulp_nonzero and pass_ulp_nonzero
                all_ulp_all = all_ulp_all and pass_ulp_all
        else:
            o["ulp_nonzero"] = None
            o["ulp_near_zero"] = None
            o["max_ulp_nonzero"] = None
            o["pass_ulp_all"] = None
            o["pass_ulp_nonzero"] = None
            o["pass_ulp"] = None
            if not is_exact_output:
                all_ulp_nonzero = False
                all_ulp_all = False
        all_atol = all_atol and bool(o.get("pass_atol_rtol"))
        if is_exact_output:
            gate_ok = bool(o.get("shape_ok") and o.get("dtype_ok")
                           and o.get("bitwise_exact"))
        else:
            gate_ok = bool(o.get("shape_ok") and o.get("pass_atol_rtol"))
            if strict:
                gate_ok = gate_ok and bool(o.get("pass_ulp_nonzero"))
        o["pass"] = bool(gate_ok)
        per.append(o)
    all_pass = bool(per) and all(o.get("pass") for o in per) \
        and not missing and not extra
    valid = [o for o in per if o.get("shape_ok")]
    def _agg_max(key: str) -> Optional[float]:
        vals = []
        for o in valid:
            v = o.get(key)
            if isinstance(v, (int, float)) and not isinstance(v, bool) \
                    and np.isfinite(float(v)):
                vals.append(float(v))
        return max(vals) if vals else None
    agg_counts = {}
    for key in ("nan_ref", "nan_test", "inf_ref", "inf_test",
                "finite_ref", "finite_test", "finite_count", "nonfinite_count",
                "nan_mismatch", "inf_mismatch", "nonfinite_mismatch"):
        agg_counts[key] = int(sum(int(o.get(key) or 0) for o in valid))
    out = {
        "pass": all_pass,
        "pass_atol_rtol": bool(all_atol),
        "pass_ulp_target": bool(all_ulp_nonzero) if (any_valid and any_ulp_output) else
                           (False if not any_valid else None),
        "pass_ulp_all": bool(all_ulp_all) if (any_valid and any_ulp_output) else
                        (False if not any_valid else None),
        "precision": precision,
        "tolerance": {k: policy.get(k) for k in (
            "schema", "model", "basis", "gate", "atol", "rtol", "strict_ulp", "ulp_target",
            "ulp_domain_min_abs", "ulp_target_scope", "near_zero_ulp_note",
            "f16_reference_note", "declared", "ruling", "kc_ir_f16_reference",
            "provisional", "quantized", "output_overrides", "source")},
        "outputs": per,
        "missing_outputs": missing,
        "extra_outputs": extra,
        "fail_count": int(sum(int(o.get("mismatch_count") or 0) for o in valid)),
        "max_abs": _agg_max("max_abs"),
        "max_rel": _agg_max("max_rel"),
        "max_ulp": _agg_max("max_ulp"),
        "max_ulp_all": _agg_max("max_ulp_all"),
        "max_ulp_nonzero": _agg_max("max_ulp_nonzero"),
        **agg_counts,
        "nonfinite": {
            "ref": {"nan": agg_counts["nan_ref"], "inf": agg_counts["inf_ref"]},
            "test": {"nan": agg_counts["nan_test"], "inf": agg_counts["inf_test"]},
            "pairs": {"finite": agg_counts["finite_count"],
                      "nonfinite": agg_counts["nonfinite_count"],
                      "nan_mismatch": agg_counts["nan_mismatch"],
                      "nonfinite_mismatch": agg_counts["nonfinite_mismatch"]},
        },
    }
    return out


def run_local(contract: Dict[str, Any], golden_inputs: Dict[str, np.ndarray],
              golden_outputs: Dict[str, np.ndarray], binding: Dict[str, Any],
              compiled: Dict[str, Any], legacy_ir: Dict[str, Any],
              precision: str = DEFAULT_PRECISION, strict_ulp: bool = False,
              model_id: Optional[str] = None) -> Dict[str, Any]:
    """Inject golden inputs into the legacy IR and run numpy interpret."""
    import xmnpu_graph_compiler as GC
    bufs = compiled.get("bufs") or {}
    ir2 = dict(legacy_ir)
    ir2["inputs"] = [dict(it) for it in (legacy_ir.get("inputs") or [])]
    comp2 = dict(compiled)
    comp2["bufs"] = {n: dict(b) for n, b in bufs.items()}
    ir_by_name = {it.get("name"): it for it in ir2["inputs"]}

    input_meta: List[Dict[str, Any]] = []
    for spec in contract["inputs"]:
        name = spec["name"]
        if name not in golden_inputs:
            raise ModelE2EError("E_GOLDEN_INPUT_MISSING",
                                "golden has no input %r" % name)
        if name not in binding["inputs"]:
            raise ModelE2EError("E_INPUT_UNBOUND", "no buffer binding for input %r" % name)
        buf = binding["inputs"][name]["buffer"]
        raw = encode_input(golden_inputs[name], spec)
        if buf not in bufs:
            raise ModelE2EError("E_INPUT_UNBOUND", "buffer %r missing from compiled bufs" % buf)
        size = int(bufs[buf]["size"])
        if len(raw) > size:
            raise ModelE2EError(
                "E_INPUT_OVERFLOW",
                "input %r payload %d B exceeds plan buffer %r (size=%d B)" % (
                    name, len(raw), buf, size),
                hint="check io_layout physical_shape / channel padding")
        hexs = "hex:" + raw.hex()
        comp2["bufs"][buf]["init"] = hexs
        ent = ir_by_name.get(buf)
        if ent is None:
            raise ModelE2EError(
                "E_INPUT_BIND",
                "bound input buffer %r is not in legacy_ir['inputs'] "
                "(ir inputs=%r); refusing to silently ignore input %r" % (
                    buf, [it.get("name") for it in ir2["inputs"]][:10], name))
        ent["init"] = hexs
        ent["bytes"] = size
        input_meta.append({
            "name": name, "buffer": buf, "payload_bytes": len(raw),
            "buffer_size": size, "sha256": sha256_bytes(raw),
            "physical_shape": list(spec["physical_shape"]),
            "logical_shape": list(spec["logical_shape"]),
        })

    t0 = time.perf_counter()
    try:
        env = GC.interpret(ir2, comp2)
    except KeyboardInterrupt:
        raise
    except BaseException as exc:
        raise ModelE2EError(
            "E_INTERPRET",
            "local interpret failed: %s: %s" % (type(exc).__name__, exc))
    interpret_ms = (time.perf_counter() - t0) * 1000.0

    decoded: Dict[str, np.ndarray] = {}
    out_meta: List[Dict[str, Any]] = []
    for spec in contract["outputs"]:
        name = spec["name"]
        buf = binding["outputs"][name]["buffer"]
        if buf not in env:
            raise ModelE2EError(
                "E_OUTPUT_MISSING",
                "local interpret env has no output buffer %r for output %r" % (buf, name))
        raw = np.asarray(env[buf]).tobytes()
        arr = decode_output(raw, spec)
        decoded[name] = arr
        nf = _array_nonfinite_counts(arr)
        fmin, fmax = _finite_minmax(arr)
        out_meta.append({
            "name": name, "buffer": buf, "logical_shape": list(arr.shape),
            "physical_shape": list(spec["physical_shape"]), "dtype": str(arr.dtype),
            "payload_bytes": int(spec["payload_bytes"]),
            "buffer_bytes": len(raw), "sha256": sha256_bytes(arr.tobytes()),
            "min": fmin, "max": fmax,
            "nan_count": nf["nan"], "inf_count": nf["inf"],
            "posinf_count": nf["posinf"], "neginf_count": nf["neginf"],
            "finite_count": nf["finite"],
        })

    ref_outputs = {spec["name"]: golden_outputs[spec["name"]] for spec in contract["outputs"]}
    policy = make_tolerance_policy(precision, strict_ulp=strict_ulp, model_id=model_id)
    cmp = compare_outputs_policy(ref_outputs, decoded, policy)
    max_ulp = cmp.get("max_ulp")
    return {
        "ran": True,
        "ok": bool(cmp.get("pass")),
        "interpret_ms": round(interpret_ms, 3),
        "precision": precision,
        "tolerance": policy,
        "inputs": input_meta,
        "outputs": out_meta,
        "compare": cmp,
        "max_abs": cmp.get("max_abs"),
        "max_ulp": max_ulp,
        "max_ulp_all": cmp.get("max_ulp_all"),
        "max_ulp_nonzero": cmp.get("max_ulp_nonzero"),
        "fail_count": cmp.get("fail_count"),
        "nan_ref": cmp.get("nan_ref"),
        "nan_test": cmp.get("nan_test"),
        "inf_ref": cmp.get("inf_ref"),
        "inf_test": cmp.get("inf_test"),
        "finite_count": cmp.get("finite_count"),
        "nonfinite_count": cmp.get("nonfinite_count"),
        "nan_mismatch": cmp.get("nan_mismatch"),
        "inf_mismatch": cmp.get("inf_mismatch"),
        "nonfinite_mismatch": cmp.get("nonfinite_mismatch"),
        "nonfinite": cmp.get("nonfinite"),
    }


# ------------------------------------------------------------------ device staging
def _runner_extra_args(runner_timing: bool = False, runner_iters: Optional[int] = None,
                       runner_reuse: Optional[int] = None, runner_frames: Optional[int] = None,
                       runner_reuse_stream: bool = False,
                       runner_quiet: bool = False) -> List[str]:
    """Validate optional device-runner pass-through flags; return them in fixed order.

    The all-default call returns [] so staging runner_args stay byte-identical to
    the historical device command.  Mirrors the safe xmnpu_kgraph_run subset
    (--timing / --iters / --reuse|--frames / --reuse-stream / --quiet); the
    experimental flags (--reuse-subgraph*, --reuse-fd-budget, ...) are
    deliberately not exposed here.
    """
    def _pos_int(name: str, val: Any) -> int:
        if isinstance(val, bool) or not isinstance(val, int):
            raise ModelE2EError("E_RUNNER_ARGS",
                                "%s must be an integer, got %r" % (name, val))
        return val

    if runner_iters is not None:
        v = _pos_int("--runner-iters", runner_iters)
        if v < 1:
            raise ModelE2EError("E_RUNNER_ARGS",
                                "--runner-iters must be >= 1, got %d" % v)
    if runner_reuse is not None:
        v = _pos_int("--runner-reuse", runner_reuse)
        if v < 1:
            raise ModelE2EError("E_RUNNER_ARGS",
                                "--runner-reuse must be >= 1, got %d" % v)
    if runner_frames is not None:
        v = _pos_int("--runner-frames", runner_frames)
        if v < 1 or v > 1000000:
            raise ModelE2EError("E_RUNNER_ARGS",
                                "--runner-frames must be 1..1000000, got %d" % v)
    if runner_reuse is not None and runner_frames is not None:
        raise ModelE2EError(
            "E_RUNNER_ARGS",
            "--runner-reuse and --runner-frames are mutually exclusive (both set the "
            "resident frame count; the runner requires them to agree)")
    if runner_reuse_stream and runner_reuse is None and runner_frames is None:
        raise ModelE2EError(
            "E_RUNNER_ARGS",
            "--runner-reuse-stream requires --runner-reuse N or --runner-frames N")
    if ((runner_reuse is not None or runner_frames is not None)
            and runner_iters is not None and runner_iters != 1):
        raise ModelE2EError(
            "E_RUNNER_ARGS",
            "reuse/frames mode requires --runner-iters 1 (runner constraint), got %d"
            % runner_iters)
    out: List[str] = []
    if runner_timing:
        out.append("--timing")
    if runner_iters is not None:
        out.extend(["--iters", str(runner_iters)])
    if runner_reuse is not None:
        out.extend(["--reuse", str(runner_reuse)])
    if runner_frames is not None:
        out.extend(["--frames", str(runner_frames)])
    if runner_reuse_stream:
        out.append("--reuse-stream")
    if runner_quiet:
        out.append("--quiet")
    return out


def stage_device_artifacts(case_id: str, work_dir: str, plan_path: str,
                           plan_text: str, elf_info: Dict[str, Any],
                           contract: Dict[str, Any], binding: Dict[str, Any],
                           golden_inputs: Dict[str, np.ndarray],
                           compiled: Optional[Dict[str, Any]] = None,
                           runner_timing: bool = False,
                           runner_iters: Optional[int] = None,
                           runner_reuse: Optional[int] = None,
                           runner_frames: Optional[int] = None,
                           runner_reuse_stream: bool = False,
                           runner_quiet: bool = False
                           ) -> Dict[str, Any]:
    """Write plan + inputs + compiled hex constants + manifest under work_dir/device.

    The plan text lowers every `hex:` constant/index buffer to `buf NAME SIZE in`.
    The device runner fills any `in` buffer without `--in-file` with a synthetic
    pattern, so every non-input `in` buffer must be staged from its compiled
    `hex:` init and passed with `--in-file` (fail-closed otherwise).

    Optional runner_* keyword flags forward the safe xmnpu_kgraph_run subset via
    _runner_extra_args (validated first, before any staging write); the
    all-default call keeps runner_args byte-identical to the historical command.
    """
    extra_runner_args = _runner_extra_args(
        runner_timing=runner_timing, runner_iters=runner_iters,
        runner_reuse=runner_reuse, runner_frames=runner_frames,
        runner_reuse_stream=runner_reuse_stream, runner_quiet=runner_quiet)
    parsed = parse_plan(plan_text)
    if parsed["errors"]:
        raise ModelE2EError("E_PLAN_PARSE", "plan parse errors: %s" % "; ".join(parsed["errors"][:5]))
    bufs = parsed["buffers"]
    bound_inputs = set()
    for spec in contract["inputs"]:
        ent = binding.get("inputs", {}).get(spec["name"])
        if not ent or not ent.get("buffer"):
            raise ModelE2EError(
                "E_INPUT_UNBOUND",
                "no buffer binding for input %r while staging" % spec["name"])
        bound_inputs.add(ent["buffer"])
    # Pre-validate every non-input `in` buffer BEFORE touching work_dir/device,
    # so a fail-closed error never leaves a partial staging directory behind.
    compiled_bufs = (compiled or {}).get("bufs") or {}
    const_plan: List[Dict[str, Any]] = []
    unbound_in: List[str] = []
    for name in sorted(bufs):
        b = bufs[name]
        if b.get("init") != "in" or name in bound_inputs:
            continue
        cb = compiled_bufs.get(name)
        init = cb.get("init") if isinstance(cb, dict) else None
        if not isinstance(init, str) or not init.startswith("hex:"):
            unbound_in.append(name)
            continue
        if not _SAFE_ID_RE.match(name) or ".." in name:
            raise ModelE2EError(
                "E_UNSUPPORTED_NAME",
                "unsupported characters in constant buffer name %r" % (name,))
        try:
            raw = bytes.fromhex(init[4:])
        except ValueError as exc:
            raise ModelE2EError(
                "E_UNBOUND_IN_BUFFER",
                "plan buffer %r has malformed compiled hex init: %s" % (name, exc))
        size = int(b["size"])
        if size < 0 or len(raw) > size:
            raise ModelE2EError(
                "E_UNBOUND_IN_BUFFER",
                "plan buffer %r compiled hex init is %d B, exceeds plan buffer size %d B" % (
                    name, len(raw), size),
                details={"buffer": name, "hex_bytes": len(raw), "buffer_size": size})
        const_plan.append({"buffer": name, "raw": raw, "size": size})
    if unbound_in:
        raise ModelE2EError(
            "E_UNBOUND_IN_BUFFER",
            "plan has %d in-buffer(s) that are neither model inputs nor compiled hex "
            "constants; refusing to stage/run (runner would fill them with a garbage "
            "pattern): %s" % (len(unbound_in), ", ".join(unbound_in)),
            details={"unbound_in_buffers": unbound_in,
                     "compiled_init": {n: (compiled_bufs.get(n) or {}).get("init")
                                       for n in unbound_in}})
    dev_dir = os.path.join(_abs(work_dir), "device")
    _reset_dir(dev_dir)
    for sub in ("inputs", "hex", "outputs", "consts"):
        os.makedirs(os.path.join(dev_dir, sub), exist_ok=True)
    with open(plan_path, "rb") as fh:
        plan_bytes = fh.read()
    plan_local = os.path.join(dev_dir, "plan.xkg")
    with open(plan_local, "wb") as fh:
        fh.write(plan_bytes)
    runner_args: List[str] = []
    # libxnumd's single midaGraphInstantiate has a hard limit around 7.1k compiled
    # nodes / ~1.62 MB kernel-arg bytes (notes/xmnpu-fsr402-fast.md §9.1,
    # notes/xmnpu-fsr402-e2e-fast.md §1.2). Larger plans must be executed by the
    # runner as sequential --split-nodes 3000 segments (known-safe FSR4 practice);
    # leaving one giant graph crashes the runner inside midaGraphInstantiate.
    plan_node_count = len(parsed["nodes"])
    split_nodes = 3000 if plan_node_count > 4096 else 0
    inputs_meta: List[Dict[str, Any]] = []
    consts_meta: List[Dict[str, Any]] = []
    outputs_meta: List[Dict[str, Any]] = []
    for i, spec in enumerate(contract["inputs"]):
        name = spec["name"]
        buf = binding["inputs"][name]["buffer"]
        raw = encode_input(golden_inputs[name], spec)
        if buf not in bufs:
            raise ModelE2EError(
                "E_PLAN_BUF_MISSING",
                "input %r bound buffer %r not found in plan buffers" % (name, buf),
                details={"plan_buffers": sorted(bufs.keys())[:20]})
        size = int(bufs[buf]["size"])
        if len(raw) > size:
            raise ModelE2EError(
                "E_INPUT_OVERFLOW",
                "input %r payload %d B > plan buffer %r size %d B" % (name, len(raw), buf, size))
        padded = raw + b"\x00" * (size - len(raw))
        rel = "inputs/in_%d.bin" % i
        hex_rel = "hex/in_%d.hex" % i
        with open(os.path.join(dev_dir, *rel.split("/")), "wb") as fh:
            fh.write(padded)
        with open(os.path.join(dev_dir, *hex_rel.split("/")), "w", encoding="ascii") as fh:
            fh.write(raw.hex() + "\n")
        runner_args.extend(["--in-file", "%s:%s" % (buf, rel)])
        inputs_meta.append({
            "name": name, "buffer": buf, "file": rel, "hex_file": hex_rel,
            "payload_bytes": len(raw), "buffer_size": size,
            "padded_bytes": len(padded), "sha256": sha256_bytes(padded),
            "payload_sha256": sha256_bytes(raw),
            "logical_shape": list(spec["logical_shape"]),
            "physical_shape": list(spec["physical_shape"]),
        })
    for ent in const_plan:
        buf = ent["buffer"]
        raw = ent["raw"]
        size = int(ent["size"])
        padded = raw + b"\x00" * (size - len(raw))
        rel = "consts/%s.bin" % buf
        with open(os.path.join(dev_dir, *rel.split("/")), "wb") as fh:
            fh.write(padded)
        runner_args.extend(["--in-file", "%s:%s" % (buf, rel)])
        consts_meta.append({
            "name": buf, "buffer": buf, "file": rel, "source": "compiled.hex",
            "payload_bytes": len(raw), "buffer_size": size,
            "padded_bytes": len(padded), "sha256": sha256_bytes(padded),
            "payload_sha256": sha256_bytes(raw),
        })
    for i, spec in enumerate(contract["outputs"]):
        name = spec["name"]
        buf = binding["outputs"][name]["buffer"]
        if buf not in bufs:
            raise ModelE2EError(
                "E_PLAN_BUF_MISSING",
                "output %r bound buffer %r not found in plan buffers" % (name, buf),
                details={"plan_buffers": sorted(bufs.keys())[:20]})
        if int(bufs[buf]["size"]) < int(spec["payload_bytes"]):
            raise ModelE2EError(
                "E_OUTPUT_BUFFER_TOO_SMALL",
                "output %r: plan buffer %r size %d < payload %d" % (
                    name, buf, int(bufs[buf]["size"]), int(spec["payload_bytes"])))
        rel = "outputs/out_%d.bin" % i
        runner_args.extend(["--out-file", "%s:%s" % (buf, rel)])
        outputs_meta.append({
            "name": name, "buffer": buf, "file": rel,
            "payload_bytes": int(spec["payload_bytes"]),
            "buffer_size": int(bufs[buf]["size"]),
            "logical_shape": list(spec["logical_shape"]),
            "physical_shape": list(spec["physical_shape"]),
        })
    bound_inputs = {m["buffer"] for m in inputs_meta} | {m["buffer"] for m in consts_meta}
    unbound_in = [n for n, b in sorted(bufs.items()) if b["init"] == "in" and n not in bound_inputs]
    if unbound_in:  # defensive: pre-validation above must have caught this
        raise ModelE2EError("E_UNBOUND_IN_BUFFER",
                            "internal staging error: unbound in buffers %r" % (unbound_in,))
    if split_nodes:
        runner_args.extend(["--split-nodes", str(split_nodes), "--no-inspect"])
    # Opt-in runner pass-through flags (empty by default); appended after the
    # in-file/out-file/split args so the --in-list rewrite below keeps them in
    # other_args and they survive both argv branches.
    runner_args.extend(extra_runner_args)
    # Linux MAX_ARG_STRLEN is 128 KiB for one argv string; a model with thousands of
    # const buffers would overflow it when all --in-file pairs are inlined into the
    # single `su -c "... runner ..."` command (tinyyolov2: 2128 in-files / ~149 KB,
    # E2BIG before execve; 2026-12-22). The runner supports `--in-list FILE` (one
    # "<buffer> <path>" per line); use it when the in-file pairs are large.
    in_pairs: List[List[str]] = []
    other_args: List[str] = []
    ai = 0
    while ai < len(runner_args):
        if runner_args[ai] == "--in-file" and ai + 1 < len(runner_args):
            tok = str(runner_args[ai + 1])
            if ":" not in tok:
                raise ModelE2EError("E_UNSUPPORTED_NAME",
                                    "malformed --in-file token %r" % (tok,))
            buf_nm, rel_p = tok.split(":", 1)
            in_pairs.append([buf_nm, rel_p])
            ai += 2
            continue
        other_args.append(runner_args[ai])
        ai += 1
    in_arg_bytes = sum(len(p[0]) + len(p[1]) + 16 for p in in_pairs)
    in_list_meta: Optional[Dict[str, Any]] = None
    if in_arg_bytes > 32768 or len(in_pairs) > 512:
        text = "# buffer path (xmnpu_kgraph_run --in-list)\n"
        text += "".join("%s %s\n" % (p[0], p[1]) for p in in_pairs)
        list_local = os.path.join(dev_dir, "inlist.txt")
        _write_text(list_local, text)
        runner_args = ["--in-list", "inlist.txt"] + other_args
        in_list_meta = {"file": "inlist.txt", "bytes": len(text.encode("ascii")),
                        "entries": len(in_pairs),
                        "path": _display_path(list_local),
                        "sha256": sha256_bytes(text.encode("ascii"))}
    else:
        runner_args = []
        for p in in_pairs:
            runner_args.extend(["--in-file", "%s:%s" % (p[0], p[1])])
        runner_args.extend(other_args)
    staging = {
        "device_dir": _display_path(dev_dir),
        "device_dir_abs": dev_dir,
        "plan": {"path": _display_path(plan_local), "bytes": len(plan_bytes),
                 "sha256": sha256_bytes(plan_bytes)},
        "plan_node_count": plan_node_count,
        "split_nodes": split_nodes,
        "inputs": inputs_meta,
        "consts": consts_meta,
        "outputs": outputs_meta,
        "runner_args": runner_args,
        "in_list": in_list_meta,
        "in_file_count": len(in_pairs),
        "in_arg_bytes": in_arg_bytes,
        "unbound_in_buffers": unbound_in,
        "elf_dir": elf_info.get("elf_dir"),
        "elfs": [{"token": e["token"], "file": e["file"], "path": e["path"],
                  "sha256": e["sha256"], "bytes": e["bytes"]}
                 for e in elf_info.get("resolved", [])],
        "missing_elfs": elf_info.get("missing", []),
    }
    staging["manifest_path"] = _display_path(os.path.join(dev_dir, "manifest.json"))
    _write_json(os.path.join(dev_dir, "manifest.json"), staging)
    return staging


# ------------------------------------------------------------------ device run (adb)
def _run_cmd(argv: Sequence[str], timeout: float) -> Dict[str, Any]:
    t0 = time.perf_counter()
    try:
        cp = subprocess.run(list(argv), capture_output=True, text=True, timeout=timeout)
        return {"rc": cp.returncode, "stdout": cp.stdout or "", "stderr": cp.stderr or "",
                "timeout": False, "elapsed_s": round(time.perf_counter() - t0, 3)}
    except FileNotFoundError as exc:
        return {"rc": 127, "stdout": "", "stderr": "executable not found: %s" % exc,
                "timeout": False, "elapsed_s": round(time.perf_counter() - t0, 3)}
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err = exc.stderr.decode(errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        return {"rc": 124, "stdout": out, "stderr": err + "\n[host subprocess timeout]",
                "timeout": True, "elapsed_s": round(time.perf_counter() - t0, 3)}


def _adb_run(adb: str, serial: str, args: Sequence[str], timeout: float = 60.0) -> Dict[str, Any]:
    t0 = time.perf_counter()
    try:
        cp = subprocess.run([adb, "-s", serial] + list(args), capture_output=True, text=True,
                            timeout=timeout)
        return {"rc": cp.returncode, "stdout": cp.stdout or "", "stderr": cp.stderr or "",
                "timeout": False, "elapsed_s": round(time.perf_counter() - t0, 3)}
    except FileNotFoundError as exc:
        return {"rc": 127, "stdout": "", "stderr": "adb not found: %s" % exc,
                "timeout": False, "elapsed_s": round(time.perf_counter() - t0, 3)}
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err = exc.stderr.decode(errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        return {"rc": 124, "stdout": out, "stderr": err + "\n[adb timeout]",
                "timeout": True, "elapsed_s": round(time.perf_counter() - t0, 3)}


def _tail(text: Optional[str], limit: int = 2000) -> str:
    s = str(text or "")
    return s if len(s) <= limit else s[-limit:]


def probe_device(adb: str, serial: str, timeout: float = 15.0) -> Dict[str, Any]:
    """Check adb state + KernelSU root; never writes anything."""
    info: Dict[str, Any] = {"adb": adb, "serial": serial, "ok": False, "reason": None}
    st = _adb_run(adb, serial, ["get-state"], timeout=timeout)
    info["get_state"] = {"rc": st["rc"], "stdout": st["stdout"].strip()[:100],
                         "stderr": _tail(st["stderr"], 300)}
    if st["rc"] != 0 or st["stdout"].strip() != "device":
        info["reason"] = "E_DEVICE_UNAVAILABLE: adb get-state failed (rc=%s out=%r err=%r)" % (
            st["rc"], st["stdout"].strip()[:80], _tail(st["stderr"], 160))
        return info
    rt = _adb_run(adb, serial, ["shell", "su -c id"], timeout=timeout)
    root_out = (rt["stdout"] + "\n" + rt["stderr"]).strip()
    info["root"] = {"rc": rt["rc"], "out": root_out[:240]}
    if rt["rc"] != 0 or "uid=0" not in root_out:
        info["reason"] = ("E_DEVICE_ROOT_UNAVAILABLE: su -c id did not return uid=0 "
                          "(rc=%s out=%r); device root may be lost after reboot -- stop, "
                          "do not modify partitions" % (rt["rc"], root_out[:160]))
        return info
    info["ok"] = True
    return info


def _validate_remote_root(remote_root: str) -> str:
    rr = str(remote_root).rstrip("/")
    if (not rr.startswith("/data/local/tmp/fsr4_npu")
            or ".." in rr.split("/") or not _SAFE_REMOTE_RE.match(rr)):
        raise ModelE2EError(
            "E_UNSAFE_REMOTE_ROOT",
            "remote root %r must stay under /data/local/tmp/fsr4_npu with safe characters" % (
                remote_root,),
            hint="AGENTS.md: only /data/local/tmp/fsr4_npu and /tmp are writable on device")
    return rr


def build_device_command(remote_model: str, remote_runner: str, runner_args: Sequence[str],
                         timeout: int) -> str:
    """Compose the remote shell line (su + flock + timeout + runner)."""
    for tok in [remote_model, remote_runner] + list(runner_args):
        if not _SAFE_ARG_RE.match(str(tok)) or ".." in str(tok):
            raise ModelE2EError("E_UNSUPPORTED_NAME",
                                "unsafe character in device argument %r" % (tok,))
    argv = [remote_runner, "--plan", "plan.xkg", "--elf-dir", "elfs"] + list(runner_args)
    inner = ("cd %s && LD_LIBRARY_PATH=%s timeout %d %s" % (
        remote_model, DEVICE_LD_LIBRARY_PATH, int(timeout), " ".join(argv)))
    return 'su -c "{ flock -x 0; %s; } 0< %s"' % (inner, DEVICE_LOCK)


def run_device(case_id: str, work_dir: str, staging: Dict[str, Any],
               elf_info: Dict[str, Any], contract: Dict[str, Any],
               golden_outputs: Dict[str, np.ndarray], precision: str = DEFAULT_PRECISION,
               strict_ulp: bool = False, model_id: Optional[str] = None,
               *, adb: Optional[str] = None, serial: Optional[str] = None,
               timeout: int = 60, remote_root: str = DEFAULT_REMOTE_ROOT,
               runner: str = DEFAULT_RUNNER,
               probe_fn=None, adb_run_fn=None) -> Dict[str, Any]:
    """Single guarded device execution; only called after local+guard gates pass."""
    adb = adb or os.environ.get("ADB") or "adb"
    serial = serial or os.environ.get("SERIAL") or DEFAULT_SERIAL
    runner = _abs(runner)
    probe_fn = probe_fn or probe_device
    adb_run = adb_run_fn or _adb_run
    remote_root = _validate_remote_root(remote_root)
    safe_id = _safe_id(case_id)
    if not _SAFE_ID_RE.match(safe_id):
        raise ModelE2EError("E_UNSAFE_ID", "unsafe case id %r" % (case_id,))
    remote_runner = remote_root + "/xmnpu_kgraph_run"
    remote_model = remote_root + "/" + safe_id
    remote_elfs = remote_model + "/elfs"
    result: Dict[str, Any] = {
        "ran": False, "ok": False, "blocked": False, "blocked_reason": None,
        "serial": serial, "remote_root": remote_root,
        "remote_runner": remote_runner, "remote_model": remote_model,
        "timeout_s": int(timeout), "steps": [], "device_log": None,
    }
    if not os.path.isfile(runner):
        result["blocked"] = True
        result["blocked_reason"] = "E_RUNNER_MISSING: %s" % runner
        return result
    if not os.path.isfile(os.path.join(staging["device_dir_abs"], "plan.xkg")):
        raise ModelE2EError("E_STAGING_MISSING", "staged plan.xkg not found under %s" %
                            staging["device_dir_abs"])
    if staging.get("unbound_in_buffers"):
        raise ModelE2EError(
            "E_UNBOUND_IN_BUFFER",
            "staging manifest lists unbound plan in-buffers (no --in-file): %r" % (
                staging.get("unbound_in_buffers"),))
    # Validate argument characters before touching the device.
    for ent in staging["inputs"]:
        if (not _SAFE_ID_RE.match(ent["buffer"]) or not _SAFE_FILE_RE.match(ent["file"])
                or ".." in ent["file"].split("/")):
            raise ModelE2EError("E_UNSUPPORTED_NAME",
                                "unsupported characters in input buffer/path %r" % (ent,))
    const_entries = staging.get("consts") or []
    for ent in const_entries:
        if (not _SAFE_ID_RE.match(ent["buffer"]) or not _SAFE_FILE_RE.match(ent["file"])
                or ".." in ent["file"].split("/")):
            raise ModelE2EError("E_UNSUPPORTED_NAME",
                                "unsupported characters in constant buffer/path %r" % (ent,))
    for ent in staging["outputs"]:
        if (not _SAFE_ID_RE.match(ent["buffer"]) or not _SAFE_FILE_RE.match(ent["file"])
                or ".." in ent["file"].split("/")):
            raise ModelE2EError("E_UNSUPPORTED_NAME",
                                "unsupported characters in output buffer/path %r" % (ent,))
    for ent in staging["elfs"]:
        if not _SAFE_FILE_RE.match(ent["token"]) or ".." in ent["token"].split("/"):
            raise ModelE2EError("E_UNSUPPORTED_NAME", "unsupported ELF token %r" % (ent["token"],))
        if not _SAFE_FILE_RE.match(ent["file"]) or ".." in ent["file"].split("/"):
            raise ModelE2EError("E_UNSUPPORTED_NAME", "unsupported ELF file %r" % (ent["file"],))
    # Every staged input/const buffer must be passed via --in-file (fail-closed).
    args_list = list(staging.get("runner_args") or [])
    staged_in_args = set()
    expected_in_map = {e["buffer"]: e["file"] for e in staging["inputs"]}
    expected_in_map.update({e["buffer"]: e["file"] for e in const_entries})
    for i, tok in enumerate(args_list):
        if tok == "--in-file" and i + 1 < len(args_list):
            staged_in_args.add(str(args_list[i + 1]).split(":", 1)[0])
        elif tok == "--in-list" and i + 1 < len(args_list):
            lp_rel = str(args_list[i + 1])
            if not _SAFE_FILE_RE.match(lp_rel) or ".." in lp_rel.split("/"):
                raise ModelE2EError("E_UNSUPPORTED_NAME",
                                    "unsupported --in-list path %r" % (lp_rel,))
            lp = os.path.join(staging["device_dir_abs"], *lp_rel.split("/"))
            if not os.path.isfile(lp):
                raise ModelE2EError("E_UNBOUND_IN_BUFFER",
                                    "--in-list file missing: %s" % lp_rel)
            with open(lp, "r", encoding="ascii") as lfh:
                for ln in lfh:
                    ln = ln.strip()
                    if not ln or ln.startswith("#"):
                        continue
                    parts = ln.split()
                    if len(parts) != 2:
                        raise ModelE2EError("E_UNBOUND_IN_BUFFER",
                                            "bad --in-list line: %r" % (ln,))
                    if expected_in_map.get(parts[0]) != parts[1]:
                        raise ModelE2EError(
                            "E_UNBOUND_IN_BUFFER",
                            "--in-list entry %r -> %r does not match staged file %r" % (
                                parts[0], parts[1], expected_in_map.get(parts[0])))
                    staged_in_args.add(parts[0])
    need_in_args = {e["buffer"] for e in staging["inputs"]} | {
        e["buffer"] for e in const_entries}
    missing_in_args = sorted(need_in_args - staged_in_args)
    if missing_in_args:
        raise ModelE2EError(
            "E_UNBOUND_IN_BUFFER",
            "staging runner_args missing --in-file for in-buffer(s): %s" % (
                ", ".join(missing_in_args)),
            details={"missing_in_args": missing_in_args})

    probe = probe_fn(adb, serial)
    result["probe"] = probe
    if not probe.get("ok"):
        result["blocked"] = True
        result["blocked_reason"] = probe.get("reason") or "device probe failed"
        return result

    steps: List[Dict[str, Any]] = []

    def step(name: str, args: Sequence[str], t: float = 60.0) -> Dict[str, Any]:
        r = adb_run(adb, serial, list(args), timeout=t)
        ent = {"step": name, "args": [str(a) for a in args], "rc": r.get("rc"),
               "elapsed_s": r.get("elapsed_s"), "timeout": bool(r.get("timeout"))}
        if r.get("rc") != 0:
            ent["stderr"] = _tail(r.get("stderr"), 600)
            ent["stdout"] = _tail(r.get("stdout"), 400)
        steps.append(ent)
        result["steps"] = steps
        return r

    # Build remote directories + push runner/plan/inputs/ELFs (no su needed for push).
    mkdir_cmd = "mkdir -p %s/inputs %s/outputs %s/consts %s/elfs" % (
        remote_model, remote_model, remote_model, remote_model)
    r = step("mkdir", ["shell", mkdir_cmd])
    if r.get("rc") != 0:
        result["blocked"] = True
        result["blocked_reason"] = "E_DEVICE_MKDIR: %s" % _tail(r.get("stderr"), 200)
        return result
    r = step("push_runner", ["push", runner, remote_runner], t=120)
    if r.get("rc") != 0:
        result["blocked"] = True
        result["blocked_reason"] = "E_PUSH_RUNNER: %s" % _tail(r.get("stderr"), 200)
        return result
    step("chmod_runner", ["shell", "chmod 755 %s" % remote_runner])
    dev_dir = staging["device_dir_abs"]
    r = step("push_plan", ["push", os.path.join(dev_dir, "plan.xkg"),
                           remote_model + "/plan.xkg"], t=120)
    if r.get("rc") != 0:
        result["blocked"] = True
        result["blocked_reason"] = "E_PUSH_PLAN: %s" % _tail(r.get("stderr"), 200)
        return result
    in_list = staging.get("in_list")
    if in_list:
        r = step("push_inlist", ["push", os.path.join(dev_dir, in_list["file"]),
                                 remote_model + "/" + in_list["file"]], t=120)
        if r.get("rc") != 0:
            result["blocked"] = True
            result["blocked_reason"] = "E_PUSH_INLIST: %s" % _tail(r.get("stderr"), 200)
            return result
    for ent in staging["inputs"]:
        r = step("push_" + ent["file"].replace("/", "_"),
                 ["push", os.path.join(dev_dir, *ent["file"].split("/")),
                  remote_model + "/" + ent["file"]], t=120)
        if r.get("rc") != 0:
            result["blocked"] = True
            result["blocked_reason"] = "E_PUSH_INPUT: %s" % _tail(r.get("stderr"), 200)
            return result
    for ent in const_entries:
        r = step("push_const_" + ent["buffer"],
                 ["push", os.path.join(dev_dir, *ent["file"].split("/")),
                  remote_model + "/" + ent["file"]], t=120)
        if r.get("rc") != 0:
            result["blocked"] = True
            result["blocked_reason"] = "E_PUSH_CONST: %s" % _tail(r.get("stderr"), 200)
            return result
    for ent in staging["elfs"]:
        rel = ent["file"]
        remote_dst = remote_elfs + "/" + rel
        if "/" in rel:
            step("mkdir_elf_" + rel.replace("/", "_"),
                 ["shell", "mkdir -p %s" % remote_dst.rsplit("/", 1)[0]])
        src = os.path.join(elf_info["elf_dir_abs"], *rel.split("/"))
        r = step("push_elf_" + os.path.basename(rel), ["push", src, remote_dst], t=120)
        if r.get("rc") != 0:
            result["blocked"] = True
            result["blocked_reason"] = "E_PUSH_ELF: %s" % _tail(r.get("stderr"), 200)
            return result

    cmd = build_device_command(remote_model, remote_runner, staging["runner_args"], timeout)
    result["command"] = cmd
    r = step("run", ["shell", cmd], t=float(timeout) + 45.0)
    result["ran"] = True
    log_path = os.path.join(dev_dir, "device.log")
    log_text = ("cmd: %s\nrc: %s\nelapsed_s: %s\ntimeout: %s\n--- stdout ---\n%s\n--- stderr ---\n%s\n" % (
        cmd, r.get("rc"), r.get("elapsed_s"), r.get("timeout"),
        r.get("stdout") or "", r.get("stderr") or ""))
    _write_text(log_path, log_text)
    result["device_log"] = _display_path(log_path)
    result["rc"] = r.get("rc")
    result["timeout"] = bool(r.get("timeout"))
    result["stdout_tail"] = _tail(r.get("stdout"), 1500)
    result["stderr_tail"] = _tail(r.get("stderr"), 1500)
    if r.get("rc") != 0 or r.get("timeout"):
        result["ok"] = False
        result["error"] = "runner failed: rc=%s timeout=%s (log: %s)" % (
            r.get("rc"), r.get("timeout"), result["device_log"])
        return result

    # Pull and decode outputs; never retry the runner on failure.
    decoded: Dict[str, np.ndarray] = {}
    out_meta: List[Dict[str, Any]] = []
    pull_ok = True
    for ent in staging["outputs"]:
        local_path = os.path.join(dev_dir, *ent["file"].split("/"))
        if os.path.exists(local_path):
            os.remove(local_path)
        rp = step("pull_" + os.path.basename(ent["file"]),
                  ["pull", remote_model + "/" + ent["file"], local_path], t=120)
        if rp.get("rc") != 0 or not os.path.isfile(local_path):
            pull_ok = False
            out_meta.append({"name": ent["name"], "buffer": ent["buffer"], "file": ent["file"],
                             "pulled": False, "error": _tail(rp.get("stderr"), 300)})
            continue
        with open(local_path, "rb") as fh:
            raw = fh.read()
        spec = next(s for s in contract["outputs"] if s["name"] == ent["name"])
        try:
            arr = decode_output(raw, spec)
        except ModelE2EError as exc:
            pull_ok = False
            out_meta.append({"name": ent["name"], "buffer": ent["buffer"], "file": ent["file"],
                             "pulled": True, "bytes": len(raw), "error": exc.to_dict()})
            continue
        decoded[ent["name"]] = arr
        nf = _array_nonfinite_counts(arr)
        fmin, fmax = _finite_minmax(arr)
        out_meta.append({
            "name": ent["name"], "buffer": ent["buffer"], "file": ent["file"],
            "pulled": True, "bytes": len(raw), "payload_bytes": len(arr.tobytes()),
            "logical_shape": list(arr.shape), "dtype": str(arr.dtype),
            "sha256": sha256_bytes(arr.tobytes()),
            "min": fmin, "max": fmax,
            "nan_count": nf["nan"], "inf_count": nf["inf"],
            "posinf_count": nf["posinf"], "neginf_count": nf["neginf"],
            "finite_count": nf["finite"],
            "local_path": _display_path(local_path),
        })
    result["outputs"] = out_meta
    result["ran"] = True
    if not pull_ok or len(decoded) != len(contract["outputs"]):
        result["ok"] = False
        result["error"] = "output pull/decode failed on %d output(s)" % (
            len(contract["outputs"]) - len(decoded))
        return result
    ref_outputs = {spec["name"]: golden_outputs[spec["name"]] for spec in contract["outputs"]}
    policy = make_tolerance_policy(precision, strict_ulp=strict_ulp, model_id=model_id)
    cmp = compare_outputs_policy(ref_outputs, decoded, policy)
    result["tolerance"] = policy
    result["compare"] = cmp
    result["max_abs"] = cmp.get("max_abs")
    result["max_ulp"] = cmp.get("max_ulp")
    result["max_ulp_all"] = cmp.get("max_ulp_all")
    result["max_ulp_nonzero"] = cmp.get("max_ulp_nonzero")
    result["fail_count"] = cmp.get("fail_count")
    result["nan_ref"] = cmp.get("nan_ref")
    result["nan_test"] = cmp.get("nan_test")
    result["inf_ref"] = cmp.get("inf_ref")
    result["inf_test"] = cmp.get("inf_test")
    result["finite_count"] = cmp.get("finite_count")
    result["nonfinite_count"] = cmp.get("nonfinite_count")
    result["nan_mismatch"] = cmp.get("nan_mismatch")
    result["inf_mismatch"] = cmp.get("inf_mismatch")
    result["nonfinite_mismatch"] = cmp.get("nonfinite_mismatch")
    result["nonfinite"] = cmp.get("nonfinite")
    result["ok"] = bool(cmp.get("pass"))
    if not result["ok"]:
        result["error"] = (
            "device output mismatch vs golden (precision=%s; nan_test=%s inf_test=%s "
            "nonfinite_mismatch=%s finite_count=%s nonfinite_count=%s)"
            % (precision, cmp.get("nan_test"), cmp.get("inf_test"),
               cmp.get("nonfinite_mismatch"), cmp.get("finite_count"),
               cmp.get("nonfinite_count")))
    return result


# ------------------------------------------------------------------ report / orchestration
def _graph_summary(report: Dict[str, Any]) -> Dict[str, Any]:
    g = report.get("graph") if isinstance(report, dict) else None
    if not isinstance(g, dict):
        return {}
    out: Dict[str, Any] = {}
    for k in ("nodes", "values", "constants", "ops", "inputs", "outputs", "fold"):
        if k in g:
            out[k] = g[k]
    return out


def _diagnostics_summary(res: Any, cap: int = 30) -> Dict[str, Any]:
    diags = getattr(res, "diagnostics", None) or []
    by_op: Dict[str, int] = {}
    items: List[Dict[str, Any]] = []
    for d in diags:
        dd = d.to_dict() if hasattr(d, "to_dict") else dict(d)
        key = dd.get("op") or dd.get("code") or "?"
        by_op[str(key)] = by_op.get(str(key), 0) + 1
        if len(items) < cap:
            items.append(dd)
    return {"count": len(diags), "by_op": by_op, "items": items, "truncated": len(diags) > cap}


def _compare_summary(cmp: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not cmp:
        return {}
    outs = []
    for o in cmp.get("outputs", []) if isinstance(cmp, dict) else []:
        outs.append({
            "name": o.get("name"), "pass": o.get("pass"),
            "pass_atol_rtol": o.get("pass_atol_rtol"), "pass_ulp": o.get("pass_ulp"),
            "pass_ulp_all": o.get("pass_ulp_all"),
            "pass_ulp_nonzero": o.get("pass_ulp_nonzero"),
            "max_abs": o.get("max_abs"), "mean_abs": o.get("mean_abs"),
            "max_rel": o.get("max_rel"), "max_ulp": o.get("max_ulp"),
            "max_ulp_all": o.get("max_ulp_all"),
            "max_ulp_nonzero": o.get("max_ulp_nonzero"),
            "mean_ulp": o.get("mean_ulp"), "mismatch_count": o.get("mismatch_count"),
            "fail_count": o.get("fail_count"),
            "close_frac": o.get("close_frac"), "shape_ok": o.get("shape_ok"),
            "dtype_ok": o.get("dtype_ok"), "bitwise_exact": o.get("bitwise_exact"),
            "ref_shape": o.get("ref_shape"), "test_shape": o.get("test_shape"),
            "ref_dtype": o.get("ref_dtype"), "test_dtype": o.get("test_dtype"),
            "atol": o.get("atol"), "rtol": o.get("rtol"),
            "max_ulp_allowed": o.get("max_ulp_allowed"),
            "ulp_target": o.get("ulp_target"),
            "ulp_domain_min_abs": o.get("ulp_domain_min_abs"),
            "ulp_nonzero": o.get("ulp_nonzero"),
            "ulp_near_zero": o.get("ulp_near_zero"),
            "ulp_domain_note": o.get("ulp_domain_note"),
            "ulp_histogram": o.get("ulp_histogram"),
            "nan_ref": o.get("nan_ref"), "nan_test": o.get("nan_test"),
            "inf_ref": o.get("inf_ref"), "inf_test": o.get("inf_test"),
            "finite_count": o.get("finite_count"),
            "nonfinite_count": o.get("nonfinite_count"),
            "no_finite_pairs": o.get("no_finite_pairs"),
            "nan_mismatch": o.get("nan_mismatch"),
            "inf_mismatch": o.get("inf_mismatch"),
            "nonfinite_mismatch": o.get("nonfinite_mismatch"),
            "nonfinite": o.get("nonfinite"),
            "ulp_raw_max_ulp": o.get("ulp_raw_max_ulp"),
        })
    return {
        "pass": cmp.get("pass"), "precision": cmp.get("precision"),
        "pass_atol_rtol": cmp.get("pass_atol_rtol"),
        "pass_ulp_target": cmp.get("pass_ulp_target"),
        "pass_ulp_all": cmp.get("pass_ulp_all"),
        "max_abs": cmp.get("max_abs"), "max_ulp": cmp.get("max_ulp"),
        "max_ulp_all": cmp.get("max_ulp_all"),
        "max_ulp_nonzero": cmp.get("max_ulp_nonzero"),
        "fail_count": cmp.get("fail_count"),
        "nan_ref": cmp.get("nan_ref"), "nan_test": cmp.get("nan_test"),
        "inf_ref": cmp.get("inf_ref"), "inf_test": cmp.get("inf_test"),
        "finite_count": cmp.get("finite_count"),
        "nonfinite_count": cmp.get("nonfinite_count"),
        "nan_mismatch": cmp.get("nan_mismatch"),
        "inf_mismatch": cmp.get("inf_mismatch"),
        "nonfinite_mismatch": cmp.get("nonfinite_mismatch"),
        "nonfinite": cmp.get("nonfinite"),
        "tolerance": cmp.get("tolerance"),
        "missing_outputs": cmp.get("missing_outputs"),
        "extra_outputs": cmp.get("extra_outputs"),
        "outputs": outs,
    }


def _blocker(stage: str, code: str, message: str, **extra: Any) -> Dict[str, Any]:
    b = {"stage": stage, "code": code, "message": message}
    b.update({k: _json_safe(v) for k, v in extra.items() if v is not None})
    return b


def _default_work_dir(case_id: str) -> str:
    return os.path.join(DEFAULT_WORK_ROOT, _safe_id(case_id))


def run_case(case: Any, *, mode: str = "local", precision: Optional[str] = None,
             strict_ulp: bool = False,
             work_dir: Optional[str] = None, report_dir: Optional[str] = REPORTS_DIR,
             write_report: bool = True, adb: Optional[str] = None,
             serial: Optional[str] = None, timeout: int = 60,
             remote_root: str = DEFAULT_REMOTE_ROOT, runner: str = DEFAULT_RUNNER,
             probe_fn=None, adb_run_fn=None, artifacts_dir: Optional[str] = None,
             allow_extended_device: bool = False,
             tile_backend: str = "off",
             runner_timing: bool = False,
             runner_iters: Optional[int] = None,
             runner_reuse: Optional[int] = None,
             runner_frames: Optional[int] = None,
             runner_reuse_stream: bool = False,
             runner_quiet: bool = False) -> Dict[str, Any]:
    """Compile -> (local -> guard -> device) for one model case.

    mode: "dry_run" | "local" | "device".
    Returns the report dict (also written to work_dir/report.json and, when
    write_report, report_dir/m1_<id>.json).
    """
    if isinstance(case, str):
        case = default_case(case)
    if mode not in ("dry_run", "local", "device"):
        raise ValueError("bad mode %r" % (mode,))
    precision = precision or case.precision or DEFAULT_PRECISION
    spec = getattr(case, "spec", None)
    if spec is None:
        spec = get_model_spec(str(case.id))
        if spec is not None:
            case.spec = spec
    spec_summary: Dict[str, Any] = {}
    if spec is not None:
        spec_summary = {
            "id": spec["id"], "suite": spec["suite"], "category": spec["category"],
            "inputs": [{"name": x["name"], "shape": x["shape"], "dtype": x["dtype"],
                        "layout": x["layout"]} for x in spec["inputs"]],
            "outputs": [{"name": x["name"], "shape": x["shape"], "dtype": x["dtype"],
                         "layout": x["layout"]} for x in spec["outputs"]],
            "precision_route": spec.get("precision_route"),
        }
    tolerance_policy = make_tolerance_policy(precision, strict_ulp=strict_ulp,
                                             model_id=str(case.id))
    # Quantized (int8/u8) models keep f32 tensors at the external boundary
    # (golden is f32; exact/bitwise_exact gate is declared by the tolerance
    # override).  Routing compile/IO through precision="f32" preserves the
    # f32 inputs for QuantizeLinear instead of silently rounding them to f16.
    precision_requested = precision
    if tolerance_policy.get("quantized") and str(precision).lower() != "f32":
        precision = "f32"
    case_id = str(case.id)
    safe_id = _safe_id(case_id)
    work_dir = _abs(work_dir or _default_work_dir(case_id))
    os.makedirs(work_dir, exist_ok=True)
    report_dir = _abs(report_dir) if report_dir else None

    checks: Dict[str, Any] = {
        "golden": {"ran": False, "ok": False},
        "compile": {"ran": False, "ok": False},
        "io_contract": {"ok": False},
        "local": {"ran": False},
        "elfs": {"ran": False},
        "guard": {"ran": False},
        "staging": {"ran": False},
        "device": {"ran": False},
    }
    blockers: List[Dict[str, Any]] = []
    report: Dict[str, Any] = {
        "schema": SCHEMA,
        "tool": "xmnpu_e2e_model",
        "version": TOOL_VERSION,
        "id": case_id,
        "mode": mode,
        "precision": precision,
        "precision_requested": precision_requested,
        "tile_backend": tile_backend,
        "strict_ulp": bool(strict_ulp),
        "tolerance": tolerance_policy,
        "suite": spec.get("suite") if spec is not None else None,
        "category": spec.get("category") if spec is not None else None,
        "model_spec": spec_summary or None,
        "generated_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": {"path": _display_path(case.model_path),
                  "sha256": sha256_file(case.model_path)
                  if os.path.isfile(case.model_path) else None},
        "golden": {"path": _display_path(case.golden_path)},
        "work_dir": _display_path(work_dir),
        "checks": checks,
        "blockers": blockers,
        "status": "blocked",
        "ok": False,
        "summary": {},
    }
    def finalize(status: str, ok: bool) -> Dict[str, Any]:
        report["status"] = status
        report["ok"] = bool(ok)
        # compact summary
        local_cmp = checks.get("local", {}).get("compare")
        dev_cmp = checks.get("device", {}).get("compare")
        chosen = dev_cmp if (mode == "device" and checks.get("device", {}).get("ran")
                             and dev_cmp) else local_cmp
        summary: Dict[str, Any] = {
            "status": status,
            "ok": bool(ok),
            "mode": mode,
            "precision": precision,
            "tile_backend": tile_backend,
            "tolerance": {k: tolerance_policy.get(k) for k in (
                "schema", "model", "precision", "basis", "gate", "atol", "rtol", "strict_ulp",
                "ulp_target", "ulp_domain_min_abs", "ulp_target_scope",
                "f16_reference_note", "declared", "ruling", "kc_ir_f16_reference",
                "provisional", "quantized", "output_overrides")},
            "suite": spec.get("suite") if spec is not None else None,
            "category": spec.get("category") if spec is not None else None,
            "blocker_codes": [b.get("code") for b in blockers],
            "local_pass": checks.get("local", {}).get("ok"),
            "guard_pass": checks.get("guard", {}).get("ok"),
            "device_pass": checks.get("device", {}).get("ok") if mode == "device" else None,
            "plan_sha256": (checks.get("staging", {}).get("plan") or {}).get("sha256")
            or (checks.get("compile", {}).get("plan") or {}).get("sha256"),
            "compare": _compare_summary(chosen),
            "tile_elf": (checks.get("compile") or {}).get("tile_elf"),
            "max_abs": checks.get("local", {}).get("max_abs"),
            "max_ulp": checks.get("local", {}).get("max_ulp"),
            "max_ulp_all": checks.get("local", {}).get("max_ulp_all"),
            "max_ulp_nonzero": checks.get("local", {}).get("max_ulp_nonzero"),
            "fail_count": checks.get("local", {}).get("fail_count"),
        }
        if mode == "device" and checks.get("device", {}).get("ran"):
            dev = checks["device"]
            # Always emit device keys when the runner produced output.  A
            # completely non-finite output has no finite max_abs/ULP; keeping
            # the keys present with None avoids "never ran" ambiguity and the
            # NaN/Inf counts below carry the actionable evidence.
            for key in ("max_abs", "max_ulp", "max_ulp_all", "max_ulp_nonzero",
                        "fail_count", "nan_ref", "nan_test", "inf_ref", "inf_test",
                        "finite_count", "nonfinite_count", "nan_mismatch",
                        "inf_mismatch", "nonfinite_mismatch", "nonfinite"):
                summary["device_" + key] = dev.get(key)
            summary["device_ran"] = True
        report["summary"] = summary
        _write_json(os.path.join(work_dir, "report.json"), report)
        if write_report and report_dir:
            report_path = os.path.join(report_dir, REPORT_PREFIX + safe_id + ".json")
            report["report_path"] = _display_path(report_path)
            _write_json(report_path, report)
            report["report_path"] = _display_path(report_path)
        return report

    # Extended (non-M1) models are local-only by default; a device run needs
    # an explicit opt-in flag in addition to local+guard passing.
    if (mode == "device" and spec is not None and spec.get("suite") == "extended"
            and not allow_extended_device):
        checks["device"] = {"ran": False, "blocked": True,
                            "blocked_reason": "E_EXTENDED_DEVICE_BLOCKED"}
        blockers.append(_blocker(
            "device", "E_EXTENDED_DEVICE_BLOCKED",
            "model %r is in the extended suite (M1 targets excluded; includes the "
            "5 P4 non-CNN host-registry models); device execution is blocked by "
            "default (local-only). Pass --allow-extended-device only after lead approval."
            % case_id, suite=spec.get("suite")))
        return finalize("blocked", False)

    # ---- golden metadata / sha check --------------------------------------
    try:
        golden, ginfo = load_golden_checked(case)
        checks["golden"] = {"ran": True, "ok": True, **ginfo}
        report["golden"] = {**report.get("golden", {}), **ginfo}
        for w in ginfo.get("warnings") or []:
            report.setdefault("warnings", []).append(w)
    except ModelE2EError as exc:
        checks["golden"] = {"ran": True, "ok": False, "error": exc.to_dict()}
        blockers.append(_blocker("golden", exc.code, exc.message, details=exc.details))
        return finalize("fail", False)
    except Exception as exc:
        d = _exc_dict(exc)
        checks["golden"] = {"ran": True, "ok": False, "error": d}
        blockers.append(_blocker("golden", "E_GOLDEN_UNEXPECTED", d.get("message", str(exc))))
        return finalize("fail", False)

    # ---- pre-compile host index range validation ---------------------------
    # Reject out-of-range / high-32-bit runtime int64 Gather indices before
    # compile_model materializes plan.xkg / ir_v2.json under work_dir.
    try:
        _precheck_golden_index_constraints(
            case, golden["inputs"], precision=precision, tile_backend=tile_backend)
    except ModelE2EError as exc:
        checks["io_contract"] = {"ok": False, "error": exc.to_dict(),
                                 "phase": "precompile_index_validation"}
        blockers.append(_blocker("io_contract", exc.code, exc.message,
                                 hint=exc.hint, details=exc.details))
        return finalize("fail", False)

    # ---- compile -----------------------------------------------------------
    try:
        import xmnpu_compile as XC
    except Exception as exc:
        blockers.append(_blocker("compile", "E_IMPORT_COMPILE",
                                 "cannot import xmnpu_compile: %s: %s" % (type(exc).__name__, exc)))
        return finalize("fail", False)
    t0 = time.perf_counter()
    res = None
    try:
        res = XC.compile_model(
            case.model_path, precision=precision, out_dir=work_dir,
            emit_ir=True, emit_plan=True, analyze_only=False, default_batch=1,
            tile_backend=tile_backend)
    except Exception as exc:
        d = _exc_dict(exc)
        checks["compile"] = {"ran": True, "ok": False, "precision": precision,
                             "status": "error", "error": d}
        blockers.append(_blocker(
            "compile", str(d.get("code") or "E_COMPILE_ERROR"),
            str(d.get("message") or "%s: %s" % (type(exc).__name__, exc)),
            hint=d.get("hint"), details=d.get("details")))
        return finalize("fail", False)
    compile_ms = (time.perf_counter() - t0) * 1000.0
    res_status = str(getattr(res, "status", "?"))
    res_report = getattr(res, "report", None) or {}
    parts: Dict[str, Any] = {"compiled": None, "legacy_ir": None,
                             "io_layout": None, "source": "none"}
    artifact_error: Optional[ModelE2EError] = None
    if res_status == "ok":
        try:
            parts = extract_compile_parts(res, case.model_path, work_dir)
        except ModelE2EError as exc:
            artifact_error = exc
    plan_path, plan_text = ensure_plan_file(res, parts.get("compiled"), work_dir)
    compile_info: Dict[str, Any] = {
        "ran": True,
        "ok": bool(res_status == "ok" and plan_path and not artifact_error),
        "status": res_status,
        "precision": precision,
        "tile_backend": res_report.get("tile_backend", tile_backend),
        "tile_elf": res_report.get("tile_elf"),
        "elapsed_ms": round(compile_ms, 2),
        "compile_elapsed_s": res_report.get("elapsed_s"),
        "graph": _graph_summary(res_report),
        "diagnostics": _diagnostics_summary(res),
        "lowering": res_report.get("lowering"),
        "ir_path": _display_path(getattr(res, "ir_path", None)),
        "plan": {
            "path": _display_path(plan_path),
            "bytes": len(plan_text.encode("utf-8")) if plan_text is not None else None,
            "sha256": sha256_bytes(plan_text.encode("utf-8")) if plan_text is not None else None,
        } if plan_path else None,
        "artifact_source": parts.get("source"),
        "has_compiled": bool(parts.get("compiled")),
        "has_legacy_ir": bool(parts.get("legacy_ir")),
        "io_layout_present": bool(parts.get("io_layout")),
    }
    if artifact_error is not None:
        compile_info["ok"] = False
        compile_info["artifact_error"] = artifact_error.to_dict()
    checks["compile"] = compile_info
    if res_status == "lowering_unsupported":
        diag = checks["compile"]["diagnostics"]
        ops = ", ".join("%s x%d" % (k, v) for k, v in sorted(diag["by_op"].items()))
        blockers.append(_blocker(
            "compile", "E_LOWERING_UNSUPPORTED",
            "P1 lowering does not yet cover %d node(s): %s" % (diag["count"], ops or "?"),
            model=case_id))
        return finalize("blocked", False)
    if res_status != "ok":
        blockers.append(_blocker("compile", "E_COMPILE_STATUS",
                                 "compile_model returned status=%r" % res_status))
        return finalize("fail", False)
    if artifact_error is not None:
        blockers.append(_blocker("compile", artifact_error.code, artifact_error.message,
                                 details=artifact_error.details))
        return finalize("fail", False)
    if not plan_path:
        blockers.append(_blocker("compile", "E_PLAN_MISSING",
                                 "compile succeeded but no plan.xkg was produced"))
        return finalize("fail", False)

    # ---- IO contract -------------------------------------------------------
    try:
        contract = build_io_contract(parts.get("io_layout"), golden["inputs"],
                                     golden["outputs"], precision=precision,
                                     spec=case.spec)
        checks["io_contract"] = {"ok": True, **contract}
    except ModelE2EError as exc:
        checks["io_contract"] = {"ok": False, "error": exc.to_dict()}
        blockers.append(_blocker("io_contract", exc.code, exc.message,
                                 hint=exc.hint, details=exc.details))
        return finalize("fail", False)

    if mode == "dry_run":
        parsed = parse_plan(plan_text)
        if parsed["errors"]:
            blockers.append(_blocker("compile", "E_PLAN_PARSE", "; ".join(parsed["errors"][:5])))
            checks["compile"]["plan"]["parse_errors"] = parsed["errors"][:10]
            return finalize("fail", False)
        checks["local"] = {"ran": False, "reason": "dry-run mode"}
        checks["guard"] = {"ran": False, "reason": "dry-run mode"}
        checks["device"] = {"ran": False, "reason": "dry-run mode"}
        return finalize("dry_run", True)

    # ---- bind + local interpret -------------------------------------------
    binding: Optional[Dict[str, Any]] = None
    local_ok = False
    try:
        binding = bind_io_buffers(contract, parts["compiled"], parts["legacy_ir"])
        local = run_local(contract, golden["inputs"], golden["outputs"], binding,
                          parts["compiled"], parts["legacy_ir"], precision=precision,
                          strict_ulp=strict_ulp, model_id=case_id)
        local["binding"] = {
            "source": parts["source"],
            "inputs": {k: v["buffer"] for k, v in binding["inputs"].items()},
            "outputs": {k: v["buffer"] for k, v in binding["outputs"].items()},
        }
        checks["local"] = local
        local_ok = bool(local.get("ok"))
        if not local_ok:
            blockers.append(_blocker(
                "local", "E_LOCAL_MISMATCH",
                "local interpret output mismatch vs golden (max_abs=%s max_ulp=%s "
                "max_ulp_nonzero=%s fail_count=%s; precision=%s, tolerance=%s)" % (
                    local.get("max_abs"), local.get("max_ulp"),
                    local.get("max_ulp_nonzero"), local.get("fail_count"),
                    precision, tolerance_policy.get("gate"))))
    except ModelE2EError as exc:
        checks["local"] = {"ran": False, "ok": False, "error": exc.to_dict()}
        blockers.append(_blocker("local", exc.code, exc.message, hint=exc.hint,
                                 details=exc.details))
    except Exception as exc:
        d = _exc_dict(exc)
        checks["local"] = {"ran": False, "ok": False, "error": d}
        blockers.append(_blocker("local", "E_LOCAL_UNEXPECTED",
                                 "%s: %s" % (type(exc).__name__, exc)))
    # ---- materialize ELFs + guard preflight --------------------------------
    elf_info: Dict[str, Any] = {"elf_dir_abs": os.path.join(work_dir, "elfs"),
                                "resolved": [], "missing": [], "errors": []}
    guard_ok = False
    try:
        elf_info = materialize_elfs(plan_path, plan_text, parts.get("compiled"),
                                    os.path.join(work_dir, "elfs"),
                                    artifacts_dir=artifacts_dir)
        checks["elfs"] = {"ran": True, "ok": not elf_info["missing"] and not elf_info["errors"],
                          **elf_info}
        if elf_info["missing"]:
            blockers.append(_blocker(
                "elfs", "E_ELF_MISSING",
                "plan references ELF(s) not found: %s" % ", ".join(
                    m["token"] for m in elf_info["missing"])))
        if elf_info["errors"]:
            blockers.append(_blocker("elfs", "E_ELF_DYNAMIC", "; ".join(elf_info["errors"][:5])))
    except Exception as exc:
        d = _exc_dict(exc)
        checks["elfs"] = {"ran": True, "ok": False, "error": d}
        blockers.append(_blocker("elfs", "E_ELF_MATERIALIZE",
                                 "%s: %s" % (type(exc).__name__, exc)))

    try:
        gsumm, gfull = run_guard_preflight(
            plan_path, elf_info.get("elf_dir_abs"),
            full_json_path=os.path.join(work_dir, "preflight.json"))
        checks["guard"] = gsumm
        guard_ok = bool(gsumm.get("ok"))
        if not guard_ok:
            codes = ",".join("%s x%d" % kv for kv in sorted((gsumm.get("error_codes") or {}).items()))
            blockers.append(_blocker(
                "guard", "E_GUARD_PREFLIGHT",
                "xmnpu_preflight did not pass (0 ERROR required): errors=%s missing=%s codes=%s" % (
                    gsumm.get("counts", {}).get("errors"),
                    gsumm.get("counts", {}).get("missing_unwaived"), codes or "?"),
                full_report_path=gsumm.get("full_report_path")))
    except Exception as exc:
        d = _exc_dict(exc)
        checks["guard"] = {"ran": True, "ok": False, "error": d}
        blockers.append(_blocker("guard", "E_GUARD_UNEXPECTED",
                                 "%s: %s" % (type(exc).__name__, exc)))

    # ---- device staging (plan + zero-padded bin + raw hex) -----------------
    staging_ok = False
    try:
        if binding is None:
            binding = bind_io_buffers(contract, parts["compiled"], parts["legacy_ir"])
        staging = stage_device_artifacts(
            case_id, work_dir, plan_path, plan_text, elf_info, contract, binding,
            golden["inputs"], compiled=parts["compiled"],
            runner_timing=runner_timing, runner_iters=runner_iters,
            runner_reuse=runner_reuse, runner_frames=runner_frames,
            runner_reuse_stream=runner_reuse_stream, runner_quiet=runner_quiet)
        checks["staging"] = {"ran": True, "ok": True, **staging}
        staging_ok = True
    except ModelE2EError as exc:
        checks["staging"] = {"ran": False, "ok": False, "error": exc.to_dict()}
        blockers.append(_blocker("staging", exc.code, exc.message, hint=exc.hint,
                                 details=exc.details))
    except Exception as exc:
        d = _exc_dict(exc)
        checks["staging"] = {"ran": False, "ok": False, "error": d}
        blockers.append(_blocker("staging", "E_STAGING_UNEXPECTED",
                                 "%s: %s" % (type(exc).__name__, exc)))

    gate_ok = bool(local_ok and guard_ok and staging_ok)
    if mode == "local":
        checks["device"] = {"ran": False, "reason": "local-only mode"}
        if gate_ok:
            return finalize("pass", True)
        return finalize("fail", False)

    # mode == "device"
    if not gate_ok:
        checks["device"] = {"ran": False, "skipped_reason": "local/guard/staging gate failed"}
        blockers.append(_blocker("device", "E_DEVICE_GATE",
                                 "device run skipped: local_ok=%s guard_ok=%s staging_ok=%s" % (
                                     local_ok, guard_ok, staging_ok)))
        return finalize("fail", False)
    try:
        dev = run_device(
            case_id, work_dir, staging, elf_info, contract, golden["outputs"],
            precision=precision, strict_ulp=strict_ulp, model_id=case_id,
            adb=adb, serial=serial, timeout=timeout,
            remote_root=remote_root, runner=runner, probe_fn=probe_fn,
            adb_run_fn=adb_run_fn)
        checks["device"] = dev
        if dev.get("ok"):
            return finalize("pass", True)
        if dev.get("blocked"):
            blockers.append(_blocker("device", "E_DEVICE_BLOCKED",
                                     str(dev.get("blocked_reason") or "device blocked")))
            return finalize("blocked", False)
        blockers.append(_blocker(
            "device", "E_DEVICE_FAIL",
            str(dev.get("error") or "device run failed (rc=%s)" % dev.get("rc"))))
        return finalize("fail", False)
    except ModelE2EError as exc:
        checks["device"] = {"ran": False, "ok": False, "error": exc.to_dict()}
        blockers.append(_blocker("device", exc.code, exc.message, hint=exc.hint,
                                 details=exc.details))
        return finalize("fail", False)
    except Exception as exc:
        d = _exc_dict(exc)
        checks["device"] = {"ran": False, "ok": False, "error": d}
        blockers.append(_blocker("device", "E_DEVICE_UNEXPECTED",
                                 "%s: %s" % (type(exc).__name__, exc)))
        return finalize("fail", False)


# ------------------------------------------------------------------ CLI
def _print_report(report: Dict[str, Any]) -> None:
    s = report.get("summary", {})
    print("[%s] suite=%s mode=%s status=%s ok=%s local=%s guard=%s device=%s" % (
        report.get("id"), report.get("suite") or "?",
        report.get("mode"), report.get("status"), report.get("ok"),
        s.get("local_pass"), s.get("guard_pass"), s.get("device_pass")))
    if report.get("summary", {}).get("plan_sha256"):
        print("  plan_sha256=%s" % s["plan_sha256"][:16])
    if s.get("tile_backend") and s.get("tile_backend") != "off":
        te = s.get("tile_elf") or {}
        print("  tile_backend=%s tile_elf=%s%s" % (
            s.get("tile_backend"), te.get("name"),
            (" (%s B sha256 %s)" % (te.get("bytes"), str(te.get("sha256"))[:16]))
            if te else ""))
    cmp = s.get("compare") or {}
    if cmp.get("outputs"):
        for o in cmp["outputs"]:
            print("  [%s] pass=%s max_abs=%s max_ulp=%s max_ulp_nonzero=%s "
                  "fail_count=%s mismatch=%s shape_ok=%s "
                  "nan_ref=%s nan_test=%s inf_ref=%s inf_test=%s "
                  "finite=%s nonfinite=%s nonfinite_mismatch=%s" % (
                o.get("name"), o.get("pass"), o.get("max_abs"), o.get("max_ulp"),
                o.get("max_ulp_nonzero"), o.get("fail_count"),
                o.get("mismatch_count"), o.get("shape_ok"),
                o.get("nan_ref"), o.get("nan_test"), o.get("inf_ref"),
                o.get("inf_test"), o.get("finite_count"),
                o.get("nonfinite_count"), o.get("nonfinite_mismatch")))
    if s.get("tolerance"):
        print("  tolerance: precision=%s gate=%s atol=%s rtol=%s strict_ulp=%s declared=%s" % (
            s["tolerance"].get("precision"),
            s["tolerance"].get("gate"), s["tolerance"].get("atol"),
            s["tolerance"].get("rtol"), s["tolerance"].get("strict_ulp"),
            s["tolerance"].get("declared")))
    elif report.get("mode") == "dry_run" and s.get("compare") == {}:
        diag = (report.get("checks", {}).get("compile", {}) or {}).get("diagnostics") or {}
        if diag.get("by_op"):
            print("  lowering_gap: %s" % ", ".join(
                "%s x%d" % (k, v) for k, v in sorted(diag["by_op"].items())))
    for b in report.get("blockers", []):
        print("  blocker[%s] %s: %s" % (b.get("stage"), b.get("code"), b.get("message")))
    if report.get("report_path"):
        print("  report: %s" % report["report_path"])
    checks = report.get("checks", {})
    loc = checks.get("local", {})
    if loc.get("interpret_ms") is not None:
        print("  local_interpret_ms=%s" % loc["interpret_ms"])
    if s.get("device_ran"):
        print("  device: max_abs=%s max_ulp=%s max_ulp_nonzero=%s fail_count=%s "
              "nan_ref=%s nan_test=%s inf_ref=%s inf_test=%s "
              "finite=%s nonfinite=%s nonfinite_mismatch=%s" % (
            s.get("device_max_abs"), s.get("device_max_ulp"),
            s.get("device_max_ulp_nonzero"), s.get("device_fail_count"),
            s.get("device_nan_ref"), s.get("device_nan_test"),
            s.get("device_inf_ref"), s.get("device_inf_test"),
            s.get("device_finite_count"), s.get("device_nonfinite_count"),
            s.get("device_nonfinite_mismatch")))
    if checks.get("guard", {}).get("ran"):
        g = checks["guard"]
        print("  guard: ok=%s errors=%s warnings=%s waived=%s missing=%s" % (
            g.get("ok"), g.get("counts", {}).get("errors"),
            g.get("counts", {}).get("warnings"), g.get("counts", {}).get("waived"),
            g.get("counts", {}).get("missing_unwaived")))


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="xmnpu end-to-end model validation harness (23-model registry: "
                    "M1 5 + extended 18; dry-run / local-only / guarded device).")
    p.add_argument("--models", "--model", dest="models", nargs="+", default=list(TARGET_MODELS),
                   metavar="ID",
                   help="model ids or selectors: all (23) | m1 (5) | extended (18; "
                        "device gated separately) (default: all 5 M1 targets)")
    p.add_argument("--list-models", action="store_true",
                   help="print the 23-model registry metadata JSON and exit (no compile/device)")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--dry-run", action="store_true",
                   help="compile + IO contract check only (no interpret/guard/device)")
    g.add_argument("--local-only", action="store_true",
                   help="compile + local interpret + guard preflight + device staging")
    p.add_argument("--precision", default=DEFAULT_PRECISION, choices=sorted(PRECISION_TO_DTYPE))
    p.add_argument("--tile-backend", default="off", choices=("off", "tileir"),
                   help="P2 lowering backend: off (default, legacy plan unchanged) or "
                        "tileir (tile_pointwise/tile_reduce -> per-graph tile_<12hex>.elf)")
    p.add_argument("--strict-ulp", action="store_true",
                   help="additionally require max_ulp<=2 on |ref|>=1e-3 "
                        "(default M1 gate is atol/rtol 2e-2; ULP stats still reported)")
    p.add_argument("--work-root", default=DEFAULT_WORK_ROOT,
                   help="per-model work dir root (default %s)" % DEFAULT_WORK_ROOT)
    p.add_argument("--work-dir", default=None,
                   help="explicit work dir (only with a single --model)")
    p.add_argument("--report-dir", default=REPORTS_DIR,
                   help="report directory (default models/reports)")
    p.add_argument("--no-report", action="store_true",
                   help="do not write <report-dir>/m1_<id>.json (work_dir/report.json still written)")
    p.add_argument("--timeout", type=int, default=60, help="device runner timeout seconds")
    p.add_argument("--adb", default=None, help="adb executable (default env ADB or adb)")
    p.add_argument("--serial", default=None,
                   help="adb serial (default env SERIAL or %s)" % DEFAULT_SERIAL)
    p.add_argument("--remote-root", default=DEFAULT_REMOTE_ROOT,
                   help="remote staging dir under /data/local/tmp/fsr4_npu")
    p.add_argument("--runner", default=DEFAULT_RUNNER, help="host xmnpu_kgraph_run binary")
    p.add_argument("--runner-timing", action="store_true",
                   help="pass --timing to the device runner (emit a TIMING JSON line; "
                        "opt-in, default runner output unchanged)")
    p.add_argument("--runner-iters", type=int, default=None, metavar="N",
                   help="pass --iters N to the device runner (positive integer >= 1)")
    p.add_argument("--runner-reuse", type=int, default=None, metavar="N",
                   help="pass --reuse N to the device runner (R1 resident frames, >= 1; "
                        "mutually exclusive with --runner-frames)")
    p.add_argument("--runner-frames", type=int, default=None, metavar="N",
                   help="pass --frames N to the device runner (reuse-path frame count, "
                        "1..1000000; mutually exclusive with --runner-reuse)")
    p.add_argument("--runner-reuse-stream", action="store_true",
                   help="pass --reuse-stream to the device runner (R2 stream reuse; "
                        "requires --runner-reuse N or --runner-frames N)")
    p.add_argument("--runner-quiet", action="store_true",
                   help="pass --quiet to the device runner (suppress per-node/alloc/elf logs)")
    p.add_argument("--allow-extended-device", action="store_true",
                   help="explicitly allow device execution for newly registered extended models "
                        "(blocked by default; requires prior lead approval)")
    p.add_argument("--json", action="store_true", help="print report JSON summary to stdout")
    return p


def _expand_model_tokens(tokens: Sequence[str]) -> List[str]:
    out: List[str] = []
    for tok in tokens:
        t = str(tok)
        if t == "all":
            vals = list(ALL_MODELS)
        elif t == "m1":
            vals = list(TARGET_MODELS)
        elif t == "extended":
            vals = list(EXTENDED_MODELS)
        else:
            vals = [t]
        for v in vals:
            if v not in out:
                out.append(v)
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = _build_parser()
    args = ap.parse_args(argv)
    if args.list_models:
        print(json.dumps(_json_safe(registry_rows()), ensure_ascii=False, indent=1))
        return 0
    model_ids = _expand_model_tokens(args.models)
    for mid in model_ids:
        if mid not in ALL_MODELS:
            ap.error("unknown model id %r (valid: %s, or all/m1/extended)" % (
                mid, ", ".join(ALL_MODELS)))
    if args.work_dir and len(model_ids) != 1:
        ap.error("--work-dir requires exactly one --model")
    try:
        _runner_extra_args(runner_timing=args.runner_timing, runner_iters=args.runner_iters,
                           runner_reuse=args.runner_reuse, runner_frames=args.runner_frames,
                           runner_reuse_stream=args.runner_reuse_stream,
                           runner_quiet=args.runner_quiet)
    except ModelE2EError as exc:
        ap.error(str(exc))
    mode = "dry_run" if args.dry_run else ("local" if args.local_only else "device")
    reports: List[Dict[str, Any]] = []
    for mid in model_ids:
        try:
            case = default_case(mid)
        except ModelE2EError as exc:
            print("FAIL  %s: %s" % (mid, exc))
            reports.append({"id": mid, "status": "fail", "ok": False,
                            "blockers": [exc.to_dict()], "summary": {}})
            continue
        work_dir = args.work_dir or os.path.join(args.work_root, mid)
        rep = run_case(
            case, mode=mode, precision=args.precision, strict_ulp=args.strict_ulp,
            work_dir=work_dir,
            report_dir=args.report_dir, write_report=not args.no_report,
            adb=args.adb, serial=args.serial, timeout=args.timeout,
            remote_root=args.remote_root, runner=args.runner,
            allow_extended_device=args.allow_extended_device,
            tile_backend=args.tile_backend,
            runner_timing=args.runner_timing, runner_iters=args.runner_iters,
            runner_reuse=args.runner_reuse, runner_frames=args.runner_frames,
            runner_reuse_stream=args.runner_reuse_stream,
            runner_quiet=args.runner_quiet)
        reports.append(rep)
        if not args.json:
            print("")
            _print_report(rep)
    if args.json:
        print(json.dumps(_json_safe([r.get("summary", {}) | {
            "id": r.get("id"), "status": r.get("status"), "ok": r.get("ok"),
            "blockers": r.get("blockers", []), "report_path": r.get("report_path")}
            for r in reports]), ensure_ascii=False, indent=1))
    return 0 if all(r.get("ok") for r in reports) else 1


if __name__ == "__main__":
    sys.exit(main())
