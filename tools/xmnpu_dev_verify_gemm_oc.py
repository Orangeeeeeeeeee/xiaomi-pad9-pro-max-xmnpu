#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P4 dev-verify: Route A stock GEMM OC>64 (M=4,K=256,N=128) single device window.

专门覆盖 Q61 修复后的 `OC=align16(N)>64` 路径: stock 1x1 conv 先将输入宽
`W=1` 零填充到 16 (conv_width_pad=1), conv 输出物理宽 16, 再用 copy2d 切回逻辑
`OW=1` -> `N=128`。与旧工具 `xmnpu_dev_verify_gemm_conv.py` (M=4,K=64,N=32,
OC<=64) 互补; 本形状的 plan 是 3 节点 (copy2d/conv/copy2d)、2 个 ELF
(convSplitHW.elf + demo_add_f16_copy.elf)、2 个新 scratch buffer。

默认只做主机/离线验证, 不调用 adb:
  固定种子生成 ONNX MatMul(a[4,256] @ w[256,128], f32) -> 公开 API
  ``compile_model`` (precision=f16, 默认 lowering) -> 校验 legacy IR 走 stock
  宽填充路径 (conv W=16, conv_width_pad=1, notes 含 W=1->16/OC=128>64) ->
  主机 interpret 数值检查 -> 导出 runtime bundle(plan/2 ELF/const) ->
  生成物理 f16 输入与 golden -> guard ``plan/elf_conv/elf_demo/host`` 静态预检 ->
  打印 sha256/尺寸, 并写 ``<out-dir>/host_summary.json``。

只有同时显式给出 ``--run-device --confirm-window`` 才执行一次最小设备单窗:
  先要求主机/guard/interpret 全部 PASS; 只读健康检查(adb 在线 / ``su -c id``
  为 root / boot_id == EXPECTED_BOOT_ID); 在
  ``/data/local/tmp/fsr4_npu/xmnpu/`` 下新建唯一目录, push plan/2 ELF/输入/
  权重/run.sh; ``su -c "sh run.sh"`` 执行: ``exec 0< .devlock`` + 有界
  ``flock -n -x 0`` 等待(最多 LOCK_WAIT_S 秒) + 锁内 runner sha256 门
  (缺失 exit 94 / 不符 exit 95 / 通过打印 RUNNER_SHA_VERIFIED=1) +
  ``timeout 30`` 包裹 runner; 只运行一次、不重试; 拉回 y.bin 与 golden 对比;
  再做健康检查与 boot_id/uptime/root 迁移检查; 无论成败都删除本次设备目录;
  失败写 ``FROZEN.json`` (blocked 写 ``BLOCKED.json``) 并停止, 供离线分析。

数值口径 (Path C): oracle 是对 f32 模型输入做 k 升序 fp64 显式累加、结果舍入到
f32 的 MatMul (与 xmnpu_gemm_chunking / Q47 工具一致), 期望 f16 字节为该 oracle
的 f16 舍入; 判据 ``max_abs <= atol + rtol*max(abs(ref))``, atol=rtol=2e-2。
同时报告对 f16 操作数参考的误差与 ULP 统计, 两者任一超限即 FROZEN (保守)。

不写入系统分区/属性, 不重启, 不 git push; 设备侧只写本次唯一 remote 目录.

退出码:
  0  默认主机预检 PASS (未触设备) / 单窗真机 PASS
  1  主机生成/编译/interpret/guard 预检失败
  2  设备单窗执行/数值/清理失败 (FROZEN, 不重试)
  3  参数/确认/安全门拒绝 (未触设备)
  4  设备不可用 / root 未恢复 / boot_id 不符 (blocked, 仅只读健康检查)

参考:
  notes/xmnpu-dev-verify-gemm-conv.md (Q47 单窗框架与纪律)
  notes/xmnpu-p2-gemm-route-a-oc-guard-fix.md (Q61 宽填充修复)
  tools/xmnpu_dev_verify_gemm_conv.py (通用 helper 复用)
"""
from __future__ import annotations

import argparse
import os
import re
import shlex
import shutil
import sys
import time
from typing import Any, Dict, List, Optional

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import xmnpu_dev_verify_gemm_conv as DV  # noqa: E402

# ---- 固定模型/种子/容差 (OC>64 宽填充主窗) ----
SEED = 20261229
M, K, N = 4, 256, 128
ATOL = 2e-2
RTOL = 2e-2
CONV_ELF_NAME = "convSplitHW.elf"
DEMO_ELF_NAME = "demo_add_f16_copy.elf"
CONV_ELF_SHA256 = "1c11d990910eac79e1b238e7aef3fb4d125feeeb8cb9bcee6782200fafe3a5e8"
DEMO_ELF_SHA256 = "0721c0252474cd3a9faf3086bffee64cf515c57921ca6db71f8e7cf4919f8d98"
STOCK_ELF_SOURCE_NAME = DV.STOCK_ELF_SOURCE_NAME
DEFAULT_OUT_DIR = os.path.join(ROOT, "artifacts", "xmnpu", "dev_verify_gemm_oc")

# ---- 设备与安全常量 (与现有 xmnpu 设备脚本一致) ----
DEVICE = DV.DEVICE
DEV_ROOT = DV.DEV_ROOT
DEV_LOCK = DV.DEV_LOCK
RUNNER_DIR = DV.RUNNER_DIR
RUNNER_BIN = DV.RUNNER_BIN
LIB_PATH = DV.LIB_PATH
EXPECTED_BOOT_ID = DV.EXPECTED_BOOT_ID
TIMEOUT_S = DV.TIMEOUT_S
LOCK_WAIT_S = DV.LOCK_WAIT_S
ADB_RUN_TIMEOUT_S = DV.ADB_RUN_TIMEOUT_S
RUNNER_SHA256 = "6cccfb7a793bb13130bb0d677662bb0c5d35f2ced6a30366e5c13cfad6713986"
RUNNER_BYTES = 179896
REMOTE_DIR_RE = re.compile(r"^/data/local/tmp/fsr4_npu/xmnpu/dev_verify_gemm_oc_\d{8}_\d{6}$")
TIMESTAMP_RE = re.compile(r"^\d{8}_\d{6}$")
TAG_PREFIX = "dev_verify_gemm_oc_"

# ---- 本形状的固定规模 (与 Q61 实测一致) ----
W_PHYS = 16                    # OC>64 宽填充后的物理 conv W
OW_LOGICAL = 1                 # rank-2 GEMM 的逻辑输出宽
PAD_COPY_DST_ROW = W_PHYS * K  # 16 * 256 = 4096 bytes
CONV_OUT_ROW = W_PHYS * N      # 16 * 128 = 2048 bytes
INPUT_PAYLOAD_BYTES = M * K * 2        # 2048
INPUT_BUFFER_BYTES = INPUT_PAYLOAD_BYTES + 4096  # 6144
OUTPUT_PAYLOAD_BYTES = M * N * 2       # 1024
OUTPUT_BUFFER_BYTES = 4096             # graph compiler min buffer (max(4096,nbytes))
CONST_PAYLOAD_BYTES = K * N * 2        # 65536
CONST_PAD_BYTES = 4096
CONST_BUFFER_BYTES = CONST_PAYLOAD_BYTES + CONST_PAD_BYTES  # 69632
CONST_BUFFER = "s_convphys_gemm_r2_y__w"
CONV_IN_BUFFER = "s_cwidth_gemm_r2_y"
CONV_OUT_BUFFER = "s_convphys_gemm_r2_y"
PAD_SCRATCH_BYTES = M * W_PHYS * K * 2  # 32768 payload
CONV_OUT_BYTES = M * W_PHYS * N * 2     # 16384 payload

# 通用 helper 复用 (与 Q47 工具同源, 避免重复实现)
sha256_bytes = DV.sha256_bytes
sha256_file = DV.sha256_file
_now_iso = DV._now_iso
_write_json = DV._write_json
_write_text = DV._write_text
_write_bytes = DV._write_bytes
_rel = DV._rel
_run = DV._run
_fresh_dir = DV._fresh_dir
resolve_fixtures = DV.resolve_fixtures
reference_matmul = DV.reference_matmul
_compare_arrays = DV._compare_arrays
_f16_ordered = DV._f16_ordered
_adb = DV._adb
device_health = DV.device_health
_check_transition = DV._check_transition
_write_sha256sums = DV._write_sha256sums


class HostCheckError(RuntimeError):
    """主机生成/编译/预检阶段的硬错误。"""


# ---------------------------------------------------------------------------
# 模型 / golden
# ---------------------------------------------------------------------------
def generate_model(out_dir: str, seed: int = SEED) -> Dict[str, Any]:
    """生成固定种子的静态 MatMul (4,256,128) ONNX 与 f32 输入/权重."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    model_dir = _fresh_dir(out_dir, "model")
    rng = np.random.default_rng(int(seed))
    a = rng.standard_normal((M, K)).astype(np.float32)
    w = (rng.standard_normal((K, N)) / np.sqrt(float(K))).astype(np.float32)

    a_vi = helper.make_tensor_value_info("a", TensorProto.FLOAT, [M, K])
    y_vi = helper.make_tensor_value_info("y", TensorProto.FLOAT, [M, N])
    w_init = numpy_helper.from_array(w, name="w")
    node = helper.make_node("MatMul", ["a", "w"], ["y"], name="matmul_0")
    graph = helper.make_graph([node], "xmnpu_dev_verify_gemm_oc", [a_vi], [y_vi],
                              initializer=[w_init])
    model = helper.make_model(graph, producer_name="xmnpu_dev_verify_gemm_oc",
                              opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)

    model_path = os.path.join(model_dir, "gemm_m4k256n128.onnx")
    onnx.save(model, model_path)
    a_npy = os.path.join(model_dir, "a.f32.npy")
    w_npy = os.path.join(model_dir, "w.f32.npy")
    np.save(a_npy, a)
    np.save(w_npy, w)
    return {
        "model": model_path,
        "a_npy": a_npy,
        "w_npy": w_npy,
        "a": a,
        "w": w,
        "sha256": sha256_file(model_path),
        "bytes": os.path.getsize(model_path),
        "seed": int(seed),
        "shape": {"M": M, "K": K, "N": N},
        "opset": 13,
        "ir_version": 8,
    }


def build_golden(out_dir: str, model: Dict[str, Any], seed: int = SEED) -> Dict[str, Any]:
    """生成物理 f16 输入与期望输出 (Path C oracle), 并写 golden.json."""
    golden_dir = _fresh_dir(out_dir, "golden")
    inputs_dir = _fresh_dir(out_dir, "inputs")
    a = model["a"]
    w = model["w"]

    ref_logical = reference_matmul(a, w)
    ref_f16op = reference_matmul(a.astype(np.float16), w.astype(np.float16))
    cross = np.matmul(a.astype(np.float64), w.astype(np.float64)).astype(np.float32)
    cross_diff = float(np.max(np.abs(cross - ref_logical)))
    cross_ok = cross_diff <= 1e-5

    a16 = np.asarray(a.astype(np.float16), dtype="<f2")
    a_payload = a16.tobytes()
    expected16 = np.asarray(ref_logical.astype(np.float16), dtype="<f2")
    expected_bytes = expected16.tobytes()
    exp_round_err = float(np.max(np.abs(expected16.astype(np.float32) - ref_logical)))

    ref_logical_path = os.path.join(golden_dir, "y_ref_logical.f32.npy")
    ref_f16op_path = os.path.join(golden_dir, "y_ref_f16op.f32.npy")
    np.save(ref_logical_path, ref_logical)
    np.save(ref_f16op_path, ref_f16op)

    payload_path = os.path.join(inputs_dir, "a.payload.f16.bin")
    _write_bytes(payload_path, a_payload)
    expected_path = os.path.join(golden_dir, "y.expected.f16.bin")
    _write_bytes(expected_path, expected_bytes)

    refs_finite = bool(np.all(np.isfinite(ref_logical)) and np.all(np.isfinite(ref_f16op)))
    sizes_ok = (len(a_payload) == INPUT_PAYLOAD_BYTES
                and len(expected_bytes) == OUTPUT_PAYLOAD_BYTES)
    golden = {
        "schema": "xmnpu.dev_verify_gemm_oc.golden.v1",
        "seed": int(seed),
        "shape": {"M": M, "K": K, "N": N},
        "input": {
            "name": "a", "logical_shape": [M, K], "runtime_dtype": "float16",
            "file": _rel(payload_path, out_dir), "payload_bytes": len(a_payload),
            "sha256": sha256_bytes(a_payload),
        },
        "weights": {
            "name": "w", "logical_shape": [K, N], "runtime_dtype": "float16",
            "file": _rel(model["w_npy"], out_dir),
            "f16_operand_sha256": sha256_bytes(
                np.asarray(w.astype(np.float16), dtype="<f2").tobytes()),
        },
        "expected": {
            "name": "y", "logical_shape": [M, N], "runtime_dtype": "float16",
            "file": _rel(expected_path, out_dir), "payload_bytes": len(expected_bytes),
            "sha256": sha256_bytes(expected_bytes),
            "max_abs_f32_to_f16_round": exp_round_err,
            "max_abs": float(np.max(np.abs(expected16.astype(np.float32)))),
        },
        "reference": {
            "semantics": "Path C oracle: explicit fp64 accumulation over k ascending, "
                          "rounded to f32; operands are the f32 model inputs",
            "logical_f32": {"file": _rel(ref_logical_path, out_dir),
                            "sha256": sha256_file(ref_logical_path)},
            "f16_operand_f32": {"file": _rel(ref_f16op_path, out_dir),
                                "sha256": sha256_file(ref_f16op_path)},
            "max_abs_between_f32_and_f16_operand_refs": float(
                np.max(np.abs(ref_logical - ref_f16op))),
            "cross_check_np_matmul_fp64_max_abs": cross_diff,
            "cross_check_ok": cross_ok,
        },
        "tolerance": {
            "atol": ATOL, "rtol": RTOL,
            "criterion": "max_abs <= atol + rtol * max(abs(ref))",
            "note": "Path C (roadmap §0 default 0.02/0.02), same criterion as "
                    "notes/xmnpu-p2-gemm-shapes.md §5 and Q47/Q57 tools",
        },
        "sizes_ok": sizes_ok,
        "refs_finite": refs_finite,
        "ok": bool(cross_ok and refs_finite and sizes_ok),
        "paths": {
            "a_payload": payload_path,
            "expected": expected_path,
            "ref_logical": ref_logical_path,
            "ref_f16op": ref_f16op_path,
        },
    }
    _write_json(os.path.join(golden_dir, "golden.json"), golden)
    golden["_arrays"] = {"ref_logical": ref_logical, "ref_f16op": ref_f16op,
                         "expected_bytes": expected_bytes, "a_payload": a_payload}
    return golden


# ---------------------------------------------------------------------------
# 主机编译 / 宽填充路径检查 / interpret / bundle / guard
# ---------------------------------------------------------------------------
def compile_host(out_dir: str, model_path: str) -> Any:
    """调用公开 API compile_model; 返回 (result, plan_text, plan_path, compile_dir)."""
    import xmnpu_compile as XC

    compile_dir = _fresh_dir(out_dir, "compile")
    res = XC.compile_model(model_path, precision="f16", out_dir=compile_dir,
                           emit_plan=True, bundle_dir=None)
    if getattr(res, "status", None) != "ok":
        diags = []
        for d in (getattr(res, "diagnostics", None) or []):
            diags.append(getattr(d, "code", None) or getattr(d, "message", None) or str(d))
        raise HostCheckError("compile_model status=%r diagnostics=%r"
                             % (getattr(res, "status", None), diags))
    plan_path = getattr(res, "plan_path", None) or os.path.join(compile_dir, "plan.xkg")
    if not os.path.isfile(plan_path):
        raise HostCheckError("compiled plan missing: %s" % plan_path)
    with open(plan_path, "r", encoding="utf-8") as fh:
        plan_file_text = fh.read()
    plan_text = (getattr(res, "compiled", None) or {}).get("plan")
    if plan_text is None:
        plan_text = plan_file_text
    if plan_text != plan_file_text:
        raise HostCheckError("compiled['plan'] differs from plan file %s" % plan_path)
    return res, plan_text, plan_path, compile_dir


def interpret_check(res: Any, a: Any, ref_logical: Any) -> Dict[str, Any]:
    """主机 interpret (xmnpu_graph_compiler) 数值检查, 与设备 golden 同口径."""
    import copy

    import xmnpu_graph_compiler as GC

    io = res.io_layout
    inp = io["inputs"]["a"]
    out_ent = list(io["outputs"].values())[0]
    m, k = [int(d) for d in inp["logical_shape"]]
    cp_in = int(inp.get("channel_pad") or k)
    phys = np.zeros((m, cp_in), dtype=np.float16)
    phys[:, :k] = np.asarray(a, dtype=np.float16)
    ir = copy.deepcopy(res.legacy_ir)
    for it in ir["inputs"]:
        if it["name"] == inp["buffer"]:
            it["init"] = "hex:" + np.asarray(phys, dtype="<f2").tobytes().hex()
    comp = GC.compile_graph(ir)
    env = GC.interpret(ir, comp)
    ob = env[out_ent["buffer"]]
    arr = np.frombuffer(ob, dtype="<f2").astype(np.float32)
    mo, no = [int(d) for d in out_ent["logical_shape"]]
    cp_out = int(out_ent.get("channel_pad") or no)
    got = arr[:mo * cp_out].reshape(mo, cp_out)[:, :no]
    cmp = _compare_arrays(got, ref_logical, ATOL, RTOL)
    got16 = np.asarray(got, dtype="<f2")
    return {
        "ok": bool(cmp["ok"] and got.shape == (M, N)),
        "max_abs": cmp["max_abs"],
        "mean_abs": cmp["mean_abs"],
        "limit": cmp["limit"],
        "criterion": cmp["criterion"],
        "atol": ATOL, "rtol": RTOL,
        "shape": list(got.shape),
        "got_sha256": sha256_bytes(got16.tobytes()),
        "interpreter": "xmnpu_graph_compiler.interpret on lowered legacy IR (f16)",
    }


def inspect_stock_path_oc(res: Any, plan_text: str) -> Dict[str, Any]:
    """证明 lowering 走了 Q61 的 OC>64 stock 宽填充路径 (W=16 + copy2d 切回)."""
    legacy = res.legacy_ir if isinstance(getattr(res, "legacy_ir", None), dict) else {}
    nodes = legacy.get("nodes") if isinstance(legacy.get("nodes"), list) else []
    convs = [n for n in nodes if isinstance(n, dict) and n.get("op") == "conv"]
    copy2ds = [n for n in nodes if isinstance(n, dict) and n.get("op") == "copy2d"]
    stats = res.lowering_stats if isinstance(getattr(res, "lowering_stats", None), dict) else {}
    notes = [str(s) for s in (getattr(res, "lowering_notes", None) or [])]
    lines = [ln.strip() for ln in plan_text.splitlines()]
    pnodes = [ln for ln in lines if ln.startswith("node ")]
    pedges = [ln for ln in lines if ln.startswith("edge ")]

    conv = convs[0] if len(convs) == 1 else {}
    c0 = copy2ds[0] if len(copy2ds) == 2 else {}
    c1 = copy2ds[1] if len(copy2ds) == 2 else {}
    order_ok = (len(nodes) == 3
                and nodes[0].get("op") == "copy2d"
                and nodes[1].get("op") == "conv"
                and nodes[2].get("op") == "copy2d")
    checks: Dict[str, bool] = {
        "legacy_three_nodes": len(nodes) == 3,
        "one_conv_two_copy2d": len(convs) == 1 and len(copy2ds) == 2,
        "node_order_copy_conv_copy": order_ok,
        "single_conv_geometry_padded": (
            conv.get("H") == M and conv.get("W") == W_PHYS
            and conv.get("C") == K and conv.get("OC") == N),
        "conv_1x1_pad0": (conv.get("KH") == 1 and conv.get("KW") == 1
                          and conv.get("pad") == 0),
        "conv_weight_present": bool(conv.get("w_hex")),
        "stats_conv_stock_1": int(stats.get("conv_stock", 0) or 0) == 1,
        "stats_conv_convgen_0": int(stats.get("conv_convgen", 0) or 0) == 0,
        "stats_conv_row_split_0": int(stats.get("conv_row_split", 0) or 0) == 0,
        "stats_conv_width_pad_1": int(stats.get("conv_width_pad", 0) or 0) == 1,
        "stats_gemm_fused_conv_1": int(stats.get("gemm_fused_conv", 0) or 0) == 1,
        "stats_copy2d_2": int(stats.get("copy2d_nodes", 0) or 0) == 2,
        "stats_ir_emitted_nodes": (
            int(stats.get("ir_nodes", 0) or 0) == 1
            and int(stats.get("emitted_nodes", 0) or 0) == 3
            and int(stats.get("legacy_nodes", 0) or 0) == 3),
        "stats_output_rank_2": int(stats.get("output_rank_2", 0) or 0) == 1,
        "notes_width_pad_oc64": any(
            "width-padded W=1->16" in s and "OC=128>64" in s for s in notes),
        "pad_copy2d_matches": (
            c0.get("in") == ["in_a"] and c0.get("out") == CONV_IN_BUFFER
            and c0.get("rows") == M and c0.get("copy") == K
            and c0.get("src_row") == K and c0.get("dst_row") == PAD_COPY_DST_ROW
            and c0.get("src_off") == 0 and c0.get("dst_off") == 0),
        "slice_copy2d_matches": (
            c1.get("in") == [CONV_OUT_BUFFER] and c1.get("out") == "v_y"
            and c1.get("rows") == M and c1.get("copy") == N
            and c1.get("src_row") == CONV_OUT_ROW and c1.get("dst_row") == N
            and c1.get("src_off") == 0 and c1.get("dst_off") == 0),
        "plan_three_nodes": len(pnodes) == 3,
        "plan_two_edges": len(pedges) == 2,
        "plan_edges_order": pedges == [
            "edge n0_copy2d n1_s_convphys_gemm_r2_y",
            "edge n1_s_convphys_gemm_r2_y n2_copy2d",
        ],
        "plan_conv_uses_stock_elf": (
            len(pnodes) == 3 and "convSplitHW.elf" in pnodes[1]),
        "plan_copy2d_uses_demo_elf": (
            len(pnodes) == 3 and "demo_add_f16_copy.elf" in pnodes[0]
            and "demo_add_f16_copy.elf" in pnodes[2]),
        "plan_buffers_fixed": all(tok in plan_text for tok in (
            "buf in_a %d" % INPUT_BUFFER_BYTES,
            "buf %s %d" % (CONV_IN_BUFFER, M * W_PHYS * K * 2 + 4096),
            "buf %s %d" % (CONST_BUFFER, CONST_BUFFER_BYTES),
            "buf %s %d" % (CONV_OUT_BUFFER, M * W_PHYS * N * 2 + 4096),
            "buf v_y %d" % OUTPUT_BUFFER_BYTES,
        )),
    }
    return {
        "ok": all(checks.values()),
        "checks": checks,
        "conv_nodes": len(convs),
        "copy2d_nodes": len(copy2ds),
        "conv": {
            "op": conv.get("op"), "H": conv.get("H"), "W": conv.get("W"),
            "C": conv.get("C"), "OC": conv.get("OC"),
            "KH": conv.get("KH"), "KW": conv.get("KW"), "pad": conv.get("pad"),
            "w_hex_chars": len(conv.get("w_hex") or ""),
        },
        "copy2ds": [
            {k: c.get(k) for k in ("in", "out", "rows", "copy", "src_row", "dst_row")}
            for c in copy2ds
        ],
        "lowering_stats": dict(stats),
        "lowering_notes": notes,
        "plan_nodes": len(pnodes),
        "plan_edges": len(pedges),
        "plan_conv_node_line": pnodes[1] if len(pnodes) == 3 else "",
        "logical_conv": {"H": M, "W": OW_LOGICAL, "C": K, "OC": N,
                         "physical_W": W_PHYS, "conv_width_pad": 1},
    }


def export_bundle_oc(out_dir: str, res: Any, artifacts_dir: str,
                     stock_kernels_dir: str) -> Dict[str, Any]:
    """导出 runtime bundle 并检查 3 节点/2 ELF/ 动态 const 契约."""
    from xmnpu_kgraph_bundle import export_runtime_bundle

    bundle_dir = _fresh_dir(out_dir, "bundle")
    man = export_runtime_bundle(
        res, bundle_dir, preflight=True, strict=False, strict_preflight=False,
        allow_waiver=True, fail_on_warn=False,
        artifacts_dir=artifacts_dir, stock_kernels_dir=stock_kernels_dir)
    inputs = man.get("inputs") or []
    outputs = man.get("outputs") or []
    consts = man.get("consts") or []
    elfs = man.get("elfs") or {}
    resolved = elfs.get("resolved") or []
    inp = inputs[0] if len(inputs) == 1 else {}
    out = outputs[0] if len(outputs) == 1 else {}
    const = consts[0] if len(consts) == 1 else {}
    by_file = {str(e.get("file")): e for e in resolved if isinstance(e, dict)}

    plan_path = os.path.join(bundle_dir, "plan.xkg")
    conv_elf_path = os.path.join(bundle_dir, "elfs", CONV_ELF_NAME)
    demo_elf_path = os.path.join(bundle_dir, "elfs", DEMO_ELF_NAME)
    const_path = os.path.join(bundle_dir, str(const.get("file", "")))
    plan_exists = os.path.isfile(plan_path)
    conv_exists = os.path.isfile(conv_elf_path)
    demo_exists = os.path.isfile(demo_elf_path)
    const_exists = os.path.isfile(const_path)

    conv_elf = by_file.get(CONV_ELF_NAME, {})
    demo_elf = by_file.get(DEMO_ELF_NAME, {})
    guard = man.get("guard") or {}
    checks = {
        "manifest_ok": bool(man.get("ok")),
        "issues_empty": not (man.get("issues") or []),
        "manifest_guard_ok": bool(guard.get("ok")),
        "plan_present": plan_exists,
        "plan_sha_matches_manifest": (
            plan_exists and man.get("plan", {}).get("sha256") == sha256_file(plan_path)),
        "plan_bytes_match_manifest": (
            plan_exists and man.get("plan", {}).get("bytes") == os.path.getsize(plan_path)),
        "inputs_one_in_a": (
            len(inputs) == 1 and inp.get("name") == "a"
            and inp.get("buffer") == "in_a" and inp.get("dtype") == "f16"
            and inp.get("dtype_in") == "f32"
            and inp.get("logical_shape") == [M, K]
            and inp.get("physical_shape") == [M, K]
            and inp.get("payload_bytes") == INPUT_PAYLOAD_BYTES
            and inp.get("buffer_size") == INPUT_BUFFER_BYTES),
        "outputs_one_v_y": (
            len(outputs) == 1 and out.get("name") == "y"
            and out.get("buffer") == "v_y" and out.get("dtype") == "f16"
            and out.get("logical_shape") == [M, N]
            and out.get("physical_shape") == [M, N]
            and out.get("payload_bytes") == OUTPUT_PAYLOAD_BYTES
            and out.get("buffer_size") == OUTPUT_BUFFER_BYTES),
        "consts_one_oc": (
            len(consts) == 1 and const.get("buffer") == CONST_BUFFER
            and const.get("payload_bytes") == CONST_PAYLOAD_BYTES
            and const.get("padded_bytes") == CONST_BUFFER_BYTES
            and const.get("buffer_size") == CONST_BUFFER_BYTES
            and const_exists
            and const.get("sha256") == sha256_file(const_path)),
        "elfs_two_expected": (
            len(resolved) == 2
            and set(by_file) == {CONV_ELF_NAME, DEMO_ELF_NAME}
            and conv_elf.get("token") == CONV_ELF_NAME
            and demo_elf.get("token") == DEMO_ELF_NAME),
        "conv_elf_fixed": (
            conv_exists and conv_elf.get("sha256") == CONV_ELF_SHA256
            and sha256_file(conv_elf_path) == CONV_ELF_SHA256),
        "demo_elf_fixed": (
            demo_exists and demo_elf.get("sha256") == DEMO_ELF_SHA256
            and sha256_file(demo_elf_path) == DEMO_ELF_SHA256),
        "elfs_no_missing_or_errors": (
            not elfs.get("missing") and not elfs.get("errors")),
    }
    return {
        "ok": all(checks.values()),
        "checks": checks,
        "dir": bundle_dir,
        "manifest": man,
        "inputs": inputs,
        "outputs": outputs,
        "consts": consts,
        "elfs": resolved,
        "paths": {
            "plan": plan_path,
            "conv_elf": conv_elf_path,
            "demo_elf": demo_elf_path,
            "const": const_path,
            "manifest": os.path.join(bundle_dir, "manifest.json"),
            "preflight": os.path.join(bundle_dir, "preflight.json"),
            "elfs_dir": os.path.join(bundle_dir, "elfs"),
        },
    }


def run_guard_checks(out_dir: str, bundle_dir: str) -> Dict[str, Any]:
    """显式运行 guard plan/elf_conv/elf_demo/host 并保存原始输出."""
    guard_dir = _fresh_dir(out_dir, "guard")
    guard_py = os.path.join(HERE, "xmnpu_guard.py")
    plan_path = os.path.join(bundle_dir, "plan.xkg")
    elf_dir = os.path.join(bundle_dir, "elfs")
    conv_elf = os.path.join(elf_dir, CONV_ELF_NAME)
    demo_elf = os.path.join(elf_dir, DEMO_ELF_NAME)
    specs = [
        ("plan", [guard_py, "plan", "--summary", "--elf-root", elf_dir,
                  "--template-policy", plan_path], "plan"),
        ("elf_conv", [guard_py, "elf", "--summary", "--template-policy", conv_elf], "elf"),
        ("elf_demo", [guard_py, "elf", "--summary", "--template-policy", demo_elf], "elf"),
        ("host", [guard_py, "host", "--summary", "--elf-root", elf_dir,
                  plan_path, conv_elf, demo_elf], "host"),
    ]
    checks: List[Dict[str, Any]] = []
    for name, argv, kind in specs:
        cmd = [sys.executable] + argv
        rc, out = _run(cmd, timeout=180)
        out_path = os.path.join(guard_dir, "guard_%s.txt" % name)
        _write_text(out_path, "# command: %s\n# exit: %d\n%s"
                    % (shlex.join(cmd), rc, out))
        if kind == "host":
            ok = (rc == 0 and "-> PASS" in out
                  and bool(re.search(
                      r"HOST TOTAL: 3 targets, 0 violation\(s\)", out)))
        else:
            ok = rc == 0 and ": PASS (" in out and "errors=0" in out
        m = re.search(r"waived=(\d+)", out)
        checks.append({
            "name": name,
            "kind": kind,
            "command": cmd,
            "command_str": shlex.join(cmd),
            "exit": rc,
            "ok": bool(ok),
            "waived": int(m.group(1)) if m else None,
            "output_file": _rel(out_path, out_dir),
            "output_sha256": sha256_file(out_path),
            "pass_lines": [ln for ln in out.splitlines()
                           if ("PASS" in ln and ("PLAN" in ln or "ELF" in ln or "HOST" in ln))],
        })
    return {"ok": all(c["ok"] for c in checks), "dir": guard_dir, "checks": checks}


# ---------------------------------------------------------------------------
# 主机总装
# ---------------------------------------------------------------------------
def build_host(out_dir: str, seed: int = SEED,
               artifacts_dir: Optional[str] = None,
               stock_kernels_dir: Optional[str] = None) -> Dict[str, Any]:
    """完整主机/离线链路; 不调用 adb."""
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    artifacts_dir, stock_kernels_dir = resolve_fixtures(artifacts_dir, stock_kernels_dir)

    model = generate_model(out_dir, seed=seed)
    golden = build_golden(out_dir, model, seed=seed)
    res, plan_text, plan_path, compile_dir = compile_host(out_dir, model["model"])
    stock = inspect_stock_path_oc(res, plan_text)
    interp = interpret_check(res, model["a"], golden["_arrays"]["ref_logical"])
    bundle = export_bundle_oc(out_dir, res, artifacts_dir, stock_kernels_dir)

    # ---- 输入 padded 到 plan buffer 大小 ----
    inp = bundle["inputs"][0] if bundle["inputs"] else {}
    payload = golden["_arrays"]["a_payload"]
    if len(payload) != int(inp.get("payload_bytes", -1)):
        raise HostCheckError("input payload %d != manifest payload_bytes %s"
                             % (len(payload), inp.get("payload_bytes")))
    padded = payload + b"\x00" * (int(inp["buffer_size"]) - len(payload))
    input_padded_path = os.path.join(out_dir, "inputs", "a.bin")
    _write_bytes(input_padded_path, padded)

    guard = run_guard_checks(out_dir, bundle["dir"])

    plan_bundle_sha = sha256_file(bundle["paths"]["plan"])
    plan_compile_sha = sha256_file(plan_path)
    plan_matches_compile = (plan_bundle_sha == plan_compile_sha)
    bundle["plan_sha_matches_compile"] = plan_matches_compile

    # ---- 相对路径与哈希表 ----
    files = {
        "model": _rel(model["model"], out_dir),
        "model_a_npy": _rel(model["a_npy"], out_dir),
        "model_w_npy": _rel(model["w_npy"], out_dir),
        "plan": _rel(bundle["paths"]["plan"], out_dir),
        "conv_elf": _rel(bundle["paths"]["conv_elf"], out_dir),
        "demo_elf": _rel(bundle["paths"]["demo_elf"], out_dir),
        "const": _rel(bundle["paths"]["const"], out_dir),
        "manifest": _rel(bundle["paths"]["manifest"], out_dir),
        "preflight": _rel(bundle["paths"]["preflight"], out_dir),
        "input_padded": _rel(input_padded_path, out_dir),
        "input_payload": _rel(golden["paths"]["a_payload"], out_dir),
        "golden_f16": _rel(golden["paths"]["expected"], out_dir),
        "ref_logical": _rel(golden["paths"]["ref_logical"], out_dir),
        "ref_f16op": _rel(golden["paths"]["ref_f16op"], out_dir),
        "golden_json": "golden/golden.json",
    }
    hashes: Dict[str, Any] = {}
    sizes: Dict[str, Any] = {}
    for key, rel in files.items():
        p = os.path.join(out_dir, rel)
        if os.path.isfile(p):
            hashes[key] = sha256_file(p)
            sizes[key] = os.path.getsize(p)
        else:
            hashes[key] = None
            sizes[key] = None

    checks = {
        "golden": bool(golden["ok"]),
        "stock_path": bool(stock["ok"]),
        "interpret": bool(interp["ok"]),
        "bundle": bool(bundle["ok"]),
        "guard": bool(guard["ok"]),
        "plan_matches_compile": bool(plan_matches_compile),
        "input_padded_size": len(padded) == INPUT_BUFFER_BYTES,
        "input_padded_content": padded[:INPUT_PAYLOAD_BYTES] == payload,
        "fixed_sizes": (
            sizes.get("plan") is not None
            and sizes.get("conv_elf") == os.path.getsize(bundle["paths"]["conv_elf"])
            and hashes.get("conv_elf") == CONV_ELF_SHA256
            and hashes.get("demo_elf") == DEMO_ELF_SHA256
            and sizes.get("const") == CONST_BUFFER_BYTES
            and hashes.get("const") == bundle["consts"][0].get("sha256")
            and sizes.get("input_padded") == INPUT_BUFFER_BYTES
            and sizes.get("input_payload") == INPUT_PAYLOAD_BYTES
            and sizes.get("golden_f16") == OUTPUT_PAYLOAD_BYTES),
    }
    const_meta = bundle["consts"][0] if bundle["consts"] else {}
    host: Dict[str, Any] = {
        "schema": "xmnpu.dev_verify_gemm_oc.host.v1",
        "tool": "xmnpu_dev_verify_gemm_oc.py",
        "generated_at": _now_iso(),
        "out_dir": out_dir,
        "seed": int(seed),
        "shape": {"M": M, "K": K, "N": N},
        "precision": "f16",
        "lowering": "compile_model(precision='f16', default lowering)",
        "ok": all(checks.values()),
        "checks": checks,
        "fixtures": {
            "artifacts_dir": artifacts_dir,
            "stock_kernels_dir": stock_kernels_dir,
            "conv_elf_source": (bundle["elfs"][0].get("source")
                                if len(bundle["elfs"]) == 2 else None),
            "conv_elf_sha256": CONV_ELF_SHA256,
            "demo_elf_sha256": DEMO_ELF_SHA256,
        },
        "runner": {
            "bin": RUNNER_BIN, "sha256": RUNNER_SHA256, "bytes": RUNNER_BYTES,
            "posture": "fail-closed sha gate inside .devlock before runner",
        },
        "model": {
            "onnx": _rel(model["model"], out_dir), "bytes": model["bytes"],
            "sha256": model["sha256"], "opset": model["opset"],
            "ir_version": model["ir_version"], "op": "MatMul",
            "inputs": ["a"], "initializers": ["w"], "outputs": ["y"],
        },
        "compile": {
            "status": getattr(res, "status", None),
            "plan_file": _rel(plan_path, out_dir),
            "plan_bytes": os.path.getsize(plan_path),
            "plan_sha256": plan_compile_sha,
            "lowering_stats": dict(res.lowering_stats or {}),
            "lowering_notes": list(getattr(res, "lowering_notes", None) or []),
            "compile_dir": _rel(compile_dir, out_dir),
        },
        "oc_stock": stock,
        "interpret": interp,
        "golden": {
            "seed": int(seed), "shape": {"M": M, "K": K, "N": N},
            "tolerance": golden["tolerance"],
            "cross_check_np_matmul_fp64_max_abs": golden["reference"]["cross_check_np_matmul_fp64_max_abs"],
            "cross_check_ok": golden["reference"]["cross_check_ok"],
            "max_abs_between_f32_and_f16_operand_refs": golden["reference"]["max_abs_between_f32_and_f16_operand_refs"],
            "expected_f16": golden["expected"],
            "input": golden["input"],
            "weights": golden["weights"],
            "ok": golden["ok"],
        },
        "bundle": {
            "dir": _rel(bundle["dir"], out_dir),
            "ok": bundle["ok"],
            "checks": bundle["checks"],
            "plan_sha256": bundle["manifest"].get("plan", {}).get("sha256"),
            "plan_sha_matches_compile": plan_matches_compile,
            "elfs": bundle["elfs"],
            "const": const_meta,
            "input": bundle["inputs"][0] if bundle["inputs"] else {},
            "output": bundle["outputs"][0] if bundle["outputs"] else {},
            "plan_sha_matches_bundle_plan_file": (
                sha256_file(bundle["paths"]["plan"])
                == bundle["manifest"].get("plan", {}).get("sha256")),
        },
        "guard": {
            "ok": guard["ok"],
            "checks": guard["checks"],
        },
        "files": files,
        "hashes": hashes,
        "sizes": sizes,
        "summary_file": "host_summary.json",
    }
    _write_json(os.path.join(out_dir, "host_summary.json"), host)
    return host


def print_host_summary(host: Dict[str, Any]) -> None:
    files = host["files"]
    hashes = host["hashes"]
    sizes = host["sizes"]
    print("== HOST / OFFLINE PRECHECK (no device touched) ==")
    print("out_dir: %s" % host["out_dir"])
    print("seed=%d shape=(M=%d,K=%d,N=%d) precision=%s"
          % (host["seed"], M, K, N, host["precision"]))
    print("model    : %s bytes=%s sha256=%s"
          % (files["model"], sizes["model"], hashes["model"]))
    print("plan     : %s bytes=%s sha256=%s"
          % (files["plan"], sizes["plan"], hashes["plan"]))
    print("conv elfs: %s bytes=%s sha256=%s | %s bytes=%s sha256=%s"
          % (files["conv_elf"], sizes["conv_elf"], hashes["conv_elf"],
             files["demo_elf"], sizes["demo_elf"], hashes["demo_elf"]))
    print("input    : %s bytes=%s payload=%s sha256=%s"
          % (files["input_padded"], sizes["input_padded"], INPUT_PAYLOAD_BYTES,
             hashes["input_padded"]))
    print("const    : %s bytes=%s payload=%s sha256=%s"
          % (files["const"], sizes["const"], CONST_PAYLOAD_BYTES, hashes["const"]))
    print("golden   : %s bytes=%s sha256=%s"
          % (files["golden_f16"], sizes["golden_f16"], hashes["golden_f16"]))
    sc = host["oc_stock"]
    st = sc.get("lowering_stats") or {}
    print("oc_stock : ok=%s conv_nodes=%s copy2d=%s plan_nodes=%s plan_edges=%s "
          "conv(W=%s,C=%s,OC=%s) logical(W=%s)"
          % (sc["ok"], sc["conv_nodes"], sc["copy2d_nodes"], sc["plan_nodes"],
             sc["plan_edges"], sc["conv"].get("W"), sc["conv"].get("C"),
             sc["conv"].get("OC"), sc["logical_conv"].get("W")))
    print("stats    : %s" % {k: st.get(k) for k in (
        "conv_stock", "conv_convgen", "conv_row_split", "conv_width_pad",
        "gemm_fused_conv", "copy2d_nodes", "output_rank_2")})
    it = host["interpret"]
    print("interpret: ok=%s max_abs=%s limit=%s shape=%s"
          % (it["ok"], it["max_abs"], it["limit"], it["shape"]))
    print("runner   : %s sha256=%s" % (host["runner"]["bin"], host["runner"]["sha256"]))
    for c in host["guard"]["checks"]:
        print("guard %-8s: %s rc=%s waived=%s -> %s"
              % (c["name"], "PASS" if c["ok"] else "FAIL", c["exit"],
                 c["waived"], c["output_file"]))
    failed = [k for k, v in host["checks"].items() if not v]
    print("HOST / OFFLINE PRECHECK: %s%s"
          % ("PASS" if host["ok"] else "FAIL",
             "" if host["ok"] else " (failed checks: %s)" % ", ".join(failed)))
    print("host_summary: %s" % os.path.join(host["out_dir"], host["summary_file"]))


# ---------------------------------------------------------------------------
# 输出对比 (设备输出首 OUTPUT_PAYLOAD_BYTES 字节)
# ---------------------------------------------------------------------------
def evaluate_output(raw: bytes, expected_f16: bytes, ref_logical: Any,
                    ref_f16op: Any, atol: float = ATOL, rtol: float = RTOL) -> Dict[str, Any]:
    """Path C 判据对比设备输出 (y.bin 前 1024B) 与 golden."""
    payload = len(expected_f16)
    res: Dict[str, Any] = {
        "raw_bytes": len(raw),
        "payload_bytes": payload,
        "size_ok": len(raw) >= payload,
        "finite": False,
        "ok": False,
        "tolerance": {"atol": atol, "rtol": rtol,
                      "criterion": "max_abs <= atol + rtol * max(abs(ref))"},
    }
    if len(raw) < payload or payload != OUTPUT_PAYLOAD_BYTES:
        res["error"] = "output too short: raw=%d payload_expected=%d (payload=%d)" % (
            len(raw), OUTPUT_PAYLOAD_BYTES, payload)
        return res
    got = np.frombuffer(raw[:payload], dtype="<f2").astype(np.float32).reshape((M, N))
    exp16 = np.frombuffer(expected_f16, dtype="<f2").astype(np.float32).reshape((M, N))
    finite = bool(np.all(np.isfinite(got)))
    cmp_log = _compare_arrays(got, np.asarray(ref_logical), atol, rtol)
    cmp_f16 = _compare_arrays(got, np.asarray(ref_f16op), atol, rtol)
    res.update({
        "got_max_abs": float(np.max(np.abs(got))) if finite else None,
        "expected_max_abs": float(np.max(np.abs(exp16))),
        "finite": finite,
        "vs_f32_reference": cmp_log,
        "vs_f16_operand_reference": cmp_f16,
        "got_sha256": sha256_bytes(raw[:payload]),
        "expected_sha256": sha256_bytes(expected_f16),
    })
    if finite:
        got16 = got.astype(np.float16).reshape(-1)
        exp16_flat = np.frombuffer(expected_f16, dtype="<f2").reshape(-1)
        ulp = np.abs(_f16_ordered(got16) - _f16_ordered(exp16_flat))
        res["ulp_vs_expected_f16"] = {
            "total": int(ulp.size),
            "max": int(ulp.max()),
            "count_gt_1": int((ulp > 1).sum()),
            "count_gt_2": int((ulp > 2).sum()),
            "count_gt_4": int((ulp > 4).sum()),
            "within_2": int((ulp <= 2).sum()),
        }
    else:
        res["ulp_vs_expected_f16"] = None
    res["ok"] = bool(finite and cmp_log["ok"] and cmp_f16["ok"])
    if not res["ok"]:
        res["error"] = ("numeric mismatch: finite=%s max_abs_vs_f32_ref=%s limit=%s "
                        "max_abs_vs_f16_ref=%s limit=%s max_ulp=%s"
                        % (finite, cmp_log["max_abs"], cmp_log["limit"],
                           cmp_f16["max_abs"], cmp_f16["limit"],
                           (res["ulp_vs_expected_f16"] or {}).get("max")))
    return res


# ---------------------------------------------------------------------------
# 设备单窗
# ---------------------------------------------------------------------------
def build_run_script(remote_dir: str) -> str:
    """生成设备端 run.sh: 持 .devlock + 有界等待 + runner sha 门 + timeout 30 + 单次 runner."""
    if not REMOTE_DIR_RE.match(remote_dir):
        raise ValueError("unsafe remote dir: %r" % remote_dir)
    return "\n".join([
        "#!/system/bin/sh",
        "# generated by tools/xmnpu_dev_verify_gemm_oc.py -- single window (OC>64)",
        "exec 0< %s || exit 91" % DEV_LOCK,
        "i=0",
        "while ! flock -n -x 0; do",
        "  i=$((i + 1))",
        '  if [ "$i" -ge %d ]; then' % LOCK_WAIT_S,
        "    echo DEVLOCK_BUSY_%dS" % LOCK_WAIT_S,
        "    exit 92",
        "  fi",
        "  sleep 1",
        "done",
        "echo LOCK_ACQUIRED",
        "cd %s || exit 93" % remote_dir,
        "RUNNER=../xmnpu_kgraph_run",
        'if [ ! -f "$RUNNER" ]; then',
        "  echo RUNNER_SHA256=MISSING",
        "  echo RUNNER_RC=94",
        "  exit 94",
        "fi",
        "RSHA=$(sha256sum \"$RUNNER\" 2>/dev/null | awk '{print $1}')",
        "echo RUNNER_SHA256=$RSHA",
        'if [ "$RSHA" != "%s" ]; then' % RUNNER_SHA256,
        "  echo RUNNER_SHA_MISMATCH=1",
        "  echo RUNNER_RC=95",
        "  exit 95",
        "fi",
        "echo RUNNER_SHA_VERIFIED=1",
        "export LD_LIBRARY_PATH=%s" % LIB_PATH,
        ("timeout %d $RUNNER --plan plan.xkg --elf-dir . "
         "--in-file in_a:a.bin --in-file %s:v_y__w.bin --out-file v_y:y.bin")
        % (TIMEOUT_S, CONST_BUFFER),
        "rc=$?",
        "echo RUNNER_RC=$rc",
        "exit $rc",
        "",
    ])


def run_device_window(host: Dict[str, Any], out_dir: str,
                      timestamp: Optional[str] = None, adb_bin: str = "adb") -> Dict[str, Any]:
    """执行唯一一次设备单窗; 不重试, 失败写 FROZEN, 设备不可用写 BLOCKED."""
    if not host.get("ok"):
        raise RuntimeError("host/guard/interpret precheck is not PASS; refusing device window")
    if not (host.get("oc_stock") or {}).get("ok"):
        raise RuntimeError("OC>64 width-pad stock path check is not PASS; refusing device window")
    out_dir = os.path.abspath(out_dir)
    if timestamp is None:
        timestamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    if not TIMESTAMP_RE.match(timestamp):
        raise ValueError("--timestamp must be YYYYMMDD_HHMMSS, got %r" % timestamp)
    tag = TAG_PREFIX + timestamp
    remote_dir = RUNNER_DIR + "/" + tag
    if not REMOTE_DIR_RE.match(remote_dir):
        raise ValueError("unsafe remote dir: %r" % remote_dir)
    ev_dir = os.path.join(out_dir, "evidence_" + tag)
    if os.path.exists(ev_dir):
        raise RuntimeError("evidence dir already exists: %s (refusing to overwrite)" % ev_dir)
    os.makedirs(ev_dir)
    t0 = time.monotonic()

    result: Dict[str, Any] = {
        "schema": "xmnpu.dev_verify_gemm_oc.device.v1",
        "tool": "xmnpu_dev_verify_gemm_oc.py",
        "shape": {"M": M, "K": K, "N": N},
        "seed": host.get("seed"),
        "tag": tag,
        "device": DEVICE,
        "remote_dir": remote_dir,
        "runner": RUNNER_BIN,
        "runner_sha256_expected": RUNNER_SHA256,
        "devlock": DEV_LOCK,
        "timeout_s": TIMEOUT_S,
        "lock_wait_s": LOCK_WAIT_S,
        "adb_run_timeout_s": ADB_RUN_TIMEOUT_S,
        "started_at": _now_iso(),
        "finished_at": None,
        "ok": False,
        "blocked": False,
        "frozen": False,
        "failed_at": None,
        "error": None,
        "errors": [],
        "evidence_dir": ev_dir,
        "steps": [],
        "files": {},
    }
    stage = os.path.join(ev_dir, "stage")
    os.makedirs(stage)

    def fail(step: str, msg: str) -> None:
        result["errors"].append("%s: %s" % (step, msg))
        if result["failed_at"] is None:
            result["failed_at"] = step
            result["error"] = msg
        result["ok"] = False

    def emit() -> None:
        result["finished_at"] = _now_iso()
        result["elapsed_s"] = round(time.monotonic() - t0, 3)
        result["ok"] = bool(not result["errors"] and not result["blocked"])
        result["frozen"] = bool(not result["ok"] and not result["blocked"])
        _write_json(os.path.join(ev_dir, "result.json"), result)
        if result["blocked"]:
            _write_json(os.path.join(ev_dir, "BLOCKED.json"), {
                "blocked": True, "failed_at": result["failed_at"],
                "error": result["error"], "tag": tag, "remote_dir": remote_dir,
            })
        elif not result["ok"]:
            _write_json(os.path.join(ev_dir, "FROZEN.json"), {
                "frozen": True, "reason": result["failed_at"], "error": result["error"],
                "errors": result["errors"], "tag": tag, "remote_dir": remote_dir,
            })
        _write_sha256sums(ev_dir)

    staged_names = [
        ("plan.xkg", "plan"),
        (CONV_ELF_NAME, "conv_elf"),
        (DEMO_ELF_NAME, "demo_elf"),
        ("a.bin", "input_padded"),
        ("v_y__w.bin", "const"),
    ]
    # ---- 复制主机证据 + 准备 stage ----
    try:
        evidence_sources = [
            os.path.join(out_dir, "host_summary.json"),
            os.path.join(out_dir, host["files"]["manifest"]),
            os.path.join(out_dir, host["files"]["preflight"]),
            os.path.join(out_dir, host["files"]["golden_json"]),
        ]
        for c in host["guard"]["checks"]:
            evidence_sources.append(os.path.join(out_dir, c["output_file"]))
        for src in evidence_sources:
            if os.path.isfile(src):
                shutil.copy2(src, os.path.join(ev_dir, os.path.basename(src)))
        shutil.copy2(os.path.join(out_dir, host["files"]["golden_f16"]),
                     os.path.join(ev_dir, "expected_y.f16.bin"))
        staged: Dict[str, Any] = {}
        for remote_name, key in staged_names:
            src = os.path.join(out_dir, host["files"][key])
            dst = os.path.join(stage, remote_name)
            shutil.copy2(src, dst)
            staged[remote_name] = {"bytes": os.path.getsize(dst), "sha256": sha256_file(dst)}
        run_sh_path = os.path.join(stage, "run.sh")
        _write_text(run_sh_path, build_run_script(remote_dir))
        staged["run.sh"] = {"bytes": os.path.getsize(run_sh_path),
                            "sha256": sha256_file(run_sh_path)}
        result["files"]["staged"] = staged
    except Exception as exc:
        fail("stage", "%s: %s" % (type(exc).__name__, exc))
        emit()
        return result

    rc, out = _run(["sh", "-n", run_sh_path], timeout=10)
    if rc != 0:
        fail("run_script_syntax", "sh -n failed (rc=%s): %s" % (rc, out.strip()))
        emit()
        return result

    # ---- 健康检查 (只读); 不通过则 blocked, 不写设备 ----
    h0 = device_health(adb_bin=adb_bin)
    result["health_before"] = h0
    _write_json(os.path.join(ev_dir, "health_before.json"), h0)
    if not h0["ok"]:
        result["blocked"] = True
        fail("health_before", "device blocked: " + "; ".join(h0.get("problems") or ["unknown"]))
        emit()
        return result

    cleanup_needed = False
    try:
        # ---- 在专用 remote 目录中创建唯一子目录 ----
        mkdir_cmd = ("if [ -e %s ]; then echo EXISTS; else mkdir -p %s && echo CREATED; fi"
                     % (shlex.quote(remote_dir), shlex.quote(remote_dir)))
        rc, out = _adb(adb_bin, "shell", mkdir_cmd, timeout=30)
        _write_text(os.path.join(ev_dir, "mkdir.txt"),
                    "# command: adb -s %s shell %s\n# exit: %d\n%s"
                    % (DEVICE, shlex.quote(mkdir_cmd), rc, out))
        result["steps"].append({"step": "mkdir_remote", "rc": rc, "output": out.strip()})
        if rc != 0 or "CREATED" not in out:
            fail("mkdir_remote", "rc=%s output=%r" % (rc, out.strip()))
        else:
            cleanup_needed = True
            push_ok = True
            for name in [n for n, _ in staged_names] + ["run.sh"]:
                local = os.path.join(stage, name)
                rc, out = _adb(adb_bin, "push", local, remote_dir + "/" + name, timeout=60)
                result["steps"].append({"step": "push:" + name, "rc": rc,
                                        "output": out.strip()[-400:]})
                if rc != 0 or not os.path.isfile(local):
                    push_ok = False
                    fail("push", "%s rc=%s output=%r" % (name, rc, out.strip()[-300:]))
                    break
            _write_text(os.path.join(ev_dir, "push.txt"),
                        "\n".join("%s rc=%s %s" % (s["step"], s["rc"], s["output"])
                                  for s in result["steps"] if s["step"].startswith("push:"))
                        + "\n")
            if push_ok:
                # ---- 唯一一次执行: su -c "sh run.sh" (内含 .devlock + sha 门 + timeout 30) ----
                run_cmd = 'su -c "sh %s/run.sh"' % remote_dir
                t_run = time.monotonic()
                rc, out = _adb(adb_bin, "shell", run_cmd, timeout=ADB_RUN_TIMEOUT_S)
                run_elapsed = round(time.monotonic() - t_run, 3)
                _write_text(os.path.join(ev_dir, "runner.txt"),
                            "# command: adb -s %s shell %s\n# adb_rc: %d\n# elapsed_s: %s\n%s"
                            % (DEVICE, shlex.quote(run_cmd), rc, run_elapsed, out))
                m = re.search(r"RUNNER_RC=(\d+)", out)
                runner_rc = int(m.group(1)) if m else None
                sha_m = re.search(r"RUNNER_SHA256=([0-9a-f]{64})", out)
                runner = {
                    "command": ["adb", "-s", DEVICE, "shell", run_cmd],
                    "adb_rc": rc, "runner_rc": runner_rc, "elapsed_s": run_elapsed,
                    "lock_acquired": "LOCK_ACQUIRED" in out,
                    "lock_busy": "DEVLOCK_BUSY" in out,
                    "expected_sha256": RUNNER_SHA256,
                    "sha256": sha_m.group(1) if sha_m else None,
                    "sha_verified": "RUNNER_SHA_VERIFIED=1" in out,
                    "sha_mismatch": "RUNNER_SHA_MISMATCH=1" in out,
                    "sha_missing": "RUNNER_SHA256=MISSING" in out,
                    "output": out,
                }
                result["runner"] = runner
                if "TIMEOUT after" in out:
                    fail("runner_timeout", "adb run timed out after %ss: %r"
                         % (ADB_RUN_TIMEOUT_S, out[-300:]))
                elif runner["lock_busy"]:
                    fail("lock_busy", "device lock busy for %ss: %r" % (LOCK_WAIT_S, out[-300:]))
                elif runner["sha_missing"] or runner_rc == 94:
                    fail("runner_sha_missing",
                         "device runner missing (rc=%s): %r" % (runner_rc, out[-300:]))
                elif runner["sha_mismatch"] or runner_rc == 95:
                    fail("runner_sha_mismatch",
                         "device runner sha mismatch got=%r expected=%s: %r"
                         % (runner["sha256"], RUNNER_SHA256, out[-300:]))
                elif runner_rc is None:
                    fail("runner_no_rc", "runner output lacks RUNNER_RC= (adb rc=%s): %r"
                         % (rc, out[-300:]))
                elif runner_rc != 0:
                    fail("runner_rc", "runner_rc=%d (adb rc=%s): %r" % (runner_rc, rc, out[-300:]))
                elif not runner["sha_verified"]:
                    fail("runner_sha_not_verified",
                         "RUNNER_SHA_VERIFIED=1 marker missing from runner output")
                elif not runner["lock_acquired"]:
                    fail("lock_not_acquired", "LOCK_ACQUIRED marker missing from runner output")
                else:
                    # ---- 拉回输出并与 golden 对比 ----
                    local_y = os.path.join(ev_dir, "y.bin")
                    rc, out = _adb(adb_bin, "pull", remote_dir + "/y.bin", local_y, timeout=60)
                    _write_text(os.path.join(ev_dir, "pull.txt"),
                                "# command: adb -s %s pull %s/y.bin %s\n# exit: %d\n%s"
                                % (DEVICE, remote_dir, local_y, rc, out))
                    if rc != 0 or not os.path.isfile(local_y):
                        fail("pull", "y.bin rc=%s output=%r" % (rc, out.strip()[-300:]))
                    else:
                        with open(local_y, "rb") as fh:
                            raw = fh.read()
                        result["output"] = {"file": "y.bin", "bytes": len(raw),
                                            "sha256": sha256_bytes(raw)}
                        if len(raw) >= OUTPUT_PAYLOAD_BYTES:
                            _write_bytes(os.path.join(ev_dir, "y_payload.f16.bin"),
                                         raw[:OUTPUT_PAYLOAD_BYTES])
                        with open(os.path.join(out_dir, host["files"]["golden_f16"]), "rb") as fh:
                            expected = fh.read()
                        ref_logical = np.load(os.path.join(out_dir, host["files"]["ref_logical"]))
                        ref_f16op = np.load(os.path.join(out_dir, host["files"]["ref_f16op"]))
                        cmp = evaluate_output(raw, expected, ref_logical, ref_f16op)
                        result["compare"] = cmp
                        _write_json(os.path.join(ev_dir, "compare.json"), cmp)
                        if not cmp["ok"]:
                            fail("numeric", cmp.get("error") or "output mismatch")

        # ---- 设备操作结束后一律检查健康与 boot_id/root 迁移 ----
        h1 = device_health(adb_bin=adb_bin)
        result["health_after"] = h1
        _write_json(os.path.join(ev_dir, "health_after.json"), h1)
        trans = _check_transition(h0, h1)
        result["transition"] = trans
        if not h1["ok"]:
            fail("health_after", "post-window health: " + "; ".join(h1.get("problems") or []))
        if trans:
            fail("health_transition", "; ".join(trans))
    except Exception as exc:
        fail("exception", "%s: %s" % (type(exc).__name__, exc))
    finally:
        if cleanup_needed:
            rc, out = _adb(adb_bin, "shell", "rm -rf %s" % shlex.quote(remote_dir), timeout=30)
            _write_text(os.path.join(ev_dir, "cleanup.txt"),
                        "# command: adb -s %s shell rm -rf %s\n# exit: %d\n%s"
                        % (DEVICE, remote_dir, rc, out))
            result["cleanup"] = {"remote_dir": remote_dir, "rc": rc, "output": out.strip()}
            if rc != 0 or "TIMEOUT after" in out:
                fail("cleanup", "rm -rf rc=%s output=%r" % (rc, out.strip()[-300:]))
        emit()
    return result


def print_device_result(result: Dict[str, Any]) -> None:
    print("== DEVICE SINGLE WINDOW (OC>64) ==")
    print("tag=%s remote=%s" % (result.get("tag"), result.get("remote_dir")))
    print("evidence: %s" % result.get("evidence_dir"))
    h0 = result.get("health_before") or {}
    print("health_before: ok=%s boot_id=%s uptime=%s id=%s"
          % (h0.get("ok"), h0.get("boot_id"), h0.get("uptime_s"), (h0.get("id") or "")[:80]))
    if result.get("runner"):
        r = result["runner"]
        print("runner: runner_rc=%s adb_rc=%s elapsed_s=%s lock_acquired=%s "
              "sha_verified=%s sha=%s"
              % (r.get("runner_rc"), r.get("adb_rc"), r.get("elapsed_s"),
                 r.get("lock_acquired"), r.get("sha_verified"), r.get("sha256")))
    if result.get("compare"):
        c = result["compare"]
        log = c.get("vs_f32_reference") or {}
        ref16 = c.get("vs_f16_operand_reference") or {}
        print("compare: ok=%s max_abs=%s limit=%s (f32 ref) | max_abs=%s limit=%s (f16-op ref) | max_ulp=%s"
              % (c.get("ok"), log.get("max_abs"), log.get("limit"),
                 ref16.get("max_abs"), ref16.get("limit"),
                 (c.get("ulp_vs_expected_f16") or {}).get("max")))
    if result.get("output"):
        o = result["output"]
        print("output: %s bytes=%s sha256=%s" % (o.get("file"), o.get("bytes"), o.get("sha256")))
    h1 = result.get("health_after") or {}
    if h1:
        print("health_after: ok=%s boot_id=%s uptime=%s id=%s"
              % (h1.get("ok"), h1.get("boot_id"), h1.get("uptime_s"), (h1.get("id") or "")[:80]))
    if result.get("cleanup"):
        cl = result["cleanup"]
        print("cleanup: rc=%s remote=%s" % (cl.get("rc"), cl.get("remote_dir")))
    if result.get("blocked"):
        print("DEVICE WINDOW BLOCKED: %s" % result.get("error"))
    elif result.get("ok"):
        print("SINGLE-WINDOW DEV VERIFY: PASS")
    else:
        print("SINGLE-WINDOW DEV VERIFY: FAIL (FROZEN, no retry): %s" % result.get("error"))
        for e in result.get("errors") or []:
            print("  error: %s" % e)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="P4 dev-verify: Route A stock GEMM OC>64 (M=4,K=256,N=128) "
                    "host compile + optional single device window")
    p.add_argument("--out-dir", default=DEFAULT_OUT_DIR,
                   help="ignored artifacts dir (default: artifacts/xmnpu/dev_verify_gemm_oc)")
    p.add_argument("--seed", type=int, default=SEED,
                   help="ONNX input/weight seed (default %d)" % SEED)
    p.add_argument("--artifacts-dir", default=None,
                   help="read-only artifacts/xmnpu dir (default: auto, worktree then main repo)")
    p.add_argument("--stock-kernels-dir", default=None,
                   help="read-only artifacts/mac-analysis/kernels dir (default: auto)")
    p.add_argument("--run-device", action="store_true",
                   help="执行唯一一次设备单窗 (需要 --confirm-window; 仅授权时使用)")
    p.add_argument("--confirm-window", action="store_true",
                   help="确认已获设备授权、当前无其他设备任务, 且接受单次/失败即停")
    p.add_argument("--timestamp", default=None,
                   help="设备/证据目录时间戳 YYYYMMDD_HHMMSS (默认当前本地时间)")
    p.add_argument("--adb", default="adb", help="adb 可执行文件 (测试可用 fake)")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    # 安全门: 未确认不发设备请求, 也不做任何主机写入.
    if args.run_device and not args.confirm_window:
        print("DEVICE WINDOW REFUSED: --run-device requires --confirm-window "
              "(no device touched, nothing built).")
        return 3
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    try:
        host = build_host(out_dir, seed=args.seed,
                          artifacts_dir=args.artifacts_dir,
                          stock_kernels_dir=args.stock_kernels_dir)
    except Exception as exc:
        print("HOST / OFFLINE PRECHECK: FAIL (%s: %s)" % (type(exc).__name__, exc))
        return 1
    print_host_summary(host)
    if not host["ok"]:
        return 1
    if not args.run_device:
        print("NOTE: default is host/offline only; device window not executed "
              "(pass --run-device --confirm-window to execute once).")
        return 0
    try:
        result = run_device_window(host, out_dir, timestamp=args.timestamp,
                                   adb_bin=args.adb)
    except Exception as exc:
        print("DEVICE WINDOW FAIL (setup): %s: %s" % (type(exc).__name__, exc))
        return 2
    print_device_result(result)
    if result.get("ok"):
        return 0
    if result.get("blocked"):
        return 4
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
