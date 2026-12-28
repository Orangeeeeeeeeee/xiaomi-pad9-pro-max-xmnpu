#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P4 dev-verify: static f16 MatMul -> stock 1x1 conv (single device window).

默认只做主机/离线验证, 不调用 adb:
  固定种子生成 ONNX MatMul(a[M,K] @ w[K,N], f32) -> 公开 API ``compile_model``
  (precision=f16, 默认 lowering) -> 导出 runtime bundle(plan/ELF/consts) ->
  生成物理 f16 输入与 golden 期望输出 -> guard ``plan/elf/host`` 静态预检 ->
  打印 sha256/尺寸, 并将汇总写入 ``<out-dir>/host_summary.json``.

只有同时显式给出 ``--run-device --confirm-window`` 才执行一次最小设备单窗:
  先要求主机/guard 全部 PASS; 然后只读健康检查(adb 在线 / ``su -c id`` 为 root /
  boot_id 等于 ``EXPECTED_BOOT_ID``); 在 ``/data/local/tmp/fsr4_npu/xmnpu/`` 下
  新建唯一目录, push plan/ELF/输入/权重/run.sh; 用 ``su -c "sh run.sh"`` 执行:
  ``exec 0< .devlock`` + 有界 ``flock -n -x 0`` 等待(最多 LOCK_WAIT_S 秒) +
  ``timeout 30`` 包裹 runner; 只运行一次、不重试; 拉回 y.bin 与 golden 对比;
  再次做健康检查与 boot_id/uptime/root 迁移检查; 无论成败都删除本次设备目录;
  失败写 ``FROZEN.json`` (blocked 写 ``BLOCKED.json``) 并停止, 供离线分析。

不写入系统分区/属性, 不重启, 不 git push; 设备侧只写本次唯一 remote 目录.

退出码:
  0  默认主机预检 PASS (未触设备) / 单窗真机 PASS
  1  主机生成/编译/guard 预检失败
  2  设备单窗执行/数值/清理失败 (FROZEN, 不重试)
  3  参数/确认/安全门拒绝 (未触设备)
  4  设备不可用 / root 未恢复 / boot_id 不符 (blocked, 仅只读健康检查)

参考:
  notes/xmnpu-p2-gemm-shapes.md §5 (stock conv 判据与数值容差)
  notes/xmnpu-host-only-device-verify-audit.md §10 (优先方案 1 单窗模板)
  tools/xmnpu_p2_tma_probe_a_run.py (单窗/持锁/清理样式)
  tools/test_xmnpu_gemm_chunking.py (显式 fp64 参考与 ATOL/RTOL=2e-2)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

# ---- 固定模型/种子/容差 (Q21 §10 优先方案 1: 最小静态 f16 MatMul) ----
SEED = 20261228
M, K, N = 4, 64, 32
ATOL = 2e-2
RTOL = 2e-2
CONV_ELF_NAME = "convSplitHW.elf"          # plan 中的 ELF token/文件名
STOCK_ELF_SOURCE_NAME = "conv_16x16_c16_oc16_3x3_f16.elf"  # artifacts/xmnpu/conv_raw 下的源 ELF
DEFAULT_OUT_DIR = os.path.join(ROOT, "artifacts", "xmnpu", "dev_verify_gemm_conv")

# ---- 设备与安全常量 (与现有 xmnpu 设备脚本一致) ----
DEVICE = "192.168.233.158:5555"
DEV_ROOT = "/data/local/tmp/fsr4_npu"
DEV_LOCK = DEV_ROOT + "/.devlock"
RUNNER_DIR = DEV_ROOT + "/xmnpu"
RUNNER_BIN = RUNNER_DIR + "/xmnpu_kgraph_run"
LIB_PATH = DEV_ROOT + ":/vendor/lib64:/system/lib64"
EXPECTED_BOOT_ID = "26dedf3e-08ea-45fa-84f7-a615a0c1101a"
TIMEOUT_S = 30          # run.sh 内 ``timeout 30`` 包裹 runner
LOCK_WAIT_S = 30        # run.sh 内有界等待 .devlock 的最大秒数
# adb 侧超时须大于 等待锁 + runner timeout, 避免宿主先放弃而设备仍在跑
ADB_RUN_TIMEOUT_S = LOCK_WAIT_S + TIMEOUT_S + 30  # 90s
REMOTE_DIR_RE = re.compile(r"^/data/local/tmp/fsr4_npu/xmnpu/dev_verify_gemm_conv_\d{8}_\d{6}$")
TIMESTAMP_RE = re.compile(r"^\d{8}_\d{6}$")

# 输出与期望文件的固定规模 (f16)
INPUT_PAYLOAD_BYTES = M * K * 2     # 512
INPUT_BUFFER_BYTES = INPUT_PAYLOAD_BYTES + 4096  # plan 图编译器默认的 4096B headroom
OUTPUT_PAYLOAD_BYTES = M * N * 2    # 256
OUTPUT_BUFFER_BYTES = OUTPUT_PAYLOAD_BYTES + 4096
CONST_PAYLOAD_BYTES = K * N * 2     # 4096
CONST_BUFFER_BYTES = CONST_PAYLOAD_BYTES + 4096  # 8192


class HostCheckError(RuntimeError):
    """主机生成/编译/预检阶段的硬错误。"""


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------
def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime())


def _write_json(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    os.replace(tmp, path)


def _write_text(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)


def _write_bytes(path: str, data: bytes) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(data)


def _rel(path: str, base: str) -> str:
    return os.path.relpath(os.path.abspath(path), os.path.abspath(base))


def _run(cmd: List[str], timeout: float = 30, cwd: Optional[str] = None,
         env: Optional[Dict[str, str]] = None) -> Tuple[int, str]:
    """运行子进程并把 stdout/stderr 合并为文本; 超时/缺失返回非零 rc."""
    try:
        cp = subprocess.run(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, timeout=timeout)
    except FileNotFoundError as exc:
        return 127, "[NOT FOUND] %s\n" % exc
    except subprocess.TimeoutExpired as exc:
        raw = exc.stdout or b""
        if isinstance(raw, str):
            raw = raw.encode("utf-8", "replace")
        return 124, raw.decode("utf-8", "replace") + "\n[TIMEOUT after %.1fs]\n" % timeout
    except OSError as exc:
        return 126, "[OSERROR] %s\n" % exc
    return cp.returncode, (cp.stdout or b"").decode("utf-8", "replace")


def _fresh_dir(out_dir: str, name: str) -> str:
    """清空并重建 out_dir 下受控的子目录 (不会碰 evidence_* 目录)."""
    base = os.path.abspath(out_dir)
    path = os.path.abspath(os.path.join(base, name))
    if os.path.commonpath([base, path]) != base or path == base:
        raise ValueError("refusing to clean path outside out_dir: %r" % path)
    if os.path.exists(path):
        shutil.rmtree(path)
    os.makedirs(path)
    return path


# ---------------------------------------------------------------------------
# 只读夹具定位 (worktree 内没有 artifacts 时回退到主仓只读路径)
# ---------------------------------------------------------------------------
def _git_main_root() -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", ROOT, "rev-parse", "--git-common-dir"],
            stderr=subprocess.DEVNULL)
        common = out.decode("utf-8", "replace").strip()
        common = os.path.abspath(os.path.join(ROOT, common))
        return os.path.dirname(common)
    except Exception:
        return ROOT


def resolve_fixtures(artifacts_dir: Optional[str] = None,
                     stock_kernels_dir: Optional[str] = None) -> Tuple[str, str]:
    """返回 (只读 artifacts/xmnpu 目录, 只读 stock kernels 目录)."""
    main_root = _git_main_root()
    if artifacts_dir is None:
        for cand in (os.path.join(ROOT, "artifacts", "xmnpu"),
                     os.path.join(main_root, "artifacts", "xmnpu")):
            if os.path.isfile(os.path.join(cand, "conv_raw", STOCK_ELF_SOURCE_NAME)):
                artifacts_dir = cand
                break
    if artifacts_dir is None:
        raise FileNotFoundError(
            "cannot find artifacts/xmnpu/conv_raw/%s under worktree or main repo; "
            "pass --artifacts-dir (read-only)" % STOCK_ELF_SOURCE_NAME)
    artifacts_dir = os.path.abspath(artifacts_dir)
    elf_path = os.path.join(artifacts_dir, "conv_raw", STOCK_ELF_SOURCE_NAME)
    if not os.path.isfile(elf_path):
        raise FileNotFoundError("stock conv ELF missing: %s" % elf_path)
    if stock_kernels_dir is None:
        for cand in (os.path.join(ROOT, "artifacts", "mac-analysis", "kernels"),
                     os.path.join(main_root, "artifacts", "mac-analysis", "kernels")):
            if os.path.isdir(cand):
                stock_kernels_dir = cand
                break
    if stock_kernels_dir is None:
        # 允许目录缺失; 本图只依赖 convSplitHW.elf, 由 artifacts_dir 解析.
        stock_kernels_dir = os.path.join(main_root, "artifacts", "mac-analysis", "kernels")
    return artifacts_dir, os.path.abspath(stock_kernels_dir)


# ---------------------------------------------------------------------------
# 模型 / golden
# ---------------------------------------------------------------------------
def generate_model(out_dir: str, seed: int = SEED) -> Dict[str, Any]:
    """生成固定种子的静态 MatMul ONNX 与 f32 输入/权重."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    model_dir = _fresh_dir(out_dir, "model")
    rng = np.random.default_rng(int(seed))
    a = rng.standard_normal((M, K)).astype(np.float32)
    w = (rng.standard_normal((K, N)) / math.sqrt(float(K))).astype(np.float32)

    a_vi = helper.make_tensor_value_info("a", TensorProto.FLOAT, [M, K])
    y_vi = helper.make_tensor_value_info("y", TensorProto.FLOAT, [M, N])
    w_init = numpy_helper.from_array(w, name="w")
    node = helper.make_node("MatMul", ["a", "w"], ["y"], name="matmul_0")
    graph = helper.make_graph([node], "xmnpu_dev_verify_gemm_conv", [a_vi], [y_vi],
                              initializer=[w_init])
    model = helper.make_model(graph, producer_name="xmnpu_dev_verify_gemm_conv",
                              opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)

    model_path = os.path.join(model_dir, "gemm_m4k64n32.onnx")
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


def reference_matmul(a: Any, w: Any) -> np.ndarray:
    """独立显式循环参考: k 升序 fp64 累加, 结果转 f32 (不使用 numpy.matmul)."""
    af = np.asarray(a, dtype=np.float64)
    wf = np.asarray(w, dtype=np.float64)
    m, k = af.shape
    k2, n = wf.shape
    if k != k2:
        raise ValueError("reference_matmul: shape mismatch %r @ %r" % (af.shape, wf.shape))
    y = np.zeros((m, n), dtype=np.float64)
    for mi in range(m):
        for ni in range(n):
            acc = 0.0
            for ki in range(k):
                acc += float(af[mi, ki]) * float(wf[ki, ni])
            y[mi, ni] = acc
    return y.astype(np.float32)


def build_golden(out_dir: str, model: Dict[str, Any], seed: int = SEED) -> Dict[str, Any]:
    """生成物理 f16 输入与期望输出, 并写 golden.json."""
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
        "schema": "xmnpu.dev_verify_gemm_conv.golden.v1",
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
            "f16_operand_sha256": sha256_bytes(np.asarray(w.astype(np.float16), dtype="<f2").tobytes()),
        },
        "expected": {
            "name": "y", "logical_shape": [M, N], "runtime_dtype": "float16",
            "file": _rel(expected_path, out_dir), "payload_bytes": len(expected_bytes),
            "sha256": sha256_bytes(expected_bytes),
            "max_abs_f32_to_f16_round": exp_round_err,
            "max_abs": float(np.max(np.abs(expected16.astype(np.float32)))),
        },
        "reference": {
            "semantics": "explicit fp64 accumulation over k ascending, rounded to f32; "
                          "operands are the f32 model inputs",
            "logical_f32": {"file": _rel(ref_logical_path, out_dir),
                            "sha256": sha256_file(ref_logical_path)},
            "f16_operand_f32": {"file": _rel(ref_f16op_path, out_dir),
                                "sha256": sha256_file(ref_f16op_path)},
            "max_abs_between_f32_and_f16_operand_refs": float(np.max(np.abs(ref_logical - ref_f16op))),
            "cross_check_np_matmul_fp64_max_abs": cross_diff,
            "cross_check_ok": cross_ok,
        },
        "tolerance": {
            "atol": ATOL, "rtol": RTOL,
            "criterion": "max_abs <= atol + rtol * max(abs(ref))",
            "note": "numerical sanity gate per notes/xmnpu-p2-gemm-shapes.md §5; "
                    "not a ULP-bound acceptance claim",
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
# 主机编译 / stock conv 路径检查 / bundle / guard
# ---------------------------------------------------------------------------
def compile_host(out_dir: str, model_path: str) -> Tuple[Any, str, str, str]:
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


def inspect_stock_path(res: Any, plan_text: str) -> Dict[str, Any]:
    """证明 lowering 走了 stock 1x1 conv (非 convgen/非分块/单节点)."""
    legacy = res.legacy_ir if isinstance(getattr(res, "legacy_ir", None), dict) else {}
    nodes = legacy.get("nodes") if isinstance(legacy.get("nodes"), list) else []
    convs = [n for n in nodes if isinstance(n, dict) and n.get("op") == "conv"]
    stats = res.lowering_stats if isinstance(getattr(res, "lowering_stats", None), dict) else {}
    lines = [ln.strip() for ln in plan_text.splitlines()]
    pnodes = [ln for ln in lines if ln.startswith("node ")]
    pedges = [ln for ln in lines if ln.startswith("edge ")]
    checks: Dict[str, bool] = {
        "single_conv_node": len(convs) == 1,
        "conv_shape_H_W_C_OC": False,
        "conv_weight_present": False,
        "stock_stats_conv_stock_1": int(stats.get("conv_stock", 0) or 0) == 1,
        "no_convgen": int(stats.get("conv_convgen", 0) or 0) == 0,
        "no_row_split": int(stats.get("conv_row_split", 0) or 0) == 0,
        "gemm_fused_conv": int(stats.get("gemm_fused_conv", 0) or 0) == 1,
        "single_plan_node": len(pnodes) == 1,
        "plan_uses_stock_elf": len(pnodes) == 1 and "convSplitHW.elf" in pnodes[0],
        "plan_node_binds_io": (len(pnodes) == 1
                               and all(tok in pnodes[0] for tok in ("in_a", "v_y__w", "v_y"))),
        "no_plan_edges": len(pedges) == 0,
    }
    conv_info: Dict[str, Any] = {}
    if len(convs) == 1:
        c = convs[0]
        checks["conv_shape_H_W_C_OC"] = (c.get("H") == M and c.get("W") == 1
                                         and c.get("C") == K and c.get("OC") == N)
        checks["conv_weight_present"] = bool(c.get("w_hex"))
        conv_info = {
            "op": c.get("op"), "H": c.get("H"), "W": c.get("W"),
            "C": c.get("C"), "OC": c.get("OC"),
            "w_hex_chars": len(c.get("w_hex") or ""),
        }
    return {
        "ok": all(checks.values()),
        "checks": checks,
        "conv_nodes": len(convs),
        "conv": conv_info,
        "lowering_stats": dict(stats),
        "plan_nodes": len(pnodes),
        "plan_node_line": pnodes[0] if pnodes else "",
        "plan_edges": len(pedges),
    }


def export_bundle(out_dir: str, res: Any, artifacts_dir: str,
                  stock_kernels_dir: str) -> Dict[str, Any]:
    """导出 runtime bundle 并检查 manifest 契约."""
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
    elf = resolved[0] if len(resolved) == 1 else {}

    plan_path = os.path.join(bundle_dir, "plan.xkg")
    elf_path = os.path.join(bundle_dir, "elfs", str(elf.get("file", "")))
    const_path = os.path.join(bundle_dir, str(const.get("file", "")))
    plan_exists = os.path.isfile(plan_path)
    elf_exists = os.path.isfile(elf_path)
    const_exists = os.path.isfile(const_path)

    guard = man.get("guard") or {}
    checks = {
        "manifest_ok": bool(man.get("ok")),
        "issues_empty": not (man.get("issues") or []),
        "manifest_guard_ok": bool(guard.get("ok")),
        "plan_present": plan_exists,
        "plan_sha_matches_manifest": (plan_exists and man.get("plan", {}).get("sha256") == sha256_file(plan_path)),
        "plan_bytes_match_manifest": (plan_exists and man.get("plan", {}).get("bytes") == os.path.getsize(plan_path)),
        "inputs_one_fixed": (len(inputs) == 1 and inp.get("name") == "a"
                             and inp.get("buffer") == "in_a" and inp.get("dtype") == "f16"
                             and inp.get("dtype_in") == "f32"
                             and inp.get("logical_shape") == [M, K]
                             and inp.get("physical_shape") == [M, K]
                             and inp.get("payload_bytes") == INPUT_PAYLOAD_BYTES
                             and inp.get("buffer_size") == INPUT_BUFFER_BYTES),
        "outputs_one_fixed": (len(outputs) == 1 and out.get("name") == "y"
                              and out.get("buffer") == "v_y" and out.get("dtype") == "f16"
                              and out.get("logical_shape") == [M, N]
                              and out.get("physical_shape") == [M, N]
                              and out.get("payload_bytes") == OUTPUT_PAYLOAD_BYTES
                              and out.get("buffer_size") == OUTPUT_BUFFER_BYTES),
        "consts_one_fixed": (len(consts) == 1 and const.get("buffer") == "v_y__w"
                             and const.get("payload_bytes") == CONST_PAYLOAD_BYTES
                             and const.get("padded_bytes") == CONST_BUFFER_BYTES
                             and const.get("buffer_size") == CONST_BUFFER_BYTES
                             and const_exists
                             and const.get("sha256") == sha256_file(const_path)),
        "elfs_one_resolved": (len(resolved) == 1 and elf.get("file") == CONV_ELF_NAME
                              and elf.get("token") == CONV_ELF_NAME and elf_exists
                              and elf.get("sha256") == sha256_file(elf_path)),
        "elfs_no_missing_or_errors": (not elfs.get("missing") and not elfs.get("errors")),
    }
    return {
        "ok": all(checks.values()),
        "checks": checks,
        "dir": bundle_dir,
        "manifest": man,
        "inputs": inputs,
        "outputs": outputs,
        "consts": consts,
        "elf": elf,
        "paths": {"plan": plan_path, "elf": elf_path, "const": const_path,
                  "manifest": os.path.join(bundle_dir, "manifest.json"),
                  "preflight": os.path.join(bundle_dir, "preflight.json")},
    }


def run_guard_checks(out_dir: str, bundle_dir: str) -> Dict[str, Any]:
    """显式运行 guard plan/elf/host 并保存原始输出."""
    guard_dir = _fresh_dir(out_dir, "guard")
    guard_py = os.path.join(HERE, "xmnpu_guard.py")
    plan_path = os.path.join(bundle_dir, "plan.xkg")
    elf_dir = os.path.join(bundle_dir, "elfs")
    elf_path = os.path.join(elf_dir, CONV_ELF_NAME)
    specs = [
        ("plan", [guard_py, "plan", "--summary", "--elf-root", elf_dir,
                  "--template-policy", plan_path], "plan"),
        ("elf", [guard_py, "elf", "--summary", "--template-policy", elf_path], "elf"),
        ("host", [guard_py, "host", "--summary", "--elf-root", elf_dir,
                  plan_path, elf_path], "host"),
    ]
    checks: List[Dict[str, Any]] = []
    for name, argv, kind in specs:
        cmd = [sys.executable] + argv
        rc, out = _run(cmd, timeout=120)
        out_path = os.path.join(guard_dir, "guard_%s.txt" % name)
        _write_text(out_path, "# command: %s\n# exit: %d\n%s"
                    % (shlex.join(cmd), rc, out))
        if kind == "host":
            ok = (rc == 0 and "-> PASS" in out
                  and bool(re.search(r"HOST TOTAL: \d+ targets, 0 violation\(s\)", out)))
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
    stock = inspect_stock_path(res, plan_text)
    bundle = export_bundle(out_dir, res, artifacts_dir, stock_kernels_dir)

    # ---- 输入 padded 到 plan buffer 大小 (与 e2e stage_device_artifacts 一致) ----
    inp = bundle["inputs"][0]
    payload = golden["_arrays"]["a_payload"]
    if len(payload) != inp["payload_bytes"]:
        raise HostCheckError("input payload %d != manifest payload_bytes %s"
                             % (len(payload), inp["payload_bytes"]))
    padded = payload + b"\x00" * (inp["buffer_size"] - len(payload))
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
        "elf": _rel(bundle["paths"]["elf"], out_dir),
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
    hashes: Dict[str, str] = {}
    sizes: Dict[str, int] = {}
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
        "bundle": bool(bundle["ok"]),
        "guard": bool(guard["ok"]),
        "plan_matches_compile": bool(plan_matches_compile),
        "input_padded_size": len(padded) == INPUT_BUFFER_BYTES,
        "input_padded_content": padded[:INPUT_PAYLOAD_BYTES] == payload,
        "fixed_sizes": (sizes.get("plan") is not None
                        and hashes.get("elf") == bundle["elf"].get("sha256")
                        and hashes.get("const") == bundle["consts"][0].get("sha256")
                        and sizes.get("input_padded") == INPUT_BUFFER_BYTES
                        and sizes.get("golden_f16") == OUTPUT_PAYLOAD_BYTES
                        and sizes.get("input_payload") == INPUT_PAYLOAD_BYTES),
    }
    host: Dict[str, Any] = {
        "schema": "xmnpu.dev_verify_gemm_conv.host.v1",
        "tool": "xmnpu_dev_verify_gemm_conv.py",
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
            "conv_elf_source": bundle["elf"].get("source"),
            "conv_elf_sha256": bundle["elf"].get("sha256"),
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
        },
        "stock_conv": stock,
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
            "elf": bundle["elf"],
            "const": bundle["consts"][0],
            "input": bundle["inputs"][0],
            "output": bundle["outputs"][0],
            "plan_sha_matches_bundle_plan_file": (sha256_file(bundle["paths"]["plan"])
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
    print("model : %s bytes=%s sha256=%s"
          % (files["model"], sizes["model"], hashes["model"]))
    print("plan  : %s bytes=%s sha256=%s"
          % (files["plan"], sizes["plan"], hashes["plan"]))
    print("elf   : %s bytes=%s sha256=%s"
          % (files["elf"], sizes["elf"], hashes["elf"]))
    print("input : %s bytes=%s payload=%s sha256=%s"
          % (files["input_padded"], sizes["input_padded"], INPUT_PAYLOAD_BYTES,
             hashes["input_padded"]))
    print("const : %s bytes=%s payload=%s sha256=%s"
          % (files["const"], sizes["const"], CONST_PAYLOAD_BYTES, hashes["const"]))
    print("golden: %s bytes=%s sha256=%s"
          % (files["golden_f16"], sizes["golden_f16"], hashes["golden_f16"]))
    sc = host["stock_conv"]
    st = sc.get("lowering_stats") or {}
    print("stock_conv: ok=%s conv_nodes=%s plan_nodes=%s stats=%s"
          % (sc["ok"], sc["conv_nodes"], sc["plan_nodes"],
             {k: st.get(k) for k in ("conv_stock", "conv_convgen", "conv_row_split",
                                     "gemm_fused_conv", "output_rank_2")}))
    for c in host["guard"]["checks"]:
        print("guard %-4s: %s rc=%s waived=%s -> %s"
              % (c["name"], "PASS" if c["ok"] else "FAIL", c["exit"],
                 c["waived"], c["output_file"]))
    failed = [k for k, v in host["checks"].items() if not v]
    print("HOST / OFFLINE PRECHECK: %s%s"
          % ("PASS" if host["ok"] else "FAIL",
             "" if host["ok"] else " (failed checks: %s)" % ", ".join(failed)))
    print("host_summary: %s" % os.path.join(host["out_dir"], host["summary_file"]))


# ---------------------------------------------------------------------------
# 设备辅助
# ---------------------------------------------------------------------------
def _adb(adb_bin: str, *args: str, timeout: float = 30) -> Tuple[int, str]:
    return _run([adb_bin, "-s", DEVICE] + list(args), timeout=timeout)


def device_health(adb_bin: str = "adb", expected_boot_id: str = EXPECTED_BOOT_ID,
                  timeout: float = 15) -> Dict[str, Any]:
    """只读健康检查: adb 在线 / boot_id / uptime / su -c id 为 root."""
    problems: List[str] = []
    rc, devs = _run([adb_bin, "devices"], timeout=timeout)
    online = False
    if rc != 0:
        problems.append("adb devices failed (rc=%s): %s" % (rc, devs.strip()[:300]))
    else:
        for line in devs.splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0] == DEVICE and parts[1] == "device":
                online = True
                break
        if not online:
            problems.append("adb device %s not online in 'adb devices'" % DEVICE)
    info: Dict[str, Any] = {
        "device": DEVICE, "online": online, "boot_id": None, "uptime": None,
        "id": None, "expected_boot_id": expected_boot_id, "problems": problems,
        "adb_devices_output": devs.strip(),
    }
    if not online:
        info["ok"] = False
        return info
    rc, out = _adb(adb_bin, "shell", "cat /proc/sys/kernel/random/boot_id", timeout=timeout)
    boot = out.strip().splitlines()[-1].strip() if out.strip() else ""
    info["boot_id"] = boot or None
    if rc != 0 or not boot:
        problems.append("cannot read boot_id (rc=%s): %s" % (rc, out.strip()[:200]))
    elif boot != expected_boot_id:
        problems.append("boot_id %r != expected %r" % (boot, expected_boot_id))
    rc, out = _adb(adb_bin, "shell", "cat /proc/uptime", timeout=timeout)
    raw_up = out.strip()
    up_val = None
    if rc == 0 and raw_up:
        try:
            up_val = float(raw_up.split()[0])
            info["uptime"] = raw_up
        except Exception:
            problems.append("unparseable /proc/uptime: %r" % raw_up[:120])
    else:
        problems.append("cannot read /proc/uptime (rc=%s): %r" % (rc, raw_up[:120]))
    info["uptime_s"] = up_val
    rc, out = _adb(adb_bin, "shell", "su -c id", timeout=timeout)
    id_txt = out.strip()
    info["id"] = id_txt or None
    if rc != 0 or "uid=0" not in id_txt:
        problems.append("root not available: 'su -c id' rc=%s output=%r" % (rc, id_txt[:200]))
    info["ok"] = not problems
    return info


def _check_transition(h0: Dict[str, Any], h1: Dict[str, Any],
                      expected_boot_id: str = EXPECTED_BOOT_ID) -> List[str]:
    problems: List[str] = []
    if h0.get("boot_id") != h1.get("boot_id"):
        problems.append("boot_id changed: %r -> %r" % (h0.get("boot_id"), h1.get("boot_id")))
    elif h1.get("boot_id") != expected_boot_id:
        problems.append("boot_id %r != expected %r" % (h1.get("boot_id"), expected_boot_id))
    try:
        up0 = float(str(h0.get("uptime", "")).split()[0]) if h0.get("uptime") else None
        up1 = float(str(h1.get("uptime", "")).split()[0]) if h1.get("uptime") else None
        if up0 is None or up1 is None:
            problems.append("uptime missing before/after")
        elif up1 + 0.5 < up0:
            problems.append("uptime went backwards: %s -> %s" % (up0, up1))
    except Exception as exc:
        problems.append("uptime parse error: %s" % exc)
    if "uid=0" not in (h1.get("id") or ""):
        problems.append("root lost after window: 'su -c id'=%r" % (h1.get("id") or ""))
    if not h1.get("ok"):
        problems.append("post-window health not ok: %s" % "; ".join(h1.get("problems") or []))
    return problems


# ---------------------------------------------------------------------------
# 输出对比
# ---------------------------------------------------------------------------
def _compare_arrays(got: np.ndarray, ref: np.ndarray, atol: float, rtol: float) -> Dict[str, Any]:
    d = np.abs(np.asarray(got, dtype=np.float64) - np.asarray(ref, dtype=np.float64))
    finite = bool(np.isfinite(d).all())
    limit = float(atol) + float(rtol) * float(np.max(np.abs(np.asarray(ref, dtype=np.float64))))
    if finite:
        max_abs = float(d.max())
        mean_abs = float(d.mean())
        ok = max_abs <= limit
    else:
        max_abs = None
        mean_abs = None
        ok = False
    return {"max_abs": max_abs, "mean_abs": mean_abs, "limit": limit,
            "criterion": "max_abs <= atol + rtol * max(abs(ref))",
            "atol": atol, "rtol": rtol, "finite": finite, "ok": bool(ok and finite)}


def _f16_ordered(x: Any) -> np.ndarray:
    u = np.asarray(x, dtype="<f2").view("<u2").astype(np.int32)
    sign = (u & 0x8000) != 0
    mag = u & 0x7FFF
    return np.where(sign, -mag, mag)


def evaluate_output(raw: bytes, expected_f16: bytes, ref_logical: Any,
                    ref_f16op: Any, atol: float = ATOL, rtol: float = RTOL) -> Dict[str, Any]:
    """按 notes §5 判据对比设备输出 (y.bin 前 256B) 与 golden."""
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
    """生成设备端 run.sh: 持 .devlock + 有界等待 + timeout 30 + 单次 runner."""
    if not REMOTE_DIR_RE.match(remote_dir):
        raise ValueError("unsafe remote dir: %r" % remote_dir)
    return "\n".join([
        "#!/system/bin/sh",
        "# generated by tools/xmnpu_dev_verify_gemm_conv.py -- single window",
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
        "export LD_LIBRARY_PATH=%s" % LIB_PATH,
        ("timeout %d ../xmnpu_kgraph_run --plan plan.xkg --elf-dir . "
         "--in-file in_a:a.bin --in-file v_y__w:v_y__w.bin --out-file v_y:y.bin")
        % TIMEOUT_S,
        "rc=$?",
        "echo RUNNER_RC=$rc",
        "exit $rc",
        "",
    ])


def _write_sha256sums(root: str) -> None:
    lines: List[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        filenames.sort()
        for fn in filenames:
            p = os.path.join(dirpath, fn)
            rel = os.path.relpath(p, root)
            if rel == "sha256sums.txt":
                continue
            lines.append("%s  %s" % (sha256_file(p), rel))
    with open(os.path.join(root, "sha256sums.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def run_device_window(host: Dict[str, Any], out_dir: str,
                      timestamp: Optional[str] = None, adb_bin: str = "adb") -> Dict[str, Any]:
    """执行唯一一次设备单窗; 不重试, 失败写 FROZEN, 设备不可用写 BLOCKED."""
    if not host.get("ok"):
        raise RuntimeError("host/guard precheck is not PASS; refusing device window")
    out_dir = os.path.abspath(out_dir)
    if timestamp is None:
        timestamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    if not TIMESTAMP_RE.match(timestamp):
        raise ValueError("--timestamp must be YYYYMMDD_HHMMSS, got %r" % timestamp)
    tag = "dev_verify_gemm_conv_" + timestamp
    remote_dir = RUNNER_DIR + "/" + tag
    if not REMOTE_DIR_RE.match(remote_dir):
        raise ValueError("unsafe remote dir: %r" % remote_dir)
    ev_dir = os.path.join(out_dir, "evidence_" + tag)
    if os.path.exists(ev_dir):
        raise RuntimeError("evidence dir already exists: %s (refusing to overwrite)" % ev_dir)
    os.makedirs(ev_dir)
    t0 = time.monotonic()

    result: Dict[str, Any] = {
        "schema": "xmnpu.dev_verify_gemm_conv.device.v1",
        "tool": "xmnpu_dev_verify_gemm_conv.py",
        "tag": tag,
        "device": DEVICE,
        "remote_dir": remote_dir,
        "runner": RUNNER_BIN,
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
        for remote_name, key in (("plan.xkg", "plan"), ("convSplitHW.elf", "elf"),
                                 ("a.bin", "input_padded"), ("v_y__w.bin", "const")):
            src = os.path.join(out_dir, host["files"][key])
            dst = os.path.join(stage, remote_name)
            shutil.copy2(src, dst)
            staged[remote_name] = {"bytes": os.path.getsize(dst), "sha256": sha256_file(dst)}
        run_sh_path = os.path.join(stage, "run.sh")
        _write_text(run_sh_path, build_run_script(remote_dir))
        staged["run.sh"] = {"bytes": os.path.getsize(run_sh_path), "sha256": sha256_file(run_sh_path)}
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
            for name in ("plan.xkg", "convSplitHW.elf", "a.bin", "v_y__w.bin", "run.sh"):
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
                # ---- 唯一一次执行: su -c "sh run.sh" (内含 .devlock + timeout 30) ----
                run_cmd = 'su -c "sh %s/run.sh"' % remote_dir
                t_run = time.monotonic()
                rc, out = _adb(adb_bin, "shell", run_cmd, timeout=ADB_RUN_TIMEOUT_S)
                run_elapsed = round(time.monotonic() - t_run, 3)
                _write_text(os.path.join(ev_dir, "runner.txt"),
                            "# command: adb -s %s shell %s\n# adb_rc: %d\n# elapsed_s: %s\n%s"
                            % (DEVICE, shlex.quote(run_cmd), rc, run_elapsed, out))
                m = re.search(r"RUNNER_RC=(\d+)", out)
                runner_rc = int(m.group(1)) if m else None
                runner = {
                    "command": ["adb", "-s", DEVICE, "shell", run_cmd],
                    "adb_rc": rc, "runner_rc": runner_rc, "elapsed_s": run_elapsed,
                    "lock_acquired": "LOCK_ACQUIRED" in out,
                    "lock_busy": "DEVLOCK_BUSY" in out,
                    "output": out,
                }
                result["runner"] = runner
                if "TIMEOUT after" in out:
                    fail("runner_timeout", "adb run timed out after %ss: %r"
                         % (ADB_RUN_TIMEOUT_S, out[-300:]))
                elif runner["lock_busy"]:
                    fail("lock_busy", "device lock busy for %ss: %r" % (LOCK_WAIT_S, out[-300:]))
                elif runner_rc is None:
                    fail("runner_no_rc", "runner output lacks RUNNER_RC= (adb rc=%s): %r"
                         % (rc, out[-300:]))
                elif runner_rc != 0:
                    fail("runner_rc", "runner_rc=%d (adb rc=%s): %r" % (runner_rc, rc, out[-300:]))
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
    print("== DEVICE SINGLE WINDOW ==")
    print("tag=%s remote=%s" % (result.get("tag"), result.get("remote_dir")))
    print("evidence: %s" % result.get("evidence_dir"))
    h0 = result.get("health_before") or {}
    print("health_before: ok=%s boot_id=%s uptime=%s id=%s"
          % (h0.get("ok"), h0.get("boot_id"), h0.get("uptime_s"), (h0.get("id") or "")[:80]))
    if result.get("runner"):
        r = result["runner"]
        print("runner: runner_rc=%s adb_rc=%s elapsed_s=%s lock_acquired=%s"
              % (r.get("runner_rc"), r.get("adb_rc"), r.get("elapsed_s"), r.get("lock_acquired")))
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
        description="P4 dev-verify: static f16 MatMul -> stock 1x1 conv host compile + optional single device window")
    p.add_argument("--out-dir", default=DEFAULT_OUT_DIR,
                   help="ignored artifacts dir (default: artifacts/xmnpu/dev_verify_gemm_conv)")
    p.add_argument("--seed", type=int, default=SEED, help="ONNX input/weight seed (default %d)" % SEED)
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
        result = run_device_window(host, out_dir, timestamp=args.timestamp, adb_bin=args.adb)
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
