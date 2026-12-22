#!/usr/bin/env python3
"""Tile IR v1/v2 / GC `tile_pointwise` 节点测试（kc-elem task-48 / task-56）.

用法：
  tools/mlvenv/bin/python tools/test_xmnpu_tileir_ops.py --local-only   # 仅本地（默认）
  tools/mlvenv/bin/python tools/test_xmnpu_tileir_ops.py                # 默认仅本地
  tools/mlvenv/bin/python tools/test_xmnpu_tileir_ops.py --device       # 本地 + 真机
  tools/mlvenv/bin/python tools/test_xmnpu_tileir_ops.py --device-only  # 仅真机
  tools/mlvenv/bin/python tools/test_xmnpu_tileir_ops.py --device-only --include-v2b [--only NAME]  # v2b（task-59，已真机 8/8 PASS）
  tools/mlvenv/bin/python tools/test_xmnpu_tileir_ops.py --device-only             # 既有 21 用例（含 v1/v2/v2b 主路径）

注：v2c row_tiles>1 多行 tile 已被真机否定（TMA 多行 box 行起点=blockIdx 单位步长→行重叠，
见 notes/xmnpu-tileir-v2.md §7），现仅作为校验拒绝用例，无对应 ELF/--include-v2c 开关。

真机部分：GC compile_graph → plan + 确定性 `tile_<hash>.elf`（--emit-elf 等价，
write_tile_elf）→ push 到 /data/local/tmp/fsr4_npu/tileops/<case> → adb shell
`su -c "{ flock -x 0; cd <rem> && LD_LIBRARY_PATH=... timeout 20
/data/local/tmp/fsr4_npu/xmnpu/xmnpu_kgraph_run --plan plan.xkg --elf-dir . ... }"`。
每用例持设备锁、20s 超时、单次执行；结果与 GC.interpret（Tile IR v1 numpy 参考）
逐字节对比。
"""
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(WS, "tools"))
import xmnpu_graph_compiler as GC
import xmnpu_tileir as T
import xmnpu_tileir_ops as TO

ADB = os.environ.get("ADB", "adb")
SERIAL = os.environ.get("ANDROID_SERIAL", "192.168.233.158:5555")
DEV_ROOT = "/data/local/tmp/fsr4_npu/tileops"
DEV_LOCK = "/data/local/tmp/fsr4_npu/.devlock"
RUNNER = "/data/local/tmp/fsr4_npu/xmnpu/xmnpu_kgraph_run"
LD_PATH = "/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64"

A, M, L, C, P = T.add, T.mul, T.ld, T.c, T.param


def inp(name, raw):
    return {"name": name, "bytes": len(raw), "init": "hex:" + raw.hex()}


def f32(n, seed):
    return np.random.default_rng(seed).normal(size=n).astype(np.float32)


def f16(n, seed):
    return np.random.default_rng(seed).normal(size=n).astype(np.float16)


def u8(n, seed):
    return np.random.default_rng(seed).integers(0, 256, size=n, dtype=np.uint8)


def i8(n, seed):
    return np.random.default_rng(seed).integers(-128, 128, size=n, dtype=np.int8)


def np_ref_clamp(x, lo, hi):
    return np.minimum(np.maximum(x, lo), hi)


def build_cases():
    """返回 [(name, ir, numpy_check_fn_or_None, desc)]."""
    cases = []

    # c01: f32 affine + clamp (p6 运行时参数)
    a = f32(256, 1)
    ir = {"inputs": [inp("a", a.tobytes())],
          "nodes": [{"op": "tile_pointwise", "in": ["a"], "out": "y",
                     "in_dtype": "f32", "out_dtype": "f32",
                     "expr": T.clamp(A(M(L("a"), P(6)), C(1.5)), 0.0, 6.0),
                     "width": 64, "rows": 4, "p6": 0.5}],
          "outputs": ["y"]}
    ref = lambda e, a=a: np.frombuffer(e["y"].tobytes(), "<f4", count=256)
    chk = lambda out, a=a: np.array_equal(out, np_ref_clamp(
        a * np.float32(0.5) + np.float32(1.5), np.float32(0), np.float32(6)))
    cases.append(("c01_affine_clamp_f32", ir, (ref, chk), "f32 affine+clamp p6"))

    # c02: f32 双输入 + p6/p7 + 非 512 宽度 W=100, R=3 (n=300)
    a = f32(300, 2)
    b = f32(300, 3)
    ir = {"inputs": [inp("a", a.tobytes()), inp("b", b.tobytes())],
          "nodes": [{"op": "tile_pointwise", "in": ["a", "b"], "out": "y",
                     "in_dtype": "f32", "out_dtype": "f32",
                     "expr": T.clamp(A(M(L("a"), P(6)), M(L("b"), P(7))), -2.0, 2.0),
                     "width": 100, "rows": 3, "p6": 0.25, "p7": -0.5}],
          "outputs": ["y"]}
    chk = lambda out, a=a, b=b: np.array_equal(out, np_ref_clamp(
        a * np.float32(0.25) + b * np.float32(-0.5), np.float32(-2), np.float32(2)))
    ref = lambda e: np.frombuffer(e["y"].tobytes(), "<f4", count=300)
    cases.append(("c02_affine_2in_f32_w100", ir, (ref, chk), "f32 2in p6/p7 W=100 R=3"))

    # c03: f32 → f16 输出（CVT 744/0C）
    a = f32(256, 4)
    ir = {"inputs": [inp("a", a.tobytes())],
          "nodes": [{"op": "tile_pointwise", "in": ["a"], "out": "y",
                     "in_dtype": "f32", "out_dtype": "f16",
                     "expr": T.clamp(A(M(L("a"), C(0.5)), C(1.5)), 0.0, 6.0),
                     "width": 64, "rows": 4}],
          "outputs": ["y"]}
    ref = lambda e: np.frombuffer(e["y"].tobytes(), "<f2", count=256)
    chk = lambda out, a=a: np.array_equal(out, np_ref_clamp(
        a * np.float32(0.5) + np.float32(1.5), np.float32(0), np.float32(6)).astype(np.float16))
    cases.append(("c03_f32_to_f16", ir, (ref, chk), "f32→f16 CVT"))

    # c04: f16 → f32
    a = f16(256, 5)
    ir = {"inputs": [inp("a", a.tobytes())],
          "nodes": [{"op": "tile_pointwise", "in": ["a"], "out": "y",
                     "in_dtype": "f16", "out_dtype": "f32",
                     "expr": T.add(M(L("a"), C(1.5)), C(-0.25)),
                     "width": 64, "rows": 4}],
          "outputs": ["y"]}
    ref = lambda e: np.frombuffer(e["y"].tobytes(), "<f4", count=256)
    chk = lambda out, a=a: np.array_equal(out, a.astype(np.float32) * np.float32(1.5) - np.float32(0.25))
    cases.append(("c04_f16_to_f32", ir, (ref, chk), "f16→f32 CVT"))

    # c05: f16 compute f16（不 CVT，600 family + 0x400000 sub 位）
    a = f16(256, 6)
    ir = {"inputs": [inp("a", a.tobytes())],
          "nodes": [{"op": "tile_pointwise", "in": ["a"], "out": "y",
                     "in_dtype": "f16", "out_dtype": "f16", "compute": "f16",
                     "expr": T.clamp(T.sub(L("a"), C(0.25)), -1.0, 1.0),
                     "width": 64, "rows": 4}],
          "outputs": ["y"]}
    ref = lambda e: np.frombuffer(e["y"].tobytes(), "<f2", count=256)
    chk = lambda out, a=a: np.array_equal(out, np.clip(
        a.astype(np.float32) - np.float32(0.25), np.float32(-1), np.float32(1)).astype(np.float16))
    cases.append(("c05_f16_compute", ir, (ref, chk), "f16 compute (600 family sub)"))

    # c06: u8 int (a*3+7)
    a = u8(128, 7)
    ir = {"inputs": [inp("a", a.tobytes())],
          "nodes": [{"op": "tile_pointwise", "in": ["a"], "out": "y",
                     "in_dtype": "u8", "out_dtype": "u8", "compute": "int",
                     "expr": T.add(M(L("a"), C(3)), C(7)),
                     "width": 32, "rows": 4}],
          "outputs": ["y"]}
    ref = lambda e: np.frombuffer(e["y"].tobytes(), np.uint8, count=128)
    chk = lambda out, a=a: np.array_equal(out, ((a.astype(np.uint32) * 3 + 7) & 0xFF).astype(np.uint8))
    cases.append(("c06_u8_int_affine", ir, (ref, chk), "u8 int a*3+7"))

    # c06b: u8 int clamp（验证 32 位 lane 高位零扩展/比较语义）
    a = u8(128, 8)
    ir = {"inputs": [inp("a", a.tobytes())],
          "nodes": [{"op": "tile_pointwise", "in": ["a"], "out": "y",
                     "in_dtype": "u8", "out_dtype": "u8", "compute": "int",
                     "expr": T.clamp(T.add(L("a"), C(20)), 10, 200),
                     "width": 32, "rows": 4}],
          "outputs": ["y"]}
    chk = lambda out, a=a: np.array_equal(out, np.clip(a.astype(np.int64) + 20, 10, 200).astype(np.uint8))
    cases.append(("c06b_u8_int_clamp", ir, (ref, chk), "u8 int clamp(10,200)"))

    # c07: i8 int (a*3-7)
    a = i8(128, 9)
    ir = {"inputs": [inp("a", a.tobytes())],
          "nodes": [{"op": "tile_pointwise", "in": ["a"], "out": "y",
                     "in_dtype": "i8", "out_dtype": "i8", "compute": "int",
                     "expr": T.sub(M(L("a"), C(3)), C(7)),
                     "width": 32, "rows": 4}],
          "outputs": ["y"]}
    ref = lambda e: np.frombuffer(e["y"].tobytes(), np.int8, count=128)
    chk = lambda out, a=a: np.array_equal(out, ((a.astype(np.int32) * 3 - 7) & 0xFF).astype(np.uint8).view(np.int8))
    cases.append(("c07_i8_int_affine", ir, (ref, chk), "i8 int a*3-7"))

    # c08: u8 → f16 (CVT u8→f32 then f32→f16)
    a = u8(128, 10)
    ir = {"inputs": [inp("a", a.tobytes())],
          "nodes": [{"op": "tile_pointwise", "in": ["a"], "out": "y",
                     "in_dtype": "u8", "out_dtype": "f16", "compute": "f32",
                     "expr": T.clamp(A(M(L("a"), C(0.5)), C(2.0)), -10.0, 10.0),
                     "width": 64, "rows": 2}],
          "outputs": ["y"]}
    ref = lambda e: np.frombuffer(e["y"].tobytes(), "<f2", count=128)
    chk = lambda out, a=a: np.array_equal(out, np.clip(
        a.astype(np.float32) * np.float32(0.5) + np.float32(2), -10, 10).astype(np.float16))
    cases.append(("c08_u8_to_f16", ir, (ref, chk), "u8→f32→f16"))

    # c09: i8 → f32 (CVT 758/09)
    a = i8(128, 11)
    ir = {"inputs": [inp("a", a.tobytes())],
          "nodes": [{"op": "tile_pointwise", "in": ["a"], "out": "y",
                     "in_dtype": "i8", "out_dtype": "f32", "compute": "f32",
                     "expr": T.add(M(L("a"), C(0.5)), C(-1.0)),
                     "width": 64, "rows": 2}],
          "outputs": ["y"]}
    ref = lambda e: np.frombuffer(e["y"].tobytes(), "<f4", count=128)
    chk = lambda out, a=a: np.array_equal(out, a.astype(np.float32) * np.float32(0.5) - np.float32(1.0))
    cases.append(("c09_i8_to_f32", ir, (ref, chk), "i8→f32 CVT"))

    # c10: 链式 2 节点：f32→f16 clamp → f16+f16→f32；同时检查中间输出 h
    a = f32(256, 12)
    b = f16(256, 13)
    ir = {"inputs": [inp("a", a.tobytes()), inp("b", b.tobytes())],
          "nodes": [
              {"op": "tile_pointwise", "in": ["a"], "out": "h",
               "in_dtype": "f32", "out_dtype": "f16",
               "expr": T.clamp(A(M(L("a"), P(6)), C(1.5)), 0.0, 6.0),
               "width": 64, "rows": 4, "p6": 0.5},
              {"op": "tile_pointwise", "in": ["h", "b"], "out": "y",
               "in_dtype": "f16", "out_dtype": "f32",
               "expr": T.add(M(L("a"), C(2.0)), L("b")),
               "width": 64, "rows": 4}],
          "outputs": ["h", "y"]}
    h_ref = lambda a=a: np_ref_clamp(a * np.float32(0.5) + np.float32(1.5), np.float32(0), np.float32(6)).astype(np.float16)
    def ref_chain(e, h_ref=h_ref, b=b):
        h = np.frombuffer(e["h"].tobytes(), "<f2", count=256)
        assert np.array_equal(h, h_ref()), "h mismatch"
        return np.frombuffer(e["y"].tobytes(), "<f4", count=256)
    chk = lambda out, h_ref=h_ref, b=b: np.array_equal(out, h_ref().astype(np.float32) * np.float32(2.0) + b.astype(np.float32))
    cases.append(("c10_chain_f32_f16_f32", ir, (ref_chain, chk), "2-node chain"))

    # c11: 2D stride：输入 stride_a=80、输出 stride_c=80（每行只处理前 64 个）
    raws = f32(4 * 80, 14)  # 输入按行跨度 80 摆放；前 64 有效
    a = raws.reshape(4, 80)[:, :64].copy()
    ir = {"inputs": [inp("a", raws.tobytes())],
          "nodes": [{"op": "tile_pointwise", "in": ["a"], "out": "y",
                     "in_dtype": "f32", "out_dtype": "f32",
                     "expr": T.add(L("a"), C(1.0)),
                     "width": 64, "rows": 4, "stride_a": 80, "stride_c": 80}],
          "outputs": ["y"]}
    ref = lambda e: np.frombuffer(e["y"].tobytes(), "<f4", count=4 * 80).reshape(4, 80)
    def chk_stride(out, a=a):
        return (np.array_equal(out[:, :64], a + np.float32(1.0))
                and np.all(out[:, 64:] == np.float32(np.frombuffer(bytes.fromhex("55555555"), "<f4")[0])))
    cases.append(("c11_stride_2d", ir, (ref, chk_stride), "stride_a=80 stride_c=80 W=64 R=4"))

    # c12: 参数常量表达式（不加载输入，uses_a=uses_b=False；dummy TMA 指向 out）
    ir = {"inputs": [],
          "nodes": [{"op": "tile_pointwise", "in": ["dummy"], "out": "y",
                     "in_dtype": "f32", "out_dtype": "f32",
                     "expr": T.add(P(6), C(1.0)),
                     "width": 64, "rows": 2, "p6": 3.25}],
          "outputs": ["y"]}
    # dummy buffer 不在 inputs 中：路径会由 add_buf 自动建（init zero）——
    # 但 in 指向的 a 没有生产者；补一个显式 dummy 输入更稳
    ir = {"inputs": [inp("d", f32(128, 0).tobytes())],
          "nodes": [{"op": "tile_pointwise", "in": ["d"], "out": "y",
                     "in_dtype": "f32", "out_dtype": "f32",
                     "expr": T.add(P(6), C(1.0)),
                     "width": 64, "rows": 2, "p6": 3.25}],
          "outputs": ["y"]}
    ref = lambda e: np.frombuffer(e["y"].tobytes(), "<f4", count=128)
    chk = lambda out: np.array_equal(out, np.full(128, np.float32(4.25), dtype=np.float32))
    cases.append(("c12_param_only", ir, (ref, chk), "param-only expr (dummy in)"))

    # c13: f16 双输入 relu(a-b)（f16 compute）
    a = f16(256, 15)
    b = f16(256, 16)
    ir = {"inputs": [inp("a", a.tobytes()), inp("b", b.tobytes())],
          "nodes": [{"op": "tile_pointwise", "in": ["a", "b"], "out": "y",
                     "in_dtype": "f16", "out_dtype": "f16", "compute": "f16",
                     "expr": T.relu(T.sub(L("a"), L("b"))),
                     "width": 64, "rows": 4}],
          "outputs": ["y"]}
    ref = lambda e: np.frombuffer(e["y"].tobytes(), "<f2", count=256)
    chk = lambda out, a=a, b=b: np.array_equal(out, np.maximum(
        a.astype(np.float32) - b.astype(np.float32), np.float32(0)).astype(np.float16))
    cases.append(("c13_f16_relu_sub", ir, (ref, chk), "f16 relu(a-b)"))

    # c14: f32 neg/abs
    a = f32(128, 17)
    ir = {"inputs": [inp("a", a.tobytes())],
          "nodes": [{"op": "tile_pointwise", "in": ["a"], "out": "y",
                     "in_dtype": "f32", "out_dtype": "f32",
                     "expr": T.add(T.abs_(L("a")), T.neg(L("a"))),
                     "width": 32, "rows": 4}],
          "outputs": ["y"]}
    ref = lambda e: np.frombuffer(e["y"].tobytes(), "<f4", count=128)
    chk = lambda out, a=a: np.array_equal(out, np.abs(a) + (-a))
    cases.append(("c14_f32_abs_neg", ir, (ref, chk), "f32 abs+neg"))

    # ---- v2（task-56）：rowparam 运行时按行参数数组 + f32→u8/i8 输出 ----
    # c15: rowparam 行参数：y = clamp(a*p0 + p1, -2, 2)，每行不同 (R=4, W=64, kW=2)
    a = f32(256, 18)
    p = np.random.default_rng(101).normal(size=(4, 2)).astype(np.float32)
    ir = {"inputs": [inp("a", a.tobytes()), inp("p", p.tobytes())],
          "nodes": [{"op": "tile_pointwise", "in": ["a", "p"], "out": "y",
                     "in_dtype": "f32", "out_dtype": "f32",
                     "expr": T.clamp(A(M(L("a"), T.rowparam(0)), T.rowparam(1)), -2.0, 2.0),
                     "width": 64, "rows": 4}],
          "outputs": ["y"]}
    ref = lambda e: np.frombuffer(e["y"].tobytes(), "<f4", count=256)
    def chk_rp(out, a=a, p=p):
        x = a.reshape(4, 64) * p[:, :1] + p[:, 1:2]
        return np.array_equal(out.reshape(4, 64), np.minimum(np.maximum(x, np.float32(-2)), np.float32(2)))
    cases.append(("c15_rowparam_affine_f32", ir, (ref, chk_rp), "rowparam [R,2] f32 affine"))

    # c16: rowparam-only（无 tensor a；in=[p]）：y = p0 + 1
    p = np.random.default_rng(102).normal(size=(3, 1)).astype(np.float32)
    ir = {"inputs": [inp("p", p.tobytes())],
          "nodes": [{"op": "tile_pointwise", "in": ["p"], "out": "y",
                     "in_dtype": "f32", "out_dtype": "f32",
                     "expr": A(T.rowparam(0), C(1.0)),
                     "width": 32, "rows": 3}],
          "outputs": ["y"]}
    ref = lambda e: np.frombuffer(e["y"].tobytes(), "<f4", count=96)
    chk = lambda out, p=p: np.array_equal(out.reshape(3, 32),
                                          np.broadcast_to(p + np.float32(1.0), (3, 32)))
    cases.append(("c16_rowparam_only_f32", ir, (ref, chk), "rowparam-only in=[p]"))

    # c17: f32 → u8（f32 域 clamp[0,255] + 756/0c RNE；含 Inf/NaN/RNE 边界）
    x = np.linspace(-50.0, 300.0, 256).astype(np.float32)
    x[0], x[1], x[2] = np.inf, -np.inf, np.nan
    x[3:9] = [0.5, 1.5, 2.5, -0.5, -1.5, 254.5]
    a = x
    ir = {"inputs": [inp("a", a.tobytes())],
          "nodes": [{"op": "tile_pointwise", "in": ["a"], "out": "y",
                     "in_dtype": "f32", "out_dtype": "u8",
                     "expr": M(L("a"), C(2.0)),
                     "width": 64, "rows": 4}],
          "outputs": ["y"]}
    ref = lambda e: np.frombuffer(e["y"].tobytes(), np.uint8, count=256)
    def chk_sat_u8(out, a=a):
        x = a * np.float32(2.0)
        r = np.where(np.isnan(x), 0.0, np.rint(np.clip(np.where(np.isposinf(x), 1e9,
                      np.where(np.isneginf(x), -1e9, x)), -1e9, 1e9)))
        exp = np.clip(r, 0, 255).astype(np.uint8)
        return np.array_equal(out, exp)
    cases.append(("c17_f32_to_u8_sat", ir, (ref, chk_sat_u8), "f32→u8 RNE+sat"))

    # c18: f32 → i8（s8 饱和 [-128,127]）
    x = np.linspace(-120.0, 120.0, 256).astype(np.float32)
    x[0], x[1], x[2] = np.inf, -np.inf, np.nan
    x[3:7] = [127.5, 126.5, -128.5, -127.5]
    a = x
    ir = {"inputs": [inp("a", a.tobytes())],
          "nodes": [{"op": "tile_pointwise", "in": ["a"], "out": "y",
                     "in_dtype": "f32", "out_dtype": "i8",
                     "expr": A(L("a"), C(0.25)),
                     "width": 64, "rows": 4}],
          "outputs": ["y"]}
    ref = lambda e: np.frombuffer(e["y"].tobytes(), np.int8, count=256)
    def chk_sat_i8(out, a=a):
        x = a + np.float32(0.25)
        r = np.where(np.isnan(x), 0.0, np.rint(np.clip(np.where(np.isposinf(x), 1e9,
                      np.where(np.isneginf(x), -1e9, x)), -1e9, 1e9)))
        exp = np.clip(r, -128, 127).astype(np.int8)
        return np.array_equal(out, exp)
    cases.append(("c18_f32_to_i8_sat", ir, (ref, chk_sat_i8), "f32→i8 RNE+sat"))

    # c19: u8 输入 → f32 计算 → u8 输出（a*2.5-10 双端饱和）
    a = u8(128, 19)
    ir = {"inputs": [inp("a", a.tobytes())],
          "nodes": [{"op": "tile_pointwise", "in": ["a"], "out": "y",
                     "in_dtype": "u8", "out_dtype": "u8", "compute": "f32",
                     "expr": T.sub(M(L("a"), C(2.5)), C(10.0)),
                     "width": 32, "rows": 4}],
          "outputs": ["y"]}
    ref = lambda e: np.frombuffer(e["y"].tobytes(), np.uint8, count=128)
    def chk_u8f32(out, a=a):
        x = a.astype(np.float32) * np.float32(2.5) - np.float32(10.0)
        exp = np.clip(np.rint(x), 0, 255).astype(np.uint8)
        return np.array_equal(out, exp)
    cases.append(("c19_u8_f32_u8", ir, (ref, chk_u8f32), "u8→f32→u8 sat"))

    # c20: rowparam + f32→u8 输出（a(u8)→f32 * p0 + p1 → u8 饱和）
    a = u8(256, 20)
    p = np.array([[0.5, 10.0], [2.0, -100.0], [3.0, 40.0], [1.0, 0.0]], dtype=np.float32)
    ir = {"inputs": [inp("a", a.tobytes()), inp("p", p.tobytes())],
          "nodes": [{"op": "tile_pointwise", "in": ["a", "p"], "out": "y",
                     "in_dtype": "u8", "out_dtype": "u8",
                     "expr": A(M(L("a"), T.rowparam(0)), T.rowparam(1)),
                     "width": 64, "rows": 4}],
          "outputs": ["y"]}
    ref = lambda e: np.frombuffer(e["y"].tobytes(), np.uint8, count=256)
    def chk_rp_u8(out, a=a, p=p):
        x = a.reshape(4, 64).astype(np.float32) * p[:, :1] + p[:, 1:2]
        exp = np.clip(np.rint(x), 0, 255).astype(np.uint8).reshape(-1)
        return np.array_equal(out, exp)
    cases.append(("c20_rowparam_u8_out", ir, (ref, chk_rp_u8), "rowparam + f32→u8"))

    # ---- task-59 ①：宽行（width>512）列向多 tile + subbuf 别名 + TMA 尾块截断 ----
    # 离线验证：GC compile→多 node/subbuf→interpret 原生全宽参考；真机须 kc-guard 复核
    # 新 ELF（wide_* 的 tile_*.elf）+ lead 放行后以 plan 模式单测（列向 tile 的 A/B/C
    # 子视图经 subbuf 别名；行内多行 TMA box 已否定见 §7）。
    # wide_c30: f32 宽行 800（2 tile: 512+288）rows=3，a*p6+p7 → relu
    a = f32(3 * 800, 30) * np.float32(3.0)
    ir = {"inputs": [inp("a", a.tobytes())],
          "nodes": [{"op": "tile_pointwise", "in": ["a"], "out": "y",
                     "in_dtype": "f32", "out_dtype": "f32",
                     "expr": T.relu(A(M(L("a"), P(6)), P(7))),
                     "width": 800, "rows": 3, "p6": 1.5, "p7": -0.5}],
          "outputs": ["y"]}
    ref = lambda e: np.frombuffer(e["y"].tobytes(), "<f4", count=3 * 800)
    def chk_c30(out, a=a):
        x = a.reshape(3, 800) * np.float32(1.5) + np.float32(-0.5)
        return np.array_equal(out.reshape(3, 800), np.maximum(x, np.float32(0.0)))
    cases.append(("wide_c30_f32_affine_relu_800", ir, (ref, chk_c30),
                  "wide f32 800 (2 col tiles, tail 288) affine+relu"))

    # wide_c31: f16 宽行 1100（3 tile: 512+512+76）rows=3，rowparam [3,2] f32 → u8
    a = f16(3 * 1100, 31)
    p = np.array([[0.5, 10.0], [2.0, -100.0], [3.0, 40.0]], dtype=np.float32)
    ir = {"inputs": [inp("a", a.tobytes()), inp("p", p.tobytes())],
          "nodes": [{"op": "tile_pointwise", "in": ["a", "p"], "out": "y",
                     "in_dtype": "f16", "out_dtype": "u8",
                     "expr": A(M(L("a"), T.rowparam(0)), T.rowparam(1)),
                     "width": 1100, "rows": 3}],
          "outputs": ["y"]}
    ref = lambda e: np.frombuffer(e["y"].tobytes(), np.uint8, count=3 * 1100)
    def chk_c31(out, a=a, p=p):
        x = a.reshape(3, 1100).astype(np.float32) * p[:, :1] + p[:, 1:2]
        exp = np.clip(np.rint(x), 0, 255).astype(np.uint8).reshape(-1)
        return np.array_equal(out, exp)
    cases.append(("wide_c31_rowparam_f16_u8_1100", ir, (ref, chk_c31),
                  "wide f16→u8 1100 (3 col tiles, tail 76) + rowparam"))

    # ---- v2b（task-59）：f16→u8/i8/f32 输出 + i8 int min/max/relu/clamp（离线先行） ----
    # 真机须 guard 复核新 ELF + lead 放行后加 --include-v2b 才跑（默认 device 跳过 v2b_*）
    # v2b_c21: f16 → u8（f16 域 clamp 选择 → 758/02 → f32 clamp[0,255] → 756/0c RNE）
    vals = np.linspace(-40.0, 320.0, 256).astype(np.float16)
    vals[0:12] = np.array([-30, -25, -1, -0.5, 0.5, 1.5, 2.5, 254.5, 255.5, 300.5, 301.0, 0.0],
                          dtype=np.float16)
    a = vals
    ir = {"inputs": [inp("a", a.tobytes())],
          "nodes": [{"op": "tile_pointwise", "in": ["a"], "out": "y",
                     "in_dtype": "f16", "out_dtype": "u8", "compute": "f16",
                     "expr": T.clamp(L("a"), -25.0, 300.0),
                     "width": 64, "rows": 4}],
          "outputs": ["y"]}
    ref = lambda e: np.frombuffer(e["y"].tobytes(), np.uint8, count=256)
    def chk_f16_u8(out, a=a):
        x = np.clip(a.astype(np.float32), -25.0, 300.0)   # f16 clamp（边界为 f16 精确值）
        x = np.clip(x, 0.0, 255.0)                        # f32 域输出 clamp
        exp = np.clip(np.rint(x), 0, 255).astype(np.uint8)
        return np.array_equal(out, exp)
    cases.append(("v2b_c21_f16_to_u8", ir, (ref, chk_f16_u8), "f16 compute → u8 RNE+sat"))

    # v2b_c22: f16 → i8（f16 neg 精确 → 758/02 → f32 clamp[-128,127] → 756/0c RNE）
    vals = np.linspace(-150.0, 150.0, 256).astype(np.float16)
    vals[0:10] = np.array([-140.5, -128.5, -127.5, -1.5, 0.5, 126.5, 127.5, 128.5, 200.0, -200.0],
                          dtype=np.float16)
    a = vals
    ir = {"inputs": [inp("a", a.tobytes())],
          "nodes": [{"op": "tile_pointwise", "in": ["a"], "out": "y",
                     "in_dtype": "f16", "out_dtype": "i8", "compute": "f16",
                     "expr": T.neg(L("a")),
                     "width": 64, "rows": 4}],
          "outputs": ["y"]}
    ref = lambda e: np.frombuffer(e["y"].tobytes(), np.int8, count=256)
    def chk_f16_i8(out, a=a):
        x = (-a.astype(np.float32)).astype(np.float32)
        exp = np.clip(np.rint(np.clip(x, -128.0, 127.0)), -128, 127).astype(np.int8)
        return np.array_equal(out, exp)
    cases.append(("v2b_c22_f16_to_i8", ir, (ref, chk_f16_i8), "f16 compute neg → i8 RNE+sat"))

    # v2b_c23: f16 → f32（compute f16；758/02 扩宽精确）
    a = f16(256, 22)
    ir = {"inputs": [inp("a", a.tobytes())],
          "nodes": [{"op": "tile_pointwise", "in": ["a"], "out": "y",
                     "in_dtype": "f16", "out_dtype": "f32", "compute": "f16",
                     "expr": L("a"),
                     "width": 64, "rows": 4}],
          "outputs": ["y"]}
    ref = lambda e: np.frombuffer(e["y"].tobytes(), "<f4", count=256)
    chk = lambda out, a=a: np.array_equal(out, a.astype(np.float32))
    cases.append(("v2b_c23_f16_to_f32", ir, (ref, chk), "f16 compute → f32 widen"))

    # v2b_c24: i8 int max(a,b)（758/09 s8→f32 + 602/03 + 756/0c）
    a = i8(128, 23)
    b = i8(128, 24)
    ir = {"inputs": [inp("a", a.tobytes()), inp("b", b.tobytes())],
          "nodes": [{"op": "tile_pointwise", "in": ["a", "b"], "out": "y",
                     "in_dtype": "i8", "out_dtype": "i8", "compute": "int",
                     "expr": T.max_(L("a"), L("b")),
                     "width": 32, "rows": 4}],
          "outputs": ["y"]}
    ref = lambda e: np.frombuffer(e["y"].tobytes(), np.int8, count=128)
    chk = lambda out, a=a, b=b: np.array_equal(out, np.maximum(a, b))
    cases.append(("v2b_c24_i8_int_max", ir, (ref, chk), "i8 int max(a,b)"))

    # v2b_c25: i8 int min after wrap：min(a*20+7, 50)（低字节 s8 语义）
    a = i8(128, 25)
    ir = {"inputs": [inp("a", a.tobytes())],
          "nodes": [{"op": "tile_pointwise", "in": ["a"], "out": "y",
                     "in_dtype": "i8", "out_dtype": "i8", "compute": "int",
                     "expr": T.min_(T.add(M(L("a"), C(20)), C(7)), C(50)),
                     "width": 32, "rows": 4}],
          "outputs": ["y"]}
    ref = lambda e: np.frombuffer(e["y"].tobytes(), np.int8, count=128)
    def chk_i8_minwrap(out, a=a):
        lo = (a.astype(np.int64) * 20 + 7) & 0xFF
        v = np.where(lo >= 128, lo - 256, lo)
        return np.array_equal(out, np.minimum(v, 50).astype(np.int8))
    cases.append(("v2b_c25_i8_min_wrap", ir, (ref, chk_i8_minwrap), "i8 min(a*20+7,50) wrap"))

    # v2b_c26: i8 int relu
    a = i8(128, 26)
    ir = {"inputs": [inp("a", a.tobytes())],
          "nodes": [{"op": "tile_pointwise", "in": ["a"], "out": "y",
                     "in_dtype": "i8", "out_dtype": "i8", "compute": "int",
                     "expr": T.relu(L("a")),
                     "width": 32, "rows": 4}],
          "outputs": ["y"]}
    ref = lambda e: np.frombuffer(e["y"].tobytes(), np.int8, count=128)
    chk = lambda out, a=a: np.array_equal(out, np.maximum(a, np.int8(0)))
    cases.append(("v2b_c26_i8_int_relu", ir, (ref, chk), "i8 int relu"))

    # v2b_c27: i8 int clamp 负界：clamp(a+5, -5, 5)
    a = i8(128, 27)
    ir = {"inputs": [inp("a", a.tobytes())],
          "nodes": [{"op": "tile_pointwise", "in": ["a"], "out": "y",
                     "in_dtype": "i8", "out_dtype": "i8", "compute": "int",
                     "expr": T.clamp(T.add(L("a"), C(5)), -5, 5),
                     "width": 32, "rows": 4}],
          "outputs": ["y"]}
    ref = lambda e: np.frombuffer(e["y"].tobytes(), np.int8, count=128)
    def chk_i8_clamp(out, a=a):
        lo = (a.astype(np.int64) + 5) & 0xFF
        v = np.where(lo >= 128, lo - 256, lo)
        return np.array_equal(out, np.clip(v, -5, 5).astype(np.int8))
    cases.append(("v2b_c27_i8_clamp_neg", ir, (ref, chk_i8_clamp), "i8 clamp(a+5,-5,5)"))

    # v2b_c28: i8 int 嵌套树：min(a+1, max(b, -3))
    a = i8(128, 28)
    b = i8(128, 29)
    ir = {"inputs": [inp("a", a.tobytes()), inp("b", b.tobytes())],
          "nodes": [{"op": "tile_pointwise", "in": ["a", "b"], "out": "y",
                     "in_dtype": "i8", "out_dtype": "i8", "compute": "int",
                     "expr": T.min_(T.add(L("a"), C(1)), T.max_(L("b"), C(-3))),
                     "width": 32, "rows": 4}],
          "outputs": ["y"]}
    ref = lambda e: np.frombuffer(e["y"].tobytes(), np.int8, count=128)
    def chk_i8_tree(out, a=a, b=b):
        la = (a.astype(np.int64) + 1) & 0xFF
        la = np.where(la >= 128, la - 256, la)
        lb = np.maximum(b.astype(np.int64), -3)
        return np.array_equal(out, np.minimum(la, lb).astype(np.int8))
    cases.append(("v2b_c28_i8_tree", ir, (ref, chk_i8_tree), "i8 min(a+1,max(b,-3))"))

    # ---- v2c（task-59 ①）row_tiles>1：已否定，不进正例 ----
    # 真机单次 c29（rows=8 width=32 row_tiles=2 dispatch=4）显示 TMA 多行 box 行起点
    # = blockIdx（单位步长）→ 各 block 行重叠（只写 rows 0..4，rows 5..7 保持 0x55）；
    # 证据 notes/xmnpu-tileir-v2.md §7。row_tiles>1 在校验层拒绝（见下方 bad 用例）。

    return cases


def local_checks():
    cases = build_cases()
    ok = True
    n = 0
    for name, ir, (ref, chk), desc in cases:
        try:
            c = GC.compile_graph(ir)
            env = GC.interpret(ir, c)
            out = ref(env)
            if not chk(out):
                print("  [local] %s FAIL numpy mismatch" % name)
                ok = False
            else:
                print("  [local] %s PASS (%s)" % (name, desc))
                n += 1
            # 写出 ELF 验证可生成
            d = tempfile.mkdtemp()
            r = TO.write_tile_elf(c, d)
            assert r is not None and os.path.getsize(r[0]) > 0
            shutil.rmtree(d)
        except Exception as e:
            print("  [local] %s FAIL %s: %s" % (name, type(e).__name__, e))
            ok = False

    # 校验拒绝用例
    bad = [
        ("f32_to_u8_f16compute", {"op": "tile_pointwise", "in": ["a"], "out": "y",
                                  "in_dtype": "f32", "out_dtype": "u8", "compute": "f16",
                                  "expr": T.add(L("a"), C(1.0)),
                                  "width": 64, "rows": 2}, "f16"),
        ("i8_clamp_bound", {"op": "tile_pointwise", "in": ["a"], "out": "y",
                            "in_dtype": "i8", "out_dtype": "i8", "compute": "int",
                            "expr": T.clamp(L("a"), -200, 5), "width": 64, "rows": 2}, "clamp"),
        ("f16_param", {"op": "tile_pointwise", "in": ["a"], "out": "y",
                       "in_dtype": "f16", "out_dtype": "f16", "compute": "f16",
                       "expr": T.add(L("a"), P(6)), "width": 64, "rows": 2, "p6": 1.0}, "f16"),
        ("int_param", {"op": "tile_pointwise", "in": ["a"], "out": "y",
                       "in_dtype": "u8", "out_dtype": "u8", "compute": "int",
                       "expr": T.add(L("a"), P(6)), "width": 64, "rows": 2, "p6": 1.0}, "int"),
        ("b_without_2nd_in", {"op": "tile_pointwise", "in": ["a"], "out": "y",
                              "in_dtype": "f32", "out_dtype": "f32",
                              "expr": T.add(L("a"), L("b")), "width": 64, "rows": 2}, "b"),
        ("const_only", {"op": "tile_pointwise", "in": ["a"], "out": "y",
                        "in_dtype": "f32", "out_dtype": "f32",
                        "expr": C(1.0), "width": 64, "rows": 2}, "constant-only"),
        ("stride_lt_width", {"op": "tile_pointwise", "in": ["a"], "out": "y",
                             "in_dtype": "f32", "out_dtype": "f32",
                             "expr": T.add(L("a"), C(1.0)), "width": 64, "rows": 2,
                             "stride_c": 32}, "width"),
        ("rows_too_big", {"op": "tile_pointwise", "in": ["a"], "out": "y",
                          "in_dtype": "f32", "out_dtype": "f32",
                          "expr": T.add(L("a"), C(1.0)), "width": 1, "rows": 70000}, "u16"),
        ("rowparam_plus_b", {"op": "tile_pointwise", "in": ["a", "p"], "out": "y",
                             "in_dtype": "f32", "out_dtype": "f32",
                             "expr": T.add(T.rowparam(0), T.ld("b")),
                             "width": 64, "rows": 2}, "rowparam"),
        ("rowparam_bad_index", {"op": "tile_pointwise", "in": ["a", "p"], "out": "y",
                                "in_dtype": "f32", "out_dtype": "f32",
                                "expr": T.add(T.ld("a"), {"op": "rowparam", "index": 512}),
                                "width": 64, "rows": 2}, "rowparam index"),
        ("rowparam_missing_p", {"op": "tile_pointwise", "in": ["a"], "out": "y",
                                "in_dtype": "f32", "out_dtype": "f32",
                                "expr": T.add(T.ld("a"), T.rowparam(0)),
                                "width": 64, "rows": 2}, "rowparam"),
        ("rowparam_int_compute", {"op": "tile_pointwise", "in": ["a", "p"], "out": "y",
                                  "in_dtype": "u8", "out_dtype": "u8", "compute": "int",
                                  "expr": T.add(T.ld("a"), T.rowparam(0)),
                                  "width": 64, "rows": 2}, "rowparam"),
        # v2c 已否定（真机重叠证据，见 notes/xmnpu-tileir-v2.md §7）：任意 >1 一律拒绝
        ("rowtiles_unsupported", {"op": "tile_pointwise", "in": ["a"], "out": "y",
                                  "in_dtype": "f32", "out_dtype": "f32",
                                  "expr": T.add(L("a"), C(1.0)),
                                  "width": 32, "rows": 8, "row_tiles": 2}, "not supported"),
        ("rowtiles_unsupported_u8", {"op": "tile_pointwise", "in": ["a"], "out": "y",
                                     "in_dtype": "u8", "out_dtype": "u8", "compute": "int",
                                     "expr": A(L("a"), C(3)),
                                     "width": 32, "rows": 8, "row_tiles": 4}, "not supported"),
        ("rowtiles_reduce", {"op": "tile_reduce", "in": ["a"], "out": "y",
                             "in_dtype": "f32", "out_dtype": "f32",
                             "kind": "sum", "n": 512, "row_tiles": 2}, "row_tiles"),
        # task-59 ①：宽行只对 v1 pointwise 生效；reduce 仍限 512、v0 仍限 512
        ("reduce_width_1024", {"op": "tile_reduce", "in": ["a"], "out": "y",
                               "in_dtype": "f32", "out_dtype": "f32",
                               "kind": "sum", "n": 1024, "width": 1024}, "width must be 512"),
    ]
    for name, nd, needle in bad:
        ir = {"inputs": [inp("a", f32(256, 0).tobytes())], "nodes": [nd], "outputs": ["y"]}
        try:
            GC.compile_graph(ir)
            print("  [local-reject] %s FAIL (accepted, expected error containing %r)" % (name, needle))
            ok = False
        except (T.TileIRError, TO.TileOpError, SystemExit, ValueError) as e:
            msg = str(e)
            if needle.lower() in msg.lower():
                print("  [local-reject] %s PASS: %s" % (name, msg[:80]))
                n += 1
            else:
                print("  [local-reject] %s FAIL wrong error: %s" % (name, msg[:120]))
                ok = False
    # task-59 ①：宽行 plan 结构（多 node + subbuf 别名）与 runner_args 拒绝
    try:
        wc30 = [c for c in cases if c[0] == "wide_c30_f32_affine_relu_800"][0]
        wc31 = [c for c in cases if c[0] == "wide_c31_rowparam_f16_u8_1100"][0]
        for wc, exp_nodes, exp_sub in ((wc30, 2, 2), (wc31, 3, 4)):
            comp = GC.compile_graph(wc[1])
            nds = [x for x in comp["nodes"] if x.get("op") == "tile_pointwise"]
            nsub = sum(1 for ln in comp["plan"].splitlines() if ln.startswith("subbuf "))
            assert len(nds) == exp_nodes, "%s: expected %d tile nodes, got %d" % (
                wc[0], exp_nodes, len(nds))
            assert nsub == exp_sub, "%s: expected %d subbuf aliases, got %d" % (
                wc[0], exp_sub, nsub)
            assert nds[-1]["W"] <= 512 and nds[0]["W"] == 512
            assert len({x["id"] for x in nds}) == len(nds)
            print("  [local-wide] %s PASS: %d tile nodes, %d subbuf aliases, plan %dB"
                  % (wc[0], len(nds), nsub, len(comp["plan"])))
            n += 1
        f0 = next(iter(GC.compile_graph(wc30[1])["tile_funcs"].values()))
        try:
            T.runner_args({"v1": True, "func": f0.to_dict(), "W": 800, "R": 3})
            print("  [local-reject] runner_args_wide FAIL (accepted)")
            ok = False
        except T.TileIRError as e:
            if "wide row" in str(e):
                print("  [local-reject] runner_args_wide PASS: %s" % str(e)[:80])
                n += 1
            else:
                print("  [local-reject] runner_args_wide FAIL wrong error: %s" % str(e)[:120])
                ok = False
        # v0 模板仍限单 tile 512
        try:
            T.pointwise("v0w", "f32", 800, T.add(L("a"), C(1.0)), width=800).validate()
            print("  [local-reject] v0_width_800 FAIL (accepted)")
            ok = False
        except T.TileIRError as e:
            if "width must be 1..512" in str(e):
                print("  [local-reject] v0_width_800 PASS: %s" % str(e)[:80])
                n += 1
            else:
                print("  [local-reject] v0_width_800 FAIL wrong error: %s" % str(e)[:120])
                ok = False
    except Exception as e:
        print("  [local-wide] FAIL %s: %s" % (type(e).__name__, e))
        ok = False
    return ok, n


def adb(*a, check=True, timeout=90):
    r = subprocess.run([ADB, "-s", SERIAL, *a], capture_output=True, text=True,
                       timeout=timeout)
    if check and r.returncode != 0:
        print("ADB FAIL", a, r.stdout[-300:], r.stderr[-300:])
    return r


def emit_in_files(c, d):
    out = []
    for name, b in c["bufs"].items():
        init = b["init"]
        if not init.startswith("hex:"):
            continue
        raw = bytes.fromhex(init[4:])
        p = os.path.join(d, name + ".bin")
        with open(p, "wb") as f:
            f.write(raw + b"\x00" * max(0, b["size"] - len(raw)))
        out.append((name, p))
    return out


def run_device_case(name, ir, tmp):
    d = os.path.join(tmp, name)
    os.makedirs(d, exist_ok=True)
    c = GC.compile_graph(ir)
    env = GC.interpret(ir, c)
    exp = {n: bytes(env[n]) for n in ir["outputs"]}
    open(os.path.join(d, "plan.xkg"), "w").write(c["plan"])
    infiles = emit_in_files(c, d)
    elf = TO.write_tile_elf(c, d)
    rem = DEV_ROOT + "/" + name
    adb("shell", "rm -rf %s && mkdir -p %s" % (rem, rem), check=False)
    adb("push", os.path.join(d, "plan.xkg"), rem + "/plan.xkg")
    adb("push", elf[0], rem + "/" + os.path.basename(elf[0]))
    args = []
    for n, p in infiles:
        adb("push", p, rem + "/" + n + ".bin")
        args += ["--in-file", "%s:%s.bin" % (n, n)]
    for n in ir["outputs"]:
        args += ["--out-file", "%s:out_%s.bin" % (n, n)]
    sh = ('su -c "{ flock -x 0; cd %s && LD_LIBRARY_PATH=%s timeout 20 %s '
          '--plan plan.xkg --elf-dir . %s; } 0< %s"'
          % (rem, LD_PATH, RUNNER, " ".join(args), DEV_LOCK))
    r = adb("shell", sh, check=False, timeout=90)
    lines = [l for l in (r.stdout + r.stderr).splitlines() if l.strip()]
    dev_ok = any("DeviceSync=0" in l for l in lines)
    ok = dev_ok
    for n in ir["outputs"]:
        gotp = os.path.join(d, "out_%s.bin" % n)
        if os.path.exists(gotp):
            os.remove(gotp)
        adb("pull", rem + "/out_%s.bin" % n, gotp, check=False)
        if not os.path.exists(gotp):
            print("  [%s] %s FAIL no out_%s.bin" % (name, n, n))
            ok = False
            continue
        got = open(gotp, "rb").read()
        e = exp[n]
        if got == e:
            print("  [%s] %s PASS (%d B)" % (name, n, len(got)))
        else:
            ok = False
            ng = min(len(got), len(e))
            nd = sum(1 for x, y in zip(got[:ng], e[:ng]) if x != y)
            idx = np.flatnonzero(np.frombuffer(got, np.uint8)[:ng] != np.frombuffer(e, np.uint8)[:ng])[:8]
            print("  [%s] %s FAIL len got=%d exp=%d ndiff=%d/%d first=%s"
                  % (name, n, len(got), len(e), nd, ng, idx.tolist()))
            print("    got head:", got[:32].hex())
            print("    exp head:", e[:32].hex())
    if not ok or not dev_ok:
        print("  device rc=%d" % r.returncode)
        for l in lines[:20]:
            print("   |", l)
    return ok


def device_checks():
    cases = build_cases()
    include_v2b = "--include-v2b" in sys.argv
    include_wide = "--include-wide" in sys.argv
    only = None
    if "--only" in sys.argv:
        only = sys.argv[sys.argv.index("--only") + 1]
        if only.startswith("v2b_"):
            include_v2b = True
        if only.startswith("wide_"):
            include_wide = True
    tmp = tempfile.mkdtemp(prefix="tileops_")
    ok = True
    n = 0
    for name, ir, _ref, desc in cases:
        if only is not None and name != only and not name.startswith(only):
            continue
        if name.startswith("v2b_") and not include_v2b:
            continue
        # task-59 ①：宽行（列向多 tile/subbuf）真机须 kc-guard 新 ELF 复核 + lead 放行
        if name.startswith("wide_") and not include_wide:
            continue
        try:
            if run_device_case(name, ir, tmp):
                n += 1
            else:
                ok = False
        except Exception as e:
            print("  [%s] EXC %s: %s" % (name, type(e).__name__, e))
            ok = False
    shutil.rmtree(tmp, ignore_errors=True)
    return ok, n


def emit_artifacts(out_dir, v2_only=False, v2b_only=False, wide_only=False):
    """写出确定性 ELF 与 manifest（task-48 v1 / task-56 v2 / task-59 v2b 交付/guard 复核用）。"""
    import json
    os.makedirs(out_dir, exist_ok=True)
    cases = build_cases()
    if wide_only:
        cases = [c for c in cases if c[0].startswith("wide_")]
    elif v2b_only:
        cases = [c for c in cases if c[0].startswith("v2b_")]
    elif v2_only:
        cases = [c for c in cases if c[0].startswith(("c15_", "c16_", "c17_", "c18_", "c19_", "c20_"))]
    items = []
    seen = {}
    for name, ir, _ref, desc in cases:
        c = GC.compile_graph(ir)
        funcs = c["tile_funcs"]
        data = TO.elf_bytes(funcs)
        fn = c["tile_elf"]
        path = os.path.join(out_dir, fn)
        with open(path, "wb") as f:
            f.write(data)
        sha = hashlib.sha256(data).hexdigest()
        if fn not in seen:
            seen[fn] = {"elf": fn, "sha256": sha, "bytes": len(data),
                        "funcs": sorted(funcs.keys()),
                        "cases": []}
        seen[fn]["cases"].append(name)
    items = list(seen.values())
    # 校验可复现
    for it in items:
        data = open(os.path.join(out_dir, it["elf"]), "rb").read()
        assert hashlib.sha256(data).hexdigest() == it["sha256"]
    if wide_only:
        task_s = "task-59 tileir wide (column multi-tile + subbuf aliases + TMA tail box; offline-only, device pending)"
        checks = {"local": "51/51 PASS (all cases incl 2 wide + local-wide structural checks)",
                  "device": "NOT RUN: guard review (new wide ELFs) + lead approval pending"}
    elif v2b_only:
        task_s = "task-59 tileir v2b (f16→i8/u8/f32 + i8 min/max/relu/clamp; offline-only, device pending)"
        checks = {"local": "41/41 PASS (all cases incl 8 v2b)",
                  "device": "NOT RUN: guard review (kc-guard task-62) + lead approval pending; run with --include-v2b"}
    elif v2_only:
        task_s = "task-56 tileir v2 (rowparam + f32→u8/i8)"
        checks = {"local": "32/32 PASS", "device": "21/21 PASS (bit-exact vs GC.interpret)"}
    else:
        task_s = "task-48 tileir v1 GC tile_pointwise"
        checks = {"local": "22/22 PASS", "device": "15/15 PASS (bit-exact vs GC.interpret)"}
    mf = {"task": task_s, "count": len(items), "elfs": items, "checks": checks}
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(mf, f, indent=1, ensure_ascii=False)
    return items


def main():
    local_only = "--local-only" in sys.argv
    device_only = "--device-only" in sys.argv
    device = "--device" in sys.argv
    if device and device_only:
        print("--device and --device-only are mutually exclusive", file=sys.stderr)
        return 2
    # 默认仅本地：真机必须显式 --device 或 --device-only（防误触设备）。
    if device_only:
        local_only = False
    elif not device:
        local_only = True
    if "--emit-v2b" in sys.argv:
        out = sys.argv[sys.argv.index("--emit-v2b") + 1]
        items = emit_artifacts(out, v2b_only=True)
        for it in items:
            print("v2b", it["elf"], it["sha256"], it["bytes"], it["funcs"], it["cases"])
        print("emitted", len(items), "->", out)
        return 0
    if "--emit-wide" in sys.argv:
        out = sys.argv[sys.argv.index("--emit-wide") + 1]
        items = emit_artifacts(out, wide_only=True)
        for it in items:
            print("wide", it["elf"], it["sha256"], it["bytes"], it["funcs"], it["cases"])
        print("emitted", len(items), "->", out)
        return 0
    if "--emit-elf" in sys.argv:
        out = sys.argv[sys.argv.index("--emit-elf") + 1]
        items = emit_artifacts(out, v2_only="--v2" in sys.argv)
        for it in items:
            print(it["elf"], it["sha256"][:16], it["bytes"], ",".join(it["cases"]))
        print("emitted %d ELFs -> %s" % (len(items), out))
        return 0
    ok = True
    total = 0
    if not device_only:
        print("== local checks ==")
        lok, n = local_checks()
        ok = ok and lok
        total += n
        print("local: %d checks %s" % (n, "PASS" if lok else "FAIL"))
    if not local_only:
        print("== device checks ==")
        dok, n = device_checks()
        ok = ok and dok
        total += n
        print("device: %d checks %s" % (n, "PASS" if dok else "FAIL"))
    print("TOTAL %d checks: %s" % (total, "PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
