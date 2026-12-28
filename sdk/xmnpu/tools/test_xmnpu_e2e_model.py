#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""test_xmnpu_e2e_model.py - tools/xmnpu_e2e_model.py 本地测试（真实运行，不接设备）。

运行：
  tools/mlvenv/bin/python tools/test_xmnpu_e2e_model.py

覆盖：
  * IO 契约：kc-ir io_layout（channel_pad=Cp、NHWC/NHWC pad、rank-2 NC pad）、旧式
    推断（无 io_layout）、NCHW-f32 -> NHWC-f16 编码/解码逐位往返、零填充、畸形输入拒绝；
  * 合成 f16 Add 模型真实编译 + interpret + guard preflight + staging（--local-only 路径）：
    pass、逐位一致、报告 JSON、strict max_ulp<=2 拒绝（atol/rtol 通过但 5 ULP 仍 fail）；
  * 真机路径 mock：成功（check push/pull、flock/su/timeout 命令、device compare pass）、
    root 丢失 blocked（绝不下发写命令）、runner 缺失、runner 超时/失败不重试、
    local 失败时门禁跳过设备（既不 probe 也不 adb）；
  * 安全校验：remote root/PATH 注入/计划缓冲区名/敏感路径拒绝、golden sha 不匹配；
  * CLI：--dry-run/--local-only/--no-report 与 JSON 报告；真实模型 mnist 若已可编译则本地通过。
  * runner 参数透传：--runner-timing/iters/reuse/frames/reuse-stream/quiet 默认不改变
    设备命令；显式传入时按固定顺序追加到 runner_args（含 --in-list 重写分支仍保留），
    非法组合在主机侧 E_RUNNER_ARGS 拒绝（CLI 退出码 2），不触设备。
"""
import contextlib
import io
import json
import os
import re
import shutil
import sys
import tempfile
import time

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import xmnpu_model_lib as ML  # noqa: E402
import xmnpu_e2e_model as E  # noqa: E402

PASSED = []
FAILED = []


def check(cond, msg=""):
    if not cond:
        raise AssertionError(msg or "check failed")


def test(fn):
    PASSED.append(fn)
    return fn


def _expect_error(code, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except E.ModelE2EError as exc:
        check(exc.code == code, "expected %s got %s (%s)" % (code, exc.code, exc))
        return exc
    except Exception as exc:  # noqa: BLE001
        raise AssertionError("expected ModelE2EError %s, got %s: %s" % (code, type(exc).__name__, exc))
    raise AssertionError("expected ModelE2EError %s, nothing raised" % code)


# ---------------------------------------------------------------- tiny cases
def build_add_model(path, shape=(1, 3, 4, 4), n_inputs=2):
    """Tiny float16 ONNX Add model (like prepared P0 models: f16 inputs/compute)."""
    names = ["a", "b"] if n_inputs == 2 else ["a"]
    inp = [helper.make_tensor_value_info(n, TensorProto.FLOAT16, list(shape)) for n in names]
    out = helper.make_tensor_value_info("y", TensorProto.FLOAT16, list(shape))
    nodes = [helper.make_node("Add", ["a", "b"], ["y"], name="add0")] if n_inputs == 2 else [
        helper.make_node("Relu", ["a"], ["y"], name="relu0")]
    graph = helper.make_graph(nodes, "g_e2e", inp, [out])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 7
    onnx.checker.check_model(model)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    onnx.save(model, path)
    return path


def make_add_case(root, *, model_id="test_add", shape=(1, 3, 4, 4), f16=True,
                  golden_mutate=None, n_inputs=2):
    """Create prepared ONNX + golden npz with a custom input spec; return Case + feeds."""
    model_path = os.path.join(root, model_id + ".onnx")
    build_add_model(model_path, shape=shape, n_inputs=n_inputs)
    dtype = "float16" if f16 else "float32"
    spec = [{"name": n, "shape": list(shape), "dtype": dtype, "rule": "uniform[-1,1]",
             "seed": 0} for n in (["a", "b"] if n_inputs == 2 else ["a"])]
    feeds = ML.make_inputs(spec, seed=0)
    ro = ML.run_oracle(model_path, feeds)
    outputs = ro["_outputs"]
    if golden_mutate is not None:
        outputs = golden_mutate(outputs)
    meta = {"id": model_id, "seed": 0, "ort_version": ort.__version__,
            "prepared_sha256": ML.sha256_file(model_path), "input_spec": spec}
    golden_path = os.path.join(root, model_id + ".golden.npz")
    ML.save_golden_npz(golden_path, feeds, outputs, meta)
    return E.Case(id=model_id, model_path=model_path, golden_path=golden_path), feeds, outputs


def _nextafter_ulps(arr, n=5):
    out = np.asarray(arr, dtype=np.float16).copy()
    inf = np.float16(np.inf)
    for _ in range(n):
        out = np.nextafter(out, inf)
    return out


def _physical_output_bytes(spec, arr):
    """Encode a logical golden output array into physical device bytes for a FakeDevice."""
    a = np.asarray(arr, dtype=np.dtype(spec["dtype"]))
    lshape = spec["logical_shape"]
    cp = int(spec["channel_pad"])
    if len(lshape) == 4 and spec["physical_layout"] == "NHWC":
        n, c, h, w = lshape
        phys = np.zeros((n, h, w, cp), dtype=a.dtype)
        phys[..., :c] = np.transpose(a, (0, 2, 3, 1))
        return np.ascontiguousarray(phys).tobytes()
    if len(lshape) == 2:
        n, c = lshape
        phys = np.zeros((n, cp), dtype=a.dtype)
        phys[:, :c] = a
        return np.ascontiguousarray(phys).tobytes()
    return np.ascontiguousarray(a).tobytes()


class FakeDevice:
    """Mock adb driver: keeps a fake /data/local/tmp/fsr4_npu filesystem in memory."""

    def __init__(self, *, run_rc=0, run_timeout=False, outputs_physical=None):
        self.calls = []
        self.files = {}
        self.run_cmd = None
        self.run_calls = 0
        self.run_rc = run_rc
        self.run_timeout = run_timeout
        self.outputs_physical = outputs_physical or []

    def __call__(self, adb, serial, args, timeout=60.0):
        args = [str(a) for a in args]
        self.calls.append(args)
        if args[0] == "shell":
            cmd = args[1]
            if cmd.startswith("mkdir -p ") or cmd.startswith("chmod "):
                return {"rc": 0, "stdout": "", "stderr": "", "timeout": False, "elapsed_s": 0.0}
            if "flock -x 0" in cmd:
                self.run_cmd = cmd
                self.run_calls += 1
                if self.run_timeout:
                    return {"rc": 124, "stdout": "", "stderr": "timeout", "timeout": True,
                            "elapsed_s": float(timeout)}
                if self.run_rc != 0:
                    return {"rc": self.run_rc, "stdout": "", "stderr": "runner error",
                            "timeout": False, "elapsed_s": 0.01}
                m = re.search(r"cd (\S+) &&", cmd)
                check(m is not None, "mock: remote model dir missing from command: %s" % cmd)
                remote_dir = m.group(1)
                outs = re.findall(r"--out-file\s+([^:\s]+):([^\s;]+)", cmd)
                check(len(outs) == len(self.outputs_physical),
                      "mock: --out-file count %d != payloads %d" % (len(outs), len(self.outputs_physical)))
                for (buf, rel), payload in zip(outs, self.outputs_physical):
                    self.files[remote_dir + "/" + rel] = bytes(payload)
                return {"rc": 0, "stdout": "ok", "stderr": "", "timeout": False, "elapsed_s": 0.02}
            return {"rc": 1, "stdout": "", "stderr": "unexpected shell: " + cmd,
                    "timeout": False, "elapsed_s": 0.0}
        if args[0] == "push":
            src, dst = args[1], args[2]
            with open(src, "rb") as fh:
                self.files[dst] = fh.read()
            return {"rc": 0, "stdout": "", "stderr": "", "timeout": False, "elapsed_s": 0.0}
        if args[0] == "pull":
            src, dst = args[1], args[2]
            if src in self.files:
                with open(dst, "wb") as fh:
                    fh.write(self.files[src])
                return {"rc": 0, "stdout": "", "stderr": "", "timeout": False, "elapsed_s": 0.0}
            return {"rc": 1, "stdout": "", "stderr": "remote file missing: " + src,
                    "timeout": False, "elapsed_s": 0.0}
        return {"rc": 1, "stdout": "", "stderr": "unexpected adb: " + " ".join(args),
                "timeout": False, "elapsed_s": 0.0}


# ---------------------------------------------------------------- IO contract
@test
def test_io_contract_kcir_layout_roundtrip(tmp):
    shape = (1, 3, 4, 4)
    rng = np.random.default_rng(7)
    x = rng.uniform(-1, 1, shape).astype(np.float16)
    y = rng.uniform(-1, 1, shape).astype(np.float16)
    io_layout = {
        "version": 1, "internal_layout": "NHWC", "internal_dtype": "f16",
        "channel_align": 16,
        "inputs": {"a": {"buffer": "in_a", "dtype": "f16", "logical_name": "a",
                         "logical_shape": list(shape), "logical_layout": "NCHW",
                         "physical_shape": [1, 4, 4, 16], "physical_layout": "NHWC",
                         "channel_pad": 16, "channel_logical": 3, "direction": "input"}},
        "outputs": {"y": {"buffer": "v_y", "dtype": "f16", "logical_name": "y",
                          "logical_shape": list(shape), "logical_layout": "NCHW",
                          "physical_shape": [1, 4, 4, 16], "physical_layout": "NHWC",
                          "channel_pad": 16, "channel_logical": 3, "direction": "output"}},
    }
    contract = E.build_io_contract(io_layout, {"a": x}, {"y": y}, precision="f16")
    check(contract["source"] == "io_layout")
    check(contract["internal_dtype"] == "float16")
    si, so = contract["inputs"][0], contract["outputs"][0]
    check(si["buffer"] == "in_a" and so["buffer"] == "v_y")
    check(si["physical_shape"] == [1, 4, 4, 16] and si["channel_pad"] == 16 and si["pad_extra"] == 13)
    check(so["physical_shape"] == [1, 4, 4, 16] and so["channel_pad"] == 16 and so["pad_extra"] == 13)
    raw = E.encode_input(x, si)
    check(len(raw) == 1 * 4 * 4 * 16 * 2, "encoded bytes %d" % len(raw))
    phys = np.frombuffer(raw, dtype="<f2").reshape(1, 4, 4, 16)
    check(np.array_equal(phys[..., :3], np.transpose(x, (0, 2, 3, 1))), "NHWC payload mismatch")
    check(np.all(phys[..., 3:] == 0), "channel padding must be zero")
    # Decode: pad channels carry garbage which must be discarded; result is NHWC->NCHW.
    phys_out = np.zeros((1, 4, 4, 16), dtype=np.float16)
    phys_out[..., :3] = np.transpose(y, (0, 2, 3, 1))
    phys_out[..., 3:] = np.float16(123.0)
    dec = E.decode_output(phys_out.tobytes(), so)
    check(dec.dtype == np.float16 and list(dec.shape) == list(shape))
    check(np.array_equal(dec, y), "decode NHWC->NCHW mismatch")
    # Extra trailing bytes from the allocated plan buffer are ignored.
    check(np.array_equal(E.decode_output(phys_out.tobytes() + b"\xaa" * 4096, so), y))


@test
def test_io_contract_rank2_pad_and_legacy(tmp):
    rng = np.random.default_rng(11)
    x = rng.uniform(-1, 1, (1, 10)).astype(np.float16)
    y = rng.uniform(-1, 1, (1, 10)).astype(np.float16)
    io2 = {
        "version": 1, "internal_layout": "NHWC", "internal_dtype": "f16", "channel_align": 16,
        "inputs": {"x": {"buffer": "in_x", "dtype": "f16", "logical_shape": [1, 10],
                         "logical_layout": "NC", "physical_shape": [1, 16],
                         "physical_layout": "NC", "channel_pad": 16}},
        "outputs": {"y": {"buffer": "v_y", "dtype": "f16", "logical_shape": [1, 10],
                          "logical_layout": "NC", "physical_shape": [1, 16],
                          "physical_layout": "NC", "channel_pad": 16}},
    }
    c = E.build_io_contract(io2, {"x": x}, {"y": y}, precision="f16")
    si, so = c["inputs"][0], c["outputs"][0]
    check(si["channel_pad"] == 16 and si["pad_extra"] == 6)
    raw = E.encode_input(x, si)
    check(len(raw) == 32)
    phys = np.frombuffer(raw, dtype="<f2").reshape(1, 16)
    check(np.array_equal(phys[:, :10], x) and np.all(phys[:, 10:] == 0))
    phys_out = np.zeros((1, 16), dtype=np.float16)
    phys_out[:, :10] = y
    phys_out[:, 10:] = np.float16(-9.0)
    check(np.array_equal(E.decode_output(phys_out.tobytes(), so), y))

    # No io_layout (P0 legacy / inferred): NCHW logical -> NHWC physical, no padding.
    shape = (1, 16, 2, 3)
    a = rng.uniform(-1, 1, shape).astype(np.float16)
    b = rng.uniform(-1, 1, shape).astype(np.float16)
    c2 = E.build_io_contract(None, {"a": a}, {"b": b}, precision="f16")
    check(c2["source"] == "inferred")
    si2, so2 = c2["inputs"][0], c2["outputs"][0]
    check(si2["buffer"] == "a" and so2["buffer"] == "b")
    check(si2["physical_layout"] == "NHWC" and si2["physical_shape"] == [1, 2, 3, 16])
    check(si2["channel_pad"] == 16 and si2["pad_extra"] == 0)
    raw2 = E.encode_input(a, si2)
    check(np.array_equal(np.frombuffer(raw2, dtype="<f2").reshape(1, 2, 3, 16),
                         np.transpose(a, (0, 2, 3, 1))))
    check(np.array_equal(E.decode_output(np.transpose(b, (0, 2, 3, 1)).tobytes(), so2), b))
    # Old harness spelling (channel_pad == extra Cp-C) is accepted when physical_shape disambiguates.
    io_old = {"version": 1, "internal_layout": "NHWC", "internal_dtype": "f16",
              "inputs": {"a": {"buffer": "in_a", "dtype": "f16", "logical_shape": [1, 3, 2, 3],
                               "logical_layout": "NCHW", "physical_shape": [1, 2, 3, 16],
                               "physical_layout": "NHWC", "channel_pad": 13}},
              "outputs": {}}
    c3 = E.build_io_contract(io_old, {"a": rng.uniform(-1, 1, (1, 3, 2, 3)).astype(np.float16)},
                            {}, precision="f16")
    check(c3["inputs"][0]["channel_pad"] == 16 and c3["inputs"][0]["pad_extra"] == 13)


@test
def test_io_contract_rejects_bad_metadata(tmp):
    x = np.zeros((1, 3, 4, 4), dtype=np.float16)
    y = x.copy()
    base = {"version": 1, "internal_layout": "NHWC", "internal_dtype": "f16", "channel_align": 16,
            "inputs": {"a": {"buffer": "in_a", "dtype": "f16", "logical_shape": [1, 3, 4, 4],
                             "logical_layout": "NCHW", "physical_shape": [1, 4, 4, 16],
                             "physical_layout": "NHWC", "channel_pad": 16}},
            "outputs": {"y": {"buffer": "v_y", "dtype": "f16", "logical_shape": [1, 3, 4, 4],
                              "logical_layout": "NCHW", "physical_shape": [1, 4, 4, 16],
                              "physical_layout": "NHWC", "channel_pad": 16}}}
    E.build_io_contract(base, {"a": x}, {"y": y}, precision="f16")
    bad = json.loads(json.dumps(base))
    bad["inputs"]["a"]["physical_shape"] = [1, 4, 4, 17]  # padded to wrong Cp
    _expect_error("E_IO_LAYOUT", E.build_io_contract, bad, {"a": x}, {"y": y},
                  precision="f16")
    bad = json.loads(json.dumps(base))
    bad["inputs"]["a"]["logical_shape"] = [1, 3, 4, 5]
    _expect_error("E_IO_SHAPE_MISMATCH", E.build_io_contract, bad, {"a": x}, {"y": y}, precision="f16")
    bad = json.loads(json.dumps(base))
    bad["inputs"]["a"]["channel_pad"] = 99
    _expect_error("E_IO_LAYOUT", E.build_io_contract, bad, {"a": x}, {"y": y}, precision="f16")
    bad = json.loads(json.dumps(base))
    bad["inputs"]["extra_in"] = {"buffer": "in_e", "dtype": "f16", "logical_shape": [1, 1, 1, 1],
                                 "logical_layout": "NCHW", "physical_shape": [1, 1, 1, 1],
                                 "physical_layout": "NHWC", "channel_pad": 1}
    _expect_error("E_IO_EXTRA_ENTRY", E.build_io_contract, bad, {"a": x}, {"y": y}, precision="f16")
    bad = json.loads(json.dumps(base))
    bad["inputs"]["a"]["physical_layout"] = "NCHW"  # same-shape path with no pad unsupported mismatch
    bad["inputs"]["a"].pop("channel_pad")
    _expect_error("E_IO_SHAPE_MISMATCH", E.build_io_contract, bad, {"a": x}, {"y": y},
                  precision="f16")
    _expect_error("E_PRECISION", E.build_io_contract, base, {"a": x}, {"y": y}, precision="int8")
    bad = json.loads(json.dumps(base))
    bad["inputs"]["a"]["dtype"] = "float8e4m3fn"
    _expect_error("E_IO_DTYPE", E.build_io_contract, bad, {"a": x}, {"y": y}, precision="f16")


# ---------------------------------------------------------------- local e2e
@test
def test_local_add_pass_and_report(tmp):
    case, feeds, outs = make_add_case(tmp, model_id="test_add")
    work = os.path.join(tmp, "work_add")
    rep_dir = os.path.join(tmp, "reports_add")
    rep = E.run_case(case, mode="local", work_dir=work, report_dir=rep_dir,
                     write_report=True, timeout=5)
    check(rep["status"] == "pass" and rep["ok"] is True, rep.get("blockers"))
    check(rep["schema"] == E.SCHEMA and rep["id"] == "test_add" and rep["mode"] == "local")
    check(rep["checks"]["golden"]["ok"] and rep["checks"]["golden"]["sha_match"] is True)
    check(rep["checks"]["compile"]["ok"] and rep["checks"]["compile"]["has_compiled"])
    check(rep["checks"]["io_contract"]["ok"])
    loc = rep["checks"]["local"]
    check(loc["ok"] and loc["compare"]["pass"], loc.get("compare"))
    check(loc["max_abs"] == 0.0 and loc["max_ulp"] == 0.0, (loc["max_abs"], loc["max_ulp"]))
    o = loc["compare"]["outputs"][0]
    check(o["name"] == "y" and o["pass_atol_rtol"] and o["pass_ulp"] and o["bitwise_exact"])
    check(o["atol"] == 2e-2 and o["rtol"] == 2e-2 and o["max_ulp_allowed"] == 2)
    # Guard preflight ran strictly (0 ERROR) on materialized ELFs.
    g = rep["checks"]["guard"]
    check(g["ran"] and g["ok"], g)
    check(g["counts"]["errors"] == 0 and g["counts"]["missing_unwaived"] == 0, g["counts"])
    elf = rep["checks"]["elfs"]
    check(elf["ok"] and not elf["missing"] and len(elf["resolved"]) >= 1, elf)
    check(any(e["token"] == "demo_add_f16_add.elf" for e in elf["resolved"]), elf["resolved"])
    # Staging: plan, padded input bin, hex, manifest, runner args.
    st = rep["checks"]["staging"]
    check(st["ran"] and st["ok"], st)
    check(st["inputs"][0]["name"] == "a" and st["inputs"][1]["name"] == "b")
    contract = rep["checks"]["io_contract"]
    in_specs = {s["name"]: s for s in contract["inputs"]}
    # kc-ir io_layout pads channels to align16 (Cp=16): 1*4*4*16*2 = 512 B.
    check(in_specs["a"]["physical_shape"] == [1, 4, 4, 16], in_specs["a"])
    check(in_specs["a"]["channel_pad"] == 16 and in_specs["a"]["pad_extra"] == 13, in_specs["a"])
    check(st["inputs"][0]["payload_bytes"] == 512, st["inputs"][0])
    check(st["inputs"][0]["buffer"] == "in_a" and st["inputs"][1]["buffer"] == "in_b",
          st["inputs"])
    check(st["outputs"][0]["buffer"] == "v_y" and st["outputs"][0]["payload_bytes"] == 512,
          st["outputs"][0])
    check(st["runner_args"] == ["--in-file", "%s:inputs/in_0.bin" % st["inputs"][0]["buffer"],
                                "--in-file", "%s:inputs/in_1.bin" % st["inputs"][1]["buffer"],
                                "--out-file", "v_y:outputs/out_0.bin"], st["runner_args"])
    check(st["consts"] == [] and st["unbound_in_buffers"] == [], st)
    dev_manifest = json.load(open(os.path.join(work, "device", "manifest.json"), encoding="utf-8"))
    check(dev_manifest["plan"]["sha256"] == rep["summary"]["plan_sha256"])
    for ent in dev_manifest["inputs"]:
        raw = open(os.path.join(work, "device", *ent["file"].split("/")), "rb").read()
        check(len(raw) == ent["buffer_size"] and raw[:ent["payload_bytes"]] ==
              E.encode_input(feeds[ent["name"]], in_specs[ent["name"]]))
        check(all(b == 0 for b in raw[ent["payload_bytes"]:]))
        hx = open(os.path.join(work, "device", *ent["hex_file"].split("/")), encoding="ascii").read()
        check(hx.strip() == raw[:ent["payload_bytes"]].hex())
    # Reports written both to work_dir/report.json and report_dir/m1_<id>.json.
    rp = os.path.join(rep_dir, "m1_test_add.json")
    check(os.path.isfile(rp) and os.path.isfile(os.path.join(work, "report.json")))
    disk = json.load(open(rp, encoding="utf-8"))
    check(disk["status"] == "pass" and disk["summary"]["local_pass"] is True)
    check(disk["summary"]["guard_pass"] is True and disk["summary"]["device_pass"] is None)


@test
def test_staging_hex_consts_and_unbound_fail_closed(tmp):
    """Regression: plan hex constants/indices are staged as --in-file; any unbound
    plan `in` buffer fails closed with E_UNBOUND_IN_BUFFER before device staging."""
    rng = np.random.default_rng(3)
    x = rng.uniform(-1, 1, (1, 1, 2, 2)).astype(np.float16)
    y = rng.uniform(-1, 1, (1, 1, 2, 2)).astype(np.float16)
    contract = E.build_io_contract(None, {"x": x}, {"y": y}, precision="f16")
    binding = {"inputs": {"x": {"buffer": "in_x"}},
               "outputs": {"y": {"buffer": "v_y"}}}
    plan = ("buf in_x 128 in\n"
            "buf c_idx 4104 in\n"
            "buf c_w 4096 in\n"
            "buf v_y 4096 out\n")
    work = os.path.join(tmp, "work_hex")
    os.makedirs(work, exist_ok=True)
    plan_path = os.path.join(work, "plan.xkg")
    with open(plan_path, "w", encoding="utf-8") as fh:
        fh.write(plan)
    raw_idx = bytes([0, 1, 2, 3])
    raw_w = bytes(range(16))
    compiled = {"bufs": {
        "in_x": {"size": 128, "init": "in"},
        "c_idx": {"size": 4104, "init": "hex:" + raw_idx.hex()},
        "c_w": {"size": 4096, "init": "hex:" + raw_w.hex()},
        "v_y": {"size": 4096, "init": "out"},
    }}
    st = E.stage_device_artifacts("hex_case", work, plan_path, plan, {}, contract, binding,
                                  {"x": x}, compiled=compiled)
    check(st["unbound_in_buffers"] == [], st)
    check([c["buffer"] for c in st["consts"]] == ["c_idx", "c_w"], st["consts"])
    check(st["runner_args"] == [
        "--in-file", "in_x:inputs/in_0.bin",
        "--in-file", "c_idx:consts/c_idx.bin",
        "--in-file", "c_w:consts/c_w.bin",
        "--out-file", "v_y:outputs/out_0.bin"], st["runner_args"])
    # Padded constant files contain the compiled raw bytes followed by zeros.
    for ent, raw in ((st["consts"][0], raw_idx), (st["consts"][1], raw_w)):
        p = os.path.join(work, "device", *ent["file"].split("/"))
        blob = open(p, "rb").read()
        check(len(blob) == ent["buffer_size"] == ent["padded_bytes"], (len(blob), ent))
        check(ent["payload_bytes"] == len(raw) and ent["sha256"] == E.sha256_bytes(blob), ent)
        check(blob[:len(raw)] == raw and all(b == 0 for b in blob[len(raw):]), ent["buffer"])
    manifest = json.load(open(os.path.join(work, "device", "manifest.json"), encoding="utf-8"))
    check(manifest["consts"] == st["consts"] and not manifest["unbound_in_buffers"])
    # End-to-end with a mock device: constants are pushed and passed via --in-file.
    fake = FakeDevice()
    fake.outputs_physical = [_physical_output_bytes(contract["outputs"][0], y)]
    res = E.run_device("hex_case", work, st, {"elf_dir_abs": work}, contract, {"y": y},
                       precision="f16", runner=os.path.abspath(__file__),
                       probe_fn=lambda adb, serial: {"ok": True},
                       adb_run_fn=fake)
    check(res["ok"] is True and res["compare"]["pass"] is True, res.get("error"))
    for marker in ("--in-file in_x:inputs/in_0.bin", "--in-file c_idx:consts/c_idx.bin",
                   "--in-file c_w:consts/c_w.bin", "--out-file v_y:outputs/out_0.bin"):
        check(marker in (fake.run_cmd or ""), "missing %r in %r" % (marker, fake.run_cmd))
    dsts = [c[2] for c in fake.calls if c[0] == "push"]
    check(any(d.endswith("/consts/c_idx.bin") for d in dsts), dsts)
    check(any(d.endswith("/consts/c_w.bin") for d in dsts), dsts)
    check(sum(1 for c in fake.calls if c[0] == "pull") == 1)

    # Fail-closed: missing compiled hex for a non-input in-buffer, and no partial staging.
    shutil.rmtree(os.path.join(work, "device"), ignore_errors=True)
    bad = {"bufs": {k: dict(v) for k, v in compiled["bufs"].items()}}
    bad["bufs"]["c_idx"]["init"] = "zero"
    try:
        E.stage_device_artifacts("hex_case", work, plan_path, plan, {}, contract, binding,
                                 {"x": x}, compiled=bad)
    except E.ModelE2EError as exc:
        check(exc.code == "E_UNBOUND_IN_BUFFER" and "c_idx" in str(exc.details),
              (exc.code, exc.details))
    else:
        raise AssertionError("unbound in-buffer c_idx accepted")
    check(not os.path.exists(os.path.join(work, "device")), "failed staging left artifacts")
    # No compiled metadata at all -> also fail-closed.
    _expect_error("E_UNBOUND_IN_BUFFER", E.stage_device_artifacts, "hex_case", work,
                  plan_path, plan, {}, contract, binding, {"x": x})
    # Compiled hex longer than plan buffer and malformed hex both fail closed.
    for init in ("hex:" + (b"\x00" * 4097).hex(), "hex:zz"):
        bad2 = {"bufs": {k: dict(v) for k, v in compiled["bufs"].items()}}
        bad2["bufs"]["c_w"]["init"] = init
        _expect_error("E_UNBOUND_IN_BUFFER", E.stage_device_artifacts, "hex_case", work,
                      plan_path, plan, {}, contract, binding, {"x": x}, compiled=bad2)
        check(not os.path.exists(os.path.join(work, "device")))


@test
def test_staging_splits_large_plan_for_instantiate_limit(tmp):
    """Regression: plans above 4096 nodes must execute as sequential
    --split-nodes 3000 segments; a single midaGraphInstantiate over ~7.1k nodes
    crashes the runner (mobilenetv2 11380 nodes SIGSEGV, 2026-12-22)."""
    rng = np.random.default_rng(5)
    x = rng.uniform(-1, 1, (1, 1, 2, 2)).astype(np.float16)
    y = rng.uniform(-1, 1, (1, 1, 2, 2)).astype(np.float16)
    contract = E.build_io_contract(None, {"x": x}, {"y": y}, precision="f16")
    binding = {"inputs": {"x": {"buffer": "in_x"}},
               "outputs": {"y": {"buffer": "v_y"}}}
    plan = "buf in_x 128 in\nbuf v_y 512 out\n"
    plan += "".join("node n%d demo_add_f16 add\n" % i for i in range(4097))
    work = os.path.join(tmp, "work_split")
    os.makedirs(work, exist_ok=True)
    plan_path = os.path.join(work, "plan.xkg")
    with open(plan_path, "w", encoding="utf-8") as fh:
        fh.write(plan)
    st = E.stage_device_artifacts("split_case", work, plan_path, plan, {}, contract,
                                  binding, {"x": x})
    check(st["plan_node_count"] == 4097 and st["split_nodes"] == 3000, st)
    check(st["runner_args"][-3:] == ["--split-nodes", "3000", "--no-inspect"],
          st["runner_args"])
    manifest = json.load(open(os.path.join(work, "device", "manifest.json"), encoding="utf-8"))
    check(manifest["split_nodes"] == 3000 and manifest["plan_node_count"] == 4097, manifest)
    # <=4096 nodes stays a single graph (matches historical M1 plans).
    plan_small = "buf in_x 128 in\nbuf v_y 512 out\n"
    plan_small += "".join("node n%d demo_add_f16 add\n" % i for i in range(100))
    st2 = E.stage_device_artifacts("small_case", work, plan_path, plan_small, {}, contract,
                                   binding, {"x": x})
    check(st2["split_nodes"] == 0 and "--split-nodes" not in st2["runner_args"], st2)


@test
def test_staging_uses_in_list_when_in_args_exceed_argv_limit(tmp):
    """Regression: many --in-file pairs (tinyyolov2: 2128 files, ~149KB) exceed
    Linux MAX_ARG_STRLEN in one adb shell argv; staging must switch to a pushed
    `--in-list inlist.txt` file. Device runtime validation checks list entries
    against staged inputs/consts (covered by the run_device validation code)."""
    rng = np.random.default_rng(7)
    x = rng.uniform(-1, 1, (1, 1, 2, 2)).astype(np.float16)
    y = rng.uniform(-1, 1, (1, 1, 2, 2)).astype(np.float16)
    contract = E.build_io_contract(None, {"x": x}, {"y": y}, precision="f16")
    binding = {"inputs": {"x": {"buffer": "in_x"}},
               "outputs": {"y": {"buffer": "v_y"}}}
    n_const = 1000
    lines = ["buf in_x 128 in", "buf v_y 512 out"]
    compiled_bufs = {"in_x": {"size": 128, "init": "in"},
                     "v_y": {"size": 512, "init": "out"}}
    for i in range(n_const):
        nm = "c_%04d_const" % i
        lines.append("buf %s 16 in" % nm)
        compiled_bufs[nm] = {"size": 16, "init": "hex:" + ("%02x" % (i & 0xff)) * 8}
    plan = "\n".join(lines) + "\n"
    work = os.path.join(tmp, "work_inlist")
    os.makedirs(work, exist_ok=True)
    plan_path = os.path.join(work, "plan.xkg")
    with open(plan_path, "w", encoding="utf-8") as fh:
        fh.write(plan)
    st = E.stage_device_artifacts("inlist_case", work, plan_path, plan, {}, contract,
                                  binding, {"x": x}, compiled={"bufs": compiled_bufs})
    check(st["in_file_count"] == n_const + 1, st.get("in_file_count"))
    check(st["in_arg_bytes"] > 32768 and st["in_list"] is not None, st.get("in_arg_bytes"))
    check(st["runner_args"][:2] == ["--in-list", "inlist.txt"], st["runner_args"])
    check(all(tok not in ("--in-file",) for tok in st["runner_args"]), st["runner_args"])
    check(st["runner_args"][-2:] == ["--out-file", "v_y:outputs/out_0.bin"], st["runner_args"])
    lp = os.path.join(work, "device", "inlist.txt")
    check(os.path.isfile(lp), lp)
    rows = [ln.split() for ln in open(lp, encoding="ascii")
            if ln.strip() and not ln.startswith("#")]
    check(len(rows) == n_const + 1, len(rows))
    check(["in_x", "inputs/in_0.bin"] in rows, rows[:2])
    manifest = json.load(open(os.path.join(work, "device", "manifest.json"), encoding="utf-8"))
    check(manifest["in_list"]["file"] == "inlist.txt"
          and manifest["in_list"]["entries"] == n_const + 1, manifest.get("in_list"))
    cmd = E.build_device_command("/data/local/tmp/fsr4_npu/m/x",
                                 "/data/local/tmp/fsr4_npu/m/xmnpu_kgraph_run",
                                 st["runner_args"], 150)
    check(len(cmd) < 4096 and "--in-list inlist.txt" in cmd, len(cmd))


@test
def test_tolerance_default_passes_and_strict_ulp_rejects_5ulp(tmp):
    # Golden differs by 5 f16 ULP: |diff| <= 2e-2+2e-2*|ref| passes.
    # M1 default gate (lead 2026-12-21) is atol/rtol -> PASS, with ULP>2 reported;
    # --strict-ulp additionally requires max_ulp<=2 on |ref|>=1e-3 -> FAIL and device gated.
    def mut(outs):
        return {"y": _nextafter_ulps(outs["y"], 5)}
    case, feeds, outs = make_add_case(tmp, model_id="test_add_5ulp", golden_mutate=mut)
    work = os.path.join(tmp, "work_5ulp")
    rep = E.run_case(case, mode="local", work_dir=work, report_dir=None, write_report=False)
    check(rep["status"] == "pass" and rep["ok"] is True, rep.get("blockers"))
    loc = rep["checks"]["local"]
    check(loc["ran"] and loc["ok"] is True)
    cmp = loc["compare"]
    o = cmp["outputs"][0]
    check(cmp["pass"] is True and o["pass"] is True and o["pass_atol_rtol"] is True
          and o["pass_ulp"] is False and o["pass_ulp_nonzero"] is False
          and o["pass_ulp_all"] is False,
          (cmp["pass"], o["pass_atol_rtol"], o["pass_ulp"], o["max_ulp"]))
    check(o["max_ulp"] >= 5 and o["max_ulp_all"] >= 5 and o["max_ulp_allowed"] == 2, o)
    check(o["ulp_target"] == 2 and o["ulp_domain_min_abs"] == 1e-3, o)
    check(o["ulp_nonzero"]["gt_target_count"] > 0 and o["ulp_nonzero"]["pass"] is False, o)
    check(o["ulp_near_zero"]["abs_ref_lt"] == 1e-3 and o["ulp_near_zero"].get("note"), o)
    check(o["max_abs"] <= 0.02 + 0.02 * float(np.max(np.abs(outs["y"]))), o)
    check(rep["tolerance"]["strict_ulp"] is False and rep["tolerance"]["basis"] == "atol_rtol")
    check(rep["tolerance"]["gate"] == "atol_rtol", rep["tolerance"])
    check(rep["summary"]["tolerance"]["gate"] == "atol_rtol")
    check(rep["summary"]["compare"]["pass"] is True)

    # Strict ULP mode fails local and must prevent any device access.
    work_s = os.path.join(tmp, "work_5ulp_strict")
    rep_s = E.run_case(case, mode="local", work_dir=work_s, report_dir=None,
                       write_report=False, strict_ulp=True)
    check(rep_s["status"] == "fail" and rep_s["ok"] is False)
    loc_s = rep_s["checks"]["local"]
    o_s = loc_s["compare"]["outputs"][0]
    check(o_s["pass"] is False and o_s["pass_atol_rtol"] is True
          and o_s["pass_ulp_nonzero"] is False, o_s)
    check(loc_s["compare"]["pass"] is False and rep_s["tolerance"]["strict_ulp"] is True)
    check(rep_s["tolerance"]["basis"] == "atol_rtol+strict_ulp", rep_s["tolerance"])
    codes_s = [b["code"] for b in rep_s["blockers"]]
    check("E_LOCAL_MISMATCH" in codes_s, codes_s)
    check(rep_s["checks"]["elfs"]["ran"] and rep_s["checks"]["guard"]["ran"],
          "guard still runs after local fail")
    check(rep_s["checks"]["staging"]["ran"] and rep_s["checks"]["staging"]["ok"])

    # Legacy strict expectation is preserved when explicitly requested.
    codes = [b["code"] for b in rep_s["blockers"]]
    check("E_LOCAL_MISMATCH" in codes, codes)
    rep_legacy = E.run_case(case, mode="local", work_dir=os.path.join(tmp, "work_5ulp_legacy"),
                            report_dir=None, write_report=False, strict_ulp=True)
    check(rep_legacy["status"] == "fail", rep_legacy.get("status"))
    # Default mode does not gate ULP on the all-element near-zero domain.
    check(loc["compare"]["pass_ulp_target"] is False and loc["compare"]["pass_ulp_all"] is False)
    # In device mode the failed strict local gate must prevent any device access.
    fake = FakeDevice()
    probe_calls = []

    def probe(adb, serial):
        probe_calls.append((adb, serial))
        return {"ok": True}
    rep2 = E.run_case(case, mode="device", strict_ulp=True,
                      work_dir=os.path.join(tmp, "work_5ulp_dev"),
                      report_dir=None, write_report=False, probe_fn=probe, adb_run_fn=fake,
                      runner=os.path.abspath(__file__), timeout=5)
    check(rep2["status"] == "fail" and rep2["ok"] is False)
    check(not probe_calls and not fake.calls, "device gate breached: probe=%r adb=%r" % (
        probe_calls, fake.calls[:2]))
    check(rep2["checks"]["device"].get("skipped_reason") and not rep2["checks"]["device"].get("ran"))
    codes2 = [b["code"] for b in rep2["blockers"]]
    check("E_DEVICE_GATE" in codes2, codes2)


@test
def test_tolerance_policy_near_zero_and_fail_count(tmp):
    pol = E.make_tolerance_policy("f16")
    check(pol["atol"] == 2e-2 and pol["rtol"] == 2e-2 and pol["strict_ulp"] is False, pol)
    pol_s = E.make_tolerance_policy("f16", strict_ulp=True)
    check(pol_s["strict_ulp"] is True and pol_s["ulp_target"] == 2
          and pol_s["ulp_domain_min_abs"] == 1e-3, pol_s)
    # Non-zero domain violation: 5 ULP at 1.0 -> default pass, strict fail with fail_count.
    ref = {"y": np.array([[1.0, 2.0, 1e-4]], dtype=np.float16)}
    bad_vals = np.array([[1.0, 2.0, 1e-4]], dtype=np.float16)
    bad_vals[0, 0] = _nextafter_ulps(bad_vals[0, 0], 3)
    bad_vals[0, 1] = _nextafter_ulps(bad_vals[0, 1], 3)
    bad_vals[0, 2] = np.float16(2e-4)
    bad = {"y": bad_vals}
    d = E.compare_outputs_policy(ref, bad, pol)
    check(d["pass"] is True and d["pass_atol_rtol"] is True and d["pass_ulp_target"] is False,
          d)
    o = d["outputs"][0]
    check(o["pass_ulp"] is False and o["ulp_nonzero"]["gt_target_count"] == 2, o)
    check(o["ulp_nonzero"]["count"] == 2 and o["ulp_near_zero"]["count"] == 1, o)
    # Near-zero/subnormal inflation: huge all-element ULP at ref=1e-4 (diff 1e-4)
    # must NOT fail the default gate and must not fail strict ULP outside the domain.
    ref2 = {"y": np.array([[0.0, 1e-4, 3.0]], dtype=np.float16)}
    tst2 = {"y": np.array([[0.0, 2e-4, 3.0]], dtype=np.float16)}
    d2s = E.compare_outputs_policy(ref2, tst2, pol_s)
    o2 = d2s["outputs"][0]
    check(d2s["pass"] is True and o2["pass"] is True, o2)
    check(o2["ulp_nonzero"]["gt_target_count"] == 0 and o2["ulp_nonzero"]["count"] == 1, o2)
    check(o2["max_ulp_all"] > 2 and o2["max_ulp_all"] == o2["max_ulp"], o2)
    check(o2["ulp_near_zero"]["count"] == 2, o2)
    # Atol/rtol failure on non-zero domain: default and strict both fail.
    ref3 = {"y": np.array([[1.0, 3.0]], dtype=np.float16)}
    tst3 = {"y": np.array([[1.5, 3.0]], dtype=np.float16)}
    d3 = E.compare_outputs_policy(ref3, tst3, pol)
    o3 = d3["outputs"][0]
    check(d3["pass"] is False and o3["pass"] is False and o3["pass_atol_rtol"] is False, o3)
    check(o3["fail_count"] >= 1 and d3["fail_count"] >= 1, o3)
    # Extra/missing output keys fail regardless.
    d4 = E.compare_outputs_policy(ref3, {"z": tst3["y"]}, pol)
    check(d4["pass"] is False and d4["missing_outputs"] and d4["extra_outputs"], d4)


@test
def test_nan_inf_aggregation_and_undefined_ulp(tmp):
    """All-NaN/NaN-mixed outputs must not be summarized as max_abs=0 / pass."""
    pol = E.make_tolerance_policy("f16")
    ref = {"y": np.array([1.0, 2.0, 3.0], dtype=np.float16)}
    tst = {"y": np.array([np.nan, np.inf, 3.0], dtype=np.float16)}
    d = E.compare_outputs_policy(ref, tst, pol)
    o = d["outputs"][0]
    check(d["pass"] is False and o["pass"] is False and o["pass_atol_rtol"] is False, o)
    check(o["nan_ref"] == 0 and o["nan_test"] == 1 and o["inf_ref"] == 0
          and o["inf_test"] == 1 and o["finite_count"] == 1
          and o["nonfinite_count"] == 2 and o["nan_mismatch"] == 1
          and o["inf_mismatch"] == 1 and o["nonfinite_mismatch"] == 2, o)
    check(o["nonfinite"]["test"]["nan"] == 1 and o["nonfinite"]["test"]["inf"] == 1
          and o["nonfinite"]["pairs"]["finite"] == 1, o["nonfinite"])
    check(d["nan_test"] == 1 and d["inf_test"] == 1 and d["finite_count"] == 1
          and d["nonfinite_count"] == 2, d)

    # All-NaN output against finite golden: undefined numeric metrics -> None,
    # not 0.0; NaN/Inf counts and ULP raw sentinel stay available.
    ref2 = {"y": np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float16)}
    tst2 = {"y": np.full(4, np.nan, dtype=np.float16)}
    d2 = E.compare_outputs_policy(ref2, tst2, pol)
    o2 = d2["outputs"][0]
    check(d2["pass"] is False and o2["pass"] is False, o2)
    for k in ("max_abs", "mean_abs", "max_rel", "max_ulp", "max_ulp_all",
              "mean_ulp", "max_ulp_nonzero"):
        check(o2[k] is None, (k, o2[k]))
    for k in ("max_abs", "max_ulp", "max_ulp_all", "max_ulp_nonzero"):
        check(d2[k] is None, (k, d2[k]))
    check(o2["no_finite_pairs"] is True and o2["finite_ref"] == 4
          and o2["finite_test"] == 0 and o2["finite_count"] == 0
          and o2["nonfinite_count"] == 4 and o2["nan_test"] == 4
          and o2["nonfinite_mismatch"] == 4, o2)
    check(o2["ulp_nonzero"]["count"] == 0 and o2["ulp_nonzero"]["pass"] is False, o2)
    check(o2["ulp_raw_max_ulp"] == float(2 ** 53), o2.get("ulp_raw_max_ulp"))
    check(d2["nan_test"] == 4 and d2["nonfinite_mismatch"] == 4
          and d2["nonfinite"]["pairs"]["finite"] == 0, d2)

    # Even NaN==NaN everywhere does not silently pass a numeric gate, but the
    # bitwise-exact policy still uses exact equality as documented.
    ref3 = {"y": np.full(2, np.nan, dtype=np.float16)}
    d3 = E.compare_outputs_policy(ref3, {"y": ref3["y"].copy()}, pol)
    check(d3["pass"] is False and d3["outputs"][0]["no_finite_pairs"] is True
          and d3["nonfinite_mismatch"] == 0, d3["outputs"][0])


@test
def test_declared_model_tolerance_and_report(tmp):
    """Lead 2026-12-21 ruling: mobilenetv2 atol=0.05/rtol=0.02, other 4 default 2e-2,
    with ruling basis + kc-ir f16 reference data in report and models.json."""
    pm = E.make_tolerance_policy("f16", model_id="mobilenetv2")
    check(pm["atol"] == 0.05 and pm["rtol"] == 0.02 and pm["gate"] == "atol_rtol", pm)
    check(pm["model"] == "mobilenetv2" and pm["declared"] is True, pm)
    check("0.0365" in pm["f16_reference_note"] and "not a lowering bug" in pm["f16_reference_note"])
    check(pm["kc_ir_f16_reference"]["max_abs"] == 0.0365, pm["kc_ir_f16_reference"])
    check(E.make_tolerance_policy("f16", strict_ulp=True, model_id="mobilenetv2")["gate"]
          .startswith("atol_rtol AND max_ulp"), "strict gate")
    for mid in ("mnist", "super_resolution", "squeezenet11", "resnet18_v2"):
        p = E.make_tolerance_policy("f16", model_id=mid)
        check(p["atol"] == 2e-2 and p["rtol"] == 2e-2 and p["declared"] is True, (mid, p))
    default = E.make_tolerance_policy("f16")
    check(default["atol"] == 2e-2 and default["declared"] is False and default["model"] == "default")
    rep = E.run_case(E.default_case("mobilenetv2"), mode="dry_run",
                     work_dir=os.path.join(tmp, "mobile_dry"), report_dir=None,
                     write_report=False)
    check(rep["tolerance"]["atol"] == 0.05 and rep["tolerance"]["rtol"] == 0.02, rep["tolerance"])
    check("0.0365" in rep["tolerance"]["f16_reference_note"], "report f16_reference_note")
    check(rep["tolerance"]["kc_ir_f16_reference"]["other_m1_models_failures"] == 0)
    st = rep["summary"]["tolerance"]
    check(st["gate"] == "atol_rtol" and st["atol"] == 0.05 and st["rtol"] == 0.02, st)
    check("0.0365" in st["f16_reference_note"], "summary f16_reference_note")
    disk = json.load(open(os.path.join(tmp, "mobile_dry", "report.json"), encoding="utf-8"))
    check(disk["tolerance"]["atol"] == 0.05 and disk["summary"]["tolerance"]["atol"] == 0.05)
    mj = json.load(open(os.path.join(E.ROOT, "models", "models.json"), encoding="utf-8"))
    for mid in E.TARGET_MODELS:
        tol = mj["models"][mid]["tolerance"]
        check(tol["gate"] == "atol_rtol" and tol["ulp_metrics_retained"] is True, (mid, tol))
        exp_atol = 0.05 if mid == "mobilenetv2" else 2e-2
        check(tol["atol"] == exp_atol and tol["rtol"] == 2e-2, (mid, tol))
        check(bool(tol["f16_reference_note"]), mid)
    check(mj["models"]["mobilenetv2"]["tolerance"]["kc_ir_f16_reference"]["max_abs"] == 0.0365)


# ---------------------------------------------------------------- mocked device
def _device_kwargs_for(case, feeds, outs, fake):
    """Build physical output payloads for FakeDevice from the case's Add model."""
    # Match kc-ir's P1 io_layout: channel_align=16 (Cp=16).
    contract = E.build_io_contract({"channel_align": 16}, feeds, outs, precision="f16")
    fake.outputs_physical = [_physical_output_bytes(spec, outs[spec["name"]])
                             for spec in contract["outputs"]]
    return dict(probe_fn=lambda adb, serial: {"ok": True, "adb": adb, "serial": serial},
                adb_run_fn=fake, runner=os.path.abspath(__file__), timeout=5)


@test
def test_device_mock_pass(tmp):
    case, feeds, outs = make_add_case(tmp, model_id="test_dev_add")
    fake = FakeDevice()
    kw = _device_kwargs_for(case, feeds, outs, fake)
    work = os.path.join(tmp, "work_dev")
    rep_dir = os.path.join(tmp, "reports_dev")
    t0 = time.perf_counter()
    rep = E.run_case(case, mode="device", work_dir=work, report_dir=rep_dir,
                     write_report=True, **kw)
    check(rep["status"] == "pass" and rep["ok"] is True, rep.get("blockers"))
    dev = rep["checks"]["device"]
    check(dev["ran"] and dev["ok"] and dev["blocked"] is False, dev)
    check(dev["compare"]["pass"] and dev["max_abs"] == 0.0 and dev["max_ulp"] == 0.0, dev["compare"])
    check(rep["summary"]["device_pass"] is True and rep["summary"]["guard_pass"] is True)
    check(rep["summary"]["compare"]["pass"] is True)
    # Device run happened exactly once under su + flock + timeout, inside the allowed root.
    check(fake.run_calls == 1, "expected one guarded run, got %d" % fake.run_calls)
    cmd = fake.run_cmd
    check(cmd and cmd.startswith('su -c "{ flock -x 0; cd /data/local/tmp/fsr4_npu/'),
          "bad guarded command: %r" % (cmd,))
    for marker in ("timeout 5 ", "LD_LIBRARY_PATH=", "--plan plan.xkg --elf-dir elfs",
                   "--in-file ", "--out-file v_y:outputs/out_0.bin",
                   "0< /data/local/tmp/fsr4_npu/.devlock"):
        check(marker in cmd, "missing %r in %r" % (marker, cmd))
    check("--out-file v_y:outputs/out_0.bin" in cmd, cmd)
    # Pushed artifacts: runner, plan, 2 inputs, 1 ELF; pulled 1 output.
    kinds = [c[0] for c in fake.calls]
    check(kinds.count("push") == 5, "push count=%d calls=%r" % (kinds.count("push"), fake.calls[:3]))
    check(sum(1 for c in fake.calls if c[0] == "pull") == 1)
    dsts = [c[2] for c in fake.calls if c[0] == "push"]
    check(any(d.endswith("/xmnpu_kgraph_run") for d in dsts), dsts)
    check(any(d.endswith("/plan.xkg") for d in dsts), dsts)
    check(any("/inputs/in_0.bin" in d for d in dsts) and any("/inputs/in_1.bin" in d for d in dsts), dsts)
    check(any(d.endswith("/elfs/demo_add_f16_add.elf") for d in dsts), dsts)
    # Work dir artifacts & report JSON.
    check(os.path.isfile(os.path.join(work, "device", "device.log")))
    check(os.path.isfile(os.path.join(work, "device", "outputs", "out_0.bin")))
    disk = json.load(open(os.path.join(rep_dir, "m1_test_dev_add.json"), encoding="utf-8"))
    check(disk["status"] == "pass" and disk["checks"]["device"]["ok"] is True)
    check(disk["checks"]["device"]["command"] == cmd)
    check(all(step.get("rc") == 0 for step in disk["checks"]["device"]["steps"]))


@test
def test_device_mock_all_nan_failure_report_aggregation(tmp):
    """A device run whose logical output is all-NaN must keep failure + NaN
    counts and expose device metrics as None with device_ran=True."""
    case, feeds, outs = make_add_case(tmp, model_id="test_dev_nan")
    fake = FakeDevice()
    nan_outs = {k: np.full_like(v, np.nan) for k, v in outs.items()}
    kw = _device_kwargs_for(case, feeds, nan_outs, fake)
    rep_dir = os.path.join(tmp, "reports_nan")
    rep = E.run_case(case, mode="device", work_dir=os.path.join(tmp, "work_nan"),
                     report_dir=rep_dir, write_report=True, **kw)
    check(rep["status"] == "fail" and rep["ok"] is False, rep.get("summary"))
    check(fake.run_calls == 1, fake.run_calls)
    dev = rep["checks"]["device"]
    check(dev["ran"] is True and dev["ok"] is False, dev)
    check(dev["nan_test"] == 48 and dev["nan_ref"] == 0
          and dev["finite_count"] == 0 and dev["nonfinite_count"] == 48
          and dev["nonfinite_mismatch"] == 48, dev)
    for key in ("max_abs", "max_ulp", "max_ulp_nonzero"):
        check(dev.get(key) is None, (key, dev.get(key)))
    s = rep["summary"]
    check(s["device_ran"] is True and s["device_pass"] is False
          and s["device_nan_test"] == 48 and s["device_nan_ref"] == 0
          and s["device_nonfinite_mismatch"] == 48, s)
    for key in ("device_max_abs", "device_max_ulp", "device_max_ulp_nonzero"):
        check(key in s and s[key] is None, (key, s.get(key)))
    check("nan_test=48" in rep["checks"]["device"].get("error", ""),
          rep["checks"]["device"].get("error"))
    disk = json.load(open(os.path.join(rep_dir, "m1_test_dev_nan.json"), encoding="utf-8"))
    check(disk["summary"]["device_max_abs"] is None
          and disk["summary"]["device_nan_test"] == 48, disk["summary"])
    out0 = disk["checks"]["device"]["outputs"][0]
    check(out0["nan_count"] == 48 and out0["min"] is None and out0["max"] is None, out0)


@test
def test_device_root_lost_blocks_without_writes(tmp):
    case, feeds, outs = make_add_case(tmp, model_id="test_dev_noroot")
    fake = FakeDevice()
    kw = _device_kwargs_for(case, feeds, outs, fake)
    calls = []

    def probe_noroot(adb, serial):
        calls.append((adb, serial))
        return {"ok": False, "reason": "E_DEVICE_ROOT_UNAVAILABLE: su -c id did not return uid=0; "
                                       "device root may be lost after reboot -- stop"}
    kw["probe_fn"] = probe_noroot
    rep = E.run_case(case, mode="device", work_dir=os.path.join(tmp, "work_noroot"),
                     report_dir=None, write_report=False, **kw)
    check(rep["status"] == "blocked" and rep["ok"] is False, rep.get("summary"))
    dev = rep["checks"]["device"]
    check(dev["blocked"] is True and dev["ran"] is False and dev["ok"] is False)
    check("E_DEVICE_ROOT_UNAVAILABLE" in str(dev.get("blocked_reason")), dev.get("blocked_reason"))
    check(len(calls) == 1, "probe count %d" % len(calls))
    check(fake.calls == [] and fake.run_calls == 0, "no adb write/run allowed after root loss: %r" % (
        fake.calls[:2],))
    codes = [b["code"] for b in rep["blockers"]]
    check("E_DEVICE_BLOCKED" in codes, codes)


@test
def test_device_runner_missing_blocks_before_probe(tmp):
    case, feeds, outs = make_add_case(tmp, model_id="test_dev_norunner")
    fake = FakeDevice()
    kw = _device_kwargs_for(case, feeds, outs, fake)
    probe_calls = []

    def probe(adb, serial):
        probe_calls.append(1)
        return {"ok": True}
    kw["probe_fn"] = probe
    kw["runner"] = os.path.join(tmp, "no_such_runner")
    rep = E.run_case(case, mode="device", work_dir=os.path.join(tmp, "work_norunner"),
                     report_dir=None, write_report=False, **kw)
    check(rep["status"] == "blocked" and rep["ok"] is False)
    check(rep["checks"]["device"]["blocked"] is True)
    check("E_RUNNER_MISSING" in rep["checks"]["device"]["blocked_reason"])
    check(not probe_calls and not fake.calls, "must not probe/push without runner")


@test
def test_device_runner_failure_no_retry(tmp):
    case, feeds, outs = make_add_case(tmp, model_id="test_dev_timeout")
    fake = FakeDevice(run_timeout=True)
    kw = _device_kwargs_for(case, feeds, outs, fake)
    rep = E.run_case(case, mode="device", work_dir=os.path.join(tmp, "work_timeout"),
                     report_dir=None, write_report=False, **kw)
    check(rep["status"] == "fail" and rep["ok"] is False)
    dev = rep["checks"]["device"]
    check(dev["ran"] is True and dev["ok"] is False and dev["timeout"] is True, dev)
    check(fake.run_calls == 1, "runner must not be retried (run_calls=%d)" % fake.run_calls)
    check(not any(c[0] == "pull" for c in fake.calls), "no pull after timeout")
    check("runner failed" in str(dev.get("error")), dev.get("error"))
    codes = [b["code"] for b in rep["blockers"]]
    check("E_DEVICE_FAIL" in codes, codes)
    # Non-zero runner return follows the same no-retry path.
    fake2 = FakeDevice(run_rc=7)
    kw2 = _device_kwargs_for(case, feeds, outs, fake2)
    rep2 = E.run_case(case, mode="device", work_dir=os.path.join(tmp, "work_rc7"),
                      report_dir=None, write_report=False, **kw2)
    check(rep2["status"] == "fail" and rep2["checks"]["device"]["rc"] == 7)
    check(fake2.run_calls == 1, "runner retried on non-zero rc")


@test
def test_device_output_mismatch_fails(tmp):
    case, feeds, outs = make_add_case(tmp, model_id="test_dev_mismatch")
    fake = FakeDevice()
    kw = _device_kwargs_for(case, feeds, outs, fake)
    # Device returns wrong payload: same shape, values shifted beyond tolerance.
    bad = {"y": (outs["y"] + np.float16(0.5)).astype(np.float16)}
    contract = E.build_io_contract({"channel_align": 16}, feeds, bad, precision="f16")
    fake.outputs_physical = [_physical_output_bytes(spec, bad[spec["name"]])
                             for spec in contract["outputs"]]
    rep = E.run_case(case, mode="device", work_dir=os.path.join(tmp, "work_devbad"),
                     report_dir=None, write_report=False, **kw)
    check(rep["status"] == "fail" and rep["ok"] is False)
    dev = rep["checks"]["device"]
    check(dev["ran"] and dev["ok"] is False and dev["compare"]["pass"] is False, dev.get("compare"))
    check("device output mismatch" in str(dev.get("error")), dev.get("error"))
    codes = [b["code"] for b in rep["blockers"]]
    check("E_DEVICE_FAIL" in codes, codes)
    check(rep["summary"]["device_pass"] is False)


# ---------------------------------------------------------------- safety & errors
@test
def test_safety_and_validation(tmp):
    # Remote root confinement.
    check(E._validate_remote_root("/data/local/tmp/fsr4_npu/xmnpu/m1_e2e/") ==
          "/data/local/tmp/fsr4_npu/xmnpu/m1_e2e")
    for bad_root in ("/system", "/data/local/tmp/fsr4_npu/../system", "/vendor",
                     "/data/local/tmp/fsr4_npu/a b", "/data/local/tmp/other"):
        try:
            E._validate_remote_root(bad_root)
        except E.ModelE2EError as exc:
            check(exc.code == "E_UNSAFE_REMOTE_ROOT", (bad_root, exc.code))
        else:
            raise AssertionError("unsafe remote root accepted: %r" % (bad_root,))
    cmd = E.build_device_command("/data/local/tmp/fsr4_npu/x/a", "/data/local/tmp/fsr4_npu/x/r",
                                 ["--in-file", "in_a:inputs/in_0.bin"], 30)
    check("flock -x 0" in cmd and "/data/local/tmp/fsr4_npu/.devlock" in cmd and "timeout 30" in cmd)
    for bad_tok in ("in_a;rm -rf /", "a b", "x$(id)", "x`id`", "x|y", "../x"):
        try:
            E.build_device_command("/data/local/tmp/fsr4_npu/x/a", "/data/local/tmp/fsr4_npu/x/r",
                                   ["--in-file", bad_tok], 30)
        except E.ModelE2EError as exc:
            check(exc.code == "E_UNSUPPORTED_NAME", (bad_tok, exc.code))
        else:
            raise AssertionError("unsafe arg accepted: %r" % (bad_tok,))
    # Protected directories cannot be wiped by _reset_dir.
    for p in (E.ROOT, E.HERE, E.MODELS_DIR, E.REPORTS_DIR, "/"):
        try:
            E._reset_dir(p)
        except ValueError:
            pass
        else:
            raise AssertionError("_reset_dir allowed protected path %r" % p)
    # Staging entries embedded in the remote command are validated again before any device
    # access (buffer names, path traversal, shell metacharacters).
    case, feeds, outs = make_add_case(tmp, model_id="test_dev_unsafe")
    fake = FakeDevice()
    kw = _device_kwargs_for(case, feeds, outs, fake)
    work_unsafe = os.path.join(tmp, "work_unsafe")
    good = E.run_case(case, mode="local", work_dir=work_unsafe,
                      report_dir=None, write_report=False)
    check(good["status"] == "pass", good.get("blockers"))
    contract = E.build_io_contract(None, feeds, outs, precision="f16")
    calls = []
    for bad_ent in ({"buffer": "in_a;rm", "file": "inputs/in_0.bin"},
                    {"buffer": "in_a", "file": "../escape.bin"},
                    {"buffer": "in_a", "file": "inputs/in_0.bin;x"}):
        staging = {"device_dir_abs": os.path.join(work_unsafe, "device"),
                   "inputs": [bad_ent], "outputs": [], "elfs": []}
        try:
            E.run_device(case.id, work_unsafe, staging, {"elf_dir_abs": work_unsafe},
                         contract, outs, precision="f16",
                         probe_fn=lambda a, s: calls.append(("probe", a, s)) or {"ok": True},
                         adb_run_fn=lambda *a, **k: calls.append(("adb",) + a) or {"rc": 0},
                         runner=os.path.abspath(__file__))
        except E.ModelE2EError as exc:
            check(exc.code == "E_UNSUPPORTED_NAME", (bad_ent, exc.code))
        else:
            raise AssertionError("unsafe staging entry accepted: %r" % (bad_ent,))
    check(calls == [] and fake.calls == [], "device touched before argument validation")
    # Unknown model id.
    _expect_error("E_UNKNOWN_MODEL", E.default_case, "no_such_model")
    # Golden sha mismatch is hard-failed and skips compile/device.
    case2, feeds2, outs2 = make_add_case(tmp, model_id="test_sha")
    g = ML.load_golden_npz(case2.golden_path)
    meta = dict(g["meta"])
    meta["prepared_sha256"] = "0" * 64
    ML.save_golden_npz(case2.golden_path, g["inputs"], g["outputs"], meta)
    rep = E.run_case(case2, mode="device", work_dir=os.path.join(tmp, "work_sha"),
                     report_dir=None, write_report=False, **kw)
    check(rep["status"] == "fail" and rep["ok"] is False)
    codes = [b["code"] for b in rep["blockers"]]
    check(codes == ["E_GOLDEN_MODEL_MISMATCH"], codes)
    check(fake.calls == [] and not rep["checks"]["compile"]["ran"])
    # Wrong golden id is rejected too.
    case3, _, _ = make_add_case(tmp, model_id="test_id")
    g3 = ML.load_golden_npz(case3.golden_path)
    meta3 = dict(g3["meta"])
    meta3["id"] = "someone_else"
    ML.save_golden_npz(case3.golden_path, g3["inputs"], g3["outputs"], meta3)
    rep3 = E.run_case(case3, mode="dry_run", work_dir=os.path.join(tmp, "work_id"),
                      report_dir=None, write_report=False)
    check(rep3["status"] == "fail" and [b["code"] for b in rep3["blockers"]] == ["E_GOLDEN_ID_MISMATCH"])


@test
def test_guard_preflight_missing_elf_fails(tmp):
    case, feeds, outs = make_add_case(tmp, model_id="test_guard_miss")
    work = os.path.join(tmp, "work_guard_miss")
    rep = E.run_case(case, mode="local", work_dir=work, report_dir=None, write_report=False)
    check(rep["status"] == "pass", rep.get("blockers"))
    plan_path = os.path.join(work, "plan.xkg")
    summary, full = E.run_guard_preflight(plan_path, os.path.join(tmp, "no_such_elf_dir"))
    check(summary["ok"] is False and summary["counts"]["errors"] >= 1, summary)
    check("PLAN_ELF_UNRESOLVED" in summary["error_codes"], summary["error_codes"])
    # Guard is a hard gate: local artifacts exist but an empty ELF dir yields E_ELF_MISSING.
    rep2 = E.run_case(case, mode="local", work_dir=os.path.join(tmp, "work_guard_miss2"),
                      report_dir=None, write_report=False)
    check(rep2["checks"]["guard"]["ok"] is True)
    check(isinstance(full, dict) and full.get("ok") is False)


# ---------------------------------------------------------------- CLI / real model
@test
def test_cli_dry_run_and_report(tmp):
    ap = E._build_parser()
    args = ap.parse_args(["--models", "mnist", "--dry-run", "--no-report",
                          "--work-dir", os.path.join(tmp, "cli_wd")])
    check(args.dry_run and args.no_report and args.work_dir.endswith("cli_wd"))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = E.main(["--models", "mnist", "--dry-run", "--no-report",
                     "--work-dir", os.path.join(tmp, "cli_wd")])
    out = buf.getvalue()
    check(rc in (0, 1), "unexpected rc %r" % rc)
    check("mode=dry_run" in out and "mnist" in out, out)
    rep_path = os.path.join(tmp, "cli_wd", "report.json")
    check(os.path.isfile(rep_path), "CLI did not write work_dir/report.json")
    disk = json.load(open(rep_path, encoding="utf-8"))
    check(disk["id"] == "mnist" and disk["mode"] == "dry_run")
    if disk["ok"] is True:
        check(disk["status"] in ("pass", "dry_run") and disk["checks"]["compile"]["ok"],
              disk.get("summary"))
        check(rc == 0)
    else:
        check(rc == 1 and disk["blockers"], disk.get("summary"))
    # --json emits only JSON summary lines.
    buf2 = io.StringIO()
    with contextlib.redirect_stdout(buf2):
        rc2 = E.main(["--models", "mobilenetv2", "--dry-run", "--no-report", "--json",
                      "--work-dir", os.path.join(tmp, "cli_json")])
    parsed = json.loads(buf2.getvalue())
    check(isinstance(parsed, list) and len(parsed) == 1 and parsed[0]["id"] == "mobilenetv2", parsed)
    check((rc2 == 0) == bool(parsed[0]["ok"]))
    # Multiple --work-dir / unknown model are CLI usage errors.
    for bad_argv in (["--models", "mnist", "mobilenetv2", "--dry-run", "--work-dir", tmp],
                     ["--models", "not_a_target", "--dry-run"]):
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                E.main(bad_argv)
        except SystemExit as exc:
            check(exc.code == 2)
        else:
            raise AssertionError("CLI accepted bad argv %r" % (bad_argv,))


@test
def test_real_mnist_local_or_blocked(tmp):
    """Real prepared mnist + golden: local-only must pass once P1 lowering is available;
    before that (or if lowering regresses) it must block/fail cleanly with diagnostics."""
    case = E.default_case("mnist")
    work = os.path.join(tmp, "real_mnist")
    rep = E.run_case(case, mode="local", work_dir=work, report_dir=None, write_report=False)
    check(rep["checks"]["golden"]["ok"] and rep["checks"]["golden"]["sha_match"] is True)
    if rep["status"] == "pass":
        check(rep["ok"] is True and rep["checks"]["local"]["ok"] and rep["checks"]["guard"]["ok"])
        # mnist has 12 plan `in` buffers: 1 real input + 11 hex constants/indices.
        st = rep["checks"]["staging"]
        check(st["ok"] and len(st["consts"]) == 11, "expected 11 staged constants, got %d" % (
            len(st.get("consts") or []),))
        check(st["unbound_in_buffers"] == [] and len(st["inputs"]) == 1, st)
        plan_in = [n for n, b in E.parse_plan(open(os.path.join(work, "plan.xkg"),
                                                   encoding="utf-8").read())["buffers"].items()
                   if b["init"] == "in"]
        in_files = []
        args = st["runner_args"]
        for i, tok in enumerate(args):
            if tok == "--in-file":
                in_files.append(args[i + 1].split(":", 1)[0])
        check(len(plan_in) == 12 and len(in_files) == 12, (len(plan_in), len(in_files)))
        check(set(plan_in) == set(in_files), sorted(set(plan_in) ^ set(in_files)))
        for ent in st["consts"]:
            p = os.path.join(work, "device", *ent["file"].split("/"))
            check(os.path.isfile(p) and os.path.getsize(p) == ent["buffer_size"], ent)
    else:
        check(not rep["ok"] and rep["blockers"], "non-pass must carry blockers")
        codes = {b["code"] for b in rep["blockers"]}
        allowed = {"E_LOWERING_UNSUPPORTED", "E_COMPILE_STATUS", "E_COMPILE_ERROR",
                   "E_IO_LAYOUT", "E_IO_SHAPE_MISMATCH", "E_INPUT_UNBOUND", "E_OUTPUT_UNBOUND",
                   "E_LOCAL_MISMATCH", "E_GUARD_PREFLIGHT", "E_ELF_MISSING", "E_INTERPRET"}
        check(codes & allowed, "unexpected blockers for real mnist: %r" % (rep["blockers"],))


# ------------------------------------------------- 23-model registry / extended
@test
def test_23_model_registry_and_golden_specs(tmp):
    """All 23 registered models (5 M1 + 13 original extended + 5 P4 non-CNN)
    resolve, spec-check and pass metadata/layout checks against their prepared
    ONNX and golden npz.  The 5 P4 models are host-registry entries only; the
    original 18-model device matrix is unchanged."""
    check(len(E.ALL_MODELS) == 23, len(E.ALL_MODELS))
    check(len(E.TARGET_MODELS) == 5 and len(E.EXTENDED_MODELS) == 18,
          (len(E.TARGET_MODELS), len(E.EXTENDED_MODELS)))
    check(set(E.TARGET_MODELS) | set(E.EXTENDED_MODELS) == set(E.ALL_MODELS))
    check(set(E.TARGET_MODELS) & set(E.EXTENDED_MODELS) == set())
    check(len(E.MODEL_SPECS) == 23, len(E.MODEL_SPECS))
    check(E.P4_NONCNN_MODELS == [
        "mlp_tabular", "attn_pool", "wide_deep_rec", "seq_tagging_mlp",
        "embedding_lookup"], E.P4_NONCNN_MODELS)
    mj = json.load(open(os.path.join(E.ROOT, "models", "models.json"), encoding="utf-8"))
    check(E.ALL_MODELS == list(mj["models"].keys()),
          "ALL_MODELS must follow models/models.json manifest order")
    check(E.ALL_MODELS[-5:] == E.P4_NONCNN_MODELS, E.ALL_MODELS[-5:])
    for mid in E.ALL_MODELS:
        case = E.default_case(mid)
        check(case.id == mid and case.spec is not None and case.spec["id"] == mid, mid)
        check(os.path.isfile(case.model_path), "missing prepared model: %s" % case.model_path)
        check(os.path.isfile(case.golden_path), "missing golden: %s" % case.golden_path)
        expected_suite = "M1" if mid in E.TARGET_MODELS else "extended"
        check(case.spec["suite"] == expected_suite, (mid, case.spec["suite"]))
        check(case.spec["tolerance"] is not None, mid)
        golden, info = E.load_golden_checked(case)
        check(info["spec_checked"] is True, mid)
        check(info["spec_id"] == mid, (mid, info["spec_id"]))
        check(info["sha_match"] is True, "model/golden prepared_sha256 mismatch for %s" % mid)
        check(set(golden["inputs"]) == set(case.spec["input_names"]),
              "%s golden inputs %r != spec %r" % (mid, list(golden["inputs"]),
                                                  case.spec["input_names"]))
        check(set(golden["outputs"]) == set(case.spec["output_names"]),
              "%s golden outputs %r != spec %r" % (mid, list(golden["outputs"]),
                                                   case.spec["output_names"]))
        for ent in case.spec["inputs"]:
            check(tuple(golden["inputs"][ent["name"]].shape) == tuple(ent["shape"]),
                  (mid, ent["name"], golden["inputs"][ent["name"]].shape, ent["shape"]))
        for ent in case.spec["outputs"]:
            check(tuple(golden["outputs"][ent["name"]].shape) == tuple(ent["shape"]),
                  (mid, ent["name"], golden["outputs"][ent["name"]].shape, ent["shape"]))
    # Registry spot checks for multi-IO / unusual layouts.
    ef = E.default_case("efficientnet_lite4").spec
    check(ef["inputs"][0]["layout"] == "NHWC" and ef["inputs"][0]["shape"] == [1, 224, 224, 3], ef)
    ty3 = E.default_case("tinyyolov3").spec
    check([x["name"] for x in ty3["inputs"]] == ["input_1", "image_shape"], ty3)
    check(len(ty3["outputs"]) == 3 and ty3["outputs"][2]["dtype"] == "int32", ty3)
    check(ty3["outputs"][2]["shape"] == [1, 0, 3], ty3)
    check(ty3["outputs"][0]["layout"] == "linear", ty3)
    uf = E.default_case("ultraface_rfb320").spec
    check([x["name"] for x in uf["outputs"]] == ["scores", "boxes"], uf)
    dn = E.default_case("densenet121").spec
    check(dn["outputs"][0]["shape"] == [1, 1000, 1, 1], dn)
    # P4 non-CNN rows: manifest IO names/shapes/dtypes, categories, tolerance.
    p4_expected = {
        "mlp_tabular": (
            "tabular_mlp",
            [("features", [1, 32], "float32", "NC")],
            [("probs", [1, 10], "float32", "NC")],
            "uniform[-1,1], numpy default_rng(seed=0), float32"),
        "attn_pool": (
            "attention_pooling",
            [("query", [1, 16], "float32", "NC")],
            [("embedding", [1, 16], "float32", "NC")],
            "uniform[-1,1], numpy default_rng(seed=0), float32"),
        "wide_deep_rec": (
            "recommendation",
            [("user_features", [1, 48], "float32", "NC")],
            [("logits", [1, 16], "float32", "NC")],
            "uniform[-1,1], numpy default_rng(seed=0), float32"),
        "seq_tagging_mlp": (
            "sequence_tagging",
            [("token_emb", [1, 16, 8], "float32", "linear")],
            [("logits", [1, 16, 2], "float32", "linear")],
            "uniform[-1,1], numpy default_rng(seed=0), float32"),
        "embedding_lookup": (
            "embedding",
            [("token_ids", [1, 8], "int64", "linear")],
            [("embeddings", [1, 8, 8], "float32", "linear")],
            "randint[0,9], numpy default_rng(seed=0), int64"),
    }
    for mid, (cat, ins, outs, rule) in p4_expected.items():
        spec = E.default_case(mid).spec
        check(spec["suite"] == "extended" and spec["category"] == cat, (mid, spec))
        check(mid not in E.TARGET_MODELS and mid in E.EXTENDED_MODELS, mid)
        check([(x["name"], x["shape"], x["dtype"], x["layout"])
               for x in spec["inputs"]] == ins, (mid, spec["inputs"]))
        check([(x["name"], x["shape"], x["dtype"], x["layout"])
               for x in spec["outputs"]] == outs, (mid, spec["outputs"]))
        check(spec["golden_input_rule"] == rule, (mid, spec["golden_input_rule"]))
        check(spec["golden_path"] == "models/golden/%s.npz" % mid, spec["golden_path"])
        tol = spec["tolerance"]
        check(tol["precision"] == "f16" and tol["gate"] == "atol_rtol"
              and tol["atol"] == 0.02 and tol["rtol"] == 0.02
              and tol["provisional"] is False
              and tol["strict_ulp_required"] is False,
              (mid, tol))
        check(tol["evidence"]["strict_ulp_passed"] is False
              and tol["evidence"]["max_ulp_diagnostic"] == E.P4_NONCNN_ULP_DIAGNOSTIC[mid],
              (mid, tol.get("evidence")))


@test
def test_extended_tolerance_declarations_and_policy(tmp):
    """The 18 extended models declare tolerance: the original 13 are provisional
    f16 atol/rtol (exact bitwise for quantized models; per-output override for
    tinyyolov3's int32 output), while the 5 P4 non-CNN models declare the
    evidence-backed default f16 gate (atol=rtol=0.02, max_ulp diagnostic only,
    strict_ulp not passed/claimed).  Lead tolerance ruling 2026-12-22:
    candy/mosaic only use atol=0.6/rtol=0.02 (declared, no longer provisional;
    basis notes/xmnpu-candy-mosaic-f16-tolerance.md)."""
    quant_by_name = {"mobilenetv2_int8", "shufflenetv2_int8"}
    declared_cm = {"candy", "mosaic"}
    p4_noncnn = set(E.P4_NONCNN_MODELS)
    for mid in E.EXTENDED_MODELS:
        spec = E.default_case(mid).spec
        tol = spec["tolerance"]
        check(tol.get("declared") is True, "%s tolerance must be declared" % mid)
        pol = E.make_tolerance_policy("f16", model_id=mid)
        check(pol["declared"] is True, mid)
        if mid in p4_noncnn:
            check(tol.get("provisional") is False and pol["provisional"] is False, mid)
            check(tol["precision"] == "f16" and tol["gate"] == "atol_rtol"
                  and tol["atol"] == 0.02 and tol["rtol"] == 0.02
                  and tol["quantized"] is False and tol["ulp_metrics_retained"] is True
                  and tol.get("strict_ulp_required") is False, (mid, tol))
            note = pol.get("f16_reference_note") or ""
            check("P4 non-CNN" in note and "max_ulp diagnostics" in note
                  and "wide_deep_rec=119" in note and "seq_tagging_mlp=16" in note
                  and "strict-ulp is not claimed" in note
                  and "not in the original 18-model device matrix" in note, (mid, note))
            check(tol.get("evidence", {}).get("strict_ulp_passed") is False, mid)
            continue
        if mid in declared_cm:
            exp_fail = 407 if mid == "candy" else 368
            check(tol.get("provisional") is False and pol["provisional"] is False, mid)
            check(tol["precision"] == "f16" and tol["gate"] == "atol_rtol"
                  and tol["atol"] == 0.6 and tol["rtol"] == 0.02
                  and tol["quantized"] is False and tol["ulp_metrics_retained"] is True,
                  (mid, tol))
            check(pol["precision"] == "f16" and pol["gate"] == "atol_rtol"
                  and pol["atol"] == 0.6 and pol["rtol"] == 0.02
                  and pol["quantized"] is False, (mid, pol))
            note = pol.get("f16_reference_note") or ""
            check("not a lowering bug" in note and "atol=0.6, rtol=0.02" in note
                  and "407/150528" in note and "368/150528" in note
                  and "TODO P2/P3" in note and "f32 accumulation" in note
                  and "notes/xmnpu-candy-mosaic-f16-tolerance.md" in note, (mid, note))
            check("2026-12-22" in (pol.get("ruling") or ""), (mid, pol.get("ruling")))
            ref = pol.get("kc_ir_f16_reference") or {}
            check(ref.get("default_fail_count") == exp_fail
                  and ref.get("total_elements") == 150528
                  and ref.get("default_atol") == 0.02
                  and "not a lowering bug" in (ref.get("conclusion") or "")
                  and "TODO P2/P3" in (ref.get("restore_default_todo") or ""), (mid, ref))
            check("TODO P2/P3" in (tol.get("todo") or ""), (mid, tol.get("todo")))
            continue
        check(tol.get("provisional") is True and pol["provisional"] is True,
              "%s tolerance declaration must remain declared+provisional" % mid)
        if mid in quant_by_name:
            check(tol["precision"] == "exact" and tol["gate"] == "bitwise_exact", (mid, tol))
            check(tol["atol"] == 0.0 and tol["rtol"] == 0.0 and tol["quantized"] is True, (mid, tol))
            check(pol["precision"] == "exact" and pol["gate"] == "bitwise_exact"
                  and pol["atol"] == 0.0 and pol["rtol"] == 0.0 and pol["quantized"] is True,
                  (mid, pol))
            _case_q = E.default_case(mid)
            check(_case_q.golden_path.endswith(mid + ".ref.npz"), (mid, _case_q.golden_path))
            golden, _info = E.load_golden_checked(_case_q)
            check(_info.get("golden_source") == ML.REFERENCE_GOLDEN_SOURCE, (mid, _info))
            ref = golden["outputs"]
            ok = E.compare_outputs_policy(ref, ref, pol)
            check(ok["pass"] is True and ok["outputs"][0]["gate"] == "bitwise_exact", (mid, ok))
            bad = {k: (v + 1e-6 if np.issubdtype(v.dtype, np.floating) else v)
                   for k, v in ref.items()}
            fail = E.compare_outputs_policy(ref, bad, pol)
            check(fail["pass"] is False, "%s exact gate must reject a 1e-6 change" % mid)
        else:
            check(tol["precision"] == "f16" and tol["gate"] == "atol_rtol", (mid, tol))
            check(tol["atol"] == 0.02 and tol["rtol"] == 0.02 and tol["quantized"] is False,
                  (mid, tol))
            check(pol["precision"] == "f16" and pol["gate"] == "atol_rtol"
                  and pol["atol"] == 0.02 and pol["rtol"] == 0.02, (mid, pol))
            check("provisional" in (pol.get("f16_reference_note") or "").lower(), mid)
    # tinyyolov3 int32 output override.
    ty3 = E.default_case("tinyyolov3").spec
    ov = ty3["tolerance"]["output_overrides"]["yolonms_layer_1:2"]
    check(ov["precision"] == "exact" and ov["gate"] == "bitwise_exact"
          and ov["dtype"] == "int32", ov)
    pol3 = E.make_tolerance_policy("f16", model_id="tinyyolov3")
    check(pol3["output_overrides"]["yolonms_layer_1:2"]["gate"] == "bitwise_exact", pol3)
    golden3, _info = E.load_golden_checked(E.default_case("tinyyolov3"))
    res3 = E.compare_outputs_policy(golden3["outputs"], golden3["outputs"], pol3)
    check(res3["pass"] is True, res3)
    by_name = {o["name"]: o for o in res3["outputs"]}
    check(by_name["yolonms_layer_1:2"]["gate"] == "bitwise_exact", by_name)
    check(by_name["yolonms_layer_1"]["gate"] == "atol_rtol", by_name)
    # M1 declarations remain unchanged (mobilenetv2 special ruling preserved).
    m1_mob = E.make_tolerance_policy("f16", model_id="mobilenetv2")
    check(m1_mob["atol"] == 0.05 and m1_mob["rtol"] == 0.02
          and m1_mob["provisional"] is False and m1_mob["quantized"] is False, m1_mob)
    m1_mnist = E.make_tolerance_policy("f16", model_id="mnist")
    check(m1_mnist["atol"] == 0.02 and m1_mnist["rtol"] == 0.02
          and m1_mnist["provisional"] is False, m1_mnist)
    # models.json mirrors the ruling; other extended models stay at 2e-2.
    mj = json.load(open(os.path.join(E.ROOT, "models", "models.json"), encoding="utf-8"))
    for mid, exp_fail in (("candy", 407), ("mosaic", 368)):
        t = mj["models"][mid]["tolerance"]
        check(t["atol"] == 0.6 and t["rtol"] == 0.02 and t["provisional"] is False
              and t["kc_ir_f16_reference"]["default_fail_count"] == exp_fail
              and "TODO P2/P3" in t.get("todo", "")
              and "notes/xmnpu-candy-mosaic-f16-tolerance.md" in t.get("basis_detail", ""),
              (mid, t))
    for mid in E.EXTENDED_MODELS:
        if mid in p4_noncnn:
            # The P4 manifest entries carry inputs/golden/source but no e2e
            # tolerance block; the registry declaration above is authoritative.
            continue
        if mid in quant_by_name or mid in declared_cm:
            continue
        t = mj["models"][mid]["tolerance"]
        check(t["atol"] == 2e-2 and t["rtol"] == 2e-2 and t.get("provisional") is True,
              (mid, t))


@test
def test_extended_registry_io_contracts(tmp):
    """Registry layout hints drive IO contract for NHWC input, linear rank-2/3 and
    empty int32 outputs; lowering conflicts fail closed."""
    # efficientnet_lite4: logical NHWC [1,224,224,3] -> physical NHWC Cp=16.
    ef_case = E.default_case("efficientnet_lite4")
    ef_golden, _info = E.load_golden_checked(ef_case)
    ef = E.build_io_contract({"channel_align": 16}, ef_golden["inputs"],
                             ef_golden["outputs"], precision="f16", spec=ef_case.spec)
    ei = {s["name"]: s for s in ef["inputs"]}["images:0"]
    check(ei["logical_layout"] == "NHWC" and ei["physical_layout"] == "NHWC", ei)
    check(ei["physical_shape"] == [1, 224, 224, 16] and ei["channel_pad"] == 16, ei)
    check(ei["payload_bytes"] == 1 * 224 * 224 * 16 * 2, ei)
    raw = E.encode_input(ef_golden["inputs"]["images:0"], ei)
    check(len(raw) == ei["payload_bytes"], len(raw))
    phys = np.frombuffer(raw, dtype=np.float16).reshape(1, 224, 224, 16)
    check(np.array_equal(phys[..., :3], ef_golden["inputs"]["images:0"].astype(np.float16)),
          "NHWC encode must preserve channels 0..2 in place")
    check(np.all(phys[..., 3:] == 0), "NHWC encode must zero-pad channels 3..15")
    eo = {s["name"]: s for s in ef["outputs"]}["Softmax:0"]
    check(eo["physical_shape"] == [1, 1008] and eo["payload_bytes"] == 2016, eo)
    bad = {"inputs": {"images:0": {"logical_layout": "NCHW"}}}
    _expect_error("E_IO_LAYOUT", E.build_io_contract, bad, ef_golden["inputs"],
                  ef_golden["outputs"], precision="f16", spec=ef_case.spec)

    # tinyyolov3: linear rank-2 image_shape must NOT get NC padding; empty int32
    # output decodes from a zero-byte payload; rank-3 outputs stay linear.
    ty_case = E.default_case("tinyyolov3")
    ty_golden, _info = E.load_golden_checked(ty_case)
    ty = E.build_io_contract({"channel_align": 16}, ty_golden["inputs"],
                             ty_golden["outputs"], precision="f16", spec=ty_case.spec)
    tin = {s["name"]: s for s in ty["inputs"]}
    check(tin["image_shape"]["logical_layout"] == "linear"
          and tin["image_shape"]["physical_shape"] == [1, 2]
          and tin["image_shape"]["channel_pad"] == 2
          and tin["image_shape"]["payload_bytes"] == 4, tin["image_shape"])
    check(len(E.encode_input(ty_golden["inputs"]["image_shape"], tin["image_shape"])) == 4)
    tout = {s["name"]: s for s in ty["outputs"]}
    yolo = tout["yolonms_layer_1:2"]
    check(yolo["dtype"] == "int32" and yolo["logical_shape"] == [1, 0, 3]
          and yolo["payload_bytes"] == 0, yolo)
    empty = E.decode_output(b"", yolo)
    check(empty.shape == (1, 0, 3) and empty.dtype == np.int32, (empty.shape, empty.dtype))
    check(tout["yolonms_layer_1"]["logical_layout"] == "linear"
          and tout["yolonms_layer_1"]["physical_shape"] == [1, 2535, 4], tout)
    bad_ty = {"inputs": {"image_shape": {"logical_layout": "NC"}}}
    _expect_error("E_IO_LAYOUT", E.build_io_contract, bad_ty, ty_golden["inputs"],
                  ty_golden["outputs"], precision="f16", spec=ty_case.spec)

    # densenet121: non-standard rank-4 NCHW output [1,1000,1,1] -> NHWC Cp=1008.
    dn_case = E.default_case("densenet121")
    dn_golden, _info = E.load_golden_checked(dn_case)
    dn = E.build_io_contract({"channel_align": 16}, dn_golden["inputs"],
                             dn_golden["outputs"], precision="f16", spec=dn_case.spec)
    do = dn["outputs"][0]
    check(do["logical_layout"] == "NCHW" and do["physical_shape"] == [1, 1, 1, 1008]
          and do["payload_bytes"] == 2016, do)
    phys_dn = np.zeros((1, 1, 1, 1008), dtype=np.float16)
    phys_dn[0, 0, 0, :1000] = np.arange(1000, dtype=np.float16)
    dec = E.decode_output(phys_dn.tobytes(), do)
    check(dec.shape == (1, 1000, 1, 1)
          and np.array_equal(dec.reshape(-1), np.arange(1000, dtype=np.float16)), dec.shape)


@test
def test_extended_device_gate_blocks_before_compile_or_probe(tmp):
    """Extended models are local-only: device mode is blocked before golden/compile/
    probe/adb, and explicit flags cannot bypass unless allow_extended_device=True."""
    case = E.default_case("candy")
    called = []

    def forbidden(*_a, **_k):
        called.append("called")
        raise AssertionError("device/probe hook must not be called for blocked extended model")

    rep = E.run_case(case, mode="device", work_dir=os.path.join(tmp, "ext_gate"),
                     report_dir=None, write_report=False,
                     probe_fn=forbidden, adb_run_fn=forbidden)
    check(rep["status"] == "blocked" and rep["ok"] is False, rep.get("status"))
    check(rep["suite"] == "extended" and rep["category"] == "style_transfer", rep.get("suite"))
    codes = [b["code"] for b in rep["blockers"]]
    check(codes == ["E_EXTENDED_DEVICE_BLOCKED"], codes)
    check(rep["checks"]["device"].get("blocked") is True
          and rep["checks"]["device"].get("blocked_reason") == "E_EXTENDED_DEVICE_BLOCKED",
          rep["checks"].get("device"))
    check(rep["checks"]["golden"]["ran"] is False, rep["checks"].get("golden"))
    check(rep["checks"]["compile"]["ran"] is False, rep["checks"].get("compile"))
    check(rep["checks"]["local"].get("ran") is False, rep["checks"].get("local"))
    check(called == [], called)
    check(rep["summary"]["tolerance"]["provisional"] is False
          and rep["summary"]["tolerance"]["atol"] == 0.6
          and rep["summary"]["tolerance"]["rtol"] == 0.02,
          rep["summary"]["tolerance"])


@test
def test_extended_local_drive_report_and_no_device(tmp):
    """Local-only driving of an extended model records suite/tolerance and passes the
    declared candy atol=0.6/rtol=0.02 gate without touching device state."""
    case = E.default_case("candy")
    work = os.path.join(tmp, "ext_candy_local")
    rep = E.run_case(case, mode="local", work_dir=work, report_dir=None, write_report=False)
    check(rep["id"] == "candy" and rep["suite"] == "extended", rep.get("suite"))
    check(rep["status"] == "pass" and rep["ok"] is True, rep.get("blockers"))
    tol = rep["summary"]["tolerance"]
    check(tol["precision"] == "f16" and tol["declared"] is True
          and tol["provisional"] is False and tol["atol"] == 0.6
          and tol["rtol"] == 0.02, tol)
    check(tol["kc_ir_f16_reference"]["default_fail_count"] == 407, tol)
    check(rep["checks"]["device"]["ran"] is False, rep["checks"].get("device"))
    loc = rep["checks"]["local"]
    check(loc["ran"] is True and loc["ok"] is True, loc.get("compare"))
    o = loc["compare"]["outputs"][0]
    check(loc["compare"]["pass"] is True and o["fail_count"] == 0
          and 0.6 < o["max_abs"] < 0.7, (o["fail_count"], o["max_abs"]))
    check(rep["checks"]["guard"]["ok"] is True, rep["checks"].get("guard"))


@test
def test_cli_list_models_and_extended_selectors(tmp):
    """--list-models exposes 23 registry rows; --models accepts all/m1/extended ids."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = E.main(["--list-models"])
    check(rc == 0, rc)
    rows = json.loads(buf.getvalue())
    check(isinstance(rows, list) and len(rows) == 23, len(rows))
    check([r["id"] for r in rows] == E.ALL_MODELS, [r["id"] for r in rows])
    check({r["id"] for r in rows} == set(E.ALL_MODELS))
    check(sum(1 for r in rows if r["suite"] == "extended") == 18)
    check(sum(1 for r in rows if r["suite"] == "M1") == 5)
    for r in rows:
        check(r["model_path"].endswith(".onnx") and r["golden_path"].endswith(".npz"), r)
        check(isinstance(r["tolerance"], dict) and r["tolerance"].get("declared") is True, r)
    p4_rows = {r["id"]: r for r in rows if r["id"] in E.P4_NONCNN_MODELS}
    check(set(p4_rows) == set(E.P4_NONCNN_MODELS), sorted(p4_rows))
    for mid, row in p4_rows.items():
        check(row["suite"] == "extended" and row["precision_route"] == "f16"
              and row["golden_path"] == "models/golden/%s.npz" % mid, (mid, row))
        check(row["tolerance"]["provisional"] is False
              and row["tolerance"]["atol"] == 0.02
              and row["tolerance"]["rtol"] == 0.02, (mid, row["tolerance"]))
    check(E._expand_model_tokens(["extended"]) == E.EXTENDED_MODELS)
    check(E._expand_model_tokens(["m1"]) == E.TARGET_MODELS)
    check(E._expand_model_tokens(["all"]) == E.ALL_MODELS)
    check(E._expand_model_tokens(["all", "mnist"]) == E.ALL_MODELS)
    check(E._expand_model_tokens(["candy", "mobilenetv2"]) == ["candy", "mobilenetv2"])
    # Unknown model id remains a CLI usage error (exit code 2).
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            E.main(["--models", "no_such_model", "--dry-run"])
    except SystemExit as exc:
        check(exc.code == 2)
    else:
        raise AssertionError("CLI accepted an unknown model id")


@test
def test_p4_noncnn_registry_stays_outside_device_matrix_and_selectors(tmp):
    """P4 non-CNN models are in the 23-row host registry and the extended selector,
    but not in TARGET_MODELS; device mode stays blocked before golden/compile/probe
    (the original 18-model device matrix is unchanged)."""
    called = []

    def forbidden(*_a, **_k):
        called.append("called")
        raise AssertionError("device/probe hook must not be called for P4 non-CNN")

    check(set(E.P4_NONCNN_MODELS).isdisjoint(E.TARGET_MODELS))
    check(all(m in E.EXTENDED_MODELS for m in E.P4_NONCNN_MODELS))
    for mid in E.P4_NONCNN_MODELS:
        case = E.default_case(mid)
        rep = E.run_case(case, mode="device",
                         work_dir=os.path.join(tmp, "p4_gate_" + mid),
                         report_dir=None, write_report=False,
                         probe_fn=forbidden, adb_run_fn=forbidden)
        check(rep["status"] == "blocked" and rep["ok"] is False,
              (mid, rep.get("status")))
        codes = [b["code"] for b in rep["blockers"]]
        check(codes == ["E_EXTENDED_DEVICE_BLOCKED"], (mid, codes))
        check(rep["checks"]["golden"]["ran"] is False
              and rep["checks"]["compile"]["ran"] is False
              and rep["checks"]["local"].get("ran") is False, mid)
    check(called == [], called)
    check(E._expand_model_tokens(["extended"]) == E.EXTENDED_MODELS)
    check(E._build_parser().parse_args([]).models == E.TARGET_MODELS)


@test
def test_cli_models_all_and_default_selection_with_23(tmp):
    """CLI --models all dispatches all 23 rows in manifest order; default --models
    remains the 5 M1 TARGET_MODELS (run_case replaced to avoid compiling)."""
    seen = []
    orig_run_case = E.run_case

    def fake_run_case(case, **kwargs):
        seen.append((str(case.id), kwargs.get("mode")))
        return {"id": case.id, "status": "dry_run", "ok": True,
                "blockers": [], "summary": {}}

    E.run_case = fake_run_case
    try:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = E.main(["--models", "all", "--dry-run", "--json"])
        check(rc == 0, rc)
        check([x[0] for x in seen] == E.ALL_MODELS, seen)
        check(all(x[1] == "dry_run" for x in seen), seen[:3])
        seen.clear()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = E.main(["--dry-run", "--json"])
        check(rc == 0, rc)
        check([x[0] for x in seen] == E.TARGET_MODELS, seen)
    finally:
        E.run_case = orig_run_case


# ------------------------------------------------- runner flag pass-through
@test
def test_runner_flag_defaults_unchanged(tmp):
    """Default staging runner_args stay byte-identical to the historical device
    command: no pass-through flag appears unless explicitly requested."""
    check(E._runner_extra_args() == [], E._runner_extra_args())
    rng = np.random.default_rng(11)
    x = rng.uniform(-1, 1, (1, 1, 2, 2)).astype(np.float16)
    y = rng.uniform(-1, 1, (1, 1, 2, 2)).astype(np.float16)
    contract = E.build_io_contract(None, {"x": x}, {"y": y}, precision="f16")
    binding = {"inputs": {"x": {"buffer": "in_x"}},
               "outputs": {"y": {"buffer": "v_y"}}}
    plan = "buf in_x 128 in\nbuf v_y 512 out\n"
    work = os.path.join(tmp, "work_runner_default")
    os.makedirs(work, exist_ok=True)
    plan_path = os.path.join(work, "plan.xkg")
    with open(plan_path, "w", encoding="utf-8") as fh:
        fh.write(plan)
    st = E.stage_device_artifacts("runner_default", work, plan_path, plan, {}, contract,
                                  binding, {"x": x})
    check(st["runner_args"] == ["--in-file", "in_x:inputs/in_0.bin",
                                "--out-file", "v_y:outputs/out_0.bin"], st["runner_args"])
    for tok in ("--timing", "--iters", "--reuse", "--frames", "--reuse-stream", "--quiet"):
        check(tok not in st["runner_args"], (tok, st["runner_args"]))
    manifest = json.load(open(os.path.join(work, "device", "manifest.json"), encoding="utf-8"))
    check(manifest["runner_args"] == st["runner_args"], manifest["runner_args"])


@test
def test_runner_flags_reach_device_command(tmp):
    """Every new pass-through flag reaches the final FakeDevice runner command,
    appended as one consecutive block after the out-file arg (fixed order)."""
    rng = np.random.default_rng(13)
    x = rng.uniform(-1, 1, (1, 1, 2, 2)).astype(np.float16)
    y = rng.uniform(-1, 1, (1, 1, 2, 2)).astype(np.float16)
    contract = E.build_io_contract(None, {"x": x}, {"y": y}, precision="f16")
    binding = {"inputs": {"x": {"buffer": "in_x"}},
               "outputs": {"y": {"buffer": "v_y"}}}
    plan = "buf in_x 128 in\nbuf v_y 512 out\n"
    combos = [
        ("timing_iters_quiet", dict(runner_timing=True, runner_iters=3, runner_quiet=True),
         ["--timing", "--iters", "3", "--quiet"]),
        ("frames_stream", dict(runner_frames=5, runner_reuse_stream=True),
         ["--frames", "5", "--reuse-stream"]),
        ("reuse_only", dict(runner_reuse=2),
         ["--reuse", "2"]),
        ("all_flags", dict(runner_timing=True, runner_iters=1, runner_frames=4,
                           runner_reuse_stream=True, runner_quiet=True),
         ["--timing", "--iters", "1", "--frames", "4", "--reuse-stream", "--quiet"]),
    ]
    for tag, kw, expected_tail in combos:
        work = os.path.join(tmp, "work_runner_" + tag)
        os.makedirs(work, exist_ok=True)
        plan_path = os.path.join(work, "plan.xkg")
        with open(plan_path, "w", encoding="utf-8") as fh:
            fh.write(plan)
        st = E.stage_device_artifacts("runner_" + tag, work, plan_path, plan, {}, contract,
                                      binding, {"x": x}, **kw)
        check(st["runner_args"][-len(expected_tail):] == expected_tail,
              (tag, st["runner_args"]))
        fake = FakeDevice()
        fake.outputs_physical = [_physical_output_bytes(contract["outputs"][0], y)]
        res = E.run_device("runner_" + tag, work, st, {"elf_dir_abs": work}, contract,
                           {"y": y}, precision="f16", runner=os.path.abspath(__file__),
                           probe_fn=lambda adb, serial: {"ok": True}, adb_run_fn=fake)
        check(res["ok"] is True and res["compare"]["pass"] is True,
              (tag, res.get("error")))
        cmd = fake.run_cmd or ""
        check(" ".join(expected_tail) in cmd, (tag, cmd))
        # flags come after the out-file arg (deterministic append order)
        check(cmd.index("--out-file") < cmd.index(expected_tail[0]), (tag, cmd))
        check(fake.run_calls == 1, (tag, fake.run_calls))


@test
def test_runner_flags_survive_in_list_rewrite(tmp):
    """The --in-list rewrite (large in-arg sets) keeps the non-in-file runner
    pass-through flags in other_args and in the final device command."""
    rng = np.random.default_rng(17)
    x = rng.uniform(-1, 1, (1, 1, 2, 2)).astype(np.float16)
    y = rng.uniform(-1, 1, (1, 1, 2, 2)).astype(np.float16)
    contract = E.build_io_contract(None, {"x": x}, {"y": y}, precision="f16")
    binding = {"inputs": {"x": {"buffer": "in_x"}},
               "outputs": {"y": {"buffer": "v_y"}}}
    n_const = 1000
    lines = ["buf in_x 128 in", "buf v_y 512 out"]
    compiled_bufs = {"in_x": {"size": 128, "init": "in"},
                     "v_y": {"size": 512, "init": "out"}}
    for i in range(n_const):
        nm = "c_%04d_const" % i
        lines.append("buf %s 16 in" % nm)
        compiled_bufs[nm] = {"size": 16, "init": "hex:" + ("%02x" % (i & 0xff)) * 8}
    plan = "\n".join(lines) + "\n"
    work = os.path.join(tmp, "work_runner_inlist")
    os.makedirs(work, exist_ok=True)
    plan_path = os.path.join(work, "plan.xkg")
    with open(plan_path, "w", encoding="utf-8") as fh:
        fh.write(plan)
    st = E.stage_device_artifacts("runner_inlist", work, plan_path, plan, {}, contract,
                                  binding, {"x": x}, compiled={"bufs": compiled_bufs},
                                  runner_timing=True, runner_iters=1, runner_frames=3,
                                  runner_reuse_stream=True, runner_quiet=True)
    check(st["in_list"] is not None, st.get("in_arg_bytes"))
    check(st["runner_args"][:2] == ["--in-list", "inlist.txt"], st["runner_args"][:2])
    check(all(tok not in ("--in-file",) for tok in st["runner_args"]), st["runner_args"])
    check(st["runner_args"][-7:] == ["--timing", "--iters", "1", "--frames", "3",
                                     "--reuse-stream", "--quiet"], st["runner_args"][-7:])
    cmd = E.build_device_command("/data/local/tmp/fsr4_npu/m/x",
                                 "/data/local/tmp/fsr4_npu/m/xmnpu_kgraph_run",
                                 st["runner_args"], 150)
    for tok in ("--in-list inlist.txt", "--timing --iters 1 --frames 3 --reuse-stream --quiet"):
        check(tok in cmd, (tok, cmd))


@test
def test_runner_flag_validation_rejects_bad_combos(tmp):
    """Invalid runner pass-through values/combinations are rejected on the host
    (E_RUNNER_ARGS) before any staging write, and as CLI usage errors (exit 2)."""
    bad_kwargs = [
        dict(runner_iters=0), dict(runner_iters=-1), dict(runner_iters=True),
        dict(runner_reuse=0), dict(runner_frames=0), dict(runner_frames=1000001),
        dict(runner_reuse=2, runner_frames=3),
        dict(runner_reuse_stream=True),
        dict(runner_reuse=2, runner_iters=5),
        dict(runner_frames=4, runner_iters=2),
    ]
    for kw in bad_kwargs:
        _expect_error("E_RUNNER_ARGS", E._runner_extra_args, **kw)
    # Staging validates before touching work_dir/device (fail-closed, no partial dir).
    rng = np.random.default_rng(19)
    x = rng.uniform(-1, 1, (1, 1, 2, 2)).astype(np.float16)
    contract = E.build_io_contract(None, {"x": x}, {"y": x}, precision="f16")
    binding = {"inputs": {"x": {"buffer": "in_x"}},
               "outputs": {"y": {"buffer": "v_y"}}}
    plan = "buf in_x 128 in\nbuf v_y 512 out\n"
    work = os.path.join(tmp, "work_runner_bad")
    os.makedirs(work, exist_ok=True)
    plan_path = os.path.join(work, "plan.xkg")
    with open(plan_path, "w", encoding="utf-8") as fh:
        fh.write(plan)
    _expect_error("E_RUNNER_ARGS", E.stage_device_artifacts, "runner_bad", work,
                  plan_path, plan, {}, contract, binding, {"x": x},
                  runner_reuse=2, runner_frames=3)
    check(not os.path.exists(os.path.join(work, "device")), "bad flags left partial staging")
    # CLI usage errors exit 2 with the reason on stderr.
    for bad_argv in (["--models", "mnist", "--dry-run", "--runner-iters", "0"],
                     ["--models", "mnist", "--dry-run", "--runner-reuse", "2",
                      "--runner-frames", "3"],
                     ["--models", "mnist", "--dry-run", "--runner-reuse-stream"],
                     ["--models", "mnist", "--dry-run", "--runner-frames", "1000001"],
                     ["--models", "mnist", "--dry-run", "--runner-reuse", "2",
                      "--runner-iters", "5"]):
        err = io.StringIO()
        try:
            with contextlib.redirect_stderr(err):
                E.main(bad_argv)
        except SystemExit as exc:
            check(exc.code == 2, (bad_argv, exc.code))
            check("E_RUNNER_ARGS" in err.getvalue(), err.getvalue())
        else:
            raise AssertionError("CLI accepted bad argv %r" % (bad_argv,))
    # Valid CLI parse keeps the values (validation lives in main, not parse_args).
    ap = E._build_parser()
    args = ap.parse_args(["--models", "mnist", "--dry-run", "--runner-timing",
                          "--runner-iters", "7", "--runner-frames", "10",
                          "--runner-reuse-stream", "--runner-quiet"])
    check(args.runner_timing and args.runner_iters == 7 and args.runner_frames == 10
          and args.runner_reuse_stream and args.runner_quiet, vars(args))


@test
def test_run_case_runner_flags_device_passthrough(tmp):
    """run_case forwards the runner flags through staging into the final guarded
    device command (FakeDevice); the device pass still compares bit-exact."""
    case, feeds, outs = make_add_case(tmp, model_id="test_runner_flags")
    fake = FakeDevice()
    kw = _device_kwargs_for(case, feeds, outs, fake)
    rep = E.run_case(case, mode="device", work_dir=os.path.join(tmp, "work_runner_e2e"),
                     report_dir=None, write_report=False,
                     runner_timing=True, runner_iters=1, runner_frames=2,
                     runner_reuse_stream=True, runner_quiet=True, **kw)
    check(rep["status"] == "pass" and rep["ok"] is True, rep.get("blockers"))
    cmd = fake.run_cmd or ""
    check("--timing --iters 1 --frames 2 --reuse-stream --quiet" in cmd, cmd)
    check(fake.run_calls == 1, fake.run_calls)
    st = rep["checks"]["staging"]
    check(st["ok"] and st["runner_args"][-7:] == ["--timing", "--iters", "1", "--frames", "2",
                                                  "--reuse-stream", "--quiet"],
          st.get("runner_args"))


# ---------------------------------------------------------------- runner
def main():
    tmp = tempfile.mkdtemp(prefix="xmnpu_e2e_test_")
    try:
        for i, fn in enumerate(PASSED, 1):
            t0 = time.perf_counter()
            try:
                fn(tmp)
                print("PASS %2d/%d %-44s %6.2fs" % (i, len(PASSED), fn.__name__,
                                                     time.perf_counter() - t0))
            except Exception as exc:  # noqa: BLE001
                import traceback
                print("FAIL %2d/%d %-44s %s: %s" % (i, len(PASSED), fn.__name__,
                                                     type(exc).__name__, exc))
                traceback.print_exc()
                FAILED.append((fn.__name__, str(exc)))
        print("=" * 70)
        print("test_xmnpu_e2e_model: %d/%d passed" % (len(PASSED) - len(FAILED), len(PASSED)))
        if FAILED:
            for name, err in FAILED:
                print("  FAILED %s: %s" % (name, err))
            return 1
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
