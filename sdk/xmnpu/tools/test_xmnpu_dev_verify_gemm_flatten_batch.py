#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Offline unit tests for ``tools/xmnpu_dev_verify_gemm_flatten_batch.py``.

Covers the flatten / batch Route A stock GEMM OC>64 device-verify tool without
touching a real device (fake adb on PATH; default CLI path never calls adb):

  * HelperTests        - spec/geometry, golden & payload hashes/layouts, run.sh
                         safety (`sh -n`, tokens, remote-dir validation),
                         shape-parameterised evaluate_output, transition checks.
  * HostBuildTests     - default host/offline build for batch & flatten C=32:
                         lowering geometry (Q61 width-pad path), interpret vs
                         golden, bundle/ELF/const contracts, explicit guard
                         preflight, guard negatives, CLI host-only no-adb path
                         and --run-device without --confirm-window refusal.
  * DeviceWindowTests  - full single-window protocol against a fake adb:
                         healthy batch & flatten C=32, frozen failures (runner
                         rc, wrong numeric output, runner sha mismatch/missing/
                         unverified, no rc, lock not acquired, timeout), health
                         before blocked (offline / no root / wrong boot_id),
                         post-window boot_id change, existing evidence dir
                         refused, host-not-ok refused; push/run/rm counts and
                         cleanup evidence; no retries.

Run with: tools/mlvenv/bin/python tools/test_xmnpu_dev_verify_gemm_flatten_batch.py
"""
from __future__ import annotations

import atexit
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(TOOLS_DIR)
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)

import xmnpu_dev_verify_gemm_flatten_batch as FB  # noqa: E402

# 与 Q66 预审报告对齐的独立复算 hash (seed=20261229)
EXPECTED = {
    "batch": {
        "input_payload": "bc4df340895b9300ed00eddd93402da0126741c8e9b20a54525835745147c832",
        "golden": "3c4774d0937876d5b1f9741947dc972b94dddf7732c88ad538783802b3f9b809",
        "w_f16": "c9fb29cf1df61a4b994ef5d8c77d6211290add4ba2752309481298c90a9b2a58",
        "input_bytes": 1024,
        "output_bytes": 2048,
    },
    "flatten_c32": {
        "input_payload": "81043485ad73fd839637333dfa5869a99c1ded175c377ac5ec41b5ae24c8b074",
        "golden": "dd0dfa9ddb70d2cff5496878ef43a7fc3477414c283d748982301cb3b23fb481",
        "w_f16": "78dcb8d5e2b472d2940f84cf2efed39dfa4277fe8fde89ac8ba182339506c1da",
        "input_bytes": 1024,
        "output_bytes": 256,
    },
    "flatten_c64": {
        "input_payload": "724a2bfe3eb496d47d3625c21b9c395c506d34140caa896f6ee365d0eacac2c4",
        "golden": "8ceb0b40475c54ea84cce9b00fcd798fcc16eeac0184df23e65740d5a6446a42",
        "w_f16": "357014f3771535af3ddd8d555631ca9e42771d8ac053990f35fb357b87be739b",
        "input_bytes": 2048,
        "output_bytes": 256,
    },
}


FAKE_ADB_PY = r'''#!/usr/bin/env python3
import os
import shutil
import sys

STATE = os.environ.get("FAKE_ADB_STATE")
if not STATE:
    sys.stderr.write("FAKE_ADB_STATE not set\n")
    sys.exit(99)
FS = os.path.join(STATE, "fs")
os.makedirs(STATE, exist_ok=True)
with open(os.path.join(STATE, "log.txt"), "a", encoding="utf-8") as fh:
    fh.write(" ".join(sys.argv[1:]) + "\n")

args = sys.argv[1:]
if args[:1] == ["-s"]:
    args = args[2:]

KIND = os.environ.get("FAKE_ADB_KIND", "batch")
if KIND == "flatten":
    REQUIRED_STAGE = ("plan.xkg", "convSplitHW.elf", "demo_add_f16_copy.elf",
                      "input.bin", "const_0.bin", "run.sh")
    RUN_TOKENS = ("--in-file in_x:input.bin",
                  "--in-file s_convphys_gemm_flat_y__w:const_0.bin",
                  "--out-file v_y:y.bin")
else:
    REQUIRED_STAGE = ("plan.xkg", "convSplitHW.elf", "demo_add_f16_copy.elf",
                      "input.bin", "const_0.bin", "const_1.bin", "run.sh")
    RUN_TOKENS = ("--in-file in_a:input.bin",
                  "--in-file s_convphys_gemm_b_y_b0__w:const_0.bin",
                  "--in-file s_convphys_gemm_b_y_b1__w:const_1.bin",
                  "--out-file v_y:y.bin")
RUNNER_SHA = "6cccfb7a793bb13130bb0d677662bb0c5d35f2ced6a30366e5c13cfad6713986"
EXPECTED_BOOT = "26dedf3e-08ea-45fa-84f7-a615a0c1101a"


def online():
    return os.environ.get("FAKE_ADB_ONLINE", "1") == "1"


def root_ok():
    return os.environ.get("FAKE_ADB_ROOT", "1") == "1"


def fs_path(remote):
    return os.path.join(FS, remote.lstrip("/"))


if not args:
    sys.exit(1)

if args[0] == "devices":
    print("List of devices attached")
    if online():
        print("192.168.233.158:5555\tdevice")
    sys.exit(0)

if args[0] == "push":
    local, remote = args[1], args[2]
    dst = fs_path(remote)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copyfile(local, dst)
    print("1 file pushed")
    sys.exit(0)

if args[0] == "pull":
    remote, local = args[1], args[2]
    src = fs_path(remote)
    if not os.path.isfile(src):
        print("remote object does not exist")
        sys.exit(1)
    shutil.copyfile(src, local)
    print("1 file pulled")
    sys.exit(0)

if args[0] == "shell":
    cmd = " ".join(args[1:])
    if cmd == "cat /proc/sys/kernel/random/boot_id":
        if not online():
            sys.exit(1)
        after = os.environ.get("FAKE_ADB_BOOT_ID_AFTER")
        cnt_path = os.path.join(STATE, "bootcount")
        cnt = 0
        if os.path.isfile(cnt_path):
            try:
                with open(cnt_path, encoding="utf-8") as fh:
                    cnt = int(fh.read().strip() or "0")
            except Exception:
                cnt = 0
        with open(cnt_path, "w", encoding="utf-8") as fh:
            fh.write(str(cnt + 1) + "\n")
        if after and cnt >= 1:
            print(after)
        else:
            print(os.environ.get("FAKE_ADB_BOOT_ID", EXPECTED_BOOT))
        sys.exit(0)
    if cmd == "cat /proc/uptime":
        if not online():
            sys.exit(1)
        print("12345.00 67890.00")
        sys.exit(0)
    if cmd == "su -c id":
        if not online():
            sys.exit(1)
        if root_ok():
            print("uid=0(root) gid=0(root) context=u:r:ksu:s0")
        else:
            print("uid=2000(shell) gid=2000(shell) context=u:r:shell:s0")
        sys.exit(0)
    if "if [ -e " in cmd and cmd.endswith("echo CREATED; fi"):
        remote = cmd.split("if [ -e ", 1)[1].split(" ];", 1)[0].strip().strip("'")
        d = fs_path(remote)
        if os.path.exists(d):
            print("EXISTS")
        else:
            os.makedirs(d, exist_ok=True)
            print("CREATED")
        sys.exit(0)
    if 'su -c "sh ' in cmd and cmd.endswith('/run.sh"'):
        remote_dir = cmd.split('su -c "sh ', 1)[1].rsplit('/run.sh"', 1)[0]
        for name in REQUIRED_STAGE:
            if not os.path.isfile(fs_path(remote_dir + "/" + name)):
                print("missing pushed " + name)
                sys.exit(90)
        with open(fs_path(remote_dir + "/run.sh"), encoding="utf-8") as fh:
            txt = fh.read()
        tokens = (".devlock", "flock -n -x 0", "timeout 30",
                  "RUNNER_SHA_VERIFIED=1", "RUNNER_SHA_MISMATCH=1",
                  "RUNNER_SHA256=MISSING", "RUNNER_RC=94", "RUNNER_RC=95",
                  RUNNER_SHA) + RUN_TOKENS
        for tok in tokens:
            if tok not in txt:
                print("run.sh missing token: " + tok)
                sys.exit(90)
        mode = os.environ.get("FAKE_ADB_MODE", "ok")
        if mode == "timeout":
            print("TIMEOUT after 90 seconds")
            sys.exit(124)
        if mode == "nolock":
            print("RUNNER_SHA256=" + RUNNER_SHA)
            print("RUNNER_SHA_VERIFIED=1")
            print("RUNNER_RC=0")
            sys.exit(0)
        print("LOCK_ACQUIRED")
        if mode == "shamismatch":
            print("RUNNER_SHA256=" + "0" * 64)
            print("RUNNER_SHA_MISMATCH=1")
            print("RUNNER_RC=95")
            sys.exit(95)
        if mode == "shamissing":
            print("RUNNER_SHA256=MISSING")
            print("RUNNER_RC=94")
            sys.exit(94)
        print("RUNNER_SHA256=" + RUNNER_SHA)
        if mode == "shaunverified":
            print("RUNNER_RC=0")
            sys.exit(0)
        print("RUNNER_SHA_VERIFIED=1")
        if mode == "runner7":
            print("RUNNER_RC=7")
            sys.exit(7)
        if mode == "norc":
            print("simulated missing rc")
            sys.exit(0)
        out = fs_path(remote_dir + "/y.bin")
        if mode == "wrong":
            with open(out, "wb") as fh:
                fh.write(b"\x00" * 4096)
        else:
            with open(os.environ["FAKE_ADB_EXPECTED_Y"], "rb") as fh:
                data = fh.read()
            if os.environ.get("FAKE_ADB_BAD_Y", "0") == "1":
                data = bytes([data[0] ^ 0x7F]) + data[1:]
            with open(out, "wb") as fh:
                fh.write(data + b"\x00" * (4096 - len(data)))
        print("wrote y.bin <- buf v_y (4096 bytes)")
        print("RUNNER_RC=0")
        sys.exit(0)
    if cmd.startswith("rm -rf "):
        remote = cmd[len("rm -rf "):].strip().strip("'")
        path = fs_path(remote)
        if os.path.isdir(path):
            shutil.rmtree(path)
        print("removed")
        sys.exit(0)
    print("unhandled shell cmd: " + cmd)
    sys.exit(77)

print("unhandled args: " + " ".join(args))
sys.exit(78)
'''


def make_fake_adb(tmpdir):
    bin_dir = os.path.join(tmpdir, "fakebin")
    os.makedirs(bin_dir, exist_ok=True)
    py = os.path.join(bin_dir, "fake_adb.py")
    with open(py, "w", encoding="utf-8") as fh:
        fh.write(FAKE_ADB_PY)
    wrapper = os.path.join(bin_dir, "adb")
    with open(wrapper, "w", encoding="utf-8") as fh:
        fh.write("#!/bin/sh\nexec %s %s \"$@\"\n"
                 % (shlex.quote(sys.executable), shlex.quote(py)))
    os.chmod(wrapper, 0o755)
    state = os.path.join(tmpdir, "state")
    os.makedirs(state, exist_ok=True)
    return wrapper, state


def _log_text(state):
    p = os.path.join(state, "log.txt")
    if not os.path.isfile(p):
        return ""
    with open(p, encoding="utf-8") as fh:
        return fh.read()


def _sha_of(tmpdir, spec):
    model = FB.generate_model(tmpdir, spec)
    golden = FB.build_golden(tmpdir, spec, model)
    return model, golden


# 进程级复用: 主机产物构建一次, HostBuildTests 与 DeviceWindowTests 共用
_TMP = tempfile.mkdtemp(prefix="xmnpu_fb_verify_")
atexit.register(shutil.rmtree, _TMP, True)
_HOST_CACHE = {}


def ensure_host(tag):
    if tag in _HOST_CACHE:
        return _HOST_CACHE[tag]
    if tag == "batch":
        spec = FB.make_spec("batch")
    else:
        spec = FB.make_spec("flatten", 32)
    out = os.path.join(_TMP, "host_" + tag)
    host = FB.build_host(out, spec)
    _HOST_CACHE[tag] = (host, out, spec)
    return _HOST_CACHE[tag]


class HelperTests(unittest.TestCase):
    def test_make_spec_geometry(self):
        b = FB.make_spec("batch")
        self.assertEqual(b["conv"]["H"], 4)
        self.assertEqual(b["conv"]["W"], 16)
        self.assertEqual(b["conv"]["C"], 64)
        self.assertEqual(b["conv"]["OC"], 128)
        self.assertEqual((b["conv"]["KH"], b["conv"]["KW"]), (1, 1))
        self.assertEqual(b["conv_width_pad"], 2)
        self.assertEqual(len(b["const_buffers"]), 2)
        self.assertEqual(b["input_shape"], [2, 4, 64])
        self.assertEqual(b["output_shape"], [2, 4, 128])
        for c in (32, 64):
            f = FB.make_spec("flatten", c)
            self.assertEqual(f["conv"]["H"], 4)
            self.assertEqual(f["conv"]["W"], 19)
            self.assertEqual(f["conv"]["C"], c)
            self.assertEqual(f["conv"]["OC"], 128)
            self.assertEqual((f["conv"]["KH"], f["conv"]["KW"]), (4, 4))
            self.assertEqual(f["K"], c * 16)
            self.assertEqual(f["conv_width_pad"], 1)
            self.assertEqual(f["input_shape"], [1, c, 4, 4])
            self.assertEqual(f["physical_shape"], [1, 4, 4, c])
            self.assertEqual(f["output_shape"], [1, 128])
            self.assertEqual(f["input_payload_bytes"], 16 * c * 2)
            self.assertEqual(f["const_payload_bytes"], c * 16 * 128 * 2)
        with self.assertRaises(ValueError):
            FB.make_spec("flatten", 16)
        with self.assertRaises(ValueError):
            FB.make_spec("nope")

    def test_golden_hashes_and_layouts(self):
        for tag, shape, fc in (("batch", "batch", 32),
                               ("flatten_c32", "flatten", 32),
                               ("flatten_c64", "flatten", 64)):
            spec = FB.make_spec(shape, fc)
            tmp = tempfile.mkdtemp(dir=_TMP, prefix="golden_%s_" % tag)
            model, golden = _sha_of(tmp, spec)
            exp = EXPECTED[tag]
            self.assertTrue(golden["ok"], tag)
            self.assertEqual(golden["input"]["sha256"], exp["input_payload"], tag)
            self.assertEqual(golden["expected"]["sha256"], exp["golden"], tag)
            self.assertEqual(golden["weights"]["f16_operand_sha256"],
                             exp["w_f16"], tag)
            self.assertEqual(golden["input"]["payload_bytes"],
                             exp["input_bytes"], tag)
            self.assertEqual(golden["expected"]["payload_bytes"],
                             exp["output_bytes"], tag)
            payload = golden["_arrays"]["input_payload"]
            self.assertEqual(len(payload), spec["input_payload_bytes"])
            if shape == "flatten":
                c = spec["C"]
                arr = np.frombuffer(payload, dtype="<f2").reshape(1, 4, 4, c)
                x16 = np.asarray(model["input_array"].astype(np.float16),
                                 dtype="<f2")
                # NHWC physical payload == transpose of NCHW logical input
                self.assertEqual(arr[0, :, :, :].tobytes(),
                                 np.ascontiguousarray(
                                     x16[0].transpose(1, 2, 0)).tobytes())
                self.assertEqual(golden["input"]["physical_layout"], "NHWC")
            else:
                arr = np.frombuffer(payload, dtype="<f2").reshape(2, 4, 64)
                x16 = np.asarray(model["input_array"].astype(np.float16),
                                 dtype="<f2")
                self.assertEqual(arr.tobytes(), x16.tobytes())
            self.assertEqual(model["opset"], 13)
            self.assertEqual(model["node_types"],
                             ["Reshape", "MatMul"] if shape == "flatten"
                             else ["MatMul"])
            self.assertTrue(golden["reference"]["cross_check_ok"])
            self.assertLess(golden["reference"]
                            ["cross_check_np_matmul_fp64_max_abs"], 1e-5)

    def test_build_run_script_safety(self):
        for shape, tag in (("batch", "batch"), ("flatten", "flatten")):
            spec = FB.make_spec(shape)
            tdir = ("dev_verify_gemm_flatten_20260101_000001"
                    if shape == "flatten"
                    else "dev_verify_gemm_batch_20260101_000001")
            script = FB.build_run_script(FB.RUNNER_DIR + "/" + tdir, spec)
            for tok in (".devlock", "flock -n -x 0", "sleep 1", "LOCK_ACQUIRED",
                        "timeout 30", "LD_LIBRARY_PATH=" + FB.LIB_PATH,
                        "RUNNER_SHA_VERIFIED=1", "RUNNER_SHA_MISMATCH=1",
                        "RUNNER_SHA256=MISSING", "RUNNER_RC=94",
                        "RUNNER_RC=95", FB.RUNNER_SHA256,
                        "--plan plan.xkg --elf-dir .",
                        "--out-file v_y:y.bin", "DEVLOCK_BUSY_30S"):
                self.assertIn(tok, script, (shape, tok))
            self.assertIn("--in-file in_%s:input.bin"
                          % ("a" if shape == "batch" else "x"), script)
            for buf, st in zip(spec["const_buffers"],
                               spec["const_stage_names"]):
                self.assertIn("--in-file %s:%s" % (buf, st), script)
            self.assertIn("timeout %d" % FB.TIMEOUT_S, script)
            self.assertIn('"$i" -ge %d' % FB.LOCK_WAIT_S, script)
            self.assertEqual(script.count("$RUNNER --plan"), 1)
            self.assertTrue(script.endswith("\n"))
            self.assertEqual(script.count("exec 0<"), 1)
            path = os.path.join(_TMP, "run_%s.sh" % shape)
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(script)
            rc = subprocess.run(["sh", "-n", path],
                                capture_output=True, text=True)
            self.assertEqual(rc.returncode, 0, rc.stderr)

    def test_build_run_script_rejects_unsafe_remote(self):
        spec = FB.make_spec("batch")
        for bad in ("/system/x", FB.RUNNER_DIR + "/dev_verify_gemm_oc_20260101_000001",
                    FB.RUNNER_DIR + "/../evil",
                    FB.RUNNER_DIR + "/dev_verify_gemm_batch_xx"):
            with self.assertRaises(ValueError):
                FB.build_run_script(bad, spec)

    def test_stage_names(self):
        b = FB.stage_files(FB.make_spec("batch"))
        f = FB.stage_files(FB.make_spec("flatten", 32))
        self.assertEqual([n for n, _ in b],
                         ["plan.xkg", "convSplitHW.elf",
                          "demo_add_f16_copy.elf", "input.bin",
                          "const_0.bin", "const_1.bin"])
        self.assertEqual([n for n, _ in f],
                         ["plan.xkg", "convSplitHW.elf",
                          "demo_add_f16_copy.elf", "input.bin",
                          "const_0.bin"])

    def test_evaluate_output_by_shape(self):
        for shape, fc, tag in (("batch", 32, "batch"),
                               ("flatten", 32, "flatten_c32"),
                               ("flatten", 64, "flatten_c64")):
            spec = FB.make_spec(shape, fc)
            tmp = tempfile.mkdtemp(dir=_TMP, prefix="eval_%s_" % tag)
            _, golden = _sha_of(tmp, spec)
            arr = golden["_arrays"]
            exp = arr["expected_bytes"]
            ref_logical = arr["ref_logical"]
            ref_f16 = arr["ref_f16op"]
            out_shape = spec["output_shape"]
            good_raw = exp + b"\x00" * (spec["output_buffer_bytes"] - len(exp))
            res = FB.evaluate_output(good_raw, exp, ref_logical, ref_f16,
                                     out_shape)
            self.assertTrue(res["ok"], (tag, res.get("error")))
            self.assertTrue(res["size_ok"])
            self.assertTrue(res["finite"])
            self.assertEqual(res["shape"], out_shape)
            self.assertEqual(res["ulp_vs_expected_f16"]["max"], 0)
            self.assertEqual(res["got_sha256"], res["expected_sha256"])
            # short raw -> size_ok False
            short = FB.evaluate_output(good_raw[: len(exp) - 2], exp,
                                       ref_logical, ref_f16, out_shape)
            self.assertFalse(short["size_ok"])
            self.assertFalse(short["ok"])
            # zeros -> finite but numeric mismatch
            zeros = b"\x00" * spec["output_buffer_bytes"]
            bad = FB.evaluate_output(zeros, exp, ref_logical, ref_f16,
                                     out_shape)
            self.assertTrue(bad["size_ok"])
            self.assertFalse(bad["ok"])
            self.assertFalse(bad["vs_f32_reference"]["ok"])
            # NaN payload -> finite False
            nan_raw = np.full(len(exp) // 2, np.nan,
                              dtype="<f2").tobytes() + b"\x00" * (
                spec["output_buffer_bytes"] - len(exp))
            nan = FB.evaluate_output(nan_raw, exp, ref_logical, ref_f16,
                                     out_shape)
            self.assertFalse(nan["finite"])
            self.assertFalse(nan["ok"])

    def test_transition_checks(self):
        h0 = {"boot_id": FB.EXPECTED_BOOT_ID, "uptime": "100.0 2.0",
              "id": "uid=0(root)", "ok": True, "problems": []}
        h1 = dict(h0, uptime="110.0 2.0")
        self.assertEqual(FB._check_transition(h0, h1), [])
        changed = dict(h1, boot_id="00000000-0000-0000-0000-000000000000")
        probs = FB._check_transition(h0, changed)
        self.assertTrue(any("boot_id changed" in p for p in probs))
        back = dict(h1, uptime="10.0 2.0")
        probs = FB._check_transition(h0, back)
        self.assertTrue(any("uptime went backwards" in p for p in probs))
        noroot = dict(h1, id="uid=2000(shell)")
        probs = FB._check_transition(h0, noroot)
        self.assertTrue(any("root lost" in p for p in probs))

    def test_parse_plan_buffers(self):
        plan = ("hdr\nbuf in_a 5120 in\nbuf s_xinb_y_b0 4096 zero\n"
                "buf v_y 4096 zero\nnode n0_copy2d\n")
        bufs = FB._parse_plan_buffers(plan)
        self.assertEqual(bufs["in_a"], {"bytes": 5120, "kind": "in"})
        self.assertEqual(bufs["s_xinb_y_b0"], {"bytes": 4096, "kind": "zero"})
        self.assertEqual(bufs["v_y"]["bytes"], 4096)


class HostBuildTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(dir=_TMP, prefix="hosttests_")
        cls.fake_adb, cls.state = make_fake_adb(cls.tmp)
        cls.host_batch, cls.out_batch, cls.spec_batch = ensure_host("batch")
        cls.host_flat, cls.out_flat, cls.spec_flat = ensure_host("flatten")

    def test_host_batch_ok(self):
        h = self.host_batch
        self.assertTrue(h["ok"], [k for k, v in h["checks"].items() if not v])
        self.assertEqual(h["shape"]["kind"], "batch")
        self.assertEqual(h["shape_label"], "batch B=2,M=4,K=64,N=128")
        sp = h["stock_path"]
        self.assertTrue(sp["ok"], [k for k, v in sp["checks"].items() if not v])
        self.assertEqual(sp["conv_nodes"], 2)
        self.assertEqual(sp["copy2d_nodes"], 8)
        self.assertEqual(sp["conv"]["W"], 16)
        self.assertEqual(sp["conv"]["KH"], 1)
        self.assertEqual(sp["conv"]["KW"], 1)
        self.assertEqual(sp["conv"]["C"], 64)
        self.assertEqual(sp["conv"]["OC"], 128)
        self.assertEqual(sp["plan_nodes"], 10)
        self.assertEqual(sp["plan_edges"], 9)
        self.assertEqual(sp["logical_conv"]["conv_width_pad"], 2)
        self.assertTrue(sp["conv_geometry"]["guard_safe"])
        self.assertTrue(sp["conv_geometry"]["guard_unpadded_rejected"])
        st = sp["lowering_stats"]
        self.assertEqual(st["conv_stock"], 2)
        self.assertEqual(st["conv_width_pad"], 2)
        self.assertEqual(st["gemm_fused_conv"], 0)
        self.assertEqual(st["matmul_batch_nodes"], 1)
        self.assertEqual(st["copy2d_nodes"], 8)
        self.assertEqual(st["emitted_nodes"], 10)
        self.assertEqual(st["output_rank_3"], 1)
        self.assertEqual(st["rank3_inputs"], 1)
        self.assertEqual(set(sp["scratch"]),
                         {"s_xinb_y_b0", "s_cwidth_gemm_b_y_b0",
                          "s_convphys_gemm_b_y_b0", "s_bout_y_b0",
                          "s_xinb_y_b1", "s_cwidth_gemm_b_y_b1",
                          "s_convphys_gemm_b_y_b1", "s_bout_y_b1"})
        self.assertEqual(sp["scratch"]["s_convphys_gemm_b_y_b0"]["bytes"],
                         20480)
        self.assertEqual(h["interpret"]["ok"], True)
        self.assertEqual(h["interpret"]["shape"], [2, 4, 128])
        self.assertTrue(h["guard"]["ok"])
        self.assertTrue(h["bundle"]["plan_sha_matches_compile"])
        self.assertEqual(h["files"]["conv_elf"],
                         "bundle/elfs/convSplitHW.elf")
        self.assertEqual(h["files"]["demo_elf"],
                         "bundle/elfs/demo_add_f16_copy.elf")
        self.assertEqual(len(h["const_files"]), 2)

    def test_host_flatten_ok(self):
        h = self.host_flat
        self.assertTrue(h["ok"], [k for k, v in h["checks"].items() if not v])
        self.assertEqual(h["shape"]["kind"], "flatten")
        self.assertEqual(h["shape_label"],
                         "flatten C=32,H=4,W=4,N=128 (K=512)")
        sp = h["stock_path"]
        self.assertTrue(sp["ok"], [k for k, v in sp["checks"].items() if not v])
        self.assertEqual(sp["conv_nodes"], 1)
        self.assertEqual(sp["copy2d_nodes"], 2)
        self.assertEqual(sp["conv"]["W"], 19)
        self.assertEqual(sp["conv"]["KH"], 4)
        self.assertEqual(sp["conv"]["KW"], 4)
        self.assertEqual(sp["conv"]["H"], 4)
        self.assertEqual(sp["conv"]["C"], 32)
        self.assertEqual(sp["conv"]["OC"], 128)
        self.assertEqual(sp["conv"]["pad"], 0)
        self.assertEqual(sp["plan_nodes"], 3)
        self.assertEqual(sp["plan_edges"], 2)
        self.assertEqual(sp["logical_conv"]["conv_width_pad"], 1)
        self.assertTrue(sp["conv_geometry"]["guard_safe"])
        self.assertTrue(sp["conv_geometry"]["guard_unpadded_rejected"])
        st = sp["lowering_stats"]
        self.assertEqual(st["conv_stock"], 1)
        self.assertEqual(st["conv_width_pad"], 1)
        self.assertEqual(st["gemm_fused_conv"], 1)
        self.assertEqual(st["copy2d_nodes"], 2)
        self.assertEqual(st["emitted_nodes"], 3)
        self.assertEqual(st["output_rank_2"], 1)
        self.assertEqual(set(sp["scratch"]),
                         {"s_cwidth_gemm_flat_y", "s_convphys_gemm_flat_y"})
        self.assertEqual(sp["scratch"]["s_cwidth_gemm_flat_y"]["bytes"], 8960)
        self.assertEqual(sp["scratch"]["s_convphys_gemm_flat_y"]["bytes"], 8192)
        self.assertEqual(h["interpret"]["ok"], True)
        self.assertEqual(h["interpret"]["shape"], [1, 128])
        self.assertTrue(h["guard"]["ok"])
        self.assertTrue(h["bundle"]["plan_sha_matches_compile"])
        self.assertEqual(len(h["const_files"]), 1)

    def test_golden_hashes_in_host_report(self):
        for h, tag in ((self.host_batch, "batch"),
                       (self.host_flat, "flatten_c32")):
            exp = EXPECTED[tag]
            g = h["golden"]
            self.assertEqual(g["expected_f16"]["sha256"], exp["golden"], tag)
            self.assertEqual(g["input"]["sha256"], exp["input_payload"], tag)
            self.assertEqual(g["weights"]["f16_operand_sha256"],
                             exp["w_f16"], tag)
            self.assertEqual(g["expected_f16"]["payload_bytes"],
                             exp["output_bytes"], tag)
            self.assertTrue(g["cross_check_ok"])
            self.assertEqual(g["tolerance"]["atol"], FB.ATOL)
            self.assertEqual(g["tolerance"]["rtol"], FB.RTOL)
            self.assertEqual(h["hashes"]["golden_f16"], exp["golden"], tag)

    def test_host_files_sizes_and_sha(self):
        for h, spec in ((self.host_batch, self.spec_batch),
                        (self.host_flat, self.spec_flat)):
            out = h["out_dir"]
            files = h["files"]
            hashes = h["hashes"]
            sizes = h["sizes"]
            self.assertTrue(os.path.isfile(os.path.join(out, files["model"])))
            self.assertTrue(os.path.isfile(os.path.join(out, files["plan"])))
            self.assertEqual(sizes["plan"], h["compile"]["plan_bytes"])
            self.assertEqual(hashes["plan"], h["compile"]["plan_sha256"])
            self.assertEqual(hashes["plan"], h["bundle"]["plan_sha256"])
            self.assertEqual(sizes["conv_elf"], os.path.getsize(
                os.path.join(out, files["conv_elf"])))
            self.assertEqual(hashes["conv_elf"], FB.CONV_ELF_SHA256)
            self.assertEqual(hashes["demo_elf"], FB.DEMO_ELF_SHA256)
            self.assertEqual(sizes["input_padded"], spec["input_buffer_bytes"])
            self.assertEqual(sizes["input_payload"],
                             spec["input_payload_bytes"])
            self.assertEqual(sizes["golden_f16"], spec["output_payload_bytes"])
            for i in range(len(spec["const_buffers"])):
                key = "const_%d" % i
                self.assertEqual(sizes[key], spec["const_buffer_bytes"])
                self.assertEqual(hashes[key], h["bundle"]["consts"][i]["sha256"])
            # padded input content == payload + zero padding
            with open(os.path.join(out, files["input_payload"]), "rb") as fh:
                payload = fh.read()
            with open(os.path.join(out, files["input_padded"]), "rb") as fh:
                padded = fh.read()
            self.assertEqual(padded[:len(payload)], payload)
            self.assertEqual(padded[len(payload):],
                             b"\x00" * (spec["input_buffer_bytes"]
                                        - len(payload)))
            self.assertTrue(h["checks"]["input_padded_content"])

    def test_bundle_manifest_and_guard_outputs(self):
        for h, spec in ((self.host_batch, self.spec_batch),
                        (self.host_flat, self.spec_flat)):
            out = h["out_dir"]
            with open(os.path.join(out, h["files"]["manifest"]),
                      encoding="utf-8") as fh:
                man = json.load(fh)
            self.assertTrue(man["ok"])
            self.assertEqual(man["issues"], [])
            self.assertEqual(len(man["inputs"]), 1)
            self.assertEqual(man["inputs"][0]["name"], spec["input_name"])
            self.assertEqual(man["inputs"][0]["logical_shape"],
                             spec["input_shape"])
            self.assertEqual(man["inputs"][0]["physical_shape"],
                             spec["physical_shape"])
            self.assertEqual(man["inputs"][0]["dtype"], "f16")
            self.assertEqual(len(man["outputs"]), 1)
            self.assertEqual(man["outputs"][0]["logical_shape"],
                             spec["output_shape"])
            self.assertEqual(len(man["consts"]), len(spec["const_buffers"]))
            self.assertEqual([c["buffer"] for c in man["consts"]],
                             spec["const_buffers"])
            self.assertEqual(len(man["elfs"]["resolved"]), 2)
            self.assertTrue(man["guard"]["ok"])
            # explicit guard preflight outputs
            self.assertTrue(h["guard"]["ok"])
            waived = {c["name"]: c["waived"] for c in h["guard"]["checks"]}
            self.assertEqual(waived, {"plan": 42, "elf_conv": 31,
                                      "elf_demo": 11, "host": None})
            for c in h["guard"]["checks"]:
                with open(os.path.join(out, c["output_file"]),
                          encoding="utf-8") as fh:
                    txt = fh.read()
                self.assertIn("PASS", txt, c["name"])
                if c["kind"] == "host":
                    self.assertIn("HOST TOTAL: 3 targets, 0 violation(s)", txt)
                else:
                    self.assertIn("errors=0", txt, c["name"])

    def test_guard_rejects_unpadded_geometry(self):
        from xmnpu_conv_geometry import check_convsplit_geometry

        for args in ((4, 19, 32, 128, 4, 4, 0),
                     (4, 19, 64, 128, 4, 4, 0),
                     (4, 16, 64, 128, 1, 1, 0)):
            safe, reason, _ = check_convsplit_geometry("f16", *args)
            self.assertTrue(safe, args)
            self.assertIn("OW=16", reason)
        for args in ((4, 4, 32, 128, 4, 4, 0),
                     (4, 4, 64, 128, 4, 4, 0),
                     (4, 1, 64, 128, 1, 1, 0)):
            safe, reason, _ = check_convsplit_geometry("f16", *args)
            self.assertFalse(safe, args)
            self.assertIn("OW=1", reason)

    def test_cli_host_only_default_never_touches_adb(self):
        for shape in ("batch", "flatten"):
            out = os.path.join(self.tmp, "cli_host_" + shape)
            state = os.path.join(self.tmp, "cli_state_" + shape)
            os.makedirs(state, exist_ok=True)
            env = dict(os.environ)
            env["PATH"] = os.path.dirname(self.fake_adb) + os.pathsep \
                + env.get("PATH", "")
            env["FAKE_ADB_STATE"] = state
            proc = subprocess.run(
                [sys.executable, os.path.join(TOOLS_DIR,
                                              "xmnpu_dev_verify_gemm_flatten_batch.py"),
                 "--shape", shape, "--out-dir", out],
                capture_output=True, text=True, env=env, timeout=300)
            self.assertEqual(proc.returncode, 0,
                             proc.stdout + "\n" + proc.stderr)
            self.assertIn("HOST / OFFLINE PRECHECK: PASS", proc.stdout)
            self.assertIn("NOTE: default is host/offline only", proc.stdout)
            self.assertIn("shape=%s" % ("batch B=2,M=4,K=64,N=128"
                                        if shape == "batch"
                                        else "flatten C=32,H=4,W=4,N=128 (K=512)"),
                          proc.stdout)
            self.assertTrue(os.path.isfile(
                os.path.join(out, "host_summary.json")))
            self.assertEqual(_log_text(state), "",
                             "default host path must not call adb")

    def test_cli_refuses_run_device_without_confirm(self):
        for shape in ("batch", "flatten"):
            out = os.path.join(self.tmp, "cli_refuse_" + shape)
            state = os.path.join(self.tmp, "cli_refuse_state_" + shape)
            os.makedirs(state, exist_ok=True)
            env = dict(os.environ)
            env["PATH"] = os.path.dirname(self.fake_adb) + os.pathsep \
                + env.get("PATH", "")
            env["FAKE_ADB_STATE"] = state
            proc = subprocess.run(
                [sys.executable, os.path.join(TOOLS_DIR,
                                              "xmnpu_dev_verify_gemm_flatten_batch.py"),
                 "--shape", shape, "--run-device", "--out-dir", out],
                capture_output=True, text=True, env=env, timeout=120)
            self.assertEqual(proc.returncode, 3, proc.stdout + proc.stderr)
            self.assertIn("DEVICE WINDOW REFUSED", proc.stdout)
            self.assertNotIn("HOST / OFFLINE PRECHECK: PASS", proc.stdout)
            self.assertFalse(os.path.exists(out),
                             "refusal must not create out-dir")
            self.assertEqual(_log_text(state), "")

    def test_cli_rejects_bad_flatten_c(self):
        proc = subprocess.run(
            [sys.executable, os.path.join(TOOLS_DIR,
                                          "xmnpu_dev_verify_gemm_flatten_batch.py"),
             "--shape", "flatten", "--flatten-c", "16"],
            capture_output=True, text=True, timeout=60)
        self.assertNotEqual(proc.returncode, 0)


class DeviceWindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(dir=_TMP, prefix="devtests_")
        cls.fake_adb, cls.base_state = make_fake_adb(cls.tmp)
        cls.host_batch, cls.out_batch, cls.spec_batch = ensure_host("batch")
        cls.host_flat, cls.out_flat, cls.spec_flat = ensure_host("flatten")

    def _run(self, kind, timestamp, extra_env=None):
        host, out, spec = ((self.host_batch, self.out_batch, self.spec_batch)
                           if kind == "batch"
                           else (self.host_flat, self.out_flat,
                                 self.spec_flat))
        state = os.path.join(self.tmp, "state_%s_%s" % (kind, timestamp))
        os.makedirs(state, exist_ok=True)
        env = dict(os.environ)
        env.update({
            "FAKE_ADB_STATE": state,
            "FAKE_ADB_KIND": kind,
            "FAKE_ADB_EXPECTED_Y": os.path.join(
                out, host["files"]["golden_f16"]),
        })
        if extra_env:
            env.update(extra_env)
        with mock.patch.dict(os.environ, env, clear=False):
            res = FB.run_device_window(host, out, spec, timestamp=timestamp,
                                       adb_bin=self.fake_adb)
        return res, state

    def _assert_frozen(self, res, state, step, ev_dir=None):
        ev = res["evidence_dir"]
        self.assertFalse(res["ok"])
        self.assertTrue(res["frozen"])
        self.assertFalse(res["blocked"])
        self.assertEqual(res["failed_at"], step, res.get("errors"))
        self.assertTrue(os.path.isfile(os.path.join(ev, "FROZEN.json")))
        self.assertFalse(os.path.isfile(os.path.join(ev, "BLOCKED.json")))
        with open(os.path.join(ev, "FROZEN.json"), encoding="utf-8") as fh:
            fr = json.load(fh)
        self.assertTrue(fr["frozen"])
        self.assertEqual(fr["reason"], step)
        # 无论失败都清理设备目录
        log = _log_text(state)
        self.assertIn("shell rm -rf ", log)
        self.assertTrue(os.path.isfile(os.path.join(ev, "cleanup.txt")))
        self.assertFalse(os.path.isdir(os.path.join(
            state, "fs", res["remote_dir"].lstrip("/"))))
        self.assertIn("health_after", res)
        self.assertTrue(os.path.isfile(os.path.join(ev, "health_after.json")))

    def test_batch_single_window_healthy(self):
        res, state = self._run("batch", "20260101_000001")
        self.assertTrue(res["ok"], res.get("errors"))
        self.assertFalse(res["frozen"])
        self.assertFalse(res["blocked"])
        self.assertEqual(res["tag"], "dev_verify_gemm_batch_20260101_000001")
        self.assertEqual(res["remote_dir"],
                         FB.RUNNER_DIR + "/" + res["tag"])
        self.assertEqual(res["shape"]["kind"], "batch")
        self.assertEqual(res["steps"][0]["step"], "mkdir_remote")
        self.assertIn("CREATED", res["steps"][0]["output"])
        r = res["runner"]
        self.assertTrue(r["sha_verified"])
        self.assertTrue(r["lock_acquired"])
        self.assertFalse(r["lock_busy"])
        self.assertEqual(r["runner_rc"], 0)
        self.assertEqual(r["sha256"], FB.RUNNER_SHA256)
        self.assertNotIn("TIMEOUT", r["output"])
        self.assertTrue(res["cleanup"]["rc"] == 0)
        self.assertEqual(res["compare"]["ok"], True)
        self.assertEqual(res["compare"]["shape"], [2, 4, 128])
        self.assertEqual(res["compare"]["ulp_vs_expected_f16"]["max"], 0)
        self.assertEqual(res["transition"], [])
        ev = res["evidence_dir"]
        for name in ("result.json", "health_before.json", "health_after.json",
                     "runner.txt", "compare.json", "y.bin",
                     "y_payload.f16.bin", "expected_y.f16.bin",
                     "host_summary.json", "manifest.json", "preflight.json",
                     "golden.json", "guard_plan.txt", "guard_elf_conv.txt",
                     "guard_elf_demo.txt", "guard_host.txt", "cleanup.txt",
                     "pull.txt", "push.txt", "mkdir.txt", "sha256sums.txt",
                     "stage/plan.xkg", "stage/convSplitHW.elf",
                     "stage/demo_add_f16_copy.elf", "stage/input.bin",
                     "stage/const_0.bin", "stage/const_1.bin",
                     "stage/run.sh"):
            self.assertTrue(os.path.isfile(os.path.join(ev, name)),
                            "missing evidence: " + name)
        self.assertEqual(os.path.getsize(os.path.join(ev, "y.bin")), 4096)
        self.assertEqual(os.path.getsize(
            os.path.join(ev, "y_payload.f16.bin")), 2048)
        with open(os.path.join(ev, "y_payload.f16.bin"), "rb") as fh:
            got = fh.read()
        with open(os.path.join(ev, "expected_y.f16.bin"), "rb") as fh:
            exp = fh.read()
        self.assertEqual(got, exp)
        self.assertEqual(res["output"]["bytes"], 4096)
        self.assertEqual(res["output"]["sha256"], FB.sha256_file(
            os.path.join(ev, "y.bin")))
        # 调用序列: 一次 mkdir, 7 次 push, 1 次 run, 1 次 pull, 1 次 rm
        log = _log_text(state)
        lines = [ln for ln in log.splitlines() if ln.strip()]
        pushes = [ln for ln in lines if " push " in ln]
        self.assertEqual(len(pushes), 7, pushes)
        runs = [ln for ln in lines if 'su -c "sh ' in ln
                and ln.endswith('/run.sh"')]
        self.assertEqual(len(runs), 1)
        self.assertEqual(len([ln for ln in lines if " pull " in ln]), 1)
        self.assertEqual(len([ln for ln in lines if "shell rm -rf " in ln]), 1)
        self.assertEqual(len([ln for ln in lines if "mkdir -p " in ln]), 1)
        self.assertIn("sha256sums.txt", os.listdir(ev))
        self.assertFalse(os.path.exists(os.path.join(ev, "FROZEN.json")))
        self.assertFalse(os.path.exists(os.path.join(ev, "BLOCKED.json")))
        # run.sh actually pushed
        self.assertIn("push", pushes[0])

    def test_flatten_single_window_healthy(self):
        res, state = self._run("flatten", "20260101_000002")
        self.assertTrue(res["ok"], res.get("errors"))
        self.assertEqual(res["tag"],
                         "dev_verify_gemm_flatten_20260101_000002")
        self.assertEqual(res["shape"]["kind"], "flatten")
        self.assertEqual(res["shape"]["C"], 32)
        self.assertEqual(res["compare"]["ok"], True)
        self.assertEqual(res["compare"]["shape"], [1, 128])
        self.assertEqual(res["compare"]["ulp_vs_expected_f16"]["max"], 0)
        ev = res["evidence_dir"]
        self.assertEqual(os.path.getsize(
            os.path.join(ev, "y_payload.f16.bin")), 256)
        for name in ("stage/plan.xkg", "stage/convSplitHW.elf",
                     "stage/demo_add_f16_copy.elf", "stage/input.bin",
                     "stage/const_0.bin", "stage/run.sh", "cleanup.txt",
                     "compare.json", "expected_y.f16.bin"):
            self.assertTrue(os.path.isfile(os.path.join(ev, name)), name)
        self.assertFalse(os.path.isfile(
            os.path.join(ev, "stage/const_1.bin")))
        log = _log_text(state)
        pushes = [ln for ln in log.splitlines() if " push " in ln]
        self.assertEqual(len(pushes), 6, pushes)
        runs = [ln for ln in log.splitlines() if 'su -c "sh ' in ln
                and ln.endswith('/run.sh"')]
        self.assertEqual(len(runs), 1)
        self.assertEqual(res["transition"], [])
        self.assertEqual(res["cleanup"]["rc"], 0)

    def test_runner_rc_frozen(self):
        res, state = self._run("batch", "20260101_000003",
                               {"FAKE_ADB_MODE": "runner7"})
        self._assert_frozen(res, state, "runner_rc")
        self.assertEqual(res["runner"]["runner_rc"], 7)
        self.assertNotIn("compare", res)
        runs = [ln for ln in _log_text(state).splitlines()
                if 'su -c "sh ' in ln]
        self.assertEqual(len(runs), 1, "no retry allowed")

    def test_wrong_output_frozen(self):
        res, state = self._run("batch", "20260101_000004",
                               {"FAKE_ADB_MODE": "wrong"})
        self._assert_frozen(res, state, "numeric")
        self.assertEqual(res["compare"]["ok"], False)
        self.assertIn("numeric mismatch", res["error"])
        ev = res["evidence_dir"]
        self.assertTrue(os.path.isfile(os.path.join(ev, "compare.json")))

    def test_flatten_wrong_output_frozen(self):
        res, state = self._run("flatten", "20260101_000005",
                               {"FAKE_ADB_MODE": "wrong"})
        self._assert_frozen(res, state, "numeric")
        self.assertEqual(res["compare"]["ok"], False)
        self.assertEqual(res["compare"]["shape"], [1, 128])

    def test_small_perturbation_within_tolerance_accepted(self):
        # 首字节翻转只改低 mantissa 位: 超出 0 ULP 但仍在 Path C atol/rtol 内,
        # 工具按容差判 PASS 并把 ULP 记为诊断 (不把 1-2 ULP 约定错当硬门).
        res, state = self._run("flatten", "20260101_000019",
                               {"FAKE_ADB_BAD_Y": "1"})
        self.assertTrue(res["ok"], res.get("errors"))
        self.assertEqual(res["compare"]["ok"], True)
        self.assertGreater(
            res["compare"]["ulp_vs_expected_f16"]["max"], 0)
        self.assertTrue(res["compare"]["vs_f32_reference"]["ok"])
        self.assertEqual(res["transition"], [])

    def test_sha_mismatch_frozen(self):
        res, state = self._run("batch", "20260101_000006",
                               {"FAKE_ADB_MODE": "shamismatch"})
        self._assert_frozen(res, state, "runner_sha_mismatch")
        self.assertTrue(res["runner"]["sha_mismatch"])
        self.assertEqual(res["runner"]["sha256"], "0" * 64)
        self.assertFalse(res["runner"]["sha_verified"])

    def test_sha_missing_frozen(self):
        res, state = self._run("flatten", "20260101_000007",
                               {"FAKE_ADB_MODE": "shamissing"})
        self._assert_frozen(res, state, "runner_sha_missing")
        self.assertTrue(res["runner"]["sha_missing"])
        self.assertIsNone(res["runner"]["sha256"])

    def test_sha_unverified_frozen(self):
        res, state = self._run("batch", "20260101_000008",
                               {"FAKE_ADB_MODE": "shaunverified"})
        self._assert_frozen(res, state, "runner_sha_not_verified")
        self.assertEqual(res["runner"]["runner_rc"], 0)
        self.assertFalse(res["runner"]["sha_verified"])

    def test_no_runner_rc_frozen(self):
        res, state = self._run("batch", "20260101_000009",
                               {"FAKE_ADB_MODE": "norc"})
        self._assert_frozen(res, state, "runner_no_rc")
        self.assertIsNone(res["runner"]["runner_rc"])

    def test_lock_not_acquired_frozen(self):
        res, state = self._run("flatten", "20260101_000010",
                               {"FAKE_ADB_MODE": "nolock"})
        self._assert_frozen(res, state, "lock_not_acquired")
        self.assertFalse(res["runner"]["lock_acquired"])

    def test_timeout_frozen(self):
        res, state = self._run("batch", "20260101_000011",
                               {"FAKE_ADB_MODE": "timeout"})
        self._assert_frozen(res, state, "runner_timeout")
        runs = [ln for ln in _log_text(state).splitlines()
                if 'su -c "sh ' in ln]
        self.assertEqual(len(runs), 1)

    def test_health_before_offline_blocked(self):
        res, state = self._run("batch", "20260101_000012",
                               {"FAKE_ADB_ONLINE": "0"})
        self.assertTrue(res["blocked"])
        self.assertFalse(res["frozen"])
        self.assertFalse(res["ok"])
        self.assertEqual(res["failed_at"], "health_before")
        ev = res["evidence_dir"]
        self.assertTrue(os.path.isfile(os.path.join(ev, "BLOCKED.json")))
        self.assertFalse(os.path.isfile(os.path.join(ev, "FROZEN.json")))
        log = _log_text(state)
        self.assertNotIn(" push ", log)
        self.assertNotIn("mkdir -p", log)
        self.assertNotIn("rm -rf", log)
        self.assertNotIn("su -c", log)

    def test_health_before_root_missing_blocked(self):
        res, state = self._run("flatten", "20260101_000013",
                               {"FAKE_ADB_ROOT": "0"})
        self.assertTrue(res["blocked"])
        self.assertEqual(res["failed_at"], "health_before")
        self.assertTrue(any("root not available" in p
                            for p in res["health_before"]["problems"]))
        self.assertNotIn(" push ", _log_text(state))
        self.assertTrue(os.path.isfile(
            os.path.join(res["evidence_dir"], "BLOCKED.json")))

    def test_health_before_wrong_boot_id_blocked(self):
        res, state = self._run(
            "batch", "20260101_000014",
            {"FAKE_ADB_BOOT_ID": "00000000-0000-0000-0000-000000000000"})
        self.assertTrue(res["blocked"])
        self.assertEqual(res["failed_at"], "health_before")
        self.assertTrue(any("boot_id" in p
                            for p in res["health_before"]["problems"]))
        self.assertNotIn(" push ", _log_text(state))

    def test_post_window_boot_id_change_frozen(self):
        res, state = self._run(
            "batch", "20260101_000015",
            {"FAKE_ADB_BOOT_ID_AFTER":
             "11111111-1111-1111-1111-111111111111"})
        self._assert_frozen(res, state, "health_transition")
        self.assertTrue(any("boot_id changed" in p
                            for p in res["transition"]))
        self.assertTrue(res["cleanup"]["rc"] == 0)

    def test_existing_evidence_dir_refused(self):
        ts = "20260101_000016"
        ev = os.path.join(self.out_batch,
                          "evidence_dev_verify_gemm_batch_" + ts)
        os.makedirs(ev, exist_ok=True)
        state = os.path.join(self.tmp, "state_existing")
        os.makedirs(state, exist_ok=True)
        env = dict(os.environ)
        env["FAKE_ADB_STATE"] = state
        with mock.patch.dict(os.environ, env, clear=False):
            with self.assertRaises(RuntimeError):
                FB.run_device_window(self.host_batch, self.out_batch,
                                     self.spec_batch, timestamp=ts,
                                     adb_bin=self.fake_adb)
        self.assertEqual(_log_text(state), "")

    def test_invalid_timestamp_refused(self):
        with self.assertRaises(ValueError):
            FB.run_device_window(self.host_batch, self.out_batch,
                                 self.spec_batch, timestamp="bad",
                                 adb_bin=self.fake_adb)

    def test_refuses_host_not_ok(self):
        host = dict(self.host_batch)
        host["ok"] = False
        state = os.path.join(self.tmp, "state_hostfail")
        os.makedirs(state, exist_ok=True)
        env = dict(os.environ)
        env["FAKE_ADB_STATE"] = state
        with mock.patch.dict(os.environ, env, clear=False):
            with self.assertRaises(RuntimeError):
                FB.run_device_window(host, self.out_batch, self.spec_batch,
                                     timestamp="20260101_000017",
                                     adb_bin=self.fake_adb)
        bad = dict(self.host_batch)
        bad["stock_path"] = dict(self.host_batch["stock_path"], ok=False)
        env["FAKE_ADB_STATE"] = state
        with mock.patch.dict(os.environ, env, clear=False):
            with self.assertRaises(RuntimeError):
                FB.run_device_window(bad, self.out_batch, self.spec_batch,
                                     timestamp="20260101_000018",
                                     adb_bin=self.fake_adb)
        self.assertEqual(_log_text(state), "")


if __name__ == "__main__":
    unittest.main(verbosity=2)
