#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tests for tools/xmnpu_dev_verify_gemm_conv.py.

These tests are host-only and never touch a real device:
  * host path: fixed-seed ONNX generation, public-API compile, golden,
    guard ``plan/elf/host`` preflight, and proof that the lowering used the
    stock single-node conv path;
  * CLI default: runs with a fake ``adb`` on PATH and asserts it was never
    invoked;
  * CLI refusal: ``--run-device`` without ``--confirm-window`` exits 3 and
    builds nothing;
  * device orchestration with a fake ``adb``: blocked without device/root or
    with wrong boot_id, successful single window (one runner invocation,
    push/pull/cleanup, compare pass), numeric mismatch -> FROZEN, runner
    nonzero -> FROZEN, exactly one attempt (no retry).

If the read-only stock-conv ELF fixture is unavailable, the fixture-dependent
classes are skipped with a clear message instead of failing.
"""
from __future__ import annotations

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
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)

import xmnpu_dev_verify_gemm_conv as DV  # noqa: E402


# Fake adb used ONLY in this test file.  It simulates the tiny command surface
# that xmnpu_dev_verify_gemm_conv uses; it never contacts a device.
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


def online():
    return os.environ.get("FAKE_ADB_ONLINE", "1") == "1"


def fs_path(remote):
    return os.path.join(FS, remote.lstrip("/"))


def root_ok():
    return os.environ.get("FAKE_ADB_ROOT", "1") == "1"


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
        print(os.environ.get("FAKE_ADB_BOOT_ID", "26dedf3e-08ea-45fa-84f7-a615a0c1101a"))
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
        remote = cmd.split("if [ -e ", 1)[1].split(" ];", 1)[0]
        d = fs_path(remote)
        if os.path.exists(d):
            print("EXISTS")
        else:
            os.makedirs(d, exist_ok=True)
            print("CREATED")
        sys.exit(0)
    if 'su -c "sh ' in cmd and cmd.endswith('/run.sh"'):
        remote_dir = cmd.split('su -c "sh ', 1)[1].rsplit('/run.sh"', 1)[0]
        rsh = fs_path(remote_dir + "/run.sh")
        if not os.path.isfile(rsh):
            print("missing pushed run.sh")
            sys.exit(90)
        with open(rsh, encoding="utf-8") as fh:
            txt = fh.read()
        if ".devlock" not in txt or "flock -n -x 0" not in txt or "timeout 30" not in txt:
            print("run.sh missing lock/timeout")
            sys.exit(90)
        mode = os.environ.get("FAKE_ADB_MODE", "ok")
        print("LOCK_ACQUIRED")
        if mode == "runner7":
            print("RUNNER_RC=7")
            sys.exit(7)
        if mode == "norc":
            print("simulated missing rc")
            sys.exit(0)
        out = fs_path(remote_dir + "/y.bin")
        if mode == "wrong":
            with open(out, "wb") as fh:
                fh.write(b"\x00\x00" + b"\x00" * 4350)
        else:
            with open(os.environ["FAKE_ADB_EXPECTED_Y"], "rb") as fh:
                data = fh.read()
            with open(out, "wb") as fh:
                fh.write(data + b"\x00" * (4352 - len(data)))
        print("wrote y.bin <- buf v_y (4352 bytes)")
        print("RUNNER_RC=0")
        sys.exit(0)
    if cmd.startswith("rm -rf "):
        remote = cmd[len("rm -rf "):].strip()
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
    """Create an executable fake adb wrapper (interpreted via sys.executable)."""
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


def _log_lines(state):
    p = os.path.join(state, "log.txt")
    if not os.path.isfile(p):
        return []
    return [ln for ln in _read_text(p).splitlines() if ln.strip()]


def _read_text(path):
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def _read_bytes(path):
    with open(path, "rb") as fh:
        return fh.read()


def _load_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


class HelperTests(unittest.TestCase):
    """Pure-host helper tests; no fixtures, no adb, no device."""

    def test_reference_and_compare(self):
        rng = np.random.default_rng(1)
        a = rng.standard_normal((DV.M, DV.K)).astype(np.float32)
        w = (rng.standard_normal((DV.K, DV.N)) / 8.0).astype(np.float32)
        ref = DV.reference_matmul(a, w)
        ref_np = np.matmul(a.astype(np.float64), w.astype(np.float64)).astype(np.float32)
        np.testing.assert_allclose(ref, ref_np, rtol=0.0, atol=1e-6)
        ref_f16 = DV.reference_matmul(a.astype(np.float16), w.astype(np.float16))
        expected = np.asarray(ref.astype(np.float16), dtype="<f2")
        exp_bytes = expected.tobytes()
        self.assertEqual(len(exp_bytes), DV.OUTPUT_PAYLOAD_BYTES)

        raw_ok = exp_bytes + b"\x00" * (DV.OUTPUT_BUFFER_BYTES - len(exp_bytes))
        cmp_ok = DV.evaluate_output(raw_ok, exp_bytes, ref, ref_f16)
        self.assertTrue(cmp_ok["ok"], cmp_ok)
        self.assertEqual(cmp_ok["ulp_vs_expected_f16"]["max"], 0)
        self.assertTrue(cmp_ok["vs_f32_reference"]["ok"])

        cmp_short = DV.evaluate_output(exp_bytes[:-2], exp_bytes, ref, ref_f16)
        self.assertFalse(cmp_short["ok"])
        self.assertFalse(cmp_short["size_ok"])

        cmp_zero = DV.evaluate_output(b"\x00" * DV.OUTPUT_BUFFER_BYTES,
                                      exp_bytes, ref, ref_f16)
        self.assertFalse(cmp_zero["ok"])
        self.assertEqual(cmp_zero["vs_f32_reference"]["max_abs"],
                         float(np.max(np.abs(ref))))

    def test_transition_checks(self):
        base = {"boot_id": DV.EXPECTED_BOOT_ID, "uptime": "100.0 2.0",
                "id": "uid=0(root) gid=0(root)", "ok": True, "problems": []}
        after = dict(base, uptime="130.0 2.0")
        self.assertEqual(DV._check_transition(base, after), [])
        boot_changed = DV._check_transition(base, dict(after, boot_id="other"))
        self.assertTrue(any("boot_id changed" in p for p in boot_changed))
        no_root = DV._check_transition(base, dict(after, id="uid=2000(shell)"))
        self.assertTrue(any("root lost" in p for p in no_root))
        back = DV._check_transition(base, dict(after, uptime="90.0 2.0"))
        self.assertTrue(any("backwards" in p for p in back))

    def test_run_script_safety(self):
        rd = "/data/local/tmp/fsr4_npu/xmnpu/dev_verify_gemm_conv_20261228_213000"
        script = DV.build_run_script(rd)
        for token in (".devlock", "flock -n -x 0", "timeout 30",
                      "../xmnpu_kgraph_run", "--plan plan.xkg", "--elf-dir .",
                      "--in-file in_a:a.bin", "--in-file v_y__w:v_y__w.bin",
                      "--out-file v_y:y.bin", "DEVLOCK_BUSY_30S",
                      "RUNNER_RC=$rc", "LOCK_ACQUIRED"):
            self.assertIn(token, script, token)
        tmp = tempfile.mkdtemp(prefix="xmnpu_run_sh_")
        try:
            p = os.path.join(tmp, "run.sh")
            with open(p, "w", encoding="utf-8") as fh:
                fh.write(script)
            cp = subprocess.run(["sh", "-n", p], capture_output=True, text=True)
            self.assertEqual(cp.returncode, 0, cp.stdout + cp.stderr)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        with self.assertRaises(ValueError):
            DV.build_run_script("/data/local/tmp/fsr4_npu/xmnpu/../etc")

    def test_cli_refuses_without_confirm(self):
        tmp = tempfile.mkdtemp(prefix="xmnpu_dev_verify_refuse_")
        try:
            out_dir = os.path.join(tmp, "out")
            fake, state = make_fake_adb(tmp)
            env = dict(os.environ)
            env["PATH"] = os.path.dirname(fake) + os.pathsep + env.get("PATH", "")
            env["FAKE_ADB_STATE"] = state
            cp = subprocess.run(
                [sys.executable, DV.__file__, "--run-device", "--out-dir", out_dir],
                env=env, capture_output=True, text=True, timeout=60)
            text = cp.stdout + cp.stderr
            self.assertEqual(cp.returncode, 3, text)
            self.assertIn("DEVICE WINDOW REFUSED", text)
            self.assertIn("--confirm-window", text)
            self.assertFalse(os.path.exists(out_dir))
            self.assertFalse(os.path.exists(os.path.join(state, "log.txt")),
                             "adb must not be invoked without --confirm-window")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


def _fixtures_or_skip():
    try:
        return DV.resolve_fixtures()
    except Exception as exc:  # pragma: no cover - environment dependent
        raise unittest.SkipTest("host fixtures unavailable: %s" % exc)


class HostBuildTests(unittest.TestCase):
    """Default CLI host/offline path (fake adb on PATH must remain untouched)."""

    @classmethod
    def setUpClass(cls):
        cls.artifacts, cls.stock = _fixtures_or_skip()
        cls.tmp = tempfile.mkdtemp(prefix="xmnpu_dev_verify_host_")
        cls.out = os.path.join(cls.tmp, "out")
        cls.fake, cls.state = make_fake_adb(cls.tmp)
        env = dict(os.environ)
        env["PATH"] = os.path.dirname(cls.fake) + os.pathsep + env.get("PATH", "")
        env["FAKE_ADB_STATE"] = cls.state
        cls.cp = subprocess.run(
            [sys.executable, DV.__file__, "--out-dir", cls.out],
            env=env, capture_output=True, text=True, timeout=300)
        cls.text = cls.cp.stdout + cls.cp.stderr

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_host_cli_passes_without_device(self):
        self.assertEqual(self.cp.returncode, 0, self.text)
        self.assertIn("HOST / OFFLINE PRECHECK: PASS", self.text)
        self.assertIn("NOTE: default is host/offline only", self.text)
        self.assertNotIn("SINGLE-WINDOW DEV VERIFY", self.text)
        self.assertFalse(os.path.exists(os.path.join(self.state, "log.txt")),
                         "default host path must never invoke adb")

    def test_host_summary_stock_conv_and_bundle(self):
        hp = os.path.join(self.out, "host_summary.json")
        self.assertTrue(os.path.isfile(hp))
        host = _load_json(hp)
        self.assertTrue(host["ok"])
        self.assertTrue(all(host["checks"].values()), host["checks"])
        self.assertEqual(host["shape"], {"M": 4, "K": 64, "N": 32})
        self.assertEqual(host["seed"], DV.SEED)
        self.assertTrue(host["golden"]["cross_check_ok"])
        self.assertLessEqual(host["golden"]["cross_check_np_matmul_fp64_max_abs"], 1e-5)
        self.assertEqual(host["golden"]["expected_f16"]["payload_bytes"], 256)
        self.assertEqual(host["golden"]["max_abs_between_f32_and_f16_operand_refs"] < 0.01, True)

        stock = host["stock_conv"]
        self.assertTrue(stock["ok"])
        self.assertTrue(all(stock["checks"].values()), stock["checks"])
        stats = stock["lowering_stats"]
        self.assertEqual(stats.get("conv_stock"), 1)
        self.assertEqual(stats.get("conv_convgen"), 0)
        self.assertEqual(stats.get("conv_row_split"), 0)
        self.assertEqual(stock["conv_nodes"], 1)
        self.assertEqual(stock["plan_nodes"], 1)
        self.assertEqual(stock["plan_edges"], 0)
        self.assertEqual(stock["conv"]["H"], 4)
        self.assertEqual(stock["conv"]["W"], 1)
        self.assertEqual(stock["conv"]["C"], 64)
        self.assertEqual(stock["conv"]["OC"], 32)
        self.assertIn("convSplitHW.elf", stock["plan_node_line"])

        man = _load_json(os.path.join(self.out, host["files"]["manifest"]))
        self.assertTrue(man["ok"])
        self.assertEqual(man["issues"], [])
        self.assertTrue(man["guard"]["ok"])
        self.assertEqual([e["buffer"] for e in man["inputs"]], ["in_a"])
        self.assertEqual([e["buffer"] for e in man["outputs"]], ["v_y"])
        self.assertEqual([e["buffer"] for e in man["consts"]], ["v_y__w"])
        self.assertEqual(man["inputs"][0]["payload_bytes"], 512)
        self.assertEqual(man["inputs"][0]["buffer_size"], 4608)
        self.assertEqual(man["outputs"][0]["payload_bytes"], 256)
        self.assertEqual(man["outputs"][0]["buffer_size"], 4352)
        self.assertEqual(man["consts"][0]["payload_bytes"], 4096)
        self.assertEqual(man["consts"][0]["padded_bytes"], 8192)

        for key, rel in host["files"].items():
            p = os.path.join(self.out, rel)
            self.assertTrue(os.path.isfile(p), key)
            self.assertEqual(DV.sha256_file(p), host["hashes"][key], key)
            self.assertEqual(os.path.getsize(p), host["sizes"][key], key)
        self.assertEqual(host["sizes"]["input_padded"], DV.INPUT_BUFFER_BYTES)
        self.assertEqual(host["sizes"]["golden_f16"], DV.OUTPUT_PAYLOAD_BYTES)
        self.assertEqual(host["sizes"]["elf"], 5168)
        self.assertEqual(host["hashes"]["elf"],
                         "1c11d990910eac79e1b238e7aef3fb4d125feeeb8cb9bcee6782200fafe3a5e8")

    def test_guard_checks_and_outputs(self):
        host = _load_json(os.path.join(self.out, "host_summary.json"))
        self.assertTrue(host["guard"]["ok"])
        self.assertEqual([c["name"] for c in host["guard"]["checks"]], ["plan", "elf", "host"])
        for c in host["guard"]["checks"]:
            self.assertTrue(c["ok"], c)
            self.assertEqual(c["exit"], 0)
            p = os.path.join(self.out, c["output_file"])
            self.assertTrue(os.path.isfile(p))
            self.assertEqual(DV.sha256_file(p), c["output_sha256"])
            txt = _read_text(p)
            self.assertIn("PASS", txt, c["name"])
            if c["name"] in ("plan", "elf"):
                self.assertIn("errors=0", txt)
                self.assertEqual(c["waived"], 31)
            else:
                self.assertIn("HOST TOTAL: 2 targets, 0 violation(s)", txt)
                self.assertTrue(any("-> PASS" in ln for ln in c["pass_lines"]))
            # same interpreter/script path used for guard evidence
            self.assertEqual(c["command"][0], sys.executable)
            self.assertTrue(c["command"][1].endswith("xmnpu_guard.py"))

    def test_model_structure_and_golden_bytes(self):
        import onnx
        from onnx import numpy_helper

        out = self.out
        model = onnx.load(os.path.join(out, "model", "gemm_m4k64n32.onnx"))
        self.assertEqual(model.opset_import[0].version, 13)
        self.assertEqual(len(model.graph.node), 1)
        self.assertEqual(model.graph.node[0].op_type, "MatMul")
        self.assertEqual([i.name for i in model.graph.input], ["a"])
        self.assertEqual([o.name for o in model.graph.output], ["y"])
        self.assertEqual([t.name for t in model.graph.initializer], ["w"])
        w = numpy_helper.to_array(model.graph.initializer[0])
        self.assertEqual(w.shape, (DV.K, DV.N))
        w_saved = np.load(os.path.join(out, "model", "w.f32.npy"))
        np.testing.assert_array_equal(w, w_saved)

        ref_logical = np.load(os.path.join(out, "golden", "y_ref_logical.f32.npy"))
        ref_f16 = np.load(os.path.join(out, "golden", "y_ref_f16op.f32.npy"))
        a = np.load(os.path.join(out, "model", "a.f32.npy"))
        again = DV.reference_matmul(a, w_saved)
        np.testing.assert_array_equal(ref_logical, again)
        np.testing.assert_allclose(ref_f16,
                                   DV.reference_matmul(a.astype(np.float16),
                                                       w_saved.astype(np.float16)),
                                   rtol=0.0, atol=0.0)
        exp = np.asarray(ref_logical.astype(np.float16), dtype="<f2").tobytes()
        self.assertEqual(_read_bytes(os.path.join(out, "golden", "y.expected.f16.bin")), exp)
        payload = _read_bytes(os.path.join(out, "inputs", "a.payload.f16.bin"))
        self.assertEqual(payload,
                         np.asarray(a.astype(np.float16), dtype="<f2").tobytes())
        padded = _read_bytes(os.path.join(out, "inputs", "a.bin"))
        self.assertEqual(padded[:len(payload)], payload)
        self.assertEqual(padded[len(payload):], b"\x00" * (DV.INPUT_BUFFER_BYTES - len(payload)))


class DeviceWindowTests(unittest.TestCase):
    """Single-window device orchestration against a fake adb (no real device)."""

    @classmethod
    def setUpClass(cls):
        artifacts, stock = _fixtures_or_skip()
        cls.tmp = tempfile.mkdtemp(prefix="xmnpu_dev_verify_dev_")
        cls.out = os.path.join(cls.tmp, "out")
        cls.host = DV.build_host(cls.out, artifacts_dir=artifacts, stock_kernels_dir=stock)
        if not cls.host.get("ok"):
            raise AssertionError("host build failed: %s" % cls.host.get("checks"))
        cls.fake, _ = make_fake_adb(cls.tmp)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _env(self, **extra):
        state = tempfile.mkdtemp(prefix="xmnpu_fake_adb_state_", dir=self.tmp)
        env = {
            "FAKE_ADB_STATE": state,
            "FAKE_ADB_EXPECTED_Y": os.path.join(self.out, self.host["files"]["golden_f16"]),
        }
        env.update(extra)
        return state, env

    def _run_window(self, timestamp, **env_extra):
        state, env = self._env(**env_extra)
        with mock.patch.dict(os.environ, env, clear=False):
            res = DV.run_device_window(self.host, self.out, timestamp=timestamp,
                                       adb_bin=self.fake)
        return res, state

    def test_blocked_when_no_device(self):
        res, state = self._run_window("20260101_000001", FAKE_ADB_ONLINE="0")
        self.assertFalse(res["ok"])
        self.assertTrue(res["blocked"])
        self.assertFalse(res["frozen"])
        self.assertEqual(res["failed_at"], "health_before")
        ev = res["evidence_dir"]
        self.assertTrue(os.path.isfile(os.path.join(ev, "BLOCKED.json")))
        self.assertTrue(os.path.isfile(os.path.join(ev, "health_before.json")))
        self.assertTrue(os.path.isfile(os.path.join(ev, "result.json")))
        self.assertFalse(os.path.isfile(os.path.join(ev, "FROZEN.json")))
        log = "\n".join(_log_lines(state))
        self.assertNotIn("push ", log)
        self.assertNotIn("run.sh", log)
        self.assertNotIn("rm -rf", log)
        self.assertFalse(os.path.isdir(os.path.join(state, "fs", "data")))

    def test_blocked_when_root_missing_or_boot_changed(self):
        res, state = self._run_window("20260101_000011", FAKE_ADB_ROOT="0")
        self.assertTrue(res["blocked"])
        self.assertEqual(res["failed_at"], "health_before")
        self.assertTrue(any("root not available" in p for p in res["health_before"]["problems"]))
        log = "\n".join(_log_lines(state))
        self.assertNotIn("push ", log)
        self.assertNotIn("rm -rf", log)

        res2, state2 = self._run_window("20260101_000012",
                                        FAKE_ADB_BOOT_ID="00000000-0000-0000-0000-000000000000")
        self.assertTrue(res2["blocked"])
        self.assertTrue(any("boot_id" in p for p in res2["health_before"]["problems"]))
        log2 = "\n".join(_log_lines(state2))
        self.assertNotIn("push ", log2)
        self.assertNotIn("rm -rf", log2)

    def test_single_window_healthy(self):
        res, state = self._run_window("20260101_000002")
        self.assertTrue(res["ok"], res.get("errors"))
        self.assertFalse(res["blocked"])
        self.assertFalse(res["frozen"])
        self.assertEqual(res["errors"], [])
        self.assertEqual(res["runner"]["runner_rc"], 0)
        self.assertTrue(res["runner"]["lock_acquired"])
        self.assertTrue(res["compare"]["ok"], res["compare"])
        self.assertEqual(res["compare"]["ulp_vs_expected_f16"]["max"], 0)
        ref_cmp = res["compare"]["vs_f32_reference"]
        self.assertTrue(ref_cmp["ok"])
        self.assertAlmostEqual(
            ref_cmp["max_abs"],
            self.host["golden"]["expected_f16"]["max_abs_f32_to_f16_round"],
            places=12)
        self.assertTrue(res["transition"] == [])
        self.assertEqual(res["cleanup"]["rc"], 0)
        self.assertRegex(res["remote_dir"], DV.REMOTE_DIR_RE)
        self.assertRegex(res["tag"], r"^dev_verify_gemm_conv_\d{8}_\d{6}$")

        ev = res["evidence_dir"]
        for name in ("result.json", "health_before.json", "health_after.json",
                     "runner.txt", "compare.json", "y.bin", "y_payload.f16.bin",
                     "expected_y.f16.bin", "host_summary.json", "sha256sums.txt",
                     "stage/plan.xkg", "stage/convSplitHW.elf", "stage/a.bin",
                     "stage/v_y__w.bin", "stage/run.sh"):
            self.assertTrue(os.path.isfile(os.path.join(ev, name)), name)
        self.assertFalse(os.path.isfile(os.path.join(ev, "FROZEN.json")))
        self.assertFalse(os.path.isfile(os.path.join(ev, "BLOCKED.json")))
        sums = _read_text(os.path.join(ev, "sha256sums.txt"))
        self.assertIn("result.json", sums)
        self.assertIn("stage/run.sh", sums)
        self.assertIn("compare.json", sums)
        saved = _load_json(os.path.join(ev, "result.json"))
        self.assertTrue(saved["ok"])

        script = _read_text(os.path.join(ev, "stage", "run.sh"))
        for token in (DV.DEV_LOCK, "flock -n -x 0", "timeout 30", "../xmnpu_kgraph_run",
                      res["remote_dir"], "--plan plan.xkg", "--elf-dir .",
                      "--in-file in_a:a.bin", "--in-file v_y__w:v_y__w.bin",
                      "--out-file v_y:y.bin"):
            self.assertIn(token, script)

        log = _log_lines(state)
        run_calls = [ln for ln in log if 'su -c "sh ' in ln]
        push_calls = [ln for ln in log if ln.startswith("-s %s push " % DV.DEVICE)]
        rm_calls = [ln for ln in log if "rm -rf " in ln]
        self.assertEqual(len(run_calls), 1, "runner must be executed exactly once")
        self.assertEqual(len(push_calls), 5)
        self.assertEqual(len(rm_calls), 1)
        self.assertIn("mkdir -p %s" % res["remote_dir"], "\n".join(log))
        self.assertIn('su -c "sh %s/run.sh"' % res["remote_dir"], run_calls[0])

        # remote directory cleaned in the fake filesystem
        remote_path = os.path.join(state, "fs", res["remote_dir"].lstrip("/"))
        self.assertFalse(os.path.exists(remote_path), "remote dir must be cleaned")

    def test_numeric_mismatch_is_frozen(self):
        res, state = self._run_window("20260101_000003", FAKE_ADB_MODE="wrong")
        self.assertFalse(res["ok"])
        self.assertFalse(res["blocked"])
        self.assertTrue(res["frozen"])
        self.assertEqual(res["failed_at"], "numeric")
        self.assertFalse(res["compare"]["ok"])
        ev = res["evidence_dir"]
        self.assertTrue(os.path.isfile(os.path.join(ev, "FROZEN.json")))
        self.assertFalse(os.path.isfile(os.path.join(ev, "BLOCKED.json")))
        # cleanup still happened; runner was only attempted once; health checked after
        self.assertEqual(res["cleanup"]["rc"], 0)
        self.assertTrue(os.path.isfile(os.path.join(ev, "health_after.json")))
        log = _log_lines(state)
        self.assertEqual(len([ln for ln in log if 'su -c "sh ' in ln]), 1)
        self.assertEqual(len([ln for ln in log if "rm -rf " in ln]), 1)
        self.assertFalse(os.path.exists(os.path.join(state, "fs", res["remote_dir"].lstrip("/"))))

    def test_runner_nonzero_frozen_single_attempt(self):
        res, state = self._run_window("20260101_000004", FAKE_ADB_MODE="runner7")
        self.assertFalse(res["ok"])
        self.assertTrue(res["frozen"])
        self.assertEqual(res["failed_at"], "runner_rc")
        self.assertEqual(res["runner"]["runner_rc"], 7)
        self.assertEqual(res["cleanup"]["rc"], 0)
        self.assertTrue(os.path.isfile(os.path.join(res["evidence_dir"], "FROZEN.json")))
        self.assertTrue(os.path.isfile(os.path.join(res["evidence_dir"], "health_after.json")))
        log = _log_lines(state)
        self.assertEqual(len([ln for ln in log if 'su -c "sh ' in ln]), 1,
                         "no retry after runner failure")
        self.assertEqual(len([ln for ln in log if "rm -rf " in ln]), 1)
        self.assertFalse(os.path.exists(os.path.join(state, "fs", res["remote_dir"].lstrip("/"))))

    def test_missing_runner_rc_is_frozen(self):
        res, state = self._run_window("20260101_000005", FAKE_ADB_MODE="norc")
        self.assertFalse(res["ok"])
        self.assertTrue(res["frozen"])
        self.assertEqual(res["failed_at"], "runner_no_rc")
        self.assertEqual(res["cleanup"]["rc"], 0)
        log = _log_lines(state)
        self.assertEqual(len([ln for ln in log if 'su -c "sh ' in ln]), 1)

    def test_existing_evidence_dir_refused(self):
        _, env = self._env()
        with mock.patch.dict(os.environ, env, clear=False):
            first = DV.run_device_window(self.host, self.out,
                                         timestamp="20260101_000006", adb_bin=self.fake)
        self.assertTrue(first["ok"], first.get("errors"))
        with mock.patch.dict(os.environ, env, clear=False):
            with self.assertRaises(RuntimeError):
                DV.run_device_window(self.host, self.out,
                                     timestamp="20260101_000006", adb_bin=self.fake)


if __name__ == "__main__":
    unittest.main(verbosity=2)
