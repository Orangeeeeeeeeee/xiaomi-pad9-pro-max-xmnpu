#!/usr/bin/env python3
"""Offline host-only tests for the P1 ReduceProd device runner.

No adb invocation reaches a real device: device helpers are mocked or the
pipeline is exercised only through pure parsing/format checks.
"""
from __future__ import annotations

import contextlib
import copy
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import xmnpu_p1_reduce_prod_device as R  # noqa: E402


def _health(**updates):
    h = {
        "ok": True,
        "boot_id": "26dedf3e-08ea-45fa-84f7-a615a0c1101a",
        "uptime": "100.0 1.0",
        "id": "uid=0(root) gid=0(root)",
        "problems": [],
    }
    h.update(updates)
    return h


def _ref():
    return np.load(os.path.join(R.ART_DIR, R.REF_NAME), allow_pickle=False)


def _packed_ref():
    payload = R._pack_reference(R._load_io(), _ref())
    return payload + b"\0" * (R.OUT_BYTES - R.PAYLOAD_BYTES)


class FakeADB:
    """Fake adb callable for run_once tests; records every call."""

    def __init__(self, got=b"", runner_rc=0, pull_rc=0, cleanup_rc=0,
                 mkdir_rc=0):
        self.got = got
        self.runner_rc = runner_rc
        self.pull_rc = pull_rc
        self.cleanup_rc = cleanup_rc
        self.mkdir_rc = mkdir_rc
        self.calls: list[tuple] = []

    def __call__(self, *args, timeout=30):
        self.calls.append(tuple(args))
        kind = args[0]
        if kind == "push":
            return 0, ""
        if kind == "pull":
            if self.pull_rc == 0:
                with open(args[2], "wb") as fh:
                    fh.write(self.got)
                return 0, ""
            return self.pull_rc, "pull failed"
        if kind == "shell":
            cmd = args[1]
            if cmd.startswith("mkdir -p "):
                return self.mkdir_rc, ("mkdir failed"
                                       if self.mkdir_rc else "")
            if cmd.startswith("rm -rf "):
                return self.cleanup_rc, ("rm failed"
                                          if self.cleanup_rc else "")
            if cmd.startswith("su -c "):
                return 0, "RUNNER_RC=%d\n" % self.runner_rc
        raise AssertionError("unexpected adb call: %r" % (args,))


class ArtifactTest(unittest.TestCase):
    def test_frozen_artifacts_pass_contract_checks(self):
        self.assertEqual(R.check_artifacts(), [])
        self.assertEqual(R._inventory(R.ART_DIR),
                         set(R.PINNED) | {R.META_NAME})

    def test_pins_match_actual_files_and_baseline_elves(self):
        self.assertEqual(len(R.PINNED), 9)
        for rel, (size, sha) in R.PINNED.items():
            with open(os.path.join(R.ART_DIR, rel), "rb") as fh:
                data = fh.read()
            self.assertEqual(len(data), size, rel)
            self.assertEqual(hashlib.sha256(data).hexdigest(), sha, rel)
        for name, sha in R.ELF_BASELINES.items():
            self.assertEqual(R.PINNED[name], (os.path.getsize(
                os.path.join(R.ART_DIR, name)), sha))

    def test_plan_signature_and_meta_contract(self):
        with open(os.path.join(R.ART_DIR, R.PLAN_NAME), encoding="utf-8") as fh:
            plan_text = fh.read()
        plan = R._parse_plan(plan_text)
        sig = {"buffers": plan["buffers"], "nodes": plan["nodes"],
               "edges": plan["edges"]}
        self.assertEqual(sig, R._expected_plan_signature())
        self.assertEqual(plan["buffers"]["in_x"]["size"], 4576)
        self.assertEqual(plan["buffers"]["v_y"]["size"], R.OUT_BYTES)
        self.assertEqual(plan["edges"], 22)
        with open(os.path.join(R.ART_DIR, R.META_NAME), encoding="utf-8") as fh:
            meta = json.load(fh)
        self.assertEqual(meta["plan_sha256"], R.PINNED[R.PLAN_NAME][1])
        self.assertEqual(R._check_meta(meta, sig), [])
        self.assertEqual([c["buffer"] for c in meta["inputs"]], ["in_x"])
        self.assertEqual(meta["output"]["bytes"], R.OUT_BYTES)
        self.assertTrue(meta["host_vs_reference"]["allclose"])
        self.assertLessEqual(meta["host_vs_reference"]["max_abs"], R.ATOL)

    def _meta_and_sig(self):
        with open(os.path.join(R.ART_DIR, R.PLAN_NAME), encoding="utf-8") as fh:
            plan = R._parse_plan(fh.read())
        sig = {"buffers": plan["buffers"], "nodes": plan["nodes"],
               "edges": plan["edges"]}
        with open(os.path.join(R.ART_DIR, R.META_NAME), encoding="utf-8") as fh:
            meta = json.load(fh)
        return meta, sig

    def test_meta_rejects_shape_dtype_elf_tolerance_waiver_mismatches(self):
        meta, sig = self._meta_and_sig()
        mutations = [
            lambda m: m.__setitem__("dtype", "f32"),
            lambda m: m.__setitem__("output_shape", [1, 2, 1, 8]),
            lambda m: m.__setitem__("elf_names", ["dense_cvt.elf"]),
            lambda m: m.__setitem__("guard_waived", 87),
            lambda m: m["tolerance"].__setitem__("atol", 0.05),
            lambda m: m["host_vs_reference"].__setitem__("max_abs", 0.03),
            lambda m: m["host_vs_reference"].__setitem__("atol", 0.05),
            lambda m: m["spec"].__setitem__("axes", [2]),
            lambda m: m["spec"].__setitem__("keepdims", 0),
            lambda m: m.pop("plan"),
        ]
        for mutate in mutations:
            bad = copy.deepcopy(meta)
            mutate(bad)
            self.assertTrue(R._check_meta(bad, sig), bad.get("dtype"))

    def test_missing_model_entry_rejected(self):
        meta, sig = self._meta_and_sig()
        bad = copy.deepcopy(meta)
        bad.pop("host_vs_reference")
        self.assertTrue(R._check_meta(bad, sig))

    def test_check_artifacts_detects_extra_missing_and_corrupt(self):
        with tempfile.TemporaryDirectory() as td:
            alt = os.path.join(td, "art")
            shutil.copytree(R.ART_DIR, alt)
            with open(os.path.join(alt, "extra.bin"), "wb") as fh:
                fh.write(b"x")
            problems = R.check_artifacts(alt)
            self.assertTrue(any("unexpected artifact files" in p
                                and "extra.bin" in p for p in problems))
            os.remove(os.path.join(alt, "extra.bin"))
            path = os.path.join(alt, "model.onnx")
            data = bytearray(open(path, "rb").read())
            data[-1] ^= 1
            with open(path, "wb") as fh:
                fh.write(data)
            problems = R.check_artifacts(alt)
            self.assertTrue(any("model.onnx" in p and "sha256 mismatch" in p
                                for p in problems))
            os.remove(os.path.join(alt, "plan.xkg"))
            problems = R.check_artifacts(alt)
            self.assertTrue(any("missing artifact files" in p
                                and "plan.xkg" in p for p in problems))

    def test_generate_reproduces_all_frozen_files(self):
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "reduce")
            R.generate_artifacts(out)
            for rel, (size, sha) in R.PINNED.items():
                with open(os.path.join(out, rel), "rb") as fh:
                    data = fh.read()
                self.assertEqual(len(data), size, rel)
                self.assertEqual(hashlib.sha256(data).hexdigest(), sha, rel)
            self.assertEqual(R.check_artifacts(out), [])


class ScriptAndCompareTest(unittest.TestCase):
    def test_script_uses_lock_timeout_single_input_and_no_reuse(self):
        script = R._run_script("/data/local/tmp/fsr4_npu/xmnpu/p1_reduce_prod_1")
        self.assertIn("exec 0< /data/local/tmp/fsr4_npu/.devlock", script)
        self.assertIn("flock -x 0", script)
        self.assertIn("timeout 30 ../xmnpu_kgraph_run", script)
        self.assertIn("--plan plan.xkg", script)
        self.assertIn("--elf-dir .", script)
        for name, fname in R.INPUTS:
            self.assertIn("--in-file %s:%s" % (name, fname), script)
        self.assertIn("--out-file v_y:outputs/y.bin", script)
        self.assertIn("LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:"
                      "/vendor/lib64:/system/lib64", script)
        self.assertIn("RUNNER_RC=$rc", script)
        self.assertNotIn("--reuse", script)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "run_reduce.sh")
            with open(path, "w") as fh:
                fh.write(script)
            cp = subprocess.run(["sh", "-n", path], capture_output=True,
                                text=True, timeout=10)
            self.assertEqual(cp.returncode, 0, cp.stderr)

    def test_timestamp_validation_and_remote_dir(self):
        self.assertEqual(R.remote_dir_for("20261224_000000"),
                         "/data/local/tmp/fsr4_npu/xmnpu/"
                         "p1_reduce_prod_20261224_000000")
        for bad in ("", "20261224", "2026-12-24", "20261224_0000x0",
                    "20261324_000000", "20260230_000000",
                    "20261224_250000", "a" * 15):
            with self.assertRaises(ValueError):
                R.remote_dir_for(bad)

    def test_pack_unpack_reference_and_compare(self):
        ref = _ref()
        io = R._load_io()
        packed = R._pack_reference(io, ref)
        self.assertEqual(len(packed), R.PAYLOAD_BYTES)
        buffer = packed + b"\0" * (R.OUT_BYTES - R.PAYLOAD_BYTES)
        got = R._unpack_output(buffer, io)
        self.assertEqual(tuple(got.shape), R.Y_SHAPE)
        self.assertEqual(got.dtype, np.float32)
        comp = R.compare_output(buffer, ref, io)
        self.assertTrue(comp["ok"], comp)
        self.assertTrue(comp["finite"])
        self.assertEqual(comp["got_bytes"], R.OUT_BYTES)
        self.assertEqual(comp["want_bytes"], R.OUT_BYTES)
        self.assertEqual(comp["shape"], list(R.Y_SHAPE))
        self.assertLess(comp["max_abs"], R.ATOL)
        host = np.load(os.path.join(R.ART_DIR, R.HOST_NAME),
                       allow_pickle=False)
        self.assertTrue(np.allclose(host, ref, atol=R.ATOL, rtol=R.RTOL))
        self.assertLessEqual(float(np.max(np.abs(host - ref))), R.ATOL)

    def test_compare_rejects_wrong_size_nan_mismatch_and_shape(self):
        ref = _ref()
        io = R._load_io()
        packed = _packed_ref()
        self.assertFalse(R.compare_output(packed[:-1], ref, io)["ok"])
        self.assertFalse(R.compare_output(packed + b"\0", ref, io)["ok"])
        zeros = R.compare_output(b"\0" * R.OUT_BYTES, ref, io)
        self.assertFalse(zeros["ok"])
        bad_ref = np.zeros_like(ref)
        bad_ref.flat[0] = np.nan
        with_nan = R.compare_output(
            R._pack_reference(io, bad_ref) + b"\0" * (
                R.OUT_BYTES - R.PAYLOAD_BYTES), ref, io)
        self.assertFalse(with_nan["ok"])
        self.assertIs(with_nan["finite"], False)
        wrong_shape = R.compare_output(packed, ref.reshape(-1)[:-16], io)
        self.assertFalse(wrong_shape["ok"])
        self.assertIn("reference shape", wrong_shape["error"])
        with self.assertRaises(ValueError):
            R._pack_reference(io, ref[:-1])
        bad_io = copy.deepcopy(io)
        bad_io["outputs"]["y"]["channel_pad"] = 8
        with self.assertRaises(ValueError):
            R._unpack_output(packed, bad_io)

    def test_run_timeout_returns_124_with_partial_output(self):
        exc = subprocess.TimeoutExpired(cmd=["adb"], timeout=1,
                                        output=b"partial")
        with mock.patch.object(R.subprocess, "run", side_effect=exc):
            rc, out = R._run(["adb", "devices"], timeout=1)
        self.assertEqual(rc, 124)
        self.assertIn("TIMEOUT", out)
        self.assertIn("partial", out)


class GuardParsingTest(unittest.TestCase):
    def setup_ok(self):
        return ("== PLAN /x/plan.xkg : PASS (strict=True errors=0 warnings=0 "
                "infos=0 waived=88) ==\n")

    def test_guard_summary_strict_exact_waivers(self):
        good = self.setup_ok()
        self.assertTrue(R.guard_summary_ok(good, 0))
        self.assertFalse(R.guard_summary_ok(good, 1))
        self.assertFalse(R.guard_summary_ok(good.replace("waived=88", "waived=87"), 0))
        self.assertFalse(R.guard_summary_ok(good.replace("strict=True", "strict=False"), 0))
        self.assertFalse(R.guard_summary_ok(good.replace("warnings=0", "warnings=1"), 0))
        self.assertFalse(R.guard_summary_ok(good + good, 0))
        self.assertFalse(R.guard_summary_ok("== PLAN x : FAIL (strict=True) ==\n", 0))
        self.assertFalse(R.guard_summary_ok("", 0))

    def test_preflight_summary_strict_exact_waivers(self):
        good = ("== XNPU PREFLIGHT: PASS (strict=True, allow_waiver=True, "
                "fail_on_warn=False) ==\n"
                "targets=1 (plans=1 elfs=3) unwaived_errors=0 "
                "unwaived_warnings=0 waived=88 missing=0 (unwaived=0)\n")
        self.assertTrue(R._preflight_ok(good, 0))
        self.assertFalse(R._preflight_ok(good, 1))
        self.assertFalse(R._preflight_ok(good.replace("waived=88", "waived=87"), 0))
        self.assertFalse(R._preflight_ok(good.replace("unwaived_warnings=0",
                                                       "unwaived_warnings=1"), 0))
        self.assertFalse(R._preflight_ok(good.replace("fail_on_warn=False",
                                                       "fail_on_warn=True"), 0))
        self.assertFalse(R._preflight_ok(good.replace("targets=1", "targets=2"), 0))

    def test_preflight_problems_reports_gate_failure(self):
        with mock.patch.object(R, "check_artifacts", return_value=[]), \
             mock.patch.object(R, "_guard_and_preflight",
                               return_value=(False, "guard denied")):
            problems, log = R.preflight_problems()
        self.assertEqual(log, "guard denied")
        self.assertTrue(any("guard/preflight strict check" in p
                            for p in problems))

    def test_real_guard_and_preflight_accept_frozen_case(self):
        ok, out = R._guard_and_preflight()
        self.assertTrue(ok, out[-1000:])
        self.assertTrue(R.guard_summary_ok(out[:out.find("== XNPU PREFLIGHT")], 0))
        self.assertIn("== XNPU PREFLIGHT: PASS", out)


class HealthTest(unittest.TestCase):
    def _adb(self, *, devices=None, boot_rc=0, boot="", up_rc=0,
             up="", root_rc=0, root=""):
        if devices is None:
            devices = ("List of devices attached\n"
                       "192.168.233.158:5555\tdevice\n")
        def fake(*args, timeout=30):
            if args[0] == "devices":
                return 0, devices
            if args[:2] == ("shell", "cat /proc/sys/kernel/random/boot_id"):
                return boot_rc, boot
            if args[:2] == ("shell", "cat /proc/uptime"):
                return up_rc, up
            if args[:2] == ("shell", "su -c id"):
                return root_rc, root
            raise AssertionError(args)
        return fake

    def test_device_health_ok(self):
        fake = self._adb(boot="26dedf3e-08ea-45fa-84f7-a615a0c1101a\n",
                         up="123.5 1.0\n", root="uid=0(root) gid=0(root)\n")
        with mock.patch.object(R, "adb", side_effect=fake):
            h = R.device_health()
        self.assertTrue(h["ok"], h)
        self.assertEqual(h["boot_id"], "26dedf3e-08ea-45fa-84f7-a615a0c1101a")
        self.assertEqual(h["uptime"], "123.5 1.0")
        self.assertEqual(h["problems"], [])

    def test_device_health_reports_all_failures(self):
        fake = self._adb(devices="List of devices attached\n",
                         boot_rc=1, boot="", up_rc=0, up="garbage",
                         root_rc=0, root="uid=2000(shell)")
        with mock.patch.object(R, "adb", side_effect=fake):
            h = R.device_health()
        self.assertFalse(h["ok"])
        self.assertEqual(len(h["problems"]), 4, h["problems"])

    def test_transition_ok_and_boot_uptime_root_failures(self):
        h0 = _health()
        self.assertEqual(R._check_transition(
            h0, _health(uptime="101.0 1.0")), [])
        self.assertTrue(any("boot_id changed" in p for p in
                            R._check_transition(h0, _health(boot_id="x"))))
        self.assertTrue(any("uptime not monotonic" in p for p in
                            R._check_transition(h0, _health(uptime="99.0 1.0"))))
        self.assertTrue(any("not parseable" in p for p in
                            R._check_transition(h0, _health(uptime="bad"))))
        self.assertTrue(any("root lost" in p for p in
                            R._check_transition(h0, _health(id="uid=2000"))))

    def test_uptime_parser(self):
        self.assertEqual(R._uptime_seconds("123.5 1.0"), 123.5)
        self.assertIsNone(R._uptime_seconds("bad"))
        self.assertIsNone(R._uptime_seconds(""))


class RunOnceTest(unittest.TestCase):
    def _run(self, td, fake, ts="20261224_150000", before=None,
             after=None, transition=None):
        before = before or _health()
        after = after or _health()
        transition = [] if transition is None else transition
        with mock.patch.object(R, "preflight_problems",
                               return_value=([], "PF GUARD OK")), \
             mock.patch.object(R, "device_health",
                               side_effect=[before, after]), \
             mock.patch.object(R, "_check_transition",
                               return_value=transition), \
             mock.patch.object(R, "adb", side_effect=fake):
            res = R.run_once(timestamp=ts, evidence_parent=td)
        return res

    def test_pass_writes_evidence_no_freeze_and_single_attempt(self):
        fake = FakeADB(got=_packed_ref())
        with tempfile.TemporaryDirectory() as td:
            res = self._run(td, fake)
            self.assertTrue(res["ok"], res)
            self.assertTrue(res["match"])
            self.assertEqual(res["attempts"], 1)
            self.assertFalse(res["retry"])
            self.assertFalse(res["variant_switch"])
            self.assertEqual(res["out_bytes"], R.OUT_BYTES)
            self.assertEqual(res["out_sha256"],
                             hashlib.sha256(_packed_ref()).hexdigest())
            self.assertTrue(res["cleanup"]["ok"])
            self.assertTrue(res["guard_strict_required"])
            self.assertEqual(res["runner"]["rc"], 0)
            self.assertEqual(res["health_before"]["ok"], True)
            self.assertEqual(res["health_after"]["ok"], True)
            self.assertEqual(res["transition_problems"], [])
            ev = res["evidence_dir"]
            names = set(os.listdir(ev))
            for want in ("frozen_plan.xkg", "frozen_io_layout.json",
                         "frozen_reference_y.npy", "frozen_meta.json",
                         "health_before.json", "health_after.json",
                         "guard_preflight.txt", "run_reduce.sh", "runner.txt",
                         R.EVIDENCE_OUT, "result.json", "sha256sums.txt"):
                self.assertIn(want, names)
            self.assertNotIn("FROZEN.json", names)
            with open(os.path.join(ev, "result.json"), encoding="utf-8") as fh:
                self.assertTrue(json.load(fh)["ok"])
            self.assertEqual(open(os.path.join(ev, R.EVIDENCE_OUT), "rb").read(),
                             _packed_ref())
            with open(os.path.join(ev, "sha256sums.txt")) as fh:
                sums = fh.read()
            self.assertIn(R.PINNED["plan.xkg"][1] + "  plan.xkg", sums)
            self.assertIn("frozen_plan.xkg", sums)
            self.assertIn("out_v_y.bin", sums)
            pushed = {os.path.basename(c[2]) for c in fake.calls
                      if c[0] == "push"}
            self.assertEqual(pushed, {
                "dense_cvt.elf", "demo_add_f32_mul.elf",
                "demo_add_f32_copy.elf", "plan.xkg", "x.bin",
                "run_reduce.sh"})
            self.assertTrue(any(c[0] == "pull" for c in fake.calls))
            self.assertTrue(any(c[0] == "shell" and c[1].startswith("rm -rf ")
                                for c in fake.calls))

    def test_mismatch_freezes_and_cleans_without_retry(self):
        fake = FakeADB(got=b"\0" * R.OUT_BYTES)
        with tempfile.TemporaryDirectory() as td:
            res = self._run(td, fake)
            self.assertFalse(res["ok"])
            self.assertFalse(res["match"])
            self.assertEqual(res["failed_at"], "compare")
            self.assertEqual(res["attempts"], 1)
            self.assertFalse(res["retry"])
            self.assertTrue(res["cleanup"]["ok"])
            self.assertTrue(os.path.isfile(os.path.join(
                res["evidence_dir"], "FROZEN.json")))
            with open(os.path.join(res["evidence_dir"],
                                   "FROZEN.json")) as fh:
                fr = json.load(fh)
            self.assertEqual(fr["failed_at"], "compare")
            self.assertEqual(fr["pins"], {n: s for n, (_, s)
                                          in R.PINNED.items()})
            self.assertTrue(any(c[0] == "shell" and c[1].startswith("rm -rf ")
                                for c in fake.calls))

    def test_wrong_output_length_fails_compare(self):
        fake = FakeADB(got=b"\0" * (R.OUT_BYTES - 1))
        with tempfile.TemporaryDirectory() as td:
            res = self._run(td, fake)
        self.assertFalse(res["ok"])
        self.assertEqual(res["failed_at"], "compare")
        self.assertFalse(res["comparison"]["ok"])
        self.assertIn("error", res["comparison"])
        self.assertFalse(res["match"])

    def test_runner_failure_freezes_without_pull(self):
        fake = FakeADB(got=_packed_ref(), runner_rc=7)
        with tempfile.TemporaryDirectory() as td:
            res = self._run(td, fake)
            self.assertFalse(res["ok"])
            self.assertEqual(res["failed_at"], "runner")
            self.assertTrue(res["pull"]["skipped"])
            self.assertFalse(any(c[0] == "pull" for c in fake.calls))
            self.assertTrue(os.path.isfile(os.path.join(
                res["evidence_dir"], "FROZEN.json")))
            self.assertTrue(res["cleanup"]["ok"])

    def test_pull_failure_freezes_and_cleans(self):
        fake = FakeADB(pull_rc=1)
        with tempfile.TemporaryDirectory() as td:
            res = self._run(td, fake)
            self.assertFalse(res["ok"])
            self.assertEqual(res["failed_at"], "pull")
            self.assertFalse(res["pull"]["ok"])
            self.assertTrue(res["cleanup"]["ok"])
            self.assertTrue(os.path.isfile(os.path.join(
                res["evidence_dir"], "FROZEN.json")))

    def test_health_before_failure_does_not_touch_device(self):
        fake = FakeADB(got=_packed_ref())
        before = _health(ok=False, problems=["adb devices failed"])
        with tempfile.TemporaryDirectory() as td:
            res = self._run(td, fake, before=before)
            self.assertFalse(res["ok"])
            self.assertEqual(res["failed_at"], "health_before")
            self.assertTrue(res["cleanup"]["skipped"])
            self.assertEqual(fake.calls, [])
            self.assertTrue(os.path.isfile(os.path.join(
                res["evidence_dir"], "FROZEN.json")))

    def test_health_after_transition_failure_freezes_and_cleans(self):
        fake = FakeADB(got=_packed_ref())
        with tempfile.TemporaryDirectory() as td:
            res = self._run(td, fake, transition=["boot changed"])
            self.assertFalse(res["ok"])
            self.assertEqual(res["failed_at"], "health_after")
            self.assertEqual(res["transition_problems"], ["boot changed"])
            self.assertTrue(res["cleanup"]["ok"])
            self.assertTrue(os.path.isfile(os.path.join(
                res["evidence_dir"], "FROZEN.json")))

    def test_cleanup_failure_marks_window_failed(self):
        fake = FakeADB(got=_packed_ref(), cleanup_rc=1)
        with tempfile.TemporaryDirectory() as td:
            res = self._run(td, fake)
            self.assertFalse(res["ok"])
            self.assertEqual(res["failed_at"], "cleanup")
            self.assertFalse(res["cleanup"]["ok"])
            self.assertEqual(res["cleanup"]["rc"], 1)
            self.assertTrue(os.path.isfile(os.path.join(
                res["evidence_dir"], "FROZEN.json")))

    def test_mkdir_failure_freezes_and_cleans(self):
        fake = FakeADB(got=_packed_ref(), mkdir_rc=1)
        with tempfile.TemporaryDirectory() as td:
            res = self._run(td, fake)
            self.assertFalse(res["ok"])
            self.assertEqual(res["failed_at"], "mkdir")
            self.assertTrue(any(c[0] == "shell" and c[1].startswith("rm -rf ")
                                for c in fake.calls))
            self.assertTrue(os.path.isfile(os.path.join(
                res["evidence_dir"], "FROZEN.json")))

    def test_preflight_failure_refuses_before_device(self):
        with tempfile.TemporaryDirectory() as td, \
             mock.patch.object(R, "preflight_problems",
                               return_value=(["bad pin"], "GUARD")), \
             mock.patch.object(R, "adb") as adb:
            with self.assertRaises(RuntimeError):
                R.run_once(timestamp="20261224_150000",
                           evidence_parent=td)
            adb.assert_not_called()

    def test_existing_evidence_dir_refused_before_device(self):
        with tempfile.TemporaryDirectory() as td:
            os.makedirs(os.path.join(td, "evidence_reduce_prod_20261224_150000"))
            with mock.patch.object(R, "preflight_problems",
                                   return_value=([], "GUARD")), \
                 mock.patch.object(R, "device_health") as health, \
                 mock.patch.object(R, "adb") as adb:
                with self.assertRaises(RuntimeError):
                    R.run_once(timestamp="20261224_150000",
                               evidence_parent=td)
                health.assert_not_called()
                adb.assert_not_called()


class CliTest(unittest.TestCase):
    def test_run_requires_confirm_window(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = R.main(["--run"])
        self.assertEqual(rc, 2)
        self.assertIn("refusing --run without --confirm-window",
                      err.getvalue())

    def test_generate_refuses_nonempty_directory(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "occupied")
            os.makedirs(path)
            with open(os.path.join(path, "keep.txt"), "w") as fh:
                fh.write("x")
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                rc = R.main(["--generate-artifacts", path])
            self.assertEqual(rc, 1)
            self.assertIn("GENERATE FAILED", err.getvalue())
            self.assertTrue(os.path.isfile(os.path.join(path, "keep.txt")))

    def test_check_exit_codes_with_patched_preflight(self):
        out = io.StringIO()
        with mock.patch.object(R, "preflight_problems",
                               return_value=([], "")), \
             contextlib.redirect_stdout(out):
            self.assertEqual(R.main(["--check"]), 0)
        self.assertIn("REDUCE CHECK PASS", out.getvalue())
        out = io.StringIO()
        with mock.patch.object(R, "preflight_problems",
                               return_value=(["broken"], "")), \
             contextlib.redirect_stdout(out):
            self.assertEqual(R.main(["--check"]), 1)
        self.assertIn("CHECK FAILED", out.getvalue())

    def test_run_cli_rejects_bad_timestamp_without_device(self):
        err = io.StringIO()
        with mock.patch.object(R, "preflight_problems",
                               return_value=([], "")), \
             contextlib.redirect_stderr(err):
            rc = R.main(["--run", "--confirm-window",
                         "--timestamp", "not-a-timestamp"])
        self.assertEqual(rc, 2)
        self.assertIn("RUN REFUSED", err.getvalue())


if __name__ == "__main__":
    unittest.main()
