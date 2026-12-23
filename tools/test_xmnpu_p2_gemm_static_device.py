#!/usr/bin/env python3
"""Host-only tests for tools/xmnpu_p2_gemm_static_device.py.

Every adb call is replaced by a fake (or by a function that raises); the guard
call is patched except in the pure guard-summary tests.  No device is touched.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import xmnpu_p2_gemm_static as G  # noqa: E402
import xmnpu_p2_gemm_static_device as D  # noqa: E402

PASS_LINE = ("== PLAN artifacts/xmnpu/p2gemm_static/s1/gemm_static_s1.xkg : "
             "PASS (strict=True errors=0 warnings=0 infos=0 waived=12) ==")
FAIL_LINE = ("== PLAN artifacts/xmnpu/p2gemm_static/s1/gemm_static_s1.xkg : "
             "FAIL (strict=True errors=12 warnings=0 infos=0 waived=0) ==")
TS = "20261223_130000"
DEFAULT_HEALTH = {
    "boot": D.EXPECTED_BOOT_ID,
    "uptime": "12345.67 1000.00\n",
    "id": "uid=0(root) gid=0(root) groups=0(root) context=u:r:su:s0\n",
    "devices_ok": True,
    "boot_ok": True,
    "uptime_ok": True,
    "id_ok": True,
}


def health(**kw):
    h = dict(DEFAULT_HEALTH)
    h.update(kw)
    return h


def expected_bytes(variant):
    spec = D.VARIANTS[variant]
    path = os.path.join(D.ART, spec["dir"], spec["expected"])
    with open(path, "rb") as fh:
        return fh.read()


def read_bytes(path):
    with open(path, "rb") as fh:
        return fh.read()


def read_text(path):
    with open(path) as fh:
        return fh.read()


def read_json(path):
    with open(path) as fh:
        return json.load(fh)


def quiet_main(args, timestamp=None):
    out = io.StringIO()
    err = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = D.main(args, timestamp=timestamp)
    return rc, out.getvalue(), err.getvalue()


def patch_guard(ok=True):
    return mock.patch.object(D, "_guard_plan_strict",
                             return_value=(ok, PASS_LINE if ok else FAIL_LINE))


def no_adb():
    return mock.patch.object(D, "adb",
                             side_effect=AssertionError("adb must not be called"))


def no_frozen():
    """Disable the §9.49 frozen gate to exercise the rest of the preflight."""
    return mock.patch.object(D, "FROZEN_DEVICE_FAILED_SHA256", {})


class FakeAdb:
    """Simulates adb devices/health/push/pull/runner/cleanup locally."""

    def __init__(self, health_seq=None, runner_rc=0, runner_out="RUNNER_RC=0\n",
                 pull_bytes=None, pull_fail=False, cleanup_rc=0, push_fail=False,
                 mkdir_fail=False):
        self.health_seq = health_seq or [health()]
        self.health_index = 0
        self.calls = []
        self.pushes = []
        self.pulls = []
        self.runner_calls = 0
        self.cleanup_calls = 0
        self.mkdir_calls = 0
        self.runner_rc = runner_rc
        self.runner_out = runner_out
        self.pull_bytes = pull_bytes
        self.pull_fail = pull_fail
        self.cleanup_rc = cleanup_rc
        self.push_fail = push_fail
        self.mkdir_fail = mkdir_fail

    def _h(self):
        return self.health_seq[min(self.health_index, len(self.health_seq) - 1)]

    def __call__(self, *args, timeout=30):
        self.calls.append((args, timeout))
        a = list(args)
        if a[0] == "devices":
            h = self._h()
            if not h.get("devices_ok", True):
                return 1, "error: no devices\n"
            return 0, "List of devices attached\n%s\tdevice\n" % D.DEVICE
        if a[0] == "shell":
            cmd = a[1]
            h = self._h()
            if cmd == "cat /proc/sys/kernel/random/boot_id":
                if not h.get("boot_ok", True):
                    return 1, "error\n"
                return 0, h["boot"] + "\n"
            if cmd == "cat /proc/uptime":
                if not h.get("uptime_ok", True):
                    return 1, "error\n"
                return 0, h["uptime"]
            if cmd == "su -c id":
                if not h.get("id_ok", True):
                    return 1, "error\n"
                self.health_index += 1
                return 0, h["id"]
            if cmd.startswith("mkdir -p "):
                self.mkdir_calls += 1
                if self.mkdir_fail:
                    return 1, "mkdir failed\n"
                return 0, ""
            if cmd.startswith('su -c "sh '):
                self.runner_calls += 1
                return self.runner_rc, self.runner_out
            if cmd.startswith("rm -rf "):
                self.cleanup_calls += 1
                return self.cleanup_rc, ""
            return 1, "unexpected shell command: %r\n" % cmd
        if a[0] == "push":
            if self.push_fail:
                return 1, "push failed\n"
            self.pushes.append((a[1], a[2]))
            return 0, ""
        if a[0] == "pull":
            if self.pull_fail:
                return 1, "pull failed\n"
            self.pulls.append((a[1], a[2]))
            if self.pull_bytes is None:
                raise AssertionError("test forgot pull_bytes")
            with open(a[2], "wb") as fh:
                fh.write(self.pull_bytes)
            return 0, ""
        return 1, "unexpected adb command: %r\n" % (args,)


class GuardParserTests(unittest.TestCase):
    def test_guard_summary_requires_pass_strict_errors_zero(self):
        self.assertTrue(D._guard_summary_ok(PASS_LINE))
        self.assertFalse(D._guard_summary_ok(FAIL_LINE))
        self.assertFalse(D._guard_summary_ok(
            PASS_LINE.replace("strict=True", "strict=False")))
        self.assertFalse(D._guard_summary_ok(
            PASS_LINE.replace("errors=0", "errors=1")))
        self.assertFalse(D._guard_summary_ok(""))

    def test_guard_plan_strict_runs_guard_and_checks_rc(self):
        with mock.patch.object(D, "_run", return_value=(0, PASS_LINE)) as run:
            ok, out = D._guard_plan_strict("/tmp/dummy.xkg")
        self.assertTrue(ok)
        self.assertIn("PASS", out)
        cmd = run.call_args[0][0]
        self.assertEqual(cmd[1], os.path.join(D.HERE, "xmnpu_guard.py"))
        self.assertEqual(cmd[2], "plan")
        self.assertEqual(cmd[3], "--summary")
        self.assertIn("--elf-root", cmd)
        self.assertIn("/tmp/dummy.xkg", cmd)
        with mock.patch.object(D, "_run", return_value=(1, PASS_LINE)):
            ok, _ = D._guard_plan_strict("/tmp/dummy.xkg")
        self.assertFalse(ok)
        with mock.patch.object(D, "_run", return_value=(0, FAIL_LINE)):
            ok, _ = D._guard_plan_strict("/tmp/dummy.xkg")
        self.assertFalse(ok)


class CheckTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="p2gemm_static_dev_")
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_check_refuses_frozen_variants_no_adb(self):
        # S1/K2/K4 (§9.49), S1b (§9.51), S1c_b (§9.54), S1c_c (§9.55) are frozen.
        with patch_guard(True), no_adb():
            rc, out, err = quiet_main(["--check"])
        self.assertEqual(rc, 1, err)
        self.assertIn("LOCAL CHECK FAIL", out)
        self.assertIn("frozen by guard §9.49 DEVICE_FAILED", out)
        self.assertIn("frozen by guard §9.51 DEVICE_FAILED", out)
        self.assertIn("frozen by guard §9.54 DEVICE_FAILED", out)
        self.assertIn("frozen by guard §9.55 DEVICE_FAILED", out)
        self.assertIn("PIN s1", out)
        self.assertIn("PIN k2", out)
        self.assertIn("PIN k4", out)
        self.assertIn("PIN s1b", out)
        self.assertIn("PIN s1c_a", out)
        self.assertIn("PIN s1c_b", out)
        self.assertIn("PIN s1c_c", out)
        self.assertIn("GUARD STRICT s1", out)
        self.assertIn("GUARD STRICT k4", out)
        self.assertIn("GUARD STRICT s1c_c", out)

    def test_check_passes_when_frozen_gate_disabled(self):
        with patch_guard(True), no_frozen(), no_adb():
            rc, out, err = quiet_main(["--check"])
        self.assertEqual(rc, 0, err)
        self.assertIn("LOCAL CHECK PASS", out)
        self.assertIn("PIN s1b", out)
        self.assertIn("PIN s1c_a", out)

    def test_check_guard_fail(self):
        with patch_guard(False), no_adb():
            rc, out, _ = quiet_main(["--check"])
        self.assertEqual(rc, 1)
        self.assertIn("guard strict not PASS", out)
        self.assertIn("LOCAL CHECK FAIL", out)

    def test_check_sha_pin_mismatch(self):
        with patch_guard(True), no_frozen(), no_adb(), \
                mock.patch.dict(D.VARIANTS["s1"], {"elf_sha": "0" * 64}):
            rc, out, _ = quiet_main(["--check", "--variant", "s1"])
        self.assertEqual(rc, 1)
        self.assertIn("s1 ELF sha256 mismatch", out)

    def test_check_detects_tampered_artifact(self):
        for name in ("s1", "s2"):
            shutil.copytree(os.path.join(D.ART, name),
                            os.path.join(self.tmp, name))
        elf = os.path.join(self.tmp, "s1", D.VARIANTS["s1"]["elf"])
        data = read_bytes(elf)
        with open(elf, "wb") as fh:
            fh.write(data[:-1] + bytes([data[-1] ^ 0xFF]))
        with patch_guard(True), no_frozen(), no_adb(), \
                mock.patch.object(D, "ART", self.tmp):
            rc, out, _ = quiet_main(["--check", "--variant", "s1"])
        self.assertEqual(rc, 1)
        self.assertIn("s1 ELF sha256 mismatch", out)
        self.assertIn("s1 ELF bytes != generator", out)

    def test_check_detects_meta_template_tamper(self):
        for name in ("s1", "s2"):
            shutil.copytree(os.path.join(D.ART, name),
                            os.path.join(self.tmp, name))
        meta_path = os.path.join(self.tmp, "s1", "meta.json")
        meta = read_json(meta_path)
        meta["template"] = "evil"
        with open(meta_path, "w") as fh:
            json.dump(meta, fh, ensure_ascii=False, indent=2)
        with patch_guard(True), no_frozen(), no_adb(), \
                mock.patch.object(D, "ART", self.tmp):
            rc, out, _ = quiet_main(["--check", "--variant", "s1"])
        self.assertEqual(rc, 1)
        self.assertIn("meta template", out)

    def test_plan_binding_helper_rejects_tamper(self):
        plan_path = os.path.join(D.ART, "s1", D.VARIANTS["s1"]["plan"])
        text = read_text(plan_path).replace("arg=u64:1", "arg=u64:2")
        problems = D._plan_problems(1, text.encode(), D.VARIANTS["s1"])
        self.assertTrue(any("plan text" in p for p in problems), problems)
        self.assertTrue(any("arg=u64:1" in p for p in problems), problems)

    def test_meta_problems_rejects_template_and_abi(self):
        meta = json.loads(json.dumps(G.load_s_meta(1)))
        meta["template"] = "evil"
        meta["abi"]["bss_bytes"] = 0
        problems = D._meta_problems(meta, D.VARIANTS["s1"])
        self.assertTrue(any("template" in p for p in problems), problems)
        self.assertTrue(any("abi.bss_bytes" in p for p in problems), problems)

    def test_s2_top_meta_has_variants_2_and_4(self):
        top = read_json(os.path.join(D.ART, "s2", "meta.json"))
        self.assertEqual(set(top["variants"]), {"2", "4"})
        self.assertEqual(top["probe"], "P-G1-S2")
        self.assertIs(top["device_verified"], False)

    def test_remote_dir_for_validates_timestamp(self):
        self.assertEqual(D.remote_dir_for("s1", TS),
                         D.DEV_ROOT + "/xmnpu/p2gemm_static_s1_" + TS)
        for bad in ("../evil", "20261223_13000", "20261223_130000;rm",
                    "", "20261223-130000", "20261223_130000/../x"):
            with self.assertRaises(ValueError, msg=bad):
                D.remote_dir_for("s1", bad)
        with self.assertRaises(ValueError):
            D.remote_dir_for("s9", TS)

    def test_check_s1b_frozen_refused_even_with_guard_pass(self):
        with patch_guard(True), no_adb():
            rc, out, err = quiet_main(["--check", "--variant", "s1b"])
        self.assertEqual(rc, 1, err)
        self.assertIn("PIN s1b", out)
        self.assertIn("GUARD STRICT s1b", out)
        self.assertIn("LOCAL CHECK FAIL", out)
        self.assertIn("frozen by guard §9.51 DEVICE_FAILED", out)
        self.assertNotIn("guard strict not PASS", out)

    def test_check_s1b_without_frozen_gate_fails_on_guard_until_registered(self):
        with patch_guard(False), no_frozen(), no_adb():
            rc, out, err = quiet_main(["--check", "--variant", "s1b"])
        self.assertEqual(rc, 1, err)
        self.assertIn("guard strict not PASS", out)
        self.assertNotIn("frozen by", out)

    def test_check_s1b_passes_when_guard_pass(self):
        with patch_guard(True), no_frozen(), no_adb():
            rc, out, err = quiet_main(["--check", "--variant", "s1b"])
        self.assertEqual(rc, 0, out + err)
        self.assertIn("LOCAL CHECK PASS", out)
        self.assertIn(D.VARIANTS["s1b"]["elf_sha"], out)
        self.assertIn(D.VARIANTS["s1b"]["plan_sha"], out)

    def test_check_default_includes_s1b(self):
        with patch_guard(True), no_frozen(), no_adb():
            rc, out, err = quiet_main(["--check"])
        self.assertEqual(rc, 0, out + err)
        self.assertIn("PIN s1b", out)
        self.assertIn("PIN s1c_a", out)
        self.assertIn("PIN s1c_b", out)
        self.assertIn("PIN s1c_c", out)
        self.assertIn("GUARD STRICT s1b", out)
        self.assertIn("LOCAL CHECK PASS", out)

    def test_check_s1b_pin_mismatch(self):
        with patch_guard(True), no_frozen(), no_adb(), \
                mock.patch.dict(D.VARIANTS["s1b"], {"elf_sha": "0" * 64}):
            rc, out, _ = quiet_main(["--check", "--variant", "s1b"])
        self.assertEqual(rc, 1)
        self.assertIn("s1b ELF sha256 mismatch", out)

    def test_check_s1c_pending_guard_until_registered(self):
        with patch_guard(False), no_adb():
            rc, out, err = quiet_main(["--check", "--variant", "s1c_a"])
        self.assertEqual(rc, 1, err)
        self.assertIn("PIN s1c_a", out)
        self.assertIn("GUARD STRICT s1c_a", out)
        self.assertIn("guard strict not PASS", out)
        self.assertIn("LOCAL CHECK FAIL", out)
        self.assertNotIn("frozen by", out)

    def test_check_s1c_bc_frozen_even_with_guard_pass(self):
        for variant, section in (("s1c_b", "§9.54"), ("s1c_c", "§9.55")):
            with patch_guard(True), no_adb():
                rc, out, err = quiet_main(["--check", "--variant", variant])
            self.assertEqual(rc, 1, err)
            self.assertIn("PIN " + variant, out)
            self.assertIn("GUARD STRICT " + variant, out)
            self.assertIn("LOCAL CHECK FAIL", out)
            self.assertIn("frozen by guard %s DEVICE_FAILED" % section, out)
            self.assertNotIn("guard strict not PASS", out)

    def test_check_s1c_passes_when_guard_pass(self):
        with patch_guard(True), no_adb():
            rc, out, err = quiet_main(["--check", "--variant", "s1c_a"])
        self.assertEqual(rc, 0, out + err)
        self.assertIn("LOCAL CHECK PASS", out)
        self.assertIn(D.VARIANTS["s1c_a"]["elf_sha"], out)
        self.assertIn(D.VARIANTS["s1c_a"]["plan_sha"], out)

    def test_check_s1c_pin_mismatch(self):
        with patch_guard(True), no_adb(), \
                mock.patch.dict(D.VARIANTS["s1c_c"], {"elf_sha": "0" * 64}):
            rc, out, _ = quiet_main(["--check", "--variant", "s1c_c"])
        self.assertEqual(rc, 1)
        self.assertIn("s1c_c ELF sha256 mismatch", out)

    def test_s1b_plan_binding_accepts_and_rejects(self):
        spec = D.VARIANTS["s1b"]
        plan = os.path.join(D.ART, "s1b", spec["plan"])
        self.assertEqual(D._plan_problems(1, read_bytes(plan), spec), [])
        bad = read_text(plan).replace("arg=u64:1", "arg=u64:2").replace(
            "arg=tma:out:3:1:512,8,1", "arg=tma:out:3:1:512,1,1")
        issues = D._plan_problems(1, bad.encode(), spec)
        self.assertTrue(any("plan text" in p for p in issues), issues)
        self.assertTrue(any("arg=u64:1" in p for p in issues), issues)

    def test_s1b_meta_contract_binding_rejects_tamper(self):
        meta = read_json(os.path.join(D.ART, "s1b", "meta.json"))
        self.assertEqual(D._meta_problems(meta, D.VARIANTS["s1b"]), [])
        tampered = json.loads(json.dumps(meta))
        tampered["semantics"] = "scalar broadcast"
        tampered["geometry"]["tma_store_rows"] = 1
        tampered["compare"]["bytes"] = 16384
        tampered["plan"]["buffers"][1] = "out 2048 zero"
        issues = D._meta_problems(tampered, D.VARIANTS["s1b"])
        joined = "\n".join(issues)
        self.assertIn("semantics", joined)
        self.assertIn("geometry.tma_store_rows", joined)
        self.assertIn("compare.bytes", joined)
        self.assertIn("plan.buffers", joined)

    def test_s1c_plan_binding_accepts_and_rejects(self):
        for variant in ("s1c_a", "s1c_b", "s1c_c"):
            spec = D.VARIANTS[variant]
            plan_path = os.path.join(D.ART, spec["dir"], spec["plan"])
            self.assertEqual(
                D._plan_problems(None, read_bytes(plan_path), spec), [], variant)
            text = read_text(plan_path)
            bad = text.replace("arg=tma:a:3:0:512,8,1",
                               "arg=tma:a:3:0:512,1,1")
            if variant == "s1c_a":
                bad = bad.replace("arg=u64:1", "arg=u32:0")
                self.assertIn("arg=u64:1", text)
            else:
                bad = bad.replace("arg=u32:0 arg=u32:0", "arg=u64:1")
                self.assertIn("arg=u32:0 arg=u32:0", text)
            issues = D._plan_problems(None, bad.encode(), spec)
            self.assertTrue(any("plan text" in p for p in issues), issues)
            self.assertTrue(any("plan missing" in p for p in issues), issues)

    def test_s1c_meta_contract_binding_rejects_tamper(self):
        for variant in ("s1c_a", "s1c_b", "s1c_c"):
            spec = D.VARIANTS[variant]
            meta = read_json(os.path.join(D.ART, spec["dir"], "meta.json"))
            self.assertEqual(D._meta_problems(meta, spec), [], variant)
            tampered = json.loads(json.dumps(meta))
            tampered["semantics"] = "scalar broadcast"
            tampered["geometry"]["compared_output_rows"] = (
                list(range(8)) if variant == "s1c_c" else [0])
            tampered["compare"]["bytes"] = 16384 if variant == "s1c_c" else 2048
            tampered["plan"]["buffers"][0] = "inp 16384 zero"
            if variant == "s1c_a":
                tampered["plan"]["args"][2] = "u32:0"
                tampered["abi"]["arg_bytes"] = "0003020304020502"
            else:
                tampered["plan"]["args"][2] = "u64:1"
                tampered["abi"]["arg_bytes"] = "000302030403"
            issues = D._meta_problems(tampered, spec)
            joined = "\n".join(issues)
            self.assertIn("semantics", joined)
            self.assertIn("geometry.compared_output_rows", joined)
            self.assertIn("compare.bytes", joined)
            self.assertIn("plan.buffers", joined)
            self.assertIn("plan.args", joined)
            self.assertIn("abi.arg_bytes", joined)


class RunGateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="p2gemm_static_dev_")
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_run_requires_confirm(self):
        with patch_guard(True), no_adb():
            rc, _, err = quiet_main(["--run", "--variant", "s1"],
                                    timestamp=TS)
        self.assertEqual(rc, 3)
        self.assertIn("requires --confirm-window", err)

    def test_run_rejects_multiple_or_all_variant(self):
        guard_must_not_run = mock.patch.object(
            D, "_guard_plan_strict",
            side_effect=AssertionError("guard must not be called"))
        with guard_must_not_run, no_adb():
            rc, _, _ = quiet_main(["--run", "--confirm-window",
                                   "--variant", "all"], timestamp=TS)
            self.assertEqual(rc, 4)
            rc, _, _ = quiet_main(["--run", "--confirm-window"],
                                  timestamp=TS)
            self.assertEqual(rc, 4)
            rc, _, _ = quiet_main(["--run", "--confirm-window",
                                   "--variant", "s1,k2"], timestamp=TS)
            self.assertEqual(rc, 4)

    def test_run_refused_when_guard_not_pass(self):
        with patch_guard(False), no_adb():
            rc, out, _ = quiet_main(
                ["--run", "--confirm-window", "--variant", "s1",
                 "--evidence-parent", self.tmp], timestamp=TS)
        self.assertEqual(rc, 1)
        self.assertIn("REFUSED: --run not executed", out)
        self.assertFalse(os.path.exists(
            os.path.join(self.tmp, "evidence_s1_" + TS)))

    def test_run_refused_when_frozen_even_if_guard_pass(self):
        with patch_guard(True), no_adb():
            rc, out, _ = quiet_main(
                ["--run", "--confirm-window", "--variant", "s1",
                 "--evidence-parent", self.tmp], timestamp=TS)
        self.assertEqual(rc, 1)
        self.assertIn("REFUSED: --run not executed", out)
        self.assertIn("frozen by guard §9.49 DEVICE_FAILED", out)
        self.assertFalse(os.path.exists(
            os.path.join(self.tmp, "evidence_s1_" + TS)))

    def test_check_and_run_mutually_exclusive(self):
        guard_must_not_run = mock.patch.object(
            D, "_guard_plan_strict",
            side_effect=AssertionError("guard must not be called"))
        with guard_must_not_run, no_adb():
            rc, _, err = quiet_main(["--check", "--run", "--confirm-window",
                                     "--variant", "s1"], timestamp=TS)
        self.assertEqual(rc, 2)
        self.assertIn("mutually exclusive", err)

    def test_run_unknown_variant_refused(self):
        guard_must_not_run = mock.patch.object(
            D, "_guard_plan_strict",
            side_effect=AssertionError("guard must not be called"))
        with guard_must_not_run, no_adb():
            rc, _, _ = quiet_main(["--run", "--confirm-window",
                                   "--variant", "s9"], timestamp=TS)
        self.assertEqual(rc, 4)

    def test_s1b_run_requires_confirm(self):
        guard_must_not_run = mock.patch.object(
            D, "_guard_plan_strict",
            side_effect=AssertionError("guard must not be called"))
        with guard_must_not_run, no_adb():
            rc, _, err = quiet_main(["--run", "--variant", "s1b"],
                                    timestamp=TS)
        self.assertEqual(rc, 3)
        self.assertIn("requires --confirm-window", err)

    def test_s1b_run_refused_when_guard_not_pass(self):
        with patch_guard(False), no_adb():
            rc, out, _ = quiet_main(
                ["--run", "--confirm-window", "--variant", "s1b",
                 "--evidence-parent", self.tmp], timestamp=TS)
        self.assertEqual(rc, 1)
        self.assertIn("REFUSED: --run not executed", out)
        self.assertIn("guard strict not PASS", out)
        self.assertFalse(os.path.exists(
            os.path.join(self.tmp, "evidence_s1b_" + TS)))

    def test_s1b_run_refused_frozen_even_if_guard_pass(self):
        with patch_guard(True), no_adb():
            rc, out, _ = quiet_main(
                ["--run", "--confirm-window", "--variant", "s1b",
                 "--evidence-parent", self.tmp], timestamp=TS)
        self.assertEqual(rc, 1)
        self.assertIn("REFUSED: --run not executed", out)
        self.assertIn("frozen by guard §9.51 DEVICE_FAILED", out)
        self.assertFalse(os.path.exists(
            os.path.join(self.tmp, "evidence_s1b_" + TS)))

    def test_s1c_run_refused_while_pending_guard(self):
        with patch_guard(False), no_adb():
            rc, out, _ = quiet_main(
                ["--run", "--confirm-window", "--variant", "s1c_a",
                 "--evidence-parent", self.tmp], timestamp=TS)
        self.assertEqual(rc, 1)
        self.assertIn("REFUSED: --run not executed", out)
        self.assertIn("guard strict not PASS", out)
        self.assertNotIn("frozen by", out)
        self.assertFalse(os.path.exists(
            os.path.join(self.tmp, "evidence_s1c_a_" + TS)))

    def test_s1c_bc_run_refused_frozen_even_if_guard_pass(self):
        for variant, section in (("s1c_b", "§9.54"), ("s1c_c", "§9.55")):
            with patch_guard(True), no_adb():
                rc, out, _ = quiet_main(
                    ["--run", "--confirm-window", "--variant", variant,
                     "--evidence-parent", self.tmp], timestamp=TS)
            self.assertEqual(rc, 1, variant)
            self.assertIn("REFUSED: --run not executed", out)
            self.assertIn("frozen by guard %s DEVICE_FAILED" % section, out)
            self.assertFalse(os.path.exists(
                os.path.join(self.tmp, "evidence_%s_%s" % (variant, TS))))

    def test_frozen_table_has_s1_k2_k4_s1b_s1c_bc_not_s1c_a(self):
        for variant in ("s1", "k2", "k4", "s1b", "s1c_b", "s1c_c"):
            spec = D.VARIANTS[variant]
            self.assertIn(spec["elf_sha"], D.FROZEN_DEVICE_FAILED_SHA256)
            self.assertIn(spec["plan_sha"], D.FROZEN_DEVICE_FAILED_SHA256)
        for variant in ("s1c_a",):
            spec = D.VARIANTS[variant]
            self.assertNotIn(spec["elf_sha"], D.FROZEN_DEVICE_FAILED_SHA256)
            self.assertNotIn(spec["plan_sha"], D.FROZEN_DEVICE_FAILED_SHA256)
        for variant in ("s1", "k2", "k4", "s1b", "s1c_b", "s1c_c"):
            spec = D.VARIANTS[variant]
            with patch_guard(True), no_adb():
                rc, out, _ = quiet_main(
                    ["--run", "--confirm-window", "--variant", variant,
                     "--evidence-parent", self.tmp], timestamp=TS)
            self.assertEqual(rc, 1, variant)
            want = {"s1b": "§9.51", "s1c_b": "§9.54",
                    "s1c_c": "§9.55"}.get(variant, "§9.49")
            self.assertIn("frozen by guard %s DEVICE_FAILED" % want, out)


class HealthTests(unittest.TestCase):
    def test_health_good_and_bad_fields(self):
        with mock.patch.object(D, "adb", FakeAdb()):
            h = D.device_health()
        self.assertTrue(h["ok"], h)
        with mock.patch.object(D, "adb",
                               FakeAdb(health_seq=[health(boot="bad")])):
            h = D.device_health()
        self.assertFalse(h["ok"])
        self.assertTrue(any("boot_id" in p for p in h["problems"]))
        with mock.patch.object(D, "adb",
                               FakeAdb(health_seq=[health(devices_ok=False)])):
            h = D.device_health()
        self.assertFalse(h["ok"])
        self.assertTrue(any("adb devices" in p for p in h["problems"]))
        with mock.patch.object(D, "adb",
                               FakeAdb(health_seq=[health(uptime="oops\n")])):
            h = D.device_health()
        self.assertFalse(h["ok"])
        self.assertTrue(any("uptime" in p for p in h["problems"]))
        with mock.patch.object(D, "adb",
                               FakeAdb(health_seq=[health(id="uid=2000(x)\n")])):
            h = D.device_health()
        self.assertFalse(h["ok"])
        self.assertTrue(any("root uid=0" in p for p in h["problems"]))

    def test_transition_checks(self):
        h0 = {"boot_id": "b", "uptime": "10.0 1.0", "id": "uid=0(x)"}
        self.assertEqual(D._check_transition(h0, dict(h0)), [])
        h1 = dict(h0, boot_id="c")
        self.assertTrue(any("boot_id changed" in p
                            for p in D._check_transition(h0, h1)))
        h1 = dict(h0, uptime="9.0 1.0")
        self.assertTrue(any("not monotonic" in p
                            for p in D._check_transition(h0, h1)))
        h1 = dict(h0, id="uid=2000(x)")
        self.assertTrue(any("root lost" in p
                            for p in D._check_transition(h0, h1)))


class RunTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="p2gemm_static_dev_")
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def _run(self, fake, variant="s1", guard_ok=True):
        with patch_guard(guard_ok), no_frozen(), \
                mock.patch.object(D, "adb", fake):
            rc, out, err = quiet_main(
                ["--run", "--confirm-window", "--variant", variant,
                 "--evidence-parent", self.tmp], timestamp=TS)
        ev = os.path.join(self.tmp, "evidence_%s_%s" % (variant, TS))
        return rc, out, err, ev

    def test_success_evidence_and_single_run(self):
        fake = FakeAdb(pull_bytes=expected_bytes("s1"))
        rc, out, err, ev = self._run(fake)
        self.assertEqual(rc, 0, out + err)
        self.assertEqual(fake.runner_calls, 1)
        self.assertEqual(fake.cleanup_calls, 1)
        self.assertEqual(fake.mkdir_calls, 1)
        self.assertEqual(len(fake.pushes), 4)
        self.assertEqual([os.path.basename(d) for _, d in fake.pushes],
                         [D.VARIANTS["s1"]["elf"], D.VARIANTS["s1"]["plan"],
                          D.VARIANTS["s1"]["input"], "run_s1.sh"])
        for name in ("result.json", "runner.txt", "health_before.json",
                     "health_after.json", "sha256sums.txt", "out.bin",
                     "run_s1.sh"):
            self.assertTrue(os.path.exists(os.path.join(ev, name)), name)
        result = read_json(os.path.join(ev, "result.json"))
        self.assertTrue(result["ok"])
        self.assertEqual(result["attempts"], 1)
        self.assertFalse(result["retry"])
        self.assertFalse(result["variant_switch"])
        self.assertIsNone(result["failed_at"])
        self.assertTrue(result["match"])
        self.assertEqual(result["out_sha256"],
                         D.VARIANTS["s1"]["expected_sha"])
        self.assertEqual(result["remote_dir"], D.remote_dir_for("s1", TS))
        self.assertTrue(result["cleanup"]["ok"])
        self.assertTrue(result["health_after"]["ok"])
        script = read_text(os.path.join(ev, "run_s1.sh"))
        self.assertIn("exec 0< %s" % D.DEV_LOCK, script)
        self.assertIn("flock -x 0", script)
        self.assertIn("timeout 30 ../xmnpu_kgraph_run", script)
        self.assertIn("--plan gemm_static_s1.xkg", script)
        self.assertIn("--in-file inp:gemm_static_s1.input.bin", script)
        self.assertIn("--out-file out:out_s1.bin", script)
        self.assertIn("RUNNER_RC=$rc", script)
        runner_cmds = [c for c in fake.calls
                       if c[0][0] == "shell" and c[0][1].startswith('su -c "sh ')]
        self.assertEqual(len(runner_cmds), 1)
        self.assertIn("run_s1.sh", runner_cmds[0][0][1])
        sums = read_text(os.path.join(ev, "sha256sums.txt"))
        self.assertIn(D.VARIANTS["s1"]["expected_sha"], sums)
        self.assertIn("out.bin", sums)
        self.assertIn("result.json", sums)

    def test_runner_nonzero_single_attempt(self):
        fake = FakeAdb(runner_rc=8, runner_out="RUNNER_RC=8\n",
                       pull_bytes=expected_bytes("s1"))
        rc, out, err, ev = self._run(fake)
        self.assertEqual(rc, 2)
        self.assertEqual(fake.runner_calls, 1)
        self.assertEqual(fake.cleanup_calls, 1)
        result = read_json(os.path.join(ev, "result.json"))
        self.assertFalse(result["ok"])
        self.assertEqual(result["failed_at"], "runner")
        self.assertEqual(result["attempts"], 1)
        self.assertEqual(result["runner"]["rc"], 8)
        self.assertFalse(os.path.exists(os.path.join(ev, "out.bin")))

    def test_runner_timeout_single_attempt(self):
        fake = FakeAdb(runner_rc=124, runner_out="TIMEOUT: runner\n",
                       pull_bytes=expected_bytes("s1"))
        rc, out, err, ev = self._run(fake)
        self.assertEqual(rc, 2)
        self.assertEqual(fake.runner_calls, 1)
        self.assertEqual(fake.cleanup_calls, 1)
        result = read_json(os.path.join(ev, "result.json"))
        self.assertEqual(result["failed_at"], "runner")
        self.assertEqual(result["runner"]["adb_rc"], 124)
        self.assertIsNone(result["runner"]["rc"])

    def test_output_mismatch(self):
        fake = FakeAdb(pull_bytes=b"\x00" * 2048)
        rc, out, err, ev = self._run(fake)
        self.assertEqual(rc, 2)
        self.assertEqual(fake.runner_calls, 1)
        self.assertEqual(fake.cleanup_calls, 1)
        result = read_json(os.path.join(ev, "result.json"))
        self.assertEqual(result["failed_at"], "compare")
        self.assertFalse(result["match"])
        self.assertNotEqual(result["out_sha256"],
                            D.VARIANTS["s1"]["expected_sha"])
        self.assertTrue(os.path.exists(os.path.join(ev, "out.bin")))

    def test_health_before_failure_no_push_run_cleanup(self):
        fake = FakeAdb(health_seq=[health(boot="bad-boot")],
                       pull_bytes=expected_bytes("s1"))
        rc, out, err, ev = self._run(fake)
        self.assertEqual(rc, 2)
        self.assertEqual(fake.runner_calls, 0)
        self.assertEqual(fake.cleanup_calls, 0)
        self.assertEqual(fake.pushes, [])
        self.assertEqual(fake.mkdir_calls, 0)
        result = read_json(os.path.join(ev, "result.json"))
        self.assertEqual(result["failed_at"], "health_before")
        self.assertEqual(result["attempts"], 0)
        self.assertTrue(result["cleanup"]["skipped"])
        self.assertTrue(os.path.exists(
            os.path.join(ev, "health_before.json")))
        self.assertFalse(os.path.exists(
            os.path.join(ev, "health_after.json")))

    def test_health_after_boot_change_stops_no_retry(self):
        fake = FakeAdb(health_seq=[health(), health(boot="new-boot")],
                       pull_bytes=expected_bytes("s1"))
        rc, out, err, ev = self._run(fake)
        self.assertEqual(rc, 2)
        self.assertEqual(fake.runner_calls, 1)
        self.assertEqual(fake.cleanup_calls, 1)
        result = read_json(os.path.join(ev, "result.json"))
        self.assertEqual(result["failed_at"], "health_after")
        self.assertEqual(result["attempts"], 1)
        self.assertTrue(any("boot_id changed" in p
                            for p in result["transition_problems"]))
        self.assertTrue(os.path.exists(os.path.join(ev, "health_after.json")))
        self.assertTrue(os.path.exists(os.path.join(ev, "out.bin")))

    def test_health_after_uptime_regression_stops(self):
        fake = FakeAdb(health_seq=[health(), health(uptime="1.0 1.0\n")],
                       pull_bytes=expected_bytes("s1"))
        rc, out, err, ev = self._run(fake)
        self.assertEqual(rc, 2)
        self.assertEqual(fake.runner_calls, 1)
        self.assertEqual(fake.cleanup_calls, 1)
        result = read_json(os.path.join(ev, "result.json"))
        self.assertEqual(result["failed_at"], "health_after")
        self.assertTrue(any("not monotonic" in p
                            for p in result["transition_problems"]))

    def test_health_after_root_loss_stops(self):
        fake = FakeAdb(
            health_seq=[health(), health(id="uid=2000(u0_a1) gid=2000\n")],
            pull_bytes=expected_bytes("s1"))
        rc, out, err, ev = self._run(fake)
        self.assertEqual(rc, 2)
        self.assertEqual(fake.runner_calls, 1)
        self.assertEqual(fake.cleanup_calls, 1)
        result = read_json(os.path.join(ev, "result.json"))
        self.assertEqual(result["failed_at"], "health_after")
        self.assertTrue(any("root lost" in p
                            for p in result["transition_problems"]))

    def test_cleanup_failure_marks_not_ok(self):
        fake = FakeAdb(pull_bytes=expected_bytes("s1"), cleanup_rc=1)
        rc, out, err, ev = self._run(fake)
        self.assertEqual(rc, 2)
        self.assertEqual(fake.cleanup_calls, 1)
        result = read_json(os.path.join(ev, "result.json"))
        self.assertFalse(result["ok"])
        self.assertEqual(result["failed_at"], "cleanup")
        self.assertTrue(result["match"])
        self.assertFalse(result["cleanup"]["ok"])

    def test_push_failure_still_cleans_remote_dir(self):
        fake = FakeAdb(push_fail=True, pull_bytes=expected_bytes("s1"))
        rc, out, err, ev = self._run(fake)
        self.assertEqual(rc, 2)
        self.assertEqual(fake.runner_calls, 0)
        self.assertEqual(fake.cleanup_calls, 1)
        result = read_json(os.path.join(ev, "result.json"))
        self.assertEqual(result["failed_at"], "push")
        self.assertEqual(result["attempts"], 0)

    def test_k4_variant_uses_k4_artifacts(self):
        fake = FakeAdb(pull_bytes=expected_bytes("k4"))
        rc, out, err, ev = self._run(fake, variant="k4")
        self.assertEqual(rc, 0, out + err)
        self.assertEqual(fake.runner_calls, 1)
        self.assertEqual(fake.cleanup_calls, 1)
        script = read_text(os.path.join(ev, "run_k4.sh"))
        self.assertIn("--plan gemm_static_s4.xkg", script)
        self.assertIn("--in-file inp:gemm_static_s4.input.bin", script)
        self.assertIn("--out-file out:out_k4.bin", script)
        self.assertTrue(any(d.endswith(D.VARIANTS["k4"]["elf"])
                            for _, d in fake.pushes))
        result = read_json(os.path.join(ev, "result.json"))
        self.assertTrue(result["ok"])
        self.assertEqual(result["k"], 4)

    def test_s1b_success_single_window_row0_compare(self):
        row0 = expected_bytes("s1b")
        full = row0 + b"\x5a" * (16384 - len(row0))
        fake = FakeAdb(pull_bytes=full)
        rc, out, err, ev = self._run(fake, variant="s1b")
        self.assertEqual(rc, 0, out + err)
        self.assertEqual(fake.runner_calls, 1)
        self.assertEqual(fake.cleanup_calls, 1)
        self.assertEqual(fake.mkdir_calls, 1)
        self.assertEqual(len(fake.pushes), 4)
        spec = D.VARIANTS["s1b"]
        self.assertEqual([os.path.basename(d) for _, d in fake.pushes],
                         [spec["elf"], spec["plan"], spec["input"],
                          "run_s1b.sh"])
        for name in ("result.json", "runner.txt", "health_before.json",
                     "health_after.json", "sha256sums.txt", "out.bin",
                     "run_s1b.sh"):
            self.assertTrue(os.path.exists(os.path.join(ev, name)), name)
        result = read_json(os.path.join(ev, "result.json"))
        self.assertTrue(result["ok"])
        self.assertEqual(result["attempts"], 1)
        self.assertFalse(result["retry"])
        self.assertFalse(result["variant_switch"])
        self.assertIsNone(result["failed_at"])
        self.assertTrue(result["match"])
        self.assertTrue(result["output_size_ok"])
        self.assertEqual(result["out_sha256"], spec["expected_sha"])
        self.assertNotEqual(result["out_full_sha256"], spec["expected_sha"])
        self.assertEqual(result["out_bytes"], 16384)
        self.assertEqual(result["output_bytes"], 16384)
        self.assertEqual(result["compare_bytes"], 2048)
        self.assertEqual(result["remote_dir"],
                         D.remote_dir_for("s1b", TS))
        self.assertEqual(len(read_bytes(os.path.join(ev, "out.bin"))), 16384)
        script = read_text(os.path.join(ev, "run_s1b.sh"))
        self.assertIn("exec 0< %s" % D.DEV_LOCK, script)
        self.assertIn("flock -x 0", script)
        self.assertIn("timeout 30 ../xmnpu_kgraph_run", script)
        self.assertIn("--plan gemm_static_s1b.xkg", script)
        self.assertIn("--in-file inp:gemm_static_s1b.input.bin", script)
        self.assertIn("--out-file out:out_s1b.bin", script)
        self.assertIn("RUNNER_RC=$rc", script)
        self.assertNotIn("--in-file a:", script)
        sums = read_text(os.path.join(ev, "sha256sums.txt"))
        self.assertIn(spec["expected_sha"], sums)
        self.assertIn("out.bin", sums)
        self.assertIn("result.json", sums)

    def test_s1b_row0_mismatch_fails(self):
        row0 = bytearray(expected_bytes("s1b"))
        row0[0] ^= 0xFF
        full = bytes(row0) + b"\x5a" * (16384 - len(row0))
        fake = FakeAdb(pull_bytes=full)
        rc, out, err, ev = self._run(fake, variant="s1b")
        self.assertEqual(rc, 2)
        self.assertEqual(fake.runner_calls, 1)
        self.assertEqual(fake.cleanup_calls, 1)
        result = read_json(os.path.join(ev, "result.json"))
        self.assertEqual(result["failed_at"], "compare")
        self.assertFalse(result["match"])
        self.assertTrue(result["output_size_ok"])
        self.assertEqual(result["out_bytes"], 16384)
        self.assertNotEqual(result["out_sha256"],
                            D.VARIANTS["s1b"]["expected_sha"])

    def test_s1b_short_output_size_fails(self):
        fake = FakeAdb(pull_bytes=expected_bytes("s1b"))
        rc, out, err, ev = self._run(fake, variant="s1b")
        self.assertEqual(rc, 2)
        self.assertEqual(fake.runner_calls, 1)
        self.assertEqual(fake.cleanup_calls, 1)
        result = read_json(os.path.join(ev, "result.json"))
        self.assertEqual(result["failed_at"], "compare")
        self.assertFalse(result["match"])
        self.assertFalse(result["output_size_ok"])
        self.assertEqual(result["out_bytes"], 2048)

    def test_s1b_health_after_boot_change_no_retry(self):
        row0 = expected_bytes("s1b")
        fake = FakeAdb(
            health_seq=[health(), health(boot="new-boot")],
            pull_bytes=row0 + b"\x5a" * (16384 - len(row0)))
        rc, out, err, ev = self._run(fake, variant="s1b")
        self.assertEqual(rc, 2)
        self.assertEqual(fake.runner_calls, 1)
        self.assertEqual(fake.cleanup_calls, 1)
        result = read_json(os.path.join(ev, "result.json"))
        self.assertEqual(result["failed_at"], "health_after")
        self.assertEqual(result["attempts"], 1)
        self.assertFalse(result["retry"])
        self.assertTrue(any("boot_id changed" in p
                            for p in result["transition_problems"]))

    def test_s1c_a_success_full_compare(self):
        full = expected_bytes("s1c_a")
        self.assertEqual(len(full), 16384)
        fake = FakeAdb(pull_bytes=full)
        rc, out, err, ev = self._run(fake, variant="s1c_a")
        self.assertEqual(rc, 0, out + err)
        self.assertEqual(fake.runner_calls, 1)
        self.assertEqual(fake.cleanup_calls, 1)
        self.assertEqual(fake.mkdir_calls, 1)
        self.assertEqual(len(fake.pushes), 4)
        spec = D.VARIANTS["s1c_a"]
        result = read_json(os.path.join(ev, "result.json"))
        self.assertTrue(result["ok"])
        self.assertEqual(result["attempts"], 1)
        self.assertIsNone(result["k"])
        self.assertEqual(result["variant"], "s1c_a")
        self.assertEqual(result["probe"], "P-G1-S1c-a")
        self.assertEqual(result["template"], spec["template"])
        self.assertTrue(result["match"])
        self.assertTrue(result["output_size_ok"])
        self.assertEqual(result["compare_bytes"], 16384)
        self.assertEqual(result["output_bytes"], 16384)
        self.assertEqual(result["out_bytes"], 16384)
        self.assertEqual(result["out_sha256"], spec["expected_sha"])
        self.assertEqual(result["out_full_sha256"], spec["expected_sha"])
        script = read_text(os.path.join(ev, "run_s1c_a.sh"))
        self.assertIn("--plan gemm_static_s1c_a.xkg", script)
        self.assertIn("--in-file a:gemm_static_s1c_a.input.bin", script)
        self.assertIn("--out-file c:out_s1c_a.bin", script)
        self.assertNotIn("inp:", script)
        self.assertNotIn("out:", script)
        self.assertIn("timeout 30 ../xmnpu_kgraph_run", script)
        self.assertIn("flock -x 0", script)

    def test_s1c_c_success_row0_compare(self):
        row0 = expected_bytes("s1c_c")
        self.assertEqual(len(row0), 2048)
        full = row0 + b"\x5a" * (16384 - len(row0))
        fake = FakeAdb(pull_bytes=full)
        rc, out, err, ev = self._run(fake, variant="s1c_c")
        self.assertEqual(rc, 0, out + err)
        self.assertEqual(fake.runner_calls, 1)
        self.assertEqual(fake.cleanup_calls, 1)
        spec = D.VARIANTS["s1c_c"]
        result = read_json(os.path.join(ev, "result.json"))
        self.assertTrue(result["ok"])
        self.assertTrue(result["match"])
        self.assertTrue(result["output_size_ok"])
        self.assertEqual(result["compare_bytes"], 2048)
        self.assertEqual(result["output_bytes"], 16384)
        self.assertEqual(result["out_bytes"], 16384)
        self.assertEqual(result["out_sha256"], spec["expected_sha"])
        self.assertNotEqual(result["out_full_sha256"], spec["expected_sha"])
        script = read_text(os.path.join(ev, "run_s1c_c.sh"))
        self.assertIn("--in-file a:gemm_static_s1c_c.input.bin", script)
        self.assertIn("--out-file c:out_s1c_c.bin", script)

    def test_s1c_c_row0_mismatch_fails(self):
        row0 = bytearray(expected_bytes("s1c_c"))
        row0[0] ^= 0xFF
        full = bytes(row0) + b"\x5a" * (16384 - len(row0))
        fake = FakeAdb(pull_bytes=full)
        rc, out, err, ev = self._run(fake, variant="s1c_c")
        self.assertEqual(rc, 2)
        self.assertEqual(fake.runner_calls, 1)
        self.assertEqual(fake.cleanup_calls, 1)
        result = read_json(os.path.join(ev, "result.json"))
        self.assertEqual(result["failed_at"], "compare")
        self.assertFalse(result["match"])
        self.assertTrue(result["output_size_ok"])
        self.assertEqual(result["out_bytes"], 16384)
        self.assertNotEqual(result["out_sha256"],
                            D.VARIANTS["s1c_c"]["expected_sha"])

    def test_run_once_preflight_failure_raises(self):
        with patch_guard(False), no_adb():
            with self.assertRaises(RuntimeError):
                D.run_once("s1", timestamp=TS, evidence_parent=self.tmp)
        self.assertFalse(os.path.exists(
            os.path.join(self.tmp, "evidence_s1_" + TS)))

    def test_run_once_existing_evidence_dir_raises(self):
        os.makedirs(os.path.join(self.tmp, "evidence_s1_" + TS))
        with patch_guard(True), no_frozen(), no_adb():
            with self.assertRaises(RuntimeError):
                D.run_once("s1", timestamp=TS, evidence_parent=self.tmp)


class S1xDeviceTests(unittest.TestCase):
    """S1d-h are unregistered/fail-closed by default, and must stay that way."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="p2gemm_static_dev_")
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_check_pending_guard_fails_closed_for_s1x(self):
        for variant in ("s1d", "s1e", "s1g", "s1h", "s1i"):
            with patch_guard(False), no_adb():
                rc, out, err = quiet_main(["--check", "--variant", variant])
            self.assertEqual(rc, 1, variant + out + err)
            self.assertIn("PIN " + variant, out)
            self.assertIn("GUARD STRICT " + variant, out)
            self.assertIn("guard strict not PASS", out)
            self.assertIn("LOCAL CHECK FAIL", out)
            self.assertNotIn("frozen by", out)
        # s1f is device-FAILED and frozen (guard §9.57): fail closed even if
        # the guard module is mocked to pending.
        with patch_guard(False), no_adb():
            rc, out, err = quiet_main(["--check", "--variant", "s1f"])
        self.assertEqual(rc, 1, out + err)
        self.assertIn("frozen by guard §9.57", out)

    def test_check_passes_when_guard_pass(self):
        for variant in ("s1d", "s1e", "s1f", "s1g", "s1h", "s1i"):
            with patch_guard(True), no_frozen(), no_adb():
                rc, out, err = quiet_main(["--check", "--variant", variant])
            self.assertEqual(rc, 0, variant + out + err)
            self.assertIn("PIN " + variant, out)
            self.assertIn("LOCAL CHECK PASS", out)
            self.assertIn(D.VARIANTS[variant]["elf_sha"], out)
            self.assertIn(D.VARIANTS[variant]["plan_sha"], out)

    def test_check_default_includes_s1x(self):
        with patch_guard(True), no_frozen(), no_adb():
            rc, out, err = quiet_main(["--check"])
        self.assertEqual(rc, 0, out + err)
        for variant in ("s1d", "s1e", "s1f", "s1g", "s1h", "s1i"):
            self.assertIn("PIN " + variant, out)
            self.assertIn("GUARD STRICT " + variant, out)
        self.assertIn("LOCAL CHECK PASS", out)

    def test_check_pin_mismatch_for_s1x(self):
        for variant in ("s1d", "s1e", "s1f", "s1g", "s1h", "s1i"):
            with patch_guard(True), no_frozen(), no_adb(), \
                    mock.patch.dict(D.VARIANTS[variant],
                                    {"elf_sha": "0" * 64}):
                rc, out, _ = quiet_main(["--check", "--variant", variant])
            self.assertEqual(rc, 1, variant)
            self.assertIn("%s ELF sha256 mismatch" % variant, out)

    def test_check_detects_meta_template_tamper_s1f(self):
        shutil.copytree(os.path.join(D.ART, "s1f"),
                        os.path.join(self.tmp, "s1f"))
        meta_path = os.path.join(self.tmp, "s1f", "meta.json")
        meta = read_json(meta_path)
        meta["template"] = "evil"
        with open(meta_path, "w") as fh:
            json.dump(meta, fh, ensure_ascii=False, indent=2)
        with patch_guard(True), no_frozen(), no_adb(), \
                mock.patch.object(D, "ART", self.tmp):
            rc, out, _ = quiet_main(["--check", "--variant", "s1f"])
        self.assertEqual(rc, 1)
        self.assertIn("meta template", out)

    def test_s1x_plan_binding_accepts_and_rejects(self):
        for variant in ("s1d", "s1e", "s1f", "s1g", "s1h", "s1i"):
            spec = D.VARIANTS[variant]
            plan_path = os.path.join(D.ART, spec["dir"], spec["plan"])
            self.assertEqual(
                D._plan_problems(None, read_bytes(plan_path), spec), [], variant)
            text = read_text(plan_path)
            self.assertIn("arg=u32:0 arg=u32:0", text)
            bad = text.replace("arg=u32:0 arg=u32:0", "arg=u64:1")
            bad = bad.replace("arg=tma:a:3:0:512,8,1",
                              "arg=tma:a:3:0:512,4,1")
            issues = D._plan_problems(None, bad.encode(), spec)
            self.assertTrue(any("plan text" in p for p in issues), issues)
            self.assertTrue(any("plan missing" in p for p in issues), issues)

    def test_s1x_meta_binding_and_tamper(self):
        for variant in ("s1d", "s1e", "s1f", "s1g", "s1h", "s1i"):
            spec = D.VARIANTS[variant]
            meta = read_json(os.path.join(D.ART, spec["dir"], "meta.json"))
            self.assertEqual(D._meta_problems(meta, spec), [], variant)
            tampered = json.loads(json.dumps(meta))
            tampered["semantics"] = "scalar broadcast"
            tampered["geometry"]["compared_output_rows"] = [0, 1, 2]
            tampered["compare"]["bytes"] = (
                4096 if variant == "s1i" else
                (2048 if variant in ("s1f", "s1g", "s1h") else 16384))
            tampered["plan"]["buffers"][0] = "inp 16384 zero"
            tampered["plan"]["args"][2] = "u64:1"
            tampered["abi"]["arg_bytes"] = "000302030403"
            issues = D._meta_problems(tampered, spec)
            joined = "\n".join(issues)
            self.assertIn("semantics", joined)
            self.assertIn("geometry.compared_output_rows", joined)
            self.assertIn("compare.bytes", joined)
            self.assertIn("plan.buffers", joined)
            self.assertIn("plan.args", joined)
            self.assertIn("abi.arg_bytes", joined)

    def test_s1x_run_requires_confirm(self):
        for variant in ("s1d", "s1e", "s1f", "s1g", "s1h", "s1i"):
            with no_adb():
                rc, out, err = quiet_main(
                    ["--run", "--variant", variant,
                     "--evidence-parent", self.tmp], timestamp=TS)
            self.assertEqual(rc, 3, variant + out + err)
            self.assertIn("--run requires --confirm-window", err)

    def test_s1x_run_refused_unregistered_guard_fail_no_adb(self):
        for variant in ("s1d", "s1e", "s1f", "s1g", "s1h", "s1i"):
            with patch_guard(False), no_adb():
                rc, out, err = quiet_main(
                    ["--run", "--confirm-window", "--variant", variant,
                     "--evidence-parent", self.tmp], timestamp=TS)
            self.assertEqual(rc, 1, variant + out + err)
            self.assertIn("REFUSED: --run not executed", out)
            self.assertIn("guard strict not PASS", out)
            self.assertFalse(os.path.exists(
                os.path.join(self.tmp, "evidence_%s_%s" % (variant, TS))))

    def test_s1x_frozen_table_not_extended(self):
        for variant in ("s1d", "s1e", "s1g", "s1h", "s1i"):
            spec = D.VARIANTS[variant]
            self.assertNotIn(spec["elf_sha"], D.FROZEN_DEVICE_FAILED_SHA256)
            self.assertNotIn(spec["plan_sha"], D.FROZEN_DEVICE_FAILED_SHA256)
        # S1f failed on device 2026-12-23 17:58 and is frozen (guard §9.57).
        self.assertIn(D.VARIANTS["s1f"]["elf_sha"],
                      D.FROZEN_DEVICE_FAILED_SHA256)
        self.assertIn(D.VARIANTS["s1f"]["plan_sha"],
                      D.FROZEN_DEVICE_FAILED_SHA256)
        for variant in ("s1", "k2", "k4", "s1b", "s1c_b", "s1c_c"):
            spec = D.VARIANTS[variant]
            self.assertIn(spec["elf_sha"], D.FROZEN_DEVICE_FAILED_SHA256)
            self.assertIn(spec["plan_sha"], D.FROZEN_DEVICE_FAILED_SHA256)

    def test_s1d_run_success_row0_compare(self):
        row0 = expected_bytes("s1d")
        self.assertEqual(len(row0), 2048)
        fake = FakeAdb(pull_bytes=row0 + b"\x5a" * (16384 - len(row0)))
        with patch_guard(True), no_frozen(), \
                mock.patch.object(D, "adb", fake):
            rc, out, err = quiet_main(
                ["--run", "--confirm-window", "--variant", "s1d",
                 "--evidence-parent", self.tmp], timestamp=TS)
        self.assertEqual(rc, 0, out + err)
        ev = os.path.join(self.tmp, "evidence_s1d_%s" % TS)
        self.assertEqual(fake.runner_calls, 1)
        self.assertEqual(fake.cleanup_calls, 1)
        self.assertEqual(len(fake.pushes), 4)
        spec = D.VARIANTS["s1d"]
        result = read_json(os.path.join(ev, "result.json"))
        self.assertTrue(result["ok"])
        self.assertTrue(result["match"])
        self.assertEqual(result["compare_bytes"], 2048)
        self.assertEqual(result["output_bytes"], 16384)
        self.assertEqual(result["out_bytes"], 16384)
        self.assertEqual(result["out_sha256"], spec["expected_sha"])
        self.assertNotEqual(result["out_full_sha256"], spec["expected_sha"])
        script = read_text(os.path.join(ev, "run_s1d.sh"))
        self.assertIn("--in-file a:gemm_static_s1d.input.bin", script)
        self.assertIn("--out-file c:out_s1d.bin", script)
        self.assertIn("--plan gemm_static_s1d.xkg", script)

    def test_s1g_run_success_full_compare(self):
        full = expected_bytes("s1g")
        self.assertEqual(len(full), 16384)
        fake = FakeAdb(pull_bytes=full)
        with patch_guard(True), no_frozen(), \
                mock.patch.object(D, "adb", fake):
            rc, out, err = quiet_main(
                ["--run", "--confirm-window", "--variant", "s1g",
                 "--evidence-parent", self.tmp], timestamp=TS)
        self.assertEqual(rc, 0, out + err)
        ev = os.path.join(self.tmp, "evidence_s1g_%s" % TS)
        result = read_json(os.path.join(ev, "result.json"))
        self.assertTrue(result["ok"])
        self.assertTrue(result["match"])
        self.assertEqual(result["compare_bytes"], 16384)
        self.assertEqual(result["out_sha256"], D.VARIANTS["s1g"]["expected_sha"])
        self.assertEqual(result["out_full_sha256"], D.VARIANTS["s1g"]["expected_sha"])

    def test_s1x_run_once_preflight_failure_raises(self):
        for variant in ("s1d", "s1e", "s1f", "s1g", "s1h", "s1i"):
            with patch_guard(False), no_adb():
                with self.assertRaises(RuntimeError):
                    D.run_once(variant, timestamp=TS,
                               evidence_parent=self.tmp)
            self.assertFalse(os.path.exists(
                os.path.join(self.tmp, "evidence_%s_%s" % (variant, TS))))

    def test_s1h_run_success_full_compare(self):
        full = expected_bytes("s1h")
        self.assertEqual(len(full), 16384)
        fake = FakeAdb(pull_bytes=full)
        with patch_guard(True), no_frozen(), \
                mock.patch.object(D, "adb", fake):
            rc, out, err = quiet_main(
                ["--run", "--confirm-window", "--variant", "s1h",
                 "--evidence-parent", self.tmp], timestamp=TS)
        self.assertEqual(rc, 0, out + err)
        ev = os.path.join(self.tmp, "evidence_s1h_%s" % TS)
        self.assertEqual(fake.runner_calls, 1)
        self.assertEqual(fake.cleanup_calls, 1)
        self.assertEqual(len(fake.pushes), 4)
        result = read_json(os.path.join(ev, "result.json"))
        self.assertTrue(result["ok"])
        self.assertTrue(result["match"])
        self.assertEqual(result["compare_bytes"], 16384)
        self.assertEqual(result["output_bytes"], 16384)
        self.assertEqual(result["out_sha256"], D.VARIANTS["s1h"]["expected_sha"])
        self.assertEqual(result["out_full_sha256"],
                         D.VARIANTS["s1h"]["expected_sha"])
        script = read_text(os.path.join(ev, "run_s1h.sh"))
        self.assertIn("--in-file a:gemm_static_s1h.input.bin", script)
        self.assertIn("--out-file c:out_s1h.bin", script)
        self.assertIn("--plan gemm_static_s1h.xkg", script)

    def test_s1i_run_success_full_compare(self):
        full = expected_bytes("s1i")
        self.assertEqual(len(full), 16384)
        fake = FakeAdb(pull_bytes=full)
        with patch_guard(True), no_frozen(), \
                mock.patch.object(D, "adb", fake):
            rc, out, err = quiet_main(
                ["--run", "--confirm-window", "--variant", "s1i",
                 "--evidence-parent", self.tmp], timestamp=TS)
        self.assertEqual(rc, 0, out + err)
        ev = os.path.join(self.tmp, "evidence_s1i_%s" % TS)
        self.assertEqual(fake.runner_calls, 1)
        self.assertEqual(fake.cleanup_calls, 1)
        self.assertEqual(len(fake.pushes), 4)
        result = read_json(os.path.join(ev, "result.json"))
        self.assertTrue(result["ok"])
        self.assertTrue(result["match"])
        self.assertEqual(result["compare_bytes"], 16384)
        self.assertEqual(result["output_bytes"], 16384)
        self.assertEqual(result["out_sha256"], D.VARIANTS["s1i"]["expected_sha"])
        self.assertEqual(result["out_full_sha256"],
                         D.VARIANTS["s1i"]["expected_sha"])
        script = read_text(os.path.join(ev, "run_s1i.sh"))
        self.assertIn("--in-file a:gemm_static_s1i.input.bin", script)
        self.assertIn("--out-file c:out_s1i.bin", script)
        self.assertIn("--plan gemm_static_s1i.xkg", script)
        self.assertIn("--elf-dir .", script)


if __name__ == "__main__":
    unittest.main(verbosity=2)
