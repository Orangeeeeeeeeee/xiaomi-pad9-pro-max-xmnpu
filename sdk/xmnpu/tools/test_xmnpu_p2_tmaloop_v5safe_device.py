#!/usr/bin/env python3
"""Offline unit tests for tools/xmnpu_p2_tmaloop_v5safe_device.py (chain1..chain8).

These tests NEVER touch a real device: ``adb`` is always replaced by a raising
stub or a deterministic FakeAdb.  Guard calls are stubbed except for one
read-only host-only test on the pinned chain1 artifacts.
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
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import xmnpu_p2_tmaloop_v5safe as S  # noqa: E402
import xmnpu_p2_tmaloop_v5safe_device as D  # noqa: E402


def read_bytes(path):
    with open(path, "rb") as f:
        return f.read()


def read_text(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def read_json(path):
    return json.loads(read_text(path))


EXPECTED_OUT = read_bytes(os.path.join(D.ART, D.CHAIN1["expected"]))
EXPECTED_OUT2 = read_bytes(os.path.join(D.ART, D.CHAIN2["expected"]))
EXPECTED_OUTS = {
    n: read_bytes(os.path.join(D.ART, D.VARIANTS["chain%d" % n]["expected"]))
    for n in range(1, 9)
}
REMOTE_TS = "20261223_150000"
REMOTE_DIR = D.remote_dir_for(REMOTE_TS)
REMOTE_DIR2 = D.remote_dir_for(REMOTE_TS, "chain2")
RUNNER_REMOTE_SHA = D.RUNNER_SHA256


def no_adb(*args, **kwargs):
    raise AssertionError("test attempted real adb: %r %r" % (args, kwargs))


def fake_preflight_report(variant="chain1"):
    return {
        "variant": variant,
        "pins": {},
        "guard": guard_pass(),
        "runner": {"repo_sha256": D.RUNNER_SHA256, "ok": True},
        "runner_command": D.runner_command_for(variant=variant),
        "remote_names": D.remote_names(variant),
    }


def guard_pass():
    return {
        "strict": True, "lax": False, "no_waiver": False, "ok": True,
        "elf": {
            "ok": True, "rc": 0,
            "summary": "== ELF x : PASS (strict=True errors=0 warnings=18 infos=1 waived=18) ==",
            "output": "",
        },
        "plan": {
            "ok": True, "rc": 0,
            "summary": "== PLAN x : PASS (strict=True errors=0 warnings=0 infos=0 waived=18) ==",
            "output": "",
        },
    }


def guard_fail():
    return {
        "strict": True, "lax": False, "no_waiver": False, "ok": False,
        "elf": {
            "ok": False, "rc": 1,
            "summary": "== ELF x : FAIL (strict=True errors=18 warnings=0 infos=1 waived=0) ==",
            "output": "",
        },
        "plan": {
            "ok": False, "rc": 1,
            "summary": "== PLAN x : FAIL (strict=True errors=18 warnings=0 infos=0 waived=0) ==",
            "output": "",
        },
    }


def health(boot=None, uptime="100.0 50.0\n", ident="uid=0(root) gid=0(root)\n"):
    return {
        "boot_id": boot or D.EXPECTED_BOOT_ID,
        "uptime": uptime,
        "id": ident,
    }


class FakeAdb:
    """Deterministic adb mock; records every invocation."""

    def __init__(
        self,
        *,
        health_seq=None,
        run_rc=0,
        run_out="RUNNER_RC=0\n",
        pull_bytes=None,
        pull_rc=0,
        mkdir_rc=0,
        push_rc=0,
        cleanup_rc=0,
        leave_residue=False,
        initial_remote_exists=False,
        devices_ok=True,
        runner_sha=None,
        runner_sha_rc=0,
    ):
        self.health_seq = list(health_seq) if health_seq else [
            health(uptime="100.0 50.0\n"),
            health(uptime="105.5 50.0\n"),
        ]
        self.run_rc = run_rc
        self.run_out = run_out
        self.pull_bytes = EXPECTED_OUT if pull_bytes is None else pull_bytes
        self.pull_rc = pull_rc
        self.mkdir_rc = mkdir_rc
        self.push_rc = push_rc
        self.cleanup_rc = cleanup_rc
        self.leave_residue = leave_residue
        self.remote_exists = bool(initial_remote_exists)
        self.devices_ok = devices_ok
        self.runner_sha = runner_sha
        self.runner_sha_rc = runner_sha_rc
        self.calls = []
        self.pushes = []
        self.pull_srcs = []
        self.pull_dsts = []
        self.run_calls = 0
        self.cleanup_calls = 0
        self.mkdir_calls = 0
        self._health_slot = 0
        self._slot = 0

    def __call__(self, *args, timeout=30):
        a = list(args)
        self.calls.append((a, timeout))
        if not a:
            return 1, ""
        if a[0] == "devices":
            self._slot = min(self._health_slot, len(self.health_seq) - 1)
            self._health_slot += 1
            if not self.devices_ok:
                return 1, "error: no devices/emulators found\n"
            return 0, "List of devices attached\n%s\tdevice\n" % D.DEVICE
        if a[0] == "push":
            self.pushes.append((a[1], a[2]))
            return self.push_rc, ""
        if a[0] == "pull":
            self.pull_srcs.append(a[1])
            self.pull_dsts.append(a[2])
            if self.pull_rc != 0:
                return self.pull_rc, "error: pull failed\n"
            with open(a[2], "wb") as f:
                f.write(self.pull_bytes)
            return 0, "1 file pulled.\n"
        if a[0] == "shell":
            cmd = a[1]
            h = self.health_seq[self._slot]
            if cmd == "cat /proc/sys/kernel/random/boot_id":
                return 0, h["boot_id"] + "\n"
            if cmd == "cat /proc/uptime":
                return 0, h["uptime"]
            if cmd == "su -c id":
                return 0, h["id"]
            if cmd.startswith("su -c 'sha256sum "):
                if self.runner_sha_rc != 0:
                    return self.runner_sha_rc, "sha256sum: error\n"
                sha = RUNNER_REMOTE_SHA if self.runner_sha is None else self.runner_sha
                return 0, "%s  %s\n" % (sha, D.RUNNER_REMOTE)
            if cmd.startswith('su -c "if [ -e '):
                return 0, ("REMOTE_PRESENT\n" if self.remote_exists else "REMOTE_ABSENT\n")
            if cmd.startswith("mkdir -p "):
                self.mkdir_calls += 1
                if self.mkdir_rc == 0:
                    self.remote_exists = True
                return self.mkdir_rc, ""
            if cmd.startswith('su -c "sh '):
                self.run_calls += 1
                return self.run_rc, self.run_out
            if cmd.startswith("rm -rf "):
                self.cleanup_calls += 1
                if self.cleanup_rc == 0 and not self.leave_residue:
                    self.remote_exists = False
                return self.cleanup_rc, ""
            return 1, "unexpected shell cmd: %r" % cmd
        return 1, "unexpected adb args: %r" % (a,)


def quiet_main(args, timestamp=None):
    out = io.StringIO()
    err = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = D.main(args, timestamp=timestamp)
    return rc, out.getvalue(), err.getvalue()


class GuardAndNamingTests(unittest.TestCase):
    def test_strict_summary_parser(self):
        ok, line = D._guard_summary_ok(
            0, "noise\n== ELF x : PASS (strict=True errors=0 warnings=0 infos=1 waived=0) ==\n"
        )
        self.assertTrue(ok)
        self.assertIn("PASS", line)
        cases = [
            (1, "== ELF x : PASS (strict=True errors=0) ==", False),
            (0, "== ELF x : FAIL (strict=True errors=0) ==", False),
            (0, "== ELF x : PASS (strict=True errors=1) ==", False),
            (0, "== ELF x : PASS (strict=False errors=0) ==", False),
            (0, "== ELF x : PASS (errors=0) ==", False),
            (0, "", False),
        ]
        for rc, out, want in cases:
            self.assertEqual(D._guard_summary_ok(rc, out)[0], want, (rc, out))

    def test_guard_summary_uses_verdict_line_not_waived_tail(self):
        ok_out = (
            "== ELF x : PASS (strict=True errors=0 warnings=18 infos=1 waived=18) ==\n"
            "  waived summary:\n"
            "    ISA_SYNC_UNVERIFIED x16: waived WARN\n"
            "    ISA_CTRL_UNVERIFIED x2: waived WARN\n"
        )
        ok, line = D._guard_summary_ok(0, ok_out)
        self.assertTrue(ok)
        self.assertIn(": PASS ", line)
        self.assertNotIn("waived summary", line)
        fail_out = (
            "== ELF x : FAIL (strict=True errors=18 warnings=0 infos=1 waived=0) ==\n"
            "  waived summary:\n"
            "    note: a line like : PASS strict=True errors=0\n"
        )
        ok, line = D._guard_summary_ok(0, fail_out)
        self.assertFalse(ok)
        self.assertIn(": FAIL ", line)

    def test_guard_strict_uses_strict_default_waiver_no_lax(self):
        calls = []

        def fake_run(cmd, timeout=30):
            calls.append((list(cmd), timeout))
            return 0, "== X : PASS (strict=True errors=0 warnings=0 infos=0 waived=0) ==\n"

        with mock.patch.object(D, "_run", side_effect=fake_run):
            g = D._guard_strict("a.elf", "/tmp/dir/a.xkg")
        self.assertTrue(g["ok"])
        self.assertTrue(g["strict"])
        self.assertFalse(g["lax"])
        self.assertFalse(g["no_waiver"])
        self.assertEqual(len(calls), 2)
        joined = " ".join(" ".join(c[0]) for c in calls)
        self.assertNotIn("--lax", joined)
        self.assertNotIn("--no-waiver", joined)
        self.assertIn(" elf --summary a.elf", joined)
        self.assertIn(" plan --summary --elf-root /tmp/dir /tmp/dir/a.xkg", joined)

    def test_remote_names_sha_and_runner_command_order(self):
        names = D.remote_names()
        self.assertIn("34c7a8f92a", names["elf"])
        self.assertIn("258069f47d6a", names["plan"])
        self.assertIn("77a270f6900e", names["input"])
        self.assertIn("9a406d169872", names["out"])
        self.assertIn("258069f47d6a", names["script"])
        for key in ("elf", "plan", "input", "out", "script"):
            self.assertNotIn("/", names[key], key)
        cmd = D.runner_command_for(names)
        self.assertIn("--in-file b0:chain1_77a270f6900e.input.bin", cmd)
        self.assertIn("--out-file b1:b1_9a406d169872.expected.bin", cmd)
        self.assertNotIn("--in-file a:", cmd)
        self.assertNotIn("--out-file c:", cmd)
        self.assertIn("--elf-dir .", cmd)
        self.assertIn("timeout 30", cmd)
        self.assertIn(D.RUNNER_REMOTE, cmd)
        # chain2: 2 nodes / 3 buffers b0..b2, output buffer b2, own plan/input pins
        names2 = D.remote_names("chain2")
        self.assertIn("34c7a8f92a", names2["elf"])
        self.assertIn("d93ea5d1070c", names2["plan"])
        self.assertIn("0f4a593b0a44", names2["input"])
        self.assertIn("a1faee8d45c7", names2["out"])
        self.assertTrue(names2["out"].startswith("b2_"), names2["out"])
        self.assertIn("d93ea5d1070c", names2["script"])
        for key in ("elf", "plan", "input", "out", "script"):
            self.assertNotIn("/", names2[key], key)
        cmd2 = D.runner_command_for(names2, variant="chain2")
        self.assertIn("--in-file b0:chain2_0f4a593b0a44.input.bin", cmd2)
        self.assertIn("--out-file b2:b2_a1faee8d45c7.expected.bin", cmd2)
        self.assertNotIn("--out-file b1:", cmd2)
        self.assertIn("timeout 30", cmd2)
        # chain3..chain8: per-variant plan/input/expected pins and bN output
        for n in range(3, 9):
            variant = "chain%d" % n
            cfg = D.VARIANTS[variant]
            names = D.remote_names(variant)
            self.assertIn("34c7a8f92a", names["elf"])
            self.assertIn(cfg["plan_sha"][:12], names["plan"])
            self.assertIn(cfg["input_sha"][:12], names["input"])
            self.assertIn(cfg["expected_sha"][:12], names["out"])
            self.assertEqual(
                names["out"], "b%d_%s.expected.bin" % (n, cfg["expected_sha"][:12]))
            self.assertIn(cfg["plan_sha"][:12], names["script"])
            self.assertEqual(names["plan"], "pl2a_v5safe_%s_%s.xkg"
                             % (variant, cfg["plan_sha"][:12]))
            for key in ("elf", "plan", "input", "out", "script"):
                self.assertNotIn("/", names[key], key)
            cmd = D.runner_command_for(names, variant=variant)
            self.assertIn("--in-file b0:%s_%s.input.bin"
                          % (variant, cfg["input_sha"][:12]), cmd)
            self.assertIn("--out-file b%d:%s" % (n, names["out"]), cmd)
            self.assertNotIn("--out-file b%d:" % (n - 1), cmd)
            self.assertIn("--elf-dir .", cmd)
            self.assertIn("timeout 30", cmd)
            self.assertIn(D.RUNNER_REMOTE, cmd)

    def test_remote_dir_under_allowed_base_and_sanitized(self):
        self.assertTrue(REMOTE_DIR.startswith(D.REMOTE_BASE + "/"))
        self.assertEqual(
            REMOTE_DIR,
            "/data/local/tmp/fsr4_npu/xmnpu/p2tmaloop_v5safe/"
            "chain1_258069f47d6a_" + REMOTE_TS,
        )
        self.assertIn("/p2tmaloop_v5safe/", REMOTE_DIR)
        self.assertEqual(
            REMOTE_DIR2,
            "/data/local/tmp/fsr4_npu/xmnpu/p2tmaloop_v5safe/"
            "chain2_d93ea5d1070c_" + REMOTE_TS,
        )
        for n in range(3, 9):
            cfg = D.VARIANTS["chain%d" % n]
            self.assertEqual(
                D.remote_dir_for(REMOTE_TS, "chain%d" % n),
                "/data/local/tmp/fsr4_npu/xmnpu/p2tmaloop_v5safe/"
                "chain%d_%s_%s" % (n, cfg["plan_sha"][:12], REMOTE_TS),
            )
        for bad_variant in ("chain0", "chain9", "static8", "loop8"):
            with self.assertRaises(ValueError):
                D.remote_dir_for(REMOTE_TS, bad_variant)
        for bad in ("", ".", "..", "../x", "a/b", "a b", "x;rm", "a\nb"):
            with self.assertRaises(ValueError, msg=repr(bad)):
                D.remote_dir_for(bad)

    def test_run_script_flock_timeout_and_no_loop8(self):
        script = D._writerun_script(REMOTE_DIR)
        self.assertIn("exec 0< /data/local/tmp/fsr4_npu/.devlock", script)
        self.assertIn("flock -x 0", script)
        self.assertIn("cd %s" % REMOTE_DIR, script)
        self.assertIn("export LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu", script)
        self.assertIn("timeout 30 " + D.RUNNER_REMOTE, script)
        self.assertIn("--in-file b0:chain1_77a270f6900e.input.bin", script)
        self.assertIn("--out-file b1:b1_9a406d169872.expected.bin", script)
        self.assertIn("RUNNER_RC=$rc", script)
        low = script.lower()
        self.assertNotIn("loop8", low)
        self.assertNotIn("d02", low)
        self.assertNotIn("count=", low)
        with self.assertRaises(ValueError):
            D._writerun_script("/data/local/tmp/fsr4_npu/other/x")
        script2 = D._writerun_script(REMOTE_DIR2, variant="chain2")
        self.assertIn("exec 0< /data/local/tmp/fsr4_npu/.devlock", script2)
        self.assertIn("flock -x 0", script2)
        self.assertIn("cd %s" % REMOTE_DIR2, script2)
        self.assertIn("--in-file b0:chain2_0f4a593b0a44.input.bin", script2)
        self.assertIn("--out-file b2:b2_a1faee8d45c7.expected.bin", script2)
        self.assertIn("RUNNER_RC=$rc", script2)
        low2 = script2.lower()
        self.assertNotIn("loop8", low2)
        self.assertNotIn("d02", low2)
        self.assertNotIn("d4c", low2)
        self.assertNotIn("count=", low2)


class PreflightTests(unittest.TestCase):
    def test_host_only_check_pass_never_touches_adb(self):
        with mock.patch.object(D, "adb", side_effect=no_adb):
            rc, out, err = quiet_main(["--check", "--variant", "chain1"])
        self.assertEqual(rc, 0, out + err)
        self.assertIn("LOCAL PREFLIGHT (chain1 single-window, host-only, NO adb): PASS", out)
        self.assertIn(D.CHAIN1["elf_sha"], out)
        self.assertIn(D.CHAIN1["plan_sha"], out)
        self.assertIn(D.CHAIN1["input_sha"], out)
        self.assertIn(D.CHAIN1["expected_sha"], out)
        self.assertIn("guard strict elf : PASS", out)
        self.assertIn("guard strict plan: PASS", out)
        self.assertIn("runner command", out)
        self.assertIn("SCRIPT_RESULT variant=chain1 mode=check ok=true", out)

    def test_refusal_flags_before_adb(self):
        with mock.patch.object(D, "adb", side_effect=no_adb):
            rc, out, err = quiet_main(["--run", "--variant", "chain1"])
            self.assertEqual(rc, 3)
            self.assertIn("--confirm-window", err)
            self.assertEqual(out, "")

            self.assertEqual(quiet_main(["--check", "--run", "--variant", "chain1"])[0], 2)
            for variant in ("chain9", "static8", "loop8", "chain0", "Chain2"):
                rc, out, err = quiet_main(["--run", "--confirm-window", "--variant", variant])
                self.assertEqual(rc, 4, variant)
                self.assertIn("only chain1..chain8 are supported", err)
                self.assertEqual(out, "")

    def test_guard_fail_refuses_check_with_waiting_no_adb(self):
        def fake_guard(elf_path, plan_path):
            return guard_fail()

        with mock.patch.object(D, "_guard_strict", side_effect=fake_guard), \
                mock.patch.object(D, "adb", side_effect=no_adb):
            rc, out, err = quiet_main(["--check", "--variant", "chain1"])
        self.assertEqual(rc, 1)
        self.assertIn("guard strict not PASS", out)
        self.assertIn("WAITING: guard strict PASS pending registration", out)
        self.assertIn("SCRIPT_RESULT variant=chain1 mode=check ok=false", out)

    def _copy_artifacts(self, td):
        for name in os.listdir(D.ART):
            src = os.path.join(D.ART, name)
            dst = os.path.join(td, name)
            if os.path.isfile(src):
                shutil.copy2(src, dst)
            elif os.path.isdir(src) and name != "evidence":
                shutil.copytree(src, dst)

    def test_pin_tamper_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            self._copy_artifacts(td)
            with mock.patch.object(D, "_guard_strict", return_value=guard_pass()):
                probs, rep = D.local_preflight(art_dir=td, check_safe_gen=False)
                self.assertEqual(probs, [], probs)
                self.assertTrue(rep["ok"])
                # ELF flip
                p = os.path.join(td, D.CHAIN1["elf"])
                b = bytearray(read_bytes(p))
                b[100] ^= 0xFF
                open(p, "wb").write(b)
                probs, rep = D.local_preflight(art_dir=td, check_safe_gen=False)
                self.assertTrue(any("chain1 ELF sha256 mismatch" in x for x in probs))
                self.assertFalse(rep["ok"])

    def test_plan_input_expected_tamper_rejected(self):
        for key, label, needle in [
            ("plan", "chain1 plan", "plan"),
            ("input", "chain1 input", "input"),
            ("expected", "chain1 expected", "expected"),
        ]:
            with tempfile.TemporaryDirectory() as td:
                self._copy_artifacts(td)
                with mock.patch.object(D, "_guard_strict", return_value=guard_pass()):
                    p = os.path.join(td, D.CHAIN1[key])
                    b = bytearray(read_bytes(p))
                    b[-1] ^= 0x01
                    open(p, "wb").write(b)
                    probs, rep = D.local_preflight(art_dir=td, check_safe_gen=False)
                self.assertTrue(any((label + " sha256 mismatch") in x for x in probs),
                                (key, probs))
                self.assertTrue(probs)
                if key == "plan":
                    self.assertFalse(rep["plan_ok"])
                if key in ("input", "expected"):
                    self.assertFalse(rep["cpu_ok"])

    def test_index_metadata_fix_required_and_node_args_complete(self):
        with tempfile.TemporaryDirectory() as td:
            self._copy_artifacts(td)
            idx_path = os.path.join(td, "index.json")
            idx = read_json(idx_path)
            self.assertEqual(idx["chains"]["1"]["node_args"], S.chain_node_args(1))
            self.assertEqual(len(idx["chains"]["1"]["node_args"][0]), 4)
            self.assertEqual(idx["chains"]["1"]["node_args_first"],
                             ["arg=tma:b0:3:0:512,8,1:512,8,1,1:512,8,1,1"])
            self.assertEqual(len(idx["chains"]["1"]["node_args_flat"]), 4)
            # Stale old metadata shape (only first TMA arg) must be rejected.
            idx["chains"]["1"]["node_args"] = [idx["chains"]["1"]["node_args_first"][0]]
            open(idx_path, "w", encoding="utf-8").write(json.dumps(idx, indent=2) + "\n")
            probs = []
            D._check_index_metadata(td, probs)
            self.assertTrue(any("node_args" in x for x in probs), probs)

    def test_preflight_guard_fail_blocks_run_without_adb(self):
        with mock.patch.object(D, "_guard_strict", return_value=guard_fail()), \
                mock.patch.object(D, "adb", side_effect=no_adb):
            rc, out, err = quiet_main(["--run", "--confirm-window", "--variant", "chain1"])
        self.assertEqual(rc, 1)
        self.assertIn("REFUSED: --run not executed because local preflight", out)
        self.assertIn("WAITING", out)

    def test_chain2_host_only_check_pass_never_touches_adb(self):
        with mock.patch.object(D, "adb", side_effect=no_adb):
            rc, out, err = quiet_main(["--check", "--variant", "chain2"])
        self.assertEqual(rc, 0, out + err)
        self.assertIn(
            "LOCAL PREFLIGHT (chain2 single-window, host-only, NO adb): PASS", out)
        self.assertIn(D.CHAIN2["elf_sha"], out)
        self.assertIn(D.CHAIN2["plan_sha"], out)
        self.assertIn(D.CHAIN2["input_sha"], out)
        self.assertIn(D.CHAIN2["expected_sha"], out)
        self.assertIn("guard strict elf : PASS", out)
        self.assertIn("guard strict plan: PASS", out)
        self.assertIn("chain2 plan", out)
        self.assertIn("--in-file b0:chain2_0f4a593b0a44.input.bin", out)
        self.assertIn("--out-file b2:b2_a1faee8d45c7.expected.bin", out)
        self.assertIn("pl2a_v5safe_chain2_d93ea5d1070c.xkg", out)
        self.assertIn("SCRIPT_RESULT variant=chain2 mode=check ok=true", out)
        self.assertNotIn("SCRIPT_RESULT variant=chain1", out)

    def test_chain2_pin_tamper_rejected(self):
        for key, label in (
            ("elf", "chain2 ELF"),
            ("plan", "chain2 plan"),
            ("input", "chain2 input"),
            ("expected", "chain2 expected"),
        ):
            with tempfile.TemporaryDirectory() as td, \
                    mock.patch.object(D, "_guard_strict", return_value=guard_pass()):
                self._copy_artifacts(td)
                probs, rep = D.local_preflight(art_dir=td, check_safe_gen=False,
                                               variant="chain2")
                self.assertEqual(probs, [], (key, probs))
                self.assertTrue(rep["ok"], key)
                self.assertEqual(rep["variant"], "chain2")
                p = os.path.join(td, D.CHAIN2[key])
                b = bytearray(read_bytes(p))
                b[-1] ^= 0x01
                open(p, "wb").write(b)
                probs, rep = D.local_preflight(art_dir=td, check_safe_gen=False,
                                               variant="chain2")
                self.assertTrue(any((label + " sha256 mismatch") in x for x in probs),
                                (key, probs))
                self.assertFalse(rep["ok"], key)

    def test_chain2_index_pin_tamper_rejected(self):
        with tempfile.TemporaryDirectory() as td, \
                mock.patch.object(D, "_guard_strict", return_value=guard_pass()):
            self._copy_artifacts(td)
            probs, rep = D.local_preflight(art_dir=td, check_safe_gen=False,
                                           variant="chain2")
            self.assertEqual(probs, [], probs)
            idx_path = os.path.join(td, "index.json")
            idx = read_json(idx_path)
            idx["chains"]["2"]["plan_sha256"] = "0" * 64
            with open(idx_path, "w", encoding="utf-8") as f:
                f.write(json.dumps(idx, indent=2) + "\n")
            probs, rep = D.local_preflight(art_dir=td, check_safe_gen=False,
                                           variant="chain2")
            self.assertTrue(any("chains.2.plan_sha256 pin mismatch" in x for x in probs),
                            probs)
            self.assertFalse(rep["ok"])

    def test_chain2_plan_structure_negatives(self):
        def mutate(mutator):
            with tempfile.TemporaryDirectory() as td, \
                    mock.patch.object(D, "_guard_strict", return_value=guard_pass()):
                self._copy_artifacts(td)
                p = os.path.join(td, D.CHAIN2["plan"])
                txt = read_text(p)
                new = mutator(txt)
                self.assertNotEqual(new, txt)
                with open(p, "w", encoding="utf-8") as f:
                    f.write(new)
                return D.local_preflight(art_dir=td, check_safe_gen=False,
                                         variant="chain2")

        def drop_node1(t):
            return "\n".join(ln for ln in t.splitlines()
                             if not ln.startswith("node n1 ")) + "\n"

        def wrong_deps(t):
            return t.replace(" deps=n0", " deps=n9")

        def drop_buffer2(t):
            return "\n".join(ln for ln in t.splitlines()
                             if ln != "buf b2 16384 zero") + "\n"

        def missing_arg(t):
            return t.replace(" arg=u32:0 arg=u32:0", " arg=u32:0", 1)

        def extra_u64_arg(t):
            return t.replace(" arg=u32:0 arg=u32:0",
                             " arg=u32:0 arg=u32:0 arg=u64:2", 1)

        def wrong_b2_mapping(t):
            return t.replace("arg=tma:b2:3:1:512,8,1:512,8,1,1:512,8,1,1",
                             "arg=tma:b0:3:1:512,8,1:512,8,1,1:512,8,1,1")

        expected = [
            (drop_node1, "node count 1 != 2"),
            (wrong_deps, "deps must be exactly deps=n0"),
            (drop_buffer2, "buffer count 2 != 3"),
            (missing_arg, "arg count 3 != 4"),
            (extra_u64_arg, "arg count 5 != 4"),
            (wrong_b2_mapping, "args not exact b1/b2 TMA"),
        ]
        for mutator, needle in expected:
            probs, rep = mutate(mutator)
            self.assertFalse(rep["plan_ok"], (mutator.__name__, probs))
            self.assertTrue(any(needle in p for p in probs),
                            (mutator.__name__, needle, probs))
            self.assertFalse(rep["ok"], mutator.__name__)
            # Plan mutation also breaks the pinned plan SHA.
            self.assertTrue(any("chain2 plan sha256 mismatch" in p for p in probs),
                            (mutator.__name__, probs))

    def test_chain2_index_node_args_complete(self):
        with tempfile.TemporaryDirectory() as td:
            self._copy_artifacts(td)
            idx_path = os.path.join(td, "index.json")
            idx = read_json(idx_path)
            ch = idx["chains"]["2"]
            self.assertEqual(ch["node_args"], S.chain_node_args(2))
            self.assertEqual(len(ch["node_args"]), 2)
            self.assertTrue(all(len(a) == 4 for a in ch["node_args"]))
            self.assertEqual(ch["buffers"], ["b0", "b1", "b2"])
            self.assertEqual(ch["deps_chain"], ["n0", "n1"])
            probs = []
            out = D._check_index_metadata(td, probs, "chain2")
            self.assertTrue(out["ok"], probs)
            ch["node_args"][1] = ch["node_args"][1][:3]
            with open(idx_path, "w", encoding="utf-8") as f:
                f.write(json.dumps(idx, indent=2) + "\n")
            probs = []
            out = D._check_index_metadata(td, probs, "chain2")
            self.assertFalse(out["ok"], probs)
            self.assertTrue(any("must have 4 args" in p for p in probs), probs)

    def test_chain3_to_8_host_only_check_pass_never_touches_adb(self):
        for n in range(3, 9):
            variant = "chain%d" % n
            cfg = D.VARIANTS[variant]
            with mock.patch.object(D, "adb", side_effect=no_adb):
                rc, out, err = quiet_main(["--check", "--variant", variant])
            self.assertEqual(rc, 0, (variant, out, err))
            self.assertIn(
                "LOCAL PREFLIGHT (%s single-window, host-only, NO adb): PASS"
                % variant, out)
            self.assertIn(cfg["elf_sha"], out)
            self.assertIn(cfg["plan_sha"], out)
            self.assertIn(cfg["input_sha"], out)
            self.assertIn(cfg["expected_sha"], out)
            self.assertIn("guard strict elf : PASS", out)
            self.assertIn("guard strict plan: PASS", out)
            self.assertIn("chain%d plan" % n, out)
            self.assertIn(
                "--in-file b0:chain%d_%s.input.bin"
                % (n, cfg["input_sha"][:12]), out)
            self.assertIn(
                "--out-file b%d:b%d_%s.expected.bin"
                % (n, n, cfg["expected_sha"][:12]), out)
            self.assertIn(
                "pl2a_v5safe_chain%d_%s.xkg" % (n, cfg["plan_sha"][:12]), out)
            self.assertIn(
                "SCRIPT_RESULT variant=%s mode=check ok=true" % variant, out)

    def test_chain3_to_8_pin_tamper_rejected(self):
        for n in range(3, 9):
            variant = "chain%d" % n
            cfg = D.VARIANTS[variant]
            for key, label in (
                ("elf", "%s ELF" % variant),
                ("plan", "%s plan" % variant),
                ("input", "%s input" % variant),
                ("expected", "%s expected" % variant),
            ):
                with tempfile.TemporaryDirectory() as td, \
                        mock.patch.object(D, "_guard_strict", return_value=guard_pass()):
                    self._copy_artifacts(td)
                    probs, rep = D.local_preflight(
                        art_dir=td, check_safe_gen=False, variant=variant)
                    self.assertEqual(probs, [], (variant, key, probs))
                    self.assertTrue(rep["ok"], (variant, key))
                    self.assertEqual(rep["variant"], variant)
                    p = os.path.join(td, cfg[key])
                    b = bytearray(read_bytes(p))
                    b[-1] ^= 0x01
                    open(p, "wb").write(b)
                    probs, rep = D.local_preflight(
                        art_dir=td, check_safe_gen=False, variant=variant)
                    self.assertTrue(
                        any((label + " sha256 mismatch") in x for x in probs),
                        (variant, key, probs))
                    self.assertFalse(rep["ok"], (variant, key))

    def test_chain3_to_8_index_pin_and_node_args_tamper_rejected(self):
        for n in range(3, 9):
            variant = "chain%d" % n
            with tempfile.TemporaryDirectory() as td, \
                    mock.patch.object(D, "_guard_strict", return_value=guard_pass()):
                self._copy_artifacts(td)
                probs, rep = D.local_preflight(
                    art_dir=td, check_safe_gen=False, variant=variant)
                self.assertEqual(probs, [], (variant, probs))
                self.assertEqual(
                    read_json(os.path.join(td, "index.json"))
                    ["chains"][str(n)]["node_args"],
                    S.chain_node_args(n))
                idx_path = os.path.join(td, "index.json")
                idx = read_json(idx_path)
                idx["chains"][str(n)]["plan_sha256"] = "0" * 64
                idx["chains"][str(n)]["node_args"][-1] = \
                    idx["chains"][str(n)]["node_args"][-1][:3]
                with open(idx_path, "w", encoding="utf-8") as f:
                    f.write(json.dumps(idx, indent=2) + "\n")
                probs, rep = D.local_preflight(
                    art_dir=td, check_safe_gen=False, variant=variant)
                self.assertTrue(
                    any("chains.%d.plan_sha256 pin mismatch" % n in x
                        for x in probs), (variant, probs))
                self.assertTrue(
                    any("chains.%d.node_args[%d] must have 4 args" % (n, n - 1) in x
                        for x in probs), (variant, probs))
                self.assertFalse(rep["ok"], variant)

    def test_chain3_to_8_plan_structure_negatives(self):
        for n in range(3, 9):
            variant = "chain%d" % n
            cfg = D.VARIANTS[variant]
            with open(os.path.join(D.ART, cfg["plan"]), encoding="utf-8") as f:
                base = f.read()

            def mutate(fn):
                with tempfile.TemporaryDirectory() as td, \
                        mock.patch.object(D, "_guard_strict", return_value=guard_pass()):
                    self._copy_artifacts(td)
                    p = os.path.join(td, cfg["plan"])
                    txt = read_text(p)
                    new = fn(txt)
                    self.assertNotEqual(new, txt, variant)
                    with open(p, "w", encoding="utf-8") as f:
                        f.write(new)
                    return D.local_preflight(
                        art_dir=td, check_safe_gen=False, variant=variant)

            def drop_last_node(t):
                return "\n".join(
                    ln for ln in t.splitlines()
                    if not ln.startswith("node n%d " % (n - 1))) + "\n"

            def wrong_deps(t):
                return t.replace(" deps=n%d" % (n - 2), " deps=n9")

            def drop_last_buffer(t):
                return "\n".join(
                    ln for ln in t.splitlines()
                    if ln != "buf b%d 16384 zero" % n) + "\n"

            def missing_arg(t):
                return t.replace(" arg=u32:0 arg=u32:0", " arg=u32:0", 1)

            def extra_u64_arg(t):
                return t.replace(" arg=u32:0 arg=u32:0",
                                 " arg=u32:0 arg=u32:0 arg=u64:2", 1)

            def wrong_output_mapping(t):
                return t.replace(
                    "arg=tma:b%d:3:1:%s" % (n, S.GEOM),
                    "arg=tma:b0:3:1:%s" % S.GEOM, 1)

            cases = [
                (drop_last_node, "node count %d != %d" % (n - 1, n)),
                (wrong_deps, "deps must be exactly deps=n%d" % (n - 2)),
                (drop_last_buffer, "buffer count %d != %d" % (n, n + 1)),
                (missing_arg, "arg count 3 != 4"),
                (extra_u64_arg, "arg count 5 != 4"),
                (wrong_output_mapping,
                 "args not exact b%d/b%d TMA" % (n - 1, n)),
            ]
            for fn, needle in cases:
                probs, rep = mutate(fn)
                self.assertFalse(rep["plan_ok"], (variant, fn.__name__, probs))
                self.assertTrue(any(needle in p for p in probs),
                                (variant, fn.__name__, needle, probs))
                self.assertFalse(rep["ok"], (variant, fn.__name__))
                self.assertTrue(
                    any((variant + " plan sha256 mismatch") in p for p in probs),
                    (variant, fn.__name__, probs))


class RunTests(unittest.TestCase):
    def _run(self, fake, *, timestamp=REMOTE_TS, preflight=None, td=None,
             variant="chain1"):
        own_td = td is None
        if own_td:
            td = tempfile.mkdtemp(prefix="v5safe_dev_test_")
            self.addCleanup(lambda: shutil.rmtree(td, ignore_errors=True))
        ev_parent = os.path.join(td, "ev")
        out_dir = os.path.join(td, "out")
        pf = preflight if preflight is not None else ([], fake_preflight_report())
        with mock.patch.object(D, "adb", fake):
            res = D.run_once(
                timestamp=timestamp,
                out_dir=out_dir,
                evidence_parent=ev_parent,
                preflight=pf,
                variant=variant,
            )
        return res

    def test_run_success_contract_and_evidence(self):
        fake = FakeAdb()
        td = tempfile.mkdtemp(prefix="v5safe_dev_test_")
        try:
            with mock.patch.object(D, "adb", fake):
                res = D.run_once(
                    timestamp=REMOTE_TS,
                    out_dir=os.path.join(td, "out"),
                    evidence_parent=os.path.join(td, "ev"),
                    preflight=([], fake_preflight_report()),
                )
            self.assertTrue(res["ok"], res.get("error"))
            self.assertTrue(res["started"])
            self.assertTrue(res["touched_device"])
            self.assertEqual(res["attempts"], 1)
            self.assertEqual(res["runner_rc"], 0)
            self.assertTrue(res["match"])
            self.assertEqual(res["out_sha256"], D.CHAIN1["expected_sha"])
            self.assertEqual(res["out_bytes"], 16384)
            self.assertTrue(res["cleanup_ok"])
            self.assertTrue(res["residue_after_absent"])
            self.assertEqual(res["remote_runner_sha256"], D.RUNNER_SHA256)
            self.assertEqual(res["remote_dir"], REMOTE_DIR)
            self.assertEqual(fake.run_calls, 1)
            self.assertEqual(fake.cleanup_calls, 1)
            self.assertEqual(fake.mkdir_calls, 1)
            self.assertEqual(len(fake.pushes), 4)
            names = D.remote_names()
            want_basenames = {names["elf"], names["plan"], names["input"], names["script"]}
            got_basenames = {os.path.basename(dst) for _, dst in fake.pushes}
            self.assertEqual(got_basenames, want_basenames)
            for local, dst in fake.pushes:
                self.assertTrue(os.path.isfile(local))
                self.assertTrue(dst.startswith(D.REMOTE_BASE + "/"))
                self.assertTrue(os.path.dirname(dst).startswith(D.REMOTE_BASE + "/"))
            self.assertTrue(fake.pull_srcs and fake.pull_srcs[0].endswith("/" + names["out"]))
            self.assertEqual(os.path.basename(fake.pull_srcs[0]), names["out"])
            self.assertEqual(os.path.basename(fake.pull_dsts[0]), "out.bin")
            # evidence set + contents
            ev = res["evidence_dir"]
            self.assertTrue(ev.endswith("/evidence_" + REMOTE_TS))
            self.assertEqual(
                set(os.listdir(ev)),
                {"result.json", "runner.txt", "out.bin", "run.sh",
                 "health_before.json", "health_after.json", "sha256sums.txt"},
            )
            self.assertEqual(read_bytes(os.path.join(ev, "out.bin")), EXPECTED_OUT)
            self.assertEqual(read_text(os.path.join(ev, "runner.txt")), "RUNNER_RC=0\n")
            script = read_text(os.path.join(ev, "run.sh"))
            self.assertIn("flock -x 0", script)
            self.assertIn("timeout 30", script)
            self.assertIn("--in-file b0:chain1_77a270f6900e.input.bin", script)
            self.assertIn("--out-file b1:b1_9a406d169872.expected.bin", script)
            hb = read_json(os.path.join(ev, "health_before.json"))
            ha = read_json(os.path.join(ev, "health_after.json"))
            self.assertTrue(hb["ok"])
            self.assertFalse(hb["remote_residue_present"])
            self.assertTrue(ha["ok"])
            self.assertTrue(ha["remote_residue_after_cleanup_absent"])
            sums = read_text(os.path.join(ev, "sha256sums.txt"))
            self.assertIn(D.CHAIN1["expected_sha"], sums)
            self.assertIn("out.bin", sums)
            self.assertIn(D.RUNNER_SHA256, sums)
            self.assertTrue(read_json(os.path.join(ev, "result.json"))["ok"])
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_single_run_no_retry_on_runner_failure(self):
        for run_rc, run_out, needle in [
            (1, "RUNNER_RC=1\n", "runner failed"),
            (124, "", "timeout"),
        ]:
            fake = FakeAdb(run_rc=run_rc, run_out=run_out)
            res = self._run(fake)
            self.assertFalse(res["ok"])
            self.assertTrue(res["started"])
            self.assertEqual(res["failed_at"], "runner")
            self.assertIn(needle, res["error"].lower())
            self.assertEqual(res["attempts"], 1)
            self.assertEqual(fake.run_calls, 1)
            self.assertEqual(fake.cleanup_calls, 1)
            self.assertTrue(res["cleanup_ok"])
            self.assertTrue(res["residue_after_absent"])
            self.assertFalse(os.path.isfile(os.path.join(res["evidence_dir"], "out.bin")))
            self.assertIn("RUNNER_RC", read_text(os.path.join(res["evidence_dir"], "runner.txt")) or "RUNNER_RC")

    def test_output_mismatch_stops_cleanup_and_records_evidence(self):
        bad = b"\x00" * len(EXPECTED_OUT)
        fake = FakeAdb(pull_bytes=bad)
        res = self._run(fake)
        self.assertFalse(res["ok"])
        self.assertFalse(res["match"])
        self.assertEqual(res["failed_at"], "compare")
        self.assertIn("output mismatch", res["error"])
        self.assertEqual(fake.run_calls, 1)
        self.assertEqual(fake.cleanup_calls, 1)
        self.assertTrue(res["cleanup_ok"])
        self.assertTrue(os.path.isfile(os.path.join(res["evidence_dir"], "out.bin")))
        self.assertNotEqual(res["out_sha256"], D.CHAIN1["expected_sha"])

    def test_health_change_after_run_stops_and_cleans(self):
        cases = [
            ("boot", [health(), health(boot="deadbeef-0000-0000-0000-000000000000")],
             "boot_id changed"),
            ("uptime", [health(uptime="100.0 50.0\n"), health(uptime="90.0 50.0\n")],
             "uptime not monotonic"),
            ("root", [health(), health(ident="uid=1000(shell) gid=1000(shell)\n")],
             "root"),
        ]
        for name, seq, needle in cases:
            fake = FakeAdb(health_seq=seq)
            res = self._run(fake)
            self.assertFalse(res["ok"], name)
            self.assertEqual(res["failed_at"], "health_after", name)
            self.assertIn("transition", res["error"].lower() + " " + res["error"].lower(), name)
            self.assertIn(needle, res["error"].lower(), name)
            self.assertEqual(fake.run_calls, 1, name)
            self.assertEqual(fake.cleanup_calls, 1, name)
            self.assertTrue(res["cleanup_ok"], name)

    def test_health_before_failure_touches_nothing(self):
        for kwargs in (
            {"devices_ok": False},
            {"health_seq": [health(boot="other-boot-id"), health()]},
            {"initial_remote_exists": True},
        ):
            fake = FakeAdb(**kwargs)
            res = self._run(fake)
            self.assertFalse(res["ok"], kwargs)
            self.assertEqual(res["failed_at"], "health_before", kwargs)
            self.assertFalse(res["touched_device"], kwargs)
            self.assertFalse(res["started"], kwargs)
            self.assertEqual(res["attempts"], 0, kwargs)
            self.assertEqual(fake.pushes, [], kwargs)
            self.assertEqual(fake.run_calls, 0, kwargs)
            self.assertEqual(fake.cleanup_calls, 0, kwargs)

    def test_runner_sha_mismatch_blocks_before_device_touch(self):
        for kwargs in (
            {"runner_sha": "0" * 64},
            {"runner_sha_rc": 1},
        ):
            fake = FakeAdb(**kwargs)
            res = self._run(fake)
            self.assertFalse(res["ok"], kwargs)
            self.assertEqual(res["failed_at"], "runner_check", kwargs)
            self.assertFalse(res["touched_device"], kwargs)
            self.assertEqual(fake.pushes, [], kwargs)
            self.assertEqual(fake.run_calls, 0, kwargs)
            self.assertEqual(fake.cleanup_calls, 0, kwargs)

    def test_cleanup_failure_fails_result(self):
        fake = FakeAdb(cleanup_rc=1)
        res = self._run(fake)
        self.assertFalse(res["ok"])
        self.assertFalse(res["cleanup_ok"])
        self.assertEqual(res["failed_at"], "cleanup")
        self.assertIn("cleanup", res["error"].lower())
        self.assertEqual(fake.cleanup_calls, 1)

    def test_cleanup_residue_left_fails_result(self):
        fake = FakeAdb(leave_residue=True)
        res = self._run(fake)
        self.assertFalse(res["ok"])
        self.assertFalse(res["cleanup_ok"])
        self.assertFalse(res["residue_after_absent"])
        self.assertEqual(res["failed_at"], "cleanup")

    def test_preflight_failure_in_run_once_touches_no_adb(self):
        td = tempfile.mkdtemp(prefix="v5safe_dev_test_")
        try:
            with mock.patch.object(D, "adb", side_effect=no_adb):
                res = D.run_once(
                    timestamp=REMOTE_TS,
                    out_dir=os.path.join(td, "out"),
                    evidence_parent=os.path.join(td, "ev"),
                    preflight=(["chain1 ELF sha256 mismatch"], {"pins": {}, "guard": guard_fail()}),
                )
            self.assertFalse(res["ok"])
            self.assertEqual(res["failed_at"], "preflight")
            self.assertFalse(res["touched_device"])
            self.assertEqual(res["attempts"], 0)
            self.assertTrue(os.path.isfile(os.path.join(res["evidence_dir"], "result.json")))
            self.assertFalse(os.path.isfile(os.path.join(res["evidence_dir"], "out.bin")))
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_main_run_success_prints_exact_summary(self):
        fake = FakeAdb()
        td = tempfile.mkdtemp(prefix="v5safe_dev_test_")
        try:
            with mock.patch.object(D, "local_preflight",
                                   return_value=([], fake_preflight_report())), \
                    mock.patch.object(D, "adb", fake):
                rc, out, err = quiet_main([
                    "--run", "--confirm-window", "--variant", "chain1",
                    "--out-dir", os.path.join(td, "out"),
                    "--evidence-parent", os.path.join(td, "ev"),
                ], timestamp=REMOTE_TS)
            self.assertEqual(rc, 0, out + err)
            self.assertIn("SINGLE-WINDOW PASS", out)
            self.assertIn("SCRIPT_RESULT variant=chain1 rc=0 match=True", out)
            self.assertIn(D.CHAIN1["expected_sha"], out)
            self.assertIn("cleanup_ok=True", out)
            self.assertEqual(fake.run_calls, 1)
            self.assertEqual(fake.cleanup_calls, 1)
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_main_run_failure_returns_2_no_retry(self):
        fake = FakeAdb(run_rc=1, run_out="RUNNER_RC=1\n")
        td = tempfile.mkdtemp(prefix="v5safe_dev_test_")
        try:
            with mock.patch.object(D, "local_preflight",
                                   return_value=([], fake_preflight_report())), \
                    mock.patch.object(D, "adb", fake):
                rc, out, err = quiet_main([
                    "--run", "--confirm-window", "--variant", "chain1",
                    "--out-dir", os.path.join(td, "out"),
                    "--evidence-parent", os.path.join(td, "ev"),
                ], timestamp=REMOTE_TS)
            self.assertEqual(rc, 2)
            self.assertIn("SINGLE-WINDOW FAIL", out)
            self.assertIn("SCRIPT_RESULT variant=chain1 rc=1 match=False", out)
            self.assertEqual(fake.run_calls, 1)
            self.assertEqual(fake.cleanup_calls, 1)
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_chain2_run_success_contract_and_evidence(self):
        fake = FakeAdb(pull_bytes=EXPECTED_OUT2)
        td = tempfile.mkdtemp(prefix="v5safe_dev_test_")
        try:
            with mock.patch.object(D, "adb", fake):
                res = D.run_once(
                    timestamp=REMOTE_TS,
                    out_dir=os.path.join(td, "out"),
                    evidence_parent=os.path.join(td, "ev"),
                    preflight=([], fake_preflight_report("chain2")),
                    variant="chain2",
                )
            self.assertTrue(res["ok"], res.get("error"))
            self.assertEqual(res["variant"], "chain2")
            self.assertEqual(res["attempts"], 1)
            self.assertEqual(res["runner_rc"], 0)
            self.assertTrue(res["match"])
            self.assertEqual(res["out_sha256"], D.CHAIN2["expected_sha"])
            self.assertEqual(res["expected_sha256"], D.CHAIN2["expected_sha"])
            self.assertEqual(res["out_bytes"], 16384)
            self.assertTrue(res["cleanup_ok"])
            self.assertTrue(res["residue_after_absent"])
            self.assertEqual(res["remote_runner_sha256"], D.RUNNER_SHA256)
            self.assertEqual(res["remote_dir"], REMOTE_DIR2)
            self.assertEqual(fake.run_calls, 1)
            self.assertEqual(fake.cleanup_calls, 1)
            self.assertEqual(fake.mkdir_calls, 1)
            self.assertEqual(len(fake.pushes), 4)
            names = D.remote_names("chain2")
            want_basenames = {names["elf"], names["plan"], names["input"], names["script"]}
            got_basenames = {os.path.basename(dst) for _, dst in fake.pushes}
            self.assertEqual(got_basenames, want_basenames)
            for local, dst in fake.pushes:
                self.assertTrue(os.path.isfile(local))
                self.assertTrue(dst.startswith(REMOTE_DIR2 + "/"))
            self.assertTrue(fake.pull_srcs and
                            fake.pull_srcs[0].endswith("/b2_a1faee8d45c7.expected.bin"))
            self.assertEqual(os.path.basename(fake.pull_dsts[0]), "out.bin")
            ev = res["evidence_dir"]
            self.assertTrue(ev.endswith("/evidence_" + REMOTE_TS))
            self.assertEqual(
                set(os.listdir(ev)),
                {"result.json", "runner.txt", "out.bin", "run.sh",
                 "health_before.json", "health_after.json", "sha256sums.txt"},
            )
            self.assertEqual(read_bytes(os.path.join(ev, "out.bin")), EXPECTED_OUT2)
            script = read_text(os.path.join(ev, "run.sh"))
            self.assertIn("flock -x 0", script)
            self.assertIn("timeout 30", script)
            self.assertIn("cd %s" % REMOTE_DIR2, script)
            self.assertIn("--in-file b0:chain2_0f4a593b0a44.input.bin", script)
            self.assertIn("--out-file b2:b2_a1faee8d45c7.expected.bin", script)
            low = script.lower()
            for bad in ("loop8", "d02", "d4c", "count="):
                self.assertNotIn(bad, low)
            sums = read_text(os.path.join(ev, "sha256sums.txt"))
            self.assertIn(D.CHAIN2["expected_sha"], sums)
            self.assertIn("chain2", sums)
            self.assertIn(D.RUNNER_SHA256, sums)
            self.assertEqual(read_json(os.path.join(ev, "result.json"))["variant"], "chain2")
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_chain2_single_run_no_retry_on_runner_failure(self):
        for run_rc, run_out, needle in [
            (1, "RUNNER_RC=1\n", "runner failed"),
            (124, "", "timeout"),
        ]:
            fake = FakeAdb(run_rc=run_rc, run_out=run_out, pull_bytes=EXPECTED_OUT2)
            res = self._run(fake, variant="chain2")
            self.assertFalse(res["ok"])
            self.assertEqual(res["variant"], "chain2")
            self.assertTrue(res["started"])
            self.assertEqual(res["failed_at"], "runner")
            self.assertIn(needle, res["error"].lower())
            self.assertEqual(res["attempts"], 1)
            self.assertEqual(fake.run_calls, 1)
            self.assertEqual(fake.cleanup_calls, 1)
            self.assertTrue(res["cleanup_ok"])
            self.assertTrue(res["residue_after_absent"])
            self.assertFalse(os.path.isfile(os.path.join(res["evidence_dir"], "out.bin")))

    def test_chain2_output_mismatch_stops_cleanup_and_records_evidence(self):
        fake = FakeAdb(pull_bytes=EXPECTED_OUT)  # chain1 output is wrong for chain2
        res = self._run(fake, variant="chain2")
        self.assertFalse(res["ok"])
        self.assertEqual(res["variant"], "chain2")
        self.assertFalse(res["match"])
        self.assertEqual(res["failed_at"], "compare")
        self.assertIn("output mismatch", res["error"])
        self.assertEqual(fake.run_calls, 1)
        self.assertEqual(fake.cleanup_calls, 1)
        self.assertTrue(res["cleanup_ok"])
        self.assertTrue(res["residue_after_absent"])
        self.assertTrue(os.path.isfile(os.path.join(res["evidence_dir"], "out.bin")))
        self.assertNotEqual(res["out_sha256"], D.CHAIN2["expected_sha"])

    def test_chain2_health_change_stops_and_cleans(self):
        fake = FakeAdb(
            pull_bytes=EXPECTED_OUT2,
            health_seq=[health(uptime="100.0 50.0\n"),
                        health(boot="deadbeef-0000-0000-0000-000000000000",
                               uptime="105.0 50.0\n")],
        )
        res = self._run(fake, variant="chain2")
        self.assertFalse(res["ok"])
        self.assertEqual(res["failed_at"], "health_after")
        self.assertIn("boot_id changed", res["error"].lower())
        self.assertEqual(fake.run_calls, 1)
        self.assertEqual(fake.cleanup_calls, 1)
        self.assertTrue(res["cleanup_ok"])
        self.assertTrue(res["residue_after_absent"])

    def test_main_run_success_chain2_prints_exact_summary(self):
        fake = FakeAdb(pull_bytes=EXPECTED_OUT2)
        td = tempfile.mkdtemp(prefix="v5safe_dev_test_")
        try:
            with mock.patch.object(
                    D, "local_preflight",
                    return_value=([], fake_preflight_report("chain2"))), \
                    mock.patch.object(D, "adb", fake):
                rc, out, err = quiet_main([
                    "--run", "--confirm-window", "--variant", "chain2",
                    "--out-dir", os.path.join(td, "out"),
                    "--evidence-parent", os.path.join(td, "ev"),
                ], timestamp=REMOTE_TS)
            self.assertEqual(rc, 0, out + err)
            self.assertIn("SINGLE-WINDOW chain2 RUN", out)
            self.assertIn("SINGLE-WINDOW PASS", out)
            self.assertIn("SCRIPT_RESULT variant=chain2 rc=0 match=True", out)
            self.assertIn(D.CHAIN2["expected_sha"], out)
            self.assertIn("cleanup_ok=True", out)
            self.assertEqual(fake.run_calls, 1)
            self.assertEqual(fake.cleanup_calls, 1)
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_chain3_to_8_run_success_contract_and_evidence(self):
        for n in range(3, 9):
            variant = "chain%d" % n
            cfg = D.VARIANTS[variant]
            expected = EXPECTED_OUTS[n]
            fake = FakeAdb(pull_bytes=expected)
            td = tempfile.mkdtemp(prefix="v5safe_dev_test_")
            try:
                with mock.patch.object(D, "adb", fake):
                    res = D.run_once(
                        timestamp=REMOTE_TS,
                        out_dir=os.path.join(td, "out"),
                        evidence_parent=os.path.join(td, "ev"),
                        preflight=([], fake_preflight_report(variant)),
                        variant=variant,
                    )
                self.assertTrue(res["ok"], (variant, res.get("error")))
                self.assertEqual(res["variant"], variant)
                self.assertEqual(res["attempts"], 1)
                self.assertEqual(res["runner_rc"], 0)
                self.assertTrue(res["match"])
                self.assertEqual(res["out_sha256"], cfg["expected_sha"])
                self.assertEqual(res["expected_sha256"], cfg["expected_sha"])
                self.assertEqual(res["out_bytes"], 16384)
                self.assertTrue(res["cleanup_ok"])
                self.assertTrue(res["residue_after_absent"])
                self.assertEqual(res["remote_runner_sha256"], D.RUNNER_SHA256)
                self.assertEqual(
                    res["remote_dir"],
                    "%s/%s_%s_%s" % (D.REMOTE_BASE, variant,
                                     cfg["plan_sha"][:12], REMOTE_TS))
                self.assertEqual(fake.run_calls, 1)
                self.assertEqual(fake.cleanup_calls, 1)
                self.assertEqual(fake.mkdir_calls, 1)
                self.assertEqual(len(fake.pushes), 4)
                names = D.remote_names(variant)
                want_basenames = {names["elf"], names["plan"],
                                  names["input"], names["script"]}
                got_basenames = {os.path.basename(dst) for _, dst in fake.pushes}
                self.assertEqual(got_basenames, want_basenames, variant)
                for local, dst in fake.pushes:
                    self.assertTrue(os.path.isfile(local))
                    self.assertTrue(dst.startswith(res["remote_dir"] + "/"))
                self.assertTrue(
                    fake.pull_srcs and
                    fake.pull_srcs[0].endswith("/" + names["out"]),
                    (variant, fake.pull_srcs, names["out"]))
                self.assertEqual(names["out"],
                                 "b%d_%s.expected.bin"
                                 % (n, cfg["expected_sha"][:12]))
                self.assertEqual(os.path.basename(fake.pull_dsts[0]), "out.bin")
                ev = res["evidence_dir"]
                self.assertTrue(ev.endswith("/evidence_" + REMOTE_TS))
                self.assertEqual(
                    set(os.listdir(ev)),
                    {"result.json", "runner.txt", "out.bin", "run.sh",
                     "health_before.json", "health_after.json", "sha256sums.txt"},
                )
                self.assertEqual(read_bytes(os.path.join(ev, "out.bin")), expected)
                script = read_text(os.path.join(ev, "run.sh"))
                self.assertIn("flock -x 0", script)
                self.assertIn("timeout 30", script)
                self.assertIn("cd %s" % res["remote_dir"], script)
                self.assertIn(
                    "--in-file b0:chain%d_%s.input.bin"
                    % (n, cfg["input_sha"][:12]), script)
                self.assertIn(
                    "--out-file b%d:%s" % (n, names["out"]), script)
                low = script.lower()
                for bad in ("loop8", "d02", "d4c", "count="):
                    self.assertNotIn(bad, low)
                sums = read_text(os.path.join(ev, "sha256sums.txt"))
                self.assertIn(cfg["expected_sha"], sums)
                self.assertIn(variant, sums)
                self.assertIn(D.RUNNER_SHA256, sums)
                self.assertEqual(
                    read_json(os.path.join(ev, "result.json"))["variant"], variant)
            finally:
                shutil.rmtree(td, ignore_errors=True)

    def test_chain3_to_8_single_run_no_retry_on_runner_failure(self):
        for n in range(3, 9):
            variant = "chain%d" % n
            fake = FakeAdb(run_rc=1, run_out="RUNNER_RC=1\n",
                           pull_bytes=EXPECTED_OUTS[n])
            res = self._run(
                fake, variant=variant,
                preflight=([], fake_preflight_report(variant)))
            self.assertFalse(res["ok"], variant)
            self.assertEqual(res["variant"], variant)
            self.assertTrue(res["started"])
            self.assertEqual(res["failed_at"], "runner")
            self.assertIn("runner failed", res["error"].lower())
            self.assertEqual(res["attempts"], 1)
            self.assertEqual(fake.run_calls, 1)
            self.assertEqual(fake.cleanup_calls, 1)
            self.assertTrue(res["cleanup_ok"])
            self.assertTrue(res["residue_after_absent"])
            self.assertFalse(
                os.path.isfile(os.path.join(res["evidence_dir"], "out.bin")))


if __name__ == "__main__":
    unittest.main(verbosity=2)
