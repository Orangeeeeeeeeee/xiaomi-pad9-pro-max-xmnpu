#!/usr/bin/env python3
"""Offline unit tests for tools/xmnpu_p2_tmaloop_v5_device.py.

These tests NEVER touch a real device: `adb` is always replaced by a raising
stub or a deterministic FakeAdb.  `xmnpu_guard.py` strict calls are either
stubbed or (in one read-only test) run host-only on the pinned artifacts.
"""
from __future__ import annotations

import contextlib
import copy
import io
import json
import os
import shutil
import struct
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import xmnpu_p2_tmaloop_v5 as V5  # noqa: E402
import xmnpu_p2_tmaloop_v5_device as D  # noqa: E402


def read_bytes(path):
    with open(path, "rb") as f:
        return f.read()


def read_text(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def read_json(path):
    return json.loads(read_text(path))


EXPECTED_OUT = read_bytes(os.path.join(D.ART, D.STATIC8["expected"]))
REMOTE_TS = "20261223_120000"
REMOTE_DIR = "/data/local/tmp/fsr4_npu/xmnpu/p2tmaloop_v5_" + REMOTE_TS


def no_adb(*args, **kwargs):
    raise AssertionError("test attempted real adb: %r %r" % (args, kwargs))


def guard_pass():
    return {
        "strict": True, "lax": False, "no_waiver": False, "ok": True,
        "elf": {
            "ok": True, "rc": 0,
            "summary": "== ELF x : PASS (strict=True errors=0 warnings=0 infos=1 waived=0) ==",
            "output": "",
        },
        "plan": {
            "ok": True, "rc": 0,
            "summary": "== PLAN x : PASS (strict=True errors=0 warnings=0 infos=0 waived=0) ==",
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
        devices_ok=True,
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
        self.devices_ok = devices_ok
        self.calls = []
        self.pushes = []
        self.pull_dsts = []
        self.run_calls = 0
        self.cleanup_calls = 0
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
            if cmd.startswith("mkdir -p "):
                return self.mkdir_rc, ""
            if cmd.startswith('su -c "sh '):
                self.run_calls += 1
                return self.run_rc, self.run_out
            if cmd.startswith("rm -rf "):
                self.cleanup_calls += 1
                return self.cleanup_rc, ""
            return 1, "unexpected shell cmd: %r" % cmd
        return 1, "unexpected adb args: %r" % (a,)


def quiet_main(args, timestamp=None):
    out = io.StringIO()
    err = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = D.main(args, timestamp=timestamp)
    return rc, out.getvalue(), err.getvalue()


class GuardTests(unittest.TestCase):
    def test_strict_summary_parser(self):
        ok, last = D._guard_summary_ok(
            0, "noise\n== ELF x : PASS (strict=True errors=0 warnings=0 infos=1 waived=0) ==\n"
        )
        self.assertTrue(ok)
        self.assertIn("PASS", last)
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

    def test_multiline_summary_uses_verdict_header_line(self):
        # Current guard --summary prints the verdict first, then a multi-line
        # "waived summary:" block whose content lines mention neither PASS nor
        # a strict= policy marker.  The verdict must come from the header.
        ok_out = (
            "== ELF x : PASS (strict=True errors=0 warnings=18 infos=1 waived=18) ==\n"
            "  waived summary:\n"
            "    ISA_SYNC_UNVERIFIED x16: baseline ELF reviewed; waived WARN\n"
            "    ISA_CTRL_UNVERIFIED x2: baseline ELF reviewed; waived WARN\n"
        )
        ok, line = D._guard_summary_ok(0, ok_out)
        self.assertTrue(ok)
        self.assertIn(": PASS ", line)
        self.assertNotIn("waived summary", line)
        # A later informational line must not override a FAIL header either.
        fail_out = (
            "== ELF x : FAIL (strict=True errors=18 warnings=0 infos=1 waived=0) ==\n"
            "  waived summary:\n"
            "    note: some line would look like : PASS strict=True errors=0\n"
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

    def test_real_guard_output_is_parsed(self):
        # Host-only: runs xmnpu_guard.py on the pinned static8 ELF/plan; no adb.
        problems, report = D.local_preflight()
        self.assertIn("guard", report)
        self.assertIn("elf", report["guard"])
        self.assertIn("plan", report["guard"])
        self.assertIsInstance(report["guard"]["ok"], bool)
        # Regardless of registration state, no non-guard problem may exist.
        non_guard = [p for p in problems if not p.startswith("guard strict")]
        self.assertEqual(non_guard, [])
        if report["guard"]["ok"]:
            self.assertEqual(problems, [])
        else:
            self.assertTrue(any(p.startswith("guard strict") for p in problems))


class PreflightTests(unittest.TestCase):
    def test_pins_and_structure_pass_with_guard_stub(self):
        with mock.patch.object(D, "_guard_strict", return_value=guard_pass()):
            problems, report = D.local_preflight()
        self.assertEqual(problems, [])
        self.assertTrue(report["ok"])
        self.assertTrue(report["plan_ok"])
        self.assertTrue(report["meta_ok"])
        self.assertTrue(report["index_ok"])
        self.assertTrue(report["elf_ok"])
        self.assertTrue(report["cpu_ok"])
        for label in ("static8 ELF", "static8 plan", "static8 input", "static8 expected"):
            self.assertEqual(report["pins"][label]["got"], report["pins"][label]["want"])

    def test_sha_pin_mismatch_fails_check(self):
        for field, label in (
            ("elf_sha", "static8 ELF"),
            ("plan_sha", "static8 plan"),
            ("input_sha", "static8 input"),
            ("expected_sha", "static8 expected"),
        ):
            with self.subTest(field=field):
                old = D.STATIC8[field]
                try:
                    D.STATIC8[field] = "0" * 64
                    with mock.patch.object(D, "_guard_strict", return_value=guard_pass()), \
                         mock.patch.object(D, "adb", side_effect=no_adb):
                        rc, out, err = quiet_main(["--check"])
                finally:
                    D.STATIC8[field] = old
                self.assertEqual(rc, 1)
                self.assertIn("mismatch", out)
                self.assertIn(label, out)
                self.assertIn("CHECK FAIL", out)
                self.assertIn("no adb", out)

    def test_meta_entry_validation_detects_template_and_pin_tamper(self):
        meta = read_json(os.path.join(D.ART, "meta_static8.json"))
        probs = []
        D._check_meta_entry(meta, "meta", probs)
        self.assertEqual(probs, [])
        for mutate in (
            lambda m: m.__setitem__("template", "evil"),
            lambda m: m.__setitem__("kernel", "OtherKernel"),
            lambda m: m.__setitem__("sha256", "0" * 64),
            lambda m: m.__setitem__("plan_sha256", "0" * 64),
            lambda m: m["guard_contract"].__setitem__("template", "evil"),
            lambda m: m.__setitem__("offline_only", True),
        ):
            m = copy.deepcopy(meta)
            mutate(m)
            probs = []
            D._check_meta_entry(m, "meta", probs)
            self.assertTrue(probs, "mutation not detected")

    def test_elf_audit_failure_detected(self):
        # Corrupt a copy of the ELF in a temp artifact dir and run preflight.
        with tempfile.TemporaryDirectory() as td:
            for name in os.listdir(D.ART):
                p = os.path.join(D.ART, name)
                if os.path.isfile(p):
                    shutil.copy2(p, os.path.join(td, name))
            elf = os.path.join(td, D.STATIC8["elf"])
            raw = bytearray(read_bytes(elf))
            w35 = V5.build_static8_words()[35]
            needle = struct.pack("<Q", w35)
            off = raw.find(needle)
            assert off >= 0 and raw.count(needle) == 1
            raw[off:off + 8] = struct.pack("<Q", w35 ^ 1)
            with open(elf, "wb") as f:
                f.write(raw)
            # Adjust pin to the corrupted bytes so the audit (not only pin) fails.
            bad_sha = D._sha256_file(elf)
            with mock.patch.object(D, "ART", td), \
                 mock.patch.dict(D.STATIC8, {"elf_sha": bad_sha}), \
                 mock.patch.object(D, "_guard_strict", return_value=guard_pass()):
                problems, report = D.local_preflight()
            self.assertFalse(report["elf_ok"])
            self.assertTrue(any("ELF" in p for p in problems))


class MainGateTests(unittest.TestCase):
    def test_check_ok_and_no_adb_when_guard_passes(self):
        with mock.patch.object(D, "_guard_strict", return_value=guard_pass()), \
             mock.patch.object(D, "adb", side_effect=no_adb):
            rc, out, err = quiet_main(["--check"])
        self.assertEqual(rc, 0)
        self.assertIn("LOCAL PREFLIGHT (static8, host-only, no adb): PASS", out)
        self.assertIn("guard strict elf : PASS", out)
        self.assertIn("--check OK", out)

    def test_default_check_without_flag(self):
        with mock.patch.object(D, "_guard_strict", return_value=guard_pass()), \
             mock.patch.object(D, "adb", side_effect=no_adb):
            rc, out, err = quiet_main([])
        self.assertEqual(rc, 0)
        self.assertIn("--check OK", out)

    def test_check_fails_waiting_when_guard_strict_fails(self):
        with mock.patch.object(D, "_guard_strict", return_value=guard_fail()), \
             mock.patch.object(D, "adb", side_effect=no_adb):
            rc, out, err = quiet_main(["--check"])
        self.assertEqual(rc, 1)
        self.assertIn("CHECK FAIL", out)
        self.assertIn("WAITING", out)
        self.assertIn("guard strict PASS pending lead", out)
        self.assertIn("guard strict elf : FAIL", out)
        self.assertIn("guard strict plan: FAIL", out)

    def test_run_requires_confirm_window(self):
        with mock.patch.object(D, "_guard_strict", return_value=guard_pass()), \
             mock.patch.object(D, "adb", side_effect=no_adb):
            rc, out, err = quiet_main(["--run"], timestamp=REMOTE_TS)
        self.assertEqual(rc, 3)
        self.assertIn("--confirm-window", err)
        self.assertIn("REFUSED", err)
        self.assertEqual(out, "")

    def test_run_refused_when_guard_not_pass(self):
        with mock.patch.object(D, "_guard_strict", return_value=guard_fail()), \
             mock.patch.object(D, "adb", side_effect=no_adb):
            rc, out, err = quiet_main(["--run", "--confirm-window"], timestamp=REMOTE_TS)
        self.assertEqual(rc, 1)
        self.assertIn("REFUSED: --run not executed", out)
        self.assertIn("WAITING", out)
        self.assertIn("no adb touched", out)

    def test_loop8_and_other_variants_always_refused(self):
        for variant in ("loop8", "LOOP8", "static8_loop", "all", ""):
            for args in (
                ["--variant", variant, "--check"],
                ["--variant", variant, "--run", "--confirm-window"],
                ["--variant", variant, "--run"],
            ):
                with self.subTest(variant=variant, args=args):
                    with mock.patch.object(D, "_guard_strict", return_value=guard_pass()), \
                         mock.patch.object(D, "adb", side_effect=no_adb):
                        rc, out, err = quiet_main(args, timestamp=REMOTE_TS)
                    self.assertEqual(rc, 4)
                    self.assertIn("REFUSED", err)
                    self.assertIn("loop8", err.lower())
                    self.assertEqual(out, "")

    def test_both_check_and_run_refused(self):
        with mock.patch.object(D, "adb", side_effect=no_adb):
            rc, out, err = quiet_main(["--check", "--run", "--confirm-window"])
        self.assertEqual(rc, 2)
        self.assertIn("REFUSED", err)

    def test_run_once_preflight_failure_refuses_before_adb(self):
        with tempfile.TemporaryDirectory() as td:
            ev_parent = os.path.join(td, "ev")
            out_dir = os.path.join(td, "out")
            with mock.patch.object(D, "_guard_strict", return_value=guard_fail()), \
                 mock.patch.object(D, "adb", side_effect=no_adb):
                res = D.run_once(
                    timestamp=REMOTE_TS, out_dir=out_dir, evidence_parent=ev_parent
                )
            self.assertFalse(res["ok"])
            self.assertFalse(res["started"])
            self.assertEqual(res["attempts"], 0)
            self.assertEqual(res["failed_at"], "preflight")
            self.assertFalse(res["touched_device"])
            self.assertTrue(os.path.isfile(
                os.path.join(ev_parent, "evidence_" + REMOTE_TS, "result.json")))
            self.assertFalse(os.path.exists(
                os.path.join(ev_parent, "evidence_" + REMOTE_TS, "health_before.json")))
            self.assertFalse(os.path.exists(
                os.path.join(ev_parent, "evidence_" + REMOTE_TS, "runner.txt")))


class RunTests(unittest.TestCase):
    def _run_main(self, fake, guard="pass", ts=REMOTE_TS):
        td = tempfile.mkdtemp(prefix="v5dev_")
        self.addCleanup(shutil.rmtree, td, True)
        ev_parent = os.path.join(td, "ev")
        out_dir = os.path.join(td, "out")
        g = guard_pass() if guard == "pass" else guard_fail()
        with mock.patch.object(D, "_guard_strict", return_value=g), \
             mock.patch.object(D, "adb", side_effect=fake):
            rc, out, err = quiet_main(
                ["--run", "--confirm-window", "--out-dir", out_dir,
                 "--evidence-parent", ev_parent],
                timestamp=ts,
            )
        return rc, out, err, os.path.join(ev_parent, "evidence_" + ts), td

    def _read_json(self, path):
        return read_json(path)

    def test_run_success_full_contract(self):
        fake = FakeAdb()
        rc, out, err, ev, td = self._run_main(fake)
        self.assertEqual(rc, 0, out + err)
        self.assertIn("SINGLE-WINDOW PASS", out)

        # --- command sequence and isolation ---
        cmds = [c[0] for c in fake.calls]
        self.assertEqual(cmds[0], ["devices"])
        self.assertIn(["shell", "mkdir -p " + REMOTE_DIR], cmds)
        self.assertIn(
            ["shell", 'su -c "sh %s/run_static8.sh"' % REMOTE_DIR], cmds
        )
        self.assertEqual(fake.run_calls, 1)
        self.assertEqual(fake.cleanup_calls, 1)
        self.assertIn(["shell", "rm -rf " + REMOTE_DIR], cmds)
        self.assertLess(
            cmds.index(["shell", "mkdir -p " + REMOTE_DIR]),
            cmds.index(["shell", 'su -c "sh %s/run_static8.sh"' % REMOTE_DIR]),
        )
        self.assertLess(
            cmds.index(["shell", 'su -c "sh %s/run_static8.sh"' % REMOTE_DIR]),
            cmds.index(["shell", "rm -rf " + REMOTE_DIR]),
        )
        for a, _t in fake.calls:
            self.assertNotIn("loop8", " ".join(a).lower())
        push_dsts = [dst for _src, dst in fake.pushes]
        self.assertEqual(
            push_dsts,
            [
                REMOTE_DIR + "/" + D.STATIC8["elf"],
                REMOTE_DIR + "/" + D.STATIC8["plan"],
                REMOTE_DIR + "/" + D.STATIC8["input"],
                REMOTE_DIR + "/" + D.STATIC8["remote_script"],
            ],
        )
        self.assertEqual(fake.pull_dsts, [os.path.join(ev, "out.bin")])
        self.assertLess(
            cmds.index(["shell", 'su -c "sh %s/run_static8.sh"' % REMOTE_DIR]),
            cmds.index(["pull", REMOTE_DIR + "/" + D.STATIC8["remote_out"], os.path.join(ev, "out.bin")]),
        )

        # --- runner script content ---
        script = read_text(os.path.join(ev, "run_static8.sh"))
        self.assertIn("exec 0< /data/local/tmp/fsr4_npu/.devlock || exit 91", script)
        self.assertIn("flock -x 0 || exit 92", script)
        self.assertIn("cd " + REMOTE_DIR + " || exit 93", script)
        self.assertIn("export LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu", script)
        self.assertIn(
            "timeout 30 ../xmnpu_kgraph_run --plan pl2a_v5_static8.xkg --elf-dir . "
            "--in-file a:v5_static8.input.bin --out-file c:v5_static8.out.bin",
            script,
        )
        self.assertIn("echo RUNNER_RC=$rc", script)
        self.assertNotIn("loop8", script.lower())
        self.assertNotIn("1080", script)

        # --- evidence files ---
        want_files = {
            "result.json", "runner.txt", "run_static8.sh", "health_before.json",
            "health_after.json", "sha256sums.txt", "out.bin",
        }
        self.assertEqual(set(os.listdir(ev)), want_files)
        self.assertEqual(read_bytes(os.path.join(ev, "out.bin")), EXPECTED_OUT)
        self.assertIn("RUNNER_RC=0", read_text(os.path.join(ev, "runner.txt")))
        hb = self._read_json(os.path.join(ev, "health_before.json"))
        ha = self._read_json(os.path.join(ev, "health_after.json"))
        self.assertTrue(hb["ok"] and ha["ok"])
        self.assertEqual(hb["boot_id"], D.EXPECTED_BOOT_ID)
        self.assertEqual(hb["uptime"], "100.0 50.0")
        self.assertEqual(ha["uptime"], "105.5 50.0")
        sums = read_text(os.path.join(ev, "sha256sums.txt"))
        for s in (D.STATIC8["elf_sha"], D.STATIC8["plan_sha"], D.STATIC8["input_sha"],
                  D.STATIC8["expected_sha"]):
            self.assertIn(s, sums)
        self.assertIn("%s  out.bin" % D._sha256_bytes(EXPECTED_OUT), sums)
        self.assertTrue(os.path.isfile(os.path.join(td, "out", "result.json")))

        res = self._read_json(os.path.join(ev, "result.json"))
        self.assertTrue(res["ok"])
        self.assertTrue(res["started"])
        self.assertEqual(res["attempts"], 1)
        self.assertEqual(res["variant"], "static8")
        self.assertEqual(res["remote_dir"], REMOTE_DIR)
        self.assertEqual(res["out_sha256"], D.STATIC8["expected_sha"])
        self.assertTrue(res["guard_strict_required"])
        self.assertTrue(res["cleanup_ok"])
        self.assertTrue(res["guard"]["ok"])
        self.assertFalse(res["guard"]["lax"])
        self.assertNotIn("error", res)
        self.assertNotIn("failed_at", res)

    def test_runner_nonzero_single_attempt_cleanup_and_health_after(self):
        fake = FakeAdb(run_out="RUNNER_RC=8\n", run_rc=0)
        rc, out, err, ev, td = self._run_main(fake)
        self.assertEqual(rc, 2)
        self.assertIn("SINGLE-WINDOW FAIL", out)
        self.assertEqual(fake.run_calls, 1)
        self.assertEqual(fake.cleanup_calls, 1)
        self.assertEqual(fake.pull_dsts, [])
        self.assertTrue(os.path.isfile(os.path.join(ev, "health_after.json")))
        res = self._read_json(os.path.join(ev, "result.json"))
        self.assertFalse(res["ok"])
        self.assertTrue(res["started"])
        self.assertEqual(res["attempts"], 1)
        self.assertEqual(res["failed_at"], "runner")
        self.assertIn("runner failed", res["error"])
        self.assertEqual(res["cleanup_rc"], 0)
        self.assertFalse(os.path.exists(os.path.join(ev, "out.bin")))
        self.assertIn("RUNNER_RC=8", read_text(os.path.join(ev, "runner.txt")))

    def test_runner_timeout_single_attempt(self):
        fake = FakeAdb(run_out="", run_rc=124)
        rc, out, err, ev, td = self._run_main(fake)
        self.assertEqual(rc, 2)
        self.assertEqual(fake.run_calls, 1)
        self.assertEqual(fake.cleanup_calls, 1)
        res = self._read_json(os.path.join(ev, "result.json"))
        self.assertEqual(res["failed_at"], "runner")
        self.assertIn("timeout", res["error"].lower())
        self.assertFalse(res["ok"])

    def test_output_mismatch_fails_cleanup_and_no_retry(self):
        fake = FakeAdb(pull_bytes=b"\x00" * len(EXPECTED_OUT))
        rc, out, err, ev, td = self._run_main(fake)
        self.assertEqual(rc, 2)
        self.assertEqual(fake.run_calls, 1)
        self.assertEqual(fake.cleanup_calls, 1)
        self.assertEqual(len(fake.pull_dsts), 1)
        res = self._read_json(os.path.join(ev, "result.json"))
        self.assertFalse(res["ok"])
        self.assertEqual(res["failed_at"], "compare")
        self.assertIn("output mismatch", res["error"])
        self.assertNotEqual(res["out_sha256"], D.STATIC8["expected_sha"])
        self.assertTrue(os.path.isfile(os.path.join(ev, "out.bin")))
        self.assertEqual(read_bytes(os.path.join(ev, "out.bin")), b"\x00" * len(EXPECTED_OUT))

    def test_boot_id_change_fails_health_after_and_cleans(self):
        fake = FakeAdb(health_seq=[
            health(uptime="100.0 50.0\n"),
            health(boot="11111111-2222-3333-4444-555555555555", uptime="105.0 50.0\n"),
        ])
        rc, out, err, ev, td = self._run_main(fake)
        self.assertEqual(rc, 2)
        self.assertEqual(fake.run_calls, 1)
        self.assertEqual(fake.cleanup_calls, 1)
        res = self._read_json(os.path.join(ev, "result.json"))
        self.assertFalse(res["ok"])
        self.assertEqual(res["failed_at"], "health_after")
        self.assertTrue(any("boot_id changed" in p for p in res.get("transition_problems", [])))
        self.assertIn("boot_id", res["error"])
        self.assertTrue(os.path.isfile(os.path.join(ev, "out.bin")))

    def test_uptime_regression_fails_health_after(self):
        fake = FakeAdb(health_seq=[
            health(uptime="100.0 50.0\n"),
            health(uptime="99.0 50.0\n"),
        ])
        rc, out, err, ev, td = self._run_main(fake)
        self.assertEqual(rc, 2)
        res = self._read_json(os.path.join(ev, "result.json"))
        self.assertEqual(res["failed_at"], "health_after")
        self.assertTrue(any("uptime" in p for p in res.get("transition_problems", [])))
        self.assertEqual(fake.cleanup_calls, 1)

    def test_root_lost_after_fails(self):
        fake = FakeAdb(health_seq=[
            health(),
            health(ident="uid=2000(u0_a12) gid=2000(u0_a12)\n"),
        ])
        rc, out, err, ev, td = self._run_main(fake)
        self.assertEqual(rc, 2)
        res = self._read_json(os.path.join(ev, "result.json"))
        self.assertFalse(res["ok"])
        self.assertEqual(res["failed_at"], "health_after")
        self.assertIn("root", res["error"].lower())

    def test_health_before_failure_no_push_no_run_no_cleanup(self):
        fake = FakeAdb(health_seq=[
            health(boot="deadbeef-0000-0000-0000-000000000000"),
            health(),
        ])
        rc, out, err, ev, td = self._run_main(fake)
        self.assertEqual(rc, 2)
        self.assertEqual(fake.run_calls, 0)
        self.assertEqual(fake.pushes, [])
        self.assertEqual(fake.cleanup_calls, 0)
        cmds = [c[0] for c in fake.calls]
        self.assertFalse(any(a and a[0] in ("push", "pull") for a in cmds))
        self.assertFalse(any(len(a) > 1 and str(a[1]).startswith("mkdir") for a in cmds))
        res = self._read_json(os.path.join(ev, "result.json"))
        self.assertFalse(res["ok"])
        self.assertFalse(res["started"])
        self.assertEqual(res["failed_at"], "health_before")
        self.assertTrue(res["cleanup_skipped"])
        self.assertFalse(os.path.exists(os.path.join(ev, "health_after.json")))
        hb = self._read_json(os.path.join(ev, "health_before.json"))
        self.assertFalse(hb["ok"])
        self.assertTrue(any("boot_id" in p for p in hb["problems"]))

    def test_cleanup_failure_marks_result_not_ok(self):
        fake = FakeAdb(cleanup_rc=1)
        rc, out, err, ev, td = self._run_main(fake)
        self.assertEqual(rc, 2)
        res = self._read_json(os.path.join(ev, "result.json"))
        self.assertFalse(res["ok"])
        self.assertEqual(res["failed_at"], "cleanup")
        self.assertFalse(res["cleanup_ok"])
        self.assertIn("cleanup", res["error"])
        self.assertEqual(res["out_sha256"], D.STATIC8["expected_sha"])
        self.assertEqual(fake.run_calls, 1)
        self.assertEqual(fake.cleanup_calls, 1)

    def test_device_health_checks(self):
        good = FakeAdb(health_seq=[health()])
        with mock.patch.object(D, "adb", side_effect=good):
            h = D.device_health()
        self.assertTrue(h["ok"], h["problems"])
        self.assertEqual(h["boot_id"], D.EXPECTED_BOOT_ID)
        self.assertIn("uid=0", h["id"])

        bad = FakeAdb(health_seq=[health(
            boot="bad-boot", uptime="not-a-number", ident="uid=1000(shell)\n"
        )])
        with mock.patch.object(D, "adb", side_effect=bad):
            h = D.device_health()
        self.assertFalse(h["ok"])
        self.assertTrue(any("boot_id changed" in p for p in h["problems"]))
        self.assertTrue(any("uptime" in p for p in h["problems"]))
        self.assertTrue(any("root" in p for p in h["problems"]))

        nodes = FakeAdb(health_seq=[health()], devices_ok=False)
        with mock.patch.object(D, "adb", side_effect=nodes):
            h = D.device_health()
        self.assertFalse(h["ok"])
        self.assertTrue(any("adb devices" in p for p in h["problems"]))

    def test_remote_dir_timestamp_sanitized(self):
        self.assertEqual(
            D.remote_dir_for(REMOTE_TS),
            "/data/local/tmp/fsr4_npu/xmnpu/p2tmaloop_v5_" + REMOTE_TS,
        )
        for bad in ("../x", "a/b", "a b", "a;rm", ""):
            with self.assertRaises(ValueError):
                D.remote_dir_for(bad)


if __name__ == "__main__":
    unittest.main(verbosity=2)
