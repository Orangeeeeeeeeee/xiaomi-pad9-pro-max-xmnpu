#!/usr/bin/env python3
"""Offline tests for P2-AB2b-P0A V1/V3/V2 (single-word B8 ELF differential).

Host-only. Never invokes adb/su and never runs ``--run`` against a device;
device paths are covered with monkeypatched ``SD.adb``/``SD.device_health``.
Each variant changes one ELF word and therefore gets its own NEW ELF
filename, marker, template contract and NEW plan (Q93: the B8 plan
97540bcb… is NOT reused; geometry/windows/input/expected are B8-identical).
V2 is DEFERRED / NOT SCHEDULABLE (offline check only; --run/--dry-run and
run_once refuse it). Run:

    tools/mlvenv/bin/python tools/test_xmnpu_p2_tma_probe_p0a.py -v

Each variant tests: contract/meta, single-word diff, ELF/plan/input/expected
SHAs, guard strict PASS (waived=18) and --no-waiver FAIL (errors=18), the 8
hard PLAN_AB2B_P0A_* codes, tamper rejection, runner pins/check/dry-run and
fail-closed device failure paths via mocked SD.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import xmnpu_p2_tma_probe_ab2b as B8  # noqa: E402
import xmnpu_p2_tma_probe_p0a as P0A  # noqa: E402
import xmnpu_p2_tma_probe_p0a_run as R0  # noqa: E402

GUARD = str(TOOLS / "xmnpu_guard.py")
GEN = str(TOOLS / "xmnpu_p2_tma_probe_p0a.py")
RUNNER = str(TOOLS / "xmnpu_p2_tma_probe_p0a_run.py")
ROW_BYTES = 2048
OUTPUT_BYTES = 16384
VARIANTS = ("V1", "V3", "V2")
SCHEDULABLE = ("V1", "V3")


def _run(args, timeout=300):
    cp = subprocess.run([sys.executable, *args], capture_output=True,
                        text=True, timeout=timeout)
    return cp.returncode, (cp.stdout or "") + (cp.stderr or "")


def _codes(out: str) -> set[str]:
    return set(re.findall(r"PLAN_AB2B_P0A_[A-Z0-9_]+", out))


class P0ABase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="p0a_test_")
        cls.art = {}
        for v in VARIANTS:
            d = os.path.join(cls.tmp, "art_" + v)
            rc, out = _run([GEN, "--variant", v, "--emit", "--out-dir", d])
            if rc != 0:
                raise AssertionError("emit %s failed: %s\n%s" % (v, rc, out))
            cls.art[v] = d
        cls.b8_elf, cls.b8_words = B8.build_probe_ab2b_elf()
        cls.b8_plan_text = B8.gen_probe_ab2b_plan(
            B8.elf_name_for_sha(B8.AB2B_ELF_SHA256))
        cls.b8_input = P0A.p0a_input()
        cls.b8_expected = P0A.p0a_expected()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _tmpdir(self, name=""):
        return tempfile.mkdtemp(prefix=name, dir=self.tmp)

    def _copy_art(self, variant, name="copy_"):
        d = self._tmpdir(name)
        shutil.rmtree(d)
        shutil.copytree(self.art[variant], d)
        return d

    def _guard(self, art_dir, *extra, summary=True):
        plan = next(Path(art_dir).glob("*.xkg"))
        cmd = [GUARD, "plan", *extra]
        if summary:
            cmd.append("--summary")
        cmd += ["--elf-root", art_dir, str(plan)]
        return _run(cmd)

    def _mutated_plan_guard(self, variant, mutate):
        d = self._copy_art(variant, "mut_")
        plan_path = next(Path(d).glob("*.xkg"))
        plan_path.write_text(mutate(plan_path.read_text()))
        return self._guard(d, summary=False)


class TestP0AContract(P0ABase):
    def test_constants_and_markers(self):
        self.assertEqual(P0A.P0A_STAGE, "P2-AB2b-P0A")
        self.assertEqual(P0A.P0A_VARIANT_ORDER, VARIANTS)
        for v in VARIANTS:
            spec = P0A.P0A_VARIANTS[v]
            self.assertEqual(spec["marker"], "P2-AB2b-P0A-" + v)
            self.assertEqual(spec["contract"],
                             "tma_probe_ab2b_p0a_" + v.lower() + "_f32")
            self.assertEqual(spec["plan_contract"],
                             "tma_probe_ab2b_p0a_" + v.lower()
                             + "_f32_plan")
        self.assertEqual(P0A.p0a_b8_elf_token(),
                         B8.elf_name_for_sha(B8.AB2B_ELF_SHA256))
        for v in VARIANTS:
            spec = P0A.P0A_VARIANTS[v]
            self.assertEqual(P0A.p0a_elf_token(v),
                             B8.elf_name_for_sha(spec["elf_sha256"]))
            self.assertEqual(P0A.p0a_plan_name(v), spec["plan_name"])
            self.assertEqual(P0A.p0a_plan_sha256(v), spec["plan_sha256"])
        self.assertEqual(P0A.check_probe_p0a_geometry(), [])

    def test_expected_words_and_fields(self):
        cases = {
            "V1": (49, 0xF000000000000010, 0xF00000000001B010),
            "V3": (34, 0xF00000000001B010, 0xF000000000000010),
            "V2": (154, 0xF100000000001006, 0xF10000000000100C),
        }
        for v, (idx, old, new) in cases.items():
            spec = P0A.P0A_VARIANTS[v]
            self.assertEqual((spec["word"], spec["old"], spec["new"]),
                             (idx, old, new))
            words = P0A.build_probe_p0a_words(v)
            diff = [(i, a, b) for i, (a, b) in enumerate(zip(words,
                                                              self.b8_words))
                    if a != b]
            self.assertEqual(diff, [(idx, new, old)], v)
            self.assertEqual(len(words), 192)
            self.assertEqual(P0A.check_probe_p0a_words(v, words), [])
            # 32-bit lane decoding of the CDSR/f00 words.
            self.assertEqual(words[idx] & 0xFFFFFFFF, new & 0xFFFFFFFF)
            self.assertEqual((words[idx] >> 32) & 0xFFFFFFFF,
                             (new >> 32) & 0xFFFFFFFF)

    def test_v2_mode_bits_3_to_6_in_lane(self):
        old = 0xF100000000001006
        new = 0xF10000000000100C
        self.assertEqual((old >> 1) & 0x7, 3)
        self.assertEqual((new >> 1) & 0x7, 6)
        self.assertEqual((new ^ old), 0xA)
        w = P0A.build_probe_p0a_words("V2")[154]
        self.assertEqual(w, new)
        self.assertEqual((w >> 1) & 0x7, 6)

    def test_plan_is_new_per_variant_and_binds_elf_marker_contract(self):
        plans = {}
        for v in VARIANTS:
            spec = P0A.P0A_VARIANTS[v]
            plan = P0A.p0a_plan(v)
            sha = hashlib.sha256(plan.encode()).hexdigest()
            self.assertEqual(sha, spec["plan_sha256"], v)
            self.assertNotEqual(sha, B8.AB2B_PLAN_SHA256, v)
            self.assertNotEqual(plan, self.b8_plan_text, v)
            self.assertIn(spec["marker"], plan, v)
            self.assertIn(P0A.p0a_elf_token(v), plan, v)
            self.assertIn(spec["plan_contract"], plan, v)
            self.assertNotIn("P2-AB2b-B8", plan, v)
            self.assertNotIn(B8.AB2B_PLAN_SHA256, plan, v)
            plans[v] = plan
        self.assertEqual(len(set(plans.values())), len(VARIANTS))
        self.assertIn("DEFERRED", plans["V2"])
        self.assertNotIn("DEFERRED", plans["V1"])
        self.assertNotIn("DEFERRED", plans["V3"])
        self.assertEqual(P0A.p0a_input(), self.b8_input)
        self.assertEqual(P0A.p0a_expected(), self.b8_expected)
        m = P0A.build_probe_p0a_variant("V1")[4]
        self.assertEqual(m["compare_bytes"], 2048)
        self.assertEqual(m["compare_range"], "out[0:2048]")
        self.assertEqual(m["plan"]["dispatch"], 1)
        self.assertEqual(m["plan"]["box_rows"], {"a": 1, "b": 8, "c": 1})
        self.assertEqual(m["geometry"]["B"]["window_start"], "0x8000")
        self.assertEqual(m["geometry"]["B"]["window_end"], "0xc000")
        self.assertTrue(m["geometry"]["windows_pairwise_disjoint"])
        self.assertFalse(m["device_verified"])
        self.assertFalse(m["device_window_approved"])

    def test_build_variant_shas_and_sizes(self):
        expected_elf = {
            "V1": "71789d7c80abd8c792375f9365d161472fd8b300e9703fd032def86fd7108f4e",
            "V3": "1e813f8274ffdd5315de0597b2445cab089e6073e0aa20e3114db4542de39592",
            "V2": "5a6cbdfc8e168309505d26bc37665c640a6367c3e2c734a6afd6d1431b8afcb4",
        }
        for v in VARIANTS:
            elfb, xb, yb, plan, meta = P0A.build_probe_p0a_variant(v)
            self.assertEqual(len(elfb), 3168)
            self.assertEqual(hashlib.sha256(elfb).hexdigest(),
                             expected_elf[v])
            self.assertEqual(meta["elf_sha256"], expected_elf[v])
            self.assertEqual(hashlib.sha256(xb).hexdigest(),
                             "b1e6cee6d7284a089a82b41896b34fd351e2f2af513752c9bf73343051d613b0")
            self.assertEqual(hashlib.sha256(yb).hexdigest(),
                             "0f858de63d1e6c7cd0c4294899d6afb66ebd4ce7bfd36e3b058c5d39871173f2")
            self.assertEqual(hashlib.sha256(plan.encode()).hexdigest(),
                             P0A.P0A_VARIANTS[v]["plan_sha256"])
            self.assertEqual(meta["expected_sha256"],
                             "0f858de63d1e6c7cd0c4294899d6afb66ebd4ce7bfd36e3b058c5d39871173f2")
            self.assertEqual(meta["plan_sha256"],
                             P0A.P0A_VARIANTS[v]["plan_sha256"])
            self.assertNotEqual(meta["plan_sha256"], B8.AB2B_PLAN_SHA256)
            self.assertEqual(meta["plan_name"],
                             P0A.P0A_VARIANTS[v]["plan_name"])
            self.assertEqual(meta["elf_name"], P0A.p0a_elf_token(v))
            self.assertEqual(meta["compare_range"], "out[0:2048]")
            self.assertEqual(bool(meta["deferred"]), v == "V2")
            self.assertEqual(bool(meta["device_schedulable"]), v != "V2")

    def test_emit_is_deterministic_and_check_cli(self):
        for v in VARIANTS:
            d = os.path.join(self.tmp, "det_" + v)
            rc, out = _run([GEN, "--variant", v, "--emit", "--out-dir", d])
            self.assertEqual(rc, 0, out)
            for name in os.listdir(self.art[v]):
                self.assertEqual(Path(self.art[v], name).read_bytes(),
                                 Path(d, name).read_bytes(), name)
            rc, out = _run([GEN, "--variant", v, "--check",
                            "--out-dir", self.art[v]])
            self.assertEqual(rc, 0, out)
            self.assertIn("CHECK: OK", out)
            self.assertRegex(out, r"PASS \(strict=True errors=0\b.*waived=18")
            self.assertIn("errors=18", out)

    def test_emit_detects_artifact_tamper(self):
        for field in ("elf", "plan", "input", "expected", "meta"):
            d = self._copy_art("V1", "tamper_" + field + "_")
            if field == "elf":
                p = Path(d, P0A.p0a_elf_token("V1"))
                b = bytearray(p.read_bytes())
                b[100] ^= 1
                p.write_bytes(bytes(b))
            elif field == "plan":
                p = next(Path(d).glob("*.xkg"))
                p.write_text(p.read_text() + "# tamper\n")
            elif field == "input":
                p = Path(d, B8.AB2B_STEM + ".input.bin")
                b = bytearray(p.read_bytes())
                b[0] ^= 1
                p.write_bytes(bytes(b))
            elif field == "expected":
                p = Path(d, B8.AB2B_STEM + ".expected.bin")
                b = bytearray(p.read_bytes())
                b[0] ^= 1
                p.write_bytes(bytes(b))
            else:
                p = Path(d, "meta.json")
                m = json.loads(p.read_text())
                m["compare_range"] = "out[0:4096]"
                p.write_text(json.dumps(m, indent=2, sort_keys=True))
            self.assertTrue(P0A.check_probe_p0a_artifacts("V1", d), field)


class TestP0AGuard(P0ABase):
    def test_guard_strict_and_no_waiver(self):
        for v in VARIANTS:
            rc, out = self._guard(self.art[v])
            self.assertEqual(rc, 0, out)
            self.assertRegex(out, r"PASS \(strict=True errors=0\b.*waived=18")
            rc2, out2 = self._guard(self.art[v], "--no-waiver",
                                    summary=False)
            self.assertNotEqual(rc2, 0, out2)
            self.assertRegex(out2, r"FAIL \(strict=True errors=18\b")
            # The 18 no-waiver findings are the policy findings (still hard,
            # no P0A structural error on the valid artifact).
            self.assertIn("waived=0", out2)

    def test_b8_w4b_regression_guard(self):
        # B8 and W4b-lite artifacts still guard PASS unchanged (old pins intact).
        b8 = os.path.join(ROOT, "artifacts", "xmnpu", "p2gemm_static",
                          "ab2b_b8")
        if os.path.isdir(b8):
            rc, out = self._guard(b8)
            self.assertEqual(rc, 0, out)
            self.assertRegex(out, r"PASS \(strict=True errors=0\b.*waived=18")
        w4b = os.path.join(ROOT, "artifacts", "xmnpu", "p2gemm_static",
                           "ab2b_w4b_lite")
        if os.path.isdir(w4b):
            rc, out = self._guard(w4b)
            self.assertEqual(rc, 0, out)
            self.assertRegex(out, r"PASS \(strict=True errors=0\b.*waived=12")

    def test_marker_and_elf_variant_mismatch_rejected(self):
        # Plan/marker says V3, but the ELF bytes under the V3 filename are
        # actually the V1 single-word ELF: guard must hard-fail ELF_SHA.
        d = self._copy_art("V3", "mismatch_")
        v1_elf = P0A.build_probe_p0a_elf("V1")[0]
        Path(d, P0A.p0a_elf_token("V3")).write_bytes(v1_elf)
        rc, out = self._guard(d, summary=False)
        self.assertNotEqual(rc, 0, out)
        self.assertIn("PLAN_AB2B_P0A_ELF_SHA", _codes(out))
        # Any plan-text drift (here an added comment) breaks the pinned
        # NEW per-variant plan SHA and is hard PLAN_AB2B_P0A_SHA.
        d2 = self._copy_art("V3", "planmismatch_")
        pp = Path(d2, P0A.p0a_plan_name("V3"))
        pp.write_text(pp.read_text() + "# tamper\n")
        rc, out = self._guard(d2, summary=False)
        self.assertNotEqual(rc, 0, out)
        self.assertIn("PLAN_AB2B_P0A_SHA", _codes(out))

    def test_all_eight_p0a_codes_reachable(self):
        mutations = {
            "PLAN_AB2B_P0A_ARGS": lambda t: t.replace(
                " arg=u32:0 arg=u32:0 arg=u32:0", " arg=u32:0 arg=u32:0"),
            "PLAN_AB2B_P0A_TMA": lambda t: t.replace(
                "arg=tma:b:3:1:512,8,1:512,8,1,1:512,8,1,1",
                "arg=tma:b:3:1:512,8,1:512,8,1,1:512,2,1,1"),
            "PLAN_AB2B_P0A_U32": lambda t: t.replace(
                " arg=u32:0 ", " arg=u32:1 ", 1),
            "PLAN_AB2B_P0A_BUFFER": lambda t: t.replace(
                "buf ab 32768 zero", "buf ab 16384 zero"),
            "PLAN_AB2B_P0A_LAUNCH": lambda t: t.replace(
                "dispatch=1", "dispatch=2"),
            "PLAN_AB2B_P0A_LAYOUT": lambda t: t.replace(
                "buf c 16384 zero", "buf c 16384 zero\nbuf d 16384 zero"),
        }
        seen = set()
        for code, mutate in mutations.items():
            rc, out = self._mutated_plan_guard("V1", mutate)
            self.assertNotEqual(rc, 0, code)
            got = _codes(out)
            self.assertIn(code, got, "%s not in %s\n%s" % (code, got, out))
            seen |= got
        # SHA: any mutated plan with a P0A ELF has SHA != its pinned per-variant plan.
        rc, out = self._mutated_plan_guard(
            "V1", lambda t: t + "# P2-AB2b-P0A-V1 tamper\n")
        self.assertNotEqual(rc, 0, out)
        self.assertIn("PLAN_AB2B_P0A_SHA", _codes(out))
        seen |= _codes(out)
        # ELF_SHA: a P0A-marked/selected plan with the B8 ELF must be hard.
        d = self._copy_art("V1", "elfsha_")
        Path(d, P0A.p0a_elf_token("V1")).write_bytes(self.b8_elf)
        plan = next(Path(d).glob("*.xkg"))
        plan.write_text(plan.read_text() + "# P2-AB2b-P0A-V1\n")
        # Filename token stays B8; with the B8 ELF content and a P0A marker
        # guard selects P0A by marker and flags the ELF SHA.
        rc, out = self._guard(d, summary=False)
        self.assertNotEqual(rc, 0, out)
        self.assertIn("PLAN_AB2B_P0A_ELF_SHA", _codes(out))
        seen |= _codes(out)
        self.assertTrue(set([
            "PLAN_AB2B_P0A_SHA", "PLAN_AB2B_P0A_ELF_SHA",
            "PLAN_AB2B_P0A_ARGS", "PLAN_AB2B_P0A_TMA",
            "PLAN_AB2B_P0A_U32", "PLAN_AB2B_P0A_BUFFER",
            "PLAN_AB2B_P0A_LAUNCH", "PLAN_AB2B_P0A_LAYOUT"]).issubset(seen))

    def test_guard_elf_tamper_rejected(self):
        for v in VARIANTS:
            d = self._copy_art(v, "elftamper_")
            p = Path(d, P0A.p0a_elf_token(v))
            b = bytearray(p.read_bytes())
            b[4] ^= 1
            p.write_bytes(bytes(b))
            rc, out = self._guard(d)
            self.assertNotEqual(rc, 0, v + out)


class TestP0ARunner(P0ABase):
    def test_runner_pins_match_emitted_artifacts(self):
        for v in VARIANTS:
            for name, (size, sha) in R0._pinned(v).items():
                data = Path(self.art[v], name).read_bytes()
                self.assertEqual(len(data), size, (v, name))
                self.assertEqual(hashlib.sha256(data).hexdigest(), sha,
                                 (v, name))
            self.assertEqual(R0.check_artifacts(v, self.art[v]), [])
            problems, guard_out = R0.preflight_problems(v, self.art[v])
            self.assertEqual(problems, [], guard_out)

    def test_runner_check_cli_all_variants(self):
        for v in VARIANTS:
            rc, out = _run([RUNNER, "--variant", v, "--check",
                            "--art-dir", self.art[v]])
            self.assertEqual(rc, 0, out)
            self.assertIn("TMA PROBE-AB2b-P0A-%s RUN PRECHECK: PASS" % v,
                          out)
            self.assertRegex(out, r"PASS \(strict=True errors=0\b.*waived=18")

    def test_runner_requires_variant_and_refuses_bad_modes(self):
        rc, out = _run([RUNNER, "--check", "--art-dir", self.art["V1"]])
        self.assertEqual(rc, 2, out)
        self.assertIn("--variant", out)
        rc, out = _run([RUNNER, "--variant", "V9", "--check"])
        self.assertEqual(rc, 2, out)
        rc, out = _run([RUNNER, "--variant", "V1", "--run",
                        "--art-dir", self.art["V1"]])
        self.assertEqual(rc, 3, out)
        self.assertIn("confirm-window", out)
        rc, out = _run([RUNNER, "--variant", "V1", "--check", "--dry-run",
                        "--art-dir", self.art["V1"]])
        self.assertEqual(rc, 2, out)

    def test_runner_refuses_run_without_confirm_no_evidence(self):
        for v in VARIANTS:
            rc, out = _run([RUNNER, "--variant", v, "--run",
                            "--art-dir", self.art[v]])
            self.assertEqual(rc, 3, out)
        self.assertFalse(list(Path(self.tmp).glob(
            "evidence_tma_probe_ab2b_p0a_*")))

    def test_runner_dry_run_no_device_no_evidence(self):
        for v in SCHEDULABLE:
            ev_parent = os.path.join(self.tmp, "dry_" + v)
            rc, out = _run([RUNNER, "--variant", v, "--dry-run",
                            "--art-dir", self.art[v],
                            "--evidence-parent", ev_parent,
                            "--timestamp", "20260101_000000"])
            self.assertEqual(rc, 0, out)
            self.assertIn("AB2b-P0A-%s DRY-RUN (NO ADB COMMAND IS EXECUTED)"
                          % v, out)
            self.assertIn("marker=P2-AB2b-P0A-" + v, out)
            self.assertIn("remote_runner_sha256=", out)
            self.assertIn("verified INSIDE lock", out)
            self.assertIn("out[0:2048]", out)
            self.assertIn("rows1..7 expected zero/unwritten", out)
            self.assertIn("--plan %s" % P0A.p0a_plan_name(v), out)
            self.assertIn(P0A.p0a_elf_token(v), out)
            self.assertFalse(os.path.exists(ev_parent))

    def test_v2_deferred_and_hard_refused(self):
        m = P0A.build_probe_p0a_variant("V2")[4]
        self.assertTrue(m["deferred"])
        self.assertFalse(m["device_schedulable"])
        self.assertEqual(m["status"], "DEFERRED_NOT_SCHEDULABLE")
        self.assertTrue(m["contract"]["deferred"])
        self.assertFalse(m["contract"]["device_schedulable"])
        for v in SCHEDULABLE:
            mm = P0A.build_probe_p0a_variant(v)[4]
            self.assertFalse(mm["deferred"])
            self.assertTrue(mm["device_schedulable"])
        # Offline guard check still PASSES for V2 (structural validity only).
        rc, out = _run([RUNNER, "--variant", "V2", "--check",
                        "--art-dir", self.art["V2"]])
        self.assertEqual(rc, 0, out)
        self.assertIn("TMA PROBE-AB2b-P0A-V2 RUN PRECHECK: PASS", out)
        # --dry-run, --run --confirm-window and run_once all hard-refuse V2.
        ev_parent = os.path.join(self.tmp, "v2_ev")
        rc, out = _run([RUNNER, "--variant", "V2", "--dry-run",
                        "--art-dir", self.art["V2"],
                        "--evidence-parent", ev_parent,
                        "--timestamp", "20260101_000000"])
        self.assertEqual(rc, 4, out)
        self.assertIn("DEFERRED / NOT SCHEDULABLE", out)
        rc, out = _run([RUNNER, "--variant", "V2", "--run",
                        "--confirm-window", "--art-dir", self.art["V2"],
                        "--evidence-parent", ev_parent,
                        "--timestamp", "20260101_000000"])
        self.assertEqual(rc, 4, out)
        self.assertIn("DEFERRED / NOT SCHEDULABLE", out)
        self.assertFalse(os.path.exists(ev_parent))
        adb_mock = mock.Mock(return_value=(0, ""))
        with mock.patch.object(R0.SD, "adb", adb_mock):
            with self.assertRaises(RuntimeError):
                R0.run_once("V2", timestamp="20260101_000000",
                            evidence_parent=ev_parent, guard_out="",
                            art_dir=self.art["V2"])
        self.assertEqual(adb_mock.call_count, 0)

    def test_run_script_shape(self):
        remote = R0.remote_dir_for("V1", "20260101_000000")
        self.assertIn("ab2b_p0a_v1_", remote)
        script = R0._run_script(remote, "V1")
        self.assertIn("command exec 0< /data/local/tmp/fsr4_npu/.devlock",
                      script)
        self.assertIn("flock -x 0", script)
        self.assertIn("RUNNER_SHA256=MISSING", script)
        self.assertIn(R0.REMOTE_RUNNER_SHA256, script)
        self.assertIn("timeout 30 ../xmnpu_kgraph_run", script)
        self.assertIn("--plan %s" % P0A.p0a_plan_name("V1"), script)
        self.assertIn("--in-file ab:%s" % R0.INPUT_NAME, script)
        self.assertIn("--out-file c:%s" % R0.OUT_NAME, script)
        self.assertNotIn("retry", script.lower())
        d = self._tmpdir("script_")
        path = os.path.join(d, "run.sh")
        Path(path).write_text(script)
        cp = subprocess.run(["sh", "-n", path], capture_output=True,
                            text=True, timeout=10)
        self.assertEqual(cp.returncode, 0, cp.stderr)

    def test_cli_check_detects_tamper_all_variants(self):
        for v in VARIANTS:
            for field in ("elf", "plan", "input", "expected", "meta"):
                d = self._copy_art(v, "rchk_")
                if field == "elf":
                    p = Path(d, P0A.p0a_elf_token(v))
                    b = bytearray(p.read_bytes())
                    b[100] ^= 1
                    p.write_bytes(bytes(b))
                elif field == "plan":
                    p = next(Path(d).glob("*.xkg"))
                    p.write_text(p.read_text() + "# tamper\n")
                elif field == "input":
                    p = Path(d, R0.INPUT_NAME)
                    b = bytearray(p.read_bytes())
                    b[0] ^= 1
                    p.write_bytes(bytes(b))
                elif field == "expected":
                    p = Path(d, R0.EXPECTED_NAME)
                    b = bytearray(p.read_bytes())
                    b[0] ^= 1
                    p.write_bytes(bytes(b))
                else:
                    p = Path(d, "meta.json")
                    m = json.loads(p.read_text())
                    m["compare_range"] = "out[0:4096]"
                    p.write_text(json.dumps(m, indent=2, sort_keys=True))
                self.assertTrue(R0.check_artifacts(v, d), (v, field))
                rc, out = _run([RUNNER, "--variant", v, "--check",
                                "--art-dir", d])
                self.assertNotEqual(rc, 0, (v, field, out))

    def test_classify_output_rows0_7(self):
        exp = self.b8_expected + b"\x00" * (7 * ROW_BYTES)
        diag = R0.classify_output(exp, self.b8_expected)
        self.assertEqual(diag["classification"],
                         "row0_exact_rows1_7_zero")
        self.assertTrue(diag["contract_ok"])
        self.assertTrue(diag["row0_exact"])
        self.assertTrue(diag["rows1_7_zero"])
        self.assertEqual(len(diag["rows"]), 8)
        bad = bytearray(exp)
        bad[3] ^= 1
        self.assertEqual(R0.classify_output(bytes(bad), self.b8_expected)
                         ["classification"], "row0_mismatch")
        bad = bytearray(exp)
        struct.pack_into("<f", bad, ROW_BYTES, 1.0)
        d = R0.classify_output(bytes(bad), self.b8_expected)
        self.assertEqual(d["classification"], "nonzero_rows1_7")
        self.assertEqual(d["nonzero_rows"], [1])
        bad = bytearray(exp)
        struct.pack_into("<f", bad, 5 * ROW_BYTES, float("nan"))
        self.assertEqual(R0.classify_output(bytes(bad), self.b8_expected)
                         ["classification"], "garbage_or_nan")
        self.assertEqual(R0.classify_output(self.b8_expected,
                                            self.b8_expected)
                         ["classification"], "short_output")
        self.assertEqual(R0.classify_output(None, self.b8_expected)
                         ["classification"], "oob_hang")

    def test_compare_output_requires_row0_and_zero_rows1_7(self):
        exp = self.b8_expected + b"\x00" * (7 * ROW_BYTES)
        diag = R0.classify_output(exp, self.b8_expected)
        self.assertTrue(R0.compare_output(exp, self.b8_expected, True, diag))
        self.assertFalse(R0.compare_output(exp, self.b8_expected, False, diag))
        self.assertFalse(R0.compare_output(self.b8_expected, self.b8_expected,
                                           True, diag))
        bad = bytearray(exp)
        bad[ROW_BYTES] = 1
        diag_bad = R0.classify_output(bytes(bad), self.b8_expected)
        self.assertFalse(R0.compare_output(bytes(bad), self.b8_expected,
                                           True, diag_bad))

    # ---- mocked device paths (no adb/su) ---------------------------------
    def _fake_health(self):
        return {"ok": True, "boot_id": R0.SD.EXPECTED_BOOT_ID,
                "uptime": "100.00 0.00", "id": "uid=0(root)",
                "problems": []}

    def _run_mocked(self, adb_impl, variant="V1",
                    timestamp="20260101_000000"):
        ev_parent = self._tmpdir("ev_")
        with mock.patch.object(R0.SD, "adb", side_effect=adb_impl), \
                mock.patch.object(R0.SD, "device_health",
                                  side_effect=lambda: self._fake_health()):
            res = R0.run_once(variant, timestamp=timestamp,
                              evidence_parent=ev_parent, guard_out="",
                              art_dir=self.art[variant])
        return res, ev_parent

    def _ok_adb(self, runner_out, pulled=None):
        calls = []

        def adb(*args, **kwargs):
            calls.append(args)
            if args[0] == "push":
                return 0, ""
            if args[0] == "pull":
                if pulled is not None:
                    Path(args[2]).write_bytes(pulled)
                    return 0, ""
                return 1, "pull failed"
            if args[0] == "shell":
                cmd = args[1]
                if cmd.startswith("mkdir"):
                    return 0, ""
                if cmd.startswith("rm -rf"):
                    return 0, ""
                if "su -c" in cmd:
                    return 0, runner_out
            return 0, ""
        return adb, calls

    def _verified_runner_out(self, rc=0):
        return ("LOCK_ACQUIRED=1\n"
                "RUNNER_SHA256=%s\n"
                "RUNNER_SHA_VERIFIED=1\n"
                "RUNNER_RC=%d\n" % (R0.REMOTE_RUNNER_SHA256, rc))

    def _expected_out(self):
        return self.b8_expected + b"\x00" * (7 * ROW_BYTES)

    def test_success_path_evidence(self):
        for v in SCHEDULABLE:
            adb, calls = self._ok_adb(self._verified_runner_out(0),
                                      pulled=self._expected_out())
            res, _ = self._run_mocked(adb, variant=v)
            self.assertTrue(res["ok"], (v, res.get("error")))
            self.assertEqual(res["attempts"], 1)
            self.assertIs(res["retry"], False)
            self.assertIs(res["variant_switch"], False)
            self.assertTrue(res["remote_runner_sha_verified"])
            self.assertEqual(res["classification"],
                             "row0_exact_rows1_7_zero")
            self.assertTrue(res["match"])
            self.assertEqual(res["variant"],
                             "tma_probe_ab2b_p0a_" + v.lower())
            self.assertEqual(res["p0a_variant"], v)
            ev = Path(res["evidence_dir"])
            for name in ("result.json", "out.bin", "runner.txt",
                         "health_before.json", "health_after.json",
                         "guard_summary.txt", "sha256sums.txt",
                         R0.RUN_SCRIPT_NAME):
                self.assertTrue((ev / name).is_file(), (v, name))
            self.assertFalse((ev / "FROZEN.json").exists())
            result = json.loads((ev / "result.json").read_text())
            self.assertEqual(result["attempts"], 1)
            self.assertEqual(result["compare_range"], "out[0:2048]")
            self.assertEqual(result["undefined_rows"], [1, 2, 3, 4, 5, 6, 7])
            self.assertEqual(len(result["rows"]), 8)
            rm_calls = [c for c in calls if c[0] == "shell"
                        and c[1].startswith("rm -rf")]
            self.assertEqual(len(rm_calls), 1)
            self.assertIn(res["remote_dir"], rm_calls[0][1])
            verify_calls = [c for c in calls if c[0] == "shell"
                            and c[1].startswith("test ! -e")]
            self.assertEqual(len(verify_calls), 1)
            self.assertIn(res["remote_dir"], verify_calls[0][1])
            self.assertTrue(res["cleanup"]["remote_gone"])
            self.assertEqual(res["cleanup"]["verify_status"], "REMOTE_GONE")

    def test_cleanup_verify_failure_is_frozen(self):
        calls = []

        def adb(*args, **kwargs):
            calls.append(args)
            if args[0] == "push":
                return 0, ""
            if args[0] == "pull":
                Path(args[2]).write_bytes(self._expected_out())
                return 0, ""
            if args[0] == "shell":
                cmd = args[1]
                if cmd.startswith("mkdir"):
                    return 0, ""
                if cmd.startswith("rm -rf"):
                    return 0, ""
                if cmd.startswith("test ! -e"):
                    return 1, ""
                if "su -c" in cmd:
                    return 0, self._verified_runner_out(0)
            return 0, ""

        res, _ = self._run_mocked(adb)
        self.assertFalse(res["ok"])
        self.assertEqual(res["failed_at"], "cleanup")
        self.assertFalse(res["cleanup"]["ok"])
        self.assertFalse(res["cleanup"]["remote_gone"])
        self.assertEqual(res["cleanup"]["verify_status"],
                         "REMOTE_STILL_PRESENT")
        self.assertTrue((Path(res["evidence_dir"]) / "FROZEN.json").is_file())

    def test_fail_closed_on_nonzero_rows1_7(self):
        out = bytearray(self._expected_out())
        struct.pack_into("<f", out, ROW_BYTES, 1.0)
        adb, _ = self._ok_adb(self._verified_runner_out(0), pulled=bytes(out))
        res, _ = self._run_mocked(adb)
        self.assertFalse(res["ok"])
        self.assertEqual(res["failed_at"], "compare")
        self.assertEqual(res["classification"], "nonzero_rows1_7")
        self.assertTrue(res["contract_row0_exact"])
        self.assertFalse(res["rows1_7_zero"])
        self.assertTrue((Path(res["evidence_dir"]) / "FROZEN.json").is_file())

    def test_fail_closed_on_row0_mismatch(self):
        out = bytearray(self._expected_out())
        out[3] ^= 1
        adb, _ = self._ok_adb(self._verified_runner_out(0), pulled=bytes(out))
        res, _ = self._run_mocked(adb)
        self.assertFalse(res["ok"])
        self.assertEqual(res["failed_at"], "compare")
        self.assertEqual(res["classification"], "row0_mismatch")
        self.assertTrue((Path(res["evidence_dir"]) / "FROZEN.json").is_file())

    def test_fail_closed_on_short_output(self):
        adb, _ = self._ok_adb(self._verified_runner_out(0),
                              pulled=self.b8_expected)
        res, _ = self._run_mocked(adb)
        self.assertFalse(res["ok"])
        self.assertEqual(res["failed_at"], "compare")
        self.assertEqual(res["classification"], "short_output")
        self.assertFalse(res["output_size_ok"])

    def test_fail_closed_on_timeout(self):
        adb, _ = self._ok_adb(self._verified_runner_out(124))
        res, _ = self._run_mocked(adb)
        self.assertFalse(res["ok"])
        self.assertEqual(res["failed_at"], "runner")
        self.assertEqual(res["classification"], "oob_hang")
        self.assertTrue((Path(res["evidence_dir"]) / "FROZEN.json").is_file())

    def test_fail_closed_on_runner_sha_mismatch(self):
        out = ("LOCK_ACQUIRED=1\n"
               "RUNNER_SHA256=%s\n"
               "RUNNER_SHA_MISMATCH=1\n"
               "RUNNER_RC=95\n" % ("0" * 64))
        adb, _ = self._ok_adb(out)
        res, _ = self._run_mocked(adb)
        self.assertFalse(res["ok"])
        self.assertEqual(res["failed_at"], "remote_runner_sha")
        self.assertFalse(res["remote_runner_sha_verified"])
        self.assertFalse((Path(res["evidence_dir"]) / "out.bin").exists())
        self.assertEqual(res["attempts"], 1)

    def test_fail_closed_on_lock_precondition(self):
        adb, _ = self._ok_adb("RUNNER_RC=92\n")
        res, _ = self._run_mocked(adb)
        self.assertFalse(res["ok"])
        self.assertEqual(res["failed_at"], "lock")
        self.assertIsNone(res["classification"])
        self.assertIsNone(res["rows"])

    def test_fail_closed_on_health_before_failure_and_boot_id(self):
        bad = {"ok": False, "boot_id": R0.SD.EXPECTED_BOOT_ID,
               "uptime": "100.00 0.00", "id": "uid=0(root)",
               "problems": ["adb devices did not list device"]}
        adb_mock = mock.Mock(return_value=(0, ""))
        ev_parent = self._tmpdir("ev_")
        with mock.patch.object(R0.SD, "adb", adb_mock), \
                mock.patch.object(R0.SD, "device_health", return_value=bad):
            res = R0.run_once("V1", timestamp="20260101_000000",
                              evidence_parent=ev_parent, guard_out="",
                              art_dir=self.art["V1"])
        self.assertFalse(res["ok"])
        self.assertEqual(res["failed_at"], "health_before")
        self.assertEqual(res["attempts"], 0)
        self.assertTrue(res["cleanup"]["skipped"])
        self.assertEqual(adb_mock.call_count, 0)
        bad2 = self._fake_health()
        bad2["boot_id"] = "00000000-0000-0000-0000-000000000000"
        ev2 = self._tmpdir("ev2_")
        with mock.patch.object(R0.SD, "adb", adb_mock), \
                mock.patch.object(R0.SD, "device_health", return_value=bad2):
            res = R0.run_once("V1", timestamp="20260101_000000",
                              evidence_parent=ev2, guard_out="",
                              art_dir=self.art["V1"])
        self.assertFalse(res["ok"])
        self.assertEqual(res["failed_at"], "health_before")
        self.assertEqual(adb_mock.call_count, 0)

    def test_mkdir_collision_does_not_remove_existing_dir(self):
        calls = []

        def adb(*args, **kwargs):
            calls.append(args)
            if args[0] == "shell" and args[1].startswith("mkdir"):
                return 1, "mkdir: exists"
            return 0, ""

        res, _ = self._run_mocked(adb)
        self.assertFalse(res["ok"])
        self.assertEqual(res["failed_at"], "mkdir")
        self.assertFalse([c for c in calls if c[0] == "shell"
                          and c[1].startswith("rm -rf")])
        self.assertTrue((Path(res["evidence_dir"]) / "FROZEN.json").is_file())

    def test_existing_evidence_dir_refused(self):
        ev_parent = self._tmpdir("evdup_")
        ts = "20260101_000000"
        os.makedirs(os.path.join(
            ev_parent, "evidence_tma_probe_ab2b_p0a_v1_" + ts))
        with self.assertRaises(RuntimeError):
            R0.run_once("V1", timestamp=ts, evidence_parent=ev_parent,
                        guard_out="", art_dir=self.art["V1"])

    def test_timestamp_validation(self):
        R0.validate_timestamp("20260101_000000")
        for bad_t in ("", "2026-01-01", "20260101_00000", "../x"):
            with self.assertRaises(ValueError):
                R0.validate_timestamp(bad_t)


if __name__ == "__main__":
    unittest.main(verbosity=2)
