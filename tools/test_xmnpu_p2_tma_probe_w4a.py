#!/usr/bin/env python3
"""Offline tests for P2-AB2b-W4a (dispatch=8 K=1 full-8-row probe).

Host-only.  Never invokes adb/su and never runs ``--run`` against a device;
device failure paths are covered with monkeypatched ``SD.adb`` /
``SD.device_health`` so no adb/su process is ever started.  Run:

    tools/mlvenv/bin/python tools/test_xmnpu_p2_tma_probe_w4a.py -v
"""
from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
import re
import shlex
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

import xmnpu_guard as G  # noqa: E402
import xmnpu_p2_tma_probe_w2 as W2  # noqa: E402
import xmnpu_p2_tma_probe_w3 as W3  # noqa: E402
import xmnpu_p2_tma_probe_w4a as W4A  # noqa: E402
import xmnpu_p2_tma_probe_w4a_run as R4  # noqa: E402

GUARD = str(TOOLS / "xmnpu_guard.py")
GEN = str(TOOLS / "xmnpu_p2_tma_probe_w4a.py")
RUNNER = str(TOOLS / "xmnpu_p2_tma_probe_w4a_run.py")


def _run(args, timeout=300):
    cp = subprocess.run([sys.executable, *args], capture_output=True,
                        text=True, timeout=timeout)
    return cp.returncode, (cp.stdout or "") + (cp.stderr or "")


def _codes(out: str) -> set[str]:
    return set(re.findall(r"PLAN_AB2B_W4A_[A-Z0-9_]+", out))


class W4ABase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="w4a_test_")
        cls.art = os.path.join(cls.tmp, "art")
        rc, out = _run([GEN, "--emit", "--out-dir", cls.art])
        if rc != 0:
            raise AssertionError("emit failed: %s\n%s" % (rc, out))
        cls.plan_text = Path(cls.art, W4A.W4A_STEM + ".xkg").read_text()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _tmpdir(self, name=""):
        return tempfile.mkdtemp(prefix=name, dir=self.tmp)

    def _plan_dir(self, plan_text):
        d = self._tmpdir("plan_")
        Path(d, W2.elf_name_for_sha(W2.W2_ELF_SHA256)).write_bytes(
            W2.build_probe_w2_elf()[0])
        Path(d, "probe.xkg").write_text(plan_text)
        return d

    def _guard_plan(self, plan_text, *extra, elf_dir=None):
        d = self._plan_dir(plan_text)
        elf_dir = elf_dir or d
        rc, out = _run([GUARD, "plan", *extra,
                        "--elf-root", elf_dir, str(Path(d, "probe.xkg"))])
        return rc, out

    def _mutated(self, old, new, count=1):
        self.assertIn(old, self.plan_text)
        return self.plan_text.replace(old, new, count)


class TestW4AContract(W4ABase):
    def test_constants_and_geometry(self):
        self.assertEqual(W4A.W4A_ELF_SHA256, W2.W2_ELF_SHA256)
        self.assertEqual(
            W4A.W4A_ELF_SHA256,
            "1b34824c652308daf280cb72bca5183ac94d4768bf518ed68ccb3b79dd2aa91b")
        self.assertEqual(W4A.W4A_KERNEL, "ProbeAb2bW2D2K1N512F32")
        self.assertEqual(W4A.W4A_TOTAL_WORDS, 128)
        self.assertEqual(W4A.W4A_DISPATCH, 8)
        self.assertEqual(W4A.W4A_K, 1)
        self.assertEqual(W4A.W4A_BLOCK, 512)
        self.assertEqual(W4A.W4A_SHARED, 0x20000)
        self.assertEqual(W4A.W4A_TRAVERSAL, 0)
        self.assertEqual((W4A.W4A_A_WINDOW_START, W4A.W4A_A_WINDOW_END),
                         (0, 0x800))
        self.assertEqual((W4A.W4A_B_WINDOW_START, W4A.W4A_B_WINDOW_END),
                         (0x8000, 0xC000))
        self.assertEqual((W4A.W4A_C_WINDOW_START, W4A.W4A_C_WINDOW_END),
                         (0x4000, 0x4800))
        self.assertEqual(W4A.W4A_EXPECTED_BYTES, 16384)
        self.assertEqual(W4A.W4A_COMPARE_BYTES, 16384)
        self.assertEqual(W4A.W4A_OUTPUT_BYTES, 16384)
        self.assertEqual(W4A.W4A_INPUT_BYTES, 32768)
        self.assertEqual(W4A.check_probe_w4a_geometry(), [])
        self.assertEqual(W4A.W4A_MARKER, "P2-AB2b-W4a")
        self.assertNotEqual(W4A.W4A_PLAN_SHA256, W2.W2_PLAN_SHA256)
        self.assertNotEqual(W4A.W4A_PLAN_SHA256, W3.W3_PLAN_SHA256)
        self.assertEqual(W4A.W4A_UNDEFINED_ROWS, ())
        self.assertEqual(
            W4A.W4A_PLAN_SHA256,
            "c1a9897517c63a294377ad9fcf6ebb851a519d9256f87840a5c61a425f46dfb9")

    def test_input_is_w3_identical(self):
        x4 = W4A.make_probe_w4a_input()
        x3 = W3.make_probe_w3_input()
        self.assertEqual(len(x4), 32768)
        self.assertEqual(x4, x3)
        self.assertEqual(hashlib.sha256(x4).hexdigest(),
                         "379fd6984b1cd456082b03f483d5bb79c3cc880b9c11b74d"
                         "3187ccb4de8db27c")

    def test_expected_oracle_all_8_rows(self):
        x = W4A.make_probe_w4a_input()
        out = W4A.simulate_probe_w4a(x)
        self.assertEqual(out.shape, (4096,))
        self.assertEqual(out.dtype, W4A.np.float32)
        y = out.tobytes()
        self.assertEqual(len(y), 16384)
        self.assertEqual(
            hashlib.sha256(y).hexdigest(),
            "66878cb4fcf7f42de1a594bf66d2b97fc77cc1bd937b3c1c59b07b232c3c44f2")
        for d in range(8):
            row = struct.unpack("<512f", y[d * 2048:(d + 1) * 2048])
            l0 = float(2 ** (d + 1))
            l1 = float(2 ** (d + 1) * (d + 2))
            self.assertEqual(row[0], l0, d)
            self.assertEqual(row[1], l1, d)
            self.assertTrue(all(v == 0.0 and math.copysign(1, v) > 0
                                for v in row[2:]), d)
        self.assertEqual(struct.unpack("<2f", y[7 * 2048:7 * 2048 + 8]),
                         (256.0, 2304.0))

    def test_candidate_rows_and_pair_map(self):
        x = W4A.make_probe_w4a_input()
        for d in range(8):
            (l0, ratio), want = next(
                ((k, v) for k, v in W4A.W4A_ROW_PAIR_MAP.items()
                 if v == "h1_row_%d" % d))
            h = W4A.simulate_probe_w4a_candidate_row(x, d, d)
            self.assertEqual((float(h[0]), float(h[1]) / float(h[0])),
                             (l0, ratio), d)
            self.assertEqual(want, "h1_row_%d" % d)
            # A different B row changes lane1 (distinct pair), proving the
            # nonlinear sentinel identifies B's offset.
            h2 = W4A.simulate_probe_w4a_candidate_row(x, d, (d + 1) % 8)
            self.assertNotEqual(bytes(h.tobytes()), bytes(h2.tobytes()), d)
        self.assertEqual(len(W4A.W4A_ROW_PAIR_MAP), 8)
        self.assertEqual(W4A.W4A_ROW_PAIR_MAP[(2.0, 2.0)], "h1_row_0")
        self.assertEqual(W4A.W4A_ROW_PAIR_MAP[(256.0, 9.0)], "h1_row_7")
        self.assertEqual(
            sorted(W4A.W4A_CLASSIFICATIONS),
            sorted(["h1_exact", "row_mismatch", "garbage_or_nan",
                    "zero_row", "missing_row", "short_output",
                    "oob_hang"]))

    def test_plan_shape_and_check(self):
        plan = W4A.gen_probe_w4a_plan(
            W2.elf_name_for_sha(W4A.W4A_ELF_SHA256))
        self.assertEqual(hashlib.sha256(plan.encode()).hexdigest(),
                         W4A.W4A_PLAN_SHA256)
        self.assertIn("# xmnpu P2-AB2b-W4a", plan)
        self.assertNotIn("P2-AB2b-W2", plan)
        self.assertNotIn("P2-AB2b-W3", plan)
        self.assertEqual(W4A.check_probe_w4a_plan(plan), [])
        self.assertEqual(len(plan.splitlines()), 10)
        self.assertEqual(plan.count("\nnode "), 1)
        self.assertIn("dispatch=8 traversal=0 shared=0x20000", plan)
        # Only dispatch differs from the W2 semantic lines.
        w2_plan = W2.gen_probe_w2_plan(
            W2.elf_name_for_sha(W2.W2_ELF_SHA256))
        sem = lambda p: [ln for ln in p.splitlines()
                         if not ln.startswith("#")]
        self.assertEqual(sem(plan), [ln.replace("dispatch=4", "dispatch=8")
                                     .replace("dispatch=2", "dispatch=8")
                                     for ln in sem(w2_plan)])

    def test_elf_reused_byte_for_byte(self):
        elfb, words = W2.build_probe_w2_elf()
        elfb4, words4 = W4A.build_probe_w4a_elf()
        self.assertEqual(elfb, elfb4)
        self.assertEqual(words, words4)
        self.assertEqual(len(elfb), 2656)
        self.assertEqual(len(words), 128)
        self.assertEqual(hashlib.sha256(elfb).hexdigest(),
                         W4A.W4A_ELF_SHA256)
        self.assertEqual(W4A.check_probe_w4a_words(words), [])
        self.assertEqual(Path(self.art, W2.elf_name_for_sha(
            W4A.W4A_ELF_SHA256)).read_bytes(), elfb)

    def test_contract_uniqueness(self):
        self.assertEqual(G.TEMPLATE_ELF_CONTRACTS.get(W4A.W4A_ELF_SHA256),
                         W2.W2_TEMPLATE)
        self.assertNotEqual(W4A.W4A_TEMPLATE, W2.W2_TEMPLATE)
        self.assertNotEqual(W4A.W4A_TEMPLATE, W3.W3_TEMPLATE)
        self.assertNotEqual(W4A.W4A_CONTRACT_NAME, W2.W2_CONTRACT_NAME)
        self.assertNotEqual(W4A.W4A_CONTRACT_NAME, W3.W3_CONTRACT_NAME)
        self.assertIn(W4A.W4A_TEMPLATE, G.TEMPLATE_CONTRACTS)
        self.assertIn(W2.W2_TEMPLATE, G.TEMPLATE_CONTRACTS)
        self.assertIn(W3.W3_TEMPLATE, G.TEMPLATE_CONTRACTS)
        self.assertEqual(G.AB2B_W4A_PLAN_SHA256, W4A.W4A_PLAN_SHA256)
        self.assertEqual(G.AB2B_W4A_DISPATCH, 8)
        self.assertEqual(G.AB2B_W4A_MARKER, "P2-AB2b-W4a")
        meta = json.loads(Path(self.art, "meta.json").read_text())
        contract = W4A.probe_w4a_contract(meta)
        self.assertEqual(contract["name"], W4A.W4A_CONTRACT_NAME)
        self.assertEqual(contract["template"], W4A.W4A_TEMPLATE)
        self.assertEqual(contract["elf_sha256"], W4A.W4A_ELF_SHA256)
        self.assertEqual(contract["plan_sha256"], W4A.W4A_PLAN_SHA256)
        self.assertEqual(contract["marker"], W4A.W4A_MARKER)
        self.assertEqual(contract["undefined_rows"], [])
        self.assertEqual(contract["classification"],
                         list(W4A.W4A_CLASSIFICATIONS))
        self.assertEqual(contract["reuses_elf_of"], W2.W2_CONTRACT_NAME)

    def test_guard_structural_negatives_use_w4a_codes(self):
        base_rc, base_out = self._guard_plan(self.plan_text)
        self.assertEqual(base_rc, 0, base_out)
        self.assertEqual(_codes(base_out), set())
        cases = [
            ("# tamper\n", "PLAN_AB2B_W4A_SHA"),
            ("arg=u32:0 block=512", "PLAN_AB2B_W4A_ARGS"),
            ("arg=tma:b:3:1:512,8,1:512,8,1,1:512,8,1,1",
             "PLAN_AB2B_W4A_TMA"),
            ("arg=u32:0 arg=u32:0", "PLAN_AB2B_W4A_U32"),
            ("buf ab 32768 zero", "PLAN_AB2B_W4A_BUFFER"),
            ("dispatch=8 traversal=0", "PLAN_AB2B_W4A_LAUNCH"),
            ("subbuf b ab 16384 16384", "PLAN_AB2B_W4A_LAYOUT"),
        ]
        replacements = {
            "arg=u32:0 block=512":
                "arg=u32:0 arg=u32:0 block=512",
            "arg=tma:b:3:1:512,8,1:512,8,1,1:512,8,1,1":
                "arg=tma:b:3:1:512,8,1:512,8,1,2:512,8,1,1",
            "arg=u32:0 arg=u32:0": "arg=u32:1 arg=u32:0",
            "buf ab 32768 zero": "buf ab 16384 zero",
            "dispatch=8 traversal=0": "dispatch=4 traversal=0",
            "subbuf b ab 16384 16384": "subbuf b ab 16384 8192",
        }
        for token, code in cases:
            with self.subTest(code=code):
                if token.startswith("#"):
                    mutated = self.plan_text + token
                else:
                    mutated = self._mutated(token, replacements[token])
                rc, out = self._guard_plan(mutated)
                self.assertNotEqual(rc, 0, out)
                self.assertIn(code, _codes(out), out)
                self.assertFalse(any(c.startswith("PLAN_AB2B_W2_")
                                     or c.startswith("PLAN_AB2B_W3_")
                                     for c in re.findall(
                                         r"PLAN_AB2B_W[23]_[A-Z0-9_]+", out)),
                                 out)

    def test_guard_elf_sha_binding(self):
        d = self._tmpdir("elfsha_")
        token = W2.elf_name_for_sha(W2.W2_ELF_SHA256)
        Path(d, token).write_bytes(W2.build_probe_w2_elf()[0] + b"\x00")
        Path(d, "probe.xkg").write_text(self.plan_text)
        rc, out = _run([GUARD, "plan", "--elf-root", d,
                        str(Path(d, "probe.xkg"))])
        self.assertNotEqual(rc, 0, out)
        self.assertIn("PLAN_AB2B_W4A_ELF_SHA", _codes(out), out)
        self.assertNotIn("PLAN_AB2B_W2_", out)
        self.assertNotIn("PLAN_AB2B_W3_", out)

    def test_w4a_plan_cannot_claim_w2_contract(self):
        mutated = self._mutated("# xmnpu P2-AB2b-W4a",
                                "# xmnpu P2-AB2b-W2")
        rc, out = self._guard_plan(mutated)
        self.assertNotEqual(rc, 0, out)
        self.assertIn("PLAN_AB2B_W2_SHA", out)
        self.assertNotIn("PLAN_AB2B_W4A_SHA", _codes(out))
        # W4a marker must still be required for the W4a plan gate: a plan
        # with neither marker falls to the W2 structural branch and fails.
        mutated2 = self._mutated("# xmnpu P2-AB2b-W4a", "# xmnpu probe")
        rc2, out2 = self._guard_plan(mutated2)
        self.assertNotEqual(rc2, 0, out2)

    def test_template_validation_on_w4a_contract(self):
        _, words = W2.build_probe_w2_elf()
        rep = G.validate_template_words(words, W4A.W4A_TEMPLATE,
                                        name=W4A.W4A_KERNEL)
        self.assertTrue(rep.ok, [f.code for f in rep.errors])
        self.assertFalse([f for f in rep.findings
                          if f.code.startswith("TEMPLATE_")])


class TestW4AArtifactsAndGuard(W4ABase):
    def test_emit_check_cli(self):
        rc, out = _run([GEN, "--check", "--out-dir", self.art])
        self.assertEqual(rc, 0, out)
        self.assertIn("AB2bW4a CHECK: OK", out)
        self.assertRegex(out, r"PASS \(strict=True errors=0\b.*waived=11")
        self.assertRegex(out, r"FAIL \(strict=True errors=11\b")
        self.assertIn("--no-waiver negative=11 FAIL", out)

    def test_emit_is_deterministic(self):
        other = os.path.join(self.tmp, "art2")
        rc, out = _run([GEN, "--emit", "--out-dir", other])
        self.assertEqual(rc, 0, out)
        names = sorted(os.listdir(self.art))
        self.assertEqual(names, sorted(os.listdir(other)))
        self.assertIn("meta.json", names)
        self.assertIn("SHA256SUMS", names)
        for n in names:
            self.assertEqual(Path(self.art, n).read_bytes(),
                             Path(other, n).read_bytes(), n)
        meta = json.loads(Path(self.art, "meta.json").read_text())
        self.assertIs(meta.get("device_verified"), False)
        self.assertEqual(meta["sha256"], W4A.W4A_ELF_SHA256)
        self.assertEqual(meta["plan_sha256"], W4A.W4A_PLAN_SHA256)
        self.assertEqual(meta["input_sha256"],
                         "379fd6984b1cd456082b03f483d5bb79c3cc880b9c11b74d"
                         "3187ccb4de8db27c")
        self.assertEqual(meta["expected_sha256"],
                         "66878cb4fcf7f42de1a594bf66d2b97fc77cc1bd937b3c1"
                         "c59b07b232c3c44f2")
        self.assertEqual(meta["compare_bytes"], 16384)
        self.assertEqual(meta["undefined_rows"], [])
        self.assertEqual(meta["plan"]["dispatch"], 8)
        sums = Path(self.art, "SHA256SUMS").read_text()
        for ln in sums.splitlines():
            if not ln.strip():
                continue
            digest, name = ln.split(None, 1)
            name = name.strip()
            self.assertEqual(hashlib.sha256(
                Path(self.art, name).read_bytes()).hexdigest(), digest, name)

    def test_artifact_check_detects_tamper(self):
        self.assertEqual(W4A.check_probe_w4a_artifacts(self.art), [])
        bad = os.path.join(self.tmp, "art_bad")
        shutil.copytree(self.art, bad)
        plan_path = Path(bad, W4A.W4A_STEM + ".xkg")
        plan_path.write_text(plan_path.read_text() + "# tamper\n")
        self.assertTrue(W4A.check_probe_w4a_artifacts(bad))
        meta = json.loads(Path(self.art, "meta.json").read_text())
        self.assertEqual(W4A.probe_w4a_check_contract_meta(meta), [])
        meta2 = dict(meta)
        meta2["plan_sha256"] = "0" * 64
        self.assertTrue(W4A.probe_w4a_check_contract_meta(meta2))

    def test_guard_strict_and_no_waiver(self):
        plan_path = os.path.join(self.art, W4A.W4A_STEM + ".xkg")
        rc, out = _run([GUARD, "plan", "--summary", "--elf-root",
                        self.art, plan_path])
        self.assertEqual(rc, 0, out)
        self.assertRegex(out, r"PASS \(strict=True errors=0\b.*waived=11")
        self.assertNotIn("PLAN_AB2B_W4A_", out)
        rc2, out2 = _run([GUARD, "plan", "--summary", "--no-waiver",
                          "--elf-root", self.art, plan_path])
        self.assertNotEqual(rc2, 0)
        self.assertRegex(out2, r"FAIL \(strict=True errors=11\b")

    def test_guard_reports_waiver_codes_2_and_9(self):
        rep = G.validate_plan(
            os.path.join(self.art, W4A.W4A_STEM + ".xkg"),
            elf_root=self.art)
        self.assertEqual(rep.waivers["ISA_CTRL_UNVERIFIED"]["count"], 2)
        self.assertEqual(rep.waivers["ISA_SYNC_UNVERIFIED"]["count"], 9)
        self.assertEqual(rep.waived_count, 11)
        self.assertTrue(rep.ok, [f.code for f in rep.errors])
        self.assertEqual([f.code for f in rep.errors
                          if f.code.startswith("PLAN_AB2B_W4A_")], [])


class TestW4ARunner(W4ABase):
    def test_runner_pins_match_emitted_artifacts(self):
        for name, (size, sha) in R4.PINNED.items():
            data = Path(self.art, name).read_bytes()
            self.assertEqual(len(data), size, name)
            self.assertEqual(hashlib.sha256(data).hexdigest(), sha, name)
        self.assertEqual(R4.check_artifacts(self.art), [])
        problems, guard_out = R4.preflight_problems(self.art)
        self.assertEqual(problems, [], guard_out)

    def test_runner_check_cli(self):
        rc, out = _run([RUNNER, "--check", "--art-dir", self.art])
        self.assertEqual(rc, 0, out)
        self.assertIn("TMA PROBE-AB2b-W4a RUN PRECHECK: PASS", out)
        self.assertRegex(out, r"PASS \(strict=True errors=0\b.*waived=11")

    def test_runner_check_detects_tamper(self):
        bad = os.path.join(self.tmp, "run_bad")
        shutil.copytree(self.art, bad)
        inp = Path(bad, R4.INPUT_NAME)
        data = bytearray(inp.read_bytes())
        data[0] ^= 0x01
        inp.write_bytes(bytes(data))
        self.assertTrue(R4.check_artifacts(bad))
        self.assertTrue(R4.preflight_problems(bad))

    def test_runner_refuses_run_without_confirm(self):
        rc, out = _run([RUNNER, "--run", "--art-dir", self.art])
        self.assertEqual(rc, 3, out)
        self.assertIn("confirm-window", out)
        self.assertFalse(list(Path(self.tmp).glob(
            "evidence_tma_probe_ab2b_w4a_*")))

    def test_runner_refuses_multiple_modes(self):
        rc, out = _run([RUNNER, "--check", "--dry-run",
                        "--art-dir", self.art])
        self.assertEqual(rc, 2, out)

    def test_runner_dry_run_no_device_no_evidence(self):
        ev_parent = os.path.join(self.tmp, "dry_ev")
        rc, out = _run([RUNNER, "--dry-run", "--art-dir", self.art,
                        "--evidence-parent", ev_parent,
                        "--timestamp", "20260101_000000"])
        self.assertEqual(rc, 0, out)
        self.assertIn("AB2b-W4a DRY-RUN (NO ADB COMMAND IS EXECUTED)", out)
        self.assertIn("classification: h1_exact,", out)
        self.assertIn("remote_runner_sha256=", out)
        self.assertIn("verified INSIDE lock", out)
        self.assertNotIn("recorded only", out)
        self.assertIn("out[0:16384]", out)
        self.assertFalse(os.path.exists(ev_parent))
        self.assertFalse(os.path.exists(os.path.join(
            self.tmp, "evidence_tma_probe_ab2b_w4a_20260101_000000")))

    def test_run_script_shape(self):
        remote = "/data/local/tmp/fsr4_npu/xmnpu/" \
                 "p2gemm_tma_probe_ab2b_w4a_20260101_000000"
        script = R4._run_script(remote)
        self.assertIn("command exec 0< /data/local/tmp/fsr4_npu/.devlock || "
                      "{ echo RUNNER_RC=91; exit 91; }", script)
        self.assertIn("flock -x 0 || { echo RUNNER_RC=92; exit 92; }",
                      script)
        self.assertIn("|| { echo RUNNER_RC=93; exit 93; }", script)
        self.assertIn("RUNNER_SHA256=MISSING", script)
        self.assertIn(R4.REMOTE_RUNNER_SHA256, script)
        self.assertIn("RUNNER_SHA_MISMATCH=1", script)
        self.assertIn("timeout 30 ../xmnpu_kgraph_run", script)
        self.assertIn("--plan %s" % R4.PLAN_NAME, script)
        self.assertIn("--in-file ab:%s" % R4.INPUT_NAME, script)
        self.assertIn("--out-file c:%s" % R4.OUT_NAME, script)
        self.assertIn("RUNNER_RC=$rc", script)
        self.assertNotIn("retry", script.lower())
        # Lock and SHA gate must precede the kernel run (Q45 G1).
        self.assertLess(script.index("flock -x 0"),
                        script.index("sha256sum"))
        self.assertLess(script.index("sha256sum"),
                        script.index("timeout 30"))
        self.assertLess(script.index('printf') if 'printf' in script
                        else script.index("echo RUNNER_SHA_VERIFIED=1"),
                        script.index("timeout 30"))
        self.assertIn("--in-file ab:", script)
        self.assertIn("--out-file c:", script)

    def test_timestamp_validation(self):
        R4.validate_timestamp("20260101_000000")
        for bad_t in ("", "2026-01-01", "20260101_00000", "../x"):
            with self.assertRaises(ValueError):
                R4.validate_timestamp(bad_t)

    def _expected(self):
        return W4A.simulate_probe_w4a(
            W4A.make_probe_w4a_input()).tobytes()

    def test_classify_all_rows(self):
        exp = self._expected()
        diag = R4.classify_output(exp, exp)
        self.assertEqual(diag["classification"], "h1_exact")
        self.assertTrue(diag["all_match"])
        self.assertEqual(len(diag["rows"]), 8)
        for d, row in enumerate(diag["rows"]):
            self.assertEqual(row["classification"], "h1_exact", d)
            self.assertEqual(row["L"], float(2 ** (d + 1)), d)
            self.assertEqual(row["R"], float(d + 2), d)
            self.assertEqual(row["observed_h1_pair"], "h1_row_%d" % d)
        # Wrong A row -> row_mismatch.
        bad = bytearray(exp)
        struct.pack_into("<f", bad, 3 * 2048, 1.0)
        d = R4.classify_output(bytes(bad), exp)
        self.assertEqual(d["classification"], "row_mismatch")
        self.assertEqual(d["rows"][3]["classification"], "row_mismatch")
        # NaN row -> garbage_or_nan.
        bad = bytearray(exp)
        struct.pack_into("<f", bad, 5 * 2048, float("nan"))
        self.assertEqual(R4.classify_output(bytes(bad), exp)["classification"],
                         "garbage_or_nan")
        # Zero row -> zero_row.
        bad = bytearray(exp)
        bad[2 * 2048:3 * 2048] = b"\x00" * 2048
        self.assertEqual(R4.classify_output(bytes(bad), exp)["classification"],
                         "zero_row")
        # Short output -> missing_row for absent rows.
        d = R4.classify_output(exp[:8192], exp)
        self.assertTrue(d["short_output"])
        self.assertEqual(d["classification"], "short_output")
        self.assertEqual(d["missing_rows"], [4, 5, 6, 7])
        # None (no pull) -> oob_hang.
        self.assertEqual(R4.classify_output(None, exp)["classification"],
                         "oob_hang")

    def test_compare_output_requires_full_size_and_exact_all_rows(self):
        exp = self._expected()
        self.assertTrue(R4.compare_output(exp, exp, True))
        self.assertFalse(R4.compare_output(exp, exp, False))
        self.assertFalse(R4.compare_output(exp[:8192], exp, True))
        wrong = bytearray(exp)
        wrong[16383] ^= 0x01
        self.assertFalse(R4.compare_output(bytes(wrong), exp, True))

    # ---- device failure paths via monkeypatched SD (no adb/su) ----------
    def _fake_health(self):
        return {"ok": True, "boot_id": R4.SD.EXPECTED_BOOT_ID,
                "uptime": "100.00 0.00", "id": "uid=0(root)",
                "problems": []}

    def _run_mocked(self, adb_impl, timestamp="20260101_000000"):
        ev_parent = self._tmpdir("ev_")
        with mock.patch.object(R4.SD, "adb", side_effect=adb_impl), \
                mock.patch.object(R4.SD, "device_health",
                                  side_effect=lambda: self._fake_health()):
            res = R4.run_once(timestamp=timestamp,
                              evidence_parent=ev_parent, guard_out="",
                              art_dir=self.art)
        return res, ev_parent

    def _run_mocked_with_health(self, adb_impl, health_seq,
                                timestamp="20260101_000000"):
        ev_parent = self._tmpdir("ev_")
        with mock.patch.object(R4.SD, "adb", side_effect=adb_impl), \
                mock.patch.object(R4.SD, "device_health",
                                  side_effect=health_seq):
            res = R4.run_once(timestamp=timestamp,
                              evidence_parent=ev_parent, guard_out="",
                              art_dir=self.art)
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
                "RUNNER_RC=%d\n" % (R4.REMOTE_RUNNER_SHA256, rc))

    def test_success_path_evidence(self):
        adb, calls = self._ok_adb(self._verified_runner_out(0),
                                  pulled=self._expected())
        res, ev_parent = self._run_mocked(adb)
        self.assertTrue(res["ok"], res.get("error"))
        self.assertEqual(res["attempts"], 1)
        self.assertIs(res["retry"], False)
        self.assertIs(res["variant_switch"], False)
        self.assertEqual(res["undefined_rows"], [])
        self.assertTrue(res["remote_runner_sha_verified"])
        self.assertEqual(res["classification"], "h1_exact")
        self.assertTrue(res["match"])
        ev = Path(res["evidence_dir"])
        for name in ("result.json", "out.bin", "runner.txt",
                     "health_before.json", "health_after.json",
                     "guard_summary.txt", "sha256sums.txt",
                     R4.RUN_SCRIPT_NAME):
            self.assertTrue((ev / name).is_file(), name)
        self.assertFalse((ev / "FROZEN.json").exists())
        result = json.loads((ev / "result.json").read_text())
        self.assertEqual(result["attempts"], 1)
        self.assertEqual(result["compare_range"], "out[0:16384]")
        self.assertEqual(len(result["rows"]), 8)
        # Cleanup only this round's timestamp directory.
        rm_calls = [c for c in calls if c[0] == "shell"
                    and c[1].startswith("rm -rf")]
        self.assertEqual(len(rm_calls), 1)
        self.assertIn(res["remote_dir"], rm_calls[0][1])

    def test_fail_closed_on_runner_sha_mismatch(self):
        out = ("LOCK_ACQUIRED=1\n"
               "RUNNER_SHA256=%s\n"
               "RUNNER_SHA_MISMATCH=1\n"
               "RUNNER_RC=95\n" % ("0" * 64))
        adb, calls = self._ok_adb(out)
        res, _ = self._run_mocked(adb)
        self.assertFalse(res["ok"])
        self.assertEqual(res["failed_at"], "remote_runner_sha")
        self.assertFalse(res["remote_runner_sha_verified"])
        ev = Path(res["evidence_dir"])
        self.assertTrue((ev / "FROZEN.json").is_file())
        self.assertFalse((ev / "out.bin").exists())
        self.assertEqual(res["attempts"], 1)
        self.assertEqual(res["retry"], False)
        self.assertTrue(res["cleanup"]["ok"])

    def test_fail_closed_on_missing_runner_sha(self):
        out = "LOCK_ACQUIRED=1\nRUNNER_SHA256=MISSING\nRUNNER_RC=94\n"
        adb, _ = self._ok_adb(out)
        res, _ = self._run_mocked(adb)
        self.assertFalse(res["ok"])
        self.assertEqual(res["failed_at"], "remote_runner_sha")
        self.assertTrue((Path(res["evidence_dir"]) / "FROZEN.json").is_file())

    def test_fail_closed_on_garbage_output(self):
        exp = bytearray(self._expected())
        struct.pack_into("<f", exp, 4 * 2048, float("nan"))
        adb, _ = self._ok_adb(self._verified_runner_out(0), pulled=bytes(exp))
        res, _ = self._run_mocked(adb)
        self.assertFalse(res["ok"])
        self.assertEqual(res["failed_at"], "compare")
        self.assertEqual(res["classification"], "garbage_or_nan")
        self.assertTrue((Path(res["evidence_dir"]) / "FROZEN.json").is_file())

    def test_fail_closed_on_timeout(self):
        adb, _ = self._ok_adb(self._verified_runner_out(124))
        res, _ = self._run_mocked(adb)
        self.assertFalse(res["ok"])
        self.assertEqual(res["failed_at"], "runner")
        self.assertEqual(res["classification"], "oob_hang")
        self.assertTrue((Path(res["evidence_dir"]) / "FROZEN.json").is_file())

    def test_fail_closed_on_short_output(self):
        adb, _ = self._ok_adb(self._verified_runner_out(0),
                              pulled=self._expected()[:8192])
        res, _ = self._run_mocked(adb)
        self.assertFalse(res["ok"])
        self.assertEqual(res["classification"], "short_output")
        self.assertEqual(res["output_size_ok"], False)
        self.assertTrue((Path(res["evidence_dir"]) / "FROZEN.json").is_file())

    def test_mkdir_collision_does_not_remove_existing_dir(self):
        calls = []

        def adb(*args, **kwargs):
            calls.append(args)
            if args[0] == "shell" and args[1].startswith("mkdir"):
                return 1, "mkdir: exists"
            return 0, ""

        res, ev_parent = self._run_mocked(adb)
        self.assertFalse(res["ok"])
        self.assertEqual(res["failed_at"], "mkdir")
        self.assertTrue((Path(res["evidence_dir"]) / "FROZEN.json").is_file())
        self.assertFalse([c for c in calls if c[0] == "shell"
                          and c[1].startswith("rm -rf")])
        ev = Path(res["evidence_dir"])
        self.assertTrue((ev / "FROZEN.json").is_file())
        self.assertTrue((ev / "result.json").is_file())

    def test_existing_evidence_dir_refused(self):
        ev_parent = self._tmpdir("evdup_")
        ts = "20260101_000000"
        os.makedirs(os.path.join(
            ev_parent, "evidence_tma_probe_ab2b_w4a_" + ts))
        with self.assertRaises(RuntimeError):
            R4.run_once(timestamp=ts, evidence_parent=ev_parent,
                        guard_out="", art_dir=self.art)

    # ---- Q53 P2 fixes: precondition labels, health negatives, dead code ---
    def _assert_frozen_failure(self, res, failed_at, classification=None):
        self.assertFalse(res["ok"])
        self.assertEqual(res["failed_at"], failed_at)
        if classification is None:
            self.assertIsNone(res["classification"])
        else:
            self.assertEqual(res["classification"], classification)
        self.assertFalse(res["match"])
        self.assertEqual(res["attempts"], 1)
        self.assertIs(res["retry"], False)
        ev = Path(res["evidence_dir"])
        self.assertTrue((ev / "FROZEN.json").is_file())
        self.assertFalse((ev / "out.bin").exists())

    def test_run_script_precondition_rc_echoes(self):
        remote = R4.remote_dir_for("20260101_000000")
        script = R4._run_script(remote)
        lock = shlex.quote(R4.SD.DEV_LOCK)
        self.assertIn(
            "command exec 0< %s || { echo RUNNER_RC=91; exit 91; }" % lock,
            script)
        self.assertIn(
            "flock -x 0 || { echo RUNNER_RC=92; exit 92; }", script)
        self.assertIn(
            "cd %s || { echo RUNNER_RC=93; exit 93; }"
            % shlex.quote(remote), script)
        self.assertIn("echo RUNNER_RC=94", script)
        self.assertIn("RUNNER_RC=95", script)
        self.assertIn("RUNNER_RC=$rc", script)
        self.assertLess(script.index("echo RUNNER_RC=91"),
                        script.index("flock -x 0"))
        self.assertLess(script.index("echo RUNNER_RC=92"),
                        script.index("echo LOCK_ACQUIRED=1"))
        self.assertLess(script.index("echo RUNNER_RC=93"),
                        script.index("sha256sum"))
        # The generated script must still parse as POSIX sh.
        d = self._tmpdir("script_")
        path = os.path.join(d, "run.sh")
        Path(path).write_text(script)
        cp = subprocess.run(["sh", "-n", path], capture_output=True,
                            text=True, timeout=10)
        self.assertEqual(cp.returncode, 0, cp.stderr)

    def test_fail_closed_on_health_before_failure(self):
        bad = {"ok": False, "boot_id": R4.SD.EXPECTED_BOOT_ID,
               "uptime": "100.00 0.00", "id": "uid=0(root)",
               "problems": ["adb devices did not list device"]}
        adb_mock = mock.Mock(return_value=(0, ""))
        ev_parent = self._tmpdir("ev_")
        with mock.patch.object(R4.SD, "adb", adb_mock), \
                mock.patch.object(R4.SD, "device_health", return_value=bad):
            res = R4.run_once(timestamp="20260101_000000",
                              evidence_parent=ev_parent, guard_out="",
                              art_dir=self.art)
        self.assertFalse(res["ok"])
        self.assertEqual(res["failed_at"], "health_before")
        self.assertIsNone(res["classification"])
        self.assertEqual(res["attempts"], 0)
        self.assertTrue(res["cleanup"]["skipped"])
        self.assertIn("adb devices did not list", res["error"])
        # Zero device calls/writes: health_before failed before any adb use.
        self.assertEqual(adb_mock.call_count, 0)
        ev = Path(res["evidence_dir"])
        self.assertTrue((ev / "FROZEN.json").is_file())
        self.assertFalse((ev / "out.bin").exists())

    def test_fail_closed_on_boot_id_mismatch(self):
        bad = self._fake_health()
        bad["boot_id"] = "00000000-0000-0000-0000-000000000000"
        adb_mock = mock.Mock(return_value=(0, ""))
        ev_parent = self._tmpdir("ev_")
        with mock.patch.object(R4.SD, "adb", adb_mock), \
                mock.patch.object(R4.SD, "device_health", return_value=bad):
            res = R4.run_once(timestamp="20260101_000000",
                              evidence_parent=ev_parent, guard_out="",
                              art_dir=self.art)
        self.assertFalse(res["ok"])
        self.assertEqual(res["failed_at"], "health_before")
        self.assertIsNone(res["classification"])
        self.assertIn("boot_id", res["error"])
        self.assertEqual(adb_mock.call_count, 0)
        self.assertTrue((Path(res["evidence_dir"]) / "FROZEN.json").is_file())

    def test_fail_closed_on_health_after_failure(self):
        adb, calls = self._ok_adb(self._verified_runner_out(0),
                                  pulled=self._expected())
        bad_after = {"ok": False, "boot_id": R4.SD.EXPECTED_BOOT_ID,
                     "uptime": "101.00 0.00", "id": "uid=0(root)",
                     "problems": ["root uid=0 missing: ''"]}
        res, _ = self._run_mocked_with_health(
            adb, [self._fake_health(), bad_after])
        self.assertFalse(res["ok"])
        self.assertEqual(res["failed_at"], "health_after")
        self.assertIn("root uid=0 missing", res["error"])
        self.assertTrue(res["cleanup"]["ok"])
        ev = Path(res["evidence_dir"])
        self.assertTrue((ev / "FROZEN.json").is_file())
        self.assertTrue((ev / "health_after.json").is_file())

    def test_fail_closed_on_transition_anomaly(self):
        good = self._fake_health()
        cases = {
            "boot_id_changed": dict(
                good, boot_id="00000000-0000-0000-0000-000000000000",
                uptime="101.00 0.00"),
            "uptime_regressed": dict(good, uptime="50.00 0.00"),
            "root_lost": dict(good, id="uid=2000(shell)",
                              uptime="101.00 0.00"),
        }
        for kind, after in cases.items():
            with self.subTest(kind=kind):
                adb, calls = self._ok_adb(
                    self._verified_runner_out(0), pulled=self._expected())
                res, _ = self._run_mocked_with_health(
                    adb, [self._fake_health(), after])
                self.assertFalse(res["ok"])
                self.assertEqual(res["failed_at"], "health_after")
                self.assertTrue(res["transition_problems"])
                self.assertIn(kind.split("_")[0],
                              " ".join(res["transition_problems"]).lower())
                self.assertTrue(res["cleanup"]["ok"])
                ev = Path(res["evidence_dir"])
                self.assertTrue((ev / "FROZEN.json").is_file())

    def test_fail_closed_on_runner_sha_mismatch_95(self):
        out = ("LOCK_ACQUIRED=1\n"
               "RUNNER_SHA256=%s\n"
               "RUNNER_SHA_MISMATCH=1\n"
               "RUNNER_RC=95\n" % ("0" * 64))
        adb, calls = self._ok_adb(out)
        res, _ = self._run_mocked(adb)
        self._assert_frozen_failure(res, "remote_runner_sha")
        self.assertIn("RUNNER_RC=95", res["error"])
        self.assertIn("mismatch=True", res["error"])
        self.assertFalse(res["remote_runner_sha_verified"])
        self.assertEqual([c for c in calls if c[0] == "pull"], [])
        self.assertTrue(res["cleanup"]["ok"])

    def test_fail_closed_on_missing_runner_sha_94(self):
        out = "LOCK_ACQUIRED=1\nRUNNER_SHA256=MISSING\nRUNNER_RC=94\n"
        adb, calls = self._ok_adb(out)
        res, _ = self._run_mocked(adb)
        self._assert_frozen_failure(res, "remote_runner_sha")
        self.assertIn("RUNNER_RC=94", res["error"])
        self.assertIn("missing=True", res["error"])
        self.assertFalse(res["remote_runner_sha_verified"])
        self.assertEqual([c for c in calls if c[0] == "pull"], [])
        self.assertTrue(res["cleanup"]["ok"])

    def test_fail_closed_on_lock_open_failure_91(self):
        adb, calls = self._ok_adb("RUNNER_RC=91\n")
        res, _ = self._run_mocked(adb)
        self._assert_frozen_failure(res, "lock")
        self.assertIn("RUNNER_RC=91", res["error"])
        self.assertIn(".devlock", res["error"])
        self.assertFalse(res["runner"]["lock_acquired"])
        self.assertEqual([c for c in calls if c[0] == "pull"], [])
        self.assertTrue(res["cleanup"]["ok"])

    def test_fail_closed_on_flock_failure_92(self):
        adb, calls = self._ok_adb("RUNNER_RC=92\n")
        res, _ = self._run_mocked(adb)
        self._assert_frozen_failure(res, "lock")
        self.assertIn("RUNNER_RC=92", res["error"])
        self.assertIn("flock", res["error"])
        self.assertEqual([c for c in calls if c[0] == "pull"], [])
        self.assertTrue(res["cleanup"]["ok"])

    def test_fail_closed_on_cd_failure_93(self):
        adb, calls = self._ok_adb("LOCK_ACQUIRED=1\nRUNNER_RC=93\n")
        res, _ = self._run_mocked(adb)
        self._assert_frozen_failure(res, "precheck")
        self.assertIn("RUNNER_RC=93", res["error"])
        self.assertIn("cd", res["error"])
        self.assertTrue(res["runner"]["lock_acquired"])
        self.assertEqual([c for c in calls if c[0] == "pull"], [])
        self.assertTrue(res["cleanup"]["ok"])

    def test_fail_closed_on_no_runner_rc_without_lock(self):
        adb, calls = self._ok_adb("")
        res, _ = self._run_mocked(adb)
        self._assert_frozen_failure(res, "lock")
        self.assertIn("LOCK_ACQUIRED absent", res["error"])
        self.assertIsNone(res["runner"]["rc"])
        self.assertFalse(res["runner"]["lock_acquired"])
        self.assertEqual([c for c in calls if c[0] == "pull"], [])
        self.assertTrue(res["cleanup"]["ok"])

    def test_dead_code_cleanup(self):
        params = list(inspect.signature(R4.classify_output).parameters)
        self.assertEqual(params, ["got", "expected"])
        self.assertFalse(hasattr(R4, "VALID_OUTPUT_BYTES"))
        exp = self._expected()
        self.assertEqual(R4.classify_output(exp, exp)["classification"],
                         "h1_exact")
        # The generator's frozen meta constant is a contract field, kept.
        self.assertEqual(W4A.W4A_VALID_OUTPUT_BYTES, 16384)


if __name__ == "__main__":
    unittest.main(verbosity=2)
