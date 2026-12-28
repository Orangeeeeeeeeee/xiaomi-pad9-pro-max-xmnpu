#!/usr/bin/env python3
"""Offline tests for P2-AB2b-W3 (nonlinear sentinel probe, W2 ELF reuse).

Host-only.  Never invokes adb/su and never runs ``--run``; all device paths
are exercised only through ``--check``/``--dry-run`` refusals.  Run:

    tools/mlvenv/bin/python tools/test_xmnpu_p2_tma_probe_w3.py -v
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import xmnpu_guard as G  # noqa: E402
import xmnpu_p2_tma_probe_w2 as W2  # noqa: E402
import xmnpu_p2_tma_probe_w3 as W3  # noqa: E402
import xmnpu_p2_tma_probe_w3_run as R3  # noqa: E402

GUARD = str(TOOLS / "xmnpu_guard.py")
GEN = str(TOOLS / "xmnpu_p2_tma_probe_w3.py")
RUNNER = str(TOOLS / "xmnpu_p2_tma_probe_w3_run.py")


def _run(args, timeout=300):
    cp = subprocess.run([sys.executable, *args], capture_output=True,
                        text=True, timeout=timeout)
    return cp.returncode, (cp.stdout or "") + (cp.stderr or "")


def _codes(out: str) -> set[str]:
    return set(re.findall(r"PLAN_AB2B_W[23]_[A-Z0-9_]+", out))


class W3Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="w3_test_")
        cls.art = os.path.join(cls.tmp, "art")
        rc, out = _run([GEN, "--emit", "--out-dir", cls.art])
        if rc != 0:
            raise AssertionError("emit failed: %s\n%s" % (rc, out))
        cls.plan_text = Path(cls.art, W3.W3_STEM + ".xkg").read_text()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _tmpdir(self, name=""):
        d = tempfile.mkdtemp(prefix=name, dir=self.tmp)
        return d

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


class TestW3Contract(W3Base):
    def test_constants_and_geometry(self):
        self.assertEqual(W3.W3_ELF_SHA256, W2.W2_ELF_SHA256)
        self.assertEqual(
            W3.W3_ELF_SHA256,
            "1b34824c652308daf280cb72bca5183ac94d4768bf518ed68ccb3b79dd2aa91b")
        self.assertEqual(W3.W3_KERNEL, "ProbeAb2bW2D2K1N512F32")
        self.assertEqual(W3.W3_TOTAL_WORDS, 128)
        self.assertEqual(W3.W3_DISPATCH, 2)
        self.assertEqual(W3.W3_K, 1)
        self.assertEqual(W3.W3_BLOCK, 512)
        self.assertEqual(W3.W3_SHARED, 0x20000)
        self.assertEqual(W3.W3_TRAVERSAL, 0)
        self.assertEqual((W3.W3_A_WINDOW_START, W3.W3_A_WINDOW_END),
                         (0, 0x800))
        self.assertEqual((W3.W3_B_WINDOW_START, W3.W3_B_WINDOW_END),
                         (0x8000, 0xC000))
        self.assertEqual((W3.W3_C_WINDOW_START, W3.W3_C_WINDOW_END),
                         (0x4000, 0x4800))
        self.assertEqual(W3.W3_EXPECTED_BYTES, 4096)
        self.assertEqual(W3.W3_OUTPUT_BYTES, 16384)
        self.assertEqual(W3.W3_INPUT_BYTES, 32768)
        self.assertEqual(W3.check_probe_w3_geometry(), [])
        self.assertNotEqual(W3.W3_STAGE, W2.W2_STAGE)
        self.assertEqual(W3.W3_MARKER, "P2-AB2b-W3")
        self.assertNotEqual(W3.W3_PLAN_SHA256, W2.W2_PLAN_SHA256)

    def test_sentinel_values(self):
        x = W3.make_probe_w3_input()
        self.assertEqual(len(x), 32768)
        a, b = W3.unpack_probe_w3(x)
        self.assertEqual(a.shape, (8, 512))
        self.assertEqual(b.shape, (8, 512))
        for d in range(8):
            self.assertEqual(float(a[d, 0]), float(2 ** (d + 1)))
            self.assertEqual(float(b[d, 0]), 1.0)
            self.assertEqual(float(b[d, 1]), float(d + 2))
        self.assertEqual(float(np_sum(a[:, 2:])), 0.0)
        self.assertEqual(float(np_sum(b[:, 2:])), 0.0)
        # No collisions: every (row, lane) sentinel value unique by lane.
        self.assertEqual(len(set(a[:, 0].tolist())), 8)
        self.assertEqual(len(set(b[:, 1].tolist())), 8)
        self.assertEqual(W3.make_probe_w3_input(), x)

    def test_expected_oracle(self):
        x = W3.make_probe_w3_input()
        out = W3.simulate_probe_w3(x)
        self.assertEqual(out.shape, (1024,))
        self.assertEqual(out.dtype, W3.np.float32)
        row0 = out[:512].tobytes()
        row1 = out[512:].tobytes()
        y = out.tobytes()
        self.assertEqual(len(y), 4096)
        self.assertEqual(hashlib.sha256(y).hexdigest(),
                         "8d77a91b9d90a46700b2a465ce277d100a96a93b91f710ab"
                         "df6bdbb0d7ef3a8b")
        self.assertEqual(hashlib.sha256(x).hexdigest(),
                         "379fd6984b1cd456082b03f483d5bb79c3cc880b9c11b74d"
                         "3187ccb4de8db27c")
        v0 = struct.unpack("<512f", row0)
        v1 = struct.unpack("<512f", row1)
        self.assertEqual(v0[:4], (2.0, 4.0, 0.0, 0.0))
        self.assertEqual(v1[:4], (4.0, 12.0, 0.0, 0.0))
        self.assertTrue(all(v == 0.0 and math.copysign(1, v) > 0
                            for v in v0[2:]))
        self.assertTrue(all(v == 0.0 and math.copysign(1, v) > 0
                            for v in v1[2:]))

    def test_candidate_rows_distinguish_hypotheses(self):
        x = W3.make_probe_w3_input()
        # Each design pair (L, R) maps to one (A row, B row) with L=A, R=B+2.
        rows = {
            (4.0, 3.0): (1, 1),   # both_shift_plus1 (H1 baseline)
            (2.0, 3.0): (0, 1),   # A_no_shift_B_plus1
            (2.0, 4.0): (0, 2),   # A_no_shift_B_plus2
            (4.0, 2.0): (1, 0),   # A_plus1_B_no_shift
            (4.0, 5.0): (1, 3),   # A_plus1_B_plus2 (per design table)
        }
        self.assertEqual(set(rows), set(W3.W3_ROW1_PAIR_MAP))
        seen = set()
        for (l0, ratio), (arow, brow) in rows.items():
            h = W3.simulate_probe_w3_candidate_row(x, arow, brow)
            self.assertEqual((float(h[0]), float(h[1])), (l0, l0 * ratio))
            hb = W3.simulate_probe_w3_candidate_row(x, brow, brow)
            seen.add(bytes(h.tobytes()))
        self.assertEqual(len(seen), 5)
        h1 = W3.simulate_probe_w3_candidate_row(x, 1, 1)
        # The W2-observed shift (block1 reads B row0, lane1=2) would give
        # A1*B0 = 4*2 = 8 in row1 lane1, distinct from H1's 12: the
        # nonlinear B lane1 kills the W2 linear ambiguity.
        w2_row1 = W3.simulate_probe_w3_candidate_row(x, 1, 0)
        self.assertEqual((float(w2_row1[0]), float(w2_row1[1])), (4.0, 8.0))
        self.assertNotEqual(bytes(w2_row1.tobytes()),
                            bytes(h1.tobytes()))

    def test_row1_pair_map_matches_design(self):
        self.assertEqual(W3.W3_ROW1_PAIR_MAP, {
            (4.0, 3.0): "both_shift_plus1",
            (2.0, 3.0): "A_no_shift_B_plus1",
            (2.0, 4.0): "A_no_shift_B_plus2",
            (4.0, 2.0): "A_plus1_B_no_shift",
            (4.0, 5.0): "A_plus1_B_plus2",
        })
        self.assertEqual(
            sorted(W3.W3_CLASSIFICATIONS),
            sorted(["both_shift_plus1", "A_no_shift_B_plus1",
                    "A_no_shift_B_plus2", "A_plus1_B_no_shift",
                    "A_plus1_B_plus2", "garbage_or_nan", "zero_row",
                    "oob_hang"]))
        self.assertEqual(W3.W3_UNDEFINED_ROWS,
                         ("2", "3", "4", "5", "6", "7"))

    def test_plan_shape_and_check(self):
        plan = W3.gen_probe_w3_plan(
            W2.elf_name_for_sha(W3.W3_ELF_SHA256))
        self.assertEqual(hashlib.sha256(plan.encode()).hexdigest(),
                         W3.W3_PLAN_SHA256)
        self.assertIn("# xmnpu P2-AB2b-W3", plan)
        self.assertNotIn("P2-AB2b-W2", plan)
        self.assertEqual(W3.check_probe_w3_plan(plan), [])
        self.assertEqual(len(plan.splitlines()), 10)
        self.assertEqual(plan.count("\nnode "), 1)
        # The five semantic lines are byte-identical to the W2 plan (same
        # ELF, geometry, args, launch); only the comments differ.
        w2_plan = W2.gen_probe_w2_plan(
            W2.elf_name_for_sha(W2.W2_ELF_SHA256))
        sem = lambda p: [ln for ln in p.splitlines()
                         if not ln.startswith("#")]
        self.assertEqual(sem(plan), sem(w2_plan))

    def test_elf_reused_byte_for_byte(self):
        elfb, words = W2.build_probe_w2_elf()
        elfb3, words3 = W3.build_probe_w3_elf()
        self.assertEqual(elfb, elfb3)
        self.assertEqual(words, words3)
        self.assertEqual(len(elfb), 2656)
        self.assertEqual(len(words), 128)
        self.assertEqual(hashlib.sha256(elfb).hexdigest(),
                         W3.W3_ELF_SHA256)
        self.assertEqual(W3.check_probe_w3_words(words), [])
        self.assertEqual(Path(self.art, W2.elf_name_for_sha(
            W3.W3_ELF_SHA256)).read_bytes(), elfb)

    def test_w2_contract_unchanged(self):
        # W2's pinned plan still reproduces byte-for-byte; W3 added no
        # marker and changed no W2 constant.
        self.assertEqual(W2.W2_ELF_SHA256, W3.W3_ELF_SHA256)
        w2_plan = W2.gen_probe_w2_plan(
            W2.elf_name_for_sha(W2.W2_ELF_SHA256))
        self.assertEqual(hashlib.sha256(w2_plan.encode()).hexdigest(),
                         W2.W2_PLAN_SHA256)
        self.assertNotIn("P2-AB2b-W3", w2_plan)
        rc, out = self._guard_plan(w2_plan)
        self.assertEqual(rc, 0, out)
        self.assertIn("PASS (strict=True errors=0", out)
        self.assertIn("waived=11", out)
        self.assertNotIn("PLAN_AB2B_W3_", out)

    def test_contract_uniqueness(self):
        # One ELF sha => exactly one template/ELF contract (W2).  W3 is a
        # distinct plan contract (marker + plan sha) with additional
        # metadata; the guard dispatches plan nodes by marker/plan sha.
        self.assertEqual(G.TEMPLATE_ELF_CONTRACTS.get(W3.W3_ELF_SHA256),
                         W2.W2_TEMPLATE)
        self.assertNotEqual(W3.W3_TEMPLATE, W2.W2_TEMPLATE)
        self.assertNotEqual(W3.W3_CONTRACT_NAME, W2.W2_CONTRACT_NAME)
        self.assertIn(W3.W3_TEMPLATE, G.TEMPLATE_CONTRACTS)
        self.assertIn(W2.W2_TEMPLATE, G.TEMPLATE_CONTRACTS)
        meta = json.loads(Path(self.art, "meta.json").read_text())
        contract = W3.probe_w3_contract(meta)
        self.assertEqual(contract["name"], W3.W3_CONTRACT_NAME)
        self.assertEqual(contract["template"], W3.W3_TEMPLATE)
        self.assertEqual(contract["elf_sha256"], W3.W3_ELF_SHA256)
        self.assertEqual(contract["plan_sha256"], W3.W3_PLAN_SHA256)
        self.assertEqual(contract["marker"], W3.W3_MARKER)
        self.assertEqual(contract["undefined_rows"], list("234567"))
        self.assertEqual(contract["classification"],
                         list(W3.W3_CLASSIFICATIONS))
        self.assertEqual(contract["reuses_elf_of"], W2.W2_CONTRACT_NAME)

    def test_guard_structural_negatives_use_w3_codes(self):
        base_rc, base_out = self._guard_plan(self.plan_text)
        self.assertEqual(base_rc, 0, base_out)
        self.assertEqual(_codes(base_out), set())
        cases = [
            ("# tamper\n", "PLAN_AB2B_W3_SHA"),
            ("arg=u32:0 block=512", "PLAN_AB2B_W3_ARGS"),
            ("arg=tma:b:3:1:512,8,1:512,8,1,1:512,8,1,1",
             "PLAN_AB2B_W3_TMA"),
            ("arg=u32:0 arg=u32:0", "PLAN_AB2B_W3_U32"),
            ("buf ab 32768 zero", "PLAN_AB2B_W3_BUFFER"),
            ("dispatch=2 traversal=0", "PLAN_AB2B_W3_LAUNCH"),
            ("subbuf b ab 16384 16384", "PLAN_AB2B_W3_LAYOUT"),
        ]
        replacements = {
            "arg=u32:0 block=512":
                "arg=u32:0 arg=u32:0 block=512",
            "arg=tma:b:3:1:512,8,1:512,8,1,1:512,8,1,1":
                "arg=tma:b:3:1:512,8,1:512,8,1,2:512,8,1,1",
            "arg=u32:0 arg=u32:0": "arg=u32:1 arg=u32:0",
            "buf ab 32768 zero": "buf ab 16384 zero",
            "dispatch=2 traversal=0": "dispatch=4 traversal=0",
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
                                     for c in _codes(out)), out)

    def test_guard_elf_sha_binding(self):
        # Same token, altered ELF bytes: W3 is bound to the exact W2 ELF
        # sha256, so the node fails as PLAN_AB2B_W3_ELF_SHA.
        d = self._tmpdir("elfsha_")
        token = W2.elf_name_for_sha(W2.W2_ELF_SHA256)
        Path(d, token).write_bytes(W2.build_probe_w2_elf()[0] + b"\x00")
        Path(d, "probe.xkg").write_text(self.plan_text)
        rc, out = _run([GUARD, "plan", "--elf-root", d,
                        str(Path(d, "probe.xkg"))])
        self.assertNotEqual(rc, 0, out)
        self.assertIn("PLAN_AB2B_W3_ELF_SHA", _codes(out), out)
        self.assertNotIn("PLAN_AB2B_W2_", out)

    def test_w3_plan_cannot_claim_w2_contract(self):
        # Rewriting the W3 header to the W2 marker makes the guard apply the
        # W2 SHA gate (mismatch) rather than silently passing the W3 plan as
        # W2: a plan SHA is bound to exactly one contract.
        mutated = self._mutated("# xmnpu P2-AB2b-W3", "# xmnpu P2-AB2b-W2")
        rc, out = self._guard_plan(mutated)
        self.assertNotEqual(rc, 0, out)
        self.assertIn("PLAN_AB2B_W2_SHA", _codes(out), out)
        self.assertNotIn("PLAN_AB2B_W3_SHA", _codes(out), out)
        self.assertNotIn("# xmnpu P2-AB2b-W3", mutated)

    def test_template_validation_on_w3_contract(self):
        _, words = W2.build_probe_w2_elf()
        rep = G.validate_template_words(words, W3.W3_TEMPLATE,
                                        name=W3.W3_KERNEL)
        self.assertTrue(rep.ok, [f.code for f in rep.errors])
        self.assertFalse([f for f in rep.findings
                          if f.code.startswith("TEMPLATE_")])


class TestW3ArtifactsAndGuard(W3Base):
    def test_emit_check_cli(self):
        rc, out = _run([GEN, "--check", "--out-dir", self.art])
        self.assertEqual(rc, 0, out)
        self.assertIn("AB2bW3 CHECK: OK", out)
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
            a = Path(self.art, n).read_bytes()
            b = Path(other, n).read_bytes()
            self.assertEqual(a, b, n)
        meta = json.loads(Path(self.art, "meta.json").read_text())
        self.assertIs(meta.get("device_verified"), False)
        self.assertEqual(meta["sha256"], W3.W3_ELF_SHA256)
        self.assertEqual(meta["plan_sha256"], W3.W3_PLAN_SHA256)
        self.assertEqual(meta["input_sha256"],
                         "379fd6984b1cd456082b03f483d5bb79c3cc880b9c11b74d"
                         "3187ccb4de8db27c")
        self.assertEqual(meta["expected_sha256"],
                         "8d77a91b9d90a46700b2a465ce277d100a96a93b91f710ab"
                         "df6bdbb0d7ef3a8b")
        sums = Path(self.art, "SHA256SUMS").read_text()
        for ln in sums.splitlines():
            if not ln.strip():
                continue
            digest, name = ln.split(None, 1)
            name = name.strip()
            self.assertEqual(hashlib.sha256(
                Path(self.art, name).read_bytes()).hexdigest(), digest, name)

    def test_artifact_check_detects_tamper(self):
        self.assertEqual(W3.check_probe_w3_artifacts(self.art), [])
        bad = os.path.join(self.tmp, "art_bad")
        shutil.copytree(self.art, bad)
        plan_path = Path(bad, W3.W3_STEM + ".xkg")
        plan_path.write_text(plan_path.read_text() + "# tamper\n")
        issues = W3.check_probe_w3_artifacts(bad)
        self.assertTrue(issues)
        # Meta tamper: contract-meta check must reject a changed plan sha.
        meta = json.loads(Path(self.art, "meta.json").read_text())
        self.assertEqual(W3.probe_w3_check_contract_meta(meta), [])
        meta2 = dict(meta)
        meta2["plan_sha256"] = "0" * 64
        self.assertTrue(W3.probe_w3_check_contract_meta(meta2))

    def test_guard_strict_and_no_waiver(self):
        plan_path = os.path.join(self.art, W3.W3_STEM + ".xkg")
        rc, out = _run([GUARD, "plan", "--summary", "--elf-root",
                        self.art, plan_path])
        self.assertEqual(rc, 0, out)
        self.assertRegex(out, r"PASS \(strict=True errors=0\b.*waived=11")
        self.assertNotIn("W3_SHA", _codes(out))
        rc2, out2 = _run([GUARD, "plan", "--summary", "--no-waiver",
                          "--elf-root", self.art, plan_path])
        self.assertNotEqual(rc2, 0)
        self.assertRegex(out2, r"FAIL \(strict=True errors=11\b")

    def test_guard_reports_waiver_codes_2_and_9(self):
        rep = G.validate_plan(
            os.path.join(self.art, W3.W3_STEM + ".xkg"),
            elf_root=self.art)
        self.assertEqual(rep.waivers["ISA_CTRL_UNVERIFIED"]["count"], 2)
        self.assertEqual(rep.waivers["ISA_SYNC_UNVERIFIED"]["count"], 9)
        self.assertEqual(rep.waived_count, 11)
        self.assertTrue(rep.ok, [f.code for f in rep.errors])
        self.assertEqual([f.code for f in rep.errors
                          if f.code.startswith("PLAN_AB2B_W3_")], [])


class TestW3Runner(W3Base):
    def test_runner_pins_match_emitted_artifacts(self):
        for name, (size, sha) in R3.PINNED.items():
            data = Path(self.art, name).read_bytes()
            self.assertEqual(len(data), size, name)
            self.assertEqual(hashlib.sha256(data).hexdigest(), sha, name)
        self.assertEqual(R3.check_artifacts(self.art), [])
        problems, guard_out = R3.preflight_problems(self.art)
        self.assertEqual(problems, [], guard_out)

    def test_runner_check_cli(self):
        rc, out = _run([RUNNER, "--check", "--art-dir", self.art])
        self.assertEqual(rc, 0, out)
        self.assertIn("TMA PROBE-AB2b-W3 RUN PRECHECK: PASS", out)
        self.assertRegex(out, r"PASS \(strict=True errors=0\b.*waived=11")

    def test_runner_check_detects_tamper(self):
        bad = os.path.join(self.tmp, "run_bad")
        shutil.copytree(self.art, bad)
        inp = Path(bad, R3.INPUT_NAME)
        data = bytearray(inp.read_bytes())
        data[0] ^= 0x01
        inp.write_bytes(bytes(data))
        self.assertTrue(R3.check_artifacts(bad))
        self.assertTrue(R3.preflight_problems(bad))

    def test_runner_refuses_run_without_confirm(self):
        rc, out = _run([RUNNER, "--run", "--art-dir", self.art])
        self.assertEqual(rc, 3, out)
        self.assertIn("confirm-window", out)
        self.assertFalse(list(Path(self.tmp).glob(
            "evidence_tma_probe_ab2b_w3_*")))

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
        self.assertIn("AB2b-W3 DRY-RUN (NO ADB COMMAND IS EXECUTED)", out)
        self.assertIn("classification: both_shift_plus1,", out)
        self.assertIn("remote_runner_sha256=", out)
        self.assertIn("recorded only", out)
        self.assertFalse(os.path.exists(ev_parent))
        self.assertFalse(os.path.exists(os.path.join(
            self.tmp, "evidence_tma_probe_ab2b_w3_20260101_000000")))

    def test_run_script_shape(self):
        remote = "/data/local/tmp/fsr4_npu/xmnpu/" \
                 "p2gemm_tma_probe_ab2b_w3_20260101_000000"
        script = R3._run_script(remote)
        self.assertIn("exec 0< /data/local/tmp/fsr4_npu/.devlock || exit 91",
                      script)
        self.assertIn("flock -x 0 || exit 92", script)
        self.assertIn("timeout 30 ../xmnpu_kgraph_run", script)
        self.assertIn("--plan %s" % R3.PLAN_NAME, script)
        self.assertIn("--in-file ab:%s" % R3.INPUT_NAME, script)
        self.assertIn("--out-file c:%s" % R3.OUT_NAME, script)
        self.assertIn("RUNNER_RC=$rc", script)
        self.assertNotIn("retry", script.lower())

    def test_timestamp_validation(self):
        R3.validate_timestamp("20260101_000000")
        for bad_t in ("", "2026-01-01", "20260101_00000", "../x"):
            with self.assertRaises(ValueError):
                R3.validate_timestamp(bad_t)

    def _got_with_row1(self, l0, l1):
        x = W3.make_probe_w3_input()
        exp = W3.simulate_probe_w3(x).tobytes()
        row0 = exp[:2048]
        row = bytearray(2048)
        struct.pack_into("<f", row, 0, l0)
        struct.pack_into("<f", row, 4, l1)
        return row0 + bytes(row) + b"\x00" * 12288, exp

    def test_classify_h1_pass(self):
        x = W3.make_probe_w3_input()
        exp = W3.simulate_probe_w3(x).tobytes()
        got = exp + b"\x00" * 12288
        diag = R3._classify_row1(got, exp)
        self.assertEqual(diag["classification"], "both_shift_plus1")
        self.assertEqual((diag["row0_lane0"], diag["row0_lane1"]),
                         (2.0, 4.0))
        self.assertEqual((diag["row1_lane0"], diag["row1_lane1"]),
                         (4.0, 12.0))
        self.assertEqual(diag["row1_pair"], [4.0, 12.0])
        self.assertEqual(diag["row1_ratio_lane1_over_lane0"], 3.0)
        self.assertTrue(diag["row0_match_expected"])
        self.assertTrue(diag["row1_match_expected"])

    def test_classify_candidates(self):
        for (l0, ratio), want in W3.W3_ROW1_PAIR_MAP.items():
            with self.subTest(want=want):
                got, exp = self._got_with_row1(l0, l0 * ratio)
                diag = R3._classify_row1(got, exp)
                self.assertEqual(diag["classification"], want)
                self.assertEqual(diag["row1_ratio_lane1_over_lane0"], ratio)

    def test_classify_garbage_nan_zero(self):
        got, exp = self._got_with_row1(8.0, 24.0)   # unknown pair
        self.assertEqual(R3._classify_row1(got, exp)["classification"],
                         "garbage_or_nan")
        got, exp = self._got_with_row1(4.0, float("nan"))
        d = R3._classify_row1(got, exp)
        self.assertEqual(d["classification"], "garbage_or_nan")
        self.assertGreaterEqual(d["row1_nan_count"], 1)
        got, exp = self._got_with_row1(0.0, 0.0)
        self.assertEqual(R3._classify_row1(got, exp)["classification"],
                         "zero_row")
        # Row0 garbage while row1 is H1 => garbage_or_nan (row0 must pass).
        exp = W3.simulate_probe_w3(W3.make_probe_w3_input()).tobytes()
        row0 = bytearray(2048)
        struct.pack_into("<f", row0, 0, 8.0)
        row1 = bytearray(2048)
        struct.pack_into("<f", row1, 0, 4.0)
        struct.pack_into("<f", row1, 4, 12.0)
        got = bytes(row0) + bytes(row1) + b"\x00" * 12288
        d = R3._classify_row1(got, exp)
        self.assertEqual(d["classification"], "garbage_or_nan")
        self.assertFalse(d["row0_match_expected"])
        # Short output is explicit, not a crash.
        d = R3._classify_row1(exp[:4095], exp)
        self.assertEqual(d["classification"], "short_output")

    def test_compare_output_requires_full_size_and_exact_prefix(self):
        exp = W3.simulate_probe_w3(W3.make_probe_w3_input()).tobytes()
        full = exp + b"\x00" * 12288
        self.assertTrue(R3.compare_output(full, exp, True))
        self.assertFalse(R3.compare_output(full, exp, False))
        self.assertFalse(R3.compare_output(exp, exp, True))
        self.assertFalse(R3.compare_output(exp, exp, False))
        wrong = bytearray(full)
        wrong[0] ^= 0x01
        self.assertFalse(R3.compare_output(bytes(wrong), exp, True))


def np_sum(a):
    return a.sum(dtype=W3.np.float32)


if __name__ == "__main__":
    unittest.main(verbosity=2)
