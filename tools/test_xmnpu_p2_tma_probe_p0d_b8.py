#!/usr/bin/env python3
"""Offline tests for P2-AB2b-P0D-B8 (plan-only B box 2 -> 8, W4b ELF reuse).

Host-only. Never invokes adb/su and never runs ``--run`` against a device;
device paths are covered with monkeypatched ``SD.adb``/``SD.device_health``.
The P0-D plan changes only the B TMA P3 box rows 2 -> 8 (window grows from
[0x8000,0x9000) to [0x8000,0xC000)); the W4b-lite K=2 ELF is reused
byte-for-byte (word[48] window base 0x8000, body ``movi_v(2,0x8000+0x800*k)``
unchanged). H1 oracle and input are the W4b-lite ones; rows 0..1 are compared
(``out[0:4096]``), rows 2..7 are undefined. Run:

    tools/mlvenv/bin/python tools/test_xmnpu_p2_tma_probe_p0d_b8.py -v

Covers contract/meta, plan delta vs W4b, ELF reuse, guard strict PASS
(waived=12) and --no-waiver FAIL (errors=12), the 8 hard PLAN_AB2B_P0D_B8_*
codes, tamper rejection, runner pins/check/dry-run and fail-closed device
failure paths via mocked SD.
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
import xmnpu_p2_tma_probe_p0d_b8 as P0D  # noqa: E402
import xmnpu_p2_tma_probe_p0d_b8_run as R0D  # noqa: E402

GUARD = str(TOOLS / "xmnpu_guard.py")
GEN = str(TOOLS / "xmnpu_p2_tma_probe_p0d_b8.py")
RUNNER = str(TOOLS / "xmnpu_p2_tma_probe_p0d_b8_run.py")
ROW_BYTES = 2048
EXPECTED_BYTES = 4096
OUTPUT_BYTES = 16384
ELF_SHA = "9bda4e7d3d0dddd23f96795f0eb0af49af82275febf8e1c37f2bf7a0c43f3c40"
PLAN_SHA = "b1ac99dee0e07c891909b0a6a1599f97c54684dc89df971118714caeacec3d20"
INPUT_SHA = "ed13298534e49ca7734f94bb4524255bf89ac5a9f4cebc79cdd3e341119fcb4f"
EXPECTED_SHA = "a3521e7ec334ef541c0ed2d1ea6f4105fe817cc8273d1eae5b7bf2de4f553eba"
META_SHA = "7899e996d920fd67c2292a5decb32c077db2988deb0c4f993ef6780ccf2b463d"
SUMS_SHA = "4f2abf7f7d98c39594ee85b2128883d2807edd1b0ab61dc41d4c8235395f11c5"


def _run(args, timeout=300):
    cp = subprocess.run([sys.executable, *args], capture_output=True,
                        text=True, timeout=timeout)
    return cp.returncode, (cp.stdout or "") + (cp.stderr or "")


def _codes(out: str) -> set[str]:
    return set(re.findall(r"PLAN_AB2B_P0D_B8_[A-Z0-9_]+", out))


class P0DBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="p0d_test_")
        cls.art = os.path.join(cls.tmp, "art")
        rc, out = _run([GEN, "--emit", "--out-dir", cls.art])
        if rc != 0:
            raise AssertionError("emit failed: %s\n%s" % (rc, out))
        cls.elfb, cls.xb, cls.yb, cls.plan, cls.meta = \
            P0D.build_probe_p0d_variant()
        cls.expected = P0D.probe_p0d_expected()
        cls.input = P0D.make_probe_p0d_input()
        cls.elf_name = cls.meta["elf_name"]
        cls.plan_name = cls.meta["plan_name"]
        cls.input_name = cls.meta["input_name"]
        cls.expected_name = cls.meta["expected_name"]

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _tmpdir(self, name=""):
        return tempfile.mkdtemp(prefix=name, dir=self.tmp)

    def _copy_art(self, name="copy_"):
        d = self._tmpdir(name)
        shutil.rmtree(d)
        shutil.copytree(self.art, d)
        return d

    def _guard(self, art_dir, *extra, summary=True):
        plan = next(Path(art_dir).glob("*.xkg"))
        cmd = [GUARD, "plan", *extra]
        if summary:
            cmd.append("--summary")
        cmd += ["--elf-root", art_dir, str(plan)]
        return _run(cmd)

    def _mutated_plan_guard(self, mutate):
        d = self._copy_art("mut_")
        plan_path = next(Path(d).glob("*.xkg"))
        plan_path.write_text(mutate(plan_path.read_text()))
        return self._guard(d, summary=False)


class TestP0DContract(P0DBase):
    def test_constants_and_markers(self):
        self.assertEqual(P0D.P0D_STAGE, "P2-AB2b-P0D-B8")
        self.assertEqual(P0D.P0D_MARKER, "P2-AB2b-P0D-B8")
        self.assertEqual(P0D.P0D_PROBE, "P2-AB2b-P0D-B8")
        self.assertEqual(P0D.P0D_CONTRACT_NAME,
                         "tma_probe_ab2b_p0d_b8_f32_plan")
        self.assertEqual(P0D.P0D_TEMPLATE,
                         "tma_probe_ab2b_w4b_lite_f32")
        self.assertEqual(P0D.P0D_B_BOX_ROWS, 8)
        self.assertEqual(P0D.P0D_B_WINDOW_START, 0x8000)
        self.assertEqual(P0D.P0D_B_WINDOW_END, 0xC000)
        self.assertEqual(P0D.P0D_B_BOX_BYTES, 0x4000)
        self.assertEqual(P0D.P0D_H1_MAX_READ_END, 0x9800)
        self.assertEqual(P0D.check_probe_p0d_geometry(), [])

    def test_elf_reuse_and_single_plan_change(self):
        self.assertEqual(hashlib.sha256(self.elfb).hexdigest(), ELF_SHA)
        self.assertEqual(len(self.elfb), 2696)
        self.assertEqual(self.elfb, R0D.P8.W4B.build_probe_w4b_elf()[0])
        self.assertEqual(P0D.P0D_ELF_TOKEN,
                         R0D.P8.W4B.elf_name_for_sha(ELF_SHA))
        # The B window base word is unchanged (window base 0x8000).
        words = R0D.P8.W4B.build_probe_w4b_elf()[1]
        self.assertEqual(words[48] & 0xFFFFFFFF, 0x8000)
        # Plan differs from the W4b-lite plan only in B box rows 2 -> 8,
        # marker/SHA comments and plan name header.
        w4b_plan = R0D.P8.W4B.gen_probe_w4b_plan(
            R0D.P8.W4B.elf_name_for_sha(ELF_SHA))
        self.assertNotEqual(self.plan, w4b_plan)
        new_body = [l for l in self.plan.splitlines()
                    if l.startswith("buf ") or l.startswith("subbuf ")
                    or l.startswith("node ")]
        old_body = [l for l in w4b_plan.splitlines()
                    if l.startswith("buf ") or l.startswith("subbuf ")
                    or l.startswith("node ")]
        self.assertEqual(len(new_body), 5)
        for i, (new, old) in enumerate(zip(new_body, old_body)):
            if i < 4:
                self.assertEqual(new, old)
            else:
                self.assertEqual(
                    new.replace(":512,8,1:512,8,1,1:512,8,1,1",
                                ":512,8,1:512,8,1,1:512,2,1,1"),
                    old)
        # The reused plan has dispatch=2/K=2, B P3 rows 8, B window 0xC000.
        self.assertIn("dispatch=2", new_body[4])
        self.assertIn("arg=tma:b:3:1:512,8,1:512,8,1,1:512,8,1,1",
                      new_body[4])
        self.assertIn("arg=tma:a:3:0:512,1,1:512,8,1,1:512,1,1,1",
                      new_body[4])
        self.assertIn("arg=tma:c:3:2:512,1,1:512,8,1,1:512,1,1,1",
                      new_body[4])
        self.assertEqual(self.plan, P0D.gen_probe_p0d_plan(
            P0D.P0D_ELF_TOKEN))
        self.assertEqual(P0D.check_probe_p0d_plan(
            self.plan, P0D.P0D_ELF_TOKEN), [])

    def test_input_expected_h1_unchanged(self):
        self.assertEqual(hashlib.sha256(self.input).hexdigest(), INPUT_SHA)
        self.assertEqual(len(self.input), 32768)
        self.assertEqual(hashlib.sha256(self.expected).hexdigest(),
                         EXPECTED_SHA)
        self.assertEqual(len(self.expected), EXPECTED_BYTES)
        self.assertEqual(self.expected,
                         R0D.P8.W4B.build_probe_w4b_variant()[2])
        self.assertEqual(self.expected,
                         P0D.simulate_probe_p0d(self.input).tobytes())
        self.assertEqual(self.meta["compare_bytes"], 4096)
        self.assertEqual(self.meta["compare_rows"], [0, 1])
        self.assertEqual(self.meta["compare_range"], "out[0:4096]")
        self.assertEqual(self.meta["undefined_rows"], [2, 3, 4, 5, 6, 7])
        self.assertEqual(self.meta["plan"]["dispatch"], 2)
        self.assertEqual(self.meta["plan"]["K"], 2)
        self.assertEqual(self.meta["plan"]["box_rows"],
                         {"a": 1, "b": 8, "c": 1})
        self.assertEqual(self.meta["plan"]["tensor_rows"],
                         {"a": 8, "b": 8, "c": 8})
        g = self.meta["geometry"]
        self.assertEqual(g["B"]["window_start"], "0x8000")
        self.assertEqual(g["B"]["window_end"], "0xc000")
        self.assertEqual(g["B"]["tensor_rows"], 8)
        self.assertEqual(g["B"]["box_bytes"], 16384)
        self.assertEqual(g["h1_max_consumed_b_row"], 2)
        self.assertEqual(g["h1_max_read_end"], "0x9800")
        self.assertTrue(g["b_reads_within_declared_window"])
        self.assertTrue(g["windows_pairwise_disjoint"])
        self.assertTrue(self.meta["same_elf_as_w4b_lite"])
        self.assertFalse(self.meta["device_verified"])
        self.assertFalse(self.meta["device_window_approved"])
        self.assertEqual(self.meta["contract"]["contract"],
                         P0D.P0D_CONTRACT_NAME)
        self.assertEqual(self.meta["contract"]["template_contract"],
                         "tma_probe_ab2b_w4b_lite_f32")
        self.assertEqual(self.meta["contract"]["elf_sha256"], ELF_SHA)

    def test_build_shas_and_sizes(self):
        m = self.meta
        self.assertEqual(m["elf_sha256"], ELF_SHA)
        self.assertEqual(m["plan_sha256"], PLAN_SHA)
        self.assertEqual(m["input_sha256"], INPUT_SHA)
        self.assertEqual(m["expected_sha256"], EXPECTED_SHA)
        self.assertEqual(len(self.plan.encode()), 1117)
        self.assertEqual(hashlib.sha256(self.plan.encode()).hexdigest(),
                         PLAN_SHA)
        self.assertEqual(len(self.elfb), 2696)

    def test_emit_is_deterministic_and_check_cli(self):
        d = os.path.join(self.tmp, "det")
        rc, out = _run([GEN, "--emit", "--out-dir", d])
        self.assertEqual(rc, 0, out)
        for name in os.listdir(self.art):
            self.assertEqual(Path(self.art, name).read_bytes(),
                             Path(d, name).read_bytes(), name)
        rc, out = _run([GEN, "--check", "--out-dir", self.art])
        self.assertEqual(rc, 0, out)
        self.assertIn("CHECK: OK", out)
        self.assertRegex(out, r"PASS \(strict=True errors=0\b.*waived=12")
        self.assertIn("errors=12", out)

    def test_emit_detects_artifact_tamper(self):
        for field in ("elf", "plan", "input", "expected", "meta"):
            d = self._copy_art("tamper_" + field + "_")
            if field == "elf":
                p = Path(d, self.elf_name)
                b = bytearray(p.read_bytes())
                b[100] ^= 1
                p.write_bytes(bytes(b))
            elif field == "plan":
                p = Path(d, self.plan_name)
                p.write_text(p.read_text() + "# tamper\n")
            elif field == "input":
                p = Path(d, self.input_name)
                b = bytearray(p.read_bytes())
                b[0] ^= 1
                p.write_bytes(bytes(b))
            elif field == "expected":
                p = Path(d, self.expected_name)
                b = bytearray(p.read_bytes())
                b[0] ^= 1
                p.write_bytes(bytes(b))
            else:
                p = Path(d, "meta.json")
                m = json.loads(p.read_text())
                m["compare_rows"] = [0, 1, 2, 3]
                p.write_text(json.dumps(m, indent=2, sort_keys=True))
            self.assertTrue(P0D.check_probe_p0d_artifacts(d), field)


class TestP0DGuard(P0DBase):
    def test_guard_strict_and_no_waiver(self):
        rc, out = self._guard(self.art)
        self.assertEqual(rc, 0, out)
        self.assertRegex(out, r"PASS \(strict=True errors=0\b.*waived=12")
        rc2, out2 = self._guard(self.art, "--no-waiver", summary=False)
        self.assertNotEqual(rc2, 0, out2)
        self.assertRegex(out2, r"FAIL \(strict=True errors=12\b")
        self.assertIn("waived=0", out2)

    def test_b8_w4b_regression_guard(self):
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

    def test_all_eight_p0d_codes_reachable(self):
        mutations = {
            "PLAN_AB2B_P0D_B8_ARGS": lambda t: t.replace(
                " arg=u32:0 arg=u32:0 arg=u32:0", " arg=u32:0 arg=u32:0"),
            "PLAN_AB2B_P0D_B8_TMA": lambda t: t.replace(
                "arg=tma:b:3:1:512,8,1:512,8,1,1:512,8,1,1",
                "arg=tma:b:3:1:512,8,1:512,8,1,1:512,2,1,1"),
            "PLAN_AB2B_P0D_B8_U32": lambda t: t.replace(
                " arg=u32:0 ", " arg=u32:1 ", 1),
            "PLAN_AB2B_P0D_B8_BUFFER": lambda t: t.replace(
                "buf ab 32768 zero", "buf ab 16384 zero"),
            "PLAN_AB2B_P0D_B8_LAUNCH": lambda t: t.replace(
                "dispatch=2", "dispatch=1"),
            "PLAN_AB2B_P0D_B8_LAYOUT": lambda t: t.replace(
                "buf c 16384 zero", "buf c 16384 zero\nbuf d 16384 zero"),
        }
        seen = set()
        for code, mutate in mutations.items():
            rc, out = self._mutated_plan_guard(mutate)
            self.assertNotEqual(rc, 0, code)
            got = _codes(out)
            self.assertIn(code, got, "%s not in %s\n%s" % (code, got, out))
            seen |= got
        # SHA: any mutated plan still carries the P0D marker in comments.
        rc, out = self._mutated_plan_guard(
            lambda t: t + "# P2-AB2b-P0D-B8 tamper\n")
        self.assertNotEqual(rc, 0, out)
        self.assertIn("PLAN_AB2B_P0D_B8_SHA", _codes(out))
        seen |= _codes(out)
        # ELF_SHA: exact P0D plan with a same-kernel ELF whose text word is
        # changed (kernel still resolves, SHA differs from W4b-lite).
        d = self._copy_art("elfsha_")
        Path(d, self.elf_name).write_bytes(self._mutated_w4b_elf())
        rc, out = self._guard(d, summary=False)
        self.assertNotEqual(rc, 0, out)
        self.assertIn("PLAN_AB2B_P0D_B8_ELF_SHA", _codes(out))
        seen |= _codes(out)
        self.assertTrue(set([
            "PLAN_AB2B_P0D_B8_SHA", "PLAN_AB2B_P0D_B8_ELF_SHA",
            "PLAN_AB2B_P0D_B8_ARGS", "PLAN_AB2B_P0D_B8_TMA",
            "PLAN_AB2B_P0D_B8_U32", "PLAN_AB2B_P0D_B8_BUFFER",
            "PLAN_AB2B_P0D_B8_LAUNCH", "PLAN_AB2B_P0D_B8_LAYOUT"]).issubset(
                seen))

    def _mutated_w4b_elf(self):
        W = R0D.P8.W4B
        words = W.build_probe_w4b_words()
        words[60] ^= 0x8
        asm = W.A.Asm()
        asm.words_raw(words)
        kd = W.A.kernel_def(
            W.W4B_KERNEL, asm, sreg=W.AB2.AB2_SREG, vreg=W.AB2.AB2_VREG,
            arg=W.AB2.AB2_KERNEL_ARG, dsmem=W.AB2.AB2_DSMEM_BYTES,
            abi=W.AB2.AB2_ABI, info=W.AB2.AB2_KERNEL_INFO,
            control_raw=W.AB2.AB2_CONTROL_RAW,
            mode_raw=W.AB2.AB2_MODE_RAW, align=128)
        mb = W.E.MidaElf(module_name=W.W4B_MODULE)
        mb.syms = [
            W.E.Sym("", 0, 0, "undef", 0, 0),
            W.E.Sym(W.W4B_MODULE, 4, 0, "abs", 0, 0),
            W.E.Sym(W.W4B_KERNEL, 0x12, 0, "ktext:" + W.W4B_KERNEL, 0,
                    len(kd.text)),
            W.E.Sym("llvm.xmnpu.kernel.%s.dsmem" % W.W4B_KERNEL, 0x01, 0,
                    "bss", 0, W.AB2.AB2_DSMEM_BYTES),
        ]
        mb.kernels = [
            W.E.Kernel(name=kd.name, text=kd.text, abi=kd.abi,
                       info=kd.info, arg=kd.arg, dsmem=kd.dsmem)
        ]
        return mb.build()

    def test_guard_elf_tamper_rejected(self):
        d = self._copy_art("elftamper_")
        p = Path(d, self.elf_name)
        b = bytearray(p.read_bytes())
        b[4] ^= 1
        p.write_bytes(bytes(b))
        rc, out = self._guard(d)
        self.assertNotEqual(rc, 0, out)

    def test_guard_plan_tamper_rejected(self):
        d = self._copy_art("plantamper_")
        p = Path(d, self.plan_name)
        p.write_text(p.read_text().replace(":512,8,1,1:512,8,1,1",
                                           ":512,8,1,1:512,4,1,1"))
        rc, out = self._guard(d)
        self.assertNotEqual(rc, 0, out)


class TestP0DRunner(P0DBase):
    def test_runner_pins_match_emitted_artifacts(self):
        for name, (size, sha) in R0D.PINNED.items():
            data = Path(self.art, name).read_bytes()
            self.assertEqual(len(data), size, name)
            self.assertEqual(hashlib.sha256(data).hexdigest(), sha, name)
        self.assertEqual(R0D.check_artifacts(self.art), [])
        problems, guard_out = R0D.preflight_problems(self.art)
        self.assertEqual(problems, [], guard_out)

    def test_runner_check_cli(self):
        rc, out = _run([RUNNER, "--check", "--art-dir", self.art])
        self.assertEqual(rc, 0, out)
        self.assertIn("TMA PROBE-AB2b-P0D-B8 RUN PRECHECK: PASS", out)
        self.assertRegex(out, r"PASS \(strict=True errors=0\b.*waived=12")

    def test_runner_refuses_bad_modes(self):
        rc, out = _run([RUNNER, "--check", "--dry-run",
                        "--art-dir", self.art])
        self.assertEqual(rc, 2, out)
        rc, out = _run([RUNNER])
        self.assertEqual(rc, 2, out)

    def test_runner_refuses_run_without_confirm_no_evidence(self):
        rc, out = _run([RUNNER, "--run", "--art-dir", self.art])
        self.assertEqual(rc, 3, out)
        self.assertIn("confirm-window", out)
        self.assertFalse(list(Path(self.tmp).glob(
            "evidence_tma_probe_ab2b_p0d_b8_*")))

    def test_runner_dry_run_no_device_no_evidence(self):
        ev_parent = os.path.join(self.tmp, "dry")
        rc, out = _run([RUNNER, "--dry-run", "--art-dir", self.art,
                        "--evidence-parent", ev_parent,
                        "--timestamp", "20260101_000000"])
        self.assertEqual(rc, 0, out)
        self.assertIn("AB2b-P0D-B8 DRY-RUN (NO ADB COMMAND IS EXECUTED)",
                      out)
        self.assertIn("remote_runner_sha256=", out)
        self.assertIn("verified INSIDE lock", out)
        self.assertIn("out[0:4096]", out)
        self.assertFalse(os.path.exists(ev_parent))

    def test_run_script_shape(self):
        remote = R0D.remote_dir_for("20260101_000000")
        self.assertIn("ab2b_p0d_b8_", remote)
        script = R0D._run_script(remote)
        self.assertIn("command exec 0< /data/local/tmp/fsr4_npu/.devlock",
                      script)
        self.assertIn("flock -x 0", script)
        self.assertIn("RUNNER_SHA256=MISSING", script)
        self.assertIn(R0D.REMOTE_RUNNER_SHA256, script)
        self.assertIn("timeout 30 ../xmnpu_kgraph_run", script)
        self.assertIn("--plan %s" % self.plan_name, script)
        self.assertIn("--in-file ab:%s" % self.input_name, script)
        self.assertIn("--out-file c:%s" % R0D.OUT_NAME, script)
        self.assertNotIn("retry", script.lower())
        d = self._tmpdir("script_")
        path = os.path.join(d, "run.sh")
        Path(path).write_text(script)
        cp = subprocess.run(["sh", "-n", path], capture_output=True,
                            text=True, timeout=10)
        self.assertEqual(cp.returncode, 0, cp.stderr)

    def test_cli_check_detects_tamper(self):
        for field in ("elf", "plan", "input", "expected", "meta"):
            d = self._copy_art("rchk_")
            if field == "elf":
                p = Path(d, self.elf_name)
                b = bytearray(p.read_bytes())
                b[100] ^= 1
                p.write_bytes(bytes(b))
            elif field == "plan":
                p = Path(d, self.plan_name)
                p.write_text(p.read_text() + "# tamper\n")
            elif field == "input":
                p = Path(d, self.input_name)
                b = bytearray(p.read_bytes())
                b[0] ^= 1
                p.write_bytes(bytes(b))
            elif field == "expected":
                p = Path(d, self.expected_name)
                b = bytearray(p.read_bytes())
                b[0] ^= 1
                p.write_bytes(bytes(b))
            else:
                p = Path(d, "meta.json")
                m = json.loads(p.read_text())
                m["compare_range"] = "out[0:2048]"
                p.write_text(json.dumps(m, indent=2, sort_keys=True))
            self.assertTrue(R0D.check_artifacts(d), field)
            rc, out = _run([RUNNER, "--check", "--art-dir", d])
            self.assertNotEqual(rc, 0, (field, out))

    def test_classify_output_rows01(self):
        exp = self.expected + b"\x00" * (6 * ROW_BYTES)
        diag = R0D.classify_output(exp, self.expected)
        self.assertEqual(diag["classification"], "h1_exact")
        self.assertTrue(diag["all_match"])
        self.assertEqual(len(diag["rows"]), 2)
        bad = bytearray(exp)
        bad[3] ^= 1
        self.assertEqual(R0D.classify_output(bytes(bad), self.expected)
                         ["classification"], "row_mismatch")
        bad = bytearray(exp)
        struct.pack_into("<f", bad, ROW_BYTES, 1.0)
        self.assertEqual(R0D.classify_output(bytes(bad), self.expected)
                         ["classification"], "row_mismatch")
        bad = bytearray(exp)
        struct.pack_into("<f", bad, 5 * ROW_BYTES, float("nan"))
        # Rows 2..7 are undefined and not classified; only rows 0..1 count.
        self.assertEqual(R0D.classify_output(bytes(bad), self.expected)
                         ["classification"], "h1_exact")
        self.assertEqual(R0D.classify_output(None, self.expected)
                         ["classification"], "oob_hang")

    def test_compare_output_size_and_prefix(self):
        exp = self.expected + b"\x00" * (6 * ROW_BYTES)
        self.assertTrue(R0D.compare_output(exp, self.expected, True))
        self.assertFalse(R0D.compare_output(exp, self.expected, False))
        self.assertFalse(R0D.compare_output(self.expected, self.expected,
                                            True))
        bad = bytearray(exp)
        bad[ROW_BYTES] = 1
        self.assertFalse(R0D.compare_output(bytes(bad), self.expected, True))
        # 4096 B output (rows 0,1 correct) still fails the full size gate.
        self.assertFalse(R0D.compare_output(self.expected, self.expected,
                                            True))

    # ---- mocked device paths (no adb/su) ---------------------------------
    def _fake_health(self):
        return {"ok": True, "boot_id": R0D.SD.EXPECTED_BOOT_ID,
                "uptime": "100.00 0.00", "id": "uid=0(root)",
                "problems": []}

    def _run_mocked(self, adb_impl, timestamp="20260101_000000"):
        ev_parent = self._tmpdir("ev_")
        with mock.patch.object(R0D.SD, "adb", side_effect=adb_impl), \
                mock.patch.object(R0D.SD, "device_health",
                                  side_effect=lambda: self._fake_health()):
            res = R0D.run_once(timestamp=timestamp,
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
                "RUNNER_RC=%d\n" % (R0D.REMOTE_RUNNER_SHA256, rc))

    def _full_out(self):
        return self.expected + b"\x00" * (6 * ROW_BYTES)

    def test_success_path_evidence(self):
        adb, calls = self._ok_adb(self._verified_runner_out(0),
                                  pulled=self._full_out())
        res, _ = self._run_mocked(adb)
        self.assertTrue(res["ok"], res.get("error"))
        self.assertEqual(res["attempts"], 1)
        self.assertIs(res["retry"], False)
        self.assertIs(res["variant_switch"], False)
        self.assertTrue(res["remote_runner_sha_verified"])
        self.assertEqual(res["classification"], "h1_exact")
        self.assertTrue(res["match"])
        self.assertEqual(res["variant"], "tma_probe_ab2b_p0d_b8")
        ev = Path(res["evidence_dir"])
        for name in ("result.json", "out.bin", "runner.txt",
                     "health_before.json", "health_after.json",
                     "guard_summary.txt", "sha256sums.txt",
                     R0D.RUN_SCRIPT_NAME):
            self.assertTrue((ev / name).is_file(), name)
        self.assertFalse((ev / "FROZEN.json").exists())
        result = json.loads((ev / "result.json").read_text())
        self.assertEqual(result["attempts"], 1)
        self.assertEqual(result["compare_range"], "out[0:4096]")
        self.assertEqual(result["undefined_rows"], [2, 3, 4, 5, 6, 7])
        self.assertEqual(len(result["rows"]), 2)
        rm_calls = [c for c in calls if c[0] == "shell"
                    and c[1].startswith("rm -rf")]
        self.assertEqual(len(rm_calls), 1)
        self.assertIn(res["remote_dir"], rm_calls[0][1])

    def test_fail_closed_on_row1_mismatch(self):
        out = bytearray(self._full_out())
        struct.pack_into("<f", out, ROW_BYTES, 1.0)
        adb, _ = self._ok_adb(self._verified_runner_out(0), pulled=bytes(out))
        res, _ = self._run_mocked(adb)
        self.assertFalse(res["ok"])
        self.assertEqual(res["failed_at"], "compare")
        self.assertEqual(res["classification"], "row_mismatch")
        self.assertTrue((Path(res["evidence_dir"]) / "FROZEN.json").is_file())

    def test_fail_closed_on_row0_mismatch(self):
        out = bytearray(self._full_out())
        out[3] ^= 1
        adb, _ = self._ok_adb(self._verified_runner_out(0), pulled=bytes(out))
        res, _ = self._run_mocked(adb)
        self.assertFalse(res["ok"])
        self.assertEqual(res["failed_at"], "compare")
        self.assertEqual(res["classification"], "row_mismatch")
        self.assertTrue((Path(res["evidence_dir"]) / "FROZEN.json").is_file())

    def test_fail_closed_on_short_output(self):
        adb, _ = self._ok_adb(self._verified_runner_out(0),
                              pulled=self.expected)
        res, _ = self._run_mocked(adb)
        self.assertFalse(res["ok"])
        self.assertEqual(res["failed_at"], "compare")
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
        bad = {"ok": False, "boot_id": R0D.SD.EXPECTED_BOOT_ID,
               "uptime": "100.00 0.00", "id": "uid=0(root)",
               "problems": ["adb devices did not list device"]}
        adb_mock = mock.Mock(return_value=(0, ""))
        ev_parent = self._tmpdir("ev_")
        with mock.patch.object(R0D.SD, "adb", adb_mock), \
                mock.patch.object(R0D.SD, "device_health", return_value=bad):
            res = R0D.run_once(timestamp="20260101_000000",
                               evidence_parent=ev_parent, guard_out="",
                               art_dir=self.art)
        self.assertFalse(res["ok"])
        self.assertEqual(res["failed_at"], "health_before")
        self.assertEqual(res["attempts"], 0)
        self.assertTrue(res["cleanup"]["skipped"])
        self.assertEqual(adb_mock.call_count, 0)
        bad2 = self._fake_health()
        bad2["boot_id"] = "00000000-0000-0000-0000-000000000000"
        ev2 = self._tmpdir("ev2_")
        with mock.patch.object(R0D.SD, "adb", adb_mock), \
                mock.patch.object(R0D.SD, "device_health",
                                  return_value=bad2):
            res = R0D.run_once(timestamp="20260101_000000",
                               evidence_parent=ev2, guard_out="",
                               art_dir=self.art)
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
            ev_parent, "evidence_tma_probe_ab2b_p0d_b8_" + ts))
        with self.assertRaises(RuntimeError):
            R0D.run_once(timestamp=ts, evidence_parent=ev_parent,
                         guard_out="", art_dir=self.art)

    def test_timestamp_validation(self):
        R0D.validate_timestamp("20260101_000000")
        for bad_t in ("", "2026-01-01", "20260101_00000", "../x"):
            with self.assertRaises(ValueError):
                R0D.validate_timestamp(bad_t)


if __name__ == "__main__":
    unittest.main(verbosity=2)
