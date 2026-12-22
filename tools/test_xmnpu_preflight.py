#!/usr/bin/env python3
"""Tests for tools/xmnpu_preflight.py (P1-GUARD, task-43).

Run with:
    tools/mlvenv/bin/python tools/test_xmnpu_preflight.py -v

Host-only tests.  Never touches a device or adb.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import xmnpu_guard as G
import xmnpu_preflight as P
import xmnpu_conv_ops as CO
import xmnpu_exactconv_ops as EO
import xmnpu_kernels_elem as KE
import xmnpu_tileir as T
import xmnpu_tileir_provenance as TP

ROOT = os.path.dirname(_HERE)

COPY_ELF = os.path.join(ROOT, "artifacts/mac-analysis/kernels/elf07_copyKernel.elf")
BCAST_ELF = os.path.join(ROOT, "artifacts/xmnpu/kernels/bcast_f16.elf")
QUANT_PLAN = os.path.join(ROOT, "artifacts/xmnpu/quantraw/plan_64x40.xkg")
QUANT_ELF = os.path.join(ROOT, "artifacts/xmnpu/quantraw/quant.elf")
E2E_PLAN = os.path.join(
    ROOT, "artifacts/xmnpu/fsr402_e2e/tmp/e2e_64x40/npu/plan.xkg")
# Baseline plan that still has genuinely unresolved references even after the
# pinned convSplitHW.elf alias (2x elem_4054c048.elf, absent from the tree).
P36_MISSING_PLAN = os.path.join(
    ROOT, "artifacts/xmnpu/fsr402_p36e2e/plan_64x40_p3.xkg")


def _run_cli(argv):
    buf = io.StringIO()
    err = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err):
        rc = P.main(argv)
    return rc, buf.getvalue()


class PreflightTestBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="xmnpu_preflight_test_")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _write(self, name, data):
        p = os.path.join(self.tmp, name)
        mode = "wb" if isinstance(data, bytes) else "w"
        with open(p, mode) as fh:
            fh.write(data)
        return p


class TestBaselineTargets(PreflightTestBase):
    def test_quant_plan_allow_waiver_passes(self):
        r = P.preflight([QUANT_PLAN], allow_waiver=True, strict=True)
        self.assertTrue(r.ok, r.text())
        self.assertEqual(r.errors, [])
        self.assertEqual(r.warnings, [])
        self.assertEqual(r.missing, [])
        self.assertEqual(len(r.plans), 1)
        p = r.plans[0]
        self.assertEqual(os.path.abspath(p["path"]), os.path.abspath(QUANT_PLAN))
        self.assertGreater(p["waived"], 0)
        self.assertEqual(p["unwaived_errors"], 0)
        self.assertEqual(len(p["elf_refs"]), 1)
        ref = p["elf_refs"][0]
        self.assertEqual(ref["status"], "ok")
        self.assertEqual(ref["elf"], "quant.elf")
        self.assertTrue(os.path.isfile(ref["resolved"]))
        self.assertEqual(ref["sha256"], G._sha256_file(ref["resolved"]))
        self.assertGreaterEqual(len(r.elfs), 1)
        self.assertTrue(all(e["ok"] for e in r.elfs))

    def test_quant_plan_default_no_waiver_fails(self):
        r = P.preflight([QUANT_PLAN], allow_waiver=False, strict=True)
        self.assertFalse(r.ok)
        self.assertGreater(len(r.errors), 0)
        codes = r.codes("ERROR")
        self.assertTrue(
            {"ISA_CTRL_UNVERIFIED", "ISA_SYNC_UNVERIFIED"} & set(codes),
            codes)
        self.assertEqual(r.counts()["waived"], 0)
        self.assertTrue(r.to_dict()["ok"] is False)

    def test_copykernel_waiver_and_default(self):
        ok = P.preflight([COPY_ELF], allow_waiver=True)
        self.assertTrue(ok.ok, ok.text())
        self.assertEqual(ok.errors, [])
        self.assertGreater(ok.elfs[0]["waived"], 0)
        bad = P.preflight([COPY_ELF], allow_waiver=False)
        self.assertFalse(bad.ok)
        self.assertIn("ISA_CTRL_UNCONFIRMED", bad.codes("ERROR"))
        self.assertIn("ISA_SYNC_UNVERIFIED", bad.codes("ERROR"))

    def test_reviewed_p1_bcast_elf(self):
        ok = P.preflight([BCAST_ELF], allow_waiver=True, strict=True)
        self.assertTrue(ok.ok, ok.text())
        self.assertEqual(ok.errors, [])
        self.assertEqual(ok.counts()["waived"], 33)
        bad = P.preflight([BCAST_ELF], allow_waiver=False, strict=True)
        self.assertFalse(bad.ok)
        self.assertEqual(set(bad.codes("ERROR")),
                         {"ISA_CTRL_UNVERIFIED", "ISA_SYNC_UNVERIFIED"})
        self.assertEqual(bad.counts()["waived"], 0)

    def test_lax_mode_and_fail_on_warn(self):
        lax = P.preflight([COPY_ELF], allow_waiver=False, strict=False)
        self.assertTrue(lax.ok, lax.text())
        self.assertEqual(lax.errors, [])
        self.assertGreater(lax.counts()["warnings"], 0)
        self.assertIn("ISA_CTRL_UNCONFIRMED", lax.codes("WARN"))
        strict_warn = P.preflight(
            [COPY_ELF], allow_waiver=False, strict=False, fail_on_warn=True)
        self.assertFalse(strict_warn.ok)
        self.assertEqual(strict_warn.errors, [])
        self.assertGreater(len(strict_warn.warnings), 0)

    def test_baseline_plan_with_missing_elfs(self):
        r = P.preflight([P36_MISSING_PLAN], allow_waiver=True, strict=True)
        self.assertTrue(r.ok, r.text())
        self.assertEqual(r.errors, [])
        self.assertGreater(len(r.missing), 0)
        self.assertTrue(all(m["waived"] for m in r.missing))
        self.assertTrue(any(m["elf"] == "elem_4054c048.elf"
                            and m["reason"] == "not_found"
                            for m in r.missing))
        plan_entry = r.plans[0]
        self.assertGreater(len(plan_entry["elf_refs"]), 0)
        self.assertEqual(
            len(plan_entry["missing"]),
            sum(1 for ref in plan_entry["elf_refs"]
                if ref["status"] != "ok"))
        self.assertTrue(any(e["requested"] is False and
                            e["referenced_by"] for e in r.elfs))
        # -- summary/JSON carry the missing count even though PASS
        d = r.to_dict()
        self.assertEqual(d["counts"]["missing"], len(r.missing))
        self.assertEqual(d["counts"]["missing_unwaived"], 0)
        self.assertIn("missing=%d" % len(r.missing), r.text(summary=True))
        # Without waiver, missing refs are unwaived ERRORs.
        nw = P.preflight([P36_MISSING_PLAN], allow_waiver=False, strict=True)
        self.assertFalse(nw.ok)
        self.assertGreater(nw.counts()["missing_unwaived"], 0)
        self.assertTrue(any(not m["waived"] for m in nw.missing))
        self.assertIn("PLAN_ELF_UNRESOLVED", nw.codes("ERROR"))

    def test_convSplitHW_pinned_alias(self):
        # E2E_PLAN references convSplitHW.elf, the stock device push name of
        # conv_16x16_c16_oc16_3x3_f16.elf.  With the pinned alias the plan has
        # zero missing refs and the resolved ELF is fully validated.
        r = P.preflight([E2E_PLAN], allow_waiver=True, strict=True)
        self.assertTrue(r.ok, r.text())
        self.assertEqual(r.missing, [])
        refs = r.plans[0]["elf_refs"]
        alias_refs = [x for x in refs if x.get("alias")]
        self.assertGreater(len(alias_refs), 0)
        self.assertTrue(all(x["alias_of"] ==
                            "conv_16x16_c16_oc16_3x3_f16.elf"
                            for x in alias_refs))
        # Strict no-waiver mode still flags baseline ISA policy findings,
        # but never an unresolved-ELF error.
        strict = P.preflight([E2E_PLAN], allow_waiver=False, strict=True)
        self.assertFalse(strict.ok)
        self.assertEqual(strict.missing, [])
        self.assertNotIn("PLAN_ELF_UNRESOLVED", strict.codes("ERROR"))
        self.assertTrue(set(strict.codes("ERROR")).issubset({
            "ISA_CTRL_UNVERIFIED", "ISA_CTRL_UNCONFIRMED",
            "ISA_SYNC_UNVERIFIED"}))

    def test_convSplitHW_alias_can_be_disabled(self):
        off = P.preflight([E2E_PLAN], allow_waiver=True, strict=True,
                          elf_aliases={})
        self.assertTrue(off.ok, off.text())
        self.assertGreater(len(off.missing), 0)
        self.assertTrue(all(m["elf"] == "convSplitHW.elf"
                            for m in off.missing))
        self.assertTrue(all(m["waived"] for m in off.missing))

    def test_cli_exit_codes(self):
        rc, out = _run_cli([QUANT_PLAN, "--allow-waiver", "--summary"])
        self.assertEqual(rc, 0, out)
        self.assertIn("XNPU PREFLIGHT: PASS", out)
        rc, out = _run_cli([QUANT_PLAN, "--summary"])
        self.assertEqual(rc, 1, out)
        self.assertIn("XNPU PREFLIGHT: FAIL", out)
        rc, out = _run_cli([COPY_ELF, "--lax"])
        self.assertEqual(rc, 0, out)
        rc, out = _run_cli([COPY_ELF, "--lax", "--fail-on-warn"])
        self.assertEqual(rc, 1, out)
        # argparse usage error -> 2
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = P.main([])
        self.assertEqual(rc, 2)


class TestSyntheticAndErrors(PreflightTestBase):
    def test_tampered_elf_is_not_waived(self):
        with open(COPY_ELF, "rb") as fh:
            data = fh.read()
        p = self._write("copyKernel_tampered.elf", data + b"\x00")
        r = P.preflight([p], allow_waiver=True, strict=True)
        self.assertFalse(r.ok)
        self.assertGreaterEqual(len(r.errors), 1)
        self.assertIn("ISA_CTRL_UNCONFIRMED", r.codes("ERROR"))
        self.assertEqual(r.counts()["waived"], 0)

    def test_truncated_elf_fails_even_with_waiver(self):
        p = self._write("bad.elf", b"\x7fELFjunk")
        r = P.preflight([p], allow_waiver=True, strict=True)
        self.assertFalse(r.ok)
        self.assertEqual(r.codes("ERROR"), {"ELF_TRUNCATED_HEADER": 1})

    def test_missing_elf_plan(self):
        p = self._write(
            "missing.plan",
            "node n0 nonexistent_elf_xyz.elf nonexistentKernel "
            "block=1,1,1 dispatch=1,1,1 grid=1,1,1\n")
        r = P.preflight([p], allow_waiver=True)
        self.assertFalse(r.ok)
        self.assertEqual(len(r.missing), 1)
        m = r.missing[0]
        self.assertEqual(
            (m["node"], m["elf"], m["kernel"], m["reason"], m["waived"]),
            ("n0", "nonexistent_elf_xyz.elf", "nonexistentKernel",
             "not_found", False))
        self.assertEqual(r.plans[0]["elf_refs"][0]["status"], "not_found")
        self.assertIn("PLAN_ELF_UNRESOLVED", r.codes("ERROR"))
        self.assertEqual(r.counts()["missing_unwaived"], 1)

    def test_input_path_errors(self):
        r = P.preflight([os.path.join(self.tmp, "nope.elf")])
        self.assertFalse(r.ok)
        self.assertEqual(r.path_errors, [
            "input path not found: %s" % os.path.join(self.tmp, "nope.elf")])
        self.assertEqual(r.codes("ERROR"), {"PREFLIGHT_INPUT_ERROR": 1})
        empty = tempfile.mkdtemp(dir=self.tmp)
        r2 = P.preflight([empty])
        self.assertFalse(r2.ok)
        self.assertEqual(len(r2.path_errors), 1)
        self.assertIn("no plan/ELF targets found", r2.path_errors[0])
        rc, out = _run_cli([os.path.join(self.tmp, "nope.plan")])
        self.assertEqual(rc, 1, out)

    def test_mixed_inputs_dedupe(self):
        r = P.preflight([QUANT_PLAN, QUANT_ELF], allow_waiver=True)
        self.assertTrue(r.ok, r.text())
        self.assertEqual(len(r.plans), 1)
        self.assertEqual(len(r.elfs), 1)
        e = r.elfs[0]
        self.assertEqual(os.path.abspath(e["path"]),
                         os.path.abspath(QUANT_ELF))
        self.assertTrue(e["requested"])
        self.assertEqual(len(e["referenced_by"]), 1)
        self.assertEqual(r.counts()["targets"], 2)


class TestDirectoryAndJson(PreflightTestBase):
    def test_directory_input_and_json_cli(self):
        plan = os.path.join(self.tmp, "plan_64x40.xkg")
        elf = os.path.join(self.tmp, "quant.elf")
        shutil.copyfile(QUANT_PLAN, plan)
        shutil.copyfile(QUANT_ELF, elf)
        out_json = os.path.join(self.tmp, "sub", "preflight.json")
        rc, out = _run_cli([
            self.tmp, "--allow-waiver", "--json", "--json-out", out_json])
        self.assertEqual(rc, 0, out)
        d = json.loads(out)
        self.assertTrue(d["ok"])
        self.assertEqual(d["counts"]["plans"], 1)
        self.assertEqual(d["counts"]["errors"], 0)
        self.assertEqual(len(d["plans"]), 1)
        ref = d["plans"][0]["elf_refs"][0]
        self.assertEqual(ref["status"], "ok")
        self.assertEqual(ref["elf"], "quant.elf")
        self.assertTrue(os.path.isabs(ref["resolved"]))
        self.assertTrue(os.path.isfile(ref["resolved"]))
        self.assertTrue(os.path.isfile(out_json))
        with open(out_json) as fh:
            d2 = json.load(fh)
        self.assertEqual(d2["ok"], d["ok"])
        self.assertEqual(d2["counts"], d["counts"])
        # API accepts a single string path as well.
        r = P.preflight(self.tmp, allow_waiver=True)
        self.assertTrue(r.ok, r.text())
        self.assertTrue(os.path.isabs(r.plans[0]["path"]))

    def test_json_serializable_and_counts_consistent(self):
        r = P.preflight([E2E_PLAN], allow_waiver=True)
        d = r.to_dict()
        s = json.dumps(d, ensure_ascii=False)
        self.assertGreater(len(s), 100)
        self.assertEqual(d["counts"]["errors"], len(d["errors"]))
        self.assertEqual(d["counts"]["warnings"], len(d["warnings"]))
        self.assertEqual(d["counts"]["missing"], len(d["missing"]))
        self.assertEqual(d["error_codes"], r.codes("ERROR"))
        self.assertEqual(d["warning_codes"], r.codes("WARN"))
        self.assertTrue(d["ok"])
        d_no_find = r.to_dict(include_findings=False)
        self.assertNotIn("findings", d_no_find["plans"][0])
        self.assertNotIn("findings", d_no_find["elfs"][0])

    def test_text_contains_error_codes_and_details(self):
        r = P.preflight([QUANT_PLAN], allow_waiver=False)
        text = r.text()
        self.assertIn("Unwaived ERROR codes:", text)
        self.assertIn("ISA_SYNC_UNVERIFIED", text)
        self.assertIn("ERROR ISA_", text)
        short = r.text(summary=True)
        self.assertNotIn("ERROR ISA_", short)
        self.assertIn("Unwaived ERROR codes:", short)


class TestTileirPolicy(PreflightTestBase):
    """task-55: opt-in --template-policy for TileIR v1 pointwise ELFs."""

    V1_DIR = os.path.join(ROOT, "artifacts/xmnpu/tileir/v1")

    def _plan(self):
        return self._write(
            "tileir.plan",
            "buf a 4096 in\n"
            "buf y 4096 out\n"
            "node n1 tile_14688a7f55ad.elf tile_14688a7f55 "
            "arg=tma:a:3:0:64,4,1:64,4,1,1:64,1,1,1 "
            "arg=tma:a:3:1:64,4,1:64,4,1,1:64,1,1,1 "
            "arg=tma:y:3:2:64,4,1:64,4,1,1:64,1,1,1 "
            "arg=u32:0 arg=u32:0 arg=u32:0\n")

    def test_template_policy_plan_without_waiver(self):
        plan = self._plan()
        r = P.preflight([plan], allow_waiver=False, strict=True,
                        elf_root=self.V1_DIR, template_policy=True)
        self.assertTrue(r.ok, r.text())
        self.assertEqual(r.errors, [])
        self.assertEqual(len(r.plans), 1)
        self.assertGreater(r.plans[0]["waived"], 0)
        # Default (no policy, no waiver) still rejects the new-SHA ELF.
        r2 = P.preflight([plan], allow_waiver=False, strict=True,
                         elf_root=self.V1_DIR)
        self.assertFalse(r2.ok)
        self.assertTrue(r2.codes("ERROR"))
        self.assertIn("ISA_CTRL_UNVERIFIED", r2.codes("ERROR"))
        self.assertIn("ISA_SYNC_UNVERIFIED", r2.codes("ERROR"))
        # Existing SHA-waiver path is unchanged.
        r3 = P.preflight([plan], allow_waiver=True, strict=True,
                         elf_root=self.V1_DIR)
        self.assertTrue(r3.ok, r3.text())

    def test_template_policy_cli(self):
        plan = self._plan()
        rc, out = _run_cli([plan, "--elf-root", self.V1_DIR,
                            "--template-policy", "--summary"])
        self.assertEqual(rc, 0, out)
        self.assertIn("PASS", out)
        rc2, out2 = _run_cli([plan, "--elf-root", self.V1_DIR, "--summary"])
        self.assertEqual(rc2, 1, out2)
        rc3, out3 = _run_cli([plan, "--elf-root", self.V1_DIR,
                              "--allow-waiver", "--summary"])
        self.assertEqual(rc3, 0, out3)


class TestConvGeometryGuard(PreflightTestBase):
    """task-57: E_CONV_GEOMETRY hard error rejects unsafe convSplitHW."""

    def _plan(self, H, W, C=64, OC=64, K=3, pad=1, name="conv.plan",
              stride=1):
        line, p = CO.node_line(
            "n1", "conv_16x16_c16_oc16_3x3_f16.elf", "convSplitHW",
            H, W, C, OC, K, K, pad=pad, stride=stride, dtype="f16")
        return self._write(
            name,
            "buf in %d in\nbuf w %d in\nbuf out %d out\n%s\n"
            % (p["in_size"], p["w_size"], p["out_size"], line))

    def test_safe_conv_geometry_passes(self):
        plan = self._plan(16, 32)
        r = P.preflight([plan], allow_waiver=True, strict=True)
        self.assertTrue(r.ok, r.text())
        self.assertEqual(r.errors, [])
        self.assertNotIn("E_CONV_GEOMETRY", r.codes("ERROR"))
        # squeezenet11 conv13 K=1 path.
        sq = self._plan(13, 13, C=256, OC=48, K=1, pad=0, name="sq.plan")
        rs = P.preflight([sq], allow_waiver=True, strict=True)
        self.assertTrue(rs.ok, rs.text())

    def test_k1_width_alignment_guard(self):
        # task-65: K=1 OC>64 unaligned full-res OW must be hard-rejected.
        for (H, W, C, OC, stride, name) in [
                (16, 56, 64, 128, 1, "k1_bad.plan"),
                (28, 28, 128, 256, 1, "k1_s3.plan"),
                (14, 28, 128, 256, 2, "k1_s2.plan")]:
            plan = self._plan(H, W, C, OC, K=1, pad=0, stride=stride,
                              name=name)
            r = P.preflight([plan], allow_waiver=True, strict=True)
            self.assertFalse(r.ok, (name, r.text()))
            self.assertIn("E_CONV_GEOMETRY", r.codes("ERROR"), r.text())
        # W16/32/64 are aligned/narrow and remain safe.
        for W in (16, 32, 64):
            plan = self._plan(16, W, 64, 128, K=1, pad=0,
                              name="k1_ok%d.plan" % W)
            r = P.preflight([plan], allow_waiver=True, strict=True)
            self.assertTrue(r.ok, (W, r.text()))
            self.assertNotIn("E_CONV_GEOMETRY", r.codes("ERROR"))
        # OC<=64 K=1 unaligned W=56 is device-probed PASS (task-54).
        plan = self._plan(16, 56, 64, 64, K=1, pad=0,
                          name="k1_oc64.plan")
        r = P.preflight([plan], allow_waiver=True, strict=True)
        self.assertTrue(r.ok, r.text())
        self.assertNotIn("E_CONV_GEOMETRY", r.codes("ERROR"))

    def test_k1_oc_gt64_width_guard(self):
        """task-67: stage4 K=1 W14 OC512 (and conservative big-OC
        unaligned cases) are hard-rejected; width_pad W16 / aligned /
        OC<=64 / K>=3 OW<=16 remain accepted."""
        for (H, W, C, OC, stride, name) in [
                (11, 14, 256, 512, 1, "k1_stage4.plan"),
                (11, 14, 256, 512, 2, "k1_stage4_s2.plan"),
                (12, 14, 128, 512, 1, "k1_big_h12.plan"),
                (13, 14, 128, 512, 1, "k1_big_h13.plan"),
                (14, 14, 128, 512, 1, "k1_big_h14.plan"),
                (11, 14, 256, 384, 1, "k1_oc384.plan"),
                (11, 14, 256, 352, 1, "k1_oc352.plan"),
                (11, 13, 256, 512, 1, "k1_w13.plan"),
                (11, 15, 256, 256, 1, "k1_w15.plan")]:
            plan = self._plan(H, W, C, OC, K=1, pad=0, stride=stride,
                              name=name)
            r = P.preflight([plan], allow_waiver=True, strict=True)
            self.assertFalse(r.ok, (name, r.text()))
            self.assertIn("E_CONV_GEOMETRY", r.codes("ERROR"), r.text())
        # W13/W15/H12-14 and OC352/384 are conservative rejects: the raw
        # probes include PASS points, but the rule fails closed for all
        # K=1 OC>64 with OW%16!=0.
        for (H, W, C, OC, name) in [
                (11, 16, 256, 256, "k1_pad16.plan"),
                (10, 16, 256, 512, "k1_h10w16.plan"),
                (16, 16, 64, 256, "k1_aligned16.plan"),
                (16, 32, 64, 256, "k1_aligned32.plan"),
                (11, 14, 256, 64, "k1_oc64_w14.plan")]:
            plan = self._plan(H, W, C, OC, K=1, pad=0, name=name)
            r = P.preflight([plan], allow_waiver=True, strict=True)
            self.assertTrue(r.ok, (name, r.text()))
            self.assertNotIn("E_CONV_GEOMETRY", r.codes("ERROR"))
        # H11 W16 OC512 would fit width alignment but exceeds SMEM_LIMIT.
        plan = self._plan(11, 16, 256, 512, K=1, pad=0,
                          name="k1_smem512.plan")
        r = P.preflight([plan], allow_waiver=True, strict=True)
        self.assertFalse(r.ok, r.text())
        self.assertIn("E_CONV_GEOMETRY", r.codes("ERROR"), r.text())
        # K>=2 single-column class with OC<=64 stayed safe (task-69 later
        # removed the OW<=16 exemption only for OC>64).
        plan = self._plan(16, 10, 64, 64, K=3, pad=1, name="k3_col16.plan")
        r = P.preflight([plan], allow_waiver=True, strict=True)
        self.assertTrue(r.ok, r.text())
        self.assertNotIn("E_CONV_GEOMETRY", r.codes("ERROR"))

    def test_k_ge2_oc_gt64_width_guard(self):
        """task-69: squeezenet11 conv21 G2 K=3 pad1 W13 C64 OC256 is
        hard-rejected (36.2% ndiff/NaN); G1 C48 OC192 is a conservative
        reject; G3/G4 W16 and G5 OC<=64 W13 remain accepted."""
        for (H, W, C, OC, name) in [
                (13, 13, 64, 256, "sq_conv21.plan"),
                (13, 13, 48, 192, "sq_g1_conservative.plan")]:
            plan = self._plan(H, W, C, OC, K=3, pad=1, name=name)
            r = P.preflight([plan], allow_waiver=True, strict=True)
            self.assertFalse(r.ok, (name, r.text()))
            self.assertIn("E_CONV_GEOMETRY", r.codes("ERROR"), r.text())
            msg = "\n".join(str(e) for e in r.errors)
            self.assertIn("width alignment", msg)
            self.assertIn("OC>64", msg)
        for (H, W, C, OC, name) in [
                (13, 16, 64, 256, "sq_g3_pad16.plan"),
                (16, 16, 64, 256, "sq_g4_w16.plan"),
                (13, 13, 64, 64, "sq_g5_oc64.plan"),
                (16, 16, 64, 128, "sq_aligned_oc128.plan")]:
            plan = self._plan(H, W, C, OC, K=3, pad=1, name=name)
            r = P.preflight([plan], allow_waiver=True, strict=True)
            self.assertTrue(r.ok, (name, r.text()))
            self.assertNotIn("E_CONV_GEOMETRY", r.codes("ERROR"))
        # Relaxed/strict=False still rejects hard geometry findings.
        plan = self._plan(13, 13, 64, 256, K=3, pad=1,
                          name="sq_conv21_relaxed.plan")
        r = P.preflight([plan], allow_waiver=True, strict=False)
        self.assertFalse(r.ok)
        self.assertIn("E_CONV_GEOMETRY", r.codes("ERROR"))

    def test_unsafe_conv_geometry_hard_error(self):
        plan = self._plan(28, 56)
        r = P.preflight([plan], allow_waiver=True, strict=True)
        self.assertFalse(r.ok)
        self.assertIn("E_CONV_GEOMETRY", r.codes("ERROR"))
        self.assertEqual(r.counts()["errors"], 1)
        msg = "\n".join(str(e) for e in r.errors)
        self.assertIn("H=28 W=56 C=64 OC=64 K=3x3 pad=1", msg)
        self.assertIn("0x80000", msg)
        # fail_on_warn/relaxed mode still rejects hard geometry.
        r2 = P.preflight([plan], allow_waiver=True, strict=False)
        self.assertFalse(r2.ok)
        self.assertIn("E_CONV_GEOMETRY", r2.codes("ERROR"))
        rc, out = _run_cli([plan, "--allow-waiver", "--summary"])
        self.assertEqual(rc, 1, out)
        self.assertIn("XNPU PREFLIGHT: FAIL", out)
        self.assertIn("E_CONV_GEOMETRY", out)
        d = P.preflight([plan], allow_waiver=True, strict=True).to_dict()
        self.assertIn("E_CONV_GEOMETRY", d["error_codes"])
        self.assertFalse(d["ok"])


class TestTask70T71Advisories(PreflightTestBase):
    """task-70 large-plan warning and task-71 gather*TmaSt hard guard."""

    GATHER_PROBE_DIR = os.path.join(ROOT, "artifacts/xmnpu",
                                    "fsr402_gather_kprobe")

    def _gather_plan(self, K=64, block=(32, 112, 1), name="gather.plan"):
        txt = (
            "buf d 5120 in\nbuf o 5120 out\nbuf idx 4352 in\n"
            "node n0 elf30_gatherFloat.elf gatherInt8TmaSt "
            "arg=tma:o:1:0:16,%d,1:16,%d,1,1:16,%d,1,1 "
            "arg=va:d arg=va:idx "
            "arg=u32:1 arg=u32:16 arg=u32:%d arg=u32:%d "
            "arg=u32:16 arg=u32:%d arg=u32:1 arg=u32:1 "
            "block=%d,%d,%d dispatch=1,1,1 grid=1,1,1 shared=0x20000 "
            "interleave=1 traversal=0\n"
            % (K, K, K, K, K, K, block[0], block[1], block[2]))
        return self._write(name, txt)

    def _large_plan(self, n, name):
        lines = ["buf in 4096 in", "buf zout 4096 out"]
        lines += ["node z%d asm_kernels.elf zeroKernel arg=ptr:zout "
                  "arg=ptr:in arg=u64:300" % i for i in range(n)]
        return self._write(name, "\n".join(lines) + "\n")

    def test_gather_k64_passes_with_waiver(self):
        plans = [os.path.join(self.GATHER_PROBE_DIR, k, "plan.xkg")
                 for k in ("k63", "k64")]
        for p in plans:
            r = P.preflight([p], allow_waiver=True, strict=True)
            self.assertTrue(r.ok, (p, r.text()))
            self.assertNotIn("E_GATHER_THREADS", r.codes("ERROR"))
            self.assertNotIn("HOST_GATHER_THREADS", r.codes("ERROR"))

    def test_gather_overlimit_fails_even_with_waiver(self):
        names = ("k65", "k66", "k65_by64", "k66_by64", "k80_by64",
                 "k128_by64", "k128_by32")
        for name in names:
            p = os.path.join(self.GATHER_PROBE_DIR, name, "plan.xkg")
            r = P.preflight([p], allow_waiver=True, strict=True)
            self.assertFalse(r.ok, (name, r.text()))
            self.assertIn("E_GATHER_THREADS", r.codes("ERROR"),
                          (name, r.text()))
            self.assertEqual(r.codes("ERROR").get("E_GATHER_THREADS"), 1,
                             (name, r.text()))
            # waiver must not hide the hard error.
            self.assertGreaterEqual(r.counts()["waived"], 0)
            self.assertTrue(any("E_GATHER_THREADS" in
                                str(x) for x in r.errors), r.text())
        # The legacy ct2d baseline plan is K=128 too.
        ct2d = os.path.join(ROOT, "artifacts/xmnpu/fsr402_ct2d_probe",
                            "ct2d.plan")
        r = P.preflight([ct2d], allow_waiver=True, strict=True)
        self.assertFalse(r.ok, r.text())
        self.assertIn("E_GATHER_THREADS", r.codes("ERROR"))

    def test_gather_k112_cli_and_host_reject(self):
        p = self._gather_plan(K=112, block=(32, 112, 1))
        rc, out = _run_cli([p, "--allow-waiver", "--summary"])
        self.assertEqual(rc, 1, out)
        self.assertIn("E_GATHER_THREADS", out)
        self.assertIn("XNPU PREFLIGHT: FAIL", out)
        r = P.preflight([p], allow_waiver=True, strict=True)
        self.assertIn("E_GATHER_THREADS", r.codes("ERROR"))
        # host_constraints reports the same rule in its own HOST_ namespace.
        h = G.host_constraints(p)
        self.assertFalse(h["ok"], h)
        self.assertIn("HOST_GATHER_THREADS",
                      [v["code"] for v in h["violations"]])
        # A relaxed preflight still rejects the hard gather rule.
        r2 = P.preflight([p], allow_waiver=True, strict=False)
        self.assertFalse(r2.ok, r2.text())
        self.assertIn("E_GATHER_THREADS", r2.codes("ERROR"))

    def test_large_plan_4096_silent(self):
        p = self._large_plan(4096, "large_4096.plan")
        r = P.preflight([p], allow_waiver=True, strict=True)
        self.assertTrue(r.ok, r.text())
        self.assertNotIn("PLAN_LARGE_INSTANTIATE", r.codes("WARN"))
        self.assertEqual(r.warnings, [])

    def test_large_plan_4097_warns_and_fail_on_warn_cli(self):
        p = self._large_plan(4097, "large_4097.plan")
        r = P.preflight([p], allow_waiver=True, strict=True)
        self.assertTrue(r.ok, r.text())
        self.assertIn("PLAN_LARGE_INSTANTIATE", r.codes("WARN"),
                      r.text())
        self.assertNotIn("PLAN_LARGE_INSTANTIATE", r.codes("ERROR"))
        self.assertEqual(r.codes("WARN").get("PLAN_LARGE_INSTANTIATE"), 1)
        self.assertTrue(any("above the 4096-node auto-split threshold"
                            in w["message"] for w in r.warnings), r.warnings)
        # Default --allow-waiver still PASS; --fail-on-warn turns the
        # unwaived advisory into exit 1 without making it an ERROR.
        rc, out = _run_cli([p, "--allow-waiver", "--summary"])
        self.assertEqual(rc, 0, out)
        self.assertIn("XNPU PREFLIGHT: PASS", out)
        self.assertIn("PLAN_LARGE_INSTANTIATE", out)
        rc2, out2 = _run_cli([p, "--allow-waiver", "--fail-on-warn",
                              "--summary"])
        self.assertEqual(rc2, 1, out2)
        self.assertIn("XNPU PREFLIGHT: FAIL", out2)
        self.assertIn("Unwaived WARN codes", out2)
        self.assertIn("PLAN_LARGE_INSTANTIATE", out2)


class TestElemProvenance(PreflightTestBase):
    """task-72: preflight gate for dynamic elem_*.elf provenance."""

    def _fixture(self):
        cfg = KE.norm_cfg(ka=2.0, bias=1.0)
        name = KE.kernel_name(cfg)
        h = hashlib.md5(
            ",".join(sorted([name])).encode()).hexdigest()[:8]
        fn = "elem_%s.elf" % h
        self._write(fn, KE.build_elf_bytes({name: cfg}))
        plan = self._write(
            "elem.plan",
            "buf a 4096 in\nbuf b 4096 in\nbuf y 4096 out\n"
            "node n0_elem_affine_f32 %s %s "
            "arg=tma:a:3:0:512,1,1:512,1,1,1:512,1,1,1 "
            "arg=tma:b:3:1:512,1,1:512,1,1,1:512,1,1,1 "
            "arg=tma:y:3:2:512,1,1:512,1,1,1:512,1,1,1 "
            "arg=u32:0 arg=u32:0 arg=u32:0 "
            "block=512 dispatch=1 traversal=0 shared=0x20000\n"
            % (fn, name))
        return plan, os.path.join(self.tmp, fn)

    def test_allow_waiver_accepts_and_default_rejects(self):
        plan, _elf = self._fixture()
        r = P.preflight([plan], allow_waiver=True, strict=True,
                        elf_root=self.tmp)
        self.assertTrue(r.ok, r.text())
        self.assertEqual(r.errors, [])
        self.assertEqual(r.codes("ERROR"), {})
        self.assertEqual(r.counts()["waived"], 11)
        self.assertEqual(len(r.elfs), 1)

        r2 = P.preflight([plan], allow_waiver=False, strict=True,
                         elf_root=self.tmp)
        self.assertFalse(r2.ok)
        self.assertIn("ISA_SYNC_UNVERIFIED", r2.codes("ERROR"))
        self.assertIn("ISA_CTRL_UNVERIFIED", r2.codes("ERROR"))
        self.assertNotIn("ELF_ELEM_PROVENANCE_MISMATCH",
                         r2.codes("ERROR"))

        rc, out = _run_cli([plan, "--elf-root", self.tmp,
                            "--allow-waiver", "--summary"])
        self.assertEqual(rc, 0, out)
        self.assertIn("PASS", out)
        rc2, out2 = _run_cli([plan, "--elf-root", self.tmp, "--summary"])
        self.assertEqual(rc2, 1, out2)
        self.assertIn("FAIL", out2)
        self.assertIn("ISA_SYNC_UNVERIFIED", out2)

    def test_tampered_elf_fails_even_with_allow_waiver(self):
        plan, elf = self._fixture()
        with open(elf, "rb") as fh:
            data = bytearray(fh.read())
        raw = G._parse_elf_raw(bytes(data), elf)
        sec = next(s for s in raw.sections
                   if s.name.startswith(".k_text."))
        data[sec.offset + 62 * 8] ^= 1
        with open(elf, "wb") as fh:
            fh.write(data)
        r = P.preflight([plan], allow_waiver=True, strict=True,
                        elf_root=self.tmp)
        self.assertFalse(r.ok)
        self.assertIn("ELF_ELEM_PROVENANCE_MISMATCH",
                      r.codes("ERROR"))
        rc, out = _run_cli([plan, "--elf-root", self.tmp,
                            "--allow-waiver", "--summary"])
        self.assertEqual(rc, 1, out)
        self.assertIn("ELF_ELEM_PROVENANCE_MISMATCH", out)


class TestTileirProvenance(PreflightTestBase):
    """task-77: preflight gate for dynamic tile_<12hex>.elf provenance."""

    def _fixture(self):
        funcs = [T.pointwise(
            "relu_f16", "f16", 512, T.relu(T.ld("a")),
            in_dtype="f16", out_dtype="f16")]
        name = T.elf_name_for_funcs(funcs)
        data = T.elf_bytes_for_funcs(funcs)
        kernel = T.func_kernel_name(funcs[0])
        self._write(name, data)
        rec = TP.build_tile_recipe(funcs, elf_name=name, elf_data=data)
        recipe = self._write(
            name[:-4] + ".recipe.json",
            json.dumps(rec, ensure_ascii=False, sort_keys=True, indent=1))
        tma = "512,1,1:512,1,1,1:512,1,1,1"
        plan = self._write(
            "plan.xkg",
            "buf a 1024 in\nbuf b 1024 in\nbuf c 1024 out\n"
            "node n0 %s %s "
            "arg=tma:a:2:0:%s arg=tma:b:2:1:%s arg=tma:c:2:2:%s "
            "arg=u32:0 arg=u32:0 arg=u32:0 "
            "block=512 dispatch=1 traversal=0 shared=0x20000\n"
            % (name, kernel, tma, tma, tma))
        return plan, os.path.join(self.tmp, name), recipe

    def test_allow_waiver_accepts_and_default_rejects(self):
        plan, _elf, _recipe = self._fixture()
        r = P.preflight([plan], allow_waiver=True, strict=True,
                        elf_root=self.tmp)
        self.assertTrue(r.ok, r.text())
        self.assertEqual(r.errors, [])
        self.assertEqual(r.codes("ERROR"), {})
        self.assertGreater(r.counts()["waived"], 0)
        self.assertEqual(len(r.elfs), 1)

        r2 = P.preflight([plan], allow_waiver=False, strict=True,
                         elf_root=self.tmp)
        self.assertFalse(r2.ok)
        self.assertIn("ISA_SYNC_UNVERIFIED", r2.codes("ERROR"))
        self.assertNotIn("ELF_TILEIR_PROVENANCE_MISMATCH",
                         r2.codes("ERROR"))

        rc, out = _run_cli([plan, "--elf-root", self.tmp,
                            "--allow-waiver", "--summary"])
        self.assertEqual(rc, 0, out)
        self.assertIn("PASS", out)
        rc2, out2 = _run_cli([plan, "--elf-root", self.tmp, "--summary"])
        self.assertEqual(rc2, 1, out2)
        self.assertIn("FAIL", out2)

    def test_missing_and_tampered_recipe_fail_even_with_allow_waiver(self):
        plan, elf, recipe = self._fixture()
        os.unlink(recipe)
        r = P.preflight([plan], allow_waiver=True, strict=True,
                        elf_root=self.tmp)
        self.assertFalse(r.ok, r.text())
        self.assertIn("ELF_TILEIR_PROVENANCE_MISMATCH", r.codes("ERROR"))
        rc, out = _run_cli([plan, "--elf-root", self.tmp,
                            "--allow-waiver", "--summary"])
        self.assertEqual(rc, 1, out)
        self.assertIn("ELF_TILEIR_PROVENANCE_MISMATCH", out)
        # Direct ELF input is gated by the same rule.
        rd = P.preflight([elf], allow_waiver=True, strict=True)
        self.assertFalse(rd.ok, rd.text())
        self.assertIn("ELF_TILEIR_PROVENANCE_MISMATCH", rd.codes("ERROR"))

        # Restore the recipe, then tamper with a kernel text byte.
        funcs = [T.pointwise(
            "relu_f16", "f16", 512, T.relu(T.ld("a")),
            in_dtype="f16", out_dtype="f16")]
        name = T.elf_name_for_funcs(funcs)
        data = T.elf_bytes_for_funcs(funcs)
        rec = TP.build_tile_recipe(funcs, elf_name=name, elf_data=data)
        with open(recipe, "w") as fh:
            json.dump(rec, fh, ensure_ascii=False, sort_keys=True)
        raw = G._parse_elf_raw(data, elf)
        sec = next(s for s in raw.sections if s.name.startswith(".k_text."))
        bad = bytearray(data)
        bad[sec.offset + 70 * 8] ^= 1
        with open(elf, "wb") as fh:
            fh.write(bad)
        r3 = P.preflight([plan], allow_waiver=True, strict=True,
                         elf_root=self.tmp)
        self.assertFalse(r3.ok, r3.text())
        self.assertIn("ELF_TILEIR_PROVENANCE_MISMATCH", r3.codes("ERROR"))


class TestExactConvInt8Provenance(PreflightTestBase):
    """task-95: preflight accepts exactconv_int8.elf only via provenance."""

    SPEC = EO.ExactConvSpec(
        in_kind="u8", w_kind="s8", out_kind="f32", C=32, OC=16,
        phases=1, phase_base=0, bias=False, post_scale=None,
        w_scale=1.0, weight_mode="replicated")
    KERNEL = "ExactConv_u8_ws8_p1_c32_o16_f32Kernel"
    MODULE = "exactconv_int8_kernel.mida"

    def _elf(self, *, module_name=None, mutate=False):
        data = EO.build_elf_bytes([self.SPEC],
                                  module_name=module_name or self.MODULE)
        if mutate:
            raw = G._parse_elf_raw(data, os.path.join(self.tmp, "x.elf"))
            sec = next(s for s in raw.sections
                       if s.name == ".k_text." + self.KERNEL)
            bad = bytearray(data)
            bad[sec.offset + 16] ^= 1
            data = bytes(bad)
        return self._write("exactconv_int8.elf", data)

    def _plan(self):
        return self._write(
            "exactconv_int8.plan",
            "buf A 1024 in\nbuf B 512 in\nbuf C 2048 out\n"
            "node n0 exactconv_int8.elf %s "
            "arg=tma:A:1:0:1024,1,1:1024,1,1,1:1024,1,1,1 "
            "arg=tma:B:1:1:512,1,1:512,1,1,1:512,1,1,1 "
            "arg=tma:C:3:2:512,1,1:512,1,1,1:512,1,1,1 "
            "arg=u32:0 arg=u32:0 arg=u32:0 "
            "block=512 dispatch=1 traversal=0 shared=0x20000\n" % self.KERNEL)

    def test_plan_passes_with_waiver_and_template_policy(self):
        self._elf()
        plan = self._plan()
        for template_policy in (False, True):
            with self.subTest(template_policy=template_policy):
                r = P.preflight([plan], allow_waiver=True, strict=True,
                                elf_root=self.tmp,
                                template_policy=template_policy)
                self.assertTrue(r.ok, r.text())
                self.assertEqual(r.errors, [])
                self.assertEqual(r.codes("ERROR"), {})
                self.assertGreater(r.counts()["waived"], 0)
                self.assertEqual(len(r.elfs), 1)
                self.assertTrue(r.elfs[0]["ok"], r.elfs[0])

    def test_plan_without_waiver_rejected_on_stock_policy(self):
        self._elf()
        plan = self._plan()
        r = P.preflight([plan], allow_waiver=False, strict=True,
                        elf_root=self.tmp)
        self.assertFalse(r.ok)
        self.assertIn("ISA_SYNC_UNVERIFIED", r.codes("ERROR"))
        self.assertIn("ISA_CTRL_UNVERIFIED", r.codes("ERROR"))
        self.assertNotIn("ELF_EXACTCONV_PROVENANCE_MISMATCH",
                         r.codes("ERROR"))
        self.assertEqual(r.counts()["waived"], 0)

    def test_tampered_and_wrong_module_elf_rejected_even_with_waiver(self):
        plan = self._plan()
        cases = {
            "kernel-text-bitflip": self._elf(mutate=True),
            "wrong-module-name": self._elf(
                module_name="exactconv_int8.mida"),
        }
        for label, elf in cases.items():
            with self.subTest(label=label):
                self.assertEqual(os.path.basename(elf), "exactconv_int8.elf")
                for direct in ([elf], [plan]):
                    r = P.preflight(direct, allow_waiver=True, strict=True,
                                    elf_root=self.tmp,
                                    template_policy=True)
                    self.assertFalse(r.ok, "%s: %s\n%s"
                                     % (label, direct, r.text()))
                    self.assertIn("ELF_EXACTCONV_PROVENANCE_MISMATCH",
                                  r.codes("ERROR"), r.text())
                    self.assertEqual(r.counts()["waived"], 0)

    def test_direct_elf_target_passes_with_waiver(self):
        elf = self._elf()
        r = P.preflight([elf], allow_waiver=True, strict=True)
        self.assertTrue(r.ok, r.text())
        self.assertEqual(r.errors, [])
        self.assertGreater(r.counts()["waived"], 0)
        r2 = P.preflight([elf], allow_waiver=False, strict=True)
        self.assertFalse(r2.ok)
        self.assertEqual(r2.counts()["waived"], 0)


class TestVecpointPlanContract(PreflightTestBase):
    """task-76: default e2e/preflight path accepts the enrolled fixed ELF."""

    ELF_ROOT = os.path.join(ROOT, "artifacts/xmnpu/kernels")

    def _fixture(self, dispatch: int = 196):
        return self._write(
            "vecpoint.plan",
            "buf a 401408 out\nbuf out 401408 out\n"
            "node n0_scale tile_pointwise_f32.elf tile_ed0fe47577 "
            "arg=tma:a:3:0:512,196,1:512,196,1,1:512,1,1,1 "
            "arg=tma:a:3:1:512,196,1:512,196,1,1:512,1,1,1 "
            "arg=tma:out:3:2:512,196,1:512,196,1,1:512,1,1,1 "
            "arg=u32:0 arg=u32:0 arg=u32:0 "
            "block=512 dispatch=%d traversal=0 shared=0x20000\n"
            % dispatch)

    def test_allow_waiver_accepts_and_default_rejects(self):
        plan = self._fixture()
        r = P.preflight([plan], allow_waiver=True, strict=True,
                        elf_root=self.ELF_ROOT)
        self.assertTrue(r.ok, r.text())
        self.assertEqual(r.errors, [])
        self.assertEqual(r.codes("ERROR"), {})
        self.assertGreater(r.counts()["waived"], 0)
        self.assertEqual(len(r.elfs), 1)
        self.assertTrue(r.elfs[0]["ok"], r.elfs[0])

        r2 = P.preflight([plan], allow_waiver=False, strict=True,
                         elf_root=self.ELF_ROOT)
        self.assertFalse(r2.ok)
        self.assertIn("ISA_SYNC_UNVERIFIED", r2.codes("ERROR"))
        self.assertIn("ISA_CTRL_UNVERIFIED", r2.codes("ERROR"))
        self.assertEqual(r2.counts()["waived"], 0)

    def test_plan_contract_hard_error_even_with_waiver(self):
        plan = self._fixture(dispatch=195)
        r = P.preflight([plan], allow_waiver=True, strict=True,
                        elf_root=self.ELF_ROOT)
        self.assertFalse(r.ok, r.text())
        self.assertIn("PLAN_VECPOINT_LAUNCH", r.codes("ERROR"))
        self.assertEqual(r.codes("ERROR").get("PLAN_VECPOINT_LAUNCH"), 1)


class TestTmaLoopV2APolicy(PreflightTestBase):
    """task-93 P-L2a v2a probe: exact-SHA tma_loop_v2a contract in preflight.

    The ELF 3c46ba06… and corrected plan cbfbe116… are recorded device
    failures (2026-12-22 15:53, c buffer all zero, runner healthy; notes
    §9.38) and are rejected fail-closed under every --allow-waiver /
    --template-policy combination via ELF_DEVICE_FAIL_RECORDED /
    PLAN_PL1_DEVICE_FAILED.  Structural plan checks remain forensic.
    """

    DIR = os.path.join(ROOT, "artifacts/xmnpu/p2tmaloop_v2")
    ELF = os.path.join(DIR, "probe_ProbeTmaLoopV2F32_3c46ba0604.elf")
    PLAN = os.path.join(DIR, "pl2a_tmaloop_v2.xkg")
    SHA = "3c46ba060427d2ebeee44f8611b449e55668f7cd5e821c25a3aada52a25a49fb"
    PLAN_SHA = (
        "cbfbe116d4230036995bf8abe9a3e0860639563616c228e08fed5f31510887e6")

    def _plan(self, rows: int = 2, count: int = 2,
              name: str = "v2a_bad.plan") -> str:
        args = (
            "arg=tma:a:3:0:512,%d,1:512,%d,1,1:512,%d,1,1 "
            "arg=tma:c:3:1:512,%d,1:512,%d,1,1:512,%d,1,1 "
            "arg=u64:%d"
            % (rows, rows, rows, rows, rows, rows, count))
        return self._write(
            name,
            "buf a 4096 zero\nbuf c 4096 zero\n"
            "node n0 %s ProbeTmaLoopV2F32 %s "
            "block=512 dispatch=1 traversal=0 shared=0x20000\n"
            % (os.path.basename(self.ELF), args))

    def test_plan_and_elf_fail_closed_all_modes(self):
        self.assertEqual(G._sha256_file(self.ELF), self.SHA)
        self.assertEqual(G._sha256_file(self.PLAN), self.PLAN_SHA)
        for aw, tp in ((False, False), (True, False), (False, True),
                       (True, True)):
            r = P.preflight([self.PLAN], allow_waiver=aw,
                            template_policy=tp, strict=True,
                            elf_root=self.DIR)
            self.assertFalse(r.ok, "released FAILED plan (aw=%r tp=%r)\n%s"
                             % (aw, tp, r.text()))
            self.assertIn("PLAN_PL1_DEVICE_FAILED", r.codes("ERROR"))
            self.assertIn("ELF_DEVICE_FAIL_RECORDED", r.codes("ERROR"))
            self.assertEqual(r.counts()["waived"], 0)
            self.assertEqual(len(r.elfs), 1)
            self.assertFalse(r.elfs[0]["ok"], r.elfs[0])
            self.assertIn("ELF_DEVICE_FAIL_RECORDED", r.elfs[0]["codes"])
            r = P.preflight([self.ELF], allow_waiver=aw,
                            template_policy=tp, strict=True,
                            elf_root=self.DIR)
            self.assertFalse(r.ok, "released FAILED ELF (aw=%r tp=%r)\n%s"
                             % (aw, tp, r.text()))
            self.assertIn("ELF_DEVICE_FAIL_RECORDED", r.codes("ERROR"))
            self.assertEqual(r.counts()["waived"], 0)

    def test_default_without_waiver_or_policy_rejects(self):
        for target in (self.PLAN, self.ELF):
            r = P.preflight([target], allow_waiver=False,
                            template_policy=False, strict=True,
                            elf_root=self.DIR)
            self.assertFalse(r.ok, r.text())
            self.assertIn("ISA_SYNC_UNVERIFIED", r.codes("ERROR"))
            self.assertIn("ISA_CTRL_UNVERIFIED", r.codes("ERROR"))
            self.assertEqual(r.counts()["waived"], 0)
            self.assertEqual(r.counts()["warnings"], 0)

    def test_structural_plan_errors_unwaived_even_with_allow_waiver(self):
        bad = self._plan(rows=2, count=3, name="bad_count.plan")
        r = P.preflight([bad], allow_waiver=True, template_policy=True,
                        strict=True, elf_root=self.DIR)
        self.assertFalse(r.ok, r.text())
        self.assertIn("PLAN_TMA_LOOP_V2A_COUNT", r.codes("ERROR"))
        self.assertNotIn("PLAN_TMA_LOOP_V2A_COUNT",
                         r.codes("WARN"))
        self.assertIn("PLAN_TMA_LOOP_V2A_SHA", r.codes("ERROR"))
        self.assertIn("PLAN_PL1_DEVICE_FAILED", r.codes("ERROR"))
        # Synthetic plans never match the pinned corrected plan sha and are
        # rejected fail-closed even when the structural geometry is valid.
        bad2 = self._plan(count=2, name="ok_count.plan")
        r2 = P.preflight([bad2], allow_waiver=True, template_policy=True,
                         strict=True, elf_root=self.DIR)
        self.assertFalse(r2.ok, r2.text())
        self.assertIn("PLAN_TMA_LOOP_V2A_SHA", r2.codes("ERROR"))
        self.assertIn("PLAN_PL1_DEVICE_FAILED", r2.codes("ERROR"))
        self.assertNotIn("PLAN_TMA_LOOP_V2A_TMA", r2.codes("ERROR"))
        self.assertNotIn("PLAN_TMA_LOOP_V2A_COUNT", r2.codes("ERROR"))

    def test_old_p3_geometry_plan_is_rejected(self):
        old = self._write(
            "old_p3.plan",
            "buf a 4096 zero\nbuf c 4096 zero\n"
            "node n0 %s ProbeTmaLoopV2F32 "
            "arg=tma:a:3:0:512,2,1:512,2,1,1:512,1,1,1 "
            "arg=tma:c:3:1:512,2,1:512,2,1,1:512,1,1,1 "
            "arg=u64:2 block=512 dispatch=1 traversal=0 shared=0x20000\n"
            % os.path.basename(self.ELF))
        r = P.preflight([old], allow_waiver=True, template_policy=True,
                        strict=True, elf_root=self.DIR)
        self.assertFalse(r.ok, r.text())
        self.assertIn("PLAN_TMA_LOOP_V2A_TMA", r.codes("ERROR"))
        self.assertIn("PLAN_TMA_LOOP_V2A_SHA", r.codes("ERROR"))
        self.assertIn("PLAN_PL1_DEVICE_FAILED", r.codes("ERROR"))

    def test_cli_exit_codes(self):
        rc, out = _run_cli([self.PLAN, "--allow-waiver",
                            "--template-policy", "--summary",
                            "--elf-root", self.DIR])
        self.assertEqual(rc, 1, out)
        rc, out = _run_cli([self.ELF, "--template-policy", "--summary"])
        self.assertEqual(rc, 1, out)
        rc, out = _run_cli([self.PLAN, "--summary",
                            "--elf-root", self.DIR])
        self.assertEqual(rc, 1, out)
        bad = self._plan(rows=9, count=9, name="bad_rows.plan")
        rc, out = _run_cli([bad, "--allow-waiver", "--template-policy",
                            "--summary", "--elf-root", self.DIR])
        self.assertEqual(rc, 1, out)
        self.assertIn("PLAN_TMA_LOOP_V2A_TMA", out)


class TestInt8KernelsProvenance(PreflightTestBase):
    """task-95: v480-style plan with exactconv_int8.elf + int8_kernels.elf.

    Builder provenance accepts the reviewed two-kernel ELF (notes §9.39);
    without --allow-waiver the stock policy findings still fail.  Device NOT
    RUN (local plan/preflight only).
    """

    ELF_ROOT = os.path.join(ROOT, "artifacts/xmnpu/kernels")
    EXACTCONV = os.path.join(ELF_ROOT, "exactconv_int8.elf")
    INT8 = os.path.join(ELF_ROOT, "int8_kernels.elf")
    EXACTCONV_SHA = (
        "bf2b16917ba24db4814c28afa5ed1d5555d93a7d0195e4429817f1f050b1bac1")
    INT8_SHA = "1e69227d7b402b272fd4f4a1399737826e2b71edcb22f86e8b64ac3718ec3e71"

    def _plan(self, *, name: str = "v480.plan",
              int8: str = "int8_kernels.elf",
              with_exactconv: bool = True) -> str:
        lines = []
        if with_exactconv:
            lines += [
                "buf x_in 401408 in",
                "buf w_b 200704 in",
                "buf p_f32 802816 zero",
            ]
        else:
            lines += ["buf p_f32 802816 zero"]
        lines += [
            "buf bias_p 802816 in",
            "buf tot_s32 802816 zero",
            "buf r32_p 802816 in",
            "buf y_u8 200704 out",
        ]
        if with_exactconv:
            lines.append(
                "node n0_exactconv exactconv_int8.elf "
                "ExactConv_u8_ws8_p1_c32_o16_f32Kernel "
                "arg=tma:x_in:1:0:1024,392,1:1024,392,1,1:1024,1,1,1 "
                "arg=tma:w_b:1:1:512,392,1:512,392,1,1:512,1,1,1 "
                "arg=tma:p_f32:3:2:512,392,1:512,392,1,1:512,1,1,1 "
                "arg=u32:0 arg=u32:0 arg=u32:0 "
                "block=512 dispatch=392 traversal=0 shared=0x20000")
        lines += [
            "node n1_merge %s Int8MergeS32Kernel "
            "arg=tma:p_f32:3:0:512,1,1:512,392,1,1:512,1,1,1 "
            "arg=tma:bias_p:3:1:512,1,1:512,392,1,1:512,1,1,1 "
            "arg=tma:tot_s32:3:2:512,1,1:512,392,1,1:512,1,1,1 "
            "arg=u32:0 arg=u32:0 arg=u32:0 "
            "block=512 dispatch=392 traversal=0 shared=0x20000" % int8,
            "node n2_dd %s Int8DdRequantU8Kernel "
            "arg=tma:tot_s32:3:0:512,1,1:512,392,1,1:512,1,1,1 "
            "arg=tma:r32_p:3:1:512,1,1:512,392,1,1:512,1,1,1 "
            "arg=tma:y_u8:1:2:512,1,1:512,392,1,1:512,1,1,1 "
            "arg=u32:1122893824 arg=u32:0 arg=u32:0 "
            "block=512 dispatch=392 traversal=0 shared=0x20000" % int8,
        ]
        if with_exactconv:
            lines.append("edge n0_exactconv n1_merge")
        lines.append("edge n1_merge n2_dd")
        return self._write(name, "\n".join(lines) + "\n")

    def test_plan_acceptance_and_default_rejection(self):
        self.assertEqual(G._sha256_file(self.EXACTCONV),
                         self.EXACTCONV_SHA)
        self.assertEqual(G._sha256_file(self.INT8), self.INT8_SHA)
        plan = self._plan()
        r = P.preflight([plan], allow_waiver=True, strict=True,
                        elf_root=self.ELF_ROOT)
        self.assertTrue(r.ok, r.text())
        self.assertEqual(r.errors, [])
        self.assertEqual(r.codes("ERROR"), {})
        self.assertGreater(r.counts()["waived"], 3000)
        self.assertEqual(len(r.elfs), 2)
        for e in r.elfs:
            self.assertTrue(e["ok"], e)
            self.assertGreater(e["waived"], 0, e)
        r2 = P.preflight([plan], allow_waiver=False, strict=True,
                         elf_root=self.ELF_ROOT)
        self.assertFalse(r2.ok, r2.text())
        self.assertIn("ISA_SYNC_UNVERIFIED", r2.codes("ERROR"))
        self.assertIn("ISA_CTRL_UNVERIFIED", r2.codes("ERROR"))
        self.assertEqual(r2.counts()["waived"], 0)

    def test_tampered_int8_elf_fails_even_with_waiver(self):
        shutil.copyfile(self.EXACTCONV, os.path.join(self.tmp,
                                                     "exactconv_int8.elf"))
        data = bytearray(open(self.INT8, "rb").read())
        data[-8] ^= 0x01
        self._write("int8_kernels.elf", bytes(data))
        plan = self._plan(name="tampered.plan", with_exactconv=False)
        r = P.preflight([plan], allow_waiver=True, strict=True,
                        elf_root=self.tmp)
        self.assertFalse(r.ok, r.text())
        self.assertIn("ELF_INT8_KERNELS_PROVENANCE_MISMATCH",
                      r.codes("ERROR"))
        self.assertEqual(r.counts()["waived"], 0)
        self.assertEqual(len(r.elfs), 1)
        self.assertFalse(r.elfs[0]["ok"], r.elfs[0])

    def test_cli_exit_codes(self):
        plan = self._plan()
        rc, out = _run_cli([plan, "--allow-waiver", "--summary",
                            "--elf-root", self.ELF_ROOT])
        self.assertEqual(rc, 0, out)
        rc, out = _run_cli([plan, "--summary",
                            "--elf-root", self.ELF_ROOT])
        self.assertEqual(rc, 1, out)


class TestReduceAnydEnrollment(PreflightTestBase):
    """task-98: 8 reduce_anyd_v1 plans pass preflight with --allow-waiver
    (exact-SHA enrolled ELFs, notes/xmnpu-guard.md §9.40); --no-waiver and
    --template-policy stay fail-closed.  Device NOT RUN.
    """

    DIR = os.path.join(ROOT, "artifacts/xmnpu/p2reduce/device_candidates")
    PLANS = {
        "c1_sum_f32.xkg": "5e8787e223427e9d",
        "c1_f16in_sum.xkg": "97cc72937f39d890",
        "c2_sum_f32.xkg": "867e49c5445d408e",
        "c2_sum_tail_outf16.xkg": "9bd573f20a7517e8",
        "c2_max_f32_tail24.xkg": "ff4026b6dc53016c",
        "c1_min_f16_tail.xkg": "1e324c1494256369",
        "c2_mean_f16.xkg": "fee9180579100748",
        "rb2_sum_f32.xkg": "899e2b8ef783b1c4",
    }

    def test_allow_waiver_all_eight_plans_pass(self):
        for name, sha16 in self.PLANS.items():
            plan = os.path.join(self.DIR, name)
            self.assertTrue(G._sha256_file(plan).startswith(sha16), name)
            r = P.preflight([plan], allow_waiver=True, strict=True)
            self.assertTrue(r.ok, "%s:\n%s" % (name, r.text()))
            self.assertEqual(r.errors, [], name)
            self.assertEqual(r.codes("ERROR"), {}, name)
            self.assertEqual(r.missing, [], name)
            self.assertEqual(len(r.plans), 1, name)
            self.assertGreater(r.counts()["waived"], 0, name)
            self.assertEqual(r.counts()["errors"], 0, name)
            for e in r.elfs:
                self.assertTrue(e["ok"], "%s: %s" % (name, e))
                self.assertGreater(e["waived"], 0, "%s: %s" % (name, e))

    def test_no_waiver_and_template_policy_fail_closed(self):
        plan = os.path.join(self.DIR, "c1_sum_f32.xkg")
        r = P.preflight([plan], allow_waiver=False, strict=True)
        self.assertFalse(r.ok, r.text())
        self.assertIn("ISA_SYNC_UNVERIFIED", r.codes("ERROR"))
        self.assertIn("ISA_CTRL_UNVERIFIED", r.codes("ERROR"))
        self.assertNotIn("TEMPLATE_BODY", r.codes("ERROR"))
        self.assertEqual(r.counts()["waived"], 0)
        rt = P.preflight([plan], allow_waiver=True, strict=True,
                         template_policy=True)
        self.assertFalse(rt.ok, rt.text())
        self.assertIn("TEMPLATE_BODY", rt.codes("ERROR"))
        self.assertIn("TEMPLATE_SYNC", rt.codes("ERROR"))

    def test_tampered_elf_fails_even_with_waiver(self):
        name = "tile_9f61fa0300b5.elf"
        src = os.path.join(self.DIR, name)
        with open(src, "rb") as fh:
            data = bytearray(fh.read())
        data[-8] ^= 0x01
        bad = self._write(name, bytes(data))
        r = P.preflight([bad], allow_waiver=True, strict=True)
        self.assertFalse(r.ok, r.text())
        self.assertIn("ELF_TILEIR_PROVENANCE_MISMATCH",
                      r.codes("ERROR"))
        self.assertEqual(r.counts()["waived"], 0)
        self.assertEqual(len(r.elfs), 1)
        self.assertFalse(r.elfs[0]["ok"], r.elfs[0])

    def test_cli_exit_codes(self):
        plan = os.path.join(self.DIR, "c1_sum_f32.xkg")
        rc, out = _run_cli([plan, "--allow-waiver", "--summary"])
        self.assertEqual(rc, 0, out)
        rc, out = _run_cli([plan, "--summary"])
        self.assertEqual(rc, 1, out)
        rc, out = _run_cli([plan, "--allow-waiver", "--template-policy",
                            "--summary"])
        self.assertEqual(rc, 1, out)

    # ---- task-101: rb2 unbanded device FAIL freeze + large-R rule ---------
    OLD_ELF_SHA = (
        "21a181abb58e30d09e685a3ad150eb3b34af019cf5548932636e596bdbe9fe38")
    OLD_PLAN_SHA = (
        "d0090cf008dc72d17f64ec071254531e5089493e6acb61e970a5c2a12aebaae4")
    OLD_RECIPE = {
        "elf": "tile_69281184bb4f.elf",
        "elf_sha256": OLD_ELF_SHA,
        "format": "xmnpu-tileir-recipe-v1",
        "functions": [
            {"compute": "f32", "dtype": "f32", "expr": None,
             "in_dtype": "f32", "kind": "reduce", "n": 307200,
             "name": "y__p0", "notes": "", "out_dtype": "f32",
             "params": None, "reduce_kind": "sum", "row_tiles": None,
             "rows": 600, "stride_a": 512, "stride_b": None,
             "stride_c": 1, "uses_a": True, "uses_b": False, "width": 512},
            {"compute": None, "dtype": "f32",
             "expr": {"op": "load", "tensor": "a"}, "in_dtype": "f32",
             "kind": "pointwise", "n": 1024, "name": "y", "notes": "",
             "out_dtype": "f32", "params": None, "reduce_kind": None,
             "row_tiles": None, "rows": 2, "stride_a": 512,
             "stride_b": None, "stride_c": 512, "uses_a": True,
             "uses_b": False, "width": 512},
        ],
        "module_name": "tileir.mida",
    }
    OLD_PLAN = (
        "# xmnpu graph plan (xmnpu_graph_compiler.py)\n"
        "buf x 1232896 in\n"
        "buf x__c0 1228800 zero\n"
        "buf y__p0 4096 out\n"
        "buf y 4096 out\n"
        "node n0_copy2d demo_add_f32_copy.elf DemoAddKernel "
        "arg=tma:x:3:0:512,600,1:512,600,1,1:512,1,1,1 "
        "arg=tma:x:3:1:512,600,1:512,600,1,1:512,1,1,1 "
        "arg=tma:x__c0:3:2:512,600,1:512,600,1,1:512,1,1,1 "
        "arg=u32:0 arg=u32:0 arg=u32:0 block=512 dispatch=600 "
        "traversal=0 shared=0x20000\n"
        "node n1_tile_reduce tile_69281184bb4f.elf tile_d9d265f3b7 "
        "arg=tma:x__c0:3:0:512,600,1:512,600,1,1:512,1,1,1 "
        "arg=tma:x__c0:3:1:512,600,1:512,600,1,1:512,1,1,1 "
        "arg=tma:y__p0:3:2:1,600,1:1,600,1,1:1,1,1,1 "
        "arg=u32:0 arg=u32:0 arg=u32:0 block=512 dispatch=600 "
        "traversal=0 shared=0x20000\n"
        "node n2_tile_pointwise tile_69281184bb4f.elf tile_b9deadd777 "
        "arg=tma:y__p0:3:0:512,2,1:512,2,1,1:512,1,1,1 "
        "arg=tma:y__p0:3:1:512,2,1:512,2,1,1:512,1,1,1 "
        "arg=tma:y:3:2:512,2,1:512,2,1,1:512,1,1,1 "
        "arg=u32:0 arg=u32:0 arg=u32:0 block=512 dispatch=2 "
        "traversal=0 shared=0x20000\n"
        "edge n0_copy2d n1_tile_reduce\n"
        "edge n1_tile_reduce n2_tile_pointwise\n")

    def _old_elf(self):
        funcs = [T.TileFunc.from_dict(f)
                 for f in self.OLD_RECIPE["functions"]]
        data = T.elf_bytes_for_funcs(funcs)
        self.assertEqual(len(data), 4568)
        self.assertEqual(hashlib.sha256(data).hexdigest(), self.OLD_ELF_SHA)
        p = self._write("tile_69281184bb4f.elf", data)
        with open(p[:-4] + ".recipe.json", "w", encoding="utf-8") as fh:
            json.dump(self.OLD_RECIPE, fh)
        return p

    def test_old_unbanded_rb2_fail_closed(self):
        old_elf = self._old_elf()
        for tp in (False, True):
            r = P.preflight([old_elf], allow_waiver=True, strict=True,
                            template_policy=tp)
            self.assertFalse(r.ok, r.text())
            self.assertIn("ELF_DEVICE_FAIL_RECORDED", r.codes("ERROR"))
        shutil.copyfile(
            os.path.join(ROOT, "artifacts/xmnpu/tile/elfs/demo_add_f32_copy.elf"),
            os.path.join(self.tmp, "demo_add_f32_copy.elf"))
        plan = self._write("rb2_sum_f32.xkg", self.OLD_PLAN)
        self.assertEqual(
            hashlib.sha256(self.OLD_PLAN.encode("utf-8")).hexdigest(),
            self.OLD_PLAN_SHA)
        for tp in (False, True):
            r = P.preflight([plan], allow_waiver=True, strict=True,
                            elf_root=self.tmp, template_policy=tp)
            self.assertFalse(r.ok, r.text())
            self.assertIn("PLAN_PL1_DEVICE_FAILED", r.codes("ERROR"))
            self.assertIn("PLAN_TILE_REDUCE_DISPATCH", r.codes("ERROR"))
            self.assertGreaterEqual(r.counts()["errors"], 1)

    def test_large_r_dispatch8_plan_rejected(self):
        text = open(os.path.join(self.DIR, "rb2_sum_f32.xkg"),
                    "r", encoding="utf-8").read()
        target = None
        for ln in text.splitlines(True):
            if (ln.startswith("node ") and "_tile_reduce " in ln
                    and "dispatch=4" in ln):
                target = ln
                break
        self.assertIsNotNone(target)
        mutated = text.replace(target, target.replace(
            "dispatch=4", "dispatch=8", 1), 1)
        p8 = self._write("rb2_dispatch8.xkg", mutated)
        r = P.preflight([p8], allow_waiver=True, strict=True)
        self.assertFalse(r.ok, r.text())
        self.assertIn("PLAN_TILE_REDUCE_DISPATCH", r.codes("ERROR"))
        r2 = P.preflight([p8], allow_waiver=True, strict=True,
                         template_policy=True)
        self.assertFalse(r2.ok, r2.text())
        self.assertIn("PLAN_TILE_REDUCE_DISPATCH", r2.codes("ERROR"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
