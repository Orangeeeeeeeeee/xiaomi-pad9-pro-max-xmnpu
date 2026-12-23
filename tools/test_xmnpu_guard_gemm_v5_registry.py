#!/usr/bin/env python3
"""Guard registry regression for the 2026-12-23 gemm_static S1/S2 and
TMA-loop v5 enrollment (notes/xmnpu-guard.md §9.48), updated after the
P-G1-S1 device window FAIL (2026-12-23 13:26) retired S1/K2/K4 (§9.49).

S1/K2/K4 ELF+plan are now frozen in DEVICE_FAILED and must fail closed;
static8 (v5, device PASS) must still strict-pass.  Host-only: no adb/device.
"""
import hashlib
import os
import subprocess
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
GUARD = os.path.join(HERE, "xmnpu_guard.py")

# P-G1-S1 / S2 (K2, K4): device output FAIL at 2026-12-23 13:26, frozen.
FROZEN_ELFS = {
    "a1d1ffc016dba54758da73963bc216679724ff6a880684dbd7a8188ecb32f663":
        "artifacts/xmnpu/p2gemm_static/s1/probe_ProbeGemmOuterStaticK1F32_a1d1ffc016.elf",
    "a0b307e57d695bfa009be89986b51082033fd38c3c54808e6c668bbb4852360e":
        "artifacts/xmnpu/p2gemm_static/s2/probe_ProbeGemmOuterStaticK2F32_a0b307e57d.elf",
    "111d70b2290cb0734deaee25ac879c45174e1d31a48aca901bf97753945fd4ec":
        "artifacts/xmnpu/p2gemm_static/s2/probe_ProbeGemmOuterStaticK4F32_111d70b229.elf",
}
FROZEN_PLANS = {
    "7bb675104ba5f723c8167281d2d229f37896240a7876f8337d307a23601a475b":
        "artifacts/xmnpu/p2gemm_static/s1/gemm_static_s1.xkg",
    "e990533872bd2d0dfa06d0955e538781e959486ba5285a9533b91e9a931c16ee":
        "artifacts/xmnpu/p2gemm_static/s2/gemm_static_s2.xkg",
    "a409a7042f2c39c2988e64c5797a48c2211db329698243537228830db36e439a":
        "artifacts/xmnpu/p2gemm_static/s2/gemm_static_s4.xkg",
}
# P-L2a v5 static8 (stock unary + movi v10=1.0f + 8x ABS->ADD): device PASS.
STATIC8_ELFS = {
    "61bfad37a38e5e5a8c14f56db9a8209d43247045590ced9482f29f7fffcf7cde":
        "artifacts/xmnpu/p2tmaloop_v5/probe_ProbeTmaLoopV5Static8F32_61bfad37a3.elf",
}
STATIC8_PLANS = {
    "854c393cacd5b93901aed496df096c21539c5eae9544545c04bad4bf990f39a5":
        "artifacts/xmnpu/p2tmaloop_v5/pl2a_v5_static8.xkg",
}
FORBIDDEN_ELFS = {
    "940297cf2d261b9575e2885687e24d0ed471ef9ef8de44eb92833dc268ce932e":
        "artifacts/xmnpu/p2tmaloop_v5/probe_ProbeTmaLoopV5Loop8F32_940297cf2d.elf",
}
FORBIDDEN_PLANS = {
    "ce79ab0e977a9a2abd9d4062be76eca20b200a2c76628eeaa1491cebe9e376c6":
        "artifacts/xmnpu/p2tmaloop_v5/pl2a_v5_loop8.xkg",
}
# P-G1-S1b geometry-matched static K=1 control (guard §9.50; device NOT RUN).
S1B_ELFS = {
    "b9c8850e5060463022b9866e01b52f06fa2c373b452e4d164a6b6ba8b00cc233":
        "artifacts/xmnpu/p2gemm_static/s1b/probe_ProbeGemmOuterStaticK1bF32_b9c8850e50.elf",
}
S1B_PLANS = {
    "1d0d0f7d5cf87d85408448dda6b69b6f93ca148db7342bdb60cea831ac476ce3":
        "artifacts/xmnpu/p2gemm_static/s1b/gemm_static_s1b.xkg",
}
ALL_ELFS = dict(FROZEN_ELFS, **STATIC8_ELFS, **S1B_ELFS)
ALL_PLANS = dict(FROZEN_PLANS, **STATIC8_PLANS, **S1B_PLANS)
# S1B_ELFS / S1B_PLANS are now DEVICE_FAILED (2026-12-23 14:30, guard §9.51).


def _sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _guard(kind, path):
    p = subprocess.run([sys.executable, GUARD, kind, path],
                       cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return p.returncode, p.stdout.decode("utf-8", "replace")


class GemmV5RegistryTest(unittest.TestCase):
    def test_pinned_files_exist_with_pinned_sha(self):
        for sha, rel in list(ALL_ELFS.items()) + list(ALL_PLANS.items()):
            path = os.path.join(ROOT, rel)
            self.assertTrue(os.path.exists(path), rel)
            self.assertEqual(_sha(path), sha, rel)

    def test_s1b_frozen_after_device_fail(self):
        for kind, table, marker in (("elf", S1B_ELFS, "ELF_DEVICE_FAIL_RECORDED"),
                                    ("plan", S1B_PLANS, "PLAN_PL1_DEVICE_FAILED")):
            for sha, rel in table.items():
                path = os.path.join(ROOT, rel)
                rc, out = _guard(kind, path)
                self.assertNotEqual(rc, 0, "%s %s must fail closed" % (kind, rel))
                self.assertIn(marker, out, "%s %s\n%s" % (kind, rel, out))

    def test_static8_still_strict_pass(self):
        for kind, table in (("elf", STATIC8_ELFS), ("plan", STATIC8_PLANS)):
            for sha, rel in table.items():
                rc, out = _guard(kind, os.path.join(ROOT, rel))
                self.assertEqual(rc, 0, "%s %s -> rc=%d\n%s" % (kind, rel, rc, out))
                self.assertNotIn("ERROR", out, "%s %s\n%s" % (kind, rel, out))

    def test_s1_k2_k4_fail_closed_as_device_failed(self):
        sys.path.insert(0, HERE)
        import xmnpu_guard as G
        for sha, rel in FROZEN_ELFS.items():
            path = os.path.join(ROOT, rel)
            self.assertIn(sha, G.DEVICE_FAILED_ELF_SHA256, rel)
            self.assertNotIn(sha, G.REVIEWED_P1_ELF_SHA256, rel)
            self.assertNotIn(sha, STATIC8_ELFS, rel)
            rc, out = _guard("elf", path)
            self.assertNotEqual(rc, 0, out)
            self.assertIn("ELF_DEVICE_FAIL_RECORDED", out, out)
        for sha, rel in FROZEN_PLANS.items():
            path = os.path.join(ROOT, rel)
            self.assertIn(sha, G.DEVICE_FAILED_PLAN_SHA256, rel)
            self.assertNotIn(sha, STATIC8_PLANS, rel)
            rc, out = _guard("plan", path)
            self.assertNotEqual(rc, 0, out)
            self.assertIn("PLAN_PL1_DEVICE_FAILED", out, out)

    def test_no_waiver_still_fails(self):
        # --no-waiver exposes the policy findings these additions waive.
        # Frozen S1/K2/K4 fail regardless; static8 must also fail without
        # the baseline waiver (its ISA findings are policy-waived, not hard).
        for rel in list(ALL_ELFS.values()) + list(ALL_PLANS.values()):
            kind = "elf" if rel.endswith(".elf") else "plan"
            p = subprocess.run([sys.executable, GUARD, kind, "--no-waiver",
                                os.path.join(ROOT, rel)],
                               cwd=ROOT, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT)
            self.assertNotEqual(p.returncode, 0, rel)

    def test_loop8_stays_fail_closed(self):
        sys.path.insert(0, HERE)
        import xmnpu_guard as G
        for sha, rel in FORBIDDEN_ELFS.items():
            path = os.path.join(ROOT, rel)
            self.assertTrue(os.path.exists(path), rel)
            self.assertEqual(_sha(path), sha)
            self.assertNotIn(sha, G.REVIEWED_P1_ELF_SHA256, rel)
            rc, out = _guard("elf", path)
            self.assertNotEqual(rc, 0, out)
        for sha, rel in FORBIDDEN_PLANS.items():
            path = os.path.join(ROOT, rel)
            self.assertTrue(os.path.exists(path), rel)
            self.assertEqual(_sha(path), sha)
            self.assertNotIn(sha, G.BASELINE_PLAN_SHA256, rel)
            rc, out = _guard("plan", path)
            self.assertNotEqual(rc, 0, out)

    def test_superseded_old_gemm_plans_are_not_fail_closed_yet(self):
        # They stay enrolled for history; this asserts the registry intent
        # recorded in §9.48 (superseded, must not be device-run) is at least
        # documented by checking the new S1/S2 SHAs are distinct.
        sys.path.insert(0, HERE)
        import xmnpu_guard as G
        old = {
            "1868bae392e464efac71ace963fd3ff5bc104cb64792fe89795e4654889368d4",
            "bf523b21449f1d268f3aef2ef4135acd56275805709e4b05a4a313298b74b81b",
            "4b4d648f7342bd76ca5dea8049b876cb66188aea5c26c6ad6a7ae34194059ddb",
        }
        self.assertFalse(old & set(FROZEN_ELFS))
        self.assertTrue(old <= set(G.REVIEWED_P1_ELF_SHA256))


if __name__ == "__main__":
    unittest.main(verbosity=2)
