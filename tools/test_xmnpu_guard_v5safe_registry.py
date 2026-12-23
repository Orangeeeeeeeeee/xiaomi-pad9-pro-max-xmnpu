#!/usr/bin/env python3
"""Guard registry regression for the 2026-12-23 P-L2a v5safe static-chain
enrollment (guard §9.52, notes/xmnpu-guard-review-v5safe.md).

v5safe ELF 34c7a8f9… is 144 words identical to device-PASS static8
61bfad37…; 8 chain plans are device NOT RUN.  loop8 stays rejected/frozen.
Host-only: no adb/device.
"""
import hashlib
import os
import subprocess
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
GUARD = os.path.join(HERE, "xmnpu_guard.py")

V5SAFE_ELF = {
    "34c7a8f92a7722c3a7ea77ae100575cf5ffd2c319c4bc4f692aff0b57756c0f8":
        "artifacts/xmnpu/p2tmaloop_v5safe/probe_ProbeTmaLoopV5ChainF32_34c7a8f92a.elf",
}
V5SAFE_PLANS = {
    "258069f47d6acd71a333565a0704cdc456e028fed8bf2416e64d61470aa25e4d":
        "artifacts/xmnpu/p2tmaloop_v5safe/pl2a_v5safe_chain1.xkg",
    "d93ea5d1070cd4e98b3d0c9625d0490d37e155f6f56e83d34ba6842b74553454":
        "artifacts/xmnpu/p2tmaloop_v5safe/pl2a_v5safe_chain2.xkg",
    "fe9c24337f26e9dab325ba554a87f686b82e9bacb137c1571c5fe581b12600a8":
        "artifacts/xmnpu/p2tmaloop_v5safe/pl2a_v5safe_chain3.xkg",
    "7ac92710ec6936612c3a7742c550f6fb48e2057cfae82a085893100a828d9610":
        "artifacts/xmnpu/p2tmaloop_v5safe/pl2a_v5safe_chain4.xkg",
    "0ff789b53a82a3a3c3ef51ec1cce17d1309bdf4da5db3a46df8b60ecbb0afd46":
        "artifacts/xmnpu/p2tmaloop_v5safe/pl2a_v5safe_chain5.xkg",
    "59f44c66fa0b7fae70a511316be643227d38bc1d9d8da395964c268a02790320":
        "artifacts/xmnpu/p2tmaloop_v5safe/pl2a_v5safe_chain6.xkg",
    "40b4f9b4637316bfff68d3a28822cf7ab748809483600f04cca7e2c5d4eda5e0":
        "artifacts/xmnpu/p2tmaloop_v5safe/pl2a_v5safe_chain7.xkg",
    "1155d3ab0c205ce84f30a3d958cc592aed7a55773dc230a6c0a10abba1b8c27a":
        "artifacts/xmnpu/p2tmaloop_v5safe/pl2a_v5safe_chain8.xkg",
}
LOOP8_ELF = {
    "940297cf2d261b9575e2885687e24d0ed471ef9ef8de44eb92833dc268ce932e":
        "artifacts/xmnpu/p2tmaloop_v5/probe_ProbeTmaLoopV5Loop8F32_940297cf2d.elf",
}
LOOP8_PLAN = {
    "ce79ab0e977a9a2abd9d4062be76eca20b200a2c76628eeaa1491cebe9e376c6":
        "artifacts/xmnpu/p2tmaloop_v5/pl2a_v5_loop8.xkg",
}


def _sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _guard(kind, path, *extra):
    cmd = [sys.executable, GUARD, kind, path]
    if kind == "plan":
        cmd += ["--elf-root", "artifacts/xmnpu/p2tmaloop_v5safe"]
    cmd += list(extra)
    p = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT)
    return p.returncode, p.stdout.decode("utf-8", "replace")


class V5SafeRegistryTest(unittest.TestCase):
    def test_pinned_files_exist_with_pinned_sha(self):
        for sha, rel in list(V5SAFE_ELF.items()) + list(V5SAFE_PLANS.items()):
            path = os.path.join(ROOT, rel)
            self.assertTrue(os.path.isfile(path), rel)
            self.assertEqual(_sha(path), sha, rel)

    def test_elf_strict_pass_waived_18(self):
        for sha, rel in V5SAFE_ELF.items():
            rc, out = _guard("elf", os.path.join(ROOT, rel))
            self.assertEqual(rc, 0, out)
            self.assertIn("errors=0", out)
            self.assertIn("waived=18", out)

    def test_eight_plans_strict_pass(self):
        for sha, rel in V5SAFE_PLANS.items():
            rc, out = _guard("plan", os.path.join(ROOT, rel))
            self.assertEqual(rc, 0, "%s\n%s" % (rel, out))
            self.assertIn("errors=0", out)
            self.assertIn("waived=18", out)

    def test_no_waiver_still_fails(self):
        for kind, table in (("elf", V5SAFE_ELF), ("plan", V5SAFE_PLANS)):
            for sha, rel in table.items():
                rc, out = _guard(kind, os.path.join(ROOT, rel), "--no-waiver")
                self.assertNotEqual(rc, 0, "%s %s" % (kind, rel))

    def test_loop8_stays_rejected(self):
        for sha, rel in LOOP8_ELF.items():
            rc, out = _guard("elf", os.path.join(ROOT, rel))
            self.assertNotEqual(rc, 0, out)
            self.assertIn("ISA_CTRL_UNVERIFIED", out)
            self.assertIn("waived=0", out)
        for sha, rel in LOOP8_PLAN.items():
            cmd = [sys.executable, GUARD, "plan", os.path.join(ROOT, rel),
                   "--elf-root", "artifacts/xmnpu/p2tmaloop_v5"]
            p = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT)
            out = p.stdout.decode("utf-8", "replace")
            self.assertNotEqual(p.returncode, 0, out)
            self.assertIn("ISA_CTRL_UNVERIFIED", out)

    def test_s1b_remains_frozen(self):
        rc, out = _guard(
            "elf",
            os.path.join(ROOT, "artifacts/xmnpu/p2gemm_static/s1b/"
                               "probe_ProbeGemmOuterStaticK1bF32_b9c8850e50.elf"))
        self.assertNotEqual(rc, 0, out)
        self.assertIn("ELF_DEVICE_FAIL_RECORDED", out)


if __name__ == "__main__":
    unittest.main(verbosity=2)
