#!/usr/bin/env python3
"""Host-only tests for tools/xmnpu_int8_full_device.py.

No adb is used.  Plan-dependent tests use XNPU_INT8_PLAN_DIR (default
artifacts/xmnpu/int8_full/plans) and skip if the memplan plans are absent.
"""
import contextlib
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
sys.path.insert(0, HERE)
import xmnpu_int8_full_device as D  # noqa: E402

PLAN_DIR = os.environ.get("XNPU_INT8_PLAN_DIR", D.PLAN_DIR_DEFAULT)
HAVE_PLANS = all(
    os.path.isfile(os.path.join(PLAN_DIR, sub, "plan.xkg"))
    for sub in ("shuffle", "mobile")
)


class PinsTest(unittest.TestCase):
    def test_artifact_pins_exist(self):
        for rel, sha in D.ELF_PINS.values():
            p = os.path.join(ROOT, rel)
            self.assertTrue(os.path.isfile(p), p)
            self.assertEqual(D._sha256_file(p), sha, rel)
        for rel, sha in D.QUANT_ELF_PINS.values():
            p = os.path.join(ROOT, rel)
            self.assertTrue(os.path.isfile(p), p)
            self.assertEqual(D._sha256_file(p), sha, rel)
        self.assertTrue(os.path.isfile(D.R2_LOCAL))
        self.assertEqual(D._sha256_file(D.R2_LOCAL), D.R2_SHA)
        for v, s in D.VARIANTS.items():
            self.assertEqual(D._sha256_file(os.path.join(ROOT, s["golden"])),
                             s["golden_sha"], v)
            ep = os.path.join(D.ELEM_DIR_DEFAULT, D.ELEM_NAME[v])
            self.assertTrue(os.path.isfile(ep), ep)
            self.assertEqual(D._sha256_file(ep), s["elem_sha"], v)

    def test_runner_sha_is_the_actual_r2_runner(self):
        self.assertEqual(
            D.R2_SHA,
            "9c748699dc7ddff90302913b2cf1ed6a296e44893cc4576fbfd1e99d59e6ff1f")
        self.assertNotIn("9c748699dc7ff", D.R2_SHA)

    def test_quant_tokens_are_disjoint(self):
        a = D._elf_kernels(os.path.join(ROOT, D.QUANT_ELF_PINS["quant.elf"][0]))
        b = D._elf_kernels(os.path.join(ROOT, D.QUANT_ELF_PINS["quant_stock.elf"][0]))
        self.assertIn("quant_u8", a)
        self.assertNotIn("quant_u8", b)
        self.assertIn("Quant_Infloat_Scalefloat_Outuint8_t_Gen", b)
        self.assertNotIn("Quant_Infloat_Scalefloat_Outuint8_t_Gen", a)


class PureFunctionTest(unittest.TestCase):
    def test_parse_plan_nodes(self):
        text = (
            "# comment\n"
            "node n0 elfs/a.elf k0\n"
            "node n1 elfs/a.elf k1\n"
            "node n2 elfs/b.elf k2\n"
        )
        nodes = D._parse_plan_nodes(text)
        self.assertEqual([n["id"] for n in nodes], ["n0", "n1", "n2"])
        req = D._required_elfs(nodes)
        self.assertEqual(req["elfs/a.elf"], {"k0", "k1"})
        self.assertEqual(req["elfs/b.elf"], {"k2"})

    def test_parse_plan_in_bufs(self):
        text = (
            "# comment\n"
            "buf b1 4096 in\n"
            "buf b2 4096 zero\n"
            "buf b3 8200 hex:00ff\n"
            "subbuf s b1 0 16\n"
            "buf b4 16 in extra\n"
        )
        self.assertEqual(D._parse_plan_in_bufs(text), {"b1", "b4"})

    def test_runner_args_cover_all_consts_and_input(self):
        spec = D.VARIANTS["shuffle_int8"]
        info = D._check_bundle("shuffle_int8", "# plan\n", [])
        self.assertEqual(info["consts_count"], spec["consts_count"])
        args = D._runner_args_for_consts(spec, info["consts"])
        self.assertEqual(args[:2], ["--plan", "plan.xkg"])
        self.assertIn("in_input:input.bin", args)
        n_in = sum(1 for a in args if a == "--in-file")
        self.assertEqual(n_in, spec["consts_count"] + 1)
        paths = [args[i + 1] for i, a in enumerate(args)
                 if a == "--in-file"]
        self.assertEqual(len(paths), len(set(paths)))
        first = info["consts"][0]["buffer"]
        self.assertIn("%s:consts/%s.bin" % (first, first), paths)
        self.assertLess(args.index("--in-file"), args.index("--out-file"))

    def test_run_fingerprint_distinguishes_args_and_consts(self):
        spec = D.VARIANTS["shuffle_int8"]
        bundle = {"manifest_sha": "m", "consts_count": spec["consts_count"],
                  "consts_tar_sha": spec["consts_tar_sha"]}
        a = D._run_fingerprint("shuffle_int8", spec, bundle,
                               ["--in-file", "a:b"])
        b = D._run_fingerprint("shuffle_int8", spec, bundle,
                               ["--in-file", "a:c"])
        bundle2 = dict(bundle, consts_tar_sha="different")
        c = D._run_fingerprint("shuffle_int8", spec, bundle2,
                               ["--in-file", "a:b"])
        self.assertNotEqual(a, b)
        self.assertNotEqual(a, c)

    def test_compare_output_full_and_prefix(self):
        a = [float(i) for i in range(1024)]
        got = struct.pack("<1024f", *a)
        exp = struct.pack("<1000f", *a[:1000])
        r = D.compare_output(got, exp, 4096, 4000)
        self.assertTrue(r["match"])
        self.assertEqual(r["diff_count"], 0)
        self.assertEqual(r["max_abs"], 0.0)
        bad = bytearray(got)
        bad[0:4] = struct.pack("<f", 1.0)
        r = D.compare_output(bytes(bad), exp, 4096, 4000)
        self.assertFalse(r["match"])
        self.assertEqual(r["diff_count"], 1)
        self.assertGreater(r["max_abs"], 0.0)
        r = D.compare_output(got[:4000], exp, 4096, 4000)
        self.assertFalse(r["match"])
        self.assertFalse(r["output_size_ok"])

    def test_runner_script_flags_and_lock(self):
        s = D._runner_script("shuffle_int8", "/data/local/tmp/fsr4_npu/x")
        self.assertIn("exec 0< /data/local/tmp/fsr4_npu/.devlock", s)
        self.assertIn("flock -x 0", s)
        self.assertIn("timeout 300 ", s)
        self.assertIn("--in-file in_input:input.bin", s)
        self.assertIn("--out-file v_output:out.bin", s)
        self.assertIn("--reuse-stream", s)
        self.assertIn("--reuse-progress", s)
        self.assertIn("--reuse 1", s)
        self.assertIn("--timing", s)
        self.assertIn("--quiet", s)
        self.assertIn("--split-nodes 3000", s)
        self.assertIn("--no-inspect", s)
        self.assertLess(s.index("--plan"), s.index("--elf-dir"))
        self.assertLess(s.index("--elf-dir"), s.index("--in-file"))
        self.assertLess(s.index("--in-file"), s.index("--out-file"))
        self.assertLess(s.index("--out-file"), s.index("--reuse-stream"))
        self.assertIn("timeout 600 ", D._runner_script("mobile_int8", "/x"))

    def test_health_parsers(self):
        self.assertEqual(D._uptime_seconds("123.45 678.9\n"), 123.45)
        self.assertIsNone(D._uptime_seconds("bad"))
        self.assertEqual(
            D._parse_mem_available("MemTotal: 1 kB\nMemAvailable: 12345 kB\n"),
            12345)
        self.assertEqual(
            D._parse_df_available(
                "Filesystem 1K-blocks Used Available Use% Mounted on\n"
                "/dev/block 1000 100 900 10% /data\n"),
            900)

    def test_transition_checks(self):
        base = {"boot_id": "b", "uptime": "100.0 0", "id": "uid=0(root)",
                "mem_available_kb": 9_000_000}
        self.assertEqual(D._check_transition(base, dict(base), "shuffle_int8"), [])
        bad = dict(base, boot_id="c")
        self.assertTrue(D._check_transition(base, bad, "shuffle_int8"))
        bad = dict(base, uptime="99.0 0")
        self.assertTrue(D._check_transition(base, bad, "shuffle_int8"))
        bad = dict(base, id="uid=2000(shell)")
        self.assertTrue(D._check_transition(base, bad, "shuffle_int8"))
        bad = dict(base, mem_available_kb=1)
        self.assertTrue(D._check_transition(base, bad, "shuffle_int8"))

    def test_parse_r2p(self):
        r = D._parse_r2p("noise\nR2P a=1\nR2P b=2\n")
        self.assertEqual(r["markers"], ["R2P a=1", "R2P b=2"])
        self.assertEqual(r["last"], "R2P b=2")
        self.assertIsNone(D._parse_r2p("noise\n")["last"])

    def test_frozen_lookup(self):
        with tempfile.TemporaryDirectory() as td:
            ev = os.path.join(td, "evidence_x")
            os.makedirs(ev)
            with open(os.path.join(ev, "FROZEN.json"), "w") as fh:
                json.dump({"plan_sha": "abc", "run_sha": "r1"}, fh)
            self.assertEqual(D._is_plan_frozen("abc", td),
                             os.path.join(ev, "FROZEN.json"))
            self.assertIsNone(D._is_plan_frozen("def", td))
            self.assertEqual(D._is_run_frozen("r1", td),
                             os.path.join(ev, "FROZEN.json"))
            self.assertIsNone(D._is_run_frozen("r2", td))

    def test_golden_io(self):
        for v in D.VARIANTS:
            io = D._prepare_io(v)
            self.assertEqual(len(io["input"]), 602112)
            self.assertEqual(len(io["expected"]), 4000)
            self.assertEqual(io["input_sha"], D.VARIANTS[v]["input_sha"])
            self.assertEqual(io["expected_sha"], D.VARIANTS[v]["expected_sha"])

    def test_flat_elf_dir_stages_both_quant_tokens(self):
        staged = []
        for token, (rel, sha) in D.QUANT_ELF_PINS.items():
            path = os.path.join(ROOT, rel)
            staged.append((token, path, sha, D._elf_kernels(path)))
        with tempfile.TemporaryDirectory() as td:
            out = D._build_flat_elf_dir(staged, os.path.join(td, "elfs"))
            for token, (_rel, sha) in D.QUANT_ELF_PINS.items():
                p = os.path.join(out, token)
                self.assertTrue(os.path.isfile(p), p)
                self.assertEqual(D._sha256_file(p), sha, token)
            with self.assertRaises(RuntimeError):
                D._build_flat_elf_dir(staged + staged[:1], os.path.join(td, "dup"))

    def test_quant_token_fail_closed(self):
        req = {"quant.elf": {"quant_u8"},
               "quant_stock.elf": {"Quant_Infloat_Scalefloat_Outuint8_t_Gen"}}
        problems = []
        staged = D._check_elf_pins("shuffle_int8", req, None, problems)
        self.assertEqual(problems, [])
        self.assertEqual({t for t, _p, _s, _k in staged},
                         {"quant.elf", "quant_stock.elf"})
        # The old single-token form must fail: quant.elf lacks Quant_*.
        problems = []
        D._check_elf_pins(
            "shuffle_int8",
            {"quant.elf": {"quant_u8",
                           "Quant_Infloat_Scalefloat_Outuint8_t_Gen"}},
            None, problems)
        self.assertTrue(any("lacks 1 kernel" in p for p in problems))
        # Wrong SHA and missing file are fail-closed.
        with mock.patch.dict(D.QUANT_ELF_PINS, {
                "quant.elf": (D.QUANT_ELF_PINS["quant.elf"][0], "0" * 64)}):
            problems = []
            D._check_elf_pins("shuffle_int8", {"quant.elf": {"quant_u8"}},
                              None, problems)
            self.assertTrue(any("sha mismatch" in p for p in problems))
        with mock.patch.dict(D.QUANT_ELF_PINS, {
                "quant.elf": ("artifacts/xmnpu/kernels/does_not_exist.elf",
                              "0" * 64)}):
            problems = []
            D._check_elf_pins("shuffle_int8", {"quant.elf": {"quant_u8"}},
                              None, problems)
            self.assertTrue(any("missing ELF" in p for p in problems))


@unittest.skipUnless(HAVE_PLANS, "recompiled plans absent: " + PLAN_DIR)
class PlanTest(unittest.TestCase):
    def test_plan_memplan_structure_and_backup(self):
        want = {
            "shuffle_int8": {"bufs": 2331, "subs": 130529, "nodes": 81907,
                             "edges": 257061},
            "mobile_int8": {"bufs": 4777, "subs": 311099, "nodes": 191531,
                            "edges": 561085},
        }
        for v, sub in D.PLAN_SUBDIR.items():
            p = os.path.join(PLAN_DIR, sub, "plan.xkg")
            chosen = D._resolve_plan_path(v, PLAN_DIR)
            self.assertEqual(os.path.abspath(chosen), os.path.abspath(p))
            self.assertNotIn("nomemplan", chosen)
            backup = os.path.join(PLAN_DIR, sub, "plan.nomemplan.xkg")
            if os.path.isfile(backup):
                self.assertNotEqual(D._sha256_file(backup),
                                    D.VARIANTS[v]["plan_sha"])
            top = {}
            subs = {}
            counts = {"bufs": 0, "subs": 0, "nodes": 0, "edges": 0}
            with open(p) as fh:
                for line in fh:
                    line = line.split("#", 1)[0].strip()
                    if not line:
                        continue
                    t = line.split()
                    if t[0] == "buf":
                        counts["bufs"] += 1
                        top[t[1]] = int(t[2])
                    elif t[0] == "subbuf":
                        counts["subs"] += 1
                        name, parent, off = t[1], t[2], int(t[3])
                        size = int(t[4]) if len(t) > 4 else None
                        self.assertTrue(parent in top or parent in subs,
                                        (v, name, parent))
                        self.assertNotIn(name, top, (v, name))
                        self.assertNotIn(name, subs, (v, name))
                        psize = (top[parent] if parent in top
                                 else subs[parent][2])
                        self.assertIsNotNone(psize, (v, name, parent))
                        self.assertLessEqual(off, psize, (v, name))
                        if size is not None:
                            self.assertLessEqual(off + size, psize,
                                                 (v, name))
                        subs[name] = (parent, off, size)
                    elif t[0] == "node":
                        counts["nodes"] += 1
                    elif t[0] == "edge":
                        counts["edges"] += 1
            self.assertEqual(counts, want[v], v)
            self.assertIn("__arena0", top)
            self.assertIn("__zero0", top)
            self.assertEqual(top["__arena0"],
                             12595200 if v == "shuffle_int8" else 43503616)
            self.assertEqual(top["__zero0"],
                             806912 if v == "shuffle_int8" else 3215360)
            # Handle budget: seg=3000 -> 12016 handles + top-level bufs.
            self.assertLessEqual(12016 + counts["bufs"], 32704, v)

    def test_plan_shas_and_required(self):
        for v, sub in D.PLAN_SUBDIR.items():
            p = os.path.join(PLAN_DIR, sub, "plan.xkg")
            self.assertEqual(D._sha256_file(p), D.VARIANTS[v]["plan_sha"])
            self.assertEqual(os.path.getsize(p), D.VARIANTS[v]["plan_bytes"])
            with open(p, "rb") as fh:
                nodes = D._parse_plan_nodes(fh.read().decode())
            self.assertEqual(len(nodes), 81907 if v == "shuffle_int8" else 191531)
            req = D._required_elfs(nodes)
            self.assertIn("quant.elf", req)
            self.assertIn("quant_stock.elf", req)
            self.assertIn("exactconv_int8.elf", req)
            self.assertIn(D.ELEM_NAME[v], req)
            self.assertNotIn("exactconv.elf", req)
            counts = {}
            for nd in nodes:
                counts[nd["elf"]] = counts.get(nd["elf"], 0) + 1
            want = ({"quant.elf": 19, "quant_stock.elf": 439,
                     "exactconv_int8.elf": 665}
                    if v == "shuffle_int8" else
                    {"quant.elf": 1, "quant_stock.elf": 978,
                     "exactconv_int8.elf": 1342})
            for tok, n in want.items():
                self.assertEqual(counts.get(tok), n, (v, tok))

    def test_check_variant_guard_passes(self):
        for v, waived, no_waiver in (
            ("shuffle_int8", 4604, 4588),
            ("mobile_int8", 5651, 5635),
        ):
            info = D.check_variant(v, PLAN_DIR, D.ELEM_DIR_DEFAULT)
            self.assertEqual(info["problems"], [])
            self.assertEqual(info["guard"]["errors"], 0)
            self.assertTrue(info["guard"]["ok"])
            self.assertEqual(info["guard"]["waived"], waived)
            self.assertEqual(info["guard_no_waiver"]["errors"], no_waiver)

    def test_check_cli_is_host_only_and_passes(self):
        buf = io.StringIO()
        fake = {"problems": [],
                "guard": {"ok": True, "errors": 0, "warnings": 1,
                          "waived": 4604},
                "guard_no_waiver": {"errors": 4588}}
        with mock.patch.object(D, "check_variant", return_value=fake), \
                mock.patch.object(D, "_adb",
                                  side_effect=AssertionError("adb touched")):
            with contextlib.redirect_stdout(buf):
                rc = D.main(["--check", "--plan-dir", PLAN_DIR])
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("CHECK shuffle_int8 PASS", out)
        self.assertIn("CHECK mobile_int8 PASS", out)
        self.assertIn("GUARD shuffle_int8", out)
        self.assertIn("GUARD mobile_int8", out)

    def test_run_refuses_before_adb(self):
        fake = {"problems": ["plan sha mismatch"],
                "guard": {"ok": True, "errors": 0, "warnings": 1,
                          "waived": 4604},
                "guard_no_waiver": {"errors": 4588}}
        with mock.patch.object(D, "check_variant", return_value=fake), \
                mock.patch.object(D, "_adb",
                                  side_effect=AssertionError("adb touched")):
            self.assertEqual(
                D.main(["--run", "--variant", "shuffle_int8",
                        "--plan-dir", PLAN_DIR]), 3)
            self.assertEqual(
                D.main(["--run", "--confirm-window", "--variant", "all",
                        "--plan-dir", PLAN_DIR]), 4)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = D.main(["--run", "--confirm-window",
                             "--variant", "shuffle_int8",
                             "--plan-dir", PLAN_DIR])
            self.assertEqual(rc, 1)
            self.assertIn("no adb touched", buf.getvalue())


class RunOnceTest(unittest.TestCase):
    def _fake_health(self):
        return {"ok": True, "boot_id": "b", "uptime": "100.0 0",
                "id": "uid=0(root)", "mem_available_kb": 9_000_000,
                "data_free_kb": 9_000_000, "runner_pids": [],
                "devlock": True, "problems": []}

    def _run(self, runner_rc):
        td = tempfile.mkdtemp()
        plan = os.path.join(td, "plan.xkg")
        with open(plan, "w") as fh:
            fh.write("# fake\n")
        bundle = os.path.join(td, "bundle")
        os.makedirs(bundle)
        with open(os.path.join(bundle, "manifest.json"), "w") as fh:
            fh.write('{"consts": []}\n')
        ev_parent = os.path.join(td, "ev")
        os.makedirs(ev_parent)
        expected = b"\x00" * 4000
        got = b"\x00" * 4096
        info = {"problems": [], "plan_path": plan, "elem_path": None,
                "required_elfs": {}, "guard": {"ok": True},
                "guard_no_waiver": {"ok": False},
                "bundle": {
                    "dir": bundle,
                    "manifest_sha": D.VARIANTS["shuffle_int8"][
                        "bundle_manifest_sha"],
                    "consts": [],
                    "consts_count": D.VARIANTS["shuffle_int8"]["consts_count"],
                    "consts_tar_sha": D.VARIANTS["shuffle_int8"][
                        "consts_tar_sha"],
                },
                "runner_args": ["--plan", "plan.xkg", "--elf-dir", "."],
                "run_sha": "run-sha-for-test"}

        def fake_prepare(v, out_dir=None):
            os.makedirs(out_dir, exist_ok=True)
            with open(os.path.join(out_dir, "input.bin"), "wb") as fh:
                fh.write(b"in")
            return {"input": b"in", "expected": expected,
                    "input_sha": D.VARIANTS[v]["input_sha"],
                    "expected_sha": D.VARIANTS[v]["expected_sha"]}

        def fake_stage(staged, outdir):
            os.makedirs(outdir, exist_ok=True)
            return outdir

        def fake_adb(*args, **kwargs):
            if args[0] == "shell" and args[1].startswith("mkdir -p"):
                return 0, ""
            if args[0] == "shell" and args[1].startswith("sha256sum"):
                return 0, D.R2_SHA + "  x\n"
            if args[0] == "push":
                return 0, ""
            if args[0] == "shell" and args[1].startswith("rm -rf"):
                return 0, ""
            if args[0] == "shell" and "tar -xf consts.tar" in args[1]:
                return 0, ""
            if args[0] == "shell" and "run.sh" in args[1]:
                return 0, ("R2P a=1\nRUNNER_EXIT=%d\n" % runner_rc)
            if args[0] == "pull":
                with open(args[2], "wb") as fh:
                    fh.write(got)
                return 0, ""
            raise AssertionError("unexpected adb: %r" % (args,))

        with mock.patch.object(D, "check_variant", return_value=info), \
                mock.patch.object(D, "_prepare_io", side_effect=fake_prepare), \
                mock.patch.object(D, "_check_elf_pins", return_value=[]), \
                mock.patch.object(D, "_build_flat_elf_dir",
                                  side_effect=fake_stage), \
                mock.patch.object(
                    D, "_write_consts_tar",
                    side_effect=lambda consts, bdir, out: (
                        open(out, "wb").write(b"tar") and
                        D.VARIANTS["shuffle_int8"]["consts_tar_sha"])), \
                mock.patch.object(D, "device_health",
                                  side_effect=lambda v: self._fake_health()), \
                mock.patch.object(D, "_check_transition", return_value=[]), \
                mock.patch.object(D, "_adb", side_effect=fake_adb):
            res = D.run_once("shuffle_int8", "/unused", "/unused",
                             timestamp="20261223_000000",
                             evidence_parent=ev_parent)
        return res, td

    def test_success_single_attempt(self):
        res, td = self._run(0)
        self.addCleanup(shutil.rmtree, td, True)
        self.assertTrue(res["ok"])
        self.assertEqual(res["attempts"], 1)
        self.assertFalse(res["retry"])
        self.assertFalse(res["variant_switch"])
        self.assertTrue(res["compare"]["match"])
        self.assertTrue(res["cleanup"]["ok"])
        self.assertFalse(os.path.exists(os.path.join(
            res["evidence_dir"], "FROZEN.json")))
        self.assertTrue(os.path.isfile(os.path.join(
            res["evidence_dir"], "result.json")))
        self.assertTrue(os.path.isfile(os.path.join(
            res["evidence_dir"], "sha256sums.txt")))

    def test_failure_freezes_no_retry(self):
        res, td = self._run(1)
        self.addCleanup(shutil.rmtree, td, True)
        self.assertFalse(res["ok"])
        self.assertEqual(res["attempts"], 1)
        self.assertFalse(res["retry"])
        self.assertFalse(res["variant_switch"])
        self.assertEqual(res["failed_at"], "runner")
        self.assertTrue(os.path.isfile(os.path.join(
            res["evidence_dir"], "FROZEN.json")))
        self.assertTrue(res["cleanup"]["ok"])
        self.assertFalse(res["compare"]["match"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
