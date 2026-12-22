#!/usr/bin/env python3
"""Host-only tests for tools/xmnpu_codegen_patterns.py + guard template contracts.

Run:  tools/mlvenv/bin/python tools/test_xmnpu_codegen_patterns.py
No device access, no git, no writes outside temp dirs (committed artifacts are
only read; emit-probes tests write to TemporaryDirectory).  The guard template
APIs (tools/xmnpu_guard.py) are exercised with positive and mutated words.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import xmnpu_asm as A                 # noqa: E402
import xmnpu_codegen_patterns as P    # noqa: E402
import xmnpu_guard as G               # noqa: E402

DEMOADD_ELF = P.DEMOADD_ELF
BCAST_ELF = os.path.join(ROOT, "artifacts", "xmnpu", "kernels", "bcast_f16.elf")
PROBE_DIR = P.PROBE_DIR
COPY_PROBE = P.COPY_PROBE_ELF
FILL_PROBE = P.FILL_PROBE_ELF
CORPUS_JSON = P.CORPUS_JSON


def _words(text: bytes) -> list:
    return list(struct.unpack("<%dQ" % (len(text) // 8), text))


def _raws(path: str, kernel: str) -> dict:
    return G._extract_kernel_raws(path)[kernel]


def _err_codes(rep: G.Report) -> set:
    return {f.code for f in rep.findings
            if f.severity == "ERROR" and not f.waived}


def _meta_rep(words, contract, name, abi, info, arg) -> G.Report:
    return G.validate_template_words(words, contract, name=name,
                                     abi_raw=abi, info_raw=info, arg_raw=arg)


def _kd_meta(kd: A.KernelDef):
    return kd.abi, kd.info, kd.arg


class TestTemplateGenerators(unittest.TestCase):
    def test_copy_and_fill_generators_strict_pass(self):
        copy_kd = P.copy_loop_kernel("copy_loop_f32", 4)
        fill_kd = P.fill_loop_kernel("fill_loop_f16", 2, value=0x3C00)
        self.assertEqual(copy_kd.name, "copy_loop_f32")
        self.assertEqual(fill_kd.name, "fill_loop_f16")
        self.assertEqual(len(copy_kd.text) // 8, 32)
        self.assertEqual(len(fill_kd.text) // 8, 48)
        self.assertEqual(copy_kd.abi, G.TEMPLATE_COUNTED_ABI)
        self.assertEqual(copy_kd.info, G.TEMPLATE_COUNTED_INFO)
        self.assertEqual(copy_kd.arg, G.TEMPLATE_COUNTED_ARG)
        for kd in (copy_kd, fill_kd):
            rep = _meta_rep(_words(kd.text), "counted_loop_v1", kd.name,
                            kd.abi, kd.info, kd.arg)
            self.assertTrue(rep.ok, rep.text())
            self.assertFalse([c for c in _err_codes(rep) if c.startswith("TEMPLATE_")])
        # fill body carries movi_v(v0, value) + canonical sync
        fw = _words(fill_kd.text)
        self.assertEqual(fw[17], G.TEMPLATE_NOP_WORD)
        self.assertEqual(fw[18], G.TEMPLATE_SYNC_CANON)
        fm = G._decode_word(fw[19])
        self.assertEqual((fm["op"], fm["b4"], fm["reg"], fm["low"]),
                         (0x702, 0x02, 0, 0x3C00))
        self.assertEqual(fw[20], G.TEMPLATE_SYNC_CANON)

    def test_probe_files_match_generator_and_manifest(self):
        self.assertTrue(os.path.isfile(COPY_PROBE))
        self.assertTrue(os.path.isfile(FILL_PROBE))
        for kd in P.probe_kernels()["copy_loop_probe.elf"]:
            rep = G.validate_template_elf(COPY_PROBE, contract="counted_loop_v1",
                                          kernel=kd.name, strict=True, waiver=False)
            self.assertTrue(rep.ok, rep.text())
            self.assertEqual(rep.waived_count, 0)
        for kd in P.probe_kernels()["fill_loop_probe.elf"]:
            rep = G.validate_template_elf(FILL_PROBE, contract="counted_loop_v1",
                                          kernel=kd.name, strict=True, waiver=False)
            self.assertTrue(rep.ok, rep.text())
        with open(os.path.join(PROBE_DIR, "manifest.json"), encoding="utf-8") as fh:
            man = json.load(fh)
        self.assertEqual(man["schema"], "xmnpu.codegen_probe.v1")
        self.assertEqual(man["device_probe"]["status"], "not run")
        for ent in man["elfs"]:
            data = open(os.path.join(ROOT, ent["path"]), "rb").read()
            self.assertEqual(hashlib.sha256(data).hexdigest(), ent["sha256"])
            self.assertEqual(len(data), ent["size"])
            self.assertEqual(G.TEMPLATE_ELF_CONTRACTS.get(ent["sha256"]), "counted_loop_v1")
        self.assertEqual(man["shas"]["copy_loop_probe.elf"],
                         "f69f361ae6b45ac52e5e5d13e1b67591d3ceb0e9c21927f2a99ff3f744925bc6")
        self.assertEqual(man["shas"]["fill_loop_probe.elf"],
                         "0a3dc247beeb42b447798bd86248c01438ac7ac9716e7c5150255fff2310baf3")

    def test_emit_probes_reproducible_in_tempdir(self):
        with tempfile.TemporaryDirectory() as td:
            man = P.emit_probes(td)
            for fname in ("copy_loop_probe.elf", "fill_loop_probe.elf"):
                committed = open(os.path.join(PROBE_DIR, fname), "rb").read()
                fresh = open(os.path.join(td, fname), "rb").read()
                self.assertEqual(fresh, committed, fname)
            self.assertEqual(sorted(man["shas"].values()),
                             sorted(json.load(open(os.path.join(PROBE_DIR, "manifest.json")))["shas"].values()))
            self.assertEqual(P.main(["check-probes", "--dir", td]), 0)

    def test_tma_reference_definition_matches_stock(self):
        kd = P.tma_pointwise_template_kernel_def("RefDemoAdd")
        raw = _raws(DEMOADD_ELF, "DemoAddKernel")
        self.assertEqual(kd.name, "RefDemoAdd")
        self.assertEqual(kd.text, raw["text"])
        self.assertEqual(kd.abi, raw["abi"])
        rep = _meta_rep(_words(kd.text), "tma_pointwise_v1", kd.name,
                        kd.abi, kd.info, kd.arg)
        self.assertTrue(rep.ok, rep.text())


class TestGuardTemplateContracts(unittest.TestCase):
    def test_stock_demoadd_tma_contract_passes(self):
        raw = _raws(DEMOADD_ELF, "DemoAddKernel")
        ws = _words(raw["text"])
        rep = _meta_rep(ws, "tma_pointwise_v1", "DemoAddKernel",
                        raw["abi"], raw["info"], raw["arg"])
        self.assertTrue(rep.ok, rep.text())

    def test_bcast_tma_contract_passes_all_kernels(self):
        raws = G._extract_kernel_raws(BCAST_ELF)
        self.assertEqual(sorted(raws), ["TileAddBcastF16Kernel",
                                        "TileClipF16Kernel", "TileMulBcastF16Kernel"])
        for kn, raw in sorted(raws.items()):
            rep = _meta_rep(_words(raw["text"]), "tma_pointwise_v1", kn,
                            raw["abi"], raw["info"], raw["arg"])
            self.assertTrue(rep.ok, "%s:\n%s" % (kn, rep.text()))

    def test_counted_loop_rejections(self):
        kd = P.copy_loop_kernel("copy_loop_f32", 4)
        base = _words(kd.text)
        abi, info, arg = _kd_meta(kd)

        def run(ws, a=abi, i=info, g=arg):
            return _meta_rep(ws, "counted_loop_v1", kd.name, a, i, g)

        self.assertTrue(run(base).ok)

        def expect(ws, code, a=abi, i=info, g=arg):
            rep = run(ws, a, i, g)
            self.assertFalse(rep.ok, "expected failure %s" % code)
            self.assertIn(code, _err_codes(rep), rep.text())

        # prologue changed
        w = list(base); w[0] ^= 1; expect(w, "TEMPLATE_SKELETON")
        # sync changed in body
        w = list(base); w[18] = G.TEMPLATE_SYNC7_WORD; expect(w, "TEMPLATE_SYNC")
        # stride word != elem_bytes (f32 needs 4)
        w = list(base); w[16] = A.word(0xD20, 0x01, 2, reg=6); expect(w, "TEMPLATE_BODY")
        # early-exit branch target broken
        w = list(base); f = G._decode_word(w[15]); w[15] = G._tp_word(0xD44, 0x02, 0, reg=0xF7); expect(w, "TEMPLATE_SKELETON")
        # forbidden d54/02 in body
        w = list(base); w[17] = A.branch_d54_imm(-2); expect(w, "TEMPLATE_CONTROL")
        # unknown op in body
        w = list(base); w[17] = G._tp_word(0xBEE, 0x01); expect(w, "TEMPLATE_OP")
        # vector reg beyond vreg=2 (store at 19 uses reg 2)
        w = list(base); w[19] = G._tp_word(0x820, 0x00, (4 << 24) | 0x0800, reg=2); expect(w, "TEMPLATE_REG")
        # metadata wrong
        bg = bytearray(abi); bg[0] ^= 1
        expect(base, "TEMPLATE_META", bytes(bg), info, arg)
        # remove EXIT
        w = list(base); w[29] = G.TEMPLATE_NOP_WORD; expect(w, "TEMPLATE_CFG_NO_EXIT")
        # non-NOP after EXIT (padding)
        w = list(base); w[31] = A.word(0xD20, 0x01, 7, reg=6); expect(w, "TEMPLATE_LAYOUT")

    def test_tma_pointwise_rejections(self):
        raw = _raws(DEMOADD_ELF, "DemoAddKernel")
        base = _words(raw["text"])
        abi, info, arg = raw["abi"], raw["info"], raw["arg"]

        def run(ws, a=abi, i=info, g=arg, name="DemoAddKernel"):
            return _meta_rep(ws, "tma_pointwise_v1", name, a, i, g)

        self.assertTrue(run(base).ok)

        def expect(ws, code, a=abi, i=info, g=arg, name="DemoAddKernel"):
            rep = run(ws, a, i, g, name)
            self.assertFalse(rep.ok, "expected failure %s" % code)
            self.assertIn(code, _err_codes(rep), rep.text())

        # remove TMA wait (1,4): canonical sync is in allowed recipe set but
        # stores then have no waited loads
        w = list(base); w[61] = G.TEMPLATE_SYNC_CANON; expect(w, "TEMPLATE_TMA")
        # store not followed by SYNC7+SYNC3
        w = list(base); w[66] = G.TEMPLATE_SYNC_CANON; expect(w, "TEMPLATE_TMA")
        # d44 branch backward
        w = list(base); w[72] = G._tp_word(0xD44, 0x02, (-12) & 0xFFFFF, reg=0xF7); expect(w, "TEMPLATE_CONTROL")
        # d4c/06 exact word corrupted
        w = list(base); w[68] = G._tp_word(0xD4C, 0x06, 1); expect(w, "TEMPLATE_CONTROL")
        # missing both d44 forward guards
        w = list(base); w[12] = G.TEMPLATE_NOP_WORD; w[72] = G.TEMPLATE_NOP_WORD; expect(w, "TEMPLATE_CONTROL")
        # generic VMEM op forbidden in TMA template
        w = list(base); w[63] = G._tp_word(0x820, 0x00, 0); expect(w, "TEMPLATE_TMA")
        # TMA load b4 wrong (f32 expects 0x00; 0x50=f16)
        w = list(base); w[57] = G._tp_word(0xA00, 0x50, 0x04100000, reg=1); expect(w, "TEMPLATE_TMA")
        # TMA descriptor elem mismatch (f32 load needs high byte 0x04)
        w = list(base); w[57] = G._tp_word(0xA00, 0x00, 0x02100000, reg=1); expect(w, "TEMPLATE_TMA")
        # unknown op
        w = list(base); w[63] = G._tp_word(0xBEE, 0x01); expect(w, "TEMPLATE_OP")
        # metadata mismatch
        ba = bytearray(abi); ba[0] ^= 1; expect(base, "TEMPLATE_META", bytes(ba), info, arg)
        # sync outside allowed TMA recipe set (b4=0,b5l=0)
        w = list(base); w[61] = A.word(0xD60, 0x00, 0, reg=0, b5l=0); expect(w, "TEMPLATE_SYNC")
        # d54/02 unconditional jump forbidden
        w = list(base); w[68] = A.branch_d54_imm(2); expect(w, "TEMPLATE_CONTROL")
        # d4c/02 loop forbidden
        w = list(base); w[72] = G._tp_word(0xD4C, 0x02, (-12) & 0xFFFFF, reg=0xFA); expect(w, "TEMPLATE_CONTROL")

    def test_unknown_contract_and_cli(self):
        rep = G.validate_template_words([G.TEMPLATE_NOP_WORD], "no_such_contract")
        self.assertIn("TEMPLATE_CONTRACT_UNKNOWN", _err_codes(rep))
        # stock DemoAdd auto-lookup via sha256, base waiver passes (11 findings)
        rep = G.validate_template_elf(DEMOADD_ELF, strict=True, waiver=True)
        self.assertTrue(rep.ok, rep.text())
        self.assertEqual(rep.waived_count, 11)
        self.assertFalse([f for f in rep.findings if f.code.startswith("TEMPLATE_")])
        # no waiver: template itself adds no errors; base policy errors remain
        rep2 = G.validate_template_elf(DEMOADD_ELF, strict=True, waiver=False)
        self.assertFalse(rep2.ok)
        codes = _err_codes(rep2)
        self.assertFalse([c for c in codes if c.startswith("TEMPLATE_")], codes)
        self.assertIn("ISA_SYNC_UNVERIFIED", codes)
        # CLI auto contract + summary
        self.assertEqual(G.main(["template", DEMOADD_ELF, "--summary"]), 0)
        # unknown sha without explicit contract fails
        copy_elf = os.path.join(ROOT, "artifacts", "mac-analysis", "kernels",
                                "elf07_copyKernel.elf")
        self.assertEqual(G.main(["template", copy_elf, "--json"]), 1)
        # explicit counted contract on copy probe succeeds strict/no-waiver
        self.assertEqual(G.main(["template", COPY_PROBE, "--contract",
                                 "counted_loop_v1", "--summary"]), 0)

    def test_template_words_without_metadata(self):
        kd = P.copy_loop_kernel("copy_loop_u8", 1)
        ws = _words(kd.text)
        rep = G.validate_template_words(ws, "counted_loop_v1", name="nometa")
        self.assertTrue(rep.ok, rep.text())
        # without metadata vector register bounds aren't known (shape only)
        w = list(ws); w[19] = G._tp_word(0x820, 0x00, (1 << 24) | 0x0800, reg=9)
        rep2 = G.validate_template_words(w, "counted_loop_v1")
        self.assertNotIn("TEMPLATE_REG", _err_codes(rep2), rep2.text())


class TestCorpusAnalysis(unittest.TestCase):
    def test_analyze_probe_dir_minimal(self):
        with tempfile.TemporaryDirectory() as td:
            for name in ("copy_loop_probe.elf", "fill_loop_probe.elf"):
                shutil.copy(os.path.join(PROBE_DIR, name), os.path.join(td, name))
            data = P.analyze_corpus([td], include_probe=True)
        c = data["counts"]
        self.assertEqual(c["files_elf"], 2)
        self.assertEqual(c["kernels"], 6)
        self.assertEqual(c["kernels_with_loops"], 6)
        self.assertEqual(c["back_edges"], 6)
        self.assertEqual(c["multi_back_kernels"], 0)
        b = data["branches"]
        self.assertEqual(b["where"]["forward"], 6)
        self.assertEqual(b["where"]["backward"], 6)
        self.assertEqual(b["forms"]["0xd44/02"]["total"], 6)
        self.assertEqual(b["forms"]["0xd44/02"]["forward"], 6)
        self.assertEqual(b["forms"]["0xd44/02"]["target_exit"], 0)
        self.assertEqual(b["forms"]["0xd4c/02"]["total"], 6)
        self.assertEqual(b["forms"]["0xd4c/02"]["backward"], 6)
        self.assertEqual(b["forms"]["0xd54/02"]["total"], 0)
        self.assertEqual(b["back_edge_combos"], {"0xd4c/02/0xfa": 6})
        self.assertEqual(data["sync"]["status"].get("known_unverified", 0), 0)
        self.assertGreater(data["sync"]["status"].get("verified", 0), 0)
        self.assertEqual(data["control"]["markers"].get("0xd4c/06", 0), 0)

    def test_committed_corpus_patterns_fresh_match(self):
        self.assertTrue(os.path.isfile(CORPUS_JSON))
        with open(CORPUS_JSON, encoding="utf-8") as fh:
            committed = json.load(fh)
        fresh = P.analyze_corpus(file_list=committed["file_list"])
        self.assertEqual(committed["counts"], fresh["counts"])
        self.assertEqual(committed["branches"], fresh["branches"])
        self.assertEqual(committed["sync"], fresh["sync"])
        self.assertEqual(committed["control"], fresh["control"])
        self.assertEqual(committed["op_b4_freq"], fresh["op_b4_freq"])
        c = committed["counts"]
        self.assertEqual((c["files_elf"], c["kernels"], c["kernels_with_loops"],
                          c["multi_back_kernels"], c["back_edges"],
                          c["loop_interval_overlap_pairs"]),
                         (254, 3701, 579, 420, 2555, 4280))
        f = committed["branches"]["forms"]
        self.assertEqual((f["0xd44/02"]["total"], f["0xd4c/02"]["total"],
                          f["0xd54/02"]["total"]), (11938, 14050, 3661))
        self.assertEqual(committed["sync"]["total"], 73982)
        self.assertEqual(committed["sync"]["status"],
                         {"known_unverified": 52985, "verified": 20997})
        self.assertEqual(committed["control"]["markers"],
                         {"0xd44/04": 266, "0xd4c/06": 8381})

    def test_analyze_cli_writes_json_and_summary(self):
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "corpus.json")
            rc = P.main(["analyze", "--root", PROBE_DIR, "--include-probe",
                         "--out", out, "--summary"])
            self.assertEqual(rc, 0)
            data = json.load(open(out, encoding="utf-8"))
            self.assertEqual(data["counts"]["kernels"], 6)
        # probe dir contains exactly 2 ELFs (3+3 kernels)
        self.assertEqual(P.analyze_corpus([PROBE_DIR], include_probe=True)["counts"]["kernels"], 6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
