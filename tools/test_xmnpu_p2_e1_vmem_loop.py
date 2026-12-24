#!/usr/bin/env python3
"""Offline local tests for xmnpu P2 E1 pure-VMEM zero-trip/counted probe.

Covers:
  * stock asm_copyKernel / elf07_copyKernel pins and DSL rebuild identity
  * candidate ELF: 32 words == stock, ABI/INFO/ARG/dsmem, same-length rename
    byte diff, and negative tamper/truncation/metadata/TMA cases
  * counts {0,1,2}: canonical plans, slot-4 u64 binding, u8 unit width,
    8-byte canary/full-buffer CPU reference and negative plan cases
  * deterministic artifacts, pinned SHAs, index/meta consistency, CLI
  * strict guard checks (local subprocesses only; no device access)

Run with: tools/mlvenv/bin/python tools/test_xmnpu_p2_e1_vmem_loop.py
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import xmnpu_asm as A
import xmnpu_elf as E
import xmnpu_p2_e1_vmem_loop as G

GUARD = os.path.join(_HERE, "xmnpu_guard.py")
ART = G.ARTIFACT_DIR
GEN = os.path.join(_HERE, "xmnpu_p2_e1_vmem_loop.py")

_passed = 0
_failed = 0


def check(cond: bool, msg: str) -> None:
    global _passed, _failed
    if cond:
        _passed += 1
    else:
        _failed += 1
        print("FAIL: %s" % msg)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def expect_raises(fn, exc_type, msg: str) -> None:
    try:
        fn()
    except exc_type:
        check(True, msg)
        return
    except Exception as exc:  # noqa: BLE001
        check(False, "%s: wrong exception %r" % (msg, exc))
        return
    check(False, "%s: no exception" % msg)


def run_cmd(args, timeout=30):
    return subprocess.run(
        args, cwd=_ROOT, capture_output=True, text=True, timeout=timeout
    )


def run_guard(args):
    return run_cmd([sys.executable, GUARD] + args)


def test_stock_and_source_hygiene() -> None:
    print("[1] stock pins, DSL rebuild identity, source hygiene")
    check(sha(open(G.STOCK_ELF, "rb").read()) == G.STOCK_ELF_SHA256,
          "stock asm_copyKernel sha pin")
    check(sha(open(G.STOCK_ELF07, "rb").read()) == G.STOCK_ELF07_SHA256,
          "stock elf07_copyKernel sha pin")
    info = G.check_stock_contract()
    check(info["stock_named_rebuild_byte_identical"] is True,
          "DSL rebuild with stock names is byte-identical to stock ELF")
    check(info["stock_words_32_equal"] is True, "32 stock words equal")
    check(info["elf07_kernel8_equal"] is True, "elf07 kernel[8] matches")

    w1, w2 = G.build_words(), G.build_words()
    check(len(w1) == 32 and w1 == w2, "build_words deterministic 32 words")
    check(w1 == list(A.COPY_KERNEL_WORDS), "build_words == COPY_KERNEL_WORDS")
    text = A.copykernel_asm().bytes(align=128)
    check(sha(text) == G.STOCK_KERNEL_TEXT_SHA256, "kernel text sha pin")

    src = open(GEN, encoding="utf-8").read()
    tree = ast.parse(src)
    banned = {"subprocess", "socket", "paramiko", "requests", "urllib",
              "http", "telnetlib", "ftplib"}
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    check(not (imported & banned),
          "generator imports no device/network modules (got %r)"
          % sorted(imported & banned))
    calls = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if isinstance(node.func.value, ast.Name) and node.func.value.id == "os":
                calls.append(node.func.attr)
    check(not (set(calls) & {"system", "popen", "spawnv", "execv", "execvp"}),
          "generator calls no os shell/exec (got %r)" % calls)
    low = src.lower()
    for bad in ("adb ", "push ", "ssh ", "http://", "https://"):
        check(bad not in low, "generator source contains no %r" % bad)


def test_candidate_elf_and_diff() -> None:
    print("[2] candidate ELF, rename-only diff, negative ELF cases")
    e1, e2 = G.build_elf(), G.build_elf()
    check(e1 == e2, "build_elf deterministic")
    check(len(e1) == G.ELF_SIZE == 1560, "candidate ELF size 1560")
    check(sha(e1) == G.ELF_SHA256, "candidate ELF sha pin")
    check(G.check_elf_bytes(e1) == [], "check_elf_bytes accepts candidate")

    m = E.MidaElf.parse(e1)
    check(m.module_name == G.MODULE_NAME, "candidate module name")
    check(len(m.kernels) == 1, "candidate has one kernel")
    k = m.kernels[0]
    check(k.name == G.KERNEL_NAME, "candidate kernel name")
    check(k.text == A.copykernel_asm().bytes(align=128),
          "candidate text == DSL stock copyKernel words")
    check(list(struct.unpack("<32Q", k.text)) == G.build_words(),
          "candidate 32 words == stock words")
    check(k.abi.hex() == G.ABI_HEX == "100200002026000018000000",
          "candidate ABI exact")
    check(k.info.hex() == G.INFO_HEX == "000000000000000004040000",
          "candidate INFO exact")
    check(k.arg.hex() == G.ARG_HEX == "000302030403", "candidate ARG exact")
    check(k.dsmem == 0, "candidate dsmem 0")

    sm = E.MidaElf.parse(open(G.STOCK_ELF, "rb").read())
    check(sm.kernels[0].text == k.text, "candidate text byte-equal to stock")
    diff = G.build_elf_diff()
    check(diff["size_equal"] is True and diff["candidate_size"] == 1560,
          "ELFs same size")
    check(diff["byte_diff_count"] == 61, "exactly 61 raw ELF bytes differ")
    check(len(diff["diff_ranges"]) == 8, "61 diff bytes in 8 ranges")
    check(diff["kernel_text_equal"] and diff["abi_equal"] and diff["info_equal"]
          and diff["arg_equal"] and diff["dsmem_equal"],
          "only names differ; text/ABI/INFO/ARG/dsmem equal")
    check(diff["module_name"] == {"stock": "xmnpu_asm_copy.mida",
                                  "candidate": "p2e1_vmem_loop.mida"},
          "module rename recorded")
    check(diff["kernel_name"] == {"stock": "copyKernel",
                                  "candidate": "e1VmemLoop"},
          "kernel rename recorded")
    check(len("xmnpu_asm_copy.mida") == len("p2e1_vmem_loop.mida") == 19,
          "module names same length")
    check(len("copyKernel") == len("e1VmemLoop") == 10,
          "kernel names same length")
    check(not any(x in e1 for x in (b"a00", b"a20", b"f00", b"f10")),
          "no TMA descriptor bytes in candidate")

    # Per-word tampering: every one of the 32 words must be rejected.
    for i in range(32):
        mm = E.MidaElf.parse(e1)
        ws = list(struct.unpack("<32Q", mm.kernels[0].text))
        ws[i] ^= 1
        mm.kernels[0].text = struct.pack("<32Q", *ws)
        bad = mm.build()
        check(G.check_elf_bytes(bad) != [], "tampered word %d rejected" % i)
    # TMA injection into the load word.
    mm = E.MidaElf.parse(e1)
    ws = list(struct.unpack("<32Q", mm.kernels[0].text))
    ws[17] = A.word(0xA00, 0, 0, reg=0)
    mm.kernels[0].text = struct.pack("<32Q", *ws)
    check(G.check_elf_bytes(mm.build()) != [], "TMA a00 injection rejected")
    # Truncation / wrong ELF structure.
    check(G.check_elf_bytes(e1[:100]) != [], "truncated ELF rejected")
    check(G.check_elf_bytes(e1[:-1]) != [], "one-byte-short ELF rejected")
    check(G.check_elf_bytes(open(G.STOCK_ELF, "rb").read()) != [],
          "stock copyKernel name ELF rejected as candidate")
    check(G.check_elf_bytes(e1, expected_sha="0" * 64) != [],
          "wrong expected SHA rejected")

    # Metadata tamper builders.
    bad_cases = {
        "arg dtype": A.build_elf([A.kernel_def(
            G.KERNEL_NAME, A.copykernel_asm(), 16, 2,
            arg=A.make_arg([0, 2, 4], dtype=2))], module_name=G.MODULE_NAME),
        "slot 8": A.build_elf([A.kernel_def(
            G.KERNEL_NAME, A.copykernel_asm(), 16, 2,
            arg=A.make_arg([0, 2, 8], dtype=3))], module_name=G.MODULE_NAME),
        "ABI sreg": A.build_elf([A.kernel_def(
            G.KERNEL_NAME, A.copykernel_asm(), 8, 2,
            arg=G.make_count_arg())], module_name=G.MODULE_NAME),
        "INFO": A.build_elf([A.kernel_def(
            G.KERNEL_NAME, A.copykernel_asm(), 16, 2,
            arg=G.make_count_arg(), info=bytes(12))], module_name=G.MODULE_NAME),
        "dsmem": A.build_elf([A.kernel_def(
            G.KERNEL_NAME, A.copykernel_asm(), 16, 2,
            arg=G.make_count_arg(), dsmem=4096)], module_name=G.MODULE_NAME),
        "module": A.build_elf([A.kernel_def(
            G.KERNEL_NAME, A.copykernel_asm(), 16, 2,
            arg=G.make_count_arg())], module_name="evil.mida"),
        "kernel": A.build_elf([A.kernel_def(
            "copyKernel", A.copykernel_asm(), 16, 2,
            arg=G.make_count_arg())], module_name=G.MODULE_NAME),
        "extra kernel": A.build_elf([
            G.build_kernel_def(G.KERNEL_NAME),
            G.build_kernel_def(G.KERNEL_NAME + "2"),
        ], module_name=G.MODULE_NAME),
    }
    for name, bad in bad_cases.items():
        check(G.check_elf_bytes(bad) != [], "metadata tamper rejected: %s" % name)


def test_counts_plans_and_cpu_reference() -> None:
    print("[3] count boundary, canonical plans, u8 canary CPU reference")
    for bad in (3, 4, 8, -1, True, False, 1.0, "1", None):
        expect_raises(lambda b=bad: G.build_plan(b), ValueError,
                      "build_plan rejects count %r" % (bad,))
        expect_raises(lambda b=bad: G.make_expected(b), ValueError,
                      "make_expected rejects count %r" % (bad,))
        expect_raises(lambda b=bad: G.cpu_reference_out(b), ValueError,
                      "cpu_reference_out rejects count %r" % (bad,))
    # Valid plans and their exact strict validation.
    for n in (0, 1, 2):
        p = G.build_plan(n)
        check(G.validate_plan_text(p) == [], "canonical plan %d accepted" % n)
        check(p.endswith("\n"), "plan %d ends with newline" % n)
        check("arg=ptr:out arg=ptr:in arg=u64:%d" % n in p,
              "plan %d binding order/slot literal" % n)
        check("buf out 8 out" in p, "plan %d canary out init" % n)
        check("buf in 8 zero" in p, "plan %d in init zero" % n)
        check("u32" not in p and "dummy" not in p, "no u32+dummy in plan %d" % n)
        check("tma" not in p.lower(), "no TMA in plan %d" % n)

    inp = G.make_input()
    check(inp == bytes.fromhex("0123456789abcdef"), "fixed input bytes")
    check(len(inp) == 8, "input length 8")
    check(all(b != G.CANARY for b in inp), "input has no 0x55 canary byte")
    check(len(set(inp)) == 8 and 0 not in inp, "input distinct non-zero")
    check(sha(inp) == G.INPUT_SHA256, "input sha pin")

    e0 = G.make_expected(0)
    e1 = G.make_expected(1)
    e2 = G.make_expected(2)
    check(e0 == b"\x55" * 8, "count0 full 8B canary")
    check(e1 == b"\x01" + b"\x55" * 7, "count1 copies 1 byte, rest canary")
    check(e2 == b"\x01\x23" + b"\x55" * 6, "count2 copies 2 bytes, rest canary")
    check(len(e0) == len(e1) == len(e2) == 8, "all expected 8 bytes")
    check(e1[1:] == b"\x55" * 7 and e2[2:] == b"\x55" * 6,
          "unwritten tail remains canary (full-buffer contract)")
    check(e1[:1] == inp[:1] and e2[:2] == inp[:2],
          "written prefix matches input exactly (u8, 1 byte/elem)")
    check(e0 != e1 and e1 != e2 and e0 != e2, "three count outputs distinct")
    check(e0 != inp and e1 != inp and e2 != inp,
          "expected differs from input (identity is not expected)")
    check(G.cpu_reference_out(0, inp) == e0
          and G.cpu_reference_out(1, inp) == e1
          and G.cpu_reference_out(2, inp) == e2, "CPU reference direct")
    for bad_input in (b"", b"\x01" * 7, b"\x01" * 9):
        expect_raises(lambda bi=bad_input: G.cpu_reference_out(1, bi),
                      ValueError, "bad input length %d rejected" % len(bad_input))

    base = G.build_plan(0)
    negatives = {
        "count 3": base.replace("arg=u64:0", "arg=u64:3").replace("count=0", "count=3"),
        "count 9": base.replace("arg=u64:0", "arg=u64:9").replace("count=0", "count=9"),
        "count -1": base.replace("arg=u64:0", "arg=u64:-1"),
        "header/node mismatch": base.replace("count=0", "count=1"),
        "u32+dummy": base.replace("arg=u64:0", "arg=u32:0 arg=u32:0"),
        "slot8": base.replace("arg=ptr:in", "arg=u64:8"),
        "swapped args": base.replace(
            "arg=ptr:out arg=ptr:in", "arg=ptr:in arg=ptr:out"),
        "missing arg": base.replace(" arg=ptr:in", ""),
        "extra arg": base.replace(" arg=u64:0", " arg=u64:0 arg=u64:0"),
        "out cap 4": base.replace("buf out 8 out", "buf out 4 out"),
        "in cap 4": base.replace("buf in 8 zero", "buf in 4 zero"),
        "out init zero": base.replace("buf out 8 out", "buf out 8 zero"),
        "in init out": base.replace("buf in 8 zero", "buf in 8 out"),
        "truncated": base[: len(base) // 2],
        "no final newline": base.rstrip("\n"),
        "missing node": "\n".join(
            ln for ln in base.splitlines() if not ln.startswith("node ")) + "\n",
        "extra node": base + "node n1 e1_vmem_loop.elf e1VmemLoop arg=ptr:out arg=ptr:in arg=u64:0\n",
        "TMA token": base.replace("buf in 8 zero", "tma f00 0\nbuf in 8 zero"),
        "wrong kernel": base.replace(" e1VmemLoop ", " copyKernel "),
        "wrong ELF": base.replace("e1_vmem_loop.elf", "asm_copyKernel.elf"),
    }
    for name, bad_plan in negatives.items():
        errs = G.validate_plan_text(bad_plan)
        check(errs != [], "negative plan rejected: %s" % name)


def test_artifacts_and_cli() -> None:
    print("[4] deterministic artifacts, pins, index/meta, CLI, negative dir")
    errors = G.check_artifacts(ART)
    check(errors == [], "on-disk artifacts self-check clean: %r" % (errors[:3],))
    elf = open(os.path.join(ART, G.ELF_NAME), "rb").read()
    check(sha(elf) == G.ELF_SHA256, "on-disk ELF sha pin")
    idx = json.loads(open(os.path.join(ART, "index.json"), encoding="utf-8").read())
    check(idx["schema"] == "xmnpu-p2-e1-vmem-loop-index-v1", "index schema")
    check(idx["status"] == "OFFLINE_ONLY_NOT_DEVICE_APPROVED", "offline status")
    check(idx["no_device_access"] is True, "no device declaration")
    check(idx["design"]["input_hex"] == "0123456789abcdef", "index input hex")
    check(idx["design"]["canary"] == "0x55 (runner `buf out 8 out` init)",
          "index canary note")
    check(idx["candidate"]["sha256"] == G.ELF_SHA256, "index candidate sha")
    check(idx["candidate"]["words_equal_stock"] is True, "index words equal")
    check(len(idx["candidate"]["words_hex"]) == 32, "index 32 words")
    check(idx["candidate"]["elf_diff"]["byte_diff_count"] == 61,
          "index ELF diff 61")
    check(idx["stock_baseline"]["stock_named_rebuild_byte_identical"] is True,
          "index stock rebuild identity")
    check(len(idx["cases"]) == 3, "index 3 cases")
    check(set(idx["files"]) == {
        G.ELF_NAME,
        "e1_count0.plan", "e1_count1.plan", "e1_count2.plan",
        "e1_count0.input.bin", "e1_count1.input.bin", "e1_count2.input.bin",
        "e1_count0.expected.bin", "e1_count1.expected.bin", "e1_count2.expected.bin",
        "e1_count0.meta.json", "e1_count1.meta.json", "e1_count2.meta.json",
    }, "index files map exactly expected non-index files")
    for n in (0, 1, 2):
        c = idx["cases"][n]
        check(c["count"] == n, "index case %d count" % n)
        check(c["compare_bytes"] == 8, "index case %d compare 8" % n)
        for key in ("plan", "input", "expected", "meta"):
            path = os.path.join(ART, c[key])
            raw = open(path, "rb").read()
            check(sha(raw) == c[key + "_sha256"], "case %d %s sha" % (n, key))
            check(idx["files"][c[key]] == c[key + "_sha256"],
                  "case %d %s in files map" % (n, key))
        exp = open(os.path.join(ART, c["expected"]), "rb").read()
        check(exp == G.make_expected(n), "case %d expected CPU match" % n)
        meta = json.loads(open(os.path.join(ART, c["meta"]), encoding="utf-8").read())
        check(meta["count"] == n and meta["expected_hex"] == exp.hex(),
              "case %d meta count/expected" % n)
        check(meta["compare"]["length"] == 8
              and meta["compare"]["full_declared_buffer"] is True,
              "case %d meta full 8-byte compare" % n)
        check(meta["unit_width"]["dtype"] == "u8"
              and meta["unit_width"]["element_bytes"] == 1,
              "case %d meta u8=1B" % n)
        check(meta["count_binding"]["slot"] == 4
              and meta["count_binding"]["width"] == "u64"
              and meta["count_binding"]["word5_high32_zero"] is True,
              "case %d meta u64@slot4" % n)
        check(meta["expected_sha256"] == sha(exp), "case %d meta expected sha" % n)
        check(meta["guard"]["recommended_template"] == "counted_loop_v1",
              "case %d meta guard template" % n)
        check(meta["suggested_runner_args"][8] == "in:" + c["input"],
              "case %d suggested in-file arg" % n)
    # Deterministic re-emit into a temp dir and byte-identical compare.
    with tempfile.TemporaryDirectory(prefix="e1_art_") as td:
        r = run_cmd([sys.executable, GEN, "--emit", "--check", "--out-dir", td])
        check(r.returncode == 0 and "P2 E1 artifacts OK" in r.stdout,
              "CLI --emit --check succeeds in temp dir")
        for fn in sorted(idx["files"]):
            check(open(os.path.join(ART, fn), "rb").read()
                  == open(os.path.join(td, fn), "rb").read(),
                  "re-emitted %s byte-identical" % fn)
        check(open(os.path.join(ART, "index.json"), "rb").read()
              == open(os.path.join(td, "index.json"), "rb").read(),
              "re-emitted index.json byte-identical")
        # Negative dir: one expected byte changed; check_artifacts must reject.
        bad = os.path.join(td, "e1_count1.expected.bin")
        data = bytearray(open(bad, "rb").read())
        data[0] ^= 0x01
        open(bad, "wb").write(bytes(data))
        check(G.check_artifacts(td) != [], "tampered expected file rejected")
        # Negative dir: extra unexpected file is rejected.
        shutil.copyfile(os.path.join(td, "index.json"),
                        os.path.join(td, "junk.txt"))
        check(G.check_artifacts(td) != [], "unexpected extra file rejected")
    r = run_cmd([sys.executable, GEN, "--check"])
    check(r.returncode == 0, "generator --check rc 0")
    check("NOT DEVICE-APPROVED" in r.stdout, "generator --check prints offline status")


def test_guard_checks() -> None:
    print("[5] guard strict checks and negative tamper checks")
    elf = os.path.join(ART, G.ELF_NAME)
    r = run_guard(["elf", elf, "--summary"])
    check(r.returncode == 0 and "PASS" in r.stdout
          and "errors=0 warnings=0" in r.stdout, "guard elf strict PASS")
    r = run_guard(["template", "--contract", "counted_loop_v1", elf,
                   "--kernel", G.KERNEL_NAME, "--summary"])
    check(r.returncode == 0 and "PASS" in r.stdout
          and "errors=0 warnings=0" in r.stdout,
          "guard template explicit counted_loop_v1 PASS")
    r = run_guard(["template", elf, "--show-info"])
    if r.returncode == 0:
        check("PASS" in r.stdout, "registered template auto PASS")
    else:
        check("TEMPLATE_SHA_UNKNOWN" in r.stdout,
              "unregistered template fails with TEMPLATE_SHA_UNKNOWN")
    for n in (0, 1, 2):
        p = os.path.join(ART, "e1_count%d.plan" % n)
        r = run_guard(["plan", p, "--elf-root", ART, "--summary"])
        check(r.returncode == 0 and "PASS" in r.stdout
              and "errors=0 warnings=0" in r.stdout,
              "guard plan count%d strict PASS" % n)
        r = run_guard(["plan", p, "--summary"])
        check(r.returncode == 0 and "PASS" in r.stdout,
              "guard plan count%d default elf-root PASS" % n)
        r = run_guard(["host", p, "--elf-root", ART, "--summary"])
        check(r.returncode == 0 and "PASS" in r.stdout,
              "guard host count%d PASS" % n)

    # Negative guard: tamper one word -> template contract must reject.
    with tempfile.TemporaryDirectory(prefix="e1_guard_") as td:
        mm = E.MidaElf.parse(G.build_elf())
        ws = list(struct.unpack("<32Q", mm.kernels[0].text))
        ws[17] = 0xD400000000000000
        mm.kernels[0].text = struct.pack("<32Q", *ws)
        bad_elf = os.path.join(td, "e1_vmem_loop.elf")
        open(bad_elf, "wb").write(mm.build())
        r = run_guard(["template", "--contract", "counted_loop_v1", bad_elf,
                       "--kernel", G.KERNEL_NAME, "--show-info"])
        check(r.returncode != 0 and "FAIL" in r.stdout,
              "guard rejects tampered word template")
        check("TEMPLATE_" in r.stdout, "tampered word reports TEMPLATE_*")
        # Negative guard: arg metadata tamper.
        badarg = A.build_elf([A.kernel_def(
            G.KERNEL_NAME, A.copykernel_asm(), 16, 2,
            arg=A.make_arg([0, 2, 4, 6], dtype=3))], module_name=G.MODULE_NAME)
        badarg_path = os.path.join(td, "e1_vmem_loop_badarg.elf")
        open(badarg_path, "wb").write(badarg)
        r = run_guard(["template", "--contract", "counted_loop_v1", badarg_path,
                       "--kernel", G.KERNEL_NAME, "--show-info"])
        check(r.returncode != 0 and "TEMPLATE_META" in r.stdout,
              "guard rejects extra arg metadata")
        # Generic guard parses plans but its base plan policy is not the E1
        # count/canary whitelist; our own validator rejects these (tested in
        # test_counts_plans_and_cpu_reference).  TMA directive is a parse error.
        shutil.copyfile(elf, os.path.join(td, G.ELF_NAME))
        bad_plan = os.path.join(td, "tma.plan")
        open(bad_plan, "w", encoding="utf-8").write(
            G.build_plan(0) + "tma f00 0\n")
        r = run_guard(["plan", bad_plan, "--elf-root", td, "--show-info"])
        check(r.returncode != 0 and "PLAN_PARSE" in r.stdout,
              "guard rejects unknown TMA plan directive")


def main() -> int:
    test_stock_and_source_hygiene()
    test_candidate_elf_and_diff()
    test_counts_plans_and_cpu_reference()
    test_artifacts_and_cli()
    test_guard_checks()
    print("P2 E1 VMEM loop local tests: %d passed, %d failed"
          % (_passed, _failed))
    return 1 if _failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
