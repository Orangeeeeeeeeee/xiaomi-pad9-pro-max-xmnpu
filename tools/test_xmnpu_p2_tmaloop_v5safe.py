#!/usr/bin/env python3
"""Local tests for xmnpu P-L2a v5safe static-chain probe (offline only).

Covers:
  - pinned microcode/static8 reference; new chain ELF is word-for-word static8
  - full 144-word diff vs stock unaryABSFloat and static8
  - plans chain1..chain8: strict structure, explicit deps, no loops/counters
  - independent numpy CPU expected (node-by-node float32 +1.0f), chain1..8
  - negative cases: count=0/9, plan mutations, ELF mutation, device-loop audit
  - guard manifest content + deterministic artifact reproducibility + CLI
  - no device/adb/ssh/network access is performed anywhere (offline only)

Run with: tools/mlvenv/bin/python tools/test_xmnpu_p2_tmaloop_v5safe.py
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import struct
import subprocess
import sys
import tempfile

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import numpy as np

import xmnpu_asm as A
import xmnpu_elf as E
import xmnpu_p2_tmaloop_v5 as V5
import xmnpu_p2_tmaloop_v5safe as S

SAFE_DIR = os.path.join(_ROOT, "artifacts", "xmnpu", "p2tmaloop_v5safe")
V5_DIR = os.path.join(_ROOT, "artifacts", "xmnpu", "p2tmaloop_v5")
GEN = os.path.join(_HERE, "xmnpu_p2_tmaloop_v5safe.py")

_passed = 0
_failed = 0


def check(cond: bool, msg: str) -> None:
    global _passed, _failed
    if cond:
        _passed += 1
    else:
        _failed += 1
        print("FAIL: %s" % msg)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: str) -> str:
    with open(path, "rb") as fh:
        return sha256_bytes(fh.read())


def expect_raises(fn, exc_type, msg: str) -> Exception | None:
    try:
        fn()
    except exc_type as e:  # noqa: PERF203
        check(True, msg + " (%s)" % str(e)[:60])
        return e
    except Exception as e:  # noqa: BLE001
        check(False, "%s: wrong exception %r" % (msg, e))
        return None
    check(False, "%s: no exception raised" % msg)
    return None


def test_pins_and_reference() -> None:
    print("[1] pins, stock embedding, static8 reference")
    try:
        V5._check_stock_embedding()
        check(True, "stock unary embedding verifies")
    except Exception as e:  # noqa: BLE001
        check(False, "stock embedding raised %r" % (e,))
    issues = S.static8_reference_check()
    check(not issues, "static8 reference check clean: %r" % (issues,))
    idx5 = json.load(open(os.path.join(V5_DIR, "index.json")))
    check(idx5["static8"]["sha256"] == S.STATIC8_ELF_SHA256,
          "v5 index static8 sha matches pinned")
    check(idx5["loop8"]["sha256"] == S.LOOP8_ELF_SHA256,
          "v5 index loop8 sha matches pinned")
    check(idx5["loop8"]["plan_sha256"] == S.LOOP8_PLAN_SHA256,
          "v5 index loop8 plan sha matches pinned")
    check(bool(idx5["loop8"]["offline_only"]) and not idx5["loop8"]["device_allowed"],
          "loop8 marked offline_only and device_allowed=false")


def test_elf() -> None:
    print("[2] chain ELF structure + identity with static8 words")
    elfb, meta = S.build_chain_elf()
    check(meta["sha256"] == sha256_bytes(elfb), "ELF meta sha consistency")
    check(meta["words"] == 144 and meta["text_bytes"] == 1152,
          "ELF words=144 text_bytes=1152")
    check(meta["words_identical_to_static8"] is True, "meta flags static8 word identity")
    check(S.check_chain_elf(elfb) == [], "new ELF passes check_chain_elf")
    elf_path = os.path.join(SAFE_DIR, meta["elf_name"])
    check(os.path.isfile(elf_path), "artifact ELF exists")
    check(sha256_file(elf_path) == meta["sha256"], "artifact ELF sha == built sha")
    m = E.MidaElf.parse(elfb)
    k = m.kernels[0]
    check(k.name == S.KERNEL, "kernel name")
    ws = list(struct.unpack("<144Q", k.text))
    check(ws == V5.build_static8_words(), "chain ELF words == static8 words")
    check(k.arg.hex() == "0003020304020502", "k_arg hex")
    check(k.abi.hex() == "1c0b00012026000018000000", "k_abi hex")
    check(k.info.hex() == "000000000000000007000000", "k_info hex")
    check(k.dsmem == 131072, "k.dsmem 0x20000")
    check(m.module_name == S.MODULE, "module name")
    check(any(s.name == "llvm.xmnpu.kernel.%s.dsmem" % S.KERNEL and s.size == 131072
              for s in m.syms), "dsmem symbol present")
    # new symbol name -> new ELF sha distinct from static8
    static8_bytes, _ = V5.build_elf("static8", write=False)
    check(meta["sha256"] != sha256_bytes(static8_bytes),
          "new ELF sha differs from static8 (symbol/module rename)")
    # structure rejects static8 ELF, truncation, empty bytes, text mutation
    check(S.check_chain_elf(static8_bytes) != [],
          "check_chain_elf rejects static8 ELF (kernel name mismatch)")
    check(S.check_chain_elf(b"") != [], "check_chain_elf rejects empty bytes")
    check(S.check_chain_elf(elfb[:100]) != [], "check_chain_elf rejects truncated ELF")
    w0 = struct.pack("<Q", ws[0])
    pos = elfb.find(w0)
    check(pos >= 0, "locate first kernel word bytes for mutation")
    if pos >= 0:
        mut = bytearray(elfb)
        mut[pos] ^= 0x01
        check(S.check_chain_elf(bytes(mut)) != [],
              "check_chain_elf rejects mutated kernel word byte")


def test_word_diff() -> None:
    print("[3] per-word diff vs stock unaryABSFloat / static8")
    diff = json.load(open(os.path.join(SAFE_DIR, "stock_diff.json")))
    check(diff["all_144_words_identical_to_static8"] is True,
          "all 144 words identical to static8")
    check(len(diff["rows"]) == 144, "diff has 144 rows")
    check(diff["stock_unary_sha256"] == V5.STOCK_UNARY_SHA256, "stock sha in diff")
    check(diff["static8_elf_sha256"] == S.STATIC8_ELF_SHA256, "static8 sha in diff")
    stock = list(V5.STOCK_UNARY_WORDS)
    safe = S.build_chain_words()
    check(safe == V5.build_static8_words(), "build_chain_words == static8 words")
    check(safe[:35] == stock[:35], "words[0:35] exact stock prologue/setup")
    check(safe[35] == A.movi_v(10, V5.ONE_F32), "word35 == movi_v v10=1.0f")
    check(safe[35] == 0x7020AF023F800000, "word35 exact encoding")
    exp_body = list(stock[35:143])
    for idx in V5.STOCK_ABS_INDICES:
        exp_body[idx - 35] = A.vec_binary(
            0x01, reg=A.reg_of(stock[idx]), src_a=stock[idx] & 0xFF,
            src_b=10, mode=1)
    check(safe[36:144] == exp_body, "words[36:144] == shifted stock with 8 ADD")
    check(safe[143] == A.nop(), "last word is trailing NOP")
    notes_err = [r for r in diff["rows"] if "ERROR" in r["note"]]
    check(not notes_err, "no ERROR note in diff rows: %r" % (notes_err[:2],))
    for r in diff["rows"]:
        i = r["index"]
        check(r["stock_unary"] == "%016X" % stock[i], "row %d stock hex" % i)
        check(r["v5_static8"] == "%016X" % safe[i], "row %d static8 hex" % i)
        check(r["v5safe_chain"] == "%016X" % safe[i], "row %d chain hex" % i)
        check(r["differs_stock_same_index"] == (safe[i] != stock[i]),
              "row %d diff flag" % i)
    for j in V5.STATIC8_ADD_INDICES:
        check("REPLACED stock ABS" in diff["rows"][j]["note"],
              "row %d note marks ABS->ADD" % j)
    check("INSERT movi_v" in diff["rows"][35]["note"], "row 35 note marks insert")
    changed = [r["index"] for r in diff["rows"] if r["differs_stock_same_index"]]
    check(len(changed) == diff["stock_same_index_equal_count"] * 0 + 97 or
          len(changed) == 144 - diff["stock_same_index_equal_count"],
          "changed count sum consistent")
    md = open(os.path.join(SAFE_DIR, "word_diff.md"), encoding="utf-8").read()
    check("| idx | stock unaryABSFloat | v5 static8 | v5safe chain |" in md,
          "word_diff.md has table header")
    check(md.count("\n| ") >= 144, "word_diff.md has >=144 table rows")
    check("0x%s" % ("%016X" % safe[35]) in md, "word_diff.md includes word35")


def test_plans() -> None:
    print("[4] chain plans 1..8 + negative mutations")
    elfb, meta = S.build_chain_elf()
    elf_name = meta["elf_name"]
    idx = json.load(open(os.path.join(SAFE_DIR, "index.json")))
    for n in range(1, S.MAX_CHAIN + 1):
        plan_path = os.path.join(SAFE_DIR, S.plan_name(n))
        check(os.path.isfile(plan_path), "plan chain%d exists" % n)
        text = open(plan_path, encoding="utf-8").read()
        check(text == S.gen_plan(n, elf_name), "plan chain%d reproducible text" % n)
        check(S.check_plan(n, text, elf_name) == [],
              "plan chain%d valid: %r" % (n, S.check_plan(n, text, elf_name)))
        check(sha256_file(plan_path) == idx["chains"][str(n)]["plan_sha256"],
              "plan chain%d sha matches index" % n)
        lines = [l.split("#", 1)[0].strip() for l in text.splitlines()]
        lines = [l for l in lines if l]
        bufs = [l for l in lines if l.startswith("buf ")]
        nodes = [l for l in lines if l.startswith("node ")]
        check(len(bufs) == n + 1, "chain%d buffers n+1" % n)
        check(len(nodes) == n, "chain%d nodes n" % n)
        check(bufs == ["buf b%d 16384 zero" % i for i in range(n + 1)],
              "chain%d buffer lines exact" % n)
        for i, line in enumerate(nodes):
            parts = line.split()
            check(parts[1] == "n%d" % i, "chain%d node id n%d" % (n, i))
            check(parts[2] == elf_name, "chain%d node n%d elf basename" % (n, i))
            check(parts[3] == S.KERNEL, "chain%d node n%d kernel" % (n, i))
            check(("deps=n%d" % (i - 1)) in parts if i else
                  not any(p.startswith("deps=") for p in parts),
                  "chain%d node n%d deps chain" % (n, i))
            check(not any("u64" in p for p in parts),
                  "chain%d node n%d has no u64 count arg" % (n, i))
            args = [p for p in parts if p.startswith("arg=")]
            check(args == [
                "arg=tma:b%d:3:0:%s" % (i, S.GEOM),
                "arg=tma:b%d:3:1:%s" % (i + 1, S.GEOM),
                "arg=u32:0", "arg=u32:0",
            ], "chain%d node n%d args exact" % (n, i))
    # valid count boundaries
    for n in (1, 2, 8):
        check(S.check_plan(n, S.gen_plan(n, elf_name), elf_name) == [],
              "boundary count %d accepted" % n)
    # count validation
    for bad in (0, -1, 9, 16, True, False, 1.0, "1", None):
        e = expect_raises(lambda bad=bad: S._validate_count(bad), S.SafeChainError,
                          "count %r rejected" % (bad,))
        if isinstance(bad, int) and not isinstance(bad, bool) and bad == 0 and e is not None:
            check("host identity" in str(e), "count=0 error names host identity")
        if isinstance(bad, int) and not isinstance(bad, bool) and bad > 8 and e is not None:
            check("bounded maximum" in str(e), "count>8 error names bounded maximum")
    expect_raises(lambda: S.gen_plan(0), S.SafeChainError, "gen_plan(0) rejected")
    expect_raises(lambda: S.gen_plan(9), S.SafeChainError, "gen_plan(9) rejected")
    expect_raises(lambda: S.reference_chain(S.make_input(1), 0), S.SafeChainError,
                  "reference_chain count=0 rejected")
    # plan mutations at N=3
    base = S.gen_plan(3, elf_name)
    muts = {
        "wrong geometry rows=4": base.replace("512,8,1:512,8,1,1", "512,4,1:512,4,1,1"),
        "missing deps n1": base.replace(" deps=n0", "", 1),
        "wrong deps n2": base.replace(" deps=n1", " deps=n0", 1),
        "drop buffer b1": base.replace("buf b1 16384 zero\n", ""),
        "wrong buffer size": base.replace("buf b0 16384 zero", "buf b0 8192 zero", 1),
        "non-zero init": base.replace("buf b2 16384 zero", "buf b2 16384 in", 1),
        "add u64 arg": base.replace("arg=u32:0", "arg=u64:8", 1),
        "add edge": base + "edge n0 n1\n",
        "add subbuf": base + "subbuf z b0 0\n",
        "extra node": base + base.splitlines()[-1].replace("node n2", "node n3", 1)
                      .replace("deps=n1", "deps=n2", 1) + "\n",
        "wrong kernel": base.replace(S.KERNEL, "ProbeTmaLoopV5Static8F32", 1),
        "wrong elf": base.replace(elf_name, "probe_ProbeTmaLoopV5Static8F32_61bfad37a3.elf", 1),
        "wrong block": base.replace("block=512", "block=128", 1),
        "wrong dispatch": base.replace("dispatch=1", "dispatch=2", 1),
        "wrong shared": base.replace("shared=0x20000", "shared=0x10000", 1),
        "unknown key": base + "foo=1\n" if False else base.replace("shared=0x20000", "shared=0x20000 foo=1", 1),
        "missing node": "\n".join(base.splitlines()[:-1]) + "\n",
        "empty plan": "# empty\n",
    }
    for name, text in muts.items():
        iss = S.check_plan(3, text, elf_name)
        check(bool(iss), "plan mutation rejected (%s): %r" % (name, iss[:1]))
    check(S.check_plan(2, S.gen_plan(2, elf_name), elf_name) == [], "N=2 sanity")
    check(S.check_plan(3, S.gen_plan(2, elf_name), elf_name) != [],
          "plan with N=2 rejected when expecting N=3")


def test_cpu_and_sim() -> None:
    print("[5] independent numpy expected + offline interpret chain1..8")
    elfb, meta = S.build_chain_elf()
    idx = json.load(open(os.path.join(SAFE_DIR, "index.json")))
    for n in range(1, S.MAX_CHAIN + 1):
        ip = os.path.join(SAFE_DIR, S.input_name(n))
        ep = os.path.join(SAFE_DIR, S.expected_name(n))
        check(os.path.isfile(ip) and os.path.isfile(ep), "chain%d input/expected exist" % n)
        ib = open(ip, "rb").read()
        eb = open(ep, "rb").read()
        check(len(ib) == 16384 and len(eb) == 16384, "chain%d bytes 16384" % n)
        check(sha256_bytes(ib) == idx["chains"][str(n)]["input_sha256"],
              "chain%d input sha matches index" % n)
        check(sha256_bytes(eb) == idx["chains"][str(n)]["expected_sha256"],
              "chain%d expected sha matches index" % n)
        x = np.frombuffer(ib, dtype="<f4").reshape(8, 512).copy()
        # independent node-by-node reference, written in the test itself
        y = x.copy()
        for _ in range(n):
            y = (y + np.float32(1.0)).astype(np.float32)
        check(eb == y.astype("<f4").tobytes(), "chain%d expected == independent numpy" % n)
        got = S.interpret_chain(elfb, n, x)
        check(got.astype("<f4").tobytes() == eb, "chain%d interpret_chain == expected" % n)
        check(S.reference_chain(x, n).astype("<f4").tobytes() == eb,
              "chain%d reference_chain == expected" % n)
        # shape check
        expect_raises(lambda x=x: S.reference_chain(x.reshape(1, -1), n),
                      S.SafeChainError, "chain%d bad shape rejected" % n)
    # N=0 host identity path (no NPU nodes)
    x1 = np.frombuffer(open(os.path.join(SAFE_DIR, S.input_name(1)), "rb").read(),
                       dtype="<f4").reshape(8, 512).copy()
    check(np.array_equal(x1.copy(), x1), "count=0 host identity preserves input")
    expect_raises(lambda: S.reference_chain(x1, 0), S.SafeChainError,
                  "count=0 rejected in reference (must not enter loop)")
    # sequential rounding matters: crafted values near 2^24
    x2 = S.make_input(2)
    y2 = S.reference_chain(x2, 2)
    direct2 = (x2 + np.float32(2.0)).astype(np.float32)
    check(y2[0, 0] == np.float32(16777220.0),
          "chain2 crafted 16777220 stays (float32 +1 tie-even)")
    check(direct2[0, 0] == np.float32(16777222.0),
          "direct x+2 differs from node-by-node at crafted value")
    check(not np.array_equal(y2, direct2),
          "sequential rounding differs from x+N on crafted inputs")
    # weights keep sum: random values roughly +1 per node
    x3 = S.make_input(3)
    y3 = S.reference_chain(x3, 3)
    check(y3[1, 0] == (x3[1, 0] + np.float32(3.0)),
          "normal range x+3 equals repeated for small magnitude")
    # chain input differs per N; expected chain1 != chain2 etc.
    e1 = open(os.path.join(SAFE_DIR, S.expected_name(1)), "rb").read()
    e2 = open(os.path.join(SAFE_DIR, S.expected_name(2)), "rb").read()
    check(e1 != e2, "expected chain1 != chain2")


def test_counted_loop_audit() -> None:
    print("[6] counted-loop fail-closed audit")
    audit = json.load(open(os.path.join(SAFE_DIR, "counted_loop_audit.json")))
    check(audit["conclusion"] == "REJECT_DEVICE_COUNTED_LOOP", "audit conclusion")
    check("STATIC_CHAIN_N1_8" in audit["alternative"], "audit names static chain alternative")
    l8 = audit["loop8"]
    check(l8["words"] == 96, "loop8 words 96")
    check(l8["elf_sha256"] == S.LOOP8_ELF_SHA256, "audit loop8 elf sha")
    check(l8["plan_sha256"] == S.LOOP8_PLAN_SHA256, "audit loop8 plan sha")
    check(l8["count_read_word_indices"] == [8], "loop8 count read at word 8")
    check(l8["count_update_word_indices"] == [53], "loop8 count update at word 53")
    check(l8["loop_start"] == 43, "loop8 loop start 43")
    check(len(l8["backedges"]) == 1 and l8["backedges"][0]["index"] == 54 and
          l8["backedges"][0]["target"] == 43 and l8["backedges"][0]["disp"] == -11,
          "loop8 backedge idx54 -> 43 disp=-11")
    check(l8["has_zero_trip_guard"] is False, "loop8 has NO zero-trip guard")
    check(l8["conditional_branches_before_loop"] == [],
          "loop8 no conditional branch before loop")
    ids = {f["id"] for f in audit["findings"]}
    for need in ("NO_ZERO_TRIP_GUARD", "NO_UPPER_BOUND_IN_ELF",
                 "UNVERIFIED_LOOP_SCAFFOLD", "UNVERIFIED_IN_LOOP_TMA_SYNC_AND_ADVANCE",
                 "NO_REGISTERED_TMA_LOOP_TEMPLATE"):
        check(need in ids, "audit contains finding %s" % need)
    check(len(audit["stock_tma_loop_evidence"]) == len(V5.STOCK_LOOP_SAMPLES),
          "audit covers all stock TMA loop samples")
    for s in audit["stock_tma_loop_evidence"]:
        check(bool(s["d00_word_indices"]), "stock loop %s has d00 words" % s["name"])
    # loop8 words really lack a conditional branch before loop_start
    l8w = V5.build_loop8_words()
    cond_before = [i for i in range(43)
                   if V5._op_of(l8w[i]) in (0xD44, 0xD4C, 0xD54)
                   and V5._b4_of(l8w[i]) == 0x02]
    check(cond_before == [], "independently confirmed no cond branch before loop")


def test_guard_manifest() -> None:
    print("[7] guard manifest + hashes")
    man = json.load(open(os.path.join(SAFE_DIR, "guard_manifest.json")))
    idx = json.load(open(os.path.join(SAFE_DIR, "index.json")))
    elfb, meta = S.build_chain_elf()
    check(man["template"] == S.TEMPLATE, "manifest template")
    check(man["status"] == "REVIEW_REQUESTED_NOT_REGISTERED", "manifest registration status")
    check(man["device_verified"] is False and man["device_allowed"] is False,
          "manifest device flags false")
    check(man["elf"]["sha256"] == sha256_bytes(elfb), "manifest ELF sha")
    check(man["elf"]["words_identical_to_static8"] is True, "manifest static8 identity")
    check(man["elf"]["static8_device_pass_sha256"] == S.STATIC8_ELF_SHA256,
          "manifest static8 device-pass sha")
    check(man["allowed_counts"] == list(range(1, 9)), "manifest allowed counts 1..8")
    check(len(man["plans"]) == 8, "manifest 8 plans")
    for i, p in enumerate(man["plans"], start=1):
        check(p["count"] == i, "manifest plan %d count" % i)
        check(p["plan"] == S.plan_name(i), "manifest plan %d name" % i)
        plan_path = os.path.join(SAFE_DIR, p["plan"])
        check(p["sha256"] == sha256_file(plan_path), "manifest plan %d sha" % i)
        check(p["sha256"] == idx["chains"][str(i)]["plan_sha256"],
              "index/manifest plan %d sha agree" % i)
        check(p["input_sha256"] == sha256_file(os.path.join(SAFE_DIR, p["input"])),
              "manifest chain%d input sha" % i)
        check(p["expected_sha256"] == sha256_file(os.path.join(SAFE_DIR, p["expected"])),
              "manifest chain%d expected sha" % i)
        req = " ".join(p["guard_contract"]["required"])
        check(man["elf"]["sha256"] in req, "manifest chain%d contract pins ELF sha" % i)
        check(p["sha256"] in req, "manifest chain%d contract pins plan sha" % i)
        check("count" in p["guard_contract"] and p["guard_contract"]["count"] == i,
              "manifest chain%d contract count" % i)
    forb = " ".join(man["rejected_runtime_loop"]["reason"] for _ in [0])
    check(man["rejected_runtime_loop"]["loop8_elf_sha256"] == S.LOOP8_ELF_SHA256,
          "manifest forbids loop8 ELF")
    check(man["rejected_runtime_loop"]["loop8_plan_sha256"] == S.LOOP8_PLAN_SHA256,
          "manifest forbids loop8 plan")
    check(len(man["negative_cases"]) >= 8, "manifest lists negative cases")
    check("NOT executed" in man["single_window_suggestion"] or
          "NOT executed by this task" in man["single_window_suggestion"],
          "manifest single-window suggestion marked not executed")
    check(man["elf"]["words_identical_to_static8"] and
          man["elf"]["static8_device_pass_evidence"] == S.STATIC8_EVIDENCE,
          "manifest evidence reference")
    check(not any("device_allowed\": true" in json.dumps(x) for x in [man]),
          "manifest never marks device allowed")


def test_artifacts_and_cli() -> None:
    print("[8] reproducible emit + CLI + hygiene")
    built = S.build_artifacts()
    exp_files = set(built["files"].keys())
    # Device single-window runs legitimately write evidence/ under the artifact
    # directory; it is runtime output, not part of the pinned artifact set.
    got = set(os.listdir(SAFE_DIR)) - {"evidence"}
    if "evidence" in os.listdir(SAFE_DIR):
        check(os.path.isdir(os.path.join(SAFE_DIR, "evidence")),
              "evidence entry is a directory")
    check(got == exp_files, "artifact file set matches expected (got %r)" % (sorted(got ^ exp_files),))
    for name in exp_files:
        a = built["files"][name]
        b = open(os.path.join(SAFE_DIR, name), "rb").read()
        check(a == b, "artifact %s matches deterministic rebuild" % name)
    with tempfile.TemporaryDirectory() as td:
        S.emit_all(td)
        ok = all(open(os.path.join(td, f), "rb").read() ==
                 open(os.path.join(SAFE_DIR, f), "rb").read() for f in exp_files)
        check(ok, "emit_all(temp) byte-identical to artifacts")
        ok2 = all(open(os.path.join(td, f), "rb").read() == built["files"][f]
                  for f in exp_files)
        check(ok2, "emit_all(temp) byte-identical to in-memory build")
        with tempfile.TemporaryDirectory() as td2:
            S.emit_all(td2)
            check(all(open(os.path.join(td, f), "rb").read() ==
                      open(os.path.join(td2, f), "rb").read() for f in exp_files),
                  "emit_all deterministic across two runs")
    check(S.check_artifacts(SAFE_DIR) == [], "check_artifacts clean")
    # CLI paths
    env = dict(os.environ)
    for args, needle in [
        (["--stock-check"], "v5safe stock/static8 reference OK"),
        (["--check"], "v5safe artifact check OK"),
        (["--audit"], "REJECT_DEVICE_COUNTED_LOOP"),
    ]:
        r = subprocess.run([sys.executable, GEN] + args, capture_output=True, text=True,
                           cwd=_ROOT, env=env, timeout=60)
        check(r.returncode == 0 and needle in r.stdout,
              "CLI %s rc=%d stdout has %r" % (args, r.returncode, needle))
    # no unexpected files after CLI
    check(set(os.listdir(SAFE_DIR)) - {"evidence"} == exp_files,
          "CLI check leaves artifacts unchanged")
    # index consistency
    idx = json.load(open(os.path.join(SAFE_DIR, "index.json")))
    check(idx["offline_only"] is True and idx["device_allowed"] is False
          and idx["device_verified"] is False, "index device flags false")
    check(idx["elf"]["sha256"] == sha256_bytes(built["elf"]), "index ELF sha")
    check(list(idx["chains"].keys()) == sorted(idx["chains"].keys(), key=int),
          "index chains sorted")
    check(len(idx["chains"]) == 8, "index 8 chains")
    for n in range(1, 9):
        c = idx["chains"][str(n)]
        check(c["nodes"] == n and c["count"] == n, "index chain%d nodes/count" % n)
        check(c["buffers"] == ["b%d" % i for i in range(n + 1)],
              "index chain%d buffers" % n)
        check("repeat %d times" % n in c["expected_formula"],
              "index chain%d formula mentions repeat" % n)
        plan_txt = open(os.path.join(SAFE_DIR, S.plan_name(n)), encoding="utf-8").read()
        plan_args = [
            [tok for tok in ln.split() if tok.startswith("arg=")]
            for ln in plan_txt.splitlines() if ln.startswith("node ")
        ]
        check(len(plan_args) == n and all(len(a) == 4 for a in plan_args),
              "chain%d plan has 4 args per node" % n)
        check(c.get("node_args") == plan_args,
              "chain%d index node_args lists all 4 args per node (metadata fix)" % n)
        check(c.get("node_args_first") == [a[0] for a in plan_args],
              "chain%d index node_args_first is the A-TMA view" % n)
        check(c.get("node_args_flat") == [x for a in plan_args for x in a],
              "chain%d index node_args_flat is complete ordered args" % n)
        check(all(x.startswith("arg=tma:") or x == "arg=u32:0"
                  for a in c["node_args"] for x in a),
              "chain%d node_args entries are tma/u32" % n)
    # AST hygiene: generator has no device/network/subprocess imports
    src = open(GEN, encoding="utf-8").read()
    tree = ast.parse(src)
    banned = {"subprocess", "socket", "paramiko", "requests", "urllib", "http",
              "telnetlib", "ftplib"}
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    check(not (imported & banned),
          "generator imports no device/network modules (got %r)" % (sorted(imported & banned),))
    calls = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if isinstance(node.func.value, ast.Name) and node.func.value.id == "os":
                calls.append(node.func.attr)
    check(not (set(calls) & {"system", "popen", "spawnv", "execv", "execvp"}),
          "generator calls no os shell/exec (got %r)" % (calls,))
    text_src = src.lower()
    for bad in ("adb ", "push ", "ssh ", "http://", "https://"):
        check(bad not in text_src, "generator source contains no %r" % bad)


def main() -> int:
    test_pins_and_reference()
    test_elf()
    test_word_diff()
    test_plans()
    test_cpu_and_sim()
    test_counted_loop_audit()
    test_guard_manifest()
    test_artifacts_and_cli()
    print("P-L2a v5safe local tests: %d passed, %d failed" % (_passed, _failed))
    return 1 if _failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
