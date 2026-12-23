#!/usr/bin/env python3
"""Local structure/simulation/plan tests for P-L2a v4 TMA loop probes.

No device access.  All four v4 probes are now frozen by DEVICE_FAILED records
(cleanup2: runner rc=8 / StreamSync=14; static2: runner rc=0 but wrong output;
geom8/sync0: retired with the shared setup/sync skeleton).  xmnpu_guard.py
therefore rejects every v4 ELF and plan fail-closed even under --lax
(ELF_DEVICE_FAIL_RECORDED / PLAN_PL1_DEVICE_FAILED).  These tests keep the
offline static checks green and assert that the guard freeze stays in force.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import struct
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import xmnpu_p2_tmaloop_v4 as V  # noqa: E402
import xmnpu_elf as E  # noqa: E402

V4_DIR = os.path.join(ROOT, V.V4_DIR_DEFAULT)
PASS = 0
FAIL = 0


def check(cond, msg):
    global PASS, FAIL
    if cond:
        PASS += 1
    else:
        FAIL += 1
        print("  FAIL:", msg)


def section(name):
    print("[%s]" % name)


def words(variant):
    return V.build_words(variant)


def expect_issues(name, ws, variant, needle):
    iss = V.check_words(ws, variant)
    check(bool(iss) and any(needle in x for x in iss),
          "%s should fail with %r, got %r" % (name, needle, iss))


def main():
    # 1) structure and lengths
    section("structure")
    for v in ("cleanup2", "static2", "geom8", "sync0"):
        w = words(v)
        check(len(w) == 96, "%s length 96, got %d" % (v, len(w)))
        check(V.check_words(w, v) == [], "%s check_words clean" % v)
        check(w[34] == V.D4C06_WORD, "%s start marker @34" % v)
        check(w[:8] == list(V.UNARY_PROLOGUE_WORDS), "%s stock unary prologue" % v)
        check(w[8] == V.COUNT_READ_WORD, "%s count read word" % v)
        check(w[9:34] == list(V.A_SETUP_WORDS), "%s stock A setup exact" % v)
        check(w.count(V.D4C06_WORD) == 2, "%s exactly 2 d4c/06 markers" % v)
    # targeted differences between variants
    base = words("cleanup2")
    check(words("static2")[43:57] == base[43:50] + base[43:50],
          "static2 = two unrolled copies of cleanup2 row")
    check(base[43:54] != words("sync0")[43:54], "sync0 differs in loop sync low")
    check(0xD600040100000000 in words("sync0"), "sync0 uses low=0 wait")
    check(0xD600040100007000 in base, "cleanup2 uses low=0x7000 wait")
    check(base[34:] == words("geom8")[34:96], "geom8 words identical to cleanup2 (geometry metadata only)")
    check(words("geom8") == base, "geom8 kernel words identical")
    # cleanup2 differs from v3a only by added cleanup prefix+d44
    check(words("cleanup2")[57:61] ==
          list(V.UNARY_CLEANUP_PREFIX_WORDS) + [0xD44F7F0200000018],
          "cleanup2 inserts stock cleanup weight words + d44 target C cleanup")

    # 2) negative mutations
    section("negative mutations")
    w = copy.deepcopy(base)
    w[34] = 0  # break marker
    expect_issues("marker missing", w, "cleanup2", "start marker")
    w = copy.deepcopy(base)
    w[54] = 0  # sync7 position
    expect_issues("sync7 broken", w, "cleanup2", "sync7")
    w = copy.deepcopy(base)
    w[57] = V.A.nop()  # cleanup prefix first word
    expect_issues("cleanup prefix broken", w, "cleanup2", "cleanup prefix")
    w = copy.deepcopy(base)
    w[60] = 0xD44F7F0200000017  # d44 disp 23 (should 24)
    expect_issues("d44 cleanup target off by one", w, "cleanup2", "d44 displacement")
    w = copy.deepcopy(base)
    w[53] = 0xD4CFAF0200000015  # d4c disp -11? low 0x15 -> -11 relative? ensure wrong
    expect_issues("backedge wrong disp", w, "cleanup2", "back-edge displacement")
    w = copy.deepcopy(base)
    w[84] = 0  # C cleanup last
    expect_issues("C cleanup broken", w, "cleanup2", "C cleanup")
    w = copy.deepcopy(base)
    w[85] = V.A.nop()  # EXIT missing
    expect_issues("EXIT missing", w, "cleanup2", "EXIT")
    w = copy.deepcopy(base)
    w[95] = 0  # pad not NOP
    expect_issues("NOP pad broken", w, "cleanup2", "NOP pad")
    w = copy.deepcopy(base)
    w[50] = V.A.nop()  # s12 reset missing
    expect_issues("s12 reset missing", w, "cleanup2", "s12 reset")
    w = copy.deepcopy(base)
    w[52] = V.A.nop()  # count step missing
    expect_issues("count update missing", w, "cleanup2", "count update")
    # sync0 words must not validate as cleanup2 (sync differs)
    expect_issues("sync0 words vs cleanup2 check", words("sync0"), "cleanup2",
                  "loop body row")
    # static2 has no backedge/d4c at 53; breaking its row add
    w = copy.deepcopy(words("static2"))
    w[45] = V.A.nop()
    expect_issues("static loop add broken", w, "static2", "static2 body")
    # invalid variant/width
    try:
        V.build_words("nope")
        check(False, "unknown variant should raise")
    except V.TmaLoopV4Error:
        check(True, "unknown variant raises")
    try:
        V.build_words("cleanup2", width=256)
        check(False, "width != 512 should raise")
    except V.TmaLoopV4Error:
        check(True, "width 256 raises")

    # 3) ELF parse / interpret / simulation
    section("elf+simulate")
    for v in ("cleanup2", "static2", "geom8", "sync0"):
        elfb, meta = V.build_elf(v)
        m = E.MidaElf.parse(elfb)
        check(len(m.kernels) == 1 and m.kernels[0].name == meta["kernel"],
              "%s ELF kernel name" % v)
        check(len(m.kernels[0].text) == 96 * 8, "%s text 768B" % v)
        check(meta["sha256"] == hashlib.sha256(elfb).hexdigest(), "%s sha formula" % v)
        check(meta["text_bytes"] == 768, "%s meta text_bytes 768" % v)
        # Root-cause fix: .k_abi declares dsmem=128 KiB (units) and the ELF .bss
        # must actually reserve 0x20000 bytes (stock DemoAdd/unary layout), not
        # the 128-byte BSS written by frozen v1/v2a/v3a.
        check(meta["abi_dsmem_units"] == 128 and meta["dsmem_bss_bytes"] == 131072,
              "%s dsmem meta 128 KiB" % v)
        abi_res = struct.unpack("<I", m.kernels[0].abi[:4])[0]
        check(((abi_res >> 17) & 0x7FF) == 128, "%s k_abi dsmem field 128 units" % v)
        # build_elf(v) above is not written; use temp check via ELF bytes
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".elf") as tf:
            tf.write(elfb)
            tf.flush()
            r = subprocess.run(["readelf", "-lW", tf.name], capture_output=True,
                               text=True, timeout=30)
        check(r.returncode == 0 and "0x020000 RW" in r.stdout,
              "%s .bss memsz 0x20000 in program headers" % v)
        x = V.make_input(v)
        exp = V.simulate(x, meta["count"])
        check(x.shape == (meta["count"], 512) and x.dtype == np.float32,
              "%s input shape/dtype" % v)
        check(np.array_equal(exp, (x + np.float32(1.0)).astype(np.float32)),
              "%s expected = x + 1.0 bitwise" % v)
        yi, iw = V.interpret_elf(elfb, v, x)
        check(np.array_equal(yi, exp), "%s interpret matches expected" % v)
        check(iw == words(v), "%s parsed words exact" % v)
        # row mapping: not a transposed/permuted broadcast
        if meta["count"] > 1:
            check(not np.array_equal(exp[0], exp[1]), "%s rows distinct" % v)
        # wrong variant name / shape
        other = "static2" if v != "static2" else "cleanup2"
        try:
            V.interpret_elf(elfb, other, x)
            check(False, "%s wrong-variant interpret should raise" % v)
        except V.TmaLoopV4Error:
            check(True, "%s wrong-variant interpret raises" % v)
        try:
            V.simulate(x[0], meta["count"])
            check(False, "%s bad shape should raise" % v)
        except V.TmaLoopV4Error:
            check(True, "%s bad shape raises" % v)

    # 4) plans
    section("plans")
    for v in ("cleanup2", "static2", "geom8", "sync0"):
        elfb, meta = V.build_elf(v)
        plan = V.gen_plan(v, meta["elf_name"])
        check("arg=u64:%d" % meta["count"] in plan, "%s count arg" % v)
        check("node n0 " + meta["elf_name"] + " " + meta["kernel"] in plan,
              "%s node line" % v)
        check("arg=tma:a:3:0:512,%d,1:512,%d,1,1:512,%d,1,1" %
              ((meta["count"],) * 3) in plan, "%s A TMA geometry" % v)
        check("arg=tma:c:3:1:512,%d,1:512,%d,1,1:512,%d,1,1" %
              ((meta["count"],) * 3) in plan, "%s C TMA geometry" % v)
        check("block=512 dispatch=1 traversal=0 shared=0x20000" in plan,
              "%s launch params" % v)
        nbytes = meta["count"] * 512 * 4
        check("buf a %d zero" % nbytes in plan and "buf c %d zero" % nbytes in plan,
              "%s buffer bytes" % v)
        check(meta["plan_sha256"] == hashlib.sha256(plan.encode()).hexdigest(),
              "%s plan sha" % v)
        check("device_verified=false" in plan, "%s plan marks device unverified" % v)
        check(meta["dsmem_bss_bytes"] == 131072 and meta["abi_dsmem_units"] == 128,
              "%s plan/meta dsmem mismatch" % v)

    # 5) emitted artifacts on disk (if present) must equal generator output
    section("emitted artifacts")
    idx_path = os.path.join(V4_DIR, "index.json")
    if os.path.exists(idx_path):
        with open(idx_path) as fh:
            idx = json.load(fh)
        for v in ("cleanup2", "static2", "geom8", "sync0"):
            elfb, meta = V.build_elf(v)
            with open(os.path.join(V4_DIR, meta["elf_name"]), "rb") as fh:
                disk_elf = fh.read()
            check(disk_elf == elfb, "%s emitted ELF exact" % v)
            check(idx[v]["sha256"] == meta["sha256"], "%s index sha" % v)
            check(idx[v]["device_verified"] is False, "%s index device_verified false" % v)
            with open(os.path.join(V4_DIR, idx[v]["plan_name"]), "rb") as fh:
                disk_plan = fh.read()
            check(hashlib.sha256(disk_plan).hexdigest() == idx[v]["plan_sha256"],
                  "%s emitted plan sha" % v)
            with open(os.path.join(V4_DIR, "meta_%s.json" % v)) as fh:
                meta_disk = json.load(fh)
            check(meta_disk["sha256"] == meta["sha256"], "%s meta sha" % v)
            # Fail-closed guard freeze: v4 cleanup2/static2 failed on device and
            # geom8/sync0 were retired with the same shared skeleton.  Guard
            # must reject all four ELF/plan digests even under --lax:
            #   ELF  -> ELF_DEVICE_FAIL_RECORDED (rc!=0)
            #   plan -> PLAN_PL1_DEVICE_FAILED   (rc!=0)
            # This is expected and must not be bypassed by weakening the test.
            g = subprocess.run(
                [sys.executable, os.path.join(HERE, "xmnpu_guard.py"),
                 "elf", "--lax", os.path.join(V4_DIR, meta["elf_name"])],
                capture_output=True, text=True, timeout=60)
            gout = g.stdout + g.stderr
            check(g.returncode != 0 and "ELF_DEVICE_FAIL_RECORDED" in gout,
                  "%s guard elf fail-closed (DEVICE_FAILED): rc=%s %s"
                  % (v, g.returncode, gout[-200:]))
            g = subprocess.run(
                [sys.executable, os.path.join(HERE, "xmnpu_guard.py"),
                 "plan", "--lax", os.path.join(V4_DIR, idx[v]["plan_name"])],
                capture_output=True, text=True, timeout=60)
            gout = g.stdout + g.stderr
            check(g.returncode != 0 and "PLAN_PL1_DEVICE_FAILED" in gout,
                  "%s guard plan fail-closed (DEVICE_FAILED): rc=%s %s"
                  % (v, g.returncode, gout[-200:]))

        # Recorded device-failure evidence stays frozen (no retry / no PASS).
        ev_dir = os.path.join(V4_DIR, "evidence")
        ev_result = os.path.join(ev_dir, "result.json")
        if os.path.exists(ev_result):
            with open(ev_result) as fh:
                res = json.load(fh)
            check(res.get("ok") is False, "evidence result ok=false (frozen FAIL)")
            check(res.get("failed_at") in ("cleanup2", "static2"),
                  "evidence records failed variant")
            check("output != expected" in str(res.get("error", "")),
                  "evidence records static2 wrong-output failure")
        c2_runner = os.path.join(ev_dir, "cleanup2_runner.txt")
        if os.path.exists(c2_runner):
            with open(c2_runner) as fh:
                c2log = fh.read()
            check("RUNNER_RC=8" in c2log and "StreamSync=14" in c2log,
                  "cleanup2 evidence retains runner rc=8/StreamSync=14")
        s2_out = os.path.join(ev_dir, "static2_out.bin")
        if os.path.exists(s2_out):
            with open(s2_out, "rb") as fh:
                got = fh.read()
            with open(os.path.join(V4_DIR, "v4_static2.expected.bin"), "rb") as fh:
                want = fh.read()
            check(got != want, "static2 evidence output != expected (device FAIL)")
    else:
        print("  (skipped: artifacts not emitted)")

    print("\nP-L2a v4 local tests: %d passed, %d failed" % (PASS, FAIL))
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
