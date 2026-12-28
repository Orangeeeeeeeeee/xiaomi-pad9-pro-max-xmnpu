#!/usr/bin/env python3
"""Tests: xmnpu_kgraph_bundle 统一 runtime bundle 导出 + xmnpu_compile 集成."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PY = sys.executable
COMPILE = os.path.join(HERE, "xmnpu_compile.py")
BUNDLE = os.path.join(HERE, "xmnpu_kgraph_bundle.py")
MNIST = os.path.join(ROOT, "models", "prepared", "mnist.onnx")
sys.path.insert(0, HERE)

from xmnpu_ir import XmnpuError  # noqa: E402
import xmnpu_compile as XC  # noqa: E402
import xmnpu_kgraph_bundle as KB  # noqa: E402

PASS = 0
FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"PASS  {name}")
    else:
        FAIL += 1
        print(f"FAIL  {name}  {detail}")


def sha256_file(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def plan_bufs(plan):
    out = {}
    for ln in plan.splitlines():
        t = ln.split()
        if t and t[0] == "buf":
            out[t[1]] = (int(t[2]), t[3] if len(t) > 3 else "zero")
    return out


def fake_result(plan, bufs=None, io_layout=None, legacy_ir=None):
    return {
        "model": "synthetic.onnx", "status": "ok", "precision": "f16",
        "compiled": {"plan": plan, "bufs": bufs or {}},
        "io_layout": io_layout, "legacy_ir": legacy_ir, "report": {},
    }


def main():
    tmp = tempfile.mkdtemp(prefix="xmnpu_bundle_test_")
    print("tmp:", tmp)

    # 1) parse_plan
    p = "buf a 16 in\nnode n0 x.elf K arg=1 buf b 8 zero\nbuf c 32 zero # c\n"
    pp = KB.parse_plan(p)
    check("parse_count", len(pp["buffers"]) == 2 and len(pp["nodes"]) == 1, str(pp)[:200])
    check("parse_buf_fields", pp["buffers"]["a"] == {"size": 16, "init": "in", "line": 1}
          and pp["buffers"]["c"]["init"] == "zero")
    check("parse_node", pp["nodes"][0]["id"] == "n0" and pp["nodes"][0]["elf"] == "x.elf"
          and pp["nodes"][0]["kernel"] == "K")
    bad = KB.parse_plan("buf a xx in\nbuf b -1 in\nnode n1\n")
    check("parse_errors", len(bad["errors"]) == 3, str(bad["errors"]))
    check("elf_tokens_nodes", KB.plan_elf_tokens(p) == ["x.elf"])
    check("elf_tokens_fallback", KB.plan_elf_tokens("b.elf\nc.elf\n") == ["b.elf", "c.elf"])
    check("safe_elf_token_ok", KB._safe_elf_token("sub/x-1.elf") == "sub/x-1.elf")
    for tok in ("../evil.elf", "/abs/evil.elf", "a/../b.elf", "bad space.elf"):
        try:
            KB._safe_elf_token(tok)
            check(f"safe_elf_reject_{tok}", False)
        except XmnpuError as exc:
            check(f"safe_elf_reject_{tok}", exc.code == "E_BUNDLE")

    # 2) synthetic: const padding, outputs, no io_layout (P0-style raw)
    plan_p0 = ("buf x 16 in\nbuf c 32 in\nbuf y 16 zero\n"
               "node n0 convSplitHW.elf convSplitHW arg=x arg=y\n")
    res = fake_result(plan_p0, bufs={"x": {"size": 16, "init": "in"},
                                     "c": {"size": 32, "init": "hex:0011"}},
                      legacy_ir={"inputs": [{"name": "x", "init": "in", "bytes": 16}],
                                 "outputs": ["y"]})
    out = os.path.join(tmp, "b_p0")
    man = KB.export_runtime_bundle(res, out, preflight=False, strict=True)
    check("p0_ok", man["ok"] and not man["issues"] and man["unbound_in_buffers"] == [],
          str(man["issues"]))
    check("p0_no_io_layout", man["io_layout_present"] is False
          and not os.path.exists(os.path.join(out, "io_layout.json")))
    cb = os.path.join(out, "consts", "c.bin")
    check("const_padded", os.path.isfile(cb) and os.path.getsize(cb) == 32
          and open(cb, "rb").read() == b"\x00\x11" + b"\x00" * 30)
    c0 = man["consts"][0]
    check("const_meta", c0["name"] == "c" and c0["payload_bytes"] == 2
          and c0["buffer_size"] == 32 and c0["padded_bytes"] == 32
          and c0["sha256"] == hashlib.sha256(b"\x00\x11" + b"\x00" * 30).hexdigest())
    check("p0_io_raw", man["inputs"][0]["name"] == "x" and man["inputs"][0]["dtype"] == "raw"
          and man["outputs"][0]["name"] == "y"
          and man["inputs"][0]["file"] == "inputs/x.bin")
    check("p0_elf", os.path.isfile(os.path.join(out, "elfs", "convSplitHW.elf"))
          and len(man["elfs"]["resolved"]) == 1 and not man["elfs"]["missing"])
    check("p0_plan_exact", open(os.path.join(out, "plan.xkg")).read() == plan_p0
          and man["plan"]["sha256"] == hashlib.sha256(plan_p0.encode()).hexdigest())
    check("p0_runner_args", man["runner_args_consts"] == ["--in-file", "c:consts/c.bin"])

    # 3) unbound in-buffer (non-input, no compiled hex) -> fail-closed
    plan_un = ("buf x 16 in\nbuf stray 8 in\nbuf y 16 zero\n"
               "node n0 convSplitHW.elf K arg=x arg=y\n")
    io = {"inputs": {"x": {"buffer": "x", "dtype": "f16", "logical_shape": [8],
                           "physical_shape": [8]}},
          "outputs": {"y": {"buffer": "y", "dtype": "f16", "logical_shape": [8],
                            "physical_shape": [8]}}}
    res_u = fake_result(plan_un, bufs={"x": {"size": 16, "init": "in"}}, io_layout=io)
    out_u = os.path.join(tmp, "b_unbound")
    try:
        KB.export_runtime_bundle(res_u, out_u, preflight=False, strict=True)
        check("unbound_raises", False)
    except XmnpuError as exc:
        check("unbound_raises", exc.code == "E_BUNDLE" and "stray" in exc.message,
              exc.message)
        check("unbound_manifest_written", isinstance(getattr(exc, "bundle_manifest", None), dict))
    man_u = json.load(open(os.path.join(out_u, "manifest.json")))
    check("unbound_manifest_fields", man_u["ok"] is False
          and man_u["unbound_in_buffers"] == ["stray"]
          and any("stray" in s for s in man_u["issues"]))
    man_u2 = KB.export_runtime_bundle(res_u, os.path.join(tmp, "b_unbound2"),
                                      preflight=False, strict=False)
    check("unbound_nonstrict_returns", man_u2["ok"] is False
          and man_u2["unbound_in_buffers"] == ["stray"])

    # 4) hex longer than plan buffer -> unbound + message
    res_long = fake_result(plan_p0, bufs={"x": {"size": 16, "init": "in"},
                                          "c": {"size": 32, "init": "hex:" + "00" * 33}},
                           legacy_ir={"inputs": [{"name": "x", "init": "in", "bytes": 16}],
                                      "outputs": ["y"]})
    try:
        KB.export_runtime_bundle(res_long, os.path.join(tmp, "b_long"), preflight=False)
        check("long_hex_raises", False)
    except XmnpuError as exc:
        check("long_hex_raises", exc.code == "E_BUNDLE" and "exceeds plan buffer" in exc.message,
              exc.message)

    # 5) missing ELF and unsafe ELF token
    plan_me = ("buf x 16 in\nbuf y 16 zero\nnode n0 no_such_elf_xyz.elf K arg=x arg=y\n")
    res_me = fake_result(plan_me, io_layout={"inputs": {
        "x": {"buffer": "x", "dtype": "f16", "logical_shape": [8], "physical_shape": [8]}},
        "outputs": {"y": {"buffer": "y", "dtype": "f16", "logical_shape": [8],
                          "physical_shape": [8]}}})
    try:
        KB.export_runtime_bundle(res_me, os.path.join(tmp, "b_miss"), preflight=False)
        check("missing_elf_raises", False)
    except XmnpuError as exc:
        check("missing_elf_raises", exc.code == "E_BUNDLE"
              and "missing ELF" in exc.message, exc.message)
        mm = exc.bundle_manifest
        check("missing_elf_manifest", mm["ok"] is False
              and mm["elfs"]["missing"][0]["token"] == "no_such_elf_xyz.elf")
    plan_ue = ("buf x 16 in\nbuf y 16 zero\nnode n0 ../evil.elf K arg=x arg=y\n")
    try:
        KB.export_runtime_bundle(fake_result(plan_ue, io_layout={"inputs": {
            "x": {"buffer": "x", "dtype": "f16", "logical_shape": [8], "physical_shape": [8]}},
            "outputs": {"y": {"buffer": "y", "dtype": "f16", "logical_shape": [8],
                              "physical_shape": [8]}}}),
            os.path.join(tmp, "b_unsafe"), preflight=False)
        check("unsafe_elf_raises", False)
    except XmnpuError as exc:
        check("unsafe_elf_raises", exc.code == "E_BUNDLE", exc.message)

    # 6) bad result / bad plan
    try:
        KB.export_runtime_bundle({"status": "lowering_unsupported", "compiled": None},
                                 os.path.join(tmp, "b_bad"))
        check("bad_status_raises", False)
    except XmnpuError as exc:
        check("bad_status_raises", exc.code == "E_BUNDLE" and "status" in exc.message)
    try:
        KB.export_runtime_bundle({"status": "ok", "compiled": {"plan": "buf a bad in\n"}},
                                 os.path.join(tmp, "b_badplan"), preflight=False)
        check("bad_plan_raises", False)
    except XmnpuError as exc:
        check("bad_plan_raises", exc.code == "E_BUNDLE" and "parse errors" in exc.message)

    # 7) io_layout buffer missing / buffer too small
    io_bad = {"inputs": {"z": {"buffer": "zz", "dtype": "f16", "logical_shape": [8],
                               "physical_shape": [8]}}, "outputs": {}}
    try:
        KB.export_runtime_bundle(fake_result(plan_p0, io_layout=io_bad,
                                             bufs={"x": {"size": 16, "init": "in"},
                                                   "c": {"size": 32, "init": "hex:00"}}),
                                 os.path.join(tmp, "b_missbuf"), preflight=False)
        check("io_missing_buffer_raises", False)
    except XmnpuError as exc:
        check("io_missing_buffer_raises", exc.code == "E_BUNDLE" and "missing from plan" in exc.message,
              exc.message)
    io_small = {"inputs": {"x": {"buffer": "x", "dtype": "f16", "logical_shape": [1, 1, 4, 4],
                                 "physical_shape": [1, 4, 4, 16]}}, "outputs": {}}
    try:
        KB.export_runtime_bundle(fake_result(plan_p0, io_layout=io_small,
                                             bufs={"x": {"size": 16, "init": "in"},
                                                   "c": {"size": 32, "init": "hex:00"}}),
                                 os.path.join(tmp, "b_smallbuf"), preflight=False)
        check("io_payload_too_big_raises", False)
    except XmnpuError as exc:
        check("io_payload_too_big_raises", exc.code == "E_BUNDLE" and "payload" in exc.message,
              exc.message)

    # 8-12) need the real compiled mnist fixture.  Sections 1-7 above are the
    # independent host checks; do not fake PASS for the fixture-bound sections
    # and do not fail the environment when the fixture is simply absent (e.g.
    # running inside a git worktree that has no models/ assets).
    if not os.path.isfile(MNIST):
        print("SKIP  sections 8-12: missing mnist fixture models/prepared/mnist.onnx")
        print("SKIP  reason: fixture not present in this worktree; "
              "sections 1-7 result is independent of the model")
        print("\nSUMMARY %d passed, %d failed, SKIPPED sections 8-12 (missing mnist fixture)"
              % (PASS, FAIL))
        return 0 if FAIL == 0 else 1

    # 8) real mnist: export_runtime_bundle + guard preflight
    r = XC.compile_model(MNIST, precision="f16", lowering="p1")
    out_m = os.path.join(tmp, "b_mnist")
    man_m = KB.export_runtime_bundle(r, out_m, preflight=True, strict=True)
    plan_m = open(os.path.join(out_m, "plan.xkg")).read()
    pbufs = plan_bufs(plan_m)
    in_bufs = {e["buffer"] for e in man_m["inputs"]}
    noninput_in = {n for n, (sz, init) in pbufs.items() if init == "in" and n not in in_bufs}
    check("mnist_ok", man_m["ok"] and man_m["issues"] == [] and man_m["unbound_in_buffers"] == [],
          str(man_m["issues"]))
    check("mnist_io_layout", man_m["io_layout_present"]
          and os.path.isfile(os.path.join(out_m, "io_layout.json"))
          and man_m["inputs"][0]["logical_layout"] == "NCHW"
          and man_m["inputs"][0]["physical_layout"] == "NHWC"
          and man_m["outputs"][0]["name"] == "Plus214_Output_0")
    check("mnist_consts_cover_noninput_in",
          {c["name"] for c in man_m["consts"]} == noninput_in and len(noninput_in) == 11,
          f"consts={len(man_m['consts'])} noninput_in={len(noninput_in)}")
    all_const_ok = True
    for c in man_m["consts"]:
        fp = os.path.join(out_m, c["file"])
        if not os.path.isfile(fp) or os.path.getsize(fp) != pbufs[c["name"]][0] \
                or sha256_file(fp) != c["sha256"]:
            all_const_ok = False
    check("mnist_consts_sizes_sha", all_const_ok)
    check("mnist_elfs_present", all(os.path.isfile(os.path.join(out_m, "elfs", e["file"]))
                                    and os.path.getsize(os.path.join(out_m, "elfs", e["file"])) == e["bytes"]
                                    for e in man_m["elfs"]["resolved"])
          and len(man_m["elfs"]["resolved"]) == 5 and man_m["elfs"]["missing"] == [])
    gd = man_m["guard"]
    check("mnist_guard_ok", gd["ran"] and gd["ok"] and gd["strict"] and gd["allow_waiver"]
          and gd["errors_total"] == 0 and gd["warnings_total"] == 0
          and gd["missing_count"] == 0 and gd["full_report"] == "preflight.json",
          str({k: gd.get(k) for k in ("ran", "ok", "strict", "allow_waiver", "counts")}))
    check("mnist_preflight_json", os.path.isfile(os.path.join(out_m, "preflight.json")))
    check("mnist_io_size_math", man_m["inputs"][0]["payload_bytes"] == 1 * 28 * 28 * 16 * 2
          and man_m["outputs"][0]["payload_bytes"] == 32
          and man_m["inputs"][0]["buffer_size"] == pbufs["in_Input3"][0])
    check("mnist_no_extra_in", man_m["consts"] and len(man_m["runner_args_consts"]) == 2 * len(man_m["consts"]))

    # 9) compile_model(bundle_dir=...) integration + report
    out_c = os.path.join(tmp, "c_mnist")
    bdir = os.path.join(tmp, "b2_mnist")
    res2 = XC.compile_model(MNIST, precision="f16", out_dir=out_c, bundle_dir=bdir)
    check("compile_bundle_result", res2.status == "ok" and res2.bundle_ok
          and isinstance(res2.runtime_bundle, dict) and res2.bundle_dir == os.path.abspath(bdir)
          and os.path.isfile(os.path.join(bdir, "manifest.json"))
          and os.path.isfile(os.path.join(out_c, "plan.xkg")))
    brep = res2.report.get("bundle", {})
    check("compile_bundle_report", brep.get("ok") is True and brep.get("dir") == os.path.abspath(bdir)
          and brep.get("guard", {}).get("ok") is True and brep.get("consts") == 11
          and brep.get("elfs") == 5 and brep.get("inputs") == 1 and brep.get("outputs") == 1)
    check("compile_bundle_plan_same", open(os.path.join(bdir, "plan.xkg")).read() == plan_m)

    # 10) compile_model bundle failure on incomplete artifacts (strict E_BUNDLE)
    bad_res = XC.CompileResult(
        model="x.onnx", status="ok",
        graph=r.graph, precision="f16", legacy_ir=r.legacy_ir, io_layout=r.io_layout,
        compiled={"plan": "buf x 16 in\nbuf y 16 zero\nnode n0 missing_zz.elf K arg=x arg=y\n",
                  "bufs": {"x": {"size": 16, "init": "in"}}},
    )
    try:
        KB.export_runtime_bundle(bad_res, os.path.join(tmp, "b_inc"), preflight=False)
        check("incomplete_strict_raises", False)
    except XmnpuError as exc:
        check("incomplete_strict_raises", exc.code == "E_BUNDLE")

    # 11) CLI: --bundle-only / --bundle-dir / errors
    def run(args, timeout=120):
        return subprocess.run([PY, COMPILE] + args, capture_output=True, text=True,
                              timeout=timeout)

    bcli = os.path.join(tmp, "b_cli")
    rc = run([MNIST, "--precision", "f16", "--bundle-only", "--bundle-dir", bcli])
    man_cli = None
    try:
        man_cli = json.load(open(os.path.join(bcli, "manifest.json")))
    except Exception:
        pass
    check("cli_bundle_rc", rc.returncode == 0, f"rc={rc.returncode} err={rc.stderr[:300]}")
    check("cli_bundle_stdout", "bundle : ok=True" in rc.stdout and "bundle_ok" not in rc.stderr,
          rc.stdout[-300:])
    check("cli_bundle_manifest", bool(man_cli) and man_cli["ok"] and man_cli["guard"]["ok"])
    check("cli_bundle_only_no_out", not os.path.exists(os.path.join(ROOT, "ir_v2.json")))
    rc2 = run([MNIST, "--precision", "f16", "--bundle-only"])
    check("cli_bundle_only_needs_dir", rc2.returncode == 2 and "E_BUNDLE" in rc2.stderr,
          f"rc={rc2.returncode} err={rc2.stderr[:200]}")
    rc3 = run([MNIST, "--precision", "f16", "--analyze-only", "--bundle-dir",
               os.path.join(tmp, "b_an")])
    check("cli_analyze_bundle_err", rc3.returncode == 2 and "E_BUNDLE" in rc3.stderr,
          f"rc={rc3.returncode} err={rc3.stderr[:200]}")
    rc4 = run([MNIST, "--precision", "f16", "--bundle-only", "--bundle-dir",
               os.path.join(tmp, "b_np"), "--no-bundle-preflight"])
    man_np = json.load(open(os.path.join(tmp, "b_np", "manifest.json")))
    check("cli_no_preflight", rc4.returncode == 0 and man_np["ok"]
          and man_np["guard"]["ran"] is False
          and not os.path.exists(os.path.join(tmp, "b_np", "preflight.json")),
          f"rc={rc4.returncode} guard={man_np['guard']}")
    # bundle module CLI
    bcli2 = os.path.join(tmp, "b_modcli")
    rc5 = subprocess.run([PY, BUNDLE, MNIST, "--out", bcli2, "--precision", "f16", "--json"],
                         capture_output=True, text=True, timeout=120)
    check("module_cli", rc5.returncode == 0 and '"ok": true' in rc5.stdout
          and os.path.isfile(os.path.join(bcli2, "manifest.json")),
          f"rc={rc5.returncode} err={rc5.stderr[:200]}")

    # 12) symlink/dir reset safety check: out_dir untouched files stay
    keep = os.path.join(tmp, "b_mnist", "keep.txt")
    open(keep, "w").write("keep")
    KB.export_runtime_bundle(r, os.path.join(tmp, "b_mnist"), preflight=False)
    check("bundle_preserves_outer_files", os.path.isfile(keep))

    print(f"\nSUMMARY {PASS} passed, {FAIL} failed")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
