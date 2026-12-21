#!/usr/bin/env python3
"""Local tests for task-74 Phase 1 fixed vector pointwise f32 kernels.

Covers:
  * deterministic builder artifact (tile_pointwise_f32.elf, 2 kernels);
  * GC routing: fma_f32 / scale_f32 len > 4096 -> fixed TileIR pointwise ELF,
    len <= 4096 stays on asm_param.elf (scalar), len <= 0 / R > 65535 rejected;
  * plan args: 3 TMA (TileIR P1/P2/P3, 3-fmt) + 3 u32 p6/p7/p8, extra block/
    dispatch/traversal/shared, buffer R*512*4 sizing;
  * bit-exact local interpret vs two-step f32 reference (including signed zero,
    inf, NaN, subnormal) and tail-lane semantics;
  * guard template structural contract `tileir_pointwise_v1` (no device).

No device access.  Run:
  tools/mlvenv/bin/python tools/test_xmnpu_vecpoint.py [--verbose]
"""
import argparse
import hashlib
import os
import subprocess
import sys

import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS = os.path.join(WS, "tools")
if TOOLS not in sys.path:
    sys.path.insert(0, TOOLS)
import xmnpu_graph_compiler as GC
import xmnpu_kernels_vecpoint as VP
import xmnpu_elf as XE

ELF_PATH = os.path.join(WS, "artifacts", "xmnpu", "kernels", VP.ELF_NAME)


def _f32_ir(op, L, scale, bias=None, a=None, out="y"):
    if a is None:
        rng = np.random.default_rng(0x74 + L + (0 if op == "fma_f32" else 1))
        a = rng.normal(0.0, 2.0, L).astype("<f4")
    else:
        a = np.ascontiguousarray(a, dtype="<f4")
    nd = {"op": op, "in": ["x"], "out": out, "len": L,
          "scale": float(scale)}
    if op == "fma_f32":
        nd["bias"] = float(0.0 if bias is None else bias)
    ir = {"inputs": [{"name": "x", "bytes": a.nbytes,
                      "init": "hex:" + a.tobytes().hex()}],
          "nodes": [nd], "outputs": [out]}
    return ir, a


def _bits(x):
    return np.asarray(x, dtype="<f4").view("<u4").tobytes()


def _ref(op, a, scale, bias=None):
    sc = np.float32(scale)
    r = (a * sc).astype(np.float32)
    if op == "fma_f32":
        r = (r + np.float32(bias)).astype(np.float32)
    return r


def test_builder(verbose=False):
    info = VP.build_info()
    assert info["bytes"] == VP.ELF_SIZE == 3936, (info["bytes"],)
    assert info["sha256"] == VP.ELF_SHA256, info["sha256"]
    assert info["md5"] == VP.ELF_MD5, info["md5"]
    assert info["kernels"] == [VP.KERNEL_AFFINE, VP.KERNEL_SCALE]
    data = info["data"]
    assert hashlib.sha256(data).hexdigest() == VP.ELF_SHA256
    assert os.path.isfile(ELF_PATH), "missing artifact: " + ELF_PATH
    raw = open(ELF_PATH, "rb").read()
    assert raw == data, "artifact bytes differ from builder replay"
    ver = VP.verify_file(ELF_PATH)
    assert ver["ok"] and ver["byte_exact"] and ver["sha_match"], ver
    elf = XE.MidaElf.parse(raw)
    assert elf.module_name == VP.MODULE_NAME, elf.module_name
    assert [k.name for k in elf.kernels] == [VP.KERNEL_AFFINE, VP.KERNEL_SCALE]
    k0, k1 = elf.kernels
    assert len(k0.text) == 1152 and len(k1.text) == 1024, (len(k0.text), len(k1.text))
    for k in (k0, k1):
        assert k.abi.hex() == "201000013026000018000000", k.abi.hex()
        assert k.info.hex() == "000000000000000007000000", k.info.hex()
        assert k.arg.hex() == "000302030403060207020802", k.arg.hex()
    # routing decision helpers
    assert VP.should_route("fma_f32", {"len": 4096}) is False
    assert VP.should_route("fma_f32", {"len": 4097}) is True
    assert VP.should_route("scale_f32", {"len": 100352}) is True
    assert VP.should_route("clamp_fma_f32", {"len": 10000}) is False
    assert VP.should_route("scale_f32", {"len": 0}) is False
    assert VP.route_geometry(4097) == (9, 9 * 512 * 4)
    assert VP.route_geometry(512 * 65535) == (65535, 65535 * 512 * 4)
    for bad in (0, -1, 512 * 65535 + 1):
        try:
            VP.route_geometry(bad)
        except ValueError:
            pass
        else:
            raise AssertionError("route_geometry accepted %r" % (bad,))
    if verbose:
        print("  builder: 3936B sha256=%s kernels=%s words=%s"
              % (info["sha256"][:16], info["kernels"], info["words"]))
    return True


def _check_plan_node(comp, op, L, scale, bias=None):
    nd = comp["nodes"][0]
    R = (L + 511) // 512
    need = R * 512 * 4
    if L > VP.THRESHOLD:
        kern = VP.KERNEL_AFFINE if op == "fma_f32" else VP.KERNEL_SCALE
        assert nd["elf"] == VP.ELF_NAME, nd["elf"]
        assert nd["kernel"] == kern, nd["kernel"]
        tma = "512,%d,1:512,%d,1,1:512,1,1,1" % (R, R)
        sb = int(np.float32(scale).view(np.uint32))
        bb = int(np.float32(0.0 if bias is None else bias).view(np.uint32)) \
            if op == "fma_f32" else 0
        exp_args = ["arg=tma:x:3:0:%s" % tma,
                    "arg=tma:x:3:1:%s" % tma,
                    "arg=tma:y:3:2:%s" % tma,
                    "arg=u32:%d" % sb, "arg=u32:%d" % bb, "arg=u32:0"]
        assert nd["args"] == exp_args, (nd["args"], exp_args)
        assert nd["extra"] == ("block=512 dispatch=%d traversal=0 shared=0x20000" % R), nd["extra"]
        assert nd["R"] == R and nd["length"] == L
        assert comp["bufs"]["y"]["size"] >= need, (comp["bufs"]["y"]["size"], need)
        assert comp["bufs"]["x"]["size"] >= need, (comp["bufs"]["x"]["size"], need)
        assert comp["bufs"]["y"]["init"] == "out"
    else:
        kern = "fmaF32Kernel" if op == "fma_f32" else "scaleF32U64Kernel"
        assert nd["elf"] == "asm_param.elf", nd["elf"]
        assert nd["kernel"] == kern, nd["kernel"]
        assert nd["args"][:3] == ["arg=ptr:y", "arg=ptr:x", "arg=u64:%d" % L], nd["args"]
        assert comp["bufs"]["y"]["size"] == max(4096, L * 4 + 4096)
        assert comp["bufs"]["x"]["size"] == max(4096, L * 4 + 4096)
        assert nd.get("elf") != VP.ELF_NAME


def test_plan_and_interpret(verbose=False):
    cases = [
        ("fma_f32", 4097, 0.25, -3.5),
        ("fma_f32", 4500, 1.5, 0.125),
        ("scale_f32", 4097, 0.5, None),
        ("scale_f32", 4500, -2.0, None),
        ("fma_f32", 10000, -0.75, 2.25),
        ("scale_f32", 100352, 0.03125, None),
    ]
    for op, L, sc, bi in cases:
        ir, a = _f32_ir(op, L, sc, bi)
        comp = GC.compile_graph(ir)
        _check_plan_node(comp, op, L, sc, bi)
        env = GC.interpret(ir, comp)
        out = env["y"]
        ref = _ref(op, a, sc, bi)
        assert out[:L * 4].tobytes() == _bits(ref), "%s L=%d bits differ" % (op, L)
        if L % 512:
            tail = out[L * 4:L * 4 + 32].tobytes()
            assert tail and all(b == 0x55 for b in tail), (
                "%s L=%d tail not 0x55: %s" % (op, L, tail.hex()))
        if verbose:
            print("  %s L=%d -> %s/%s R=%d buf=%d tail=%s"
                  % (op, L, comp["nodes"][0]["elf"], comp["nodes"][0]["kernel"],
                     comp["nodes"][0]["R"], comp["bufs"]["y"]["size"],
                     (L % 512) != 0))
    # small lengths stay on asm_param.elf (threshold is strictly > 4096)
    for op in ("fma_f32", "scale_f32"):
        ir, a = _f32_ir(op, 4096, 0.5, 1.0 if op == "fma_f32" else None)
        comp = GC.compile_graph(ir)
        _check_plan_node(comp, op, 4096, 0.5, 1.0 if op == "fma_f32" else None)
        out = GC.interpret(ir, comp)["y"]
        assert out[:4096 * 4].tobytes() == _bits(_ref(op, a, 0.5, 1.0))
    return True


def test_signed_zero_specials(verbose=False):
    specials = np.array([0.0, -0.0, 1.0, -1.0, np.inf, -np.inf, np.nan,
                         1e-40, -1e-40, 3.4028235e38, -3.4028235e38,
                         0.5, -0.5, 2.0**-126, -(2.0**-126)], dtype="<f4")
    rng = np.random.default_rng(74)
    for op in ("fma_f32", "scale_f32"):
        L = 4097
        a = np.empty(L, dtype="<f4")
        a[:len(specials)] = specials
        a[len(specials):] = rng.normal(0, 1, L - len(specials)).astype("<f4")
        for sc, bi in ((0.0, 0.0), (1.0, 0.0), (-1.0, 1.0), (0.5, -0.0)):
            if op == "scale_f32" and bi is not None and bi != 0.0:
                continue
            ir, arr = _f32_ir(op, L, sc, bi, a=a)
            comp = GC.compile_graph(ir)
            out = GC.interpret(ir, comp)["y"][:L * 4].tobytes()
            assert out == _bits(_ref(op, arr, sc, bi)), (
                "special %s scale=%r bias=%r mismatch" % (op, sc, bi))
            # scale-only -0 preservation explicitly
            if op == "scale_f32" and sc == 0.5:
                vals = np.frombuffer(out, dtype="<f4")
                assert _bits(vals[1:2]) == _bits(np.array([-0.0], dtype="<f4"))
    if verbose:
        print("  specials/signed-zero: fma+scale bit-exact")
    return True


def test_mixed_graph(verbose=False):
    L = 6000
    a = np.random.default_rng(0x7474).normal(0, 3, L).astype("<f4")
    ir = {
        "inputs": [{"name": "x", "bytes": a.nbytes,
                    "init": "hex:" + a.tobytes().hex()}],
        "nodes": [
            {"op": "fma_f32", "in": ["x"], "out": "y0", "len": 4096,
             "scale": 2.0, "bias": 1.0},
            {"op": "scale_f32", "in": ["x"], "out": "y1", "len": 5000,
             "scale": 0.5},
            {"op": "fma_f32", "in": ["x"], "out": "y2", "len": 4097,
             "scale": -1.0, "bias": 0.25},
        ],
        "outputs": ["y0", "y1", "y2"],
    }
    comp = GC.compile_graph(ir)
    got = [(n["op"], n["elf"], n["kernel"], n["length"]) for n in comp["nodes"]]
    exp = [("fma_f32", "asm_param.elf", "fmaF32Kernel", 4096),
           ("scale_f32", VP.ELF_NAME, VP.KERNEL_SCALE, 5000),
           ("fma_f32", VP.ELF_NAME, VP.KERNEL_AFFINE, 4097)]
    assert got == exp, got
    env = GC.interpret(ir, comp)
    assert env["y0"][:4096 * 4].tobytes() == _bits(_ref("fma_f32", a[:4096], 2.0, 1.0))
    assert env["y1"][:5000 * 4].tobytes() == _bits(_ref("scale_f32", a[:5000], 0.5))
    assert env["y2"][:4097 * 4].tobytes() == _bits(_ref("fma_f32", a[:4097], -1.0, 0.25))
    if verbose:
        print("  mixed graph nodes:", got)
    return True


def test_rejections(verbose=False):
    # direct helper
    try:
        VP.route_geometry(0)
    except ValueError:
        pass
    else:
        raise AssertionError("route_geometry(0) accepted")
    # GC: len <= 0 explicit error for fma/scale
    for op in ("fma_f32", "scale_f32"):
        ir = {"inputs": [{"name": "x", "bytes": 4096, "init": "in"}],
              "nodes": [{"op": op, "in": ["x"], "out": "y", "len": 0,
                         "scale": 1.0}], "outputs": ["y"]}
        try:
            GC.compile_graph(ir)
        except SystemExit as e:
            assert "invalid len" in str(e), str(e)
        else:
            raise AssertionError("%s len=0 not rejected" % op)
    # GC: R > 65535 explicit error (no huge buffer is materialized)
    big = VP.MAX_ROWS * 512 + 1
    ir = {"inputs": [{"name": "x", "bytes": 4096, "init": "in"}],
          "nodes": [{"op": "fma_f32", "in": ["x"], "out": "y", "len": big,
                     "scale": 1.0, "bias": 0.0}], "outputs": ["y"]}
    try:
        GC.compile_graph(ir)
    except SystemExit as e:
        assert "65535" in str(e) or "TMA u16" in str(e), str(e)
    else:
        raise AssertionError("R>65535 not rejected")
    if verbose:
        print("  rejections: len<=0 / R>65535 OK")
    return True


def test_guard_template(verbose=False):
    guard = os.path.join(TOOLS, "xmnpu_guard.py")
    if not os.path.isfile(guard):
        if verbose:
            print("  guard tool absent; skipped")
        return True
    cmd = [sys.executable, guard, "template",
           "--contract", "tileir_pointwise_v1", "--summary", ELF_PATH]
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       text=True)
    ok = (r.returncode == 0 and "PASS" in r.stdout)
    if not ok:
        print(r.stdout)
    assert ok, "guard template contract failed rc=%d" % r.returncode
    if verbose:
        line = [l for l in r.stdout.splitlines() if "PASS" in l]
        print("  guard:", line[0] if line else "PASS")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verbose", "-v", action="store_true")
    args = ap.parse_args()
    tests = [("builder", test_builder),
             ("plan+interpret", test_plan_and_interpret),
             ("specials", test_signed_zero_specials),
             ("mixed_graph", test_mixed_graph),
             ("rejections", test_rejections),
             ("guard_template", test_guard_template)]
    ok = True
    for name, fn in tests:
        print("[%s]" % name)
        r = bool(fn(args.verbose))
        ok = ok and r
        print("  => %s" % ("PASS" if r else "FAIL"))
    print("xmnpu_vecpoint tests: %d/%d PASS" % (sum(1 for _, f in tests if f(args.verbose)), len(tests)) if False else
          ("xmnpu_vecpoint tests: ALL PASS" if ok else "xmnpu_vecpoint tests: FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
