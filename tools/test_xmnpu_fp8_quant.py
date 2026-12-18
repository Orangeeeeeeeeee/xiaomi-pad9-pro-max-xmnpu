#!/usr/bin/env python3
"""task-30: E4M3FN 量化/解码内核自检 + 真机对拍。

用法:
  tools/mlvenv/bin/python tools/test_xmnpu_fp8_quant.py           # 本地参考+模拟器+ELF 检查
  tools/mlvenv/bin/python tools/test_xmnpu_fp8_quant.py --device  # 追加真机（flock）
  tools/mlvenv/bin/python tools/test_xmnpu_fp8_quant.py --verify  # 追加真机 64x40 fp8 full-chain
"""
import argparse
import hashlib
import os
import struct
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import xmnpu_elf
import xmnpu_fp8_quant as Q
import xmnpu_kernels_fp8 as KF

ADB = os.environ.get("ADB", "/usr/bin/adb")
SERIAL = os.environ.get("SERIAL", "192.168.233.158:5555")
DEV_DIR = "/data/local/tmp/fsr4_npu/xmnpu"
DEV_LOCK = "/data/local/tmp/fsr4_npu/.devlock"
ELF_LOCAL = os.path.join(ROOT, "artifacts", "xmnpu", "fp8", "fp8_quant.elf")
ELF_REMOTE = DEV_DIR + "/fp8_quant.elf"
DEV_WORK = "/data/local/tmp/fsr4_npu/xmnpu/fp8dev"


def _f32_pad(vals, n):
    a = np.zeros(n, dtype=np.float32)
    a[:len(vals)] = vals
    return a


def make_quant_input(n=512):
    rng = np.random.default_rng(20261218)
    base = np.array([0.0, -0.0, 2.0 ** -9, 2.0 ** -10, 2.0 ** -7, 2.0 ** -6, 0.5, 1.0,
                     -1.0, 1.5, 448.0, -448.0, 449.0, -460.0, 15.875, 0.001, 1e-9, -1e-9],
                    dtype=np.float32)
    rest = rng.standard_normal(n - len(base)).astype(np.float32)
    rest[: n // 3] *= 2.0
    rest[n // 3: 2 * n // 3] = rng.uniform(-600, 600, 2 * n // 3 - n // 3)
    return _f32_pad(np.concatenate([base, rest]), n)


def make_dequant_input(n=512):
    rng = np.random.default_rng(20261219)
    codes = np.zeros(n, dtype=np.uint8)
    codes[:256] = np.arange(256, dtype=np.uint8)
    codes[256:] = rng.integers(0, 256, n - 256, dtype=np.uint8)
    return codes


def test_local():
    res = Q.selftest()
    print("selftest:", res)
    assert res["ref_roundtrip"] and res["hw_encode_vs_ref"] and res["hw_decode_vs_ref"]

    # 模拟器 vs 参考
    x = make_quant_input(512)
    out = Q.simulate_kernel(KF.NAME_QUANT, x.tobytes(), 512)
    ref = Q.encode_e4m3fn(x).tobytes()
    print("sim quant  :", "PASS" if out == ref else "FAIL", "diff", sum(a != b for a, b in zip(out, ref)))
    assert out == ref
    codes = make_dequant_input(512)
    out = Q.simulate_kernel(KF.NAME_DEQUANT, codes.tobytes(), 1024)
    got = np.frombuffer(out, dtype=np.float16)
    ref = Q.decode_e4m3fn(codes).astype(np.float16)
    same = (got.view(np.uint16) == ref.view(np.uint16)) | (np.isnan(got) & np.isnan(ref))
    print("sim dequant:", "PASS" if same.all() else "FAIL", "bad", int((~same).sum()))
    assert same.all()

    # ELF 结构
    _, data = KF.write_elf()
    m = xmnpu_elf.MidaElf.parse(data)
    names = [k.name for k in m.kernels]
    print("elf:", len(data), "B md5", hashlib.md5(data).hexdigest(), names)
    assert names == [KF.NAME_QUANT, KF.NAME_DEQUANT]
    for k in m.kernels:
        assert len(k.abi) == 12 and len(k.info) == 12 and len(k.text) % 128 == 0
    return True


def _adb(*args, check=True):
    r = subprocess.run([ADB, "-s", SERIAL, *args], capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError("adb %r failed: %s %s" % (args, r.stdout[-400:], r.stderr[-400:]))
    return r


def _push_elf():
    _adb("shell", "mkdir -p " + DEV_DIR, check=False)
    _adb("push", ELF_LOCAL, ELF_REMOTE)


def _run_device(name, in_bytes, in_elem, out_elem, in_fmt, out_fmt, n_elems, R, tag, timeout=20):
    assert len(in_bytes) == n_elems * in_elem
    N = R * 512
    pad = in_bytes + b"\x00" * ((N - n_elems) * in_elem)
    local = os.path.join(ROOT, "artifacts", "xmnpu", "fp8", "dev", tag)
    os.makedirs(local, exist_ok=True)
    Apath = os.path.join(local, "A.bin")
    with open(Apath, "wb") as f:
        f.write(pad)
    rem = DEV_WORK + "/" + tag
    _adb("shell", "mkdir -p " + rem, check=False)
    _adb("push", Apath, rem + "/A.bin")
    te = "512,1,1:512,%d,1,1:512,1,1,1" % R
    args = ["--elf", ELF_REMOTE, "--kernel", name,
            "--buf", "A:%d:zero" % (N * in_elem),
            "--buf", "B:%d:zero" % (N * in_elem),
            "--buf", "C:%d:out" % (N * out_elem),
            "--in-file", "A:A.bin",
            "--arg", "tma:A:%d:0:%s" % (in_fmt, te),
            "--arg", "tma:B:%d:1:%s" % (in_fmt, te),
            "--arg", "tma:C:%d:2:%s" % (out_fmt, te),
            "--arg", "u32:0", "--arg", "u32:0", "--arg", "u32:0",
            "--block", "512", "--dispatch", str(R), "--shared", "0x20000",
            "--traversal", "0", "--out-file", "C:C.bin"]
    inner = ("{ flock -x 0; cd %s; export LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64; "
             "timeout %d %s/xmnpu_elf_run %s; } 0< %s"
             % (rem, timeout, DEV_DIR, " ".join(args), DEV_LOCK))
    r = _adb("shell", 'su -c "%s"' % inner.replace('"', '\\"'), check=False)
    log = (r.stdout + r.stderr).strip()
    gotp = os.path.join(local, "C.bin")
    if os.path.exists(gotp):
        os.remove(gotp)
    _adb("pull", rem + "/C.bin", gotp, check=False)
    if not os.path.exists(gotp):
        return None, "no C.bin; log=%s" % log[-800:]
    return open(gotp, "rb").read(), log[-300:]


def test_device():
    _push_elf()
    # 量化：512 元素, R=1 先跑通；R=4 覆盖多 block
    for R in (1, 4):
        n = R * 512
        x = make_quant_input(n)
        got, log = _run_device(KF.NAME_QUANT, x.tobytes(), 4, 1, 3, 1, n, R, "quant_R%d" % R)
        if got is None:
            print("device quant R=%d: FAIL %s" % (R, log)); return False
        ref = Q.encode_e4m3fn(x).tobytes()
        ok = got == ref
        print("device quant R=%d: %s (%d B) %s" % (R, "PASS" if ok else "FAIL", len(got), log))
        if not ok:
            g = np.frombuffer(got, np.uint8); r = np.frombuffer(ref, np.uint8)
            bad = np.where(g != r)[0][:10]
            print("  bad:", [(int(i), float(x[i]) if i < len(x) else None, hex(int(g[i])), hex(int(r[i]))) for i in bad])
            return False
        # 解码：全部 256 码 + 随机
        for RR in (1, 4):
            nn = RR * 512
            codes = np.zeros(nn, dtype=np.uint8)
            codes[:256] = np.arange(256, dtype=np.uint8)
            rng = np.random.default_rng(7)
            codes[256:] = rng.integers(0, 256, nn - 256, dtype=np.uint8)
            got, log = _run_device(KF.NAME_DEQUANT, codes.tobytes(), 1, 2, 1, 2, nn, RR, "dequant_R%d" % RR)
            if got is None:
                print("device dequant R=%d: FAIL %s" % (RR, log)); return False
            ref = Q.decode_e4m3fn_hw(codes).astype(np.float16)
            g = np.frombuffer(got, dtype=np.float16)[:nn]
            same = (g.view(np.uint16) == ref.view(np.uint16)) | (np.isnan(g) & np.isnan(ref))
            ok = bool(same.all())
            print("device dequant R=%d: %s (%d B) %s" % (RR, "PASS" if ok else "FAIL", len(got), log))
            if not ok:
                bad = np.where(~same)[0][:10]
                print("  bad:", [(int(i), hex(int(codes[i])), hex(int(g.view(np.uint16)[i])), hex(int(ref.view(np.uint16)[i]))) for i in bad])
                return False
    return True


def test_full_chain():
    """task-30: 64x40 strict GC chain vs fsr4_ref_fp8 (local interpret)."""
    import xmnpu_fsr402_fp8_full as FF
    for preset, seed in (("balanced", 0), ("balanced", 1), ("quality", 0)):
        rep, _res, _ir, _env = FF.run_local(preset, 64, 40, seed,
                                            max_pass=14, verbose=False)
        bad = [r for r in rep if r["mismatch"]]
        total = sum(r["total"] for r in rep)
        nm = sum(r["mismatch"] for r in rep)
        ok = not bad
        print("full-chain %s seed%d: %s (%d passes, %d/%d elems mismatch)"
              % (preset, seed, "PASS" if ok else "FAIL", len(rep), nm, total))
        if not ok:
            for r in bad:
                print("  p%02d %r mismatch=%d/%d maxerr=%g"
                      % (r["pass"], r["shape"], r["mismatch"], r["total"],
                         r["maxerr"]))
            return False
    return True


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", action="store_true")
    ap.add_argument("--no-full-chain", action="store_true")
    ap.add_argument("--verify", action="store_true",
                    help="task-34: 真机 64x40 fp8 严格链 full-chain (balanced/quality)")
    a = ap.parse_args()
    test_local()
    if not a.no_full_chain:
        if not test_full_chain():
            sys.exit(1)
    if a.device:
        ok = test_device()
        print("DEVICE:", "PASS" if ok else "FAIL")
        sys.exit(0 if ok else 1)
    if a.verify:
        import xmnpu_fsr402_fp8_full as FF
        ok = True
        for preset, seed in (("balanced", 0), ("balanced", 1), ("quality", 0)):
            rec = FF.verify_device(preset, 64, 40, seed, verbose=True)
            pbad = [k for k, v in rec["passes"].items()
                    if v.get("mismatch", 1) != 0 or "error" in v]
            print("VERIFY %s seed%d: %s (%d/%d passes exact, nodes=%d, "
                  "plan=%d B, wall=%.2fs)"
                  % (preset, seed, "PASS" if not pbad else "FAIL",
                     len(rec["passes"]) - len(pbad), len(rec["passes"]),
                     rec["nodes"], rec["plan_bytes"], rec["wall_seconds"]))
            ok = ok and not pbad
        print("VERIFY:", "PASS" if ok else "FAIL")
        sys.exit(0 if ok else 1)
