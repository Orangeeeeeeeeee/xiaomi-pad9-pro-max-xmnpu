#!/usr/bin/env python3
"""真机自测：多 block（TMA tile 多行）配方验证（kc-tiler，2026-12-17）.

配方（见 notes/xmnpu-multiblock.md）:
    P1={W,R,1}  P2={W,R,1,1}  P3={W,1,1,1}   （P3[1]=1，即每 dispatch 单元 1 行）
    dispatchDim[0] = R；block=512；shared=0x20000；traversal=0
    每行 r 是连续内存偏移 r*W*elem 的独立 tile（W=512 固定）。
runner 支持 `--arg tma:BUF:FMT:GID:P1:P2:P3` 显式字段语法（tools/npu/src/xmnpu_elf_run.cpp）。

用法:
    python3 tools/xmnpu_multiblock_test.py --serial 192.168.233.158:5555
    python3 tools/xmnpu_multiblock_test.py --serial ... --bench
    python3 tools/xmnpu_multiblock_test.py --no-device

严格持锁（同 tools/xmnpu_kernels_tile_test.py）：flock + timeout 12 + su -c。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import struct
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import xmnpu_kernels_tile as KT  # noqa: E402
import xmnpu_kernels_tile_test as PT  # noqa: E402

RES = os.path.join(REPO, "artifacts", "xmnpu", "multiblock", "results")
ELFS = os.path.join(REPO, "artifacts", "xmnpu", "tile", "elfs")
N = 512
DT = {"f32": ("<f", 4), "f16": ("<e", 2), "u8": ("B", 1)}


def make_rows(dtype, rows, op):
    """生成 rows×512 的 A/B/期望 bytes（全部精确可表示的数值）."""
    fmt, esz = DT[dtype]
    A = []
    B = []
    for r in range(rows):
        for i in range(N):
            if dtype == "u8":
                A.append((r * 7 + i * 3 + 1) & 0xFF)
                B.append((r * 5 + i + 11) & 0xFF)
            else:
                A.append(float((r * 7 + i * 3) % 29 - 14) * 0.5)
                B.append(float((r * 5 + i + 1) % 17 - 8) * 0.25)
    if dtype == "u8":
        if op == "add":
            E = bytes((x + y) & 0xFF for x, y in zip(A, B))
        elif op == "sub":
            E = bytes((x - y) & 0xFF for x, y in zip(A, B))
        elif op == "mul":
            E = bytes((x * y) & 0xFF for x, y in zip(A, B))
        elif op == "copy":
            E = bytes(A)
        else:
            raise ValueError(op)
        return bytes(A), bytes(B), E
    if op == "add":
        E = [x + y for x, y in zip(A, B)]
    elif op == "sub":
        E = [x - y for x, y in zip(A, B)]
    elif op == "copy":
        E = list(A)
    else:
        raise ValueError(op)
    return (struct.pack("<%d%s" % (len(A), fmt[1]), *A),
            struct.pack("<%dB" % len(B), *B) if dtype == "u8" else
            struct.pack("<%d%s" % (len(B), fmt[1]), *B),
            struct.pack("<%d%s" % (len(E), fmt[1]), *E))


def run_case(serial, tag, dtype, rows, op, dispatch=None, box_rows=1,
             bad_syntax=False, iters=None, alloc_rows=None, tmpdir=None):
    elf = os.path.join(ELFS, f"demo_add_{dtype}_{op}.elf")
    a, b, exp = make_rows(dtype, rows, op)
    fa = os.path.join(tmpdir, "a.bin")
    fb = os.path.join(tmpdir, "b.bin")
    open(fa, "wb").write(a)
    open(fb, "wb").write(b)
    PT.adb_push(serial, fa, PT.REMOTE + "/a.bin")
    PT.adb_push(serial, fb, PT.REMOTE + "/b.bin")
    W = N
    fmt = KT.DTYPES[dtype]["tma_fmt"]
    if dispatch is None:
        dispatch = rows
    # dispatch>rows 时 TMA 会把越界行零填充写到 C 中偏移 rows*W*elem 之后，
    # 所以验证反例时按 max(rows, dispatch) 分配 buffer 防止越界。
    n = max(rows, alloc_rows or rows, dispatch if alloc_rows is None else alloc_rows) * W * KT.DTYPES[dtype]["elem"]
    if bad_syntax:
        # 旧 runner 简写：WxR → P3={W,R,1,1}（错误的 box 行数），作为反例记录
        tmas = [f"--arg tma:A:{fmt}:0:{W}x{rows}", f"--arg tma:B:{fmt}:1:{W}x{rows}",
                f"--arg tma:C:{fmt}:2:{W}x{rows}"]
    else:
        p1, p2, p3 = f"{W},{rows},1", f"{W},{rows},1,1", f"{W},{box_rows},1,1"
        tmas = [f"--arg tma:A:{fmt}:0:{p1}:{p2}:{p3}",
                f"--arg tma:B:{fmt}:1:{p1}:{p2}:{p3}",
                f"--arg tma:C:{fmt}:2:{p1}:{p2}:{p3}"]
    args = ["--kernel", KT.KERNEL,
            "--buf", f"A:{n}:zero", "--buf", f"B:{n}:zero", "--buf", f"C:{n}:out",
            "--in-file", "A:a.bin", "--in-file", "B:b.bin"] + tmas + \
           ["--arg", "u32:0", "--arg", "u32:0", "--arg", "u32:0",
            "--shared", "0x20000", "--dispatch", str(dispatch), "--block", "512",
            "--traversal", "0", "--out-file", "C:c.bin"]
    if iters:
        args += ["--iters", str(iters)]
    out, rc = PT.run_elf(serial, elf, args, remote_name=f"mb_{tag}.elf")
    gl = os.path.join(tmpdir, "c.bin")
    try:
        PT.adb_pull_cat(serial, PT.REMOTE + "/c.bin", gl)
        got = open(gl, "rb").read()
    except Exception as e:  # noqa: BLE001
        got = b""
        out += f"\n[pull error {e}]"
    launch = [l.strip() for l in out.splitlines() if "Launch" in l or "StreamSync" in l]
    ms = [float(x) for x in re.findall(r"\(([0-9.]+) ms\)", out)]
    exact = got == exp
    nz = 0
    if len(got) == len(exp):
        nz = sum(1 for i in range(len(exp)) if got[i] != exp[i])
    res = {"tag": tag, "dtype": dtype, "op": op, "rows": rows, "dispatch": dispatch,
           "box_rows": box_rows, "bytes": n, "exact": exact, "diff_bytes": nz,
           "got_len": len(got), "launch": launch[:1], "rc": rc, "ms": ms}
    if iters:
        tail = ms[3:] if len(ms) > 3 else ms
        res["ms_all_first4"] = ms[:4]
        res["ms_tail_avg"] = sum(tail) / len(tail) if tail else None
        if res["ms_tail_avg"]:
            res["GBps_rw3"] = round(3 * n / (res["ms_tail_avg"] * 1e6), 3)
            res["MBps_rw3"] = round(3 * n / (res["ms_tail_avg"] * 1e3), 1)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--serial", default=PT.DEVICE)
    ap.add_argument("--no-device", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--big", action="store_true", help="额外验证 4096 行 (8MB)")
    a = ap.parse_args(argv)
    os.makedirs(RES, exist_ok=True)
    KT.build_all(ELFS)
    tmpdir = tempfile.mkdtemp(prefix="mb_data_")
    results = []
    cases = [
        # (tag, dtype, rows, op, kwargs)
        ("f32_r16_32KB", "f32", 16, "add", {}),
        ("f32_r64_128KB", "f32", 64, "add", {}),
        ("f32_sub_r64", "f32", 64, "sub", {}),
        ("f32_copy_r64", "f32", 64, "copy", {}),
        ("f16_r256_128KB", "f16", 256, "add", {}),
        ("f16_sub_r64", "f16", 64, "sub", {}),
        ("u8_r256_128KB", "u8", 256, "add", {}),
        ("u8_sub_r256", "u8", 256, "sub", {}),
        ("u8_mul_r64", "u8", 64, "mul", {}),
        # 反例: P3[1]!=1 (box_rows=2) -> 期望损坏；dispatch!=R -> 越界行写 0；旧 WxR 简写 -> 损坏
        ("NEG_boxrows2_r4", "f32", 4, "add", {"box_rows": 2, "expect_fail": True}),
        ("NEG_disp_gt_r_r8", "f32", 8, "add", {"dispatch": 16, "alloc_rows": 16,
                                                "expect_fail": True}),
        ("NEG_old_WxR_syntax_r4", "f32", 4, "add", {"bad_syntax": True, "expect_fail": True}),
    ]
    if a.big:
        cases.append(("f32_r4096_8MB", "f32", 4096, "add", {}))
    if a.bench:
        cases += [
            ("bench_f32_r1024_i20", "f32", 1024, "add", {"iters": 20}),
            ("bench_f32_r4096_i20", "f32", 4096, "add", {"iters": 20}),
            ("bench_f16_r1024_i20", "f16", 1024, "add", {"iters": 20}),
            ("bench_u8_r2048_i20", "u8", 2048, "add", {"iters": 20}),
        ]
    if a.no_device:
        print("no-device mode: built", len(KT.build_all(ELFS)), "ELFs; cases:", len(cases))
        return 0
    for tag, dt, rows, op, kw in cases:
        kw = dict(kw)
        expect_fail = kw.pop("expect_fail", False)
        r = run_case(a.serial, tag, dt, rows, op, tmpdir=tmpdir, **kw)
        r["expect_fail"] = expect_fail
        r["ok"] = (not r["exact"]) if expect_fail else r["exact"]
        results.append(r)
        print(f"{tag:26s} {'PASS' if r['ok'] else 'FAIL'} exact={r['exact']} "
              f"diff={r['diff_bytes']} bytes={r['bytes']} disp={r['dispatch']} "
              f"ms={r.get('ms_tail_avg', (r['ms'][-1] if r['ms'] else None))} "
              f"{r['launch'][0][-46:] if r['launch'] else ''}")
    open(os.path.join(RES, "multiblock_test.json"), "w").write(json.dumps(results, indent=1))
    npass = sum(1 for r in results if r["ok"])
    print(f"== {npass}/{len(results)} PASS ==  -> {os.path.join(RES, 'multiblock_test.json')}")
    return 0 if npass == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
