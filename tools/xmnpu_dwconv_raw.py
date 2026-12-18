#!/usr/bin/env python3
"""xmnpu_dwconv_raw.py - raw mida kernel-node probe for elf25 dwConvGeneral (depthwise).

Reverse-engineered from notes/xmnpu-dwconv-raw.md. Runs dwConvGeneral directly via
xmnpu_kgraph_run (no libxnnl graph API), on the tablet under the shared device lock.

Confirmed (f32): 3x3 depthwise on one output row y=0 matches NumPy to f32 rounding.
Params p0..p3 = out/in/w/bias pointers; p4..p18 u32:
  p4=0, p5=enable(=1), p6=H, p7=W, p8=KH, p9=KW, p10=1, p11=256, p12=C,
  p13=1, p14=1, p15=padTop, p16=padLeft, p17=1, p18=1
Geometry: block=channels (>=C); dispatch=(n0,n1,n2) are block COUNTS. Block (b0,b1) writes
  pixel pix=b0*32+b1 (elements b0*512 + b1*C); b1 is the x coordinate, b0 shifts in/w/out
  bases by 512 f32 (2KB) without changing conv coords; b2 has no effect.
Open: y>0 row drive not solved; dwConvGeneral is f32-only (no f16 arithmetic ops).

Usage:
  python3 tools/xmnpu_dwconv_raw.py --c 16 --h 16 --w 16 --kh 3 --kw 3 --pad 1 \
      --dispatch 1,16,1 --block 16 --row 0 --random --compare
  python3 tools/xmnpu_dwconv_raw.py --c 16 --h 16 --w 16 --in in.bin --wfile w.bin --out out.bin
"""
import argparse
import os
import re
import subprocess
import sys

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNNER = os.path.join(WS, "tools/npu/out/xmnpu_kgraph_run")
ELF = os.path.join(WS, "artifacts/mac-analysis/kernels/elf25_dwConvGeneral.elf")
SERIAL = "192.168.233.158:5555"
DEV = "/data/local/tmp/fsr4_npu"
DWR = DEV + "/dwraw"
LOCK = DEV + "/.devlock"


def adb(args, timeout=120, check=True):
    r = subprocess.run(["adb", "-s", SERIAL] + args, capture_output=True, text=True, timeout=timeout)
    if check and r.returncode != 0:
        raise RuntimeError(f"adb {' '.join(args)}: {r.stdout}\n{r.stderr}")
    return r.stdout + r.stderr


def push(local, remote):
    adb(["push", local, remote])


def run_dev(cmdline, timeout=30):
    inner = ("{ flock -x 0; cd " + DWR + "; "
             "export LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu/lib:/data/local/tmp/fsr4_npu:"
             "/vendor/lib64:/system/lib64; "
             "timeout 12 " + cmdline + "; echo RC=$?; } 0< " + LOCK)
    r = subprocess.run(["adb", "-s", SERIAL, "shell", 'su -c "' + inner + '"'],
                       capture_output=True, text=True, timeout=timeout)
    out = r.stdout + r.stderr
    m = re.search(r"^RC=(\d+)\s*$", out, re.M)
    return out, int(m.group(1)) if m else -1


def ensure_device():
    adb(["shell", f"mkdir -p {DWR} {DWR}/cs"])
    push(ELF, f"{DWR}/elf25_dwConvGeneral.elf")
    if not RUNNER or not os.path.exists(RUNNER):
        sys.exit(f"missing runner binary {RUNNER}; build tools/npu/src/xmnpu_kgraph_run.cpp first")
    push(RUNNER, f"{DWR}/xmnpu_kgraph_run_dw")
    adb(["shell", f"chmod 755 {DWR}/xmnpu_kgraph_run_dw"])


def plan_text(args, n_in, n_w):
    p = [0] * 15  # p4..p18
    p[0], p[1] = 0, 1
    p[2], p[3] = args.h, args.w          # p6 H, p7 W
    p[4], p[5] = args.kh, args.kw        # p8 KH, p9 KW
    p[6], p[7] = 1, args.p11            # p10, p11
    p[8] = args.c                         # p12 C
    p[9], p[10] = 1, 1                    # p13, p14
    p[11], p[12] = args.pad, args.pad     # p15 padTop, p16 padLeft
    p[13], p[14] = 1, 1                   # p17, p18
    for k, v in args.set_param:
        idx = int(k) - 4
        if not (0 <= idx < 15):
            sys.exit(f"--set-param key out of range p4..p18: {k}")
        p[idx] = v
    argstr = " ".join(["arg=ptr:out", "arg=ptr:in", "arg=ptr:w", f"arg=u64:{args.p3}"] +
                      [f"arg=u32:{x}" for x in p])
    return (f"buf in {n_in} zero\n"
            f"buf w {n_w} zero\n"
            f"buf out {max(n_in, n_w)} out\n"
            f"node n1 elf25_dwConvGeneral.elf dwConvGeneral {argstr} "
            f"block={args.block} dispatch={args.dispatch} grid={args.grid} shared=0\n")


def ref_row(c, h, w, kh, kw, pad, row, inp, wt):
    """NumPy reference for output row `row` (y), all x, channels. inp [h][w][c], wt [kh][kw][c]."""
    import numpy as np
    out = np.zeros((w, c), dtype=np.float32)
    for x in range(w):
        for ky in range(kh):
            iy = row + ky - pad
            if not (0 <= iy < h):
                continue
            for kx in range(kw):
                ix = x + kx - pad
                if not (0 <= ix < w):
                    continue
                out[x] += inp[iy, ix] * wt[ky, kx]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--c", type=int, default=16)
    ap.add_argument("--h", type=int, default=16)
    ap.add_argument("--w", type=int, default=16)
    ap.add_argument("--kh", type=int, default=3)
    ap.add_argument("--kw", type=int, default=3)
    ap.add_argument("--pad", type=int, default=1, help="padTop=padLeft=pad")
    ap.add_argument("--p11", type=int, default=256, help="p11 (default 256 = H*W when 16x16)")
    ap.add_argument("--p3", type=int, default=0, help="4th u64 pointer (bias/add tensor, 0=none)")
    ap.add_argument("--set-param", action="append", default=[], metavar="pN=VAL",
                    help="override u32 param p4..p18, e.g. --set-param 17=2")
    ap.add_argument("--block", default="16,1,1")
    ap.add_argument("--dispatch", default="1,16,1", help="block counts n0,n1,n2; block (b0,b1) -> pixel b0*32+b1; b1=x")
    ap.add_argument("--grid", default="1,1,1")
    ap.add_argument("--in", dest="in_file", help="input f32 file (h*w*c floats, [y][x][c]); default random")
    ap.add_argument("--wfile", dest="w_file", help="weight f32 file (kh*kw*c floats, [ky][kx][c]); default random")
    ap.add_argument("--out", dest="out_file", help="save full out buffer locally")
    ap.add_argument("--row", type=int, default=0, help="for --compare: output y row (reference only)")
    ap.add_argument("--random", action="store_true", help="generate random in/w (numpy) if no files")
    ap.add_argument("--compare", action="store_true", help="compare dispatch row vs NumPy (f32)")
    ap.add_argument("--skip-ensure", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    args.set_param = [(s.split("=")[0], int(s.split("=")[1])) for s in args.set_param]

    in_bytes = args.h * args.w * args.c * 4
    w_bytes = args.kh * args.kw * args.c * 4
    if not args.skip_ensure:
        ensure_device()

    local = "/tmp/dwraw_run"
    os.makedirs(local, exist_ok=True)
    inp_np = wt_np = None
    if args.in_file:
        push(args.in_file, f"{DWR}/in.bin")
        with open(args.in_file, "rb") as f:
            raw_in = f.read()
    elif args.random:
        import numpy as np
        rng = np.random.default_rng(1234)
        inp_np = rng.standard_normal((args.h, args.w, args.c)).astype(np.float32)
        raw_in = inp_np.tobytes()
        open(f"{local}/in.bin", "wb").write(raw_in)
        push(f"{local}/in.bin", f"{DWR}/in.bin")
    else:
        raw_in = b"\x00" * in_bytes
    if args.w_file:
        push(args.w_file, f"{DWR}/w.bin")
        with open(args.w_file, "rb") as f:
            raw_w = f.read()
    elif args.random:
        import numpy as np
        rng = np.random.default_rng(5678)
        wt_np = rng.standard_normal((args.kh, args.kw, args.c)).astype(np.float32)
        raw_w = wt_np.tobytes()
        open(f"{local}/w.bin", "wb").write(raw_w)
        push(f"{local}/w.bin", f"{DWR}/w.bin")
    else:
        raw_w = b"\x00" * w_bytes

    n_in = max(in_bytes, w_bytes)
    plan = plan_text(args, n_in, max(in_bytes, w_bytes))
    open(f"{local}/dwconv.plan", "w").write(plan)
    push(f"{local}/dwconv.plan", f"{DWR}/dwconv.plan")
    out_remote = f"{DWR}/cs/dwconv.out"
    cmd = (f"./xmnpu_kgraph_run_dw --elf-dir {DWR} --plan {DWR}/dwconv.plan "
           f"--in-file in:{DWR}/in.bin --in-file w:{DWR}/w.bin --out-file out:{out_remote}")
    out, rc = run_dev(cmd)
    if args.verbose:
        print(out)
    if rc != 0:
        print(out)
        sys.exit(f"kernel run failed rc={rc} (hang => StreamSync=10 timeout; avoid p5>1)")
    data = subprocess.run(["adb", "-s", SERIAL, "exec-out", f"su -c 'cat {out_remote}'"],
                          capture_output=True, timeout=60).stdout
    if not data:
        sys.exit("no out bytes returned")
    if args.out_file:
        open(args.out_file, "wb").write(data)
    print(f"ran: c={args.c} h={args.h} w={args.w} kh={args.kh} kw={args.kw} pad={args.pad} "
          f"block={args.block} dispatch={args.dispatch} rc={rc} out_bytes={len(data)}")
    if args.verbose:
        for line in out.splitlines():
            if line.startswith("buf ") or "launch" in line:
                print("  " + line)
    if args.compare:
        import numpy as np
        if inp_np is None:
            inp_np = np.frombuffer(raw_in[:in_bytes], dtype=np.float32).reshape(args.h, args.w, args.c)
        if wt_np is None:
            wt_np = np.frombuffer(raw_w[:w_bytes], dtype=np.float32).reshape(args.kh, args.kw, args.c)
        o = np.frombuffer(data, dtype=np.float32)
        # dispatch=(n0,n1,n2) are block COUNTS; block (b0,b1) writes pixel b0*32+b1 (elements *C)
        n0, n1 = [int(t) for t in args.dispatch.split(",")[:2]]
        reftab = {}
        res = []
        for b0 in range(n0):
            for b1 in range(n1):
                pix = b0 * 32 + b1
                y, x = divmod(pix, args.w)
                if y != args.row or pix * args.c + args.c > len(o):
                    continue
                got = o[pix * args.c:(pix + 1) * args.c].reshape(1, args.c)
                if y not in reftab:
                    reftab[y] = ref_row(args.c, args.h, args.w, args.kh, args.kw, args.pad, y, inp_np, wt_np)
                ref = reftab[y][x:x + 1]
                res.append((x, float(np.max(np.abs(got - ref)))))
        print(f"compare row y={args.row}: maxdiff per x = {[f'{x}:{d:.3g}' for x, d in res]}")
        if res:
            print(f"  worst={max(d for _, d in res):.3g}  exact={all(d == 0 for _, d in res)}")


if __name__ == "__main__":
    main()
