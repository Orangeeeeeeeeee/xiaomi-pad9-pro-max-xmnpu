#!/usr/bin/env python3
"""CT2D 单 conv(OC=4*cout)+单 gather 交错写回的 gather 置换探针。

  conv 输出 buffer 布局 [H2, W2, 4, cout]（组序 g=ky*2+kx，由 OC=4*cout 的
  1x1 conv 权重堆叠得到），按 [H2, 2*W2, 2*cout] 视图做一次 gather
  （像素-slice i=x2*2+ky，slice 内容=(kx,cout)，K=2*W2）：
    dims=[H2, 2*W2, 2*cout], axis=1, K=2*W2,
    idx[j] = (j % W2)*2 + (j // W2)  (j = ky*W2 + x2)
  输出线性字节 == [2*H2, 2*W2, cout]（ky 行交错；kx 通过 slice 内容 (kx,cout)
  已连续交错）。
真机实测 gather thdblk={32,K,1}：K=64 PASS、K=128 FAIL → 仅 W2<=32 可单 gather。
本脚本对一个随机 i8 buffer 做 gather，离线 GC.interpret 自检，并可 --device 真机跑。
用法: tools/mlvenv/bin/python tools/xmnpu_fsr402_ct2d_interleave_probe.py [--device] [--cout 16] [--w2 32]
"""
import argparse
import os
import subprocess
import sys
import numpy as np
WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(WS, "tools"))
import xmnpu_graph_compiler as GC  # noqa: E402

ADB = os.environ.get("ADB", "/usr/bin/adb")
SERIAL = os.environ.get("SERIAL", "192.168.233.158:5555")
RUNNER = os.path.join(WS, "tools/npu/out/xmnpu_kgraph_run")
GATHER_ELF = os.path.join(WS, "artifacts/mac-analysis/kernels/elf30_gatherFloat.elf")
DEV_ROOT = "/data/local/tmp/fsr4_npu/xmnpu"
DEV_LOCK = "/data/local/tmp/fsr4_npu/.devlock"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cout", type=int, default=16)
    ap.add_argument("--h2", type=int, default=20)
    ap.add_argument("--w2", type=int, default=32)
    ap.add_argument("--device", action="store_true")
    a = ap.parse_args()
    H2, W2, cout = a.h2, a.w2, a.cout
    # conv output [H2,W2,4,cout] with channel groups g=ky*2+kx -> view [H2, 2W2, 2*cout]
    # where PIXEL-SLICE index i = x2*2 + ky and slice content = (kx,cout)=2*cout elems.
    # Gather K = 2*W2 slices, idx[j] = (j % W2)*2 + j//W2  (j = ky*W2 + x2)
    # -> output linear = [2H2, 2W2, cout] (ky rows interleaved, kx already contiguous).
    K = 2 * W2
    idx = np.empty(K, dtype="<i4")
    for j in range(K):
        idx[j] = (j % W2) * 2 + (j // W2)
    rng = np.random.default_rng(1234)
    ph = rng.integers(-128, 128, size=(H2, W2, 2, 2, cout), dtype=np.int8)
    data = ph.tobytes()
    d4 = ph.reshape(H2, W2, 4, cout)
    ref = np.empty((2 * H2, 2 * W2, cout), dtype=np.int8)
    for ky in range(2):
        for kx in range(2):
            ref[ky::2, kx::2, :] = d4[:, :, ky * 2 + kx, :]
    ir = {"inputs": [{"name": "d", "bytes": len(data), "init": "hex:" + data.hex()}],
          "nodes": [{"op": "gather", "in": ["d"], "out": "o", "dims": [H2, 2 * W2, 2 * cout],
                     "axis": 1, "K": K, "dtype": "i8", "idx_hex": idx.tobytes().hex()}],
          "outputs": ["o"]}
    comp = GC.compile_graph(ir)
    env = GC.interpret(ir, comp)
    got = np.frombuffer(env["o"], dtype=np.int8, count=ref.size).reshape(ref.shape)
    ok_host = np.array_equal(got, ref)
    print("host GC.interpret gather dims=%s axis=1 K=%d idx[:8]=%s: exact=%s" % (
        [H2, 2 * W2, 2 * cout], K, idx[:8].tolist(), ok_host))
    if not ok_host:
        sys.exit(1)
    if not a.device:
        return
    case_dir = os.path.join(WS, "artifacts/xmnpu/fsr402_ct2d_probe")
    os.makedirs(case_dir, exist_ok=True)
    open(os.path.join(case_dir, "ct2d.plan"), "w").write(comp["plan"])
    in_files = []
    for bn, b in comp["bufs"].items():
        if b["init"].startswith("hex:"):
            raw = bytes.fromhex(b["init"][4:])
            p = os.path.join(case_dir, bn + ".bin")
            open(p, "wb").write(raw + b"\x00" * (b["size"] - len(raw)))
            in_files.append(bn)
    def adb(*args, check=True):
        r = subprocess.run([ADB, "-s", SERIAL, *args], capture_output=True, text=True)
        if check and r.returncode != 0:
            print("ADB FAIL", args, r.stdout[-300:], r.stderr[-300:])
        return r
    rem = DEV_ROOT + "/fsr402_ct2d_probe"
    adb("shell", "mkdir -p " + rem, check=False)
    adb("push", RUNNER, DEV_ROOT + "/xmnpu_kgraph_run")
    adb("push", GATHER_ELF, DEV_ROOT + "/elf30_gatherFloat.elf")
    adb("push", os.path.join(case_dir, "ct2d.plan"), rem + "/plan.xkg")
    args = []
    for bn in in_files:
        adb("push", os.path.join(case_dir, bn + ".bin"), rem + "/" + bn + ".bin")
        args += ["--in-file", "%s:%s.bin" % (bn, bn)]
    args += ["--out-file", "o:out_o.bin"]
    sh = ('su -c "{ flock -x 0; cd %s && LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64 '
          'timeout 30 ../xmnpu_kgraph_run --plan plan.xkg --elf-dir .. %s; } 0< %s"'
          % (rem, " ".join(args), DEV_LOCK))
    r = adb("shell", sh, check=False)
    log = (r.stdout + r.stderr).strip().splitlines()
    print("device log:", " | ".join(log[-12:]))
    out_local = os.path.join(case_dir, "out_o.bin")
    if os.path.exists(out_local):
        os.remove(out_local)
    adb("pull", rem + "/out_o.bin", out_local, check=False)
    if not os.path.exists(out_local):
        print("FAIL: no device output pulled")
        sys.exit(1)
    dev = np.frombuffer(open(out_local, "rb").read(), dtype=np.int8, count=ref.size).reshape(ref.shape)
    nd = int(np.count_nonzero(dev != ref))
    print("device gather permute vs numpy CT2D interleave: exact=%s ndiff=%d/%d" % (nd == 0, nd, ref.size))

if __name__ == "__main__":
    main()
