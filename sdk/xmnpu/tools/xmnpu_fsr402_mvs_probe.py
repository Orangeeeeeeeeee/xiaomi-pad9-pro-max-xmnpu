#!/usr/bin/env python3
"""闭合 MVS 核心未知量的小探针（task-3 kc-mvs）：
  1) bench: DemoAdd f32 copy/add/mul 多 block 行数缩放，测 512-lane ALU 的边际代价
     （copy vs add/mul 同 R 的时间差 → 每条 602 ALU 指令成本；无 FMA 则 MAC=2 条）。
  2) gather_chunk: 全宽 W2=960 的 CT2D 分块 gather（W2 每块 32 → K=64），验证分块内容
     与参考逐字节一致（K>64 不可能，见 gather_kprobe）。
  3) tma_shape: 改 A 描述符张量形状（P1/P2/P3）观察 TMA 是否可按“形状错配”做重复/广播
     （若某形状出现周期重复→零 stride 广播替代；否则结论=不可用）。
用法: tools/mlvenv/bin/python tools/xmnpu_fsr402_mvs_probe.py <bench|gather_chunk|tma_shape|all>
"""
from __future__ import annotations
import argparse, json, os, re, sys, tempfile
import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(WS, "tools"))
import xmnpu_kernels_tile as KT
import xmnpu_kernels_tile_test as PT

SERIAL = "192.168.233.158:5555"
ELFS = os.path.join(WS, "artifacts/xmnpu/tile/elfs")
OUTDIR = os.path.join(WS, "artifacts/xmnpu/mvs_probe")
os.makedirs(OUTDIR, exist_ok=True)


def run_raw(elf, args, tag, tmpdir=None):
    out, rc = PT.run_elf(SERIAL, elf, args, remote_name=f"mvs_{tag}.elf", timeout=40)
    ms = [float(x) for x in re.findall(r"\(([0-9.]+) ms\)", out)]
    b_launch = [l.strip() for l in out.splitlines() if "Launch" in l or "StreamSync" in l]
    return out, rc, ms, b_launch


def bench():
    res = []
    for dt, ops, rows_list in (("f32", ("copy", "add", "mul"), (1, 256, 1024, 4096)),
                               ("f16", ("copy", "add"), (1, 1024, 4096, 16384))):
        for op in ops:
            elf = os.path.join(ELFS, f"demo_add_{dt}_{op}.elf")
            for rows in rows_list:
                n = rows * 512 * KT.DTYPES[dt]["elem"]
                args = (f"--kernel {KT.KERNEL} --buf A:{n}:zero --buf B:{n}:zero --buf C:{n}:out "
                        f"--arg tma:A:{KT.DTYPES[dt]['tma_fmt']}:0:512,{rows},1:512,{rows},1,1:512,1,1,1 "
                        f"--arg tma:B:{KT.DTYPES[dt]['tma_fmt']}:1:512,{rows},1:512,{rows},1,1:512,1,1,1 "
                        f"--arg tma:C:{KT.DTYPES[dt]['tma_fmt']}:2:512,{rows},1:512,{rows},1,1:512,1,1,1 "
                        f"--arg u32:0 --arg u32:0 --arg u32:0 --shared 0x20000 --dispatch {rows} "
                        f"--block 512 --traversal 0 --iters 20").split()
                out, rc, ms, bl = run_raw(elf, args, f"bench_{dt}_{op}_r{rows}")
                # 丢掉前 3 个 warmup
                tail = ms[3:] if len(ms) > 3 else ms
                avg = sum(tail) / len(tail) if tail else None
                rec = dict(dtype=dt, op=op, rows=rows, bytes=n, iters=len(ms),
                           ms_avg=round(avg, 4) if avg else None,
                           ms_first=ms[:3], sync=(bl[0] if bl else ""),
                           MBps_per_buf=round(n / (avg * 1e3), 2) if avg else None)
                res.append(rec)
                print(json.dumps(rec))
    open(os.path.join(OUTDIR, "bench.json"), "w").write(json.dumps(res, indent=1))


def gather_chunk():
    """CT2D 分块 gather：conv 输出 [H2,W2,4,cout] f16；每块 32 W2 × 2 ky = K64。
    模拟 W2=960 的最后一块（x2=928..959），H2=8，cout=8（inner=16 f16）。"""
    import xmnpu_graph_compiler as GC
    H2, W2, cout = 8, 960, 8
    chunk = 32
    c = 29  # 最后一块（不含尾块）
    x2_0 = c * chunk
    rng = np.random.default_rng(7)
    # conv 输出布局 [H2,W2,4(g=ky*2+kx),cout]；用可读模式便于校验
    ph = (np.arange(H2 * W2 * 4 * cout) % 61 - 30).astype(np.float16).reshape(H2, W2, 4, cout)
    data = ph.tobytes()
    # 期望块布局 [H2, ky, 32 x2, kx, cout]（= [H2,64 inner_slices, 2cout]）
    ref = np.empty((H2, 2, chunk, 2, cout), dtype=np.float16)
    ref[:] = ph[:, x2_0:x2_0 + chunk, :, :].reshape(H2, chunk, 2, 2, cout).transpose(0, 2, 1, 3, 4)
    K = 64
    inner = 2 * cout
    idx = np.empty(K, dtype="<i4")
    for j in range(K):
        ky, dx = j // chunk, j % chunk
        idx[j] = (x2_0 + dx) * 2 + ky
    ir = {"inputs": [{"name": "d", "bytes": len(data), "init": "hex:" + data.hex()}],
          "nodes": [{"op": "gather", "in": ["d"], "out": "o", "dims": [H2, 2 * W2, inner],
                     "axis": 1, "K": K, "dtype": "f16", "idx_hex": idx.tobytes().hex()}],
          "outputs": ["o"]}
    comp = GC.compile_graph(ir)
    env = GC.interpret(ir, comp)
    got_h = np.frombuffer(env["o"], dtype=np.float16, count=ref.size).reshape(H2, K, inner)
    ok_host = np.array_equal(got_h.view(np.uint16), ref.reshape(H2, K, inner).view(np.uint16))
    print("host interpret chunk exact:", ok_host)
    case_dir = os.path.join(OUTDIR, "chunk")
    os.makedirs(case_dir, exist_ok=True)
    open(os.path.join(case_dir, "plan.xkg"), "w").write(comp["plan"])
    for bn, b in comp["bufs"].items():
        if b["init"].startswith("hex:"):
            raw = bytes.fromhex(b["init"][4:])
            open(os.path.join(case_dir, bn + ".bin"), "wb").write(raw + b"\x00" * (b["size"] - len(raw)))
    rem = "/data/local/tmp/fsr4_npu/mvs_probe"
    PT.adb(SERIAL, ["shell", "mkdir -p " + rem], timeout=30)
    PT.adb_push(SERIAL, os.path.join(WS, "tools/npu/out/xmnpu_kgraph_run"), "/data/local/tmp/fsr4_npu/xmnpu/xmnpu_kgraph_run")
    PT.adb_push(SERIAL, os.path.join(WS, "artifacts/mac-analysis/kernels/elf30_gatherFloat.elf"),
                "/data/local/tmp/fsr4_npu/xmnpu/elf30_gatherFloat.elf")
    PT.adb_push(SERIAL, os.path.join(case_dir, "plan.xkg"), rem + "/plan.xkg")
    inf = []
    for bn in comp["bufs"]:
        if os.path.exists(os.path.join(case_dir, bn + ".bin")):
            PT.adb_push(SERIAL, os.path.join(case_dir, bn + ".bin"), rem + "/" + bn + ".bin")
            inf.append("--in-file " + bn + ":" + bn + ".bin")
    # 用 runner kgraph；锁 + 超时
    inner_sh = ("{ flock -x 0; cd %s && LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64 "
                "timeout 30 /data/local/tmp/fsr4_npu/xmnpu/xmnpu_kgraph_run --plan plan.xkg "
                "--elf-dir /data/local/tmp/fsr4_npu/xmnpu %s --out-file o:out_o.bin; } "
                "0< /data/local/tmp/fsr4_npu/.devlock" % (rem, " ".join(inf)))
    r = PT.adb(SERIAL, ["shell", 'su -c %s' % json.dumps(inner_sh)], timeout=60)
    print("device log tail:", (r.stdout + r.stderr).decode(errors="replace").strip().splitlines()[-5:])
    gl = os.path.join(case_dir, "out_o.bin")
    PT.adb_pull_cat(SERIAL, rem + "/out_o.bin", gl)
    got = np.frombuffer(open(gl, "rb").read(), dtype=np.float16, count=ref.size).reshape(H2, K, inner)
    ok_dev = np.array_equal(got.view(np.uint16), ref.reshape(H2, K, inner).view(np.uint16))
    nd = int(np.count_nonzero(got.view(np.uint16) != ref.reshape(H2, K, inner).view(np.uint16)))
    print(f"device chunk gather W2={W2} chunk={c} K={K} H2={H2}: exact={ok_dev} ndiff={nd}/{ref.size}")


def tma_shape():
    """测试 TMA 描述符“张量形状错配”是否产生重复/广播，而非连续读取。
    A 缓冲=512 f32 模式值 0..511；B=0；DemoAdd add（C=A'+B 应为 A）。
    变体：A 张量形状 (P1/P2) 与 box P3={512,1,1,1} 不一致。"""
    dt = "f32"
    elf = os.path.join(ELFS, "demo_add_f32_add.elf")
    n = 512 * 4
    a = np.arange(512, dtype=np.float32)
    b = np.zeros(512, dtype=np.float32)
    tmp = tempfile.mkdtemp(prefix="mvs_shape_")
    fa, fb = os.path.join(tmp, "a.bin"), os.path.join(tmp, "b.bin")
    open(fa, "wb").write(a.tobytes())
    open(fb, "wb").write(b.tobytes())
    PT.adb_push(SERIAL, fa, PT.REMOTE + "/a.bin")
    PT.adb_push(SERIAL, fb, PT.REMOTE + "/b.bin")
    variants = {
        "base_512_1": (512, 1),
        "shape_4_128": (4, 128),
        "shape_1_512": (1, 512),
        "shape_4_1_shortbuf": (4, 1),
        "shape_128_4": (128, 4),
    }
    out_rows = []
    for tag, (w, r) in variants.items():
        p1 = f"{w},{r},1"
        p2 = f"{w},{r},1,1"
        p3 = "512,1,1,1"
        args = (f"--kernel {KT.KERNEL} --buf A:{n}:zero --buf B:{n}:zero --buf C:{n}:out "
                f"--in-file A:a.bin --in-file B:b.bin "
                f"--arg tma:A:3:0:{p1}:{p2}:{p3} "
                f"--arg tma:B:3:1:512,1,1:512,1,1,1:512,1,1,1 "
                f"--arg tma:C:3:2:512,1,1:512,1,1,1:512,1,1,1 "
                f"--arg u32:0 --arg u32:0 --arg u32:0 --shared 0x20000 --dispatch 1 "
                f"--block 512 --traversal 0 --out-file C:c.bin").split()
        out, rc, ms, bl = run_raw(elf, args, f"shape_{tag}")
        gl = os.path.join(tmp, f"c_{tag}.bin")
        try:
            PT.adb_pull_cat(SERIAL, PT.REMOTE + "/c.bin", gl)
            got = np.frombuffer(open(gl, "rb").read(), dtype=np.float32, count=512)
            exact = bool(np.array_equal(got, a))
            # 找周期/首 16 值
            first = [round(float(v), 2) for v in got[:8]]
            uniq = int(len(np.unique(got)))
        except Exception as e:
            exact, first, uniq = False, str(e), -1
        rec = dict(tag=tag, shape=[w, r], exact=exact, first8=first, uniq=uniq,
                   sync=(bl[0] if bl else ""))
        out_rows.append(rec)
        print(json.dumps(rec))
    open(os.path.join(OUTDIR, "tma_shape.json"), "w").write(json.dumps(out_rows, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("bench", "gather_chunk", "tma_shape", "all"))
    a = ap.parse_args()
    if a.what in ("bench", "all"):
        bench()
    if a.what in ("gather_chunk", "all"):
        gather_chunk()
    if a.what in ("tma_shape", "all"):
        tma_shape()


if __name__ == "__main__":
    main()
