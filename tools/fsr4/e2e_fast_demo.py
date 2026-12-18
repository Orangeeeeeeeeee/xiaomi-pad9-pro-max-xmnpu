#!/usr/bin/env python3
"""FSR4 4.0.2 fast-chain (14-pass) high-res real-photo end-to-end demo (task-31).

Pipeline (all on device 192.168.233.158:5555):
  1. GPU pre   : Mali Vulkan compute (tools/fsr4/prepost_glsl/pre.glsl, driven by
                 prepost_gl.DeviceRunner) : LR RGB f16 texture -> features [H,W,7] f16
  2. NPU chain : 玄戒O3 NPU, fast 14-pass chain (tools/xmnpu_fsr402_fast.py, imported
                 read-only) : features [H,W,7] f16 -> pass 13 output [H,W,8] f16.
                 * 480x360   : single plan > limit -> split@9 (A p00..p09 / B p10..p13)
                 * 640x480   : single plan (compiled 17735 nodes, arena-packed)
                 * 320x240   : single plan (for comparison with exact route task-29)
                 The plan text is compiled host-side, pushed to
                 /data/local/tmp/fsr4_npu/e2e_fast_demo/ ; the input buffer "x"
                 is replaced per frame (x.bin push), runner output out_p13.bin pulled.
  3. GPU post  : Mali Vulkan compute (post.glsl) : final RGB + history/recurrent.
  Reference    : host fx_prepost_ref pre + fsr4_ref.run_model + post (fp16 semantics).

Notes:
  * Per-frame NPU runner invocation includes graph instantiate (one per 3000-node
    segment) + launch; both are recorded.  `--split-nodes 3000 --no-inspect` is added
    when compiled nodes > 4096 (runner limit ~7.1k nodes / 1.62 MB arg bytes).
  * The 14-pass chain is an *approximate* chain (xmnpu_fsr402_approx route), so
    NPU-vs-model on the same x is NOT bit-exact by design; compare PSNR to the exact
    route numbers in notes/xmnpu-fsr402-fast.md and artifacts/xmnpu/fsr402_e2e/.
  * Serial access to the device is guarded by flock on /data/local/tmp/fsr4_npu/.devlock
    (inside su -c on device); the GPU pre/post runner uses the same lock.
  * Only /data/local/tmp/fsr4_npu/e2e_fast_demo and /tmp are written on device.
"""
import argparse
import json
import os
import re
import shutil
import sys
import tarfile
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_WS = os.path.dirname(os.path.dirname(_HERE))
for _p in (_HERE, os.path.join(_WS, "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import e2e_demo as E  # noqa: E402  (import only)
import prepost_gl as G  # noqa: E402
import fx_prepost_ref as F  # noqa: E402

F16 = np.float16
F32 = np.float32

WS = _WS
ART = os.path.join(WS, "artifacts", "xmnpu", "fsr402_e2e_fast")
TMP = os.path.join(ART, "tmp")
DEV_ROOT = "/data/local/tmp/fsr4_npu/e2e_fast_demo"
DEV_LOCK = "/data/local/tmp/fsr4_npu/.devlock"

PROFILES = {
    # profile -> (W, H), default source, split_after (None = single plan), note
    "320x240": {"hw": (320, 240), "source": "auto", "split_after": None,
                "note": "Starve_Photo game art (compare with task-29 exact route 83.91 dB)"},
    "480x360": {"hw": (480, 360),
                "source": "adb:/sdcard/DCIM/Screenshots/Screenshot_2026-12-15-10-00-27-913_io.github.ccch1mneyyy.dsh_app.jpg",
                "split_after": 9,
                "note": "dsh_app text UI screenshot, split@9 plan (A p00..p09 / B p10..p13)"},
    "640x480": {"hw": (640, 480),
                "source": "adb:/sdcard/DCIM/Screenshots/Screenshot_2026-12-06-23-36-23-238_com.tencent.dontstarve.jpg",
                "split_after": None,
                "note": "Don't Starve QR-code + text screenshot, single arena plan"},
}

_RE_INST = re.compile(r"midaGraphInstantiate -> (\d+).*?\(([\d.]+) ms\)")
_RE_LAUNCH = re.compile(r"LaunchGraphAsync=(\d+) StreamSync=(\d+) DeviceSync=(\d+) \(([\d.]+) ms\)")
_RE_GL = re.compile(r"graph-launch nodes=(\d+) iters=(\d+) avg=([\d.]+) ms")
_RE_WROTE = re.compile(r"wrote (\S+) <- buf (\S+) \((\d+) bytes\)")
_RE_PLAN = re.compile(r"plan: plan\.xkg nodes=(\d+) edges=(\d+) bufs=(\d+)")
_RE_EXIT = re.compile(r"RUNNER_EXIT=(\d+)")


def parse_fast_log(log):
    """Parse xmnpu_kgraph_run output.

    The runner splits a graph into segments of `--split-nodes` nodes; each segment
    gets its own graph/exec: one `midaGraphInstantiate` line and one
    `LaunchGraphAsync` line per segment.  `graph-launch ... avg` is the sum of all
    segment launch times for one full graph invocation (iters=1).
    """
    insts = [float(m.group(2)) for m in _RE_INST.finditer(log)]
    launches = [(int(m.group(1)), int(m.group(2)), int(m.group(3)), float(m.group(4)))
                for m in _RE_LAUNCH.finditer(log)]
    gl = _RE_GL.search(log)
    plan = _RE_PLAN.search(log)
    wrote = _RE_WROTE.search(log)
    ex = _RE_EXIT.search(log)
    out = {
        "instantiate_count": len(insts),
        "instantiate_ms": round(sum(insts), 2),
        "instantiate_first_ms": round(insts[0], 2) if insts else None,
        "instantiate_last_ms": round(insts[-1], 2) if insts else None,
        "instantiate_each_ms": [round(v, 2) for v in insts],
        "launch_count": len(launches),
        "launch_sum_ms": round(sum(l[3] for l in launches), 2),
        "launch_avg_ms": round(float(gl.group(3)), 2) if gl else (
            round(sum(l[3] for l in launches) / len(launches), 2) if launches else None),
        "launch_each_ms": [round(l[3], 2) for l in launches],
        "graph_nodes": int(gl.group(1)) if gl else (int(plan.group(1)) if plan else None),
        "graph_iters": int(gl.group(2)) if gl else None,
        "plan_nodes": int(plan.group(1)) if plan else None,
        "plan_edges": int(plan.group(2)) if plan else None,
        "plan_bufs": int(plan.group(3)) if plan else None,
        "wrote": (wrote.group(1), wrote.group(2), int(wrote.group(3))) if wrote else None,
        "exit_code": int(ex.group(1)) if ex else None,
        "device_sync_ok": bool(launches) and all(l[2] == 0 for l in launches),
        "stream_sync_ok": bool(launches) and all(l[1] == 0 for l in launches),
        "log_bytes": len(log),
    }
    return out


def _adb_shell(script, timeout):
    r = E._adb("shell", script, check=False, timeout=timeout)
    return (r.stdout or "") + (r.stderr or "")


class FastChain:
    """Fast 14-pass chain on the NPU via xmnpu_kgraph_run (single or split@N plans)."""

    def __init__(self, shape_key, hw, work_root, split_after=None, timeout_s=1200):
        self.shape_key = shape_key
        self.H, self.W = int(hw[0]), int(hw[1])      # hw = (H, W)
        self.split_after = split_after
        self.timeout_s = int(timeout_s)
        self.local_root = os.path.join(work_root, "npu_fast")
        self.remote_root = DEV_ROOT
        self.remote = DEV_ROOT + "/" + shape_key
        self.prep = {}
        self.x_local = None
        self.x_buf_size = 0
        self.cross = []

    # -- device helpers ----------------------------------------------------
    def _run_plan(self, rem_dir, runner_rel, elf_dir_rel, extra=""):
        sh = ("su -c '{ flock -x 0; cd %s && "
              "LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64 "
              "timeout %d %s --plan plan.xkg --elf-dir %s "
              "--in-list in_list.txt --out-list out_list.txt%s; echo RUNNER_EXIT=$?; } 0< %s'"
              % (rem_dir, self.timeout_s, runner_rel, elf_dir_rel, extra, DEV_LOCK))
        return _adb_shell(sh, self.timeout_s + 240)

    def _extra(self, compiled_nodes):
        return " --split-nodes 3000 --no-inspect" if compiled_nodes > 4096 else ""

    # -- host-side plan preparation + push ---------------------------------
    def prepare(self):
        import xmnpu_fsr402_fast as FAST
        self.FAST = FAST
        t_all = time.perf_counter()
        H, W = self.H, self.W
        d = self.local_root
        os.makedirs(d, exist_ok=True)
        split = self.split_after is not None
        prep = {
            "route": ("split@%d" % self.split_after) if split else "single",
            "split_after": self.split_after, "width": W, "height": H,
            "runner": FAST.RUNNER, "runner_md5": E._md5(FAST.RUNNER),
            "device_root": self.remote_root, "device_dir": self.remote,
        }
        x0 = np.zeros((H, W, 7), dtype=F16)
        t0 = time.perf_counter()
        if split:
            parts = FAST.build_chain_split_ir(x0, FAST.MODEL, split_after=self.split_after)
        else:
            parts = FAST.build_chain_ir(x0, FAST.MODEL)
        prep["build_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
        t0 = time.perf_counter()
        if split:
            compA, arenaA = FAST._compile_device(parts["A"])
            compB, arenaB = FAST._compile_device(parts["B"])
        else:
            comp, arena = FAST._compile_device(parts[0])
        prep["compile_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)

        names = set()
        emap = dict(FAST._elf_map(d))
        static_bytes = 0
        t0 = time.perf_counter()
        if split:
            da, db = os.path.join(d, "A"), os.path.join(d, "B")
            for dd in (da, db):
                shutil.rmtree(dd, ignore_errors=True)
                os.makedirs(dd, exist_ok=True)
            for dd, comp_ in ((da, compA), (db, compB)):
                with open(os.path.join(dd, "plan.xkg"), "w") as f:
                    f.write(comp_["plan"])
                if comp_.get("elem_elf"):
                    FAST.GC.write_elem_elf(comp_, dd)
                    emap[comp_["elem_elf"]] = os.path.join(dd, comp_["elem_elf"])
                names |= FAST._plan_elf_names(comp_["plan"])
            stA, stB = FAST._stats(parts["A"], compA), FAST._stats(parts["B"], compB)
            self._comp_nodes = {"A": stA["compiled_nodes"], "B": stB["compiled_nodes"]}
            cross = parts["A_cross"]
            self.cross = sorted(cross)

            # A: x + static weights -> cross (p02, p09)
            infilesA = FAST._emit_in_files(compA, da)
            tarA = os.path.join(da, "static_inputs.tar")
            with tarfile.open(tarA, "w") as tf:
                for n, fp in infilesA:
                    if n != "x":
                        tf.add(fp, arcname=n + ".bin")
            static_bytes += os.path.getsize(tarA)
            with open(os.path.join(da, "in_list.txt"), "w") as f:
                for n, fp in infilesA:            # includes x
                    f.write("%s %s.bin\n" % (n, n))
            with open(os.path.join(da, "out_list.txt"), "w") as f:
                for e in sorted(cross):
                    f.write("%s cross_p%02d.bin\n" % (cross[e], e))
            self.x_buf_size = int(compA["bufs"]["x"]["size"])

            # B: static weights + b_pNN (dynamic, written per frame) -> out_p13.bin
            infilesB = FAST._emit_in_files(compB, db)
            tarB = os.path.join(db, "static_inputs.tar")
            with tarfile.open(tarB, "w") as tf:
                for n, fp in infilesB:
                    tf.add(fp, arcname=n + ".bin")
            static_bytes += os.path.getsize(tarB)
            with open(os.path.join(db, "in_list.txt"), "w") as f:
                for n, fp in infilesB:
                    f.write("%s %s.bin\n" % (n, n))
                for nm, e in sorted(parts["B_ext"].items(), key=lambda kv: kv[1]):
                    f.write("%s b_p%02d.bin\n" % (nm, e))
            with open(os.path.join(db, "out_list.txt"), "w") as f:
                f.write("%s out_p13.bin\n" % parts["final"])
            self.da, self.db = da, db
            self.final_buf = parts["final"]
            self.dirs = {"A": da, "B": db}
        else:
            ir, pass_outs, _shapes = parts
            with open(os.path.join(d, "plan.xkg"), "w") as f:
                f.write(comp["plan"])
            if comp.get("elem_elf"):
                FAST.GC.write_elem_elf(comp, d)
                emap[comp["elem_elf"]] = os.path.join(d, comp["elem_elf"])
            names |= FAST._plan_elf_names(comp["plan"])
            st = FAST._stats(ir, comp)
            self._comp_nodes = {"S": st["compiled_nodes"]}
            infiles = FAST._emit_in_files(comp, d)
            tarS = os.path.join(d, "static_inputs.tar")
            with tarfile.open(tarS, "w") as tf:
                for n, fp in infiles:
                    if n != "x":
                        tf.add(fp, arcname=n + ".bin")
            static_bytes += os.path.getsize(tarS)
            with open(os.path.join(d, "in_list.txt"), "w") as f:
                for n, fp in infiles:             # includes x
                    f.write("%s %s.bin\n" % (n, n))
            with open(os.path.join(d, "out_list.txt"), "w") as f:
                f.write("%s out_p13.bin\n" % pass_outs[13])
            self.x_buf_size = int(comp["bufs"]["x"]["size"])
            self.final_buf = pass_outs[13]
            self.dirs = {"S": d}
        prep["local_prep_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)

        # ---- push runner + ELFs + plans + static inputs -------------------
        missing = [n for n in sorted(names) if not os.path.exists(emap.get(n, ""))]
        if missing:
            raise RuntimeError("missing local ELF(s): %r" % missing)
        t0 = time.perf_counter()
        E._adb("shell", "mkdir -p " + self.remote_root, check=False)
        E._adb("push", FAST.RUNNER, self.remote_root + "/xmnpu_kgraph_run", timeout=600)
        E._adb("shell", "chmod 755 %s/xmnpu_kgraph_run" % self.remote_root, check=False)
        for n in sorted(names):
            E._adb("push", emap[n], self.remote_root + "/" + n, timeout=600)
        E._adb("shell", "rm -rf " + self.remote, check=False)
        prep["push_elfs_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)

        t0 = time.perf_counter()
        if split:
            E._adb("shell", "mkdir -p %s/A %s/B" % (self.remote, self.remote), check=False)
            for sub in ("A", "B"):
                for fn in ("plan.xkg", "in_list.txt", "out_list.txt"):
                    E._adb("push", os.path.join(self.dirs[sub], fn),
                           self.remote + "/" + sub + "/" + fn, timeout=600)
            for sub in ("A", "B"):
                E._adb("push", os.path.join(self.dirs[sub], "static_inputs.tar"),
                       self.remote + "/" + sub + "/static_inputs.tar", timeout=900)
            prep["push_plan_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
            t0 = time.perf_counter()
            for sub in ("A", "B"):
                _adb_shell('su -c "cd %s/%s && tar -xf static_inputs.tar && rm static_inputs.tar"'
                           % (self.remote, sub), 900)
            prep["unpack_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
        else:
            E._adb("shell", "mkdir -p " + self.remote, check=False)
            for fn in ("plan.xkg", "in_list.txt", "out_list.txt"):
                E._adb("push", os.path.join(d, fn), self.remote + "/" + fn, timeout=600)
            E._adb("push", os.path.join(d, "static_inputs.tar"),
                   self.remote + "/static_inputs.tar", timeout=900)
            prep["push_plan_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
            t0 = time.perf_counter()
            _adb_shell('su -c "cd %s && tar -xf static_inputs.tar && rm static_inputs.tar"'
                       % self.remote, 900)
            prep["unpack_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)

        # ---- summary ------------------------------------------------------
        if split:
            prep.update({
                "nodes": int(stA["nodes"]) + int(stB["nodes"]),
                "compiled_nodes": int(stA["compiled_nodes"]) + int(stB["compiled_nodes"]),
                "plan_bytes": int(stA["plan_bytes"]) + int(stB["plan_bytes"]),
                "inputs": int(stA["inputs"]) + int(stB["inputs"]),
                "buffers": int(stA["buffers"]) + int(stB["buffers"]),
                "buffer_bytes": int(stA["buffer_bytes"]) + int(stB["buffer_bytes"]),
                "parts": {"A": stA, "B": stB},
                "arena": {"A": arenaA, "B": arenaB},
                "cross": {"p%02d" % e: cross[e] for e in sorted(cross)},
                "B_ext": dict(parts["B_ext"]),
            })
        else:
            prep.update({
                "nodes": int(st["nodes"]), "compiled_nodes": int(st["compiled_nodes"]),
                "plan_bytes": int(st["plan_bytes"]), "inputs": int(st["inputs"]),
                "buffers": int(st["buffers"]), "buffer_bytes": int(st["buffer_bytes"]),
                "parts": {"S": st}, "arena": {"S": arena},
            })
        prep.update({
            "elfs": sorted(names), "x_buf_size": int(self.x_buf_size),
            "static_tar_bytes": int(static_bytes),
            "pass13_out": self.final_buf,
            "out_bytes": int(H * W * 8 * 2),
            "split_nodes_flag": {k: self._extra(v) for k, v in self._comp_nodes.items()},
        })
        prep["prepare_total_ms"] = round((time.perf_counter() - t_all) * 1000.0, 1)
        self.prep = prep
        return prep

    # -- per-frame run ------------------------------------------------------
    def run_frame(self, x_f16, tag="f0", log_dir=None):
        x = np.ascontiguousarray(x_f16, dtype=F16)
        if x.shape != (self.H, self.W, 7):
            raise ValueError("x shape %r != %r" % (x.shape, (self.H, self.W, 7)))
        raw_x = x.tobytes()
        if len(raw_x) > self.x_buf_size:
            raise ValueError("x bytes %d > x_buf_size %d" % (len(raw_x), self.x_buf_size))
        xb = raw_x + b"\x00" * (self.x_buf_size - len(raw_x))
        log_dir = log_dir or self.local_root
        os.makedirs(log_dir, exist_ok=True)
        t = {}
        if self.split_after is not None:
            remA, remB = self.remote + "/A", self.remote + "/B"
            da, db = self.da, self.db
            self.x_local = os.path.join(da, "x.bin")
            with open(self.x_local, "wb") as f:
                f.write(xb)
            t0 = time.perf_counter()
            E._adb("push", self.x_local, remA + "/x.bin", timeout=600)
            t1 = time.perf_counter()
            logA = self._run_plan(remA, "../../xmnpu_kgraph_run", "../..",
                                  self._extra(self._comp_nodes["A"]))
            t2 = time.perf_counter()
            with open(os.path.join(log_dir, tag + "_A.log"), "w") as f:
                f.write(logA)
            pA = parse_fast_log(logA)
            if not (pA["device_sync_ok"] and pA["exit_code"] in (0, None)):
                raise RuntimeError("plan A failed (exit=%r): %s" % (pA["exit_code"], logA[-700:]))
            t3 = time.perf_counter()
            for e in self.cross:
                lp = os.path.join(db, "b_p%02d.bin" % e)
                E._adb("pull", remA + "/cross_p%02d.bin" % e, lp, timeout=600)
                E._adb("push", lp, remB + "/b_p%02d.bin" % e, timeout=600)
            t4 = time.perf_counter()
            logB = self._run_plan(remB, "../../xmnpu_kgraph_run", "../..",
                                  self._extra(self._comp_nodes["B"]))
            t5 = time.perf_counter()
            with open(os.path.join(log_dir, tag + "_B.log"), "w") as f:
                f.write(logB)
            pB = parse_fast_log(logB)
            if not (pB["device_sync_ok"] and pB["exit_code"] in (0, None)):
                raise RuntimeError("plan B failed (exit=%r): %s" % (pB["exit_code"], logB[-700:]))
            dest = os.path.join(db, "out_p13.bin")
            if os.path.exists(dest):
                os.remove(dest)
            E._adb("pull", remB + "/out_p13.bin", dest, timeout=600)
            t6 = time.perf_counter()
            timings = {
                "route": "split@%d" % self.split_after,
                "push_x_ms": round((t1 - t0) * 1000.0, 1),
                "shell_A_ms": round((t2 - t1) * 1000.0, 1),
                "cross_transfer_ms": round((t4 - t3) * 1000.0, 1),
                "shell_B_ms": round((t5 - t4) * 1000.0, 1),
                "pull_out_ms": round((t6 - t5) * 1000.0, 1),
                "transfer_ms": round(((t1 - t0) + (t4 - t3) + (t6 - t5)) * 1000.0, 1),
                "device_total_ms": round((t6 - t0) * 1000.0, 1),
                "plans": {"A": pA, "B": pB},
            }
        else:
            rem = self.remote
            self.x_local = os.path.join(self.local_root, "x.bin")
            with open(self.x_local, "wb") as f:
                f.write(xb)
            t0 = time.perf_counter()
            E._adb("push", self.x_local, rem + "/x.bin", timeout=600)
            t1 = time.perf_counter()
            logS = self._run_plan(rem, "../xmnpu_kgraph_run", "..",
                                  self._extra(self._comp_nodes["S"]))
            t2 = time.perf_counter()
            with open(os.path.join(log_dir, tag + "_S.log"), "w") as f:
                f.write(logS)
            pS = parse_fast_log(logS)
            if not (pS["device_sync_ok"] and pS["exit_code"] in (0, None)):
                raise RuntimeError("plan failed (exit=%r): %s" % (pS["exit_code"], logS[-700:]))
            dest = os.path.join(self.local_root, "out_p13.bin")
            if os.path.exists(dest):
                os.remove(dest)
            E._adb("pull", rem + "/out_p13.bin", dest, timeout=600)
            t3 = time.perf_counter()
            timings = {
                "route": "single",
                "push_x_ms": round((t1 - t0) * 1000.0, 1),
                "shell_ms": round((t2 - t1) * 1000.0, 1),
                "pull_out_ms": round((t3 - t2) * 1000.0, 1),
                "transfer_ms": round(((t1 - t0) + (t3 - t2)) * 1000.0, 1),
                "device_total_ms": round((t3 - t0) * 1000.0, 1),
                "plans": {"S": pS},
            }
        plans = timings["plans"]
        timings["instantiate_ms"] = round(
            sum(p.get("instantiate_ms") or 0.0 for p in plans.values()), 2)
        timings["instantiate_last_ms"] = round(
            sum(p.get("instantiate_last_ms") or 0.0 for p in plans.values()), 2)
        timings["instantiate_count"] = int(
            sum(p.get("instantiate_count") or 0 for p in plans.values()))
        timings["launch_ms"] = round(
            sum(p.get("launch_avg_ms") or 0.0 for p in plans.values()), 2)
        timings["launch_sum_ms"] = round(
            sum(p.get("launch_sum_ms") or 0.0 for p in plans.values()), 2)
        timings["device_sync_ok"] = all(p.get("device_sync_ok") for p in plans.values())
        timings["stream_sync_ok"] = all(p.get("stream_sync_ok") for p in plans.values())
        timings["exit_codes"] = {k: p.get("exit_code") for k, p in plans.items()}
        timings["exit_ok"] = all(p.get("exit_code") in (0, None) for p in plans.values())
        timings["log_bytes"] = {k: p.get("log_bytes") for k, p in plans.items()}
        raw = open(dest, "rb").read()
        nbytes = int(self.H * self.W * 8 * 2)
        if len(raw) < nbytes:
            raise RuntimeError("short NPU output %s: %d < %d bytes" % (dest, len(raw), nbytes))
        mo = np.frombuffer(raw[:nbytes], dtype=F16).reshape(self.H, self.W, 8).copy()
        return mo, timings


# ---------------------------------------------------------------------------
# montage helpers
# ---------------------------------------------------------------------------
def _nearest_up(img, W, H):
    img = np.asarray(img, dtype=F32)
    h, w = img.shape[:2]
    ys = np.minimum((np.arange(H) * h // H), h - 1)
    xs = np.minimum((np.arange(W) * w // W), w - 1)
    return img[ys][:, xs]


def _hcat(imgs, gap=4):
    imgs = [np.asarray(im, dtype=F32) for im in imgs]
    h = max(im.shape[0] for im in imgs)
    out = []
    for i, im in enumerate(imgs):
        if im.shape[0] < h:
            im = np.concatenate([im, np.ones((h - im.shape[0], im.shape[1], 3), dtype=F32)], 0)
        out.append(im)
        if i < len(imgs) - 1:
            out.append(np.ones((h, gap, 3), dtype=F32))
    return np.concatenate(out, axis=1)


def _vcat(imgs, gap=4):
    imgs = [np.asarray(im, dtype=F32) for im in imgs]
    w = max(im.shape[1] for im in imgs)
    out = []
    for i, im in enumerate(imgs):
        if im.shape[1] < w:
            im = np.concatenate([im, np.ones((im.shape[0], w - im.shape[1], 3), dtype=F32)], 1)
        out.append(im)
        if i < len(imgs) - 1:
            out.append(np.ones((gap, w, 3), dtype=F32))
    return np.concatenate(out, axis=0)


def _nearest_crop_zoom(img, W, H, cw, ch, scale):
    img = np.asarray(img, dtype=F32)
    x0 = max(0, (W - cw) // 2)
    y0 = max(0, (H - ch) // 2)
    crop = img[y0:y0 + ch, x0:x0 + cw]
    ys = np.minimum((np.arange(ch * scale) * ch // (ch * scale)), ch - 1)
    xs = np.minimum((np.arange(cw * scale) * cw // (cw * scale)), cw - 1)
    return crop[ys][:, xs]


# ---------------------------------------------------------------------------
# per-profile pipeline
# ---------------------------------------------------------------------------
def run_profile(profile, args, runner, model, dev_info, t_start=None):
    cfg = PROFILES[profile]
    W, H = cfg["hw"]
    wl, hl = W // 2, H // 2
    shape_key = "%dx%d" % (W, H)
    temporal = int(args.frames) == 3
    tag = args.tag or (shape_key + ("_temporal3" if temporal else ""))
    out_dir = os.path.join(args.out_dir or ART, tag)
    os.makedirs(out_dir, exist_ok=True)
    work = os.path.join(TMP, "fast_" + tag)
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work, exist_ok=True)

    source = args.source if args.source is not None else cfg["source"]
    lr0, hr_truth, src_info = E.load_frames_source(source, W, H, wl, hl)
    frames = E.build_frames(lr0, hl, wl, temporal)
    print("[e2e-fast %s] input: %s  frames=%d  route=%s"
          % (tag, src_info.get("kind"), len(frames), cfg["split_after"]))
    E._save_png(os.path.join(out_dir, "lr_input.png"), lr0)
    if hr_truth is not None:
        E._save_png(os.path.join(out_dir, "hr_truth.png"), hr_truth)

    pipe = F.FSR4PrePost(wl, hl, W, H, reset_on_first_frame=True)
    p0 = pipe.make_params(reset=True)
    tex_h, tex_w = p0.tex_hw
    npu = FastChain(shape_key, (H, W), work, split_after=cfg["split_after"],
                    timeout_s=args.npu_timeout)
    prep = npu.prepare()
    print("[e2e-fast %s] NPU prepared: route=%s nodes=%d plan_nodes=%d plan=%.2fMB "
          "static_tar=%.1fMB x_buf=%dB prepare=%.1fs"
          % (tag, prep["route"], prep["nodes"], prep["compiled_nodes"],
             prep["plan_bytes"] / 1e6, prep["static_tar_bytes"] / 1e6,
             prep["x_buf_size"], prep["prepare_total_ms"] / 1000.0))

    state_gpu_hist = np.zeros((tex_h, tex_w, 3), dtype=F16)
    state_gpu_rec = np.zeros((tex_h, tex_w, 4), dtype=F16)
    frame_stats = []
    panels = []
    for fi, spec in enumerate(frames):
        reset = bool(spec["reset"])
        color = np.asarray(spec["color_lr"], dtype=F32)
        color16 = color.astype(F16).astype(F32)       # fp16 texture values
        color16_lr = color16.astype(F16)
        vel16 = np.asarray(spec["velocity"], dtype=F16)
        vel_f32 = vel16.astype(F32)
        depth = np.asarray(spec["depth"], dtype=F32)
        p = pipe.make_params(reset=reset)
        sfx = ("_f%d" % fi) if len(frames) > 1 else ""

        # 1. GPU pre
        hist_in = np.zeros((tex_h, tex_w, 3), dtype=F16) if reset else state_gpu_hist
        rec_in = np.zeros((tex_h, tex_w, 4), dtype=F16) if reset else state_gpu_rec
        feats, reproj16, t_pre, wall_pre = E._gpu_pre(
            runner, p, color16_lr, depth, vel16, hist_in, rec_in,
            os.path.join(work, "gpu_pre_f%d" % fi), "f%d" % fi, repeat=args.repeat)
        x = feats[..., :7].astype(F16)

        # 2. NPU fast 14-pass chain
        mo_npu, tnpu = npu.run_frame(x, tag="f%d" % fi,
                                     log_dir=os.path.join(work, "npu_logs"))

        # 3. GPU post
        final_gpu, hist_gpu_out, rec_gpu_out, t_post, wall_post = E._gpu_post(
            runner, p, color16_lr, reproj16.astype(F16), mo_npu,
            os.path.join(work, "gpu_post_f%d" % fi), "f%d" % fi, repeat=args.repeat)

        # 4. host reference chain (exact model, fp16 semantics)
        t0 = time.perf_counter()
        ref = pipe.step(color16, depth=depth, velocity=vel_f32, reset=reset,
                        model_fn=lambda feats_: G.run_model(model, np.asarray(feats_, dtype=F16)))
        ref_chain_ms = (time.perf_counter() - t0) * 1000.0
        ref_pre = ref["pre"]
        ref_post = ref["post"]
        mo_ref = np.asarray(ref["model_output"])

        s = {"frame": fi, "reset": reset,
             "content_shift": list(spec.get("content_shift", (0, 0)))}
        s["gpu_pre"] = {"kernel_ms": t_pre.get("per_ms"), "total_ms": t_pre.get("total_ms"),
                        "wall_ms": round(wall_pre, 1), "device": t_pre.get("device"),
                        "repeat": t_pre.get("repeat")}
        s["npu"] = tnpu
        s["gpu_post"] = {"kernel_ms": t_post.get("per_ms"), "total_ms": t_post.get("total_ms"),
                         "wall_ms": round(wall_post, 1), "device": t_post.get("device"),
                         "repeat": t_post.get("repeat")}
        s["host_reference_chain_ms"] = round(ref_chain_ms, 1)
        s["features"] = G.cmp_tensor("features", x, np.asarray(ref_pre.features, dtype=F16))
        s["features"]["gpu_f32_max_abs"] = float(
            np.abs(feats[..., :7] - np.asarray(ref_pre.features, dtype=F32)).max())
        s["features"]["ch7_zero"] = bool(np.all(feats[..., 7] == 0.0))
        if s["features"]["f16_mismatch"] == 0:
            mo_ref_same_x = np.asarray(mo_ref, dtype=F16)
            s["npu_vs_model_same_x"] = G.cmp_tensor("npu_mo_vs_model", mo_npu, mo_ref_same_x)
            s["npu_vs_model_same_x"]["note"] = "reference features bit-identical to GPU features"
        else:
            t0 = time.perf_counter()
            mo_ref_same_x = np.asarray(G.run_model(model, x), dtype=F16)
            s["host_model_same_x_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
            s["npu_vs_model_same_x"] = G.cmp_tensor("npu_mo_vs_model", mo_npu, mo_ref_same_x)
            s["npu_vs_model_same_x"]["note"] = "host fsr4_ref.run_model on the GPU features x"
        s["npu_vs_model_same_x"]["psnr_db"] = E._psnr(mo_npu.astype(F32),
                                                      mo_ref_same_x.astype(F32))
        s["npu_vs_model_same_x"]["psnr_peak"] = 1.0
        s["npu_vs_ref_model"] = G.cmp_tensor("npu_mo_vs_refmodel", mo_npu,
                                             np.asarray(mo_ref, dtype=F16))
        s["npu_vs_ref_model"]["psnr_db"] = E._psnr(mo_npu.astype(F32),
                                                   np.asarray(mo_ref, dtype=F32))
        s["npu_output_stats"] = {"max": float(mo_npu.astype(F32).max()),
                                 "min": float(mo_npu.astype(F32).min())}

        # 5. oracle post (GPU post fed reference reprojected colour + reference model output)
        if not args.no_oracle_post:
            final_or, _h, _r, t_post_or, wall_post_or = E._gpu_post(
                runner, p, color16_lr,
                np.asarray(ref_pre.reprojected_color, dtype=F16),
                np.asarray(mo_ref, dtype=F16),
                os.path.join(work, "gpu_post_or_f%d" % fi), "or_f%d" % fi, repeat=args.repeat)
            s["gpu_post_oracle"] = {"kernel_ms": t_post_or.get("per_ms"),
                                    "wall_ms": round(wall_post_or, 1)}
            s["post_oracle_vs_ref"] = G.cmp_tensor(
                "post_oracle", final_or[..., :3], np.asarray(ref_post.final_color, dtype=F16))
            E._save_png(os.path.join(out_dir, "post_oracle_final%s.png" % sfx), final_or[..., :3])

        # 6. end-to-end final comparison + PSNRs
        final_ref_f16 = np.asarray(ref_post.final_color, dtype=F16)
        ref_f32 = np.asarray(ref_post.final_color, dtype=F32)
        e2e_f32 = final_gpu[..., :3].astype(F32)
        s["e2e_final_vs_ref"] = G.cmp_tensor("e2e_final", final_gpu[..., :3], final_ref_f16)
        d_e2e = np.abs(e2e_f32 - ref_f32)
        s["e2e_final_vs_ref"].update({
            "psnr_db": E._psnr(final_gpu[..., :3], ref_f32),
            "frac_gt_1e-2": float((d_e2e > 1e-2).mean()),
            "frac_gt_1e-3": float((d_e2e > 1e-3).mean()),
        })
        bil = G._bilinear_up(color16, W, H)
        psnr = {"e2e_vs_ref_db": s["e2e_final_vs_ref"]["psnr_db"],
                "ref_vs_bilinear_db": E._psnr(ref_f32, bil),
                "e2e_vs_bilinear_db": E._psnr(final_gpu[..., :3], bil)}
        unshifted = tuple(spec.get("content_shift", (0, 0))) == (0, 0)
        if hr_truth is not None and unshifted:
            psnr.update({"e2e_vs_hr_truth_db": E._psnr(final_gpu[..., :3], hr_truth),
                         "ref_vs_hr_truth_db": E._psnr(ref_f32, hr_truth),
                         "bilinear_vs_hr_truth_db": E._psnr(bil, hr_truth)})
        elif hr_truth is not None:
            psnr["hr_truth_note"] = (
                "skipped: frame content is shifted vs the base frame (content_shift=%s); "
                "hr_truth.png is aligned to frame 0"
                % (list(spec.get("content_shift", (0, 0))),))
        s["psnr"] = psnr
        s["history"] = G.cmp_tensor("history", hist_gpu_out[..., :3],
                                    np.asarray(ref_post.history_color, F16))
        s["recurrent"] = G.cmp_tensor("recurrent", rec_gpu_out,
                                      np.asarray(ref_post.recurrent, F16))
        s["pipeline_kernel_ms"] = round(
            (t_pre.get("per_ms") or 0.0) + (tnpu.get("instantiate_ms") or 0.0)
            + (tnpu.get("launch_ms") or 0.0) + (t_post.get("per_ms") or 0.0), 2)
        s["pipeline_wall_ms"] = round(wall_pre + tnpu["device_total_ms"] + wall_post, 1)

        E._save_png(os.path.join(out_dir, "e2e_final%s.png" % sfx), final_gpu[..., :3])
        E._save_png(os.path.join(out_dir, "ref_final%s.png" % sfx), ref_f32)
        E._save_png(os.path.join(out_dir, "bilinear%s.png" % sfx), bil)
        E._save_png(os.path.join(out_dir, "e2e_absdiff%s.png" % sfx),
                    np.clip(d_e2e * 16.0, 0.0, 1.0))
        panels.append({"bil": bil, "e2e": e2e_f32, "ref": ref_f32,
                       "abs": np.clip(d_e2e * 16.0, 0.0, 1.0),
                       "lr_nn": _nearest_up(color, W, H), "spec": spec})

        state_gpu_hist = hist_gpu_out[..., :3]
        state_gpu_rec = rec_gpu_out
        frame_stats.append(s)
        print("[e2e-fast %s] f%d reset=%s | pre %.3fms post %.3fms | NPU inst %.1fms (%d segs) "
              "launch %.1fms shellA %.0fms shellB %.0fms | feats mism=%d | npu-vs-model "
              "mism=%d psnr=%.1fdB | e2e-vs-ref psnr=%.1fdB max=%.3g"
              % (tag, fi, reset, t_pre.get("per_ms") or -1, t_post.get("per_ms") or -1,
                 tnpu.get("instantiate_ms") or -1, tnpu.get("instantiate_count") or 0,
                 tnpu.get("launch_ms") or -1,
                 tnpu.get("shell_A_ms") or tnpu.get("shell_ms") or 0,
                 tnpu.get("shell_B_ms") or 0,
                 s["features"]["f16_mismatch"], s["npu_vs_model_same_x"]["f16_mismatch"],
                 s["npu_vs_model_same_x"]["psnr_db"],
                 s["e2e_final_vs_ref"]["psnr_db"], s["e2e_final_vs_ref"]["max_abs"]))

    # ---- montage images ---------------------------------------------------
    montage_files = []
    try:
        def _save_montage(name, arr):
            E._save_png(os.path.join(out_dir, name), arr)
            montage_files.append(name)

        def _row(fi, with_lr=True):
            p = panels[fi]
            imgs = [_nearest_up(np.asarray(frames[fi]["color_lr"], dtype=F32), W, H), p["bil"],
                    p["e2e"], p["ref"], p["abs"]]
            return _hcat(imgs)

        # frame 0 / single-frame 3x2 grid (same layout as task-29: LR|bil|e2e / hr|ref|abs)
        p0_ = panels[0]
        top = _hcat([p0_["lr_nn"], p0_["bil"], p0_["e2e"]])
        bottom = _hcat([hr_truth if hr_truth is not None else p0_["ref"],
                        p0_["ref"], p0_["abs"]])
        _save_montage("montage_bilinear_e2e_hrtruth.png", _vcat([top, bottom]))
        # center 4-up zoom: bilinear | e2e | ref | hr_truth
        cw, ch = max(32, W // 4), max(32, H // 4)
        fourth = hr_truth if hr_truth is not None else p0_["lr_nn"]
        zoom = _hcat([_nearest_crop_zoom(im, W, H, cw, ch, 3)
                      for im in (p0_["bil"], p0_["e2e"], p0_["ref"], fourth)])
        _save_montage("zoom_center_bilinear_e2e_ref_hrtruth.png", zoom)
        if len(frames) > 1:
            _save_montage("montage_temporal_f1_f2.png", _vcat([_row(1), _row(2)]))
    except Exception as e:  # pragma: no cover - visual only
        print("[e2e-fast %s] montage failed: %s" % (tag, e))

    # ---- totals -----------------------------------------------------------
    n = len(frame_stats)
    t_end = time.perf_counter()
    totals = {
        "frames": n,
        "gpu_pre_kernel_ms": round(sum(f["gpu_pre"]["kernel_ms"] or 0.0 for f in frame_stats), 2),
        "gpu_pre_wall_ms": round(sum(f["gpu_pre"]["wall_ms"] for f in frame_stats), 1),
        "npu_instantiate_ms": round(sum(f["npu"]["instantiate_ms"] for f in frame_stats), 2),
        "npu_instantiate_last_ms": round(
            sum(f["npu"]["instantiate_last_ms"] for f in frame_stats), 2),
        "npu_launch_ms": round(sum(f["npu"]["launch_ms"] for f in frame_stats), 2),
        "npu_device_total_ms": round(sum(f["npu"]["device_total_ms"] for f in frame_stats), 1),
        "npu_transfer_ms": round(sum(f["npu"]["transfer_ms"] for f in frame_stats), 1),
        "gpu_post_kernel_ms": round(sum(f["gpu_post"]["kernel_ms"] or 0.0 for f in frame_stats), 2),
        "gpu_post_wall_ms": round(sum(f["gpu_post"]["wall_ms"] for f in frame_stats), 1),
        "pipeline_kernel_ms": round(sum(f["pipeline_kernel_ms"] for f in frame_stats), 2),
        "pipeline_wall_ms": round(sum(f["pipeline_wall_ms"] for f in frame_stats), 1),
        "host_reference_chain_ms": round(sum(f["host_reference_chain_ms"] for f in frame_stats), 1),
        "npu_prepare_total_ms": prep["prepare_total_ms"],
        "npu_prepare_build_ms": prep["build_ms"],
        "npu_prepare_compile_ms": prep["compile_ms"],
        "npu_prepare_push_ms": round(prep.get("push_elfs_ms", 0.0)
                                     + prep.get("push_plan_ms", 0.0)
                                     + prep.get("unpack_ms", 0.0), 1),
    }
    exact_ref = None
    try:
        top_exact = os.path.join(E.ART, "e2e_results.json")
        if os.path.exists(top_exact) and not temporal:
            ex = json.load(open(top_exact))
            if shape_key in ex:
                fs0 = ex[shape_key]["frame_summary"][0]
                exact_ref = {
                    "artifact": top_exact, "tag": shape_key,
                    "route": "task-29 exact full chain",
                    "nodes": ex[shape_key].get("nodes"),
                    "e2e_vs_ref_psnr_db": fs0.get("e2e_vs_ref_psnr_db"),
                    "e2e_vs_ref_max_abs": fs0.get("e2e_vs_ref_max_abs"),
                    "features_mismatch": fs0.get("features_mismatch"),
                    "npu_vs_model_mismatch": fs0.get("npu_vs_model_mismatch"),
                }
    except Exception:
        exact_ref = None

    rec = {
        "profile": tag,
        "shape": [W, H], "width": W, "height": H, "width_lr": wl, "height_lr": hl,
        "frames": n, "temporal": temporal,
        "route": prep["route"],
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "input": src_info,
        "device": dict(dev_info, gpu_name=(frame_stats[0]["gpu_pre"].get("device") or "")),
        "npu": {
            "route": prep["route"], "split_after": prep["split_after"],
            "nodes": prep["nodes"], "compiled_nodes": prep["compiled_nodes"],
            "plan_bytes": prep["plan_bytes"], "inputs": prep["inputs"],
            "buffers": prep["buffers"], "buffer_bytes": prep["buffer_bytes"],
            "elfs": prep["elfs"], "pass13_out": prep["pass13_out"],
            "runner_md5": prep["runner_md5"], "runner": prep["runner"],
            "x_buf_size": prep["x_buf_size"],
            "static_tar_bytes": prep["static_tar_bytes"],
            "device_dir": prep["device_dir"],
            "split_nodes_flag": prep["split_nodes_flag"],
        },
        "npu_prepare": prep,
        "frame_stats": frame_stats,
        "totals": totals,
        "exact_route_reference": exact_ref,
        "artifacts_dir": out_dir,
        "montages": montage_files,
        "outputs": {"e2e_final": "e2e_final*.png", "ref_final": "ref_final*.png",
                    "bilinear": "bilinear*.png",
                    "e2e_absdiff": "e2e_absdiff*.png (x16 gain)",
                    "post_oracle_final": "post_oracle_final*.png",
                    "lr_input": "lr_input.png", "hr_truth": "hr_truth.png",
                    "montage": "montage_*.png, zoom_center_*.png"},
        "color_pipeline_note": (
            "Mali GPU pre/post are Vulkan compute shaders (prepost_glsl/*.glsl, fp16 storage); "
            "NPU runs the 14-pass fast chain (xmnpu_fsr402_fast: xmnpu_fsr402_approx primary "
            "route) on the 玄戒O3 NPU via xmnpu_kgraph_run; host reference is fx_prepost_ref "
            "(fp16_storage/fp16_math) + fsr4_ref.run_model (exact).  The fast chain is an "
            "approximation: npu_vs_model_same_x is nonzero by design; see "
            "notes/xmnpu-fsr402-fast.md for the host-sim accuracy of the same chain."),
    }
    if t_start is not None:
        rec["wall_s"] = round(t_end - t_start, 1)
    with open(os.path.join(out_dir, "e2e_result.json"), "w") as f:
        json.dump(rec, f, indent=2, default=str)
    top = os.path.join(args.out_dir or ART, "e2e_fast_results.json")
    all_res = {}
    if os.path.exists(top):
        try:
            all_res = json.load(open(top))
        except Exception:
            all_res = {}
    all_res[tag] = {
        "shape": [W, H], "date": rec["date"], "frames": n,
        "route": prep["route"], "nodes": prep["nodes"],
        "plan_bytes": prep["plan_bytes"],
        "totals": totals,
        "frame_summary": [{
            "frame": f["frame"], "reset": f["reset"],
            "features_mismatch": f["features"]["f16_mismatch"],
            "npu_vs_model_mismatch": f["npu_vs_model_same_x"]["f16_mismatch"],
            "npu_vs_model_psnr_db": f["npu_vs_model_same_x"]["psnr_db"],
            "e2e_vs_ref_max_abs": f["e2e_final_vs_ref"]["max_abs"],
            "e2e_vs_ref_psnr_db": f["e2e_final_vs_ref"]["psnr_db"],
            "psnr": f["psnr"],
        } for f in frame_stats],
        "exact_route_reference": exact_ref,
        "artifacts_dir": out_dir,
    }
    with open(top, "w") as f:
        json.dump(all_res, f, indent=2, default=str)
    print("[e2e-fast %s] totals: pipeline kernel=%.1fms wall=%.1fms (pre %.2f + npu inst %.1f "
          "+ launch %.1f + post %.2f) npu transfer=%.0fms device_total=%.0fms prepare=%.1fs"
          % (tag, totals["pipeline_kernel_ms"], totals["pipeline_wall_ms"],
             totals["gpu_pre_kernel_ms"], totals["npu_instantiate_ms"],
             totals["npu_launch_ms"], totals["gpu_post_kernel_ms"],
             totals["npu_transfer_ms"], totals["npu_device_total_ms"],
             totals["npu_prepare_total_ms"] / 1000.0))
    if exact_ref is not None:
        print("[e2e-fast %s] exact-route reference (task-29): e2e_vs_ref=%.2fdB (nodes=%s)"
              % (tag, exact_ref.get("e2e_vs_ref_psnr_db") or float("nan"),
                 exact_ref.get("nodes")))
    return rec


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", default="all",
                    choices=("320x240", "480x360", "640x480", "all"))
    ap.add_argument("--frames", type=int, default=1, choices=(1, 3),
                    help="1 = single reset frame; 3 = reset + 2-frame camera-pan temporal")
    ap.add_argument("--source", default=None,
                    help="auto | synthetic | /path/image | adb:/sdcard/... "
                         "(default: per-profile real screenshot; 320x240 = auto)")
    ap.add_argument("--gpu", default="device", choices=("device", "local"))
    ap.add_argument("--repeat", type=int, default=3,
                    help="GPU dispatch repetitions for stable kernel ms")
    ap.add_argument("--tag", default=None, help="artifact subdir name (default shape[_temporal3])")
    ap.add_argument("--out-dir", default=ART)
    ap.add_argument("--no-oracle-post", action="store_true")
    ap.add_argument("--npu-timeout", type=int, default=1200,
                    help="device-side timeout for each xmnpu_kgraph_run invocation (s)")
    a = ap.parse_args(argv)
    names = (["320x240", "480x360", "640x480"] if a.profile == "all" else [a.profile])
    if a.tag and len(names) > 1:
        ap.error("--tag requires a single --profile")
    if a.frames != 1 and len(names) > 1:
        ap.error("--frames 3 requires a single --profile")
    os.makedirs(TMP, exist_ok=True)
    os.makedirs(a.out_dir or ART, exist_ok=True)
    t_start = time.perf_counter()
    model = G.load_model()
    runner = G.make_runner(a.gpu == "device")
    try:
        dev = E._device_info()
    except Exception as e:
        dev = {"serial": E.SERIAL, "error": str(e)}
    for name in names:
        run_profile(name, a, runner, model, dev, t_start)
    print("[e2e-fast] done in %.1fs" % (time.perf_counter() - t_start))
    return 0


if __name__ == "__main__":
    sys.exit(main())
