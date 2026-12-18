#!/usr/bin/env python3
"""FSR4 4.0.2 real-image end-to-end on-device demo.

    LR RGB (fp16) --[Mali GPU pre.spv (Vulkan compute)]--> 7ch features [H,W,7] f16
                  --[O3 NPU, 14-pass exact graph (tools/xmnpu_fsr402_full.py)]--> model output [H,W,8] f16
                  --[Mali GPU post.spv (Vulkan compute)]--> final RGB + history/recurrent state

Host reference chain: fx_prepost_ref.pre_process (fp16_storage/fp16_math) + fsr4_ref.run_model + post_process.

Per frame (single-frame reset by default; --frames 3 makes a synthetic camera-pan temporal test):
  1. GPU pre     : prepost_gl.DeviceRunner (pre.spv)  -> features.f32 (7ch x) + reprojected colour
  2. NPU         : xmnpu_fsr402_full full 14-pass chain on the O3 NPU via the xmnpu_kgraph_run runner
                   (compiled plan/ELFs/static weights are pushed once per shape, only x.bin is
                   replaced per frame) -> p13 output [H,W,8] f16
  3. GPU post    : prepost_gl.DeviceRunner (post.spv) -> final RGB PNG + history/recurrent
  4. Reference   : host chain on the same inputs (fp16 semantics), for parity numbers
  5. Extra oracle: GPU post fed the *reference* reprojected colour + reference model output
                   (isolates shader parity from model output differences)
  6. Artifacts   : PNGs (lr/bilinear/ref/e2e/absdiff/hr_truth) + e2e_result.json with per-stage
                   timings, nodes, ELF/runner hashes, date, input source.

Device rules: root only, bootloader locked -> writes only under /data/local/tmp/fsr4_npu and /tmp.
Both GPU and NPU runners are serialized on /data/local/tmp/fsr4_npu/.devlock.

Usage:
  tools/mlvenv/bin/python tools/fsr4/e2e_demo.py --profile both
  tools/mlvenv/bin/python tools/fsr4/e2e_demo.py --profile 320x240 --frames 3 --tag 320x240_temporal3
  --source auto|synthetic|/path/to/image|adb:/sdcard/...
"""
import argparse
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.dirname(os.path.dirname(HERE))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
if os.path.join(WS, "tools") not in sys.path:
    sys.path.insert(0, os.path.join(WS, "tools"))

import prepost_gl as G          # noqa: E402
import fx_prepost_ref as F      # noqa: E402

F16 = np.float16
F32 = np.float32

ADB = os.environ.get("ADB", "adb")
SERIAL = os.environ.get("ANDROID_SERIAL", "192.168.233.158:5555")
ART = os.path.join(WS, "artifacts", "xmnpu", "fsr402_e2e")
TMP = os.path.join(ART, "tmp")
INPUT_CACHE = "/tmp/fsr4_e2e_inputs"
DEV_REM = "/data/local/tmp/fsr4_npu/e2e_demo"
DEV_ELF_REM = DEV_REM + "/elfs"
DEV_LOCK = "/data/local/tmp/fsr4_npu/.devlock"


# ---------------------------------------------------------------------------
# adb helpers
# ---------------------------------------------------------------------------
def _adb(*a, check=True, timeout=300):
    r = subprocess.run([ADB, "-s", SERIAL, *a], capture_output=True, text=True, timeout=timeout)
    if check and r.returncode != 0:
        print("ADB FAIL", a[:2], (r.stdout or "")[-300:], (r.stderr or "")[-300:])
        raise RuntimeError("adb %r failed rc=%d" % (a[:2], r.returncode))
    return r


def _md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _device_info():
    info = {"serial": SERIAL}
    for key, prop in (("model", "ro.product.model"), ("brand", "ro.product.brand"),
                      ("android", "ro.build.version.release"), ("build", "ro.build.id")):
        try:
            r = _adb("shell", "getprop %s" % prop, check=False)
        except Exception:
            r = None
        if r is not None and r.returncode == 0:
            info[key] = (r.stdout or "").strip()
    return info


# ---------------------------------------------------------------------------
# input image handling
# ---------------------------------------------------------------------------
def _lookup_remote(local_path):
    """Best-effort read-only lookup of the /sdcard path matching a cached file."""
    base = os.path.basename(local_path)
    if base.startswith("pulled_"):
        base = base[7:]
    r = _adb("shell", "ls /sdcard/DCIM/Screenshots/%s /sdcard/Pictures/Screenshots/%s "
                      "/sdcard/Pictures/%s /sdcard/DCIM/Camera/%s /sdcard/DCIM/%s "
                      "/sdcard/Download/%s 2>/dev/null" % ((base,) * 6), check=False)
    for line in (r.stdout or "").splitlines():
        line = line.strip()
        if line.startswith("/sdcard/") and not line.endswith(":"):
            return line
    return None


def _find_source_image():
    """Pick a real photo/screenshot: local cache first, then read-only ls/pull from /sdcard.

    Returns (local_path, remote_device_path_or_None).
    """
    for pat in ("Starve_Photo_*.png", "*.png", "*.jpg", "*.jpeg"):
        c = sorted(glob.glob(os.path.join(INPUT_CACHE, pat)))
        if c and not os.path.basename(c[0]).startswith("thumb_"):
            return c[0], _lookup_remote(c[0])
    r = _adb("shell", "ls /sdcard/DCIM/Screenshots /sdcard/Pictures/Screenshots "
                      "/sdcard/Pictures /sdcard/DCIM/Camera 2>/dev/null", check=False)
    cands = []
    for line in (r.stdout or "").splitlines():
        line = line.strip()
        if line.lower().endswith((".png", ".jpg", ".jpeg")):
            cands.append(line)
    # prefer photos over UI screenshots, then newest-looking names
    cands.sort(key=lambda p: (("Screenshot" in p), p), reverse=True)
    for remote in cands[:5]:
        os.makedirs(INPUT_CACHE, exist_ok=True)
        local = os.path.join(INPUT_CACHE, "pulled_" + os.path.basename(remote))
        pr = _adb("pull", remote, local, check=False)
        if pr.returncode == 0 and os.path.exists(local) and os.path.getsize(local) > 10000:
            return local, remote
    return None, None


def _prepare_source(source):
    if source == "auto":
        p, remote = _find_source_image()
        return p, ("auto" if p else "synthetic"), remote
    if source == "synthetic":
        return None, "synthetic", None
    if source.startswith("adb:"):
        remote = source[4:]
        os.makedirs(INPUT_CACHE, exist_ok=True)
        local = os.path.join(INPUT_CACHE, "pulled_" + os.path.basename(remote))
        _adb("pull", remote, local)
        return local, "adb:" + remote, remote
    return source, "file", None


def load_frames_source(source, hr_w, hr_h, lr_w, lr_h):
    """Return (lr0 (hl,wl,3) f32 [0,1], hr_truth (h,w,3) f32 or None, info dict)."""
    path, kind, remote = _prepare_source(source)
    info = {"kind": kind, "path": path, "source_remote": remote}
    info["source_note"] = ("real device photo pulled read-only from /sdcard via adb "
                           "(adb: auto discovery / cache %s)" % INPUT_CACHE)
    if path is None:
        lr0 = F.make_pattern_lr(lr_w, lr_h).astype(F32)
        info["note"] = "synthetic analytic pattern (fx_prepost_ref.make_pattern_lr)"
        return lr0, None, info
    from PIL import Image
    img = Image.open(path).convert("RGB")
    info["source_size"] = [img.width, img.height]
    info["md5"] = _md5(path)
    ta = hr_w / float(hr_h)
    ia = img.width / float(img.height)
    if ia > ta + 1e-6:
        cw = int(round(img.height * ta))
        x0 = (img.width - cw) // 2
        box = (x0, 0, x0 + cw, img.height)
    elif ia < ta - 1e-6:
        ch = int(round(img.width / ta))
        y0 = (img.height - ch) // 2
        box = (0, y0, img.width, y0 + ch)
    else:
        box = (0, 0, img.width, img.height)
    crop = img.crop(box)
    info["crop"] = list(box)
    info["crop_size"] = [crop.width, crop.height]
    lr_img = crop.resize((lr_w, lr_h), Image.LANCZOS)
    hr_img = crop.resize((hr_w, hr_h), Image.LANCZOS)
    lr0 = np.asarray(lr_img, dtype=F32) / F32(255.0)
    hr = np.asarray(hr_img, dtype=F32) / F32(255.0)
    info["resize"] = "PIL LANCZOS: crop -> LR (%dx%d), crop -> HR truth (%dx%d)" % (lr_w, lr_h, hr_w, hr_h)
    info["colorspace_note"] = ("PNG sRGB values are fed to the pipeline as-is (treated as linear, "
                               "like the fx_prepost_ref demos); no sRGB decode/encode round trip")
    return lr0, hr, info


def _shift_edge(img, dx, dy):
    """Translate image content by (+dx,+dy) pixels with edge replication."""
    H, W = img.shape[:2]
    yy = np.clip(np.arange(H) - dy, 0, H - 1)
    xx = np.clip(np.arange(W) - dx, 0, W - 1)
    return np.ascontiguousarray(img[np.ix_(yy, xx)])


def build_frames(lr0, hl, wl, temporal=False):
    """Frame specs.  Default: single reset frame (history=current, velocity=0, depth=0).

    Temporal (synthetic camera pan): frame1 content shifted by (+2,+1) LR pixels with a
    constant velocity of (-2,-1) LR pixels (the sign convention of fx_prepost_ref /
    prepost_gl demo: hx = grid_x + vel*width, mv_scale = 1/LR_size -> velocity is in LR px).
    Depth is unavailable for a real photo -> zeros; with a constant velocity field depth
    does not change the dilated motion vectors (dilate_mv picks among identical velocities).
    """
    frames = [{"color_lr": lr0, "velocity": np.zeros((hl, wl, 2), F32),
               "depth": np.zeros((hl, wl), F32), "reset": True,
               "content_shift": (0, 0)}]
    if temporal:
        lr1 = _shift_edge(lr0, 2, 1)
        vel = np.zeros((hl, wl, 2), F32)
        vel[..., 0] = F32(-2.0)
        vel[..., 1] = F32(-1.0)
        frames.append({"color_lr": lr1, "velocity": vel, "depth": np.zeros((hl, wl), F32),
                       "reset": False, "content_shift": (2, 1)})
        frames.append({"color_lr": lr1, "velocity": np.zeros((hl, wl, 2), F32),
                       "depth": np.zeros((hl, wl), F32), "reset": False,
                       "content_shift": (2, 1)})
    return frames


# ---------------------------------------------------------------------------
# GPU pre/post dispatch (prepost_gl.DEVICE_ROOT / .devlock under the hood)
# ---------------------------------------------------------------------------
def _gpu_pre(runner, p, color16_lr, depth, vel16, hist_in, rec_in, data_dir, tag, repeat=1):
    out_dir = data_dir + "_out"
    G.write_pre_data(data_dir, p, color16_lr, depth, vel16, hist_in, rec_in)
    t0 = time.perf_counter()
    timing = runner.run("pre", data_dir, out_dir, int(p.width), int(p.height),
                        int(p.width_lr), int(p.height_lr), repeat=repeat, tag="pre_" + tag)
    wall = (time.perf_counter() - t0) * 1000.0
    feats, reproj = G.read_pre_outputs(out_dir, p)
    return feats, reproj, timing, wall


def _gpu_post(runner, p, color16_lr, reproj16, mo16, data_dir, tag, repeat=1):
    out_dir = data_dir + "_out"
    G.write_post_data(data_dir, p, color16_lr, reproj16, mo16)
    t0 = time.perf_counter()
    timing = runner.run("post", data_dir, out_dir, int(p.width), int(p.height),
                        int(p.width_lr), int(p.height_lr), repeat=repeat, tag="post_" + tag)
    wall = (time.perf_counter() - t0) * 1000.0
    final, hist, rec = G.read_post_outputs(out_dir, p)
    return final, hist, rec, timing, wall


# ---------------------------------------------------------------------------
# NPU chain: tools/xmnpu_fsr402_full.py (import only, never modified)
# ---------------------------------------------------------------------------
def _parse_runner_log(log):
    out = {}
    m = re.search(r"midaGraphInstantiate -> (\d+).*?\(([\d.]+) ms\)", log)
    if m:
        out["instantiate_rc"] = int(m.group(1))
        out["instantiate_ms"] = float(m.group(2))
    m = re.search(r"LaunchGraphAsync=(\d+) StreamSync=(\d+) DeviceSync=(\d+) \(([\d.]+) ms\)", log)
    if m:
        out["launch_rc"] = int(m.group(1))
        out["sync_rc"] = [int(m.group(2)), int(m.group(3))]
        out["launch_ms"] = float(m.group(4))
    m = re.search(r"RUNNER_EXIT=(\d+)", log)
    if m:
        out["exit"] = int(m.group(1))
    m = re.search(r"graph-launch nodes=(\d+) iters=(\d+) avg=([\d.]+) ms", log)
    if m:
        out["launch_nodes"] = int(m.group(1))
        out["launch_iters"] = int(m.group(2))
        out["launch_avg_ms"] = float(m.group(3))
    return out


class NpuChain:
    """O3 NPU FSR4 4.0.2 14-pass exact chain for a fixed feature shape.

    prepare(): builds the IR + gives it to graph compiler, writes plan/ELFs/static input
    tar, pushes them to /data/local/tmp/fsr4_npu/e2e_demo/<shape>/ once.
    run_frame(x): pushes only x.bin (buffer padded with 4096 tail zeros like the
    compiler's in-file convention), runs the runner under the shared .devlock, pulls p13.
    """

    def __init__(self, shape_key, hw, work_root, timeout_s=600):
        self.shape_key = shape_key
        self.H, self.W = int(hw[0]), int(hw[1])
        self.remote = "%s/%s" % (DEV_REM, shape_key)
        self.elf_remote = DEV_ELF_REM
        self.local = os.path.join(work_root, "npu")
        self.timeout_s = int(timeout_s)
        self.prep = {}
        self.prepared = False

    def prepare(self):
        import xmnpu_fsr402_full as FULL
        import xmnpu_graph_compiler as GC
        import xmnpu_phase as PH
        self.FULL = FULL
        model = FULL.BE.load_model()
        base = FULL.BE.BASE
        x0 = np.zeros((self.H, self.W, 7), dtype=F16)
        t0 = time.perf_counter()
        if self.shape_key == "64x40":
            ir, cur, shapes, pass_outs = FULL.build_full_ir(model, x0, base)
        else:
            ir, cur, shapes, pass_outs = FULL.build_full_ir_chunked(model, x0, base)
        comp = GC.compile_graph(ir)
        build_ms = (time.perf_counter() - t0) * 1000.0
        self.ir, self.comp, self.pass_outs = ir, comp, pass_outs
        self.pass13_name = pass_outs[13]
        d = self.local
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "plan.xkg"), "w") as f:
            f.write(comp["plan"])
        with open(os.path.join(d, FULL.ELF_PHASE), "wb") as f:
            f.write(FULL.phase_elf_bytes(model, base))
        if comp.get("phase_elf"):
            PH.write_phase_elf(comp, d)
        if comp.get("elem_elf"):
            GC.write_elem_elf(comp, d)
        infiles = FULL.EC.emit_in_files(comp, d)
        self.x_buf_size = int(comp["bufs"]["x"]["size"])
        self.bufs_bytes = int(sum(b["size"] for b in comp["bufs"].values()))
        static = [(n, fp) for (n, fp) in infiles if n != "x"]
        tar_local = os.path.join(d, "static_inputs.tar")
        with tarfile.open(tar_local, "w") as tf:
            for n, fp in static:
                tf.add(fp, arcname=n + ".bin")
        in_list = os.path.join(d, "in_list.txt")
        with open(in_list, "w") as f:
            for n, _fp in infiles:
                f.write("%s %s.bin\n" % (n, n))
        out_list = os.path.join(d, "out_list.txt")
        with open(out_list, "w") as f:
            f.write("%s out_p13.bin\n" % self.pass13_name)
        # ELF map mirroring FULL._push_elfs / _default_elf_map
        emap = dict(FULL._default_elf_map(d))
        if comp.get("elem_elf"):
            emap[comp["elem_elf"]] = os.path.join(d, comp["elem_elf"])
        if comp.get("phase_elf"):
            emap[comp["phase_elf"]] = os.path.join(d, comp["phase_elf"])
        names = FULL._plan_elf_names(comp["plan"])
        missing = [n for n in sorted(names) if n not in emap or not os.path.exists(emap[n])]
        if missing:
            raise SystemExit("missing local ELF(s) for plan: %r" % missing)
        if not os.path.exists(FULL.RUNNER):
            raise SystemExit("missing runner %s" % FULL.RUNNER)
        prep = {
            "build_compile_ms": round(build_ms, 1),
            "nodes": len(ir["nodes"]),
            "plan_nodes": int(comp["plan"].count("\nnode ")) + int(comp["plan"].startswith("node ")),
            "inputs": len(infiles),
            "plan_bytes": len(comp["plan"]),
            "bufs": len(comp["bufs"]),
            "buf_bytes": self.bufs_bytes,
            "static_inputs": len(static),
            "static_tar_bytes": os.path.getsize(tar_local),
            "x_buf_size": self.x_buf_size,
            "x_raw_bytes": int(self.H * self.W * 7 * 2),
            "elfs": sorted(names),
            "pass13_out": self.pass13_name,
            "runner_local": FULL.RUNNER,
            "runner_md5": _md5(FULL.RUNNER),
        }
        t = time.perf_counter()
        _adb("shell", "mkdir -p %s %s" % (self.remote, self.elf_remote), check=False)
        _adb("push", FULL.RUNNER, self.elf_remote + "/xmnpu_kgraph_run")
        _adb("shell", "chmod 755 %s/xmnpu_kgraph_run" % self.elf_remote, check=False)
        for n in sorted(names):
            _adb("push", emap[n], self.elf_remote + "/" + n)
        prep["push_elfs_ms"] = round((time.perf_counter() - t) * 1000.0, 1)
        t = time.perf_counter()
        _adb("push", os.path.join(d, "plan.xkg"), self.remote + "/plan.xkg")
        prep["push_plan_ms"] = round((time.perf_counter() - t) * 1000.0, 1)
        t = time.perf_counter()
        _adb("push", tar_local, self.remote + "/static_inputs.tar", timeout=600)
        prep["push_static_tar_ms"] = round((time.perf_counter() - t) * 1000.0, 1)
        t = time.perf_counter()
        _adb("shell", 'su -c "cd %s && tar -xf static_inputs.tar && rm static_inputs.tar"' % self.remote,
             check=False, timeout=600)
        prep["unpack_static_ms"] = round((time.perf_counter() - t) * 1000.0, 1)
        t = time.perf_counter()
        _adb("push", in_list, self.remote + "/in_list.txt")
        _adb("push", out_list, self.remote + "/out_list.txt")
        prep["push_lists_ms"] = round((time.perf_counter() - t) * 1000.0, 1)
        prep["prepare_total_ms"] = round(
            prep["build_compile_ms"] + prep["push_elfs_ms"] + prep["push_plan_ms"]
            + prep["push_static_tar_ms"] + prep["unpack_static_ms"] + prep["push_lists_ms"], 1)
        self.prep = prep
        self.prepared = True
        return prep

    def run_frame(self, x_f16, tag="f0"):
        if not self.prepared:
            raise RuntimeError("NpuChain.prepare() must be called first")
        x_f16 = np.ascontiguousarray(x_f16, dtype=F16)
        if x_f16.shape != (self.H, self.W, 7):
            raise ValueError("x must be (%d,%d,7), got %r" % (self.H, self.W, x_f16.shape))
        raw = x_f16.tobytes()
        pad = self.x_buf_size - len(raw)
        if pad < 0:
            raise ValueError("x too large for compiled buffer (%d > %d)" % (len(raw), self.x_buf_size))
        xp = os.path.join(self.local, "x_%s.bin" % tag)
        with open(xp, "wb") as f:
            f.write(raw + b"\0" * pad)
        t = time.perf_counter()
        _adb("push", xp, self.remote + "/x.bin")
        push_ms = (time.perf_counter() - t) * 1000.0
        sh = ('su -c "{ flock -x 0; cd %s && '
              'LD_LIBRARY_PATH=/data/local/tmp/fsr4_npu:/vendor/lib64:/system/lib64 '
              'timeout %d ../elfs/xmnpu_kgraph_run --plan plan.xkg --elf-dir ../elfs '
              '--in-list in_list.txt --out-list out_list.txt; echo RUNNER_EXIT=$?; } 0< %s"'
              % (self.remote, self.timeout_s, DEV_LOCK))
        t = time.perf_counter()
        r = _adb("shell", sh, check=False, timeout=self.timeout_s + 300)
        shell_ms = (time.perf_counter() - t) * 1000.0
        log = (r.stdout or "") + (r.stderr or "")
        logp = os.path.join(self.local, "device_%s.log" % tag)
        with open(logp, "w") as f:
            f.write(log)
        parsed = _parse_runner_log(log)
        t = time.perf_counter()
        outp = os.path.join(self.local, "out_p13_%s.bin" % tag)
        if os.path.exists(outp):
            os.remove(outp)
        _adb("pull", self.remote + "/out_p13.bin", outp, check=False)
        pull_ms = (time.perf_counter() - t) * 1000.0
        if not os.path.exists(outp):
            raise RuntimeError("NPU output missing (adb rc=%s, runner_exit=%s)\n%s"
                               % (r.returncode, parsed.get("exit"), log[-1500:]))
        nbytes = self.H * self.W * 8 * 2
        raw_out = open(outp, "rb").read()
        if len(raw_out) < nbytes:
            raise RuntimeError("NPU output too small: %d < %d" % (len(raw_out), nbytes))
        mo = np.frombuffer(raw_out[:nbytes], dtype=F16).reshape(self.H, self.W, 8).copy()
        tim = {
            "push_x_ms": round(push_ms, 1),
            "shell_wall_ms": round(shell_ms, 1),
            "pull_out_ms": round(pull_ms, 1),
            "transfer_ms": round(push_ms + pull_ms, 1),
            "instantiate_ms": parsed.get("instantiate_ms"),
            "launch_ms": parsed.get("launch_ms"),
            "runner_exit": parsed.get("exit"),
            "instantiate_rc": parsed.get("instantiate_rc"),
            "launch_rc": parsed.get("launch_rc"),
            "sync_rc": parsed.get("sync_rc"),
            "launch_nodes": parsed.get("launch_nodes"),
            "output_bytes": nbytes,
            "device_total_ms": round(push_ms + shell_ms + pull_ms, 1),
            "log": logp,
        }
        return mo, tim


# ---------------------------------------------------------------------------
# stats helpers
# ---------------------------------------------------------------------------
def _psnr(a, b):
    a = np.asarray(a, dtype=F32)
    b = np.asarray(b, dtype=F32)
    mse = float(np.mean((a - b) ** 2))
    return float(10.0 * np.log10(1.0 / max(mse, 1e-12)))


def _save_png(path, rgb):
    G._save_png(path, rgb)


# ---------------------------------------------------------------------------
# per-profile pipeline
# ---------------------------------------------------------------------------
def run_profile(profile, args, runner, model, dev_info, t_start=None):
    W, H = profile
    wl, hl = W // 2, H // 2
    shape_key = "%dx%d" % (W, H)
    temporal = int(args.frames) == 3
    tag = args.tag or (shape_key + ("_temporal3" if temporal else ""))
    out_dir = os.path.join(args.out_dir or ART, tag)
    os.makedirs(out_dir, exist_ok=True)
    work = os.path.join(TMP, "e2e_" + tag)
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work, exist_ok=True)

    lr0, hr_truth, src_info = load_frames_source(args.source, W, H, wl, hl)
    frames = build_frames(lr0, hl, wl, temporal)
    print("[e2e %s] input: %s  frames=%d" % (tag, src_info.get("kind"), len(frames)))
    _save_png(os.path.join(out_dir, "lr_input.png"), lr0)
    if hr_truth is not None:
        _save_png(os.path.join(out_dir, "hr_truth.png"), hr_truth)

    pipe = F.FSR4PrePost(wl, hl, W, H, reset_on_first_frame=True)
    p0 = pipe.make_params(reset=True)
    tex_h, tex_w = p0.tex_hw
    npu = NpuChain(shape_key, (H, W), work, timeout_s=600 if shape_key in ("64x40", "320x240") else 1800)
    npu.prepare()
    print("[e2e %s] NPU prepared: nodes=%d plan=%dB static_tar=%.1fMB x_buf=%dB prepare=%.1fs"
          % (tag, npu.prep["nodes"], npu.prep["plan_bytes"],
             npu.prep["static_tar_bytes"] / 1e6, npu.prep["x_buf_size"],
             npu.prep["prepare_total_ms"] / 1000.0))

    state_gpu_hist = np.zeros((tex_h, tex_w, 3), dtype=F16)
    state_gpu_rec = np.zeros((tex_h, tex_w, 4), dtype=F16)
    frame_stats = []
    for fi, spec in enumerate(frames):
        reset = bool(spec["reset"])
        color = np.asarray(spec["color_lr"], dtype=F32)
        color16 = color.astype(F16).astype(F32)       # fp16 texture values (ref side mirrors)
        color16_lr = color16.astype(F16)
        vel16 = np.asarray(spec["velocity"], dtype=F16)
        vel_f32 = vel16.astype(F32)
        depth = np.asarray(spec["depth"], dtype=F32)
        p = pipe.make_params(reset=reset)
        sfx = ("_f%d" % fi) if len(frames) > 1 else ""

        # 1. GPU pre (TFLite: features on device)
        hist_in = np.zeros((tex_h, tex_w, 3), dtype=F16) if reset else state_gpu_hist
        rec_in = np.zeros((tex_h, tex_w, 4), dtype=F16) if reset else state_gpu_rec
        feats, reproj16, t_pre, wall_pre = _gpu_pre(
            runner, p, color16_lr, depth, vel16, hist_in, rec_in,
            os.path.join(work, "gpu_pre_f%d" % fi), "f%d" % fi, repeat=args.repeat)
        x = feats[..., :7].astype(F16)

        # 2. NPU (O3 full chain)
        mo_npu, tnpu = npu.run_frame(x, "f%d" % fi)

        # 3. GPU post
        final_gpu, hist_gpu_out, rec_gpu_out, t_post, wall_post = _gpu_post(
            runner, p, color16_lr, reproj16.astype(F16), mo_npu,
            os.path.join(work, "gpu_post_f%d" % fi), "f%d" % fi, repeat=args.repeat)

        # 4. host reference chain (independent state)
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
            s["npu_vs_model_same_x"]["note"] = "host fsr4_ref.run_model on the GPU features"
        s["npu_vs_ref_model"] = G.cmp_tensor("npu_mo_vs_refmodel", mo_npu, np.asarray(mo_ref, dtype=F16))
        s["npu_output_stats"] = {"max": float(mo_npu.astype(F32).max()),
                                 "min": float(mo_npu.astype(F32).min())}

        # 5. oracle post: GPU post with reference reprojected colour + reference model output
        if not args.no_oracle_post:
            final_or, _h, _r, t_post_or, wall_post_or = _gpu_post(
                runner, p, color16_lr,
                np.asarray(ref_pre.reprojected_color, dtype=F16),
                np.asarray(mo_ref, dtype=F16),
                os.path.join(work, "gpu_post_or_f%d" % fi), "or_f%d" % fi, repeat=args.repeat)
            s["gpu_post_oracle"] = {"kernel_ms": t_post_or.get("per_ms"), "wall_ms": round(wall_post_or, 1)}
            s["post_oracle_vs_ref"] = G.cmp_tensor(
                "post_oracle", final_or[..., :3], np.asarray(ref_post.final_color, dtype=F16))
            _save_png(os.path.join(out_dir, "post_oracle_final%s.png" % sfx), final_or[..., :3])
        else:
            final_or = None

        # 6. end-to-end final comparison + PSNRs
        final_ref_f16 = np.asarray(ref_post.final_color, dtype=F16)
        ref_f32 = np.asarray(ref_post.final_color, dtype=F32)
        s["e2e_final_vs_ref"] = G.cmp_tensor("e2e_final", final_gpu[..., :3], final_ref_f16)
        d_e2e = np.abs(final_gpu[..., :3].astype(F32) - ref_f32)
        s["e2e_final_vs_ref"].update({
            "psnr_db": _psnr(final_gpu[..., :3], ref_f32),
            "frac_gt_1e-2": float((d_e2e > 1e-2).mean()),
            "frac_gt_1e-3": float((d_e2e > 1e-3).mean()),
        })
        bil = G._bilinear_up(color16, W, H)
        psnr = {"e2e_vs_ref_db": s["e2e_final_vs_ref"]["psnr_db"],
                "ref_vs_bilinear_db": _psnr(ref_f32, bil),
                "e2e_vs_bilinear_db": _psnr(final_gpu[..., :3], bil)}
        unshifted = tuple(spec.get("content_shift", (0, 0))) == (0, 0)
        if hr_truth is not None and unshifted:
            psnr.update({"e2e_vs_hr_truth_db": _psnr(final_gpu[..., :3], hr_truth),
                         "ref_vs_hr_truth_db": _psnr(ref_f32, hr_truth),
                         "bilinear_vs_hr_truth_db": _psnr(bil, hr_truth)})
        elif hr_truth is not None:
            psnr["hr_truth_note"] = (
                "skipped: frame content is shifted vs the base frame (content_shift=%s); "
                "hr_truth.png is aligned to frame 0" % (list(spec.get("content_shift", (0, 0))),))
        s["psnr"] = psnr
        s["history"] = G.cmp_tensor("history", hist_gpu_out[..., :3], np.asarray(ref_post.history_color, F16))
        s["recurrent"] = G.cmp_tensor("recurrent", rec_gpu_out, np.asarray(ref_post.recurrent, F16))
        s["pipeline_kernel_ms"] = round(
            (t_pre.get("per_ms") or 0.0) + (tnpu.get("instantiate_ms") or 0.0)
            + (tnpu.get("launch_ms") or 0.0) + (t_post.get("per_ms") or 0.0), 2)
        s["pipeline_wall_ms"] = round(wall_pre + tnpu["device_total_ms"] + wall_post, 1)

        _save_png(os.path.join(out_dir, "e2e_final%s.png" % sfx), final_gpu[..., :3])
        _save_png(os.path.join(out_dir, "ref_final%s.png" % sfx), ref_f32)
        _save_png(os.path.join(out_dir, "bilinear%s.png" % sfx), bil)
        _save_png(os.path.join(out_dir, "e2e_absdiff%s.png" % sfx),
                  np.clip(d_e2e * 16.0, 0.0, 1.0))

        state_gpu_hist = hist_gpu_out[..., :3]
        state_gpu_rec = rec_gpu_out
        frame_stats.append(s)
        print("[e2e %s] f%d reset=%s | pre %.3fms post %.3fms npu inst %.2fms launch %.2fms "
              "(push %.0fms shell %.0fms pull %.0fms) | feats mism=%d | npu-vs-model mism=%d "
              "| e2e-vs-ref max=%.3g mean=%.3g psnr=%.1fdB"
              % (tag, fi, reset, t_pre.get("per_ms") or -1, t_post.get("per_ms") or -1,
                 tnpu.get("instantiate_ms") or -1, tnpu.get("launch_ms") or -1,
                 tnpu.get("push_x_ms") or 0, tnpu.get("shell_wall_ms") or 0,
                 tnpu.get("pull_out_ms") or 0,
                 s["features"]["f16_mismatch"], s["npu_vs_model_same_x"]["f16_mismatch"],
                 s["e2e_final_vs_ref"]["max_abs"], s["e2e_final_vs_ref"]["mean_abs"],
                 s["e2e_final_vs_ref"]["psnr_db"]))

    # aggregate timings over depth-0..N-1 frames (oracle post excluded from the chain)
    n = len(frame_stats)
    totals = {
        "frames": n,
        "gpu_pre_kernel_ms": round(sum(f["gpu_pre"]["kernel_ms"] or 0.0 for f in frame_stats), 2),
        "gpu_pre_wall_ms": round(sum(f["gpu_pre"]["wall_ms"] for f in frame_stats), 1),
        "npu_instantiate_ms": round(sum(f["npu"]["instantiate_ms"] or 0.0 for f in frame_stats), 2),
        "npu_launch_ms": round(sum(f["npu"]["launch_ms"] or 0.0 for f in frame_stats), 2),
        "npu_device_total_ms": round(sum(f["npu"]["device_total_ms"] for f in frame_stats), 1),
        "npu_transfer_ms": round(sum(f["npu"]["transfer_ms"] for f in frame_stats), 1),
        "gpu_post_kernel_ms": round(sum(f["gpu_post"]["kernel_ms"] or 0.0 for f in frame_stats), 2),
        "gpu_post_wall_ms": round(sum(f["gpu_post"]["wall_ms"] for f in frame_stats), 1),
        "pipeline_kernel_ms": round(sum(f["pipeline_kernel_ms"] for f in frame_stats), 2),
        "pipeline_wall_ms": round(sum(f["pipeline_wall_ms"] for f in frame_stats), 1),
        "host_reference_chain_ms": round(sum(f["host_reference_chain_ms"] for f in frame_stats), 1),
        "npu_prepare_total_ms": npu.prep["prepare_total_ms"],
        "npu_prepare_build_compile_ms": npu.prep["build_compile_ms"],
        "npu_prepare_push_ms": round(
            npu.prep["push_elfs_ms"] + npu.prep["push_plan_ms"] + npu.prep["push_static_tar_ms"]
            + npu.prep["unpack_static_ms"] + npu.prep["push_lists_ms"], 1),
    }
    t_end = time.perf_counter()
    rec = {
        "profile": tag,
        "shape": [W, H], "width": W, "height": H, "width_lr": wl, "height_lr": hl,
        "frames": n, "temporal": temporal,
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "input": src_info,
        "device": dict(dev_info, gpu_name=(frame_stats[0]["gpu_pre"].get("device") or "")),
        "npu": {"nodes": npu.prep["nodes"], "plan_nodes": npu.prep["plan_nodes"],
                "plan_bytes": npu.prep["plan_bytes"], "inputs": npu.prep["inputs"],
                "bufs": npu.prep["bufs"], "buf_bytes": npu.prep["buf_bytes"],
                "elfs": npu.prep["elfs"], "pass13_out": npu.prep["pass13_out"],
                "runner_md5": npu.prep["runner_md5"], "x_buf_size": npu.prep["x_buf_size"],
                "static_tar_bytes": npu.prep["static_tar_bytes"]},
        "npu_prepare": npu.prep,
        "frame_stats": frame_stats,
        "totals": totals,
        "artifacts_dir": out_dir,
        "outputs": {"e2e_final": "e2e_final*.png", "ref_final": "ref_final*.png",
                    "bilinear": "bilinear*.png", "e2e_absdiff": "e2e_absdiff*.png (x16 gain)",
                    "post_oracle_final": "post_oracle_final*.png",
                    "lr_input": "lr_input.png", "hr_truth": "hr_truth.png"},
        "color_pipeline_note": ("Mali GPU pre/post are Vulkan compute shaders (prepost_glsl/*.glsl); "
                                "NPU runs the 14-pass xmnpu_fsr402_full graph on the 玄戒O3 NPU; "
                                "host reference is fx_prepost_ref (fp16_storage/fp16_math) + fsr4_ref.run_model."),
    }
    if t_start is not None:
        rec["wall_s"] = round(time.perf_counter() - t_start, 1)
    with open(os.path.join(out_dir, "e2e_result.json"), "w") as f:
        json.dump(rec, f, indent=2, default=str)
    # merge into the top-level results file
    top = os.path.join(args.out_dir or ART, "e2e_results.json")
    all_res = {}
    if os.path.exists(top):
        try:
            all_res = json.load(open(top))
        except Exception:
            all_res = {}
    all_res[tag] = {"shape": [W, H], "date": rec["date"], "frames": n,
                    "nodes": npu.prep["nodes"],
                    "totals": totals,
                    "frame_summary": [{
                        "frame": f["frame"],
                        "features_mismatch": f["features"]["f16_mismatch"],
                        "npu_vs_model_mismatch": f["npu_vs_model_same_x"]["f16_mismatch"],
                        "e2e_vs_ref_max_abs": f["e2e_final_vs_ref"]["max_abs"],
                        "e2e_vs_ref_psnr_db": f["e2e_final_vs_ref"]["psnr_db"],
                        "psnr": f["psnr"],
                    } for f in frame_stats],
                    "artifacts_dir": out_dir}
    with open(top, "w") as f:
        json.dump(all_res, f, indent=2, default=str)
    print("[e2e %s] totals: kernel=%.2fms wall=%.1fms (pre kernel %.2f + npu inst %.2f + launch %.2f "
          "+ post kernel %.2f) npu transfer=%.0fms prepare=%.1fs"
          % (tag, totals["pipeline_kernel_ms"], totals["pipeline_wall_ms"],
             totals["gpu_pre_kernel_ms"], totals["npu_instantiate_ms"],
             totals["npu_launch_ms"], totals["gpu_post_kernel_ms"],
             totals["npu_transfer_ms"], totals["npu_prepare_total_ms"] / 1000.0))
    return rec


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", default="both", choices=("64x40", "320x240", "both"))
    ap.add_argument("--frames", type=int, default=1, choices=(1, 3),
                    help="1 = single reset frame; 3 = reset + 2-frame camera-pan temporal")
    ap.add_argument("--source", default="auto",
                    help="auto | synthetic | /path/image | adb:/sdcard/...")
    ap.add_argument("--gpu", default="device", choices=("device", "local"),
                    help="GPU compute device (device=Mali via adb, local=host lavapipe)")
    ap.add_argument("--repeat", type=int, default=3, help="GPU dispatch repetitions for stable kernel ms")
    ap.add_argument("--tag", default=None, help="artifact subdir name (default = shape[_temporal3])")
    ap.add_argument("--out-dir", default=ART)
    ap.add_argument("--no-oracle-post", action="store_true")
    a = ap.parse_args(argv)
    if a.tag and a.profile == "both":
        ap.error("--tag requires a single --profile (64x40 or 320x240)")
    os.makedirs(TMP, exist_ok=True)
    os.makedirs(a.out_dir or ART, exist_ok=True)
    t_start = time.perf_counter()
    model = G.load_model()
    runner = G.make_runner(a.gpu == "device")
    try:
        dev = _device_info()
    except Exception as e:
        dev = {"serial": SERIAL, "error": str(e)}
    profiles = {"64x40": (64, 40), "320x240": (320, 240)}
    names = ["64x40", "320x240"] if a.profile == "both" else [a.profile]
    results = []
    for name in names:
        results.append(run_profile(profiles[name], a, runner, model, dev, t_start))
    print("[e2e] done in %.1fs" % (time.perf_counter() - t_start))
    return 0


if __name__ == "__main__":
    sys.exit(main())
