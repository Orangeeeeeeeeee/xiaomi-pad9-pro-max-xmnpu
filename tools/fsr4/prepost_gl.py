#!/usr/bin/env python3
"""Driver + parity tests for the FSR4 4.0.2 pre/post GLSL -> Vulkan compute port.

Stage B companion of tools/fsr4/fx_prepost_ref.py (the NumPy reference that was
validated against the HLSL).  Everything here is independent of the other
tools/fsr4 modules; it only imports fx_prepost_ref (reference) and fsr4_ref
(model, for end-to-end tests).

Pieces:
  prepost_glsl/pre.glsl, post.glsl        GLSL compute shaders (Vulkan 1.2, fp32 math, fp16 images)
  prepost_glsl/vk_harness.cpp             minimal Vulkan compute host (loads spv, raw tensors, params.bin)
  this file                               builds shaders/binaries, packs inputs/params, runs host
                                          (lavapipe) or device (adb), compares against fx_prepost_ref,
                                          and generates PNG demos.

Typical usage:
  tools/mlvenv/bin/python tools/fsr4/prepost_gl.py build
  tools/mlvenv/bin/python tools/fsr4/prepost_gl.py selftest
  tools/mlvenv/bin/python tools/fsr4/prepost_gl.py demo
  tools/mlvenv/bin/python tools/fsr4/prepost_gl.py bench --device --repeat 20

Device notes (see notes/fsr402-prepost.md §10):
  * adb -s 192.168.233.158:5555, only /data/local/tmp/fsr4_npu and /tmp are touched;
  * runs are serialised with flock /data/local/tmp/fsr4_npu/.devlock.
"""

import argparse
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import fx_prepost_ref as F  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
GLSL_DIR = os.path.join(HERE, "prepost_glsl")
HARNESS_SRC = os.path.join(GLSL_DIR, "vk_harness.cpp")
VULKAN_HEADERS = os.path.join(ROOT, "nx", "third_party", "Vulkan-Headers", "include")
ANDROID_NDK = os.path.join(ROOT, "tools", "android-ndk-r27c")
ANDROID_CLANG = os.path.join(
    ANDROID_NDK, "toolchains", "llvm", "prebuilt", "linux-x86_64", "bin",
    "aarch64-linux-android35-clang++")
HOST_BIN = "/tmp/fsr4_prepost_vk_harness_host"
ARM_BIN = "/tmp/fsr4_prepost_vk_harness_arm64"
ADB_SERIAL = "192.168.233.158:5555"
DEV_ROOT = "/data/local/tmp/fsr4_npu/prepost"
DEV_LOCK = "/data/local/tmp/fsr4_npu/.devlock"
ARTIFACTS = os.path.join(ROOT, "artifacts", "npu", "prepost")

F16 = np.float16
F32 = np.float32


# ---------------------------------------------------------------------------
# build helpers
# ---------------------------------------------------------------------------
def _run(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode != 0:
        raise RuntimeError("command failed (%d): %s\nstdout:\n%s\nstderr:\n%s"
                           % (r.returncode, " ".join(cmd), r.stdout, r.stderr))
    return r


def compile_shaders():
    """Compile pre.glsl/post.glsl to SPIR-V next to the sources and validate."""
    out = {}
    for name in ("pre", "post"):
        src = os.path.join(GLSL_DIR, name + ".glsl")
        dst = os.path.join(GLSL_DIR, name + ".spv")
        _run(["glslangValidator", "-V", "--target-env", "vulkan1.2", "-S", "comp", src, "-o", dst])
        r = subprocess.run(["spirv-val", dst], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError("spirv-val %s failed:\n%s" % (dst, r.stderr))
        out[name] = dst
    return out


def build_host_harness(out=HOST_BIN):
    _run(["g++", "-O2", "-std=c++17", "-I", VULKAN_HEADERS, HARNESS_SRC, "-o", out,
          "/usr/lib/x86_64-linux-gnu/libvulkan.so.1",
          "-Wl,-rpath,/usr/lib/x86_64-linux-gnu"])
    return out


def build_android_harness(out=ARM_BIN):
    if not os.path.exists(ANDROID_CLANG):
        raise RuntimeError("Android NDK clang++ not found: %s" % ANDROID_CLANG)
    _run([ANDROID_CLANG, "-O2", "-std=c++17", "--target=aarch64-linux-android35",
          "-I", VULKAN_HEADERS, HARNESS_SRC, "-o", out,
          "-fPIE", "-pie", "-lvulkan", "-Wl,--allow-shlib-undefined"])
    return out


# ---------------------------------------------------------------------------
# raw tensor / params I/O
# ---------------------------------------------------------------------------
def pack_params(p, reset=None):
    """Pack MLSRParams into the 128-byte std140 Params block (see notes §10)."""
    def f2(x):
        return (float(x[0]), float(x[1]))
    reset_v = int(p.reset if reset is None else reset)
    b = b""
    b += struct.pack("<14f", *f2(p.inv_size), *f2(p.scale), *f2(p.inv_scale), *f2(p.jitter),
                     *f2(p.mv_scale), *f2(p.tex_size),
                     0.0, 0.0)  # max_render_size: info only, unused by pre/post
    b += struct.pack("<2f", *f2(p.jitter_cancellation))
    b += struct.pack("<3I", int(p.width), int(p.height), reset_v)
    b += struct.pack("<2I", int(p.width_lr), int(p.height_lr))
    b += struct.pack("<2f", float(p.pre_exposure), float(p.previous_pre_exposure))
    b += struct.pack("<I", int(p.rcas_enabled))
    b += struct.pack("<f", float(p.rcas_sharpness))
    b += struct.pack("<f", 0.0)  # pad
    b += struct.pack("<6I", int(p.colorspace), int(p.low_res_mv), int(p.depth_inverted),
                     int(p.auto_exposure), int(p.jittered_motion_vectors), 0)
    assert len(b) == 128, len(b)
    return b


def _write_f16(path, arr):
    np.ascontiguousarray(arr, dtype=F16).tofile(path)


def _write_f32(path, arr):
    np.ascontiguousarray(arr, dtype=F32).tofile(path)


def _read_f16(path, shape):
    return np.fromfile(path, dtype=F16).reshape(shape).copy()


def _read_f32(path, shape):
    return np.fromfile(path, dtype=F32).reshape(shape).copy()


def _rgba16(a):
    """(H,W,C) float16/float32 -> (H,W,4) float16 (alpha 1, extra channels 0)."""
    a = np.asarray(a, dtype=F16)
    h, w = a.shape[:2]
    out = np.zeros((h, w, 4), dtype=F16)
    c = min(a.shape[2], 4)
    out[..., :c] = a[..., :c]
    if a.shape[2] < 4:
        out[..., 3] = 1.0
    return out


def _exposure_values(input_exposure, auto_exposure_value):
    """Exposure texture: [0]=r_input_exposure, [1]=r_auto_exposure_texture[0,0]."""
    e0 = 0.0 if input_exposure is None else float(input_exposure)
    e1 = 1.0 if auto_exposure_value is None else float(auto_exposure_value)
    return np.array([e0, e1], dtype=F32)


def write_pre_data(data_dir, p, color_lr, depth, velocity, history, recurrent,
                   input_exposure=None, auto_exposure_value=None, reset=None):
    """Write harness pre inputs. Arrays are expected already at GPU texture precision."""
    os.makedirs(data_dir, exist_ok=True)
    h_out, w_out = int(p.height), int(p.width)
    tex_h, tex_w = p.tex_hw
    with open(os.path.join(data_dir, "params.bin"), "wb") as f:
        f.write(pack_params(p, reset=reset))
    _write_f16(os.path.join(data_dir, "input_color.rgba16f"), _rgba16(color_lr))
    _write_f32(os.path.join(data_dir, "depth.r32f"),
               np.broadcast_to(np.asarray(depth, dtype=F32), (int(p.height_lr), int(p.width_lr))))
    vel = np.asarray(velocity, dtype=F16)
    mvh, mvw = (int(p.height_lr), int(p.width_lr)) if p.low_res_mv else (h_out, w_out)
    vel = np.broadcast_to(vel, (mvh, mvw, 2))
    _write_f16(os.path.join(data_dir, "velocity.rg16f"), vel)
    hist_arr = np.asarray(history, dtype=F16)
    rec_arr = np.asarray(recurrent, dtype=F16)
    if hist_arr.shape[:2] != (tex_h, tex_w):
        raise ValueError("history must be (%d, %d, C), got %r" % (tex_h, tex_w, hist_arr.shape))
    if rec_arr.shape[:2] != (tex_h, tex_w):
        raise ValueError("recurrent must be (%d, %d, C), got %r" % (tex_h, tex_w, rec_arr.shape))
    _write_f16(os.path.join(data_dir, "history.rgba16f"), _rgba16(hist_arr))
    _write_f16(os.path.join(data_dir, "recurrent.rgba16f"), _rgba16(rec_arr))
    _write_f32(os.path.join(data_dir, "exposure.r32f"), _exposure_values(input_exposure, auto_exposure_value))


def write_post_data(data_dir, p, color_lr, reprojected_f16, model_output_f16,
                    input_exposure=None, auto_exposure_value=None):
    """Write harness post inputs."""
    os.makedirs(data_dir, exist_ok=True)
    with open(os.path.join(data_dir, "params.bin"), "wb") as f:
        f.write(pack_params(p))
    _write_f16(os.path.join(data_dir, "input_color.rgba16f"), _rgba16(color_lr))
    _write_f16(os.path.join(data_dir, "reprojected.rgba16f"), _rgba16(reprojected_f16))
    _write_f32(os.path.join(data_dir, "model_output.f32"),
               np.asarray(model_output_f16, dtype=F32))
    _write_f32(os.path.join(data_dir, "exposure.r32f"), _exposure_values(input_exposure, auto_exposure_value))


def read_pre_outputs(out_dir, p):
    h, w = int(p.height), int(p.width)
    feats = _read_f32(os.path.join(out_dir, "features.f32"), (h, w, 8))
    reproj = _read_f16(os.path.join(out_dir, "reprojected.rgba16f"), (h, w, 4))
    return feats, reproj


def read_post_outputs(out_dir, p):
    h, w = int(p.height), int(p.width)
    final = _read_f16(os.path.join(out_dir, "final.rgba16f"), (h, w, 4))
    hist = _read_f16(os.path.join(out_dir, "history.rgba16f"), (h, w, 4))
    rec = _read_f16(os.path.join(out_dir, "recurrent.rgba16f"), (h, w, 4))
    return final, hist, rec


TIMING_RE = re.compile(r"TIMING mode=(\w+) device=(.+?) w=(\d+) h=(\d+) dispatch=(\d+x\d+x1) "
                       r"repeat=(\d+) total_ms=([\d.]+) per_ms=([\d.]+)")


def parse_timing(text):
    for line in text.splitlines():
        m = TIMING_RE.search(line)
        if m:
            return {"mode": m.group(1), "device": m.group(2), "w": int(m.group(3)),
                    "h": int(m.group(4)), "dispatch": m.group(5), "repeat": int(m.group(6)),
                    "total_ms": float(m.group(7)), "per_ms": float(m.group(8))}
    raise RuntimeError("no TIMING line in harness output:\n%s" % text)


# ---------------------------------------------------------------------------
# runners
# ---------------------------------------------------------------------------
class HostRunner:
    device = False

    def __init__(self, exe=HOST_BIN):
        self.exe = exe
        self.pre_spv = os.path.join(GLSL_DIR, "pre.spv")
        self.post_spv = os.path.join(GLSL_DIR, "post.spv")

    def run(self, mode, data_dir, out_dir, w, h, wlr, hlr, repeat=1, tag=None):
        os.makedirs(out_dir, exist_ok=True)
        spv = self.pre_spv if mode == "pre" else self.post_spv
        cmd = [self.exe, mode, "--data", data_dir, "--out", out_dir, "--shader", spv,
               "--w", str(w), "--h", str(h), "--wlr", str(wlr), "--hlr", str(hlr),
               "--repeat", str(repeat)]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
        if r.returncode != 0:
            raise RuntimeError("harness %s failed (%d):\n%s\n%s" % (mode, r.returncode, r.stdout, r.stderr))
        t = parse_timing(r.stdout)
        t["stderr"] = r.stderr
        return t


def _adb(args, timeout=300):
    r = subprocess.run(["adb", "-s", ADB_SERIAL] + args, capture_output=True, text=True,
                       timeout=timeout)
    return r


class DeviceRunner:
    device = True

    def __init__(self, arm_bin=ARM_BIN):
        self.arm_bin = arm_bin
        self._ensure_remote()

    def _ensure_remote(self):
        r = _adb(["shell", "mkdir -p %s/work" % DEV_ROOT])
        if r.returncode != 0:
            raise RuntimeError("adb not available: %s" % r.stderr)
        for local, remote in ((self.arm_bin, DEV_ROOT + "/vk_harness"),
                              (os.path.join(GLSL_DIR, "pre.spv"), DEV_ROOT + "/pre.spv"),
                              (os.path.join(GLSL_DIR, "post.spv"), DEV_ROOT + "/post.spv")):
            r = _adb(["push", local, remote], timeout=120)
            if r.returncode != 0:
                raise RuntimeError("adb push %s failed: %s" % (local, r.stderr))
        _adb(["shell", "chmod 755 %s/vk_harness" % DEV_ROOT])

    def run(self, mode, data_dir, out_dir, w, h, wlr, hlr, repeat=1, tag=None):
        tag = tag or ("%s_%d" % (mode, int(time.time() * 1000)))
        remote = "%s/work/%s" % (DEV_ROOT, tag)
        os.makedirs(out_dir, exist_ok=True)
        _adb(["shell", "rm -rf %s && mkdir -p %s/data %s/out" % (remote, remote, remote)])
        r = _adb(["push", data_dir + "/.", remote + "/data"], timeout=300)
        if r.returncode != 0:
            raise RuntimeError("adb push data failed: %s\n%s" % (r.stdout, r.stderr))
        inner = ("cd %s && ./vk_harness %s --data work/%s/data --out work/%s/out "
                 "--shader %s.spv --w %d --h %d --wlr %d --hlr %d --repeat %d"
                 % (DEV_ROOT, mode, tag, tag, mode, w, h, wlr, hlr, repeat))
        # Toybox flock has no `-c`: lock fd 0 on the shared lock file, then run.
        locked = "sh -c '%s' 0< %s" % (inner.replace("'", "'\\''"), DEV_LOCK)
        r = _adb(["shell", locked], timeout=1800)
        if r.returncode != 0:
            raise RuntimeError("device harness failed (%d):\nstdout:\n%s\nstderr:\n%s"
                               % (r.returncode, r.stdout, r.stderr))
        t = parse_timing(r.stdout)
        t["stderr"] = r.stderr
        pull = _adb(["pull", remote + "/out/.", out_dir], timeout=300)
        if pull.returncode != 0:
            raise RuntimeError("adb pull failed: %s" % pull.stderr)
        _adb(["shell", "rm -rf %s" % remote])
        return t


def make_runner(device=False):
    if device:
        if not os.path.exists(ARM_BIN):
            build_android_harness()
        return DeviceRunner()
    if not os.path.exists(HOST_BIN):
        build_host_harness()
    return HostRunner()


# ---------------------------------------------------------------------------
# comparison helpers
# ---------------------------------------------------------------------------
def _f16_ulp_diff(a, b):
    """Max abs error expressed in units of one fp16 ULP at 1.0 (2^-10 = 9.766e-4).

    A single ULP_at_1.0 scale makes near-zero chroma/bias features comparable with
    the mid-range ones (pure per-value spacing blows up around 0 with no meaning).
    """
    af = np.asarray(a, dtype=F16).astype(F32)
    bf = np.asarray(b, dtype=F16).astype(F32)
    if not af.size:
        return 0.0
    return float(np.abs(af - bf).max() / (2.0 ** -10))


def cmp_tensor(name, gpu, ref, *, as_f16=True, rtol=None, atol=None):
    """Compare a GPU output (fp32 or fp16) with the reference (f32 or f16).

    Returns dict with max/mean abs diff, f16 bit mismatches and max fp16 ULP.
    """
    g = np.asarray(gpu, dtype=F32)
    r = np.asarray(ref, dtype=F32)
    d = np.abs(g - r)
    out = {"name": name, "shape": list(g.shape), "max_abs": float(d.max()) if d.size else 0.0,
           "mean_abs": float(d.mean()) if d.size else 0.0}
    if as_f16:
        gh = np.asarray(gpu, dtype=F16)
        rh = np.asarray(ref, dtype=F16)
        out["f16_mismatch"] = int((gh.view(np.uint16) != rh.view(np.uint16)).sum())
        out["f16_total"] = int(gh.size)
        out["f16_max_ulp"] = _f16_ulp_diff(gh, rh)
    if rtol is not None or atol is not None:
        out["allclose"] = bool(np.allclose(g, r, rtol=rtol or 0.0, atol=atol or 0.0))
    return out


def _save_png(path, rgb):
    from PIL import Image
    a = np.clip(np.asarray(rgb, dtype=F32), 0.0, 1.0)
    a = (a * 255.0 + 0.5).astype(np.uint8)
    Image.fromarray(a).save(path)


def _bilinear_up(rgb_lr, w, h):
    """Bilinear upsample for visual comparison PNGs (LR (hl,wl,3) -> (h,w,3))."""
    hl, wl = rgb_lr.shape[:2]
    xs = (np.arange(w, dtype=F32) + 0.5) * wl / w - 0.5
    ys = (np.arange(h, dtype=F32) + 0.5) * hl / h - 0.5
    x0 = np.clip(np.floor(xs).astype(np.int32), 0, wl - 1)
    y0 = np.clip(np.floor(ys).astype(np.int32), 0, hl - 1)
    x1 = np.clip(x0 + 1, 0, wl - 1)
    y1 = np.clip(y0 + 1, 0, hl - 1)
    fx = np.clip(xs - np.floor(xs), 0, 1)[None, :, None]
    fy = np.clip(ys - np.floor(ys), 0, 1)[:, None, None]
    a = rgb_lr[y0][:, x0]
    b = rgb_lr[y0][:, x1]
    c = rgb_lr[y1][:, x0]
    d = rgb_lr[y1][:, x1]
    return (1 - fy) * ((1 - fx) * a + fx * b) + fy * ((1 - fx) * c + fx * d)


# ---------------------------------------------------------------------------
# parity case driver (GPU vs fx_prepost_ref)
# ---------------------------------------------------------------------------
def load_model():
    import fsr4_ref  # noqa: F401  (sys.path has HERE)
    with open(os.path.join(HERE, "model.json")) as f:
        return json.load(f)


def run_model(model, features_f16):
    import fsr4_ref
    res, _, _ = fsr4_ref.run_model(model, HERE, np.asarray(features_f16, dtype=F16), verbose=False)
    return np.asarray(res[13])


def run_parity_case(runner, tag, width_lr, height_lr, width, height, frame_specs, *,
                    model=None, work_root=None, save_dir=None, repeat=1, keep=False):
    """Run the GPU pre -> model -> post pipeline and compare with fx_prepost_ref.

    frame_specs: list of dicts with keys
      color_lr (hl,wl,3 float), depth (hl,wl float, optional -> zeros),
      velocity (hl,wl,2, optional -> zeros), reset (bool),
      input_exposure (optional), auto_exposure_value (optional), jitter (optional).

    Per frame this runs:
      * oracle-input shader dispatches (GPU pre fed the *reference* state, GPU post
        fed the *reference* reprojected colour + reference model output) -> strict
        shader-level parity gates (only fp32/FMA round-off remains, <= 1 fp16 ulp);
      * the independent GPU chain (GPU state flows GPU pre -> host model -> GPU post)
        -> demo PNGs and the end-to-end number (model LSB flips caused by 1-ulp
        feature ties are allowed to propagate, as they would on any device).
    """
    work_root = work_root or tempfile.mkdtemp(prefix="fsr4_prepost_")
    os.makedirs(work_root, exist_ok=True)
    if model is None:
        try:
            model = load_model()
        except Exception as e:  # pragma: no cover
            print("[warn] could not load model.json: %s -> using synthetic model output" % e)
            model = None

    pipe = F.FSR4PrePost(width_lr, height_lr, width, height, reset_on_first_frame=True)
    tex_h, tex_w = pipe.make_params(reset=True).tex_hw
    zero_hist = np.zeros((tex_h, tex_w, 4), dtype=F16)
    zero_rec = np.zeros((tex_h, tex_w, 4), dtype=F16)
    state_gpu_hist, state_gpu_rec = zero_hist, zero_rec
    state_ref_hist = None
    state_ref_rec = None
    rng = np.random.default_rng(1234)

    results = {"tag": tag, "width_lr": width_lr, "height_lr": height_lr, "width": width,
               "height": height, "frames": [], "timings": []}

    def _pre_dispatch(tag2, p, color_lr, depth, vel, hist, rec, ex, aex):
        d = os.path.join(work_root, tag2 + "_data")
        o = os.path.join(work_root, tag2 + "_out")
        write_pre_data(d, p, color_lr, depth, vel, hist, rec, ex, aex)
        t = runner.run("pre", d, o, width, height, width_lr, height_lr,
                       repeat=repeat, tag=tag2)
        feats, reproj = read_pre_outputs(o, p)
        if not keep:
            shutil.rmtree(d, ignore_errors=True)
            shutil.rmtree(o, ignore_errors=True)
        return feats, reproj, t

    def _post_dispatch(tag2, p, color_lr, reproj_in, mo, ex, aex):
        d = os.path.join(work_root, tag2 + "_data")
        o = os.path.join(work_root, tag2 + "_out")
        write_post_data(d, p, color_lr, reproj_in, mo, ex, aex)
        t = runner.run("post", d, o, width, height, width_lr, height_lr,
                       repeat=repeat, tag=tag2)
        fin, hist, rec = read_post_outputs(o, p)
        if not keep:
            shutil.rmtree(d, ignore_errors=True)
            shutil.rmtree(o, ignore_errors=True)
        return fin, hist, rec, t

    for fi, spec in enumerate(frame_specs):
        reset = bool(spec.get("reset", fi == 0))
        color = np.asarray(spec["color_lr"], dtype=F32)
        # Mirror GPU texture precision on the reference side: input colour is fp16.
        color16 = color.astype(F16).astype(F32)
        depth = np.asarray(spec.get("depth", np.zeros((height_lr, width_lr))), dtype=F32)
        vel = np.asarray(spec.get("velocity", np.zeros((height_lr, width_lr, 2))), dtype=F16)
        vel_f32 = vel.astype(F32)
        input_exposure = spec.get("input_exposure")
        auto_exposure_value = spec.get("auto_exposure_value")
        jitter = spec.get("jitter", (0.0, 0.0))
        p = pipe.make_params(reset=reset, jitter=jitter)
        color16_lr = color16.astype(F16)

        # ---------------- reference pre + reference post (pure reference chain) -------
        ref_pre = F.pre_process(
            color16, p, depth=depth, velocity=vel_f32,
            history_color=state_ref_hist, recurrent=state_ref_rec,
            input_exposure=input_exposure, auto_exposure_value=auto_exposure_value,
            fp16_storage=True, fp16_math=True)
        if model is not None:
            mo_ref = run_model(model, np.asarray(ref_pre.features, dtype=F16))
        else:
            mo_ref = rng.normal(0.0, 1.0, size=(height, width, 8)).astype(F16)
        ref_post = F.post_process(
            mo_ref.astype(F32), color16, ref_pre.reprojected_color.astype(F32), p,
            input_exposure=input_exposure, auto_exposure_value=auto_exposure_value,
            fp16_storage=True, fp16_math=True, recurrent_dtype="fp16")

        # ---------------- GPU pre: oracle-state dispatch --------------------------
        hist_or = zero_hist if reset else (state_ref_hist if state_ref_hist is not None else zero_hist)
        rec_or = zero_rec if reset else (state_ref_rec if state_ref_rec is not None else zero_rec)
        feats_or, reproj_or, t_pre = _pre_dispatch(
            "%s_f%d_pre_or" % (tag, fi), p, color16_lr, depth, vel, hist_or, rec_or,
            input_exposure, auto_exposure_value)

        # ---------------- GPU pre: chain dispatch (GPU's own state) -----------------
        if reset or (state_gpu_hist is zero_hist and state_gpu_rec is zero_rec):
            feats_ch, reproj_ch = feats_or, reproj_or
        else:
            feats_ch, reproj_ch, _ = _pre_dispatch(
                "%s_f%d_pre_ch" % (tag, fi), p, color16_lr, depth, vel,
                state_gpu_hist, state_gpu_rec, input_exposure, auto_exposure_value)

        stats = {"frame": fi, "reset": reset}
        gpu_feat7 = feats_or[..., :7].astype(F16)
        stats["features_vs_ref_f16"] = cmp_tensor(
            "features", gpu_feat7, ref_pre.features)
        stats["features_f32_max_abs"] = float(
            np.abs(feats_or[..., :7] - ref_pre.features.astype(F32)).max())
        stats["features_ch7_zero"] = bool(np.all(feats_or[..., 7] == 0.0))
        stats["reprojected"] = cmp_tensor(
            "reprojected", reproj_or[..., :3], ref_pre.reprojected_color)

        # model output from the GPU features (oracle pre) vs reference features
        if model is not None:
            mo_or = run_model(model, gpu_feat7)
            if reset or (feats_ch is feats_or):
                mo_chain = mo_or
            else:
                mo_chain = run_model(model, feats_ch[..., :7].astype(F16))
        else:
            mo_or = mo_ref.copy()
            mo_chain = mo_ref.copy()
        stats["model_output_equal"] = int((mo_or.view(np.uint16) != mo_ref.view(np.uint16)).sum())
        stats["model_output_max_abs"] = float(
            np.abs(mo_or.astype(F32) - mo_ref.astype(F32)).max())
        stats["e2e_model_output_equal"] = int(
            (mo_chain.view(np.uint16) != mo_ref.view(np.uint16)).sum())

        # ---------------- GPU post: oracle-input dispatch (ref reproj + ref model) ---
        reproj_ref_in = np.asarray(ref_pre.reprojected_color, dtype=F16)
        final_or, hist_or_out, rec_or_out, t_post = _post_dispatch(
            "%s_f%d_post_or" % (tag, fi), p, color16_lr, reproj_ref_in, mo_ref,
            input_exposure, auto_exposure_value)
        stats["final"] = cmp_tensor("final", final_or[..., :3], ref_post.final_color.astype(F16))
        stats["final_max_abs_vs_ref_f32"] = float(
            np.abs(final_or[..., :3].astype(F32) - ref_post.final_color.astype(F32)).max())
        stats["history"] = cmp_tensor("history", hist_or_out[..., :3], ref_post.history_color)
        stats["recurrent"] = cmp_tensor("recurrent", rec_or_out, ref_post.recurrent)

        # ---------------- GPU post: chain dispatch (GPU reproj + GPU model) ----------
        reproj_ch_in = np.asarray(reproj_ch[..., :3], dtype=F16)
        final_ch, hist_ch_out, rec_ch_out, _ = _post_dispatch(
            "%s_f%d_post_ch" % (tag, fi), p, color16_lr, reproj_ch_in, mo_chain,
            input_exposure, auto_exposure_value)
        stats["e2e_final"] = cmp_tensor(
            "e2e_final", final_ch[..., :3], ref_post.final_color.astype(F16))
        d_e2e = np.abs(final_ch[..., :3].astype(F32) - ref_post.final_color.astype(F32))
        stats["e2e_final"]["frac_gt_1e-2"] = float((d_e2e > 1e-2).mean())
        stats["e2e_final"]["frac_gt_1e-3"] = float((d_e2e > 1e-3).mean())

        # state handoff
        state_gpu_hist, state_gpu_rec = hist_ch_out, rec_ch_out
        state_ref_hist, state_ref_rec = ref_post.history_color, ref_post.recurrent

        results["frames"].append(stats)
        results["timings"].append({"pre": t_pre, "post": t_post})

        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            _save_png(os.path.join(save_dir, "%s_f%d_gpu.png" % (tag, fi)), final_ch[..., :3])
            _save_png(os.path.join(save_dir, "%s_f%d_ref.png" % (tag, fi)),
                      ref_post.final_color)
            _save_png(os.path.join(save_dir, "%s_f%d_lr_bilinear.png" % (tag, fi)),
                      _bilinear_up(color16, width, height))
            diff = np.abs(final_ch[..., :3].astype(F32) - ref_post.final_color)
            _save_png(os.path.join(save_dir, "%s_f%d_absdiff.png" % (tag, fi)),
                      np.clip(diff * 16.0, 0.0, 1.0))
            # reference oracle post output (GPU post given reference inputs)
            _save_png(os.path.join(save_dir, "%s_f%d_gpu_oracle.png" % (tag, fi)),
                      final_or[..., :3])

    if not keep:
        shutil.rmtree(work_root, ignore_errors=True)
    results["work_root"] = work_root if keep else None
    return results


# ---------------------------------------------------------------------------
# benchmark
# ---------------------------------------------------------------------------
def run_bench(runner, *, width_lr=160, height_lr=120, width=320, height=240, repeat=20):
    """One reset frame pre + post dispatch timing (device or host)."""
    work_root = tempfile.mkdtemp(prefix="fsr4_prepost_bench_")
    pipe = F.FSR4PrePost(width_lr, height_lr, width, height, reset_on_first_frame=True)
    p = pipe.make_params(reset=True)
    color = F.make_pattern_lr(width_lr, height_lr).astype(F16)
    pre_data = os.path.join(work_root, "pre_data")
    pre_out = os.path.join(work_root, "pre_out")
    write_pre_data(pre_data, p, color, np.zeros((height_lr, width_lr)), np.zeros((height_lr, width_lr, 2)),
                   np.zeros((height, width, 4), dtype=F16), np.zeros((height, width, 4), dtype=F16))
    t_pre = runner.run("pre", pre_data, pre_out, width, height, width_lr, height_lr,
                       repeat=repeat, tag="bench_pre")
    # synthesize a post input from the GPU features via the model (on host)
    try:
        model = load_model()
        feats = _read_f32(os.path.join(pre_out, "features.f32"), (height, width, 8))
        mo = run_model(model, feats[..., :7].astype(F16))
    except Exception as e:  # pragma: no cover
        print("[bench] model unavailable (%s), using random model output" % e)
        mo = np.random.default_rng(0).normal(size=(height, width, 8)).astype(F16)
    post_data = os.path.join(work_root, "post_data")
    post_out = os.path.join(work_root, "post_out")
    write_post_data(post_data, p, color, np.zeros((height, width, 3), dtype=F16), mo)
    t_post = runner.run("post", post_data, post_out, width, height, width_lr, height_lr,
                        repeat=repeat, tag="bench_post")
    shutil.rmtree(work_root, ignore_errors=True)
    return {"pre": t_pre, "post": t_post, "repeat": repeat,
            "device": t_pre["device"], "is_device": runner.device}


# ---------------------------------------------------------------------------
# demos
# ---------------------------------------------------------------------------
def _demo_frames(wl, hl, temporal=False):
    frames = [{"color_lr": F.make_pattern_lr(wl, hl, 0.0, 0.0), "reset": True}]
    if temporal:
        vel = np.broadcast_to(np.array([-2.0, -1.0], dtype=F32)[None, None, :],
                              (hl, wl, 2)).copy()
        depth = (np.arange(hl, dtype=F32)[:, None] / F32(hl) + np.zeros((hl, wl), dtype=F32)).astype(F32)
        frames.append({"color_lr": F.make_pattern_lr(wl, hl, 2.0, 1.0),
                       "velocity": vel, "depth": depth, "reset": False})
        frames.append({"color_lr": F.make_pattern_lr(wl, hl, 2.0, 1.0),
                       "velocity": np.zeros((hl, wl, 2), dtype=F32), "depth": depth, "reset": False})
    return frames


def run_demo(runner, save_dir=ARTIFACTS, model=None, repeat=1):
    """64x40 reset, 320x240 reset, 320x240 3-frame temporal; saves PNGs + JSON."""
    os.makedirs(save_dir, exist_ok=True)
    if model is None:
        model = load_model()
    summary = {"device": runner.device, "cases": []}

    cases = [
        ("64x40_reset", 32, 20, 64, 40, _demo_frames(32, 20, temporal=False)),
        ("320x240_reset", 160, 120, 320, 240, _demo_frames(160, 120, temporal=False)),
        ("320x240_temporal3", 160, 120, 320, 240, _demo_frames(160, 120, temporal=True)),
    ]
    for tag, wl, hl, w, h, frames in cases:
        res = run_parity_case(runner, tag, wl, hl, w, h, frames, model=model,
                              save_dir=save_dir, repeat=repeat, keep=False)
        summary["cases"].append(res)
        for st in res["frames"]:
            print("[demo] %s f%d final max_abs=%.3g mean=%.3g f16_ulp=%d | feats max=%.3g f16_ulp=%d | "
                  "reproj max=%.3g | hist ulp=%d | rec ulp=%d"
                  % (tag, st["frame"], st["final"]["max_abs"], st["final"]["mean_abs"],
                     st["final"]["f16_max_ulp"], st["features_f32_max_abs"],
                     st["features_vs_ref_f16"]["f16_max_ulp"], st["reprojected"]["max_abs"],
                     st["history"]["f16_max_ulp"], st["recurrent"]["f16_max_ulp"]))
        print("[demo] %s timings pre=%.3fms post=%.3fms (per dispatch)"
              % (tag, res["timings"][0]["pre"]["per_ms"], res["timings"][0]["post"]["per_ms"]))
    with open(os.path.join(save_dir, "gpu_demo.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description="FSR4 4.0.2 pre/post Vulkan compute port driver")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("build", help="compile shaders + host and Android harness binaries")

    p_self = sub.add_parser("selftest", help="parity cases on host (lavapipe) or device")
    p_self.add_argument("--device", action="store_true")
    p_self.add_argument("--repeat", type=int, default=1)
    p_self.add_argument("--save-dir", default=None)

    p_demo = sub.add_parser("demo", help="PNG demos (64x40 reset, 320x240 reset, 320x240 temporal)")
    p_demo.add_argument("--device", action="store_true")
    p_demo.add_argument("--repeat", type=int, default=1)
    p_demo.add_argument("--save-dir", default=ARTIFACTS)

    p_bench = sub.add_parser("bench", help="timing only")
    p_bench.add_argument("--device", action="store_true")
    p_bench.add_argument("--repeat", type=int, default=20)
    p_bench.add_argument("--wlr", type=int, default=160)
    p_bench.add_argument("--hlr", type=int, default=120)
    p_bench.add_argument("--w", type=int, default=320)
    p_bench.add_argument("--h", type=int, default=240)

    a = ap.parse_args(argv)

    if a.cmd == "build":
        print("shaders:", compile_shaders())
        print("host harness:", build_host_harness())
        print("android harness:", build_android_harness())
        return 0

    if a.cmd == "selftest":
        runner = make_runner(a.device)
        model = None
        try:
            model = load_model()
        except Exception as e:
            print("[selftest] model unavailable: %s" % e)
        cases = [
            ("selftest_64x40_reset", 32, 20, 64, 40, _demo_frames(32, 20)),
            ("selftest_320x240_reset", 160, 120, 320, 240, _demo_frames(160, 120)),
            ("selftest_320x240_temporal3", 160, 120, 320, 240, _demo_frames(160, 120, temporal=True)),
        ]
        ok = True
        for tag, wl, hl, w, h, frames in cases:
            res = run_parity_case(runner, tag, wl, hl, w, h, frames, model=model,
                                  save_dir=a.save_dir, repeat=a.repeat)
            for st in res["frames"]:
                # acceptance: same band / low error in fp16 storage
                # shader-level acceptance (oracle inputs): <= 2e-3 abs (1 fp16 ulp
                # band at ~0.5). The independent GPU chain (e2e_final) is reported
                # but not gated: 1-ulp feature ties flip int8 model LSBs and
                # propagate as legitimate model noise on any non-bit-exact stack.
                cond = (st["features_vs_ref_f16"]["max_abs"] <= 2e-3
                        and st["reprojected"]["max_abs"] <= 2e-3
                        and st["final"]["max_abs"] <= 2e-3
                        and st["history"]["max_abs"] <= 2e-3
                        and st["recurrent"]["max_abs"] <= 2e-3)
                ok = ok and cond
                print("[selftest] %s f%d ok=%s: feats ulp=%.1f max=%.3g mism=%d | reproj max=%.3g | "
                      "final max=%.3g | hist max=%.3g | rec max=%.3g | model mism=%d max=%.3g | "
                      "e2e max=%.3g mean=%.3g frac>1e-2=%.4f"
                      % (tag, st["frame"], cond,
                         st["features_vs_ref_f16"]["f16_max_ulp"], st["features_f32_max_abs"],
                         st["features_vs_ref_f16"]["f16_mismatch"], st["reprojected"]["max_abs"],
                         st["final"]["max_abs"], st["history"]["max_abs"],
                         st["recurrent"]["max_abs"], st["model_output_equal"],
                         st["model_output_max_abs"], st["e2e_final"]["max_abs"],
                         st["e2e_final"]["mean_abs"], st["e2e_final"]["frac_gt_1e-2"]))
            print("[selftest] timings pre=%.3fms post=%.3fms"
                  % (res["timings"][0]["pre"]["per_ms"], res["timings"][0]["post"]["per_ms"]))
        print("[selftest] %s" % ("PASS" if ok else "FAIL"))
        return 0 if ok else 1

    if a.cmd == "demo":
        runner = make_runner(a.device)
        run_demo(runner, save_dir=a.save_dir, repeat=a.repeat)
        return 0

    if a.cmd == "bench":
        runner = make_runner(a.device)
        res = run_bench(runner, width_lr=a.wlr, height_lr=a.hlr, width=a.w, height=a.h,
                        repeat=a.repeat)
        print(json.dumps(res, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
