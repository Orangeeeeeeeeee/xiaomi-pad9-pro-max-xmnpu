#!/usr/bin/env python3
"""P1 ConvTranspose stride=1 single-window device validation (one frozen case).

Frozen case: ONNX ConvTranspose, f16 compute, N=1, x [1,16,16,16] f32,
w [16,16,3,3] f32 (random deterministic values), bias [16], pads [1,1,1,1],
strides [1,1], dilations [1,1], group 1 -> y [1,16,16,16].  This matches the
already-verified stock Conv spatial envelope (kernel 3x3, C=OC=16, 16x16)
and exercises the new P1 lowering (spatial-flipped weights + equivalent Conv
pads) with only the stock convSplitHW.elf / demo_add_f16_add.elf baseline ELFs
and no guard changes.  The reference is ONNX Runtime CPU f32; the compiled
host interpreter output is recorded and checked against it at freeze time.

  --check: host-only frozen pin + plan/io contract + strict guard/preflight.
  --generate-artifacts DIR: reproduce the frozen artifact set (fresh/empty DIR).
  --run --confirm-window: exactly ONE device window on the frozen case:
    health before -> push plan/2 ELFs/2 consts/1 input -> device flock +
    timeout 30 -> pull output -> compare f16 NHWC physical bytes unpacked to
    f32 NCHW against frozen ONNX Runtime reference (atol=rtol=0.02) -> health
    after and boot/root transition -> remove remote temp dir -> evidence JSON.
    No retry, no variant switch; a failed window writes FROZEN.json.

Device access: adb 192.168.233.158:5555.  Kernel execution is under
/data/local/tmp/fsr4_npu/.devlock and only writes inside
/data/local/tmp/fsr4_npu; no system partition/property/boot is modified.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

DEVICE = "192.168.233.158:5555"
DEV_ROOT = "/data/local/tmp/fsr4_npu"
DEV_LOCK = DEV_ROOT + "/.devlock"
LIB_PATH = DEV_ROOT + ":/vendor/lib64:/system/lib64"
RUNNER_TIMEOUT_S = 30

ART_DIR = os.path.join(
    ROOT, "artifacts", "xmnpu", "p1_convtranspose_static", "case16x16x16_f16")
EVIDENCE_PARENT = os.path.join(ROOT, "artifacts", "xmnpu", "p1_convtranspose_static")

CASE = "ct16x16x16_f16_stride1_pad1"
MODEL_NAME = "model.onnx"
PLAN_NAME = "plan.xkg"
IO_NAME = "io_layout.json"
META_NAME = "meta.json"
REF_NAME = "reference_y.npy"
HOST_NAME = "host_y.npy"
INPUT_FILE = "inputs/x.bin"
CONST_BIAS = "consts/bias_y_fbaaa025.bin"
CONST_W = "consts/s_conv_y__w.bin"
ELF_NAMES = ("convSplitHW.elf", "demo_add_f16_add.elf")
INPUTS = (("in_x", INPUT_FILE), ("bias_y_fbaaa025", CONST_BIAS),
          ("s_conv_y__w", CONST_W))
OUT_BUF = "v_y"
OUT_FILE = "outputs/y.bin"
EVIDENCE_OUT = "out_v_y.bin"
OUT_BYTES = 8192
X_SHAPE = (1, 16, 16, 16)
Y_SHAPE = (1, 16, 16, 16)
ATOL = 0.02
RTOL = 0.02
BASELINE_WAIVERS = 42
# full sha256 of the two stock ELFs, filled after first generation
ELF_BASELINES = {
    "convSplitHW.elf":
        "1c11d990910eac79e1b238e7aef3fb4d125feeeb8cb9bcee6782200fafe3a5e8",
    "demo_add_f16_add.elf":
        "1a7f6db2734a7e87596a990f70b5d79e9321f5ada41873c50c62850daf2b91db",
}
# The verified baseline ELF shapes from notes/xmnpu-guard.md §3.
PINNED: dict[str, tuple[int, str]] = {
    "model.onnx": (9512, "5c68b3fbfa3bd5a6627e767a2b3144fe253f46f783666574d59c296435720124"),
    "plan.xkg": (1488, "9388dc0e3c0f56c635d9b493e08cd60c74f7d4ebdd59ace02a9a7ede9e47dd66"),
    "io_layout.json": (1161, "dc87d34fca80165b7b566e1fa9bbf148ee757439f4350eafba35b3a4e6caeb94"),
    "convSplitHW.elf": (5168, "1c11d990910eac79e1b238e7aef3fb4d125feeeb8cb9bcee6782200fafe3a5e8"),
    "demo_add_f16_add.elf": (2600, "1a7f6db2734a7e87596a990f70b5d79e9321f5ada41873c50c62850daf2b91db"),
    "consts/bias_y_fbaaa025.bin": (12288, "3be315a6d781d3f22963963d2e97b00922299996f217d73410a920eb54a6bb02"),
    "consts/s_conv_y__w.bin": (8704, "24737973cb36aa7a7d858d7bdfffb6dd15c0609d44bc092ddd70f74f42d3a5de"),
    "inputs/x.bin": (14464, "2d24e7285f7b8ed82ed593fb00c35bb337488440633facdcb708c0e2b997d37c"),
    "reference_y.npy": (16512, "839ba0e8bb345f2b16762d34159d3495ef4e8cab03e46b8d7288c9f92e715ea8"),
    "host_y.npy": (16512, "4b5b8e416f68bc033d27895db78050c2e7d75ba2cc85da7e096925f3aa2fa8ee"),
}


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json(path: str, obj) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2, sort_keys=True)
        fh.write("\n")


def _now_stamp() -> str:
    return time.strftime("%Y%m%d_%H%M%S")


def validate_timestamp(timestamp: str) -> None:
    if not timestamp or not re.fullmatch(r"\d{8}_\d{6}", timestamp):
        raise ValueError("timestamp must be YYYYMMDD_HHMMSS")
    try:
        parsed = time.strptime(timestamp, "%Y%m%d_%H%M%S")
    except ValueError:
        raise ValueError("timestamp must be YYYYMMDD_HHMMSS") from None
    if time.strftime("%Y%m%d_%H%M%S", parsed) != timestamp:
        raise ValueError("timestamp must be YYYYMMDD_HHMMSS")


def remote_dir_for(timestamp: str) -> str:
    validate_timestamp(timestamp)
    return DEV_ROOT + "/xmnpu/p1_ct16_" + timestamp


def _parse_plan(plan_text: str) -> dict:
    bufs: dict[str, dict] = {}
    nodes: list[dict] = []
    edges = 0
    for line in plan_text.splitlines():
        p = line.split()
        if line.startswith("buf ") and len(p) >= 4:
            bufs[p[1]] = {"size": int(p[2]), "init": p[3]}
        elif line.startswith("node ") and len(p) >= 4:
            nodes.append({"name": p[1], "elf": p[2], "kind": p[3]})
        elif line.startswith("edge "):
            edges += 1
    return {"buffers": bufs, "nodes": nodes, "edges": edges}


def _expected_plan_signature() -> dict:
    return {
        "buffers": {
            "in_x": {"size": 14464, "init": "in"},
            "bias_y_fbaaa025": {"size": 12288, "init": "in"},
            "s_conv_y__w": {"size": 8704, "init": "in"},
            "s_conv_y": {"size": 12288, "init": "out"},
            "v_y": {"size": 8192, "init": "out"},
        },
        "nodes": [
            {"name": "n0_s_conv_y", "elf": "convSplitHW.elf", "kind": "convSplitHW"},
            {"name": "n1_tile_add_f16", "elf": "demo_add_f16_add.elf", "kind": "DemoAddKernel"},
        ],
        "edges": 1,
    }


def _inventory(art_dir: str) -> set[str]:
    out = set()
    for base, _dirs, files in os.walk(art_dir):
        for name in files:
            out.add(os.path.relpath(os.path.join(base, name), art_dir).replace(os.sep, "/"))
    return out


def _load_io(art_dir: str = ART_DIR) -> dict:
    with open(os.path.join(art_dir, IO_NAME), "r", encoding="utf-8") as fh:
        return json.load(fh)


def _check_meta(meta: dict, plan_sig: dict) -> list[str]:
    p: list[str] = []
    if meta.get("case") != CASE:
        p.append("meta case mismatch")
    if meta.get("dtype") != "f16":
        p.append("meta dtype != f16")
    spec = meta.get("spec") or {}
    want_spec = {
        "x_shape": [1, 16, 16, 16], "w_shape": [16, 16, 3, 3],
        "bias_shape": [16], "strides": [1, 1], "pads": [1, 1, 1, 1],
        "dilations": [1, 1], "group": 1, "output_padding": [0, 0],
    }
    if spec != want_spec:
        p.append("meta spec mismatch")
    if meta.get("output_shape") != [1, 16, 16, 16]:
        p.append("meta output_shape mismatch")
    if meta.get("tolerance") != {"atol": ATOL, "rtol": RTOL}:
        p.append("meta tolerance mismatch")
    if meta.get("elf_names") != list(ELF_NAMES):
        p.append("meta elf_names mismatch")
    if meta.get("plan") != plan_sig:
        p.append("meta plan signature mismatch")
    tol = meta.get("host_vs_reference") or {}
    if tol.get("atol") != ATOL or tol.get("rtol") != RTOL:
        p.append("meta host_vs_reference tolerance mismatch")
    ma = tol.get("max_abs")
    if not isinstance(ma, (int, float)) or not np.isfinite(ma) or ma > ATOL:
        p.append("meta host_vs_reference max_abs missing/invalid")
    if meta.get("guard_waived") != BASELINE_WAIVERS:
        p.append("meta guard_waived != %d" % BASELINE_WAIVERS)
    return p


def check_artifacts(art_dir: str = ART_DIR) -> list[str]:
    problems: list[str] = []
    if not os.path.isdir(art_dir):
        return ["artifact directory missing: %s" % art_dir]
    present = _inventory(art_dir)
    expected = set(PINNED) | {META_NAME}
    extra = sorted(present - expected)
    missing = sorted(expected - present)
    if extra:
        problems.append("unexpected artifact files: " + ", ".join(extra))
    if missing:
        problems.append("missing artifact files: " + ", ".join(missing))
    for rel, (size, sha) in PINNED.items():
        path = os.path.join(art_dir, rel)
        if not os.path.isfile(path):
            continue
        data = open(path, "rb").read()
        if len(data) != size:
            problems.append("%s size %d != %d" % (rel, len(data), size))
        if _sha256_bytes(data) != sha:
            problems.append("%s sha256 mismatch" % rel)
    if problems:
        return problems
    if not PINNED:
        return ["PINNED table is empty"]
    for elf, sha in ELF_BASELINES.items():
        if not sha:
            problems.append("ELF baseline sha missing for " + elf)
        elif PINNED.get(elf, (0, ""))[1] != sha:
            problems.append("frozen %s is not the documented stock baseline" % elf)
    try:
        meta = json.load(open(os.path.join(art_dir, META_NAME), encoding="utf-8"))
        io = _load_io(art_dir)
        plan_text = open(os.path.join(art_dir, PLAN_NAME), encoding="utf-8").read()
    except Exception as exc:  # noqa: BLE001
        return ["artifact json/plan parse failed: %s" % exc]
    plan = _parse_plan(plan_text)
    sig = {"buffers": plan["buffers"], "nodes": plan["nodes"], "edges": plan["edges"]}
    want = _expected_plan_signature()
    if sig != want:
        problems.append("plan buffers/nodes/edges differ from frozen contract")
    if _sha256_bytes(plan_text.encode("utf-8")) != PINNED.get(PLAN_NAME, (0, ""))[1]:
        problems.append("plan sha differs from pin (text hash)")
    problems.extend(_check_meta(meta, sig))
    if plan["buffers"].get("in_x", {}).get("size") != PINNED.get(INPUT_FILE, (0, ""))[0]:
        problems.append("input pin size differs from plan in_x size")
    if plan["buffers"].get("v_y", {}).get("size") != OUT_BYTES:
        problems.append("plan v_y size != OUT_BYTES")
    xi = (io.get("inputs") or {}).get("x") or {}
    yo = (io.get("outputs") or {}).get("y") or {}
    if (xi.get("buffer") != "in_x" or xi.get("logical_shape") != [1, 16, 16, 16]
            or xi.get("channel_pad") != 16 or xi.get("dtype_in") != "f32"):
        problems.append("io input x contract mismatch")
    if (yo.get("buffer") != OUT_BUF or yo.get("logical_shape") != [1, 16, 16, 16]
            or yo.get("channel_pad") != 16):
        problems.append("io output y contract mismatch")
    ref = np.load(os.path.join(art_dir, REF_NAME), allow_pickle=False)
    host = np.load(os.path.join(art_dir, HOST_NAME), allow_pickle=False)
    if ref.shape != Y_SHAPE or ref.dtype != np.float32:
        problems.append("reference_y shape/dtype mismatch")
    if host.shape != Y_SHAPE or host.dtype != np.float32:
        problems.append("host_y shape/dtype mismatch")
    if not (np.all(np.isfinite(ref)) and np.all(np.isfinite(host))):
        problems.append("reference/host contains non-finite values")
    elif float(np.max(np.abs(host - ref))) > ATOL:
        problems.append("host_y differs from reference beyond tolerance")
    return problems


def guard_summary_ok(output: str, rc: int) -> bool:
    if rc != 0:
        return False
    pat = re.compile(r"^== PLAN .* : PASS \(strict=True errors=0 warnings=0 "
                     r"infos=0 waived=(\d+)\) ==$")
    hits = []
    for line in output.splitlines():
        m = pat.match(line.strip())
        if m:
            hits.append(int(m.group(1)))
    return hits == [BASELINE_WAIVERS]


def _preflight_ok(output: str, rc: int) -> bool:
    if rc != 0:
        return False
    if not re.search(r"^== XNPU PREFLIGHT: PASS \(strict=True, allow_waiver=True, "
                     r"fail_on_warn=False\) ==$", output, re.M):
        return False
    m = re.search(r"^targets=1 \(plans=1 elfs=2\) unwaived_errors=0 "
                  r"unwaived_warnings=0 waived=(\d+) missing=0 \(unwaived=0\)$",
                  output, re.M)
    return bool(m) and int(m.group(1)) == BASELINE_WAIVERS


def _guard_and_preflight(art_dir: str = ART_DIR) -> tuple[bool, str]:
    plan_path = os.path.join(art_dir, PLAN_NAME)
    out = ""
    cmd = [sys.executable, os.path.join(HERE, "xmnpu_guard.py"),
           "plan", "--summary", "--elf-root", art_dir, plan_path]
    try:
        cp = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True,
                            timeout=120, check=False)
        out += (cp.stdout or "") + (cp.stderr or "")
        guard_ok = guard_summary_ok(out, cp.returncode)
    except Exception as exc:  # noqa: BLE001
        return False, out + "guard invocation failed: %s" % exc
    if not guard_ok:
        return False, out
    cmd2 = [sys.executable, os.path.join(HERE, "xmnpu_preflight.py"),
            "--allow-waiver", "--summary", "--elf-root", art_dir, plan_path]
    try:
        cp = subprocess.run(cmd2, cwd=ROOT, capture_output=True, text=True,
                            timeout=120, check=False)
        out2 = (cp.stdout or "") + (cp.stderr or "")
        out += out2
        return _preflight_ok(out2, cp.returncode), out
    except Exception as exc:  # noqa: BLE001
        return False, out + "preflight invocation failed: %s" % exc


def preflight_problems(art_dir: str = ART_DIR) -> tuple[list[str], str]:
    problems = check_artifacts(art_dir)
    ok, output = _guard_and_preflight(art_dir)
    if not ok:
        problems.append("guard/preflight strict check did not report PASS "
                        "(expected repairs=0 warnings=0 waived=%d)"
                        % BASELINE_WAIVERS)
    return problems, output


def _run_script(remote_dir: str) -> str:
    infiles = " ".join("--in-file %s:%s" % (name, shlex.quote(fname))
                       for name, fname in INPUTS)
    return (
        "#!/system/bin/sh\n"
        "exec 0< %s || exit 91\n"
        "flock -x 0 || exit 92\n"
        "cd %s || exit 93\n"
        "export LD_LIBRARY_PATH=%s\n"
        "timeout %d ../xmnpu_kgraph_run --plan %s --elf-dir . %s "
        "--out-file %s:%s\n"
        "rc=$?\n"
        "echo RUNNER_RC=$rc\n"
        "exit $rc\n"
    ) % (
        shlex.quote(DEV_LOCK), shlex.quote(remote_dir),
        shlex.quote(LIB_PATH), RUNNER_TIMEOUT_S, shlex.quote(PLAN_NAME),
        infiles, OUT_BUF, shlex.quote(OUT_FILE),
    )


def _run(cmd, timeout=30):
    try:
        cp = subprocess.run(cmd, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True,
                            timeout=timeout)
        return cp.returncode, cp.stdout
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout or ""
        if isinstance(out, bytes):
            out = out.decode("utf-8", "replace")
        return 124, "TIMEOUT: %s\n%s" % (cmd, out)


def adb(*args, timeout=30):
    return _run(["adb", "-s", DEVICE] + list(args), timeout=timeout)


def _uptime_seconds(text: str):
    try:
        return float(text.split()[0])
    except Exception:  # noqa: BLE001
        return None


def device_health() -> dict:
    """Read adb listing, boot id, uptime and root.  Never raises."""
    problems: list[str] = []
    rc, devs = adb("devices")
    lines = [ln.split() for ln in devs.splitlines() if ln.strip()]
    listed = any(len(p) >= 2 and p[0] == DEVICE and p[1] == "device"
                 for p in lines)
    if rc != 0 or not listed:
        problems.append("adb devices did not list %s as device: %r"
                        % (DEVICE, devs.strip()))
    rc1, boot = adb("shell", "cat /proc/sys/kernel/random/boot_id")
    rc2, up = adb("shell", "cat /proc/uptime")
    rc3, root = adb("shell", "su -c id")
    b = boot.strip().splitlines()[-1].strip() if boot.strip() else ""
    if rc1 != 0 or not b:
        problems.append("boot_id read failed rc=%d" % rc1)
    if rc2 != 0 or _uptime_seconds(up) is None:
        problems.append("uptime read/parse failed: %r" % up)
    if rc3 != 0 or "uid=0" not in root:
        problems.append("root uid=0 missing: %r" % root)
    return {"ok": not problems, "boot_id": b, "uptime": up.strip(),
            "id": root.strip(), "problems": problems}


def _check_transition(h0: dict, h1: dict) -> list[str]:
    problems: list[str] = []
    if h0.get("boot_id") != h1.get("boot_id"):
        problems.append("boot_id changed: %r -> %r"
                        % (h0.get("boot_id"), h1.get("boot_id")))
    u0 = _uptime_seconds(h0.get("uptime", ""))
    u1 = _uptime_seconds(h1.get("uptime", ""))
    if u0 is None or u1 is None:
        problems.append("uptime not parseable: %r -> %r"
                        % (h0.get("uptime"), h1.get("uptime")))
    elif u1 < u0:
        problems.append("uptime not monotonic: %r -> %r"
                        % (h0.get("uptime"), h1.get("uptime")))
    if "uid=0" not in h1.get("id", ""):
        problems.append("root lost after run: id=%r" % h1.get("id"))
    return problems


def _unpack_output(got: bytes, io: dict | None = None) -> np.ndarray:
    if io is None:
        io = _load_io()
    ent = io["outputs"]["y"]
    n, c, h, w = (int(v) for v in ent["logical_shape"])
    cp = int(ent["channel_pad"])
    need = n * h * w * cp * 2
    if len(got) != need:
        raise ValueError("output bytes %d != physical %d" % (len(got), need))
    phys = np.frombuffer(got, dtype="<f2").reshape(n, h, w, cp)
    out = np.transpose(phys[..., :c].astype(np.float32), (0, 3, 1, 2))
    return np.ascontiguousarray(out)


def _pack_reference(io: dict, ref: np.ndarray) -> bytes:
    ent = io["outputs"]["y"]
    n, c, h, w = (int(v) for v in ent["logical_shape"])
    cp = int(ent["channel_pad"])
    if tuple(ref.shape) != (n, c, h, w):
        raise ValueError("reference shape mismatch")
    phys = np.zeros((n, h, w, cp), dtype=np.float16)
    phys[..., :c] = np.transpose(ref.astype(np.float16), (0, 2, 3, 1))
    return phys.astype("<f2").tobytes()


def compare_output(got: bytes, reference: np.ndarray, io: dict | None = None) -> dict:
    comp = {
        "ok": False, "atol": ATOL, "rtol": RTOL,
        "got_bytes": len(got), "want_bytes": OUT_BYTES,
        "max_abs": None, "finite": None, "shape": None, "error": None,
    }
    try:
        out = _unpack_output(got, io)
    except Exception as exc:  # noqa: BLE001
        comp["error"] = str(exc)
        return comp
    comp["shape"] = list(out.shape)
    comp["finite"] = bool(np.all(np.isfinite(out)))
    if tuple(out.shape) != Y_SHAPE:
        comp["error"] = "unpacked shape %r != %r" % (out.shape, Y_SHAPE)
        return comp
    if tuple(reference.shape) != Y_SHAPE:
        comp["error"] = "reference shape mismatch"
        return comp
    diff = out.astype(np.float64) - reference.astype(np.float64)
    comp["max_abs"] = float(np.max(np.abs(diff)))
    comp["ok"] = bool(comp["finite"] and np.allclose(
        out, reference, atol=ATOL, rtol=RTOL))
    return comp


def _write_sha256sums(evidence_dir: str, art_dir: str = ART_DIR) -> None:
    lines = []
    for name in sorted(PINNED):
        lines.append("%s  %s" % (_sha256_file(os.path.join(art_dir, name)), name))
    for name in sorted(os.listdir(evidence_dir)):
        if name == "sha256sums.txt":
            continue
        path = os.path.join(evidence_dir, name)
        if os.path.isfile(path):
            lines.append("%s  %s" % (_sha256_file(path), name))
    with open(os.path.join(evidence_dir, "sha256sums.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")


def run_once(timestamp: str | None = None, evidence_parent: str | None = None,
             art_dir: str = ART_DIR) -> dict:
    """Execute exactly one frozen-case window; no retry or variant change."""
    ts = timestamp or _now_stamp()
    validate_timestamp(ts)
    problems, pf_out = preflight_problems(art_dir)
    if problems:
        raise RuntimeError("host preflight failed; device not touched: "
                           + "; ".join(problems))
    remote_dir = remote_dir_for(ts)
    parent = evidence_parent or EVIDENCE_PARENT
    evidence_dir = os.path.join(parent, "evidence_ct16_%s" % ts)
    if os.path.exists(evidence_dir):
        raise RuntimeError("evidence directory already exists: " + evidence_dir)
    os.makedirs(evidence_dir)
    with open(os.path.join(evidence_dir, "guard_preflight.txt"), "w") as fh:
        fh.write(pf_out)
    result = {
        "ok": False, "case": CASE, "timestamp": ts, "remote_dir": remote_dir,
        "evidence_dir": evidence_dir, "attempts": 0, "retry": False,
        "variant_switch": False, "guard_strict_required": True,
        "pins": {name: sha for name, (_, sha) in PINNED.items()},
        "output_bytes": OUT_BYTES, "output_file": OUT_FILE,
        "reference_file": REF_NAME, "reference_shape": list(Y_SHAPE),
        "tolerance": {"atol": ATOL, "rtol": RTOL},
        "started": time.strftime("%Y-%m-%d %H:%M:%S"), "finished": None,
        "health_before": None, "health_after": None,
        "transition_problems": [], "runner": None, "pull": None,
        "comparison": None, "out_sha256": None, "out_bytes": None,
        "compare": None, "match": False,
        "cleanup": {"skipped": True, "ok": None, "rc": None},
        "failed_at": None, "error": None,
    }
    ref = np.load(os.path.join(art_dir, REF_NAME), allow_pickle=False)
    cleanup_needed = False
    stage = "init"
    try:
        for src, dst in ((PLAN_NAME, "frozen_plan.xkg"),
                         (IO_NAME, "frozen_io_layout.json"),
                         (REF_NAME, "frozen_reference_y.npy"),
                         (META_NAME, "frozen_meta.json")):
            shutil.copyfile(os.path.join(art_dir, src),
                            os.path.join(evidence_dir, dst))
        stage = "health_before"
        health_before = device_health()
        result["health_before"] = health_before
        _write_json(os.path.join(evidence_dir, "health_before.json"), health_before)
        if not health_before["ok"]:
            result["failed_at"] = "health_before"
            result["error"] = ("health_before failed: "
                               + "; ".join(health_before["problems"]))
            return result
        cleanup_needed = True
        result["cleanup"] = {"skipped": False, "ok": None, "rc": None}
        stage = "mkdir"
        rc, out = adb("shell", "mkdir -p " + " ".join(shlex.quote(p) for p in (
            remote_dir, remote_dir + "/consts", remote_dir + "/inputs",
            remote_dir + "/outputs")))
        if rc != 0:
            raise RuntimeError("mkdir failed rc=%d: %s" % (rc, out.strip()))
        stage = "push"
        script_local = os.path.join(evidence_dir, "run_ct16.sh")
        with open(script_local, "w") as fh:
            fh.write(_run_script(remote_dir))
        chk = subprocess.run(["sh", "-n", script_local],
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, timeout=10)
        if chk.returncode != 0:
            raise RuntimeError("sh -n failed: " + chk.stdout.strip())
        pushes = [(name, os.path.join(art_dir, name)) for name in ELF_NAMES]
        pushes.append((PLAN_NAME, os.path.join(art_dir, PLAN_NAME)))
        pushes.extend((fname, os.path.join(art_dir, fname)) for _, fname in INPUTS)
        pushes.append(("run_ct16.sh", script_local))
        for remote_name, local in pushes:
            rc, out = adb("push", local, remote_dir + "/" + remote_name,
                          timeout=60)
            if rc != 0:
                raise RuntimeError("push %s failed rc=%d: %s"
                                   % (remote_name, rc, out.strip()))
        stage = "runner"
        result["attempts"] = 1
        t0 = time.time()
        adb_rc, runner_out = adb(
            "shell", 'su -c "sh %s"' % (remote_dir + "/run_ct16.sh"),
            timeout=RUNNER_TIMEOUT_S + 20)
        elapsed = round(time.time() - t0, 3)
        with open(os.path.join(evidence_dir, "runner.txt"), "w") as fh:
            fh.write(runner_out)
        m = re.search(r"RUNNER_RC=(\d+)", runner_out)
        runner_rc = int(m.group(1)) if m else None
        runner_ok = bool(adb_rc == 0 and runner_rc == 0)
        result["runner"] = {"adb_rc": adb_rc, "rc": runner_rc,
                            "elapsed_s": elapsed, "ok": runner_ok,
                            "output": runner_out}
        stage = "pull"
        pull_ok = False
        got = None
        if runner_ok:
            out_local = os.path.join(evidence_dir, EVIDENCE_OUT)
            prc, pout = adb("pull", remote_dir + "/" + OUT_FILE,
                            out_local, timeout=60)
            if prc == 0 and os.path.exists(out_local):
                got = open(out_local, "rb").read()
                pull_ok = True
                result["pull"] = {"rc": prc, "ok": True, "bytes": len(got),
                                  "sha256": _sha256_bytes(got)}
                result["out_bytes"] = len(got)
                result["out_sha256"] = _sha256_bytes(got)
            else:
                result["pull"] = {"rc": prc, "ok": False,
                                  "error": pout.strip()}
        else:
            result["pull"] = {"ok": False, "skipped": True}
        stage = "compare"
        comp = compare_output(got, ref) if got is not None else {
            "ok": False, "error": "no output pulled", "atol": ATOL,
            "rtol": RTOL, "got_bytes": 0, "want_bytes": OUT_BYTES}
        result["comparison"] = comp
        result["compare"] = {
            "ok": bool(comp.get("ok")), "max_abs": comp.get("max_abs"),
            "atol": ATOL, "rtol": RTOL, "shape": comp.get("shape"),
            "finite": comp.get("finite"),
        }
        result["match"] = bool(comp.get("ok"))
        stage = "health_after"
        health_after = device_health()
        result["health_after"] = health_after
        _write_json(os.path.join(evidence_dir, "health_after.json"), health_after)
        transition = _check_transition(health_before, health_after)
        result["transition_problems"] = transition
        health_after_ok = bool(health_after["ok"]) and not transition
        if not health_after_ok:
            result["failed_at"] = "health_after"
            result["error"] = ("health_after failed: "
                               + "; ".join(health_after["problems"] + transition))
        elif not runner_ok:
            result["failed_at"] = "runner"
            result["error"] = ("runner failed: adb_rc=%r runner_rc=%r"
                               % (adb_rc, runner_rc))
        elif not pull_ok:
            result["failed_at"] = "pull"
            result["error"] = ("pull failed: "
                               + str((result["pull"] or {}).get("error", "")))
        elif not result["match"]:
            result["failed_at"] = "compare"
            result["error"] = ("output mismatch: max_abs=%r atol=%r rtol=%r "
                               "(%s); no retry" % (
                                   comp.get("max_abs"), ATOL, RTOL,
                                   comp.get("error") or "allclose failed"))
        else:
            result["ok"] = True
    except Exception as exc:  # noqa: BLE001
        if result["failed_at"] is None:
            result["failed_at"] = stage
            result["error"] = "%s: %s" % (stage, exc)
    finally:
        if cleanup_needed:
            try:
                crc, cout = adb("shell", "rm -rf " + shlex.quote(remote_dir),
                                timeout=60)
                result["cleanup"] = {"skipped": False, "ok": crc == 0,
                                     "rc": crc, "output": cout.strip()}
                if crc != 0:
                    if result["ok"]:
                        result["ok"] = False
                        result["failed_at"] = "cleanup"
                    result["cleanup"]["error"] = (
                        "cleanup failed rc=%d: %s" % (crc, cout.strip()))
            except Exception as exc:  # noqa: BLE001
                result["cleanup"] = {"skipped": False, "ok": False,
                                     "error": str(exc)}
                if result["ok"]:
                    result["ok"] = False
                    result["failed_at"] = "cleanup"
                    result["error"] = "cleanup failed: %s" % exc
        result["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        _write_json(os.path.join(evidence_dir, "result.json"), result)
        if not result["ok"]:
            _write_json(os.path.join(evidence_dir, "FROZEN.json"), {
                "case": CASE, "timestamp": ts, "failed_at": result["failed_at"],
                "error": result["error"],
                "pins": {n: s for n, (_, s) in PINNED.items()},
                "note": ("CT16 window failed; no retry; triage offline and "
                         "obtain a separate lead decision before any new window."),
            })
        _write_sha256sums(evidence_dir, art_dir)
    return result


# ------------------------------------------------------------------ freeze ---
def _model_bytes_and_input():
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(20261224)
    x = np.asarray(rng.normal(0.0, 0.5, size=X_SHAPE),
                   dtype=np.float32).astype(np.float16).astype(np.float32)
    w = np.asarray(rng.normal(0.0, 0.35, size=(16, 16, 3, 3)),
                   dtype=np.float32).astype(np.float16).astype(np.float32)
    b = np.asarray(rng.normal(0.0, 0.1, size=(16,)),
                   dtype=np.float32).astype(np.float16).astype(np.float32)
    node = helper.make_node(
        "ConvTranspose", ["x", "w", "b"], ["y"], name="ct",
        kernel_shape=[3, 3], strides=[1, 1], pads=[1, 1, 1, 1],
        dilations=[1, 1], group=1)
    graph = helper.make_graph(
        [node], "ct16",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, list(X_SHAPE))],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, list(Y_SHAPE))],
        [numpy_helper.from_array(w, "w"), numpy_helper.from_array(b, "b")])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model.SerializeToString(), x


def generate_artifacts(out_dir: str) -> None:
    import xmnpu_compile as C
    import xmnpu_graph_compiler as GC
    import xmnpu_lowering as L
    import onnxruntime as ort

    out_dir = os.path.abspath(out_dir)
    if os.path.exists(out_dir):
        if not os.path.isdir(out_dir):
            raise RuntimeError("output path is not a directory: " + out_dir)
        if os.listdir(out_dir):
            raise RuntimeError("output directory must be fresh/empty: " + out_dir)
    else:
        os.makedirs(out_dir)
    os.makedirs(os.path.join(out_dir, "inputs"))
    os.makedirs(os.path.join(out_dir, "consts"))

    model_bytes, x = _model_bytes_and_input()
    model_path = os.path.join(out_dir, MODEL_NAME)
    with open(model_path, "wb") as fh:
        fh.write(model_bytes)
    sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    yref = np.asarray(sess.run(None, {"x": x})[0], dtype=np.float32)
    np.save(os.path.join(out_dir, REF_NAME), yref)
    if yref.shape != Y_SHAPE or not np.all(np.isfinite(yref)):
        raise RuntimeError("ORT reference shape/finite check failed")

    with tempfile.TemporaryDirectory(prefix="ct16_bundle_") as td:
        bundle = os.path.join(td, "bundle")
        res = C.compile_model(model_path, precision="f16", bundle_dir=bundle,
                              bundle_preflight=True)
        if res.status != "ok" or not getattr(res, "bundle_ok", False):
            raise RuntimeError("CT compile failed: %r" % (res.status,))
        plan_text = res.compiled["plan"]
        if not plan_text.startswith("# xmnpu graph plan"):
            raise RuntimeError("unexpected compiled plan")
        with open(os.path.join(out_dir, PLAN_NAME), "w", encoding="utf-8") as fh:
            fh.write(plan_text)
        _write_json(os.path.join(out_dir, IO_NAME), res.io_layout)
        for name in ("bias_y_fbaaa025.bin", "s_conv_y__w.bin"):
            shutil.copyfile(os.path.join(bundle, "consts", name),
                            os.path.join(out_dir, "consts", name))
        for name in ELF_NAMES:
            shutil.copyfile(os.path.join(bundle, "elfs", name),
                            os.path.join(out_dir, name))
        plan = _parse_plan(plan_text)
        sig = {"buffers": plan["buffers"], "nodes": plan["nodes"],
               "edges": plan["edges"]}
        if sig != _expected_plan_signature():
            raise RuntimeError("generated CT plan signature differs from frozen contract")
        io = res.io_layout
        ent = io["inputs"]["x"]
        payload = L.pack_input(ent, x).tobytes()
        if len(payload) != 8192:
            raise RuntimeError("unexpected packed x payload %d" % len(payload))
        buf_size = plan["buffers"]["in_x"]["size"]
        with open(os.path.join(out_dir, INPUT_FILE), "wb") as fh:
            fh.write(payload + b"\x00" * (buf_size - len(payload)))
        ir = copy.deepcopy(res.legacy_ir)
        hit = [it for it in ir["inputs"] if it["name"] == ent["buffer"]]
        if len(hit) != 1:
            raise RuntimeError("could not locate legacy input for host interpret")
        hit[0]["init"] = "hex:" + payload.hex()
        hit[0]["bytes"] = len(payload)
        comp = GC.compile_graph(ir)
        env = GC.interpret(ir, comp)
        yout = io["outputs"]["y"]
        host = L.unpack_output(yout, env[yout["buffer"]]).astype(np.float32)
        if host.shape != Y_SHAPE or not np.all(np.isfinite(host)):
            raise RuntimeError("host interpreter output shape/finite check failed")
        np.save(os.path.join(out_dir, HOST_NAME), host)
    mx = float(np.max(np.abs(host.astype(np.float64) - yref.astype(np.float64))))
    if mx > ATOL:
        raise RuntimeError("host interpret vs ORT max_abs %.6g > atol %g" % (mx, ATOL))
    meta = {
        "case": CASE,
        "dtype": "f16",
        "spec": {
            "x_shape": [1, 16, 16, 16], "w_shape": [16, 16, 3, 3],
            "bias_shape": [16], "strides": [1, 1], "pads": [1, 1, 1, 1],
            "dilations": [1, 1], "group": 1, "output_padding": [0, 0],
        },
        "output_shape": list(Y_SHAPE),
        "tolerance": {"atol": ATOL, "rtol": RTOL},
        "elf_names": list(ELF_NAMES),
        "guard_waived": BASELINE_WAIVERS,
        "plan": sig,
        "plan_sha256": _sha256_file(os.path.join(out_dir, PLAN_NAME)),
        "inputs": [
            {"buffer": "in_x", "file": INPUT_FILE, "payload_bytes": 8192,
             "buffer_size": 14464, "sha256": _sha256_file(
                 os.path.join(out_dir, INPUT_FILE))},
            {"buffer": "bias_y_fbaaa025", "file": CONST_BIAS,
             "buffer_size": 12288, "sha256": _sha256_file(
                 os.path.join(out_dir, CONST_BIAS))},
            {"buffer": "s_conv_y__w", "file": CONST_W,
             "buffer_size": 8704, "sha256": _sha256_file(
                 os.path.join(out_dir, CONST_W))},
        ],
        "output": {"buffer": OUT_BUF, "file": OUT_FILE, "bytes": OUT_BYTES,
                   "shape": list(Y_SHAPE), "atol": ATOL, "rtol": RTOL},
        "reference": {
            "file": REF_NAME, "shape": list(Y_SHAPE), "dtype": "float32",
            "sha256": _sha256_file(os.path.join(out_dir, REF_NAME)),
            "max_abs": float(np.max(np.abs(yref))),
            "source": "onnxruntime CPUExecutionProvider f32 ConvTranspose",
        },
        "host": {
            "file": HOST_NAME, "shape": list(Y_SHAPE), "dtype": "float32",
            "sha256": _sha256_file(os.path.join(out_dir, HOST_NAME)),
            "max_abs": float(np.max(np.abs(host))),
        },
        "host_vs_reference": {
            "max_abs": mx,
            "atol": ATOL, "rtol": RTOL,
            "allclose": bool(np.allclose(host, yref, atol=ATOL, rtol=RTOL)),
        },
    }
    if not meta["host_vs_reference"]["allclose"]:
        raise RuntimeError("host vs ORT reference allclose failed")
    _write_json(os.path.join(out_dir, META_NAME), meta)
    # Freezing requires the strict guard/preflight gate with exactly the
    # documented stock-baseline waiver count and no errors/warnings.
    ok, output = _guard_and_preflight(out_dir)
    if not ok:
        raise RuntimeError("strict guard/preflight failed on generated artifacts:\n"
                           + output)
    print("WROTE", out_dir)
    print("guard/preflight: PASS strict, waived=%d (stock baselines only)"
          % BASELINE_WAIVERS)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="P1 ConvTranspose stride1 frozen single-window probe")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true",
                      help="host-only pins/plan/guard/preflight check (no adb)")
    mode.add_argument("--run", action="store_true",
                      help="run the single frozen case (requires --confirm-window)")
    mode.add_argument("--generate-artifacts", metavar="DIR",
                      help="reproduce frozen artifacts in a fresh/empty directory")
    ap.add_argument("--confirm-window", action="store_true")
    ap.add_argument("--timestamp", default=None)
    ap.add_argument("--evidence-parent", default=None)
    args = ap.parse_args(argv)
    if args.generate_artifacts:
        try:
            generate_artifacts(args.generate_artifacts)
        except Exception as exc:  # noqa: BLE001
            print("GENERATE FAILED:", exc, file=sys.stderr)
            return 1
        return 0
    if args.check:
        problems, output = preflight_problems()
        print(output.rstrip())
        if problems:
            print("CHECK FAILED:")
            for p in problems:
                print(" -", p)
            return 1
        print("CT16 CHECK PASS: pins + plan + io + guard/preflight strict "
              "(waived=%d)" % BASELINE_WAIVERS)
        return 0
    if not args.confirm_window:
        print("refusing --run without --confirm-window", file=sys.stderr)
        return 2
    try:
        result = run_once(timestamp=args.timestamp,
                          evidence_parent=args.evidence_parent)
    except Exception as exc:  # noqa: BLE001
        print("RUN REFUSED:", exc, file=sys.stderr)
        return 2
    print(("SINGLE-WINDOW CT16: %s" % ("PASS" if result["ok"] else "FAIL")))
    print("remote=%s evidence=%s attempts=%d retry=%s"
          % (result["remote_dir"], result["evidence_dir"],
             result["attempts"], result["retry"]))
    if result.get("compare"):
        print("compare=", json.dumps(result["compare"], ensure_ascii=False))
    if not result["ok"]:
        print("failed_at=%s error=%s" % (result["failed_at"], result["error"]))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
