#!/usr/bin/env python3
"""xmnpu_int8_full_device.py -- int8 full-graph device gate (offline check + single window).

This script is deliberately fail-closed:

* `--check` is host-only.  It never invokes adb.
* `--run` requires `--confirm-window`, exactly one `--variant`, a clean local
  preflight, and a device window.  It executes exactly one frame, once.
* A failed run writes `FROZEN.json` and never retries or switches variants.

The B6 plan token split uses two distinct basenames: `quant.elf` for
`artifacts/xmnpu/kernels/quant.elf` (`quant_u8`) and `quant_stock.elf` for
`artifacts/xmnpu/quantraw/quant.elf` (`Quant_*`).  A flat `--elf-dir` can hold
both; missing, duplicate, or wrong-SHA tokens fail closed.
"""
import argparse
import hashlib
import io
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import xmnpu_elf as E  # noqa: E402

DEVICE = "192.168.233.158:5555"
DEV_ROOT = "/data/local/tmp/fsr4_npu"
DEV_LOCK = DEV_ROOT + "/.devlock"
LIB_PATH = DEV_ROOT + ":/vendor/lib64:/system/lib64"
R2_LOCAL = os.path.join(ROOT, "artifacts", "xmnpu", "p3fusion",
                        "xmnpu_kgraph_run_r2")
R2_REMOTE = DEV_ROOT + "/xmnpu/xmnpu_kgraph_run_r2"
R2_SHA = "9c748699dc7ddff90302913b2cf1ed6a296e44893cc4576fbfd1e99d59e6ff1f"
EXPECTED_BOOT_ID = "26dedf3e-08ea-45fa-84f7-a615a0c1101a"
GUARD = os.path.join(HERE, "xmnpu_guard.py")
EVIDENCE_PARENT = os.path.join(ROOT, "artifacts", "xmnpu", "int8_full")
PLAN_DIR_DEFAULT = os.path.join(EVIDENCE_PARENT, "plans")
ELEM_DIR_DEFAULT = os.path.join(EVIDENCE_PARENT, "elfs")
BUNDLE_ROOT_DEFAULT = os.path.join(EVIDENCE_PARENT, "bundles")
GATE_VERSION = 2

PLAN_SUBDIR = {"shuffle_int8": "shuffle", "mobile_int8": "mobile"}
BUNDLE_SUBDIR = PLAN_SUBDIR
ELEM_NAME = {"shuffle_int8": "elem_87a4f668.elf",
             "mobile_int8": "elem_5085be8a.elf"}

# Pinned non-quant ELF basenames.  All are existing artifacts corpus files.
ELF_PINS = {
    "demo_add_f16_copy.elf": (
        "artifacts/xmnpu/tile/elfs/demo_add_f16_copy.elf",
        "0721c0252474cd3a9faf3086bffee64cf515c57921ca6db71f8e7cf4919f8d98"),
    "demo_add_f16_max.elf": (
        "artifacts/xmnpu/tile/elfs/demo_add_f16_max.elf",
        "4598ce15ca92657843225f4ef3e9d907699f7d78e4f068cf8eabf245b57241ac"),
    "demo_add_f32_add.elf": (
        "artifacts/xmnpu/tile/elfs/demo_add_f32_add.elf",
        "fdb457e0fc75d85d6914e2bc4c1115c1a6f72e1e3a08a214b638260217c6aa84"),
    "demo_add_f32_copy.elf": (
        "artifacts/xmnpu/tile/elfs/demo_add_f32_copy.elf",
        "5913d2c37967e9463f4c63204f17760e864c8f460c188e53c67d6a807f2877c8"),
    "demo_add_f32_mul.elf": (
        "artifacts/xmnpu/tile/elfs/demo_add_f32_mul.elf",
        "1d2b080865edce8b48198fb88d787411c1f84d10f979908d4cd15000ba32049d"),
    "demo_add_f32_sub.elf": (
        "artifacts/xmnpu/tile/elfs/demo_add_f32_sub.elf",
        "673a775506033689a49ff55e19c57e71f176ac90a38af397ef4a90decf499f62"),
    "demo_add_u8_copy.elf": (
        "artifacts/xmnpu/tile/elfs/demo_add_u8_copy.elf",
        "61269f7acb3b137ddbcb68f0ba3fba1b138f86acb429c84c016140118c057345"),
    "dense_cvt.elf": (
        "artifacts/xmnpu/kernels/dense_cvt.elf",
        "efb5ffebff15e202bb6a3c0ea0d18c5c17a20430c5f49099a9542a5206674662"),
    "elf30_gatherFloat.elf": (
        "artifacts/mac-analysis/kernels/elf30_gatherFloat.elf",
        "9f607f81c71cc776e52e89d6ff791494df3d6505fee2ec06c35d03fec92e5f6c"),
    "exactconv_int8.elf": (
        "artifacts/xmnpu/kernels/exactconv_int8.elf",
        "bf2b16917ba24db4814c28afa5ed1d5555d93a7d0195e4429817f1f050b1bac1"),
    # 2026-12-23 20:12 (lead review notes/xmnpu-guard-review-int8-prefix.md;
    # guard §9.59): p341 diagnostic prefix DQ elem ELF; 5 kernels, 4 pinned
    # + 1 constant variant (word 62 low32 = 341_scale).  Device NOT RUN.
    "elem_647b1ed0.elf": (
        "artifacts/xmnpu/int8_prefix/p341/elem_647b1ed0.elf",
        "c6043b4c76fdcea577684dd09332831869f288b7a07479dc9a5c8fcc9a5edde9"),
    # 2026-12-23 20:15 (lead review notes/xmnpu-guard-review-int8-prefix.md;
    # guard §9.59): pinput diagnostic prefix quant+DQ elem ELF; 3 kernels,
    # 2 constant variants (input_scale / -input_zp).  Device NOT RUN.
    "elem_91b30d7b.elf": (
        "artifacts/xmnpu/int8_prefix/pinput/elem_91b30d7b.elf",
        "26cbc0c11319e492bc2db6393de28ad78fb12ee83fc0c44ed71ef25aff29b3cd"),
}

# B6 token split: two distinct basenames, both required by the plans.
QUANT_ELF_PINS = {
    "quant.elf": (
        "artifacts/xmnpu/kernels/quant.elf",
        "cfe94bbb4c9d22dc1c2c4658f16116a6ad3f44e4b9c4243f6942b16d494c5ef6"),
    "quant_stock.elf": (
        "artifacts/xmnpu/quantraw/quant.elf",
        "7277158824abe5f1d9ebdf4fa25d6402e0fffc54156ef2425edd95c59707f9ac"),
}

VARIANTS = {
    "shuffle_int8": {
        "model": "models/prepared/shufflenetv2_int8.onnx",
        "golden": "models/golden/shufflenetv2_int8.npz",
        "golden_sha": "6549549e16264fe184632a9c41180d75b8f4284b9af45e8aa5806ac989e7fa81",
        "plan_sha": "81787c5905444508c649e7d782402bb0302ce614d9a32f314dcf7fdfaf477523",
        "plan_bytes": 47400113,
        "elem_sha": "021b58e9cd5000d68bbf937e8ac2dd818be47674330267d6c14965a99b7f3d84",
        "input_sha": "fb29a2760c26b5c612bc89063d24069209d92afa73828cab2626e182ca512766",
        "expected_sha": "3f13694c3151b054165b1d4b6e9d5d16bc0b587cde527da511e5a58bdb180cdb",
        "input_bytes": 602112,
        "expected_bytes": 4000,
        "output_bytes": 4096,
        "compare_bytes": 4000,
        "input_buf": "in_input",
        "output_buf": "v_output",
        "timeout_s": 300,
        "min_mem_kb": 2000000,
        "bundle_manifest_sha": "562a700effa11708938a276d88ab214a62c9e260519d204f1aa087853ff95913",
        "consts_count": 2228,
        "consts_tar_sha": "922036f4e71e8a3b55ec9650a2f942c23109947100a7bdd36f07b64075d16007",
    },
    "mobile_int8": {
        "model": "models/prepared/mobilenetv2_int8.onnx",
        "golden": "models/golden/mobilenetv2_int8.npz",
        "golden_sha": "4ea2174f5f02ef4813d7bab8709652f80593d88c852691d0679cb93228c314af",
        "plan_sha": "1c4e92dda8efa7539d1ab136973f17c75144470490ef006c40ac07086018762d",
        "plan_bytes": 113337583,
        "elem_sha": "22f970a5df4151d79267ac163e0cd951e1cd7a331a73442829c675a00f075e1e",
        "input_sha": "fb29a2760c26b5c612bc89063d24069209d92afa73828cab2626e182ca512766",
        "expected_sha": "08e522ed27ab402a45e784de93eb0d515d2b072f178d450a16d1cc0511ae7981",
        "input_bytes": 602112,
        "expected_bytes": 4000,
        "output_bytes": 4096,
        "compare_bytes": 4000,
        "input_buf": "in_input",
        "output_buf": "v_output",
        "timeout_s": 600,
        "min_mem_kb": 4000000,
        "bundle_manifest_sha": "9a56bed355a7497ce4dc512aa61f0e711e8196e35e62ee25144fb52fbaa7ad43",
        "consts_count": 4645,
        "consts_tar_sha": "1ae894c78f49c561b8aed562bfc3284f7cbcfce2e840f3be020798006b60729d",
    },
}

RUNNER_ARGS = [
    "--plan", "plan.xkg",
    "--elf-dir", ".",
    "--in-file", "in_input:input.bin",
    "--out-file", "v_output:out.bin",
    "--reuse-stream",
    "--reuse-progress",
    "--reuse", "1",
    "--timing",
    "--quiet",
    "--split-nodes", "3000",
    "--no-inspect",
]


def _sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _elf_kernels(path):
    return {k.name for k in E.MidaElf.load(path).kernels}


def _parse_plan_nodes(text):
    nodes = []
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if not line.startswith("node "):
            continue
        toks = line.split()
        if len(toks) < 4:
            raise ValueError("short node line: %r" % line)
        nodes.append({"id": toks[1], "elf": toks[2], "kernel": toks[3]})
    return nodes


def _required_elfs(nodes):
    req = {}
    for nd in nodes:
        req.setdefault(nd["elf"], set()).add(nd["kernel"])
    return req


def _resolve_plan_path(variant, plan_dir):
    sub = PLAN_SUBDIR[variant]
    for cand in (
        os.path.join(plan_dir, sub, "plan.xkg"),
        os.path.join(plan_dir, variant, "plan.xkg"),
        os.path.join(plan_dir, "plan.xkg"),
    ):
        if os.path.isfile(cand):
            return cand
    return None


def _resolve_elem_path(variant, elem_dir, plan_dir):
    name = ELEM_NAME[variant]
    sub = PLAN_SUBDIR[variant]
    for cand in (
        os.path.join(elem_dir, name),
        os.path.join(plan_dir, sub, name),
        os.path.join(plan_dir, variant, name),
    ):
        if os.path.isfile(cand):
            return cand
    return None


def _parse_plan_in_bufs(text):
    """Top-level `buf NAME SIZE in` names referenced by the plan."""
    names = set()
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        toks = line.split()
        if len(toks) >= 4 and toks[0] == "buf" and toks[3] == "in":
            names.add(toks[1])
    return names


def _in_file_args(spec, consts):
    args = ["--in-file", "%s:input.bin" % spec["input_buf"]]
    for c in sorted(consts, key=lambda x: x["buffer"]):
        args.extend(["--in-file", "%s:%s" % (c["buffer"], c["file"])])
    return args


def _runner_args_for_consts(spec, consts):
    return (
        ["--plan", "plan.xkg", "--elf-dir", "."]
        + _in_file_args(spec, consts)
        + ["--out-file", "%s:out.bin" % spec["output_buf"],
           "--reuse-stream", "--reuse-progress", "--reuse", "1",
           "--timing", "--quiet", "--split-nodes", "3000", "--no-inspect"]
    )


def _check_bundle(variant, plan_text, problems, bundle_root=None):
    """Validate the compile runtime bundle's consts against the plan.

    The compiler emits `hex:` buffers as `in` in plan.xkg and expects the
    runner to supply each one via `--in-file`.  A plan-only launch silently
    fills every weight/index buffer with the runner pattern, so the gate must
    fail closed unless every `in` buffer is covered by a pinned const file or
    the model input.
    """
    spec = VARIANTS[variant]
    if bundle_root is None:
        bundle_root = BUNDLE_ROOT_DEFAULT
    bdir = os.path.join(bundle_root, BUNDLE_SUBDIR[variant])
    info = {"dir": bdir, "manifest_sha": None, "consts_count": None,
            "consts": [], "consts_tar_sha": spec["consts_tar_sha"]}
    manifest_path = os.path.join(bdir, "manifest.json")
    if not os.path.isfile(manifest_path):
        problems.append("missing bundle manifest %s" % manifest_path)
        return info
    try:
        manifest = json.load(open(manifest_path))
    except Exception as e:
        problems.append("bundle manifest unreadable: %s" % e)
        return info
    msha = _sha256_file(manifest_path)
    info["manifest_sha"] = msha
    if msha != spec["bundle_manifest_sha"]:
        problems.append("bundle manifest sha mismatch: %s != %s"
                        % (msha, spec["bundle_manifest_sha"]))
    consts = manifest.get("consts")
    if not isinstance(consts, list):
        problems.append("bundle manifest consts missing/empty")
        return info
    if not consts and spec["consts_count"] != 0:
        problems.append("bundle manifest consts missing/empty")
        return info
    if len(consts) != spec["consts_count"]:
        problems.append("bundle consts count mismatch: %d != %d"
                        % (len(consts), spec["consts_count"]))
    names = set()
    loaded = []
    for c in consts:
        if not isinstance(c, dict):
            problems.append("bundle const entry is not an object")
            continue
        nm = c.get("buffer")
        rel = c.get("file")
        if not isinstance(nm, str) or not nm or nm in names:
            problems.append("bundle const bad/duplicate buffer %r" % nm)
            continue
        names.add(nm)
        if rel != "consts/%s.bin" % nm:
            problems.append("bundle const %s unexpected path %r" % (nm, rel))
            continue
        path = os.path.join(bdir, rel)
        if not os.path.isfile(path):
            problems.append("bundle const %s missing file %s" % (nm, rel))
            continue
        if c.get("buffer_size") != os.path.getsize(path):
            problems.append("bundle const %s size mismatch: %s != %s"
                            % (nm, os.path.getsize(path), c.get("buffer_size")))
            continue
        if c.get("sha256") != _sha256_file(path):
            problems.append("bundle const %s sha mismatch" % nm)
            continue
        loaded.append(c)
    info["consts"] = sorted(loaded, key=lambda x: x["buffer"])
    info["consts_count"] = len(loaded)
    plan_ins = _parse_plan_in_bufs(plan_text)
    expected = names | {spec["input_buf"]}
    if plan_ins != expected:
        miss = sorted(plan_ins - expected)
        extra = sorted(expected - plan_ins)
        problems.append(
            "bundle const coverage mismatch: plan in=%d bundle in=%d "
            "missing=%d %s extra=%d %s"
            % (len(plan_ins), len(expected), len(miss), miss[:4],
               len(extra), extra[:4]))
    return info


def _write_consts_tar(consts, bundle_dir, out_path):
    """Write a deterministic consts tar and return its sha256."""
    def _norm(ti):
        ti.mtime = 0
        ti.uid = 0
        ti.gid = 0
        ti.uname = ""
        ti.gname = ""
        ti.mode = 0o755 if ti.isdir() else 0o644
        return ti

    with tarfile.open(out_path, "w", format=tarfile.GNU_FORMAT) as tf:
        d = tarfile.TarInfo("consts")
        d.type = tarfile.DIRTYPE
        d.mode = 0o755
        d.mtime = 0
        d.uid = 0
        d.gid = 0
        d.uname = ""
        d.gname = ""
        tf.addfile(d, io.BytesIO())
        for c in sorted(consts, key=lambda x: x["buffer"]):
            tf.add(os.path.join(bundle_dir, c["file"]), arcname=c["file"],
                   recursive=False, filter=_norm)
    return _sha256_file(out_path)


def _run_fingerprint(variant, spec, bundle, runner_args):
    obj = {
        "gate_version": GATE_VERSION,
        "variant": variant,
        "plan_sha": spec["plan_sha"],
        "plan_bytes": spec["plan_bytes"],
        "elem_sha": spec["elem_sha"],
        "input_sha": spec["input_sha"],
        "expected_sha": spec["expected_sha"],
        "runner_sha": R2_SHA,
        "bundle_manifest_sha": bundle["manifest_sha"],
        "consts_count": bundle["consts_count"],
        "consts_tar_sha": bundle["consts_tar_sha"],
        "runner_args": runner_args,
    }
    return _sha256_bytes(json.dumps(obj, sort_keys=True,
                                    separators=(",", ":")).encode("utf-8"))


def _prepare_io(variant, out_dir=None):
    spec = VARIANTS[variant]
    golden = os.path.join(ROOT, spec["golden"])
    if _sha256_file(golden) != spec["golden_sha"]:
        raise RuntimeError("golden npz sha mismatch: %s" % golden)
    z = np.load(golden, allow_pickle=True)
    x = z["in::input"]
    y = z["out::output"]
    if tuple(x.shape) != (1, 3, 224, 224) or x.dtype != np.float32:
        raise RuntimeError("unexpected golden input %r %r" % (x.shape, x.dtype))
    if tuple(y.shape) != (1, 1000) or y.dtype != np.float32:
        raise RuntimeError("unexpected golden output %r %r" % (y.shape, y.dtype))
    xp = np.ascontiguousarray(np.transpose(x, (0, 2, 3, 1)).astype(np.float32))
    xb = xp.tobytes()
    yb = np.ascontiguousarray(y.astype(np.float32)).tobytes()
    if len(xb) != spec["input_bytes"] or _sha256_bytes(xb) != spec["input_sha"]:
        raise RuntimeError("prepared input sha/length mismatch")
    if len(yb) != spec["expected_bytes"] or _sha256_bytes(yb) != spec["expected_sha"]:
        raise RuntimeError("prepared expected sha/length mismatch")
    if out_dir is not None:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "input.bin"), "wb") as fh:
            fh.write(xb)
        with open(os.path.join(out_dir, "expected.bin"), "wb") as fh:
            fh.write(yb)
    return {"input": xb, "expected": yb,
            "input_sha": _sha256_bytes(xb),
            "expected_sha": _sha256_bytes(yb)}


def _check_elf_pins(variant, req, elem_path, problems):
    """Verify every required token/kernel against pinned sources.

    Returns a list of (token, source_path, sha, kernels) for staging.
    """
    spec = VARIANTS[variant]
    elem_name = ELEM_NAME[variant]
    staged = []
    for token in sorted(req):
        kernels = req[token]
        if token in QUANT_ELF_PINS:
            rel, want_sha = QUANT_ELF_PINS[token]
            path = os.path.join(ROOT, rel)
            if not os.path.isfile(path):
                problems.append("missing ELF %s (%s)" % (token, rel))
                continue
            got = _sha256_file(path)
            if got != want_sha:
                problems.append("ELF sha mismatch %s: %s != %s"
                                % (token, got, want_sha))
            have = _elf_kernels(path)
            miss = kernels - have
            if miss:
                problems.append("ELF %s lacks %d kernel(s): %s"
                                % (token, len(miss),
                                   ", ".join(sorted(miss)[:4])))
            staged.append((token, path, want_sha, have))
            continue
        if token == elem_name:
            if elem_path is None:
                problems.append("missing elem ELF %s" % elem_name)
                continue
            got = _sha256_file(elem_path)
            if got != spec["elem_sha"]:
                problems.append("elem ELF sha mismatch %s: %s != %s"
                                % (elem_name, got, spec["elem_sha"]))
            have = _elf_kernels(elem_path)
            miss = kernels - have
            if miss:
                problems.append("elem ELF %s lacks %d kernel(s): %s"
                                % (elem_name, len(miss),
                                   ", ".join(sorted(miss)[:4])))
            staged.append((token, elem_path, spec["elem_sha"], have))
            continue
        pin = ELF_PINS.get(token)
        if pin is None:
            problems.append("unpinned ELF token %s" % token)
            continue
        rel, want_sha = pin
        path = os.path.join(ROOT, rel)
        if not os.path.isfile(path):
            problems.append("missing ELF %s (%s)" % (token, rel))
            continue
        got = _sha256_file(path)
        if got != want_sha:
            problems.append("ELF sha mismatch %s: %s != %s"
                            % (token, got, want_sha))
        have = _elf_kernels(path)
        miss = kernels - have
        if miss:
            problems.append("ELF %s lacks %d kernel(s): %s"
                            % (token, len(miss),
                               ", ".join(sorted(miss)[:4])))
        staged.append((token, path, want_sha, have))
    return staged


def _build_elfroot(staged, tmpdir):
    """Guard elfroot: flat copies of the exact staged token basenames."""
    os.makedirs(tmpdir, exist_ok=True)
    for token, path, _sha, _kernels in staged:
        shutil.copyfile(path, os.path.join(tmpdir, token))
    return tmpdir


def _build_flat_elf_dir(staged, outdir):
    """Device flat --elf-dir.  Token basenames must be unique."""
    os.makedirs(outdir, exist_ok=True)
    seen = set()
    for token, path, _sha, _kernels in staged:
        if token in seen:
            raise RuntimeError("duplicate ELF token in flat dir: %s" % token)
        seen.add(token)
        shutil.copyfile(path, os.path.join(outdir, token))
    return outdir


def _run_guard(plan_path, elfroot, no_waiver=False):
    cmd = [sys.executable, GUARD, "plan", plan_path, "--summary",
           "--elf-root", elfroot]
    if no_waiver:
        cmd.append("--no-waiver")
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       text=True, timeout=900)
    out = p.stdout
    m = re.search(
        r": (PASS|FAIL) \(strict=True errors=(\d+) warnings=(\d+) "
        r"infos=(\d+) waived=(\d+)\)", out)
    if not m:
        return {"ok": False, "rc": p.returncode, "summary": out[-2000:],
                "errors": None, "warnings": None, "infos": None,
                "waived": None, "output": out}
    return {"ok": p.returncode == 0 and m.group(1) == "PASS",
            "rc": p.returncode, "summary": m.group(0),
            "errors": int(m.group(2)), "warnings": int(m.group(3)),
            "infos": int(m.group(4)), "waived": int(m.group(5)),
            "output": out}


def _is_plan_frozen(plan_sha, evidence_parent):
    if not os.path.isdir(evidence_parent):
        return None
    for name in sorted(os.listdir(evidence_parent)):
        if not name.startswith("evidence_"):
            continue
        p = os.path.join(evidence_parent, name, "FROZEN.json")
        if not os.path.isfile(p):
            continue
        try:
            with open(p) as fh:
                obj = json.load(fh)
        except Exception:
            continue
        if obj.get("plan_sha") == plan_sha:
            return p
    return None


def _is_run_frozen(run_sha, evidence_parent):
    """v2 freezes carry the full run fingerprint (plan + consts + args)."""
    if not os.path.isdir(evidence_parent):
        return None
    for name in sorted(os.listdir(evidence_parent)):
        if not name.startswith("evidence_"):
            continue
        p = os.path.join(evidence_parent, name, "FROZEN.json")
        if not os.path.isfile(p):
            continue
        try:
            with open(p) as fh:
                obj = json.load(fh)
        except Exception:
            continue
        if obj.get("run_sha") == run_sha:
            return p
    return None


def check_variant(variant, plan_dir, elem_dir, run_guard=True,
                  evidence_parent=EVIDENCE_PARENT, bundle_root=None):
    spec = VARIANTS[variant]
    problems = []
    info = {"variant": variant, "pins": dict(spec), "guard": None,
            "guard_no_waiver": None}
    plan_path = _resolve_plan_path(variant, plan_dir)
    if plan_path is None:
        problems.append("missing plan for %s under %s" % (variant, plan_dir))
        info["problems"] = problems
        return info
    info["plan_path"] = plan_path
    with open(plan_path, "rb") as fh:
        plan_bytes = fh.read()
    got_plan_sha = _sha256_bytes(plan_bytes)
    if got_plan_sha != spec["plan_sha"]:
        problems.append("plan sha mismatch: %s != %s"
                        % (got_plan_sha, spec["plan_sha"]))
    if len(plan_bytes) != spec["plan_bytes"]:
        problems.append("plan size mismatch: %d != %d"
                        % (len(plan_bytes), spec["plan_bytes"]))
    # Legacy (v1) freezes only carry plan_sha and were written by a gate that
    # never loaded the const in-files.  v2 uses the full run fingerprint, so a
    # legacy record is informational here; a v2 matching freeze still blocks.
    info["legacy_frozen_plan"] = _is_plan_frozen(spec["plan_sha"],
                                                 evidence_parent)
    info["bundle"] = _check_bundle(variant, plan_bytes.decode("utf-8", "replace"),
                                   problems, bundle_root=bundle_root)
    info["runner_args"] = _runner_args_for_consts(spec, info["bundle"]["consts"])
    if info["bundle"]["manifest_sha"]:
        info["run_sha"] = _run_fingerprint(variant, spec, info["bundle"],
                                           info["runner_args"])
        frozen = _is_run_frozen(info["run_sha"], evidence_parent)
        if frozen:
            problems.append("RUN_FROZEN: %s" % frozen)
    try:
        nodes = _parse_plan_nodes(plan_bytes.decode("utf-8", "replace"))
    except Exception as e:
        problems.append("plan parse failed: %s" % e)
        info["problems"] = problems
        return info
    req = _required_elfs(nodes)
    info["required_elfs"] = {k: sorted(v) for k, v in req.items()}
    elem_path = _resolve_elem_path(variant, elem_dir, plan_dir)
    info["elem_path"] = elem_path
    staged = _check_elf_pins(variant, req, elem_path, problems)
    try:
        io = _prepare_io(variant)
        info["input_sha"] = io["input_sha"]
        info["expected_sha"] = io["expected_sha"]
    except Exception as e:
        problems.append("golden/io: %s" % e)
    if not os.path.isfile(R2_LOCAL):
        problems.append("missing R2 runner %s" % R2_LOCAL)
    elif _sha256_file(R2_LOCAL) != R2_SHA:
        problems.append("R2 runner sha mismatch: %s != %s"
                        % (_sha256_file(R2_LOCAL), R2_SHA))
    if run_guard:
        with tempfile.TemporaryDirectory(prefix="xmnpu_int8_elfroot_") as td:
            try:
                _build_elfroot(staged, td)
                g = _run_guard(plan_path, td, no_waiver=False)
                gn = _run_guard(plan_path, td, no_waiver=True)
                info["guard"] = g
                info["guard_no_waiver"] = gn
                if not g["ok"] or g["errors"] != 0:
                    problems.append("guard strict not PASS: %s" % g["summary"])
            except Exception as e:
                problems.append("guard check failed: %s" % e)
    info["problems"] = problems
    return info


def _runner_script(variant, remote_dir, runner_args=None):
    spec = VARIANTS[variant]
    args_list = RUNNER_ARGS if runner_args is None else runner_args
    args = " ".join(shlex.quote(a) for a in args_list)
    return (
        "#!/system/bin/sh\n"
        "exec 0< %s || exit 91\n"
        "flock -x 0 || exit 92\n"
        "cd %s || exit 93\n"
        "export LD_LIBRARY_PATH=%s\n"
        "timeout %d ../../xmnpu_kgraph_run_r2 %s\n"
        "rc=$?\n"
        "echo RUNNER_EXIT=$rc\n"
        "exit $rc\n"
    ) % (shlex.quote(DEV_LOCK), shlex.quote(remote_dir),
         shlex.quote(LIB_PATH), spec["timeout_s"], args)


def _adb(*args, timeout=30):
    cmd = ["adb", "-s", DEVICE] + list(args)
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       text=True, timeout=timeout)
    return p.returncode, p.stdout


def _uptime_seconds(s):
    try:
        return float(s.split()[0])
    except Exception:
        return None


def _parse_mem_available(text):
    m = re.search(r"MemAvailable:\s+(\d+)\s+kB", text)
    return int(m.group(1)) if m else None


def _parse_df_available(text):
    avail = None
    idx = None
    for line in text.splitlines():
        toks = line.split()
        if not toks:
            continue
        if "Available" in toks:
            idx = toks.index("Available")
            continue
        if idx is not None and len(toks) > idx:
            v = toks[idx].replace(",", "")
            if v.isdigit():
                avail = int(v)
    return avail


def device_health(variant):
    spec = VARIANTS[variant]
    problems = []
    h = {"ok": False, "boot_id": None, "uptime": None, "id": None,
         "mem_available_kb": None, "data_free_kb": None,
         "runner_pids": [], "devlock": False, "problems": problems}
    rc, devs = _adb("devices")
    if rc != 0 or DEVICE not in devs:
        problems.append("adb devices did not list %s" % DEVICE)
    rc, boot = _adb("shell", "cat /proc/sys/kernel/random/boot_id")
    h["boot_id"] = boot.strip().splitlines()[-1] if boot.strip() else None
    if rc != 0 or h["boot_id"] != EXPECTED_BOOT_ID:
        problems.append("boot_id %r != %r" % (h["boot_id"], EXPECTED_BOOT_ID))
    rc, up = _adb("shell", "cat /proc/uptime")
    h["uptime"] = up.strip()
    if rc != 0 or _uptime_seconds(up) is None:
        problems.append("uptime read/parse failed: %r" % up)
    rc, ident = _adb("shell", "su -c id")
    h["id"] = ident.strip()
    if rc != 0 or "uid=0" not in ident:
        problems.append("root uid=0 missing: %r" % ident)
    rc, mem = _adb("shell", "cat /proc/meminfo")
    h["mem_available_kb"] = _parse_mem_available(mem)
    if h["mem_available_kb"] is None:
        problems.append("MemAvailable parse failed")
    elif h["mem_available_kb"] < spec["min_mem_kb"]:
        problems.append("MemAvailable %d kB < required %d kB"
                        % (h["mem_available_kb"], spec["min_mem_kb"]))
    rc, df = _adb("shell", "df -k /data/local/tmp/fsr4_npu")
    h["data_free_kb"] = _parse_df_available(df)
    if h["data_free_kb"] is None:
        problems.append("data free parse failed")
    rc, lock = _adb("shell", "test -e %s && echo LOCK_OK" % DEV_LOCK)
    h["devlock"] = "LOCK_OK" in lock
    if not h["devlock"]:
        problems.append(".devlock missing")
    rc, pids = _adb("shell", "su -c 'pidof xmnpu_kgraph_run "
                    "xmnpu_kgraph_run_r0 xmnpu_kgraph_run_r1 "
                    "xmnpu_kgraph_run_r1b xmnpu_kgraph_run_r1c "
                    "xmnpu_kgraph_run_r2'")
    h["runner_pids"] = [p for p in pids.replace("\n", " ").split() if p.isdigit()]
    if h["runner_pids"]:
        problems.append("other runner pids: %r" % h["runner_pids"])
    h["ok"] = not problems
    return h


def _check_transition(h0, h1, variant):
    spec = VARIANTS[variant]
    problems = []
    if h0.get("boot_id") != h1.get("boot_id"):
        problems.append("boot_id changed: %r -> %r"
                        % (h0.get("boot_id"), h1.get("boot_id")))
    u0 = _uptime_seconds(h0.get("uptime") or "")
    u1 = _uptime_seconds(h1.get("uptime") or "")
    if u0 is None or u1 is None:
        problems.append("uptime not parseable")
    elif u1 < u0:
        problems.append("uptime not monotonic: %r -> %r" % (u0, u1))
    if "uid=0" not in (h1.get("id") or ""):
        problems.append("root lost after run: %r" % h1.get("id"))
    if h1.get("mem_available_kb") is not None and \
            h1["mem_available_kb"] < spec["min_mem_kb"]:
        problems.append("post MemAvailable %d kB < required %d kB"
                        % (h1["mem_available_kb"], spec["min_mem_kb"]))
    return problems


def _parse_r2p(log):
    markers = [ln for ln in log.splitlines() if ln.startswith("R2P ")]
    return {"markers": markers, "last": markers[-1] if markers else None}


def compare_output(got, expected, output_bytes, compare_bytes):
    output_size_ok = len(got) == output_bytes
    got_cmp = got[:compare_bytes]
    match = (output_size_ok and len(got_cmp) == compare_bytes
             and got_cmp == expected)
    max_abs = None
    diff_count = None
    if len(got_cmp) == len(expected) and len(expected) % 4 == 0:
        a = np.frombuffer(got_cmp, dtype="<f4")
        b = np.frombuffer(expected, dtype="<f4")
        if a.size == b.size:
            d = np.abs(a.astype(np.float64) - b.astype(np.float64))
            max_abs = float(np.max(d)) if d.size else 0.0
            diff_count = int(np.count_nonzero(a != b))
    return {"match": bool(match), "output_size_ok": output_size_ok,
            "out_bytes": len(got), "compare_bytes": compare_bytes,
            "out_sha256": _sha256_bytes(got_cmp),
            "out_full_sha256": _sha256_bytes(got),
            "max_abs": max_abs, "diff_count": diff_count}


def _write_json(path, obj):
    with open(path, "w") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2)


def _write_sha256sums(evidence_dir, variant, spec):
    lines = []
    for name, sha in (
        ("plan.xkg", spec["plan_sha"]),
        (ELEM_NAME[variant], spec["elem_sha"]),
        ("input.bin", spec["input_sha"]),
        ("expected.bin", spec["expected_sha"]),
        ("xmnpu_kgraph_run_r2", R2_SHA),
    ):
        lines.append("%s  %s" % (sha, name))
    for token, (_rel, sha) in sorted(QUANT_ELF_PINS.items()):
        lines.append("%s  elfs/%s" % (sha, token))
    for name in sorted(os.listdir(evidence_dir)):
        if name == "sha256sums.txt":
            continue
        p = os.path.join(evidence_dir, name)
        if os.path.isfile(p):
            lines.append("%s  %s" % (_sha256_file(p), name))
    with open(os.path.join(evidence_dir, "sha256sums.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")


def _write_frozen(evidence_dir, variant, plan_sha, reason, run_sha=None):
    _write_json(os.path.join(evidence_dir, "FROZEN.json"), {
        "variant": variant, "plan_sha": plan_sha, "reason": reason,
        "gate_version": GATE_VERSION, "run_sha": run_sha,
        "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    })


def run_once(variant, plan_dir, elem_dir, timestamp=None,
             evidence_parent=EVIDENCE_PARENT, bundle_root=None):
    info = check_variant(variant, plan_dir, elem_dir, run_guard=True,
                         evidence_parent=evidence_parent,
                         bundle_root=bundle_root)
    if info["problems"]:
        raise RuntimeError("preflight failed: " + "; ".join(info["problems"]))
    spec = VARIANTS[variant]
    ts = timestamp or time.strftime("%Y%m%d_%H%M%S")
    evidence_dir = os.path.join(evidence_parent,
                                "evidence_%s_%s" % (variant, ts))
    if os.path.exists(evidence_dir):
        raise RuntimeError("evidence directory already exists: " + evidence_dir)
    os.makedirs(evidence_dir)
    remote_dir = "%s/xmnpu/int8_full/%s_%s" % (DEV_ROOT, variant, ts)
    result = {
        "ok": False, "variant": variant, "timestamp": ts,
        "plan_sha": spec["plan_sha"], "elem_sha": spec["elem_sha"],
        "input_sha": spec["input_sha"], "expected_sha": spec["expected_sha"],
        "runner_sha": R2_SHA, "remote_dir": remote_dir,
        "evidence_dir": evidence_dir, "attempts": 0, "retry": False,
        "variant_switch": False, "guard": info.get("guard"),
        "guard_no_waiver": info.get("guard_no_waiver"),
        "health_before": None, "health_after": None,
        "transition_problems": [], "runner": None, "pull": None,
        "compare": None, "cleanup": {"skipped": True, "ok": None},
        "failed_at": None, "error": None,
        "started": time.strftime("%Y-%m-%d %H:%M:%S"), "finished": None,
    }
    bundle_info = info.get("bundle") or {}
    result["run_sha"] = info.get("run_sha")
    result["bundle"] = {
        "manifest_sha": bundle_info.get("manifest_sha"),
        "consts_tar_sha": bundle_info.get("consts_tar_sha"),
        "consts_count": bundle_info.get("consts_count"),
        "runner_args_count": len(info.get("runner_args") or []),
    }
    cleanup_needed = False
    stage = "init"
    try:
        stage = "bundle"
        runner_args = info.get("runner_args") or []
        consts_tar_local = os.path.join(evidence_dir, "consts.tar")
        tar_sha = _write_consts_tar(bundle_info.get("consts") or [],
                                    bundle_info.get("dir") or "", consts_tar_local)
        if tar_sha != spec["consts_tar_sha"]:
            raise RuntimeError("consts tar sha mismatch: %s != %s"
                               % (tar_sha, spec["consts_tar_sha"]))
        shutil.copyfile(os.path.join(bundle_info["dir"], "manifest.json"),
                        os.path.join(evidence_dir, "bundle_manifest.json"))

        stage = "health_before"
        h0 = device_health(variant)
        result["health_before"] = h0
        _write_json(os.path.join(evidence_dir, "health_before.json"), h0)
        if not h0["ok"]:
            raise RuntimeError("health_before failed: " + "; ".join(h0["problems"]))

        stage = "stage"
        io = _prepare_io(variant, evidence_dir)
        staged = []
        # Rebuild staged list from check_variant's required map.
        req = {k: set(v) for k, v in info["required_elfs"].items()}
        problems = []
        staged = _check_elf_pins(variant, req, info["elem_path"], problems)
        if problems:
            raise RuntimeError("ELF staging failed: " + "; ".join(problems))
        _build_flat_elf_dir(staged, os.path.join(evidence_dir, "elfs"))
        shutil.copyfile(info["plan_path"], os.path.join(evidence_dir, "plan.xkg"))
        sh_local = os.path.join(evidence_dir, "run.sh")
        with open(sh_local, "w") as fh:
            fh.write(_runner_script(variant, remote_dir, runner_args))
        chk = subprocess.run(["sh", "-n", sh_local], stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, timeout=10)
        if chk.returncode != 0:
            raise RuntimeError("sh -n failed: " + chk.stdout.strip())

        stage = "mkdir"
        rc, out = _adb("shell", "mkdir -p " + shlex.quote(remote_dir))
        if rc != 0:
            raise RuntimeError("mkdir failed rc=%d: %s" % (rc, out.strip()))
        cleanup_needed = True
        result["cleanup"] = {"skipped": False, "ok": None}

        stage = "push"
        # Push the pinned R2 runner if the remote copy is missing/different.
        rc, rsha = _adb("shell", "sha256sum " + shlex.quote(R2_REMOTE))
        got_rsha = rsha.split()[0] if rsha.split() else None
        if got_rsha != R2_SHA:
            rc, out = _adb("shell", "mkdir -p " + shlex.quote(
                os.path.dirname(R2_REMOTE)))
            if rc != 0:
                raise RuntimeError("runner mkdir failed: " + out.strip())
            rc, out = _adb("push", R2_LOCAL, R2_REMOTE, timeout=120)
            if rc != 0:
                raise RuntimeError("runner push failed: " + out.strip())
            rc, rsha = _adb("shell", "sha256sum " + shlex.quote(R2_REMOTE))
            got_rsha = rsha.split()[0] if rsha.split() else None
            if got_rsha != R2_SHA:
                raise RuntimeError("remote runner sha mismatch: %r" % got_rsha)
        result["runner_pushed"] = (got_rsha != R2_SHA)
        for src, name in (
            (os.path.join(evidence_dir, "plan.xkg"), "plan.xkg"),
            (os.path.join(evidence_dir, "input.bin"), "input.bin"),
            (consts_tar_local, "consts.tar"),
            (sh_local, "run.sh"),
        ):
            rc, out = _adb("push", src, remote_dir + "/" + name, timeout=300)
            if rc != 0:
                raise RuntimeError("push %s failed: %s" % (name, out.strip()))
        for name in sorted(os.listdir(os.path.join(evidence_dir, "elfs"))):
            src = os.path.join(evidence_dir, "elfs", name)
            rc, out = _adb("push", src, remote_dir + "/" + name, timeout=120)
            if rc != 0:
                raise RuntimeError("push ELF %s failed: %s" % (name, out.strip()))

        stage = "extract"
        rc, out = _adb(
            "shell",
            "cd %s && tar -xf consts.tar" % shlex.quote(remote_dir),
            timeout=300)
        if rc != 0:
            raise RuntimeError("consts extract failed: %s" % out.strip())

        stage = "runner"
        t0 = time.time()
        result["attempts"] = 1
        adb_rc, runner_out = _adb(
            "shell", 'su -c "sh %s"' % (remote_dir + "/run.sh"),
            timeout=spec["timeout_s"] + 120)
        elapsed = round(time.time() - t0, 3)
        with open(os.path.join(evidence_dir, "runner.txt"), "w") as fh:
            fh.write(runner_out)
        m = re.search(r"RUNNER_EXIT=(\d+)", runner_out)
        runner_rc = int(m.group(1)) if m else None
        runner_ok = adb_rc == 0 and runner_rc == 0
        r2p = _parse_r2p(runner_out)
        with open(os.path.join(evidence_dir, "r2p_markers.txt"), "w") as fh:
            fh.write("\n".join(r2p["markers"]) + "\n")
        with open(os.path.join(evidence_dir, "r2p_last.txt"), "w") as fh:
            fh.write((r2p["last"] or "(no R2P marker printed)") + "\n")
        result["runner"] = {"adb_rc": adb_rc, "rc": runner_rc,
                            "elapsed_s": elapsed, "ok": runner_ok,
                            "r2p": r2p}
        if not runner_ok:
            result["failed_at"] = "runner"
            result["error"] = ("runner failed: adb_rc=%r runner_rc=%r"
                               % (adb_rc, runner_rc))

        stage = "pull"
        got = None
        if runner_ok:
            out_local = os.path.join(evidence_dir, "out.bin")
            prc, pout = _adb("pull", remote_dir + "/out.bin", out_local,
                             timeout=120)
            if prc == 0 and os.path.isfile(out_local):
                with open(out_local, "rb") as fh:
                    got = fh.read()
                result["pull"] = {"ok": True, "bytes": len(got)}
            else:
                result["pull"] = {"ok": False, "error": pout.strip()}
        else:
            result["pull"] = {"ok": False, "skipped": True}

        stage = "compare"
        if got is not None:
            result["compare"] = compare_output(
                got, io["expected"], spec["output_bytes"], spec["compare_bytes"])
        else:
            result["compare"] = {"match": False}
        if not result["pull"].get("ok") and result["failed_at"] is None:
            result["failed_at"] = "pull"
            result["error"] = "pull failed: %s" % result["pull"].get("error")
        if (result["pull"].get("ok") and
                not result["compare"].get("match") and
                result["failed_at"] is None):
            result["failed_at"] = "compare"
            result["error"] = "output mismatch: %s" % result["compare"]

        stage = "health_after"
        h1 = device_health(variant)
        result["health_after"] = h1
        _write_json(os.path.join(evidence_dir, "health_after.json"), h1)
        trans = _check_transition(h0, h1, variant)
        result["transition_problems"] = trans
        if not h1["ok"] or trans:
            raise RuntimeError("health_after failed: " +
                               "; ".join(h1["problems"] + trans))
        if not runner_ok:
            raise RuntimeError("runner failed: adb_rc=%r runner_rc=%r"
                               % (adb_rc, runner_rc))
        if not result["pull"].get("ok"):
            raise RuntimeError("pull failed: %s" % result["pull"].get("error"))
        if not result["compare"].get("match"):
            raise RuntimeError("output mismatch: %s" % result["compare"])
        result["ok"] = True
    except Exception as e:
        if result["failed_at"] is None:
            result["failed_at"] = stage
            result["error"] = "%s: %s" % (stage, e)
    finally:
        if cleanup_needed:
            try:
                crc, cout = _adb("shell", "rm -rf " + shlex.quote(remote_dir),
                                 timeout=120)
                result["cleanup"] = {"skipped": False, "ok": crc == 0,
                                     "rc": crc, "output": cout.strip()}
            except Exception as e:
                result["cleanup"] = {"skipped": False, "ok": False,
                                     "error": str(e)}
        result["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        _write_json(os.path.join(evidence_dir, "result.json"), result)
        _write_sha256sums(evidence_dir, variant, spec)
        if not result["ok"]:
            _write_frozen(evidence_dir, variant, spec["plan_sha"],
                          result.get("error") or "failed",
                          run_sha=result.get("run_sha"))
    return result


def _print_pins(variants):
    for v in variants:
        s = VARIANTS[v]
        print("PIN %-12s plan %s (%d B) elem %s input %s expected %s runner %s "
              "bundle %s consts=%d tar %s"
              % (v, s["plan_sha"], s["plan_bytes"], s["elem_sha"], s["input_sha"],
                 s["expected_sha"], R2_SHA, s["bundle_manifest_sha"],
                 s["consts_count"], s["consts_tar_sha"]))


def main(argv=None, timestamp=None):
    ap = argparse.ArgumentParser(
        description="int8 full-graph device gate (default --check is host-only)")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--confirm-window", action="store_true")
    ap.add_argument("--variant", default="all",
                    help="shuffle_int8|mobile_int8|all (all only for --check)")
    ap.add_argument("--plan-dir", default=PLAN_DIR_DEFAULT)
    ap.add_argument("--elem-dir", default=ELEM_DIR_DEFAULT)
    ap.add_argument("--bundle-root", default=BUNDLE_ROOT_DEFAULT)
    ap.add_argument("--evidence-parent", default=EVIDENCE_PARENT)
    a = ap.parse_args(argv)
    if a.check and a.run:
        print("REFUSED: --check and --run are mutually exclusive", file=sys.stderr)
        return 2
    if a.run:
        if not a.confirm_window:
            print("REFUSED: --run requires --confirm-window", file=sys.stderr)
            return 3
        if a.variant not in VARIANTS:
            print("REFUSED: --run requires one --variant shuffle_int8|mobile_int8",
                  file=sys.stderr)
            return 4
        info = check_variant(a.variant, a.plan_dir, a.elem_dir,
                             run_guard=True, evidence_parent=a.evidence_parent,
                             bundle_root=a.bundle_root)
        _print_pins([a.variant])
        if info["problems"]:
            print("REFUSED: --run not executed; local preflight failed; "
                  "no adb touched")
            for p in info["problems"]:
                print(" -", p)
            return 1
        try:
            res = run_once(a.variant, a.plan_dir, a.elem_dir,
                           timestamp=timestamp,
                           evidence_parent=a.evidence_parent,
                           bundle_root=a.bundle_root)
        except Exception as e:
            print("RUN REFUSED/ERROR: %s" % e, file=sys.stderr)
            return 2
        print("SINGLE-WINDOW %s: variant=%s evidence=%s"
              % ("PASS" if res["ok"] else "FAIL", a.variant,
                 res.get("evidence_dir")))
        print(json.dumps({k: v for k, v in res.items()
                          if k not in ("guard", "guard_no_waiver")},
                         ensure_ascii=False, indent=2))
        return 0 if res.get("ok") else 2
    if a.variant not in ("all",) + tuple(VARIANTS):
        print("REFUSED: unknown --variant %r" % a.variant, file=sys.stderr)
        return 4
    variants = list(VARIANTS) if a.variant == "all" else [a.variant]
    _print_pins(variants)
    bad = False
    for v in variants:
        info = check_variant(v, a.plan_dir, a.elem_dir, run_guard=True,
                             evidence_parent=a.evidence_parent,
                             bundle_root=a.bundle_root)
        g = info.get("guard") or {}
        gn = info.get("guard_no_waiver") or {}
        print("GUARD %-12s strict=%s errors=%s warnings=%s waived=%s | "
              "no-waiver errors=%s"
              % (v, "PASS" if g.get("ok") else "FAIL",
                 g.get("errors"), g.get("warnings"), g.get("waived"),
                 gn.get("errors")))
        if info["problems"]:
            bad = True
            print("CHECK %s FAIL:" % v)
            for p in info["problems"]:
                print(" -", p)
        else:
            print("CHECK %s PASS" % v)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
