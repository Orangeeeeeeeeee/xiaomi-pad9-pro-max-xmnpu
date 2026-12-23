#!/usr/bin/env python3
"""xmnpu P-L2a v5 static8 single-window device driver (static8 ONLY).

Task: tmaloop-v5 (kc-asm).  Pure offline artifact + host-only preflight +
optional lead-approved ONE-SHOT device window for the static8 candidate.

Safety contract (see notes/xmnpu-p2-tmaloop-v5.md):
  * static8 ONLY.  loop8 / count loop / 1080p can NEVER enter the run path:
    --variant anything other than static8 is refused before any adb call.
  * Default `--check` is host-only: it verifies SHA-256 pins of ELF / plan /
    input / expected, meta_static8.json / index.json template binding, plan
    text == xmnpu_p2_tmaloop_v5.gen_plan('static8', ...), ELF ABI + word
    audit, CPU reference bytes, and `xmnpu_guard.py` STRICT (no --lax,
    default waiver) PASS with errors=0 on both ELF and plan.
  * `--run --confirm-window` refuses (rc=1, no adb) until guard strict PASS
    (lead must register the static8 SHA pins first); it also refuses without
    --confirm-window (rc=3).
  * A confirmed, strict-PASS window: device health (boot_id / uptime / root)
    before -> flock on /data/local/tmp/fsr4_npu/.devlock -> push into
    /data/local/tmp/fsr4_npu/xmnpu/p2tmaloop_v5_<timestamp> -> ONE runner
    invocation with `timeout 30 ../xmnpu_kgraph_run ...` (existing runner,
    nothing new is built) -> pull out.bin, compare byte-for-byte with the
    pinned expected -> device health after (same boot_id, monotonic uptime,
    uid=0) -> cleanup remote dir regardless of success/failure.  Any error /
    non-zero / timeout / health change stops immediately; NO retry, NO
    variant switch.
  * Evidence written to artifacts/xmnpu/p2tmaloop_v5/evidence_<timestamp>/
    (result.json, runner.txt, run_static8.sh, health_before.json,
    health_after.json, sha256sums.txt, out.bin when produced).

Runner reuse: the existing `/data/local/tmp/fsr4_npu/xmnpu/xmnpu_kgraph_run`
is used (`../xmnpu_kgraph_run` from the isolated dir).  Nothing in this task
builds or replaces the runner.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import re
import shlex
import struct
import subprocess
import sys
from typing import Any, Optional

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import xmnpu_p2_tmaloop_v5 as V5  # noqa: E402

ART = os.path.join(ROOT, "artifacts/xmnpu/p2tmaloop_v5")
GUARD = os.path.join(HERE, "xmnpu_guard.py")

# Device coordinates (see AGENTS.md §2 and v4 device script).
DEVICE = "192.168.233.158:5555"
DEV_ROOT = "/data/local/tmp/fsr4_npu"
DEV_LOCK = DEV_ROOT + "/.devlock"
LIB_PATH = DEV_ROOT
REMOTE_SUBDIR = "xmnpu"
EXPECTED_BOOT_ID = "26dedf3e-08ea-45fa-84f7-a615a0c1101a"
TIMEOUT_S = 30

EVIDENCE_PARENT = os.path.join(ART, "evidence")
DEV_TIME_DIR = "/tmp/kc_asm_p2tmaloop_v5_device"

# static8 pins (host preflight refuses on any mismatch).
STATIC8 = {
    "variant": "static8",
    "kernel": V5.STATIC8_KERNEL,
    "template": V5.STATIC8_TEMPLATE,
    "elf": "probe_ProbeTmaLoopV5Static8F32_61bfad37a3.elf",
    "elf_sha": "61bfad37a38e5e5a8c14f56db9a8209d43247045590ced9482f29f7fffcf7cde",
    "plan": "pl2a_v5_static8.xkg",
    "plan_sha": "854c393cacd5b93901aed496df096c21539c5eae9544545c04bad4bf990f39a5",
    "input": "v5_static8.input.bin",
    "input_sha": "927d0b929015dad769ea360c3e09b6ec0e1d1be35d5aa2559b3538c8b0474c3c",
    "expected": "v5_static8.expected.bin",
    "expected_sha": "06d97fbc5c9698c9995feab6fb49f7679391a8285510e8a67efad92f5f44df2f",
    "meta": "meta_static8.json",
    "index": "index.json",
    "remote_out": "v5_static8.out.bin",
    "remote_script": "run_static8.sh",
    "out_local_name": "out.bin",
    "words": 144,
    "rows": 8,
    "width": 512,
}

INPUT_BYTES = STATIC8["rows"] * STATIC8["width"] * 4  # 16384 f32
LOOP8_MARKERS = ("ProbeTmaLoopV5Loop8F32", "pl2a_v5_loop8", "v5_loop8", "loop8")


# ---------------------------------------------------------------------------
# host helpers
# ---------------------------------------------------------------------------

def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _run(cmd: list[str], timeout: float = 30) -> tuple[int, str]:
    """Run a local command; return (rc, combined stdout+stderr)."""
    try:
        p = subprocess.run(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            timeout=timeout, text=True,
        )
        return p.returncode, p.stdout or ""
    except subprocess.TimeoutExpired as e:
        out = e.stdout or ""
        if isinstance(out, bytes):
            out = out.decode("utf-8", "replace")
        return 124, out + "\n[timeout after %ss: %s]" % (timeout, " ".join(cmd[:2]))
    except FileNotFoundError as e:
        return 127, str(e)


def adb(*args: str, timeout: float = 30) -> tuple[int, str]:
    """adb wrapper bound to the project device serial."""
    return _run(["adb", "-s", DEVICE] + list(args), timeout=timeout)


def _now_stamp() -> str:
    return datetime.datetime.now().strftime("%Y%m%d_%H%M%S")


_TS_RE = re.compile(r"[0-9A-Za-z_.-]+")


def remote_dir_for(ts: str) -> str:
    if not _TS_RE.fullmatch(ts):
        raise ValueError("unsafe timestamp for remote dir: %r" % (ts,))
    return "%s/%s/p2tmaloop_v5_%s" % (DEV_ROOT, REMOTE_SUBDIR, ts)


def _writerun_script(remote_dir: str) -> str:
    """Single-window shell script: devlock + one runner invocation."""
    return (
        "#!/system/bin/sh\n"
        "# generated by tools/xmnpu_p2tmaloop_v5_device.py (static8 ONLY)\n"
        "exec 0< %s || exit 91\n"
        "flock -x 0 || exit 92\n"
        "cd %s || exit 93\n"
        "export LD_LIBRARY_PATH=%s\n"
        "timeout %d ../xmnpu_kgraph_run --plan %s --elf-dir . "
        "--in-file a:%s --out-file c:%s\n"
        "rc=$?\n"
        "echo RUNNER_RC=$rc\n"
        "exit $rc\n"
    ) % (
        DEV_LOCK,
        remote_dir,
        LIB_PATH,
        TIMEOUT_S,
        STATIC8["plan"],
        STATIC8["input"],
        STATIC8["remote_out"],
    )


# ---------------------------------------------------------------------------
# guard strict (default waiver, NO --lax)
# ---------------------------------------------------------------------------

def _guard_verdict_line(out: str) -> str:
    """First guard verdict header line (``== ... : PASS/FAIL (...) ==``).

    Guard ``--summary`` may print the verdict on the first line followed by
    multi-line ``waived summary:`` details; taking the *last* non-empty line
    would misread that as FAIL. Select the first line that carries both a
    PASS/FAIL verdict and the ``strict=`` policy marker instead.
    """
    lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
    for ln in lines:
        if re.search(r":\s*(?:PASS|FAIL)\b", ln) and "strict=" in ln:
            return ln
    return lines[-1] if lines else ""


def _guard_summary_ok(rc: int, out: str) -> tuple[bool, str]:
    """Strict PASS with errors=0 from the guard --summary verdict line."""
    line = _guard_verdict_line(out)
    ok = bool(
        rc == 0
        and re.search(r":\s*PASS\b", line)
        and "strict=True" in line
        and "errors=0" in line
    )
    return ok, line


def _guard_strict(elf_path: str, plan_path: str) -> dict[str, Any]:
    """Run xmnpu_guard.py on ELF and plan: strict=True, no --lax.

    Default waiver policy is used (no --no-waiver); PASS must still report
    errors=0 with strict=True.
    """
    elf_cmd = [sys.executable, GUARD, "elf", "--summary", elf_path]
    plan_cmd = [
        sys.executable, GUARD, "plan", "--summary",
        "--elf-root", os.path.dirname(os.path.abspath(plan_path)),
        plan_path,
    ]
    erc, eout = _run(elf_cmd, timeout=180)
    prc, pout = _run(plan_cmd, timeout=180)
    eok, eline = _guard_summary_ok(erc, eout)
    pok, pline = _guard_summary_ok(prc, pout)
    return {
        "strict": True,
        "lax": False,
        "no_waiver": False,
        "ok": bool(eok and pok),
        "elf": {
            "ok": eok, "rc": erc, "summary": eline,
            "cmd": elf_cmd, "output": eout.strip(),
        },
        "plan": {
            "ok": pok, "rc": prc, "summary": pline,
            "cmd": plan_cmd, "output": pout.strip(),
        },
    }


# ---------------------------------------------------------------------------
# host-only local preflight
# ---------------------------------------------------------------------------

def _check_meta_entry(entry: Any, source: str, problems: list[str]) -> None:
    if not isinstance(entry, dict):
        problems.append("%s: not a JSON object" % source)
        return
    want = {
        "variant": "static8",
        "kernel": STATIC8["kernel"],
        "template": STATIC8["template"],
        "elf_name": STATIC8["elf"],
        "sha256": STATIC8["elf_sha"],
        "plan_name": STATIC8["plan"],
        "plan_sha256": STATIC8["plan_sha"],
        "input_file": STATIC8["input"],
        "input_sha256": STATIC8["input_sha"],
        "expected_file": STATIC8["expected"],
        "expected_sha256": STATIC8["expected_sha"],
        "words": STATIC8["words"],
        "rows": STATIC8["rows"],
        "width": STATIC8["width"],
    }
    for key, val in want.items():
        got = entry.get(key)
        if key not in entry:
            problems.append("%s: missing pin %r" % (source, key))
        elif got != val:
            problems.append("%s: %s mismatch: got %r want %r" % (source, key, got, val))
    gc = entry.get("guard_contract")
    if not isinstance(gc, dict) or gc.get("template") != STATIC8["template"]:
        problems.append("%s: guard_contract.template mismatch/missing" % source)
    if entry.get("offline_only") is not False:
        problems.append("%s: offline_only must be false for static8 device candidate" % source)
    if entry.get("device_candidate") is not True:
        problems.append("%s: device_candidate must be true for static8" % source)


def local_preflight() -> tuple[list[str], dict[str, Any]]:
    """Host-only preflight for static8.  Returns (problems, report)."""
    problems: list[str] = []
    report: dict[str, Any] = {"pins": {}, "guard": None}

    def read_pinned(key: str, file_key: str, sha_key: str, label: str) -> Optional[bytes]:
        path = os.path.join(ART, STATIC8[file_key])
        want = STATIC8[sha_key]
        report["pins"][label] = {"path": path, "want": want, "got": None}
        if not os.path.isfile(path):
            problems.append("%s missing: %s" % (label, path))
            return None
        b = open(path, "rb").read()
        got = _sha256_bytes(b)
        report["pins"][label]["got"] = got
        if got != want:
            problems.append("%s sha256 mismatch: got %s want %s" % (label, got, want))
        return b

    elf_b = read_pinned("elf", "elf", "elf_sha", "static8 ELF")
    plan_b = read_pinned("plan", "plan", "plan_sha", "static8 plan")
    input_b = read_pinned("input", "input", "input_sha", "static8 input")
    expected_b = read_pinned("expected", "expected", "expected_sha", "static8 expected")

    # --- meta + index template/name/SHA bindings ---
    meta_ok = True
    meta_path = os.path.join(ART, STATIC8["meta"])
    try:
        meta = json.loads(open(meta_path, "r", encoding="utf-8").read())
        _check_meta_entry(meta, "meta_static8.json", problems)
    except Exception as e:  # noqa: BLE001
        meta_ok = False
        problems.append("meta_static8.json unreadable: %s" % e)
    report["meta_ok"] = meta_ok

    index_ok = True
    idx_path = os.path.join(ART, STATIC8["index"])
    try:
        idx = json.loads(open(idx_path, "r", encoding="utf-8").read())
        if not isinstance(idx, dict) or "static8" not in idx:
            problems.append("index.json: missing static8 entry")
        else:
            _check_meta_entry(idx["static8"], "index.json.static8", problems)
        if isinstance(idx, dict) and "loop8" in idx:
            report["index_loop8_present"] = True  # offline-only entry; never used here
    except Exception as e:  # noqa: BLE001
        index_ok = False
        problems.append("index.json unreadable: %s" % e)
    report["index_ok"] = index_ok

    # --- plan binding ---
    plan_ok = True
    if plan_b is not None:
        txt = plan_b.decode("utf-8", "replace")
        try:
            want_plan = V5.gen_plan("static8", STATIC8["elf"])
        except Exception as e:  # noqa: BLE001
            want_plan = None
            plan_ok = False
            problems.append("offline gen_plan failed: %s" % e)
        if want_plan is not None and txt != want_plan:
            plan_ok = False
            problems.append("plan text != offline V5.gen_plan('static8', %r)" % STATIC8["elf"])
        if STATIC8["elf"] not in txt or STATIC8["kernel"] not in txt:
            plan_ok = False
            problems.append("plan missing static8 ELF/kernel binding")
        for marker in LOOP8_MARKERS:
            if marker in txt:
                plan_ok = False
                problems.append("plan contains forbidden loop8 marker %r" % marker)
    report["plan_ok"] = plan_ok

    # --- ELF structure + static8 word audit + ABI ---
    elf_ok = True
    if elf_b is not None:
        try:
            m = V5.E.MidaElf.parse(elf_b)
            if len(m.kernels) != 1:
                elf_ok = False
                problems.append("ELF kernel count %d != 1" % len(m.kernels))
            else:
                k = m.kernels[0]
                if k.name != STATIC8["kernel"]:
                    elf_ok = False
                    problems.append("ELF kernel name %r != %r" % (k.name, STATIC8["kernel"]))
                if len(k.text) != STATIC8["words"] * 8:
                    elf_ok = False
                    problems.append("ELF text bytes %d != %d" % (len(k.text), STATIC8["words"] * 8))
                words = list(struct.unpack("<%dQ" % (len(k.text) // 8), k.text))
                for msg in V5.check_static8_words(words):
                    elf_ok = False
                    problems.append("ELF static8 audit: %s" % msg)
                if k.dsmem != V5.DSMEM_BYTES:
                    elf_ok = False
                    problems.append("ELF dsmem %d != %d" % (k.dsmem, V5.DSMEM_BYTES))
                if k.arg != V5.STOCK_UNARY_ARG:
                    elf_ok = False
                    problems.append("ELF k_arg %s != stock %s" % (k.arg.hex(), V5.STOCK_UNARY_ARG.hex()))
                want_abi = V5.A.make_abi(
                    28, 11, V5.DSTEM_UNITS,
                    control_raw=V5.CONTROL_RAW, mode_raw=V5.MODE_RAW,
                )
                if k.abi != want_abi:
                    elf_ok = False
                    problems.append("ELF k_abi %s != v5 static8 %s" % (k.abi.hex(), want_abi.hex()))
                if k.info != V5.KERNEL_INFO:
                    elf_ok = False
                    problems.append("ELF k_info %s != %s" % (k.info.hex(), V5.KERNEL_INFO.hex()))
        except Exception as e:  # noqa: BLE001
            elf_ok = False
            problems.append("ELF parse/audit failed: %s" % e)
    report["elf_ok"] = elf_ok

    # --- CPU reference for expected ---
    cpu_ok = True
    if input_b is not None and expected_b is not None:
        if len(input_b) != INPUT_BYTES or len(expected_b) != INPUT_BYTES:
            cpu_ok = False
            problems.append(
                "input/expected size %d/%d != %d"
                % (len(input_b), len(expected_b), INPUT_BYTES)
            )
        else:
            x = np.frombuffer(input_b, dtype="<f4").reshape(STATIC8["rows"], STATIC8["width"])
            if not np.isfinite(x).all():
                cpu_ok = False
                problems.append("input contains non-finite values")
            want_out = (x + np.float32(1.0)).astype("<f4").tobytes()
            if want_out != expected_b:
                cpu_ok = False
                problems.append(
                    "CPU reference mismatch: expected sha %s != file sha %s"
                    % (_sha256_bytes(want_out), _sha256_bytes(expected_b))
                )
    report["cpu_ok"] = cpu_ok

    # --- guard strict (ELF + plan) ---
    elf_path = os.path.join(ART, STATIC8["elf"])
    plan_path = os.path.join(ART, STATIC8["plan"])
    if elf_b is not None and plan_b is not None:
        g = _guard_strict(elf_path, plan_path)
        report["guard"] = g
        if not g["ok"]:
            detail = []
            for key in ("elf", "plan"):
                if not g[key]["ok"]:
                    detail.append("%s rc=%s %s" % (key, g[key]["rc"], g[key]["summary"] or "[no summary]"))
            problems.append("guard strict not PASS: " + "; ".join(detail))
    else:
        report["guard"] = {
            "strict": True, "lax": False, "no_waiver": False, "ok": False,
            "elf": {"ok": False, "rc": None, "summary": "not run (missing ELF)"},
            "plan": {"ok": False, "rc": None, "summary": "not run (missing plan)"},
        }
        problems.append("guard strict not PASS: ELF/plan missing")

    report["ok"] = not problems
    return problems, report


def format_preflight(problems: list[str], report: dict[str, Any]) -> str:
    lines = [
        "LOCAL PREFLIGHT (static8, host-only, no adb): %s"
        % ("PASS" if not problems else "FAIL"),
        "  runner: reuse existing %s/%s/xmnpu_kgraph_run "
        "(../xmnpu_kgraph_run from isolated dir); no new runner built"
        % (DEV_ROOT, REMOTE_SUBDIR),
    ]
    for label in ("static8 ELF", "static8 plan", "static8 input", "static8 expected"):
        p = report.get("pins", {}).get(label, {})
        mark = "OK" if p.get("got") == p.get("want") and p.get("got") else "MISMATCH/MISSING"
        lines.append("  pin %-15s sha256 %s  [%s]" % (label, p.get("got") or "?", mark))
    for key in ("meta_ok", "index_ok", "plan_ok", "elf_ok", "cpu_ok"):
        lines.append("  %-9s: %s" % (key, "OK" if report.get(key) else "FAIL"))
    g = report.get("guard") or {}
    for key in ("elf", "plan"):
        gg = g.get(key, {}) if isinstance(g, dict) else {}
        lines.append(
            "  guard strict %-4s: %s rc=%s | %s"
            % (key, "PASS" if gg.get("ok") else "FAIL", gg.get("rc"), gg.get("summary", ""))
        )
    if problems:
        lines.append("  problems:")
        for p in problems:
            lines.append("    - %s" % p)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# device health + transition
# ---------------------------------------------------------------------------

def _uptime_seconds(text: str) -> Optional[float]:
    try:
        return float(text.strip().split()[0])
    except Exception:  # noqa: BLE001
        return None


def device_health() -> dict[str, Any]:
    """Check boot_id / uptime / root.  Returns a dict; raises nothing."""
    problems: list[str] = []
    h: dict[str, Any] = {"ok": False, "problems": problems, "device": DEVICE}

    rc, out = adb("devices")
    h["devices_raw"] = out.strip()
    if rc != 0 or DEVICE not in out or "\tdevice" not in out:
        problems.append("adb devices: device %s not ready (rc=%s)" % (DEVICE, rc))

    rc, boot = adb("shell", "cat /proc/sys/kernel/random/boot_id")
    boot = boot.strip()
    h["boot_id"] = boot
    h["boot_id_rc"] = rc
    if rc != 0 or not boot:
        problems.append("boot_id read failed (rc=%s)" % rc)
    elif boot != EXPECTED_BOOT_ID:
        problems.append("boot_id changed: got %r want %r" % (boot, EXPECTED_BOOT_ID))

    rc, up = adb("shell", "cat /proc/uptime")
    up = up.strip()
    h["uptime"] = up
    h["uptime_rc"] = rc
    u = _uptime_seconds(up)
    if rc != 0 or u is None:
        problems.append("uptime read failed (rc=%s out=%r)" % (rc, up))

    rc, ident = adb("shell", "su -c id")
    ident = ident.strip()
    h["id"] = ident
    h["id_rc"] = rc
    if rc != 0 or "uid=0" not in ident:
        problems.append("root not confirmed: rc=%s out=%r" % (rc, ident))

    h["ok"] = not problems
    return h


def check_health_transition(h0: dict[str, Any], h1: dict[str, Any], label: str = "static8") -> list[str]:
    problems: list[str] = []
    if not h0.get("ok"):
        problems.append("%s health_before not ok: %s" % (label, "; ".join(h0.get("problems", []))))
    if not h1.get("ok"):
        problems.append("%s health_after not ok: %s" % (label, "; ".join(h1.get("problems", []))))
    if h0.get("boot_id") != h1.get("boot_id"):
        problems.append(
            "%s boot_id changed during window: %r -> %r"
            % (label, h0.get("boot_id"), h1.get("boot_id"))
        )
    u0 = _uptime_seconds(str(h0.get("uptime", "")))
    u1 = _uptime_seconds(str(h1.get("uptime", "")))
    if u0 is None or u1 is None or u1 < u0:
        problems.append(
            "%s uptime not monotonic: %r -> %r" % (label, h0.get("uptime"), h1.get("uptime"))
        )
    if "uid=0" not in str(h1.get("id", "")):
        problems.append("%s root lost after window: id=%r" % (label, h1.get("id")))
    return problems


# ---------------------------------------------------------------------------
# evidence helpers
# ---------------------------------------------------------------------------

def _write_json(path: str, obj: Any) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1, sort_keys=True)
        f.write("\n")


def _sha_sums_text(out_path: str) -> str:
    lines = [
        "# static8 pinned sha256 (host preflight verified)",
        "%s  %s" % (STATIC8["elf_sha"], STATIC8["elf"]),
        "%s  %s" % (STATIC8["plan_sha"], STATIC8["plan"]),
        "%s  %s" % (STATIC8["input_sha"], STATIC8["input"]),
        "%s  %s" % (STATIC8["expected_sha"], STATIC8["expected"]),
    ]
    if os.path.isfile(out_path):
        lines.append("%s  out.bin" % _sha256_file(out_path))
    else:
        lines.append("# out.bin not produced")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# one-shot single-window run
# ---------------------------------------------------------------------------

def run_once(
    timestamp: Optional[str] = None,
    out_dir: Optional[str] = None,
    evidence_parent: Optional[str] = None,
    preflight: Optional[tuple[list[str], dict[str, Any]]] = None,
) -> dict[str, Any]:
    """Execute ONE static8 device window.  Never retries, never switches variant.

    Refuses before any adb call when local preflight/guard strict does not pass.
    Returns a result dict; `ok` is True only for a byte-exact output with clean
    health transition and remote cleanup.
    """
    ts = timestamp or _now_stamp()
    remote_dir = remote_dir_for(ts)
    out_dir = out_dir or DEV_TIME_DIR
    ev_parent = evidence_parent or EVIDENCE_PARENT
    ev_dir = os.path.join(ev_parent, "evidence_" + ts)
    os.makedirs(ev_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)

    result: dict[str, Any] = {
        "probe": "P-L2a-v5",
        "variant": "static8",
        "ts": ts,
        "timestamp": ts,
        "device": DEVICE,
        "remote_dir": remote_dir,
        "evidence_dir": ev_dir,
        "guard_strict_required": True,
        "guard_lax": False,
        "guard_no_waiver": False,
        "loop8": "never_executable_offline_only",
        "ok": False,
        "started": False,
        "touched_device": False,
        "cleanup_ok": None,
        "attempts": 0,
        "timeout_s": TIMEOUT_S,
        "runner_reused": "%s/%s/xmnpu_kgraph_run" % (DEV_ROOT, REMOTE_SUBDIR),
    }

    script_txt = _writerun_script(remote_dir)
    script_path_local = os.path.join(ev_dir, STATIC8["remote_script"])
    with open(script_path_local, "w", encoding="utf-8") as f:
        f.write(script_txt)
    script_syntax_ok = False
    src, sout = _run(["sh", "-n", script_path_local], timeout=15)
    script_syntax_ok = (src == 0)
    result["run_script_syntax_ok"] = script_syntax_ok

    health_before: Optional[dict[str, Any]] = None
    health_after: Optional[dict[str, Any]] = None
    runner_out: Optional[str] = None
    out_path = os.path.join(ev_dir, STATIC8["out_local_name"])
    touched = False
    stage = "preflight"

    try:
        if preflight is None:
            problems, report = local_preflight()
        else:
            problems, report = preflight
        result["preflight_ok"] = not problems
        result["preflight_problems"] = list(problems)
        result["pins"] = report.get("pins", {})
        result["guard"] = report.get("guard")
        if problems:
            stage = "preflight"
            raise RuntimeError("local preflight failed: " + "; ".join(problems))
        if not script_syntax_ok:
            stage = "script_syntax"
            raise RuntimeError("run script failed local sh -n: %s" % sout.strip())

        # 1. device health before
        stage = "health_before"
        health_before = device_health()
        _write_json(os.path.join(ev_dir, "health_before.json"), health_before)
        if not health_before.get("ok"):
            raise RuntimeError(
                "device health before failed: " + "; ".join(health_before.get("problems", []))
            )

        # 2. prepare isolated remote dir (mark touched BEFORE attempting)
        stage = "prepare_remote"
        touched = True
        result["touched_device"] = True
        rc, o = adb("shell", "mkdir -p " + shlex.quote(remote_dir))
        if rc != 0:
            raise RuntimeError("mkdir remote dir failed rc=%s out=%r" % (rc, o.strip()[:400]))

        # 3. push ELF / plan / input / run script (existing runner untouched)
        stage = "push"
        for key in ("elf", "plan", "input"):
            src_path = os.path.join(ART, STATIC8[key])
            dst = remote_dir + "/" + STATIC8[key]
            rc, o = adb("push", src_path, dst, timeout=60)
            if rc != 0:
                raise RuntimeError("push %s failed rc=%s out=%r" % (STATIC8[key], rc, o.strip()[:400]))
        rc, o = adb("push", script_path_local, remote_dir + "/" + STATIC8["remote_script"], timeout=60)
        if rc != 0:
            raise RuntimeError("push run script failed rc=%s out=%r" % (rc, o.strip()[:400]))

        # 4. ONE runner invocation under device lock + host timeout
        stage = "runner"
        result["started"] = True
        result["attempts"] = 1
        rc, runner_out = adb(
            "shell",
            'su -c "sh %s"' % (remote_dir + "/" + STATIC8["remote_script"]),
            timeout=TIMEOUT_S + 30,
        )
        _write_runner_log = os.path.join(ev_dir, "runner.txt")
        with open(_write_runner_log, "w", encoding="utf-8") as f:
            f.write(runner_out)
        if rc == 124:
            raise RuntimeError("runner adb shell timeout after %ss" % (TIMEOUT_S + 30))
        if rc != 0 or "RUNNER_RC=0" not in runner_out:
            raise RuntimeError(
                "runner failed rc=%s RUNNER_RC=0 missing; output tail=%r"
                % (rc, runner_out.strip()[-500:])
            )

        # 5. pull output and compare byte-for-byte + sha
        stage = "pull"
        rc, o = adb("pull", remote_dir + "/" + STATIC8["remote_out"], out_path, timeout=60)
        if rc != 0 or not os.path.isfile(out_path):
            raise RuntimeError("pull out.bin failed rc=%s out=%r" % (rc, o.strip()[:400]))
        got = open(out_path, "rb").read()
        exp_path = os.path.join(ART, STATIC8["expected"])
        exp = open(exp_path, "rb").read()
        got_sha = _sha256_bytes(got)
        exp_sha = _sha256_bytes(exp)
        result["out_sha256"] = got_sha
        result["expected_sha256"] = exp_sha
        result["out_bytes"] = len(got)
        stage = "compare"
        if got != exp:
            raise RuntimeError(
                "output mismatch: got %s (%d B) expected %s (%d B)"
                % (got_sha, len(got), exp_sha, len(exp))
            )
        if got_sha != STATIC8["expected_sha"]:
            raise RuntimeError("output sha256 pin mismatch: %s != %s" % (got_sha, STATIC8["expected_sha"]))

        # 6. device health after
        stage = "health_after"
        health_after = device_health()
        _write_json(os.path.join(ev_dir, "health_after.json"), health_after)
        trans = check_health_transition(health_before, health_after, "static8")
        if trans:
            result["transition_problems"] = trans
            raise RuntimeError("device health transition failed: " + "; ".join(trans))
        if not health_after.get("ok"):
            raise RuntimeError(
                "device health after failed: " + "; ".join(health_after.get("problems", []))
            )

        result["ok"] = True

    except Exception as exc:  # noqa: BLE001
        result["ok"] = False
        result["failed_at"] = stage
        result["error"] = str(exc)

    # --- finally-equivalent: best-effort health_after on failure, cleanup, logs ---
    if touched and health_after is None:
        try:
            health_after = device_health()
        except Exception as exc:  # noqa: BLE001
            result["health_after_error"] = str(exc)
        if health_after is not None:
            _write_json(os.path.join(ev_dir, "health_after.json"), health_after)
            try:
                trans = check_health_transition(health_before or {}, health_after, "static8")
                if trans:
                    result["transition_problems"] = trans
                    if result.get("ok"):
                        result["ok"] = False
                        result["failed_at"] = "health_after"
                        result["error"] = "device health transition failed: " + "; ".join(trans)
                    else:
                        result["error"] = (result.get("error") or "") + "; health transition: " + "; ".join(trans)
                if not health_after.get("ok"):
                    msg = "device health after failed: " + "; ".join(health_after.get("problems", []))
                    result["health_after_ok"] = False
                    if result.get("ok"):
                        result["ok"] = False
                        result["failed_at"] = "health_after"
                        result["error"] = msg
                    else:
                        result["error"] = (result.get("error") or "") + "; " + msg
                else:
                    result["health_after_ok"] = True
            except Exception as exc:  # noqa: BLE001
                result["health_after_error"] = str(exc)

    if touched:
        try:
            rc, o = adb("shell", "rm -rf " + shlex.quote(remote_dir), timeout=30)
            result["cleanup_rc"] = rc
            result["cleanup_output"] = o.strip()[:400]
            result["cleanup_ok"] = (rc == 0)
            if rc != 0:
                msg = "remote cleanup failed rc=%s out=%r" % (rc, o.strip()[:200])
                result["warnings"] = list(result.get("warnings", [])) + [msg]
                if result.get("ok"):
                    result["ok"] = False
                    result["failed_at"] = "cleanup"
                    result["error"] = msg
                else:
                    result["error"] = (result.get("error") or "") + "; " + msg
        except Exception as exc:  # noqa: BLE001
            result["cleanup_ok"] = False
            result["cleanup_error"] = str(exc)
            msg = "remote cleanup exception: %s" % exc
            result["warnings"] = list(result.get("warnings", [])) + [msg]
            if result.get("ok"):
                result["ok"] = False
                result["failed_at"] = "cleanup"
                result["error"] = msg
            else:
                result["error"] = (result.get("error") or "") + "; " + msg
    else:
        result["cleanup_ok"] = True
        result["cleanup_skipped"] = "device not touched"

    if runner_out is not None:
        with open(os.path.join(ev_dir, "runner.txt"), "w", encoding="utf-8") as f:
            f.write(runner_out)

    # keep a copy of the run script in evidence (already written before run)
    if not os.path.isfile(script_path_local):
        with open(script_path_local, "w", encoding="utf-8") as f:
            f.write(script_txt)

    with open(os.path.join(ev_dir, "sha256sums.txt"), "w", encoding="utf-8") as f:
        f.write(_sha_sums_text(out_path if os.path.isfile(out_path) else ""))

    _write_json(os.path.join(ev_dir, "result.json"), result)
    try:
        _write_json(os.path.join(out_dir, "result.json"), result)
    except Exception as exc:  # noqa: BLE001
        result["scratch_copy_error"] = str(exc)
        _write_json(os.path.join(ev_dir, "result.json"), result)

    return result


def main(argv: Optional[list[str]] = None, timestamp: Optional[str] = None) -> int:
    ap = argparse.ArgumentParser(
        description="xmnpu P-L2a v5 static8 single-window driver (static8 only; loop8 never executable)",
    )
    ap.add_argument("--check", action="store_true",
                    help="host-only preflight (default when neither --check nor --run given)")
    ap.add_argument("--run", action="store_true",
                    help="single-window device run; requires --confirm-window and guard strict PASS")
    ap.add_argument("--confirm-window", action="store_true",
                    help="explicit confirmation of the lead-approved single device window")
    ap.add_argument("--variant", default="static8",
                    help="only 'static8' is executable; loop8 is offline-only and refused")
    ap.add_argument("--out-dir", default=DEV_TIME_DIR,
                    help="scratch directory for result.json")
    ap.add_argument("--evidence-parent", default=EVIDENCE_PARENT,
                    help="parent directory for evidence_<timestamp>/")
    a = ap.parse_args(argv)

    if a.variant != "static8":
        print(
            "REFUSED: variant %r is not executable. Only 'static8' is supported; "
            "loop8 is offline-only and can NEVER run (no adb called)." % (a.variant,),
            file=sys.stderr,
        )
        return 4
    if a.check and a.run:
        print("REFUSED: choose either --check or --run (no adb called).", file=sys.stderr)
        return 2
    if a.run and not a.confirm_window:
        print(
            "REFUSED: --run requires --confirm-window (lead-approved single device window); "
            "no adb called.",
            file=sys.stderr,
        )
        return 3

    problems, report = local_preflight()
    print(format_preflight(problems, report))
    if problems:
        if a.run:
            print(
                "REFUSED: --run not executed because local preflight/guard strict did not PASS "
                "(no adb touched, no retry)."
            )
        else:
            print(
                "CHECK FAIL: host-only (no adb touched). --run will be refused until all "
                "preflight checks + guard strict PASS."
            )
        if any("guard strict" in p for p in problems):
            print(
                "WAITING: guard strict PASS pending lead registration of static8 ELF/plan "
                "SHA pins in xmnpu_guard.py (do NOT run device before lead approves the window)."
            )
        return 1

    print(
        "LOCAL PREFLIGHT PASS: static8 SHA pins / meta+index / plan binding / ELF audit / "
        "CPU expected / guard strict all OK (host-only)."
    )
    if not a.run:
        print("--check OK (host-only; no adb/device access).")
        return 0

    print(
        "SINGLE-WINDOW static8 RUN: one attempt; timeout=%ss; no retry; no variant switch."
        % TIMEOUT_S
    )
    result = run_once(
        timestamp=timestamp,
        out_dir=a.out_dir,
        evidence_parent=a.evidence_parent,
        preflight=(problems, report),
    )
    keys = (
        "ok", "started", "variant", "timestamp", "remote_dir", "evidence_dir",
        "error", "failed_at", "out_sha256", "cleanup_ok", "warnings",
    )
    print(json.dumps({k: result.get(k) for k in keys}, ensure_ascii=False, indent=1))
    if result.get("ok"):
        print("SINGLE-WINDOW PASS: static8 output byte-exact; evidence at %s" % result.get("evidence_dir"))
        return 0
    print("SINGLE-WINDOW FAIL: stopped; evidence at %s" % result.get("evidence_dir"))
    return 2


if __name__ == "__main__":
    sys.exit(main())
