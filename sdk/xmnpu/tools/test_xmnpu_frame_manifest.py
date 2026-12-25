import hashlib
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS = os.path.join(ROOT, "tools")
if TOOLS not in sys.path:
    sys.path.insert(0, TOOLS)

import xmnpu_frame_manifest as FM


MASK64 = (1 << 64) - 1


def _seeded_ref(seed, path, n):
    state = ((seed * 0x9E3779B97F4A7C15) & MASK64) ^ FM.fnv64_bytes(path.encode()) ^ 0xD1B54A32D192ED03
    out = bytearray()
    while len(out) < n:
        state = (state + 0x9E3779B97F4A7C15) & MASK64
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        out.extend(((z ^ (z >> 31)) & MASK64).to_bytes(8, "little"))
    return bytes(out[:n])


def test_seeded_bytes_exact():
    d = tempfile.mkdtemp(prefix="kc_fm_")
    p = os.path.join(d, "in.bin")
    with open(p, "wb") as f:
        f.write(b"x" * 17)
    got = FM.seeded_input_bytes(100, p, 17)
    assert got == _seeded_ref(100, p, 17)
    assert FM.seeded_sha256(100, p, 17) == hashlib.sha256(got).hexdigest()


def test_unseeded_manifest():
    d = tempfile.mkdtemp(prefix="kc_fm_")
    p = os.path.join(d, "in.bin")
    data = b"abc" * 5
    with open(p, "wb") as f:
        f.write(data)
    m = FM.build_frame_manifest(2, in_files=["x:" + p], out_files=["y:out/y_{frame}.bin"])
    assert m["ok"] is True and m["rc"] == 0
    assert m["seeded"] is False
    assert len(m["frame_entries"]) == 2
    for k, entry in enumerate(m["frame_entries"]):
        assert entry["frame"] == k
        assert entry["seed"] is None
        assert entry["inputs"][0]["expected_sha256"] == hashlib.sha256(data).hexdigest()
        assert entry["inputs"][0]["effective_size"] == len(data)
        assert entry["outputs"][0]["path"] == "out/y_%d.bin" % k


def test_seeded_manifest():
    d = tempfile.mkdtemp(prefix="kc_fm_")
    p = os.path.join(d, "in.bin")
    with open(p, "wb") as f:
        f.write(b"z" * 20)
    m = FM.build_frame_manifest(3, in_files=["x:" + p], frame_seed=10,
                                out_files=["y:out/y_{frame}.bin"])
    assert m["ok"] is True
    assert m["seeded"] is True
    assert m["frame_seed_base"] == 10
    for k, entry in enumerate(m["frame_entries"]):
        assert entry["seed"] == 10 + k
        inp = entry["inputs"][0]
        assert inp["expected_sha256"] == FM.seeded_sha256(10 + k, p, 20)
        assert inp["seeded"] is True


def test_buffer_size_min():
    d = tempfile.mkdtemp(prefix="kc_fm_")
    p = os.path.join(d, "in.bin")
    with open(p, "wb") as f:
        f.write(b"z" * 20)
    m = FM.build_frame_manifest(1, in_files=[("x", p, 5)], frame_seed=1)
    assert m["ok"] is True
    assert m["inputs"][0]["effective_size"] == 5
    assert m["total_input_bytes"] == 5


def test_missing_frame_placeholder():
    d = tempfile.mkdtemp(prefix="kc_fm_")
    p = os.path.join(d, "in.bin")
    with open(p, "wb") as f:
        f.write(b"z" * 4)
    m = FM.build_frame_manifest(2, in_files=["x:" + p], out_files=["y:out/y.bin"])
    assert m["ok"] is False
    assert any("{frame}" in x for x in m["issues"])


def test_duplicate_names_and_paths():
    d = tempfile.mkdtemp(prefix="kc_fm_")
    p = os.path.join(d, "in.bin")
    with open(p, "wb") as f:
        f.write(b"z" * 4)
    m = FM.build_frame_manifest(1, in_files=["x:" + p, "x:" + p])
    assert m["ok"] is False
    assert any("duplicate in-file name" in x for x in m["issues"])
    m2 = FM.build_frame_manifest(1, out_files=["y:out/y.bin", "z:out/y.bin"])
    assert m2["ok"] is False
    assert any("duplicate resolved out-file path" in x for x in m2["issues"])


def test_invalid_in_file():
    m = FM.build_frame_manifest(1, in_files=["x:/definitely/missing.bin"])
    assert m["ok"] is False
    assert any("cannot stat in-file" in x for x in m["issues"])


def test_invalid_frames():
    m = FM.build_frame_manifest(0)
    assert m["ok"] is False and m["rc"] == 2
    m2 = FM.build_frame_manifest("bad")
    assert m2["ok"] is False


def test_validate_frame_list():
    assert FM.validate_frame_list([0, 1, 2], 3) == []
    assert FM.validate_frame_list([0, 2], 3)
    assert FM.validate_frame_list([0, 1, 1], 2)


def test_validate_manifest():
    d = tempfile.mkdtemp(prefix="kc_fm_")
    p = os.path.join(d, "in.bin")
    with open(p, "wb") as f:
        f.write(b"z" * 4)
    m = FM.build_frame_manifest(2, in_files=["x:" + p], out_files=["y:out/y_{frame}.bin"])
    assert FM.validate_manifest(m) == []
    m["frame_entries"] = [m["frame_entries"][1]]
    assert FM.validate_manifest(m)


def test_empty_manifest():
    m = FM.build_frame_manifest(1)
    assert m["ok"] is True
    assert m["input_count"] == 0
    assert m["output_count"] == 0
    assert m["frame_entries"][0]["inputs"] == []
    assert m["frame_entries"][0]["outputs"] == []


def test_cli_json_and_validate():
    d = tempfile.mkdtemp(prefix="kc_fm_cli_")
    p = os.path.join(d, "in.bin")
    with open(p, "wb") as f:
        f.write(b"z" * 4)
    out = os.path.join(d, "manifest.json")
    proc = subprocess.run(
        [sys.executable, os.path.join(TOOLS, "xmnpu_frame_manifest.py"),
         "--frames", "2", "--frame-seed", "5", "--in-file", "x:" + p,
         "--out-file", "y:out/y_{frame}.bin", "--json", "--out", out],
        cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr[-2000:]
    doc = json.loads(proc.stdout)
    assert doc["ok"] is True
    assert os.path.exists(out)
    proc2 = subprocess.run(
        [sys.executable, os.path.join(TOOLS, "xmnpu_frame_manifest.py"),
         "--validate-manifest", out],
        cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert proc2.returncode == 0, proc2.stderr[-2000:]


def test_cli_invalid_exit_2():
    d = tempfile.mkdtemp(prefix="kc_fm_cli2_")
    p = os.path.join(d, "in.bin")
    with open(p, "wb") as f:
        f.write(b"z" * 4)
    proc = subprocess.run(
        [sys.executable, os.path.join(TOOLS, "xmnpu_frame_manifest.py"),
         "--frames", "2", "--in-file", "x:" + p, "--out-file", "y:out/y.bin"],
        cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 2


if __name__ == "__main__":
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("PASS", name)
            except Exception as exc:
                failed += 1
                print("FAIL", name, repr(exc))
    raise SystemExit(1 if failed else 0)
