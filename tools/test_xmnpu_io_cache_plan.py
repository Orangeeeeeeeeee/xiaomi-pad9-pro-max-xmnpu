import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS = os.path.join(ROOT, "tools")
if TOOLS not in sys.path:
    sys.path.insert(0, TOOLS)

import xmnpu_io_cache_plan as IC


def test_cache_plan_dedup():
    d = tempfile.mkdtemp(prefix="kc_io_")
    a = os.path.join(d, "a.bin")
    b = os.path.join(d, "b.bin")
    c = os.path.join(d, "c.bin")
    with open(a, "wb") as f:
        f.write(b"x" * 100)
    with open(b, "wb") as f:
        f.write(b"x" * 100)
    with open(c, "wb") as f:
        f.write(b"y" * 50)
    cp = IC.cache_plan([("a", a), ("b", b), ("c", c)])
    assert cp["files"] == 3
    assert cp["unique_files"] == 2
    assert cp["total_bytes"] == 250
    assert cp["unique_bytes"] == 150
    assert cp["duplicate_bytes"] == 100
    assert len(cp["by_sha"]) == 2


def test_cache_plan_size_mismatch():
    d = tempfile.mkdtemp(prefix="kc_io_")
    a = os.path.join(d, "a.bin")
    b = os.path.join(d, "b.bin")
    with open(a, "wb") as f:
        f.write(b"x" * 100)
    with open(b, "wb") as f:
        f.write(b"x" * 101)
    orig = IC.sha256_file
    try:
        IC.sha256_file = lambda p: "same-sha"
        try:
            IC.cache_plan([("a", a), ("b", b)])
        except IC.IOCachePlanError as exc:
            assert "size mismatch" in str(exc)
        else:
            raise AssertionError("expected IOCachePlanError")
    finally:
        IC.sha256_file = orig


def test_cache_plan_missing_file():
    d = tempfile.mkdtemp(prefix="kc_io_")
    a = os.path.join(d, "a.bin")
    with open(a, "wb") as f:
        f.write(b"x" * 10)
    try:
        IC.cache_plan([("a", a), ("b", os.path.join(d, "missing.bin"))])
    except IC.IOCachePlanError as exc:
        assert "cannot stat" in str(exc)
    else:
        raise AssertionError("expected IOCachePlanError")


def test_cache_plan_duplicate_name():
    d = tempfile.mkdtemp(prefix="kc_io_")
    a = os.path.join(d, "a.bin")
    with open(a, "wb") as f:
        f.write(b"x" * 10)
    try:
        IC.cache_plan([("a", a), ("a", a)])
    except IC.IOCachePlanError as exc:
        assert "duplicate in-file name" in str(exc)
    else:
        raise AssertionError("expected IOCachePlanError")


def test_cache_plan_empty():
    cp = IC.cache_plan([])
    assert cp["files"] == 0
    assert cp["unique_files"] == 0
    assert cp["total_bytes"] == 0
    assert cp["duplicate_bytes"] == 0


def test_extract_valid_tar():
    d = tempfile.mkdtemp(prefix="kc_io_")
    a = os.path.join(d, "a.bin")
    with open(a, "wb") as f:
        f.write(b"x" * 100)
    tp = os.path.join(d, "outputs.tar")
    with tarfile.open(tp, "w") as tf:
        tf.add(a, arcname="out_p00.bin")
    dest = os.path.join(d, "out", "out_p00.bin")
    ok, err = IC.extract_output_tar(tp, [(0, "out0", dest)])
    assert ok is True and err is None
    assert open(dest, "rb").read() == b"x" * 100


def test_extract_corrupt_tar():
    d = tempfile.mkdtemp(prefix="kc_io_")
    bad = os.path.join(d, "bad.tar")
    with open(bad, "wb") as f:
        f.write(b"not a tar")
    dest = os.path.join(d, "out_p00.bin")
    ok, err = IC.extract_output_tar(bad, [(0, "out0", dest)])
    assert ok is False and err


def test_extract_missing_tar():
    d = tempfile.mkdtemp(prefix="kc_io_")
    dest = os.path.join(d, "out_p00.bin")
    ok, err = IC.extract_output_tar(os.path.join(d, "nope.tar"), [(0, "out0", dest)])
    assert ok is False and err


def test_extract_empty_tar():
    d = tempfile.mkdtemp(prefix="kc_io_")
    tp = os.path.join(d, "empty.tar")
    with tarfile.open(tp, "w") as tf:
        pass
    dest = os.path.join(d, "out_p00.bin")
    ok, err = IC.extract_output_tar(tp, [(0, "out0", dest)])
    assert ok is False and err and "missing tar member" in err


def test_extract_strict_missing_member():
    d = tempfile.mkdtemp(prefix="kc_io_")
    a = os.path.join(d, "a.bin")
    with open(a, "wb") as f:
        f.write(b"x" * 10)
    tp = os.path.join(d, "outputs.tar")
    with tarfile.open(tp, "w") as tf:
        tf.add(a, arcname="out_p00.bin")
    dest0 = os.path.join(d, "out0.bin")
    dest1 = os.path.join(d, "out1.bin")
    ok, err = IC.extract_output_tar(tp, [(0, "out0", dest0), (1, "out1", dest1)])
    assert ok is False and err and "missing tar member" in err
    assert not os.path.exists(dest1)


def test_extract_non_strict_missing_member():
    d = tempfile.mkdtemp(prefix="kc_io_")
    a = os.path.join(d, "a.bin")
    with open(a, "wb") as f:
        f.write(b"x" * 10)
    tp = os.path.join(d, "outputs.tar")
    with tarfile.open(tp, "w") as tf:
        tf.add(a, arcname="out_p00.bin")
    dest0 = os.path.join(d, "out0.bin")
    dest1 = os.path.join(d, "out1.bin")
    ok, err = IC.extract_output_tar(tp, [(0, "out0", dest0), (1, "out1", dest1)], strict=False)
    assert ok is True and err is None
    assert open(dest0, "rb").read() == b"x" * 10
    assert not os.path.exists(dest1)


def test_extract_unsafe_member_name():
    d = tempfile.mkdtemp(prefix="kc_io_")
    a = os.path.join(d, "a.bin")
    with open(a, "wb") as f:
        f.write(b"x" * 10)
    tp = os.path.join(d, "outputs.tar")
    with tarfile.open(tp, "w") as tf:
        ti = tf.gettarinfo(a, arcname="../out_p00.bin")
        ti.name = "../out_p00.bin"
        with open(a, "rb") as f:
            tf.addfile(ti, f)
    dest = os.path.join(d, "out0.bin")
    ok, err = IC.extract_output_tar(tp, [(0, "out0", dest)])
    assert ok is False and err and "unsafe tar member" in err


def test_extract_unsafe_destination():
    d = tempfile.mkdtemp(prefix="kc_io_")
    a = os.path.join(d, "a.bin")
    with open(a, "wb") as f:
        f.write(b"x" * 10)
    tp = os.path.join(d, "outputs.tar")
    with tarfile.open(tp, "w") as tf:
        tf.add(a, arcname="out_p00.bin")
    dest = os.path.join(d, "..", "escape.bin")
    ok, err = IC.extract_output_tar(tp, [(0, "out0", dest)])
    assert ok is False and err and "parent traversal" in err


def test_extract_multiple_members():
    d = tempfile.mkdtemp(prefix="kc_io_")
    a = os.path.join(d, "a.bin")
    b = os.path.join(d, "b.bin")
    with open(a, "wb") as f:
        f.write(b"x" * 10)
    with open(b, "wb") as f:
        f.write(b"y" * 20)
    tp = os.path.join(d, "outputs.tar")
    with tarfile.open(tp, "w") as tf:
        tf.add(a, arcname="out_p00.bin")
        tf.add(b, arcname="out_p01.bin")
    dest0 = os.path.join(d, "out0.bin")
    dest1 = os.path.join(d, "out1.bin")
    ok, err = IC.extract_output_tar(tp, [(0, "out0", dest0), (1, "out1", dest1)])
    assert ok is True and err is None
    assert open(dest0, "rb").read() == b"x" * 10
    assert open(dest1, "rb").read() == b"y" * 20


def test_aliases():
    assert IC._cache_plan is IC.cache_plan
    assert IC._extract_output_tar is IC.extract_output_tar
    assert IC._sha256_file is IC.sha256_file


def test_cli_cache_plan_json():
    d = tempfile.mkdtemp(prefix="kc_io_cli_")
    a = os.path.join(d, "a.bin")
    b = os.path.join(d, "b.bin")
    with open(a, "wb") as f:
        f.write(b"x" * 10)
    with open(b, "wb") as f:
        f.write(b"x" * 10)
    out = os.path.join(d, "cache.json")
    proc = subprocess.run(
        [sys.executable, os.path.join(TOOLS, "xmnpu_io_cache_plan.py"),
         "--cache-plan", "--in-file", "a:" + a, "--in-file", "b:" + b,
         "--json", "--out", out],
        cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr[-2000:]
    doc = json.loads(proc.stdout)
    assert doc["files"] == 2
    assert doc["unique_files"] == 1
    assert os.path.exists(out)


def test_cli_cache_plan_error_exit_2():
    d = tempfile.mkdtemp(prefix="kc_io_cli2_")
    a = os.path.join(d, "a.bin")
    b = os.path.join(d, "b.bin")
    with open(a, "wb") as f:
        f.write(b"x" * 10)
    with open(b, "wb") as f:
        f.write(b"y" * 10)
    # Force size mismatch by reporting same sha? Can't easily; use missing file.
    proc = subprocess.run(
        [sys.executable, os.path.join(TOOLS, "xmnpu_io_cache_plan.py"),
         "--cache-plan", "--in-file", "a:" + a, "--in-file", "b:" + os.path.join(d, "missing.bin")],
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
