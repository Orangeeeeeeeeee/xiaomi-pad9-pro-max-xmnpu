"""Host-only sanity check for xmnpu_ulp_phase1_mobilenet.py."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def test_phase1_mobilenet_sim_runs():
    root = Path(__file__).resolve().parents[1]
    script = root / "tools" / "xmnpu_ulp_phase1_mobilenet.py"
    proc = subprocess.run(
        [sys.executable, str(script), "--seeds", "2", "--channels", "8"],
        cwd=str(root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "aggregate" in proc.stdout


if __name__ == "__main__":
    test_phase1_mobilenet_sim_runs()
    print("PASS")
