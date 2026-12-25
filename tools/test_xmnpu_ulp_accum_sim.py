"""Host-only sanity check for xmnpu_ulp_accum_sim.py."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def test_ulp_accum_sim_runs():
    root = Path(__file__).resolve().parents[1]
    script = root / "tools" / "xmnpu_ulp_accum_sim.py"
    proc = subprocess.run(
        [sys.executable, str(script), "--seeds", "3", "--shape", "4,4,8,8,3"],
        cwd=str(root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "aggregate" in proc.stdout
    assert "max_fused_vs_ref=" in proc.stdout


if __name__ == "__main__":
    test_ulp_accum_sim_runs()
    print("PASS")
