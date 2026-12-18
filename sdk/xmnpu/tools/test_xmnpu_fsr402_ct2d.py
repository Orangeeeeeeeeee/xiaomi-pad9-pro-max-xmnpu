#!/usr/bin/env python3
"""FSR4 4.0.2 p9/p11/p13 CT2D offline e2e test (task-12).

用法：
  tools/mlvenv/bin/python tools/test_xmnpu_fsr402_ct2d.py --local-only --shape both
  tools/mlvenv/bin/python tools/test_xmnpu_fsr402_ct2d.py --verify --shape 64x40

实现见 tools/xmnpu_fsr402_ct2d_e2e.py；结果写到
artifacts/xmnpu/fsr402_ct2d_e2e/results.json。
--verify 为设备脚本（列分块 gather K<=64、flock、adb），离线环境不要运行。
"""
import os
import sys

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(WS, "tools"))
import xmnpu_fsr402_ct2d_e2e as E  # noqa: E402

if __name__ == "__main__":
    E.main()
