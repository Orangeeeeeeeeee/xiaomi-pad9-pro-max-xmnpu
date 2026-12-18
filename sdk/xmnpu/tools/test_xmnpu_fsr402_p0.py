#!/usr/bin/env python3
"""复跑 FSR4 pass0 全设备端到端图（task-7 交付名；实现见 xmnpu_fsr402_p0_e2e.py）。

用法（与 xmnpu_fsr402_p0_e2e.py 相同）：
  tools/mlvenv/bin/python tools/test_xmnpu_fsr402_p0.py --local-only --shape both
  tools/mlvenv/bin/python tools/test_xmnpu_fsr402_p0.py --verify --shape both
真机需 flock .devlock / su -c（脚本内部处理）；图形结构与 stock 限制见
notes/xmnpu-fsr402-p0-e2e.md。
"""
import os
import sys

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(WS, "tools"))
import xmnpu_fsr402_p0_e2e as E  # noqa: E402

if __name__ == "__main__":
    E.main()
