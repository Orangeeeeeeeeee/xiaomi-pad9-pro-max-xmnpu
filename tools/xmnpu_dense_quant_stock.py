#!/usr/bin/env python3
"""Stock dense quant kernel module (Quant_*_Gen / elf43) -- task deliverable entry.

The implementation lives in tools/xmnpu_quant_stock_ops.py, which is the module
already imported by kc-asm's tools/xmnpu_graph_compiler.py (STOCK_QUANT_OPS) and
tools/test_xmnpu_dense_cvt.py.  This file re-exports the same API under the
name requested by the kc-quantraw assignment.

See notes/xmnpu-quantraw.md for the 9-parameter ABI, TMA descriptor layout,
block=32/rpb<=8 launch geometry, and the exact RNE reciprocal quant formula.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from xmnpu_quant_stock_ops import (  # noqa: F401
    ELF_SRC, DEV_DIR, DEV_LOCK, SERIAL,
    quant_ref, kernel_name, tma_struct, make_scale_zp, geometry,
    node_line, plan_text, push_elf, run_plan, main,
)

if __name__ == '__main__':
    sys.exit(main())
