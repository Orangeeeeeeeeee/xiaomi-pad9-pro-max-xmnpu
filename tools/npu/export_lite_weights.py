#!/usr/bin/env python3
"""Export FSR 4.1.2 Lite conv weights (15 conv ops) for the NPU runner.

Format (little endian):
  magic  char[6] "LITEW1"
  nconv  u32
  entries: u32 name_len, name bytes, u8 pad3, u32 oc, ic, kh, kw, shift, stride, pad,
           weights oc*kh*kw*ic bytes in [oc][kh][kw][ic] order (OIHW for DataReorder),
           bias oc * int32
"""
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lite_ref  # noqa: E402


def main():
    W = lite_ref.load_weights()
    out = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent / "out/lite_weights.bin")
    out.parent.mkdir(parents=True, exist_ok=True)
    convs = []
    def add(name, w, b, shift, stride, pad):
        w = np.ascontiguousarray(np.asarray(w).transpose(0, 2, 3, 1))  # [oc][kh][kw][ic]
        b = np.ascontiguousarray(np.asarray(b, dtype='<i4'))
        convs.append((name, w, b, shift, stride, pad))
    w, b = W["l1_c3"];   add("l1_c3", w, b, 7, 1, 1)
    w, b = W["l1_e"];    add("l1_e", w, b, 9, 1, 0)
    w, b = W["l1_f"];    add("l1_f", w, b, 6, 1, 0)
    w, b = W["l1_d"];    add("l1_d_lo", w[:16], b[:16], 6, 2, 0); add("l1_d_hi", w[16:], b[16:], 7, 2, 0)
    w, b = W["l2_c3"];   add("l2_c3", w, b, 8, 1, 1)
    w, b = W["l2_e"];    add("l2_e", w, b, 8, 1, 0)
    w, b = W["l2_f"];    add("l2_f_lo", w[:16], b[:16], 6, 1, 0); add("l2_f_hi", w[16:], b[16:], 7, 1, 0)
    w, b = W["l3_c3"];   add("l3_c3", w, b, 8, 1, 1)
    w, b = W["l3_e"];    add("l3_e", w, b, 7, 1, 0)
    w, b = W["l3_f"];    add("l3_f_lo", w[:16], b[:16], 6, 1, 0); add("l3_f_hi", w[16:], b[16:], 6, 1, 0)
    w, b = W["l3_up"];   add("l3_up_lo", w[:, :16], b, 8, 1, 0); add("l3_up_hi", w[:, 16:], np.zeros(64, dtype=np.int32), 8, 1, 0)

    with open(out, "wb") as f:
        f.write(b"LITEW1" + struct.pack("<I", len(convs)))
        for name, w, b, shift, stride, pad in convs:
            nb = name.encode()
            oc, kh, kw, ic = w.shape
            f.write(struct.pack("<I", len(nb))); f.write(nb)
            f.write(struct.pack("<IIIIIIII", oc, ic, kh, kw, shift, stride, pad, 0))
            f.write(w.tobytes()); f.write(b.tobytes())
            print("%-9s oc=%d ic=%d k=%dx%d shift=%d stride=%d pad=%d wbytes=%d b=[%d,%d]" % (
                name, oc, ic, kh, kw, shift, stride, pad, w.size, int(b.min()), int(b.max())))
    print("wrote", out, out.stat().st_size, "bytes,", len(convs), "convs")


if __name__ == "__main__":
    main()
