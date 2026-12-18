#!/usr/bin/env python3
"""PNG <-> RGBA16F (4 channels, little-endian binary16, NHWC) converter for FSR 4.1.2 Lite pipeline I/O."""
import sys, struct, numpy as np
from PIL import Image

def to_f16(arr):  # float32 -> uint16 half bits
    return arr.astype(np.float16).view(np.uint16)

def png_to_f16(png, out, w=960, h=540):
    im = Image.open(png).convert('RGBA').resize((w, h), Image.LANCZOS)
    a = np.asarray(im).astype(np.float32) / 255.0
    a[..., 3] = 1.0
    bits = to_f16(a).astype('<u2')
    bits.tofile(out)
    print(f'{png} -> {out}: {w}x{h} rgba16f {bits.size*2} B')

def f16_to_png(inp, png, w=1920, h=1080, tone=False):
    a = np.fromfile(inp, dtype='<f2').reshape(h, w, 4).astype(np.float32)
    a = np.nan_to_num(a)
    if tone:
        a = a / (1.0 + a)
    rgb = np.clip(a[..., :3], 0, 1)
    Image.fromarray((rgb * 255 + 0.5).astype(np.uint8)).save(png)
    print(f'{inp} -> {png}: {w}x{h} min={a[...,:3].min():.4f} max={a[...,:3].max():.4f} mean={a[...,:3].mean():.4f}')

if __name__ == '__main__':
    if sys.argv[1] == 'to-f16':
        png_to_f16(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv)>4 else 960, int(sys.argv[5]) if len(sys.argv)>5 else 540)
    elif sys.argv[1] == 'to-png':
        f16_to_png(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv)>4 else 1920, int(sys.argv[5]) if len(sys.argv)>5 else 1080, '--tone' in sys.argv)
    else:
        print('usage: lite_rgba16f.py to-f16 in.png out.rgba16f [w h] | to-png in.rgba16f out.png [w h] [--tone]')
