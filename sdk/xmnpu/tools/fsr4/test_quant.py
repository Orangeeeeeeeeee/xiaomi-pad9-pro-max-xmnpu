import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tosa_mlir import Graph
from nxhost import host_run
rng = np.random.default_rng(0)
N,H,W,C,CO = 1,8,8,16,16
x = rng.integers(-128, 128, (N,H,W,C), dtype=np.int8)
w = rng.integers(-60, 60, (CO,3,3,C), dtype=np.int8)
b = rng.integers(-5000, 5000, (CO,), dtype=np.int32)
s = 0.0037
g = Graph([("x","i8",(N,H,W,C)), ("w","i8",(CO,3,3,C)), ("b","i32",(CO,))])
xv, wv, bv = g.call("x"), g.call("w"), g.call("b")
y = g.conv2d(xv, wv, bv, pad=(1,1,1,1))
y = g.relu(y)
y = g.rescale(y, s)
mlir = g.text(y)
out = host_run(mlir, [("x","i8",(N,H,W,C),x), ("w","i8",(CO,3,3,C),w), ("b","i32",(CO,),b)],
               "i8", "/tmp/qtest", out_shape=(N,H,W,CO))
# reference
xp = np.pad(x.astype(np.int64), ((0,0),(1,1),(1,1),(0,0)))
acc = np.zeros((N,H,W,CO), np.int64)
for kh in range(3):
    for kw in range(3):
        for co in range(CO):
            acc[:,:,:,co] += np.tensordot(xp[:,kh:kh+H,kw:kw+W,:], w[co,kh,kw,:].astype(np.int64), axes=([3],[0]))
acc = acc + b.astype(np.int64)
ref = np.clip(np.floor(acc.astype(np.float64)*s + 0.5), 0, 127).astype(np.int8)
print("out", out.shape, out.dtype, "max|diff|", np.abs(out.astype(int)-ref.astype(int)).max(), "diffcount", (out!=ref).sum())
