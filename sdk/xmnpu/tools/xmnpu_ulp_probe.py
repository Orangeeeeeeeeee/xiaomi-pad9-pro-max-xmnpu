#!/usr/bin/env python3
"""Host-only ULP probe: single-layer f16 Conv reference vs ONNX Runtime CPU.

Compares a float32-accumulation f16 conv reference (the convention used by
xmnpu_graph_compiler._conv_ref) against ONNX Runtime's f16 Conv output for a
few random seeds.  Demonstrates that accumulation order alone can introduce
~1 ULP, independent of any xmnpu kernel.

Run:
  tools/mlvenv/bin/python tools/xmnpu_ulp_probe.py
Expected (recorded 2026-12-25): max_ulp_all=1 for each seed (3 seeds).
"""
import numpy as np, onnx, onnxruntime as ort
from onnx import helper, TensorProto, numpy_helper

def conv_ref(x_nchw, w_occk, pad, bias=None, accum='loop'):
    x = x_nchw.astype(np.float32); w = w_occk.astype(np.float32)
    N,C,H,W = x.shape; OC,_,KH,KW = w.shape
    xp = np.zeros((N,C,H+2*pad,W+2*pad),dtype=np.float32)
    xp[:,:,pad:pad+H,pad:pad+W]=x
    OH,OW = H+2*pad-KH+1, W+2*pad-KW+1
    if accum=='matmul':
        # reshape to matmul: output (N,OH,OW,OC) = sum over kh,kw,c
        acc = np.zeros((N,OH,OW,OC),dtype=np.float32)
        for kh in range(KH):
            for kw in range(KW):
                # x window (N,C,OH,OW) -> (N,OH,OW,C); w (OC,C) -> (C,OC)
                xw = xp[:,:,kh:kh+OH,kw:kw+OW].transpose(0,2,3,1).reshape(-1,C)
                acc += (xw @ w[:,kh,kw,:].T).reshape(N,OH,OW,OC)
        acc = acc.transpose(0,3,1,2)
    else:
        acc = np.zeros((N,OC,OH,OW),dtype=np.float32)
        for oc in range(OC):
            for kh in range(KH):
                for kw in range(KW):
                    acc[:,oc] += np.einsum('nchw,c->nhw', xp[:,:,kh:kh+OH,kw:kw+OW], w[oc,:,kh,kw])
    if bias is not None: acc += bias.astype(np.float32)[None,:,None,None]
    return acc.astype(np.float16)

for seed in [1,2,42]:
    rng=np.random.default_rng(seed)
    H=W=16; C=8; OC=8; KH=KW=3; pad=1
    x=rng.standard_normal((1,C,H,W)).astype(np.float16)
    w=rng.standard_normal((OC,C,KH,KW)).astype(np.float16)*0.1
    b=rng.standard_normal((OC,)).astype(np.float16)*0.1

    # ORT
    X=helper.make_tensor_value_info('X',TensorProto.FLOAT16,[1,C,H,W])
    Wt=numpy_helper.from_array(w,'W'); Bt=numpy_helper.from_array(b,'B')
    Y=helper.make_tensor_value_info('Y',TensorProto.FLOAT16,[1,OC,H+2*pad-KH+1,W+2*pad-KW+1])
    node=helper.make_node('Conv',['X','W','B'],['Y'],kernel_shape=[KH,KW],pads=[pad]*4,strides=[1,1])
    graph=helper.make_graph([node],'g',[X],[Y],[Wt,Bt])
    model=helper.make_model(graph,opset_imports=[helper.make_opsetid('',13)]); model.ir_version=8
    sess=ort.InferenceSession(model.SerializeToString(),providers=['CPUExecutionProvider'])
    ort_out=sess.run(None,{'X':x})[0].astype(np.float16)

    for accum in ['loop']:
        ref=conv_ref(x,w,pad,b,accum)
        ia=ref.view(np.uint16).astype(np.int32).ravel()
        ib=ort_out.view(np.uint16).astype(np.int32).ravel()
        ulp=int(np.max(np.abs(ia-ib)))
        maxabs=float(np.max(np.abs(ref.astype(np.float32)-ort_out.astype(np.float32))))
        print(f"seed={seed} accum={accum}: max_abs={maxabs:.3e} max_ulp_all={ulp}")
