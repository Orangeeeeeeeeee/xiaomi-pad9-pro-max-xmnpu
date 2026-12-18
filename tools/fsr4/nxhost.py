"""Convert MLIR -> VGF and execute on host (Lavapipe + Arm ML emulation layer) via scenario-runner."""
import json, os, subprocess, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CONV = os.path.join(ROOT, "tools/model-converter")
HOSTRUN = os.path.join(ROOT, "nx/hostrun.sh")

FMT = {"i8": "VK_FORMAT_R8_SINT", "i32": "VK_FORMAT_R32_SINT", "i16": "VK_FORMAT_R16_SINT",
       "f16": "VK_FORMAT_R16_SFLOAT", "f32": "VK_FORMAT_R32_SFLOAT"}

def convert(mlir_text, workdir, name="model"):
    os.makedirs(workdir, exist_ok=True)
    mp = os.path.join(workdir, name + ".mlir")
    vp = os.path.join(workdir, name + ".vgf")
    open(mp, "w").write(mlir_text)
    p = subprocess.run([CONV, "-i", mp, "-o", vp], capture_output=True, text=True)
    if p.returncode != 0 or not os.path.exists(vp):
        raise RuntimeError("converter failed:\n" + p.stderr[:4000])
    return vp

def host_run(mlir_text, inputs, out_dtype, workdir, name="model", out_shape=None, keep=False):
    """inputs: list of (uid, dtype, shape, ndarray) in function arg order.
    Returns output ndarray."""
    os.makedirs(workdir, exist_ok=True)
    vp = convert(mlir_text, workdir, name)
    res = []
    bindings = []
    for i, (uid, dtype, shape, arr) in enumerate(inputs):
        arr = np.ascontiguousarray(arr, dtype={"i8": np.int8, "i32": np.int32, "i16": np.int16, "f16": np.float16, "f32": np.float32}[dtype]).reshape(shape)
        p = os.path.join(workdir, uid + ".npy")
        np.save(p, arr)
        res.append({"tensor": {"uid": uid, "dims": list(shape), "format": FMT[dtype],
                               "shader_access": "readonly", "src": uid + ".npy"}})
        bindings.append({"set": 0, "id": i, "resource_ref": uid})
    outid = "__out"
    bindings.append({"set": 0, "id": len(inputs), "resource_ref": outid})
    res.append({"tensor": {"uid": outid, "dims": list(out_shape), "format": FMT[out_dtype],
                           "shader_access": "writeonly", "dst": outid + ".npy"}})
    scen = {"commands": [{"dispatch_graph": {"bindings": bindings, "graph_ref": "g"}}],
            "resources": [{"graph": {"uid": "g", "src": name + ".vgf"}}] + res}
    sp = os.path.join(workdir, "scenario.json")
    open(sp, "w").write(json.dumps(scen, indent=1))
    outdir = os.path.join(workdir, "out")
    os.makedirs(outdir, exist_ok=True)
    env = dict(os.environ)
    p = subprocess.run([HOSTRUN, "--scenario", sp, "--output", outdir], capture_output=True, text=True, env=env)
    if p.returncode != 0:
        raise RuntimeError("host run failed:\n" + (p.stdout + p.stderr)[-3000:])
    outp = os.path.join(outdir, outid + ".npy")
    arr = np.load(outp)
    return arr
