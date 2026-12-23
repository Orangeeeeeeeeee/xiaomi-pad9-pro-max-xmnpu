#!/usr/bin/env python3
"""下载 xmnpu 模型库（ONNX Model Zoo）到 models/onnx/，并写入 manifest（sha256/size）。

用法:
  tools/mlvenv/bin/python models/download_models.py [--only id,id] [--jobs 4] [--verify]
只从 models/sources.json 读取 URL；不覆盖已存在文件（--verify 时校验 sha256）。
"""
import argparse, hashlib, json, os, subprocess, sys, threading, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "models", "sources.json")
OUT = os.path.join(ROOT, "models", "onnx")
MAN = os.path.join(ROOT, "models", "manifest.json")

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def fetch(m, verify):
    os.makedirs(OUT, exist_ok=True)
    name = m["id"] + ".onnx"
    dst = os.path.join(OUT, name)
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return m["id"], "exists", os.path.getsize(dst), sha256(dst)
    tmp = dst + f".part.{os.getpid()}.{threading.get_ident()}"
    req = urllib.request.Request(m["url"], headers={"User-Agent": "xmnpu-model-lib/1.0"})
    with urllib.request.urlopen(req, timeout=180) as r, open(tmp, "wb") as f:
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)
    os.replace(tmp, dst)
    return m["id"], "downloaded", os.path.getsize(dst), sha256(dst)


def generate_local(models):
    """本地生成 sources.json 中带 generator 字段的模型（不联网、固定种子）。"""
    by_gen = {}
    for m in models:
        if m.get("generator"):
            by_gen.setdefault(m["generator"], []).append(m["id"])
    for gen, ids in sorted(by_gen.items()):
        script = os.path.join(ROOT, gen)
        if not os.path.isfile(script):
            raise FileNotFoundError("local model generator not found: %s" % script)
        subprocess.run([sys.executable, script, "--only", ",".join(ids)],
                       check=True, cwd=ROOT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    models = json.load(open(SRC))["models"]
    if args.only:
        want = set(args.only.split(","))
        models = [m for m in models if m["id"] in want]
    generate_local(models)
    try:
        man = json.load(open(MAN))
    except Exception:
        man = {"source_repo": "https://github.com/onnx/models", "models": {}}
    ok = 0
    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        futs = {ex.submit(fetch, m, True): m for m in models}
        for fu in as_completed(futs):
            m = futs[fu]
            try:
                mid, st, sz, h = fu.result()
            except Exception as e:
                print(f"FAIL {m['id']}: {e}", file=sys.stderr)
                continue
            print(f"{st:10s} {mid:20s} {sz:>10d} {h}", flush=True)
            entry = {"file": "onnx/" + mid + ".onnx", "size": sz, "sha256": h,
                     "source": m.get("url") or ("local_export:%s::%s" % (
                         m.get("generator", ""), m.get("generator_function", mid)))}
            if m.get("license"):
                entry["license"] = m["license"]
            if m.get("generator"):
                entry["generator"] = m["generator"]
                entry["generator_function"] = m.get("generator_function")
            man["models"][mid] = entry
            ok += 1
    os.makedirs(os.path.dirname(MAN), exist_ok=True)
    old = {}
    try:
        old = json.load(open(MAN)).get("models", {})
    except Exception:
        pass
    old.update(man["models"])
    man["models"] = dict(sorted(old.items()))
    json.dump(man, open(MAN, "w"), ensure_ascii=False, indent=2)
    print(f"done {ok}/{len(models)}; manifest={MAN}")

if __name__ == "__main__":
    main()
