"""TileIR 动态 ELF 的 recipe 清单与 builder 逐字节重放 provenance（task-77）。

背景
----
生产 TileIR 后端会把若干 ``TileFunc`` 编进一个 ``tile_<12hex>.elf``；ELF 里只有
固定 ABI/ARG/INFO 与指令体，``n/width/rows/stride_*`` 等几何只进入 canonical
key（→ kernel/ELF 名哈希）与 plan 的 TMA/dispatch，无法从 ELF 反推。因此
``write_tile_elf`` 在落盘 ELF 的同时写同名 recipe 清单
``tile_<12hex>.recipe.json``，guard 侧用本模块重放 builder 校验 provenance。

清单格式（``xmnpu-tileir-recipe-v1``）::

    {
      "format": "xmnpu-tileir-recipe-v1",
      "module_name": "tileir.mida",
      "elf": "tile_<12hex>.elf",
      "elf_sha256": "<elf sha256 hex>",
      "functions": [<TileFunc.to_dict()>, ...]
    }

注意：``functions`` 必须保持 **builder 写入序**（即
``compiled["tile_funcs"]`` 的 dict 序 / 图节点首次出现序）。A.build_elf 按输入
顺序输出 ``.k_text.<name>`` 段，按 canonical key 排序会改变 ELF 字节，无法逐字节
重放（googlenet 实测：顺序相同 == 原文件；排序后 != 原文件）。

API
---
- ``build_tile_recipe(funcs, module_name="tileir.mida", ...) -> dict``
- ``write_tile_recipe_for_compiled(compiled, out_dir, data) -> dict``
- ``tile_elf_provenance(path, strict=True) -> dict``
  ``strict=True`` 时失败抛 ``TileProvenanceError``（带 ``.code``），否则返回
  ``{"ok": False, "errors": [...]}``（不抛异常）。
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from typing import Any, Dict, List, Optional, Sequence

import xmnpu_tileir as T

RECIPE_FORMAT = "xmnpu-tileir-recipe-v1"
RECIPE_SUFFIX = ".recipe.json"
TILE_ELF_MODULE_NAME = "tileir.mida"
_ELF_RE = re.compile(r"^tile_[0-9a-f]{12}\.elf$")
_KERNEL_RE = re.compile(r"^tile_[0-9a-f]{10}$")
_TILE_FUNC_FIELDS = (
    "name", "kind", "dtype", "n", "expr", "reduce_kind", "width", "uses_b",
    "uses_a", "notes", "in_dtype", "out_dtype", "compute", "params", "rows",
    "stride_a", "stride_b", "stride_c", "row_tiles",
)


class TileProvenanceError(Exception):
    """recipe 缺失/格式错误/名字或字节重放不一致。"""

    def __init__(self, code: str, message: str, **ctx: Any):
        super().__init__("[%s] %s" % (code, message))
        self.code = code
        self.message = message
        self.context = ctx


def recipe_path_for_elf(elf_path: str) -> str:
    """``.../tile_<12hex>.elf`` -> ``.../tile_<12hex>.recipe.json``。"""
    d, base = os.path.split(elf_path)
    if not _ELF_RE.match(base):
        raise TileProvenanceError(
            "E_TILE_PROV_PATH",
            "ELF basename %r does not match tile_<12hex>.elf" % base)
    return os.path.join(d, base[:-4] + RECIPE_SUFFIX)


def _func_list(funcs: Any, where: str = "funcs") -> List[Any]:
    """接受 {kernel_name: TileFunc}（保 dict 序）或 TileFunc 序列。"""
    if isinstance(funcs, dict):
        out = list(funcs.values())
    elif isinstance(funcs, (list, tuple)):
        out = list(funcs)
    else:
        raise TileProvenanceError(
            "E_TILE_PROV_SCHEMA", "%s must be a dict or list of TileFunc" % where)
    if not out:
        raise TileProvenanceError(
            "E_TILE_PROV_SCHEMA", "%s must contain at least one TileFunc" % where)
    for i, f in enumerate(out):
        if not isinstance(f, T.TileFunc):
            raise TileProvenanceError(
                "E_TILE_PROV_SCHEMA",
                "%s[%d] is %s, expected TileFunc" % (where, i, type(f).__name__))
    return out


def build_tile_recipe(funcs: Any, module_name: str = TILE_ELF_MODULE_NAME,
                      elf_name: Optional[str] = None,
                      elf_sha256: Optional[str] = None,
                      elf_data: Optional[bytes] = None) -> Dict[str, Any]:
    """从 TileFunc 集合构造 recipe dict（保持 builder 写入序，不排序）。"""
    flist = _func_list(funcs)
    if not isinstance(module_name, str) or not module_name:
        raise TileProvenanceError(
            "E_TILE_PROV_SCHEMA", "module_name must be a non-empty string")
    kernels: List[str] = []
    seen = set()
    for f in flist:
        try:
            f.validate()
        except Exception as exc:
            raise TileProvenanceError(
                "E_TILE_PROV_FUNC", "TileFunc.validate failed: %s" % exc)
        kname = T.func_kernel_name(f)
        if not _KERNEL_RE.match(kname):
            raise TileProvenanceError(
                "E_TILE_PROV_NAME", "bad kernel name %r" % kname)
        if kname in seen:
            raise TileProvenanceError(
                "E_TILE_PROV_DUP", "duplicate kernel name %r" % kname)
        seen.add(kname)
        kernels.append(kname)
    computed_elf = T.elf_name_for_funcs(flist)
    if elf_name is not None and elf_name != computed_elf:
        raise TileProvenanceError(
            "E_TILE_PROV_NAME",
            "elf name mismatch: manifest %r vs builder %r" % (elf_name, computed_elf))
    rebuilt = T.elf_bytes_for_funcs(flist, module_name=module_name)
    if elf_data is not None and bytes(elf_data) != rebuilt:
        raise TileProvenanceError(
            "E_TILE_PROV_REPLAY",
            "ELF bytes differ from builder replay of TileFunc list")
    sha = hashlib.sha256(rebuilt).hexdigest()
    if elf_sha256 is not None and sha != elf_sha256:
        raise TileProvenanceError(
            "E_TILE_PROV_SHA",
            "elf sha256 mismatch: manifest %s vs rebuilt %s" % (elf_sha256, sha))
    return {
        "format": RECIPE_FORMAT,
        "module_name": module_name,
        "elf": computed_elf,
        "elf_sha256": sha,
        "functions": [f.to_dict() for f in flist],
    }


def write_tile_recipe_for_compiled(compiled: Dict[str, Any], out_dir: str,
                                   data: bytes) -> Dict[str, Any]:
    """在 ``out_dir`` 写 ``tile_<12hex>.recipe.json``，返回写入信息 dict。

    校验 ``compiled["tile_funcs"]`` 顺序重放出的字节 == ``data``，且与
    ``compiled["tile_elf"]`` 名字一致；不一致抛 TileProvenanceError（不写半成品）。
    """
    funcs = compiled.get("tile_funcs")
    if not funcs:
        raise TileProvenanceError(
            "E_TILE_PROV_SCHEMA", "compiled has no tile_funcs")
    efl_name = compiled.get("tile_elf")
    if not isinstance(efl_name, str) or not _ELF_RE.match(efl_name):
        raise TileProvenanceError(
            "E_TILE_PROV_NAME", "compiled['tile_elf'] invalid: %r" % (efl_name,))
    module_name = compiled.get("tile_module_name") or TILE_ELF_MODULE_NAME
    recipe = build_tile_recipe(
        funcs, module_name=module_name, elf_name=efl_name, elf_data=data)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, efl_name[:-4] + RECIPE_SUFFIX)
    payload = json.dumps(recipe, ensure_ascii=False, sort_keys=True, indent=1)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fp:
        fp.write(payload + "\n")
    os.replace(tmp, path)
    return {
        "path": path,
        "elf": efl_name,
        "elf_sha256": recipe["elf_sha256"],
        "functions": len(funcs),
        "bytes": os.path.getsize(path),
    }


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _check_recipe_func(d: Any, i: int) -> Any:
    if not isinstance(d, dict):
        raise TileProvenanceError(
            "E_TILE_PROV_SCHEMA", "functions[%d] must be an object" % i)
    missing = [k for k in _TILE_FUNC_FIELDS if k not in d]
    if missing:
        raise TileProvenanceError(
            "E_TILE_PROV_SCHEMA",
            "functions[%d] missing fields: %s" % (i, ",".join(missing)))
    extra = sorted(set(d) - set(_TILE_FUNC_FIELDS))
    if extra:
        raise TileProvenanceError(
            "E_TILE_PROV_SCHEMA",
            "functions[%d] has unknown fields: %s" % (i, ",".join(extra)))
    try:
        f = T.TileFunc.from_dict(d)
    except Exception as exc:
        raise TileProvenanceError(
            "E_TILE_PROV_SCHEMA", "functions[%d] rebuild failed: %s" % (i, exc))
    if not isinstance(f.kind, str) or f.kind not in ("pointwise", "reduce"):
        raise TileProvenanceError(
            "E_TILE_PROV_FUNC", "functions[%d]: bad kind %r" % (i, f.kind))
    if not isinstance(f.dtype, str):
        raise TileProvenanceError(
            "E_TILE_PROV_FUNC", "functions[%d]: dtype must be str" % i)
    if (not isinstance(f.n, int)) or isinstance(f.n, bool) or f.n < 1:
        raise TileProvenanceError(
            "E_TILE_PROV_FUNC", "functions[%d]: n must be positive int" % i)
    if (not isinstance(f.width, int)) or isinstance(f.width, bool) or f.width < 1:
        raise TileProvenanceError(
            "E_TILE_PROV_FUNC", "functions[%d]: width must be positive int" % i)
    if not isinstance(f.uses_a, bool) or not isinstance(f.uses_b, bool):
        raise TileProvenanceError(
            "E_TILE_PROV_FUNC", "functions[%d]: uses_a/uses_b must be bool" % i)
    for name in ("rows", "stride_a", "stride_b", "stride_c", "row_tiles"):
        v = getattr(f, name)
        if v is not None and (not isinstance(v, int) or isinstance(v, bool)):
            raise TileProvenanceError(
                "E_TILE_PROV_FUNC",
                "functions[%d]: %s must be int or null" % (i, name))
    if f.params is not None:
        if not isinstance(f.params, list) or any(
                isinstance(x, bool) or not isinstance(x, (int, float))
                for x in f.params):
            raise TileProvenanceError(
                "E_TILE_PROV_FUNC",
                "functions[%d]: params must be a list of numbers" % i)
    try:
        f.validate()
    except Exception as exc:
        raise TileProvenanceError(
            "E_TILE_PROV_FUNC", "functions[%d] validate failed: %s" % (i, exc))
    return f


def tile_elf_provenance(path: str, strict: bool = True) -> Dict[str, Any]:
    """校验 ``tile_<12hex>.elf`` 的 recipe 清单并逐字节重放 builder。

    strict=True：失败抛 ``TileProvenanceError``；成功返回 dict（``ok: True``）。
    strict=False：失败返回 ``{"ok": False, "errors": [{"code", "message"}]}``。
    """
    info: Dict[str, Any] = {"ok": False, "path": path}
    try:
        base = os.path.basename(path)
        if not _ELF_RE.match(base):
            raise TileProvenanceError(
                "E_TILE_PROV_PATH",
                "ELF basename %r does not match tile_<12hex>.elf" % base)
        try:
            with open(path, "rb") as fp:
                data = fp.read()
        except OSError as exc:
            raise TileProvenanceError(
                "E_TILE_PROV_MISSING", "cannot read ELF %s: %s" % (path, exc))
        sha = _sha256_bytes(data)
        info.update({"elf": base, "elf_sha256": sha, "bytes": len(data)})
        rpath = recipe_path_for_elf(path)
        info["recipe"] = rpath
        try:
            with open(rpath, "rb") as fp:
                rraw = fp.read()
        except OSError as exc:
            raise TileProvenanceError(
                "E_TILE_PROV_MISSING",
                "missing recipe %s (guard requires tile recipe provenance)"
                % os.path.basename(rpath))
        info["recipe_sha256"] = _sha256_bytes(rraw)
        try:
            recipe = json.loads(rraw.decode("utf-8"))
        except Exception as exc:
            raise TileProvenanceError(
                "E_TILE_PROV_JSON",
                "recipe %s is not valid JSON: %s" % (os.path.basename(rpath), exc))
        if not isinstance(recipe, dict):
            raise TileProvenanceError(
                "E_TILE_PROV_SCHEMA", "recipe top-level must be an object")
        if recipe.get("format") != RECIPE_FORMAT:
            raise TileProvenanceError(
                "E_TILE_PROV_FORMAT",
                "recipe format %r != %r" % (recipe.get("format"), RECIPE_FORMAT))
        module_name = recipe.get("module_name")
        if not isinstance(module_name, str) or not module_name:
            raise TileProvenanceError(
                "E_TILE_PROV_SCHEMA", "recipe module_name must be a non-empty string")
        if recipe.get("elf") != base:
            raise TileProvenanceError(
                "E_TILE_PROV_NAME",
                "recipe elf %r != file basename %r" % (recipe.get("elf"), base))
        rsha = recipe.get("elf_sha256")
        if not isinstance(rsha, str) or rsha != sha:
            raise TileProvenanceError(
                "E_TILE_PROV_SHA",
                "recipe elf_sha256 %r != actual %s" % (rsha, sha))
        raw_funcs = recipe.get("functions")
        if not isinstance(raw_funcs, list) or not raw_funcs:
            raise TileProvenanceError(
                "E_TILE_PROV_SCHEMA", "recipe functions must be a non-empty list")
        funcs = [_check_recipe_func(d, i) for i, d in enumerate(raw_funcs)]
        kernels: List[str] = []
        keys: List[str] = []
        seen = set()
        for i, f in enumerate(funcs):
            try:
                kname = T.func_kernel_name(f)
            except Exception as exc:
                raise TileProvenanceError(
                    "E_TILE_PROV_FUNC",
                    "functions[%d] func_kernel_name failed: %s" % (i, exc))
            if kname in seen:
                raise TileProvenanceError(
                    "E_TILE_PROV_DUP", "duplicate kernel name %r" % kname)
            seen.add(kname)
            kernels.append(kname)
            keys.append(T.canonical_func_key(f))
        info.update({
            "module_name": module_name,
            "functions": len(funcs),
            "kernels": kernels,
            "canonical_keys": keys,
        })
        efl_name = T.elf_name_for_funcs(funcs)
        if efl_name != base:
            raise TileProvenanceError(
                "E_TILE_PROV_NAME",
                "ELF name mismatch: builder %r vs file %r" % (efl_name, base))
        try:
            rebuilt = T.elf_bytes_for_funcs(funcs, module_name=module_name)
        except Exception as exc:
            raise TileProvenanceError(
                "E_TILE_PROV_REPLAY", "builder replay raised: %s" % exc)
        if rebuilt != data:
            raise TileProvenanceError(
                "E_TILE_PROV_REPLAY",
                "ELF bytes differ from builder replay (%d vs %d bytes; "
                "recipe functions must be in builder emission order)"
                % (len(rebuilt), len(data)))
        info.update({
            "ok": True,
            "module_sha256": _sha256_bytes(rebuilt),
            "replay_bytes": len(rebuilt),
        })
        return info
    except TileProvenanceError as exc:
        if strict:
            raise
        info.update({"ok": False, "errors": [{"code": exc.code,
                                               "message": exc.message}]})
        return info


__all__ = [
    "RECIPE_FORMAT", "RECIPE_SUFFIX", "TILE_ELF_MODULE_NAME",
    "TileProvenanceError", "recipe_path_for_elf", "build_tile_recipe",
    "write_tile_recipe_for_compiled", "tile_elf_provenance",
]
