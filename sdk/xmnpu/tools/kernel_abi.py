#!/usr/bin/env python3
"""
kernel_abi.py -- Decode the kernel ABI metadata embedded in XRing O3 NPU kernel ELFs.

Background (reverse engineered from libxnumd.so, all VAs are file/VM offsets of
artifacts/mac/npu/libxnumd.so):

  npu::umd::ModuleImpl::Load        @0x9363c   parses ELF, fills KernelImpl
  npu::umd::KernelImpl::ctor        @0x92804?  (PrintInfo is 0x92804)
  npu::umd::KernelImpl::PrintInfo   @0x92804   prints every field below
  npu::umd::KernelImpl::ParamsCheck @0x92db4   compares midaKernelParams.size with
                                               the per-arg size derived from .k_arg
  npu::umd::IBCommand::PrepareKernel@0x96124   emits IB words from .k_arg entries

Section types in the ELF (sh_type):
  0x70000030  .k_abi.<kernel>   12 bytes = u32[3]
  0x70000031  .k_info.<kernel>  12 bytes = u32[3]   (may be shorter: only word0/1 used,
                                                     word2 only read when size >= 9)
  0x70000032  .k_arg.<kernel>   2 bytes * nparams  = u16[nparams]
  SHT_PROGBITS .k_text.<kernel> = kernel machine code
  `.text` is the module-level thunk table, `.bss` is DSMEM (local memory).

.k_abi (KernelImpl offsets):
  word0 -> +0x3c  KernelResource : sreg = bits[0:7], vreg = bits[8:16],
                                    dsmem = bits[17:27]   (all in words/entries)
  word1 -> +0x44  KernelControl  : 9 fields, see decode_control()
  word2 -> +0x40  KernelMode     : 4 fields,  see decode_mode()
  (verified at ModuleImpl::Load 0x93ec4..0x93eec: ldr w10,[x8]; str w10,[x9,#0x3c];
   ldr w10,[x8,#8]; ldr w8,[x8,#4]; stp w10,w8,[x9,#0x40] -> word1=+0x44, word2=+0x40)

.k_info (KernelImpl offsets):
  word0 -> +0x54  StackSize      : rounded up to a multiple of 0x200 by Load
  word1 -> +0x48  GridDimEn bits : bits 0..2 GridDimEn[3]
                                   bits 3..5 DispatchDimEn[3]
                                   bits 6..8 BaseThdblkIdEn[3]
                                   bit 9     PrintBufEn
  word2 -> +0x4c  KernelCacheInfo: bit 0 tma_ld_en, bit 1 tma_st_en,
                                   bits 2..9 load cache flags (ldkp_*),
                                   bits 10..16 store cache flags (stkp_*)
                                   (+0x50 InsertCache[0] = word2 & 0x4c != 0,
                                    +0x51 InsertCache[1] = word2 & 0x4c00 != 0)

.k_arg (per-argument u16):
  byte0 = bits[0:8]    slot/index. For mode 0 (inline) kernels this is the
                       register/slot number the runtime uses to place the IB
                       immediate word (word low byte = 0x1002 | byte0<<8 |
                       datatype<<16; 8-byte args also use byte0+0x10/+0x12).
                       For mode 1 all byte0 == 0 (stable declaration order).
  nibble1 = bits[8:12] datatype: 0=1B, 1=2B, 2=4B, 3=8B (size = 1<<dt)
  nibble2 = bits[12:16] mode: 0 = inline in IB parameter stream ("value")
                              1 = packed into contiguous param memory ("mem",
                                  alignment = size; structs with type==1 are
                                  copied to a separate struct area and the
                                  param holds the offset)
  Verified in IBCommand::PrepareKernel: `tst w27,#0xf000; cmp != 0x1000`
  and ParamsCheck: expected size = 1 << ((arg>>8)&3).

A parameter whose .k_arg u16 has nibble1 > 3 is not currently emitted correctly
and is flagged `?`.

Usage:
  python3 tools/kernel_abi.py ELF [ELF...]            human readable
  python3 tools/kernel_abi.py --all                    every kernel under artifacts/mac-analysis/kernels
  python3 tools/kernel_abi.py --json ELF               JSON
  python3 tools/kernel_abi.py --module-dir DIR ...
Also importable:  from kernel_abi import load_kernel, load_dir, decode_arg
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import struct
import sys

try:
    from elftools.elf.elffile import ELFFile
except Exception as exc:  # pragma: no cover
    raise SystemExit("pyelftools is required (pip install pyelftools): %s" % exc)

SHT_K_ABI = 0x70000030
SHT_K_INFO = 0x70000031
SHT_K_ARG = 0x70000032
EM_XRING = 288

DT_NAMES = {0: "u8", 1: "u16", 2: "u32", 3: "u64"}
MODE_NAMES = {0: "inline", 1: "mem"}


def _bits(v, lo, hi):
    return (v >> lo) & ((1 << (hi - lo)) - 1)


def decode_resource(w):
    return {
        "raw": w,
        "sreg": w & 0xFF,
        "vreg": (w >> 8) & 0x1FF,
        "dsmem": (w >> 17) & 0x7FF,
    }


def decode_control(w):
    fields = [w & 3, (w >> 2) & 0x7F]
    fields += [(w >> b) & 1 for b in range(9, 16)]
    return {
        "raw": w,
        "f0": fields[0],
        "f1": fields[1],
        "f2": fields[2],
        "f3": fields[3],
        "f4": fields[4],
        "f5": fields[5],
        "f6": fields[6],
        "f7": fields[7],
        "f8": fields[8],
        # semantic guesses (KernelControl likely encodes cache/atomic/attrs):
        "unk_04": fields[2],
        "unk_05": fields[3],
        "unk_06": fields[4],
        "unk_07": fields[5],
        "unk_08": fields[6],
        "unk_09": fields[7],
        "unk_10": fields[8],
    }


def decode_mode(w):
    return {
        "raw": w,
        "mode0": w & 7,          # 3 bits
        "mode1": (w >> 3) & 3,   # 2 bits
        "mode2": (w >> 5) & 0x3F,  # 6 bits
        "mode3": (w >> 11) & 0xFF,  # 8 bits
    }


def decode_grid_flags(w):
    return {
        "raw": w,
        "grid_dim_en": [(w >> 0) & 1, (w >> 1) & 1, (w >> 2) & 1],
        "dispatch_dim_en": [(w >> 3) & 1, (w >> 4) & 1, (w >> 5) & 1],
        "base_thdblk_id_en": [(w >> 6) & 1, (w >> 7) & 1, (w >> 8) & 1],
        "print_buf_en": (w >> 9) & 1,
        "reserved": w >> 10,
    }


def decode_cache(w):
    d = {
        "raw": w,
        "tma_ld_en": w & 1,
        "tma_st_en": (w >> 1) & 1,
    }
    load_names = ["ldkp_ca", "ldkp_cg", "ldkp_cv_slc", "ldkp_cv_ddr",
                  "ldkp_cs", "ldkp_lu", "ldkp_byp_slc", "ldkp_byp_ddr"]
    for i, n in enumerate(load_names):
        d[n] = (w >> (2 + i)) & 1
    store_names = ["stkp_wb", "stkp_cg", "stkp_wt_slc", "stkp_wt_ddr",
                   "stkp_cs", "stkp_byp_slc", "stkp_byp_ddr"]
    for i, n in enumerate(store_names):
        d[n] = (w >> (10 + i)) & 1
    d["insert_cache0"] = 1 if (w & 0x4C) else 0
    d["insert_cache1"] = 1 if (w & 0x4C00) else 0
    return d


def decode_arg(raw):
    dt = (raw >> 8) & 0xF
    mode = (raw >> 12) & 0xF
    size = (1 << dt) if dt <= 3 else None
    d = {
        "raw": raw,
        "slot": raw & 0xFF,
        "datatype": dt,
        "dtype": DT_NAMES.get(dt, "DT%d?" % dt),
        "mode": mode,
        "mode_name": MODE_NAMES.get(mode, "mode%d?" % mode),
        "size": size,
    }
    # Heuristic: inline args with slot 0x10.. are 8-byte pointer values split
    # over two IB immediates (byte0 and byte0+0x10 / +0x12) -- (see
    # PrepareKernel @0x966xx). mode 0 arg with dt==3 is usually a 64-bit pointer.
    if mode == 0 and dt == 3:
        d["hint"] = "ptr64"
    elif mode == 1 and dt == 3:
        d["hint"] = "u64mem"
    return d


def _sec_bytes(sec):
    try:
        return sec.data()
    except Exception:
        return b""


def load_kernel(elf_path, kernel=None):
    """Parse one kernel ELF/module and return module dict.

    If `kernel` is None all kernels found in the module are returned.
    """
    with open(elf_path, "rb") as f:
        ef = ELFFile(f)
        sections = list(ef.iter_sections())
        by_name = {s.name: s for s in sections}
        names = [s.name for s in sections]

        module_name = None
        for s in sections:
            if s.name == ".symtab":
                for sym in s.iter_symbols():
                    if sym.name.endswith(".mida"):
                        module_name = sym.name
                        break
        if module_name is None:
            # fall back: first k_text section naming
            for n in names:
                if n.startswith(".k_text."):
                    module_name = n[len(".k_text."):] + ".mida"
                    break

        # discover kernel names in section order
        korder = []
        for s in sections:
            for pre in (".k_abi.", ".k_text.", ".k_info.", ".k_arg."):
                if s.name.startswith(pre):
                    k = s.name[len(pre):]
                    if k not in korder:
                        korder.append(k)
                    break
        # also a kernel may be named only by k_arg / k_abi order; preserve
        out_kernels = []
        for k in korder:
            if kernel is not None and k != kernel:
                continue
            abi_sec = by_name.get(".k_abi." + k)
            info_sec = by_name.get(".k_info." + k)
            arg_sec = by_name.get(".k_arg." + k)
            text_sec = by_name.get(".k_text." + k)
            abi_raw = _sec_bytes(abi_sec) if abi_sec is not None else b""
            info_raw = _sec_bytes(info_sec) if info_sec is not None else b""
            arg_raw = _sec_bytes(arg_sec) if arg_sec is not None else b""
            words = list(struct.unpack("<%dI" % (len(abi_raw) // 4), abi_raw[:len(abi_raw) // 4 * 4]))
            iwords = list(struct.unpack("<%dI" % (len(info_raw) // 4), info_raw[:len(info_raw) // 4 * 4]))
            abi_w = (words + [0, 0, 0])[:3]
            info_w = (iwords + [0, 0, 0])[:3]
            nparams = len(arg_raw) // 2
            args = []
            for i in range(nparams):
                raw = arg_raw[2 * i] | (arg_raw[2 * i + 1] << 8)
                a = decode_arg(raw)
                a["index"] = i
                args.append(a)

            kd = {
                "name": k,
                "module": module_name,
                "elf": os.path.basename(elf_path),
                "section_sizes": {
                    "k_abi": len(abi_raw),
                    "k_info": len(info_raw),
                    "k_arg": len(arg_raw),
                    "k_text": text_sec["sh_size"] if text_sec is not None else None,
                },
                "k_abi_raw": [hex(x) for x in abi_w],
                "k_info_raw": [hex(x) for x in info_w],
                "resource": decode_resource(abi_w[0]),
                "control": decode_control(abi_w[1]),
                "mode": decode_mode(abi_w[2]),
                "stack_size_raw": info_w[0],
                "stack_size": (info_w[0] + 0x1FF) & ~0x1FF,
                "grid_flags": decode_grid_flags(info_w[1]),
                "cache": decode_cache(info_w[2]),
                "nparams": nparams,
                "params": args,
                "param_sizes": [a["size"] for a in args],
                "param_dtypes": [a["dtype"] for a in args],
                "param_modes": [a["mode_name"] for a in args],
                "bits_total": sum((a["size"] or 0) for a in args),
            }
            out_kernels.append(kd)

        # extra: bss size = DSMEM budget; .text size = module thunk table
        bss = by_name.get(".bss")
        module = {
            "path": elf_path,
            "module": module_name,
            "elf": os.path.basename(elf_path),
            "e_machine": ef.header["e_machine"],
            "e_type": ef.header["e_type"],
            "elf_class": ef.elfclass,
            "bss_size": bss["sh_size"] if bss is not None else 0,
            "text_size": by_name[".text"]["sh_size"] if ".text" in by_name else 0,
            "has_comment": ".comment" in by_name,
            "sections": names,
            "kernels": out_kernels,
        }
        return module


def load_dir(dirpath, kernel=None, pattern="elf*.elf"):
    mods = []
    for p in sorted(glob.glob(os.path.join(dirpath, pattern)),
                    key=lambda x: int(os.path.basename(x)[3:5])
                    if os.path.basename(x)[3:5].isdigit() else 0):
        mods.append(load_kernel(p, kernel=kernel))
    return mods


def summary_line(kd):
    """Compact one-line description: name, nparams, sizes string."""
    sizes = "".join({1: "b", 2: "h", 4: "w", 8: "q", None: "?"}[a["size"]]
                    for a in kd["params"])
    modes = "".join(str(a["mode"]) for a in kd["params"])
    return "%-52s n=%-3d %-36s %s" % (kd["name"], kd["nparams"], sizes, modes)


def print_module(mod, show_params=True):
    print("== %s  (%s, e_machine=%d, bss=0x%x)" % (
        mod["elf"], mod["module"], mod["e_machine"], mod["bss_size"]))
    for kd in mod["kernels"]:
        print("  [%s] nparams=%d  k_abi=%s k_info=%s stack=%d(0x%x) sizes=%s" % (
            kd["name"], kd["nparams"], kd["k_abi_raw"], kd["k_info_raw"],
            kd["stack_size_raw"], kd["stack_size"],
            ",".join((a["dtype"] for a in kd["params"]))))
        r = kd["resource"]
        print("      resource: sreg=%d vreg=%d dsmem=%d | control: f0=%d f1=%d bits=%s | mode: m0=%d m1=%d m2=%d m3=%d" % (
            r["sreg"], r["vreg"], r["dsmem"], kd["control"]["f0"], kd["control"]["f1"],
            "".join(str(kd["control"]["f%d" % i]) for i in range(2, 9)),
            kd["mode"]["mode0"], kd["mode"]["mode1"], kd["mode"]["mode2"], kd["mode"]["mode3"]))
        g = kd["grid_flags"]
        print("      grid: gridEn=%s dispEn=%s baseEn=%s printBuf=%d | cache: tma_ld=%d tma_st=%d %s" % (
            g["grid_dim_en"], g["dispatch_dim_en"], g["base_thdblk_id_en"], g["print_buf_en"],
            kd["cache"]["tma_ld_en"], kd["cache"]["tma_st_en"],
            " ".join("%s=%d" % (k, kd["cache"][k]) for k in (
                "ldkp_ca", "ldkp_cg", "ldkp_cv_slc", "ldkp_cv_ddr", "ldkp_cs",
                "ldkp_lu", "ldkp_byp_slc", "ldkp_byp_ddr", "stkp_wb", "stkp_cg",
                "stkp_wt_slc", "stkp_wt_ddr", "stkp_cs", "stkp_byp_slc", "stkp_byp_ddr"))))
        if show_params and kd["params"]:
            for a in kd["params"]:
                print("      arg%-3d raw=0x%04x slot=0x%02x dtype=%-3s size=%-4s mode=%s%s" % (
                    a["index"], a["raw"], a["slot"], a["dtype"], a["size"],
                    a["mode_name"], (" hint=" + a["hint"]) if "hint" in a else ""))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("elf", nargs="*", help="kernel ELF(s)")
    ap.add_argument("--kernel", help="only this kernel name inside the module")
    ap.add_argument("--json", action="store_true", help="emit JSON")
    ap.add_argument("--brief", action="store_true", help="one line per kernel")
    ap.add_argument("--all", action="store_true",
                    help="scan artifacts/mac-analysis/kernels")
    ap.add_argument("--dir", help="directory of kernel ELFs (default: repo kernels dir)")
    ap.add_argument("--module-dir", default=None,
                    help="alias for --dir (backward compatibility)")
    args = ap.parse_args(argv)
    here = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.dirname(here)
    kdir = args.module_dir or args.dir or os.path.join(repo, "artifacts/mac-analysis/kernels")
    mods = []
    if args.all or (not args.elf and args.dir) or (not args.elf and args.module_dir):
        mods = load_dir(kdir, kernel=args.kernel)
    else:
        for p in args.elf:
            mods.append(load_kernel(p, kernel=args.kernel))
    if args.json:
        print(json.dumps(mods, ensure_ascii=False, indent=1))
        return 0
    if args.brief:
        for m in mods:
            for kd in m["kernels"]:
                print("%-40s %s" % (m["module"], summary_line(kd)))
        return 0
    for m in mods:
        print_module(m, show_params=not args.brief)
    return 0


if __name__ == "__main__":
    sys.exit(main())
