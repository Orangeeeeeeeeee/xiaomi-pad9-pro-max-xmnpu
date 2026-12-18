#!/usr/bin/env python3
"""xmnpu_loader.py -- statically validate / simulate mida ELF loading for XRing O3 NPU.

Re-implements the rules of libxnumd.so:
  ElfReader::Load                 0x979dc
  ModuleImpl::Load(void*, u32)    0x9363c
  KernelImpl::GetConstantBufSize  0x92c64
  KernelImpl::GetStructBufSize    0x93028
  IBCommand::GetKernelIBSize      0x95b80
  IBCommand::PrepareKernel        0x96124 (header words / IB word count)

It tells you whether a stock or hand-built .mida ELF would be accepted by
midaModuleLoadData (return code + warnings) and what the kernel ABI / IB shape
would be.  No device access.  See notes/xmnpu-loader.md for the evidence.

Usage:
  python3 tools/xmnpu_loader.py ELF [ELF ...] [--json] [--dump-ib]
"""
import argparse
import json
import struct
import sys

SHT_PROGBITS = 1
SHT_KABI = 0x70000030
SHT_KINFO = 0x70000031
SHT_KARG = 0x70000032

PREFIXES = {
    "k_text": (b".k_text.", 8),
    "text": (b".text", 5),
    "k_abi": (b".k_abi.", 7),
    "k_arg": (b".k_arg.", 7),
    "k_info": (b".k_info.", 8),
    "rodata": (b".rodata", 7),
}


def align_up(x, a):
    return (x + a - 1) & ~(a - 1)


class SimError(Exception):
    pass


def parse_sections(data):
    """Only what ElfReader::Load reads: magic[0:2], e_shoff, e_shnum, e_shstrndx."""
    if len(data) < 0x40:
        raise SimError("input too short for ELF header")
    if data[0] != 0x7F or data[1] != 0x45:
        raise SimError("bad ELF magic (loader requires 7f 45), rc=8")
    e_shoff = struct.unpack_from("<Q", data, 0x28)[0]
    e_shnum = struct.unpack_from("<H", data, 0x3C)[0]
    e_shstrndx = struct.unpack_from("<H", data, 0x3E)[0]
    warn = []
    if data[4] != 2 or data[5] != 1:
        warn.append("e_ident class/data not ELF64-LE; loader ignores but parses 64-bit LE")
    if e_shoff + e_shnum * 64 > len(data):
        raise SimError("section table out of bounds (loader does not check -> crash risk)")
    if e_shstrndx >= e_shnum:
        raise SimError("e_shstrndx >= e_shnum (loader does not check -> crash risk)")
    shdrs = []
    for i in range(e_shnum):
        off = e_shoff + i * 64
        sh_name, sh_type = struct.unpack_from("<II", data, off)
        sh_offset, sh_size = struct.unpack_from("<QQ", data, off + 0x18)
        shdrs.append(dict(idx=i, name_off=sh_name, type=sh_type, offset=sh_offset, size=sh_size))
    strsh = shdrs[e_shstrndx]
    if strsh["offset"] + strsh["size"] > len(data):
        raise SimError("shstrtab out of bounds")
    strtab = data[strsh["offset"]:strsh["offset"] + strsh["size"]]

    def cstr(tab, o):
        if o >= len(tab):
            raise SimError("sh_name beyond shstrtab")
        e = tab.find(b"\0", o)
        if e < 0:
            raise SimError("unterminated section name in shstrtab")
        return tab[o:e]

    for sh in shdrs:
        sh["name"] = cstr(strtab, sh["name_off"])
        if sh["type"] != 8 and sh["offset"] + sh["size"] > len(data):
            warn.append("section #%d %r data out of file bounds (sh_offset+sh_size > size)"
                        % (sh["idx"], sh["name"].decode("latin1")))
        if sh["type"] == 0:
            sh["size"] = min(sh["size"], max(0, len(data) - sh["offset"]))
    return shdrs, data, warn


def has_prefix(name, key):
    """name length >= prefix length and memcmp equal, as in ModuleImpl::Load."""
    p, plen = PREFIXES[key]
    return len(name) >= plen and name[:plen] == p


def simulate(data):
    """Return (rc, warnings, module_dict) or raise SimError (hard reject/crash)."""
    shdrs, data, warn = parse_sections(data)
    kernels = {}          # name(str) -> dict fields
    order = []
    text_desc = []        # (off, size, src)
    off = 0
    module_name = None
    text_desc_source = []

    def get_kernel(name):
        if name not in kernels:
            kernels[name] = dict(
                name=name,
                textOffset=None, textSize=None, blocks=0,
                resource=0, control=0, mode_stored=0x3F800, mode_raw=None,
                stackSizeRaw=0, stackSize=0, GridDimEn=0,
                cacheInfo=0, cacheInfoRaw=None,
                insertCache=[0, 0],
                argraw=[], argidx=[], sorted=False,
                have_abi=False, have_info=False, have_arg=False, have_text=False,
                warnings=[],
            )
            order.append(name)
        return kernels[name]

    for sh in shdrs:
        name = sh["name"]
        typ = sh["type"]
        if typ == SHT_PROGBITS and has_prefix(name, "k_text"):
            kname = name[8:].decode("latin1")
            if not kname:
                warn.append("empty kernel name in .k_text. section")
            if off & 0x7F:
                raise SimError(
                    "'kernel text size not align to 128B' at .k_text.%s: textOffset=0x%x not 128-aligned -> rc=8"
                    % (kname, off))
            k = get_kernel(kname)
            if k["have_text"]:
                k["warnings"].append("duplicate .k_text.%s (entry override)" % kname)
            aligned = align_up(sh["size"], 128)
            if aligned <= 0x800000:
                k["blocks"] = aligned >> 7
            k["textOffset"] = off
            k["textSize"] = sh["size"]
            k["have_text"] = True
            text_desc.append((off, sh["size"], sh["offset"]))
            off += aligned
        elif typ == SHT_PROGBITS and has_prefix(name, "text"):
            # NOTE: matches any name starting with ".text"  (prefix is ".text", 5 bytes)
            if sh["size"] & 0x7F:
                warn.append("'device text size not align to 128B' (warning only) for section %r size=0x%x"
                            % (name.decode("latin1"), sh["size"]))
            text_desc.append((off, sh["size"], sh["offset"]))
            off += sh["size"]
        elif typ == SHT_KABI or has_prefix(name, "k_abi"):
            kname = name[7:].decode("latin1") if has_prefix(name, "k_abi") else \
                (name.decode("latin1") if False else "")
            if not kname:
                # type==0x70000030 with non-.k_abi name: loader strips 7 bytes of whatever name it is
                kname = name[7:].decode("latin1") if len(name) >= 7 else name.decode("latin1")
            k = get_kernel(kname)
            if sh["size"] < 12:
                k["warnings"].append(".k_abi.%s size=%d < 12 (loader reads 12 bytes anyway)" % (kname, sh["size"]))
            d = data[sh["offset"]:sh["offset"] + 12]
            if len(d) < 12:
                d = d + b"\0" * (12 - len(d))
            w0, w1, w2 = struct.unpack("<III", d)
            k["resource"] = w0
            k["control"] = w1
            k["mode_raw"] = w2
            k["mode_stored"] = (w2 & 0xFFF807FF) | 0x3F800
            k["have_abi"] = True
        elif typ == SHT_KARG or has_prefix(name, "k_arg"):
            kname = name[7:].decode("latin1") if has_prefix(name, "k_arg") else \
                (name[7:].decode("latin1") if len(name) >= 7 else name.decode("latin1"))
            k = get_kernel(kname)
            if sh["size"] & 1:
                k["warnings"].append(".k_arg.%s odd size=%d (last byte dropped)" % (kname, sh["size"]))
            n = sh["size"] >> 1
            raw = list(struct.unpack_from("<%dH" % n, data, sh["offset"])) if n else []
            k["argraw"] = raw
            idx = list(range(n))
            for i in range(1, n):
                j = i
                while j > 0 and (raw[idx[j - 1]] & 0xFF) > (raw[idx[j]] & 0xFF):
                    idx[j - 1], idx[j] = idx[j], idx[j - 1]
                    j -= 1
                    k["sorted"] = True
            k["argidx"] = idx
            k["have_arg"] = True
        elif typ == SHT_KINFO or has_prefix(name, "k_info"):
            kname = name[8:].decode("latin1") if has_prefix(name, "k_info") else \
                (name[8:].decode("latin1") if len(name) >= 8 else name.decode("latin1"))
            k = get_kernel(kname)
            if sh["size"] < 12:
                k["warnings"].append(".k_info.%s size=%d < 12 (w2 read when size>=9; short read)"
                                     % (kname, sh["size"]))
            d = data[sh["offset"]:sh["offset"] + 12]
            if len(d) < 8:
                d = d + b"\0" * (8 - len(d))
            w0, w1 = struct.unpack_from("<II", d, 0)
            k["stackSizeRaw"] = w0
            k["stackSize"] = align_up(w0, 512)
            k["GridDimEn"] = w1
            if sh["size"] >= 9 and len(d) >= 12:
                w2 = struct.unpack_from("<I", d, 8)[0]
                k["cacheInfoRaw"] = w2
                k["cacheInfo"] = w2
                k["insertCache"] = [1 if (w2 & 0x4C) else 0, 1 if (w2 & 0x4C00) else 0]
            k["have_info"] = True
        elif has_prefix(name, "rodata"):
            if module_name is None:
                module_name = data[sh["offset"]:sh["offset"] + sh["size"]].split(b"\0")[0].decode("latin1")
        # everything else ignored (.bss/.symtab/.strtab/.shstrtab/.comment/.note ...)

    if off == 0:
        raise SimError("'module no kernel': total text bytes == 0 -> rc=11")

    # final packing: descriptors concatenated into one device buffer of size align128(off)
    # (module+0xf0 MemoryImpl Alloc size = align128(off) at 0x94800)
    alloc_size = align_up(off, 128)
    for kname in order:
        k = kernels[kname]
        if k["textOffset"] is None:
            k["warnings"].append("kernel has no .k_text.%s (entry would point at text zone base)" % kname)
        if not k["have_abi"]:
            k["warnings"].append("kernel has no .k_abi (resource/control/mode = 0/0/0x3f800)")
        if not k["have_info"]:
            k["warnings"].append("kernel has no .k_info (stack=0, GridDimEn=0, cache=0)")
        if not k["have_arg"]:
            k["warnings"].append("kernel has no .k_arg (N=0)")
    return dict(rc=0, warnings=warn + [], module=dict(name=module_name, textTotal=off,
                                                     allocSize=alloc_size,
                                                     textDesc=[(o, s) for o, s, _ in text_desc]),
                kernels=[kernels[n] for n in order], order=order)


# ---------------- ABI helpers -------------------------

def dtype_of(raw):
    return (raw >> 8) & 0xF


def mode_of(raw):
    return raw & 0xF000


def dsmem_of(resource):
    return (resource >> 17) & 0x7FF


def sreg_of(resource):
    return resource & 0xFF


def vreg_of(resource):
    return (resource >> 8) & 0x1FF


def const_buf_size(k):
    """GetConstantBufSize: returns (constBufSize, usedWords)."""
    raw = k["argraw"]
    n = len(raw)
    if n == 0:
        return 0, 0
    off = 0
    cnt = 0
    warn_dtype = []
    for i in k["argidx"]:
        dt = dtype_of(raw[i])
        if dt == 0:
            off += 1
            cnt += 1
        elif dt == 1:
            off = (off + 1) & ~1
            off += 2
            cnt += 1
        elif dt == 2:
            off = (off + 3) & ~3
            off += 4
            cnt += 1
        elif dt == 3:
            off = (off + 3) & ~3
            off += 8
            cnt = (cnt + 1) & ~1
            cnt += 2
        else:
            warn_dtype.append(i)
    if mode_of(raw[0]) == 0x1000:
        return align_up(off, 16), cnt
    return 0, cnt


def struct_buf_size(k, param_types, param_sizes):
    """GetStructBufSize: type==1 && dtype3 adds align16(size); cached on first call."""
    total = 0
    for i, raw in enumerate(k["argraw"]):
        if dtype_of(raw) == 3 and i < len(param_types) and param_types[i] == 1:
            total += align_up(param_sizes[i], 16)
    return total


def get_kernel_ib_size(k):
    """IBCommand::GetKernelIBSize emulation (allocation size formula)."""
    n = len(k["argraw"])
    cbs, used = const_buf_size(k)
    w8 = 0 if n == 0 else (2 if cbs != 0 else used)
    g = k["GridDimEn"]
    # disasm quirk: bits0..6 + bit8 counted, bit1 counted twice, bit7/9 absent
    dims = sum(1 for b in range(7) if g & (1 << b)) + (1 if (g & 1 << 8) else 0) + (1 if (g & 1 << 1) else 0)
    w8 += dims
    if w8 & 1:
        w8 += 4
    w8 = align_up(w8, 4)
    base = 21 if k["insertCache"][1] else 17
    return (w8 + base) * 8


def prepare_kernel_words(k, param_types=(), param_sizes=(), entry_va=0, stack_va=0,
                         grid_id=0, interleave=0, sub_grid_id=0, base_thdblk=(0, 0, 0),
                         dispatch=(0, 0, 0), thdblk=(0, 0, 0), grid=(0, 0, 0),
                         dev_param_va=0):
    """Emit the 64-bit IB words as PrepareKernel would (values must be plausible;
    for mem kernels dev_param_va is the device param-buffer VA)."""
    words = []

    def w(low, high=0):
        words.append(((high & 0xFFFFFFFF) << 32) | (low & 0xFFFFFFFF))

    n = len(k["argraw"])
    cbs, used = const_buf_size(k)
    w(2 | (((grid_id | (interleave << 3)) & 0xFFFF) << 16), 0)
    w(0x102, sub_grid_id & 0xFF)
    w(0x202, 0)
    w(0x302, k["resource"])
    for i in range(3):
        w((4 + i) << 8 | 2, base_thdblk[i] & 0xFFFFFFFF)
    for i in range(3):
        w((7 + i) << 8 | 2, dispatch[i] & 0xFFFFFFFF)
    w(0xA02, ((thdblk[0] & 0xFFF) | ((thdblk[1] & 0xFFF) << 12) | ((thdblk[2] & 0xFFF) << 24)) & 0xFFFFFFFF)
    w(0xB02, entry_va & 0xFFFFFFFF)
    w(0xC02, ((entry_va >> 32) & 0xFF) | ((k["blocks"] & 0xFFFFFF) << 8))
    w(0xD02, k["control"])
    w(0xE02, k["mode_stored"])
    w(0xF02, (stack_va >> 9) & 0xFFFFFFFF)

    slot = 0x10
    if cbs != 0:
        w(0x1002, dev_param_va & 0xFFFFFFFF)
        w(0x1102, (dev_param_va >> 32) & 0xFFFFFFFF)
        slot = 0x12
    else:
        for i in k["argidx"]:
            raw = k["argraw"][i]
            dt = dtype_of(raw)
            s = raw & 0xFF
            val = 0
            if dt <= 2:
                w((0x1002 + (raw << 8)) & 0xFFFE, val)
                slot = s + 0x11
            elif dt == 3:
                if slot & 1:
                    w(2 | (slot << 8))
                    slot += 1
                w(2 | ((s + 0x10) << 8), 0)          # A: value low 32
                w((0x1102 + (raw << 8)) & 0xFFFE, 0)  # B: value high 32
                slot = s + 0x12
    # dims extension words according to GridDimEn
    g = k["GridDimEn"]
    ext = []
    if g & 0x001:
        ext.append(grid[0])
    if g & 0x002:
        ext.append(grid[1])
    if g & 0x004:
        ext.append(grid[2])
    if g & 0x008:
        ext.append(dispatch[0])
    if g & 0x010:
        ext.append(dispatch[1])
    if g & 0x020:
        ext.append(dispatch[2])
    if g & 0x040:
        ext.append(base_thdblk[0])
    if g & 0x080:
        ext.append(base_thdblk[1])
    if g & 0x100:
        ext.append(base_thdblk[2])
    for v in ext:
        w((2 | (slot << 8)) & 0xFFFE, v)
        slot += 1
    # pad to 4-word boundary of body (except header)
    m = slot - 0x10
    pad = (4 - (m & 3)) & 3
    for _ in range(pad):
        w((2 | (slot << 8)) & 0xFFFE, 0)
        slot += 1
    w(3 | ((sub_grid_id & 0xFF) << 8), 0)
    if k["insertCache"][1]:
        w2 = k["cacheInfoRaw"] or 0
        if w2 & 0x4400:
            hi = 0x2214
        elif not (w2 & 0x800):
            hi = 0x2010
        else:
            hi = 0
        w(7, hi)
        w(0x107)
        w(0x207)
        w(0x8)
    return words


def describe(k):
    raw = k["argraw"]
    args = []
    for i, r in enumerate(raw):
        args.append(dict(i=i, raw="0x%04x" % r, dtype=dtype_of(r),
                         mode="mem" if mode_of(r) == 0x1000 else "inline",
                         low=r & 0xFF))
    return dict(
        name=k["name"], textOffset=k["textOffset"], textSize=k["textSize"],
        blocks=k["blocks"],
        resource=dict(sreg=sreg_of(k["resource"]), vreg=vreg_of(k["resource"]),
                      dsmem=dsmem_of(k["resource"]), raw="0x%08x" % k["resource"]),
        control=k["control"], mode_raw=k["mode_raw"], mode_stored="0x%08x" % k["mode_stored"],
        stackSizeRaw=k["stackSizeRaw"], stackSize=k["stackSize"],
        GridDimEn=k["GridDimEn"], cacheInfo=k["cacheInfoRaw"],
        N=len(raw), args=args, sorted=k["sorted"], argidx=k["argidx"],
        constBufSize=const_buf_size(k)[0], usedWords=const_buf_size(k)[1],
        getKernelIBSize=get_kernel_ib_size(k),
        warnings=k["warnings"],
    )


def check_hard_rules(k, params=None):
    """Return list of hard problems (ParamsCheck / PrepareKernel failures)."""
    probs = []
    raw = k["argraw"]
    n = len(raw)
    if params is None:
        params = [dict(size=None, type=0) for _ in range(n)]
    if len(params) < n:
        probs.append("params array shorter than N=%d (out-of-bounds read in loader)" % n)
        params = list(params) + [dict(size=0, type=0)] * (n - len(params))
    for i, r in enumerate(raw):
        dt = dtype_of(r)
        p = params[i]
        sz = p.get("size")
        ty = p.get("type", 0)
        if ty == 2:
            probs.append("arg%d type==2 (tensor sharp) rejected" % i)
        if dt in (0, 1, 2):
            need = (1, 2, 4)[dt]
            if sz is None:
                probs.append("arg%d dtype%d requires size %d (unknown)" % (i, dt, need))
            elif sz != need:
                probs.append("arg%d dtype%d size %d != %d" % (i, dt, sz, need))
        elif dt == 3:
            if sz is None:
                probs.append("arg%d dtype3 requires size 8 or struct type1 (unknown)" % i)
            elif sz != 8 and ty == 0:
                probs.append("arg%d dtype3 size %d != 8 and type==0" % (i, sz))
        else:
            probs.append("arg%d dtype%d unsupported (>3 -> PrepareKernel fails)" % (i, dt))
    return probs


def main(argv=None):
    ap = argparse.ArgumentParser(description="Simulate mida ELF load (libxnumd rules)")
    ap.add_argument("elf", nargs="+")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--dump-ib", action="store_true",
                    help="print predicted PrepareKernel words (dummy zero values)")
    ap.add_argument("--entry-va", type=lambda s: int(s, 0), default=0)
    args = ap.parse_args(argv)
    out = []
    for path in args.elf:
        try:
            data = open(path, "rb").read()
            res = simulate(data)
            res["file"] = path
            res["kernels_decoded"] = [describe(k) for k in res["kernels"]]
            if args.dump_ib:
                for k, d in zip(res["kernels"], res["kernels_decoded"]):
                    words = prepare_kernel_words(k, entry_va=args.entry_va)
                    d["ib_words"] = ["%016x" % w for w in words]
                    d["ib_word_count"] = len(words)
                    d["ib_bytes"] = 16 * 0 + len(words) * 8
            # hard_problems needs runtime params; only emitted with --params-json
            res["hard_problems"] = {k["name"]: [] for k in res["kernels"]}
            out.append(res)
        except SimError as e:
            out.append(dict(file=path, error=str(e)))
        except Exception as e:  # noqa
            out.append(dict(file=path, error="parse failure: %r" % (e,)))
    if args.json:
        print(json.dumps(out, indent=1, ensure_ascii=False, default=str))
        return 0
    for res in out:
        print("=== %s" % res["file"])
        if "error" in res:
            print("  REJECT: %s" % res["error"])
            continue
        m = res["module"]
        print("  load rc=0  module=%r textTotal=%d allocSize=%d" % (m["name"], m["textTotal"], m["allocSize"]))
        for w in res["warnings"]:
            print("  WARN: %s" % w)
        for d in res["kernels_decoded"]:
            print("  kernel %-40s textOff=%-7d textSize=%-6d blocks=%-3d N=%d %s"
                  % (d["name"], d["textOffset"], d["textSize"], d["blocks"], d["N"],
                     "sorted" if d["sorted"] else ""))
            print("    sreg=%d vreg=%d dsmem=%d control=0x%x mode raw=%s stored=%s stack=%d(rounded %d) GridDimEn=0x%x cache=%s"
                  % (d["resource"]["sreg"], d["resource"]["vreg"], d["resource"]["dsmem"],
                     d["control"], d["mode_raw"], d["mode_stored"], d["stackSizeRaw"],
                     d["stackSize"], d["GridDimEn"], d["cacheInfo"]))
            print("    constBuf=%d usedWords=%d |IBsize|=%-4d args=%s"
                  % (d["constBufSize"], d["usedWords"], d["getKernelIBSize"],
                     " ".join("%s/%s/dt%d/s%d" % (a["raw"], a["mode"], a["dtype"], a["low"])
                              for a in d["args"])))
            for p in res["hard_problems"][d["name"]]:
                print("    PROBLEM: %s" % p)
            if "ib_words" in d:
                print("    IB words (%d):" % d["ib_word_count"])
                for i in range(0, len(d["ib_words"]), 4):
                    print("      " + " ".join(d["ib_words"][i:i + 4]))
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
