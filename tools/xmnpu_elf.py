#!/usr/bin/env python3
"""xmnpu_elf.py -- parse and build .mida kernel ELFs for the XRing O3 (xmnpu) NPU.

The 65 kernel modules extracted from libxnnl.so are LLD 16.0.6 linked ELF64 LE
ET_EXEC files with e_machine=0x120 and the following custom layout:

  * phdrs: PHDR, LOAD R (headers), LOAD R|E (code: .text + .k_text.*),
    [LOAD RW NOBITS .bss when any kernel uses DSMEM], GNU_STACK
  * LOAD R   : off 0, vaddr 0x10000, size = 64 + 56*phnum
  * LOAD R|E : off = align128(hdrend) when .text is non-empty else hdrend;
               vaddr = 0x11000 + off.  .text (helper code, align 128 when
               non-empty) comes first, then .k_text.<kernel> sections aligned
               128 in symbol order.
  * .bss     : vaddr = align512(rx_end) + 0x1000 if rx_end not page aligned
               else align512(rx_end); size = sum(align512(dsmem_i));
               file off = align512(end of code in file). One LOCAL OBJECT
               symbol llvm.xmnpu.kernel.<name>.dsmem per DSMEM kernel, value =
               bss_vaddr + running offset.
  * metadata : per kernel .k_abi.<name> (SHT 0x70000030, 12B),
               .k_info.<name> (SHT 0x70000031, 12B),
               .k_arg.<name> (SHT 0x70000032, 2B/param), non-alloc,
               contiguous starting at the .bss file offset.
  * .comment ("Linker: LLD 16.0.6\\0"), .symtab, .shstrtab, .strtab, shdrs.

For all 64 non-empty modules parse()+build() reproduces the original bytes
exactly (checked).  The builder can therefore be used to repack patched kernel
code or brand-new kernels.
"""
import argparse
import json
import os
import struct
import sys
from dataclasses import dataclass, field
from typing import List, Optional

EM_XRING = 0x120
SHT_KABI = 0x70000030
SHT_KINFO = 0x70000031
SHT_KARG = 0x70000032
PT_PHDR, PT_LOAD, PT_GNU_STACK = 6, 1, 0x6474E551
PF_X, PF_W, PF_R = 1, 2, 4
SHF_WRITE, SHF_ALLOC, SHF_EXECINSTR, SHF_MERGE, SHF_STRINGS = 1, 2, 4, 0x10, 0x20
SHT_PROGBITS, SHT_SYMTAB, SHT_NOBITS, SHT_STRTAB = 1, 2, 8, 3


def align_up(x: int, a: int) -> int:
    return (x + a - 1) & ~(a - 1) if a > 1 else x


@dataclass
class Kernel:
    name: str
    text: bytes
    abi: bytes = b"\0" * 12
    info: bytes = b"\0" * 12
    arg: bytes = b""
    dsmem: int = 0          # bytes, from the .dsmem symbol
    text_va: int = 0
    dsmem_va: int = 0


@dataclass
class Sym:
    name: str
    info: int               # st_info (bind<<4 | type)
    other: int
    kind: str               # 'undef' | 'abs' | 'text' | 'ktext:<name>' | 'bss'
    value: int
    size: int


@dataclass
class MidaElf:
    module_name: str = "kernel.mida"
    kernels: List[Kernel] = field(default_factory=list)
    text: bytes = b""                    # .text helper code
    text_align: int = 4
    syms: List[Sym] = field(default_factory=list)  # full symbol table order (incl null/FILE)
    comment: bytes = b"Linker: LLD 16.0.6\0"
    bss_orig_size: int = 0

    # ------------------------------------------------------------------ parse
    @classmethod
    def parse(cls, data: bytes) -> "MidaElf":
        if data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
            raise ValueError("not ELF64 LE")
        (e_type, e_machine, e_version, e_entry, e_phoff, e_shoff, e_flags,
         e_ehsize, e_phentsize, e_phnum, e_shentsize, e_shnum,
         e_shstrndx) = struct.unpack_from("<HHIQQQIHHHHHH", data, 16)
        if e_machine != EM_XRING:
            raise ValueError("e_machine=0x%x (expected 0x%x)" % (e_machine, EM_XRING))
        shdrs = []
        secdata = []
        for i in range(e_shnum):
            sh = struct.unpack_from("<IIQQQQIIQQ", data, e_shoff + i * e_shentsize)
            shdrs.append(sh)
            typ, off, size = sh[1], sh[4], sh[5]
            secdata.append(b"" if typ == SHT_NOBITS else data[off:off + size])
        shstr = secdata[e_shstrndx]

        def sname(off):
            end = shstr.find(b"\0", off)
            return shstr[off:end].decode()

        names = [sname(sh[0]) for sh in shdrs]
        mod = cls()
        # kernel sections in address order
        kents = []
        for i, nm in enumerate(names):
            if nm.startswith(".k_text."):
                kents.append((shdrs[i][3], i, nm[len(".k_text."):]))
        kents.sort()
        bss_idx = names.index(".bss") if ".bss" in names else -1
        text_idx = names.index(".text") if ".text" in names else -1
        if text_idx >= 0:
            mod.text = secdata[text_idx]
            mod.text_align = shdrs[text_idx][8]
        if bss_idx >= 0:
            mod.bss_orig_size = shdrs[bss_idx][5]
        kname_by_idx = {i: kn for _, i, kn in kents}
        for _, i, kn in kents:
            sh = shdrs[i]
            k = Kernel(name=kn, text=secdata[i], text_va=sh[3])
            j = names.index(".k_abi." + kn) if ".k_abi." + kn in names else -1
            if j >= 0:
                k.abi = secdata[j]
            j = names.index(".k_info." + kn) if ".k_info." + kn in names else -1
            if j >= 0:
                k.info = secdata[j]
            j = names.index(".k_arg." + kn) if ".k_arg." + kn in names else -1
            if j >= 0:
                k.arg = secdata[j]
            mod.kernels.append(k)
        # comment
        if ".comment" in names:
            mod.comment = secdata[names.index(".comment")]
        # symbols
        if ".symtab" in names:
            si = names.index(".symtab")
            sh = shdrs[si]
            off, size, entsize, link = sh[4], sh[5], sh[9], sh[6]
            strtab = secdata[link]
            for k in range(size // entsize):
                st_name, st_info, st_other, st_shndx, st_value, st_size = \
                    struct.unpack_from("<IBBHQQ", data, off + k * entsize)
                end = strtab.find(b"\0", st_name)
                nm = strtab[st_name:end].decode() if st_name else ""
                if (st_info & 0xf) == 4 and nm:
                    mod.module_name = nm
                if st_shndx == 0:
                    kind = "undef"
                elif st_shndx == 0xfff1:
                    kind = "abs"
                elif st_shndx == text_idx:
                    kind = "text"
                elif st_shndx == bss_idx:
                    kind = "bss"
                elif st_shndx in kname_by_idx:
                    kind = "ktext:" + kname_by_idx[st_shndx]
                else:
                    raise ValueError("unknown shndx %d for symbol %s" % (st_shndx, nm))
                mod.syms.append(Sym(nm, st_info, st_other, kind, st_value, st_size))
        # attach dsmem sizes/values from symbols
        for s in mod.syms:
            if s.kind == "bss":
                for k in mod.kernels:
                    if s.name == "llvm.xmnpu.kernel.%s.dsmem" % k.name:
                        k.dsmem = s.size
                        k.dsmem_va = s.value
        return mod

    @classmethod
    def load(cls, path: str) -> "MidaElf":
        with open(path, "rb") as f:
            return cls.parse(f.read())

    # ------------------------------------------------------------------ build
    def _layout(self):
        kernels = self.kernels
        if not kernels:
            raise ValueError("no kernels")
        has_bss = any(k.dsmem > 0 for k in kernels) or any(s.kind == "bss" for s in self.syms)
        phnum = 5 if has_bss else 4
        hdrend = 64 + 56 * phnum
        if self.text:
            rx_off = align_up(hdrend, max(128, self.text_align))
            rx_va = 0x11000 + rx_off
            valign = max(128, self.text_align)
        else:
            rx_off = hdrend
            rx_va = 0x11000 + hdrend
            valign = max(4, self.text_align)
        if len(self.text) % 8:
            raise ValueError(".text size not multiple of 8")
        cur_va = align_up(rx_va + len(self.text), 128)
        for k in kernels:
            k.text_va = cur_va
            if len(k.text) % 8:
                raise ValueError("%s text size %d not multiple of 8" % (k.name, len(k.text)))
            cur_va = align_up(cur_va + len(k.text), 128)
        rx_end = kernels[-1].text_va + len(kernels[-1].text)
        code_file_end = rx_off + (rx_end - rx_va)
        if has_bss:
            bss_off = align_up(code_file_end, 512)
            meta_off = bss_off
            bss_va = align_up(rx_end, 512)
            if (rx_end & 0xfff) != 0:
                bss_va += 0x1000
            have_parsed = all((k.dsmem == 0) or (k.dsmem_va >= bss_va) for k in kernels) and \
                all(s.value >= bss_va for s in self.syms if s.kind == "bss")
            if have_parsed:
                bss_size = self.bss_orig_size if self.bss_orig_size else max(
                    [s.value + s.size for s in self.syms if s.kind == "bss"] or [bss_va]) - bss_va
            else:
                cur = bss_va
                end = bss_va
                for k in kernels:
                    if k.dsmem > 0:
                        k.dsmem_va = cur
                        end = cur + k.dsmem
                        cur = align_up(cur + k.dsmem, 512)
                for s in self.syms:
                    if s.kind == "bss":
                        for k in kernels:
                            if s.name == "llvm.xmnpu.kernel.%s.dsmem" % k.name:
                                s.value = k.dsmem_va
                bss_size = end - bss_va
            if bss_size == 0:
                # bss symbols without kernel dsmem
                for s in self.syms:
                    if s.kind == "bss":
                        bss_size = max(bss_size, s.value - bss_va + s.size)
                bss_size = align_up(bss_size, 512)
            # recompute dsmem symbol values from kernels
            for s in self.syms:
                if s.kind == "bss":
                    for k in kernels:
                        if s.name == "llvm.xmnpu.kernel.%s.dsmem" % k.name:
                            s.value = k.dsmem_va
        else:
            bss_off = bss_va = bss_size = 0
            meta_off = code_file_end
        return has_bss, phnum, hdrend, rx_off, rx_va, valign, rx_end, bss_off, bss_va, bss_size, meta_off

    def build(self) -> bytes:
        kernels = self.kernels
        (has_bss, phnum, hdrend, rx_off, rx_va, valign, rx_end,
         bss_off, bss_va, bss_size, meta_off) = self._layout()
        # section indices
        idx_text = 1
        ktext_idx = {k.name: 2 + i for i, k in enumerate(kernels)}
        next_idx = 2 + len(kernels)
        if has_bss:
            idx_bss = next_idx
            next_idx += 1
        else:
            idx_bss = None
        idx_meta_start = next_idx
        next_idx += 3 * len(kernels)
        idx_comment = next_idx
        idx_symtab = next_idx + 1
        idx_shstr = next_idx + 2
        idx_strtab = next_idx + 3
        # strtab & symtab entries in original symbol order
        strtab = bytearray(b"\0")
        str_offs = {}

        def add_str(s):
            if s not in str_offs:
                str_offs[s] = len(strtab)
                strtab.extend(s.encode() + b"\0")
            return str_offs[s]

        sym_entries = []
        first_global = None
        for s in self.syms:
            if isinstance(s, dict):
                s = Sym(**s)
            if first_global is None and (s.info >> 4) != 0:
                first_global = len(sym_entries)
            noff = add_str(s.name) if s.name else 0
            if s.kind == "undef":
                shndx = 0
            elif s.kind == "abs":
                shndx = 0xfff1
            elif s.kind == "text":
                shndx = idx_text
            elif s.kind == "bss":
                shndx = idx_bss
            elif s.kind.startswith("ktext:"):
                shndx = ktext_idx[s.kind[6:]]
            else:
                raise ValueError("bad symbol kind %r" % s.kind)
            val, size = s.value, s.size
            if s.kind.startswith("ktext:"):
                kn = s.kind[6:]
                val = kernels[ktext_idx[kn] - 2].text_va
                for k in kernels:
                    if k.name == kn:
                        size = len(k.text)
            sym_entries.append((noff, s.info, s.other, shndx, val, size))
        if first_global is None:
            first_global = len(sym_entries)
        # section names in order
        sh_names = [".text"] + [".k_text." + k.name for k in kernels]
        if has_bss:
            sh_names.append(".bss")
        for k in kernels:
            sh_names += [".k_abi." + k.name, ".k_info." + k.name, ".k_arg." + k.name]
        sh_names += [".comment", ".symtab", ".shstrtab", ".strtab"]
        shstrtab = bytearray(b"\0")
        shname_off = {}
        for nm in sh_names:
            if nm not in shname_off:
                shname_off[nm] = len(shstrtab)
                shstrtab.extend(nm.encode() + b"\0")
        # file bytes
        total = bytearray(hdrend)
        if self.text:
            total.extend(b"\0" * (rx_off - len(total)))
            total.extend(self.text)
        for k in kernels:
            off = rx_off + (k.text_va - rx_va)
            if len(total) < off:
                total.extend(b"\0" * (off - len(total)))
            total.extend(k.text)
        if len(total) < meta_off:
            total.extend(b"\0" * (meta_off - len(total)))
        pos = meta_off
        meta_offs = []
        for k in kernels:
            if len(k.abi) != 12 or len(k.info) != 12:
                raise ValueError("%s abi/info must be 12 bytes" % k.name)
            meta_offs.append((pos, len(k.abi)))
            total.extend(k.abi); pos += len(k.abi)
            total.extend(k.info); pos += len(k.info)
            total.extend(k.arg); pos += len(k.arg)
        comment_off = pos
        total.extend(self.comment); pos += len(self.comment)
        sym_off = align_up(pos, 8)
        total.extend(b"\0" * (sym_off - len(total)))
        for e in sym_entries:
            total.extend(struct.pack("<IBBHQQ", *e))
        sym_size = len(sym_entries) * 24
        while len(total) < sym_off + sym_size:
            total.append(0)
        shstr_off = len(total)
        total.extend(shstrtab)
        strtab_off = len(total)
        total.extend(strtab)
        # section headers
        secs = []
        secs.append(("", 0, 0, 0, 0, 0, 0, 0, 0, 0))
        secs.append((".text", SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, rx_va, rx_off,
                     len(self.text), 0, 0, valign if self.text else 4, 0))
        for k in kernels:
            secs.append((".k_text." + k.name, SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR,
                         k.text_va, rx_off + (k.text_va - rx_va), len(k.text), 0, 0, 128, 0))
        if has_bss:
            secs.append((".bss", SHT_NOBITS, SHF_ALLOC | SHF_WRITE, bss_va, bss_off,
                         bss_size, 0, 0, 512, 0))
        mi = 0
        for k in kernels:
            p0, _ = meta_offs[mi]; mi += 1
            secs.append((".k_abi." + k.name, SHT_KABI, 0, 0, p0, len(k.abi), 0, 0, 1, 0))
            p1 = p0 + len(k.abi)
            secs.append((".k_info." + k.name, SHT_KINFO, 0, 0, p1, len(k.info), 0, 0, 1, 0))
            p2 = p1 + len(k.info)
            secs.append((".k_arg." + k.name, SHT_KARG, 0, 0, p2, len(k.arg), 0, 0, 1, 0))
        secs.append((".comment", SHT_PROGBITS, SHF_MERGE | SHF_STRINGS, 0, comment_off,
                     len(self.comment), 0, 0, 1, 1))
        secs.append((".symtab", SHT_SYMTAB, 0, 0, sym_off, sym_size, idx_strtab,
                     first_global, 8, 24))
        secs.append((".shstrtab", SHT_STRTAB, 0, 0, shstr_off, len(shstrtab), 0, 0, 1, 0))
        secs.append((".strtab", SHT_STRTAB, 0, 0, strtab_off, len(strtab), 0, 0, 1, 0))
        shoff = align_up(len(total), 8)
        total.extend(b"\0" * (shoff - len(total)))
        for (nm, typ, flg, addr, off, size, link, info, al, ent) in secs:
            total.extend(struct.pack("<IIQQQQIIQQ", shname_off.get(nm, 0), typ, flg, addr,
                                     off, size, link, info, al, ent))
        ehdr = struct.pack("<16sHHIQQQIHHHHHH",
                           b"\x7fELF\x02\x01\x01" + b"\0" * 9,
                           2, EM_XRING, 1, 0, 64, shoff, 1,
                           64, 56, phnum, 64, len(secs), idx_shstr)
        phs = bytearray()
        phs.extend(struct.pack("<IIQQQQQQ", PT_PHDR, PF_R, 0x40, 0x10040, 0x10040,
                               56 * phnum, 56 * phnum, 8))
        phs.extend(struct.pack("<IIQQQQQQ", PT_LOAD, PF_R, 0, 0x10000, 0x10000,
                               hdrend, hdrend, 0x1000))
        phs.extend(struct.pack("<IIQQQQQQ", PT_LOAD, PF_R | PF_X, rx_off, rx_va, rx_va,
                               rx_end - rx_va, rx_end - rx_va, 0x1000))
        if has_bss:
            phs.extend(struct.pack("<IIQQQQQQ", PT_LOAD, PF_R | PF_W, bss_off, bss_va, bss_va,
                                   0, bss_size, 0x1000))
        phs.extend(struct.pack("<IIQQQQQQ", PT_GNU_STACK, PF_R | PF_W, 0, 0, 0, 0, 0, 0))
        assert len(phs) == 56 * phnum, (len(phs), phnum)
        total[0:64] = ehdr
        total[64:64 + len(phs)] = phs
        return bytes(total)


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("inspect")
    p.add_argument("file")
    p.add_argument("--kernel")
    p = sub.add_parser("rebuild")
    p.add_argument("file")
    p.add_argument("out")
    p = sub.add_parser("patch")
    p.add_argument("file")
    p.add_argument("out")
    p.add_argument("kernel=code")
    p.add_argument("--abi")
    p.add_argument("--info")
    p.add_argument("--arg")
    p.add_argument("--rename")
    p = sub.add_parser("new")
    p.add_argument("out")
    p.add_argument("module")
    p.add_argument("kernel=code", nargs="+")
    p.add_argument("--spec")
    p.add_argument("--dsmem", type=int, default=0)
    args = ap.parse_args(argv)
    if args.cmd == "inspect":
        m = MidaElf.load(args.file)
        print("module %s, %d kernels, .text %d bytes" % (m.module_name, len(m.kernels), len(m.text)))
        for k in m.kernels:
            if args.kernel and k.name != args.kernel:
                continue
            abi = struct.unpack("<3I", k.abi) if len(k.abi) == 12 else None
            info = struct.unpack("<3I", k.info) if len(k.info) == 12 else None
            print("  %-45s va=0x%x text=%5d dsmem=%7d abi=%s info=%s nparam=%d" % (
                k.name, k.text_va, len(k.text), k.dsmem,
                [hex(x) for x in abi] if abi else k.abi.hex(),
                [hex(x) for x in info] if info else k.info.hex(),
                len(k.arg) // 2))
        return 0
    if args.cmd == "rebuild":
        m = MidaElf.load(args.file)
        out = m.build()
        with open(args.out, "wb") as f:
            f.write(out)
        print("wrote %s (%d bytes, original %d)" % (args.out, len(out), os.path.getsize(args.file)))
        return 0
    if args.cmd == "patch":
        m = MidaElf.load(args.file)
        kn, cp = args.kernel.split("=", 1)
        code = open(cp, "rb").read()
        found = False
        for k in m.kernels:
            if k.name == kn:
                k.text = code
                found = True
                if args.abi:
                    k.abi = bytes.fromhex(args.abi)
                if args.info:
                    k.info = bytes.fromhex(args.info)
                if args.arg:
                    k.arg = bytes.fromhex(args.arg)
                if args.rename:
                    old = k.name
                    k.name = args.rename
                    for s in m.syms:
                        if s.kind == "ktext:" + old:
                            s.kind = "ktext:" + k.name
                            if s.name == old:
                                s.name = k.name
                        elif s.kind == "bss" and s.name == "llvm.xmnpu.kernel.%s.dsmem" % old:
                            s.name = "llvm.xmnpu.kernel.%s.dsmem" % k.name
        if not found:
            raise SystemExit("kernel %s not found" % kn)
        with open(args.out, "wb") as f:
            f.write(m.build())
        print("wrote", args.out)
        return 0
    if args.cmd == "new":
        spec = json.load(open(args.spec)) if args.spec else {}
        m = MidaElf(module_name=args.module)
        m.syms = [Sym("", 0, 0, "undef", 0, 0), Sym(args.module, 0x04, 0, "abs", 0, 0)]
        for item in args.kernel:
            kn, cp = item.split("=", 1)
            code = open(cp, "rb").read()
            sp = spec.get(kn, {})
            k = Kernel(name=kn, text=code)
            if "abi" in sp:
                k.abi = bytes.fromhex(sp["abi"])
            if "info" in sp:
                k.info = bytes.fromhex(sp["info"])
            if "arg" in sp:
                k.arg = bytes.fromhex(sp["arg"])
            k.dsmem = sp.get("dsmem", args.dsmem)
            m.kernels.append(k)
        for k in m.kernels:
            if k.dsmem > 0:
                m.syms.append(Sym("llvm.xmnpu.kernel.%s.dsmem" % k.name, 0x01, 0, "bss", 0, k.dsmem))
        for k in m.kernels:
            m.syms.append(Sym(k.name, 0x12, 0, "ktext:" + k.name, 0, len(k.text)))
        with open(args.out, "wb") as f:
            f.write(m.build())
        print("wrote", args.out)
        return 0


if __name__ == "__main__":
    sys.exit(main())
