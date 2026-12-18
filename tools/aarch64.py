#!/usr/bin/env python3
"""AArch64 static-analysis helper (capstone + pyelftools) for libxnnl/libxnumd."""
import sys, struct, bisect
from elftools.elf.elffile import ELFFile
from capstone import Cs, CS_ARCH_ARM64, CS_MODE_ARM, CS_OP_IMM, CS_OP_REG, CS_OP_MEM

class Image:
    def __init__(self, path):
        self.path = path
        self.f = open(path, 'rb')
        self.elf = ELFFile(self.f)
        self.sections = []
        self.segmap = []
        for seg in self.elf.iter_segments():
            if seg['p_type'] == 'PT_LOAD':
                self.segmap.append((seg['p_vaddr'], seg['p_vaddr'] + seg['p_filesz'], seg['p_offset'], seg['p_filesz']))
        self.segmap.sort()
        self.dynsyms = {}
        self.symlist = []
        dyn = self.elf.get_section_by_name('.dynsym')
        if dyn:
            for s in dyn.iter_symbols():
                if s['st_value']:
                    self.symlist.append((s['st_value'], s['st_size'], s.name))
                    if s.name not in self.dynsyms:
                        self.dynsyms[s.name] = (s['st_value'], s['st_size'])
        self.symlist.sort()
        self.sym_addrs = [x[0] for x in self.symlist]
        self.pltmap = {}
        try:
            rela = self.elf.get_section_by_name('.rela.plt')
            plt = self.elf.get_section_by_name('.plt')
            dynsym = self.elf.get_section_by_name('.dynsym')
            if rela and plt and dynsym:
                base = plt['sh_addr'] + 0x20
                for i, rel in enumerate(rela.iter_relocations()):
                    sym = dynsym.get_symbol(rel['r_info_sym'])
                    self.pltmap[base + i * 0x10] = sym.name
        except Exception:
            pass
        self.cs = Cs(CS_ARCH_ARM64, CS_MODE_ARM)
        self.cs.detail = True
        # map file offsets to vaddr for rodata strings
        self.off2va = []
        for s in self.elf.iter_sections():
            if s['sh_type'] == 'SHT_PROGBITS' and s['sh_size'] and s['sh_addr']:
                self.off2va.append((s['sh_offset'], s['sh_offset'] + s['sh_size'], s['sh_addr']))
        self.off2va.sort()

    def read(self, va, size):
        for start, end, off, sz in self.segmap:
            if start <= va and va + size <= end:
                self.f.seek(off + (va - start)); return self.f.read(size)
        # bss or section-only
        for s in self.elf.iter_sections():
            if s['sh_addr'] and s['sh_addr'] <= va and va + size <= s['sh_addr'] + s['sh_size']:
                if s['sh_type'] == 'SHT_NOBITS':
                    return b'\0' * size
                self.f.seek(s['sh_offset'] + (va - s['sh_addr'])); return self.f.read(size)
        raise ValueError('cannot read %#x+%#x' % (va, size))

    def find_string(self, needle, limit=5):
        res = []
        for secname in ('.rodata', '.data', '.data.rel.ro'):
            sec = self.elf.get_section_by_name(secname)
            if not sec: continue
            data = sec.data()
            idx = 0
            while True:
                i = data.find(needle, idx)
                if i < 0: break
                res.append(sec['sh_addr'] + i)
                idx = i + 1
                if len(res) >= limit: break
            if res: break
        return res

    def strings_with_va(self, minlen=5):
        out = []
        for s in self.elf.iter_sections():
            if s['sh_type'] != 'SHT_PROGBITS' or not s['sh_addr']: continue
            if s.name in ('.rodata', '.data', '.data.rel.ro', '.dynstr', '.strtab', '.shstrtab') or s['sh_flags'] & 2:
                data = s.data(); i = 0; n = len(data)
                while i < n:
                    j = data.find(b'\0', i)
                    if j < 0: break
                    if j - i >= minlen:
                        try:
                            t = data[i:j].decode('utf-8')
                            if all(32 <= ord(c) < 127 or c in '\t\n' for c in t):
                                out.append((s['sh_addr'] + i, t))
                        except Exception:
                            pass
                    i = j + 1
        return out

    def find_xrefs(self, target, start=0, end=None, scan_only_text=True):
        """Find ADRP/ADR+ADD(LDR) pairs that produce target (or target range). Returns list of (va, insn_text)."""
        hits = []
        for s in self.elf.iter_sections():
            if not (s['sh_flags'] & 4): continue  # SHF_EXECINSTR
            if scan_only_text and not (s.name == '.text' or s.name.startswith('.text')): continue
            base = s['sh_addr']; data = s.data()
            if not data: continue
            # quick pass: disassemble linearly
            insns = list(self.cs.disasm(data, base))
            for i, ins in enumerate(insns):
                if ins.mnemonic in ('adrp', 'adr'):
                    if not ins.operands or ins.operands[0].type != CS_OP_REG: continue
                    dstreg = ins.operands[0].reg
                    page = ins.operands[1].imm if len(ins.operands) > 1 else None
                    if ins.mnemonic == 'adr':
                        page = ins.address + (ins.operands[1].imm if len(ins.operands)>1 else 0)
                        # capstone adr imm is absolute? check
                        page = ins.operands[1].imm
                    # look ahead up to 4 insns for add/ldr with same reg
                    for j in range(i+1, min(i+5, len(insns))):
                        nx = insns[j]
                        if nx.mnemonic in ('add', 'ldr', 'str', 'stp', 'ldp', 'cmp', 'sub', 'mov', 'fadd', 'ldur', 'strb', 'ldrb', 'stur'):
                            ops = nx.operands
                            # match register source
                            matched = False
                            if nx.mnemonic in ('add','sub'):
                                if len(ops)>=2 and ops[1].type==CS_OP_REG and ops[1].reg==dstreg:
                                    imm = ops[2].imm if len(ops)>2 and ops[2].type==CS_OP_IMM else 0
                                    val = page + imm
                                    if target[0] <= val < target[1]:
                                        hits.append((nx.address, f"{ins.mnemonic} {ins.op_str} ; {nx.mnemonic} {nx.op_str}", val))
                            elif nx.mnemonic in ('ldr','str','ldrb','strb','ldur','stur'):
                                if ops and ops[0].type==CS_OP_MEM and ops[0].mem.base==dstreg:
                                    val = page + ops[0].mem.disp
                                    if target[0] <= val < target[1]:
                                        hits.append((nx.address, f"{ins.mnemonic} {ins.op_str} ; {nx.mnemonic} {nx.op_str}", val))
                            # also direct use of page in other insns
                            elif any(o.type==CS_OP_REG and o.reg==dstreg for o in ops):
                                pass
                    # if page itself in range (e.g., adr)
                    if ins.mnemonic == 'adr' and target[0] <= page < target[1]:
                        hits.append((ins.address, f"{ins.mnemonic} {ins.op_str}", page))
        return hits

    def funcs(self):
        return self.symlist

    def lookup(self, addr):
        i = bisect.bisect_right(self.sym_addrs, addr) - 1
        if i >= 0:
            a, sz, n = self.symlist[i]
            if a <= addr < a + max(sz, 1):
                return n, addr - a
        return None, 0

    def disasm(self, va, size=None, maxins=200):
        if size is None:
            name = self.dynsyms.get('?')
            size = 0x400
        data = self.read(va, size)
        out = []
        for ins in self.cs.disasm(data, va):
            out.append((ins.address, ins.mnemonic, ins.op_str))
            if len(out) >= maxins: break
        return out

if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('elf'); ap.add_argument('--str', help='find xrefs to string')
    ap.add_argument('--va', type=lambda x:int(x,0)); ap.add_argument('--size', type=lambda x:int(x,0), default=0x300)
    ap.add_argument('--func')
    a = ap.parse_args()
    im = Image(a.elf)
    if a.str:
        for t in im.find_string(a.str.encode()):
            print('string at', hex(t), im.find_xrefs((t, t+len(a.str)+1)))
    elif a.func:
        va, sz = im.dynsyms[a.func]
        print(f'{a.func} @ {va:#x} size {sz:#x}')
        for addr, m, o in im.disasm(va, sz):
            print(f'{addr:08x}: {m:8s} {o}')
    elif a.va:
        for addr, m, o in im.disasm(a.va, a.size):
            print(f'{addr:08x}: {m:8s} {o}')

def get_cstr(im, va):
    try:
        b = im.read(va, 96)
        j = b.find(b'\0')
        if j <= 0: return None
        t = b[:j].decode('utf-8', 'replace')
        if all(32 <= ord(c) < 127 or c in '\n\t' for c in t):
            return t
    except Exception:
        pass
    return None

def annotate(im, va, size, out=sys.stdout):
    insns = im.disasm(va, size, maxins=200000)
    regs = {}
    for idx, (addr, m, o) in enumerate(insns):
        note = ''
        if m == 'adrp':
            try:
                parts = [x.strip() for x in o.split(',')]
                regs[parts[0]] = int(parts[1].lstrip('#'), 0)
            except Exception: pass
        elif m == 'add' and len(o.split(',')) == 3:
            parts = [x.strip() for x in o.split(',')]
            if parts[1] in regs and parts[2].startswith('#'):
                try:
                    val = regs[parts[1]] + int(parts[2][1:], 0)
                    regs[parts[0]] = val
                    st = get_cstr(im, val)
                    if st: note = ' ; -> %#x "%s"' % (val, st.replace('\n','\\n')[:70])
                except Exception: pass
        if m in ('bl','b') or m.startswith('b.'):
            try:
                tgt = int(o.split('#')[-1], 0)
                if tgt in im.pltmap:
                    note = ' ; ' + im.pltmap[tgt] + '@plt'
                else:
                    n, d = im.lookup(tgt)
                    if n: note = ' ; ' + n + ('+%#x' % d if d else '')
                    else: note = ' ; sub_%x' % tgt
            except Exception: pass
        elif m in ('ldr','str','ldrb','strb','ldur','stur') and '[' in o:
            try:
                base = o[o.index('[')+1:].split(',')[0].strip()
                if base in regs:
                    # compute approx string
                    st = get_cstr(im, regs[base])
                    if st: note = ' ; base %#x "%s"' % (regs[base], st[:60])
            except Exception: pass
        out.write(f'{addr:08x}: {m:8s} {o}{note}\n')
