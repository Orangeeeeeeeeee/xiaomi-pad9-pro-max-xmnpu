// conv_dump_shim.c - LD_PRELOAD dlsym shim for tracing libxnnl's UMD calls.
//
// libxnnl resolves all mida* symbols from libxnumd.so via dlsym() (see
// artifacts/xnnl/disasm/sub_577000_dlsym_table.txt). This shim intercepts
// dlsym() and returns our wrappers for the subset of UMD calls that carry
// kernel node parameters / module / memory info; everything else is forwarded
// to the real dlsym(). Wrappers forward to the real libxnumd.so symbols and
// dump the data to stderr (prefixed "[convdump]").
//
// Hooks:
//   midaModuleLoadData       -> record module -> kernel names / arg counts
//                               (parsed from the ELF .k_arg.<name> sections),
//                               optional raw ELF save (CONVDUMP_ELF_DIR).
//   midaModuleGetFunction    -> record fn pointer -> (name, nargs)
//   midaMemoryAlloc          -> record handle -> (cpu ptr, device VA, size, name)
//   midaSubgraphAddKernelNode-> dump full midaKernelNodeParams + all xparams
//   midaStreamLaunchSubgraphAsync -> dump launch config
//   midaSubgraphInstantiate  -> dump exec params
//
// Build (NDK r27c):
//   aarch64-linux-android35-clang++ -std=c11 -O2 -shared -fPIC \
//     tools/npu/shim/conv_dump_shim.c -ldl -o tools/npu/shim/libconvdump.so

#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    void *data;
    uint32_t size;
    uint32_t type;
} mkparam_t;

typedef struct {
    uint32_t dispatchDim[3], thdblkDim[3], baseThdblkId[3], gridDim[3];
    uint32_t sharedMemBytes, reserved34;
    void *func;
    mkparam_t *params;
    uint32_t subGridId, gridId, interleave, traversal;
} mknode_t;

struct midaSubgraphStackInfo {
    uint64_t stack_size;
    void *stack_mem;
};
struct midaSubgraphExecParams {
    uint32_t l2bSize, vaSize, regFenceFlag, regNum;
    struct midaSubgraphStackInfo stackInfo;
};

static void *(*real_dlsym_fn)(void *, const char *);
static __thread int in_dlsym;

static void *g_xnumd;
static int (*real_add_kernel)(void **, void *, uint32_t, void *);
static int (*real_mod_load)(void **, void *, const void *, uint32_t);
static int (*real_mod_getfn)(void **, void *, const char *);
static int (*real_mem_alloc)(void **, void *, uint64_t, uint32_t, uint32_t, const char *);
static void *(*real_mem_ptr)(void *);
static uint64_t (*real_mem_va)(void *);
static int (*real_launch_async)(void *, void *, void *);
static int (*real_sub_instantiate)(void **, void *, void *);

/* ------------------------------------------------------------------ */
/* tables                                                              */
/* ------------------------------------------------------------------ */
#define MAX_MEM 512
struct memreg {
    void *handle;
    void *cpu;
    uint64_t va;
    uint64_t size;
    char name[40];
};
static struct memreg g_mem[MAX_MEM];
static int g_nmem;

#define MAX_KERN 512
struct kent {
    char name[72];
    int nargs;
    int pad;
};
struct fnent {
    void *fn;
    char name[72];
    int nargs;
};
static struct fnent g_fns[MAX_KERN];
static int g_nfns;

#define MAX_MOD 64
struct modent {
    void *mod;
    int nkerns;
    struct kent kerns[16];
};
static struct modent g_mods[MAX_MOD];
static int g_nmods;
static int g_elf_idx;

static struct memreg *find_mem_by_ptr(const void *p) {
    for (int i = 0; i < g_nmem; i++) {
        uintptr_t a = (uintptr_t)g_mem[i].cpu;
        uintptr_t q = (uintptr_t)p;
        if (q >= a && q < a + g_mem[i].size) return &g_mem[i];
    }
    return NULL;
}
static struct memreg *find_mem_by_va(uint64_t va) {
    for (int i = 0; i < g_nmem; i++) {
        if (va >= g_mem[i].va && va < g_mem[i].va + g_mem[i].size) return &g_mem[i];
    }
    return NULL;
}
static struct fnent *find_fn(void *fn) {
    for (int i = 0; i < g_nfns; i++)
        if (g_fns[i].fn == fn) return &g_fns[i];
    return NULL;
}

static void ensure_inited(void) {
    if (g_xnumd) return;
    if (!real_dlsym_fn) real_dlsym_fn = (void *(*)(void *, const char *))dlvsym(RTLD_NEXT, "dlsym", "LIBC");
    if (!real_dlsym_fn) return;
    int save = in_dlsym;
    in_dlsym = 1;
    g_xnumd = dlopen("/vendor/lib64/libxnumd.so", RTLD_NOW | RTLD_GLOBAL);
    if (g_xnumd) {
        real_add_kernel = (int (*)(void **, void *, uint32_t, void *))real_dlsym_fn(g_xnumd, "midaSubgraphAddKernelNode");
        real_mod_load = (int (*)(void **, void *, const void *, uint32_t))real_dlsym_fn(g_xnumd, "midaModuleLoadData");
        real_mod_getfn = (int (*)(void **, void *, const char *))real_dlsym_fn(g_xnumd, "midaModuleGetFunction");
        real_mem_alloc = (int (*)(void **, void *, uint64_t, uint32_t, uint32_t, const char *))real_dlsym_fn(g_xnumd, "midaMemoryAlloc");
        real_mem_ptr = (void *(*)(void *))real_dlsym_fn(g_xnumd, "midaMemoryGetPtr");
        real_mem_va = (uint64_t (*)(void *))real_dlsym_fn(g_xnumd, "midaMemoryGetDeviceVa");
        real_launch_async = (int (*)(void *, void *, void *))real_dlsym_fn(g_xnumd, "midaStreamLaunchSubgraphAsync");
        real_sub_instantiate = (int (*)(void **, void *, void *))real_dlsym_fn(g_xnumd, "midaSubgraphInstantiate");
    }
    in_dlsym = save;
}

/* ------------------------------------------------------------------ */
/* ELF parsing (.k_arg.<name> -> arg count)                            */
/* ------------------------------------------------------------------ */
static void parse_elf_kerns(const uint8_t *elf, uint32_t size, struct modent *me) {
    me->nkerns = 0;
    if (!elf || size < 64) return;
    uint64_t shoff = *(const uint64_t *)(elf + 0x28);
    uint16_t shnum = *(const uint16_t *)(elf + 0x3c);
    uint16_t shstrndx = *(const uint16_t *)(elf + 0x3e);
    if (shoff + (uint64_t)shnum * 64 > size || shstrndx >= shnum) return;
    const uint8_t *shstr = elf + shoff + (uint64_t)shstrndx * 64;
    uint64_t stroff = *(const uint64_t *)(shstr + 0x18);
    uint64_t strsz = *(const uint64_t *)(shstr + 0x20);
    if (stroff + strsz > size) return;
    for (int i = 0; i < shnum && me->nkerns < 16; i++) {
        const uint8_t *sh = elf + shoff + (uint64_t)i * 64;
        uint32_t nm = *(const uint32_t *)sh;
        uint32_t type = *(const uint32_t *)(sh + 4);
        if (nm >= strsz) continue;
        const char *name = (const char *)(elf + stroff + nm);
        (void)type;
        if (strncmp(name, ".k_arg.", 7) == 0) {
            uint64_t sz = *(const uint64_t *)(sh + 0x20);
            struct kent *k = &me->kerns[me->nkerns++];
            snprintf(k->name, sizeof k->name, "%s", name + 7);
            k->nargs = (int)(sz / 2);
        }
    }
}

static int my_mod_load(void **out, void *dev, const void *data, uint32_t size) {
    ensure_inited();
    int rc = real_mod_load ? real_mod_load(out, dev, data, size) : 1;
    fprintf(stderr, "[convdump] ModuleLoadData(data=%p size=%u) -> rc=%d mod=%p\n", data, size, rc,
            out ? *out : NULL);
    if (rc == 0 && out && *out) {
        struct modent *me = NULL;
        if (g_nmods < MAX_MOD) {
            me = &g_mods[g_nmods++];
            me->mod = *out;
            parse_elf_kerns((const uint8_t *)data, size, me);
            fprintf(stderr, "[convdump]   module %p kernels:", *out);
            for (int i = 0; i < me->nkerns; i++) fprintf(stderr, " %s(nargs=%d)", me->kerns[i].name, me->kerns[i].nargs);
            fprintf(stderr, "\n");
        }
        const char *dir = getenv("CONVDUMP_ELF_DIR");
        if (dir && data && size) {
            char path[512];
            snprintf(path, sizeof path, "%s/loaded_%02d_%uB.elf", dir, g_elf_idx++, size);
            FILE *f = fopen(path, "wb");
            if (f) {
                fwrite(data, 1, size, f);
                fclose(f);
                fprintf(stderr, "[convdump]   saved ELF %s\n", path);
            }
        }
    }
    return rc;
}

static int my_mod_getfn(void **out, void *mod, const char *name) {
    ensure_inited();
    int rc = real_mod_getfn ? real_mod_getfn(out, mod, name) : 1;
    int nargs = -1;
    for (int i = 0; i < g_nmods; i++) {
        if (g_mods[i].mod == mod) {
            for (int j = 0; j < g_mods[i].nkerns; j++)
                if (strcmp(g_mods[i].kerns[j].name, name) == 0) nargs = g_mods[i].kerns[j].nargs;
        }
    }
    fprintf(stderr, "[convdump] ModuleGetFunction(mod=%p name=\"%s\" nargs=%d) -> rc=%d fn=%p\n", mod, name,
            nargs, rc, out ? *out : NULL);
    if (rc == 0 && out && *out && g_nfns < MAX_KERN) {
        struct fnent *fe = &g_fns[g_nfns++];
        fe->fn = *out;
        snprintf(fe->name, sizeof fe->name, "%s", name ? name : "?");
        fe->nargs = nargs;
    }
    return rc;
}

static int my_mem_alloc(void **handle, void *dev, uint64_t size, uint32_t flag, uint32_t align,
                        const char *name) {
    ensure_inited();
    int rc = real_mem_alloc ? real_mem_alloc(handle, dev, size, flag, align, name) : 1;
    if (rc == 0 && handle && *handle && g_nmem < MAX_MEM) {
        struct memreg *m = &g_mem[g_nmem++];
        m->handle = *handle;
        m->cpu = real_mem_ptr ? real_mem_ptr(*handle) : NULL;
        m->va = real_mem_va ? real_mem_va(*handle) : 0;
        m->size = size;
        snprintf(m->name, sizeof m->name, "%s", name ? name : "?");
        fprintf(stderr, "[convdump] MemoryAlloc(name=\"%s\" size=%llu flag=%u align=%u) -> rc=%d handle=%p cpu=%p va=0x%llx\n",
                m->name, (unsigned long long)size, flag, align, rc, m->handle, m->cpu,
                (unsigned long long)m->va);
    }
    return rc;
}

static void dump_bytes(const char *pfx, const uint8_t *p, int n) {
    for (int off = 0; off < n; off += 16) {
        fprintf(stderr, "%s  %04x:", pfx, off);
        for (int i = 0; i < 16 && off + i < n; i++) fprintf(stderr, " %02x", p[off + i]);
        fprintf(stderr, "\n");
    }
}

static int my_add_kernel(void **out, void *sub, uint32_t flag, mknode_t *np) {
    ensure_inited();
    if (!np) {
        fprintf(stderr, "[convdump] AddKernelNode sub=%p flag=%u np=NULL\n", sub, flag);
        return real_add_kernel ? real_add_kernel(out, sub, flag, np) : 1;
    }
    struct fnent *fe = find_fn(np->func);
    int nargs = fe ? fe->nargs : 20;
    fprintf(stderr, "[convdump] AddKernelNode sub=%p flag=%u func=%p name=\"%s\" nargs=%d\n", sub, flag,
            np->func, fe ? fe->name : "?", fe ? fe->nargs : -1);
    fprintf(stderr, "[convdump]   dispatch={%u,%u,%u} thdblk={%u,%u,%u} base={%u,%u,%u} grid={%u,%u,%u}\n",
            np->dispatchDim[0], np->dispatchDim[1], np->dispatchDim[2], np->thdblkDim[0], np->thdblkDim[1],
            np->thdblkDim[2], np->baseThdblkId[0], np->baseThdblkId[1], np->baseThdblkId[2],
            np->gridDim[0], np->gridDim[1], np->gridDim[2]);
    fprintf(stderr, "[convdump]   shared=%u reserved34=%u subGridId=%u gridId=%u interleave=%u traversal=%u params=%p\n",
            np->sharedMemBytes, np->reserved34, np->subGridId, np->gridId, np->interleave, np->traversal,
            (void *)np->params);
    if (nargs < 0) nargs = 20;
    if (nargs > 32) nargs = 32;
    for (int i = 0; i < nargs; i++) {
        mkparam_t *p = &np->params[i];
        struct memreg *mr = find_mem_by_ptr(p->data);
        fprintf(stderr, "[convdump]   p[%02d] data=%p size=%u type=%u%s%s%s\n", i, p->data, p->size, p->type,
                mr ? " [ptr in mem \"" : "", mr ? mr->name : "", mr ? "\"]" : "");
        if (!p->data) continue;
        if (p->type == 0) {
            if (p->size == 4) {
                uint32_t v = *(const uint32_t *)p->data;
                struct memreg *mv = find_mem_by_va(v);
                fprintf(stderr, "[convdump]     u32=0x%08x (%u)%s%s%s\n", v, v, mv ? " [va in mem \"" : "",
                        mv ? mv->name : "", mv ? "\"]" : "");
            } else if (p->size == 8) {
                uint64_t v = *(const uint64_t *)p->data;
                struct memreg *mv = find_mem_by_va(v);
                fprintf(stderr, "[convdump]     u64=0x%016llx%s%s%s\n", (unsigned long long)v,
                        mv ? " [va in mem \"" : "", mv ? mv->name : "", mv ? "\"]" : "");
            } else {
                char pfx[64];
                snprintf(pfx, sizeof pfx, "    raw%d", i);
                dump_bytes(pfx, (const uint8_t *)p->data, (int)p->size);
            }
            uint64_t words[16];
            memset(words, 0, sizeof words);
            int nw = (int)(p->size / 8);
            if (nw > 0 && nw <= 8 && mr) {
                memcpy(words, p->data, (size_t)(nw * 8));
                fprintf(stderr, "[convdump]     (ptr target u64 words:");
                for (int w = 0; w < nw; w++) fprintf(stderr, " %016llx", (unsigned long long)words[w]);
                fprintf(stderr, ")\n");
            }
        } else if (p->type == 1) {
            char pfx[64];
            snprintf(pfx, sizeof pfx, "    struct%d", i);
            dump_bytes(pfx, (const uint8_t *)p->data, (int)p->size);
        } else {
            char pfx[64];
            snprintf(pfx, sizeof pfx, "    type%u_%d", p->type, i);
            dump_bytes(pfx, (const uint8_t *)p->data, (int)p->size);
        }
    }
    int rc = real_add_kernel ? real_add_kernel(out, sub, flag, np) : 1;
    fprintf(stderr, "[convdump] AddKernelNode -> rc=%d node=%p\n", rc, out ? *out : NULL);
    return rc;
}

static int my_launch_async(void *exec, void *cfg, void *stream) {
    ensure_inited();
    if (cfg) {
        const uint32_t *c = (const uint32_t *)cfg;
        const char *name = (const char *)((const void *const *)cfg)[2];
        fprintf(stderr, "[convdump] LaunchSubgraphAsync(exec=%p stream=%p) cu_num=%u perf=%u ddr_ratio=%.3f fw_timeout=%u name=%s\n",
                exec, stream, c[0], c[1], *(const float *)(c + 2), c[3], name ? name : "(null)");
    }
    return real_launch_async ? real_launch_async(exec, cfg, stream) : 1;
}

static int my_sub_instantiate(void **out, void *sub, void *params) {
    ensure_inited();
    struct midaSubgraphExecParams *p = (struct midaSubgraphExecParams *)params;
    fprintf(stderr, "[convdump] SubgraphInstantiate(sub=%p) params=%s", sub, p ? "" : "NULL\n");
    if (p)
        fprintf(stderr, "{l2bSize=%u vaSize=%u regFenceFlag=%u regNum=%u stack_size=%llu stack_mem=%p}\n",
                p->l2bSize, p->vaSize, p->regFenceFlag, p->regNum, (unsigned long long)p->stackInfo.stack_size,
                p->stackInfo.stack_mem);
    int rc = real_sub_instantiate ? real_sub_instantiate(out, sub, params) : 1;
    fprintf(stderr, "[convdump] SubgraphInstantiate -> rc=%d exec=%p\n", rc, out ? *out : NULL);
    return rc;
}

void *dlsym(void *h, const char *name) {
    if (!real_dlsym_fn) real_dlsym_fn = (void *(*)(void *, const char *))dlvsym(RTLD_NEXT, "dlsym", "LIBC");
    if (in_dlsym || !real_dlsym_fn) return real_dlsym_fn ? real_dlsym_fn(h, name) : NULL;
    in_dlsym = 1;
    void *ret;
    if (name) {
        if (strcmp(name, "midaSubgraphAddKernelNode") == 0) ret = (void *)&my_add_kernel;
        else if (strcmp(name, "midaModuleLoadData") == 0) ret = (void *)&my_mod_load;
        else if (strcmp(name, "midaModuleGetFunction") == 0) ret = (void *)&my_mod_getfn;
        else if (strcmp(name, "midaMemoryAlloc") == 0) ret = (void *)&my_mem_alloc;
        else if (strcmp(name, "midaStreamLaunchSubgraphAsync") == 0) ret = (void *)&my_launch_async;
        else if (strcmp(name, "midaStreamLaunchSubgraph") == 0) ret = (void *)&my_launch_async;
        else if (strcmp(name, "midaSubgraphInstantiate") == 0) ret = (void *)&my_sub_instantiate;
        else ret = real_dlsym_fn(h, name);
    } else {
        ret = real_dlsym_fn(h, name);
    }
    in_dlsym = 0;
    return ret;
}
