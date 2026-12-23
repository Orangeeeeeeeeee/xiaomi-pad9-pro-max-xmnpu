#!/usr/bin/env python3
"""Host-side CLI tests for tools/npu/src/xmnpu_kgraph_run.cpp.

Builds a mock libxnumd.so and a host binary from the runner source, then checks
the R0 opt-in flags (--timing, --quiet) and that default output remains intact.
No device access is needed.

Run: tools/mlvenv/bin/python tools/test_xmnpu_kgraph_runner_cli.py
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

WS = Path(__file__).resolve().parent.parent
SRC = WS / "tools" / "npu" / "src" / "xmnpu_kgraph_run.cpp"

MOCK_LIB_C = r"""
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

typedef struct {
    void *data;
    uint32_t size;
    uint32_t type;
} xparam;
typedef struct {
    uint32_t dispatchDim[3], thdblkDim[3], baseThdblkId[3], gridDim[3];
    uint32_t sharedMemBytes, reserved34;
    void *func;
    xparam *params;
    uint32_t subGridId, gridId, interleave, traversal;
} xnode;

extern "C" {
static int g_dev = 1;
static int g_stream = 2;
static int g_mod_loads = 0, g_mod_unloads = 0;
static int g_g_create = 0, g_g_add = 0, g_g_inst = 0, g_g_launch = 0;
static int g_g_destroy = 0, g_exec_destroy = 0, g_mem_alloc = 0, g_mem_free = 0;
static int g_s_create = 0, g_s_add = 0, g_s_inst = 0, g_s_launch = 0;
static int g_s_destroy = 0, g_s_exec_destroy = 0, g_s_barrier = 0, g_s_cache_flush = 0;

typedef struct {
    int kind;  /* 0=none, 1=k0(copy p0->p1), 2=k1(xor p0 with u32), 3=k2(xor p0 with 1) */
    void *p0;
    void *p1;
    uint32_t u32;
} MockNode;
typedef struct {
    MockNode nodes[256];
    int n;
} MockGraph;
typedef struct {
    MockGraph *g;
} MockExec;
typedef struct {
    MockNode nodes[256];
    int n;
    int barrier_after[256];  /* 1 = barrier follows nodes[i] */
} MockSub;
typedef struct {
    MockSub *s;
} MockSubExec;

static int env_on(const char *k) {
    const char *v = getenv(k);
    return v && *v && strcmp(v, "0") != 0;
}
static int env_int(const char *k) {
    const char *v = getenv(k);
    return v && *v ? atoi(v) : 0;
}
static void *ptr_from_blob(xparam *xp) {
    if (!xp || !xp->data || xp->size < 8) return 0;
    uint64_t va = 0;
    memcpy(&va, xp->data, 8);
    return (void *)(uintptr_t)va;
}
static uint32_t u32_from_blob(xparam *xp) {
    if (!xp || !xp->data || xp->size < 4) return 0;
    uint32_t v = 0;
    memcpy(&v, xp->data, 4);
    return v;
}

int midaDeviceGet(void **d, int idx, void *cfg) { *d = &g_dev; return 0; }
int midaMemoryAlloc(void **p, void *dev, uint64_t sz, uint32_t flag, uint32_t a,
                    const char *name) {
    g_mem_alloc++;
    void *m = malloc(sz ? (size_t)sz : 1);
    if (!m) return -1;
    *p = m;
    return 0;
}
int midaMemoryFree(void *p) { g_mem_free++; free(p); return 0; }
void *midaMemoryGetPtr(void *p) { return p; }
uint64_t midaMemoryGetDeviceVa(void *p) { return (uint64_t)(uintptr_t)p; }
int midaMemoryCacheStart(void *p) { return 0; }
int midaMemoryCacheEnd(void *p) { return 0; }
int midaStreamCreate(void **s, void *dev, void *cfg) { *s = &g_stream; return 0; }
int midaStreamSynchronize(void *s) { return 0; }
int midaDeviceSynchronize(void *d) { return 0; }
int midaModuleLoadData(void **mod, void *dev, const void *data, uint32_t n) {
    if (!data || n < 64) return -1;
    g_mod_loads++;
    *mod = (void *)0x1000;
    return 0;
}
int midaModuleGetFunction(void **fn, void *mod, const char *k) {
    if (!strcmp(k, "k0")) *fn = (void *)0x2001;
    else if (!strcmp(k, "k1")) *fn = (void *)0x2002;
    else if (!strcmp(k, "k2")) *fn = (void *)0x2003;
    else *fn = (void *)0x2000;
    return 0;
}
int midaModuleUnload(void *m) { g_mod_unloads++; return 0; }
int midaGraphCreate(void **g, void *dev) {
    g_g_create++;
    MockGraph *mg = (MockGraph *)calloc(1, sizeof(MockGraph));
    if (!mg) return -1;
    *g = mg;
    return 0;
}
int midaGraphAddKernelNode(void **n, void *g, void **deps, uint32_t nd, void *xn) {
    g_g_add++;
    if (env_on("MOCK_EMULATE") && g && xn) {
        MockGraph *mg = (MockGraph *)g;
        xnode *x = (xnode *)xn;
        if (mg->n < 256 && x->params) {
            MockNode *mn = &mg->nodes[mg->n++];
            memset(mn, 0, sizeof *mn);
            if (x->func == (void *)0x2001) {
                mn->kind = 1;
                mn->p0 = ptr_from_blob(&x->params[0]);
                mn->p1 = ptr_from_blob(&x->params[1]);
            } else if (x->func == (void *)0x2002) {
                mn->kind = 2;
                mn->p0 = ptr_from_blob(&x->params[0]);
                mn->u32 = u32_from_blob(&x->params[1]);
            } else if (x->func == (void *)0x2003) {
                mn->kind = 3;
                mn->p0 = ptr_from_blob(&x->params[0]);
            }
        }
    }
    *n = (void *)0x4000;
    return 0;
}
int midaGraphAddDependencies(void *g, void **a, void **b, uint32_t n) { return 0; }
int midaGraphGetRootNodes(void *g, void **roots, uint32_t *n) { *n = 0; return 0; }
int midaGraphGetEdges(void *g, void **from, void **to, uint32_t *n) { *n = 0; return 0; }
int midaGraphNodeGetType(void *h, uint32_t *t) { *t = 1; return 0; }
int midaGraphInstantiate(void **e, void *g) {
    static int attempts = 0;
    attempts++;
    g_g_inst++;
    if (env_on("MOCK_FAIL_INSTANTIATE")) return -1;
    if (env_int("MOCK_FAIL_INSTANTIATE_AT") == attempts) return -1;
    MockExec *me = (MockExec *)calloc(1, sizeof(MockExec));
    if (!me) return -1;
    me->g = (MockGraph *)g;
    *e = me;
    return 0;
}
int midaStreamLaunchGraphAsync(void *e, void *a, void *s) {
    static int attempts = 0;
    attempts++;
    g_g_launch++;
    if (env_on("MOCK_FAIL_LAUNCH")) return -1;
    if (env_int("MOCK_FAIL_LAUNCH_AT") == attempts) return -1;
    if (env_on("MOCK_EMULATE") && e) {
        MockExec *me = (MockExec *)e;
        if (me->g) {
            for (int i = 0; i < me->g->n; i++) {
                MockNode *mn = &me->g->nodes[i];
                if (mn->kind == 1 && mn->p0 && mn->p1) {
                    memcpy(mn->p1, mn->p0, 16);
                } else if (mn->kind == 2 && mn->p0) {
                    unsigned char *p = (unsigned char *)mn->p0;
                    uint32_t v = mn->u32;
                    for (int k = 0; k < 4; k++) p[k] ^= (unsigned char)((v >> (8 * k)) & 0xff);
                } else if (mn->kind == 3 && mn->p0) {
                    ((unsigned char *)mn->p0)[0] ^= 1;
                }
            }
        }
    }
    return 0;
}
int midaGraphExecDestroy(void *e) { g_exec_destroy++; free(e); return 0; }
int midaGraphDestroy(void *g) { g_g_destroy++; free(g); return 0; }
static void mock_capture_nodes(MockNode *nodes, int *n, void *xn) {
    xnode *x = (xnode *)xn;
    if (*n >= 256 || !x || !x->params) return;
    MockNode *mn = &nodes[(*n)++];
    memset(mn, 0, sizeof *mn);
    if (x->func == (void *)0x2001) {
        mn->kind = 1;
        mn->p0 = ptr_from_blob(&x->params[0]);
        mn->p1 = ptr_from_blob(&x->params[1]);
    } else if (x->func == (void *)0x2002) {
        mn->kind = 2;
        mn->p0 = ptr_from_blob(&x->params[0]);
        mn->u32 = u32_from_blob(&x->params[1]);
    } else if (x->func == (void *)0x2003) {
        mn->kind = 3;
        mn->p0 = ptr_from_blob(&x->params[0]);
    }
}
static void mock_run_one(MockNode *mn) {
    if (mn->kind == 1 && mn->p0 && mn->p1) {
        memcpy(mn->p1, mn->p0, 16);
    } else if (mn->kind == 2 && mn->p0) {
        unsigned char *p = (unsigned char *)mn->p0;
        uint32_t v = mn->u32;
        for (int k = 0; k < 4; k++) p[k] ^= (unsigned char)((v >> (8 * k)) & 0xff);
    } else if (mn->kind == 3 && mn->p0) {
        ((unsigned char *)mn->p0)[0] ^= 1;
    }
}
static void mock_run_nodes(MockNode *nodes, int n) {
    for (int i = 0; i < n; i++) mock_run_one(&nodes[i]);
}
/* Hazard model (MOCK_SUB_HAZARD_MODEL=1): kernel nodes in one barrier-free
   group have no store->load ordering; run the group backwards so each node
   observes its predecessor's stale buffer, like the pre-fix R1c chain. */
static void mock_run_sub(MockSub *ms) {
    if (!ms) return;
    if (!env_on("MOCK_SUB_HAZARD_MODEL")) {
        mock_run_nodes(ms->nodes, ms->n);
        return;
    }
    int i = 0;
    while (i < ms->n) {
        int end = i;
        while (end < ms->n && !ms->barrier_after[end]) end++;
        if (end < ms->n) end++;  /* include the node carrying the barrier */
        for (int j = end - 1; j >= i; j--) mock_run_one(&ms->nodes[j]);
        i = end;
    }
}
int midaSubgraphCreate(void **s, void *dev, void *cfg) {
    g_s_create++;
    if (cfg) return -1;  /* midaSubgraphCreate(sub, dev, config): runner passes NULL */
    MockSub *ms = (MockSub *)calloc(1, sizeof(MockSub));
    if (!ms) return -1;
    *s = ms;
    return 0;
}
int midaSubgraphAddKernelNode(void **n, void *s, uint32_t w2, void *xn) {
    g_s_add++;
    if (env_on("MOCK_EMULATE") && s && xn) mock_capture_nodes(((MockSub *)s)->nodes,
                                                              &((MockSub *)s)->n, xn);
    *n = (void *)0x5000;
    return 0;
}
int midaSubgraphAddBarrierNode(void **n, void *s, uint32_t q, void *params) {
    (void)q;
    g_s_barrier++;
    if (env_on("MOCK_FAIL_SUB_BARRIER")) return -1;
    if (!params) return -1;
    uint32_t mode = 0;
    memcpy(&mode, params, 4);
    if (mode >= 2) return -1;
    if (s) {
        MockSub *ms = (MockSub *)s;
        if (ms->n > 0 && ms->n <= 256) ms->barrier_after[ms->n - 1] = 1;
    }
    *n = (void *)0x6000;
    return 0;
}
int midaSubgraphAddCacheFlushNode(void **n, void *s, uint32_t q, void *params) {
    (void)q;
    g_s_cache_flush++;
    if (env_on("MOCK_FAIL_SUB_CACHE_FLUSH")) return -1;
    if (!params) return -1;
    uint32_t v[12];
    memcpy(v, params, sizeof(v));
    if (v[0] != 0 || v[1] != 0 || v[2] != 0 || v[3] != 4 || v[4] != 2 ||
        v[5] != 0 || v[6] != 0 || v[7] != 0 || v[8] != 0 || v[9] != 0 ||
        v[10] != 20 || v[11] != 0)
        return -1;
    *n = (void *)0x7000;
    return 0;
}
int midaSubgraphInstantiate(void **e, void *s, void *params) {
    g_s_inst++;
    if (env_on("MOCK_FAIL_SUB_INSTANTIATE")) return -1;
    MockSubExec *me = (MockSubExec *)calloc(1, sizeof(MockSubExec));
    if (!me) return -1;
    me->s = (MockSub *)s;
    *e = me;
    return 0;
}
int midaStreamLaunchSubgraphAsync(void *e, void *cfg, void *stream) {
    g_s_launch++;
    if (env_on("MOCK_FAIL_SUB_LAUNCH")) return -1;
    if (env_on("MOCK_EMULATE") && e) mock_run_sub(((MockSubExec *)e)->s);
    return 0;
}
int midaSubgraphExecDestroy(void *e) { g_s_exec_destroy++; free(e); return 0; }
int midaSubgraphDestroy(void *s) { g_s_destroy++; free(s); return 0; }

__attribute__((destructor)) static void mock_stats_dump(void) {
    const char *p = getenv("MOCK_STATS_PATH");
    if (!p || !*p) return;
    FILE *f = fopen(p, "w");
    if (!f) return;
    fprintf(f, "{\"mod_loads\":%d,\"mod_unloads\":%d,\"g_create\":%d,\"g_add\":%d,"
               "\"g_inst\":%d,\"g_launch\":%d,\"g_destroy\":%d,\"exec_destroy\":%d,"
               "\"mem_alloc\":%d,\"mem_free\":%d,\"s_create\":%d,\"s_add\":%d,"
               "\"s_barrier\":%d,\"s_cache_flush\":%d,\"s_inst\":%d,\"s_launch\":%d,"
               "\"s_destroy\":%d,"
               "\"s_exec_destroy\":%d}\n",
            g_mod_loads, g_mod_unloads, g_g_create, g_g_add, g_g_inst, g_g_launch,
            g_g_destroy, g_exec_destroy, g_mem_alloc, g_mem_free, g_s_create, g_s_add,
            g_s_barrier, g_s_cache_flush, g_s_inst, g_s_launch, g_s_destroy,
            g_s_exec_destroy);
    fclose(f);
}
}
"""


def run(cmd, cwd=None, check=True, env=None):
    p = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       text=True, env=env)
    if check and p.returncode != 0:
        raise AssertionError("command failed rc=%d: %s\nstdout:\n%s\nstderr:\n%s" %
                             (p.returncode, " ".join(cmd), p.stdout, p.stderr))
    return p


def norm(s):
    s = re.sub(r"0x[0-9a-fA-F]+", "0xX", s)
    s = re.sub(r"\d+\.\d+", "N.N", s)
    s = re.sub(r"\d+", "N", s)
    return s


def timing_lines(out):
    res = []
    for ln in out.splitlines():
        if ln.startswith("TIMING "):
            res.append(json.loads(ln[len("TIMING "):]))
    return res


def json_lines(out, prefix):
    res = []
    for ln in out.splitlines():
        if ln.startswith(prefix):
            res.append(json.loads(ln[len(prefix):]))
    return res


def read_mock_stats(path):
    return json.loads(Path(path).read_text())


MASK64 = (1 << 64) - 1


def fnv64_bytes(data):
    h = 1469598103934665603
    for x in data:
        h = ((h ^ x) * 1099511628211) & MASK64
    return h


def seeded_in_bytes(seed, path, n):
    state = ((seed * 0x9E3779B97F4A7C15) & MASK64) ^ fnv64_bytes(path.encode())
    state ^= 0xD1B54A32D192ED03
    out = bytearray()
    while len(out) < n:
        state = (state + 0x9E3779B97F4A7C15) & MASK64
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        out.extend(((z ^ (z >> 31)) & MASK64).to_bytes(8, "little"))
    return bytes(out[:n])


def main():
    assert SRC.exists(), SRC
    tmp = Path(tempfile.mkdtemp(prefix="xmnpu_kgraph_runner_test_"))
    try:
        mock_c = tmp / "mock_libxnumd.c"
        mock_c.write_text(MOCK_LIB_C)
        mock_so = tmp / "libmockxnumd.so"
        run(["g++", "-shared", "-fPIC", "-O2", "-o", str(mock_so), str(mock_c)])
        runner = tmp / "xmnpu_kgraph_run_host"
        run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", str(SRC), "-ldl", "-o",
             str(runner)])
        elf = tmp / "dummy.elf"
        elf.write_bytes(b"\x7fELF" + b"\0" * 124)
        inp = tmp / "in.bin"
        inp.write_bytes(bytes((i * 37 + 11) & 0xff for i in range(16)))
        plan = tmp / "plan.xkg"
        plan.write_text(
            "buf in 16 in\n"
            "buf out 16 out\n"
            "buf tmp 8 zero\n"
            "node n0 dummy.elf k0 arg=ptr:in arg=ptr:out\n"
            "node n1 dummy.elf k1 arg=ptr:out arg=u32:7 deps=n0\n"
            "edge n0 n1\n"
        )
        base = [str(runner), "--lib", str(mock_so), "--elf-dir", str(tmp),
                "--plan", str(plan), "--in-file", "in:" + str(inp)]

        # 1) default path: no timing/quiet markers; existing logs present.
        out_def = tmp / "out_def.bin"
        p = run(base + ["--out-file", "out:" + str(out_def)])
        assert p.returncode == 0
        assert "plan:" in p.stdout and "node n0" in p.stdout and "alloc " in p.stdout
        assert "midaGraphCreate" in p.stdout and "midaGraphAddKernelNode" in p.stdout
        assert "midaGraphAddDependencies" in p.stdout
        assert "midaGraphInstantiate" in p.stdout and "LaunchGraphAsync" in p.stdout
        assert "\nbuf " in p.stdout and "wrote " in p.stdout
        assert "TIMING " not in p.stdout and "QUIET mode" not in p.stdout
        out_bytes = out_def.read_bytes()
        assert out_bytes == b"\x55" * 16, out_bytes.hex()

        # 2) --timing: adds exactly one JSON TIMING line; other lines structurally equal.
        out_tim = out_def
        p2 = run(base + ["--out-file", "out:" + str(out_tim), "--timing"])
        assert p2.returncode == 0
        tls = timing_lines(p2.stdout)
        assert len(tls) == 1, tls
        t = tls[0]
        assert t["schema"] == "xmnpu.runner.timing.v1"
        assert t["job"] == 0 and t["rc"] == 0 and t["quiet"] is False
        assert t["fnv_skipped"] is False
        assert t["total_ms"] >= 0 and t["upload_ms"] == 0.0
        for k in ["plan_parse", "alloc", "alloc_init", "input_load", "module_load", "build",
                  "inspect", "instantiate", "launch", "stream_sync", "device_sync",
                  "post_fnv", "dump", "write", "graph_destroy", "buffer_free", "mod_unload"]:
            assert k in t["phases"], k
            assert set(t["phases"][k]) == {"ms", "calls", "bytes"}, k
        c = t["counters"]
        assert c["nodes"] == 2 and c["edges"] == 1 and c["bufs"] == 3
        assert c["segments"] == 1 and c["inst_calls"] == 1 and c["launch_calls"] == 1
        assert c["mod_loads"] == 1 and c["elf_bytes"] == 128
        assert c["alloc_calls"] >= 3 and c["alloc_req_bytes"] >= 40
        assert c["input_files"] == 1 and c["input_read_bytes"] == 16
        assert c["input_write_bytes"] == 16
        assert c["fnv_buffers"] == 3 and c["fnv_bytes"] == 40 and c["fnv_skipped"] == 0
        assert c["out_files"] == 1 and c["out_bytes"] == 16
        assert c["plan_lines"] >= 6 and c["plan_bytes"] > 0
        assert out_tim.read_bytes() == out_bytes
        # default vs timing: only TIMING line differs after normalizing values.
        stripped = "\n".join(ln for ln in p2.stdout.splitlines()
                             if not ln.startswith("TIMING ")) + "\n"
        assert norm(stripped) == norm(p.stdout), (stripped, p.stdout)

        # 3) --quiet: suppress big logs + skip fnv; explicit marker; outputs unchanged.
        out_q = tmp / "out_q.bin"
        p3 = run(base + ["--out-file", "out:" + str(out_q), "--quiet"])
        assert p3.returncode == 0
        assert "QUIET mode:" in p3.stdout
        assert "buf-summary skipped (--quiet): 3 non-alias buffers" in p3.stdout
        assert "plan:" in p3.stdout and "graph-launch" in p3.stdout and "wrote " in p3.stdout
        for bad in ["\nnode ", "\nalloc ", "\nmidaGraphCreate", "\nmidaGraphAddKernelNode",
                    "\nmidaGraphAddDependencies", "\nmidaGraphInstantiate", "\nbuf "]:
            assert bad not in p3.stdout, bad
        assert "fnv64=" not in p3.stdout
        assert out_q.read_bytes() == out_bytes

        # 4) --quiet --timing: JSON says skipped; no fnv phase work; output unchanged.
        out_qt = tmp / "out_qt.bin"
        p4 = run(base + ["--out-file", "out:" + str(out_qt), "--quiet", "--timing"])
        assert p4.returncode == 0
        t4 = timing_lines(p4.stdout)[0]
        assert t4["quiet"] is True and t4["fnv_skipped"] is True
        assert t4["phases"]["post_fnv"] == {"ms": 0.0, "calls": 0, "bytes": 0}
        assert t4["counters"]["fnv_skipped"] == 1
        assert t4["counters"]["fnv_buffers"] == 0 and t4["counters"]["fnv_bytes"] == 0
        assert t4["counters"]["out_files"] == 1 and t4["counters"]["out_bytes"] == 16
        assert out_qt.read_bytes() == out_bytes
        assert "buf-summary skipped" in p4.stdout

        # 5) --iters 2: timing counts 2 instantiations/launches; default summary intact.
        p5 = run(base + ["--iters", "2", "--timing"])
        t5 = timing_lines(p5.stdout)[0]
        assert t5["counters"]["inst_calls"] == 2 and t5["counters"]["launch_calls"] == 2
        assert t5["counters"]["segments"] == 2
        assert "graph-launch nodes=2 iters=2" in p5.stdout

        # 6) batch: one Rt; modules resident across jobs; per-job TIMING + BATCH_TIMING.
        batch = tmp / "batch.txt"
        in_list = tmp / "in_list.txt"
        in_list.write_text("in %s\n" % inp)
        out_list1 = tmp / "out_list1.txt"
        out_list2 = tmp / "out_list2.txt"
        out1 = tmp / "batch1.bin"
        out2 = tmp / "batch2.bin"
        out_list1.write_text("out %s\n" % out1)
        out_list2.write_text("out %s\n" % out2)
        batch.write_text(
            "plan=%s in_list=%s out_list=%s elf_dir=%s\n"
            "plan=%s in_list=%s out_list=%s elf_dir=%s\n" %
            (plan, in_list, out_list1, tmp, plan, in_list, out_list2, tmp))
        p6 = run([str(runner), "--lib", str(mock_so), "--batch", str(batch), "--timing"])
        t6 = timing_lines(p6.stdout)
        assert len(t6) == 2, t6
        assert t6[0]["job"] == 1 and t6[1]["job"] == 2
        assert t6[0]["counters"]["mod_loads"] == 1
        assert t6[1]["counters"]["mod_loads"] == 0
        assert "BATCH_TIMING " in p6.stdout and '"jobs":2' in p6.stdout
        assert "BATCH_DONE jobs=2" in p6.stdout
        assert out1.read_bytes() == out_bytes and out2.read_bytes() == out_bytes

        # 7) --help lists new flags.
        ph = run([str(runner), "--help"])
        assert "--timing" in ph.stdout and "--quiet" in ph.stdout

        # 8) R1 --reuse: emulated kernels, one graph/instantiate/module/buf set,
        #    frame outputs identical, timing schemas/counters coherent.
        r1_plan = tmp / "r1_plan.xkg"
        r1_plan.write_text(
            "buf tmp 16 zero\n"
            "buf out 16 out\n"
            "node n0 dummy.elf k2 arg=ptr:tmp\n"
            "node n1 dummy.elf k0 arg=ptr:tmp arg=ptr:out deps=n0\n"
            "edge n0 n1\n")
        env = dict(os.environ)
        env["MOCK_EMULATE"] = "1"
        stats_path = tmp / "stats_reuse.json"
        env["MOCK_STATS_PATH"] = str(stats_path)
        base_r1 = [str(runner), "--lib", str(mock_so), "--elf-dir", str(tmp),
                   "--plan", str(r1_plan)]
        expected = b"\x01" + b"\x00" * 15
        out_one = tmp / "r1_one.bin"
        p_one = run(base_r1 + ["--out-file", "out:" + str(out_one)], env=env)
        assert p_one.returncode == 0 and out_one.read_bytes() == expected
        out_tmpl = tmp / "r1_{frame}.bin"
        p8 = run(base_r1 + ["--out-file", "out:" + str(out_tmpl), "--reuse", "2",
                            "--timing"], env=env)
        assert p8.returncode == 0
        assert (tmp / "r1_0.bin").read_bytes() == expected
        assert (tmp / "r1_1.bin").read_bytes() == expected
        frames = json_lines(p8.stdout, "FRAME_TIMING ")
        rt = json_lines(p8.stdout, "REUSE_TIMING ")
        assert len(frames) == 2 and len(rt) == 1, (frames, rt)
        assert [f["frame"] for f in frames] == [0, 1]
        for f in frames:
            assert f["schema"] == "xmnpu.runner.frame_timing.v1"
            assert f["rc"] == 0 and f["quiet"] is False
            assert "reset" in f["phases"] and f["phases"]["reset"]["calls"] == 1
            assert f["phases"]["input_load"]["calls"] == 1
            assert f["counters"]["input_files"] == 0
            assert f["counters"]["launch_calls"] == 1
        assert frames[0]["counters"]["inst_calls"] == 1
        assert frames[0]["counters"]["mod_loads"] == 1
        assert frames[0]["counters"]["alloc_calls"] == 2
        assert frames[1]["counters"]["inst_calls"] == 0
        assert frames[1]["counters"]["mod_loads"] == 0
        assert frames[1]["counters"]["alloc_calls"] == 0
        r = rt[0]
        assert r["schema"] == "xmnpu.runner.reuse_timing.v1"
        assert r["frames"] == 2 and r["segments"] == 1 and r["rc"] == 0
        assert len(r["frame_total_ms"]) == 2
        assert r["counters"]["inst_calls"] == 1
        assert r["counters"]["launch_calls"] == 2
        assert r["counters"]["mod_loads"] == 1
        assert r["counters"]["alloc_calls"] == 2
        assert r["counters"]["graph_nodes"] == 2
        assert r["counters"]["graph_deps"] == 1
        assert "REUSE mode: frames=2 segments=1" in p8.stdout
        assert p8.stdout.count("midaGraphCreate ->") == 1
        assert p8.stdout.count("midaGraphInstantiate ->") == 1
        assert p8.stdout.count("midaGraphAddKernelNode") == 2
        assert p8.stdout.count("LaunchGraphAsync=") == 2
        st = read_mock_stats(stats_path)
        assert st["g_create"] == 1 and st["g_add"] == 2 and st["g_inst"] == 1
        assert st["g_launch"] == 2 and st["g_destroy"] == 1 and st["exec_destroy"] == 1
        assert st["mod_loads"] == 1 and st["mod_unloads"] == 1
        assert st["mem_alloc"] == 2 and st["mem_free"] == 2

        # 9) --split-nodes 1: 2 segments built once, launched each frame; fallback out names.
        out_split = tmp / "r1_split.bin"
        p9 = run(base_r1 + ["--out-file", "out:" + str(out_split), "--split-nodes", "1",
                            "--reuse", "2", "--timing"], env=env)
        assert p9.returncode == 0
        assert out_split.read_bytes() == expected
        assert (tmp / "r1_split.bin.frame1").read_bytes() == expected
        r9 = json_lines(p9.stdout, "REUSE_TIMING ")[0]
        assert r9["segments"] == 2 and r9["frames"] == 2
        assert r9["counters"]["inst_calls"] == 2
        assert r9["counters"]["launch_calls"] == 4
        assert r9["counters"]["graph_nodes"] == 2
        assert p9.stdout.count("midaGraphCreate ->") == 2
        assert p9.stdout.count("midaGraphInstantiate ->") == 2
        assert p9.stdout.count("LaunchGraphAsync=") == 4

        # 10) input buffers are reset+reloaded each frame; --serve alias; --quiet suppresses
        #     post-run buf scan but still writes outputs and frame timing.
        r1_in_plan = tmp / "r1_in.xkg"
        r1_in_plan.write_text(
            "buf in 16 in\n"
            "buf out 16 out\n"
            "node n0 dummy.elf k0 arg=ptr:in arg=ptr:out\n")
        base_in = [str(runner), "--lib", str(mock_so), "--elf-dir", str(tmp),
                   "--plan", str(r1_in_plan), "--in-file", "in:" + str(inp)]
        out_in_one = tmp / "r1_in_one.bin"
        p10a = run(base_in + ["--out-file", "out:" + str(out_in_one)], env=env)
        assert p10a.returncode == 0 and out_in_one.read_bytes() == inp.read_bytes()
        out_in_tmpl = tmp / "r1_in_{frame}.bin"
        stats_q = tmp / "stats_in.json"
        env_q = dict(env)
        env_q["MOCK_STATS_PATH"] = str(stats_q)
        p10 = run(base_in + ["--out-file", "out:" + str(out_in_tmpl), "--serve", "3",
                             "--quiet", "--timing"], env=env_q)
        assert p10.returncode == 0
        for k in range(3):
            assert (tmp / ("r1_in_%d.bin" % k)).read_bytes() == inp.read_bytes()
        assert "QUIET mode:" in p10.stdout and "buf-summary skipped" in p10.stdout
        for bad in ["\nnode ", "\nalloc ", "\nbuf ", "fnv64="]:
            assert bad not in p10.stdout, bad
        f10 = json_lines(p10.stdout, "FRAME_TIMING ")
        r10 = json_lines(p10.stdout, "REUSE_TIMING ")[0]
        assert len(f10) == 3 and r10["frames"] == 3
        for f in f10:
            assert f["quiet"] is True and f["fnv_skipped"] is True
            assert f["phases"]["post_fnv"] == {"ms": 0.0, "calls": 0, "bytes": 0}
            assert f["phases"]["reset"]["calls"] == 1
            assert f["phases"]["input_load"]["calls"] == 1
            assert f["counters"]["input_files"] == 1
            assert f["counters"]["input_read_bytes"] == 16
            assert f["counters"]["input_write_bytes"] == 16
            assert f["counters"]["fnv_buffers"] == 0 and f["counters"]["fnv_skipped"] == 1
        assert r10["counters"]["launch_calls"] == 3
        assert r10["counters"]["mod_loads"] == 1
        st10 = read_mock_stats(stats_q)
        assert st10["g_inst"] == 1 and st10["g_launch"] == 3
        assert st10["mod_loads"] == 1 and st10["mod_unloads"] == 1

        # 11) failure cleanup: instantiate/launch failure destroys graphs/execs, frees bufs,
        #     unloads modules, and returns non-zero; no frame outputs written.
        r1_one_plan = tmp / "r1_one.xkg"
        r1_one_plan.write_text(
            "buf in 16 in\n"
            "buf out 16 out\n"
            "node n0 dummy.elf k0 arg=ptr:in arg=ptr:out\n")
        base_fail = [str(runner), "--lib", str(mock_so), "--elf-dir", str(tmp),
                     "--plan", str(r1_one_plan), "--in-file", "in:" + str(inp),
                     "--reuse", "2", "--timing"]
        stats_fi = tmp / "stats_fail_inst.json"
        env_fi = dict(env)
        env_fi["MOCK_FAIL_INSTANTIATE"] = "1"
        env_fi["MOCK_STATS_PATH"] = str(stats_fi)
        p11a = run(base_fail + ["--out-file", "out:" + str(tmp / "r1_fail_a_{frame}.bin")],
                   check=False, env=env_fi)
        assert p11a.returncode == 7, (p11a.returncode, p11a.stdout, p11a.stderr)
        st_fi = read_mock_stats(stats_fi)
        assert st_fi["g_create"] == 1 and st_fi["g_inst"] == 1
        assert st_fi["g_destroy"] == 1 and st_fi["exec_destroy"] == 0
        assert st_fi["mem_alloc"] == 2 and st_fi["mem_free"] == 2
        assert st_fi["mod_loads"] == 1 and st_fi["mod_unloads"] == 1
        stats_fl = tmp / "stats_fail_launch.json"
        env_fl = dict(env)
        env_fl["MOCK_FAIL_LAUNCH"] = "1"
        env_fl["MOCK_STATS_PATH"] = str(stats_fl)
        p11b = run(base_fail + ["--out-file", "out:" + str(tmp / "r1_fail_b_{frame}.bin")],
                   check=False, env=env_fl)
        assert p11b.returncode == 8, (p11b.returncode, p11b.stdout, p11b.stderr)
        st_fl = read_mock_stats(stats_fl)
        assert st_fl["g_create"] == 1 and st_fl["g_inst"] == 1 and st_fl["g_launch"] == 1
        assert st_fl["g_destroy"] == 1 and st_fl["exec_destroy"] == 1
        assert st_fl["mem_alloc"] == 2 and st_fl["mem_free"] == 2
        assert st_fl["mod_loads"] == 1 and st_fl["mod_unloads"] == 1
        assert not list(tmp.glob("r1_fail_*_0.bin"))

        # 12) option conflicts and --help advertise R1 flags.
        pc1 = run([str(runner), "--reuse", "2", "--iters", "2", "--plan", str(plan),
                   "--lib", str(mock_so)], check=False)
        assert pc1.returncode == 2 and "requires --iters 1" in pc1.stderr
        pc2 = run([str(runner), "--reuse", "2", "--batch", str(batch),
                   "--lib", str(mock_so)], check=False)
        assert pc2.returncode == 2 and "mutually exclusive" in pc2.stderr
        ph2 = run([str(runner), "--help"])
        assert "--reuse" in ph2.stdout and "--serve" in ph2.stdout
        assert "--reuse-progress" in ph2.stdout and "--reuse-preload" in ph2.stdout

        # 13) R1 diagnostics: --reuse-progress emits unbuffered stderr markers;
        #     --reuse-preload loads in-files before graph creation and frame 0
        #     skips reset/load (frame 1 still resets+loads).
        out_pb = tmp / "r1_pb_{frame}.bin"
        stats_pb = tmp / "stats_preload.json"
        env_pb = dict(env)
        env_pb["MOCK_STATS_PATH"] = str(stats_pb)
        p13 = run(base_in + ["--out-file", "out:" + str(out_pb), "--reuse", "2",
                             "--reuse-progress", "--reuse-preload", "--timing",
                             "--quiet"], env=env_pb)
        assert p13.returncode == 0, (p13.stdout, p13.stderr)
        for k in range(2):
            assert (tmp / ("r1_pb_%d.bin" % k)).read_bytes() == inp.read_bytes()
        for marker in ["R1P preload in-files start", "R1P preload in-files done",
                       "R1P prepare start nodes=1", "R1P prepare done",
                       "R1P create start nodes=1", "R1P seg=0 start=0 len=1 graph_created",
                       "R1P seg=0 nodes_added=1", "R1P seg=0 instantiate start",
                       "R1P seg=0 instantiated rc=0", "R1P create done segments=1",
                       "R1P frame=0 start preloaded=1", "R1P frame=0 launch start",
                       "R1P frame=1 start preloaded=0"]:
            assert marker in p13.stderr, (marker, p13.stderr)
        f13 = json_lines(p13.stdout, "FRAME_TIMING ")
        assert len(f13) == 2
        assert f13[0]["phases"]["reset"]["calls"] == 0
        assert f13[0]["phases"]["input_load"]["calls"] == 1  # preload before frame 0
        assert f13[0]["counters"]["input_files"] == 1
        assert f13[1]["phases"]["reset"]["calls"] == 1
        assert f13[1]["phases"]["input_load"]["calls"] == 1
        st13 = read_mock_stats(stats_pb)
        assert st13["g_create"] == 1 and st13["g_inst"] == 1 and st13["g_launch"] == 2

        # 14) R1c --reuse-subgraph: one subgraph per segment, add-order execution,
        #     O(1) handles/segment (no per-node midaGraphAddKernelNode).
        out_sg = tmp / "r1_sg_{frame}.bin"
        stats_sg = tmp / "stats_subgraph.json"
        env_sg = dict(env)
        env_sg["MOCK_STATS_PATH"] = str(stats_sg)
        p14 = run(base_r1 + ["--out-file", "out:" + str(out_sg), "--reuse", "2",
                             "--reuse-subgraph", "--reuse-progress", "--timing"],
                  env=env_sg)
        assert p14.returncode == 0, (p14.stdout, p14.stderr)
        for k in range(2):
            assert (tmp / ("r1_sg_%d.bin" % k)).read_bytes() == expected
        assert "midaGraphCreate" not in p14.stdout
        assert "midaGraphAddKernelNode" not in p14.stdout
        assert "midaGraphInstantiate" not in p14.stdout
        assert p14.stdout.count("midaSubgraphCreate ->") == 1
        assert p14.stdout.count("midaSubgraphAddKernelNode") == 2
        assert p14.stdout.count("midaSubgraphAddBarrierNode") == 2
        assert p14.stdout.count("midaSubgraphAddCacheFlushNode") == 2
        assert p14.stdout.count("midaSubgraphInstantiate ->") == 1
        assert p14.stdout.count("LaunchSubgraphAsync=") == 2
        assert "LaunchGraphAsync=" not in p14.stdout
        assert "REUSE mode: frames=2 segments=1 (subgraphs/execs/buffers/modules reused" in p14.stdout
        for marker in ["R1P create start nodes=2 split=2 subgraph=1",
                       "R1P seg=0 start=0 len=2 subgraph_created",
                       "R1P seg=0 nodes_added=2",
                       "R1P seg=0 nodes_added=2 barriers_added=2 cache_flushes_added=2",
                       "R1P seg=0 budget ok",
                       "R1P seg=0 instantiate start",
                       "R1P seg=0 instantiated rc=0",
                       "R1P create done segments=1"]:
            assert marker in p14.stderr, (marker, p14.stderr)
        r14 = json_lines(p14.stdout, "REUSE_TIMING ")[0]
        assert r14["segments"] == 1 and r14["frames"] == 2
        assert r14["counters"]["inst_calls"] == 1
        assert r14["counters"]["launch_calls"] == 2
        assert r14["counters"]["mod_loads"] == 1
        assert r14["counters"]["graph_nodes"] == 2
        assert r14["counters"]["graph_deps"] == 0
        st_sg = read_mock_stats(stats_sg)
        assert st_sg["g_create"] == 0 and st_sg["g_add"] == 0 and st_sg["g_inst"] == 0
        assert st_sg["g_launch"] == 0 and st_sg["g_destroy"] == 0 and st_sg["exec_destroy"] == 0
        assert st_sg["s_create"] == 1 and st_sg["s_add"] == 2 and st_sg["s_inst"] == 1
        assert st_sg["s_barrier"] == 2 and st_sg["s_cache_flush"] == 2
        assert st_sg["s_launch"] == 2 and st_sg["s_destroy"] == 1 and st_sg["s_exec_destroy"] == 1
        assert st_sg["mod_loads"] == 1 and st_sg["mod_unloads"] == 1
        assert st_sg["mem_alloc"] == 2 and st_sg["mem_free"] == 2
        # split segments: each segment is its own subgraph/exec; 2 launches per frame.
        stats_sg2 = tmp / "stats_subgraph_split.json"
        env_sg2 = dict(env)
        env_sg2["MOCK_STATS_PATH"] = str(stats_sg2)
        p14s = run(base_r1 + ["--out-file", "out:" + str(tmp / "r1_sgs_{frame}.bin"),
                              "--split-nodes", "1", "--reuse", "2", "--reuse-subgraph",
                              "--timing"], env=env_sg2)
        assert p14s.returncode == 0, (p14s.stdout, p14s.stderr)
        for k in range(2):
            assert (tmp / ("r1_sgs_%d.bin" % k)).read_bytes() == expected
        r14s = json_lines(p14s.stdout, "REUSE_TIMING ")[0]
        assert r14s["segments"] == 2
        assert r14s["counters"]["inst_calls"] == 2
        assert r14s["counters"]["launch_calls"] == 4
        assert p14s.stdout.count("midaSubgraphCreate ->") == 2
        assert p14s.stdout.count("LaunchSubgraphAsync=") == 4
        st_sg2 = read_mock_stats(stats_sg2)
        assert st_sg2["s_create"] == 2 and st_sg2["s_add"] == 2 and st_sg2["s_inst"] == 2
        assert st_sg2["s_barrier"] == 2 and st_sg2["s_cache_flush"] == 2
        assert st_sg2["s_launch"] == 4 and st_sg2["s_destroy"] == 2
        assert st_sg2["s_exec_destroy"] == 2
        # subgraph instantiate failure: clean teardown (sub destroyed, no exec leak).
        stats_sgf = tmp / "stats_subgraph_fail.json"
        env_sgf = dict(env)
        env_sgf["MOCK_STATS_PATH"] = str(stats_sgf)
        env_sgf["MOCK_FAIL_SUB_INSTANTIATE"] = "1"
        p14f = run(base_r1 + ["--out-file", "out:" + str(tmp / "r1_sgf_{frame}.bin"),
                              "--reuse", "2", "--reuse-subgraph"], check=False, env=env_sgf)
        assert p14f.returncode == 7, (p14f.returncode, p14f.stdout, p14f.stderr)
        st_sgf = read_mock_stats(stats_sgf)
        assert st_sgf["s_create"] == 1 and st_sgf["s_inst"] == 1 and st_sgf["s_destroy"] == 1
        assert st_sgf["s_exec_destroy"] == 0 and st_sgf["s_launch"] == 0
        assert st_sgf["mem_alloc"] == 2 and st_sgf["mem_free"] == 2
        assert st_sgf["mod_loads"] == 1 and st_sgf["mod_unloads"] == 1
        assert not list(tmp.glob("r1_sgf_*_0.bin"))

        # 15) R1c handle-budget preflight: graph mode refuses *before* instantiate
        #     (exit 12, graph destroyed, no dangling driver objects); --reuse-subgraph
        #     is self-checked in main; --help advertises the new flags.
        stats_b = tmp / "stats_budget.json"
        env_b = dict(env)
        env_b["MOCK_STATS_PATH"] = str(stats_b)
        p15 = run(base_r1 + ["--out-file", "out:" + str(tmp / "r1_b_{frame}.bin"),
                             "--reuse", "2", "--reuse-fd-budget", "1",
                             "--reuse-progress", "--timing"], check=False, env=env_b)
        assert p15.returncode == 12, (p15.returncode, p15.stdout, p15.stderr)
        assert "reuse handle budget exceeded before segment 0" in p15.stderr
        assert "budget_refused" in p15.stderr
        assert "Budget" not in p15.stdout and "budget" not in p15.stdout
        st_b = read_mock_stats(stats_b)
        assert st_b["g_create"] == 1 and st_b["g_add"] == 2
        assert st_b["g_inst"] == 0 and st_b["g_launch"] == 0 and st_b["exec_destroy"] == 0
        assert st_b["g_destroy"] == 1
        assert st_b["mem_alloc"] == 2 and st_b["mem_free"] == 2
        assert st_b["mod_loads"] == 1 and st_b["mod_unloads"] == 1
        # budget override high enough -> normal run
        stats_b2 = tmp / "stats_budget_ok.json"
        env_b2 = dict(env)
        env_b2["MOCK_STATS_PATH"] = str(stats_b2)
        p15b = run(base_r1 + ["--out-file", "out:" + str(tmp / "r1_bo_{frame}.bin"),
                              "--reuse", "2", "--reuse-fd-budget", "100000"], env=env_b2)
        assert p15b.returncode == 0, (p15b.stdout, p15b.stderr)
        assert (tmp / "r1_bo_0.bin").read_bytes() == expected
        p15c = run(base_r1 + ["--reuse-subgraph"], check=False)
        assert p15c.returncode == 2 and "requires --reuse/--serve" in p15c.stderr
        ph3 = run([str(runner), "--help"])
        assert "--reuse-subgraph" in ph3.stdout and "--reuse-fd-budget" in ph3.stdout

        # 16) R2 --reuse-stream: buffers/modules/parsed plan resident, segment graph+exec
        #     rebuilt inside every frame; outputs identical; timing/counters coherent.
        out_r2 = tmp / "r2_{frame}.bin"
        stats_r2 = tmp / "stats_r2.json"
        env_r2 = dict(env)
        env_r2["MOCK_STATS_PATH"] = str(stats_r2)
        p16 = run(base_r1 + ["--out-file", "out:" + str(out_r2), "--reuse", "2",
                             "--reuse-stream", "--reuse-progress", "--timing"], env=env_r2)
        assert p16.returncode == 0, (p16.stdout, p16.stderr)
        for k in range(2):
            assert (tmp / ("r2_%d.bin" % k)).read_bytes() == expected
        assert p16.stdout.count("midaGraphCreate ->") == 2
        assert p16.stdout.count("midaGraphInstantiate ->") == 2
        assert p16.stdout.count("LaunchGraphAsync=") == 2
        assert "REUSE mode: frames=2 segments=1 (R2 stream" in p16.stdout
        for marker in ["R2P prepare start nodes=2 edges=1",
                       "R2P stream setup start nodes=2 split=2",
                       "R2P stream setup done segments=1",
                       "R2P frame=0 seg=0 start=0 len=2 build start",
                       "R2P frame=0 seg=0 graph_created",
                       "R2P frame=0 seg=0 nodes_added=2",
                       "R2P seg=0 budget ok",
                       "R2P frame=0 seg=0 instantiate start",
                       "R2P frame=0 seg=0 instantiated rc=0",
                       "R2P frame=0 seg=0 launch start",
                       "R2P frame=0 seg=0 done launch_rc=0",
                       "R2P frame=1 seg=0 graph_created",
                       "R2P frame=1 seg=0 done launch_rc=0"]:
            assert marker in p16.stderr, (marker, p16.stderr)
        f16 = json_lines(p16.stdout, "FRAME_TIMING ")
        r16 = json_lines(p16.stdout, "REUSE_TIMING ")[0]
        assert len(f16) == 2 and r16["frames"] == 2 and r16["segments"] == 1
        for fi, f in enumerate(f16):
            assert f["rc"] == 0
            assert f["phases"]["build"]["calls"] == 1 + (1 if fi == 0 else 0)
            assert f["phases"]["instantiate"]["calls"] == 1
            assert f["phases"]["launch"]["calls"] == 1
            assert f["phases"]["stream_sync"]["calls"] == 1
            assert f["phases"]["device_sync"]["calls"] == 1
            assert f["phases"]["graph_destroy"]["calls"] == 1
            assert f["counters"]["segments"] == 1
            assert f["counters"]["inst_calls"] == 1
            assert f["counters"]["launch_calls"] == 1
            assert f["counters"]["graph_nodes"] == 2
            assert f["counters"]["graph_deps"] == 1
        assert f16[0]["counters"]["mod_loads"] == 1 and f16[0]["counters"]["alloc_calls"] == 2
        assert f16[1]["counters"]["mod_loads"] == 0 and f16[1]["counters"]["alloc_calls"] == 0
        assert r16["counters"]["inst_calls"] == 2
        assert r16["counters"]["launch_calls"] == 2
        assert r16["counters"]["graph_nodes"] == 4
        assert r16["counters"]["graph_deps"] == 2
        assert r16["counters"]["mod_loads"] == 1
        assert r16["counters"]["alloc_calls"] == 2
        st_r2 = read_mock_stats(stats_r2)
        assert st_r2["g_create"] == 2 and st_r2["g_add"] == 4 and st_r2["g_inst"] == 2
        assert st_r2["g_launch"] == 2 and st_r2["g_destroy"] == 2 and st_r2["exec_destroy"] == 2
        assert st_r2["mod_loads"] == 1 and st_r2["mod_unloads"] == 1
        assert st_r2["mem_alloc"] == 2 and st_r2["mem_free"] == 2
        # split segments: each frame rebuilds 2 graphs/execs; cross-segment edge dropped
        # (sequential per-segment launch+sync provides ordering, as in R0).
        stats_r2s = tmp / "stats_r2_split.json"
        env_r2s = dict(env)
        env_r2s["MOCK_STATS_PATH"] = str(stats_r2s)
        p16s = run(base_r1 + ["--out-file", "out:" + str(tmp / "r2s_{frame}.bin"),
                              "--reuse", "2", "--reuse-stream", "--split-nodes", "1",
                              "--timing"], env=env_r2s)
        assert p16s.returncode == 0, (p16s.stdout, p16s.stderr)
        for k in range(2):
            assert (tmp / ("r2s_%d.bin" % k)).read_bytes() == expected
        f16s = json_lines(p16s.stdout, "FRAME_TIMING ")
        r16s = json_lines(p16s.stdout, "REUSE_TIMING ")[0]
        assert r16s["segments"] == 2
        assert r16s["counters"]["inst_calls"] == 4
        assert r16s["counters"]["launch_calls"] == 4
        assert r16s["counters"]["graph_nodes"] == 4
        assert r16s["counters"]["graph_deps"] == 0
        for fi, f in enumerate(f16s):
            assert f["counters"]["segments"] == 2
            assert f["phases"]["build"]["calls"] == 2 + (1 if fi == 0 else 0)
            assert f["phases"]["instantiate"]["calls"] == 2
            assert f["phases"]["graph_destroy"]["calls"] == 2
            assert f["counters"]["graph_nodes"] == 2
        st_r2s = read_mock_stats(stats_r2s)
        assert st_r2s["g_create"] == 4 and st_r2s["g_add"] == 4 and st_r2s["g_inst"] == 4
        assert st_r2s["g_launch"] == 4 and st_r2s["g_destroy"] == 4
        assert st_r2s["exec_destroy"] == 4
        assert st_r2s["mod_loads"] == 1 and st_r2s["mod_unloads"] == 1
        assert st_r2s["mem_alloc"] == 2 and st_r2s["mem_free"] == 2

        # 17) R2 safety: budget refusal before instantiate (exit 12, graph destroyed),
        #     instantiate/launch failure cleanup, option conflicts, --help advertises flag.
        stats_r2b = tmp / "stats_r2_budget.json"
        env_r2b = dict(env)
        env_r2b["MOCK_STATS_PATH"] = str(stats_r2b)
        p17 = run(base_r1 + ["--out-file", "out:" + str(tmp / "r2b_{frame}.bin"),
                             "--reuse", "2", "--reuse-stream", "--reuse-fd-budget", "1",
                             "--reuse-progress", "--timing"], check=False, env=env_r2b)
        assert p17.returncode == 12, (p17.returncode, p17.stdout, p17.stderr)
        assert "R2P" in p17.stderr and "budget_refused" in p17.stderr
        st_r2b = read_mock_stats(stats_r2b)
        assert st_r2b["g_create"] == 1 and st_r2b["g_add"] == 2 and st_r2b["g_destroy"] == 1
        assert st_r2b["g_inst"] == 0 and st_r2b["g_launch"] == 0
        assert st_r2b["exec_destroy"] == 0
        assert st_r2b["mem_alloc"] == 2 and st_r2b["mem_free"] == 2
        assert st_r2b["mod_loads"] == 1 and st_r2b["mod_unloads"] == 1
        stats_r2f = tmp / "stats_r2_fail.json"
        env_r2f = dict(env)
        env_r2f["MOCK_STATS_PATH"] = str(stats_r2f)
        env_r2f["MOCK_FAIL_INSTANTIATE"] = "1"
        p17f = run(base_r1 + ["--out-file", "out:" + str(tmp / "r2f_{frame}.bin"),
                              "--reuse", "2", "--reuse-stream"], check=False, env=env_r2f)
        assert p17f.returncode == 7, (p17f.returncode, p17f.stdout, p17f.stderr)
        st_r2f = read_mock_stats(stats_r2f)
        assert st_r2f["g_create"] == 1 and st_r2f["g_inst"] == 1 and st_r2f["g_destroy"] == 1
        assert st_r2f["exec_destroy"] == 0 and st_r2f["g_launch"] == 0
        assert st_r2f["mem_alloc"] == 2 and st_r2f["mem_free"] == 2
        assert st_r2f["mod_loads"] == 1 and st_r2f["mod_unloads"] == 1
        assert not list(tmp.glob("r2f_*_0.bin"))
        stats_r2l = tmp / "stats_r2_faill.json"
        env_r2l = dict(env)
        env_r2l["MOCK_STATS_PATH"] = str(stats_r2l)
        env_r2l["MOCK_FAIL_LAUNCH"] = "1"
        p17l = run(base_r1 + ["--out-file", "out:" + str(tmp / "r2l_{frame}.bin"),
                              "--reuse", "2", "--reuse-stream"], check=False, env=env_r2l)
        assert p17l.returncode == 8, (p17l.returncode, p17l.stdout, p17l.stderr)
        st_r2l = read_mock_stats(stats_r2l)
        assert st_r2l["g_create"] == 1 and st_r2l["g_inst"] == 1 and st_r2l["g_launch"] == 1
        assert st_r2l["g_destroy"] == 1 and st_r2l["exec_destroy"] == 1
        assert st_r2l["mem_alloc"] == 2 and st_r2l["mem_free"] == 2
        assert st_r2l["mod_loads"] == 1 and st_r2l["mod_unloads"] == 1
        p17c = run(base_r1 + ["--reuse", "2", "--reuse-stream", "--reuse-subgraph"],
                   check=False)
        assert p17c.returncode == 2 and "mutually exclusive" in p17c.stderr
        p17d = run(base_r1 + ["--reuse-stream"], check=False)
        assert p17d.returncode == 2 and "requires --reuse/--serve" in p17d.stderr
        p17e = run(base_r1 + ["--reuse", "2", "--reuse-stream", "--clobber-after-add"],
                   check=False)
        assert p17e.returncode == 2 and "mutually exclusive" in p17e.stderr
        ph4 = run([str(runner), "--help"])
        assert "--reuse-stream" in ph4.stdout

        # 18) R2 multi-frame: --frames N (default 1, must agree with --reuse), per-frame
        #     seeded input rewrite (--frame-seed BASE -> BASE+k), frame output directories,
        #     success/end markers, module/buffer allocation only during setup, per-segment
        #     graph/exec release each frame, and failure cleanup mid-frame.
        seed_plan = tmp / "r2m_plan.xkg"
        seed_plan.write_text(
            "buf in 16 in\n"
            "buf out 16 out\n"
            "buf tmp 16 zero\n"
            "node n0 dummy.elf k0 arg=ptr:in arg=ptr:out\n"
            "node n1 dummy.elf k2 arg=ptr:tmp\n")
        seed_base = [str(runner), "--lib", str(mock_so), "--elf-dir", str(tmp),
                     "--plan", str(seed_plan), "--in-file", "in:" + str(inp)]
        seed_out_list = tmp / "r2m_out_list.txt"
        seed_out_list.write_text(
            "out %s\n" % (tmp / "r2m18" / "frame{frame}" / "frame{frame}_out.bin"))
        stats18 = tmp / "stats_r2m18.json"
        env18 = dict(env)
        env18["MOCK_STATS_PATH"] = str(stats18)
        p18 = run(seed_base + ["--out-list", str(seed_out_list), "--frames", "3",
                               "--reuse-stream", "--reuse-progress", "--timing",
                               "--quiet", "--split-nodes", "1", "--frame-seed", "100"],
                  env=env18)
        for k in range(3):
            got = (tmp / "r2m18" / ("frame%d" % k) / ("frame%d_out.bin" % k)).read_bytes()
            assert got == seeded_in_bytes(100 + k, str(inp), 16), (k, got.hex())
        assert "R2P frame=0 input seed=100 mode=seeded preloaded=0" in p18.stderr
        assert "R2P frame=1 input seed=101 mode=seeded preloaded=0" in p18.stderr
        assert "R2P frame=2 input seed=102 mode=seeded preloaded=0" in p18.stderr
        for k in range(3):
            assert ("R2P frame=%d done rc=0" % k) in p18.stderr
        assert "R2P frames done ok=3 requested=3 rc=0" in p18.stderr
        r2p18 = [ln for ln in p18.stderr.splitlines() if ln.startswith("R2P ")]
        assert r2p18[-1] == "R2P end frames_ok=3 requested=3 rc=0", r2p18[-3:]
        f18 = json_lines(p18.stdout, "FRAME_TIMING ")
        r18 = json_lines(p18.stdout, "REUSE_TIMING ")[0]
        assert len(f18) == 3 and r18["frames"] == 3 and r18["segments"] == 2
        for fi, f in enumerate(f18):
            assert f["rc"] == 0 and f["counters"]["segments"] == 2
            assert f["phases"]["instantiate"]["calls"] == 2
            assert f["phases"]["launch"]["calls"] == 2
            assert f["phases"]["graph_destroy"]["calls"] == 2
            assert f["counters"]["inst_calls"] == 2 and f["counters"]["launch_calls"] == 2
            assert f["counters"]["graph_nodes"] == 2 and f["counters"]["input_files"] == 1
            assert f["counters"]["input_write_bytes"] == 16
            if fi > 0:
                assert f["counters"]["mod_loads"] == 0
                assert f["counters"]["alloc_calls"] == 0
        assert f18[0]["counters"]["mod_loads"] == 1
        assert f18[0]["counters"]["alloc_calls"] == 3
        assert r18["counters"]["inst_calls"] == 6
        assert r18["counters"]["launch_calls"] == 6
        assert r18["counters"]["graph_nodes"] == 6
        assert r18["counters"]["mod_loads"] == 1 and r18["counters"]["alloc_calls"] == 3
        st18 = read_mock_stats(stats18)
        assert st18["g_create"] == 6 and st18["g_add"] == 6 and st18["g_inst"] == 6
        assert st18["g_launch"] == 6 and st18["g_destroy"] == 6 and st18["exec_destroy"] == 6
        assert st18["mod_loads"] == 1 and st18["mod_unloads"] == 1
        assert st18["mem_alloc"] == 3 and st18["mem_free"] == 3
        # N=2 with --frames and --reuse that agree (both reference the same 2 frames).
        out_list18b = tmp / "r2m_out_list_b.txt"
        out_list18b.write_text(
            "out %s\n" % (tmp / "r2m18b" / "frame{frame}" / "frame{frame}_out.bin"))
        stats18b = tmp / "stats_r2m18b.json"
        env18b = dict(env)
        env18b["MOCK_STATS_PATH"] = str(stats18b)
        p18b = run(seed_base + ["--out-list", str(out_list18b), "--frames", "2",
                                "--reuse", "2", "--reuse-stream", "--reuse-progress",
                                "--timing", "--split-nodes", "1", "--frame-seed", "7"],
                   env=env18b)
        for k in range(2):
            got = (tmp / "r2m18b" / ("frame%d" % k) / ("frame%d_out.bin" % k)).read_bytes()
            assert got == seeded_in_bytes(7 + k, str(inp), 16), (k, got.hex())
        assert "R2P frames done ok=2 requested=2 rc=0" in p18b.stderr
        st18b = read_mock_stats(stats18b)
        assert st18b["g_create"] == 4 and st18b["g_destroy"] == 4
        assert st18b["exec_destroy"] == 4 and st18b["mod_loads"] == 1
        assert st18b["mem_alloc"] == 3 and st18b["mem_free"] == 3
        # Option validation.
        p18_help = run([str(runner), "--help"])
        assert "--frames" in p18_help.stdout and "--frame-seed" in p18_help.stdout
        p18_bad = run(seed_base + ["--frames", "3", "--reuse", "2", "--reuse-stream"],
                      check=False)
        assert p18_bad.returncode == 2 and "disagrees" in p18_bad.stderr
        p18_bad2 = run(seed_base + ["--frame-seed", "1"], check=False)
        assert p18_bad2.returncode == 2 and "requires --frames" in p18_bad2.stderr
        # Failure at launch of frame 1 (third launch: two segments in frame 0): frame 0
        # output exists, frame 1 was not written, all created graphs/execs are destroyed.
        out_list18c = tmp / "r2m_out_list_c.txt"
        out_list18c.write_text(
            "out %s\n" % (tmp / "r2m18c" / "frame{frame}" / "frame{frame}_out.bin"))
        stats18c = tmp / "stats_r2m18c.json"
        env18c = dict(env)
        env18c["MOCK_STATS_PATH"] = str(stats18c)
        env18c["MOCK_FAIL_LAUNCH_AT"] = "3"
        p18c = run(seed_base + ["--out-list", str(out_list18c), "--frames", "2",
                                "--reuse-stream", "--reuse-progress", "--timing",
                                "--split-nodes", "1", "--frame-seed", "5"],
                   check=False, env=env18c)
        assert p18c.returncode == 8, (p18c.returncode, p18c.stdout, p18c.stderr)
        assert (tmp / "r2m18c" / "frame0" / "frame0_out.bin").read_bytes() == \
            seeded_in_bytes(5, str(inp), 16)
        assert not (tmp / "r2m18c" / "frame1").exists()
        assert "R2P frame=0 done rc=0" in p18c.stderr
        assert "R2P frame=1 launch done rc=8" in p18c.stderr
        assert "R2P frames done ok=1 requested=2 rc=8" in p18c.stderr
        r2p18c = [ln for ln in p18c.stderr.splitlines() if ln.startswith("R2P ")]
        assert r2p18c[-1] == "R2P end frames_ok=1 requested=2 rc=8"
        st18c = read_mock_stats(stats18c)
        assert st18c["g_create"] == 3 and st18c["g_add"] == 3 and st18c["g_inst"] == 3
        assert st18c["g_launch"] == 3 and st18c["g_destroy"] == 3
        assert st18c["exec_destroy"] == 3
        assert st18c["mem_alloc"] == 3 and st18c["mem_free"] == 3
        assert st18c["mod_loads"] == 1 and st18c["mod_unloads"] == 1
        # Failure at instantiate of frame 1 (third instantiate): no leak, exit 7.
        stats18d = tmp / "stats_r2m18d.json"
        env18d = dict(env)
        env18d["MOCK_STATS_PATH"] = str(stats18d)
        env18d["MOCK_FAIL_INSTANTIATE_AT"] = "3"
        p18d = run(seed_base + ["--frames", "2", "--reuse-stream", "--reuse-progress",
                                "--timing", "--split-nodes", "1", "--frame-seed", "5"],
                   check=False, env=env18d)
        assert p18d.returncode == 7, (p18d.returncode, p18d.stdout, p18d.stderr)
        assert "R2P frame=1 launch done rc=7" in p18d.stderr
        assert "R2P frames done ok=1 requested=2 rc=7" in p18d.stderr
        st18d = read_mock_stats(stats18d)
        assert st18d["g_create"] == 3 and st18d["g_add"] == 3 and st18d["g_inst"] == 3
        assert st18d["g_launch"] == 2 and st18d["g_destroy"] == 3
        assert st18d["exec_destroy"] == 2
        assert st18d["mem_alloc"] == 3 and st18d["mem_free"] == 3
        assert st18d["mod_loads"] == 1 and st18d["mod_unloads"] == 1

        # 19) R1c subgraph barrier fix A/B: a 4-node copy chain split into 2-node
        #     segments with the mock hazard model (barrier-free node groups execute
        #     in reverse, reading stale inputs).  With the default barrier per kernel
        #     node both frames are exact; the pre-fix behavior is reproduced with
        #     --reuse-subgraph-no-barrier (outputs stay at reset zeros), and a barrier
        #     add failure tears down the subgraph/buffers/modules cleanly.
        chain_plan = tmp / "r1c_barrier_chain.xkg"
        chain_plan.write_text(
            "buf a0 16 in\n"
            "buf a1 16 zero\n"
            "buf a2 16 zero\n"
            "buf a3 16 zero\n"
            "buf a4 16 out\n"
            "node n0 dummy.elf k0 arg=ptr:a0 arg=ptr:a1\n"
            "node n1 dummy.elf k0 arg=ptr:a1 arg=ptr:a2\n"
            "node n2 dummy.elf k0 arg=ptr:a2 arg=ptr:a3\n"
            "node n3 dummy.elf k0 arg=ptr:a3 arg=ptr:a4\n")
        chain_in = tmp / "r1c_barrier_in.bin"
        chain_in.write_bytes(bytes((i * 13 + 5) & 0xff for i in range(16)))
        chain_base = [str(runner), "--lib", str(mock_so), "--elf-dir", str(tmp),
                      "--plan", str(chain_plan), "--in-file", "a0:" + str(chain_in)]
        stats19 = tmp / "stats_r1c_barrier.json"
        env19 = dict(env)
        env19["MOCK_STATS_PATH"] = str(stats19)
        env19["MOCK_SUB_HAZARD_MODEL"] = "1"
        p19 = run(chain_base + ["--out-file", "a4:" + str(tmp / "r1c_barrier_{frame}.bin"),
                                "--reuse", "2", "--split-nodes", "2", "--reuse-subgraph",
                                "--reuse-progress", "--timing"], env=env19)
        for k in range(2):
            assert (tmp / ("r1c_barrier_%d.bin" % k)).read_bytes() == chain_in.read_bytes()
        assert p19.stdout.count("midaSubgraphAddKernelNode") == 4
        assert p19.stdout.count("midaSubgraphAddBarrierNode") == 4
        assert p19.stdout.count("midaSubgraphAddCacheFlushNode") == 4
        assert p19.stdout.count("midaSubgraphCreate ->") == 2
        for marker in ["R1P seg=0 nodes_added=2 barriers_added=2",
                       "R1P seg=1 nodes_added=2 barriers_added=2",
                       "R1P seg=0 nodes_added=2 barriers_added=2 cache_flushes_added=2",
                       "R1P create done segments=2"]:
            assert marker in p19.stderr, (marker, p19.stderr)
        st19 = read_mock_stats(stats19)
        assert st19["s_create"] == 2 and st19["s_add"] == 4 and st19["s_barrier"] == 4
        assert st19["s_cache_flush"] == 4
        assert st19["s_inst"] == 2 and st19["s_launch"] == 4
        assert st19["s_destroy"] == 2 and st19["s_exec_destroy"] == 2
        assert st19["g_create"] == 0 and st19["g_add"] == 0 and st19["g_inst"] == 0
        assert st19["g_launch"] == 0 and st19["g_destroy"] == 0
        assert st19["mem_alloc"] == 5 and st19["mem_free"] == 5
        assert st19["mod_loads"] == 1 and st19["mod_unloads"] == 1
        # Pre-fix A/B: no barriers => hazard model leaves the final buffer at its
        # reset value (zeros), exactly the chain1500 stale-read failure mode.
        stats19b = tmp / "stats_r1c_nobarrier.json"
        env19b = dict(env)
        env19b["MOCK_STATS_PATH"] = str(stats19b)
        env19b["MOCK_SUB_HAZARD_MODEL"] = "1"
        p19b = run(chain_base + ["--out-file", "a4:" + str(tmp / "r1c_nobarrier_{frame}.bin"),
                                 "--reuse", "2", "--split-nodes", "2", "--reuse-subgraph",
                                 "--reuse-progress", "--reuse-subgraph-no-barrier"],
                   env=env19b)
        for k in range(2):
            assert (tmp / ("r1c_nobarrier_%d.bin" % k)).read_bytes() == b"\x00" * 16
        assert "midaSubgraphAddBarrierNode" not in p19b.stdout
        assert "midaSubgraphAddCacheFlushNode" not in p19b.stdout
        assert "R1P seg=0 nodes_added=2 barriers_added=0" in p19b.stderr
        st19b = read_mock_stats(stats19b)
        assert st19b["s_create"] == 2 and st19b["s_add"] == 4 and st19b["s_barrier"] == 0
        assert st19b["s_cache_flush"] == 0
        assert st19b["s_inst"] == 2 and st19b["s_launch"] == 4
        # Barrier add failure: subgraph destroyed, no exec/launch, buffers/modules freed.
        stats19f = tmp / "stats_r1c_barrier_fail.json"
        env19f = dict(env)
        env19f["MOCK_STATS_PATH"] = str(stats19f)
        env19f["MOCK_SUB_HAZARD_MODEL"] = "1"
        env19f["MOCK_FAIL_SUB_BARRIER"] = "1"
        p19f = run(chain_base + ["--out-file", "a4:" + str(tmp / "r1c_bfail_{frame}.bin"),
                                 "--reuse", "1", "--split-nodes", "2", "--reuse-subgraph",
                                 "--reuse-progress"], check=False, env=env19f)
        assert p19f.returncode == 7, (p19f.returncode, p19f.stdout, p19f.stderr)
        st19f = read_mock_stats(stats19f)
        assert st19f["s_create"] == 1 and st19f["s_add"] == 1 and st19f["s_barrier"] == 1
        assert st19f["s_cache_flush"] == 0
        assert st19f["s_inst"] == 0 and st19f["s_launch"] == 0
        assert st19f["s_destroy"] == 1 and st19f["s_exec_destroy"] == 0
        assert st19f["mem_alloc"] == 5 and st19f["mem_free"] == 5
        assert st19f["mod_loads"] == 1 and st19f["mod_unloads"] == 1
        assert not list(tmp.glob("r1c_bfail_*_0.bin"))
        ph19 = run([str(runner), "--help"])
        assert "--reuse-subgraph-no-barrier" in ph19.stdout
        assert "--reuse-subgraph-no-cache-flush" in ph19.stdout
        p19g = run(chain_base + ["--reuse", "1", "--reuse-subgraph-no-barrier"],
                   check=False, env=env19)
        assert p19g.returncode == 2 and "requires --reuse-subgraph" in p19g.stderr
        # Cache flush A/B: barriers still order the 4-node chain, but the flush
        # nodes are absent at the driver boundary and the call count is zero.
        stats19c = tmp / "stats_r1c_nocacheflush.json"
        env19c = dict(env)
        env19c["MOCK_STATS_PATH"] = str(stats19c)
        env19c["MOCK_SUB_HAZARD_MODEL"] = "1"
        p19c = run(chain_base + ["--out-file", "a4:" + str(tmp / "r1c_nocf_{frame}.bin"),
                                 "--reuse", "2", "--split-nodes", "2", "--reuse-subgraph",
                                 "--reuse-progress", "--reuse-subgraph-no-cache-flush"],
                   env=env19c)
        for k in range(2):
            assert (tmp / ("r1c_nocf_%d.bin" % k)).read_bytes() == chain_in.read_bytes()
        assert "midaSubgraphAddBarrierNode" in p19c.stdout
        assert "midaSubgraphAddCacheFlushNode" not in p19c.stdout
        assert ("R1P seg=0 nodes_added=2 barriers_added=2 "
                "cache_flushes_added=0") in p19c.stderr
        st19c = read_mock_stats(stats19c)
        assert st19c["s_add"] == 4 and st19c["s_barrier"] == 4 and st19c["s_cache_flush"] == 0
        assert st19c["s_inst"] == 2 and st19c["s_launch"] == 4
        # Cache flush add failure: clean teardown, no instantiate/launch.
        stats19x = tmp / "stats_r1c_cffail.json"
        env19x = dict(env)
        env19x["MOCK_STATS_PATH"] = str(stats19x)
        env19x["MOCK_SUB_HAZARD_MODEL"] = "1"
        env19x["MOCK_FAIL_SUB_CACHE_FLUSH"] = "1"
        p19x = run(chain_base + ["--out-file", "a4:" + str(tmp / "r1c_cffail_{frame}.bin"),
                                 "--reuse", "1", "--split-nodes", "2", "--reuse-subgraph",
                                 "--reuse-progress"], check=False, env=env19x)
        assert p19x.returncode == 7, (p19x.returncode, p19x.stdout, p19x.stderr)
        st19x = read_mock_stats(stats19x)
        assert st19x["s_create"] == 1 and st19x["s_add"] == 1
        assert st19x["s_barrier"] == 1 and st19x["s_cache_flush"] == 1
        assert st19x["s_inst"] == 0 and st19x["s_launch"] == 0
        assert st19x["s_destroy"] == 1 and st19x["s_exec_destroy"] == 0
        assert st19x["mem_alloc"] == 5 and st19x["mem_free"] == 5
        assert st19x["mod_loads"] == 1 and st19x["mod_unloads"] == 1
        assert not list(tmp.glob("r1c_cffail_*_0.bin"))

        print("test_xmnpu_kgraph_runner_cli: 19/19 PASS")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
