// o3_perf_probe.cpp - O3 NPU performance profiler for FSR 4.1.2 Lite fg2 plans.
// Reuses tools/npu/src/xnnl_fg2_rt.cpp internals (included in same TU with main disabled).
//
// Subcommands:
//   snap
//   prefix <plan> [maxp] [cu] [perf] [iters]       per-op prefix cut timing
//   scan   <plan> <cu,cu..> <perf,perf..> [iters]  full graph config scan
//   full   <plan> <cu> <perf> [iters] [timeout]    full graph steady timing
//   longrun <plan> <cu> <perf> [dur_ms] [bucket_ms]  long-run thermal/freq sampling
//   nodecost <gather|quant> [N list]
//   convbench <tag> <H> <W> <IC> <OC> <KH> <KW> <S> <P> <outdt> <cu> <perf> <iters>
//   ddr
//
// Build:
//   $NDK/.../aarch64-linux-android35-clang++ -std=c++17 -O2 -fPIE -pie \
//     -Wl,--dynamic-linker=/system/bin/linker64 -Wl,--allow-shlib-undefined \
//     -Wl,-rpath,/vendor/lib64:/system/lib64 -ldl \
//     tools/npu/src/o3_perf_probe.cpp -o tools/npu/out/perf/o3_perf_probe

#define XNNLFG2_NO_MAIN
#include "xnnl_fg2_rt.cpp"

#include <algorithm>
#include <climits>
#include <dirent.h>
#include <map>
#include <pthread.h>
#include <sys/stat.h>
#include <fcntl.h>

// ---------------------------------------------------------------------------
// sysfs helpers (read-only)
// ---------------------------------------------------------------------------
static long long read_ll(const char *path, bool *ok = nullptr) {
    FILE *f = fopen(path, "r");
    if (!f) { if (ok) *ok = false; return -1; }
    long long v = -1;
    if (fscanf(f, "%lld", &v) != 1) v = -1;
    fclose(f);
    if (ok) *ok = (v >= 0);
    return v;
}

static const char *F_NPU  = "/sys/class/devfreq/npu_freq/cur_freq";
static const char *F_DDR  = "/sys/class/devfreq/ddr_devfreq/cur_freq";
static const char *F_L3   = "/sys/class/devfreq/l3_devfreq/cur_freq";
static const char *F_GPU  = "/sys/class/devfreq/gpufreq_core/cur_freq";

static std::vector<std::pair<std::string, std::string>> g_tz;
static void init_tz() {
    DIR *d = opendir("/sys/class/thermal");
    if (!d) return;
    struct dirent *e;
    while ((e = readdir(d))) {
        if (strncmp(e->d_name, "thermal_zone", 12)) continue;
        std::string base = std::string("/sys/class/thermal/") + e->d_name;
        FILE *f = fopen((base + "/type").c_str(), "r");
        char buf[80] = {0};
        if (f) { if (fgets(buf, sizeof buf, f)) {} fclose(f); }
        std::string tp(buf);
        while (!tp.empty() && (tp.back() == '\n' || tp.back() == ' ' || tp.back() == '\r')) tp.pop_back();
        if (tp == "npu-ss-max" || tp == "soc-thermal" || tp == "soc-hp" ||
            tp == "shell-thermal" || tp == "cpu-0" || tp == "gpu-ss-max" || tp == "batt_temp")
            g_tz.push_back({tp, base + "/temp"});
    }
    closedir(d);
}
static std::string temps_str() {
    std::string s;
    for (auto &p : g_tz) {
        long long v = read_ll(p.second.c_str());
        char b[80];
        snprintf(b, sizeof b, "%s=%.3f ", p.first.c_str(), v / 1000.0);
        s += b;
    }
    return s;
}
static std::string freq_str() {
    char b[160];
    snprintf(b, sizeof b, "npu=%lld ddr=%lld l3=%lld gpu=%lld",
             read_ll(F_NPU), read_ll(F_DDR), read_ll(F_L3), read_ll(F_GPU));
    return b;
}

// ---------------------------------------------------------------------------
// launch helpers
// ---------------------------------------------------------------------------
struct LT { int lr = -1, sr = -1; double t_launch = 0, t_sync = 0, t_tot = 0; };

static LT launch_x(void *exec, void *stream, uint32_t cu, uint32_t perf, uint32_t timeout) {
    midaLaunchConfig lc;
    memset(&lc, 0, sizeof lc);
    lc.cu_num = cu;
    lc.performance_level = perf;
    lc.ddr_ratio = 1.0f;
    lc.fw_timeout = timeout;
    lc.name = "o3_perf";
    LT r;
    double t0 = now_ms();
    r.lr = A->stream_launch(exec, &lc, stream);
    double t1 = now_ms();
    if (r.lr == 0) r.sr = A->stream_sync(stream);
    else r.sr = r.lr;
    double t2 = now_ms();
    r.t_launch = t1 - t0;
    r.t_sync = t2 - t1;
    r.t_tot = t2 - t0;
    return r;
}
static LT launch_cfg(fg2_rt &R, uint32_t cu, uint32_t perf, uint32_t timeout) {
    return launch_x(R.exec, R.stream, cu, perf, timeout);
}

// ---------------------------------------------------------------------------
// setup (same as fg2_setup minus subgraph build)
// ---------------------------------------------------------------------------
static int perf_setup(fg2_rt &R, const char *plan_path, bool verbose = true) {
    double t0 = now_ms();
    if (!load_fg2_plan(plan_path, R.P)) return 2;
    load_libs();
    bind_api();
    midaDeviceConfig devcfg;
    memset(&devcfg, 0, sizeof devcfg);
    int rc = A->device_get(&R.dev, 0, &devcfg);
    if (rc || !R.dev) { fprintf(stderr, "midaDeviceGet -> %d\n", rc); return 3; }
    rc = A->xcreate(&R.xh, R.dev);
    if (rc || !R.xh) { fprintf(stderr, "xnnlCreate -> %d\n", rc); return 3; }
    midaStreamConfig scfg;
    memset(&scfg, 0, sizeof scfg);
    scfg.type = 1;
    rc = A->stream_create(&R.stream, R.dev, &scfg);
    if (rc || !R.stream) { fprintf(stderr, "midaStreamCreate -> %d\n", rc); return 3; }
    double ta = now_ms();
    uint64_t total = 0;
    for (size_t i = 0; i < R.P.bufs.size(); i++) {
        buf_t &b = R.P.bufs[i];
        char nm[48];
        snprintf(nm, sizeof nm, "b%zu_%s", i, b.name.c_str());
        if (buf_alloc(R.dev, &b, b.bytes, nm)) return 3;
        if (i > 0 && strncmp(b.name.c_str(), "zero_", 5) == 0)
            buf_write(b, nullptr, (size_t)b.bytes);
        total += b.bytes;
    }
    if (R.P.bufs.empty() || R.P.blob.size() != R.P.blob_size) {
        fprintf(stderr, "no const buffer or blob size mismatch\n");
        return 2;
    }
    buf_write(R.P.bufs[0], R.P.blob.data(), R.P.blob.size());
    double t_alloc = now_ms() - ta;
    double tr = now_ms();
    R.cp.resize(R.P.convs.size());
    for (size_t ci = 0; ci < R.P.convs.size(); ci++)
        if (init_conv(R, (int)ci)) return 4;
    double t_re = now_ms() - tr;
    if (verbose)
        fprintf(stderr, "[setup] plan=%s H=%u W=%u bufs=%zu bytes=%.1fMiB alloc=%.1fms re=%.1fms total=%.1fms\n",
                plan_path, R.P.H, R.P.W, R.P.bufs.size(), total / 1048576.0, t_alloc, t_re, now_ms() - t0);
    return 0;
}

static int build_exec(fg2_rt &R, int prefix, double *t_build = nullptr, double *t_inst = nullptr) {
    if (R.exec) { A->sub_exec_destroy(R.exec); R.exec = nullptr; }
    if (R.sub) { A->sub_destroy(R.sub); R.sub = nullptr; }
    char buf[32];
    snprintf(buf, sizeof buf, "%d", prefix);
    setenv("XNNLFG_PREFIX", buf, 1);
    double t0 = now_ms();
    if (A->sub_create(&R.sub, R.dev, nullptr) || !R.sub) {
        fprintf(stderr, "sub_create failed\n");
        return -1;
    }
    if (build_ops(R)) { fprintf(stderr, "build_ops failed prefix=%d\n", prefix); return -1; }
    midaSubgraphExecParams ep;
    memset(&ep, 0, sizeof ep);
    ep.l2bSize = (uint32_t)env_int("XNNLFG_L2B", 0);
    ep.vaSize = (uint32_t)env_int("XNNLFG_VA", 0);
    ep.regFenceFlag = (uint32_t)env_int("XNNLFG_FENCE", 0);
    double t1 = now_ms();
    if (A->sub_instantiate(&R.exec, R.sub, &ep) || !R.exec) {
        fprintf(stderr, "sub_instantiate failed prefix=%d\n", prefix);
        return -1;
    }
    double t2 = now_ms();
    if (t_build) *t_build = t1 - t0;
    if (t_inst) *t_inst = t2 - t1;
    return 0;
}

static int op_node_count(const fg2_rt &R, size_t oi) {
    const fg2_op &op = R.P.ops[oi];
    if (op.kind == OP_GATHER) {
        const fg2_tensor &ti = R.P.tensors[op.p0];
        uint32_t K = (uint32_t)(ti.bytes / 4);
        return (int)((K + 65535u) / 65536u);
    }
    return 1;
}
static const char *kind_name(uint32_t k) {
    switch (k) {
        case OP_CONV: return "CONV";
        case OP_ACT: return "ACT";
        case OP_QUANT: return "QUANT";
        case OP_GATHER: return "GATHER";
        case OP_PAD: return "PAD";
        default: return "?";
    }
}
static unsigned long long op_mac(const fg2_rt &R, size_t oi) {
    const fg2_op &op = R.P.ops[oi];
    if (op.kind != OP_CONV) return 0;
    const cplan &pl = R.cp[op.a];
    return (unsigned long long)pl.OH * pl.OW * pl.OC * pl.IC * pl.KH * pl.KW;
}

// ---------------------------------------------------------------------------
// snap
// ---------------------------------------------------------------------------
static int cmd_snap(int argc, char **argv) {
    (void)argc; (void)argv;
    init_tz();
    printf("SNAP t=%.1f %s %s\n", now_ms(), freq_str().c_str(), temps_str().c_str());
    long long avail = -1, freem = -1, tot = -1;
    FILE *f = fopen("/proc/meminfo", "r");
    if (f) {
        char line[256];
        while (fgets(line, sizeof line, f)) {
            if (!strncmp(line, "MemTotal:", 9)) sscanf(line + 9, "%lld", &tot);
            else if (!strncmp(line, "MemFree:", 8)) sscanf(line + 8, "%lld", &freem);
            else if (!strncmp(line, "MemAvailable:", 13)) sscanf(line + 13, "%lld", &avail);
        }
        fclose(f);
    }
    long long usage = read_ll("/sys/class/devfreq/npu_freq/npufreq_usage");
    long long target = read_ll("/sys/class/devfreq/npu_freq/target_freq");
    printf("SNAP mem_total=%lldkB mem_free=%lldkB mem_avail=%lldkB npu_target=%lld npu_usage=%lld\n",
           tot, freem, avail, target, usage);
    return 0;
}

// ---------------------------------------------------------------------------
// prefix: per-op incremental timing
// ---------------------------------------------------------------------------
static int cmd_prefix(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "prefix <plan> [maxp] [cu] [perf] [iters]\n"); return 1; }
    const char *plan = argv[2];
    int maxp = argc > 3 ? atoi(argv[3]) : -1;
    int cu = argc > 4 ? atoi(argv[4]) : env_int("O3NPU_CU", 2);
    int perf = argc > 5 ? atoi(argv[5]) : env_int("O3NPU_PERF", 2);
    int iters = argc > 6 ? atoi(argv[6]) : 3;
    uint32_t timeout = (uint32_t)env_int("XNNLFG_TIMEOUT", 10000);
    fg2_rt R;
    init_tz();
    if (perf_setup(R, plan)) return 2;
    int nops = (int)R.P.ops.size();
    if (maxp < 0 || maxp > nops) maxp = nops;
    std::vector<int> nodes(nops);
    int cum = 0;
    for (int i = 0; i < nops; i++) { nodes[i] = op_node_count(R, i); cum += nodes[i]; }
    printf("PREFIX plan=%s nops=%d total_nodes=%d cu=%d perf=%d iters=%d fence=%d l2b=%d va=%d t0=%.1f %s %s\n",
           plan, nops, cum, cu, perf, iters, env_int("XNNLFG_FENCE", 0), env_int("XNNLFG_L2B", 0),
           env_int("XNNLFG_VA", 0), now_ms(), freq_str().c_str(), temps_str().c_str());
    fflush(stdout);
    int cum_nodes = 0;
    for (int p = 1; p <= maxp; p++) {
        int opi = p - 1;
        cum_nodes += nodes[opi];
        double tb = 0, ti = 0;
        if (build_exec(R, p, &tb, &ti)) { printf("P prefix=%d ERROR\n", p); return 3; }
        const fg2_op &op = R.P.ops[opi];
        const fg2_conv *cp = (op.kind == OP_CONV) ? R.cp[op.a].cp : nullptr;
        const char *nm = cp ? cp->name.c_str() : "-";
        unsigned long long mac = op_mac(R, opi);
        uint32_t K = 0, crow = 0;
        if (op.kind == OP_GATHER) {
            K = (uint32_t)(R.P.tensors[op.p0].bytes / 4);
            crow = op.p1;
        }
        long long npu0 = read_ll(F_NPU);
        LT w = launch_cfg(R, (uint32_t)cu, (uint32_t)perf, timeout);
        long long npu1 = read_ll(F_NPU);
        double first = w.t_tot;
        std::vector<double> ts;
        int err = w.lr || w.sr;
        if (!err) {
            for (int k = 0; k < iters; k++) {
                LT l = launch_cfg(R, (uint32_t)cu, (uint32_t)perf, timeout);
                if (l.lr || l.sr) { err = l.lr ? l.lr : l.sr; break; }
                ts.push_back(l.t_tot);
            }
        }
        double avg = 0, mn = 0, mx = 0;
        if (!ts.empty()) {
            double s = 0; mn = 1e18; mx = 0;
            for (double v : ts) { s += v; if (v < mn) mn = v; if (v > mx) mx = v; }
            avg = s / ts.size();
        }
        printf("P prefix=%d kind=%s name=%s op=%d nodes=%d cum_nodes=%d build_ms=%.2f inst_ms=%.2f first_ms=%.3f avg_ms=%.3f min_ms=%.3f max_ms=%.3f lr=%d sr=%d npu0=%lld npu1=%lld mac=%llu K=%u crow=%u\n",
               p, kind_name(op.kind), nm, opi, nodes[opi], cum_nodes, tb, ti, first, avg, mn, mx,
               w.lr, w.sr, npu0, npu1, mac, K, crow);
        fflush(stdout);
        if (err) { printf("P prefix=%d LERR lr=%d sr=%d\n", p, w.lr, w.sr); fflush(stdout); }
    }
    printf("PREFIX_DONE\n");
    return 0;
}

// ---------------------------------------------------------------------------
// scan: full graph config scan
// ---------------------------------------------------------------------------
static int parse_list(const char *s, std::vector<int> &out) {
    out.clear();
    const char *p = s;
    while (*p) {
        while (*p == ',' || *p == ' ') p++;
        if (!*p) break;
        out.push_back(atoi(p));
        while (*p && *p != ',') p++;
    }
    return (int)out.size();
}

static int cmd_scan(int argc, char **argv) {
    if (argc < 5) { fprintf(stderr, "scan <plan> <cus> <perfs> [iters] [timeout]\n"); return 1; }
    const char *plan = argv[2];
    std::vector<int> cus, perfs;
    parse_list(argv[3], cus);
    parse_list(argv[4], perfs);
    int iters = argc > 5 ? atoi(argv[5]) : 3;
    uint32_t timeout = argc > 6 ? (uint32_t)atoi(argv[6]) : (uint32_t)env_int("O3_PERF_TIMEOUT", 3000);
    fg2_rt R;
    init_tz();
    if (perf_setup(R, plan)) return 2;
    double tb = 0, ti = 0;
    if (build_exec(R, -1, &tb, &ti)) return 3;
    printf("SCAN plan=%s build_ms=%.2f inst_ms=%.2f iters=%d timeout=%u %s %s\n",
           plan, tb, ti, iters, timeout, freq_str().c_str(), temps_str().c_str());
    fflush(stdout);
    for (int cu : cus) {
        for (int perf : perfs) {
            int ok = 1;
            for (int k = 0; k < iters; k++) {
                long long n0 = read_ll(F_NPU);
                LT l = launch_cfg(R, (uint32_t)cu, (uint32_t)perf, timeout);
                long long n1 = read_ll(F_NPU);
                printf("SCAN cu=%d perf=%d k=%d lr=%d sr=%d launch_ms=%.3f sync_ms=%.3f tot_ms=%.3f npu0=%lld npu1=%lld\n",
                       cu, perf, k, l.lr, l.sr, l.t_launch, l.t_sync, l.t_tot, n0, n1);
                fflush(stdout);
                if (l.lr || l.sr) { ok = 0; break; }
            }
            if (!ok) printf("SCAN_FAIL cu=%d perf=%d\n", cu, perf);
            fflush(stdout);
        }
    }
    printf("SCAN_DONE\n");
    return 0;
}

// ---------------------------------------------------------------------------
// full: full graph timing (no prefix env override)
// ---------------------------------------------------------------------------
static int cmd_full(int argc, char **argv) {
    if (argc < 5) { fprintf(stderr, "full <plan> <cu> <perf> [iters] [timeout]\n"); return 1; }
    const char *plan = argv[2];
    int cu = atoi(argv[3]), perf = atoi(argv[4]);
    int iters = argc > 5 ? atoi(argv[5]) : 5;
    uint32_t timeout = argc > 6 ? (uint32_t)atoi(argv[6]) : (uint32_t)env_int("XNNLFG_TIMEOUT", 10000);
    fg2_rt R;
    init_tz();
    if (perf_setup(R, plan)) return 2;
    double tb = 0, ti = 0;
    if (build_exec(R, -1, &tb, &ti)) return 3;
    printf("FULL plan=%s cu=%d perf=%d iters=%d timeout=%u fence=%d l2b=%d va=%d flat=%d build_ms=%.2f inst_ms=%.2f %s %s\n",
           plan, cu, perf, iters, timeout, env_int("XNNLFG_FENCE", 0), env_int("XNNLFG_L2B", 0),
           env_int("XNNLFG_VA", 0), env_int("XNNLFG_FLAT_LAYOUT", 2), tb, ti, freq_str().c_str(), temps_str().c_str());
    fflush(stdout);
    double s = 0, mn = 1e18, mx = 0; int okn = 0;
    for (int k = 0; k < iters; k++) {
        long long n0 = read_ll(F_NPU);
        LT l = launch_cfg(R, (uint32_t)cu, (uint32_t)perf, timeout);
        long long n1 = read_ll(F_NPU);
        printf("FULL k=%d lr=%d sr=%d launch_ms=%.3f sync_ms=%.3f tot_ms=%.3f npu0=%lld npu1=%lld\n",
               k, l.lr, l.sr, l.t_launch, l.t_sync, l.t_tot, n0, n1);
        fflush(stdout);
        if (l.lr || l.sr) break;
        s += l.t_tot; if (l.t_tot < mn) mn = l.t_tot; if (l.t_tot > mx) mx = l.t_tot; okn++;
    }
    if (okn) printf("FULL_SUMMARY n=%d avg_ms=%.3f min_ms=%.3f max_ms=%.3f %s %s\n",
                    okn, s / okn, mn, mx, freq_str().c_str(), temps_str().c_str());
    return 0;
}

// ---------------------------------------------------------------------------
// longrun: repeated full-graph launches, 300ms bucket sampling
// ---------------------------------------------------------------------------
static int cmd_longrun(int argc, char **argv) {
    if (argc < 5) { fprintf(stderr, "longrun <plan> <cu> <perf> [dur_ms] [bucket_ms]\n"); return 1; }
    const char *plan = argv[2];
    int cu = atoi(argv[3]), perf = atoi(argv[4]);
    double dur_ms = argc > 5 ? atof(argv[5]) : 15000;
    double bucket_ms = argc > 6 ? atof(argv[6]) : 300;
    uint32_t timeout = (uint32_t)env_int("XNNLFG_TIMEOUT", 10000);
    fg2_rt R;
    init_tz();
    if (perf_setup(R, plan)) return 2;
    double tb = 0, ti = 0;
    if (build_exec(R, -1, &tb, &ti)) return 3;
    printf("LONGRUN plan=%s cu=%d perf=%d dur_ms=%.0f bucket_ms=%.0f build_ms=%.2f inst_ms=%.2f %s %s\n",
           plan, cu, perf, dur_ms, bucket_ms, tb, ti, freq_str().c_str(), temps_str().c_str());
    fflush(stdout);
    double t_start = now_ms();
    double bstart = t_start;
    long long bcnt = 0;
    double bsum = 0, bmin = 1e18, bmax = 0;
    long long nmin = LLONG_MAX, nmax = 0, nsum = 0, ncnt = 0;
    std::map<long long, long long> fhist;
    int errs = 0, total_ok = 0;
    double total_sum = 0, total_min = 1e18, total_max = 0;
    while (now_ms() - t_start < dur_ms) {
        long long n0 = read_ll(F_NPU);
        LT l = launch_cfg(R, (uint32_t)cu, (uint32_t)perf, timeout);
        long long n1 = read_ll(F_NPU);
        double tn = now_ms();
        if (l.lr || l.sr) {
            errs++;
            printf("LR_ERR t=%.1f lr=%d sr=%d\n", tn - t_start, l.lr, l.sr);
            fflush(stdout);
            if (errs >= 2) break;
            continue;
        }
        total_ok++;
        total_sum += l.t_tot; if (l.t_tot < total_min) total_min = l.t_tot; if (l.t_tot > total_max) total_max = l.t_tot;
        bcnt++; bsum += l.t_tot; if (l.t_tot < bmin) bmin = l.t_tot; if (l.t_tot > bmax) bmax = l.t_tot;
        if (n0 >= 0) { if (n0 < nmin) nmin = n0; if (n0 > nmax) nmax = n0; }
        if (n1 >= 0) { if (n1 < nmin) nmin = n1; if (n1 > nmax) nmax = n1; nsum += n1; ncnt++; fhist[n1]++; }
        if (tn - bstart >= bucket_ms) {
            printf("MON t=%.1f fb=%.1f n=%lld ms_avg=%.3f ms_min=%.3f ms_max=%.3f npu_min=%lld npu_max=%lld npu_avg=%lld %s %s\n",
                   tn - t_start, bstart - t_start, bcnt, bsum / bcnt, bmin, bmax, nmin, nmax,
                   ncnt ? nsum / ncnt : -1, freq_str().c_str(),
                   [&]() { static std::string s; s = temps_str(); return s.c_str(); }());
            fflush(stdout);
            bstart = tn; bcnt = 0; bsum = 0; bmin = 1e18; bmax = 0; nmin = LLONG_MAX; nmax = 0; nsum = 0; ncnt = 0;
        }
    }
    double wall = now_ms() - t_start;
    printf("LONGRUN_SUMMARY ok=%d err=%d wall_ms=%.1f avg_ms=%.3f min_ms=%.3f max_ms=%.3f ms_per_frame=%.3f %s\n",
           total_ok, errs, wall, total_ok ? total_sum / total_ok : 0, total_min, total_max,
           total_ok ? wall / total_ok : 0, temps_str().c_str());
    printf("LONGRUN_NPUFREQ");
    for (auto &kv : fhist) printf(" %lld:%lld", kv.first, kv.second);
    printf("\n");
    return 0;
}

// ---------------------------------------------------------------------------
// nodecost: synthetic per-node cost microbenchmark
// ---------------------------------------------------------------------------
static void *mini_desc(const int *dims, int rank, int layout, int dtype, const char *name) {
    void *d = nullptr;
    if (A->create_desc(&d) || !d) { fprintf(stderr, "create_desc fail\n"); return nullptr; }
    if (A->set_desc(d, dims, (unsigned)rank, layout, dtype, 0, std::string(name))) {
        fprintf(stderr, "set_desc(%s) fail\n", name);
        return nullptr;
    }
    return d;
}

static int cmd_nodecost(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "nodecost <gather|quant> [Nlist]\n"); return 1; }
    const char *typ = argv[2];
    std::vector<int> ns;
    if (argc > 3) parse_list(argv[3], ns);
    else ns = {1, 2, 4, 8, 16, 32, 64, 128, 256};
    int maxn = 0;
    for (int v : ns) if (v > maxn) maxn = v;
    init_tz();
    // minimal device init
    load_libs(); bind_api();
    fg2_rt R;
    midaDeviceConfig devcfg; memset(&devcfg, 0, sizeof devcfg);
    if (A->device_get(&R.dev, 0, &devcfg) || !R.dev) { fprintf(stderr, "device_get fail\n"); return 2; }
    if (A->xcreate(&R.xh, R.dev) || !R.xh) { fprintf(stderr, "xcreate fail\n"); return 2; }
    midaStreamConfig scfg; memset(&scfg, 0, sizeof scfg); scfg.type = 1;
    if (A->stream_create(&R.stream, R.dev, &scfg) || !R.stream) { fprintf(stderr, "stream fail\n"); return 2; }
    buf_t b_in, b_idx, b_out, b_sc, b_zp;
    memset(static_cast<void*>(&b_in), 0, sizeof b_in);
    memset(static_cast<void*>(&b_idx), 0, sizeof b_idx);
    memset(static_cast<void*>(&b_out), 0, sizeof b_out);
    memset(static_cast<void*>(&b_sc), 0, sizeof b_sc);
    memset(static_cast<void*>(&b_zp), 0, sizeof b_zp);
    bool is_gather = !strcmp(typ, "gather");
    // allocate
    if (buf_alloc(R.dev, &b_in, is_gather ? 64 : 64, "nc_in")) return 3;
    if (buf_alloc(R.dev, &b_idx, 64, "nc_idx")) return 3;
    if (buf_alloc(R.dev, &b_out, (uint64_t)maxn * 16 + 64, "nc_out")) return 3;
    if (!is_gather) {
        if (buf_alloc(R.dev, &b_sc, 16, "nc_sc")) return 3;
        if (buf_alloc(R.dev, &b_zp, 16, "nc_zp")) return 3;
    }
    std::vector<uint8_t> zeros(maxn * 16 + 64, 0);
    for (size_t i = 0; i < zeros.size(); i++) zeros[i] = (uint8_t)(0x11 + (i & 0x3f));
    buf_write(b_in, zeros.data(), 64);
    buf_write(b_idx, zeros.data(), 64);
    buf_write(b_out, zeros.data(), zeros.size());
    if (!is_gather) {
        uint16_t h1 = 0x3C00; uint8_t z0 = 0;
        buf_write(b_sc, &h1, 2); buf_write(b_zp, &z0, 1);
    }
    void *dd = nullptr, *id = nullptr, *od = nullptr, *sd = nullptr, *zd = nullptr;
    if (is_gather) {
        int ddims[2] = {1, 16}, idims[1] = {1}, odims[2] = {1, 16};
        dd = mini_desc(ddims, 2, LAYOUT_LINEAR, DT_INT8, "nc_dd");
        id = mini_desc(idims, 1, LAYOUT_LINEAR, DT_INT32, "nc_id");
        od = mini_desc(odims, 2, LAYOUT_LINEAR, DT_INT8, "nc_od");
    } else {
        int dims[4] = {1, 1, 1, 16}, sdims[1] = {1};
        id = mini_desc(dims, 4, LAYOUT_NHWC, DT_HALF, "nc_qin");
        od = mini_desc(dims, 4, LAYOUT_NHWC, DT_INT8, "nc_qout");
        sd = mini_desc(sdims, 1, LAYOUT_NHWC, DT_HALF, "nc_qs");
        zd = mini_desc(sdims, 1, LAYOUT_NHWC, DT_INT8, "nc_qz");
    }
    if (!dd && is_gather) return 4;
    if (!id || !od) return 4;
    printf("NODECOST type=%s maxn=%d t0=%.1f %s\n", typ, maxn, now_ms(), freq_str().c_str());
    fflush(stdout);
    for (int N : ns) {
        void *sub = nullptr;
        if (A->sub_create(&sub, R.dev, nullptr) || !sub) { fprintf(stderr, "sub_create fail\n"); return 5; }
        double tb0 = now_ms();
        if (is_gather) {
            for (int i = 0; i < N; i++) {
                int r = A->gather(R.xh, sub, 0, dd, (void *)b_in.va, id, (void *)b_idx.va, od,
                                  (void *)(b_out.va + (uint64_t)i * 16));
                if (r) { fprintf(stderr, "gather create %d -> %d\n", i, r); return 6; }
            }
        } else {
            for (int i = 0; i < N; i++) {
                int r = A->quantize(R.xh, sub, 3, 1, 0, id, (void *)b_in.va, sd, (void *)b_sc.va,
                                    zd, (void *)b_zp.va, od, (void *)(b_out.va + (uint64_t)i * 16));
                if (r) { fprintf(stderr, "quantize create %d -> %d\n", i, r); return 6; }
            }
        }
        double tb = now_ms() - tb0;
        midaSubgraphExecParams ep; memset(&ep, 0, sizeof ep);
        ep.l2bSize = (uint32_t)env_int("XNNLFG_L2B", 0);
        ep.vaSize = (uint32_t)env_int("XNNLFG_VA", 0);
        ep.regFenceFlag = (uint32_t)env_int("XNNLFG_FENCE", 0);
        double ti0 = now_ms();
        void *exec = nullptr;
        if (A->sub_instantiate(&exec, sub, &ep) || !exec) { fprintf(stderr, "instantiate N=%d fail\n", N); return 5; }
        double ti = now_ms() - ti0;
        LT w = launch_x(exec, R.stream, 2, 2, 5000);
        double first = w.t_tot;
        double s = 0, mn = 1e18, mx = 0; int ok = 0;
        for (int k = 0; k < 5 && !w.lr && !w.sr; k++) {
            LT l = launch_x(exec, R.stream, 2, 2, 5000);
            if (l.lr || l.sr) { w = l; break; }
            s += l.t_tot; if (l.t_tot < mn) mn = l.t_tot; if (l.t_tot > mx) mx = l.t_tot; ok++;
        }
        printf("NC type=%s N=%d build_ms=%.2f inst_ms=%.2f first_ms=%.3f avg_ms=%.3f min_ms=%.3f max_ms=%.3f ok=%d lr=%d sr=%d\n",
               typ, N, tb, ti, first, ok ? s / ok : 0, ok ? mn : 0, ok ? mx : 0, ok, w.lr, w.sr);
        fflush(stdout);
        A->sub_exec_destroy(exec);
        A->sub_destroy(sub);
    }
    printf("NODECOST_DONE\n");
    return 0;
}

// ---------------------------------------------------------------------------
// convbench: big int8 conv benchmark
// ---------------------------------------------------------------------------
static double fnv64(const uint8_t *p, size_t n) {
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < n; i++) { h ^= p[i]; h *= 1099511628211ULL; }
    return (double)(h & 0x1fffffffffffffULL);
}

static int cmd_convbench(int argc, char **argv) {
    if (argc < 15) {
        fprintf(stderr, "convbench <tag> <H> <W> <IC> <OC> <KH> <KW> <S> <P> <outdt 4|1> <cu> <perf> <iters>\n");
        return 1;
    }
    const char *tag = argv[2];
    int H = atoi(argv[3]), W = atoi(argv[4]), IC = atoi(argv[5]), OC = atoi(argv[6]);
    int KH = atoi(argv[7]), KW = atoi(argv[8]), S = atoi(argv[9]), P = atoi(argv[10]);
    int outdt = atoi(argv[11]);
    int cu = atoi(argv[12]), perf = atoi(argv[13]), iters = atoi(argv[14]);
    uint32_t timeout = (uint32_t)env_int("XNNLFG_TIMEOUT", 10000);
    int OH = (H + 2 * P - KH) / S + 1, OW = (W + 2 * P - KW) / S + 1;
    if (OH <= 0 || OW <= 0) { fprintf(stderr, "bad shape\n"); return 1; }
    init_tz();
    load_libs(); bind_api();
    fg2_rt R;
    midaDeviceConfig devcfg; memset(&devcfg, 0, sizeof devcfg);
    if (A->device_get(&R.dev, 0, &devcfg) || !R.dev) { fprintf(stderr, "device_get fail\n"); return 2; }
    if (A->xcreate(&R.xh, R.dev) || !R.xh) { fprintf(stderr, "xcreate fail\n"); return 2; }
    midaStreamConfig scfg; memset(&scfg, 0, sizeof scfg); scfg.type = 1;
    if (A->stream_create(&R.stream, R.dev, &scfg) || !R.stream) { fprintf(stderr, "stream fail\n"); return 2; }

    std::vector<void*> descs;
    int ksize[2] = {KH, KW}, strv[2] = {S, S}, padv[4] = {P, P, P, P}, dilv[2] = {1, 1};
    int in_dims[4] = {1, H, W, IC}, w_dims[4] = {OC, KH, KW, IC}, out_dims[4] = {1, OH, OW, OC};
    auto mkd = [&](const int *dims, int dt, const char *nm) -> void * {
        void *d = nullptr;
        if (A->create_desc(&d) || !d) return nullptr;
        if (A->set_desc(d, dims, 4, LAYOUT_NHWC, dt, 0, std::string(nm))) return nullptr;
        descs.push_back(d);
        return d;
    };
    void *cd = nullptr;
    if (A->create_conv_desc(&cd)) return 3;
    if (A->set_conv_desc(cd, 4, ksize, padv, strv, dilv, 1, 0, 0, 0)) {
        fprintf(stderr, "set_conv_desc fail\n"); return 3;
    }
    void *di = mkd(in_dims, DT_INT8, "cb_in");
    void *dw = mkd(w_dims, DT_INT8, "cb_w");
    void *dout = mkd(out_dims, outdt, "cb_out");
    if (!di || !dw || !dout) { fprintf(stderr, "desc fail\n"); return 3; }
    float in_scale = 1.0f, out_scale = 1.0f;
    std::vector<float> wscale(OC, 1.0f), xs(OC, 1.0f), xb(OC, 0.0f);
    float ews = 1.0f, ewb = 0.0f, acts = 1.0f, cs = 1.0f, cb = 0.0f;
    A->set_quant(di, false, false, &in_scale, nullptr, DT_FLOAT, DT_FLOAT);
    A->set_quant(dw, true, false, wscale.data(), nullptr, DT_FLOAT, DT_FLOAT);
    A->set_quant(dout, false, false, &out_scale, nullptr, DT_FLOAT, DT_FLOAT);
    void *epl = nullptr, *ep = nullptr;
    if (A->create_epl_desc(&epl)) return 3;
    int ea[10] = {2, 2, 0, 0, 1, 1, 1, 0, 1, 1};
    A->set_epl_desc(epl, ea[0], ea[1], ea[2], ea[3], ea[4], ea[5], ea[6], ea[7], ea[8], ea[9]);
    if (A->create_epl_params(&ep)) return 3;
    A->set_epl_params(ep, xs.data(), xb.data(), &ews, &ewb, &acts, &cs, &cb);

    uint32_t t1 = 0, t2 = 0;
    int rr = A->conv_reorder_size(cd, di, dw, nullptr, dout, epl, &t1, &t2);
    if (rr || !t1) { fprintf(stderr, "reorder_size -> %d t1=%u t2=%u\n", rr, t1, t2); return 4; }
    uint32_t ss = t2 ? t2 : 1024u;
    size_t wbytes = (size_t)OC * KH * KW * IC;
    std::vector<uint8_t> w(wbytes);
    for (size_t i = 0; i < wbytes; i++) w[i] = (uint8_t)((int)((i * 37 + 11) % 29) - 14);
    std::vector<uint8_t> wdst(t1), sdp(ss);
    int rd = A->conv_reorder(cd, di, dw, w.data(), nullptr, nullptr, dout, epl, ep,
                             wdst.data(), sdp.data());
    if (rd) { fprintf(stderr, "reorder -> %d\n", rd); return 4; }

    buf_t bin, bout, bw, bsdp;
    memset(static_cast<void*>(&bin), 0, sizeof bin);
    memset(static_cast<void*>(&bout), 0, sizeof bout);
    memset(static_cast<void*>(&bw), 0, sizeof bw);
    memset(static_cast<void*>(&bsdp), 0, sizeof bsdp);
    size_t inb = (size_t)H * W * IC, esz = (outdt == DT_HALF) ? 2 : 1, outb = (size_t)OH * OW * OC * esz;
    if (buf_alloc(R.dev, &bin, inb, "cb_in")) return 5;
    if (buf_alloc(R.dev, &bout, outb, "cb_out")) return 5;
    if (buf_alloc(R.dev, &bw, t1, "cb_w")) return 5;
    if (buf_alloc(R.dev, &bsdp, ss, "cb_sdp")) return 5;
    std::vector<uint8_t> hin(inb);
    for (size_t i = 0; i < inb; i++) hin[i] = (uint8_t)((int)((i * 13 + 5) % 251) - 125);
    buf_write(bin, hin.data(), inb);
    buf_write(bw, wdst.data(), t1);
    buf_write(bsdp, sdp.data(), ss);
    buf_write(bout, nullptr, outb);

    void *sub = nullptr, *exec = nullptr;
    if (A->sub_create(&sub, R.dev, nullptr) || !sub) { fprintf(stderr, "sub_create fail\n"); return 6; }
    int l2b = env_int("XNNLFG_L2B", 0x100000);
    double tc0 = now_ms();
    int rc = A->conv_create(R.xh, sub, (uint32_t)l2b, cd, di, (void *)bin.va, dw, (void *)bw.va,
                            epl, (void *)bsdp.va, dout, (void *)bout.va);
    double t_conv_create = now_ms() - tc0;
    if (rc) { fprintf(stderr, "conv_create -> %d\n", rc); return 6; }
    midaSubgraphExecParams eparams; memset(&eparams, 0, sizeof eparams);
    eparams.l2bSize = (uint32_t)env_int("XNNLFG_L2B", 0);
    eparams.vaSize = (uint32_t)env_int("XNNLFG_VA", 0);
    eparams.regFenceFlag = (uint32_t)env_int("XNNLFG_FENCE", 0);
    double ti0 = now_ms();
    if (A->sub_instantiate(&exec, sub, &eparams) || !exec) { fprintf(stderr, "instantiate fail\n"); return 6; }
    double t_inst = now_ms() - ti0;
    unsigned long long mac = (unsigned long long)OH * OW * OC * IC * KH * KW;
    printf("CONVBENCH tag=%s H=%d W=%d IC=%d OC=%d k=%dx%d s=%d p=%d OH=%d OW=%d outdt=%d cu=%d perf=%d iters=%d mac=%llu conv_create_ms=%.2f inst_ms=%.2f %s %s\n",
           tag, H, W, IC, OC, KH, KW, S, P, OH, OW, outdt, cu, perf, iters, mac,
           t_conv_create, t_inst, freq_str().c_str(), temps_str().c_str());
    fflush(stdout);
    double first = 0; int first_lr = 0, first_sr = 0;
    double s = 0, mn = 1e18, mx = 0; int ok = 0;
    long long nmin = LLONG_MAX, nmax = 0; int ncnt = 0;
    for (int k = 0; k < iters + 1; k++) {
        long long n0 = read_ll(F_NPU);
        LT l = launch_x(exec, R.stream, (uint32_t)cu, (uint32_t)perf, timeout);
        long long n1 = read_ll(F_NPU);
        if (k == 0) { first = l.t_tot; first_lr = l.lr; first_sr = l.sr; }
        else if (!l.lr && !l.sr) { s += l.t_tot; if (l.t_tot < mn) mn = l.t_tot; if (l.t_tot > mx) mx = l.t_tot; ok++; }
        if (n1 >= 0) { if (n1 < nmin) nmin = n1; if (n1 > nmax) nmax = n1; ncnt++; }
        printf("CB k=%d lr=%d sr=%d launch_ms=%.3f sync_ms=%.3f tot_ms=%.3f npu0=%lld npu1=%lld\n",
               k, l.lr, l.sr, l.t_launch, l.t_sync, l.t_tot, n0, n1);
        fflush(stdout);
        if (l.lr || l.sr) break;
    }
    if (ok) {
        double avg = s / ok;
        double sec = avg * 1e-3;
        double tops = sec > 0 ? 2.0 * mac / sec / 1e12 : 0;
        double tmac = sec > 0 ? (double)mac / sec / 1e12 : 0;
        // read output back (cache clean) and hash
        double nz = 0;
        if (A->mem_cache_start) A->mem_cache_start(bout.mem);
        if (A->mem_cache_end) A->mem_cache_end(bout.mem);
        const uint8_t *op = (const uint8_t *)bout.cpu;
        for (size_t i = 0; i < outb; i++) if (op[i]) nz++;
        double h = fnv64(op, outb);
        printf("CONVBENCH_RESULT tag=%s first_ms=%.3f avg_ms=%.3f min_ms=%.3f max_ms=%.3f tmac_per_s=%.3f tops=%.3f nz_frac=%.4f fnv=%.0f npu_min=%lld npu_max=%lld npu_avg=%lld out_mb=%.2f\n",
               tag, first, avg, mn, mx, tmac, tops, outb ? nz / outb : 0, h, nmin, nmax, ncnt ? (nmin + nmax) / 2 : -1, outb / 1048576.0);
    } else {
        printf("CONVBENCH_FAIL tag=%s first_lr=%d first_sr=%d\n", tag, first_lr, first_sr);
    }
    // cleanup
    A->sub_exec_destroy(exec);
    A->sub_destroy(sub);
    A->mem_free(bin.mem); A->mem_free(bout.mem); A->mem_free(bw.mem); A->mem_free(bsdp.mem);
    for (void *d : descs) A->destroy_desc(d);
    A->destroy_conv_desc(cd);
    A->destroy_epl_desc(epl);
    A->destroy_epl_params(ep);
    A->stream_destroy(R.stream);
    A->xdestroy(R.xh);
    return 0;
}

// ---------------------------------------------------------------------------
// ddr: CPU / mida buffer memcpy bandwidth
// ---------------------------------------------------------------------------
struct CpArgs { const uint8_t *src; uint8_t *dst; size_t bytes; };
static void *cp_worker(void *p) {
    CpArgs *a = (CpArgs *)p;
    memcpy(a->dst, a->src, a->bytes);
    return nullptr;
}

static int cmd_ddr(int argc, char **argv) {
    (void)argc; (void)argv;
    init_tz();
    printf("DDR_START %.1f %s %s\n", now_ms(), freq_str().c_str(), temps_str().c_str());
    size_t bytes = 32ull << 20;
    uint8_t *src = (uint8_t *)malloc(bytes);
    uint8_t *dst = (uint8_t *)malloc(bytes);
    if (!src || !dst) { fprintf(stderr, "malloc fail\n"); return 2; }
    for (size_t i = 0; i < bytes; i += 4096) src[i] = (uint8_t)i;
    memset(dst, 0, bytes);
    memcpy(dst, src, bytes);
    double s = 0, mn = 1e18, mx = 0; int it = 5;
    for (int k = 0; k < it; k++) {
        double t0 = now_ms();
        memcpy(dst, src, bytes);
        double dt = now_ms() - t0;
        s += dt; if (dt < mn) mn = dt; if (dt > mx) mx = dt;
    }
    double avg = s / it / 1000.0;
    printf("DDR cpu_memcpy_1thr bytes=%zu iters=%d avg_ms=%.2f min_ms=%.2f max_ms=%.2f copy_GBs=%.2f traffic_GBs=%.2f\n",
           bytes, it, avg * 1000, mn, mx, bytes / avg / 1e9, 2.0 * bytes / avg / 1e9);
    // 4 threads
    {
        const int nt = 4;
        pthread_t th[nt]; CpArgs args[nt];
        size_t chunk = bytes / nt;
        s = 0; mn = 1e18; mx = 0;
        for (int k = 0; k < it; k++) {
            double t0 = now_ms();
            for (int j = 0; j < nt; j++) {
                args[j] = {src + j * chunk, dst + j * chunk, chunk};
                pthread_create(&th[j], nullptr, cp_worker, &args[j]);
            }
            for (int j = 0; j < nt; j++) pthread_join(th[j], nullptr);
            double dt = now_ms() - t0;
            s += dt; if (dt < mn) mn = dt; if (dt > mx) mx = dt;
        }
        avg = s / it / 1000.0;
        printf("DDR cpu_memcpy_4thr bytes=%zu iters=%d avg_ms=%.2f min_ms=%.2f max_ms=%.2f copy_GBs=%.2f traffic_GBs=%.2f\n",
               bytes, it, avg * 1000, mn, mx, bytes / avg / 1e9, 2.0 * bytes / avg / 1e9);
    }
    // mida buffer write/read (32MB)
    {
        load_libs(); bind_api();
        void *dev = nullptr; midaDeviceConfig dc; memset(&dc, 0, sizeof dc);
        if (A->device_get(&dev, 0, &dc) || !dev) { fprintf(stderr, "device get fail\n"); return 3; }
        buf_t b; memset(static_cast<void*>(&b), 0, sizeof b);
        if (buf_alloc(dev, &b, bytes, "ddr_buf")) return 3;
        double t0 = now_ms();
        buf_write(b, src, bytes);
        double tw = now_ms() - t0;
        printf("DDR mida_buf_write bytes=%zu ms=%.2f write_GBs=%.2f\n", bytes, tw, bytes / (tw / 1000.0) / 1e9);
        t0 = now_ms();
        if (A->mem_cache_start) A->mem_cache_start(b.mem);
        memcpy(dst, b.cpu, bytes);
        if (A->mem_cache_end) A->mem_cache_end(b.mem);
        double tr = now_ms() - t0;
        printf("DDR mida_buf_read bytes=%zu ms=%.2f read_GBs=%.2f\n", bytes, tr, bytes / (tr / 1000.0) / 1e9);
        A->mem_free(b.mem);
    }
    free(src); free(dst);
    printf("DDR_DONE %.1f %s %s\n", now_ms(), freq_str().c_str(), temps_str().c_str());
    return 0;
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------
int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <snap|prefix|scan|full|longrun|nodecost|convbench|ddr> ...\n", argv[0]);
        return 1;
    }
    const char *cmd = argv[1];
    if (!strcmp(cmd, "snap")) return cmd_snap(argc, argv);
    if (!strcmp(cmd, "prefix")) return cmd_prefix(argc, argv);
    if (!strcmp(cmd, "scan")) return cmd_scan(argc, argv);
    if (!strcmp(cmd, "full")) return cmd_full(argc, argv);
    if (!strcmp(cmd, "longrun")) return cmd_longrun(argc, argv);
    if (!strcmp(cmd, "nodecost")) return cmd_nodecost(argc, argv);
    if (!strcmp(cmd, "convbench")) return cmd_convbench(argc, argv);
    if (!strcmp(cmd, "ddr")) return cmd_ddr(argc, argv);
    fprintf(stderr, "unknown cmd %s\n", cmd);
    return 1;
}
