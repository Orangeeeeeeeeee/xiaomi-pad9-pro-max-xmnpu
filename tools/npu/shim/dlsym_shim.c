#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void *(*real_dlsym_fn)(void *, const char *);
static int (*real_barrier_fn)(void **, void *);
static int barrier_calls = 0;

static int my_barrier(void **out, void *sub) {
    barrier_calls++;
    if (barrier_calls <= 3 || (barrier_calls % 50) == 0)
        fprintf(stderr, "[dlsymshim] barrier call #%d\n", barrier_calls);
    if (getenv("SHIM_SKIP_BARRIER")) {
        if (out) *out = (void *)0;
        return 0;
    }
    if (real_barrier_fn) return real_barrier_fn(out, sub);
    return 1;
}

__attribute__((constructor)) static void init_shim(void) {
    real_dlsym_fn = (void *(*)(void *, const char *))dlvsym(RTLD_NEXT, "dlsym", "LIBC");
    if (!real_dlsym_fn) real_dlsym_fn = (void *(*)(void *, const char *))dlvsym(RTLD_NEXT, "dlsym", "LIBC");
    if (!real_dlsym_fn) { fprintf(stderr, "[dlsymshim] no real dlsym\n"); return; }
    void *h = dlopen("/vendor/lib64/libxnumd.so", RTLD_NOW | RTLD_GLOBAL);
    if (h) real_barrier_fn = (int (*)(void **, void *))real_dlsym_fn(h, "midaSubgraphAddBarrierNode");
    fprintf(stderr, "[dlsymshim] init real=%p barrier=%p\n", (void*)real_dlsym_fn, (void*)real_barrier_fn);
}

void *dlsym(void *h, const char *name) {
    if (!real_dlsym_fn) real_dlsym_fn = (void *(*)(void *, const char *))dlvsym(RTLD_NEXT, "dlsym", "LIBC");
    if (getenv("SHIM_SKIP_BARRIER") && name && strcmp(name, "midaSubgraphAddBarrierNode") == 0)
        return (void *)&my_barrier;
    return real_dlsym_fn(h, name);
}
