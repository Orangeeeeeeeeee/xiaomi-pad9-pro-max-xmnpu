// o1compat.c — LD_PRELOAD experiment: let O1 libNPURuntime proceed past its
// hpc_rpmsg ioctl ABI on an O3 device by faking the O1 memory-map ioctl and
// logging (not forwarding, by default) the user-level firmware messages.
#define _GNU_SOURCE
#include <stdarg.h>
#include <stdio.h>
#include <fcntl.h>
#include <dlfcn.h>
#include <errno.h>
#include <unistd.h>
#include <string.h>
#include <stdint.h>
#include <stdlib.h>
#include <sys/ioctl.h>
#include <pthread.h>

static int (*real_open)(const char*, int, ...);
static int (*real_openat)(int, const char*, int, ...);
static int (*real_ioctl)(int, int, void*);
static ssize_t (*real_read)(int, void*, size_t);
static ssize_t (*real_write)(int, const void*, size_t);
static int (*real_close)(int);
static __thread int in_shim;
static int rpmsg_fds[512];
static int nwrites;
static int nreads;

static void init(void) {
    if (!real_ioctl) {
        real_ioctl = dlsym(RTLD_NEXT, "ioctl");
        real_open = dlsym(RTLD_NEXT, "open");
        real_openat = dlsym(RTLD_NEXT, "openat");
        real_read = dlsym(RTLD_NEXT, "read");
        real_write = dlsym(RTLD_NEXT, "write");
        real_close = dlsym(RTLD_NEXT, "close");
    }
}
static void dump(const char *tag, int fd, const void *buf, size_t n) {
    const unsigned char *p = (const unsigned char*)buf;
    size_t show = n > 128 ? 128 : n;
    char out[3*128 + 1];
    for (size_t i = 0; i < show; i++) sprintf(out + 3*i, "%02x ", p[i]);
    out[3*show] = 0;
    dprintf(2, "[o1c] %s fd=%d n=%zu %s\n", tag, fd, n, out);
}
int open(const char *p, int flags, ...) {
    init();
    mode_t m = 0;
    if (flags & O_CREAT) { va_list a; va_start(a, flags); m = va_arg(a, int); va_end(a); }
    int r = real_open(p, flags, m);
    if (r >= 0 && r < 512 && p && strstr(p, "/dev/hpc-rpmsg")) {
        rpmsg_fds[r] = 1; in_shim = 1; dprintf(2, "[o1c] open hpc-rpmsg=%d\n", r); in_shim = 0;
    }
    return r;
}
int open64(const char *p, int flags, ...) {
    init();
    mode_t m = 0;
    if (flags & O_CREAT) { va_list a; va_start(a, flags); m = va_arg(a, int); va_end(a); }
    int r = real_open(p, flags, m);
    if (r >= 0 && r < 512 && p && strstr(p, "/dev/hpc-rpmsg")) {
        rpmsg_fds[r] = 1; in_shim = 1; dprintf(2, "[o1c] open64 hpc-rpmsg=%d\n", r); in_shim = 0;
    }
    return r;
}
int __open_2(const char *p, int flags) { return open(p, flags); }
int openat(int d, const char *p, int flags, ...) {
    init();
    mode_t m = 0;
    if (flags & O_CREAT) { va_list a; va_start(a, flags); m = va_arg(a, int); va_end(a); }
    int r = real_openat(d, p, flags, m);
    if (r >= 0 && r < 512 && p && strstr(p, "/dev/hpc-rpmsg")) {
        rpmsg_fds[r] = 1; in_shim = 1; dprintf(2, "[o1c] openat hpc-rpmsg=%d\n", r); in_shim = 0;
    }
    return r;
}
int __openat_2(int d, const char *p, int flags) { return openat(d, p, flags, 0); }

int ioctl(int fd, int req, ...) {
    init();
    va_list a; va_start(a, req); void *arg = va_arg(a, void*); va_end(a);
    int e = 0;
    if (fd >= 0 && fd < 512 && rpmsg_fds[fd] && !in_shim) {
        in_shim = 1;
        unsigned rq = (unsigned)req;
        if (rq == 0xc03c5800u) {
            // O1 struct hpc_rpmsg_mem_info (60 bytes)
            unsigned char *b = (unsigned char*)arg;
            dump("O1 map buf before", fd, b, 60);
            // fields: +0 heap_status, +4 fd, +8 size(u32), +12 type, +16 idr;
            //         +20 mcu {flag,flag4k,prot,sid,ssid,da}; +40 vip {...}
            int fdval = 0, sz = 0; memcpy(&fdval, b + 4, 4); memcpy(&sz, b + 8, 4);
            uint32_t base = 0x70000000u + (uint32_t)(fdval & 0xff) * 0x100000u;
            for (int off = 0; off < 60; off += 40) {
                (void)off;
            }
            // mcu at +24? (60-byte struct: 4*5=20 prefix? try offsets in map_info: flag@0 flag4k@1 prot@4 sid@8 ssid@12 da@16)
            for (int o = 20; o + 20 <= 60; o += 20) {
                unsigned char fl = 1, fl4k = 0; memcpy(b + o, &fl, 1); memcpy(b + o + 1, &fl4k, 1);
                memcpy(b + o + 16, &base, 4);
            }
            dump("O1 map buf fake", fd, b, 60);
            in_shim = 0; return 0;
        }
        if (rq == 0x5802u || rq == 0x801c5800u) { in_shim = 0; return 0; }
        dprintf(2, "[o1c] passthrough ioctl fd=%d req=0x%x\n", fd, rq);
        in_shim = 0;
    }
    int r = real_ioctl(fd, req, arg);
    return r;
}
ssize_t write(int fd, const void *buf, size_t n) {
    init();
    if (fd >= 0 && fd < 512 && rpmsg_fds[fd]) {
        in_shim = 1;
        nwrites++;
        dprintf(2, "[o1c] O1 write #%d n=%zu\n", nwrites, n);
        if (buf && n) dump("O1 write-data", fd, buf, n);
        in_shim = 0;
        return (ssize_t)n; // do NOT forward to O3 firmware
    }
    return real_write(fd, buf, n);
}
ssize_t read(int fd, void *buf, size_t n) {
    init();
    if (fd >= 0 && fd < 512 && rpmsg_fds[fd]) {
        nreads++;
        if (nreads <= 8) { in_shim = 1; dprintf(2, "[o1c] O1 read #%d n=%zu -> EAGAIN\n", nreads, n); in_shim = 0; }
        errno = EAGAIN;
        return -1;
    }
    return real_read(fd, buf, n);
}
int close(int fd) {
    init();
    if (fd >= 0 && fd < 512) rpmsg_fds[fd] = 0;
    return real_close(fd);
}
