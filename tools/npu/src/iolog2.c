// iolog2.c — LD_PRELOAD syscall tracer for NPU stack bring-up.
// Logs open/openat/ioctl/read/write/close on NPU-related fds with payload hex.
#define _GNU_SOURCE
#include <stdarg.h>
#include <stdio.h>
#include <fcntl.h>
#include <dlfcn.h>
#include <errno.h>
#include <unistd.h>
#include <string.h>
#include <sys/ioctl.h>
#include <pthread.h>

static int (*real_open)(const char*, int, ...);
static int (*real_openat)(int, const char*, int, ...);
static int (*real_ioctl)(int, int, void*);
static ssize_t (*real_read)(int, void*, size_t);
static ssize_t (*real_write)(int, const void*, size_t);
static int (*real_close)(int);
static __thread int in_log;
static char fdname[512][64];
static int nfds;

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
static const char *fname(int fd) {
    if (fd < 0 || fd >= 512) return "?";
    return fdname[fd][0] ? fdname[fd] : "?";
}
static int rel(const char *p) {
    return p && (strstr(p, "/dev/hpc") || strstr(p, "/dev/dma_heap") || strstr(p, "/dev/xr") ||
                 strstr(p, "/dev/xvp") || strstr(p, "/dev/npu") || strstr(p, "/dev/galcore") ||
                 strstr(p, "/dev/ocm") || strstr(p, "libNPURuntime") || strstr(p, "libxnumd") ||
                 strstr(p, "libxnnl") || strstr(p, "libtim-vx"));
}
static void hexlog(const char *tag, int fd, const void *buf, size_t n) {
    const unsigned char *p = (const unsigned char*)buf;
    char line[3*64 + 1];
    size_t show = n < 64 ? n : 64;
    for (size_t i = 0; i < show; i++) sprintf(line + 3*i, "%02x ", p[i]);
    line[3*show] = 0;
    dprintf(2, "[t] %s fd=%d(%s) n=%zu %s\n", tag, fd, fname(fd), n, line);
}
static void setname(int fd, const char *p) {
    if (fd >= 0 && fd < 512) { strncpy(fdname[fd], p, 63); fdname[fd][63] = 0; }
}

int open(const char *p, int flags, ...) {
    init();
    mode_t m = 0;
    if (flags & O_CREAT) { va_list a; va_start(a, flags); m = va_arg(a, int); va_end(a); }
    int r = real_open(p, flags, m);
    if (rel(p)) { setname(r, p); in_log = 1; dprintf(2, "[t] open(%s)=%d\n", p, r); in_log = 0; }
    return r;
}
int open64(const char *p, int flags, ...) {
    init();
    mode_t m = 0;
    if (flags & O_CREAT) { va_list a; va_start(a, flags); m = va_arg(a, int); va_end(a); }
    int r = real_open(p, flags, m);
    if (rel(p)) { setname(r, p); in_log = 1; dprintf(2, "[t] open64(%s)=%d\n", p, r); in_log = 0; }
    return r;
}
int __open_2(const char *p, int flags) { return open(p, flags); }
int openat(int d, const char *p, int flags, ...) {
    init();
    mode_t m = 0;
    if (flags & O_CREAT) { va_list a; va_start(a, flags); m = va_arg(a, int); va_end(a); }
    int r = real_openat(d, p, flags, m);
    if (rel(p)) { setname(r, p); in_log = 1; dprintf(2, "[t] openat(%s)=%d\n", p, r); in_log = 0; }
    return r;
}
int __openat_2(int d, const char *p, int flags) { return openat(d, p, flags, 0); }

int ioctl(int fd, int req, ...) {
    init();
    va_list a; va_start(a, req); void *arg = va_arg(a, void*); va_end(a);
    int r = real_ioctl(fd, req, arg);
    int e = errno;
    if (fd >= 0 && fd < 512 && fdname[fd][0] && !in_log) {
        in_log = 1;
        unsigned long long reqv = (unsigned)req;
        dprintf(2, "[t] ioctl(fd=%d(%s), 0x%llx)=%d errno=%d\n", fd, fdname[fd], reqv, r, r < 0 ? e : 0);
        if (arg && r == 0) {
            size_t n = 0;
            unsigned dir = (reqv >> 30) & 3, sz = (reqv >> 16) & 0x3fff;
            if (dir == 0 || dir == 1) n = sz > 128 ? 128 : sz;      /* read/write from kernel */
            if (dir == 2 || dir == 3) n = sz > 128 ? 128 : sz;
            if (n) hexlog("ioctl-arg", fd, arg, n);
        }
        in_log = 0;
    }
    errno = e; return r;
}
ssize_t read(int fd, void *buf, size_t n) {
    init();
    ssize_t r = real_read(fd, buf, n);
    if (r > 0 && fd >= 0 && fd < 512 && fdname[fd][0] && !in_log) {
        in_log = 1; dprintf(2, "[t] read fd=%d(%s) n=%zu r=%zd\n", fd, fdname[fd], n, r);
        if (r) hexlog("read-data", fd, buf, (size_t)r);
        in_log = 0;
    }
    return r;
}
ssize_t write(int fd, const void *buf, size_t n) {
    init();
    if (fd >= 0 && fd < 512 && fdname[fd][0] && !in_log) {
        in_log = 1; dprintf(2, "[t] write fd=%d(%s) n=%zu\n", fd, fdname[fd], n);
        if (buf && n) hexlog("write-data", fd, buf, n);
        in_log = 0;
    }
    return real_write(fd, buf, n);
}
int close(int fd) {
    init();
    int r = real_close(fd);
    if (fd >= 0 && fd < 512) fdname[fd][0] = 0;
    return r;
}
