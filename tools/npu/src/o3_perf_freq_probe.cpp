// o3_perf_freq_probe.cpp - probe NPU devfreq/QoS mechanism and freq requests.
// /dev/npu_freq_qos_min|max: open adds a FREQ_QOS_MIN/MAX request (default),
// write accepts 4-byte binary s32 or hex string (kstrtos32_from_user base 16),
// release removes the request.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <cstdint>
#include <fcntl.h>
#include <unistd.h>
#include <sys/wait.h>

static long long rd(const char *p, long long d = -1) {
    FILE *f = fopen(p, "r"); if (!f) return d;
    long long v = d; if (fscanf(f, "%lld", &v) != 1) v = d;
    fclose(f); return v;
}
static void pr(const char *tag, long long hz) {
    printf("%s: cur_freq=%lld Hz", tag, hz);
    long long mn = rd("/sys/class/devfreq/npu_freq/min_freq"), mx = rd("/sys/class/devfreq/npu_freq/max_freq");
    printf(" (min=%lld max=%lld)\n", mn, mx);
    fflush(stdout);
}
static long long cur() { return rd("/sys/class/devfreq/npu_freq/cur_freq"); }
static void state() {
    printf("governor=%lld cur=%lld Hz\n", rd("/sys/class/devfreq/npu_freq/governor", 0), cur());
    { FILE *f = fopen("/sys/class/devfreq/npu_freq/governor", "r"); char b[64] = {0}; if (f) { if(!fgets(b, sizeof b, f)) b[0]=0; fclose(f); printf("governor_name=%s", b); } }
    { FILE *f = fopen("/sys/class/devfreq/npu_freq/available_frequencies", "r"); char b[256] = {0}; if (f) { if(!fgets(b, sizeof b, f)) b[0]=0; fclose(f); printf("avail=%s", b); } }
    int fd = open("/dev/npu_freq_qos_min", O_RDONLY); if (fd >= 0) { int32_t v = -1; ssize_t n = read(fd, &v, 4); printf("qos_min_read n=%zd v=%d\n", n, v); close(fd); } else printf("qos_min open errno=%d\n", errno);
    fd = open("/dev/npu_freq_qos_max", O_RDONLY); if (fd >= 0) { int32_t v = -1; ssize_t n = read(fd, &v, 4); printf("qos_max_read n=%zd v=%d\n", n, v); close(fd); } else printf("qos_max open errno=%d\n", errno);
    pr("after state", cur());
    { FILE *f = fopen("/sys/class/devfreq/npu_freq/trans_stat", "r"); if (f) { char line[256]; int n=0; while (fgets(line, sizeof line, f) && n < 6) { printf("ts: %s", line); n++; } fclose(f); } }
}
static int open_qos(const char *dev, int *pfd) {
    int fd = open(dev, O_RDWR);
    if (fd < 0) { fprintf(stderr, "open %s: errno=%d (%s)\n", dev, errno, strerror(errno)); return -1; }
    *pfd = fd; return 0;
}
static int wr_bin(int fd, int32_t v) {
    ssize_t n = write(fd, &v, 4);
    if (n != 4) { fprintf(stderr, "write bin %d -> n=%zd errno=%d (%s)\n", v, n, errno, strerror(errno)); return -1; }
    return 0;
}
int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: state | hold <hz> <ms> | maxhold <hz> <ms> | seq <hz1> <hz2> <ms> | uid <uid> [gid]\n"); return 2; }
    const char *cmd = argv[1];
    if (!strcmp(cmd, "state")) { state(); return 0; }
    if (!strcmp(cmd, "hold") || !strcmp(cmd, "maxhold")) {
        long long hz = atoll(argv[2]); int ms = atoi(argv[3]);
        int *dummy = nullptr; (void)dummy;
        int fd; pr("before", cur());
        if (open_qos(!strcmp(cmd, "hold") ? "/dev/npu_freq_qos_min" : "/dev/npu_freq_qos_max", &fd)) return 1;
        usleep(50 * 1000); pr("after open(default)", cur());
        if (wr_bin(fd, (int32_t)hz)) { close(fd); return 1; }
        usleep(100 * 1000); pr("after write", cur());
        int left = ms - 150; if (left > 0) usleep(left * 1000);
        pr("before close", cur());
        close(fd);
        usleep(300 * 1000); pr("after close+300ms", cur());
        return 0;
    }
    if (!strcmp(cmd, "seq")) {
        long long hz1 = atoll(argv[2]), hz2 = atoll(argv[3]); int ms = atoi(argv[4]);
        int fd; pr("before", cur());
        if (open_qos("/dev/npu_freq_qos_min", &fd)) return 1;
        if (wr_bin(fd, (int32_t)hz1)) return 1;
        usleep(ms * 1000); char t[64]; snprintf(t, sizeof t, "after %lld", hz1); pr(t, cur());
        if (wr_bin(fd, (int32_t)hz2)) return 1;
        usleep(ms * 1000); snprintf(t, sizeof t, "after %lld", hz2); pr(t, cur());
        close(fd); usleep(300 * 1000); pr("after close+300ms", cur());
        return 0;
    }
    if (!strcmp(cmd, "uid")) {
        uid_t u = (uid_t)atoi(argv[2]); gid_t g = argc > 4 ? (gid_t)atoi(argv[4]) : (gid_t)u;
        int32_t hz = argc > 3 ? (int32_t)atoll(argv[3]) : 0;
        pr("parent before", cur());
        pid_t p = fork();
        if (p == 0) {
            setgid(g); setuid(u);
            printf("child uid=%d euid=%d gid=%d\n", getuid(), geteuid(), getgid()); fflush(stdout);
            int fd = open("/dev/npu_freq_qos_min", O_RDWR);
            printf("child open min O_RDWR -> %d errno=%d (%s)\n", fd, errno, strerror(errno)); fflush(stdout);
            if (fd >= 0) {
                if (hz) { ssize_t n = write(fd, &hz, 4); printf("child write %d -> n=%zd errno=%d\n", hz, n, errno); fflush(stdout); }
                sleep(2);
                close(fd);
            }
            fd = open("/dev/npu_freq_qos_max", O_RDWR);
            printf("child open max O_RDWR -> %d errno=%d (%s)\n", fd, errno, strerror(errno)); fflush(stdout);
            if (fd >= 0) close(fd);
            fd = open("/sys/class/devfreq/npu_freq/cur_freq", O_RDONLY);
            printf("child open cur_freq -> %d errno=%d (%s)\n", fd, errno, strerror(errno)); fflush(stdout);
            if (fd >= 0) close(fd);
            _exit(0);
        }
        usleep(400 * 1000); pr("parent during child hold", cur());
        int st = 0; waitpid(p, &st, 0);
        usleep(400 * 1000); pr("parent after child exit", cur());
        printf("child status=%d\n", st);
        return 0;
    }
    fprintf(stderr, "unknown cmd %s\n", cmd); return 2;
}
