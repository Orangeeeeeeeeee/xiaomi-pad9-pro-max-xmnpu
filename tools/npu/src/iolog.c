#define _GNU_SOURCE
#include <stdarg.h>
#include <stdio.h>
#include <fcntl.h>
#include <dlfcn.h>
#include <errno.h>
#include <unistd.h>
#include <sys/ioctl.h>
static int (*real_open)(const char*, int, ...);
static int (*real_openat)(int, const char*, int, ...);
static int (*real_ioctl)(int, int, void*);
static void init(void){ if(!real_ioctl){ real_ioctl=dlsym(RTLD_NEXT,"ioctl"); real_open=dlsym(RTLD_NEXT,"open"); real_openat=dlsym(RTLD_NEXT,"openat"); } }
int open(const char *p, int flags, ...){ init(); mode_t m=0; if(flags&O_CREAT){va_list a; va_start(a,flags); m=va_arg(a,int); va_end(a);} int r=real_open(p,flags,m); dprintf(2,"[io] open(%s)=%d\n",p,r); return r; }
int __open_2(const char *p, int flags){ init(); int r=real_open(p,flags,0); dprintf(2,"[io] open2(%s)=%d\n",p,r); return r; }
int openat(int d, const char *p, int flags, ...){ init(); mode_t m=0; if(flags&O_CREAT){va_list a; va_start(a,flags); m=va_arg(a,int); va_end(a);} int r=real_openat(d,p,flags,m); dprintf(2,"[io] openat(%s)=%d\n",p,r); return r; }
int __openat_2(int d, const char *p, int flags){ init(); int r=real_openat(d,p,flags,0); dprintf(2,"[io] openat2(%s)=%d\n",p,r); return r; }
int ioctl(int fd, int req, ...){ init(); va_list a; va_start(a,req); void *arg=va_arg(a,void*); va_end(a); int r=real_ioctl(fd,req,arg); int e=errno; dprintf(2,"[io] ioctl(fd=%d, 0x%lx)=%d errno=%d\n",fd,req,r,r<0?e:0); errno=e; return r; }
