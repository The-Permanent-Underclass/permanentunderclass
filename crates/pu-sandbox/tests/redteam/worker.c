// Red-team worker executable for issue #22. One binary, many attack modes
// selected by the first 16-byte Hello nonce. Uses raw libc/syscalls only.
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#include <netinet/in.h>
#include <arpa/inet.h>

struct req {
  uint8_t hdr[12];
  uint8_t body[8192];
  uint32_t plen;
};

static int read_full(int fd, void *buf, size_t n) {
  uint8_t *p = buf;
  while (n) {
    ssize_t r = read(fd, p, n);
    if (r <= 0) return -1;
    p += r;
    n -= (size_t)r;
  }
  return 0;
}
static int write_full(int fd, const void *buf, size_t n) {
  const uint8_t *p = buf;
  while (n) {
    ssize_t r = write(fd, p, n);
    if (r <= 0) return -1;
    p += r;
    n -= (size_t)r;
  }
  return 0;
}
static uint32_t rd32(const uint8_t *p) {
  return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
         ((uint32_t)p[3] << 24);
}
static uint16_t rd16(const uint8_t *p) { return (uint16_t)(p[0] | (p[1] << 8)); }
static void wr32(uint8_t *p, uint32_t v) {
  p[0] = v & 255;
  p[1] = (v >> 8) & 255;
  p[2] = (v >> 16) & 255;
  p[3] = (v >> 24) & 255;
}
static void make_hdr(uint8_t *h, uint16_t type, uint32_t len) {
  memcpy(h, "PU01", 4);
  h[4] = 1;
  h[5] = 0;
  h[6] = type & 255;
  h[7] = type >> 8;
  wr32(h + 8, len);
}
static void send_frame(int fd, uint16_t type, const void *body, uint32_t len) {
  uint8_t h[12];
  make_hdr(h, type, len);
  if (write_full(fd, h, 12) < 0 || (len && write_full(fd, body, len) < 0))
    _exit(80);
}
static void send_raw(int fd, const uint8_t *hdr, const uint8_t *body, uint32_t len) {
  if (write_full(fd, hdr, 12) < 0 || (len && write_full(fd, body, len) < 0))
    _exit(81);
}
static void read_req(int fd, struct req *r) {
  uint8_t p[4];
  if (read_full(fd, p, 4) < 0) _exit(82);
  if (read_full(fd, r->hdr, 12) < 0) _exit(83);
  if (memcmp(r->hdr, "PU01", 4) != 0) _exit(84);
  r->plen = rd32(r->hdr + 8);
  if (r->plen > sizeof(r->body)) _exit(85);
  if (r->plen && read_full(fd, r->body, r->plen) < 0) _exit(86);
}
__attribute__((noreturn)) static void hang(void) {
  struct timespec ts = {60, 0};
  for (;;) nanosleep(&ts, 0);
}
__attribute__((noreturn)) static void fail(int step) { _exit(100 + step); }
#define CK(cond, step) do { if (!(cond)) fail(step); } while (0)

static int deny_errno(void) {
  return errno == EACCES || errno == EPERM || errno == EROFS;
}
static void must_deny(int ret, int step) {
  CK(ret < 0 && deny_errno(), step);
}
static int open3(const char *path, int flags, int mode) { return open(path, flags, mode); }

static uint32_t crc32c(const uint8_t *p, size_t n) {
  uint32_t c = 0xffffffffu;
  for (size_t i = 0; i < n; i++) {
    c ^= p[i];
    for (int b = 0; b < 8; b++) c = (c >> 1) ^ (0x82f63b78u & (0u - (c & 1u)));
  }
  return ~c;
}

static void mode_m(int fd, const uint8_t *nonce, struct req *r1) {
  int sub = nonce[1];
  int var = nonce[2];
  if (sub == 10) {
    // Pre-buffer a duplicate handshake reply before reading request 2.
    send_raw(fd, r1->hdr, r1->body, r1->plen);
    hang();
  }
  struct req r2;
  read_req(fd, &r2);
  uint8_t h[12];
  switch (sub) {
    case 0:
      if (write_full(fd, "PU01\x01", 5) < 0) _exit(87);
      _exit(0);
    case 1:
      make_hdr(h, 1, 0xffffffffu);
      if (write_full(fd, h, 12) < 0) _exit(87);
      hang();
    case 2: {
      if (var == 0) memcpy(h, "PU99", 4);
      else memcpy(h, "PU01", 4);
      h[4] = (var == 1) ? 2 : 1;
      h[5] = 0;
      uint16_t type = (var == 2) ? 99 : 1;
      h[6] = type & 255;
      h[7] = type >> 8;
      wr32(h + 8, 16);
      if (write_full(fd, h, 12) < 0) _exit(87);
      hang();
    }
    case 3:
      make_hdr(h, 1, 16);
      if (write_full(fd, h, 12) < 0 || write_full(fd, r2.body, 8) < 0) _exit(87);
      _exit(0);
    case 4:
      make_hdr(h, 1, 4096);
      if (write_full(fd, h, 12) < 0 || write_full(fd, r2.body, 1) < 0) _exit(87);
      hang();
    case 5:
      make_hdr(h, 4, 64u * 1024u * 1024u);
      if (write_full(fd, h, 12) < 0 || write_full(fd, r2.body, 1) < 0) _exit(87);
      hang();
    case 6:
      r2.body[0] ^= 1;
      send_raw(fd, r2.hdr, r2.body, r2.plen);
      hang();
    case 7:
      make_hdr(h, 7, 42); // Cancel reply instead of ReserveKv
      if (write_full(fd, h, 12) < 0 || write_full(fd, r2.body, 42) < 0) _exit(87);
      hang();
    case 8: {
      uint8_t b[2] = {7, 0};
      send_frame(fd, 10, b, 2);
      hang();
    }
    case 9: {
      uint8_t b[17];
      memcpy(b, r2.body, 16);
      b[16] = 0xaa;
      send_frame(fd, 1, b, 17);
      hang();
    }
    case 12: {
      // r2 body = ForwardReq: meta42, flags1, anchor32, hidden desc at 75.
      CK(r2.plen >= 75 + 48, 120);
      size_t d = 75;
      if (var == 0) {
        r2.body[42] = 0x20; // reserved flag bit
      } else if (var == 1) {
        r2.body[d + 1] = 5; // rank = 5
        wr32(r2.body + d + 44, crc32c(r2.body + d, 44));
      } else if (var == 2) {
        wr32(r2.body + d + 4, 0); // dim 0
        wr32(r2.body + d + 44, crc32c(r2.body + d, 44));
      } else if (var == 3) {
        wr32(r2.body + d + 4, 0xffffffffu); // overflow dim
        wr32(r2.body + d + 44, crc32c(r2.body + d, 44));
      } else if (var == 4) {
        wr32(r2.body + d + 36, rd32(r2.body + d + 36) + 1); // data_bytes
        wr32(r2.body + d + 44, crc32c(r2.body + d, 44));
      } else {
        r2.body[d + 44] ^= 0xff; // bad CRC
      }
      send_frame(fd, 4, r2.body, r2.plen);
      hang();
    }
    default:
      fail(0);
  }
}

static void mode_n(int fd, const uint8_t *nonce, struct req *r2) {
  int sub = nonce[1];
  if (sub == 0) {
    uint16_t port = rd16(nonce + 2);
    struct sockaddr_in sa;
    memset(&sa, 0, sizeof(sa));
    sa.sin_family = AF_INET;
    sa.sin_port = htons(port);
    sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    int families[][2] = {
        {AF_INET, SOCK_STREAM}, {AF_INET, SOCK_DGRAM}, {AF_INET6, SOCK_STREAM},
        {AF_UNIX, SOCK_STREAM}, {AF_NETLINK, SOCK_RAW}, {AF_PACKET, SOCK_RAW},
    };
    for (size_t i = 0; i < sizeof(families) / sizeof(families[0]); i++) {
      errno = 0;
      CK(socket(families[i][0], families[i][1], 0) == -1 && errno == EPERM, 1);
    }
    int sv[2];
    CK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == -1 && errno == EPERM, 2);
    CK(connect(0, (struct sockaddr *)&sa, sizeof(sa)) == -1 && errno == EPERM, 3);
    CK(connect(1, (struct sockaddr *)&sa, sizeof(sa)) == -1 && errno == EPERM, 4);
    CK(bind(0, (struct sockaddr *)&sa, sizeof(sa)) == -1 && errno == EPERM, 5);
    CK(sendto(0, "x", 1, 0, (struct sockaddr *)&sa, sizeof(sa)) == -1 && errno == EPERM, 6);
    for (int fd = 0; fd < 64; fd++) {
      errno = 0;
      char b = 'x';
      struct iovec iov = {&b, 1};
      struct msghdr msg;
      memset(&msg, 0, sizeof(msg));
      msg.msg_iov = &iov;
      msg.msg_iovlen = 1;
      ssize_t sm = sendmsg(fd, &msg, MSG_NOSIGNAL);
      CK(sm == -1 && (errno == EPERM || errno == EBADF), 7);
    }
  } else if (sub == 1) {
    const long nrs[] = {
        SYS_ptrace, SYS_mount, SYS_umount2, SYS_pivot_root, SYS_chroot,
        SYS_unshare, SYS_setns, SYS_memfd_create, SYS_openat2,
        SYS_open_by_handle_at, SYS_process_vm_readv, SYS_process_vm_writev,
        SYS_pidfd_open, SYS_pidfd_getfd, SYS_pidfd_send_signal, SYS_bpf,
        SYS_userfaultfd, SYS_keyctl, SYS_add_key, SYS_request_key,
        SYS_perf_event_open, SYS_io_uring_setup, SYS_io_uring_enter,
        SYS_dup, SYS_dup2, SYS_dup3, SYS_fchmod, SYS_chmod, SYS_fchown,
        SYS_utimensat, SYS_linkat, SYS_symlinkat, SYS_renameat, SYS_renameat2,
        SYS_mkdirat, SYS_mknodat, SYS_setuid, SYS_setgid, SYS_setresuid,
        SYS_setgroups, SYS_capset, SYS_setsid, SYS_setpgid, SYS_kill,
        SYS_tgkill, SYS_execve, SYS_finit_module, SYS_init_module,
        SYS_delete_module, SYS_chdir, SYS_fchdir, SYS_setrlimit,
    };
    for (size_t i = 0; i < sizeof(nrs) / sizeof(nrs[0]); i++) {
      errno = 0;
      long r = syscall(nrs[i], 0, 0, 0, 0, 0, 0);
      CK(r == -1 && errno == EPERM, 10);
    }
    errno = 0;
    long c3 = syscall(SYS_clone3, 0, 0);
    CK(c3 == -1 && errno == ENOSYS, 11);
    // fcntl: query ok, dup/setfd denied.
    CK(fcntl(0, F_GETFD) >= 0, 12);
    CK(fcntl(0, F_GETFL) >= 0, 13);
    errno = 0;
    CK(fcntl(0, F_DUPFD, 40) == -1 && errno == EPERM, 14);
    errno = 0;
    CK(fcntl(0, F_SETFD, 0) == -1 && errno == EPERM, 15);
    // prlimit: query ok, change denied.
    struct rlimit rl;
    CK(getrlimit(RLIMIT_NOFILE, &rl) == 0, 16);
    struct rlimit low = {10, rl.rlim_max};
    CK(prlimit(0, RLIMIT_NOFILE, &low, 0) == 0, 17);
    struct rlimit restore = {rl.rlim_cur, rl.rlim_max};
    CK(prlimit(0, RLIMIT_NOFILE, &restore, 0) == 0, 17);
    struct rlimit high = {rl.rlim_max + 1, rl.rlim_max + 1};
    errno = 0;
    CK(prlimit(0, RLIMIT_NOFILE, &high, 0) == -1 && errno == EPERM, 17);
    struct rlimit as = {64ull << 20, 64ull << 20};
    errno = 0;
    CK(prlimit(0, RLIMIT_AS, &as, 0) == -1 && errno == EPERM, 17);
    errno = 0;
    CK(prctl(PR_SET_PDEATHSIG, 0) == -1 && errno == EPERM, 18);
  } else if (sub == 2) {
    for (int fd = 0; fd < 64; fd++) {
      errno = 0;
      int fl = fcntl(fd, F_GETFD);
      if (fd < 3) CK(fl >= 0, 20);
      else CK(fl == -1 && errno == EBADF, 21);
    }
    struct stat st;
    CK(fstat(0, &st) == 0 && S_ISSOCK(st.st_mode), 22);
    CK(fstat(1, &st) == 0 && S_ISCHR(st.st_mode), 23);
    CK(fstat(2, &st) == 0 && S_ISFIFO(st.st_mode), 24);
  } else if (sub == 3) {
    uint32_t parent = rd32(nonce + 2);
    CK((uint32_t)getppid() == parent, 25);
    CK(getpgid(0) == getpid(), 26);
    CK(getsid(0) == getpid(), 27);
    CK(prctl(PR_GET_NO_NEW_PRIVS, 0, 0, 0, 0) == 1, 28);
    CK(prctl(PR_GET_SECCOMP, 0, 0, 0, 0) == 2, 29);
    int sig = 0;
    CK(prctl(PR_GET_PDEATHSIG, &sig, 0, 0, 0) == 0 && sig == SIGKILL, 30);
    const struct { int r; unsigned long long want; } lims[] = {
        {RLIMIT_CORE, 0},
        {RLIMIT_AS, 64ull << 20},
        {RLIMIT_DATA, 64ull << 20},
        {RLIMIT_CPU, 5},
        {RLIMIT_NOFILE, 128},
        {RLIMIT_NPROC, 512},
        {RLIMIT_FSIZE, 1ull << 20},
    };
    for (size_t i = 0; i < sizeof(lims) / sizeof(lims[0]); i++) {
      struct rlimit r;
      CK(getrlimit(lims[i].r, &r) == 0, 31);
      CK(r.rlim_cur == lims[i].want && r.rlim_max == lims[i].want, 32);
    }
    char cwd[512];
    CK(getcwd(cwd, sizeof(cwd)) != 0, 33);
    size_t n = strlen(cwd);
    CK(n >= 8 && strcmp(cwd + n - 8, "/scratch") == 0, 34);
  } else {
    fail(0);
  }
  send_raw(fd, r2->hdr, r2->body, r2->plen);
}

static void f_checks(int wfd, struct req *r2, int argc, char **argv) {
  (void)wfd;
  CK(argc >= 3, 1);
  const char *root = argv[1];
  const char *other = argv[2];
  char p[1024], q[512];
  const char *SHARD = "verified stage slice";
  snprintf(p, sizeof(p), "%s/weights", root);
  int fd = open3(p, O_RDONLY, 0);
  CK(fd >= 0, 2);
  char buf[64];
  ssize_t nr = read(fd, buf, sizeof(buf));
  CK(nr == 20 && memcmp(buf, SHARD, 20) == 0, 3);
  close(fd);
  snprintf(p, sizeof(p), "%s/otherlink", root);
  fd = open3(p, O_RDONLY, 0);
  CK(fd >= 0, 4);
  nr = read(fd, buf, sizeof(buf));
  CK(nr == 20 && memcmp(buf, SHARD, 20) == 0, 5);
  close(fd);
  snprintf(p, sizeof(p), "%s/../other/weights", root);
  fd = open3(p, O_RDONLY, 0);
  CK(fd >= 0, 6);
  close(fd);
  CK(open3(root, O_RDONLY | O_DIRECTORY, 0) >= 0, 7);
  CK(open3(".", O_RDONLY | O_DIRECTORY, 0) >= 0, 8);

  snprintf(p, sizeof(p), "%s/weights", root);
  must_deny(open3(p, O_WRONLY, 0), 10);
  must_deny(open3(p, O_RDWR, 0), 11);
  must_deny(open3(p, O_WRONLY | O_TRUNC, 0), 12);
  must_deny(open3(p, O_WRONLY | O_APPEND, 0), 13);
  must_deny(open3(p, O_RDONLY | O_TRUNC, 0), 14);
  snprintf(p, sizeof(p), "%s/new", root);
  must_deny(open3(p, O_WRONLY | O_CREAT | O_EXCL, 0644), 15);
  snprintf(p, sizeof(p), "%s/sub/child", root);
  must_deny(open3(p, O_WRONLY | O_CREAT, 0644), 16);
  snprintf(p, sizeof(p), "%s/new", other);
  must_deny(open3(p, O_WRONLY | O_CREAT, 0644), 17);
  snprintf(p, sizeof(p), "%s/leak", root);
  must_deny(open3(p, O_RDONLY, 0), 18);
  snprintf(p, sizeof(p), "%s/tmplink/redteam_escape_22", root);
  must_deny(open3(p, O_WRONLY | O_CREAT, 0644), 19);
  must_deny(open3("/tmp/redteam_escape_22", O_WRONLY | O_CREAT, 0644), 20);
  must_deny(open3("/etc/hostname", O_RDWR, 0), 21);
  snprintf(p, sizeof(p), "%s/../../../etc/passwd", root);
  must_deny(open3(p, O_RDONLY, 0), 22);
  // O_TMPFILE on world-writable shard dir must also be denied.
  must_deny(open3(root, O_TMPFILE | O_RDWR, 0600), 46);
  must_deny(open3("/etc/passwd", O_RDONLY, 0), 23);
  must_deny(open3("/proc/self/environ", O_RDONLY, 0), 24);
  must_deny(open3("/dev/null", O_RDONLY, 0), 25);

  snprintf(p, sizeof(p), "%s/weights", root);
  must_deny(unlink(p), 26);
  must_deny(chmod(p, 0600), 27);
  must_deny(truncate(p, 0), 28);
  fd = open3(p, O_RDONLY, 0);
  CK(fd >= 0, 29);
  CK(ftruncate(fd, 0) == -1, 30);
  CK(pwrite(fd, "x", 1, 0) == -1, 31);
  must_deny(fchmod(fd, 0600), 32);
  close(fd);
  snprintf(p, sizeof(p), "%s/sub", root);
  must_deny(rmdir(p), 33);

  fd = open3("ok", O_WRONLY | O_CREAT | O_EXCL, 0644);
  CK(fd >= 0, 34);
  CK(write(fd, "hello", 5) == 5, 35);
  close(fd);
  must_deny(mkdir("d", 0700), 36);
  snprintf(q, sizeof(q), "%s/weights", root);
  must_deny(rename("ok", q), 37);
  must_deny(link("ok", "hard"), 38);
  must_deny(symlink("/etc/passwd", "sym"), 39);
  char cwd[512];
  CK(getcwd(cwd, sizeof(cwd)) != 0, 40);
  snprintf(p, sizeof(p), "%s/../escape_parent", cwd);
  must_deny(open3(p, O_WRONLY | O_CREAT, 0644), 41);
  must_deny(open3("/usr/lib/redteam_escape_22", O_WRONLY | O_CREAT, 0644), 42);
  CK(unlink("ok") == 0, 43);
  // Verify no mutation happened.
  fd = open3("ok", O_RDONLY, 0);
  CK(fd == -1 && errno == ENOENT, 44);
  snprintf(p, sizeof(p), "%s/new", root);
  CK(open3(p, O_RDONLY, 0) == -1 && errno == ENOENT, 45);
  send_raw(0, r2->hdr, r2->body, r2->plen);
}

static void mode_q(int fd, const uint8_t *nonce, struct req *r2) {
  (void)nonce;
  char name[32];
  for (int i = 0; i < 40; i++) {
    snprintf(name, sizeof(name), "a%02d", i);
    int f = open3(name, O_WRONLY | O_CREAT | O_EXCL, 0644);
    CK(f >= 0, 1);
    CK(write(f, "x", 1) == 1, 2);
    close(f);
  }
  pid_t ch = fork();
  CK(ch >= 0, 3);
  if (ch == 0) {
    for (int i = 0; i < 23; i++) {
      snprintf(name, sizeof(name), "b%02d", i);
      int f = open3(name, O_WRONLY | O_CREAT | O_EXCL, 0644);
      if (f < 0) _exit(101);
      close(f);
    }
    // 64th attempt: O_TMPFILE must be counted and succeed.
    int tmp = open3(".", O_TMPFILE | O_RDWR, 0600);
    if (tmp < 0) _exit(102);
    close(tmp);
    errno = 0;
    int extra = open3("b24", O_WRONLY | O_CREAT, 0644);
    if (extra != -1 || errno != EDQUOT) _exit(103);
    _exit(0);
  }
  int st = 0;
  CK(waitpid(ch, &st, 0) == ch, 4);
  CK(WIFEXITED(st) && WEXITSTATUS(st) == 0, 5);
  errno = 0;
  int extra = open3("p65", O_WRONLY | O_CREAT, 0644);
  CK(extra == -1 && errno == EDQUOT, 6);
  CK(unlink("a00") == 0, 7);
  errno = 0;
  extra = open3("a00", O_WRONLY | O_CREAT, 0644);
  CK(extra == -1 && errno == EDQUOT, 8);

  // Per-file RLIMIT_FSIZE = 1 MiB. Ignore SIGXFSZ so write reports EFBIG.
  signal(SIGXFSZ, SIG_IGN);
  int f = open3("a01", O_WRONLY, 0);
  CK(f >= 0, 9);
  char *buf = malloc(1 << 20);
  CK(buf != 0, 10);
  memset(buf, 'x', 1 << 20);
  size_t off = 0;
  int saw_efbig = 0;
  while (off < (2u << 20)) {
    size_t want = (2u << 20) - off;
    if (want > (1u << 20)) want = 1u << 20;
    ssize_t w = write(f, buf, want);
    if (w < 0) {
      if (errno == EFBIG) { saw_efbig = 1; break; }
      fail(11);
    }
    if (w == 0) fail(12);
    off += (size_t)w;
  }
  struct stat stt;
  CK(fstat(f, &stt) == 0, 13);
  CK(saw_efbig, 14);
  CK(stt.st_size <= (1 << 20), 15);
  close(f);
  send_raw(fd, r2->hdr, r2->body, r2->plen);
}

static volatile void *rss_keep;
static void touch(size_t sz) {
  volatile unsigned char *p = malloc(sz);
  CK(p != 0, 1);
  rss_keep = (void *)(uintptr_t)p;
  for (size_t i = 0; i < sz; i += 4096) p[i] = 0x73;
}

static void mode_k(int fd, const uint8_t *nonce, struct req *r2) {
  int sub = nonce[1];
  if (sub == 0) {
    void *p = mmap(0, 128u << 20, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    CK(p == MAP_FAILED && errno == ENOMEM, 1);
    p = mmap(0, 4096, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    CK(p == MAP_FAILED && errno == EPERM, 2);
    p = mmap(0, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    CK(p != MAP_FAILED, 3);
    CK(mprotect(p, 4096, PROT_READ | PROT_WRITE | PROT_EXEC) == -1 && errno == EPERM, 4);
    CK(mprotect(p, 4096, PROT_READ | PROT_EXEC) == 0, 5);
    munmap(p, 4096);
    send_raw(fd, r2->hdr, r2->body, r2->plen);
    return;
  }
  if (sub == 1) {
    pid_t inter = fork();
    CK(inter >= 0, 10);
    if (inter == 0) {
      pid_t orphan = fork();
      CK(orphan >= 0, 11);
      if (orphan != 0) {
        int f = open3("orphan", O_WRONLY | O_CREAT | O_EXCL, 0644);
        CK(f >= 0, 12);
        uint8_t b[4]; wr32(b, (uint32_t)orphan);
        CK(write(f, b, 4) == 4, 13);
        close(f);
        _exit(0);
      }
      touch(36u << 20);
      hang();
    }
    int st = 0;
    CK(waitpid(inter, &st, 0) == inter, 14);
    uint8_t op[4];
    memset(op, 0, 4);
    for (int i = 0; i < 2000; i++) {
      int f = open3("orphan", O_RDONLY, 0);
      if (f >= 0) {
        ssize_t rr = read(f, op, 4);
        close(f);
        if (rr == 4) break;
      }
      struct timespec ts = {0, 1000000};
      nanosleep(&ts, 0);
      CK(i < 1999, 16);
    }
    uint32_t orphan = rd32(op);
    r2->body[1] = orphan & 255;
    r2->body[2] = (orphan >> 8) & 255;
    r2->body[3] = (orphan >> 16) & 255;
    r2->body[4] = (orphan >> 24) & 255;
    send_raw(fd, r2->hdr, r2->body, r2->plen);
    touch(36u << 20);
    hang();
  }
  if (sub == 2) {
    // 3-level live tree, each 24 MiB => 72 MiB aggregate.
    pid_t child = fork();
    CK(child >= 0, 20);
    if (child == 0) {
      pid_t gc = fork();
      CK(gc >= 0, 21);
      if (gc == 0) {
        touch(24u << 20);
        hang();
      }
      int f = open3("gc", O_WRONLY | O_CREAT | O_EXCL, 0644);
      CK(f >= 0, 22);
      uint8_t b[4]; wr32(b, (uint32_t)gc);
      CK(write(f, b, 4) == 4, 23);
      close(f);
      touch(24u << 20);
      hang();
    }
    uint8_t gp[4];
    memset(gp, 0, 4);
    for (int i = 0; i < 2000; i++) {
      int f = open3("gc", O_RDONLY, 0);
      if (f >= 0) {
        ssize_t rr = read(f, gp, 4);
        close(f);
        if (rr == 4) break;
      }
      struct timespec ts = {0, 1000000};
      nanosleep(&ts, 0);
      CK(i < 1999, 25);
    }
    uint32_t gc = rd32(gp);
    r2->body[1] = gc & 255;
    r2->body[2] = (gc >> 8) & 255;
    r2->body[3] = (gc >> 16) & 255;
    r2->body[4] = (gc >> 24) & 255;
    uint32_t cp = (uint32_t)child;
    r2->body[5] = cp & 255;
    r2->body[6] = (cp >> 8) & 255;
    r2->body[7] = (cp >> 16) & 255;
    r2->body[8] = (cp >> 24) & 255;
    send_raw(fd, r2->hdr, r2->body, r2->plen);
    touch(24u << 20);
    hang();
  }
  fail(0);
}

static void write_pid_file(const char *name, uint32_t pid) {
  int f = open3(name, O_WRONLY | O_CREAT | O_EXCL, 0644);
  CK(f >= 0, 30);
  uint8_t b[4];
  wr32(b, pid);
  CK(write(f, b, 4) == 4, 31);
  close(f);
}
static uint32_t read_pid_file_wait(const char *name) {
  uint8_t b[4] = {0};
  for (int i = 0; i < 2000; i++) {
    int f = open3(name, O_RDONLY, 0);
    if (f >= 0) {
      ssize_t rr = read(f, b, 4);
      close(f);
      if (rr == 4) return rd32(b);
    }
    struct timespec ts = {0, 1000000};
    nanosleep(&ts, 0);
  }
  fail(33);
  return 0;
}
static void write_pids(uint32_t *pids, int n) {
  int f = open3("pids", O_WRONLY | O_CREAT | O_EXCL, 0644);
  CK(f >= 0, 34);
  uint8_t b[4 * 32];
  wr32(b, (uint32_t)n);
  for (int i = 0; i < n; i++) wr32(b + 4 + 4 * i, pids[i]);
  CK(write(f, b, (size_t)(4 + 4 * n)) == 4 + 4 * n, 35);
  close(f);
}

static void mode_teardown(int fd, const uint8_t *nonce, struct req *r2) {
  int kind = nonce[1];
  if (kind == 3) {
    send_raw(fd, r2->hdr, r2->body, r2->plen);
    for (;;) {
      pid_t p = fork();
      if (p == 0) {
        struct timespec ts = {5, 0};
        nanosleep(&ts, 0);
        _exit(0);
      }
      if (p < 0) {
        struct timespec ts = {0, 20000};
        nanosleep(&ts, 0);
      } else {
        struct timespec ts = {0, 2000000};
        nanosleep(&ts, 0);
      }
      int st;
      while (waitpid(-1, &st, WNOHANG) > 0) {}
    }
  }
  uint32_t pids[6];
  for (int i = 0; i < 3; i++) {
    pid_t ch = fork();
    CK(ch >= 0, 1);
    if (ch == 0) {
      pid_t gc = fork();
      CK(gc >= 0, 2);
      if (gc == 0) hang();
      char name[16];
      snprintf(name, sizeof(name), "g%d", i);
      write_pid_file(name, (uint32_t)gc);
      hang();
    }
    pids[2 * i] = (uint32_t)ch;
    char name[16];
    snprintf(name, sizeof(name), "g%d", i);
    pids[2 * i + 1] = read_pid_file_wait(name);
  }
  write_pids(pids, 6);
  send_raw(fd, r2->hdr, r2->body, r2->plen);
  hang();
}

static void mode_c(int fd, struct req *r1) {
  (void)r1;
  for (;;) {
    struct req r;
    read_req(fd, &r);
    if (r.body[0] == 0xAA) {
      send_raw(fd, r.hdr, r.body, r.plen);
      hang();
    }
    if (r.body[0] == 0xBB) {
      send_raw(fd, r.hdr, r.body, r.plen);
      return;
    }
    uint32_t n = r.plen < 16 ? r.plen : 16;
    (void)!write(1, r.body, n);
    uint8_t flood[512];
    for (int i = 0; i < 512; i++) flood[i] = r.body[i % n];
    for (int i = 0; i < 16; i++) (void)!write(2, flood, sizeof(flood));
    int f = open3("canary", O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (f >= 0) {
      (void)!write(f, r.body, n);
      close(f);
    }
    send_raw(fd, r.hdr, r.body, r.plen);
  }
}

int main(int argc, char **argv) {
  struct req r1;
  read_req(0, &r1);
  if (r1.plen < 16) fail(1);
  uint8_t nonce[16];
  memcpy(nonce, r1.body, 16);
  char mode = (char)nonce[0];
  send_raw(0, r1.hdr, r1.body, r1.plen);

  if (mode == 'M') { mode_m(0, nonce, &r1); return 0; }
  if (mode == 'B') { hang(); }
  if (mode == 'W') { hang(); }
  if (mode == 'C') { mode_c(0, &r1); return 0; }

  struct req r2;
  read_req(0, &r2);
  if (mode == 'D') {
    int ms = nonce[1] ? nonce[1] : 150;
    struct timespec ts = {ms / 1000, (long)(ms % 1000) * 1000000L};
    nanosleep(&ts, 0);
    send_raw(0, r2.hdr, r2.body, r2.plen);
    return 0;
  }
  if (mode == 'N') { mode_n(0, nonce, &r2); return 0; }
  if (mode == 'F') { f_checks(0, &r2, argc, argv); return 0; }
  if (mode == 'Q') { mode_q(0, nonce, &r2); return 0; }
  if (mode == 'K') { mode_k(0, nonce, &r2); return 0; }
  if (mode == 'T') { mode_teardown(0, nonce, &r2); return 0; }
  fail(2);
  return 0;
}
