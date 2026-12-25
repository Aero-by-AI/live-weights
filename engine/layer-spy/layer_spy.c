// Read only: while the engine computes, keeps the state (res) at the end of each layer for ONE row of the batch.
// layer_spy PID IDX RES DIM LAYERS W K ; stdin "row\n" arms, "fim\n" ends; stdout: int32 -1 (armed); int32 n, layers seen, us per copy; n*(int32 layer, int32 whole, int32 exp[K], float weight[K], float dim)
// Order inside the engine: attention sum of layer L -> router L (idx changes) -> experts sum of L (res changes) = end of layer L -> attention sum of L+1 (res changes)...
// The state is copied 2 KB at a time: Linux sends a whole 4 KB page to the card's copy queue, which took 130 to 430 us here, and the layer changed before that
#define _GNU_SOURCE
#include <fcntl.h>
#include <poll.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
static int fd; static void le(void* b, size_t n, uint64_t a) { if (pread(fd, b, n, a) != (ssize_t)n) exit(3); }
static double ag(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e6 + t.tv_nsec / 1e3; }
static void manda(const void* b, size_t n) { size_t t = 0; while (t < n) { ssize_t k = write(1, (const char*)b + t, n - t); if (k <= 0) exit(4); t += k; } }
int main(int c, char** v) {
  char p[64], l[64]; snprintf(p, 64, "/proc/%s/mem", v[1]); fd = open(p, O_RDONLY); if (fd < 0) return 1;
  uint64_t idx = strtoull(v[2], 0, 16), res = strtoull(v[3], 0, 16); const int D = atoi(v[4]), M = atoi(v[5]), K = atoi(v[7]); const uint64_t pes = strtoull(v[6], 0, 16); struct sched_param sp = {1}; sched_setscheduler(0, SCHED_FIFO, &sp);
  int32_t* mk = malloc(8 * (M + 8)); int32_t* ek = malloc(8 * (size_t)K * (M + 8)); float* q = malloc((size_t)4 * D * (M + 8));
  while (fgets(l, 64, stdin)) {
    const uint64_t lin = strtoull(l, 0, 10), r = res + lin * D * 4; int n = 0, k = 0, quer = 0; int64_t i0[4], i1[4]; float s0[4], s1[4], s2[4]; double us = 0;
    le(i0, 32, idx); le(s0, 16, r + 4096); int32_t x = -1; manda(&x, 4); struct pollfd f = {0, POLLIN, 0}; unsigned volta = 0; double ini = ag();
    for (;;) { if (!(++volta & 63) && (poll(&f, 1, 0) > 0 || ag() - ini > 2e7)) break;
      le(i1, 32, idx); if (memcmp(i0, i1, 32)) { memcpy(i0, i1, 32); k++; quer = 1; le(s0, 16, r + 4096); continue; }
      if (!quer) continue; le(s1, 16, r + 4096); if (!memcmp(s0, s1, 16)) continue;
      if (n < M) { double t = ag(); for (size_t o = 0; o < 4 * (size_t)D; o += 2048) le((char*)(q + (size_t)n * D) + o, 2048, r + o); us += ag() - t; le(s2, 16, r + 4096); mk[2 * n] = k - 1; mk[2 * n + 1] = !memcmp(s1, s2, 16); le(ek + (size_t)2 * K * n, 4 * K, idx + lin * K * 4); le(ek + (size_t)2 * K * n + K, 4 * K, pes + lin * K * 4); n++; } quer = 0; }
    if (!fgets(l, 64, stdin)) break; int32_t cab[3] = {n, k, n ? us / n : 0}; manda(cab, 12); for (int i = 0; i < n; i++) { manda(mk + 2 * i, 8); manda(ek + (size_t)2 * K * i, 8 * K); manda(q + (size_t)i * D, 4 * (size_t)D); }
  }
}
