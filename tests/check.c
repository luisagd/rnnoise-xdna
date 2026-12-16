// Exercise both paths on the same synthetic signal without opening a mic.
#include "bridge.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <time.h>

enum { FRAMES = 300, WARMUP = 10 };
static float samples[FRAMES][HOP], cpu[FRAMES][HOP], npu[FRAMES][HOP];

static double now_ms(clockid_t clock) {
  struct timespec t;
  clock_gettime(clock, &t);
  return t.tv_sec * 1000.0 + t.tv_nsec / 1e6;
}

static int run(int accelerated, float out[][HOP]) {
  rn_mode(accelerated);
  DenoiseState *state = rnnoise_create(NULL);
  if (!state)
    return 1;
  int late = 0;
  double total = 0, cpu_start = 0;
  for (int i = 0; i < FRAMES; i++) {
    if (i == WARMUP)
      cpu_start = now_ms(CLOCK_PROCESS_CPUTIME_ID);
    double start = now_ms(CLOCK_MONOTONIC);
    rnnoise_process_frame(state, out[i], samples[i]);
    double ms = now_ms(CLOCK_MONOTONIC) - start;
    if (i >= WARMUP) {
      total += ms;
      if (ms >= 10)
        late++;
    }
    if (rn_calls() < 0)
      break;
  }
  double cpu_ms = now_ms(CLOCK_PROCESS_CPUTIME_ID) - cpu_start;
  rnnoise_destroy(state);
  if (rn_calls() < 0)
    return 1;
  int frames = FRAMES - WARMUP;
  printf(
      "%s: %.3f ms/frame, %.3f ms CPU/frame, %d/%d late, %ld NPU dispatches\n",
      accelerated ? "XDNA" : "CPU", total / frames, cpu_ms / frames, late,
      frames, rn_calls());
  if (rn_calls() != (accelerated ? FRAMES * LAYERS : 0)) {
    fprintf(stderr, "Unexpected number of NPU dispatches\n");
    return 1;
  }
  return 0;
}

int main(void) {
  uint32_t seed = 42;
  for (int i = 0; i < FRAMES; i++) {
    for (int j = 0; j < HOP; j++) {
      double t = (i * HOP + j) / 48000.0;
      seed = 1664525u * seed + 1013904223u;
      double noise = (seed >> 16) / 32768.0 - 1;
      samples[i][j] = 4000 * sin(1200 * t + 50 * sin(4 * t)) + 700 * noise;
    }
  }
  int failed = run(0, cpu) || run(1, npu);
  rn_mode(false);
  if (failed)
    return 1;
  double err = 0, signal = 0;
  for (int i = 0; i < FRAMES; i++) {
    for (int j = 0; j < HOP; j++) {
      double diff = cpu[i][j] - npu[i][j];
      err += diff * diff;
      signal += cpu[i][j] * cpu[i][j];
    }
  }
  double relative = sqrt(err / signal);
  printf("Relative RMS error against CPU: %.4f\n", relative);
  return !isfinite(relative) || relative > 0.1;
}
