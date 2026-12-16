#include "bridge.h"
// For a single RNNoise stream on the thread owning the Rust projection bank.
#include "nnet.h"
#include <stdlib.h>
#include <string.h>
extern void __real_rnn_compute_linear_c(const LinearLayer *, float *,
                                        const float *);
extern int register_projection(size_t, size_t, size_t, size_t, size_t, size_t,
                               const float *);
extern double project(size_t, const float *, size_t, float *, size_t);
static const float *keys[8];
static int used, enabled, failed, slots[8];
static int64_t calls;

void rn_mode(int mode) {
  enabled = mode;
  failed = used = 0;
  calls = 0;
}
int64_t rn_calls(void) { return failed ? -1 : calls; }

static int prepare(const LinearLayer *l) {
  int k = l->nb_inputs, n = l->nb_outputs;
  if (!l->float_weights || used >= 8 || k <= 0 || n <= 0 || n > 1280)
    return -1;
  float *mat = calloc((size_t)k * n, sizeof(float));
  if (!mat)
    return -1;
  const float *w = l->float_weights;
  const int *idx = l->weights_idx;
  // Unpack the Xiph 8-output x 4-input sparse blocks once per layer.
  if (idx) {
    if (n % 8 != 0) {
      free(mat);
      return -1;
    }
    for (int col = 0; col < n; col += 8) {
      int blocks = *idx++;
      for (int b = 0; b < blocks; b++) {
        int pos = *idx++;
        if (pos < 0 || pos > k - 4) {
          free(mat);
          return -1;
        }
        for (int r = 0; r < 4; r++) {
          memcpy(mat + (pos + r) * n + col, w, 8 * sizeof(float));
          w += 8;
        }
      }
    }
  } else
    memcpy(mat, w, k * n * sizeof(float));
  if (l->diag) {
    for (int j = 0; j < n; j++)
      mat[(j % k) * n + j] += l->diag[j];
  }
  int id = register_projection(1, k, n, 32, 384, 1280, mat);
  free(mat);
  if (id >= 0) {
    slots[used] = id;
    keys[used++] = l->float_weights;
  }
  return id;
}

void __wrap_rnn_compute_linear_c(const LinearLayer *l, float *out,
                                 const float *in) {
  int k = l->nb_inputs, n = l->nb_outputs;
  if (!enabled || k > 384) {
    __real_rnn_compute_linear_c(l, out, in);
    return;
  }
  if (failed) {
    memset(out, 0, n * sizeof(float));
    return;
  }
  int id = -1;
  for (int i = 0; i < used; i++)
    if (keys[i] == l->float_weights)
      id = slots[i];
  if (id < 0)
    id = prepare(l);
  double ms = -1;
  if (id >= 0)
    ms = project(id, in, k, out, n);
  if (ms < 0) {
    failed = 1;
    memset(out, 0, n * sizeof(float));
    return;
  }
  calls++;
  if (l->bias)
    for (int i = 0; i < n; i++)
      out[i] += l->bias[i];
}
