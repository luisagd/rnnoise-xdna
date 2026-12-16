#include "bridge.h"
#include "nnet.h"
#include <stdlib.h>
#include <string.h>
extern void __real_rnn_compute_linear_c(const LinearLayer *, float *,
                                        const float *);
extern void npu_reset(void);
extern bool npu_add_weights(size_t rows, size_t cols, const float *weights);
extern bool npu_project(size_t layer, const float *x, size_t nx, float *y,
                        size_t ny);

// RNNoise shares the model weights across successive denoiser states.
static const float *keys[LAYERS];
static int used;
static bool enabled, failed;
static int64_t calls;

void rn_mode(bool on) {
  npu_reset();
  enabled = on;
  failed = false;
  used = 0;
  calls = 0;
}

int64_t rn_calls(void) { return failed ? -1 : calls; }

static int layer_id(const LinearLayer *l) {
  for (int i = 0; i < used; i++)
    if (keys[i] == l->float_weights)
      return i;
  int k = l->nb_inputs, n = l->nb_outputs;
  if (!l->float_weights || used == LAYERS || k <= 0 || n <= 0 || n > 1280)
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
  bool ok = npu_add_weights(k, n, mat);
  free(mat);
  if (!ok)
    return -1;
  keys[used] = l->float_weights;
  return used++;
}

// Leave the two 1536-input output heads on the CPU.
void __wrap_rnn_compute_linear_c(const LinearLayer *l, float *out,
                                 const float *in) {
  int k = l->nb_inputs, n = l->nb_outputs;
  if (!enabled || k > 384) {
    __real_rnn_compute_linear_c(l, out, in);
    return;
  }
  int id = failed ? -1 : layer_id(l);
  if (id < 0 || !npu_project(id, in, k, out, n)) {
    failed = true;
    memset(out, 0, n * sizeof(float));
    return;
  }
  calls++;
  if (l->bias)
    for (int i = 0; i < n; i++)
      out[i] += l->bias[i];
}
