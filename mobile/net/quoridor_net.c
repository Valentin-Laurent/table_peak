// Forward pass of QuoridorNet (src/table_peak/training/quoridor_az.py) for one position.
// Build: see build.sh. Batch norm is folded into the convolutions by export.py, which also
// writes the weights in exactly the order they are read here.
#include <wasm_simd128.h>

#define W 64
#define CELLS 81
#define MAX_FLOATS 600000

static float weights[MAX_FLOATS] __attribute__((aligned(16)));
static float input[CELLS * 8] __attribute__((aligned(16)));  // [cell][plane]
static float layer[3][CELLS * W] __attribute__((aligned(16)));
static float flat[CELLS * 8], hidden[W], output[256];  // policy logits, then the raw value

#define EXPORT(name) __attribute__((export_name(#name)))
EXPORT(weights_at) float *weights_at(void) { return weights; }
EXPORT(input_at) float *input_at(void) { return input; }
EXPORT(output_at) float *output_at(void) { return output; }

// Kernel layout [neighbour][in][W]; returns the weights that follow (the biases included).
static const float *conv(const float *in, int channels, float *out, const float *w, int n) {
  const float *bias = w + 9 * channels * W;
  static const float *rows[9 * W];
  static float scale[9 * W];
  for (int r = 0; r < n; r++)
    for (int c = 0; c < n; c++) {
      int used = 0;
      for (int k = 0; k < 9; k++) {
        int y = r + k / 3 - 1, x = c + k % 3 - 1;
        if (y < 0 || y >= n || x < 0 || x >= n) continue;
        const float *from = in + (y * n + x) * channels;
        for (int i = 0; i < channels; i++)
          if (from[i] != 0) {  // about half the inputs, thanks to the ReLUs
            rows[used] = w + (k * channels + i) * W;
            scale[used++] = from[i];
          }
      }
      float *to = out + (r * n + c) * W;
      for (int g = 0; g < W; g += 16) {
        v128_t a0 = wasm_v128_load(bias + g), a1 = wasm_v128_load(bias + g + 4);
        v128_t a2 = wasm_v128_load(bias + g + 8), a3 = wasm_v128_load(bias + g + 12);
        for (int u = 0; u < used; u++) {
          const float *p = rows[u] + g;
          v128_t s = wasm_f32x4_splat(scale[u]);
          a0 = wasm_f32x4_add(a0, wasm_f32x4_mul(s, wasm_v128_load(p)));
          a1 = wasm_f32x4_add(a1, wasm_f32x4_mul(s, wasm_v128_load(p + 4)));
          a2 = wasm_f32x4_add(a2, wasm_f32x4_mul(s, wasm_v128_load(p + 8)));
          a3 = wasm_f32x4_add(a3, wasm_f32x4_mul(s, wasm_v128_load(p + 12)));
        }
        wasm_v128_store(to + g, a0);
        wasm_v128_store(to + g + 4, a1);
        wasm_v128_store(to + g + 8, a2);
        wasm_v128_store(to + g + 12, a3);
      }
    }
  return bias + W;
}

static void relu(float *x, int count) {
  for (int i = 0; i < count; i++) x[i] = x[i] > 0 ? x[i] : 0;
}

// Weight layout [in][out].
static const float *linear(const float *in, int ins, float *out, int outs, const float *w) {
  const float *bias = w + ins * outs;
  for (int o = 0; o < outs; o++) out[o] = bias[o];
  for (int i = 0; i < ins; i++)
    if (in[i] != 0)
      for (int o = 0; o < outs; o++) out[o] += in[i] * w[i * outs + o];
  return bias + outs;
}

// A 1x1 convolution, a ReLU, and PyTorch's flatten order [channel][cell].
static const float *squeeze(const float *in, int channels, int cells, const float *w) {
  float one[8];
  const float *next = w;
  for (int cell = 0; cell < cells; cell++) {
    next = linear(in + cell * W, W, one, channels, w);
    for (int c = 0; c < channels; c++) flat[c * cells + cell] = one[c] > 0 ? one[c] : 0;
  }
  return next;
}

EXPORT(forward) void forward(int n, int blocks) {
  int cells = n * n, actions = cells + 2 * (n - 1) * (n - 1);
  float *x = layer[0], *a = layer[1], *b = layer[2];
  const float *w = conv(input, 8, x, weights, n);
  relu(x, cells * W);
  for (int k = 0; k < blocks; k++) {
    w = conv(x, W, a, w, n);
    relu(a, cells * W);
    w = conv(a, W, b, w, n);
    for (int i = 0; i < cells * W; i++) x[i] += b[i];
    relu(x, cells * W);
  }
  w = squeeze(x, 8, cells, w);
  w = linear(flat, 8 * cells, output, actions, w);
  w = squeeze(x, 4, cells, w);
  w = linear(flat, 4 * cells, hidden, W, w);
  relu(hidden, W);
  linear(hidden, W, output + actions, 1, w);
}
