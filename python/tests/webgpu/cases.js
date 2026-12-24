// Test cases for the WebGPU browser check. Each case: C source, kernel name, grid, block,
// args (in C parameter order: typed arrays for pointers, numbers for scalars), and
// expect(args) -> { argIndex: { data: TypedArray, tol, maxMismatch? } } for each buffer the
// kernel writes. Expected values are computed here in plain JS (Math.fround for float32),
// never on the GPU. tol is an absolute tolerance per element; maxMismatch is how many
// elements may exceed it (default 0).
const f = Math.fround;

const K1 = `#include <cimo/gpu.h>
#include <math.h>
static const float pal[4] = {0.1f, 0.4f, 0.7f, 1.0f};
static float shade(float u, float v) { return sinf(u * 6.0f) * 0.5f + v; }
__gpu_kernel void pix(const float *a, unsigned *fb, int w, int h, float t) {
    int x = gpu_block_id(0) * gpu_block_dim(0) + gpu_thread_id(0);
    int y = gpu_block_id(1) * gpu_block_dim(1) + gpu_thread_id(1);
    if (x >= w || y >= h) return;
    float acc = 0.0f;
    float tmp[4];
    for (int k = 0; k < 4; k++) tmp[k] = a[(x + k) & 255] * t;
    int n = 0;
    float z = t;
    while (acc < 3.0f && n < 20) { acc += tmp[n & 3] + shade(acc, t) + pal[n & 3]; n++; z = z * 1.5f; if (z > 100.0f) break; }
    unsigned c = (unsigned)(acc * 40.0f + z);
    if (c > 255u) c = 255u;
    fb[y * w + x] = 0xff000000u | (c << 8) | (unsigned)n;
}
`;

const SAXPY = `#include <cimo/gpu.h>

__gpu_kernel void saxpy(float a, const float *x, float *y, int n)
{
	int i = gpu_block_id(0) * gpu_block_dim(0) + gpu_thread_id(0);
	if (i < n)
		y[i] = a * x[i] + y[i];
}
`;

const SEARCH = `#include <cimo/gpu.h>
__gpu_kernel void search(const int *m, int *out, int rows, int cols, int depth) {
    int t = gpu_block_id(0) * gpu_block_dim(0) + gpu_thread_id(0);
    int r, c, d, skips = 0;
    for (r = 0; r < rows; r++) {
        for (c = 0; c < cols; c++) {
            if (((r + c) & 3) == 3) { skips++; continue; }
            for (d = 0; d < depth; d++) {
                int v = m[(r * cols + c) * depth + d];
                if (v < 0) break;
                if (v == t) goto found;
            }
        }
    }
    out[t] = -1 - skips;
    return;
found:
    out[t] = (r << 16) | (c << 8) | d;
}
`;

const LUT = `#include <cimo/gpu.h>
static const int tab[8] = {3, 1, 4, 1, 5, 9, 2, 6};
__gpu_kernel void lut(const int *in, int *out, int n) {
    int i = gpu_block_id(0) * gpu_block_dim(0) + gpu_thread_id(0);
    if (i >= n) return;
    int loc[8];
    for (int k = 0; k < 8; k++) loc[k] = tab[(k + in[i]) & 7] * (k + 1);
    loc[in[i] & 7] += in[i];
    int s = 0;
    for (int k = 7; k >= 0; k--) s = s * 3 + loc[k] - loc[(k * 5) & 7];
    out[i] = s;
}
`;

const ARITH = `#include <cimo/gpu.h>
__gpu_kernel void arith(const int *a, const int *b, int *out, int n) {
    int i = gpu_block_id(0) * gpu_block_dim(0) + gpu_thread_id(0);
    if (i >= n) return;
    int x = a[i], y = b[i];
    int *o = out + i * 10;
    o[0] = y ? x / y : 0;
    o[1] = y ? x % y : 0;
    o[2] = x >> (y & 31);
    o[3] = (int)((unsigned)x >> (y & 31));
    o[4] = x << (y & 15);
    o[5] = (unsigned)x < (unsigned)y;
    o[6] = x < y;
    o[7] = (int)((unsigned)x / ((unsigned)y | 1u));
    o[8] = (int)((unsigned)x % ((unsigned)y | 1u));
    o[9] = (unsigned)x >= 0x80000000u ? -(x / 7) : x % -5;
}
`;

// The same search with unsigned loop counters: cimo widens a signed `int` counter that indexes a
// buffer to 64 bits and the WGSL emitter then refuses the 64-bit loop comparison, so this variant
// still puts nested loops + a multi-level goto in front of Tint.
const SEARCH_U = SEARCH.replace('void search(', 'void search_u(')
  .replace('int r, c, d, skips = 0;', 'unsigned r, c, d; int skips = 0;')
  .replace('int rows, int cols, int depth', 'unsigned rows, unsigned cols, unsigned depth')
  .replace('out[t] = (r << 16)', 'out[t] = (int)(r << 16)');

// ---- references ----
function pixRef([a, , w, h, t]) {
  const pal = [0.1, 0.4, 0.7, 1.0].map(f);
  const ref = new Uint32Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const tmp = [0, 1, 2, 3].map(k => f(a[(x + k) & 255] * t));
    let acc = f(0), n = 0, z = t;
    while (acc < 3 && n < 20) {
      const sh = f(f(f(Math.sin(f(acc * 6))) * 0.5) + t);
      acc = f(acc + f(f(tmp[n & 3] + sh) + pal[n & 3])); n++;
      z = f(z * 1.5);
      if (z > 100) break;
    }
    const c = Math.min(Math.trunc(f(f(acc * 40) + z)), 255);
    ref[y * w + x] = (0xff000000 | (c << 8) | n) >>> 0;
  }
  return ref;
}
function searchRef([m, out, rows, cols, depth]) {
  const r0 = new Int32Array(out.length);
  for (let t = 0; t < out.length; t++) {
    let res = null, skips = 0;
    outer: for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
      if (((r + c) & 3) === 3) { skips++; continue; }
      for (let d = 0; d < depth; d++) {
        const v = m[(r * cols + c) * depth + d];
        if (v < 0) break;
        if (v === t) { res = (r << 16) | (c << 8) | d; break outer; }
      }
    }
    r0[t] = res === null ? -1 - skips : res;
  }
  return r0;
}
function lutRef([inp, , n]) {
  const tab = [3, 1, 4, 1, 5, 9, 2, 6], out = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    const loc = new Int32Array(8);
    for (let k = 0; k < 8; k++) loc[k] = Math.imul(tab[(k + inp[i]) & 7], k + 1);
    loc[inp[i] & 7] = (loc[inp[i] & 7] + inp[i]) | 0;
    let s = 0;
    for (let k = 7; k >= 0; k--) s = (Math.imul(s, 3) + loc[k] - loc[(k * 5) & 7]) | 0;
    out[i] = s;
  }
  return out;
}
function arithRef([a, b, , n]) {
  const o = new Int32Array(n * 10);
  for (let i = 0; i < n; i++) {
    const x = a[i], y = b[i], ux = x >>> 0, uy = y >>> 0, p = i * 10;
    o[p] = y ? (x / y) | 0 : 0;       // C truncates toward zero, as does |0
    o[p + 1] = y ? x % y : 0;          // JS % has the sign of the dividend, as in C
    o[p + 2] = x >> (y & 31);
    o[p + 3] = ux >>> (y & 31);
    o[p + 4] = x << (y & 15);
    o[p + 5] = ux < uy ? 1 : 0;
    o[p + 6] = x < y ? 1 : 0;
    o[p + 7] = Math.trunc(ux / ((uy | 1) >>> 0));
    o[p + 8] = ux % ((uy | 1) >>> 0);
    o[p + 9] = ux >= 0x80000000 ? -((x / 7) | 0) : x % -5;
  }
  return o;
}

// ---- inputs ----
const pixA = Float32Array.from({ length: 256 }, (_, i) => f(i * f(0.01)));
const sx = Float32Array.from({ length: 1000 }, (_, i) => f(Math.sin(i) * 3));
const sy = Float32Array.from({ length: 1000 }, (_, i) => f(i * 0.25 - 100));
const mSearch = Int32Array.from({ length: 4 * 5 * 3 }, (_, k) => (k % 11 === 10 ? -1 : (k * 7 + 3) % 64));
const lutIn = Int32Array.from({ length: 100 }, (_, i) => (i * 2654435761) % 1000 - 500 | 0);
const AV = [7, -7, 7, -7, 0, -1, 1, 100, -100, 2147483647, -2147483647, -2147483648, 12345, -12345, 31, -31, 5, -6, 1 << 30, -(1 << 30)];
const BV = [2, 2, -2, -2, 3, -1, -1, 33, 33, -3, 7, 3, -17, 17, 0, 0, 37, -37, 64, 5];
const ar = Int32Array.from(AV), br = Int32Array.from(BV);

export const CASES = [
  { name: 'k1_pix', src: K1, kernel: 'pix', grid: [8, 6], block: [8, 8],
    args: [pixA, new Uint32Array(64 * 48), 64, 48, f(0.7)],
    // sinf and possible FMA contraction on the GPU: allow a few pixels whose byte differs by 1-2.
    expect: args => ({ 1: { data: pixRef(args), tol: 2 * 256, maxMismatch: 16 } }) },
  { name: 'saxpy', src: SAXPY, kernel: 'saxpy', grid: [4], block: [256],
    args: [f(1.5), sx, sy.slice(), 1000],
    expect: ([a, x, y, n]) => ({ 2: { data: Float32Array.from(y, (v, i) => f(f(a * x[i]) + v)), tol: 1e-4 } }) },
  { name: 'nested_goto', src: SEARCH, kernel: 'search', grid: [2], block: [32],
    args: [mSearch, new Int32Array(64), 4, 5, 3],
    expect: args => ({ 1: { data: searchRef(args), tol: 0 } }) },
  { name: 'nested_goto_unsigned', src: SEARCH_U, kernel: 'search_u', grid: [2], block: [32],
    args: [mSearch, new Int32Array(64), 4, 5, 3],
    expect: args => ({ 1: { data: searchRef(args), tol: 0 } }) },
  { name: 'local_array_static_table', src: LUT, kernel: 'lut', grid: [2], block: [64],
    args: [lutIn, new Int32Array(100), 100],
    expect: args => ({ 1: { data: lutRef(args), tol: 0 } }) },
  { name: 'int_div_rem_shift_unsigned', src: ARITH, kernel: 'arith', grid: [1], block: [32],
    args: [ar, br, new Int32Array(AV.length * 10), AV.length],
    expect: args => ({ 2: { data: arithRef(args), tol: 0 } }) },
];
