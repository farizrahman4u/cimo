"""cimo.gpu: GPU kernel C to WGSL, run through WebGPU (cimo.gpu.webgpu).

Everywhere: which kernels of tests/gpu compile to WGSL and the errors for what WGSL lacks. With wgpu-py and an adapter:
the kernels run and match Python references, including control flow written to stress the structuring of emit.py
(break, continue, switch, goto out of nested loops), integer and float semantics, structs, local arrays and shared
memory, and the launch checks of the host module."""

import glob
import math
import os
import struct

import pytest

import cimo
import cimo.gpu as G
from cimo import CompileError

HERE = os.path.dirname(os.path.abspath(__file__))
KDIR = os.path.join(HERE, 'gpu')
KERNELS = sorted(glob.glob(os.path.join(KDIR, '*.c')))
H = '#include <cimo/gpu.h>\n#include <math.h>\n'

# what each kernel of tests/gpu gives today: None (WGSL) or a piece of the CompileError
EXPECTED = {
    'gemm_gelu.c': '__gpu_asm',  # mma.sync
    'gemm_mma.c': '__gpu_asm',   # mma.sync
    'matmul_tiled.c': None,
    'saxpy.c': None,
    'softmax.c': None,           # (long) row offsets are addresses: 32 bits of them is all a buffer has
}


# ---- WGSL text (any machine)

@pytest.mark.parametrize('path', KERNELS, ids=[os.path.basename(p) for p in KERNELS])
def test_kernels_to_wgsl(path):
    name = os.path.basename(path)
    with open(path) as f:
        src = f.read()
    want = EXPECTED.get(name, 'unlisted')
    if want is None:
        texts = G.wgsl(src, filename=path)
        assert texts and all('fn main(' in t and '@workgroup_size(BX, BY, BZ)' in t for t in texts.values())
    else:
        with pytest.raises(CompileError, match=want):
            G.wgsl(src, filename=path)


def test_signatures():
    texts, sigs = G._wgsl(H + 'struct S { int a; float b; char c; };\n'
                          '__gpu_kernel void k(float a, const float *x, struct S s, int *y, unsigned n)\n'
                          '{ y[0] = x[0]; }',
                          (), (), '<k>', None)
    assert [k for _, k in sigs['k']] == ['s', 'p', ('struct', 12), 'P', 'w']
    t = texts['k']
    assert '@binding(0) var<uniform> U: Params' in t
    assert '@binding(1) var<storage, read>' in t and '@binding(2) var<storage, read_write>' in t


@pytest.mark.parametrize('src,msg', [
    ('__gpu_kernel void k(double *p) { p[0] = 1; }', 'double is not available'),
    ('__gpu_kernel void k(float *p, double d) { p[0] = d; }', 'double is not available'),
    ('__gpu_kernel void k(int *p, long n) { p[0] = n; }', '64-bit integer'),
    ('__gpu_kernel void k(char *p) { p[gpu_thread_id(0)] = 1; }', '8 or 16 bits to a buffer'),
    ('__gpu_kernel void k(int **pp) { (*pp)[0] = 1; }', 'pointer or a 64-bit integer read from memory'),
    ('__gpu_kernel int k(int *p) { return 1; }', 'must return void'),
    ('static int f(int n) { return n ? n * f(n - 1) : 1; }\n__gpu_kernel void k(int *p) { p[0] = f(p[1]); }',
     'recursion'),
    ('static int f(int *p, int n) { return n ? p[n] * f(p, n - 1) : 1; }\n'
     '__gpu_kernel void k(int *p) { p[0] = f(p, p[1]); }', r'recursion is not supported in GPU code \(f -> f\)'),
    ('static int g(int *p, int n);\nstatic int f(int *p, int n) { return n ? p[n] + g(p, n - 1) : 0; }\n'
     'static int g(int *p, int n) { return n ? p[n] * f(p, n - 1) : 1; }\n'
     '__gpu_kernel void k(int *p) { p[0] = f(p, p[1]); }', 'recursion'),
    ('__gpu_kernel void k(int *p) { __gpu_asm("mov.u32 %0, 1;" : "=r"(p[0])); }', '__gpu_asm'),
    ('__gpu_kernel void k(int *p) { p[0] = gpu_lane_id(); }', 'NVIDIA'),
    ('extern __gpu_shared float s[];\n__gpu_kernel void k(float *p) { p[0] = s[0]; }', 'dynamic shared memory'),
    ('void f(int *p) { p[0] = 1; }', 'no __gpu_kernel'),
])
def test_rejected(src, msg):
    with pytest.raises(CompileError, match=msg):
        G.wgsl(H + src)


# a compile in a fresh process, its heap first cut into holes the size of a block (a seeded random half of 20000
# freed), so that the IR's objects land at other addresses than in another process: an order taken from a set of
# them (middle/loops.py Loop.blocks, the copies peel.py makes of an unrolled loop) shows in the temporaries' numbers
_FRESH = r'''
import json, random, sys
from cimo.backend import defs as D
r = random.Random(int(sys.argv[1]))
held = [D.Blk() for _ in range(20000)]
held = [b for b in held if r.random() < 0.5]
import cimo.gpu as G
print(json.dumps(G.wgsl(sys.stdin.read())))
'''


def test_same_text_in_every_process(tmp_path):
    """The WGSL is a function of the source: whatever PYTHONHASHSEED is and wherever objects land in memory (a
    browser keys its shader cache on the text). The loop has branches, so peel.py unrolls it."""
    import json
    import subprocess
    import sys
    src = H + ('__gpu_kernel void k(const float *a, float *o)\n{\n    int i = gpu_thread_id(0);\n    float s = 0.0f;\n'
               '    for (int j = 0; j < 4; j++) {\n        float x = a[i + j];\n        if (x > 0.0f)\n'
               '            s += x * x;\n        else\n            s -= expf(x) * 0.5f;\n'
               '        if (s > 100.0f)\n            s = sqrtf(s);\n    }\n    o[i] = s;\n}\n')
    top = os.path.dirname(os.path.dirname(os.path.abspath(cimo.__file__)))
    texts = []
    for seed in (0, 1, 2):
        env = dict(os.environ, PYTHONHASHSEED=str(seed), CIMO_CACHE_DIR=str(tmp_path / str(seed)),
                   PYTHONPATH=os.pathsep.join([top] + [p for p in [os.environ.get('PYTHONPATH')] if p]))
        p = subprocess.run([sys.executable, '-c', _FRESH, str(seed)], input=src, env=env, capture_output=True,
                           text=True, timeout=300)
        assert p.returncode == 0, p.stderr
        texts.append(json.loads(p.stdout))
    assert texts[0]['k'].count('fn main(') == 1
    assert texts[1] == texts[0] and texts[2] == texts[0]


# ---- running (wgpu and an adapter)

def _gpu():
    try:
        import wgpu  # noqa: F401
    except ImportError:
        return None
    try:
        return G.webgpu.device()
    except G.webgpu.GpuError:
        return None


gpu = pytest.fixture(scope='module')(lambda: _gpu() or pytest.skip('no wgpu or no WebGPU adapter'))
try:
    import numpy as np
except ImportError:  # the run tests need numpy; the text tests above don't
    np = None


def needs_numpy():
    if np is None:
        pytest.skip('numpy')


def u32(v):
    return v & 0xffffffff


def i32(v):
    v &= 0xffffffff
    return v - (1 << 32) if v & 0x80000000 else v


def f32(v):
    return struct.unpack('<f', struct.pack('<f', v))[0]


def test_device(gpu):
    assert 'Device' in repr(gpu) and gpu.name
    assert gpu.limits['max_compute_workgroup_size_x'] >= 64
    assert G.webgpu.device() is gpu


def test_saxpy(gpu):
    needs_numpy()
    with open(os.path.join(KDIR, 'saxpy.c')) as f:
        m = cimo.compile(f.read(), device=gpu)
    assert set(m.wgsl) == {'saxpy'} and m.signatures['saxpy'][0] == ('float', 's') and m.device is gpu
    assert gpu.compile(open(os.path.join(KDIR, 'saxpy.c')).read()) is m  # cached
    n = 1000
    x = np.arange(n, dtype=np.float32)
    y = np.ones(n, dtype=np.float32)
    m.saxpy(2.0, x, y, n, grid=((n + 255) // 256,), block=(256,))  # host buffers: copied in and back
    assert np.array_equal(y, 2 * x + 1)
    dx, dy = gpu.array(x), gpu.array(y)
    assert dy.shape == (n,) and dy.typestr == '<f4' and dy.nbytes == 4 * n
    m.saxpy(0.5, dx, dy, n, grid=4, block=256)  # device arrays: doesn't wait
    gpu.sync()
    out = np.frombuffer(dy.to_host(), dtype=np.float32)
    assert np.array_equal(out, 0.5 * x + 2 * x + 1)
    o2 = np.zeros(n, dtype=np.float32)
    assert dy.to_host(o2) is o2 and np.array_equal(o2, out)
    dx.free()
    dy.free()
    with pytest.raises(ValueError, match='freed'):
        m.saxpy(1.0, dx, y, n, grid=4, block=256)


def test_matmul_tiled(gpu):
    needs_numpy()
    with open(os.path.join(KDIR, 'matmul_tiled.c')) as f:
        m = gpu.compile(f.read())
    n = 128
    rng = np.random.default_rng(1)
    a = rng.random((n, n), dtype=np.float32)
    b = rng.random((n, n), dtype=np.float32)
    c = np.zeros((n, n), dtype=np.float32)
    m.matmul(a, b, c, n, grid=(n // 64, n // 64), block=(16, 16))
    assert np.allclose(c, a @ b, rtol=1e-4, atol=1e-3)


PIX = H + r'''
__gpu_kernel void pix(unsigned *out, int w, int h)
{
	int x = gpu_block_id(0) * gpu_block_dim(0) + gpu_thread_id(0);
	int y = gpu_block_id(1) * gpu_block_dim(1) + gpu_thread_id(1);
	if (x >= w || y >= h)
		return;
	unsigned acc = 0;
	int i = 0;
	while (i < 40) {
		i++;
		if ((i + x) % 3 == 0)
			continue;
		if (i > y + 5) {
			if (x & 1)
				break;
			else
				acc += 100;
		} else if (i * x > 50) {
			if (y & 2) {
				acc ^= (unsigned)i << 4;
				continue;
			}
			acc += 3;
		}
		acc += (unsigned)(i * y + x);
	}
	out[y * w + x] = acc * 7u + (unsigned)i;
}
'''


def pix_ref(x, y):
    acc, i = 0, 0
    while i < 40:
        i += 1
        if (i + x) % 3 == 0:
            continue
        if i > y + 5:
            if x & 1:
                break
            acc += 100
        elif i * x > 50:
            if y & 2:
                acc ^= i << 4
                continue
            acc += 3
        acc = u32(acc + i * y + x)
    return u32(acc * 7 + i)


def test_pixels_2d(gpu):
    needs_numpy()
    m = gpu.compile(PIX)
    w, h = 37, 21
    out = np.zeros((h, w), dtype=np.uint32)
    m.pix(out, w, h, grid=((w + 7) // 8, (h + 7) // 8), block=(8, 8))
    ref = np.array([[pix_ref(x, y) for x in range(w)] for y in range(h)], dtype=np.uint32)
    assert np.array_equal(out, ref)


FLOW = H + r'''
__gpu_kernel void flow(const int *in, int *out, int n)
{
	int t = gpu_block_id(0) * gpu_block_dim(0) + gpu_thread_id(0);
	if (t >= n)
		return;
	int v = in[t], r = 0, k = 0;
	do {
		switch ((v + k) & 7) {
		case 0:
			r += 1;
		case 1:          /* falls through */
			r += 10;
			break;
		case 2:
			if (r > 50)
				goto out;
			r *= 2;
			break;
		case 5:
			k += 2;
			continue;
		default:
			for (int j = 0; j < 5; j++) {
				if (j == (v & 3))
					break;
				r += j;
			}
		}
		k++;
	} while (k < 12);
	r += 1000;
out:
	out[t] = r * 16 + k;
}
'''


def flow_ref(v):
    r, k = 0, 0
    while True:
        s = (v + k) & 7
        if s in (0, 1):
            if s == 0:
                r += 1
            r += 10
        elif s == 2:
            if r > 50:
                return i32(r * 16 + k)
            r *= 2
        elif s == 5:
            k += 2
            if k < 12:
                continue
            break
        else:
            for j in range(5):
                if j == (v & 3):
                    break
                r += j
        k += 1
        if not k < 12:
            break
    r += 1000
    return i32(r * 16 + k)


def test_switch_do_while_goto(gpu):
    needs_numpy()
    m = gpu.compile(FLOW)
    n = 200
    vals = np.array([(i * 37 + 11) % 101 - 50 for i in range(n)], dtype=np.int32)
    out = np.zeros(n, dtype=np.int32)
    m.flow(vals, out, n, grid=(n + 63) // 64, block=64)
    assert out.tolist() == [flow_ref(int(v)) for v in vals]


FIND = H + r'''
/* the first (i, j, k) where m equals target + t, rows ending early at a negative entry, as one index; -1 if none */
__gpu_kernel void find(const int *m, int *out, int n, int target)
{
	int t = gpu_thread_id(0), found;
	for (int i = 0; i < n; i++) {
		for (int j = 0; j < n; j++) {
			for (int k = 0; k < 4; k++) {
				int e = m[(i * n + j) * 4 + k];
				if (e == target + t) {
					found = (i * n + j) * 4 + k;
					goto done;
				}
				if (e < 0)
					goto next_row;
			}
		}
next_row:;
	}
	out[t] = -1;
	return;
done:
	out[t] = found;
}
'''


def find_ref(m, n, target, t):
    for i in range(n):
        for j in range(n):
            stop = False
            for k in range(4):
                e = m[(i * n + j) * 4 + k]
                if e == target + t:
                    return (i * n + j) * 4 + k
                if e < 0:
                    stop = True
                    break
            if stop:
                break
    return -1


LOOP = H + r'''
__gpu_kernel void first(const int *m, int *out, int n)
{
	int t = gpu_thread_id(0), r = -1;
	for (int i = 0; i < n; i++)
		if (m[i] == t) {
			r = i;
			break;
		}
	out[t] = r;
}
'''


def test_counted_loop_over_a_buffer(gpu):
    # the counter stays 32 bits: no induction variable widening for WGSL (cimo.backend.nowrap)
    needs_numpy()
    assert 'main' in G.wgsl(LOOP)['first']
    m = gpu.compile(LOOP)
    a = np.array([5, 3, 9, 3, 0, 7, 1, 2], dtype=np.int32)
    out = np.zeros(16, dtype=np.int32)
    m.first(a, out, len(a), grid=1, block=16)
    assert out.tolist() == [a.tolist().index(t) if t in a else -1 for t in range(16)]


def test_goto_out_of_nested_loops(gpu):
    needs_numpy()
    m = gpu.compile(FIND)
    n = 6
    vals = [((x * 7919) % 97) - (10 if x % 23 == 22 else 0) for x in range(n * n * 4)]
    a = np.array(vals, dtype=np.int32)
    out = np.zeros(64, dtype=np.int32)
    m.find(a, out, n, 20, grid=1, block=64)
    assert out.tolist() == [find_ref(vals, n, 20, t) for t in range(64)]


MATH = H + r'''
__gpu_kernel void fm(const float *x, float *o, int n)
{
	int i = gpu_block_id(0) * gpu_block_dim(0) + gpu_thread_id(0);
	if (i >= n)
		return;
	float v = x[i];
	float *r = o + i * 10;
	r[0] = sinf(v);
	r[1] = cosf(v);
	r[2] = sqrtf(fabsf(v));
	r[3] = expf(v * 0.25f);
	r[4] = powf(fabsf(v) + 0.5f, 1.3f);
	r[5] = floorf(v);
	r[6] = fabsf(v);
	r[7] = fmodf(v, 0.75f);
	r[8] = fminf(v, 0.5f);
	r[9] = fmaxf(v, -0.5f);
}
'''


def test_float_math(gpu):
    needs_numpy()
    m = gpu.compile(MATH)
    n = 300
    x = np.linspace(-6.0, 6.0, n, dtype=np.float32)
    o = np.zeros((n, 10), dtype=np.float32)
    m.fm(x, o, n, grid=(n + 63) // 64, block=64)
    xd = x.astype(np.float64)
    ref = np.stack([np.sin(xd), np.cos(xd), np.sqrt(abs(xd)), np.exp(xd * 0.25), (abs(xd) + 0.5) ** 1.3,
                    np.floor(xd), abs(xd), np.fmod(xd, 0.75), np.minimum(xd, 0.5), np.maximum(xd, -0.5)], axis=1)
    tol = [2e-3, 2e-3, 1e-5, 1e-4, 1e-4, 0, 0, 1e-5, 0, 0]  # relative (WGSL's sin and cos: absolute error)
    for k in range(10):
        err = abs(o[:, k] - ref[:, k]) / (1 if k < 2 else np.maximum(abs(ref[:, k]), 1))
        assert err.max() <= tol[k] + 1e-7, (k, float(err.max()))


LOCAL = H + r'''
static const int tab[8] = {3, 1, 4, 1, 5, 9, 2, 6};

__gpu_kernel void loc(const int *in, int *out, int n)
{
	int i = gpu_block_id(0) * gpu_block_dim(0) + gpu_thread_id(0);
	if (i >= n)
		return;
	int v = in[i], a[16];
	for (int k = 0; k < 16; k++)
		a[k] = v * k + tab[(k + v) & 7];
	int s = 0;
	for (int k = 0; k < 16; k++)
		s += a[(k * 5 + v) & 15] * (k + 1);
	out[i] = s + tab[v & 7];
}
'''


def loc_ref(v):
    tab = [3, 1, 4, 1, 5, 9, 2, 6]
    a = [v * k + tab[(k + v) & 7] for k in range(16)]
    return i32(sum(a[(k * 5 + v) & 15] * (k + 1) for k in range(16)) + tab[v & 7])


def test_local_array_and_table(gpu):
    needs_numpy()
    m = gpu.compile(LOCAL)
    n = 100
    v = np.arange(-50, 50, dtype=np.int32)
    out = np.zeros(n, dtype=np.int32)
    m.loc(v, out, n, grid=2, block=64)
    assert out.tolist() == [loc_ref(int(x)) for x in v]


STRUCTS = H + r'''
struct V { float x, y; int n; };

static struct V step(struct V v, float k)
{
	struct V r;
	r.x = v.x * k + v.y;
	r.y = v.y - k;
	r.n = v.n * 3 + 1;
	return r;
}

__gpu_kernel void st(struct V s, const float *ks, float *o, int *on)
{
	int i = gpu_thread_id(0);
	struct V v = s;
	v.x += (float)i;
	for (int j = 0; j < 3; j++)
		v = step(v, ks[j] + (float)i);
	o[2 * i] = v.x;
	o[2 * i + 1] = v.y;
	on[i] = v.n;
}
'''


def test_struct_by_value_and_function_call(gpu):
    needs_numpy()
    m = gpu.compile(STRUCTS)
    assert m.signatures['st'][0][1] == ('struct', 12)
    ks = np.array([0.5, 1.25, -2.0], dtype=np.float32)
    o = np.zeros(64, dtype=np.float32)
    on = np.zeros(32, dtype=np.int32)
    m.st(struct.pack('<ffi', 1.5, -0.25, 7), ks, o, on, grid=1, block=32)
    for i in range(32):
        x, y, nn = f32(1.5 + i), -0.25, 7
        for j in range(3):
            k = f32(float(ks[j]) + i)
            x, y, nn = f32(f32(x * k) + y), f32(y - k), nn * 3 + 1
        assert math.isclose(o[2 * i], x, rel_tol=1e-5, abs_tol=1e-5) and o[2 * i + 1] == y and on[i] == nn, i


INTS = H + r'''
__gpu_kernel void ints(const int *a, const int *b, const float *f, int *o, int n)
{
	int i = gpu_block_id(0) * gpu_block_dim(0) + gpu_thread_id(0);
	if (i >= n)
		return;
	int x = a[i], y = b[i];
	unsigned ux = x, uy = y;
	float g = f[i];
	int *r = o + i * 20;
	r[0] = y ? x / y : 0;
	r[1] = y ? x % y : 0;
	r[2] = uy ? (int)(ux / uy) : 0;
	r[3] = uy ? (int)(ux % uy) : 0;
	r[4] = (int)(ux << (uy & 31));
	r[5] = x >> (y & 31);
	r[6] = (int)(ux >> (uy & 31));
	r[7] = x < y;
	r[8] = ux < uy;
	r[9] = x >= y;
	r[10] = ux >= uy;
	r[11] = (int)(ux * uy + 0x7fffffffu);
	r[12] = (int)g;
	r[13] = (int)(unsigned)(g * g * 100.0f);
	r[14] = (int)((float)ux / 65536.0f);
	r[15] = (short)x + (unsigned char)y;
	r[16] = (int)(ux + uy < ux);
	r[17] = x / 7 + x % 5;
	r[18] = (int)(ux / 10u + ux % 3u);
	r[19] = (signed char)(x >> 3);
}
'''


def ints_ref(x, y, g):
    ux, uy = u32(x), u32(y)

    def tdiv(p, q):
        r = abs(p) // abs(q)
        return r if (p < 0) == (q < 0) else -r

    def tmod(p, q):
        return p - tdiv(p, q) * q
    s = y & 31
    gg = f32(f32(g * g) * 100.0)
    r = [tdiv(x, y) if y else 0, tmod(x, y) if y else 0, i32(ux // uy) if uy else 0, i32(ux % uy) if uy else 0,
         i32(ux << s), x >> s, i32(ux >> s), int(x < y), int(ux < uy), int(x >= y), int(ux >= uy),
         i32(ux * uy + 0x7fffffff), int(g), i32(int(gg)), int(f32(float(ux)) / 65536.0),
         ((x & 0xffff) ^ 0x8000) - 0x8000 + (y & 0xff), int(u32(ux + uy) < ux), tdiv(x, 7) + tmod(x, 5),
         i32(ux // 10 + ux % 3), (((x >> 3) & 0xff) ^ 0x80) - 0x80]
    return [i32(v) for v in r]


def test_integer_semantics(gpu):
    needs_numpy()
    m = gpu.compile(INTS)
    a = [7, -7, 7, -7, 0, 1, -1, 2147483647, -2147483647, 123456789, -98765, 0x40000000, -3, 100, 5, -2147483648]
    b = [2, 2, -2, -2, 3, -1, 1, 2, 1000, -31, 17, 33, 31, 0, 30, 3]
    f = [2.7, -2.7, 0.5, -0.99, 3.0, 1.0, 4.0, 100.5, -100.5, 6.0, 0.0, 1e3, -5e3, 2.5, 4.5, 1.9]
    n = len(a)
    out = np.zeros((n, 20), dtype=np.int32)
    m.ints(np.array(a, dtype=np.int32), np.array(b, dtype=np.int32), np.array(f, dtype=np.float32), out, n,
           grid=1, block=64)
    for i in range(n):
        ref = ints_ref(a[i], b[i], f32(f[i]))
        assert out[i].tolist() == ref, (i, a[i], b[i], [(k, int(o), r) for k, (o, r) in
                                                         enumerate(zip(out[i], ref)) if o != r])


SHARED = H + r'''
__gpu_kernel void red(const float *x, float *out)
{
	__gpu_shared float s[64];
	int t = gpu_thread_id(0);
	s[t] = x[gpu_block_id(0) * 64 + t];
	gpu_barrier();
	for (int k = 32; k > 0; k >>= 1) {
		if (t < k)
			s[t] += s[t + k];
		gpu_barrier();
	}
	if (t == 0)
		out[gpu_block_id(0)] = s[0];
}
'''


def test_shared_memory_and_barrier(gpu):
    needs_numpy()
    m = gpu.compile(SHARED)
    x = np.arange(64 * 5, dtype=np.float32) % 17
    out = np.zeros(5, dtype=np.float32)
    m.red(x, out, grid=5, block=64)
    assert np.array_equal(out, x.reshape(5, 64).sum(axis=1))


def test_softmax_bf16(gpu):
    # tests/gpu/softmax.c as it is: 16-bit loads, shared memory, barriers in loops, expf
    needs_numpy()
    with open(os.path.join(KDIR, 'softmax.c')) as f:
        k = gpu.compile(f.read())
    rows, cols = 3, 700
    rng = np.random.default_rng(7)
    x32 = rng.normal(0, 2, (rows, cols)).astype(np.float32)
    bits = (x32.view(np.uint32) >> 16).astype(np.uint16)  # bf16: the top half of a float
    x = (bits.astype(np.uint32) << 16).view(np.float32)
    y = np.zeros((rows, cols), dtype=np.float32)
    k.softmax(bits, y, cols, grid=rows, block=256)
    e = np.exp((x - x.max(axis=1, keepdims=True)).astype(np.float64))
    ref = e / e.sum(axis=1, keepdims=True)
    assert np.abs(y - ref).max() < 2e-6
    assert np.abs(y.sum(axis=1) - 1).max() < 1e-4


def test_more_pointer_parameters_than_the_device_binds(gpu):
    # a browser gives 8 storage buffers a stage by default: said at compile(), not by a pipeline that fails later
    src = H + '__gpu_kernel void many(%s)\n{ int t = gpu_thread_id(0); a0[t] = %s; }\n' % (
        ', '.join('float *a%d' % i for i in range(9)), ' + '.join('a%d[t]' % i for i in range(1, 9)))
    old = gpu.limits.get('max_storage_buffers_per_shader_stage')
    gpu.limits['max_storage_buffers_per_shader_stage'] = 8
    try:
        with pytest.raises(ValueError, match='at most 8 buffers'):
            gpu.compile(src, cache=False)
    finally:
        gpu.limits['max_storage_buffers_per_shader_stage'] = old


def test_caches(gpu):
    needs_numpy()
    k = gpu.compile(open(os.path.join(KDIR, 'saxpy.c')).read(), cache=False).saxpy
    n = 512
    x = gpu.array(np.ones(n, dtype=np.float32))
    y = gpu.zeros(4 * n)
    k(1.0, x, y, n, grid=n // 64, block=64)
    k(1.0, x, y, n, grid=n // 128, block=(128,))
    k(1.0, x, y, n, grid=n // 64, block=[64, 1, 1])
    assert len(k._pipelines) == 2 and len(k._groups) == 1
    assert np.frombuffer(y.to_host(), dtype=np.float32).tolist() == [3.0] * n


def test_launch_checks(gpu):
    needs_numpy()
    k = gpu.compile(open(os.path.join(KDIR, 'saxpy.c')).read()).saxpy
    x = gpu.array(np.ones(64, dtype=np.float32))
    y = gpu.array(np.ones(64, dtype=np.float32))
    with pytest.raises(TypeError, match='takes 4 arguments'):
        k(1.0, x, y, grid=1, block=64)
    for bad in [0, (), (1, 1, 1, 1), (2, -1), 'x']:
        with pytest.raises(ValueError, match='grid must be'):
            k(1.0, x, y, 64, grid=bad, block=64)
        with pytest.raises(ValueError, match='block must be'):
            k(1.0, x, y, 64, grid=1, block=bad)
    lim = gpu.limits
    with pytest.raises(ValueError, match='block x size'):
        k(1.0, x, y, 64, grid=1, block=lim['max_compute_workgroup_size_x'] + 1)
    with pytest.raises(ValueError, match='threads is more'):
        k(1.0, x, y, 64, grid=1, block=(lim['max_compute_invocations_per_workgroup'], 2))
    with pytest.raises(ValueError, match='grid y size'):
        k(1.0, x, y, 64, grid=(1, lim['max_compute_workgroups_per_dimension'] + 1), block=64)
    with pytest.raises(ValueError, match='dynamic shared memory'):
        k(1.0, x, y, 64, grid=1, block=64, shared=1024)
    with pytest.raises(ValueError, match='same buffer'):
        k(1.0, y, y, 64, grid=1, block=64)
    with pytest.raises(TypeError, match='pointer'):
        k(1.0, 12345, y, 64, grid=1, block=64)
    with pytest.raises(TypeError, match='integer'):
        k(1.0, x, y, 64.0, grid=1, block=64)
    two = gpu.compile(H + '__gpu_kernel void k(const int *a, const int *b, int *c) { c[0] = a[0] + b[0]; }')
    c = np.zeros(1, dtype=np.int32)
    a = gpu.array(np.array([20], dtype=np.int32))
    two.k(a, a, c, grid=1, block=1)  # one buffer read twice is fine
    assert c[0] == 40
    host = np.arange(65, dtype=np.float32)
    with pytest.raises(ValueError, match='overlap'):
        k(1.0, host[:-1], host[1:], 64, grid=1, block=64)
    host.flags.writeable = False
    with pytest.raises(TypeError, match='writable host buffer'):
        k(1.0, x, host, 64, grid=1, block=64)


def test_rejected_by_webgpu(gpu):
    with pytest.raises(CompileError, match='rejected the WGSL') as e:
        G.webgpu.GpuModule(gpu, {'k': 'fn main( {'}, {'k': []})
    assert 'fn main( {' in str(e.value)


def test_invalid_buffer_sizes(gpu):
    with pytest.raises(ValueError, match='buffer size'):
        gpu.zeros(-1)
    with pytest.raises(ValueError, match='buffer size'):
        gpu.array(b'abcd', nbytes=0)


def test_adapter_failure(monkeypatch):
    class Unavailable:
        def request_adapter_sync(self, **kwargs):
            raise RuntimeError('no adapter available')

    class Wgpu:
        gpu = Unavailable()
        GPUError = RuntimeError

    monkeypatch.setattr(G.webgpu, '_wgpu', lambda: Wgpu)
    monkeypatch.setattr(G.webgpu, '_devices', {})
    monkeypatch.setattr(G.webgpu, '_BROWSER', False)
    with pytest.raises(G.webgpu.GpuError, match='no adapter available'):
        G.webgpu.device()


def test_arrays(gpu):
    d = gpu.array(b'abcdefg')
    assert d.nbytes == 7 and d.shape == (7,) and bytes(d.to_host()) == b'abcdefg'
    d.from_host(b'xyz')
    assert bytes(d.to_host()) == b'xyzdefg'
    with pytest.raises(ValueError, match='7-byte'):
        d.from_host(b'12345678')
    assert bytes(gpu.zeros(9).to_host()) == bytes(9)
    import asyncio
    assert bytes(asyncio.run(d.to_host_async())) == b'xyzdefg'


JUMPS = H + r'''
__gpu_kernel void k(int *out, int n)
{
	int t = gpu_thread_id(0), r = 0;
	for (int i = 0; i < 6; i++) {
		for (int j = 0; j < 6; j++) {
			if ((i * 7 + j * 3 + t) % 11 == 0)
				goto next_i;
			if ((i + j + t) % 13 == 12) {
				out[t] = r * 100 + i * 10 + j;
				return;
			}
			r += j;
			while (r > 30) {
				r -= 7;
				if (r & 1)
					goto inner_end;
			}
inner_end:;
		}
		r ^= 5;
next_i:
		r += 1;
	}
	out[t] = -r;
}
'''


def jumps_ref(t):
    r = 0
    for i in range(6):
        skip = False
        for j in range(6):
            if (i * 7 + j * 3 + t) % 11 == 0:
                skip = True
                break
            if (i + j + t) % 13 == 12:
                return r * 100 + i * 10 + j
            r += j
            while r > 30:
                r -= 7
                if r & 1:
                    break
        if not skip:
            r ^= 5
        r += 1
    return -r


def test_continue_outer_and_return_from_nested_loops(gpu):
    needs_numpy()
    m = gpu.compile(JUMPS)
    out = np.zeros(64, dtype=np.int32)
    m.k(out, 0, grid=1, block=64)
    assert out.tolist() == [jumps_ref(t) for t in range(64)]


# ---- helpers that can't stay WGSL functions (a pointer into a buffer): inlined whatever their size and calls

def big(name, n, then=None):
    """A helper of about 5n instructions, past the inliner's budgets, that reads the buffer a; then: it ends by adding
    then(a, i + 1)."""
    body = ''.join('\tx = x * 3u + a[(i + %du) & 7u];\n\tx ^= x >> %du;\n' % (k % 8, 1 + k % 13) for k in range(n))
    tail = '\tx += %s(a, i + 1u);\n' % then if then else ''
    return 'static unsigned %s(const unsigned *a, unsigned i)\n{\n\tunsigned x = a[i & 7u];\n%s%s\treturn x;\n}\n' % (
        name, body, tail)


def big_ref(a, i, n, then=None):
    x = a[i & 7]
    for k in range(n):
        x = u32(x * 3 + a[(i + k % 8) & 7])
        x ^= x >> (1 + k % 13)
    return u32(x + then(a, i + 1)) if then else x


BIG = 1500


def big_src(sites):
    return H + big('h', BIG) + '__gpu_kernel void k(const unsigned *a, unsigned *o)\n{\n\tunsigned i = gpu_thread_id(0);\n' \
        '\to[i] = %s;\n}\n' % ' + '.join('h(a, i + %du)' % s for s in range(sites))


CHAIN = H + big('hb', BIG) + big('ha', BIG, 'hb') + \
    '__gpu_kernel void k(const unsigned *a, unsigned *o) { unsigned i = gpu_thread_id(0); o[i] = ha(a, i); }\n'
A8 = [0x9e3779b9, 7, 0xdeadbeef, 12345, 0x80000000, 1, 0xffffffff, 42]


@pytest.mark.parametrize('sites', [1, 2, 3])
def test_big_helper_with_a_buffer_inlines(sites):
    t = G.wgsl(big_src(sites))['k']
    assert 'fn f_h(' not in t


def test_big_helpers_with_a_buffer_chain():
    t = G.wgsl(CHAIN)['k']
    assert 'fn f_ha(' not in t and 'fn f_hb(' not in t


def test_big_scalar_helper_stays_a_function():
    # all 32-bit numbers: WGSL can call it, and two copies of it would be past the caller's budget
    s = 'static unsigned s(unsigned x)\n{\n' + ''.join('\tx = x * 3u + %du;\n\tx ^= x >> 7u;\n' % k for k in range(1200))
    t = G.wgsl(H + s + '\treturn x;\n}\n__gpu_kernel void k(unsigned *o) { unsigned i = gpu_thread_id(0); '
               'o[i] = s(i) + s(i + 1u); }\n')['k']
    assert 'fn f_s(p0: i32) -> i32' in t


@pytest.mark.parametrize('sites', [1, 2, 3])
def test_big_helper_with_a_buffer_runs(gpu, sites):
    needs_numpy()
    m = gpu.compile(big_src(sites))
    a = np.array(A8, dtype=np.uint32)
    o = np.zeros(32, dtype=np.uint32)
    m.k(a, o, grid=1, block=32)
    assert o.tolist() == [u32(sum(big_ref(A8, i + s, BIG) for s in range(sites))) for i in range(32)]


def test_big_helpers_with_a_buffer_chain_runs(gpu):
    needs_numpy()
    m = gpu.compile(CHAIN)
    a = np.array(A8, dtype=np.uint32)
    o = np.zeros(32, dtype=np.uint32)
    m.k(a, o, grid=1, block=32)
    hb = lambda a, i: big_ref(a, i, BIG)  # noqa: E731
    assert o.tolist() == [big_ref(A8, i, BIG, hb) for i in range(32)]


# ---- textures (<cimo/gpu.h>: gpu_texture2d and the rest)

TEX = H + r'''
__gpu_kernel void k(gpu_texture2d t, gpu_utexture2d ids, gpu_texture2d_array arr, gpu_storage2d_rgba8unorm o,
                    float *buf, int n)
{
    int x = gpu_thread_id(0), y = gpu_thread_id(1);
    float c[4], d[4];
    unsigned id[4];
    gpu_sample(t, 0.5f, 0.5f, 0.0f, c);
    gpu_sample_layer(arr, n, 0.5f, 0.5f, 1.0f, d);
    gpu_load(ids, x, y, 0, id);
    buf[x] = c[0] + d[1] + id[0] + gpu_texture_width(t) + gpu_texture_layers(arr) + gpu_texture_levels(arr);
    gpu_store(o, x, y, c[0], c[1], d[2], 1.0f);
}
'''


def test_texture_declarations():
    texts, sigs = G._wgsl(TEX, (), (), '<k>', None)
    assert [k for _, k in sigs['k']] == [('texture', 'f', '2d', 1), ('texture', 'u', '2d', 0),
                                         ('texture', 'f', '2d_array', 1), ('storage', 'rgba8unorm'), 'P', 'w']
    t = texts['k']
    # the buffers first (as without textures), then each texture, a sampled one's sampler after it
    for line in ['@group(0) @binding(0) var<uniform> U: Params;',
                 '@group(0) @binding(1) var<storage, read_write> m4: array<u32>;',
                 '@group(0) @binding(2) var T0: texture_2d<f32>;', '@group(0) @binding(3) var S0: sampler;',
                 '@group(0) @binding(4) var T1: texture_2d<u32>;',
                 '@group(0) @binding(5) var T2: texture_2d_array<f32>;', '@group(0) @binding(6) var S2: sampler;',
                 '@group(0) @binding(7) var T3: texture_storage_2d<rgba8unorm, write>;']:
        assert line in t
    assert 'textureSampleLevel(T0, S0, vec2<f32>(0.5f, 0.5f), 0.0f)' in t
    assert 'textureSampleLevel(T2, S2, vec2<f32>(0.5f, 0.5f), ' in t and 'textureLoad(T1, vec2<i32>(' in t
    assert 'textureNumLayers(T2)' in t and 'textureNumLevels(T2)' in t and 'textureDimensions(T0).x' in t
    assert 'textureStore(T3, vec2<i32>(' in t
    assert 'p0' not in t.split('struct Params {')[1].split('}')[0]  # a texture is not a scalar of Params


@pytest.mark.parametrize('src,msg', [
    ('__gpu_kernel void k(gpu_utexture2d t, float *p) { float c[4]; gpu_sample(t, 0, 0, 0, c); p[0] = c[0]; }',
     'not filtered: read its texels with gpu_load'),
    ('__gpu_kernel void k(gpu_texture2d t, float *p) { gpu_store(t, 0, 0, 1, 1, 1, 1); }',
     'only a storage texture'),
    ('__gpu_kernel void k(gpu_storage2d_r32float t, float *p) { float c[4]; gpu_load(t, 0, 0, 0, c); p[0] = c[0]; }',
     'written only'),
    ('__gpu_kernel void k(float *t, float *p) { float c[4]; gpu_sample(t, 0, 0, 0, c); p[0] = c[0]; }',
     "not one of the kernel's texture parameters"),
    ('__gpu_kernel void k(gpu_texture2d a, gpu_texture2d b, float *p, int n)\n'
     '{ float c[4]; gpu_sample(n ? a : b, 0, 0, 0, c); p[0] = c[0]; }', 'not stored, offset, or chosen between'),
    ('__gpu_kernel void k(gpu_texture2d_array t, float *p) { float c[4]; gpu_sample(t, 0, 0, 0, c); p[0] = c[0]; }',
     r'an array texture: use gpu_sample_layer\(\)'),
    ('__gpu_kernel void k(gpu_texture2d t, float *p) { float c[4]; gpu_load_layer(t, 0, 0, 0, 0, c); p[0] = c[0]; }',
     r'not an array: use gpu_load\(\)'),
    ('__gpu_kernel void k(gpu_texture2d t, float *p) { p[0] = ((float *)t)[0]; }', 'a texture used as memory'),
    ('__gpu_kernel void k(gpu_texture2d t, float *p) { p[0] = (int)(long)t; }',
     'a texture used as memory or as a number'),
    ('__gpu_kernel void k(gpu_texture2d t, float *p) { p[0] = t[0]; }', 'incomplete type'),
    ('__gpu_kernel void k(gpu_utexture2d t, float *p) { float c[4]; gpu_load(t, 0, 0, 0, c); p[0] = c[0]; }',
     'pointer assignment'),  # an unsigned texture's texels go into unsigned
    ('struct __cimo_gpu_cube; __gpu_kernel void k(struct __cimo_gpu_cube *t, float *p) { p[0] = 1; }',
     'not a texture type'),
])
def test_texture_rejected(src, msg):
    with pytest.raises(CompileError, match=msg):
        G.wgsl(H + src)


def test_textures_are_webgpus_only():
    with pytest.raises(CompileError, match="WebGPU's"):
        G.ptx(TEX)


SAMPLE = H + r'''
/* q: (u, v, lod, layer) a query; out: its four channels from a 2D texture, then from an array */
__gpu_kernel void sample(gpu_texture2d t, gpu_texture2d_array a, const float *q, float *out, int n)
{
    int i = gpu_block_id(0) * gpu_block_dim(0) + gpu_thread_id(0);
    if (i >= n)
        return;
    float c[4];
    gpu_sample(t, q[4 * i], q[4 * i + 1], q[4 * i + 2], c);
    for (int k = 0; k < 4; k++)
        out[8 * i + k] = c[k];
    gpu_sample_layer(a, (int)q[4 * i + 3], q[4 * i], q[4 * i + 1], q[4 * i + 2], c);
    for (int k = 0; k < 4; k++)
        out[8 * i + 4 + k] = c[k];
}
'''


def _wrap(i, n, mode):
    if mode == 'repeat':
        return i % n
    if mode == 'mirror':
        p = i % (2 * n)
        return p if p < n else 2 * n - 1 - p
    return min(max(i, 0), n - 1)


def _ref_level(img, u, v, filt, mode):
    h, w = img.shape[:2]
    if filt == 'nearest':
        return img[_wrap(math.floor(v * h), h, mode), _wrap(math.floor(u * w), w, mode)]
    x, y = u * w - 0.5, v * h - 0.5
    x0, y0 = math.floor(x), math.floor(y)
    fx, fy = x - x0, y - y0
    xs, ys = (_wrap(x0, w, mode), _wrap(x0 + 1, w, mode)), (_wrap(y0, h, mode), _wrap(y0 + 1, h, mode))
    return ((img[ys[0], xs[0]] * (1 - fx) + img[ys[0], xs[1]] * fx) * (1 - fy)
            + (img[ys[1], xs[0]] * (1 - fx) + img[ys[1], xs[1]] * fx) * fy)


def ref_sample(levels, u, v, lod, filt='linear', mip='linear', mode='clamp'):
    """textureSampleLevel on the CPU: levels are H x W x C float arrays (as the kernel reads them)."""
    lod = min(max(lod, 0.0), len(levels) - 1)
    if mip == 'nearest':
        return _ref_level(levels[int(math.floor(lod + 0.5))], u, v, filt, mode)
    l0 = int(math.floor(lod))
    f = lod - l0
    a = _ref_level(levels[l0], u, v, filt, mode)
    return a if f == 0 else a * (1 - f) + _ref_level(levels[min(l0 + 1, len(levels) - 1)], u, v, filt, mode) * f


def _run_sample(gpu, t, a, queries):
    k = gpu.compile(SAMPLE).sample
    q = np.array(queries, dtype=np.float32).reshape(-1, 4)
    out = np.zeros((len(q), 8), dtype=np.float32)
    k(t, a, q, out, len(q), grid=1, block=64)
    return out


def test_texture_sample(gpu):
    needs_numpy()
    rng = np.random.default_rng(5)
    img = rng.integers(0, 256, (4, 8, 4), dtype=np.uint8)
    stack = rng.integers(0, 256, (3, 4, 8, 4), dtype=np.uint8)
    W = G.webgpu
    # texel centres and the points between them (filtering weights of 0, 1/4 and 1/2 are exact on any GPU), mip
    # levels and between them, an lod past the last level, and the edges, where clamp and repeat differ
    qs = [(0.5 / 8, 0.5 / 4, 0, 0), (3.5 / 8, 2.5 / 4, 0, 1), (4 / 8, 2 / 4, 0, 2), (1.25 / 8, 1.5 / 4, 0, 0),
          (0.25, 0.5, 1, 1), (0.375, 0.25, 1.5, 2), (0.5, 0.5, 2, 0), (0.5, 0.5, 7, 1), (0.0, 0.0, 0, 2),
          (1.0, 0.5, 0, 0), (0.0625, 1.0, 0.5, 1)]
    for filt, mode in [('linear', 'clamp'), ('linear', 'repeat'), ('nearest', 'clamp'), ('linear', 'mirror')]:
        t = gpu.texture(img, filter=filt, address=mode)
        a = gpu.texture(stack, filter=filt, address=mode)
        assert t.levels == 4 and a.levels == 4 and a.layers == 3 and a.array
        got = _run_sample(gpu, t, a, qs)
        lt = [W.texel_values(l, 'rgba8unorm')[0] for l in W.texture_levels(img[None], 'rgba8unorm', 4)]
        la = [W.texel_values(l, 'rgba8unorm') for l in W.texture_levels(stack, 'rgba8unorm', 4)]
        for (u, v, lod, layer), g in zip(qs, got):
            r1 = ref_sample(lt, u, v, lod, filt, filt, mode)
            r2 = ref_sample([l[int(layer)] for l in la], u, v, lod, filt, filt, mode)
            assert np.abs(g[:4] - r1).max() < 2e-3, (filt, mode, u, v, lod, g[:4], r1)
            assert np.abs(g[4:] - r2).max() < 2e-3, (filt, mode, u, v, lod, layer, g[4:], r2)
        if filt == 'linear' and mode != 'mirror':
            edge = got[qs.index((0.0, 0.0, 0, 2))][:4]
            ref = img[0, 0] if mode == 'clamp' else img[[0, 0, 3, 3], [0, 7, 0, 7]].mean(axis=0)
            assert np.abs(edge - ref / 255.0).max() < 2e-3
    # the mip levels are the means of 2 x 2 texels
    t = gpu.texture(img)
    assert np.array_equal(t.to_host(0), img) and t.to_host(1).shape == (2, 4, 4) and t.to_host(3).shape == (1, 1, 4)
    assert np.abs(t.to_host(1).astype(float) - img.reshape(2, 2, 4, 2, 4).mean(axis=(1, 3))).max() <= 0.5


def test_texture_formats(gpu):
    needs_numpy()
    W = G.webgpu
    rng = np.random.default_rng(6)
    img = rng.integers(0, 256, (4, 4, 4), dtype=np.uint8)
    # sRGB is decoded to linear light; rgba16float is filtered; r32float is not, so it is sampled with nearest
    ok = [(img, 'rgba8unorm-srgb', 'linear'), (rng.random((4, 4, 4)).astype(np.float16), None, 'linear'),
          (rng.random((4, 4)).astype(np.float32), None, None)]
    for a, fmt, filt in ok:
        t = gpu.texture(a, format=fmt, filter=filt)
        arr = gpu.texture(a[None], format=fmt, filter=filt, array=True)
        fmt = t.format
        lv = [W.texel_values(l, fmt)[0] for l in W.texture_levels(W.convert_texels(a.reshape(1, 4, 4, -1), fmt), fmt,
                                                                     t.levels)]
        qs = [(0.5 / 4, 0.5 / 4, 0, 0), (0.25, 0.5, 0, 0), (0.5, 0.5, 0.5, 0)]
        got = _run_sample(gpu, t, arr, qs)
        for (u, v, lod, _), g in zip(qs, got):
            r = ref_sample(lv, u, v, lod, t._sopts[0], t._sopts[1])
            n = r.shape[-1]
            tol = 6e-3 if fmt.endswith('srgb') else 2e-3  # GPUs decode sRGB to within a few thousandths
            assert np.abs(g[:n] - r).max() < tol and np.abs(g[4:4 + n] - r).max() < tol, (fmt, u, v, lod, g, r)
            if n == 1:
                assert g[3] == 1.0  # the channels a format lacks: 0, 0, and 1 for alpha
    with pytest.raises(ValueError, match="cannot be filtered.*filter='nearest'"):
        gpu.texture(np.zeros((4, 4, 4), np.float32), filter='linear')
    with pytest.raises(ValueError, match='3 channels'):
        gpu.texture(np.zeros((4, 4, 3), np.uint8))
    with pytest.raises(TypeError, match='float64 array'):
        gpu.texture(np.zeros((4, 4, 4)))
    with pytest.raises(ValueError, match='not a texture format'):
        gpu.texture(np.zeros((4, 4, 4), np.uint8), format='bc1-rgba-unorm')


LOAD = H + r'''
__gpu_kernel void load(gpu_utexture2d ids, gpu_itexture2d s, gpu_texture2d f, gpu_utexture2d_array la,
                       unsigned *out, float *fout, int level)
{
    int x = gpu_thread_id(0), y = gpu_thread_id(1), i = y * gpu_block_dim(0) + x;
    unsigned c[4];
    int d[4];
    float e[4];
    gpu_load(ids, x, y, 0, c);
    gpu_load(s, x, y, 0, d);
    out[4 * i] = c[0];
    out[4 * i + 1] = c[1] + c[2] + c[3];  /* (r, 0, 0, 1) of a one-channel texture */
    out[4 * i + 2] = d[0];
    gpu_load_layer(la, 1, x, y, 0, c);
    out[4 * i + 3] = c[0] + 100000u * gpu_texture_layers(la);
    gpu_load(f, x >> level, y >> level, level, e);
    fout[i] = e[0];
}
'''


def test_texture_load(gpu):
    needs_numpy()
    k = gpu.compile(LOAD).load
    ids = (np.arange(16, dtype=np.uint32).reshape(4, 4) * 0x01010101) | 0x80000000
    s = -np.arange(16, dtype=np.int32).reshape(4, 4) * 1000
    f = np.random.default_rng(7).random((4, 4)).astype(np.float32)
    rgba = np.zeros((4, 4, 4), np.uint32)
    rgba[..., 1:] = 7
    la = np.stack([ids, ids + 5])
    tf = gpu.texture(f, mips=True)  # an r32float texture with mips: loaded, not filtered
    assert tf.levels == 3 and tf._sopts[:2] == ('nearest', 'nearest')
    for level in (0, 1, 2):
        out = np.zeros((16, 4), np.uint32)
        fout = np.zeros(16, np.float32)
        k(gpu.texture(ids), gpu.texture(s), tf, gpu.texture(la, array=True), out, fout, level, grid=1, block=(4, 4))
        assert np.array_equal(out[:, 0], ids.reshape(-1)) and np.array_equal(out[:, 2].view(np.int32), s.reshape(-1))
        assert (out[:, 1] == 1).all() and np.array_equal(out[:, 3], (ids + 5).reshape(-1) + 200000)
        lv = G.webgpu.texture_levels(f[None, :, :, None], 'r32float', 3)[level][0, :, :, 0]
        yy, xx = np.mgrid[0:4, 0:4]
        assert np.allclose(fout, lv[yy >> level, xx >> level].reshape(-1), rtol=1e-6)
    out = np.zeros((16, 4), np.uint32)
    k(gpu.texture(rgba), gpu.texture(s), tf, gpu.texture(la, array=True), out, np.zeros(16, np.float32), 0, grid=1,
      block=(4, 4))
    assert (out[:, 1] == 21).all()


STORE = H + r'''
__gpu_kernel void store(gpu_storage2d_rgba8unorm a, gpu_storage2d_rgba16float b, gpu_storage2d_r32float c,
                        gpu_storage2d_r32uint d, gpu_storage2d_rgba32float e, float k)
{
    int x = gpu_block_id(0) * gpu_block_dim(0) + gpu_thread_id(0), y = gpu_block_id(1);
    if (x >= gpu_texture_width(a) || y >= gpu_texture_height(a))
        return;
    float u = (float)x / (gpu_texture_width(a) - 1), v = (float)y / (gpu_texture_height(a) - 1);
    gpu_store(a, x, y, u, v, 1.0f - u, 0.5f);
    gpu_store(b, x, y, u * k, -v, 2.0f, 1.0f);
    gpu_store(c, x, y, u * v * k, 0.0f, 0.0f, 0.0f);
    gpu_store(d, x, y, (unsigned)(y * 1000 + x) + 4000000000u, 0u, 0u, 0u);
    gpu_store(e, x, y, (float)gpu_texture_levels(a), (float)gpu_texture_layers(a), 0.25f, k);
}
'''


def test_storage_textures(gpu):
    needs_numpy()
    k = gpu.compile(STORE).store
    w, h = 37, 19
    ts = [gpu.texture(width=w, height=h, format=f, storage=True)
          for f in ('rgba8unorm', 'rgba16float', 'r32float', 'r32uint', 'rgba32float')]
    k(*ts, 3.0, grid=(-(-w // 16), h), block=(16,))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u, v = xx / (w - 1), yy / (h - 1)
    a, b, c, d, e = [t.to_host() for t in ts]
    assert a.shape == (h, w, 4) and a.dtype == np.uint8 and b.dtype == np.float16 and c.shape == (h, w)
    ref = np.stack([u, v, 1 - u, np.full_like(u, 0.5)], axis=-1)
    assert np.abs(a.astype(float) - ref * 255).max() <= 0.6
    assert np.abs(b.astype(np.float32) - np.stack([u * 3, -v, u * 0 + 2, u * 0 + 1], axis=-1)).max() < 4e-3
    assert np.allclose(c, u * v * 3, rtol=1e-6, atol=1e-7)
    assert np.array_equal(d, (yy * 1000 + xx).astype(np.uint32) + np.uint32(4000000000))
    assert (e == np.array([1, 1, 0.25, 3], np.float32)).all()
    # a storage texture written by one kernel is sampled by the next
    t = gpu.texture(width=8, height=4, format='rgba8unorm', storage=True, filter='nearest')
    k(t, *ts[1:], 3.0, grid=1, block=(8,))
    q = [((x + 0.5) / 8, (y + 0.5) / 4, 0, 0) for y in range(4) for x in range(8)]
    got = _run_sample(gpu, t, gpu.texture(np.zeros((1, 2, 2, 4), np.uint8)), q)
    assert np.array_equal(np.round(got[:, :4] * 255).astype(np.uint8), t.to_host().reshape(-1, 4))


def test_texture_arguments(gpu):
    needs_numpy()
    k = gpu.compile(STORE).store
    ts = [gpu.texture(width=4, height=4, format=f, storage=True)
          for f in ('rgba8unorm', 'rgba16float', 'r32float', 'r32uint', 'rgba32float')]
    with pytest.raises(TypeError, match='argument 1 is a texture: a DeviceTexture'):
        k(gpu.array(nbytes=64), *ts[1:], 1.0, grid=1, block=4)
    with pytest.raises(TypeError, match='argument 3 is a r32float storage texture, not rgba16float'):
        k(ts[0], ts[1], gpu.texture(width=4, height=4, format='rgba16float', storage=True), *ts[3:], 1.0, grid=1,
          block=4)
    with pytest.raises(ValueError, match='also writes'):
        k(ts[0], ts[1], ts[2], ts[3], ts[0], 1.0, grid=1, block=4)
    with pytest.raises(TypeError, match='made with storage=True'):
        k(gpu.texture(np.zeros((4, 4, 4), np.uint8)), *ts[1:], 1.0, grid=1, block=4)
    s = gpu.compile(SAMPLE).sample
    q, out = gpu.array(nbytes=16), gpu.array(nbytes=32)
    arr = gpu.texture(np.zeros((2, 4, 4, 4), np.uint8))
    with pytest.raises(TypeError, match='not a r32uint one'):
        s(gpu.texture(np.zeros((4, 4), np.uint32)), arr, q, out, 1, grid=1, block=1)
    with pytest.raises(TypeError, match='not an array of 2 layers'):
        s(arr, arr, q, out, 1, grid=1, block=1)
    with pytest.raises(TypeError, match='DeviceTexture'):
        s(np.zeros((4, 4, 4), np.uint8), arr, q, out, 1, grid=1, block=1)
    s(gpu.texture(np.zeros((4, 4), np.float32)), gpu.texture(np.zeros((1, 4, 4), np.float32), array=True), q, out, 1,
      grid=1, block=1)  # unfilterable formats: a layout of their own
    s(ts[0], gpu.texture(np.zeros((4, 4, 4), np.uint8), array=True), q, out, 1, grid=1, block=1)
    assert len(s._layouts) == 2
    t = ts[0]
    t.free()
    t.free()
    with pytest.raises(ValueError, match='freed'):
        t.to_host()


def test_texture_limits(gpu):
    # checked at compile(), as the buffers are: a browser gives 16 sampled textures, 16 samplers and 4 storage
    # textures a stage unless the device is requested with more
    src = H + '__gpu_kernel void many(%s, float *o)\n{ float c[4]; %s }\n' % (
        ', '.join('gpu_texture2d t%d' % i for i in range(3)),
        ' '.join('gpu_sample(t%d, 0, 0, 0, c); o[%d] = c[0];' % (i, i) for i in range(2)))
    stores = H + '__gpu_kernel void many(%s)\n{ %s }\n' % (
        ', '.join('gpu_storage2d_r32float t%d' % i for i in range(3)),
        ' '.join('gpu_store(t%d, 0, 0, 1, 0, 0, 0);' % i for i in range(3)))
    for name, n, code, msg in [('max_sampled_textures_per_shader_stage', 2, src, '3 textures it reads.*at most 2'),
                               ('max_samplers_per_shader_stage', 1, src, '2 samplers.*at most 1'),
                               ('max_storage_textures_per_shader_stage', 2, stores, '3 storage textures.*at most 2')]:
        old = gpu.limits.get(name)
        gpu.limits[name] = n
        try:
            with pytest.raises(ValueError, match=msg):
                gpu.compile(code, cache=False)
        finally:
            gpu.limits[name] = old
    gpu.compile(src, cache=False)


def test_wrap_texture(gpu):
    # textures made elsewhere: here with wgpu itself, a depth target cleared by a render pass, and an r32uint one
    needs_numpy()
    import wgpu
    d = gpu.gpu_device
    U = wgpu.TextureUsage
    depth = d.create_texture(size=(8, 4, 1), format='depth32float',
                             usage=U.RENDER_ATTACHMENT | U.TEXTURE_BINDING | U.COPY_SRC)
    enc = d.create_command_encoder()
    p = enc.begin_render_pass(color_attachments=[], depth_stencil_attachment={
        'view': depth.create_view(), 'depth_clear_value': 0.25, 'depth_load_op': 'clear', 'depth_store_op': 'store'})
    p.end()
    d.queue.submit([enc.finish()])
    ids = d.create_texture(size=(8, 4, 1), format='r32uint', usage=U.TEXTURE_BINDING | U.COPY_DST)
    vals = np.arange(32, dtype=np.uint32).reshape(4, 8) * 3
    d.queue.write_texture({'texture': ids}, vals, {'bytes_per_row': 32, 'rows_per_image': 4}, (8, 4, 1))
    k = gpu.compile(H + r'''
__gpu_kernel void k(gpu_texture2d depth, gpu_utexture2d ids, float *o)
{
    int x = gpu_thread_id(0), y = gpu_thread_id(1);
    float c[4];
    unsigned i[4];
    gpu_load(depth, x, y, 0, c);
    gpu_load(ids, x, y, 0, i);
    o[y * 8 + x] = c[0] + i[0];
}''').k
    wd, wi = gpu.wrap_texture(depth), gpu.wrap_texture(ids)
    assert (wd.format, wd.width, wd.height, wd.layers, wd.levels) == ('depth32float', 8, 4, 1, 1)
    o = np.zeros(32, np.float32)
    k(wd, wi, o, grid=1, block=(8, 4))
    assert np.array_equal(o, vals.reshape(-1) + np.float32(0.25))
    assert (wd.to_host() == np.float32(0.25)).all() and wd.to_host().shape == (4, 8)
    with pytest.raises(ValueError, match='without COPY_SRC'):
        wi.to_host()
    wi.free()
    depth.destroy()
