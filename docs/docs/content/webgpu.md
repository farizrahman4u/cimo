# WebGPU

The kernel C of [GPU kernels](gpu.md) also compiles to WGSL, the shading language of WebGPU, so the same kernels run
on any GPU with a WebGPU implementation: natively through the [`wgpu`](https://pypi.org/project/wgpu/) package
(Vulkan, Metal or D3D12 underneath), and in a browser tab, with cimo itself running in the page under Pyodide. The
host API is the CUDA one, under `cimo.gpu.webgpu`.

```python
import array
import cimo

gpu = cimo.gpu.webgpu.device()   # the adapter wgpu finds; pip install wgpu
k = cimo.compile(r"""
#include <cimo/gpu.h>

__gpu_kernel void saxpy(float a, const float *x, float *y, int n) {
    int i = gpu_block_id(0) * gpu_block_dim(0) + gpu_thread_id(0);
    if (i < n)
        y[i] = a * x[i] + y[i];
}
""", device=gpu)

n = 1 << 20
x = gpu.array(array.array('f', [1.0] * n))   # copies to the device
y = gpu.array(array.array('f', [2.0] * n))
k.saxpy(3.0, x, y, n, grid=n // 256, block=256)  # doesn't wait
out = y.to_host(array.array('f', bytes(4 * n)))  # waits for the launch; out[0] == 5.0
```

`cimo.gpu.wgsl(src)` gives the shaders alone, on any machine, as `{kernel name: WGSL text}`: one compute shader
module per `__gpu_kernel`, with the entry point `main`.

## How kernels map to WGSL

- **Memory is 32-bit words.** Each pointer parameter of a kernel is one storage buffer, `array<u32>`, read-only
  unless the kernel stores through it; floats are bitcast. Local arrays, structs, constant tables and `__gpu_shared`
  arrays are arrays of words too. 8- and 16-bit loads work (a `const char *` or `const unsigned short *` buffer);
  8- and 16-bit stores into a buffer are refused, since two threads storing into one word would lose a store.
- **32 bits only.** WGSL has no `double` and no 64-bit integers, and cimo narrows nothing silently: a `double`
  anywhere (including `sin` instead of `sinf`, or the constant `1.0`) or a `long` parameter is a compile error. A
  `long` computed in the kernel and used for addresses is fine, since a buffer's offsets fit in 32 bits.
- **Parameters.** Scalars and structs passed by value go in one uniform buffer (binding 0); pointers are bindings 1,
  2, ... in order. The block size is set per launch through the pipeline constants `BX`, `BY`, `BZ`.
- **Ids, shared memory, barriers.** `gpu_thread_id`, `gpu_block_id`, `gpu_block_dim` and `gpu_grid_dim` work as on
  CUDA. `__gpu_shared` arrays become workgroup storage, and `gpu_barrier()` is `workgroupBarrier()`.
- **Control flow.** Any C control flow that isn't a jump into a loop: `goto`, `switch` with fallthrough, `break` and
  `continue` out of nested loops, `return` from inside them. It is rebuilt as WGSL's structured loops.
- **Calls.** The compiler inlines helpers that need the kernel's buffer bindings. Large scalar helpers can stay
  separate functions. Recursive calls are rejected.
- **Math.** The `float` functions of `math.h` (`sinf`, `expf`, `powf`, `fmodf`, `fmaf`, `hypotf`, ...) are WGSL
  builtins, with WGSL's precision (`sinf` and `cosf` have an absolute error bound, not a relative one).

Refused with `cimo.CompileError`, besides what the PTX target refuses: `double`, 64-bit integer parameters and
arithmetic, 8- and 16-bit stores to a buffer, a pointer read from memory, a kernel that doesn't return `void`,
`__gpu_asm`, `gpu_lane_id()` and `gpu_warp_size()`, dynamic shared memory (`extern __gpu_shared`), `_Float16`
(loading `__bf16` works), stores to globals, and a jump into a loop. The message says what to write instead:

```
k: double is not available in WGSL: use float (1.0f, sinf, a float parameter); nothing is narrowed for you
```

## Textures

A kernel can also take textures, for what buffers can't do: filtered, mip-mapped sampling, reading a render target
made by a raster pass, and writing a picture into a texture. A texture is a parameter of one of the types of
`<cimo/gpu.h>`, and the host passes a `DeviceTexture` for it.

```python
import numpy as np
import cimo

gpu = cimo.gpu.webgpu.device()
k = gpu.compile(r"""
#include <cimo/gpu.h>

__gpu_kernel void shade(gpu_texture2d albedo, gpu_utexture2d ids, gpu_storage2d_rgba8unorm out, float lod) {
    int x = gpu_block_id(0) * gpu_block_dim(0) + gpu_thread_id(0);
    int y = gpu_block_id(1) * gpu_block_dim(1) + gpu_thread_id(1);
    if (x >= gpu_texture_width(out) || y >= gpu_texture_height(out))
        return;
    float u = (x + 0.5f) / gpu_texture_width(out), v = (y + 0.5f) / gpu_texture_height(out);
    float c[4];
    unsigned id[4];
    gpu_sample(albedo, 4.0f * u, 4.0f * v, lod, c);   /* tiled four times: address='repeat' */
    gpu_load(ids, x, y, 0, id);
    float k = id[0] ? 1.0f : 0.25f;
    gpu_store(out, x, y, k * c[0], k * c[1], k * c[2], 1.0f);
}
""")

rng = np.random.default_rng(0)
albedo = gpu.texture(rng.integers(0, 256, (64, 64, 4), dtype=np.uint8), address='repeat')  # rgba8unorm, 7 mip levels
ids = gpu.texture(np.arange(256 * 256, dtype=np.uint32).reshape(256, 256) // 97 % 2)        # r32uint
out = gpu.texture(width=256, height=256, format='rgba8unorm', storage=True)
k.shade(albedo, ids, out, 0.5, grid=(32, 32), block=(8, 8))
pixels = out.to_host()            # 256 x 256 x 4 uint8, after the launch
```

The parameter types, and what each is in WGSL:

| | |
|---|---|
| `gpu_texture2d`, `gpu_texture2d_array` | `texture_2d<f32>`, `texture_2d_array<f32>`: any float format (`rgba8unorm`, `rgba8unorm-srgb`, `rgba16float`, `r32float`, `depth32float`, ...), with the texture's sampler when the kernel samples it |
| `gpu_utexture2d`, `gpu_itexture2d` (and `_array`) | `texture_2d<u32>`, `texture_2d<i32>`: `r32uint`, `rgba32uint`, `r32sint`, ...; loaded, not filtered |
| `gpu_storage2d_rgba8unorm`, `_rgba8snorm`, `_rgba16float`, `_r32float`, `_rgba32float`, `_r32uint`, `_rgba32uint`, `_r32sint` | `texture_storage_2d<format, write>`: written by the kernel; the format is part of the type, as WGSL has it |

And what a kernel does with them. Results come back through a `float c[4]` (or `unsigned`, `int`) of the kernel's,
so that the rest of the code stays scalar C:

| | |
|---|---|
| `gpu_sample(t, u, v, lod, c)`, `gpu_sample_layer(t, layer, u, v, lod, c)` | `textureSampleLevel`: the four channels filtered at `(u, v)` (0 to 1 across the texture) and level of detail `lod`. A compute shader has no derivatives, so the level is always given |
| `gpu_load(t, x, y, level, c)`, `gpu_load_layer(t, layer, x, y, level, c)` | `textureLoad`: the texel at integer `(x, y)` of a mip level, unfiltered |
| `gpu_store(t, x, y, r, g, b, a)` | `textureStore` (a one-channel format keeps `r`) |
| `gpu_texture_width(t)`, `gpu_texture_height(t)`, `gpu_texture_layers(t)`, `gpu_texture_levels(t)` | sizes of level 0, layers (1 but for an array), mip levels |

A format's missing channels read as 0, and alpha as 1. A load or store outside the texture is not defined (WebGPU
lets the GPU return any texel, or drop the store): check `x` and `y` against the size. Textures are bound after the
buffers, each sampled one followed by its sampler, and `module.signatures` says which parameters are textures:
`('texture', 'f', '2d', 1)` (channel type, dimension, sampled) or `('storage', 'rgba8unorm')`. They don't count
against the eight storage buffers; WebGPU's own limits (16 sampled textures, 16 samplers and 4 storage textures a
kernel, unless the device allows more) are checked by `compile()`. A texture is passed only as itself: one read
through a pointer, offset, or chosen between two with `?:` is refused, and so is a texture function of the wrong
kind of texture (`gpu_sample` of an integer texture, `gpu_store` into a sampled one). Textures are WebGPU's only:
the PTX target refuses them.

On the host:

- `gpu.texture(a)` copies a numpy array: `H x W x C` (C is 1, 2 or 4; `H x W` for one channel), or `N x H x W x C`
  for an array of N layers (`array=True` makes `N x H x W` one too). The format follows the array (`uint8`:
  `rgba8unorm` and the like, `float32`: `r32float`.., `float16`: `rgba16float`.., `uint32`: `r32uint`.., `int32`:
  `r32sint`..) or is named, `format='rgba8unorm-srgb'`; floats go into a normalized format converted. A float
  texture made from an array gets every mip level (`mips=`: `True`, `False` or a number), made on the CPU by
  averaging 2 x 2 texels, in linear light for sRGB.
- Its sampler is chosen there too: `filter='linear'` or `'nearest'`, `mipmap_filter=` (the same by default), and
  `address='clamp'`, `'repeat'` or `'mirror'`, or a pair for u and v. WebGPU filters only the 8- and 16-bit float
  formats: an `r32float` texture is sampled with `filter='nearest'` (the default for it), and `filter='linear'` on
  one is a `ValueError`.
- `gpu.texture(width=, height=, format=, storage=True)` is one a kernel writes; it can be sampled by the next.
- `gpu.wrap_texture(t)` takes a `GPUTexture` made elsewhere, a raster pass's id buffer or depth target say (a wgpu
  one natively, the page's in a browser tab), with the sampler arguments of `texture()`.
- `t.to_host(level=0)` and `await t.to_host_async(level=0)` give a level back as a numpy array, `t.from_host(a,
  level=0)` replaces one, `t.free()` frees it (a wrapped texture is only forgotten).

Not there: cube maps, 3D and multisampled textures, comparison samplers (`textureSampleCompare`), compressed formats,
atomics on textures, and read-write storage textures.

## Python API

| | |
|---|---|
| `cimo.gpu.webgpu.device(power_preference='high-performance', device=None)` | a `Device`: `name`, `limits` (WebGPU's, in snake_case). Natively, the adapter wgpu finds; `device=` wraps a `GPUDevice` of your own |
| `await cimo.gpu.webgpu.device_async()` | the same, through `navigator.gpu` in a browser tab |
| `cimo.compile(src, device=gpu)`, `gpu.compile(src)` | a module of the file's kernels: `wgsl`, `signatures`, `compile_time` (cimo's, in seconds) |
| `cimo.gpu.wgsl(src)`, `gpu.wgsl(src)` | the WGSL text alone |
| `gpu.array(buf)`, `gpu.zeros(n)`, `gpu.empty(n)` | device memory (`DeviceArray`): a copy of a host buffer, or `n` bytes |
| `a.to_host(out=None)`, `await a.to_host_async(out=None)`, `a.from_host(buf)`, `a.free()` | copies (after the work before them), and freeing early |
| `gpu.gpu_device` | the underlying wgpu or browser GPUDevice, for sharing resources and recording other passes |
| `cimo.gpu.webgpu.convert_texels(a, fmt)` | convert a NumPy array to contiguous host data for the given texture format |
| `gpu.texture(a, format=None, ...)`, `gpu.wrap_texture(t)` | a texture (`DeviceTexture`: `format`, `width`, `height`, `layers`, `levels`, `texture`); see [Textures](#textures) |
| `t.to_host(level=0)`, `await t.to_host_async(level=0)`, `t.from_host(a, level=0)`, `t.free()` | a texture's level as a numpy array, and back |
| `gpu.sync()`, `await gpu.sync_async()` | wait for every launch and copy so far |

A launch is `module.kernel(*args, grid=, block=)`, as on CUDA. It doesn't wait. Pointer parameters take a
`DeviceArray` of the same device, or a host buffer (numpy arrays included), which is copied in and, if the kernel
stores through that parameter, back, and then the call waits. Texture parameters take a `DeviceTexture` of the same
device.

Differences from the CUDA host:

- No dynamic shared memory: `shared=` must be 0.
- A buffer the kernel stores through can't also be passed for another pointer parameter of the same launch
  (`ValueError`). One buffer passed twice for reading is fine.
  Host buffers used for output must be writable. Keep them separate from every other argument.
  Cimo checks repeated objects and overlapping NumPy arrays before dispatch.
- Device memory is a whole number of 32-bit words, and starts zeroed.
- `grid` and `block` are checked against `gpu.limits` before the launch. WebGPU's defaults are 256 threads per
  block, 65535 blocks per dimension and 8 storage buffers per kernel (8 pointer parameters); a device can allow
  more (`wgpu` natively often does), and a browser usually gives the defaults.
- No `__cuda_array_interface__`, device addresses as `int`, `gpu.load` or `gpu.time`.

A shader the WebGPU implementation rejects raises `cimo.CompileError` with its message and the WGSL.

## In a browser tab

A page built with `cimo onefile --gpu` has `cimo.gpu.webgpu`. Either let cimo ask the browser for a device, or pass
the page's own `GPUDevice`:

```python
gpu = await cimo.gpu.webgpu.device_async()
# or: gpu = cimo.gpu.webgpu.device(device=js_device)
k = gpu.compile(src)
y = gpu.array(host_y)
k.saxpy(3.0, gpu.array(host_x), y, n, grid=n // 256, block=256)
await y.to_host_async(host_y)
```

Reading GPU memory back is asynchronous in a browser (`mapAsync`). `to_host`, `sync` and launches with host buffers
wait synchronously, which works only where Pyodide can run JavaScript promises synchronously (JSPI,
`pyodide.ffi.can_run_sync()`); elsewhere they raise `cimo.gpu.webgpu.GpuError` saying so. Use device arrays,
`to_host_async` and `sync_async` to work in every tab. Without JSPI, a shader the browser rejects is reported by the
next awaited call rather than by `compile`.
