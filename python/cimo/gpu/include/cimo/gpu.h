/* GPU kernel C for cimo (cimo.compile(src, device=gpu)): kernels, shared memory, thread ids, barriers and target
   instructions. The same names under nvcc come from a shim header (see docs/gpu.md). */
#ifndef CIMO_GPU_H
#define CIMO_GPU_H

/* an entry point, launched with a grid and block size: void, not static */
#define __gpu_kernel __attribute__((cimo_gpu_kernel))
/* a function called from kernels (nothing for cimo, where all functions of the file can be; __device__ in CUDA) */
#define __gpu_device
/* memory shared by the threads of a block; inside a kernel, one per block (as static); `extern __gpu_shared T a[];`
   is the block's dynamic shared memory, its size given at launch (shared=) */
#define __gpu_shared __attribute__((cimo_gpu_shared))
/* target instructions (PTX), gcc's extended asm with CUDA's constraint letters: h, r, l (16-, 32-, 64-bit integers),
   f, d (float, double), n (an integer constant); "=" an output, "+" both */
#define __gpu_asm __asm__ volatile

int __cimo_gpu_id(int);
void __cimo_gpu_barrier(void);

/* d = 0, 1, 2 (x, y, z), a constant */
#define gpu_thread_id(d) __cimo_gpu_id(0 + (d))
#define gpu_block_dim(d) __cimo_gpu_id(4 + (d))
#define gpu_block_id(d) __cimo_gpu_id(8 + (d))
#define gpu_grid_dim(d) __cimo_gpu_id(12 + (d))
#define gpu_lane_id() __cimo_gpu_id(16)
#define gpu_warp_size() 32
/* every thread of the block waits here; shared and global memory writes before it are seen after it */
#define gpu_barrier() __cimo_gpu_barrier()

/* textures (WGSL only): a kernel parameter of one of these types is a texture bound to the launch, not memory; it
   is used only through the functions below, and passed only as itself (not stored, chosen between or offset).
   Sampled textures: of floats (any float format: rgba8unorm, rgba8unorm-srgb, rgba16float, r32float, depth32float,
   ...; sampled through the sampler the host gives with it), of unsigned or of signed integers (r32uint, rgba32uint,
   r32sint, ...; loaded only) */
typedef struct __cimo_gpu_texture2d *gpu_texture2d;
typedef struct __cimo_gpu_texture2d_array *gpu_texture2d_array;
typedef struct __cimo_gpu_utexture2d *gpu_utexture2d;
typedef struct __cimo_gpu_utexture2d_array *gpu_utexture2d_array;
typedef struct __cimo_gpu_itexture2d *gpu_itexture2d;
typedef struct __cimo_gpu_itexture2d_array *gpu_itexture2d_array;
/* storage textures, which the kernel writes (texture_storage_2d<format, write>): the format is part of the type */
typedef struct __cimo_gpu_storage2d_rgba8unorm *gpu_storage2d_rgba8unorm;
typedef struct __cimo_gpu_storage2d_rgba8snorm *gpu_storage2d_rgba8snorm;
typedef struct __cimo_gpu_storage2d_rgba16float *gpu_storage2d_rgba16float;
typedef struct __cimo_gpu_storage2d_r32float *gpu_storage2d_r32float;
typedef struct __cimo_gpu_storage2d_rgba32float *gpu_storage2d_rgba32float;
typedef struct __cimo_gpu_storage2d_r32uint *gpu_storage2d_r32uint;
typedef struct __cimo_gpu_storage2d_rgba32uint *gpu_storage2d_rgba32uint;
typedef struct __cimo_gpu_storage2d_r32sint *gpu_storage2d_r32sint;

void __cimo_gpu_tex_sample(const void *, int, float, float, float, float *);
void __cimo_gpu_tex_sample_layer(const void *, int, float, float, float, float *);
void __cimo_gpu_tex_load(const void *, int, int, int, int, float *);
void __cimo_gpu_tex_loadu(const void *, int, int, int, int, unsigned *);
void __cimo_gpu_tex_loadi(const void *, int, int, int, int, int *);
void __cimo_gpu_tex_load_layer(const void *, int, int, int, int, float *);
void __cimo_gpu_tex_loadu_layer(const void *, int, int, int, int, unsigned *);
void __cimo_gpu_tex_loadi_layer(const void *, int, int, int, int, int *);
void __cimo_gpu_tex_store(const void *, int, int, float, float, float, float);
void __cimo_gpu_tex_storeu(const void *, int, int, unsigned, unsigned, unsigned, unsigned);
void __cimo_gpu_tex_storei(const void *, int, int, int, int, int, int);
int __cimo_gpu_tex_query(const void *, int, int);

/* the four channels (r, g, b, a) of a float texture filtered at (u, v) (0 to 1 across the texture) and level of
   detail lod (0 the full size; a compute shader has no derivatives to choose one), into out[0..3] */
#define gpu_sample(t, u, v, lod, out) __cimo_gpu_tex_sample(t, 0, u, v, lod, out)
#define gpu_sample_layer(t, layer, u, v, lod, out) __cimo_gpu_tex_sample_layer(t, layer, u, v, lod, out)
/* the texel at integer (x, y) of mip level `level`, unfiltered, into out[0..3]: float out for a float texture,
   unsigned for a gpu_utexture2d, int for a gpu_itexture2d. Outside the texture the result is not defined */
#define gpu_load(t, x, y, level, out) \
    _Generic((t), gpu_utexture2d: __cimo_gpu_tex_loadu, gpu_itexture2d: __cimo_gpu_tex_loadi, \
             default: __cimo_gpu_tex_load)(t, 0, x, y, level, out)
#define gpu_load_layer(t, layer, x, y, level, out) \
    _Generic((t), gpu_utexture2d_array: __cimo_gpu_tex_loadu_layer, gpu_itexture2d_array: __cimo_gpu_tex_loadi_layer, \
             default: __cimo_gpu_tex_load_layer)(t, layer, x, y, level, out)
/* a texel of a storage texture: float channels for a float format, unsigned or int for the integer ones (a
   one-channel format keeps r). Outside the texture the store may be dropped or land on another texel */
#define gpu_store(t, x, y, r, g, b, a) \
    _Generic((t), gpu_storage2d_r32uint: __cimo_gpu_tex_storeu, gpu_storage2d_rgba32uint: __cimo_gpu_tex_storeu, \
             gpu_storage2d_r32sint: __cimo_gpu_tex_storei, default: __cimo_gpu_tex_store)(t, x, y, r, g, b, a)
/* sizes: of mip level 0 in texels, the number of layers (1 but for an array) and of mip levels (1 for storage) */
#define gpu_texture_width(t) __cimo_gpu_tex_query(t, 0, 0)
#define gpu_texture_height(t) __cimo_gpu_tex_query(t, 1, 0)
#define gpu_texture_layers(t) __cimo_gpu_tex_query(t, 2, 0)
#define gpu_texture_levels(t) __cimo_gpu_tex_query(t, 3, 0)

#endif
