"""WebGPU devices: the WGSL cimo makes of GPU kernel C (cimo.gpu.wgsl), run natively through wgpu-py (`pip install
wgpu`) or in a browser tab under Pyodide. The API is cimo.gpu.cuda's, so the same host code reads the same:

    gpu = cimo.gpu.webgpu.device()            # natively; in Pyodide: device(device=js_gpu_device), or
                                              # gpu = await cimo.gpu.webgpu.device_async()
    k = gpu.compile(src)                      # or cimo.compile(src, device=gpu)
    a = gpu.array(buf)                        # a copy on the device
    k.f(a, n, grid=(n // 256,), block=(256,)) # doesn't wait
    a.to_host(buf)                            # in a browser tab without run_sync: await a.to_host_async(buf)

Textures (the gpu_texture2d parameters of <cimo/gpu.h> and the rest) take a DeviceTexture:

    t = gpu.texture(rgba)                     # an H x W x 4 uint8 array: rgba8unorm with its mip maps, linear filtering
    o = gpu.texture(width=w, height=h, format='rgba8unorm', storage=True)   # one a kernel writes (gpu_store)
    r = gpu.wrap_texture(gpu_texture)         # a GPUTexture made elsewhere (a render target)
    k.f(t, o, grid=..., block=...)
    o.to_host()                               # an H x W x 4 uint8 array (in a browser tab: await o.to_host_async())

Differences from CUDA: no dynamic shared memory (shared= must be 0); a buffer that a kernel stores through cannot
also be passed for another pointer parameter of the same launch; device memory is a whole number of 32-bit words and
starts zeroed. In Pyodide, a shader the browser rejects raises cimo.CompileError from compile() when
pyodide.ffi.can_run_sync() is true, and otherwise from the first awaited call after it (to_host_async, sync_async).
"""

import struct
import sys
import threading

_lock = threading.RLock()
_devices = {}
_BROWSER = sys.platform == 'emscripten'


class GpuError(RuntimeError):
    """No WebGPU (wgpu missing, no adapter) or a WebGPU call failed."""


class _Rejected(Exception):
    """The WebGPU implementation rejected a shader module or a pipeline: its message."""


def _round4(n):
    return max((n + 3) & -4, 4)


def _snake(name):
    out = []
    for c in name.replace('-', '_'):
        if c.isupper():
            out.append('_' + c.lower())
        else:
            out.append(c)
    return ''.join(out)


_LIMITS = ('max_compute_workgroup_size_x', 'max_compute_workgroup_size_y', 'max_compute_workgroup_size_z',
           'max_compute_invocations_per_workgroup', 'max_compute_workgroups_per_dimension',
           'max_compute_workgroup_storage_size', 'max_storage_buffer_binding_size', 'max_buffer_size',
           'max_storage_buffers_per_shader_stage', 'max_uniform_buffer_binding_size',
           'max_sampled_textures_per_shader_stage', 'max_samplers_per_shader_stage',
           'max_storage_textures_per_shader_stage', 'max_texture_dimension_2d', 'max_texture_array_layers')


# ---- the two WebGPU implementations, behind one small interface

class _Native:
    """wgpu-py: snake_case methods, dict descriptors; errors raise wgpu.GPUValidationError."""

    def __init__(self, dev, adapter=None):
        import wgpu
        self.w, self.d, self.q = wgpu, dev, dev.queue
        info = getattr(adapter, 'info', None) or getattr(dev, 'adapter_info', None) or {}
        self.name = '%s (%s)' % (info.get('device') or 'WebGPU device', info.get('backend_type', 'wgpu')) \
            if info else 'WebGPU device'
        self.limits = {_snake(k): v for k, v in dev.limits.items()}
        U = wgpu.BufferUsage
        self._usage = {'storage': U.STORAGE | U.COPY_SRC | U.COPY_DST, 'uniform': U.UNIFORM | U.COPY_DST}
        B = wgpu.BufferBindingType
        self._bind = {'uniform': B.uniform, 'p': B.read_only_storage, 'P': B.storage}

    def create_buffer(self, size, kind='storage'):
        return self.d.create_buffer(size=size, usage=self._usage[kind])

    def destroy(self, buf):
        buf.destroy()

    def write_buffer(self, buf, data, offset=0):
        self.q.write_buffer(buf, offset, data)

    def read_buffer(self, buf, size):
        return self.q.read_buffer(buf, 0, size)

    async def read_buffer_async(self, buf, size):
        return self.read_buffer(buf, size)

    def _checked(self, f, **kw):
        try:
            return f(**kw)
        except self.w.GPUValidationError as e:
            raise _Rejected(str(e).strip()) from None

    def create_shader_module(self, code, label=''):
        return self._checked(self.d.create_shader_module, code=code, label=label)

    def create_bind_group_layout(self, entries):
        """entries: [(binding, 'uniform' | 'p' | 'P' | ('texture', sample type, view dimension) | ('sampler', type) |
        ('storage', format, view dimension))]"""
        out = []
        for b, t in entries:
            e = {'binding': b, 'visibility': self.w.ShaderStage.COMPUTE}
            if isinstance(t, str):
                e['buffer'] = {'type': self._bind[t]}
            elif t[0] == 'texture':
                e['texture'] = {'sample_type': t[1], 'view_dimension': t[2], 'multisampled': False}
            elif t[0] == 'sampler':
                e['sampler'] = {'type': t[1]}
            else:
                e['storage_texture'] = {'access': 'write-only', 'format': t[1], 'view_dimension': t[2]}
            out.append(e)
        return self.d.create_bind_group_layout(entries=out)

    def create_pipeline_layout(self, bgl):
        return self.d.create_pipeline_layout(bind_group_layouts=[bgl])

    def create_compute_pipeline(self, layout, module, constants):
        return self._checked(self.d.create_compute_pipeline, layout=layout,
                             compute={'module': module, 'entry_point': 'main', 'constants': constants})

    def create_bind_group(self, bgl, entries):
        """entries: [(binding, buffer or (a texture view or a sampler,))]"""
        return self.d.create_bind_group(layout=bgl, entries=[
            {'binding': b, 'resource': buf[0] if isinstance(buf, tuple) else {'buffer': buf, 'offset': 0,
                                                                                'size': buf.size}}
            for b, buf in entries])

    # textures
    def create_texture(self, w, h, layers, levels, fmt, storage):
        U = self.w.TextureUsage
        usage = U.TEXTURE_BINDING | U.COPY_SRC | U.COPY_DST | (U.STORAGE_BINDING if storage else 0)
        return self.d.create_texture(size=(w, h, layers), mip_level_count=levels, format=fmt, usage=usage,
                                     dimension='2d')

    def texture_info(self, t):
        return {'format': str(t.format), 'width': t.width, 'height': t.height, 'layers': t.depth_or_array_layers,
                'levels': t.mip_level_count, 'dimension': str(t.dimension),
                'storage': bool(t.usage & self.w.TextureUsage.STORAGE_BINDING),
                'sampled': bool(t.usage & self.w.TextureUsage.TEXTURE_BINDING),
                'copy': bool(t.usage & self.w.TextureUsage.COPY_SRC)}

    def create_view(self, t, dim, aspect, levels):
        return t.create_view(dimension=dim, aspect=aspect, base_mip_level=0, mip_level_count=levels)

    def create_sampler(self, filt, mip, au, av):
        return self.d.create_sampler(mag_filter=filt, min_filter=filt, mipmap_filter=mip, address_mode_u=au,
                                     address_mode_v=av)

    def write_texture(self, t, level, data, w, h, layers, bpt):
        self.q.write_texture({'texture': t, 'mip_level': level, 'origin': (0, 0, 0)}, data,
                             {'offset': 0, 'bytes_per_row': w * bpt, 'rows_per_image': h}, (w, h, layers))

    def _copy_texture(self, enc, t, level, buf, bpr, w, h, layers, aspect):
        enc.copy_texture_to_buffer({'texture': t, 'mip_level': level, 'origin': (0, 0, 0), 'aspect': aspect},
                                   {'buffer': buf, 'offset': 0, 'bytes_per_row': bpr, 'rows_per_image': h},
                                   (w, h, layers))

    def read_texture(self, t, level, w, h, layers, bpt, aspect):
        """The texels of one level, rows padded to bpr bytes (a multiple of 256, as copies need): (bytes, bpr)."""
        bpr = (w * bpt + 255) & -256
        size = bpr * h * layers
        buf = self.create_buffer(size)
        try:
            enc = self.d.create_command_encoder()
            self._copy_texture(enc, t, level, buf, bpr, w, h, layers, aspect)
            self.q.submit([enc.finish()])
            return self.q.read_buffer(buf, 0, size), bpr
        finally:
            buf.destroy()

    async def read_texture_async(self, *a):
        return self.read_texture(*a)

    def dispatch(self, pipeline, bind_group, grid):
        enc = self.d.create_command_encoder()
        p = enc.begin_compute_pass()
        p.set_pipeline(pipeline)
        p.set_bind_group(0, bind_group)
        p.dispatch_workgroups(*grid)
        p.end()
        self.q.submit([enc.finish()])

    def sync(self):
        self.q.on_submitted_work_done_sync()

    async def sync_async(self):
        self.sync()

    def errors(self):
        return []

    async def errors_async(self):
        return []


class _Browser:
    """The browser's WebGPU through Pyodide's `js` module: camelCase methods, JS object descriptors, promises.
    Validation errors are caught in error scopes; their promises are kept and looked at later (errors())."""

    def __init__(self, dev, adapter=None):
        import js
        from pyodide.ffi import to_js
        self.js, self._to_js, self.d, self.q = js, to_js, dev, dev.queue
        info = getattr(dev, 'adapterInfo', None) or (getattr(adapter, 'info', None) if adapter is not None else None)
        desc = ' '.join(str(getattr(info, k, '') or '') for k in ('vendor', 'architecture', 'device')).strip() \
            if info is not None else ''
        self.name = desc or 'WebGPU device (browser)'
        lim = dev.limits
        self.limits = {}
        for k in _LIMITS:
            camel = k.split('_')[0] + ''.join(w.title() for w in k.split('_')[1:])
            v = getattr(lim, camel.replace('2d', '2D'), None)
            if v is not None:
                self.limits[k] = int(v)
        U = js.GPUBufferUsage
        self._usage = {'storage': U.STORAGE | U.COPY_SRC | U.COPY_DST, 'uniform': U.UNIFORM | U.COPY_DST,
                       'read': U.MAP_READ | U.COPY_DST}
        self._bind = {'uniform': 'uniform', 'p': 'read-only-storage', 'P': 'storage'}
        self._pending = []  # (what, the WGSL or '', promise of a GPUError or null)

    def _o(self, d):
        return self._to_js(d, dict_converter=self.js.Object.fromEntries)

    def create_buffer(self, size, kind='storage'):
        return self.d.createBuffer(self._o({'size': size, 'usage': self._usage[kind]}))

    def destroy(self, buf):
        buf.destroy()

    def write_buffer(self, buf, data, offset=0):
        self.q.writeBuffer(buf, offset, self._to_js(memoryview(data).cast('B')))

    async def read_buffer_async(self, buf, size):
        js = self.js
        staging = self.create_buffer(size, 'read')
        try:
            enc = self.d.createCommandEncoder()
            enc.copyBufferToBuffer(buf, 0, staging, 0, size)
            self.q.submit(self._to_js([enc.finish()]))
            await staging.mapAsync(js.GPUMapMode.READ)
            data = js.Uint8Array.new(staging.getMappedRange()).to_bytes()
            staging.unmap()
        finally:
            staging.destroy()
        await self._raise_pending()
        return data

    def read_buffer(self, buf, size):
        return _run_sync(self.read_buffer_async(buf, size))

    def _scoped(self, what, code, make):
        self.d.pushErrorScope('validation')
        try:
            obj = make()
        finally:
            self._pending.append((what, code, self.d.popErrorScope()))
        return obj

    def create_shader_module(self, code, label=''):
        return self._scoped(label, code, lambda: self.d.createShaderModule(self._o({'code': code, 'label': label})))

    def create_bind_group_layout(self, entries):
        out = []
        for b, t in entries:
            e = {'binding': b, 'visibility': self.js.GPUShaderStage.COMPUTE}
            if isinstance(t, str):
                e['buffer'] = {'type': self._bind[t]}
            elif t[0] == 'texture':
                e['texture'] = {'sampleType': t[1], 'viewDimension': t[2], 'multisampled': False}
            elif t[0] == 'sampler':
                e['sampler'] = {'type': t[1]}
            else:
                e['storageTexture'] = {'access': 'write-only', 'format': t[1], 'viewDimension': t[2]}
            out.append(e)
        return self.d.createBindGroupLayout(self._o({'entries': out}))

    def create_pipeline_layout(self, bgl):
        return self.d.createPipelineLayout(self._o({'bindGroupLayouts': [bgl]}))

    def create_compute_pipeline(self, layout, module, constants):
        desc = self._o({'layout': layout, 'compute': {'module': module, 'entryPoint': 'main', 'constants': constants}})
        return self._scoped('pipeline', '', lambda: self.d.createComputePipeline(desc))

    def create_bind_group(self, bgl, entries):
        return self.d.createBindGroup(self._o({'layout': bgl, 'entries': [
            {'binding': b, 'resource': buf[0] if isinstance(buf, tuple) else {'buffer': buf, 'offset': 0,
                                                                                'size': buf.size}}
            for b, buf in entries]}))

    # textures
    def create_texture(self, w, h, layers, levels, fmt, storage):
        U = self.js.GPUTextureUsage
        usage = U.TEXTURE_BINDING | U.COPY_SRC | U.COPY_DST | (U.STORAGE_BINDING if storage else 0)
        return self.d.createTexture(self._o({'size': [w, h, layers], 'mipLevelCount': levels, 'format': fmt,
                                             'usage': usage, 'dimension': '2d'}))

    def texture_info(self, t):
        U = self.js.GPUTextureUsage
        return {'format': str(t.format), 'width': int(t.width), 'height': int(t.height),
                'layers': int(t.depthOrArrayLayers), 'levels': int(t.mipLevelCount), 'dimension': str(t.dimension),
                'storage': bool(t.usage & U.STORAGE_BINDING), 'sampled': bool(t.usage & U.TEXTURE_BINDING),
                'copy': bool(t.usage & U.COPY_SRC)}

    def create_view(self, t, dim, aspect, levels):
        return t.createView(self._o({'dimension': dim, 'aspect': aspect, 'baseMipLevel': 0, 'mipLevelCount': levels}))

    def create_sampler(self, filt, mip, au, av):
        return self.d.createSampler(self._o({'magFilter': filt, 'minFilter': filt, 'mipmapFilter': mip,
                                             'addressModeU': au, 'addressModeV': av}))

    def write_texture(self, t, level, data, w, h, layers, bpt):
        self.q.writeTexture(self._o({'texture': t, 'mipLevel': level, 'origin': [0, 0, 0]}),
                            self._to_js(memoryview(data).cast('B')),
                            self._o({'offset': 0, 'bytesPerRow': w * bpt, 'rowsPerImage': h}),
                            self._to_js([w, h, layers]))

    async def read_texture_async(self, t, level, w, h, layers, bpt, aspect):
        js = self.js
        bpr = (w * bpt + 255) & -256
        size = bpr * h * layers
        staging = self.create_buffer(size, 'read')
        try:
            enc = self.d.createCommandEncoder()
            enc.copyTextureToBuffer(self._o({'texture': t, 'mipLevel': level, 'origin': [0, 0, 0], 'aspect': aspect}),
                                    self._o({'buffer': staging, 'offset': 0, 'bytesPerRow': bpr, 'rowsPerImage': h}),
                                    self._to_js([w, h, layers]))
            self.q.submit(self._to_js([enc.finish()]))
            await staging.mapAsync(js.GPUMapMode.READ)
            data = js.Uint8Array.new(staging.getMappedRange()).to_bytes()
            staging.unmap()
        finally:
            staging.destroy()
        await self._raise_pending()
        return data, bpr

    def read_texture(self, *a):
        return _run_sync(self.read_texture_async(*a))

    def dispatch(self, pipeline, bind_group, grid):
        enc = self.d.createCommandEncoder()
        p = enc.beginComputePass()
        p.setPipeline(pipeline)
        p.setBindGroup(0, bind_group)
        p.dispatchWorkgroups(*grid)
        p.end()
        self.q.submit(self._to_js([enc.finish()]))

    async def sync_async(self):
        await self.q.onSubmittedWorkDone()
        await self._raise_pending()

    def sync(self):
        _run_sync(self.sync_async())

    async def errors_async(self):
        """The validation errors caught so far, as [(what, message, WGSL)]; forgets them."""
        pending, self._pending = self._pending, []
        out = []
        for what, code, promise in pending:
            err = await promise
            if err is not None:
                out.append((what, str(err.message), code))
        return out

    def errors(self):
        from pyodide.ffi import can_run_sync
        if not self._pending or not can_run_sync():
            return []  # left for the next await
        return _run_sync(self.errors_async())

    async def _raise_pending(self):
        errs = await self.errors_async() if self._pending else []
        if errs:
            _raise_rejected(*errs[0])


def _run_sync(coro):
    from pyodide.ffi import can_run_sync, run_sync
    if not can_run_sync():
        coro.close()
        raise GpuError('cimo.gpu.webgpu: this Pyodide cannot wait for the GPU synchronously here (no JSPI): '
                       'await a.to_host_async() or gpu.sync_async() instead')
    return run_sync(coro)


def _raise_rejected(what, msg, code):
    from ..driver import CompileError
    text = '\n\n' + code if code and len(code) <= 8000 else ''
    raise CompileError('the WebGPU implementation rejected the WGSL%s:\n%s%s'
                       % (' of kernel ' + what if what and what != 'pipeline' else ' (creating the pipeline)'
                          if what == 'pipeline' else '', msg, text))


# ---- devices

def _wgpu():
    try:
        import wgpu
    except ImportError:
        raise GpuError('cimo.gpu.webgpu needs the wgpu package natively: pip install wgpu') from None
    return wgpu


def device(power_preference='high-performance', device=None):
    """A WebGPU device. Natively, the adapter wgpu finds for power_preference ('high-performance' or 'low-power'),
    one per preference; or device: a wgpu GPUDevice of your own. In Pyodide, device is required: a JS GPUDevice from
    the page (requesting one is asynchronous: or `await device_async()`)."""
    if device is not None:
        with _lock:
            d = _devices.get(id(device))
            if d is None or d._a.d is not device:
                d = _devices[id(device)] = Device((_Browser if _BROWSER else _Native)(device))
            return d
    if _BROWSER:
        raise GpuError('cimo.gpu.webgpu: in Pyodide, pass device= a GPUDevice from the page, or use '
                       '`await cimo.gpu.webgpu.device_async()`')
    wgpu = _wgpu()
    with _lock:
        d = _devices.get(power_preference)
        if d is None:
            try:
                ad = wgpu.gpu.request_adapter_sync(power_preference=power_preference)
                if ad is None:
                    raise GpuError('cimo.gpu.webgpu: no WebGPU adapter found')
                native = ad.request_device_sync()
            except GpuError:
                raise
            except (RuntimeError, wgpu.GPUError) as e:
                raise GpuError('cimo.gpu.webgpu: cannot open a WebGPU device: %s' % e) from e
            d = _devices[power_preference] = Device(_Native(native, ad))
        return d


async def device_async(power_preference='high-performance'):
    """A WebGPU device, awaited: in Pyodide, through navigator.gpu; natively the same as device()."""
    if not _BROWSER:
        return device(power_preference)
    import js
    from pyodide.ffi import to_js
    gpu = getattr(js.navigator, 'gpu', None)
    if gpu is None:
        raise GpuError('cimo.gpu.webgpu: this browser has no WebGPU (navigator.gpu)')
    ad = await gpu.requestAdapter(to_js({'powerPreference': power_preference}, dict_converter=js.Object.fromEntries))
    if ad is None:
        raise GpuError('cimo.gpu.webgpu: no WebGPU adapter found')
    dev = await ad.requestDevice()
    d = Device(_Browser(dev, ad))
    with _lock:
        _devices[id(dev)] = d
    return d


class Device:
    """One WebGPU device. compile() makes modules of kernels for it; array() keeps data on it. limits: the
    WebGPU limits a launch is checked against (snake_case names)."""

    def __init__(self, adapter):
        self._a = adapter
        self.name = adapter.name
        self.limits = dict(adapter.limits)
        self._modules = {}

    def __repr__(self):
        return '<cimo.gpu.webgpu.Device: %s>' % self.name

    @property
    def gpu_device(self):
        """The native wgpu or browser GPUDevice, for sharing resources with other WebGPU code."""
        return self._a.d

    # ---- compiling

    def wgsl(self, src, include_dirs=(), defines=(), filename='<string>', passes=None):
        """The WGSL texts cimo makes of src: {kernel: text}."""
        from . import wgsl
        return wgsl(src, include_dirs, defines, filename, passes)

    def compile(self, src, include_dirs=(), defines=(), filename='<string>', passes=None, cache=True):
        """GPU kernel C to a module on this device: its __gpu_kernel functions are attributes. A shader the WebGPU
        implementation rejects raises cimo.CompileError with its message (in Pyodide, see the module's doc)."""
        from . import _wgsl, _cache_key
        from ..driver import _fma, _wrapv
        key = _cache_key(src, include_dirs, defines, filename, passes, _fma.get(), _wrapv.get())
        m = self._modules.get(key) if cache else None
        if m is not None:
            return m
        import time
        t0 = time.perf_counter()
        texts, sigs = _wgsl(src, tuple(include_dirs), tuple(defines), filename, passes)
        t1 = time.perf_counter()
        m = GpuModule(self, texts, sigs)
        m.compile_time = t1 - t0
        if cache:
            self._modules[key] = m
        return m

    # ---- memory

    def array(self, a=None, nbytes=None, shape=None, typestr=None):
        """Device memory: a copy of the host buffer a (anything with the buffer protocol, numpy arrays too), or
        nbytes of it, zeroed. shape and typestr (numpy's '<f4', ...) describe it; from a buffer they are its own."""
        mv = None
        if a is not None:
            mv = _bytes_of(a)
            if nbytes is None:
                nbytes = mv.nbytes
            if shape is None:
                ai = getattr(a, '__array_interface__', None)
                if ai is not None:
                    shape, typestr = tuple(ai['shape']), ai['typestr']
                else:
                    m0 = memoryview(a)
                    shape, typestr = tuple(m0.shape), _typestr(m0.format, m0.itemsize)
        if nbytes is None:
            raise ValueError('cimo.gpu.webgpu: array() needs a host buffer or nbytes')
        if nbytes < 0 or (mv is not None and nbytes < mv.nbytes):
            raise ValueError('cimo.gpu.webgpu: invalid buffer size for array: %d' % nbytes)
        buf = self._a.create_buffer(_round4(nbytes))
        d = DeviceArray(self, buf, nbytes, shape or (nbytes,), typestr or '|u1')
        if mv is not None and nbytes:
            d.from_host(mv)
        return d

    def empty(self, nbytes):
        """nbytes of device memory (WebGPU zeroes new buffers)."""
        return self.array(nbytes=nbytes)

    def zeros(self, nbytes):
        return self.array(nbytes=nbytes)

    # ---- textures

    def texture(self, a=None, format=None, width=None, height=None, layers=None, mips=None, storage=False,
                filter=None, mipmap_filter=None, address='clamp', array=None):
        """A texture: a copy of the numpy array a, H x W x C (C channels: 1, 2 or 4; H x W for one), or N x H x W x C
        for an array of N layers (also array=True with N x H x W, one channel); or width x height (and layers) of
        zeros. format: a WebGPU format (TEXTURE_FORMATS); by default the array's: uint8 r8unorm, rg8unorm or
        rgba8unorm, float32 r32float.. rgba32float, float16 r16float.., uint32 r32uint.., int32 r32sint..; float data
        goes into a normalized or float format converted (unorm 0..1, snorm -1..1; an srgb format takes the encoded
        values). mips: True for every level down to 1 x 1, made on the CPU by averaging 2 x 2 texels (in linear
        light for srgb; integer formats take one of the four), an int for that many, False for one; True by default
        for a float texture from an array. storage=True: a kernel can write it (gpu_storage2d_FORMAT; then mips is
        1). The sampler that goes with it when a kernel samples it: filter 'linear' (the default when the format can
        be filtered) or 'nearest', mipmap_filter (filter's by default), address 'clamp', 'repeat' or 'mirror', or a
        pair (u, v)."""
        format, width, height, layers, nlev, array, levels = texture_spec(a, format, width, height, layers, mips,
                                                                           storage, array, self.limits)
        tex = self._a.create_texture(width, height, layers, nlev, format, storage)
        t = DeviceTexture(self, tex, format, width, height, layers, nlev, array, storage, True,
                          sampler_options(format, filter, mipmap_filter, address))
        for lv, data in enumerate(levels or ()):
            t.from_host(data, lv)
        return t

    def wrap_texture(self, texture, filter=None, mipmap_filter=None, address='clamp', array=None):
        """A GPUTexture made elsewhere (a render target, say: natively a wgpu one, in a browser tab a JS one) as a
        texture argument, with the sampler described as in texture(). It must have been made with TEXTURE_BINDING
        usage (to be sampled or loaded) or STORAGE_BINDING (to be written); to_host() needs COPY_SRC. free() only
        forgets it."""
        info = self._a.texture_info(texture)
        fmt = info['format']
        if info['dimension'] != '2d':
            raise ValueError('cimo.gpu.webgpu: a %s texture: kernels take 2D textures and 2D arrays'
                             % info['dimension'])
        _format(fmt)
        return DeviceTexture(self, texture, fmt, info['width'], info['height'], info['layers'], info['levels'],
                             info['layers'] > 1 if array is None else bool(array), info['storage'], False,
                             sampler_options(fmt, filter, mipmap_filter, address), info)

    def sync(self):
        """Wait for every launch and copy on this device so far (in Pyodide, needs run_sync: else sync_async())."""
        self._a.sync()

    async def sync_async(self):
        await self._a.sync_async()


_FMT = {'b': '|i1', 'B': '|u1', 'h': '<i2', 'H': '<u2', 'i': '<i4', 'I': '<u4', 'l': '<i8', 'L': '<u8', 'q': '<i8',
        'Q': '<u8', 'e': '<f2', 'f': '<f4', 'd': '<f8', 'c': '|u1', '?': '|b1'}


def _typestr(fmt, itemsize):
    return _FMT.get(fmt.lstrip('@=<'), '|V%d' % itemsize)


def _bytes_of(buf):
    mv = memoryview(buf)
    if not mv.contiguous:
        raise ValueError('cimo.gpu.webgpu: a host buffer must be contiguous')
    return mv.cast('B') if mv.ndim != 1 or mv.format != 'B' else mv


# ---- textures

# format -> (channel type 'f' 'u' 'i', channels, numpy type of a channel or None (not copied), filterable, depth)
TEXTURE_FORMATS = {
    'r8unorm': ('f', 1, 'u1', True, False), 'rg8unorm': ('f', 2, 'u1', True, False),
    'rgba8unorm': ('f', 4, 'u1', True, False), 'rgba8unorm-srgb': ('f', 4, 'u1', True, False),
    'bgra8unorm': ('f', 4, 'u1', True, False), 'bgra8unorm-srgb': ('f', 4, 'u1', True, False),
    'r8snorm': ('f', 1, 'i1', True, False), 'rg8snorm': ('f', 2, 'i1', True, False),
    'rgba8snorm': ('f', 4, 'i1', True, False),
    'r16float': ('f', 1, 'f2', True, False), 'rg16float': ('f', 2, 'f2', True, False),
    'rgba16float': ('f', 4, 'f2', True, False),
    'r32float': ('f', 1, 'f4', False, False), 'rg32float': ('f', 2, 'f4', False, False),
    'rgba32float': ('f', 4, 'f4', False, False),
    'r8uint': ('u', 1, 'u1', False, False), 'rg8uint': ('u', 2, 'u1', False, False),
    'rgba8uint': ('u', 4, 'u1', False, False), 'r16uint': ('u', 1, 'u2', False, False),
    'rg16uint': ('u', 2, 'u2', False, False), 'rgba16uint': ('u', 4, 'u2', False, False),
    'r32uint': ('u', 1, 'u4', False, False), 'rg32uint': ('u', 2, 'u4', False, False),
    'rgba32uint': ('u', 4, 'u4', False, False),
    'r8sint': ('i', 1, 'i1', False, False), 'rgba8sint': ('i', 4, 'i1', False, False),
    'r16sint': ('i', 1, 'i2', False, False), 'rgba16sint': ('i', 4, 'i2', False, False),
    'r32sint': ('i', 1, 'i4', False, False), 'rg32sint': ('i', 2, 'i4', False, False),
    'rgba32sint': ('i', 4, 'i4', False, False),
    'depth32float': ('f', 1, 'f4', False, True), 'depth16unorm': ('f', 1, 'u2', False, True),
    'depth24plus': ('f', 1, None, False, True), 'depth24plus-stencil8': ('f', 1, None, False, True),
    'depth32float-stencil8': ('f', 1, None, False, True),
}
# what gpu_storage2d_FORMAT can be (cimo.gpu.backend.wgsl.emit.STORAGE)
STORAGE_FORMATS = _STORAGE = ('rgba8unorm', 'rgba8snorm', 'rgba16float', 'r32float', 'rgba32float', 'r32uint',
                              'rgba32uint', 'r32sint')
_ADDRESS = {'clamp': 'clamp-to-edge', 'repeat': 'repeat', 'mirror': 'mirror-repeat'}


def _numpy():
    try:
        import numpy
    except ImportError:
        raise GpuError('cimo.gpu.webgpu: textures need numpy') from None
    return numpy


def _format(fmt):
    fi = TEXTURE_FORMATS.get(fmt)
    if fi is None:
        raise ValueError('cimo.gpu.webgpu: %r is not a texture format kernels take (TEXTURE_FORMATS: compressed '
                         'formats are not)' % (fmt,))
    return fi


def _default_format(dt, c):
    if c not in (1, 2, 4):
        raise ValueError('cimo.gpu.webgpu: %d channels: a texture has 1, 2 or 4 (WebGPU has no 3-channel format: '
                         'add an alpha channel)' % c)
    name = {('u', 1): '8unorm', ('f', 4): '32float', ('f', 2): '16float', ('u', 4): '32uint',
            ('i', 4): '32sint'}.get((dt.kind, dt.itemsize))
    if name is None:
        raise TypeError('cimo.gpu.webgpu: a %s array: a texture is made from uint8, float32, float16, uint32 or '
                        'int32 (or name the format)' % dt)
    return ('r', 'rg', None, 'rgba')[c - 1] + name


def sampler_options(fmt, filt, mip, address):
    """(min and mag filter, mipmap filter, address mode u, v) as WebGPU names them, checked against the format."""
    fi = _format(fmt)
    can = fi[0] == 'f' and fi[3]
    if filt is None:
        filt = 'linear' if can else 'nearest'
    if mip is None:
        mip = filt
    for v, what in ((filt, 'filter'), (mip, 'mipmap_filter')):
        if v not in ('linear', 'nearest'):
            raise ValueError("cimo.gpu.webgpu: %s=%r: 'linear' or 'nearest'" % (what, v))
        if v == 'linear' and not can:
            raise ValueError("cimo.gpu.webgpu: a %s texture cannot be filtered (WebGPU filters only the float "
                             "formats of 8 and 16 bits): %s='nearest'%s"
                             % (fmt, what, ", or format='rgba16float' (converted for you)" if fmt.endswith('32float')
                                else ''))
    au, av = (address, address) if isinstance(address, str) else tuple(address)
    try:
        au, av = _ADDRESS[au], _ADDRESS[av]
    except KeyError:
        raise ValueError("cimo.gpu.webgpu: address=%r: 'clamp', 'repeat' or 'mirror', or a pair" % (address,)) \
            from None
    return filt, mip, au, av


def _srgb_decode(x):
    """sRGB to linear light: r, g and b (alpha is linear already)."""
    np = _numpy()
    y = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    y[..., 3] = x[..., 3]
    return y


def _srgb_encode(x):
    np = _numpy()
    x = np.clip(x, 0.0, 1.0)
    y = np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1 / 2.4) - 0.055)
    y[..., 3] = x[..., 3]
    return y


def texel_values(level, fmt):
    """The texels of a level (N x H x W x C in the format's channel type) as a kernel reads them: float32 for a float
    format (normalized; sRGB decoded to linear light but alpha), uint32 or int32 for an integer one."""
    np = _numpy()
    ct, c, dt = _format(fmt)[:3]
    a = np.asarray(level)
    if ct == 'u':
        return a.astype(np.uint32)
    if ct == 'i':
        return a.astype(np.int32)
    if dt == 'u1':
        x = a.astype(np.float64) / 255.0
        if fmt.startswith('bgra'):  # in memory b, g, r, a
            x = x[..., [2, 1, 0, 3]]
        return (_srgb_decode(x) if fmt.endswith('srgb') else x).astype(np.float32)
    if dt == 'i1':
        return np.maximum(a.astype(np.float32) / 127.0, -1.0).astype(np.float32)
    if dt == 'u2':
        return (a.astype(np.float64) / 65535.0).astype(np.float32)
    return a.astype(np.float32)


def encode_texels(x, fmt):
    """Float values (as a kernel reads them) to the format's channel type, rounded: texel_values() undone."""
    np = _numpy()
    dt = _format(fmt)[2]
    if dt == 'u1':
        if fmt.endswith('srgb'):
            x = _srgb_encode(x)
        if fmt.startswith('bgra'):
            x = x[..., [2, 1, 0, 3]]
        return np.round(np.clip(x, 0.0, 1.0) * 255.0).astype(np.uint8)
    if dt == 'i1':
        return np.round(np.clip(x, -1.0, 1.0) * 127.0).astype(np.int8)
    if dt == 'u2':
        return np.round(np.clip(x, 0.0, 1.0) * 65535.0).astype(np.uint16)
    return np.asarray(x).astype(dt)


def convert_texels(a, fmt):
    """Convert a numpy array to contiguous host data for fmt, as used by texture uploads.
    An already contiguous array of the target dtype can be returned unchanged."""
    np = _numpy()
    ct, c, dt = _format(fmt)[:3]
    if dt is None:
        raise ValueError('cimo.gpu.webgpu: a %s texture cannot be written from the host' % fmt)
    want = np.dtype(dt)
    if a.dtype == want:
        return np.ascontiguousarray(a)
    if ct == 'f' and a.dtype.kind == 'f':
        if want.kind == 'f':
            return np.ascontiguousarray(a.astype(want))
        return np.ascontiguousarray(encode_texels(a.astype(np.float64), fmt))
    if ct != 'f' and a.dtype.kind in 'ui' and np.can_cast(a.dtype, want):
        return np.ascontiguousarray(a.astype(want))
    raise TypeError('cimo.gpu.webgpu: a %s array for a %s texture: give %s%s' % (
        a.dtype, fmt, want, ' (or floats, converted)' if ct == 'f' else ''))


def texture_levels(level0, fmt, n):
    """The n mip levels from level 0 (N x H x W x C in the format's channel type), each N x H' x W' x C: a level is
    floor(half) the size of the one before (at least 1), its texels the mean of 2 x 2 (in linear light for sRGB;
    integer formats take the first of the four)."""
    np = _numpy()
    ct = _format(fmt)[0]
    out = [np.ascontiguousarray(level0)]
    for _ in range(1, n):
        p = out[-1]
        h, w = p.shape[1:3]
        h2, w2 = max(1, h // 2), max(1, w // 2)
        if ct != 'f':
            out.append(np.ascontiguousarray(p[:, :2 * h2:2, :2 * w2:2] if h > 1 and w > 1 else
                                            p[:, :2 * h2:2] if h > 1 else p[:, :, :2 * w2:2]))
            continue
        x = texel_values(p, fmt).astype(np.float64)
        if h > 1:
            x = (x[:, 0:2 * h2:2] + x[:, 1:2 * h2:2]) * 0.5
        if w > 1:
            x = (x[:, :, 0:2 * w2:2] + x[:, :, 1:2 * w2:2]) * 0.5
        out.append(np.ascontiguousarray(encode_texels(x, fmt)))
    return out


def texture_spec(a=None, format=None, width=None, height=None, layers=None, mips=None, storage=False, array=None,
                 limits=None):
    """What Device.texture() makes of its arguments, checked (limits: the device's): (format, width, height, layers,
    number of mip levels, array, the levels' texels (each N x H x W x C in the format's channel type) or None)."""
    limits = limits or {}
    np = _numpy()
    levels0 = None
    if a is not None:
        a = np.asarray(a)
        if array is None:
            array = a.ndim == 4
        nd = a.ndim - (1 if array else 0)
        if nd == 2:
            a = a[..., None]
        elif nd != 3:
            raise ValueError('cimo.gpu.webgpu: texture() takes H x W x C (or N x H x W x C for an array), not an '
                             'array of shape %r' % (a.shape,))
        if not array:
            a = a[None]
        n, h, w, c = a.shape
        if format is None:
            format = _default_format(a.dtype, c)
        if layers is not None and layers != n:
            raise ValueError('cimo.gpu.webgpu: layers=%d, and the array has %d' % (layers, n))
        layers = n
        width, height = w, h
        levels0 = convert_texels(a, format)
    else:
        if width is None or height is None or format is None:
            raise ValueError('cimo.gpu.webgpu: texture() takes an array, or width=, height= and format=')
        layers = 1 if layers is None else int(layers)
        array = layers > 1 if array is None else array
    fi = _format(format)
    if a is not None and levels0.shape[3] != fi[1]:
        raise ValueError('cimo.gpu.webgpu: %d channels for a %s texture, which has %d'
                         % (levels0.shape[3], format, fi[1]))
    width, height = int(width), int(height)
    most = limits.get('max_texture_dimension_2d', 8192)
    if not (1 <= width <= most and 1 <= height <= most):
        raise ValueError('cimo.gpu.webgpu: a %d x %d texture: this device makes them 1 to %d texels a side'
                         % (width, height, most))
    most = limits.get('max_texture_array_layers', 256)
    if not 1 <= layers <= most:
        raise ValueError('cimo.gpu.webgpu: %d layers: this device makes arrays of 1 to %d' % (layers, most))
    full = max(width, height).bit_length()
    if storage:
        if format not in _STORAGE:
            raise ValueError('cimo.gpu.webgpu: a storage texture is one of %s, not %s'
                             % (', '.join(_STORAGE), format))
        if mips not in (None, False, 1):
            raise ValueError('cimo.gpu.webgpu: a storage texture has one mip level')
        nlev = 1
    elif mips is None:
        nlev = full if a is not None and fi[0] == 'f' else 1
    elif mips is True:
        nlev = full
    elif mips is False:
        nlev = 1
    else:
        nlev = int(mips)
        if not 1 <= nlev <= full:
            raise ValueError('cimo.gpu.webgpu: mips=%d: a %d x %d texture has 1 to %d levels'
                             % (nlev, width, height, full))
    if fi[4] and a is not None:
        raise ValueError('cimo.gpu.webgpu: a depth texture is not made from an array: wrap one (wrap_texture())')
    return format, width, height, layers, nlev, bool(array), \
        None if levels0 is None else texture_levels(levels0, format, nlev)


class DeviceTexture:
    """A texture on a WebGPU device (Device.texture, Device.wrap_texture): texture is its GPUTexture; format,
    width, height, layers, levels (mip levels) and array (made as an array of layers) describe it; storage: a
    kernel can write it. Its sampler is made when a kernel first samples it."""

    def __init__(self, device, texture, format, width, height, layers, levels, array, storage, owned, sampler,
                 info=None):
        self.device, self.texture, self.format = device, texture, format
        self.width, self.height, self.layers, self.levels = width, height, layers, levels
        self.array, self.storage, self._owned, self._sopts = array, storage, owned, sampler
        self._info = info or {'sampled': True, 'copy': True}
        self._views = {}
        self._sampler = None

    @property
    def shape(self):
        """Of level 0 as to_host() gives it: ([layers,] height, width[, channels])"""
        c = _format(self.format)[1]
        return ((self.layers,) if self.array else ()) + (self.height, self.width) + ((c,) if c > 1 else ())

    def _tex(self):
        if self.texture is None:
            raise ValueError('cimo.gpu.webgpu: a freed DeviceTexture')
        return self.texture

    def _aspect(self):
        return 'depth-only' if _format(self.format)[4] else 'all'

    def _view(self, dim, levels):
        v = self._views.get((dim, levels))
        if v is None:
            v = self._views[(dim, levels)] = self.device._a.create_view(self._tex(), dim, self._aspect(), levels)
        return v

    def _sampler_obj(self):
        if self._sampler is None:
            self._sampler = self.device._a.create_sampler(*self._sopts)
        return self._sampler

    def from_host(self, a, level=0):
        """Copy a host array (the shape and channel type of the level: see shape, texture_levels) into one level."""
        np = _numpy()
        fi = _format(self.format)
        a = convert_texels(np.asarray(a).reshape(self.layers, max(1, self.height >> level), max(1, self.width >> level),
                                           fi[1]), self.format)
        n, h, w, c = a.shape
        self.device._a.write_texture(self._tex(), level, memoryview(a).cast('B'), w, h, n, c * a.itemsize)

    def _read(self, level):
        fi = _format(self.format)
        if fi[2] is None:
            raise ValueError('cimo.gpu.webgpu: a %s texture cannot be read back' % self.format)
        if not self._info.get('copy', True):
            raise ValueError('cimo.gpu.webgpu: this texture was made without COPY_SRC usage: it cannot be read back')
        if not 0 <= level < self.levels:
            raise ValueError('cimo.gpu.webgpu: level %d of a texture of %d' % (level, self.levels))
        np = _numpy()
        w, h = max(1, self.width >> level), max(1, self.height >> level)
        return (self._tex(), level, w, h, self.layers, fi[1] * np.dtype(fi[2]).itemsize, self._aspect())

    def _unpad(self, got, a):
        np = _numpy()
        data, bpr = got
        fi = _format(self.format)
        t, level, w, h, n, bpt, _ = a
        rows = np.frombuffer(bytes(memoryview(data).cast('B')), np.uint8).reshape(n, h, bpr)[:, :, :w * bpt]
        out = np.ascontiguousarray(rows).view(fi[2]).reshape(n, h, w, fi[1])
        if fi[1] == 1:
            out = out[..., 0]
        return out if self.array else out[0]

    def to_host(self, level=0):
        """The texels of one level as a numpy array: ([layers,] height, width[, channels]) in the format's
        channel type, after the device's work before it. In Pyodide this needs run_sync: else to_host_async()."""
        a = self._read(level)
        return self._unpad(self.device._a.read_texture(*a), a)

    async def to_host_async(self, level=0):
        a = self._read(level)
        return self._unpad(await self.device._a.read_texture_async(*a), a)

    def free(self):
        if self.texture is not None and self._owned:
            try:
                self.device._a.destroy(self.texture)
            except Exception:
                pass
        self.texture, self._views, self._sampler = None, {}, None

    def _binding(self, kind, kname, i):
        """(layout entries, resources) for a kernel parameter of this kind (the signature's)."""
        fi = _format(self.format)
        if kind[0] == 'storage':
            if not self.storage:
                raise TypeError('%s(): argument %d is written by the kernel: a texture made with storage=True, not '
                                'a sampled one' % (kname, i + 1))
            if self.format != kind[1]:
                raise TypeError('%s(): argument %d is a %s storage texture, not %s' % (kname, i + 1, kind[1],
                                                                                         self.format))
            if self.layers != 1:
                raise TypeError('%s(): argument %d is a 2D storage texture, not an array of %d layers'
                                % (kname, i + 1, self.layers))
            return [('storage', kind[1], '2d')], [(self._view('2d', 1),)]
        if not self._info.get('sampled', True):
            raise TypeError('%s(): argument %d is read by the kernel: this texture was made without TEXTURE_BINDING '
                            'usage' % (kname, i + 1))
        ct, dim, sampled = kind[1], kind[2], kind[3]
        names = {'f': 'floats', 'u': 'unsigned integers', 'i': 'signed integers'}
        if fi[0] != ct:
            raise TypeError('%s(): argument %d is a texture of %s (gpu_%stexture2d%s), not a %s one'
                            % (kname, i + 1, names[ct], {'f': '', 'u': 'u', 'i': 'i'}[ct],
                               '_array' if dim == '2d_array' else '', self.format))
        if dim == '2d' and self.layers != 1:
            raise TypeError('%s(): argument %d is a 2D texture (gpu_*texture2d), not an array of %d layers: '
                            'the parameter is gpu_*texture2d_array' % (kname, i + 1, self.layers))
        st = {'u': 'uint', 'i': 'sint'}.get(ct) or ('float' if sampled and fi[3] else 'unfilterable-float')
        view = self._view('2d' if dim == '2d' else '2d-array', self.levels)
        if not sampled:
            return [('texture', st, _view_dim(dim))], [(view,)]
        return ([('texture', st, _view_dim(dim)), ('sampler', 'filtering' if st == 'float' else 'non-filtering')],
                [(view,), (self._sampler_obj(),)])

    def __repr__(self):
        return '<cimo.gpu.webgpu.DeviceTexture %s %dx%d%s%s%s>' % (
            self.format, self.width, self.height, ' x %d layers' % self.layers if self.array else '',
            ', %d levels' % self.levels if self.levels > 1 else '', ', freed' if self.texture is None else '')


def _view_dim(dim):
    return '2d-array' if dim == '2d_array' else '2d'


class DeviceArray:
    """Memory on a WebGPU device: buffer is its GPUBuffer (a whole number of 32-bit words, at least nbytes)."""

    def __init__(self, device, buffer, nbytes, shape, typestr):
        self.device, self.buffer, self.nbytes, self.shape, self.typestr = device, buffer, nbytes, tuple(shape), typestr

    def _buf(self):
        if self.buffer is None:
            raise ValueError('cimo.gpu.webgpu: a freed DeviceArray')
        return self.buffer

    def from_host(self, buf):
        """Copy a host buffer of at most nbytes in (after the device's work queued before it)."""
        mv = _bytes_of(buf)
        if mv.nbytes > self.nbytes:
            raise ValueError('cimo.gpu.webgpu: %d bytes into a %d-byte device array' % (mv.nbytes, self.nbytes))
        if not mv.nbytes:
            return
        a, n = self.device._a, mv.nbytes
        if n % 4 == 0:
            a.write_buffer(self._buf(), mv)
            return
        whole = n & -4
        if whole:
            a.write_buffer(self._buf(), mv[:whole])
        tail = bytes(mv[whole:])
        if n < self.nbytes:  # WebGPU writes whole words: keep the bytes after n in the last one (a read, and a wait)
            tail += bytes(memoryview(a.read_buffer(self._buf(), whole + 4)).cast('B')[n:whole + 4])
        a.write_buffer(self._buf(), tail.ljust(4, b'\0'), whole)

    def _out(self, out):
        if out is None:
            out = bytearray(self.nbytes)
        mv = memoryview(out).cast('B')
        if mv.readonly:
            raise TypeError('cimo.gpu.webgpu: to_host() needs a writable buffer')
        return out, mv, min(mv.nbytes, self.nbytes)

    def to_host(self, out=None):
        """Copy to a writable host buffer (or a new bytearray), after the device's work before it; returns it.
        In Pyodide this needs pyodide.ffi.run_sync (JSPI): else await to_host_async()."""
        out, mv, n = self._out(out)
        if n:
            mv[:n] = memoryview(self.device._a.read_buffer(self._buf(), _round4(n))).cast('B')[:n]
        return out

    async def to_host_async(self, out=None):
        """to_host(), awaited: what works in every browser tab. Raises a shader error held back from compile()."""
        out, mv, n = self._out(out)
        if n:
            mv[:n] = memoryview(await self.device._a.read_buffer_async(self._buf(), _round4(n))).cast('B')[:n]
        return out

    def free(self):
        if self.buffer is not None:
            try:
                self.device._a.destroy(self.buffer)
            except Exception:
                pass
        self.buffer = None

    def __repr__(self):
        return '<cimo.gpu.webgpu.DeviceArray %d bytes%s>' % (self.nbytes, '' if self.buffer is not None else ', freed')


class GpuModule:
    """The kernels of one compile on a device: one GpuKernel per __gpu_kernel function, each its own shader module.
    wgsl: {kernel: WGSL text}; signatures: {kernel: [(C type, kind)]}; compile_time: cimo's (s)."""

    def __init__(self, device, texts, sigs):
        self.device, self.wgsl, self.signatures = device, dict(texts), dict(sigs)
        self.compile_time = 0.0
        a = device._a
        self.kernels = {}
        for name, text in self.wgsl.items():
            try:
                sm = a.create_shader_module(text, name)
            except _Rejected as e:
                _raise_rejected(name, str(e), text)
            self.kernels[name] = GpuKernel(self, name, sm, self.signatures[name])
        errs = a.errors()  # in Pyodide with run_sync; else held for the next await
        if errs:
            _raise_rejected(*errs[0])

    def __getattr__(self, name):
        k = self.__dict__.get('kernels', {}).get(name)
        if k is None:
            raise AttributeError('no __gpu_kernel %r in this module' % name)
        return k

    def __dir__(self):
        return list(self.kernels) + ['wgsl', 'device', 'compile_time', 'signatures']


def _bytes(n, name):
    def conv(a):
        b = bytes(memoryview(a).cast('B'))
        if len(b) != n:
            raise TypeError('%s(): a %d-byte struct argument, not %d bytes' % (name, n, len(b)))
        return b + bytes(-n % 4)
    return conv


def _int(name, i):
    def conv(a):
        if isinstance(a, float):
            raise TypeError('%s(): argument %d is an integer, not a float' % (name, i + 1))
        return int(a) & 0xffffffff
    return conv


_dims = {}


def _dim(v, what):
    if isinstance(v, list):
        v = tuple(v)
    d = _dims.get(v)
    if d is not None:
        return d
    t = (v,) if isinstance(v, int) else v
    try:
        t = tuple(int(x) for x in t)
    except (TypeError, ValueError):
        raise ValueError('cimo.gpu.webgpu: %s must be 1 to 3 positive sizes, not %r' % (what, v)) from None
    if not 1 <= len(t) <= 3 or any(x < 1 for x in t):
        raise ValueError('cimo.gpu.webgpu: %s must be 1 to 3 positive sizes, not %r' % (what, v))
    t = t + (1,) * (3 - len(t))
    if len(_dims) < 4096:
        _dims[v] = t
    return t


class GpuKernel:
    """A kernel: k(*args, grid=, block=, shared=0). Pointer parameters take a DeviceArray of this device or a host
    buffer, which is copied in and, if the kernel stores through the parameter, back after the kernel, and then the
    call waits. Otherwise a launch doesn't wait (Device.sync()). Scalar and struct arguments go in a uniform buffer.
    Texture parameters take a DeviceTexture of this device."""

    _CACHE = 64

    def __init__(self, module, name, shader, params):
        self.module, self.name, self._shader = module, name, shader
        self.params = params  # [(C type, kind)]
        a = module.device._a
        self._a = a
        fmt, conv, self._ptrs = ['<'], [], []  # _ptrs: (argument index, binding, kind)
        texs = []
        for i, (ctype, k) in enumerate(params):
            if k in ('p', 'P'):
                self._ptrs.append((i, len(self._ptrs) + 1, k))
            elif k[0] in ('texture', 'storage'):
                texs.append((i, k))
            elif k == 's':
                fmt.append('f')
                conv.append((i, float))
            elif k == 'w':
                fmt.append('I')
                conv.append((i, _int(name, i)))
            else:
                n = k[1]
                fmt.append('%ds' % ((n + 3) & -4))
                conv.append((i, _bytes(n, name)))
        self._conv = conv
        most = module.device.limits.get('max_storage_buffers_per_shader_stage')
        if most is not None and len(self._ptrs) > most:
            raise ValueError('%s(): %d pointer parameters, and this device binds at most %d buffers in a kernel '
                             '(maxStorageBuffersPerShaderStage; 8 unless the device was requested with more)'
                             % (name, len(self._ptrs), most))
        # textures: bound after the buffers, a sampled one's sampler after it (cimo.gpu.backend.wgsl.emit)
        self._texs = []  # (argument index, binding, kind)
        b = len(self._ptrs) + 1
        for i, k in texs:
            self._texs.append((i, b, k))
            b += 2 if k[0] == 'texture' and k[3] else 1
        for what, n, lim, wgpu_name in (
                ('textures it reads', sum(k[0] == 'texture' for _, k in texs), 'max_sampled_textures_per_shader_stage',
                 'maxSampledTexturesPerShaderStage; 16 unless the device was requested with more'),
                ('samplers (one a sampled texture)', sum(k[0] == 'texture' and k[3] for _, k in texs),
                 'max_samplers_per_shader_stage', 'maxSamplersPerShaderStage; 16 unless the device was requested with '
                                                  'more'),
                ('storage textures', sum(k[0] == 'storage' for _, k in texs), 'max_storage_textures_per_shader_stage',
                 'maxStorageTexturesPerShaderStage; 4 unless the device was requested with more')):
            most = module.device.limits.get(lim)
            if most is not None and n > most:
                raise ValueError('%s(): %d %s, and this device binds at most %d in a kernel (%s)'
                                 % (name, n, what, most, wgpu_name))
        entries = [(b, k) for _, b, k in self._ptrs]
        if conv:
            self._struct = struct.Struct(''.join(fmt))
            self._ubuf = a.create_buffer(max((self._struct.size + 15) & -16, 16), 'uniform')
            entries.insert(0, (0, 'uniform'))
        else:
            self._struct = self._ubuf = None
        self._entries = entries
        self._layouts = {}  # the layout entries of the textures (which depend on their formats) -> (bgl, layout)
        if not texs:
            self._layout_of(())
        self._pipelines = {}
        self._groups = {}
        lim = module.device.limits
        self._maxb = tuple(lim.get('max_compute_workgroup_size_' + c, 256) for c in 'xyz')
        self._maxinv = lim.get('max_compute_invocations_per_workgroup', 256)
        self._maxg = lim.get('max_compute_workgroups_per_dimension', 65535)

    def _layout_of(self, tex):
        hit = self._layouts.get(tex)
        if hit is None:
            bgl = self._a.create_bind_group_layout(self._entries + list(tex))
            hit = self._layouts[tex] = (bgl, self._a.create_pipeline_layout(bgl))
        return hit

    def _pipeline(self, b, tex=()):
        p = self._pipelines.get((b, tex))
        if p is None:
            try:
                p = self._a.create_compute_pipeline(self._layout_of(tex)[1], self._shader,
                                                    {'BX': b[0], 'BY': b[1], 'BZ': b[2]})
            except _Rejected as e:
                _raise_rejected('pipeline', str(e), self.module.wgsl[self.name])
            if len(self._pipelines) >= self._CACHE:
                self._pipelines.clear()
            self._pipelines[(b, tex)] = p
        return p

    def _group(self, bufs, cache, tex=(), res=()):
        key = tuple(id(b) for b in bufs) + tex + tuple(id(r[0]) for r in res)
        hit = self._groups.get(key) if cache else None
        if hit is not None:
            return hit[0]
        entries = [(b, buf) for (_, b, _), buf in zip(self._ptrs, bufs)]
        if self._ubuf is not None:
            entries.insert(0, (0, self._ubuf))
        entries += [(b, r) for (b, _), r in zip(tex, res)]
        g = self._a.create_bind_group(self._layout_of(tex)[0], entries)
        if cache:
            if len(self._groups) >= self._CACHE:
                self._groups.clear()
            self._groups[key] = (g, bufs, res)  # kept: their ids are not reused while the entry is here
        return g

    def _check_dims(self, grid, block, shared):
        if shared:
            raise ValueError('%s(): shared=%r: dynamic shared memory is not available in WebGPU' % (self.name, shared))
        g, b = _dim(grid, 'grid'), _dim(block, 'block')
        for c, n, m in zip('xyz', b, self._maxb):
            if n > m:
                raise ValueError('%s(): block %s size %d is more than the device allows (%d)' % (self.name, c, n, m))
        if b[0] * b[1] * b[2] > self._maxinv:
            raise ValueError('%s(): a block of %d threads is more than the device allows (%d)'
                             % (self.name, b[0] * b[1] * b[2], self._maxinv))
        for c, n in zip('xyz', g):
            if n > self._maxg:
                raise ValueError('%s(): grid %s size %d is more than the device allows (%d)'
                                 % (self.name, c, n, self._maxg))
        return g, b

    def __call__(self, *args, grid, block, shared=0):
        if len(args) != len(self.params):
            raise TypeError('%s() takes %d arguments (%d given)' % (self.name, len(self.params), len(args)))
        g, b = self._check_dims(grid, block, shared)
        dev = self.module.device
        bufs, copies = [], []
        # Host buffers get separate allocations. Detect conflicting arguments before those
        # copies obscure aliasing, and before the launch can change any device-resident data.
        hosts = []
        try:
            for i, binding, k in self._ptrs:
                a = args[i]
                if isinstance(a, DeviceArray):
                    if a.device is not dev:
                        raise ValueError('%s(): argument %d is a DeviceArray of another device' % (self.name, i + 1))
                    bufs.append(a._buf())
                else:
                    try:
                        view = memoryview(a)
                    except TypeError:
                        raise TypeError('%s(): argument %d is a pointer: a DeviceArray or a host buffer, not %s'
                                        % (self.name, i + 1, type(a).__name__)) from None
                    if k == 'P' and view.readonly:
                        raise TypeError('%s(): argument %d needs a writable host buffer' % (self.name, i + 1))
                    data = getattr(a, '__array_interface__', {}).get('data')
                    start = data[0] if isinstance(data, tuple) else None
                    for j, other, access, addr, size in hosts:
                        if access != 'P' and k != 'P':
                            continue
                        if a is other or (addr is not None and start is not None and
                                          start < addr + size and addr < start + view.nbytes):
                            raise ValueError('%s(): host buffers %d and %d overlap and one is written'
                                             % (self.name, j + 1, i + 1))
                    hosts.append((i, a, k, start, view.nbytes))
                    d = dev.array(a)
                    copies.append((d, a, k == 'P'))
                    bufs.append(d.buffer)
            seen = {}  # id(buffer) -> index in _ptrs
            for j, ((i, _, k), buf) in enumerate(zip(self._ptrs, bufs)):
                h = seen.setdefault(id(buf), j)
                if h != j and (k == 'P' or self._ptrs[h][2] == 'P'):
                    raise ValueError('%s(): arguments %d and %d are the same buffer, which the kernel stores to: '
                                     'WebGPU cannot bind a written buffer twice in one launch'
                                     % (self.name, self._ptrs[h][0] + 1, i + 1))
            tex, res = (), ()
            if self._texs:
                tex, res, written = [], [], {}
                for i, binding, k in self._texs:
                    t = args[i]
                    if not isinstance(t, DeviceTexture):
                        raise TypeError('%s(): argument %d is a texture: a DeviceTexture (Device.texture()), not %s'
                                        % (self.name, i + 1, type(t).__name__))
                    if t.device is not dev:
                        raise ValueError('%s(): argument %d is a DeviceTexture of another device' % (self.name, i + 1))
                    if id(t) in written or (k[0] == 'storage' and any(args[j] is t for j, _, _ in self._texs
                                                                        if j != i)):
                        raise ValueError('%s(): argument %d is a texture the kernel also writes as another argument: '
                                         'WebGPU cannot bind a written texture twice in one launch'
                                         % (self.name, i + 1))
                    if k[0] == 'storage':
                        written[id(t)] = i
                    ents, rs = t._binding(k, self.name, i)
                    tex += [(binding + n, e) for n, e in enumerate(ents)]
                    res += rs
                tex, res = tuple(tex), tuple(res)
            if self._struct is not None:
                try:
                    data = self._struct.pack(*[c(args[i]) for i, c in self._conv])
                except (TypeError, ValueError, struct.error) as e:
                    raise TypeError('%s(): %s' % (self.name, e)) from None
                self._a.write_buffer(self._ubuf, data)
            self._a.dispatch(self._pipeline(b, tex), self._group(bufs, not copies, tex, res), g)
            if copies:
                for d, a, back in copies:
                    if back:
                        d.to_host(a)
                dev.sync()
        finally:
            for d, a, back in copies:
                d.free()

    def __repr__(self):
        return '<cimo.gpu.webgpu kernel %s>' % self.name
