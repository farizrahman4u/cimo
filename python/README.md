# cimo

A C compiler written in pure Python: compile C kernels at runtime and call them on your numpy
arrays, with no compiler, SDK or native dependency on the machine.

Compile explicit 32-bit GPU kernels to WGSL with `cimo.gpu.wgsl`. Run them through
[WebGPU](https://github.com/farizrahman4u/cimo/blob/main/docs/docs/content/webgpu.md)
in a browser or with the optional `wgpu` Python package.

See the [project README](https://github.com/farizrahman4u/cimo#readme).

Development install, from this directory: `pip install -e '.[dev]'`
