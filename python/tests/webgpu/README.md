# WebGPU browser check for the WGSL backend

Checks that a real browser's WebGPU (Chromium's Tint, here Microsoft Edge) accepts and correctly
runs the WGSL that `cimo.gpu` generates, with cimo itself running in the page under Pyodide.

```
cd python/tests/webgpu
PYODIDE_DIR=<path to node_modules/pyodide> SCRATCH=<scratch dir> node browser.mjs
```

- `PYODIDE_DIR`: the `pyodide` npm package (0.27.x), served locally, so the check works offline.
- `CIMO_ONEFILE`: an existing `cimo.py`. If you leave it unset, `browser.mjs` runs
  `python -m cimo onefile --gpu -o $SCRATCH/cimo.py` from this checkout.
- `SCRATCH`: where the build, the throwaway browser profile and the Edge logs go.
- `EDGE`: the browser executable. `TIMEOUT_S`: the page timeout (default 300).
- `--software`: use only the SwiftShader adapter. `--keep-wgsl`: keep the WGSL of passing cases in the report too.

`browser.mjs` serves this directory, Pyodide and `cimo.py` on a free localhost port. It starts Edge
headless with WebGPU on, trying the hardware D3D12 adapter first, then Vulkan, then SwiftShader (the
flags are at the top of the file). It then drives `page.html` over the DevTools protocol and prints
a JSON report. Whatever happens, it kills the browser's process tree. It exits non-zero if any case
fails.

For each case in `cases.js`, `page.js`:

1. runs `cimo.gpu._wgsl` in Pyodide and records the WGSL size and the compile time;
2. calls `createShaderModule` and `getCompilationInfo()`, and reports every message with its line
   and the offending source line;
3. builds an explicit bind group layout from the signature: a uniform `Params` at binding 0, then
   storage buffers at 1, 2, ... (`read-only-storage` for `p`, `storage` for `P`);
4. creates the pipeline with the `BX`/`BY`/`BZ` override constants, then dispatches. Both steps run
   inside `pushErrorScope('validation')`;
5. reads back every written buffer with `mapAsync` and compares it with the expected values.

The expected values are computed in plain JS (`Math.fround` for float32), never on the GPU.

The cases cover a sinf/loop/static-table kernel (k1), saxpy, nested loops with `continue`, `break`
and a multi-level `goto` exit (signed and unsigned counters), a local array indexed through a
`static const` table, and integer division, remainder, shifts and unsigned comparisons on negative
operands.
