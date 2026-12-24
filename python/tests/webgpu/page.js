// Runs cimo (one-file build, /cimo.py) in Pyodide (/pyodide/), compiles each case in cases.js to
// WGSL, and runs it on this browser's WebGPU. The result is left in window.report (done: true
// when finished) and printed into the page.
import { CASES } from './cases.js';

const report = window.report = { done: false, adapter: null, cases: [], errors: [] };
const log = s => { document.getElementById('out').textContent += s + '\n'; };

const PY = `
import json, time, sys
sys.path.insert(0, '/lib')
import cimo.gpu
def _compile(src):
    t = time.perf_counter()
    try:
        texts, sigs = cimo.gpu._wgsl(src, (), (), '<string>', None)
    except Exception as e:
        return json.dumps({'error': '%s: %s' % (type(e).__name__, e)})
    return json.dumps({'texts': texts, 'sigs': {k: [list(p) for p in v] for k, v in sigs.items()},
                       'ms': (time.perf_counter() - t) * 1000})
`;

function compare(got, want, tol, maxMismatch = 0) {
  let maxErr = 0, bad = 0, first = null;
  for (let i = 0; i < want.length; i++) {
    const g = got[i], w = want[i];
    const e = Number.isNaN(g) || Number.isNaN(w) ? (Number.isNaN(g) && Number.isNaN(w) ? 0 : Infinity) : Math.abs(g - w);
    if (e > maxErr) maxErr = e;
    if (e > tol) { bad++; if (!first) first = { index: i, got: g, want: w }; }
  }
  return { maxErr, mismatches: bad, firstMismatch: first, ok: bad <= maxMismatch };
}

async function runCase(dev, py, c) {
  const r = { name: c.name, kernel: c.kernel, pass: false };
  const cr = JSON.parse(py.globals.get('_compile')(c.src));
  if (cr.error) { r.error = 'cimo: ' + cr.error; return r; }
  const text = cr.texts[c.kernel], sig = cr.sigs[c.kernel];
  r.wgslBytes = new TextEncoder().encode(text).length;
  r.compileMs = +cr.ms.toFixed(1);
  r.signature = sig;
  r.wgsl = text;

  const mod = dev.createShaderModule({ code: text, label: c.kernel });
  const info = await mod.getCompilationInfo();
  const lines = text.split('\n');
  r.tint = info.messages.map(m => ({ type: m.type, line: m.lineNum, col: m.linePos, message: m.message,
                                     source: m.lineNum ? lines[m.lineNum - 1] : null }));

  const G = GPUBufferUsage;
  const entries = [], binds = [], outs = [];
  const uni = [];
  let nb = 1;
  sig.forEach(([ctype, kind], i) => {
    const a = c.args[i];
    if (kind === 'p' || kind === 'P') {
      const bytes = new Uint8Array(a.buffer, a.byteOffset, a.byteLength);
      const size = Math.max((bytes.length + 3) & ~3, 4);
      const buf = dev.createBuffer({ size, usage: G.STORAGE | G.COPY_SRC | G.COPY_DST });
      const padded = new Uint8Array(size); padded.set(bytes);
      dev.queue.writeBuffer(buf, 0, padded);
      entries.push({ binding: nb, visibility: GPUShaderStage.COMPUTE, buffer: { type: kind === 'P' ? 'storage' : 'read-only-storage' } });
      binds.push({ binding: nb, resource: { buffer: buf } });
      if (kind === 'P') outs.push({ i, buf, size });
      nb++;
    } else if (kind === 's') uni.push(['f', a]);
    else if (kind === 'w') uni.push(['i', a]);
    else throw new Error('unknown parameter kind ' + kind + ' (' + ctype + ')');
  });
  if (uni.length) {
    const size = (uni.length * 4 + 15) & ~15, dv = new DataView(new ArrayBuffer(size));
    uni.forEach(([t, v], k) => t === 'f' ? dv.setFloat32(k * 4, v, true) : dv.setUint32(k * 4, v >>> 0, true));
    const ub = dev.createBuffer({ size, usage: G.UNIFORM | G.COPY_DST });
    dev.queue.writeBuffer(ub, 0, dv.buffer);
    entries.push({ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } });
    binds.push({ binding: 0, resource: { buffer: ub } });
  }
  const g3 = [...c.grid, 1, 1].slice(0, 3), b3 = [...c.block, 1, 1].slice(0, 3);

  dev.pushErrorScope('validation');
  const t0 = performance.now();
  const bgl = dev.createBindGroupLayout({ entries });
  const pipe = await dev.createComputePipelineAsync({
    layout: dev.createPipelineLayout({ bindGroupLayouts: [bgl] }),
    compute: { module: mod, entryPoint: 'main', constants: { BX: b3[0], BY: b3[1], BZ: b3[2] } },
  }).catch(e => { r.pipelineError = String(e.message || e); return null; });
  r.pipelineMs = +(performance.now() - t0).toFixed(1);
  const e1 = await dev.popErrorScope();
  r.validation = { pipeline: e1 ? e1.message : null };
  if (!pipe) { r.validation.dispatch = 'skipped: no pipeline'; return r; }

  dev.pushErrorScope('validation');
  const bg = dev.createBindGroup({ layout: bgl, entries: binds });
  const enc = dev.createCommandEncoder();
  const pass = enc.beginComputePass();
  pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(...g3); pass.end();
  const reads = outs.map(o => {
    const rb = dev.createBuffer({ size: o.size, usage: G.MAP_READ | G.COPY_DST });
    enc.copyBufferToBuffer(o.buf, 0, rb, 0, o.size);
    return { ...o, rb };
  });
  dev.queue.submit([enc.finish()]);
  const e2 = await dev.popErrorScope();
  r.validation.dispatch = e2 ? e2.message : null;

  const want = c.expect(c.args);
  r.buffers = {};
  let ok = !e1 && !e2 && !r.tint.some(m => m.type === 'error');
  for (const o of reads) {
    await o.rb.mapAsync(GPUMapMode.READ);
    const raw = o.rb.getMappedRange().slice(0);
    o.rb.unmap();
    const a = c.args[o.i];
    const got = new a.constructor(raw, 0, a.length);
    const w = want[o.i];
    if (!w) continue;
    const cmp = compare(got, w.data, w.tol, w.maxMismatch);
    r.buffers[o.i] = cmp;
    ok = ok && cmp.ok;
  }
  for (const k of Object.keys(want)) if (!r.buffers[k]) { r.buffers[k] = { ok: false, note: 'argument was not bound as a written buffer' }; ok = false; }
  r.maxErr = Math.max(0, ...Object.values(r.buffers).map(b => b.maxErr ?? Infinity));
  r.pass = ok;
  if (ok) delete r.wgsl;   // keep the WGSL in the report only for failures
  return r;
}

async function main() {
  if (!navigator.gpu) throw new Error('navigator.gpu is missing (WebGPU not enabled)');
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) { report.noAdapter = true; throw new Error('requestAdapter returned null'); }
  const ai = adapter.info || {};
  report.adapter = { vendor: ai.vendor, architecture: ai.architecture, device: ai.device, description: ai.description,
                     isFallbackAdapter: ai.isFallbackAdapter ?? adapter.isFallbackAdapter ?? null,
                     features: [...adapter.features] };
  report.adapter.software = !!report.adapter.isFallbackAdapter || /swiftshader|warp|basic render|llvmpipe/i.test(
    `${ai.vendor} ${ai.architecture} ${ai.description}`);
  log('adapter: ' + JSON.stringify(report.adapter));
  const dev = await adapter.requestDevice();
  dev.addEventListener('uncapturederror', e => report.errors.push('uncaptured: ' + e.error.message));
  dev.lost.then(i => report.errors.push('device lost: ' + i.message));

  const t0 = performance.now();
  const { loadPyodide } = await import('/pyodide/pyodide.mjs');
  const py = await loadPyodide({ indexURL: '/pyodide/' });
  py.FS.mkdirTree('/lib');
  py.FS.writeFile('/lib/cimo.py', new Uint8Array(await (await fetch('/cimo.py')).arrayBuffer()));
  py.runPython(PY);
  report.pyodideMs = Math.round(performance.now() - t0);
  log('pyodide + cimo ready in ' + report.pyodideMs + ' ms');

  for (const c of CASES) {
    let r;
    try { r = await runCase(dev, py, c); }
    catch (e) { r = { name: c.name, pass: false, error: String(e && e.stack || e) }; }
    report.cases.push(r);
    log(`${r.pass ? 'PASS' : 'FAIL'} ${c.name} ${r.error || ''}`);
  }
}

main().catch(e => { report.errors.push(String(e && e.stack || e)); log('ERROR ' + e); })
  .finally(() => { report.done = true; });
