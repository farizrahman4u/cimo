// Checks that a real browser's WebGPU (Chromium/Tint, here Microsoft Edge) accepts and correctly
// runs the WGSL cimo generates, with cimo itself running in the page under Pyodide.
//   node browser.mjs [--software] [--keep-wgsl]
// Environment:
//   PYODIDE_DIR    directory of the `pyodide` npm package (pyodide.mjs, .wasm, stdlib zip, lock)
//   CIMO_ONEFILE   a one-file cimo.py built with --gpu; if unset, one is built from this checkout
//                  (python -m cimo onefile --gpu) into the scratch directory
//   SCRATCH        where the one-file build, the browser profile and logs go (default: OS temp/cimo-webgpu)
//   EDGE           browser executable (default: Edge's usual install path)
// Prints a JSON report on stdout; exits 1 if any case fails or no adapter comes up.
//
// Launch flags, tried in order until requestAdapter() gives an adapter:
//   hardware-d3d12:  --headless=new --enable-unsafe-webgpu
//       (Chromium's default WebGPU backend on Windows is D3D12; on Windows 11 arm64 / Adreno
//       this gives the hardware adapter in headless mode.)
//   hardware-vulkan: --headless=new --enable-unsafe-webgpu --enable-features=Vulkan --use-webgpu-adapter=default
//   software:        --headless=new --enable-unsafe-webgpu --enable-unsafe-swiftshader --use-webgpu-adapter=swiftshader
// Every launch uses a throwaway --user-data-dir under SCRATCH and --remote-debugging-port=0
// (the chosen port is read from <user-data-dir>/DevToolsActivePort). The browser's whole process
// tree is killed (taskkill /T /F on Windows) on success, error and timeout.
import { spawn, spawnSync } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const argv = process.argv.slice(2);
const SCRATCH = process.env.SCRATCH || path.join(os.tmpdir(), 'cimo-webgpu');
const EDGE = process.env.EDGE || 'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe';
const PYODIDE_DIR = process.env.PYODIDE_DIR;
const TIMEOUT = +(process.env.TIMEOUT_S || 300) * 1000;
fs.mkdirSync(SCRATCH, { recursive: true });
const err = s => process.stderr.write(s + '\n');
const sleep = ms => new Promise(r => setTimeout(r, ms));

if (!PYODIDE_DIR || !fs.existsSync(path.join(PYODIDE_DIR, 'pyodide.mjs'))) {
  err('set PYODIDE_DIR to a directory holding pyodide.mjs (the pyodide npm package)'); process.exit(2);
}
let ONEFILE = process.env.CIMO_ONEFILE;
if (!ONEFILE) {
  ONEFILE = path.join(SCRATCH, 'cimo.py');
  err('building ' + ONEFILE);
  const b = spawnSync('python', ['-m', 'cimo', 'onefile', '--gpu', '-o', ONEFILE], { cwd: path.join(here, '..', '..'), stdio: ['ignore', 'ignore', 'inherit'] });
  if (b.status !== 0) { err('one-file build failed'); process.exit(2); }
}

// ---- static server: /pyodide/* -> PYODIDE_DIR, /cimo.py -> ONEFILE, else this directory ----
const MIME = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.wasm': 'application/wasm',
               '.json': 'application/json', '.zip': 'application/zip', '.py': 'text/plain', '.whl': 'application/zip', '.map': 'application/json' };
const server = http.createServer((req, res) => {
  let u;
  try { u = decodeURIComponent(new URL(req.url, 'http://x').pathname); }
  catch { res.writeHead(400); return res.end(); }
  let file;
  if (u === '/cimo.py') file = ONEFILE;
  else if (u.startsWith('/pyodide/')) file = path.join(PYODIDE_DIR, u.slice(9));
  else file = path.join(here, u === '/' ? 'page.html' : u.slice(1));
  const root = u.startsWith('/pyodide/') ? PYODIDE_DIR : here;
  const rel = path.relative(root, file);
  if (u !== '/cimo.py' && (path.isAbsolute(rel) || rel.split(path.sep).includes('..'))) {
    res.writeHead(403); return res.end();
  }
  fs.readFile(file, (e, data) => {
    if (e) { res.writeHead(404); return res.end(); }
    res.writeHead(200, { 'Content-Type': MIME[path.extname(file)] || 'application/octet-stream', 'Cache-Control': 'no-store' });
    res.end(data);
  });
});
await new Promise(r => server.listen(0, '127.0.0.1', r));
const base = `http://127.0.0.1:${server.address().port}/`;

const COMMON = ['--headless=new', '--enable-unsafe-webgpu', '--no-first-run', '--no-default-browser-check',
                '--disable-extensions', '--disable-sync', '--disable-features=msEdgeStartupBoost', '--remote-debugging-port=0'];
const CONFIGS = [
  { name: 'hardware-d3d12', flags: [] },
  { name: 'hardware-vulkan', flags: ['--enable-features=Vulkan', '--use-webgpu-adapter=default'] },
  { name: 'software', flags: ['--enable-unsafe-swiftshader', '--use-webgpu-adapter=swiftshader'] },
];

function killTree(proc) {
  if (!proc || proc.exitCode !== null) return;
  if (process.platform === 'win32') spawnSync('taskkill', ['/PID', String(proc.pid), '/T', '/F'], { stdio: 'ignore' });
  else try { process.kill(-proc.pid, 'SIGKILL'); } catch { proc.kill('SIGKILL'); }
}

async function attempt(cfg) {
  const udd = fs.mkdtempSync(path.join(SCRATCH, 'profile-' + cfg.name + '-'));
  const logFile = path.join(SCRATCH, 'edge-' + cfg.name + '.log');
  const out = fs.openSync(logFile, 'w');
  const proc = spawn(EDGE, [...COMMON, ...cfg.flags, '--user-data-dir=' + udd, 'about:blank'],
                     { stdio: ['ignore', out, out], detached: process.platform !== 'win32' });
  let ws;
  const cleanup = () => { try { ws?.close(); } catch {} killTree(proc); };
  process.once('exit', cleanup);
  try {
    let port;
    for (let i = 0; i < 100 && !port; i++) {
      await sleep(200);
      try { port = +fs.readFileSync(path.join(udd, 'DevToolsActivePort'), 'utf8').split('\n')[0]; } catch {}
      if (proc.exitCode !== null) throw new Error('browser exited with ' + proc.exitCode + ' (see ' + logFile + ')');
    }
    if (!port) throw new Error('no DevToolsActivePort');
    let target;
    for (let i = 0; i < 50 && !target; i++) {
      try { target = (await (await fetch(`http://127.0.0.1:${port}/json`)).json()).find(t => t.type === 'page'); } catch {}
      if (!target) await sleep(200);
    }
    ws = new WebSocket(target.webSocketDebuggerUrl);
    await new Promise((r, j) => { ws.onopen = r; ws.onerror = j; });
    let n = 0; const wait = new Map(), console_ = [];
    ws.onmessage = e => {
      const m = JSON.parse(e.data);
      if (m.id) { wait.get(m.id)?.(m.result); wait.delete(m.id); }
      if (m.method === 'Runtime.exceptionThrown') console_.push(m.params.exceptionDetails.exception?.description || m.params.exceptionDetails.text);
      if (m.method === 'Runtime.consoleAPICalled' && /error|warn/.test(m.params.type)) console_.push(m.params.args.map(a => a.value ?? a.description).join(' '));
    };
    const send = (method, params = {}) => new Promise(r => { const id = ++n; wait.set(id, r); ws.send(JSON.stringify({ id, method, params })); });
    const ev = async x => (await send('Runtime.evaluate', { expression: x, returnByValue: true, awaitPromise: true })).result?.value;
    await send('Runtime.enable');
    await send('Page.navigate', { url: base + 'page.html' });
    const t0 = Date.now();
    let rep;
    while (Date.now() - t0 < TIMEOUT) {
      await sleep(500);
      const s = await ev('window.report && window.report.done ? JSON.stringify(window.report) : null');
      if (s) { rep = JSON.parse(s); break; }
    }
    if (!rep) rep = { done: false, timedOut: true, partial: JSON.parse((await ev('JSON.stringify(window.report||null)')) || 'null') };
    rep.console = console_;
    return rep;
  } finally {
    cleanup();
    process.removeListener('exit', cleanup);
    await sleep(500);
    fs.rmSync(udd, { recursive: true, force: true, maxRetries: 5, retryDelay: 300 });
  }
}

const result = { browser: EDGE, attempts: [] };
let code = 1;
try {
  const configs = argv.includes('--software') ? CONFIGS.filter(c => c.name === 'software') : CONFIGS;
  for (const cfg of configs) {
    err('trying ' + cfg.name);
    let rep;
    try { rep = await attempt(cfg); } catch (e) { rep = { errors: [String(e.message || e)] }; }
    const flags = [...COMMON, ...cfg.flags];
    if (!rep.adapter) { result.attempts.push({ config: cfg.name, flags, errors: rep.errors, console: rep.console }); continue; }
    result.config = cfg.name; result.flags = flags;
    Object.assign(result, rep);
    if (!argv.includes('--keep-wgsl')) for (const c of result.cases || []) if (c.pass) delete c.wgsl;
    const n = result.cases?.length || 0, ok = (result.cases || []).filter(c => c.pass).length;
    result.summary = `${ok}/${n} passed on ${rep.adapter.software ? 'software' : 'hardware'} adapter (${cfg.name})`;
    code = rep.done && n > 0 && ok === n && !(rep.errors || []).length ? 0 : 1;
    break;
  }
  if (!result.adapter) result.summary = 'no WebGPU adapter came up';
} finally {
  server.close();
}
console.log(JSON.stringify(result, null, 2));
process.exit(code);
