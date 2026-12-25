import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { chromium } from "playwright-core";

const DIST = process.env.EXACT_GPU_BENCH_OUT || "/dev/shm/exact-gpu-dist";
const ENTRY = "/" + fs.readFileSync(path.join(DIST, "entry.txt"), "utf8").trim();

const html = `<!doctype html><html><body><script type="module">
import {
  scoreSeries, scoreSeriesJs,
  scoreBatch, scoreBatchJs,
  fmaBatch, fmaBatchJs,
  __exactGpuAlloc, __exactGpuProbe
} from "${ENTRY}";

const med = (a) => { const s = [...a].sort((x,y) => x-y); return s[Math.floor(s.length/2)]; };
const p95 = (a) => { const s = [...a].sort((x,y) => x-y); return s[Math.min(s.length-1, Math.floor(s.length*0.95))]; };

window.__RUN_BENCH__ = () => {
  const out = {};

  // 1. Contract-callable scalar kernel: scoreSeries(500_000, shock)
  {
    const N = 500000;
    for (let w = 0; w < 3; w++) { scoreSeriesJs(N, 1.07); scoreSeries(N, 1.07); }
    const jsT = [], gpuT = [];
    let jsV = 0, gpuV = 0;
    for (let i = 0; i < 25; i++) {
      const shock = 1.0 + i * 0.01;
      const t0 = performance.now(); jsV = scoreSeriesJs(N, shock); const t1 = performance.now();
      const t2 = performance.now(); gpuV = scoreSeries(N, shock); const t3 = performance.now();
      jsT.push(t1 - t0); gpuT.push(t3 - t2);
    }
    out.contract_scoreSeries_500k = {
      upstream_exact_js_ms: +med(jsT).toFixed(3),
      upstream_exact_js_p95_ms: +p95(jsT).toFixed(3),
      forked_exact_gpu_ms: +med(gpuT).toFixed(3),
      forked_exact_gpu_p95_ms: +p95(gpuT).toFixed(3),
      speedup_x: +(med(jsT) / med(gpuT)).toFixed(2),
      js_val: +jsV.toFixed(2),
      gpu_val: +gpuV.toFixed(2),
      rel_diff_pct: +(Math.abs(jsV - gpuV) / Math.max(1, Math.abs(jsV)) * 100).toFixed(4),
    };
  }

  // 2. 250K-row Portfolio Pricing + Trig + FMA: scoreBatch
  {
    const N = 250000;
    const p = new Float32Array(N), q = new Float32Array(N), b = new Float32Array(N), oJs = new Float32Array(N), oCopy = new Float32Array(N);
    for (let i = 0; i < N; i++) {
      p[i] = 50 + (i % 197) * 0.5;
      q[i] = 1 + (i % 83);
      b[i] = 0.1 + (i % 61) * 0.05;
    }
    const rp = __exactGpuAlloc(N), rq = __exactGpuAlloc(N), rb = __exactGpuAlloc(N), ro = __exactGpuAlloc(N);
    rp.set(p); rq.set(q); rb.set(b);

    for (let w = 0; w < 3; w++) {
      scoreBatchJs(p, q, b, oJs, 1.05, N);
      scoreBatch(p, q, b, oCopy, 1.05, N);
      scoreBatch(rp, rq, rb, ro, 1.05, N);
    }
    const jsT = [], copyT = [], resT = [];
    let jsV = 0, copyV = 0, resV = 0;
    for (let i = 0; i < 25; i++) {
      const shock = 1.0 + i * 0.01;
      const t0 = performance.now(); jsV = scoreBatchJs(p, q, b, oJs, shock, N); const t1 = performance.now();
      const t2 = performance.now(); copyV = scoreBatch(p, q, b, oCopy, shock, N); const t3 = performance.now();
      const t4 = performance.now(); resV = scoreBatch(rp, rq, rb, ro, shock, N); const t5 = performance.now();
      jsT.push(t1 - t0); copyT.push(t3 - t2); resT.push(t5 - t4);
    }
    out.portfolio_scoreBatch_250k = {
      upstream_exact_js_ms: +med(jsT).toFixed(3),
      forked_exact_gpu_copy_ms: +med(copyT).toFixed(3),
      forked_exact_gpu_resident_ms: +med(resT).toFixed(3),
      speedup_copy_x: +(med(jsT) / med(copyT)).toFixed(2),
      speedup_resident_x: +(med(jsT) / med(resT)).toFixed(2),
      js_val: +jsV.toFixed(0),
      gpu_val: +resV.toFixed(0),
      rel_diff_pct: +(Math.abs(jsV - resV) / Math.max(1, Math.abs(jsV)) * 100).toFixed(4),
    };
  }

  // 3. 1M-element Pure Algebraic FMA: fmaBatch (bit-exact parity)
  {
    const N = 1000000;
    const a = new Float32Array(N), b = new Float32Array(N), c = new Float32Array(N), oJs = new Float32Array(N);
    for (let i = 0; i < N; i++) {
      a[i] = 1 + (i % 113) * 0.03;
      b[i] = 0.5 + (i % 71) * 0.02;
      c[i] = 0.8 + (i % 43) * 0.01;
    }
    const ra = __exactGpuAlloc(N), rb = __exactGpuAlloc(N), rc = __exactGpuAlloc(N), ro = __exactGpuAlloc(N);
    ra.set(a); rb.set(b); rc.set(c);

    for (let w = 0; w < 3; w++) { fmaBatchJs(a, b, c, oJs, 1.07, N); fmaBatch(ra, rb, rc, ro, 1.07, N); }
    const jsT = [], resT = [];
    let jsV = 0, resV = 0;
    for (let i = 0; i < 25; i++) {
      const sc = 1.0 + i * 0.01;
      const t0 = performance.now(); jsV = fmaBatchJs(a, b, c, oJs, sc, N); const t1 = performance.now();
      const t2 = performance.now(); resV = fmaBatch(ra, rb, rc, ro, sc, N); const t3 = performance.now();
      jsT.push(t1 - t0); resT.push(t3 - t2);
    }
    out.algebraic_fmaBatch_1m = {
      upstream_exact_js_ms: +med(jsT).toFixed(3),
      forked_exact_gpu_resident_ms: +med(resT).toFixed(3),
      speedup_resident_x: +(med(jsT) / med(resT)).toFixed(2),
      js_val: +jsV.toFixed(1),
      gpu_val: +resV.toFixed(1),
      rel_diff_pct: +(Math.abs(jsV - resV) / Math.max(1, Math.abs(jsV)) * 100).toFixed(5),
    };
  }

  out.probe = __exactGpuProbe();
  return out;
};
</script></body></html>`;

const server = http.createServer((req, res) => {
  if (req.url === "/") {
    res.writeHead(200, { "Content-Type": "text/html" });
    res.end(html);
    return;
  }
  const f = path.join(DIST, req.url.slice(1));
  if (fs.existsSync(f)) {
    res.writeHead(200, { "Content-Type": f.endsWith(".wasm") ? "application/wasm" : "application/javascript" });
    fs.createReadStream(f).pipe(res);
    return;
  }
  res.writeHead(404); res.end();
});

await new Promise(r => server.listen(0, "127.0.0.1", r));
const port = server.address().port;

const browser = await chromium.launch({ executablePath: "/usr/bin/google-chrome", args: ["--no-sandbox"] });
const page = await browser.newPage();
page.on("pageerror", e => console.error("[pageerror]", e.message));
await page.goto(`http://127.0.0.1:${port}/`, { waitUntil: "networkidle" });
const res = await page.evaluate(() => window.__RUN_BENCH__());
await browser.close();
server.close();
console.log(JSON.stringify(res, null, 2));
