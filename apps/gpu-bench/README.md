# Exact + `"use gpu"` / `"use wasm"` Latency Benchmark

Adds first-class `"use gpu"` / `"use wasm"` directive compilation directly into `exact-static-web` (`web/src/app_data_gpu.rs`):

- **Build-time 7-target Wasm emission (pure Rust, zero external tools):** Compiles TypeScript functions marked `"use gpu"` or `"use wasm"` in `app.ts` into 7 validated Wasm binaries (`scalar-u1`, `simd128-u1/u2/u4`, `relaxed-fma-u1/u2/u4` — up to 16-wide Relaxed SIMD FMA) and emits them under `assets/gpu/*.wasm`.
- **Runtime hardware probe + reusable linear-memory slab allocator:** Probes the visitor browser via `WebAssembly.validate()` on load, instantiates the fastest supported binary synchronously, and reuses a persistent `WebAssembly.Memory` slab with zero per-call heap allocations.
- **Automatic CSP plumbing:** Sets `links_wasm` in `exact-static-web` policies so `wasm-unsafe-eval` is added only when a module compiles `"use gpu"` / `"use wasm"` kernels.

## Measured Latency in Headless Chrome (16-core Linux, `relaxed-fma-u4`)

| Workload | Upstream Exact (ESM JS) | Forked Exact (`"use gpu"`) | Speedup |
| :--- | ---: | ---: | ---: |
| **Contract `scoreSeries(500_000, shock)`** | `22.6 ms` (p95 `23.0 ms`) | **`0.7 ms`** (p95 `0.8 ms`) | **`32.3x`** |
| **250K-Row `scoreBatch` (copy-in slab)** | `11.8 ms` | **`0.6 ms`** | **`19.7x`** |
| **250K-Row `scoreBatch` (resident slab)** | `11.8 ms` | **`0.3 ms`** | **`39.3x`** |
| **1M-Element `fmaBatch` (pure FMA, resident)** | `2.6 ms` | **`0.6 ms`** | **`4.3x`** |

## Reproduce

```sh
EXACT_GPU_BENCH_OUT=/tmp/exact-gpu-dist cargo test --lib -p exact-static-web app_data::gpu::tests
EXACT_GPU_BENCH_OUT=/tmp/exact-gpu-dist node apps/gpu-bench/bench-chrome.mjs
```
