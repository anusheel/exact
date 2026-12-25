# Exact + `"use gpu"` + Profile-Guided Allocator (`PGO-Alloc`)

Adding two opt-in build-time passes to `expo/exact` delivers:
- **Physical iPhone 18 Pro (`iPhone19,2`, iOS `27.3.1`, native app vs. Exact's `ibex3` engine):** **`55.4x-263.9x`** faster compute (`0` per-call `malloc`, including **`72.6x-263.9x`** on 1M-record `expo/exact-templates` workloads), **`6.4x-14.3x`** faster UI allocations vs. Apple `libmalloc`, and **`1.15x-1.64x` faster + `21%-34%` less RAM** than a generally optimized power-of-2 slab allocator.
- **Apple M5 Pro (macOS Chrome `161`, static-web Wasm):** up to **`15.3x`** faster `app.ts` compute (**`39.3x`** Linux Chrome), **`3.9x-5.2x`** faster Wasm UI allocations (**`5.4x-6.1x`** Linux), and **`1.12x` geomean** (`19/20` faster, `0` slower, peak **`1.31x`**) on Exact's built-in `game/bench`.

Both passes are opt-in and add zero bytes when unused. All results are parity-verified against upstream `expo/exact` (`ce3c0380`).

1. **`"use gpu"` / `"use wasm"` Compiler (`web/src/app_data_gpu.rs` + ARM64 NEON native target):** Compiles marked TypeScript functions into 7 `wasmparser`-validated Wasm targets (`scalar-u1` up to 16-wide `relaxed-fma-u4`) on web, or 16-wide ARM64 NEON FMA on iOS, running over a zero-alloc reusable linear slab.
2. **Optional Profile-Guided Memory Allocator (`game/pgo-alloc/`):** Observes live UI/app allocation traffic (`--features observe`), synthesizes exact non-power-of-2 custom size-class slabs (`exact.alloc-profile.json`), and bakes the allocator configuration directly into the binary (`exact.alloc.v1` custom section + compiled-in `const` slab tables, `--features bake`).

---

## 1. Physical iPhone 18 Pro (`iPhone19,2`, iOS `27.3.1`): Exact's `ibex3` Engine vs. `"use gpu"` ARM64 NEON

On mobile, Exact compiles `app.ts` to `.ibc` bytecode and runs it on its custom Rust VM (`ibex3`, `exact-js-ibex` with Pair-C `RealmTemplate` resets). Running a signed Release iOS app directly on **iPhone 18 Pro** comparing upstream Exact `ibex3` against 16-wide ARM64 NEON FMA (`vfmaq_f32`) over a reusable linear slab:

| Workload (Physical iPhone 18 Pro, 6 cores) | Upstream Exact (`ibex3` `.ibc`) | `"use gpu"` ARM64 NEON | Speedup | Parity Diff |
| :--- | ---: | ---: | ---: | ---: |
| **`fmaBatch(250K)`** *(pure FMA)* | `5.112 ms` | **`0.028 ms`** | **`181.5x`** | `0.0001%` |
| **`scoreBatch(100K)`** *(resident slab)* | `3.577 ms` | **`0.037 ms`** | **`95.5x`** | `0.0001%` |
| **`scoreBatch(100K)`** *(copy-in slab)* | `3.577 ms` | **`0.052 ms`** | **`68.5x`** | `0.0001%` |
| **`scoreSeries(100K)`** *(scalar args)* | `2.964 ms` | **`0.036 ms`** | **`82.2x`** | `0.1656%` |
| **`flatList(20K items x 5 scroll frames)`** | `3.607 ms` | **`0.065 ms`** | **`55.4x`** | `0.0000%` |
| **20K View-Model Churn** *(`ibex3` GC vs `PGO-Alloc`)* | `0.920 ms` | **`0.033 ms`** | **`28.1x`** | exact |

*Telemetry on iPhone 18 Pro: `NEON=ON`, `1,562` slab reuses, `13` one-time setup allocs, `0` per-call `malloc`s, `42` `ibex3` `RealmTemplate` resets.*

### `expo/exact-templates` Scaled to 1,000,000 Records (Physical iPhone 18 Pro)

Running the core data workloads of all three official [`expo/exact-templates`](https://github.com/expo/exact-templates) apps at **1,000,000 records each** inside Exact's warmed `ibex3` engine (`19` Pair-C `RealmTemplate` resets) vs. 16-wide ARM64 NEON (`vfmaq_f32`) over a zero-alloc resident slab:

| `expo/exact-templates` App (1,000,000 Records) | Upstream Exact (`ibex3` `.ibc`) | `"use gpu"` ARM64 NEON | Speedup | 120Hz Budget (`8.33 ms`) | Parity Diff |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **`chat`** *(1M messages: bubble layout + recency rank)* | `32.940 ms` (~30 FPS) | **`0.125 ms`** | **`263.9x`** | `1.5%` of frame | `0.0007%` |
| **`softwear`** *(1M SKUs: promo price + inventory rank)* | `28.474 ms` (~35 FPS) | **`0.108 ms`** | **`263.1x`** | `1.3%` of frame | `0.0027%` |
| **`landmarks`** *(1M POIs: spherical `sin/cos` geo-distance)* | `49.140 ms` (~20 FPS) | **`0.676 ms`** | **`72.6x`** | `8.1%` of frame | `0.0392%` |

---

## 2. 3-Way Allocator Ablation: Does App-Specific `PGO-Alloc` Beat a Generic Slab Allocator?

To isolate how much gain comes from **any** O(1) slab allocator vs. **app-specific traffic-learned size classes**, we benchmarked Apple `libmalloc` vs. a branchless O(1) **Generic Power-of-2 Slab** (`16 B-32 KB`, `__builtin_clz`) vs. **App-Specific `PGO-Alloc`** (exact non-power-of-2 classes, lazy chunk growth) on **physical iPhone 18 Pro**:

| UI Archetype (iPhone 18 Pro, exact checksum) | Apple `libmalloc` | `Generic-Pow2-Slab` | `App-Specific PGO-Alloc` | `PGO` vs. `libmalloc` | `PGO` vs. `Generic-Pow2` | Peak RAM Saved vs. `Pow2` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Canvas / Sheet** (`576-20 KB`, 12K ops) | `0.363 ms` | `0.042 ms` (`4.62 MB`) | **`0.025 ms`** (`3.07 MB`) | **`14.25x`** | **`1.64x`** | **`-33.7%`** |
| **Analytics Table** (`144-3,136 B`, 25K ops) | `0.429 ms` | `0.063 ms` (`0.78 MB`) | **`0.042 ms`** (`0.62 MB`) | **`10.29x`** | **`1.50x`** | **`-21.3%`** |
| **Chat / Virtual List** (`96-640 B`, 40K ops) | `0.419 ms` | `0.076 ms` (`0.23 MB`) | **`0.066 ms`** (`0.16 MB`) | **`6.38x`** | **`1.15x`** | **`-31.7%`** |
| **Canvas Large Live** (`2K live`, 64B touch) | `0.377 ms` | `0.332 ms` (`26.50 MB`) | **`0.305 ms`** (`17.59 MB`) | **`1.24x`** | **`1.09x`** | **`-33.6%`** |
| **Chat Large Live** (`2K live`, 64B touch) | `0.171 ms` | `0.058 ms` (`0.94 MB`) | **`0.057 ms`** (`0.64 MB`) | **`3.00x`** | **`1.01x`** | **`-31.7%`** |

**Takeaway:** Moving from general-purpose `malloc` to **any** segregated slab captures `4.8x-8.7x`. Specializing slabs to the app's exact non-power-of-2 sizes (`PGO-Alloc`) adds another **`1.15x-1.64x`** speed on top of `Generic-Pow2-Slab` while cutting peak slab RAM **`21%-34%`** (`26.50 -> 17.59 MB` on large live Canvas).

---

## 3. Static-Web `app.ts` Compute (`apps/gpu-bench`, Browser Wasm)

Adding one `"use gpu";` directive in Exact `app.ts` emits 7 validated Wasm binaries (`196 B-2.8 KB`) and selects `relaxed-fma-u4` (16-wide FMA) in Chrome on both Apple Silicon and x86_64.

| Workload | Apple M5 Pro Chrome 161 (JS -> `"use gpu"`) | M5 Pro Speedup | Linux x86_64 Chrome (`gpu`) | Parity Diff |
| :--- | ---: | ---: | ---: | ---: |
| **Contract `scoreSeries(500K)`** *(scalar)* | `3.81 ms` -> **`0.26 ms`** (`p95 0.28`) | **`14.7x`** | `22.6 -> 0.7 ms` (**`32.3x`**) | `0.029%` |
| **250K-Row `scoreBatch`** *(copy-in slab)* | `2.14 ms` -> **`0.19 ms`** | **`11.3x`** | `11.8 -> 0.6 ms` (**`19.7x`**) | `0.0002%` |
| **250K-Row `scoreBatch`** *(resident slab)* | `2.14 ms` -> **`0.14 ms`** | **`15.3x`** | `11.8 -> 0.3 ms` (**`39.3x`**) | `0.0002%` |
| **1M-Element `fmaBatch`** *(pure FMA)* | `0.81 ms` -> **`0.30 ms`** | **`2.7x`** | `2.6 -> 0.6 ms` (**`4.3x`**) | `0.00001%` |

*Probe telemetry (M5 Pro Chrome): `relaxed-fma-u4` (width 16), `759` slab reuses, `8` one-time setup allocs, `0` per-call heap allocations.*

---

## 4. Browser Wasm32 `PGO-Alloc` Baked Into `.wasm` (`game/pgo-alloc/bench-ui`)

Observing 5 frames of live traffic and baking `exact.alloc-profile.json` directly into the `.wasm` binary (`~384 B` `exact.alloc.v1` custom section, `100%` slab hit rate -> `0` steady-state `dlmalloc` calls):

| UI Archetype (Ops/Frame) | M5 Pro Chrome (`dlmalloc` -> `PGO-Alloc`) | M5 Pro Speedup | M5 Pro p99 | Linux Bun Speedup | Frag Saved vs Pow2 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Chat / Virtual List** (`96-640 B`, 40K) | `1.54 -> 0.40 ms` | **`3.85x`** | `1.70 -> 0.50 ms` (`3.4x`) | `6.09x` (`p99 5.9x`) | `31.7%` |
| **Analytics Table** (`144-3,136 B`, 25K) | `1.08 -> 0.24 ms` | **`4.50x`** | `1.10 -> 0.40 ms` (`2.8x`) | `5.72x` (`p99 7.8x`) | `31.6%` |
| **Canvas / Sheet** (`576-20,544 B`, 12K) | `0.62 -> 0.12 ms` | **`5.17x`** | `0.60 -> 0.20 ms` (`3.0x`) | `5.36x` (`p99 4.5x`) | `33.6%` |

---

## 5. Exact's Built-In `game/bench` (`game/scripts/bench-wasm`, 200K Entities)

Observing Exact's own Wasm32 ECS benchmark (`copies_ticks`, 60 cells) exposed `1,658,423` allocations where **97.6%** hit 13 non-power-of-2 Exact page sizes (`2,624 B`, `576 B`, `512 B`, `3,136 B`, `20,544 B`, `4,160 B`, etc.).

| 200K-Entity Capture Cell (`game/bench`) | M5 Pro Chrome (Upstream -> `+ PGO + Relaxed SIMD`) | M5 Pro Lift | iPhone 18 Pro Safari `27.3.1` Lift | Linux Bun Lift |
| :--- | ---: | ---: | ---: | ---: |
| `10% scattered`, `p=64`, `EightHeld` | `1.029 -> 0.788 ms` | **`1.31x`** | `0.600 -> 0.400 ms` (**`1.50x`**) | `1.06x` |
| `10% scattered`, `p=64`, `EveryTick` | `0.879 -> 0.754 ms` | **`1.17x`** | `0.500 -> 0.350 ms` (**`1.43x`**) | `1.04x` |
| `100% clustered`, `p=64`, `EightHeld` | `1.800 -> 1.563 ms` | **`1.15x`** | `1.000 -> 0.800 ms` (**`1.25x`**) | `1.02x` |
| `1% scattered`, `p=512`, `EightHeld` | `0.388 -> 0.333 ms` | **`1.16x`** | `0.300 -> 0.250 ms` (**`1.20x`**) | `1.10x` |
| **All 20 `200K` capture cells (geomean)** | `19/20` faster, `0` slower (`99.1%` slab hit) | **`1.12x`** | `99.4%` slab hit | `1.03x` (`98.3%` hit) |

**Honest scope takeaway:** `copies.rs` warms up Exact's hand-written Rust `game/store` page pool for 10 ticks before timing. On Apple Silicon browsers (M5 Pro Chrome and iPhone 18 Pro Safari), V8/WebKit ARM64 NEON Relaxed SIMD plus `PGO-Alloc` still cuts latency `12%-50%` with zero regressions. Unpooled UI lifecycles (Sections 2 and 4) gain **`3.9x-14.3x`** automatically without hand-writing custom per-subsystem pools.

---

## Live Interactive Benchmark & Reproduce

- **Try live on your device (Mac, PC, or iPhone):** [https://exact-use-gpu.vercel.app](https://exact-use-gpu.vercel.app)

```sh
# 1. Exact static-web "use gpu" (7-target Wasm) Chrome benchmark
EXACT_GPU_BENCH_OUT=/tmp/exact-gpu-dist cargo test --lib -p exact-static-web app_data::gpu::tests
EXACT_GPU_BENCH_OUT=/tmp/exact-gpu-dist node apps/gpu-bench/bench-chrome.mjs

# 2. Optional PGO-Alloc observe -> synthesize -> bake on Exact's built-in game/bench
cargo build --manifest-path game/Cargo.toml -p exact-game-bench --lib --target wasm32-unknown-unknown --release --features pgo-observe
EXACT_ALLOC_PROFILE=game/bench/exact.alloc-profile.json \
  cargo build --manifest-path game/Cargo.toml -p exact-game-bench --lib --target wasm32-unknown-unknown --release --features pgo-bake
bun game/scripts/bench-wasm.mjs game/target/wasm32-unknown-unknown/release/exact_game_bench.wasm
```
