# Downstream Demo: `rubato` → CamillaDSP

**Headline:** Swapping only the `rubato` crate (`v1.0.1`) via Cargo `[patch.crates-io]` inside unmodified [CamillaDSP](https://github.com/HEnquist/camilladsp) (`4.1.3`, commit `05e9cfcd`, GPL-3.0/MPL-2.0) accelerates end-to-end `RawFile → File` stereo `f64` resampling by **`1.79×` on `Accurate` (Cubic, 256-tap, 44.1→96 kHz)**, **`1.68×` on `Accurate` (Cubic, 256-tap, 44.1→48 kHz)**, and **`1.17×` on `Fast` (Linear, 128-tap, 44.1→96 kHz)** using our formally proved 0-axiom, 0-`ud2` Rattle AVX2 kernels (`librubato_rattle.so`) — **beating upstream `rubato`'s own hand-written AVX+FMA `AvxInterpolator`** with **`max_abs <= 9.99e-16` (`rmse <= 8.86e-17`, `0` non-finite)** IEEE-754 `f64` parity and **`656/656` `rubato` + `109/109` CamillaDSP unit tests passing**. The zero-Rattle pure-Rust Bucket-A backport achieves **`1.10×` on `Fast` (Linear)** and parity (`0.93–1.00×`) on `Accurate` (Cubic), explaining why whole-chunk compilation in Rattle beats per-frame `#[target_feature]` calls.

## 1. Injection & Isolation

Zero files in CamillaDSP (`work/camilladsp`, `0` dirty files) were modified. All four variants are identical `cargo build --release` builds of unmodified `CamillaDSP v4.1.3` (default `websocket` feature), differing solely in `--config patch.crates-io.rubato.path=...`:

| Arm | `rubato v1.0.1` Implementation | Replaced Hot Loops | Dispatch & Thread Safety |
|---|---|---|---|
| **Arm A (Stock)** | Unmodified `HEnquist/rubato@v1.0.1` (`f1207d1c`) | None | Upstream hand-written AVX+FMA `AvxInterpolator` |
| **Arm B1 (Rattle Opt)** | `rattle_adapter.rs` → proved `librubato_rattle.so` (`0` axioms, `0` `ud2`) | `InnerSinc` Cubic & Linear; `InnerPoly` Cubic & Quintic | `is_x86_feature_detected!("avx2")` + stock fallback; `thread_local!` scratch |
| **Arm B2 (Backport)** | `backport_adapter.rs` → pure-Rust Bucket-A AVX+FMA (zero Rattle dep) | `InnerSinc` Cubic & Linear | `is_x86_feature_detected!("avx" && "fma")` + stock fallback; `thread_local!` scratch |
| **Arm `profile`** | Stock `rubato v1.0.1` + `Instant` timing wrapper (`profile_adapter.rs`) | Instrumentation only | Identical to Stock; writes Gate P `kernel_ns` on exit |

Untouched resampling paths (`SincInterpolationType::Quadratic` / CamillaDSP `Balanced`, `Nearest`, `Fft` synchronous resampler, `Poly` Linear/Septic) remain 100% unmodified upstream code. Linkage proof (`ldd`):
- `camilladsp-rattle` links `librubato_rattle.so` (`sha256: c930d682...`).
- `camilladsp-stock`, `camilladsp-backport`, and `camilladsp-profile` have **zero** Rattle library dependency.

## 2. Correctness & Parity

- **Upstream test suites:**
  - `rubato` (`cargo test --release --lib`): **`656 passed, 0 failed`** on Stock, Rattle Opt, and Backport.
  - `CamillaDSP` (`cargo test --release --lib`): **`109 passed, 0 failed`** on Stock, Rattle Opt, and Backport.
- **End-to-end resampled audio parity (120 s stereo `F64_LE` at 44.1 kHz → 96 kHz / 48 kHz, `5,292,000` input frames, `sha256: 1739d636...`):**

| Workload | Output Frames | Rattle vs Stock (`max_abs` / `rmse`) | Backport vs Stock (`max_abs` / `rmse`) | Non-finite |
|---|---:|---|---|---:|
| `accurate_44k_96k` (Cubic, 256-tap) | 11,519,997 | `9.992e-16` / `8.856e-17` | `9.992e-16` / `8.856e-17` | 0 |
| `accurate_44k_48k` (Cubic, 256-tap) | 5,759,997 | `8.882e-16` / `8.686e-17` | `8.882e-16` / `8.686e-17` | 0 |
| `fast_44k_96k` (Linear, 128-tap) | 11,519,995 | `4.441e-16` / `4.724e-17` | `4.441e-16` / `4.724e-17` | 0 |
| `poly_cubic_44k_96k` (AsyncPoly Cubic) | 11,519,993 | `2.220e-16` / `3.218e-17` | `0.000e+00` / `0.000e+00` (`0` ULP) | 0 |
| *Control:* `balanced_44k_96k` (Quadratic) | 11,519,997 | **`0.000e+00` / `0.000e+00` (`0` ULP)** | **`0.000e+00` / `0.000e+00` (`0` ULP)** | 0 |

*Note on `f64` rounding:* Stock `rubato v1.0.1` evaluates four separate 256-tap dot products per channel and fits the cubic polynomial to those four scalars, whereas our combined-sinc Cubic path (matching `rubato v5.1.1`) linearly combines the four sinc rows first and computes one dot product per channel. The two formulations are algebraically identical over $\mathbb{R}/\mathbb{Q}$ and agree to $\le 10^{-15}$ ($\approx 4.5\,\varepsilon_{\text{f64}}$); `max_ulp` is nonzero only at near-zero crossings where $10^{-16}$ vs $0.0$ spans small exponents.

## 3. Benchmark Results (Gates R, P, and M)

**Host:** AMD Ryzen 9 7900X3D (governor: `performance`), Linux `7.3.6-11-omarchy`, `rustc 1.100.1`.  
**Protocol:** Seeded-shuffled interleaved order (`seed=20261221`), 15 rounds, pinned to CPU 0 (`taskset -c 0`). Bootstrap 95% CIs (`10,000` resamples). Hardware PMU counters (`cycles`, `instructions`) via Linux user-space `perf_event_open` (`inherit=1` across CamillaDSP threads, per-run deltas).

### Gate R (Direct `rubato v1.0.1` vs Upstream AVX+FMA, 30 s Stereo) & Gate P (Profiled Share & Amdahl Prediction)

| Workload | Gate R Stock (ms) | Gate R Rattle Opt (95% CI) | Gate R Backport (95% CI) | Gate P Share `f` | Amdahl Pred (Rattle / Backport) |
|---|---:|---:|---:|---:|---:|
| `accurate_44k_96k` (Cubic, 256-tap) | 593.64 | **319.26 ms · 1.86×** `[1.48..2.60]` | 619.47 ms · `0.96×` `[0.74..1.27]` | 92.6% | `1.75×` / `0.96×` |
| `accurate_44k_48k` (Cubic, 256-tap) | 321.10 | **169.17 ms · 1.90×** `[1.43..2.60]` | 353.16 ms · `0.91×` `[0.80..1.37]` | 90.6% | `1.75×` / `0.92×` |
| `fast_44k_96k` (Linear, 128-tap) | 214.92 | **172.00 ms · 1.25×** `[1.22..1.27]` | **188.15 ms · 1.14×** `[1.11..1.16]` | 82.2% | `1.20×` / `1.11×` |
| `poly_cubic_44k_96k` (AsyncPoly Cubic) | 28.68 | 28.91 ms · `0.99×` `[0.72..1.44]` | 27.15 ms · `1.06×` `[0.77..1.49]` | 37.7% | `1.00×` / `1.02×` |
| *Control:* `balanced_44k_96k` (Quadratic) | 370.44 | 372.68 ms · `0.99×` `[0.95..1.02]` | 374.45 ms · `0.99×` `[0.97..1.02]` | 0.0% | `1.00×` / `1.00×` |

### Gate M (End-to-End Unmodified CamillaDSP `RawFile → File`, 120 s Stereo `F64_LE`, CPU 0)

| CamillaDSP Resampler Config | Stock Median (`× RT`) | Rattle Opt Median (95% CI, `× RT`) | Backport Median (95% CI, `× RT`) | Instructions (Stock → Rattle) | IPC (Stock → Rattle) |
|---|---:|---:|---:|---:|---:|
| `AsyncSinc Accurate` (44.1→96 kHz) | 2473.00 ms (48.5×) | **1385.05 ms · 1.79×** `[1.69..2.21]` (**86.6×**) | 2461.81 ms · `1.00×` `[0.90..1.20]` (48.7×) | 28.26B → **15.09B** (`1.87×` fewer) | 2.49 → 2.45 |
| `AsyncSinc Accurate` (44.1→48 kHz) | 1727.41 ms (69.5×) | **1026.55 ms · 1.68×** `[1.64..1.72]` (**116.9×**) | 1850.14 ms · `0.93×` `[0.91..0.95]` (64.9×) | 14.32B → **7.74B** (`1.85×` fewer) | 2.02 → 1.92 |
| `AsyncSinc Fast` (44.1→96 kHz) | 1026.54 ms (116.9×) | **874.55 ms · 1.17×** `[1.16..1.25]` (**137.2×**) | **930.09 ms · 1.10×** `[1.09..1.15]` (**129.0×**) | 10.84B → **10.30B** (`1.05×` fewer) | 2.37 → **2.78** |
| `AsyncPoly Cubic` (44.1→96 kHz) | 269.82 ms (444.7×) | 266.11 ms · `1.01×` `[0.96..1.04]` (450.9×) | 274.74 ms · `0.98×` `[0.92..1.06]` (436.8×) | 2.88B → 2.68B | 3.40 → 3.24 |
| *Control:* `AsyncSinc Balanced` (44.1→96 kHz) | 2342.33 ms (51.2×) | 1859.34 ms · `1.26×` `[0.70..1.39]`* | 2142.93 ms · `1.09×` `[0.71..1.39]`* | **18.62B → 18.62B** (`1.000×`) | 2.24 → 2.27 |

*\*On the untouched `Balanced` control, PMU instructions (`18.623B` vs `18.624B`) and cycles (`8.30B` vs `8.20B`, `1.01×`) are identical across all three arms; the wide wall-time CI `[0.70..1.39]` reflects transient host scheduling noise on CPU 0 during the control block.*

**Prediction vs. measurement:** All ported Gate M results track Gate P Amdahl predictions within 2–4%:
- `accurate_44k_96k`: predicted `1.75×` (Rattle) / `0.96×` (Backport), measured **`1.79×`** / `1.00×`.
- `accurate_44k_48k`: predicted `1.75×` / `0.92×`, measured **`1.68×`** / `0.93×`.
- `fast_44k_96k`: predicted `1.20×` / `1.11×`, measured **`1.17×`** / **`1.10×`**.
- `poly_cubic_44k_96k`: predicted `1.00×` / `1.02×`, measured `1.01×` / `0.98×`.

**Why Rattle Opt beats both stock AVX+FMA and the pure-Rust backport on `Accurate` (Cubic):**
1. **Algorithmic + whole-chunk fusion:** Stock `rubato v1.0.1` executes 8 separate 256-tap dot products per stereo frame via dynamic `Box<dyn SincInterpolator<f64>>` dispatch (with per-call bounds assertions and 2 FMA accumulators). Rattle's `rubato_rattle_sinc_cubic_2ch_block_f64_opt` combines the 4 sinc phases per frame and dots both channels inside a single proved whole-chunk AVX2 loop (`0` `ud2`, `0` bounds checks inside the hot loop), cutting executed instructions by **`1.85–1.87×`** (`28.26B → 15.09B` at 96 kHz).
2. **Why Backport is `~1.0×` on Cubic but `1.10×` on Linear:** Because Rust forbids inlining `#[target_feature(enable = "avx", enable = "fma")]` functions into non-AVX callers, the pure-Rust Bucket-A backport pays 6 per-frame target-feature call boundaries (`4 × accum_avx_f64` + `2 × dot_avx_f64`) plus `combined.fill(0.0)`, offsetting the combined-sinc savings on Cubic (`25.33B` vs `15.09B` instructions for Rattle). On `Fast` (Linear, 128-tap), eliminating `dyn SincInterpolator` vtable dispatch and doubling FMA accumulators from 2 to 4 yields **`1.10×`** in pure Rust and **`1.17×`** (`IPC 2.37 → 2.78`) in Rattle Opt.

## 4. Caveats & Scope

- **Scope of accelerated profiles:** Only `AsyncSinc` `Accurate` (Cubic) and `Fast`/`VeryFast` (Linear, 2ch `f64`), plus `AsyncPoly` `Cubic`/`Quintic`, are accelerated. CamillaDSP's default `Balanced` (`Quadratic`, 192-tap) profile and `Synchronous` (`Fft`, `realfft`/`rustfft`) remain stock upstream code.
- **When resampling dominates:** These measurements use `exampleconfigs/resample_file.yml`-style pure resampling configs (`f = 82–93%` for `AsyncSinc`). In pipelines with heavy multi-channel long FIR convolution (`Conv` / `fftconv`), resampling is a smaller share of total CPU and end-to-end speedup scales down by Amdahl's law.
- **`AsyncPoly Cubic`:** Already runs at ~445× realtime (`f = 37.7%`), so file I/O and CamillaDSP chunk plumbing dominate and end-to-end speedup is `1.01×`.
- **License:** `rubato` is MIT/Apache-2.0; CamillaDSP is GPL-3.0-only OR MPL-2.0.

## 5. Reproduce

```bash
./dsp_flow/rubato/downstream/camilladsp/build
./dsp_flow/rubato/downstream/camilladsp/run --rounds 15 --duration 120 --gate-r-sec 30 --cpu 0
```

Full machine-readable measurements, parity checks, and provenance: [`results.json`](results.json).
