# Rattle DSP Flow Ledger — `rubato`

- **Upstream:** `HEnquist/rubato` (v5.1.1, commit `f53bb00568ebae54d14a036ef5f344266e2b18f6`), MIT / Apache-2.0
- **Target hardware:** `x86_64-linux`
- **Locked numerical contract:** **Regime B** (`0 ULP` Rattle vs pure-Rust; frozen `f32`/`f64` baselines for `Async::new_sinc` Cubic/Linear, `Fft::new` Both/Input, and `Async::new_poly` Cubic/Quintic across 23 cases).

## Stage 1 — Oracle Freeze
- **Status:** `done` (delegated to [stage1-oracle: rubato](t3-thread://v2/1b5c15e2-c8bc-4fd4-a262-ad855a7ed409/thread:delegated-task:command%3Amcp%3A96770c81-b5c7-41b6-8bb0-f05d99b43fa3%3Adelegate-task%3A72bfa51d-6e7b-4f22-b677-abd18a16d4b4))
- **Upstream tests:** `820` unit + `7` doc-tests passed, `0` failed (`cargo test --release`)
- **Fixtures:** 11 inputs + 23 goldens (up to 65,536 frames), 35/35 SHA-256 verified under `dsp_flow/rubato/oracle/` (`manifest.json`, `sha256sums.txt`), `0` NaN/Inf, exact `+0.0` on silence.

## Stage 2 — GEDK Pure-Rust Port
- **Status:** `done` (delegated to [stage2-gedk: rubato](t3-thread://v2/1b5c15e2-c8bc-4fd4-a262-ad855a7ed409/thread:delegated-task:command%3Amcp%3A96770c81-b5c7-41b6-8bb0-f05d99b43fa3%3Adelegate-task%3Adc4300f7-c22a-4965-8c07-d85bed494a56))
- **Parity:** `3/3` tests passed covering all **23/23** golden files: **`0 ULP`** on all 17 Sinc/Poly/Silence cases, `<= 8.05e-16` on all `f64` FFT cases and `1.79e-7` on `f32` FFT (self-contained mixed-radix + Bluestein `RealFft`, zero extra crates.io deps), `0` NaN/Inf.
- **Snapshot:** `gedk_app/orig_snapshot/dsp.rs` (`cmp -s` verified).
- **Pinned baseline (`taskset -c 0`, 35 rounds):** `sinc_cubic_f32_2ch_65k = 7397.7 us`, `sinc_cubic_f64_2ch_65k = 11489.4 us`, `fft_both_f64_2ch_65k = 2648.2 us`, `poly_cubic_f64_2ch_65k = 504.7 us`.

## Stage 3 — Proved Rattle Baseline
- **Status:** `done` (delegated to [rattle-dsp-flow: rubato (Stages 3-6)](t3-thread://v2/1b5c15e2-c8bc-4fd4-a262-ad855a7ed409/thread:delegated-task:command%3Amcp%3A96770c81-b5c7-41b6-8bb0-f05d99b43fa3%3Adelegate-task%3Ac6de6616-cdce-447b-a188-a249aa7daff0) + Lead verification)
- **Crates (`prototypes/rubato/`):** `//rubato/base:rubato_base` (`#![total]`, `proved = True`, **0 axioms / 0 postulates / 0 sorry / 0 admit / 0 unproved**), `//rubato:librubato_rattle.so` (`o3 = True`, `whole_program = True`, `-fuse-ld=bfd`).
- **Kernels & Theorems:** Sinc dot/accumulate, cubic/quintic polynomial interpolation, and FFT butterfly kernels; mechanized `ℚ` proofs in `RubatoTheorems.antt`.
- **Planted-bug check:** Planted bug in `rubato_base` rejected by `bazel test //rubato/base:rubato_base_test --nocache_test_results` and restored.

## Stage 4 — Proved Rattle Optimization
- **Status:** `done`
- **Crate (`prototypes/rubato/opt/`):** `//rubato/opt:rubato_opt` (`#![total]`, `proved = True`, **0 axioms**), lane-exact IEEE-754 `f32x8`/`f64x4` AVX2 SIMD specs/proofs (`specs/Lib.antt` + `proofs/Lib.antt`) across whole-chunk Sinc, FFT, and Polynomial resampling kernels.
- **Planted-bug check:** `rubato_opt::cmul_re_f64x4` sign inversion rejected at proof-check time by `bazel test //rubato/opt:rubato_opt_test --nocache_test_results` and restored.
- **Disassembly audit (`objdump -d librubato_rattle.so`):** `3,933` `ymm` + `7,988` `xmm` SIMD instructions, **`0` `ud2` in hot kernels** (only the 2 runtime `_overflow`/`_panic` stubs).

## Stage 5 — Backport & 3-Way Benchmark
- **Status:** `done`
- **Parity:** `3/3` tests covering all `23/23` frozen goldens (`0 ULP` on all Sinc/Poly/Silence cases, exact FFT parity, `0` NaN/Inf) across default zero-Rattle pure Rust and all 4 `RUBATO_RATTLE` modes (`rust`, `base`, `opt`, `all`).
- **3-way pinned benchmark (`taskset -c 0`, 15 interleaved rounds, `dsp_flow/rubato/bench/{timings.csv,run.json}`):**
  - `fft_both_44100_48000_f64_2ch_65536`: `4582.93 → 2475.49 → 4286.11 us` (**`1.85×`** Rattle Opt / `1.07×` backport)
  - `sinc_cubic_44100_48000_f32_2ch_65536`: `10172.99 → 5542.87 → 9974.02 us` (**`1.84×`** Rattle Opt / `1.02×` backport)
  - `sinc_cubic_44100_48000_f64_2ch_65536`: `16722.60 → 9337.08 → 17076.42 us` (**`1.79×`** Rattle Opt)
  - `sinc_cubic_44100_48000_f64_2ch_8192`: `2233.60 → 1298.79 → 2267.86 us` (**`1.72×`** Rattle Opt)
  - `fft_both_44100_48000_f64_2ch_8192`: `528.90 → 339.78 → 589.45 us` (**`1.56×`** Rattle Opt)
  - `sinc_linear_44100_48000_f64_2ch_8192`: `1262.04 → 861.39 → 1288.97 us` (**`1.47×`** Rattle Opt)
  - `poly_cubic_44100_48000_f64_2ch_65536`: `830.89 → 593.15 → 893.26 us` (**`1.40×`** Rattle Opt)
  - `kernel_sinc_accum_f64_256`: `598.74 → 433.44 us` (**`1.38×`** backport; single-call micro-kernel avoids FFI overhead)

## Stage 6 — Final Check
- **Status:** `done`
- **Gate:** `./dsp_flow/rubato/check` exited `0` (0 axioms, `bazel test //rubato/... --nocache_test_results`, default zero-Rattle `--offline`, all 4 `RUBATO_RATTLE` modes, `orig_snapshot/dsp.rs` intact).
