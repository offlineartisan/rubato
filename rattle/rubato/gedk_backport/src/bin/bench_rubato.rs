use std::fs;
use std::hint::black_box;
use std::path::PathBuf;
use std::time::Instant;

use rubato_gedk::dsp::{
    Async, Fft, FixedAsync, FixedSync, InterleavedOwned, InterleavedSlice, PolynomialDegree,
    Resampler, SincInterpolationParameters, SincInterpolationType, WindowFunction, parse_f32_le,
    parse_f64_le, poly_interp_cubic_f32, poly_interp_cubic_f64, poly_interp_quintic_f64,
    sinc_accumulate_scaled_f32, sinc_accumulate_scaled_f64, sinc_dot_f32, sinc_dot_f64,
};

const WARMUP: usize = 8;
const ROUNDS: usize = 35;

fn oracle_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../oracle")
}

fn load_f32(rel: &str) -> Vec<f32> {
    parse_f32_le(&fs::read(oracle_dir().join(rel)).expect("read oracle f32"))
}

fn load_f64(rel: &str) -> Vec<f64> {
    parse_f64_le(&fs::read(oracle_dir().join(rel)).expect("read oracle f64"))
}

fn percentile_us(sorted_ns: &[u64], num: usize, den: usize) -> f64 {
    let idx = ((sorted_ns.len() - 1) * num) / den;
    sorted_ns[idx] as f64 / 1_000.0
}

fn bench_case<F: FnMut() -> f64>(
    name: &str,
    frames: usize,
    channels: usize,
    mut f: F,
) -> (f64, f64, f64) {
    for _ in 0..WARMUP {
        assert!(black_box(f()).is_finite());
    }
    let mut times_ns = Vec::with_capacity(ROUNDS);
    let mut sink = 0.0f64;
    for _ in 0..ROUNDS {
        let t0 = Instant::now();
        sink += black_box(f());
        let dt = t0.elapsed().as_nanos() as u64;
        times_ns.push(dt);
    }
    black_box(sink);
    times_ns.sort_unstable();
    let med_us = percentile_us(&times_ns, 1, 2);
    let p99_us = percentile_us(&times_ns, 99, 100);
    let mframes_s = (frames as f64) / med_us;
    let msamples_s = ((frames * channels) as f64) / med_us;
    println!(
        "{:<44} med={:>9.2} us  p99={:>9.2} us  {:>7.3} MF/s  {:>7.3} MS/s",
        name, med_us, p99_us, mframes_s, msamples_s
    );
    (med_us, p99_us, mframes_s)
}

fn bench_resampler_f32<R: Resampler<f32>>(
    name: &str,
    input_rel: &str,
    frames: usize,
    channels: usize,
    mut resampler: R,
) {
    let input = load_f32(input_rel);
    let needed = resampler.process_all_needed_output_len(frames);
    let mut out = InterleavedOwned::<f32>::new(0.0, channels, needed);
    let in_view = InterleavedSlice::new(&input, channels, frames).unwrap();
    bench_case(name, frames, channels, || {
        resampler.reset();
        let mut out_view = out.as_adapter_mut();
        let (_, n_out) = resampler
            .process_all_into_buffer(&in_view, &mut out_view, frames, None)
            .unwrap();
        out_view.data()[n_out / 2] as f64
    });
}

fn bench_resampler_f64<R: Resampler<f64>>(
    name: &str,
    input_rel: &str,
    frames: usize,
    channels: usize,
    mut resampler: R,
) {
    let input = load_f64(input_rel);
    let needed = resampler.process_all_needed_output_len(frames);
    let mut out = InterleavedOwned::<f64>::new(0.0, channels, needed);
    let in_view = InterleavedSlice::new(&input, channels, frames).unwrap();
    bench_case(name, frames, channels, || {
        resampler.reset();
        let mut out_view = out.as_adapter_mut();
        let (_, n_out) = resampler
            .process_all_into_buffer(&in_view, &mut out_view, frames, None)
            .unwrap();
        out_view.data()[n_out / 2]
    });
}

fn main() {
    println!(
        "rubato_gedk pinned baseline benchmark (warmup={WARMUP}, rounds={ROUNDS}, preallocated buffers)\n"
    );

    let p_cubic = SincInterpolationParameters {
        sinc_len: 256,
        f_cutoff: None,
        oversampling_factor: 128,
        interpolation: SincInterpolationType::Cubic,
        window: WindowFunction::BlackmanHarris2,
    };
    let p_linear = SincInterpolationParameters {
        sinc_len: 256,
        f_cutoff: None,
        oversampling_factor: 256,
        interpolation: SincInterpolationType::Linear,
        window: WindowFunction::BlackmanHarris2,
    };
    const MAX_REL: f64 = 1.1;
    const CHUNK: usize = 1024;
    const N_STD: usize = 8192;
    const N_LONG: usize = 65536;

    println!("=== End-to-end resampler workloads ===");
    bench_resampler_f32(
        "sinc_cubic_44100_48000_f32_2ch_8192",
        "inputs/multitone_44100_f32_2ch_8192.bin",
        N_STD,
        2,
        Async::<f32>::new_sinc(
            48000.0 / 44100.0,
            MAX_REL,
            &p_cubic,
            CHUNK,
            2,
            FixedAsync::Input,
        )
        .unwrap(),
    );
    bench_resampler_f64(
        "sinc_cubic_44100_48000_f64_2ch_8192",
        "inputs/multitone_44100_f64_2ch_8192.bin",
        N_STD,
        2,
        Async::<f64>::new_sinc(
            48000.0 / 44100.0,
            MAX_REL,
            &p_cubic,
            CHUNK,
            2,
            FixedAsync::Input,
        )
        .unwrap(),
    );
    bench_resampler_f64(
        "sinc_cubic_44100_48000_f64_1ch_8192",
        "inputs/multitone_44100_f64_1ch_8192.bin",
        N_STD,
        1,
        Async::<f64>::new_sinc(
            48000.0 / 44100.0,
            MAX_REL,
            &p_cubic,
            CHUNK,
            1,
            FixedAsync::Input,
        )
        .unwrap(),
    );
    bench_resampler_f64(
        "sinc_linear_44100_48000_f64_2ch_8192",
        "inputs/multitone_44100_f64_2ch_8192.bin",
        N_STD,
        2,
        Async::<f64>::new_sinc(
            48000.0 / 44100.0,
            MAX_REL,
            &p_linear,
            CHUNK,
            2,
            FixedAsync::Input,
        )
        .unwrap(),
    );
    bench_resampler_f32(
        "sinc_cubic_44100_48000_f32_2ch_65536",
        "inputs/long65536_44100_f32_2ch.bin",
        N_LONG,
        2,
        Async::<f32>::new_sinc(
            48000.0 / 44100.0,
            MAX_REL,
            &p_cubic,
            CHUNK,
            2,
            FixedAsync::Input,
        )
        .unwrap(),
    );
    bench_resampler_f64(
        "sinc_cubic_44100_48000_f64_2ch_65536",
        "inputs/long65536_44100_f64_2ch.bin",
        N_LONG,
        2,
        Async::<f64>::new_sinc(
            48000.0 / 44100.0,
            MAX_REL,
            &p_cubic,
            CHUNK,
            2,
            FixedAsync::Input,
        )
        .unwrap(),
    );
    bench_resampler_f64(
        "fft_both_44100_48000_f64_2ch_8192",
        "inputs/multitone_44100_f64_2ch_8192.bin",
        N_STD,
        2,
        Fft::<f64>::new(44100, 48000, CHUNK, 2, FixedSync::Both).unwrap(),
    );
    bench_resampler_f64(
        "fft_input_44100_48000_f64_2ch_8192",
        "inputs/multitone_44100_f64_2ch_8192.bin",
        N_STD,
        2,
        Fft::<f64>::new(44100, 48000, CHUNK, 2, FixedSync::Input).unwrap(),
    );
    bench_resampler_f32(
        "fft_both_48000_44100_f32_2ch_8192",
        "inputs/multitone_48000_f32_2ch_8192.bin",
        N_STD,
        2,
        Fft::<f32>::new(48000, 44100, CHUNK, 2, FixedSync::Both).unwrap(),
    );
    bench_resampler_f64(
        "fft_both_44100_48000_f64_2ch_65536",
        "inputs/long65536_44100_f64_2ch.bin",
        N_LONG,
        2,
        Fft::<f64>::new(44100, 48000, CHUNK, 2, FixedSync::Both).unwrap(),
    );
    bench_resampler_f64(
        "poly_cubic_44100_48000_f64_2ch_8192",
        "inputs/multitone_44100_f64_2ch_8192.bin",
        N_STD,
        2,
        Async::<f64>::new_poly(
            48000.0 / 44100.0,
            MAX_REL,
            PolynomialDegree::Cubic,
            CHUNK,
            2,
            FixedAsync::Input,
        )
        .unwrap(),
    );
    bench_resampler_f32(
        "poly_cubic_48000_44100_f32_2ch_8192",
        "inputs/multitone_48000_f32_2ch_8192.bin",
        N_STD,
        2,
        Async::<f32>::new_poly(
            44100.0 / 48000.0,
            MAX_REL,
            PolynomialDegree::Cubic,
            CHUNK,
            2,
            FixedAsync::Input,
        )
        .unwrap(),
    );
    bench_resampler_f64(
        "poly_quintic_44100_48000_f64_1ch_8192",
        "inputs/multitone_44100_f64_1ch_8192.bin",
        N_STD,
        1,
        Async::<f64>::new_poly(
            48000.0 / 44100.0,
            MAX_REL,
            PolynomialDegree::Quintic,
            CHUNK,
            1,
            FixedAsync::Input,
        )
        .unwrap(),
    );
    bench_resampler_f64(
        "poly_cubic_44100_48000_f64_2ch_65536",
        "inputs/long65536_44100_f64_2ch.bin",
        N_LONG,
        2,
        Async::<f64>::new_poly(
            48000.0 / 44100.0,
            MAX_REL,
            PolynomialDegree::Cubic,
            CHUNK,
            2,
            FixedAsync::Input,
        )
        .unwrap(),
    );

    println!("\n=== Isolated hot-kernel micro-benchmarks (16384 ops) ===");
    const ITERS: usize = 16384;
    let wave_f32: Vec<f32> = (0..1024).map(|i| (i as f32 * 0.03).sin()).collect();
    let sinc_f32: Vec<f32> = (0..256).map(|i| (i as f32 * 0.07).cos() * 0.01).collect();
    let mut acc_f32 = vec![0.0f32; 256];
    let wave_f64: Vec<f64> = (0..1024).map(|i| (i as f64 * 0.03).sin()).collect();
    let sinc_f64: Vec<f64> = (0..256).map(|i| (i as f64 * 0.07).cos() * 0.01).collect();
    let mut acc_f64 = vec![0.0f64; 256];

    bench_case("kernel_sinc_dot_f32_256", ITERS, 1, || {
        let mut s = 0.0f32;
        for i in 0..ITERS {
            s += sinc_dot_f32(black_box(&wave_f32), i & 511, black_box(&sinc_f32));
        }
        s as f64
    });
    bench_case("kernel_sinc_dot_f64_256", ITERS, 1, || {
        let mut s = 0.0f64;
        for i in 0..ITERS {
            s += sinc_dot_f64(black_box(&wave_f64), i & 511, black_box(&sinc_f64));
        }
        s
    });
    bench_case("kernel_sinc_accum_f32_256", ITERS, 1, || {
        acc_f32.fill(0.0);
        for i in 0..ITERS {
            let scale = ((i & 15) as f32) * 0.01;
            sinc_accumulate_scaled_f32(black_box(&mut acc_f32), scale, black_box(&sinc_f32));
        }
        acc_f32[0] as f64
    });
    bench_case("kernel_sinc_accum_f64_256", ITERS, 1, || {
        acc_f64.fill(0.0);
        for i in 0..ITERS {
            let scale = ((i & 15) as f64) * 0.01;
            sinc_accumulate_scaled_f64(black_box(&mut acc_f64), scale, black_box(&sinc_f64));
        }
        acc_f64[0]
    });
    bench_case("kernel_poly_cubic_f32", ITERS, 1, || {
        let mut s = 0.0f32;
        for i in 0..ITERS {
            let idx = i & 511;
            s += poly_interp_cubic_f32(0.37, black_box(&wave_f32[idx..idx + 4]));
        }
        s as f64
    });
    bench_case("kernel_poly_cubic_f64", ITERS, 1, || {
        let mut s = 0.0f64;
        for i in 0..ITERS {
            let idx = i & 511;
            s += poly_interp_cubic_f64(0.37, black_box(&wave_f64[idx..idx + 4]));
        }
        s
    });
    bench_case("kernel_poly_quintic_f64", ITERS, 1, || {
        let mut s = 0.0f64;
        for i in 0..ITERS {
            let idx = i & 511;
            s += poly_interp_quintic_f64(0.37, black_box(&wave_f64[idx..idx + 6]));
        }
        s
    });
}
