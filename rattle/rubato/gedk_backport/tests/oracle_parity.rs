use std::collections::BTreeSet;
use std::fs;
use std::path::PathBuf;

use rubato_gedk::dsp::{
    Async, ComplexFft, Fft, FixedAsync, FixedSync, InterleavedSlice, PolynomialDegree, RealFft,
    Resampler, SincInterpolationParameters, SincInterpolationType, WindowFunction, parse_f32_le,
    parse_f64_le,
};
use rubato_gedk::ui::RubatoView;

fn oracle_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../oracle")
}

fn load_f32(rel: &str) -> Vec<f32> {
    parse_f32_le(&fs::read(oracle_dir().join(rel)).expect("read oracle f32"))
}

fn load_f64(rel: &str) -> Vec<f64> {
    parse_f64_le(&fs::read(oracle_dir().join(rel)).expect("read oracle f64"))
}

fn ulp_diff_f32(a: f32, b: f32) -> u32 {
    if a.is_nan() || b.is_nan() {
        return u32::MAX;
    }
    let ua = a.to_bits();
    let ub = b.to_bits();
    // Exact bit check distinguishes +0.0 from -0.0.
    if ua == ub {
        return 0;
    }
    let ia = if (ua & 0x8000_0000) != 0 {
        0x8000_0000u32.wrapping_sub(ua) as i32
    } else {
        ua as i32
    };
    let ib = if (ub & 0x8000_0000) != 0 {
        0x8000_0000u32.wrapping_sub(ub) as i32
    } else {
        ub as i32
    };
    ia.abs_diff(ib)
}

fn ulp_diff_f64(a: f64, b: f64) -> u64 {
    if a.is_nan() || b.is_nan() {
        return u64::MAX;
    }
    let ua = a.to_bits();
    let ub = b.to_bits();
    if ua == ub {
        return 0;
    }
    let ia = if (ua & 0x8000_0000_0000_0000) != 0 {
        0x8000_0000_0000_0000u64.wrapping_sub(ua) as i64
    } else {
        ua as i64
    };
    let ib = if (ub & 0x8000_0000_0000_0000) != 0 {
        0x8000_0000_0000_0000u64.wrapping_sub(ub) as i64
    } else {
        ub as i64
    };
    ia.abs_diff(ib)
}

struct ParityRow {
    name: String,
    kind: &'static str,
    elem: &'static str,
    channels: usize,
    out_frames: usize,
    max_abs: f64,
    max_ulp: u64,
    nan_count: usize,
    inf_count: usize,
    neg_zero_count: usize,
    exact_zero_required: bool,
    limit_abs: Option<f64>,
    limit_ulp: Option<u64>,
}

fn eval_f32(
    name: &str,
    kind: &'static str,
    channels: usize,
    input_frames: usize,
    expected_out_frames: usize,
    input_rel: &str,
    golden_rel: &str,
    exact_zero_required: bool,
    limit_abs: Option<f64>,
    limit_ulp: Option<u64>,
    mut resampler: impl Resampler<f32>,
) -> ParityRow {
    let input = load_f32(input_rel);
    let golden = load_f32(golden_rel);
    assert_eq!(input.len(), input_frames * channels, "{name}: input len");
    assert_eq!(
        golden.len(),
        expected_out_frames * channels,
        "{name}: golden len"
    );

    let in_view = InterleavedSlice::new(&input, channels, input_frames).unwrap();
    let out = resampler.process_all(&in_view, input_frames, None).unwrap();
    assert_eq!(out.channels(), channels, "{name}: output channels");
    assert_eq!(out.frames(), expected_out_frames, "{name}: output frames");

    let actual = out.as_slice();
    assert_eq!(actual.len(), golden.len(), "{name}: output len");

    let mut max_abs = 0.0f64;
    let mut max_ulp = 0u64;
    let mut nan_count = 0usize;
    let mut inf_count = 0usize;
    let mut neg_zero_count = 0usize;

    for (&a, &g) in actual.iter().zip(golden.iter()) {
        if a.is_nan() {
            nan_count += 1;
        } else if a.is_infinite() {
            inf_count += 1;
        }
        if a.to_bits() == 0x8000_0000u32 {
            neg_zero_count += 1;
        }
        if exact_zero_required {
            assert_eq!(
                a.to_bits(),
                0u32,
                "{name}: expected exact +0.0, got bits {:#010x}",
                a.to_bits()
            );
        }
        let abs = (a as f64 - g as f64).abs();
        if abs > max_abs {
            max_abs = abs;
        }
        let ulp = ulp_diff_f32(a, g) as u64;
        if ulp > max_ulp {
            max_ulp = ulp;
        }
    }

    assert_eq!(nan_count, 0, "{name}: NaN detected");
    assert_eq!(inf_count, 0, "{name}: Inf detected");
    if let Some(lim) = limit_ulp {
        assert!(
            max_ulp <= lim,
            "{name}: max_ulp {max_ulp} > limit {lim} (max_abs={max_abs:.3e})"
        );
    }
    if let Some(lim) = limit_abs {
        assert!(
            max_abs <= lim,
            "{name}: max_abs {max_abs:.3e} > limit {lim:.3e} (max_ulp={max_ulp})"
        );
    }

    ParityRow {
        name: name.to_string(),
        kind,
        elem: "f32",
        channels,
        out_frames: out.frames(),
        max_abs,
        max_ulp,
        nan_count,
        inf_count,
        neg_zero_count,
        exact_zero_required,
        limit_abs,
        limit_ulp,
    }
}

fn eval_f64(
    name: &str,
    kind: &'static str,
    channels: usize,
    input_frames: usize,
    expected_out_frames: usize,
    input_rel: &str,
    golden_rel: &str,
    exact_zero_required: bool,
    limit_abs: Option<f64>,
    limit_ulp: Option<u64>,
    mut resampler: impl Resampler<f64>,
) -> ParityRow {
    let input = load_f64(input_rel);
    let golden = load_f64(golden_rel);
    assert_eq!(input.len(), input_frames * channels, "{name}: input len");
    assert_eq!(
        golden.len(),
        expected_out_frames * channels,
        "{name}: golden len"
    );

    let in_view = InterleavedSlice::new(&input, channels, input_frames).unwrap();
    let out = resampler.process_all(&in_view, input_frames, None).unwrap();
    assert_eq!(out.channels(), channels, "{name}: output channels");
    assert_eq!(out.frames(), expected_out_frames, "{name}: output frames");

    let actual = out.as_slice();
    assert_eq!(actual.len(), golden.len(), "{name}: output len");

    let mut max_abs = 0.0f64;
    let mut max_ulp = 0u64;
    let mut nan_count = 0usize;
    let mut inf_count = 0usize;
    let mut neg_zero_count = 0usize;

    for (&a, &g) in actual.iter().zip(golden.iter()) {
        if a.is_nan() {
            nan_count += 1;
        } else if a.is_infinite() {
            inf_count += 1;
        }
        if a.to_bits() == 0x8000_0000_0000_0000u64 {
            neg_zero_count += 1;
        }
        if exact_zero_required {
            assert_eq!(
                a.to_bits(),
                0u64,
                "{name}: expected exact +0.0, got bits {:#018x}",
                a.to_bits()
            );
        }
        let abs = (a - g).abs();
        if abs > max_abs {
            max_abs = abs;
        }
        let ulp = ulp_diff_f64(a, g);
        if ulp > max_ulp {
            max_ulp = ulp;
        }
    }

    assert_eq!(nan_count, 0, "{name}: NaN detected");
    assert_eq!(inf_count, 0, "{name}: Inf detected");
    if let Some(lim) = limit_ulp {
        assert!(
            max_ulp <= lim,
            "{name}: max_ulp {max_ulp} > limit {lim} (max_abs={max_abs:.3e})"
        );
    }
    if let Some(lim) = limit_abs {
        assert!(
            max_abs <= lim,
            "{name}: max_abs {max_abs:.3e} > limit {lim:.3e} (max_ulp={max_ulp})"
        );
    }

    ParityRow {
        name: name.to_string(),
        kind,
        elem: "f64",
        channels,
        out_frames: out.frames(),
        max_abs,
        max_ulp,
        nan_count,
        inf_count,
        neg_zero_count,
        exact_zero_required,
        limit_abs,
        limit_ulp,
    }
}

#[test]
fn oracle_parity_all_23_cases() {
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

    let rows = vec![
        // 1. Sinc (7 cases) — require exact 0 ULP
        eval_f32(
            "sinc_cubic_44100_to_48000_f32_2ch",
            "sinc",
            2,
            N_STD,
            8917,
            "inputs/multitone_44100_f32_2ch_8192.bin",
            "golden/sinc_cubic_44100_to_48000_f32_2ch.bin",
            false,
            None,
            Some(0),
            Async::<f32>::new_sinc(
                48000.0 / 44100.0,
                MAX_REL,
                &p_cubic,
                CHUNK,
                2,
                FixedAsync::Input,
            )
            .unwrap(),
        ),
        eval_f64(
            "sinc_cubic_44100_to_48000_f64_2ch",
            "sinc",
            2,
            N_STD,
            8917,
            "inputs/multitone_44100_f64_2ch_8192.bin",
            "golden/sinc_cubic_44100_to_48000_f64_2ch.bin",
            false,
            None,
            Some(0),
            Async::<f64>::new_sinc(
                48000.0 / 44100.0,
                MAX_REL,
                &p_cubic,
                CHUNK,
                2,
                FixedAsync::Input,
            )
            .unwrap(),
        ),
        eval_f32(
            "sinc_cubic_48000_to_44100_f32_2ch",
            "sinc",
            2,
            N_STD,
            7527,
            "inputs/multitone_48000_f32_2ch_8192.bin",
            "golden/sinc_cubic_48000_to_44100_f32_2ch.bin",
            false,
            None,
            Some(0),
            Async::<f32>::new_sinc(
                44100.0 / 48000.0,
                MAX_REL,
                &p_cubic,
                CHUNK,
                2,
                FixedAsync::Input,
            )
            .unwrap(),
        ),
        eval_f64(
            "sinc_cubic_48000_to_44100_f64_2ch",
            "sinc",
            2,
            N_STD,
            7527,
            "inputs/multitone_48000_f64_2ch_8192.bin",
            "golden/sinc_cubic_48000_to_44100_f64_2ch.bin",
            false,
            None,
            Some(0),
            Async::<f64>::new_sinc(
                44100.0 / 48000.0,
                MAX_REL,
                &p_cubic,
                CHUNK,
                2,
                FixedAsync::Input,
            )
            .unwrap(),
        ),
        eval_f64(
            "sinc_cubic_44100_to_48000_f64_1ch",
            "sinc",
            1,
            N_STD,
            8917,
            "inputs/multitone_44100_f64_1ch_8192.bin",
            "golden/sinc_cubic_44100_to_48000_f64_1ch.bin",
            false,
            None,
            Some(0),
            Async::<f64>::new_sinc(
                48000.0 / 44100.0,
                MAX_REL,
                &p_cubic,
                CHUNK,
                1,
                FixedAsync::Input,
            )
            .unwrap(),
        ),
        eval_f32(
            "sinc_cubic_48000_to_44100_f32_1ch",
            "sinc",
            1,
            N_STD,
            7527,
            "inputs/multitone_48000_f32_1ch_8192.bin",
            "golden/sinc_cubic_48000_to_44100_f32_1ch.bin",
            false,
            None,
            Some(0),
            Async::<f32>::new_sinc(
                44100.0 / 48000.0,
                MAX_REL,
                &p_cubic,
                CHUNK,
                1,
                FixedAsync::Input,
            )
            .unwrap(),
        ),
        eval_f64(
            "sinc_linear_44100_to_48000_f64_2ch",
            "sinc",
            2,
            N_STD,
            8917,
            "inputs/multitone_44100_f64_2ch_8192.bin",
            "golden/sinc_linear_44100_to_48000_f64_2ch.bin",
            false,
            None,
            Some(0),
            Async::<f64>::new_sinc(
                48000.0 / 44100.0,
                MAX_REL,
                &p_linear,
                CHUNK,
                2,
                FixedAsync::Input,
            )
            .unwrap(),
        ),
        // 2. FFT (3 cases) — <= 1e-13 f64 / <= 1e-6 f32
        eval_f64(
            "fft_both_44100_to_48000_f64_2ch",
            "fft",
            2,
            N_STD,
            8917,
            "inputs/multitone_44100_f64_2ch_8192.bin",
            "golden/fft_both_44100_to_48000_f64_2ch.bin",
            false,
            Some(1e-13),
            None,
            Fft::<f64>::new(44100, 48000, CHUNK, 2, FixedSync::Both).unwrap(),
        ),
        eval_f64(
            "fft_input_44100_to_48000_f64_2ch",
            "fft",
            2,
            N_STD,
            8917,
            "inputs/multitone_44100_f64_2ch_8192.bin",
            "golden/fft_input_44100_to_48000_f64_2ch.bin",
            false,
            Some(1e-13),
            None,
            Fft::<f64>::new(44100, 48000, CHUNK, 2, FixedSync::Input).unwrap(),
        ),
        eval_f32(
            "fft_both_48000_to_44100_f32_2ch",
            "fft",
            2,
            N_STD,
            7527,
            "inputs/multitone_48000_f32_2ch_8192.bin",
            "golden/fft_both_48000_to_44100_f32_2ch.bin",
            false,
            Some(1e-6),
            None,
            Fft::<f32>::new(48000, 44100, CHUNK, 2, FixedSync::Both).unwrap(),
        ),
        // 3. Poly (3 cases) — require exact 0 ULP
        eval_f64(
            "poly_cubic_44100_to_48000_f64_2ch",
            "poly",
            2,
            N_STD,
            8917,
            "inputs/multitone_44100_f64_2ch_8192.bin",
            "golden/poly_cubic_44100_to_48000_f64_2ch.bin",
            false,
            None,
            Some(0),
            Async::<f64>::new_poly(
                48000.0 / 44100.0,
                MAX_REL,
                PolynomialDegree::Cubic,
                CHUNK,
                2,
                FixedAsync::Input,
            )
            .unwrap(),
        ),
        eval_f32(
            "poly_cubic_48000_to_44100_f32_2ch",
            "poly",
            2,
            N_STD,
            7527,
            "inputs/multitone_48000_f32_2ch_8192.bin",
            "golden/poly_cubic_48000_to_44100_f32_2ch.bin",
            false,
            None,
            Some(0),
            Async::<f32>::new_poly(
                44100.0 / 48000.0,
                MAX_REL,
                PolynomialDegree::Cubic,
                CHUNK,
                2,
                FixedAsync::Input,
            )
            .unwrap(),
        ),
        eval_f64(
            "poly_quintic_44100_to_48000_f64_1ch",
            "poly",
            1,
            N_STD,
            8917,
            "inputs/multitone_44100_f64_1ch_8192.bin",
            "golden/poly_quintic_44100_to_48000_f64_1ch.bin",
            false,
            None,
            Some(0),
            Async::<f64>::new_poly(
                48000.0 / 44100.0,
                MAX_REL,
                PolynomialDegree::Quintic,
                CHUNK,
                1,
                FixedAsync::Input,
            )
            .unwrap(),
        ),
        // 4. Edge silence (3 cases) — exact +0.0 & 0 ULP
        eval_f64(
            "edge_silence_sinc_44100_to_48000_f64_2ch",
            "edge_silence",
            2,
            N_STD,
            8917,
            "inputs/silence_f64_2ch_8192.bin",
            "golden/edge_silence_sinc_44100_to_48000_f64_2ch.bin",
            true,
            None,
            Some(0),
            Async::<f64>::new_sinc(
                48000.0 / 44100.0,
                MAX_REL,
                &p_cubic,
                CHUNK,
                2,
                FixedAsync::Input,
            )
            .unwrap(),
        ),
        eval_f64(
            "edge_silence_fft_44100_to_48000_f64_2ch",
            "edge_silence",
            2,
            N_STD,
            8917,
            "inputs/silence_f64_2ch_8192.bin",
            "golden/edge_silence_fft_44100_to_48000_f64_2ch.bin",
            true,
            None,
            Some(0),
            Fft::<f64>::new(44100, 48000, CHUNK, 2, FixedSync::Both).unwrap(),
        ),
        eval_f32(
            "edge_silence_poly_44100_to_48000_f32_2ch",
            "edge_silence",
            2,
            N_STD,
            8917,
            "inputs/silence_f32_2ch_8192.bin",
            "golden/edge_silence_poly_44100_to_48000_f32_2ch.bin",
            true,
            None,
            Some(0),
            Async::<f32>::new_poly(
                48000.0 / 44100.0,
                MAX_REL,
                PolynomialDegree::Cubic,
                CHUNK,
                2,
                FixedAsync::Input,
            )
            .unwrap(),
        ),
        // 5. Edge impulse (3 cases)
        eval_f64(
            "edge_impulse_sinc_44100_to_48000_f64_1ch",
            "edge_impulse",
            1,
            N_STD,
            8917,
            "inputs/impulse512_f64_1ch_8192.bin",
            "golden/edge_impulse_sinc_44100_to_48000_f64_1ch.bin",
            false,
            None,
            Some(0),
            Async::<f64>::new_sinc(
                48000.0 / 44100.0,
                MAX_REL,
                &p_cubic,
                CHUNK,
                1,
                FixedAsync::Input,
            )
            .unwrap(),
        ),
        eval_f64(
            "edge_impulse_fft_44100_to_48000_f64_1ch",
            "edge_impulse",
            1,
            N_STD,
            8917,
            "inputs/impulse512_f64_1ch_8192.bin",
            "golden/edge_impulse_fft_44100_to_48000_f64_1ch.bin",
            false,
            Some(1e-13),
            None,
            Fft::<f64>::new(44100, 48000, CHUNK, 1, FixedSync::Both).unwrap(),
        ),
        eval_f64(
            "edge_impulse_poly_44100_to_48000_f64_1ch",
            "edge_impulse",
            1,
            N_STD,
            8917,
            "inputs/impulse512_f64_1ch_8192.bin",
            "golden/edge_impulse_poly_44100_to_48000_f64_1ch.bin",
            false,
            None,
            Some(0),
            Async::<f64>::new_poly(
                48000.0 / 44100.0,
                MAX_REL,
                PolynomialDegree::Cubic,
                CHUNK,
                1,
                FixedAsync::Input,
            )
            .unwrap(),
        ),
        // 6. Edge long horizon 65,536 frames (4 cases)
        eval_f32(
            "edge_long65536_sinc_44100_to_48000_f32_2ch",
            "edge_long_horizon",
            2,
            N_LONG,
            71332,
            "inputs/long65536_44100_f32_2ch.bin",
            "golden/edge_long65536_sinc_44100_to_48000_f32_2ch.bin",
            false,
            None,
            Some(0),
            Async::<f32>::new_sinc(
                48000.0 / 44100.0,
                MAX_REL,
                &p_cubic,
                CHUNK,
                2,
                FixedAsync::Input,
            )
            .unwrap(),
        ),
        eval_f64(
            "edge_long65536_sinc_44100_to_48000_f64_2ch",
            "edge_long_horizon",
            2,
            N_LONG,
            71332,
            "inputs/long65536_44100_f64_2ch.bin",
            "golden/edge_long65536_sinc_44100_to_48000_f64_2ch.bin",
            false,
            None,
            Some(0),
            Async::<f64>::new_sinc(
                48000.0 / 44100.0,
                MAX_REL,
                &p_cubic,
                CHUNK,
                2,
                FixedAsync::Input,
            )
            .unwrap(),
        ),
        eval_f64(
            "edge_long65536_fft_44100_to_48000_f64_2ch",
            "edge_long_horizon",
            2,
            N_LONG,
            71332,
            "inputs/long65536_44100_f64_2ch.bin",
            "golden/edge_long65536_fft_44100_to_48000_f64_2ch.bin",
            false,
            Some(1e-13),
            None,
            Fft::<f64>::new(44100, 48000, CHUNK, 2, FixedSync::Both).unwrap(),
        ),
        eval_f64(
            "edge_long65536_poly_44100_to_48000_f64_2ch",
            "edge_long_horizon",
            2,
            N_LONG,
            71332,
            "inputs/long65536_44100_f64_2ch.bin",
            "golden/edge_long65536_poly_44100_to_48000_f64_2ch.bin",
            false,
            None,
            Some(0),
            Async::<f64>::new_poly(
                48000.0 / 44100.0,
                MAX_REL,
                PolynomialDegree::Cubic,
                CHUNK,
                2,
                FixedAsync::Input,
            )
            .unwrap(),
        ),
    ];

    // Confirm every golden .bin file on disk was tested.
    let on_disk: BTreeSet<String> = fs::read_dir(oracle_dir().join("golden"))
        .expect("read golden dir")
        .map(|e| {
            let p = e.unwrap().path();
            p.file_stem().unwrap().to_string_lossy().into_owned()
        })
        .collect();
    let tested: BTreeSet<String> = rows.iter().map(|r| r.name.clone()).collect();
    assert_eq!(
        tested, on_disk,
        "Mismatch between tested cases and golden files on disk"
    );
    assert_eq!(rows.len(), 23);

    println!(
        "\n{:<46} {:<18} {:<4} {:<3} {:>6} {:>12} {:>8} {:>3} {:>3} {:>4} {:<10}",
        "fixture",
        "kind",
        "type",
        "ch",
        "frames",
        "max_abs",
        "max_ulp",
        "nan",
        "inf",
        "-0",
        "bound"
    );
    for r in &rows {
        let bound = match (r.limit_ulp, r.limit_abs, r.exact_zero_required) {
            (Some(u), _, true) => format!("+0,{u}ULP"),
            (Some(u), _, false) => format!("<={u}ULP"),
            (None, Some(a), _) => format!("<={a:.0e}"),
            _ => "ok".to_string(),
        };
        println!(
            "{:<46} {:<18} {:<4} {:<3} {:>6} {:>12.3e} {:>8} {:>3} {:>3} {:>4} {:<10}",
            r.name,
            r.kind,
            r.elem,
            r.channels,
            r.out_frames,
            r.max_abs,
            r.max_ulp,
            r.nan_count,
            r.inf_count,
            r.neg_zero_count,
            bound
        );
    }
}

#[test]
fn real_fft_and_bluestein_round_trip() {
    // Prime length (13) exercises Bluestein chirp-z path.
    let mut fwd_c = ComplexFft::<f64>::new(13, false);
    let mut inv_c = ComplexFft::<f64>::new(13, true);
    let orig: Vec<f64> = (0..13).map(|i| ((i as f64) * 0.37).sin()).collect();
    let mut data: Vec<_> = orig
        .iter()
        .map(|&v| rubato_gedk::dsp::Complex::new(v, 0.0))
        .collect();
    let mut scratch = vec![rubato_gedk::dsp::Complex::zero(); 13];
    fwd_c.process_with_scratch(&mut data, &mut scratch);
    inv_c.process_with_scratch(&mut data, &mut scratch);
    for (i, &expected) in orig.iter().enumerate() {
        let got = data[i].re / 13.0;
        assert!(
            (got - expected).abs() < 1e-13,
            "bluestein[{i}]: {got} vs {expected}"
        );
    }

    // Even real FFT round-trip on 2 * 13 = 26 (also exercises Bluestein inside RealFft).
    let mut rfft = RealFft::<f64>::new_forward(26);
    let mut irfft = RealFft::<f64>::new_inverse(26);
    let sig: Vec<f64> = (0..26)
        .map(|i| ((i as f64) * 0.21).cos() - 0.3 * (i as f64 * 0.7).sin())
        .collect();
    let mut spec = vec![rubato_gedk::dsp::Complex::zero(); 14];
    let mut out = vec![0.0f64; 26];
    rfft.process_forward(&sig, &mut spec);
    irfft.process_inverse(&spec, &mut out);
    for (i, &expected) in sig.iter().enumerate() {
        let got = out[i] / 26.0;
        assert!(
            (got - expected).abs() < 1e-13,
            "realfft[{i}]: {got} vs {expected}"
        );
    }
}

#[test]
fn ui_view_default_constructs() {
    let view = RubatoView::default();
    assert_eq!(view.backend, "rust");
    assert_eq!(view.channels, 2);
}
