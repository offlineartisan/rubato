#!/usr/bin/env python3
"""
Generate the three patched rubato v1.0.1 crate trees from work/rubato-stock:
  - work/rubato-rattle   : forwards Sinc Cubic/Linear & Poly Cubic/Quintic to librubato_rattle.so
  - work/rubato-backport : forwards Sinc Cubic/Linear to pure-Rust Bucket-A AVX+FMA backport
  - work/rubato-profile  : identical to stock + nanosecond timing of replaced inner loops (Gate P)

Zero edits are made to CamillaDSP itself; each arm is injected via Cargo
`--config patch.crates-io.rubato.path=...`.
"""

import os
import shutil
import sys
from pathlib import Path

DIR = Path(__file__).resolve().parent
WORK = DIR / "work"
STOCK = WORK / "rubato-stock"
REPO_ROOT = DIR.parents[3]
RATTLE_LIB_DIR = REPO_ROOT / "prototypes" / "bazel-bin" / "rubato"


RATTLE_BUILD_RS = r'''fn main() {
    let lib_dir = std::env::var("RUBATO_RATTLE_LIB_DIR")
        .unwrap_or_else(|_| "''' + str(RATTLE_LIB_DIR) + r'''".to_string());
    println!("cargo:rustc-link-search=native={}", lib_dir);
    println!("cargo:rustc-link-lib=dylib=rubato_rattle");
    println!("cargo:rerun-if-env-changed=RUBATO_RATTLE_LIB_DIR");
}
'''


RATTLE_ADAPTER_RS = r'''//! Whole-chunk adapter forwarding rubato v1.0.1 Sinc (Cubic/Linear) and
//! Poly (Cubic/Quintic) interpolation to the formally proved 0-axiom Rattle
//! AVX2 kernels in `librubato_rattle.so`, with runtime `avx2` dispatch and
//! clean fallback to stock rubato.

use crate::interpolation::{get_nearest_times_2, get_nearest_times_4};
use crate::Sample;
use audioadapter::AdapterMut;
use std::cell::RefCell;

unsafe extern "C" {
    fn rubato_rattle_sinc_cubic_2ch_block_f64_opt(
        sincs_ptr: *const f64,
        sincs_len: usize,
        sinc_len: usize,
        wave0_ptr: *const f64,
        wave0_len: usize,
        wave1_ptr: *const f64,
        wave1_len: usize,
        bases_ptr: *const usize,
        bases_len: usize,
        subs_ptr: *const usize,
        subs_len: usize,
        shifts_ptr: *const usize,
        shifts_len: usize,
        weights_ptr: *const f64,
        weights_len: usize,
        combined_ptr: *mut f64,
        combined_len: usize,
        out_ptr: *mut f64,
        out_len: usize,
        output_offset: usize,
        nbr_frames: usize,
    );
    fn rubato_rattle_sinc_cubic_2ch_block_f32_opt(
        sincs_ptr: *const f32,
        sincs_len: usize,
        sinc_len: usize,
        wave0_ptr: *const f32,
        wave0_len: usize,
        wave1_ptr: *const f32,
        wave1_len: usize,
        bases_ptr: *const usize,
        bases_len: usize,
        subs_ptr: *const usize,
        subs_len: usize,
        shifts_ptr: *const usize,
        shifts_len: usize,
        weights_ptr: *const f32,
        weights_len: usize,
        combined_ptr: *mut f32,
        combined_len: usize,
        out_ptr: *mut f32,
        out_len: usize,
        output_offset: usize,
        nbr_frames: usize,
    );
    fn rubato_rattle_sinc_cubic_1ch_block_f64_opt(
        sincs_ptr: *const f64,
        sincs_len: usize,
        sinc_len: usize,
        wave_ptr: *const f64,
        wave_len: usize,
        bases_ptr: *const usize,
        bases_len: usize,
        subs_ptr: *const usize,
        subs_len: usize,
        fracs_ptr: *const f64,
        fracs_len: usize,
        out_ptr: *mut f64,
        out_len: usize,
        output_offset: usize,
        nbr_frames: usize,
    );
    fn rubato_rattle_sinc_cubic_1ch_block_f32_opt(
        sincs_ptr: *const f32,
        sincs_len: usize,
        sinc_len: usize,
        wave_ptr: *const f32,
        wave_len: usize,
        bases_ptr: *const usize,
        bases_len: usize,
        subs_ptr: *const usize,
        subs_len: usize,
        fracs_ptr: *const f32,
        fracs_len: usize,
        out_ptr: *mut f32,
        out_len: usize,
        output_offset: usize,
        nbr_frames: usize,
    );
    fn rubato_rattle_sinc_linear_2ch_block_f64_opt(
        sincs_ptr: *const f64,
        sincs_len: usize,
        sinc_len: usize,
        wave0_ptr: *const f64,
        wave0_len: usize,
        wave1_ptr: *const f64,
        wave1_len: usize,
        bases_ptr: *const usize,
        bases_len: usize,
        subs_ptr: *const usize,
        subs_len: usize,
        fracs_ptr: *const f64,
        fracs_len: usize,
        out_ptr: *mut f64,
        out_len: usize,
        output_offset: usize,
        nbr_frames: usize,
    );
    fn rubato_rattle_poly_cubic_2ch_block_f64_opt(
        wave0_ptr: *const f64,
        wave0_len: usize,
        wave1_ptr: *const f64,
        wave1_len: usize,
        starts_ptr: *const usize,
        starts_len: usize,
        fracs_ptr: *const f64,
        fracs_len: usize,
        out_ptr: *mut f64,
        out_len: usize,
        output_offset: usize,
        nbr_frames: usize,
    );
    fn rubato_rattle_poly_cubic_2ch_block_f32_opt(
        wave0_ptr: *const f32,
        wave0_len: usize,
        wave1_ptr: *const f32,
        wave1_len: usize,
        starts_ptr: *const usize,
        starts_len: usize,
        fracs_ptr: *const f32,
        fracs_len: usize,
        out_ptr: *mut f32,
        out_len: usize,
        output_offset: usize,
        nbr_frames: usize,
    );
    fn rubato_rattle_poly_cubic_1ch_block_f64_opt(
        wave_ptr: *const f64,
        wave_len: usize,
        starts_ptr: *const usize,
        starts_len: usize,
        fracs_ptr: *const f64,
        fracs_len: usize,
        out_ptr: *mut f64,
        out_len: usize,
        output_offset: usize,
        nbr_frames: usize,
    );
    fn rubato_rattle_poly_quintic_1ch_block_f64_opt(
        wave_ptr: *const f64,
        wave_len: usize,
        starts_ptr: *const usize,
        starts_len: usize,
        fracs_ptr: *const f64,
        fracs_len: usize,
        out_ptr: *mut f64,
        out_len: usize,
        output_offset: usize,
        nbr_frames: usize,
    );
}

#[inline]
fn has_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[derive(Default)]
struct ScratchF64 {
    bases: Vec<usize>,
    subs: Vec<usize>,
    shifts: Vec<usize>,
    weights: Vec<f64>,
    fracs: Vec<f64>,
    combined: Vec<f64>,
    out: Vec<f64>,
}

#[derive(Default)]
struct ScratchF32 {
    bases: Vec<usize>,
    subs: Vec<usize>,
    shifts: Vec<usize>,
    weights: Vec<f32>,
    fracs: Vec<f32>,
    combined: Vec<f32>,
    out: Vec<f32>,
}

thread_local! {
    static SCRATCH_F64: RefCell<ScratchF64> = RefCell::new(ScratchF64::default());
    static SCRATCH_F32: RefCell<ScratchF32> = RefCell::new(ScratchF32::default());
}

#[inline]
fn interp_cubic_weights<T: Sample>(x: T) -> [T; 4] {
    let x2 = x * x;
    let x3 = x2 * x;
    [
        T::coerce(-1.0 / 3.0) * x + T::coerce(0.5) * x2 - T::coerce(1.0 / 6.0) * x3,
        T::coerce(1.0) - T::coerce(0.5) * x - x2 + T::coerce(0.5) * x3,
        x + T::coerce(0.5) * x2 - T::coerce(0.5) * x3,
        -T::coerce(1.0 / 6.0) * x + T::coerce(1.0 / 6.0) * x3,
    ]
}

pub trait RattleDispatch: Sized {
    #[allow(clippy::too_many_arguments)]
    fn try_sinc_cubic(
        sincs_flat: &[Self],
        sinc_len: usize,
        oversampling_factor: usize,
        idx: f64,
        nbr_frames: usize,
        channel_mask: &[bool],
        t_ratio: f64,
        t_ratio_increment: f64,
        wave_in: &[Vec<Self>],
        wave_out: &mut dyn AdapterMut<'_, Self>,
        output_offset: usize,
    ) -> Option<f64>;

    #[allow(clippy::too_many_arguments)]
    fn try_sinc_linear(
        sincs_flat: &[Self],
        sinc_len: usize,
        oversampling_factor: usize,
        idx: f64,
        nbr_frames: usize,
        channel_mask: &[bool],
        t_ratio: f64,
        t_ratio_increment: f64,
        wave_in: &[Vec<Self>],
        wave_out: &mut dyn AdapterMut<'_, Self>,
        output_offset: usize,
    ) -> Option<f64>;

    #[allow(clippy::too_many_arguments)]
    fn try_poly_cubic(
        interpolator_len: usize,
        idx: f64,
        nbr_frames: usize,
        channel_mask: &[bool],
        t_ratio: f64,
        t_ratio_increment: f64,
        wave_in: &[Vec<Self>],
        wave_out: &mut dyn AdapterMut<'_, Self>,
        output_offset: usize,
    ) -> Option<f64>;

    #[allow(clippy::too_many_arguments)]
    fn try_poly_quintic(
        interpolator_len: usize,
        idx: f64,
        nbr_frames: usize,
        channel_mask: &[bool],
        t_ratio: f64,
        t_ratio_increment: f64,
        wave_in: &[Vec<Self>],
        wave_out: &mut dyn AdapterMut<'_, Self>,
        output_offset: usize,
    ) -> Option<f64>;
}

impl RattleDispatch for f64 {
    fn try_sinc_cubic(
        sincs_flat: &[f64],
        sinc_len: usize,
        oversampling_factor: usize,
        mut idx: f64,
        nbr_frames: usize,
        channel_mask: &[bool],
        mut t_ratio: f64,
        t_ratio_increment: f64,
        wave_in: &[Vec<f64>],
        wave_out: &mut dyn AdapterMut<'_, f64>,
        output_offset: usize,
    ) -> Option<f64> {
        if !has_avx2() || nbr_frames == 0 || sinc_len < 8 || sinc_len % 8 != 0 {
            return None;
        }
        let pad = 2 * sinc_len as isize;
        let os_isize = oversampling_factor as isize;
        let os_f64 = oversampling_factor as f64;

        if channel_mask.len() == 2
            && channel_mask[0]
            && channel_mask[1]
            && wave_in.len() == 2
            && wave_in[0].len() == wave_in[1].len()
            && wave_in[0].len() > sinc_len
            && oversampling_factor >= 4
        {
            let max_base = wave_in[0].len() - sinc_len;
            let max_sub = sincs_flat.len().checked_sub(sinc_len)? + 1;
            return SCRATCH_F64.with(|cell| {
                let mut sc = cell.borrow_mut();
                sc.bases.resize(nbr_frames, 0);
                sc.subs.resize(4 * nbr_frames, 0);
                sc.shifts.resize(4 * nbr_frames, 0);
                sc.weights.resize(4 * nbr_frames, 0.0);
                sc.combined.resize(sinc_len + 1, 0.0);
                sc.out.resize(2 * nbr_frames, 0.0);
                let mut nearest = [(0isize, 0isize); 4];
                for frame in 0..nbr_frames {
                    t_ratio += t_ratio_increment;
                    idx += t_ratio;
                    get_nearest_times_4(idx, os_isize, &mut nearest);
                    let frac_offset = idx * os_f64 - (idx * os_f64).floor();
                    let w = interp_cubic_weights(frac_offset);
                    let min_idx = nearest[0]
                        .0
                        .min(nearest[1].0)
                        .min(nearest[2].0)
                        .min(nearest[3].0);
                    let base_isize = min_idx + pad;
                    if base_isize < 0 || (base_isize as usize) >= max_base {
                        return None;
                    }
                    sc.bases[frame] = base_isize as usize;
                    let f4 = 4 * frame;
                    for p in 0..4 {
                        let sh = nearest[p].0 - min_idx;
                        if sh < 0 || sh >= 2 {
                            return None;
                        }
                        let sub = (nearest[p].1 as usize) * sinc_len;
                        if sub >= max_sub {
                            return None;
                        }
                        sc.shifts[f4 + p] = sh as usize;
                        sc.subs[f4 + p] = sub;
                        sc.weights[f4 + p] = w[p];
                    }
                }
                unsafe {
                    rubato_rattle_sinc_cubic_2ch_block_f64_opt(
                        sincs_flat.as_ptr(),
                        sincs_flat.len(),
                        sinc_len,
                        wave_in[0].as_ptr(),
                        wave_in[0].len(),
                        wave_in[1].as_ptr(),
                        wave_in[1].len(),
                        sc.bases.as_ptr(),
                        nbr_frames,
                        sc.subs.as_ptr(),
                        4 * nbr_frames,
                        sc.shifts.as_ptr(),
                        4 * nbr_frames,
                        sc.weights.as_ptr(),
                        4 * nbr_frames,
                        sc.combined.as_mut_ptr(),
                        sinc_len + 1,
                        sc.out.as_mut_ptr(),
                        2 * nbr_frames,
                        0,
                        nbr_frames,
                    );
                }
                for frame in 0..nbr_frames {
                    unsafe {
                        wave_out.write_sample_unchecked(0, frame + output_offset, &sc.out[2 * frame]);
                        wave_out.write_sample_unchecked(1, frame + output_offset, &sc.out[2 * frame + 1]);
                    }
                }
                Some(idx)
            });
        }

        if channel_mask.len() == 1
            && channel_mask[0]
            && wave_in.len() == 1
            && wave_in[0].len() > sinc_len
        {
            let max_base = wave_in[0].len() - sinc_len;
            let max_sub = sincs_flat.len().checked_sub(sinc_len)? + 1;
            return SCRATCH_F64.with(|cell| {
                let mut sc = cell.borrow_mut();
                sc.bases.resize(4 * nbr_frames, 0);
                sc.subs.resize(4 * nbr_frames, 0);
                sc.fracs.resize(nbr_frames, 0.0);
                sc.out.resize(nbr_frames, 0.0);
                let mut nearest = [(0isize, 0isize); 4];
                for frame in 0..nbr_frames {
                    t_ratio += t_ratio_increment;
                    idx += t_ratio;
                    get_nearest_times_4(idx, os_isize, &mut nearest);
                    sc.fracs[frame] = idx * os_f64 - (idx * os_f64).floor();
                    let f4 = 4 * frame;
                    for p in 0..4 {
                        let base_isize = nearest[p].0 + pad;
                        let sub = (nearest[p].1 as usize) * sinc_len;
                        if base_isize < 0 || (base_isize as usize) >= max_base || sub >= max_sub {
                            return None;
                        }
                        sc.bases[f4 + p] = base_isize as usize;
                        sc.subs[f4 + p] = sub;
                    }
                }
                unsafe {
                    rubato_rattle_sinc_cubic_1ch_block_f64_opt(
                        sincs_flat.as_ptr(),
                        sincs_flat.len(),
                        sinc_len,
                        wave_in[0].as_ptr(),
                        wave_in[0].len(),
                        sc.bases.as_ptr(),
                        4 * nbr_frames,
                        sc.subs.as_ptr(),
                        4 * nbr_frames,
                        sc.fracs.as_ptr(),
                        nbr_frames,
                        sc.out.as_mut_ptr(),
                        nbr_frames,
                        0,
                        nbr_frames,
                    );
                }
                for frame in 0..nbr_frames {
                    unsafe {
                        wave_out.write_sample_unchecked(0, frame + output_offset, &sc.out[frame]);
                    }
                }
                Some(idx)
            });
        }

        None
    }

    fn try_sinc_linear(
        sincs_flat: &[f64],
        sinc_len: usize,
        oversampling_factor: usize,
        mut idx: f64,
        nbr_frames: usize,
        channel_mask: &[bool],
        mut t_ratio: f64,
        t_ratio_increment: f64,
        wave_in: &[Vec<f64>],
        wave_out: &mut dyn AdapterMut<'_, f64>,
        output_offset: usize,
    ) -> Option<f64> {
        if !has_avx2()
            || nbr_frames == 0
            || sinc_len < 8
            || sinc_len % 8 != 0
            || channel_mask.len() != 2
            || !channel_mask[0]
            || !channel_mask[1]
            || wave_in.len() != 2
            || wave_in[0].len() != wave_in[1].len()
            || wave_in[0].len() <= sinc_len
        {
            return None;
        }
        let pad = 2 * sinc_len as isize;
        let os_isize = oversampling_factor as isize;
        let os_f64 = oversampling_factor as f64;
        let max_base = wave_in[0].len() - sinc_len;
        let max_sub = sincs_flat.len().checked_sub(sinc_len)? + 1;

        SCRATCH_F64.with(|cell| {
            let mut sc = cell.borrow_mut();
            sc.bases.resize(2 * nbr_frames, 0);
            sc.subs.resize(2 * nbr_frames, 0);
            sc.fracs.resize(nbr_frames, 0.0);
            sc.out.resize(2 * nbr_frames, 0.0);
            let mut nearest = [(0isize, 0isize); 2];
            for frame in 0..nbr_frames {
                t_ratio += t_ratio_increment;
                idx += t_ratio;
                get_nearest_times_2(idx, os_isize, &mut nearest);
                sc.fracs[frame] = idx * os_f64 - (idx * os_f64).floor();
                let f2 = 2 * frame;
                let b0 = nearest[0].0 + pad;
                let b1 = nearest[1].0 + pad;
                let s0 = (nearest[0].1 as usize) * sinc_len;
                let s1 = (nearest[1].1 as usize) * sinc_len;
                if b0 < 0
                    || b1 < 0
                    || (b0 as usize) >= max_base
                    || (b1 as usize) >= max_base
                    || s0 >= max_sub
                    || s1 >= max_sub
                {
                    return None;
                }
                sc.bases[f2] = b0 as usize;
                sc.bases[f2 + 1] = b1 as usize;
                sc.subs[f2] = s0;
                sc.subs[f2 + 1] = s1;
            }
            unsafe {
                rubato_rattle_sinc_linear_2ch_block_f64_opt(
                    sincs_flat.as_ptr(),
                    sincs_flat.len(),
                    sinc_len,
                    wave_in[0].as_ptr(),
                    wave_in[0].len(),
                    wave_in[1].as_ptr(),
                    wave_in[1].len(),
                    sc.bases.as_ptr(),
                    2 * nbr_frames,
                    sc.subs.as_ptr(),
                    2 * nbr_frames,
                    sc.fracs.as_ptr(),
                    nbr_frames,
                    sc.out.as_mut_ptr(),
                    2 * nbr_frames,
                    0,
                    nbr_frames,
                );
            }
            for frame in 0..nbr_frames {
                unsafe {
                    wave_out.write_sample_unchecked(0, frame + output_offset, &sc.out[2 * frame]);
                    wave_out.write_sample_unchecked(1, frame + output_offset, &sc.out[2 * frame + 1]);
                }
            }
            Some(idx)
        })
    }

    fn try_poly_cubic(
        interpolator_len: usize,
        mut idx: f64,
        nbr_frames: usize,
        channel_mask: &[bool],
        mut t_ratio: f64,
        t_ratio_increment: f64,
        wave_in: &[Vec<f64>],
        wave_out: &mut dyn AdapterMut<'_, f64>,
        output_offset: usize,
    ) -> Option<f64> {
        if !has_avx2() || nbr_frames == 0 {
            return None;
        }
        let pad = 2 * interpolator_len as isize;
        if channel_mask.len() == 2
            && channel_mask[0]
            && channel_mask[1]
            && wave_in.len() == 2
            && wave_in[0].len() == wave_in[1].len()
            && wave_in[0].len() >= 4
        {
            let max_start = wave_in[0].len() - 3;
            return SCRATCH_F64.with(|cell| {
                let mut sc = cell.borrow_mut();
                sc.bases.resize(nbr_frames, 0);
                sc.fracs.resize(nbr_frames, 0.0);
                sc.out.resize(2 * nbr_frames, 0.0);
                for frame in 0..nbr_frames {
                    t_ratio += t_ratio_increment;
                    idx += t_ratio;
                    let idx_floor = idx.floor();
                    let start = (idx_floor as isize - 1) + pad;
                    if start < 0 || (start as usize) >= max_start {
                        return None;
                    }
                    sc.bases[frame] = start as usize;
                    sc.fracs[frame] = idx - idx_floor;
                }
                unsafe {
                    rubato_rattle_poly_cubic_2ch_block_f64_opt(
                        wave_in[0].as_ptr(),
                        wave_in[0].len(),
                        wave_in[1].as_ptr(),
                        wave_in[1].len(),
                        sc.bases.as_ptr(),
                        nbr_frames,
                        sc.fracs.as_ptr(),
                        nbr_frames,
                        sc.out.as_mut_ptr(),
                        2 * nbr_frames,
                        0,
                        nbr_frames,
                    );
                }
                for frame in 0..nbr_frames {
                    unsafe {
                        wave_out.write_sample_unchecked(0, frame + output_offset, &sc.out[2 * frame]);
                        wave_out.write_sample_unchecked(1, frame + output_offset, &sc.out[2 * frame + 1]);
                    }
                }
                Some(idx)
            });
        }
        if channel_mask.len() == 1
            && channel_mask[0]
            && wave_in.len() == 1
            && wave_in[0].len() >= 4
        {
            let max_start = wave_in[0].len() - 3;
            return SCRATCH_F64.with(|cell| {
                let mut sc = cell.borrow_mut();
                sc.bases.resize(nbr_frames, 0);
                sc.fracs.resize(nbr_frames, 0.0);
                sc.out.resize(nbr_frames, 0.0);
                for frame in 0..nbr_frames {
                    t_ratio += t_ratio_increment;
                    idx += t_ratio;
                    let idx_floor = idx.floor();
                    let start = (idx_floor as isize - 1) + pad;
                    if start < 0 || (start as usize) >= max_start {
                        return None;
                    }
                    sc.bases[frame] = start as usize;
                    sc.fracs[frame] = idx - idx_floor;
                }
                unsafe {
                    rubato_rattle_poly_cubic_1ch_block_f64_opt(
                        wave_in[0].as_ptr(),
                        wave_in[0].len(),
                        sc.bases.as_ptr(),
                        nbr_frames,
                        sc.fracs.as_ptr(),
                        nbr_frames,
                        sc.out.as_mut_ptr(),
                        nbr_frames,
                        0,
                        nbr_frames,
                    );
                }
                for frame in 0..nbr_frames {
                    unsafe {
                        wave_out.write_sample_unchecked(0, frame + output_offset, &sc.out[frame]);
                    }
                }
                Some(idx)
            });
        }
        None
    }

    fn try_poly_quintic(
        interpolator_len: usize,
        mut idx: f64,
        nbr_frames: usize,
        channel_mask: &[bool],
        mut t_ratio: f64,
        t_ratio_increment: f64,
        wave_in: &[Vec<f64>],
        wave_out: &mut dyn AdapterMut<'_, f64>,
        output_offset: usize,
    ) -> Option<f64> {
        if !has_avx2()
            || nbr_frames == 0
            || channel_mask.len() != 1
            || !channel_mask[0]
            || wave_in.len() != 1
            || wave_in[0].len() < 6
        {
            return None;
        }
        let pad = 2 * interpolator_len as isize;
        let max_start = wave_in[0].len() - 5;
        SCRATCH_F64.with(|cell| {
            let mut sc = cell.borrow_mut();
            sc.bases.resize(nbr_frames, 0);
            sc.fracs.resize(nbr_frames, 0.0);
            sc.out.resize(nbr_frames, 0.0);
            for frame in 0..nbr_frames {
                t_ratio += t_ratio_increment;
                idx += t_ratio;
                let idx_floor = idx.floor();
                let start = (idx_floor as isize - 2) + pad;
                if start < 0 || (start as usize) >= max_start {
                    return None;
                }
                sc.bases[frame] = start as usize;
                sc.fracs[frame] = idx - idx_floor;
            }
            unsafe {
                rubato_rattle_poly_quintic_1ch_block_f64_opt(
                    wave_in[0].as_ptr(),
                    wave_in[0].len(),
                    sc.bases.as_ptr(),
                    nbr_frames,
                    sc.fracs.as_ptr(),
                    nbr_frames,
                    sc.out.as_mut_ptr(),
                    nbr_frames,
                    0,
                    nbr_frames,
                );
            }
            for frame in 0..nbr_frames {
                unsafe {
                    wave_out.write_sample_unchecked(0, frame + output_offset, &sc.out[frame]);
                }
            }
            Some(idx)
        })
    }
}

impl RattleDispatch for f32 {
    fn try_sinc_cubic(
        sincs_flat: &[f32],
        sinc_len: usize,
        oversampling_factor: usize,
        mut idx: f64,
        nbr_frames: usize,
        channel_mask: &[bool],
        mut t_ratio: f64,
        t_ratio_increment: f64,
        wave_in: &[Vec<f32>],
        wave_out: &mut dyn AdapterMut<'_, f32>,
        output_offset: usize,
    ) -> Option<f64> {
        if !has_avx2() || nbr_frames == 0 || sinc_len < 8 || sinc_len % 8 != 0 {
            return None;
        }
        let pad = 2 * sinc_len as isize;
        let os_isize = oversampling_factor as isize;
        let os_f64 = oversampling_factor as f64;

        if channel_mask.len() == 2
            && channel_mask[0]
            && channel_mask[1]
            && wave_in.len() == 2
            && wave_in[0].len() == wave_in[1].len()
            && wave_in[0].len() > sinc_len
            && oversampling_factor >= 4
        {
            let max_base = wave_in[0].len() - sinc_len;
            let max_sub = sincs_flat.len().checked_sub(sinc_len)? + 1;
            return SCRATCH_F32.with(|cell| {
                let mut sc = cell.borrow_mut();
                sc.bases.resize(nbr_frames, 0);
                sc.subs.resize(4 * nbr_frames, 0);
                sc.shifts.resize(4 * nbr_frames, 0);
                sc.weights.resize(4 * nbr_frames, 0.0);
                sc.combined.resize(sinc_len + 1, 0.0);
                sc.out.resize(2 * nbr_frames, 0.0);
                let mut nearest = [(0isize, 0isize); 4];
                for frame in 0..nbr_frames {
                    t_ratio += t_ratio_increment;
                    idx += t_ratio;
                    get_nearest_times_4(idx, os_isize, &mut nearest);
                    let frac_offset = (idx * os_f64 - (idx * os_f64).floor()) as f32;
                    let w = interp_cubic_weights(frac_offset);
                    let min_idx = nearest[0]
                        .0
                        .min(nearest[1].0)
                        .min(nearest[2].0)
                        .min(nearest[3].0);
                    let base_isize = min_idx + pad;
                    if base_isize < 0 || (base_isize as usize) >= max_base {
                        return None;
                    }
                    sc.bases[frame] = base_isize as usize;
                    let f4 = 4 * frame;
                    for p in 0..4 {
                        let sh = nearest[p].0 - min_idx;
                        if sh < 0 || sh >= 2 {
                            return None;
                        }
                        let sub = (nearest[p].1 as usize) * sinc_len;
                        if sub >= max_sub {
                            return None;
                        }
                        sc.shifts[f4 + p] = sh as usize;
                        sc.subs[f4 + p] = sub;
                        sc.weights[f4 + p] = w[p];
                    }
                }
                unsafe {
                    rubato_rattle_sinc_cubic_2ch_block_f32_opt(
                        sincs_flat.as_ptr(),
                        sincs_flat.len(),
                        sinc_len,
                        wave_in[0].as_ptr(),
                        wave_in[0].len(),
                        wave_in[1].as_ptr(),
                        wave_in[1].len(),
                        sc.bases.as_ptr(),
                        nbr_frames,
                        sc.subs.as_ptr(),
                        4 * nbr_frames,
                        sc.shifts.as_ptr(),
                        4 * nbr_frames,
                        sc.weights.as_ptr(),
                        4 * nbr_frames,
                        sc.combined.as_mut_ptr(),
                        sinc_len + 1,
                        sc.out.as_mut_ptr(),
                        2 * nbr_frames,
                        0,
                        nbr_frames,
                    );
                }
                for frame in 0..nbr_frames {
                    unsafe {
                        wave_out.write_sample_unchecked(0, frame + output_offset, &sc.out[2 * frame]);
                        wave_out.write_sample_unchecked(1, frame + output_offset, &sc.out[2 * frame + 1]);
                    }
                }
                Some(idx)
            });
        }

        if channel_mask.len() == 1
            && channel_mask[0]
            && wave_in.len() == 1
            && wave_in[0].len() > sinc_len
        {
            let max_base = wave_in[0].len() - sinc_len;
            let max_sub = sincs_flat.len().checked_sub(sinc_len)? + 1;
            return SCRATCH_F32.with(|cell| {
                let mut sc = cell.borrow_mut();
                sc.bases.resize(4 * nbr_frames, 0);
                sc.subs.resize(4 * nbr_frames, 0);
                sc.fracs.resize(nbr_frames, 0.0);
                sc.out.resize(nbr_frames, 0.0);
                let mut nearest = [(0isize, 0isize); 4];
                for frame in 0..nbr_frames {
                    t_ratio += t_ratio_increment;
                    idx += t_ratio;
                    get_nearest_times_4(idx, os_isize, &mut nearest);
                    sc.fracs[frame] = (idx * os_f64 - (idx * os_f64).floor()) as f32;
                    let f4 = 4 * frame;
                    for p in 0..4 {
                        let base_isize = nearest[p].0 + pad;
                        let sub = (nearest[p].1 as usize) * sinc_len;
                        if base_isize < 0 || (base_isize as usize) >= max_base || sub >= max_sub {
                            return None;
                        }
                        sc.bases[f4 + p] = base_isize as usize;
                        sc.subs[f4 + p] = sub;
                    }
                }
                unsafe {
                    rubato_rattle_sinc_cubic_1ch_block_f32_opt(
                        sincs_flat.as_ptr(),
                        sincs_flat.len(),
                        sinc_len,
                        wave_in[0].as_ptr(),
                        wave_in[0].len(),
                        sc.bases.as_ptr(),
                        4 * nbr_frames,
                        sc.subs.as_ptr(),
                        4 * nbr_frames,
                        sc.fracs.as_ptr(),
                        nbr_frames,
                        sc.out.as_mut_ptr(),
                        nbr_frames,
                        0,
                        nbr_frames,
                    );
                }
                for frame in 0..nbr_frames {
                    unsafe {
                        wave_out.write_sample_unchecked(0, frame + output_offset, &sc.out[frame]);
                    }
                }
                Some(idx)
            });
        }

        None
    }

    fn try_sinc_linear(
        _sincs_flat: &[f32],
        _sinc_len: usize,
        _oversampling_factor: usize,
        _idx: f64,
        _nbr_frames: usize,
        _channel_mask: &[bool],
        _t_ratio: f64,
        _t_ratio_increment: f64,
        _wave_in: &[Vec<f32>],
        _wave_out: &mut dyn AdapterMut<'_, f32>,
        _output_offset: usize,
    ) -> Option<f64> {
        None
    }

    fn try_poly_cubic(
        interpolator_len: usize,
        mut idx: f64,
        nbr_frames: usize,
        channel_mask: &[bool],
        mut t_ratio: f64,
        t_ratio_increment: f64,
        wave_in: &[Vec<f32>],
        wave_out: &mut dyn AdapterMut<'_, f32>,
        output_offset: usize,
    ) -> Option<f64> {
        if !has_avx2()
            || nbr_frames == 0
            || channel_mask.len() != 2
            || !channel_mask[0]
            || !channel_mask[1]
            || wave_in.len() != 2
            || wave_in[0].len() != wave_in[1].len()
            || wave_in[0].len() < 4
        {
            return None;
        }
        let pad = 2 * interpolator_len as isize;
        let max_start = wave_in[0].len() - 3;
        SCRATCH_F32.with(|cell| {
            let mut sc = cell.borrow_mut();
            sc.bases.resize(nbr_frames, 0);
            sc.fracs.resize(nbr_frames, 0.0);
            sc.out.resize(2 * nbr_frames, 0.0);
            for frame in 0..nbr_frames {
                t_ratio += t_ratio_increment;
                idx += t_ratio;
                let idx_floor = idx.floor();
                let start = (idx_floor as isize - 1) + pad;
                if start < 0 || (start as usize) >= max_start {
                    return None;
                }
                sc.bases[frame] = start as usize;
                sc.fracs[frame] = (idx - idx_floor) as f32;
            }
            unsafe {
                rubato_rattle_poly_cubic_2ch_block_f32_opt(
                    wave_in[0].as_ptr(),
                    wave_in[0].len(),
                    wave_in[1].as_ptr(),
                    wave_in[1].len(),
                    sc.bases.as_ptr(),
                    nbr_frames,
                    sc.fracs.as_ptr(),
                    nbr_frames,
                    sc.out.as_mut_ptr(),
                    2 * nbr_frames,
                    0,
                    nbr_frames,
                );
            }
            for frame in 0..nbr_frames {
                unsafe {
                    wave_out.write_sample_unchecked(0, frame + output_offset, &sc.out[2 * frame]);
                    wave_out.write_sample_unchecked(1, frame + output_offset, &sc.out[2 * frame + 1]);
                }
            }
            Some(idx)
        })
    }

    fn try_poly_quintic(
        _interpolator_len: usize,
        _idx: f64,
        _nbr_frames: usize,
        _channel_mask: &[bool],
        _t_ratio: f64,
        _t_ratio_increment: f64,
        _wave_in: &[Vec<f32>],
        _wave_out: &mut dyn AdapterMut<'_, f32>,
        _output_offset: usize,
    ) -> Option<f64> {
        None
    }
}
'''


BACKPORT_ADAPTER_RS = r'''//! Pure-Rust Bucket-A backport (zero Rattle dependency) for rubato v1.0.1.
//! Uses 4-accumulator AVX+FMA dot products, AVX+FMA scaled accumulation, and
//! combined-sinc filtering for multi-channel Cubic interpolation, guarded by
//! runtime `avx` + `fma` detection with clean stock fallback.

use crate::interpolation::{get_nearest_times_2, get_nearest_times_4};
use crate::Sample;
use audioadapter::AdapterMut;
use std::cell::RefCell;

#[cfg(target_arch = "x86_64")]
mod avx_kernels {
    use core::arch::x86_64::{
        _mm256_add_pd, _mm256_add_ps, _mm256_castpd256_pd128, _mm256_castps256_ps128,
        _mm256_extractf128_pd, _mm256_extractf128_ps, _mm256_fmadd_pd, _mm256_fmadd_ps,
        _mm256_loadu_pd, _mm256_loadu_ps, _mm256_set1_pd, _mm256_set1_ps, _mm256_setzero_pd,
        _mm256_setzero_ps, _mm256_storeu_pd, _mm256_storeu_ps, _mm_add_pd, _mm_add_ps,
        _mm_hadd_pd, _mm_hadd_ps, _mm_store_sd, _mm_store_ss,
    };

    #[target_feature(enable = "avx", enable = "fma")]
    pub unsafe fn dot_avx_f64(wave: &[f64], index: usize, sinc: &[f64], length: usize) -> f64 {
        let wave_cut = &wave[index..(index + length)];
        let mut acc0 = _mm256_setzero_pd();
        let mut acc1 = _mm256_setzero_pd();
        let mut acc2 = _mm256_setzero_pd();
        let mut acc3 = _mm256_setzero_pd();
        let mut idx = 0;
        for _ in 0..length / 16 {
            unsafe {
                acc0 = _mm256_fmadd_pd(
                    _mm256_loadu_pd(wave_cut.get_unchecked(idx)),
                    _mm256_loadu_pd(sinc.get_unchecked(idx)),
                    acc0,
                );
                acc1 = _mm256_fmadd_pd(
                    _mm256_loadu_pd(wave_cut.get_unchecked(idx + 4)),
                    _mm256_loadu_pd(sinc.get_unchecked(idx + 4)),
                    acc1,
                );
                acc2 = _mm256_fmadd_pd(
                    _mm256_loadu_pd(wave_cut.get_unchecked(idx + 8)),
                    _mm256_loadu_pd(sinc.get_unchecked(idx + 8)),
                    acc2,
                );
                acc3 = _mm256_fmadd_pd(
                    _mm256_loadu_pd(wave_cut.get_unchecked(idx + 12)),
                    _mm256_loadu_pd(sinc.get_unchecked(idx + 12)),
                    acc3,
                );
            }
            idx += 16;
        }
        for _ in 0..(length % 16) / 4 {
            unsafe {
                acc0 = _mm256_fmadd_pd(
                    _mm256_loadu_pd(wave_cut.get_unchecked(idx)),
                    _mm256_loadu_pd(sinc.get_unchecked(idx)),
                    acc0,
                );
            }
            idx += 4;
        }
        let acc = _mm256_add_pd(_mm256_add_pd(acc0, acc1), _mm256_add_pd(acc2, acc3));
        let acc_high = _mm256_extractf128_pd(acc, 1);
        let temp2 = _mm_add_pd(acc_high, _mm256_castpd256_pd128(acc));
        let temp1 = _mm_hadd_pd(temp2, temp2);
        let mut result = 0.0f64;
        unsafe { _mm_store_sd(&mut result, temp1) };
        result
    }

    #[target_feature(enable = "avx", enable = "fma")]
    pub unsafe fn dot_avx_f32(wave: &[f32], index: usize, sinc: &[f32], length: usize) -> f32 {
        let wave_cut = &wave[index..(index + length)];
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let mut idx = 0;
        for _ in 0..length / 32 {
            unsafe {
                acc0 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(wave_cut.get_unchecked(idx)),
                    _mm256_loadu_ps(sinc.get_unchecked(idx)),
                    acc0,
                );
                acc1 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(wave_cut.get_unchecked(idx + 8)),
                    _mm256_loadu_ps(sinc.get_unchecked(idx + 8)),
                    acc1,
                );
                acc2 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(wave_cut.get_unchecked(idx + 16)),
                    _mm256_loadu_ps(sinc.get_unchecked(idx + 16)),
                    acc2,
                );
                acc3 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(wave_cut.get_unchecked(idx + 24)),
                    _mm256_loadu_ps(sinc.get_unchecked(idx + 24)),
                    acc3,
                );
            }
            idx += 32;
        }
        for _ in 0..(length % 32) / 8 {
            unsafe {
                acc0 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(wave_cut.get_unchecked(idx)),
                    _mm256_loadu_ps(sinc.get_unchecked(idx)),
                    acc0,
                );
            }
            idx += 8;
        }
        let acc = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
        let acc_high = _mm256_extractf128_ps(acc, 1);
        let acc_low = _mm_add_ps(acc_high, _mm256_castps256_ps128(acc));
        let temp2 = _mm_hadd_ps(acc_low, acc_low);
        let temp1 = _mm_hadd_ps(temp2, temp2);
        let mut result = 0.0f32;
        unsafe { _mm_store_ss(&mut result, temp1) };
        result
    }

    #[target_feature(enable = "avx", enable = "fma")]
    pub unsafe fn accum_avx_f64(out: &mut [f64], scale: f64, input: &[f64], length: usize) {
        let scale_vec = _mm256_set1_pd(scale);
        let mut idx = 0;
        for _ in 0..length / 4 {
            unsafe {
                let x = _mm256_loadu_pd(input.get_unchecked(idx));
                let y = _mm256_loadu_pd(out.get_unchecked(idx));
                _mm256_storeu_pd(
                    out.get_unchecked_mut(idx) as *mut f64,
                    _mm256_fmadd_pd(scale_vec, x, y),
                );
            }
            idx += 4;
        }
    }

    #[target_feature(enable = "avx", enable = "fma")]
    pub unsafe fn accum_avx_f32(out: &mut [f32], scale: f32, input: &[f32], length: usize) {
        let scale_vec = _mm256_set1_ps(scale);
        let mut idx = 0;
        for _ in 0..length / 8 {
            unsafe {
                let x = _mm256_loadu_ps(input.get_unchecked(idx));
                let y = _mm256_loadu_ps(out.get_unchecked(idx));
                _mm256_storeu_ps(
                    out.get_unchecked_mut(idx) as *mut f32,
                    _mm256_fmadd_ps(scale_vec, x, y),
                );
            }
            idx += 8;
        }
    }
}

#[inline]
fn has_avx_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx") && std::arch::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

thread_local! {
    static COMBINED_F64: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) };
    static COMBINED_F32: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

#[inline]
fn interp_cubic_weights<T: Sample>(x: T) -> [T; 4] {
    let x2 = x * x;
    let x3 = x2 * x;
    [
        T::coerce(-1.0 / 3.0) * x + T::coerce(0.5) * x2 - T::coerce(1.0 / 6.0) * x3,
        T::coerce(1.0) - T::coerce(0.5) * x - x2 + T::coerce(0.5) * x3,
        x + T::coerce(0.5) * x2 - T::coerce(0.5) * x3,
        -T::coerce(1.0 / 6.0) * x + T::coerce(1.0 / 6.0) * x3,
    ]
}

pub trait RattleDispatch: Sized {
    #[allow(clippy::too_many_arguments)]
    fn try_sinc_cubic(
        sincs_flat: &[Self],
        sinc_len: usize,
        oversampling_factor: usize,
        idx: f64,
        nbr_frames: usize,
        channel_mask: &[bool],
        t_ratio: f64,
        t_ratio_increment: f64,
        wave_in: &[Vec<Self>],
        wave_out: &mut dyn AdapterMut<'_, Self>,
        output_offset: usize,
    ) -> Option<f64>;

    #[allow(clippy::too_many_arguments)]
    fn try_sinc_linear(
        sincs_flat: &[Self],
        sinc_len: usize,
        oversampling_factor: usize,
        idx: f64,
        nbr_frames: usize,
        channel_mask: &[bool],
        t_ratio: f64,
        t_ratio_increment: f64,
        wave_in: &[Vec<Self>],
        wave_out: &mut dyn AdapterMut<'_, Self>,
        output_offset: usize,
    ) -> Option<f64>;

    #[allow(clippy::too_many_arguments)]
    fn try_poly_cubic(
        _interpolator_len: usize,
        _idx: f64,
        _nbr_frames: usize,
        _channel_mask: &[bool],
        _t_ratio: f64,
        _t_ratio_increment: f64,
        _wave_in: &[Vec<Self>],
        _wave_out: &mut dyn AdapterMut<'_, Self>,
        _output_offset: usize,
    ) -> Option<f64> {
        None
    }

    #[allow(clippy::too_many_arguments)]
    fn try_poly_quintic(
        _interpolator_len: usize,
        _idx: f64,
        _nbr_frames: usize,
        _channel_mask: &[bool],
        _t_ratio: f64,
        _t_ratio_increment: f64,
        _wave_in: &[Vec<Self>],
        _wave_out: &mut dyn AdapterMut<'_, Self>,
        _output_offset: usize,
    ) -> Option<f64> {
        None
    }
}

impl RattleDispatch for f64 {
    fn try_sinc_cubic(
        sincs_flat: &[f64],
        sinc_len: usize,
        oversampling_factor: usize,
        mut idx: f64,
        nbr_frames: usize,
        channel_mask: &[bool],
        mut t_ratio: f64,
        t_ratio_increment: f64,
        wave_in: &[Vec<f64>],
        wave_out: &mut dyn AdapterMut<'_, f64>,
        output_offset: usize,
    ) -> Option<f64> {
        #[cfg(target_arch = "x86_64")]
        {
            if !has_avx_fma()
                || nbr_frames == 0
                || sinc_len < 8
                || sinc_len % 8 != 0
                || oversampling_factor < 4
            {
                return None;
            }
            let active_count = channel_mask.iter().filter(|&&a| a).count();
            if active_count < 2 {
                return None;
            }
            let pad = 2 * sinc_len as isize;
            let os_isize = oversampling_factor as isize;
            let os_f64 = oversampling_factor as f64;
            for (ch, &active) in channel_mask.iter().enumerate() {
                if active && wave_in[ch].len() <= sinc_len {
                    return None;
                }
            }
            return COMBINED_F64.with(|cell| {
                let mut combined = cell.borrow_mut();
                combined.resize(sinc_len + 1, 0.0);
                let mut nearest = [(0isize, 0isize); 4];
                for frame in 0..nbr_frames {
                    t_ratio += t_ratio_increment;
                    idx += t_ratio;
                    get_nearest_times_4(idx, os_isize, &mut nearest);
                    let frac_offset = idx * os_f64 - (idx * os_f64).floor();
                    let w = interp_cubic_weights(frac_offset);
                    let min_idx = nearest[0]
                        .0
                        .min(nearest[1].0)
                        .min(nearest[2].0)
                        .min(nearest[3].0);
                    let base = (min_idx + pad) as usize;
                    combined.fill(0.0);
                    for p in 0..4 {
                        let sh = (nearest[p].0 - min_idx) as usize;
                        let sub_off = (nearest[p].1 as usize) * sinc_len;
                        let s_row = &sincs_flat[sub_off..sub_off + sinc_len];
                        unsafe {
                            avx_kernels::accum_avx_f64(
                                &mut combined[sh..sh + sinc_len],
                                w[p],
                                s_row,
                                sinc_len,
                            );
                        }
                    }
                    let c_last = combined[sinc_len];
                    for (chan, &active) in channel_mask.iter().enumerate() {
                        if active {
                            let buf = &wave_in[chan];
                            let res = unsafe {
                                avx_kernels::dot_avx_f64(buf, base, &combined[..sinc_len], sinc_len)
                            } + c_last * buf[base + sinc_len];
                            unsafe {
                                wave_out.write_sample_unchecked(chan, frame + output_offset, &res);
                            }
                        }
                    }
                }
                Some(idx)
            });
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            None
        }
    }

    fn try_sinc_linear(
        sincs_flat: &[f64],
        sinc_len: usize,
        oversampling_factor: usize,
        mut idx: f64,
        nbr_frames: usize,
        channel_mask: &[bool],
        mut t_ratio: f64,
        t_ratio_increment: f64,
        wave_in: &[Vec<f64>],
        wave_out: &mut dyn AdapterMut<'_, f64>,
        output_offset: usize,
    ) -> Option<f64> {
        #[cfg(target_arch = "x86_64")]
        {
            if !has_avx_fma()
                || nbr_frames == 0
                || sinc_len < 8
                || sinc_len % 8 != 0
                || channel_mask.len() != 2
                || !channel_mask[0]
                || !channel_mask[1]
                || wave_in.len() != 2
                || wave_in[0].len() <= sinc_len
                || wave_in[1].len() <= sinc_len
            {
                return None;
            }
            let pad = 2 * sinc_len as isize;
            let os_isize = oversampling_factor as isize;
            let os_f64 = oversampling_factor as f64;
            let w0 = &wave_in[0];
            let w1 = &wave_in[1];
            let mut nearest = [(0isize, 0isize); 2];
            for frame in 0..nbr_frames {
                t_ratio += t_ratio_increment;
                idx += t_ratio;
                get_nearest_times_2(idx, os_isize, &mut nearest);
                let x = idx * os_f64 - (idx * os_f64).floor();
                let b0 = (nearest[0].0 + pad) as usize;
                let b1 = (nearest[1].0 + pad) as usize;
                let s0 = (nearest[0].1 as usize) * sinc_len;
                let s1 = (nearest[1].1 as usize) * sinc_len;
                let row0 = &sincs_flat[s0..s0 + sinc_len];
                let row1 = &sincs_flat[s1..s1 + sinc_len];
                let (r0, r1) = unsafe {
                    let y0_0 = avx_kernels::dot_avx_f64(w0, b0, row0, sinc_len);
                    let y1_0 = avx_kernels::dot_avx_f64(w0, b1, row1, sinc_len);
                    let y0_1 = avx_kernels::dot_avx_f64(w1, b0, row0, sinc_len);
                    let y1_1 = avx_kernels::dot_avx_f64(w1, b1, row1, sinc_len);
                    (y0_0 + x * (y1_0 - y0_0), y0_1 + x * (y1_1 - y0_1))
                };
                unsafe {
                    wave_out.write_sample_unchecked(0, frame + output_offset, &r0);
                    wave_out.write_sample_unchecked(1, frame + output_offset, &r1);
                }
            }
            Some(idx)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            None
        }
    }
}

impl RattleDispatch for f32 {
    fn try_sinc_cubic(
        sincs_flat: &[f32],
        sinc_len: usize,
        oversampling_factor: usize,
        mut idx: f64,
        nbr_frames: usize,
        channel_mask: &[bool],
        mut t_ratio: f64,
        t_ratio_increment: f64,
        wave_in: &[Vec<f32>],
        wave_out: &mut dyn AdapterMut<'_, f32>,
        output_offset: usize,
    ) -> Option<f64> {
        #[cfg(target_arch = "x86_64")]
        {
            if !has_avx_fma()
                || nbr_frames == 0
                || sinc_len < 8
                || sinc_len % 8 != 0
                || oversampling_factor < 4
            {
                return None;
            }
            let active_count = channel_mask.iter().filter(|&&a| a).count();
            if active_count < 2 {
                return None;
            }
            let pad = 2 * sinc_len as isize;
            let os_isize = oversampling_factor as isize;
            let os_f64 = oversampling_factor as f64;
            for (ch, &active) in channel_mask.iter().enumerate() {
                if active && wave_in[ch].len() <= sinc_len {
                    return None;
                }
            }
            return COMBINED_F32.with(|cell| {
                let mut combined = cell.borrow_mut();
                combined.resize(sinc_len + 1, 0.0);
                let mut nearest = [(0isize, 0isize); 4];
                for frame in 0..nbr_frames {
                    t_ratio += t_ratio_increment;
                    idx += t_ratio;
                    get_nearest_times_4(idx, os_isize, &mut nearest);
                    let frac_offset = (idx * os_f64 - (idx * os_f64).floor()) as f32;
                    let w = interp_cubic_weights(frac_offset);
                    let min_idx = nearest[0]
                        .0
                        .min(nearest[1].0)
                        .min(nearest[2].0)
                        .min(nearest[3].0);
                    let base = (min_idx + pad) as usize;
                    combined.fill(0.0);
                    for p in 0..4 {
                        let sh = (nearest[p].0 - min_idx) as usize;
                        let sub_off = (nearest[p].1 as usize) * sinc_len;
                        let s_row = &sincs_flat[sub_off..sub_off + sinc_len];
                        unsafe {
                            avx_kernels::accum_avx_f32(
                                &mut combined[sh..sh + sinc_len],
                                w[p],
                                s_row,
                                sinc_len,
                            );
                        }
                    }
                    let c_last = combined[sinc_len];
                    for (chan, &active) in channel_mask.iter().enumerate() {
                        if active {
                            let buf = &wave_in[chan];
                            let res = unsafe {
                                avx_kernels::dot_avx_f32(buf, base, &combined[..sinc_len], sinc_len)
                            } + c_last * buf[base + sinc_len];
                            unsafe {
                                wave_out.write_sample_unchecked(chan, frame + output_offset, &res);
                            }
                        }
                    }
                }
                Some(idx)
            });
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            None
        }
    }

    fn try_sinc_linear(
        _sincs_flat: &[f32],
        _sinc_len: usize,
        _oversampling_factor: usize,
        _idx: f64,
        _nbr_frames: usize,
        _channel_mask: &[bool],
        _t_ratio: f64,
        _t_ratio_increment: f64,
        _wave_in: &[Vec<f32>],
        _wave_out: &mut dyn AdapterMut<'_, f32>,
        _output_offset: usize,
    ) -> Option<f64> {
        None
    }
}
'''


PROFILE_ADAPTER_RS = r'''//! Gate P profiling instrumentation for unmodified stock rubato v1.0.1.
//! Records cumulative nanoseconds and call counts spent inside the replaced
//! Sinc (Cubic/Linear) and Poly (Cubic/Quintic) inner loops and writes a JSON
//! summary to `RUBATO_PROFILE_OUT` on process exit.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

static KERNEL_NS: AtomicU64 = AtomicU64::new(0);
static KERNEL_CALLS: AtomicU64 = AtomicU64::new(0);
static KERNEL_FRAMES: AtomicU64 = AtomicU64::new(0);
static REGISTERED: AtomicBool = AtomicBool::new(false);

unsafe extern "C" {
    fn atexit(cb: extern "C" fn()) -> std::ffi::c_int;
}

extern "C" fn flush_profile() {
    if let Ok(path) = std::env::var("RUBATO_PROFILE_OUT") {
        let ns = KERNEL_NS.load(Ordering::Relaxed);
        let calls = KERNEL_CALLS.load(Ordering::Relaxed);
        let frames = KERNEL_FRAMES.load(Ordering::Relaxed);
        let payload = format!(
            "{{\"kernel_ns\":{},\"calls\":{},\"frames\":{}}}\n",
            ns, calls, frames
        );
        let _ = std::fs::write(path, payload);
    }
}

pub(crate) struct ProfileGuard {
    start: Instant,
    frames: u64,
}

impl ProfileGuard {
    #[inline]
    pub(crate) fn enter(frames: usize) -> Self {
        if !REGISTERED.swap(true, Ordering::Relaxed) {
            unsafe {
                atexit(flush_profile);
            }
        }
        Self {
            start: Instant::now(),
            frames: frames as u64,
        }
    }
}

impl Drop for ProfileGuard {
    #[inline]
    fn drop(&mut self) {
        let elapsed = self.start.elapsed().as_nanos() as u64;
        KERNEL_NS.fetch_add(elapsed, Ordering::Relaxed);
        KERNEL_CALLS.fetch_add(1, Ordering::Relaxed);
        KERNEL_FRAMES.fetch_add(self.frames, Ordering::Relaxed);
    }
}
'''


def patch_sincs_flat(crate_dir: Path) -> None:
    """Expose `sincs_flat(&self) -> Option<&[T]>` on SincInterpolator & AvxInterpolator."""
    mod_rs = crate_dir / "src" / "sinc_interpolator" / "mod.rs"
    text = mod_rs.read_text()
    target = "    /// Get number of sincs used for oversampling.\n    fn nbr_sincs(&self) -> usize;\n}"
    replacement = (
        "    /// Get number of sincs used for oversampling.\n"
        "    fn nbr_sincs(&self) -> usize;\n\n"
        "    /// Flat row-major sinc table (`oversampling_factor * sinc_len`).\n"
        "    fn sincs_flat(&self) -> Option<&[T]> {\n"
        "        None\n"
        "    }\n"
        "}"
    )
    assert target in text, "Failed to locate SincInterpolator trait end in mod.rs"
    mod_rs.write_text(text.replace(target, replacement, 1))

    avx_rs = crate_dir / "src" / "sinc_interpolator" / "sinc_interpolator_avx.rs"
    text = avx_rs.read_text()
    t1 = "    sincs: Vec<Vec<T::Sinc>>,\n    length: usize,\n    nbr_sincs: usize,\n}"
    r1 = "    sincs: Vec<Vec<T::Sinc>>,\n    sincs_flat: Vec<T>,\n    length: usize,\n    nbr_sincs: usize,\n}"
    assert t1 in text, "Failed to locate AvxInterpolator struct"
    text = text.replace(t1, r1, 1)

    t2 = "    fn nbr_sincs(&self) -> usize {\n        self.nbr_sincs\n    }\n}"
    r2 = (
        "    fn nbr_sincs(&self) -> usize {\n"
        "        self.nbr_sincs\n"
        "    }\n\n"
        "    fn sincs_flat(&self) -> Option<&[T]> {\n"
        "        Some(&self.sincs_flat)\n"
        "    }\n"
        "}"
    )
    assert t2 in text, "Failed to locate AvxInterpolator::nbr_sincs"
    text = text.replace(t2, r2, 1)

    t3 = (
        "        let sincs = make_sincs(sinc_len, oversampling_factor, f_cutoff, window);\n"
        "        let sincs = unsafe { <T as AvxSample>::pack_sincs(sincs) };\n\n"
        "        Ok(Self {\n"
        "            sincs,\n"
        "            length: sinc_len,\n"
        "            nbr_sincs: oversampling_factor,\n"
        "        })"
    )
    r3 = (
        "        let sincs_raw = make_sincs(sinc_len, oversampling_factor, f_cutoff, window);\n"
        "        let mut sincs_flat = Vec::with_capacity(oversampling_factor * sinc_len);\n"
        "        for row in &sincs_raw {\n"
        "            sincs_flat.extend_from_slice(row);\n"
        "        }\n"
        "        let sincs = unsafe { <T as AvxSample>::pack_sincs(sincs_raw) };\n\n"
        "        Ok(Self {\n"
        "            sincs,\n"
        "            sincs_flat,\n"
        "            length: sinc_len,\n"
        "            nbr_sincs: oversampling_factor,\n"
        "        })"
    )
    assert t3 in text, "Failed to locate AvxInterpolator::new"
    avx_rs.write_text(text.replace(t3, r3, 1))


def patch_sample_trait(crate_dir: Path, module_name: str) -> None:
    """Add `crate::<module_name>::RattleDispatch` supertrait to `Sample`."""
    sample_rs = crate_dir / "src" / "sample.rs"
    text = sample_rs.read_text()
    t1 = "        + NeonSample\n        + Send,"
    r1 = f"        + NeonSample\n        + crate::{module_name}::RattleDispatch\n        + Send,"
    assert t1 in text, "Failed to locate Sample trait bounds"
    sample_rs.write_text(text.replace(t1, r1, 1))


def patch_lib_rs(crate_dir: Path, module_name: str) -> None:
    lib_rs = crate_dir / "src" / "lib.rs"
    text = lib_rs.read_text()
    marker = "mod windows;"
    assert marker in text, "Failed to locate mod windows in lib.rs"
    lib_rs.write_text(text.replace(marker, f"{marker}\npub(crate) mod {module_name};", 1))


def patch_dispatch_calls(crate_dir: Path, module_name: str) -> None:
    """Wire whole-chunk dispatch into asynchro_sinc.rs (Cubic & Linear) and asynchro_fast.rs (Cubic & Quintic)."""
    sinc_rs = crate_dir / "src" / "asynchro_sinc.rs"
    text = sinc_rs.read_text()

    cubic_target = "            SincInterpolationType::Cubic => {\n                let oversampling_factor = self.interpolator.nbr_sincs();"
    cubic_repl = (
        "            SincInterpolationType::Cubic => {\n"
        "                let oversampling_factor = self.interpolator.nbr_sincs();\n"
        "                if let Some(sincs_flat) = self.interpolator.sincs_flat() {\n"
        f"                    if let Some(new_idx) = <T as crate::{module_name}::RattleDispatch>::try_sinc_cubic(\n"
        "                        sincs_flat,\n"
        "                        interpolator_len,\n"
        "                        oversampling_factor,\n"
        "                        idx,\n"
        "                        nbr_frames,\n"
        "                        channel_mask,\n"
        "                        t_ratio,\n"
        "                        t_ratio_increment,\n"
        "                        wave_in,\n"
        "                        wave_out,\n"
        "                        output_offset,\n"
        "                    ) {\n"
        "                        return new_idx;\n"
        "                    }\n"
        "                }"
    )
    assert cubic_target in text, "Failed to locate Cubic branch in asynchro_sinc.rs"
    text = text.replace(cubic_target, cubic_repl, 1)

    linear_target = "            SincInterpolationType::Linear => {\n                let oversampling_factor = self.interpolator.nbr_sincs();"
    linear_repl = (
        "            SincInterpolationType::Linear => {\n"
        "                let oversampling_factor = self.interpolator.nbr_sincs();\n"
        "                if let Some(sincs_flat) = self.interpolator.sincs_flat() {\n"
        f"                    if let Some(new_idx) = <T as crate::{module_name}::RattleDispatch>::try_sinc_linear(\n"
        "                        sincs_flat,\n"
        "                        interpolator_len,\n"
        "                        oversampling_factor,\n"
        "                        idx,\n"
        "                        nbr_frames,\n"
        "                        channel_mask,\n"
        "                        t_ratio,\n"
        "                        t_ratio_increment,\n"
        "                        wave_in,\n"
        "                        wave_out,\n"
        "                        output_offset,\n"
        "                    ) {\n"
        "                        return new_idx;\n"
        "                    }\n"
        "                }"
    )
    assert linear_target in text, "Failed to locate Linear branch in asynchro_sinc.rs"
    text = text.replace(linear_target, linear_repl, 1)
    sinc_rs.write_text(text)

    fast_rs = crate_dir / "src" / "asynchro_fast.rs"
    text = fast_rs.read_text()

    poly_cubic_target = "            PolynomialDegree::Cubic => {"
    poly_cubic_repl = (
        "            PolynomialDegree::Cubic => {\n"
        f"                if let Some(new_idx) = <T as crate::{module_name}::RattleDispatch>::try_poly_cubic(\n"
        "                    interpolator_len,\n"
        "                    idx,\n"
        "                    nbr_frames,\n"
        "                    channel_mask,\n"
        "                    t_ratio,\n"
        "                    t_ratio_increment,\n"
        "                    wave_in,\n"
        "                    wave_out,\n"
        "                    output_offset,\n"
        "                ) {\n"
        "                    return new_idx;\n"
        "                }"
    )
    assert poly_cubic_target in text, "Failed to locate Poly Cubic branch in asynchro_fast.rs"
    text = text.replace(poly_cubic_target, poly_cubic_repl, 1)

    poly_quintic_target = "            PolynomialDegree::Quintic => {"
    poly_quintic_repl = (
        "            PolynomialDegree::Quintic => {\n"
        f"                if let Some(new_idx) = <T as crate::{module_name}::RattleDispatch>::try_poly_quintic(\n"
        "                    interpolator_len,\n"
        "                    idx,\n"
        "                    nbr_frames,\n"
        "                    channel_mask,\n"
        "                    t_ratio,\n"
        "                    t_ratio_increment,\n"
        "                    wave_in,\n"
        "                    wave_out,\n"
        "                    output_offset,\n"
        "                ) {\n"
        "                    return new_idx;\n"
        "                }"
    )
    assert poly_quintic_target in text, "Failed to locate Poly Quintic branch in asynchro_fast.rs"
    text = text.replace(poly_quintic_target, poly_quintic_repl, 1)
    fast_rs.write_text(text)


def patch_profile_calls(crate_dir: Path) -> None:
    sinc_rs = crate_dir / "src" / "asynchro_sinc.rs"
    text = sinc_rs.read_text()
    for branch in ["SincInterpolationType::Cubic => {", "SincInterpolationType::Linear => {"]:
        assert branch in text, f"Missing {branch}"
        text = text.replace(
            branch,
            f"{branch}\n                let _guard = crate::profile_adapter::ProfileGuard::enter(nbr_frames);",
            1,
        )
    sinc_rs.write_text(text)

    fast_rs = crate_dir / "src" / "asynchro_fast.rs"
    text = fast_rs.read_text()
    for branch in ["PolynomialDegree::Cubic => {", "PolynomialDegree::Quintic => {"]:
        assert branch in text, f"Missing {branch}"
        text = text.replace(
            branch,
            f"{branch}\n                let _guard = crate::profile_adapter::ProfileGuard::enter(nbr_frames);",
            1,
        )
    fast_rs.write_text(text)


def fresh_copy(dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(STOCK, dst, ignore=shutil.ignore_patterns(".git", "target"))


def main() -> None:
    if not STOCK.exists():
        sys.exit(f"Missing {STOCK}; run ./fetch first.")

    # 1. rubato-rattle
    rattle_dir = WORK / "rubato-rattle"
    fresh_copy(rattle_dir)
    (rattle_dir / "build.rs").write_text(RATTLE_BUILD_RS)
    (rattle_dir / "src" / "rattle_adapter.rs").write_text(RATTLE_ADAPTER_RS)
    patch_lib_rs(rattle_dir, "rattle_adapter")
    patch_sincs_flat(rattle_dir)
    patch_sample_trait(rattle_dir, "rattle_adapter")
    patch_dispatch_calls(rattle_dir, "rattle_adapter")
    print(f"[patch] Generated {rattle_dir}")

    # 2. rubato-backport
    backport_dir = WORK / "rubato-backport"
    fresh_copy(backport_dir)
    (backport_dir / "src" / "backport_adapter.rs").write_text(BACKPORT_ADAPTER_RS)
    patch_lib_rs(backport_dir, "backport_adapter")
    patch_sincs_flat(backport_dir)
    patch_sample_trait(backport_dir, "backport_adapter")
    patch_dispatch_calls(backport_dir, "backport_adapter")
    print(f"[patch] Generated {backport_dir}")

    # 3. rubato-profile
    profile_dir = WORK / "rubato-profile"
    fresh_copy(profile_dir)
    (profile_dir / "src" / "profile_adapter.rs").write_text(PROFILE_ADAPTER_RS)
    patch_lib_rs(profile_dir, "profile_adapter")
    patch_profile_calls(profile_dir)
    print(f"[patch] Generated {profile_dir}")


if __name__ == "__main__":
    main()
