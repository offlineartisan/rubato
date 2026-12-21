//! Optional FFI bridge to the proved Rattle `rubato` kernels.
//!
//! Runtime selection via `RUBATO_RATTLE`:
//! - `rust` (default): pure-Rust implementation
//! - `base` / `all`: proved scalar Rattle baseline kernels (`rubato_base`)
//! - `opt`: proved AVX2 `f32x8`/`f64x4` SIMD Rattle kernels (`rubato_opt`)

use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RattleMode {
    Rust,
    Base,
    Opt,
}

#[inline]
pub fn current_mode() -> RattleMode {
    static MODE: OnceLock<RattleMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        match std::env::var("RUBATO_RATTLE")
            .ok()
            .as_deref()
            .map(str::trim)
        {
            Some("base") | Some("all") => RattleMode::Base,
            Some("opt") => RattleMode::Opt,
            _ => RattleMode::Rust,
        }
    })
}

unsafe extern "C" {
    fn rubato_rattle_sinc_dot_f32_base(
        wave_ptr: *const f32,
        wave_len: usize,
        index: usize,
        sinc_ptr: *const f32,
        sinc_len: usize,
    ) -> f32;
    fn rubato_rattle_sinc_dot_f64_base(
        wave_ptr: *const f64,
        wave_len: usize,
        index: usize,
        sinc_ptr: *const f64,
        sinc_len: usize,
    ) -> f64;
    fn rubato_rattle_sinc_accum_scaled_f32_base(
        out_ptr: *mut f32,
        out_len: usize,
        scale: f32,
        input_ptr: *const f32,
        input_len: usize,
    );
    fn rubato_rattle_sinc_accum_scaled_f64_base(
        out_ptr: *mut f64,
        out_len: usize,
        scale: f64,
        input_ptr: *const f64,
        input_len: usize,
    );
    fn rubato_rattle_sinc_cubic_2ch_block_f32_base(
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
    fn rubato_rattle_sinc_cubic_2ch_block_f64_base(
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
    fn rubato_rattle_sinc_cubic_1ch_block_f32_base(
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
    fn rubato_rattle_sinc_cubic_1ch_block_f64_base(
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
    fn rubato_rattle_sinc_linear_2ch_block_f64_base(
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
    fn rubato_rattle_poly_cubic_2ch_block_f64_base(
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
    fn rubato_rattle_poly_cubic_2ch_block_f32_base(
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
    fn rubato_rattle_poly_cubic_1ch_block_f64_base(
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
    fn rubato_rattle_poly_quintic_1ch_block_f64_base(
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
    fn rubato_rattle_fft_spec_mul_f64_base(
        in_re_ptr: *const f64,
        in_re_len: usize,
        in_im_ptr: *const f64,
        in_im_len: usize,
        flt_re_ptr: *const f64,
        flt_re_len: usize,
        flt_im_ptr: *const f64,
        flt_im_len: usize,
        out_re_ptr: *mut f64,
        out_re_len: usize,
        out_im_ptr: *mut f64,
        out_im_len: usize,
        new_len: usize,
    );
    fn rubato_rattle_fft_spec_mul_f32_base(
        in_re_ptr: *const f32,
        in_re_len: usize,
        in_im_ptr: *const f32,
        in_im_len: usize,
        flt_re_ptr: *const f32,
        flt_re_len: usize,
        flt_im_ptr: *const f32,
        flt_im_len: usize,
        out_re_ptr: *mut f32,
        out_re_len: usize,
        out_im_ptr: *mut f32,
        out_im_len: usize,
        new_len: usize,
    );
    fn rubato_rattle_fft_ola_f64_base(
        output_buf_ptr: *const f64,
        output_buf_len: usize,
        overlap_ptr: *mut f64,
        overlap_len: usize,
        wave_out_ptr: *mut f64,
        wave_out_len: usize,
        n_out: usize,
    );
    fn rubato_rattle_fft_ola_f32_base(
        output_buf_ptr: *const f32,
        output_buf_len: usize,
        overlap_ptr: *mut f32,
        overlap_len: usize,
        wave_out_ptr: *mut f32,
        wave_out_len: usize,
        n_out: usize,
    );
    fn rubato_rattle_real_fft_fwd_unpack_f64_base(
        work_re_ptr: *const f64,
        work_re_len: usize,
        work_im_ptr: *const f64,
        work_im_len: usize,
        tw_re_ptr: *const f64,
        tw_re_len: usize,
        tw_im_ptr: *const f64,
        tw_im_len: usize,
        out_re_ptr: *mut f64,
        out_re_len: usize,
        out_im_ptr: *mut f64,
        out_im_len: usize,
        half: usize,
    );
    fn rubato_rattle_real_fft_fwd_unpack_f32_base(
        work_re_ptr: *const f32,
        work_re_len: usize,
        work_im_ptr: *const f32,
        work_im_len: usize,
        tw_re_ptr: *const f32,
        tw_re_len: usize,
        tw_im_ptr: *const f32,
        tw_im_len: usize,
        out_re_ptr: *mut f32,
        out_re_len: usize,
        out_im_ptr: *mut f32,
        out_im_len: usize,
        half: usize,
    );
    fn rubato_rattle_real_fft_inv_pack_f64_base(
        in_re_ptr: *const f64,
        in_re_len: usize,
        in_im_ptr: *const f64,
        in_im_len: usize,
        tw_re_ptr: *const f64,
        tw_re_len: usize,
        tw_im_ptr: *const f64,
        tw_im_len: usize,
        work_re_ptr: *mut f64,
        work_re_len: usize,
        work_im_ptr: *mut f64,
        work_im_len: usize,
        half: usize,
    );
    fn rubato_rattle_real_fft_inv_pack_f32_base(
        in_re_ptr: *const f32,
        in_re_len: usize,
        in_im_ptr: *const f32,
        in_im_len: usize,
        tw_re_ptr: *const f32,
        tw_re_len: usize,
        tw_im_ptr: *const f32,
        tw_im_len: usize,
        work_re_ptr: *mut f32,
        work_re_len: usize,
        work_im_ptr: *mut f32,
        work_im_len: usize,
        half: usize,
    );
    fn rubato_rattle_cfft_mixed_radix_f64_base(
        n: usize,
        inverse: usize,
        radices_ptr: *const usize,
        radices_len: usize,
        ms_ptr: *const usize,
        ms_len: usize,
        tw_offs_ptr: *const usize,
        tw_offs_len: usize,
        tw_re_ptr: *const f64,
        tw_re_len: usize,
        tw_im_ptr: *const f64,
        tw_im_len: usize,
        c_consts_ptr: *const f64,
        c_consts_len: usize,
        data_re_ptr: *mut f64,
        data_re_len: usize,
        data_im_ptr: *mut f64,
        data_im_len: usize,
        scratch_re_ptr: *mut f64,
        scratch_re_len: usize,
        scratch_im_ptr: *mut f64,
        scratch_im_len: usize,
    );
    fn rubato_rattle_cfft_mixed_radix_f32_base(
        n: usize,
        inverse: usize,
        radices_ptr: *const usize,
        radices_len: usize,
        ms_ptr: *const usize,
        ms_len: usize,
        tw_offs_ptr: *const usize,
        tw_offs_len: usize,
        tw_re_ptr: *const f32,
        tw_re_len: usize,
        tw_im_ptr: *const f32,
        tw_im_len: usize,
        c_consts_ptr: *const f32,
        c_consts_len: usize,
        data_re_ptr: *mut f32,
        data_re_len: usize,
        data_im_ptr: *mut f32,
        data_im_len: usize,
        scratch_re_ptr: *mut f32,
        scratch_re_len: usize,
        scratch_im_ptr: *mut f32,
        scratch_im_len: usize,
    );

    // ---- Opt AVX2 SIMD ----
    fn rubato_rattle_sinc_dot_f32_opt(
        wave_ptr: *const f32,
        wave_len: usize,
        index: usize,
        sinc_ptr: *const f32,
        sinc_len: usize,
    ) -> f32;
    fn rubato_rattle_sinc_dot_f64_opt(
        wave_ptr: *const f64,
        wave_len: usize,
        index: usize,
        sinc_ptr: *const f64,
        sinc_len: usize,
    ) -> f64;
    fn rubato_rattle_sinc_accum_scaled_f32_opt(
        out_ptr: *mut f32,
        out_len: usize,
        scale: f32,
        input_ptr: *const f32,
        input_len: usize,
    );
    fn rubato_rattle_sinc_accum_scaled_f64_opt(
        out_ptr: *mut f64,
        out_len: usize,
        scale: f64,
        input_ptr: *const f64,
        input_len: usize,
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
    fn rubato_rattle_fft_spec_mul_f64_opt(
        in_re_ptr: *const f64,
        in_re_len: usize,
        in_im_ptr: *const f64,
        in_im_len: usize,
        flt_re_ptr: *const f64,
        flt_re_len: usize,
        flt_im_ptr: *const f64,
        flt_im_len: usize,
        out_re_ptr: *mut f64,
        out_re_len: usize,
        out_im_ptr: *mut f64,
        out_im_len: usize,
        new_len: usize,
    );
    fn rubato_rattle_fft_spec_mul_f32_opt(
        in_re_ptr: *const f32,
        in_re_len: usize,
        in_im_ptr: *const f32,
        in_im_len: usize,
        flt_re_ptr: *const f32,
        flt_re_len: usize,
        flt_im_ptr: *const f32,
        flt_im_len: usize,
        out_re_ptr: *mut f32,
        out_re_len: usize,
        out_im_ptr: *mut f32,
        out_im_len: usize,
        new_len: usize,
    );
    fn rubato_rattle_fft_ola_f64_opt(
        output_buf_ptr: *const f64,
        output_buf_len: usize,
        overlap_ptr: *mut f64,
        overlap_len: usize,
        wave_out_ptr: *mut f64,
        wave_out_len: usize,
        n_out: usize,
    );
    fn rubato_rattle_fft_ola_f32_opt(
        output_buf_ptr: *const f32,
        output_buf_len: usize,
        overlap_ptr: *mut f32,
        overlap_len: usize,
        wave_out_ptr: *mut f32,
        wave_out_len: usize,
        n_out: usize,
    );
    fn rubato_rattle_real_fft_fwd_unpack_f64_opt(
        work_re_ptr: *const f64,
        work_re_len: usize,
        work_im_ptr: *const f64,
        work_im_len: usize,
        tw_re_ptr: *const f64,
        tw_re_len: usize,
        tw_im_ptr: *const f64,
        tw_im_len: usize,
        out_re_ptr: *mut f64,
        out_re_len: usize,
        out_im_ptr: *mut f64,
        out_im_len: usize,
        half: usize,
    );
    fn rubato_rattle_real_fft_fwd_unpack_f32_opt(
        work_re_ptr: *const f32,
        work_re_len: usize,
        work_im_ptr: *const f32,
        work_im_len: usize,
        tw_re_ptr: *const f32,
        tw_re_len: usize,
        tw_im_ptr: *const f32,
        tw_im_len: usize,
        out_re_ptr: *mut f32,
        out_re_len: usize,
        out_im_ptr: *mut f32,
        out_im_len: usize,
        half: usize,
    );
    fn rubato_rattle_real_fft_inv_pack_f64_opt(
        in_re_ptr: *const f64,
        in_re_len: usize,
        in_im_ptr: *const f64,
        in_im_len: usize,
        tw_re_ptr: *const f64,
        tw_re_len: usize,
        tw_im_ptr: *const f64,
        tw_im_len: usize,
        work_re_ptr: *mut f64,
        work_re_len: usize,
        work_im_ptr: *mut f64,
        work_im_len: usize,
        half: usize,
    );
    fn rubato_rattle_real_fft_inv_pack_f32_opt(
        in_re_ptr: *const f32,
        in_re_len: usize,
        in_im_ptr: *const f32,
        in_im_len: usize,
        tw_re_ptr: *const f32,
        tw_re_len: usize,
        tw_im_ptr: *const f32,
        tw_im_len: usize,
        work_re_ptr: *mut f32,
        work_re_len: usize,
        work_im_ptr: *mut f32,
        work_im_len: usize,
        half: usize,
    );
    fn rubato_rattle_cfft_mixed_radix_f64_opt(
        n: usize,
        inverse: usize,
        radices_ptr: *const usize,
        radices_len: usize,
        ms_ptr: *const usize,
        ms_len: usize,
        tw_offs_ptr: *const usize,
        tw_offs_len: usize,
        tw_re_ptr: *const f64,
        tw_re_len: usize,
        tw_im_ptr: *const f64,
        tw_im_len: usize,
        c_consts_ptr: *const f64,
        c_consts_len: usize,
        data_re_ptr: *mut f64,
        data_re_len: usize,
        data_im_ptr: *mut f64,
        data_im_len: usize,
        scratch_re_ptr: *mut f64,
        scratch_re_len: usize,
        scratch_im_ptr: *mut f64,
        scratch_im_len: usize,
    );
    fn rubato_rattle_cfft_mixed_radix_f32_opt(
        n: usize,
        inverse: usize,
        radices_ptr: *const usize,
        radices_len: usize,
        ms_ptr: *const usize,
        ms_len: usize,
        tw_offs_ptr: *const usize,
        tw_offs_len: usize,
        tw_re_ptr: *const f32,
        tw_re_len: usize,
        tw_im_ptr: *const f32,
        tw_im_len: usize,
        c_consts_ptr: *const f32,
        c_consts_len: usize,
        data_re_ptr: *mut f32,
        data_re_len: usize,
        data_im_ptr: *mut f32,
        data_im_len: usize,
        scratch_re_ptr: *mut f32,
        scratch_re_len: usize,
        scratch_im_ptr: *mut f32,
        scratch_im_len: usize,
    );
}

#[inline]
pub fn sinc_dot_f32(mode: RattleMode, wave: &[f32], index: usize, sinc: &[f32]) -> f32 {
    unsafe {
        match mode {
            RattleMode::Opt => rubato_rattle_sinc_dot_f32_opt(
                wave.as_ptr(),
                wave.len(),
                index,
                sinc.as_ptr(),
                sinc.len(),
            ),
            RattleMode::Base => rubato_rattle_sinc_dot_f32_base(
                wave.as_ptr(),
                wave.len(),
                index,
                sinc.as_ptr(),
                sinc.len(),
            ),
            RattleMode::Rust => unreachable!(),
        }
    }
}

#[inline]
pub fn sinc_dot_f64(mode: RattleMode, wave: &[f64], index: usize, sinc: &[f64]) -> f64 {
    unsafe {
        match mode {
            RattleMode::Opt => rubato_rattle_sinc_dot_f64_opt(
                wave.as_ptr(),
                wave.len(),
                index,
                sinc.as_ptr(),
                sinc.len(),
            ),
            RattleMode::Base => rubato_rattle_sinc_dot_f64_base(
                wave.as_ptr(),
                wave.len(),
                index,
                sinc.as_ptr(),
                sinc.len(),
            ),
            RattleMode::Rust => unreachable!(),
        }
    }
}

#[inline]
pub fn sinc_accum_scaled_f32(mode: RattleMode, out: &mut [f32], scale: f32, input: &[f32]) {
    unsafe {
        match mode {
            RattleMode::Opt => rubato_rattle_sinc_accum_scaled_f32_opt(
                out.as_mut_ptr(),
                out.len(),
                scale,
                input.as_ptr(),
                input.len(),
            ),
            RattleMode::Base => rubato_rattle_sinc_accum_scaled_f32_base(
                out.as_mut_ptr(),
                out.len(),
                scale,
                input.as_ptr(),
                input.len(),
            ),
            RattleMode::Rust => unreachable!(),
        }
    }
}

#[inline]
pub fn sinc_accum_scaled_f64(mode: RattleMode, out: &mut [f64], scale: f64, input: &[f64]) {
    unsafe {
        match mode {
            RattleMode::Opt => rubato_rattle_sinc_accum_scaled_f64_opt(
                out.as_mut_ptr(),
                out.len(),
                scale,
                input.as_ptr(),
                input.len(),
            ),
            RattleMode::Base => rubato_rattle_sinc_accum_scaled_f64_base(
                out.as_mut_ptr(),
                out.len(),
                scale,
                input.as_ptr(),
                input.len(),
            ),
            RattleMode::Rust => unreachable!(),
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn sinc_cubic_2ch_block_f32(
    mode: RattleMode,
    sincs: &[f32],
    sinc_len: usize,
    wave0: &[f32],
    wave1: &[f32],
    bases: &[usize],
    subs: &[usize],
    shifts: &[usize],
    weights: &[f32],
    combined: &mut [f32],
    out: &mut [f32],
    output_offset: usize,
    nbr_frames: usize,
) {
    unsafe {
        match mode {
            RattleMode::Opt => rubato_rattle_sinc_cubic_2ch_block_f32_opt(
                sincs.as_ptr(),
                sincs.len(),
                sinc_len,
                wave0.as_ptr(),
                wave0.len(),
                wave1.as_ptr(),
                wave1.len(),
                bases.as_ptr(),
                bases.len(),
                subs.as_ptr(),
                subs.len(),
                shifts.as_ptr(),
                shifts.len(),
                weights.as_ptr(),
                weights.len(),
                combined.as_mut_ptr(),
                combined.len(),
                out.as_mut_ptr(),
                out.len(),
                output_offset,
                nbr_frames,
            ),
            RattleMode::Base => rubato_rattle_sinc_cubic_2ch_block_f32_base(
                sincs.as_ptr(),
                sincs.len(),
                sinc_len,
                wave0.as_ptr(),
                wave0.len(),
                wave1.as_ptr(),
                wave1.len(),
                bases.as_ptr(),
                bases.len(),
                subs.as_ptr(),
                subs.len(),
                shifts.as_ptr(),
                shifts.len(),
                weights.as_ptr(),
                weights.len(),
                combined.as_mut_ptr(),
                combined.len(),
                out.as_mut_ptr(),
                out.len(),
                output_offset,
                nbr_frames,
            ),
            RattleMode::Rust => unreachable!(),
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn sinc_cubic_2ch_block_f64(
    mode: RattleMode,
    sincs: &[f64],
    sinc_len: usize,
    wave0: &[f64],
    wave1: &[f64],
    bases: &[usize],
    subs: &[usize],
    shifts: &[usize],
    weights: &[f64],
    combined: &mut [f64],
    out: &mut [f64],
    output_offset: usize,
    nbr_frames: usize,
) {
    unsafe {
        match mode {
            RattleMode::Opt => rubato_rattle_sinc_cubic_2ch_block_f64_opt(
                sincs.as_ptr(),
                sincs.len(),
                sinc_len,
                wave0.as_ptr(),
                wave0.len(),
                wave1.as_ptr(),
                wave1.len(),
                bases.as_ptr(),
                bases.len(),
                subs.as_ptr(),
                subs.len(),
                shifts.as_ptr(),
                shifts.len(),
                weights.as_ptr(),
                weights.len(),
                combined.as_mut_ptr(),
                combined.len(),
                out.as_mut_ptr(),
                out.len(),
                output_offset,
                nbr_frames,
            ),
            RattleMode::Base => rubato_rattle_sinc_cubic_2ch_block_f64_base(
                sincs.as_ptr(),
                sincs.len(),
                sinc_len,
                wave0.as_ptr(),
                wave0.len(),
                wave1.as_ptr(),
                wave1.len(),
                bases.as_ptr(),
                bases.len(),
                subs.as_ptr(),
                subs.len(),
                shifts.as_ptr(),
                shifts.len(),
                weights.as_ptr(),
                weights.len(),
                combined.as_mut_ptr(),
                combined.len(),
                out.as_mut_ptr(),
                out.len(),
                output_offset,
                nbr_frames,
            ),
            RattleMode::Rust => unreachable!(),
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn sinc_cubic_1ch_block_f32(
    mode: RattleMode,
    sincs: &[f32],
    sinc_len: usize,
    wave: &[f32],
    bases: &[usize],
    subs: &[usize],
    fracs: &[f32],
    out: &mut [f32],
    output_offset: usize,
    nbr_frames: usize,
) {
    unsafe {
        match mode {
            RattleMode::Opt => rubato_rattle_sinc_cubic_1ch_block_f32_opt(
                sincs.as_ptr(),
                sincs.len(),
                sinc_len,
                wave.as_ptr(),
                wave.len(),
                bases.as_ptr(),
                bases.len(),
                subs.as_ptr(),
                subs.len(),
                fracs.as_ptr(),
                fracs.len(),
                out.as_mut_ptr(),
                out.len(),
                output_offset,
                nbr_frames,
            ),
            RattleMode::Base => rubato_rattle_sinc_cubic_1ch_block_f32_base(
                sincs.as_ptr(),
                sincs.len(),
                sinc_len,
                wave.as_ptr(),
                wave.len(),
                bases.as_ptr(),
                bases.len(),
                subs.as_ptr(),
                subs.len(),
                fracs.as_ptr(),
                fracs.len(),
                out.as_mut_ptr(),
                out.len(),
                output_offset,
                nbr_frames,
            ),
            RattleMode::Rust => unreachable!(),
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn sinc_cubic_1ch_block_f64(
    mode: RattleMode,
    sincs: &[f64],
    sinc_len: usize,
    wave: &[f64],
    bases: &[usize],
    subs: &[usize],
    fracs: &[f64],
    out: &mut [f64],
    output_offset: usize,
    nbr_frames: usize,
) {
    unsafe {
        match mode {
            RattleMode::Opt => rubato_rattle_sinc_cubic_1ch_block_f64_opt(
                sincs.as_ptr(),
                sincs.len(),
                sinc_len,
                wave.as_ptr(),
                wave.len(),
                bases.as_ptr(),
                bases.len(),
                subs.as_ptr(),
                subs.len(),
                fracs.as_ptr(),
                fracs.len(),
                out.as_mut_ptr(),
                out.len(),
                output_offset,
                nbr_frames,
            ),
            RattleMode::Base => rubato_rattle_sinc_cubic_1ch_block_f64_base(
                sincs.as_ptr(),
                sincs.len(),
                sinc_len,
                wave.as_ptr(),
                wave.len(),
                bases.as_ptr(),
                bases.len(),
                subs.as_ptr(),
                subs.len(),
                fracs.as_ptr(),
                fracs.len(),
                out.as_mut_ptr(),
                out.len(),
                output_offset,
                nbr_frames,
            ),
            RattleMode::Rust => unreachable!(),
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn sinc_linear_2ch_block_f64(
    mode: RattleMode,
    sincs: &[f64],
    sinc_len: usize,
    wave0: &[f64],
    wave1: &[f64],
    bases: &[usize],
    subs: &[usize],
    fracs: &[f64],
    out: &mut [f64],
    output_offset: usize,
    nbr_frames: usize,
) {
    unsafe {
        match mode {
            RattleMode::Opt => rubato_rattle_sinc_linear_2ch_block_f64_opt(
                sincs.as_ptr(),
                sincs.len(),
                sinc_len,
                wave0.as_ptr(),
                wave0.len(),
                wave1.as_ptr(),
                wave1.len(),
                bases.as_ptr(),
                bases.len(),
                subs.as_ptr(),
                subs.len(),
                fracs.as_ptr(),
                fracs.len(),
                out.as_mut_ptr(),
                out.len(),
                output_offset,
                nbr_frames,
            ),
            RattleMode::Base => rubato_rattle_sinc_linear_2ch_block_f64_base(
                sincs.as_ptr(),
                sincs.len(),
                sinc_len,
                wave0.as_ptr(),
                wave0.len(),
                wave1.as_ptr(),
                wave1.len(),
                bases.as_ptr(),
                bases.len(),
                subs.as_ptr(),
                subs.len(),
                fracs.as_ptr(),
                fracs.len(),
                out.as_mut_ptr(),
                out.len(),
                output_offset,
                nbr_frames,
            ),
            RattleMode::Rust => unreachable!(),
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn poly_cubic_2ch_block_f64(
    mode: RattleMode,
    wave0: &[f64],
    wave1: &[f64],
    starts: &[usize],
    fracs: &[f64],
    out: &mut [f64],
    output_offset: usize,
    nbr_frames: usize,
) {
    unsafe {
        match mode {
            RattleMode::Opt => rubato_rattle_poly_cubic_2ch_block_f64_opt(
                wave0.as_ptr(),
                wave0.len(),
                wave1.as_ptr(),
                wave1.len(),
                starts.as_ptr(),
                starts.len(),
                fracs.as_ptr(),
                fracs.len(),
                out.as_mut_ptr(),
                out.len(),
                output_offset,
                nbr_frames,
            ),
            RattleMode::Base => rubato_rattle_poly_cubic_2ch_block_f64_base(
                wave0.as_ptr(),
                wave0.len(),
                wave1.as_ptr(),
                wave1.len(),
                starts.as_ptr(),
                starts.len(),
                fracs.as_ptr(),
                fracs.len(),
                out.as_mut_ptr(),
                out.len(),
                output_offset,
                nbr_frames,
            ),
            RattleMode::Rust => unreachable!(),
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn poly_cubic_2ch_block_f32(
    mode: RattleMode,
    wave0: &[f32],
    wave1: &[f32],
    starts: &[usize],
    fracs: &[f32],
    out: &mut [f32],
    output_offset: usize,
    nbr_frames: usize,
) {
    unsafe {
        match mode {
            RattleMode::Opt => rubato_rattle_poly_cubic_2ch_block_f32_opt(
                wave0.as_ptr(),
                wave0.len(),
                wave1.as_ptr(),
                wave1.len(),
                starts.as_ptr(),
                starts.len(),
                fracs.as_ptr(),
                fracs.len(),
                out.as_mut_ptr(),
                out.len(),
                output_offset,
                nbr_frames,
            ),
            RattleMode::Base => rubato_rattle_poly_cubic_2ch_block_f32_base(
                wave0.as_ptr(),
                wave0.len(),
                wave1.as_ptr(),
                wave1.len(),
                starts.as_ptr(),
                starts.len(),
                fracs.as_ptr(),
                fracs.len(),
                out.as_mut_ptr(),
                out.len(),
                output_offset,
                nbr_frames,
            ),
            RattleMode::Rust => unreachable!(),
        }
    }
}

#[inline]
pub fn poly_cubic_1ch_block_f64(
    mode: RattleMode,
    wave: &[f64],
    starts: &[usize],
    fracs: &[f64],
    out: &mut [f64],
    output_offset: usize,
    nbr_frames: usize,
) {
    unsafe {
        match mode {
            RattleMode::Opt => rubato_rattle_poly_cubic_1ch_block_f64_opt(
                wave.as_ptr(),
                wave.len(),
                starts.as_ptr(),
                starts.len(),
                fracs.as_ptr(),
                fracs.len(),
                out.as_mut_ptr(),
                out.len(),
                output_offset,
                nbr_frames,
            ),
            RattleMode::Base => rubato_rattle_poly_cubic_1ch_block_f64_base(
                wave.as_ptr(),
                wave.len(),
                starts.as_ptr(),
                starts.len(),
                fracs.as_ptr(),
                fracs.len(),
                out.as_mut_ptr(),
                out.len(),
                output_offset,
                nbr_frames,
            ),
            RattleMode::Rust => unreachable!(),
        }
    }
}

#[inline]
pub fn poly_quintic_1ch_block_f64(
    mode: RattleMode,
    wave: &[f64],
    starts: &[usize],
    fracs: &[f64],
    out: &mut [f64],
    output_offset: usize,
    nbr_frames: usize,
) {
    unsafe {
        match mode {
            RattleMode::Opt => rubato_rattle_poly_quintic_1ch_block_f64_opt(
                wave.as_ptr(),
                wave.len(),
                starts.as_ptr(),
                starts.len(),
                fracs.as_ptr(),
                fracs.len(),
                out.as_mut_ptr(),
                out.len(),
                output_offset,
                nbr_frames,
            ),
            RattleMode::Base => rubato_rattle_poly_quintic_1ch_block_f64_base(
                wave.as_ptr(),
                wave.len(),
                starts.as_ptr(),
                starts.len(),
                fracs.as_ptr(),
                fracs.len(),
                out.as_mut_ptr(),
                out.len(),
                output_offset,
                nbr_frames,
            ),
            RattleMode::Rust => unreachable!(),
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn fft_spec_mul_f64(
    mode: RattleMode,
    in_re: &[f64],
    in_im: &[f64],
    flt_re: &[f64],
    flt_im: &[f64],
    out_re: &mut [f64],
    out_im: &mut [f64],
    new_len: usize,
) {
    unsafe {
        match mode {
            RattleMode::Opt => rubato_rattle_fft_spec_mul_f64_opt(
                in_re.as_ptr(),
                in_re.len(),
                in_im.as_ptr(),
                in_im.len(),
                flt_re.as_ptr(),
                flt_re.len(),
                flt_im.as_ptr(),
                flt_im.len(),
                out_re.as_mut_ptr(),
                out_re.len(),
                out_im.as_mut_ptr(),
                out_im.len(),
                new_len,
            ),
            RattleMode::Base => rubato_rattle_fft_spec_mul_f64_base(
                in_re.as_ptr(),
                in_re.len(),
                in_im.as_ptr(),
                in_im.len(),
                flt_re.as_ptr(),
                flt_re.len(),
                flt_im.as_ptr(),
                flt_im.len(),
                out_re.as_mut_ptr(),
                out_re.len(),
                out_im.as_mut_ptr(),
                out_im.len(),
                new_len,
            ),
            RattleMode::Rust => unreachable!(),
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn fft_spec_mul_f32(
    mode: RattleMode,
    in_re: &[f32],
    in_im: &[f32],
    flt_re: &[f32],
    flt_im: &[f32],
    out_re: &mut [f32],
    out_im: &mut [f32],
    new_len: usize,
) {
    unsafe {
        match mode {
            RattleMode::Opt => rubato_rattle_fft_spec_mul_f32_opt(
                in_re.as_ptr(),
                in_re.len(),
                in_im.as_ptr(),
                in_im.len(),
                flt_re.as_ptr(),
                flt_re.len(),
                flt_im.as_ptr(),
                flt_im.len(),
                out_re.as_mut_ptr(),
                out_re.len(),
                out_im.as_mut_ptr(),
                out_im.len(),
                new_len,
            ),
            RattleMode::Base => rubato_rattle_fft_spec_mul_f32_base(
                in_re.as_ptr(),
                in_re.len(),
                in_im.as_ptr(),
                in_im.len(),
                flt_re.as_ptr(),
                flt_re.len(),
                flt_im.as_ptr(),
                flt_im.len(),
                out_re.as_mut_ptr(),
                out_re.len(),
                out_im.as_mut_ptr(),
                out_im.len(),
                new_len,
            ),
            RattleMode::Rust => unreachable!(),
        }
    }
}

#[inline]
pub fn fft_ola_f64(
    mode: RattleMode,
    output_buf: &[f64],
    overlap: &mut [f64],
    wave_out: &mut [f64],
    n_out: usize,
) {
    unsafe {
        match mode {
            RattleMode::Opt => rubato_rattle_fft_ola_f64_opt(
                output_buf.as_ptr(),
                output_buf.len(),
                overlap.as_mut_ptr(),
                overlap.len(),
                wave_out.as_mut_ptr(),
                wave_out.len(),
                n_out,
            ),
            RattleMode::Base => rubato_rattle_fft_ola_f64_base(
                output_buf.as_ptr(),
                output_buf.len(),
                overlap.as_mut_ptr(),
                overlap.len(),
                wave_out.as_mut_ptr(),
                wave_out.len(),
                n_out,
            ),
            RattleMode::Rust => unreachable!(),
        }
    }
}

#[inline]
pub fn fft_ola_f32(
    mode: RattleMode,
    output_buf: &[f32],
    overlap: &mut [f32],
    wave_out: &mut [f32],
    n_out: usize,
) {
    unsafe {
        match mode {
            RattleMode::Opt => rubato_rattle_fft_ola_f32_opt(
                output_buf.as_ptr(),
                output_buf.len(),
                overlap.as_mut_ptr(),
                overlap.len(),
                wave_out.as_mut_ptr(),
                wave_out.len(),
                n_out,
            ),
            RattleMode::Base => rubato_rattle_fft_ola_f32_base(
                output_buf.as_ptr(),
                output_buf.len(),
                overlap.as_mut_ptr(),
                overlap.len(),
                wave_out.as_mut_ptr(),
                wave_out.len(),
                n_out,
            ),
            RattleMode::Rust => unreachable!(),
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn real_fft_fwd_unpack_f64(
    mode: RattleMode,
    work_re: &[f64],
    work_im: &[f64],
    tw_re: &[f64],
    tw_im: &[f64],
    out_re: &mut [f64],
    out_im: &mut [f64],
    half: usize,
) {
    unsafe {
        match mode {
            RattleMode::Opt => rubato_rattle_real_fft_fwd_unpack_f64_opt(
                work_re.as_ptr(),
                work_re.len(),
                work_im.as_ptr(),
                work_im.len(),
                tw_re.as_ptr(),
                tw_re.len(),
                tw_im.as_ptr(),
                tw_im.len(),
                out_re.as_mut_ptr(),
                out_re.len(),
                out_im.as_mut_ptr(),
                out_im.len(),
                half,
            ),
            RattleMode::Base => rubato_rattle_real_fft_fwd_unpack_f64_base(
                work_re.as_ptr(),
                work_re.len(),
                work_im.as_ptr(),
                work_im.len(),
                tw_re.as_ptr(),
                tw_re.len(),
                tw_im.as_ptr(),
                tw_im.len(),
                out_re.as_mut_ptr(),
                out_re.len(),
                out_im.as_mut_ptr(),
                out_im.len(),
                half,
            ),
            RattleMode::Rust => unreachable!(),
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn real_fft_fwd_unpack_f32(
    mode: RattleMode,
    work_re: &[f32],
    work_im: &[f32],
    tw_re: &[f32],
    tw_im: &[f32],
    out_re: &mut [f32],
    out_im: &mut [f32],
    half: usize,
) {
    unsafe {
        match mode {
            RattleMode::Opt => rubato_rattle_real_fft_fwd_unpack_f32_opt(
                work_re.as_ptr(),
                work_re.len(),
                work_im.as_ptr(),
                work_im.len(),
                tw_re.as_ptr(),
                tw_re.len(),
                tw_im.as_ptr(),
                tw_im.len(),
                out_re.as_mut_ptr(),
                out_re.len(),
                out_im.as_mut_ptr(),
                out_im.len(),
                half,
            ),
            RattleMode::Base => rubato_rattle_real_fft_fwd_unpack_f32_base(
                work_re.as_ptr(),
                work_re.len(),
                work_im.as_ptr(),
                work_im.len(),
                tw_re.as_ptr(),
                tw_re.len(),
                tw_im.as_ptr(),
                tw_im.len(),
                out_re.as_mut_ptr(),
                out_re.len(),
                out_im.as_mut_ptr(),
                out_im.len(),
                half,
            ),
            RattleMode::Rust => unreachable!(),
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn real_fft_inv_pack_f64(
    mode: RattleMode,
    in_re: &[f64],
    in_im: &[f64],
    tw_re: &[f64],
    tw_im: &[f64],
    work_re: &mut [f64],
    work_im: &mut [f64],
    half: usize,
) {
    unsafe {
        match mode {
            RattleMode::Opt => rubato_rattle_real_fft_inv_pack_f64_opt(
                in_re.as_ptr(),
                in_re.len(),
                in_im.as_ptr(),
                in_im.len(),
                tw_re.as_ptr(),
                tw_re.len(),
                tw_im.as_ptr(),
                tw_im.len(),
                work_re.as_mut_ptr(),
                work_re.len(),
                work_im.as_mut_ptr(),
                work_im.len(),
                half,
            ),
            RattleMode::Base => rubato_rattle_real_fft_inv_pack_f64_base(
                in_re.as_ptr(),
                in_re.len(),
                in_im.as_ptr(),
                in_im.len(),
                tw_re.as_ptr(),
                tw_re.len(),
                tw_im.as_ptr(),
                tw_im.len(),
                work_re.as_mut_ptr(),
                work_re.len(),
                work_im.as_mut_ptr(),
                work_im.len(),
                half,
            ),
            RattleMode::Rust => unreachable!(),
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn real_fft_inv_pack_f32(
    mode: RattleMode,
    in_re: &[f32],
    in_im: &[f32],
    tw_re: &[f32],
    tw_im: &[f32],
    work_re: &mut [f32],
    work_im: &mut [f32],
    half: usize,
) {
    unsafe {
        match mode {
            RattleMode::Opt => rubato_rattle_real_fft_inv_pack_f32_opt(
                in_re.as_ptr(),
                in_re.len(),
                in_im.as_ptr(),
                in_im.len(),
                tw_re.as_ptr(),
                tw_re.len(),
                tw_im.as_ptr(),
                tw_im.len(),
                work_re.as_mut_ptr(),
                work_re.len(),
                work_im.as_mut_ptr(),
                work_im.len(),
                half,
            ),
            RattleMode::Base => rubato_rattle_real_fft_inv_pack_f32_base(
                in_re.as_ptr(),
                in_re.len(),
                in_im.as_ptr(),
                in_im.len(),
                tw_re.as_ptr(),
                tw_re.len(),
                tw_im.as_ptr(),
                tw_im.len(),
                work_re.as_mut_ptr(),
                work_re.len(),
                work_im.as_mut_ptr(),
                work_im.len(),
                half,
            ),
            RattleMode::Rust => unreachable!(),
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn cfft_mixed_radix_f64(
    mode: RattleMode,
    n: usize,
    inverse: usize,
    radices: &[usize],
    ms: &[usize],
    tw_offs: &[usize],
    tw_re: &[f64],
    tw_im: &[f64],
    c_consts: &[f64],
    data_re: &mut [f64],
    data_im: &mut [f64],
    scratch_re: &mut [f64],
    scratch_im: &mut [f64],
) {
    unsafe {
        match mode {
            RattleMode::Opt => rubato_rattle_cfft_mixed_radix_f64_opt(
                n,
                inverse,
                radices.as_ptr(),
                radices.len(),
                ms.as_ptr(),
                ms.len(),
                tw_offs.as_ptr(),
                tw_offs.len(),
                tw_re.as_ptr(),
                tw_re.len(),
                tw_im.as_ptr(),
                tw_im.len(),
                c_consts.as_ptr(),
                c_consts.len(),
                data_re.as_mut_ptr(),
                data_re.len(),
                data_im.as_mut_ptr(),
                data_im.len(),
                scratch_re.as_mut_ptr(),
                scratch_re.len(),
                scratch_im.as_mut_ptr(),
                scratch_im.len(),
            ),
            RattleMode::Base => rubato_rattle_cfft_mixed_radix_f64_base(
                n,
                inverse,
                radices.as_ptr(),
                radices.len(),
                ms.as_ptr(),
                ms.len(),
                tw_offs.as_ptr(),
                tw_offs.len(),
                tw_re.as_ptr(),
                tw_re.len(),
                tw_im.as_ptr(),
                tw_im.len(),
                c_consts.as_ptr(),
                c_consts.len(),
                data_re.as_mut_ptr(),
                data_re.len(),
                data_im.as_mut_ptr(),
                data_im.len(),
                scratch_re.as_mut_ptr(),
                scratch_re.len(),
                scratch_im.as_mut_ptr(),
                scratch_im.len(),
            ),
            RattleMode::Rust => unreachable!(),
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn cfft_mixed_radix_f32(
    mode: RattleMode,
    n: usize,
    inverse: usize,
    radices: &[usize],
    ms: &[usize],
    tw_offs: &[usize],
    tw_re: &[f32],
    tw_im: &[f32],
    c_consts: &[f32],
    data_re: &mut [f32],
    data_im: &mut [f32],
    scratch_re: &mut [f32],
    scratch_im: &mut [f32],
) {
    unsafe {
        match mode {
            RattleMode::Opt => rubato_rattle_cfft_mixed_radix_f32_opt(
                n,
                inverse,
                radices.as_ptr(),
                radices.len(),
                ms.as_ptr(),
                ms.len(),
                tw_offs.as_ptr(),
                tw_offs.len(),
                tw_re.as_ptr(),
                tw_re.len(),
                tw_im.as_ptr(),
                tw_im.len(),
                c_consts.as_ptr(),
                c_consts.len(),
                data_re.as_mut_ptr(),
                data_re.len(),
                data_im.as_mut_ptr(),
                data_im.len(),
                scratch_re.as_mut_ptr(),
                scratch_re.len(),
                scratch_im.as_mut_ptr(),
                scratch_im.len(),
            ),
            RattleMode::Base => rubato_rattle_cfft_mixed_radix_f32_base(
                n,
                inverse,
                radices.as_ptr(),
                radices.len(),
                ms.as_ptr(),
                ms.len(),
                tw_offs.as_ptr(),
                tw_offs.len(),
                tw_re.as_ptr(),
                tw_re.len(),
                tw_im.as_ptr(),
                tw_im.len(),
                c_consts.as_ptr(),
                c_consts.len(),
                data_re.as_mut_ptr(),
                data_re.len(),
                data_im.as_mut_ptr(),
                data_im.len(),
                scratch_re.as_mut_ptr(),
                scratch_re.len(),
                scratch_im.as_mut_ptr(),
                scratch_im.len(),
            ),
            RattleMode::Rust => unreachable!(),
        }
    }
}
