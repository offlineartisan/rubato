//! Pure-Rust (`std`-only) port of `rubato` v5.1.1 covering:
//! - `Async<T>::new_sinc` (Cubic, Quadratic, Linear, Nearest; BlackmanHarris2 & all 6 windows)
//! - `Async<T>::new_poly` (Septic, Quintic, Cubic, Linear, Nearest)
//! - `Fft<T>` (FixedSync::{Input, Output, Both}) with self-contained mixed-radix + Bluestein Real FFT
//!
//! Zero external crate dependencies; slice-based `InterleavedBuf` replaces `audioadapter`.

use std::alloc::{self, Layout};
use std::error;
use std::fmt;
use std::marker::PhantomData;
use std::mem;
use std::ops::{
    Add, AddAssign, Deref, DerefMut, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign,
};
use std::ptr::NonNull;
use std::slice;

// ============================================================================
// Sample & CoerceFrom
// ============================================================================

/// Coercion trait matching `rubato::sample::CoerceFrom`.
pub trait CoerceFrom<T> {
    fn coerce_from(value: T) -> Self;
}

impl CoerceFrom<usize> for f32 {
    #[inline]
    fn coerce_from(value: usize) -> Self {
        value as f32
    }
}

impl CoerceFrom<usize> for f64 {
    #[inline]
    fn coerce_from(value: usize) -> Self {
        value as f64
    }
}

impl CoerceFrom<f64> for f32 {
    #[inline]
    fn coerce_from(value: f64) -> Self {
        value as f32
    }
}

impl CoerceFrom<f64> for f64 {
    #[inline]
    fn coerce_from(value: f64) -> Self {
        value
    }
}

impl CoerceFrom<f32> for f32 {
    #[inline]
    fn coerce_from(value: f32) -> Self {
        value
    }
}

impl CoerceFrom<f32> for f64 {
    #[inline]
    fn coerce_from(value: f32) -> Self {
        value as f64
    }
}

/// Sample trait governing `f32` and `f64` processing without `num-traits`.
pub trait Sample:
    Copy
    + Default
    + PartialEq
    + PartialOrd
    + CoerceFrom<usize>
    + CoerceFrom<f64>
    + CoerceFrom<f32>
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + AddAssign
    + SubAssign
    + MulAssign
    + DivAssign
    + Send
    + Sync
    + fmt::Debug
    + 'static
    + AvxSample
    + SseSample
    + RattleSample
{
    const PI: Self;
    const ZERO: Self;
    const ONE: Self;

    fn zero() -> Self {
        Self::ZERO
    }

    fn one() -> Self {
        Self::ONE
    }

    fn sin(self) -> Self;
    fn cos(self) -> Self;
    fn to_f64(self) -> f64;
    fn is_zero_bits(self) -> bool;

    #[inline]
    fn coerce<U>(value: U) -> Self
    where
        Self: CoerceFrom<U>,
    {
        Self::coerce_from(value)
    }
}

impl Sample for f32 {
    const PI: Self = std::f32::consts::PI;
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;

    #[inline]
    fn sin(self) -> Self {
        f32::sin(self)
    }

    #[inline]
    fn cos(self) -> Self {
        f32::cos(self)
    }

    #[inline]
    fn to_f64(self) -> f64 {
        self as f64
    }

    #[inline]
    fn is_zero_bits(self) -> bool {
        self.to_bits() == 0
    }
}

impl Sample for f64 {
    const PI: Self = std::f64::consts::PI;
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;

    #[inline]
    fn sin(self) -> Self {
        f64::sin(self)
    }

    #[inline]
    fn cos(self) -> Self {
        f64::cos(self)
    }

    #[inline]
    fn to_f64(self) -> f64 {
        self
    }

    #[inline]
    fn is_zero_bits(self) -> bool {
        self.to_bits() == 0
    }
}

// ============================================================================
// Errors
// ============================================================================

#[derive(Clone, Copy, PartialEq)]
pub enum ResamplerConstructionError {
    InvalidSampleRate { input: usize, output: usize },
    InvalidRelativeRatio(f64),
    InvalidRatio(f64),
    InvalidChunkSize(usize),
}

impl fmt::Display for ResamplerConstructionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::InvalidSampleRate { input, output } => write!(
                f,
                "Input and output sample rates must both be > 0. Provided input: {input}, provided output: {output}"
            ),
            Self::InvalidRatio(v) => write!(
                f,
                "Invalid resample_ratio provided: {v}. resample_ratio must be finite and > 0"
            ),
            Self::InvalidRelativeRatio(v) => write!(
                f,
                "Invalid max_resample_ratio_relative provided: {v}. Must be finite and >= 1"
            ),
            Self::InvalidChunkSize(v) => write!(
                f,
                "Invalid chunk_size provided: {v}. chunk_size must be >= 1"
            ),
        }
    }
}

impl fmt::Debug for ResamplerConstructionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self}")
    }
}

impl error::Error for ResamplerConstructionError {}

#[derive(Clone, Copy, PartialEq)]
pub enum ResampleError {
    RatioOutOfBounds {
        provided: f64,
        original: f64,
        max_relative_ratio: f64,
    },
    WrongNumberOfInputChannels {
        expected: usize,
        actual: usize,
    },
    WrongNumberOfOutputChannels {
        expected: usize,
        actual: usize,
    },
    WrongNumberOfMaskChannels {
        expected: usize,
        actual: usize,
    },
    InsufficientInputBufferSize {
        expected: usize,
        actual: usize,
    },
    InsufficientOutputBufferSize {
        expected: usize,
        actual: usize,
    },
    InvalidChunkSize {
        max: usize,
        requested: usize,
    },
}

impl fmt::Display for ResampleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::RatioOutOfBounds {
                provided,
                original,
                max_relative_ratio,
            } => write!(
                f,
                "New resample ratio {provided} out of bounds for original {original} and max_rel {max_relative_ratio}"
            ),
            Self::WrongNumberOfInputChannels { expected, actual } => {
                write!(f, "Wrong input channels {actual}, expected {expected}")
            }
            Self::WrongNumberOfOutputChannels { expected, actual } => {
                write!(f, "Wrong output channels {actual}, expected {expected}")
            }
            Self::WrongNumberOfMaskChannels { expected, actual } => {
                write!(f, "Wrong mask channels {actual}, expected {expected}")
            }
            Self::InsufficientInputBufferSize { expected, actual } => {
                write!(f, "Insufficient input frames {actual}, expected {expected}")
            }
            Self::InsufficientOutputBufferSize { expected, actual } => {
                write!(
                    f,
                    "Insufficient output frames {actual}, expected {expected}"
                )
            }
            Self::InvalidChunkSize { max, requested } => {
                write!(f, "Invalid chunk size {requested}, max {max}")
            }
        }
    }
}

impl fmt::Debug for ResampleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self}")
    }
}

impl error::Error for ResampleError {}

pub type ResampleResult<T> = std::result::Result<T, ResampleError>;

// ============================================================================
// Slice-based interleaved buffer (replaces audioadapter)
// ============================================================================

/// Read-only view over interleaved audio frames `[ch0_f0, ch1_f0, ..., ch0_f1, ch1_f1, ...]`.
pub struct InterleavedSlice<'a, T> {
    data: &'a [T],
    channels: usize,
    frames: usize,
}

impl<'a, T: Copy> InterleavedSlice<'a, T> {
    pub fn new(data: &'a [T], channels: usize, frames: usize) -> Option<Self> {
        if channels.checked_mul(frames)? > data.len() {
            return None;
        }
        Some(Self {
            data,
            channels,
            frames,
        })
    }

    #[inline]
    pub fn channels(&self) -> usize {
        self.channels
    }

    #[inline]
    pub fn frames(&self) -> usize {
        self.frames
    }

    #[inline]
    pub fn copy_from_channel_to_slice(&self, channel: usize, frame_offset: usize, dst: &mut [T]) {
        let chs = self.channels;
        if chs == 1 {
            dst.copy_from_slice(&self.data[frame_offset..frame_offset + dst.len()]);
            return;
        }
        let mut src_idx = frame_offset * chs + channel;
        for out in dst.iter_mut() {
            *out = self.data[src_idx];
            src_idx += chs;
        }
    }
}

/// Mutable view over interleaved audio frames.
pub struct InterleavedSliceMut<'a, T> {
    data: &'a mut [T],
    channels: usize,
    frames: usize,
}

impl<'a, T: Copy> InterleavedSliceMut<'a, T> {
    pub fn new(data: &'a mut [T], channels: usize, frames: usize) -> Option<Self> {
        if channels.checked_mul(frames)? > data.len() {
            return None;
        }
        Some(Self {
            data,
            channels,
            frames,
        })
    }

    #[inline]
    pub fn channels(&self) -> usize {
        self.channels
    }

    #[inline]
    pub fn frames(&self) -> usize {
        self.frames
    }

    #[inline]
    pub fn write_sample(&mut self, channel: usize, frame: usize, value: T) {
        self.data[frame * self.channels + channel] = value;
    }

    #[inline]
    pub fn copy_from_slice_to_channel(&mut self, channel: usize, frame_offset: usize, src: &[T]) {
        let chs = self.channels;
        if chs == 1 {
            self.data[frame_offset..frame_offset + src.len()].copy_from_slice(src);
            return;
        }
        let mut dst_idx = frame_offset * chs + channel;
        for &v in src.iter() {
            self.data[dst_idx] = v;
            dst_idx += chs;
        }
    }

    #[inline]
    pub fn copy_frames_within(&mut self, src_frame: usize, dst_frame: usize, count: usize) {
        let chs = self.channels;
        let src_start = src_frame * chs;
        let src_end = (src_frame + count) * chs;
        let dst_start = dst_frame * chs;
        self.data.copy_within(src_start..src_end, dst_start);
    }

    #[inline]
    pub fn data(&self) -> &[T] {
        self.data
    }

    #[inline]
    pub fn data_mut(&mut self) -> &mut [T] {
        self.data
    }
}

/// Owned interleaved buffer.
pub struct InterleavedOwned<T> {
    data: Vec<T>,
    channels: usize,
    frames: usize,
}

impl<T: Sample> InterleavedOwned<T> {
    pub fn new(value: T, channels: usize, frames: usize) -> Self {
        Self {
            data: vec![value; channels * frames],
            channels,
            frames,
        }
    }

    pub fn new_from(data: Vec<T>, channels: usize, frames: usize) -> Option<Self> {
        if channels.checked_mul(frames)? != data.len() {
            return None;
        }
        Some(Self {
            data,
            channels,
            frames,
        })
    }

    #[inline]
    pub fn channels(&self) -> usize {
        self.channels
    }

    #[inline]
    pub fn frames(&self) -> usize {
        self.frames
    }

    #[inline]
    pub fn as_slice(&self) -> &[T] {
        &self.data
    }

    #[inline]
    pub fn as_adapter_mut(&mut self) -> InterleavedSliceMut<'_, T> {
        InterleavedSliceMut {
            data: &mut self.data,
            channels: self.channels,
            frames: self.frames,
        }
    }

    #[inline]
    pub fn take_data(self) -> Vec<T> {
        self.data
    }
}

// ============================================================================
// Indexing & Resampler trait
// ============================================================================

#[derive(Debug, Clone, Default)]
pub struct Indexing {
    pub input_offset: usize,
    pub output_offset: usize,
    pub partial_len: Option<usize>,
    pub active_channels_mask: Option<Vec<bool>>,
}

impl Indexing {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn partial_len(mut self, len: usize) -> Self {
        self.partial_len = Some(len);
        self
    }

    pub fn input_offset(mut self, offset: usize) -> Self {
        self.input_offset = offset;
        self
    }

    pub fn output_offset(mut self, offset: usize) -> Self {
        self.output_offset = offset;
        self
    }

    pub fn active_channels_mask(mut self, mask: Vec<bool>) -> Self {
        self.active_channels_mask = Some(mask);
        self
    }
}

fn get_offsets(indexing: &Option<&Indexing>) -> (usize, usize) {
    indexing
        .as_ref()
        .map(|idx| (idx.input_offset, idx.output_offset))
        .unwrap_or((0, 0))
}

fn get_partial_len(indexing: &Option<&Indexing>) -> Option<usize> {
    indexing.as_ref().and_then(|idx| idx.partial_len)
}

fn update_mask(indexing: &Option<&Indexing>, mask: &mut [bool]) -> ResampleResult<()> {
    if let Some(idx) = indexing
        && let Some(new_mask) = &idx.active_channels_mask
    {
        if new_mask.len() != mask.len() {
            return Err(ResampleError::WrongNumberOfMaskChannels {
                expected: mask.len(),
                actual: new_mask.len(),
            });
        }
        mask.copy_from_slice(new_mask);
        return Ok(());
    }
    mask.iter_mut().for_each(|v| *v = true);
    Ok(())
}

fn validate_buffers<T: Copy>(
    wave_in: &InterleavedSlice<'_, T>,
    wave_out: &InterleavedSliceMut<'_, T>,
    channels: usize,
    min_input_len: usize,
    min_output_len: usize,
) -> ResampleResult<()> {
    if wave_in.channels() != channels {
        return Err(ResampleError::WrongNumberOfInputChannels {
            expected: channels,
            actual: wave_in.channels(),
        });
    }
    if wave_in.frames() < min_input_len {
        return Err(ResampleError::InsufficientInputBufferSize {
            expected: min_input_len,
            actual: wave_in.frames(),
        });
    }
    if wave_out.channels() != channels {
        return Err(ResampleError::WrongNumberOfOutputChannels {
            expected: channels,
            actual: wave_out.channels(),
        });
    }
    if wave_out.frames() < min_output_len {
        return Err(ResampleError::InsufficientOutputBufferSize {
            expected: min_output_len,
            actual: wave_out.frames(),
        });
    }
    Ok(())
}

fn trim_startup_delay<T: Copy>(
    buffer_out: &mut InterleavedSliceMut<'_, T>,
    indexing: &mut Indexing,
    output_len: &mut usize,
    frames_to_trim: &mut usize,
) {
    if *frames_to_trim == 0 || *output_len <= *frames_to_trim {
        return;
    }
    buffer_out.copy_frames_within(*frames_to_trim, 0, *output_len - *frames_to_trim);
    *output_len -= *frames_to_trim;
    indexing.output_offset -= *frames_to_trim;
    *frames_to_trim = 0;
}

pub trait Resampler<T: Sample>: Send {
    fn process_into_buffer(
        &mut self,
        buffer_in: &InterleavedSlice<'_, T>,
        buffer_out: &mut InterleavedSliceMut<'_, T>,
        indexing: Option<&Indexing>,
    ) -> ResampleResult<(usize, usize)>;

    fn process_all_into_buffer(
        &mut self,
        buffer_in: &InterleavedSlice<'_, T>,
        buffer_out: &mut InterleavedSliceMut<'_, T>,
        input_len: usize,
        active_channels_mask: Option<&[bool]>,
    ) -> ResampleResult<(usize, usize)> {
        let expected_output_len = (self.resample_ratio() * input_len as f64).ceil() as usize;

        let mut indexing = Indexing {
            input_offset: 0,
            output_offset: 0,
            active_channels_mask: active_channels_mask.map(|m| m.to_vec()),
            partial_len: None,
        };

        let mut frames_left = input_len;
        let mut output_len = 0;
        let mut frames_to_trim = self.output_delay();

        let next_nbr_input_frames = self.input_frames_next();
        while frames_left > next_nbr_input_frames {
            let (nbr_in, nbr_out) =
                self.process_into_buffer(buffer_in, buffer_out, Some(&indexing))?;
            frames_left -= nbr_in;
            output_len += nbr_out;
            indexing.input_offset += nbr_in;
            indexing.output_offset += nbr_out;
            trim_startup_delay(
                buffer_out,
                &mut indexing,
                &mut output_len,
                &mut frames_to_trim,
            );
        }
        if frames_left > 0 {
            indexing.partial_len = Some(frames_left);
            let (_nbr_in, nbr_out) =
                self.process_into_buffer(buffer_in, buffer_out, Some(&indexing))?;
            output_len += nbr_out;
            indexing.output_offset += nbr_out;
            trim_startup_delay(
                buffer_out,
                &mut indexing,
                &mut output_len,
                &mut frames_to_trim,
            );
        }
        indexing.partial_len = Some(0);
        while output_len < expected_output_len + frames_to_trim {
            let (_nbr_in, nbr_out) =
                self.process_into_buffer(buffer_in, buffer_out, Some(&indexing))?;
            output_len += nbr_out;
            indexing.output_offset += nbr_out;
            trim_startup_delay(
                buffer_out,
                &mut indexing,
                &mut output_len,
                &mut frames_to_trim,
            );
        }
        Ok((input_len, expected_output_len))
    }

    fn process_all(
        &mut self,
        buffer_in: &InterleavedSlice<'_, T>,
        input_len: usize,
        active_channels_mask: Option<&[bool]>,
    ) -> ResampleResult<InterleavedOwned<T>> {
        self.reset();
        let channels = self.nbr_channels();
        let needed_len = self.process_all_needed_output_len(input_len);
        let mut buffer_out = InterleavedOwned::<T>::new(T::zero(), channels, needed_len);
        let (_input_len, output_len) = {
            let mut out_view = buffer_out.as_adapter_mut();
            self.process_all_into_buffer(buffer_in, &mut out_view, input_len, active_channels_mask)?
        };
        let mut data = buffer_out.take_data();
        data.truncate(output_len * channels);
        Ok(InterleavedOwned::new_from(data, channels, output_len)
            .expect("trimmed length is consistent with the channel count"))
    }

    fn process_all_needed_output_len(&mut self, input_len: usize) -> usize {
        let delay_frames = self.output_delay();
        let output_frames_max = self.output_frames_max();
        let expected_output_len = (self.resample_ratio() * input_len as f64).ceil() as usize;
        delay_frames + output_frames_max + expected_output_len
    }

    fn input_frames_max(&self) -> usize;
    fn input_frames_next(&self) -> usize;
    fn nbr_channels(&self) -> usize;
    fn output_frames_max(&self) -> usize;
    fn output_frames_next(&self) -> usize;
    fn output_delay(&self) -> usize;
    fn resample_ratio(&self) -> f64;
    fn reset(&mut self);
}

// ============================================================================
// Windows & Sinc generation (exact match to windowfunctions v0.1.1)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WindowFunction {
    Blackman,
    Blackman2,
    BlackmanHarris,
    BlackmanHarris2,
    Hann,
    Hann2,
}

fn cosine_window_periodic<T: Sample>(
    npoints: usize,
    a: f64,
    b: f64,
    c: f64,
    d: f64,
    e: f64,
) -> Vec<T> {
    let len_float = npoints as f64;
    let pi = std::f64::consts::PI;
    (0..npoints)
        .map(|i| {
            let x_float = i as f64;
            let v = a - b * (2.0 * pi * x_float / len_float).cos()
                + c * (4.0 * pi * x_float / len_float).cos()
                - d * (6.0 * pi * x_float / len_float).cos()
                + e * (8.0 * pi * x_float / len_float).cos();
            T::coerce(v)
        })
        .collect()
}

pub fn make_window<T: Sample>(npoints: usize, windowfunc: WindowFunction) -> Vec<T> {
    let mut window = match windowfunc {
        WindowFunction::BlackmanHarris | WindowFunction::BlackmanHarris2 => {
            cosine_window_periodic::<T>(npoints, 0.35875, 0.48829, 0.14128, 0.01168, 0.0)
        }
        WindowFunction::Blackman | WindowFunction::Blackman2 => {
            cosine_window_periodic::<T>(npoints, 0.42, 0.5, 0.08, 0.0, 0.0)
        }
        WindowFunction::Hann | WindowFunction::Hann2 => {
            cosine_window_periodic::<T>(npoints, 0.5, 0.5, 0.0, 0.0, 0.0)
        }
    };
    match windowfunc {
        WindowFunction::Blackman2 | WindowFunction::BlackmanHarris2 | WindowFunction::Hann2 => {
            window.iter_mut().for_each(|y| *y = *y * *y);
        }
        _ => {}
    }
    window
}

pub fn calculate_cutoff<T: Sample>(npoints: usize, windowfunc: WindowFunction) -> T {
    let (k1, k2, k3) = match windowfunc {
        WindowFunction::BlackmanHarris => (
            T::coerce(8.041443677716476),
            T::coerce(55.9506779343387),
            T::coerce(898.0287985384213),
        ),
        WindowFunction::BlackmanHarris2 => (
            T::coerce(13.745202940783823),
            T::coerce(121.73532586374934),
            T::coerce(5964.163279612051),
        ),
        WindowFunction::Blackman => (
            T::coerce(6.159598046201173),
            T::coerce(18.926415097606878),
            T::coerce(653.4247430458968),
        ),
        WindowFunction::Blackman2 => (
            T::coerce(9.506235102129398),
            T::coerce(79.13120634953742),
            T::coerce(1502.2316160588925),
        ),
        WindowFunction::Hann => (
            T::coerce(3.3481080887677166),
            T::coerce(10.106519434875038),
            T::coerce(78.96345249024414),
        ),
        WindowFunction::Hann2 => (
            T::coerce(5.38751148378734),
            T::coerce(29.69451915489501),
            T::coerce(184.82117462266237),
        ),
    };
    let one = T::one();
    let npoints_t = T::coerce(npoints);
    one / (k1 / npoints_t
        + k2 / (npoints_t * npoints_t)
        + k3 / (npoints_t * npoints_t * npoints_t)
        + one)
}

#[inline]
pub fn sinc<T: Sample>(value: T) -> T {
    if value == T::zero() {
        T::one()
    } else {
        (value * T::PI).sin() / (value * T::PI)
    }
}

pub fn make_sincs<T: Sample>(
    npoints: usize,
    factor: usize,
    f_cutoff: f32,
    windowfunc: WindowFunction,
) -> Vec<Vec<T>> {
    let totpoints = npoints * factor;
    let mut y = Vec::with_capacity(totpoints);
    let window = make_window::<T>(totpoints, windowfunc);
    let mut sum = T::zero();
    for (x, w) in window.iter().enumerate().take(totpoints) {
        let val = *w
            * sinc(
                (T::coerce(x) - T::coerce(totpoints / 2)) * T::coerce(f_cutoff) / T::coerce(factor),
            );
        sum += val;
        y.push(val);
    }
    sum /= T::coerce(factor);
    let mut sincs = vec![vec![T::zero(); npoints]; factor];
    for p in 0..npoints {
        for n in 0..factor {
            sincs[factor - n - 1][p] = y[factor * p + n] / sum;
        }
    }
    sincs
}

// ============================================================================
// 32-byte aligned buffer for cache-line-aligned AVX sinc rows
// ============================================================================

const ALIGN: usize = 32;

pub struct AlignedBuf<T> {
    ptr: NonNull<T>,
    len: usize,
    _marker: PhantomData<T>,
}

unsafe impl<T: Send> Send for AlignedBuf<T> {}
unsafe impl<T: Sync> Sync for AlignedBuf<T> {}

impl<T: Copy> AlignedBuf<T> {
    fn layout(len: usize) -> Layout {
        const {
            assert!(
                mem::size_of::<T>() != 0,
                "AlignedBuf does not support zero-sized types"
            )
        };
        let size = len
            .checked_mul(mem::size_of::<T>())
            .expect("AlignedBuf size overflow");
        Layout::from_size_align(size, ALIGN).expect("invalid AlignedBuf layout")
    }

    pub fn from_slice(src: &[T]) -> Self {
        if src.is_empty() {
            return Self {
                ptr: NonNull::dangling(),
                len: 0,
                _marker: PhantomData,
            };
        }
        let layout = Self::layout(src.len());
        let raw = unsafe { alloc::alloc(layout) } as *mut T;
        let ptr = NonNull::new(raw).unwrap_or_else(|| alloc::handle_alloc_error(layout));
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), ptr.as_ptr(), src.len());
        }
        Self {
            ptr,
            len: src.len(),
            _marker: PhantomData,
        }
    }
}

impl<T: Sample> AlignedBuf<T> {
    pub fn zeroed(len: usize) -> Self {
        if len == 0 {
            return Self {
                ptr: NonNull::dangling(),
                len: 0,
                _marker: PhantomData,
            };
        }
        let layout = Self::layout(len);
        let raw = unsafe { alloc::alloc_zeroed(layout) } as *mut T;
        let ptr = NonNull::new(raw).unwrap_or_else(|| alloc::handle_alloc_error(layout));
        Self {
            ptr,
            len,
            _marker: PhantomData,
        }
    }
}

impl<T> Drop for AlignedBuf<T> {
    fn drop(&mut self) {
        if self.len != 0 {
            let size = self.len * mem::size_of::<T>();
            let layout = Layout::from_size_align(size, ALIGN).unwrap();
            unsafe { alloc::dealloc(self.ptr.as_ptr() as *mut u8, layout) };
        }
    }
}

impl<T> Deref for AlignedBuf<T> {
    type Target = [T];
    #[inline]
    fn deref(&self) -> &[T] {
        unsafe { slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
}

impl<T> DerefMut for AlignedBuf<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut [T] {
        unsafe { slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

// ============================================================================
// SIMD Sinc Interpolators (exact match to upstream rubato AVX/FMA & SSE)
// ============================================================================

#[cfg(target_arch = "x86_64")]
mod simd_x86 {
    use core::arch::x86_64::{
        _MM_HINT_T0, _mm_add_pd, _mm_add_ps, _mm_hadd_pd, _mm_hadd_ps, _mm_mul_pd, _mm_mul_ps,
        _mm_prefetch, _mm_set1_pd, _mm_set1_ps, _mm_setzero_pd, _mm_setzero_ps, _mm_store_sd,
        _mm_store_ss, _mm_storeu_pd, _mm_storeu_ps, _mm256_add_pd, _mm256_add_ps,
        _mm256_castpd256_pd128, _mm256_castps256_ps128, _mm256_extractf128_pd,
        _mm256_extractf128_ps, _mm256_fmadd_pd, _mm256_fmadd_ps, _mm256_loadu_pd, _mm256_loadu_ps,
        _mm256_set1_pd, _mm256_set1_ps, _mm256_setzero_pd, _mm256_setzero_ps, _mm256_storeu_pd,
        _mm256_storeu_ps,
    };

    #[target_feature(enable = "avx", enable = "fma")]
    pub unsafe fn dot_avx_f32_dyn(wave: &[f32], index: usize, sinc: &[f32], length: usize) -> f32 {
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
    pub unsafe fn dot_avx_f64_dyn(wave: &[f64], index: usize, sinc: &[f64], length: usize) -> f64 {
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

    #[target_feature(enable = "sse3")]
    pub unsafe fn dot_sse_f32_dyn(wave: &[f32], index: usize, sinc: &[f32], length: usize) -> f32 {
        let wave_cut = &wave[index..(index + length)];
        let mut acc0 = _mm_setzero_ps();
        let mut acc1 = _mm_setzero_ps();
        let mut idx = 0;
        for _ in 0..length / 8 {
            unsafe {
                let w0 = core::arch::x86_64::_mm_loadu_ps(wave_cut.get_unchecked(idx));
                let s0 = core::arch::x86_64::_mm_loadu_ps(sinc.get_unchecked(idx));
                acc0 = _mm_add_ps(acc0, _mm_mul_ps(w0, s0));
                let w1 = core::arch::x86_64::_mm_loadu_ps(wave_cut.get_unchecked(idx + 4));
                let s1 = core::arch::x86_64::_mm_loadu_ps(sinc.get_unchecked(idx + 4));
                acc1 = _mm_add_ps(acc1, _mm_mul_ps(w1, s1));
            }
            idx += 8;
        }
        let acc = _mm_add_ps(acc0, acc1);
        let temp2 = _mm_hadd_ps(acc, acc);
        let temp1 = _mm_hadd_ps(temp2, temp2);
        let mut result = 0.0f32;
        unsafe { _mm_store_ss(&mut result, temp1) };
        result
    }

    #[target_feature(enable = "sse3")]
    pub unsafe fn dot_sse_f64_dyn(wave: &[f64], index: usize, sinc: &[f64], length: usize) -> f64 {
        let wave_cut = &wave[index..(index + length)];
        let mut acc0 = _mm_setzero_pd();
        let mut acc1 = _mm_setzero_pd();
        let mut idx = 0;
        for _ in 0..length / 4 {
            unsafe {
                let w0 = core::arch::x86_64::_mm_loadu_pd(wave_cut.get_unchecked(idx));
                let s0 = core::arch::x86_64::_mm_loadu_pd(sinc.get_unchecked(idx));
                acc0 = _mm_add_pd(acc0, _mm_mul_pd(w0, s0));
                let w1 = core::arch::x86_64::_mm_loadu_pd(wave_cut.get_unchecked(idx + 2));
                let s1 = core::arch::x86_64::_mm_loadu_pd(sinc.get_unchecked(idx + 2));
                acc1 = _mm_add_pd(acc1, _mm_mul_pd(w1, s1));
            }
            idx += 4;
        }
        let acc = _mm_add_pd(acc0, acc1);
        let temp1 = _mm_hadd_pd(acc, acc);
        let mut result = 0.0f64;
        unsafe { _mm_store_sd(&mut result, temp1) };
        result
    }

    #[target_feature(enable = "sse3")]
    pub unsafe fn accum_sse_f32(out: &mut [f32], scale: f32, input: &[f32], length: usize) {
        let scale_vec = _mm_set1_ps(scale);
        let mut idx = 0;
        for _ in 0..length / 4 {
            unsafe {
                let x = core::arch::x86_64::_mm_loadu_ps(input.get_unchecked(idx));
                let y = core::arch::x86_64::_mm_loadu_ps(out.get_unchecked(idx));
                _mm_storeu_ps(
                    out.get_unchecked_mut(idx) as *mut f32,
                    _mm_add_ps(_mm_mul_ps(scale_vec, x), y),
                );
            }
            idx += 4;
        }
    }

    #[target_feature(enable = "sse3")]
    pub unsafe fn accum_sse_f64(out: &mut [f64], scale: f64, input: &[f64], length: usize) {
        let scale_vec = _mm_set1_pd(scale);
        let mut idx = 0;
        for _ in 0..length / 2 {
            unsafe {
                let x = core::arch::x86_64::_mm_loadu_pd(input.get_unchecked(idx));
                let y = core::arch::x86_64::_mm_loadu_pd(out.get_unchecked(idx));
                _mm_storeu_pd(
                    out.get_unchecked_mut(idx) as *mut f64,
                    _mm_add_pd(_mm_mul_pd(scale_vec, x), y),
                );
            }
            idx += 2;
        }
    }

    #[inline]
    pub fn prefetch_row<T>(row: &[T]) {
        unsafe {
            _mm_prefetch::<_MM_HINT_T0>(row.as_ptr() as *const i8);
        }
    }
}

pub trait AvxSample: Sized + Send {
    /// # Safety
    /// Caller must guarantee `wave[index..index+length]` and `sinc[..length]` are valid and `length % 8 == 0`,
    /// and AVX + FMA are available on the CPU.
    unsafe fn get_sinc_dot_product_avx(
        wave: &[Self],
        index: usize,
        sinc: &[Self],
        length: usize,
    ) -> Self;

    /// # Safety
    /// Caller must guarantee `out[..length]` and `input[..length]` are valid and `length % 8 == 0`,
    /// and AVX + FMA are available on the CPU.
    unsafe fn accumulate_scaled_avx(out: &mut [Self], scale: Self, input: &[Self], length: usize);
}

pub trait SseSample: Sized + Send {
    /// # Safety
    /// Caller must guarantee `wave[index..index+length]` and `sinc[..length]` are valid and `length % 8 == 0`,
    /// and SSE3 is available on the CPU.
    unsafe fn get_sinc_dot_product_sse(
        wave: &[Self],
        index: usize,
        sinc: &[Self],
        length: usize,
    ) -> Self;

    /// # Safety
    /// Caller must guarantee `out[..length]` and `input[..length]` are valid and `length % 8 == 0`,
    /// and SSE3 is available on the CPU.
    unsafe fn accumulate_scaled_sse(out: &mut [Self], scale: Self, input: &[Self], length: usize);
}

#[cfg(target_arch = "x86_64")]
impl AvxSample for f32 {
    #[inline]
    unsafe fn get_sinc_dot_product_avx(
        wave: &[f32],
        index: usize,
        sinc: &[f32],
        length: usize,
    ) -> f32 {
        unsafe { simd_x86::dot_avx_f32_dyn(wave, index, sinc, length) }
    }

    #[inline]
    unsafe fn accumulate_scaled_avx(out: &mut [f32], scale: f32, input: &[f32], length: usize) {
        unsafe { simd_x86::accum_avx_f32(out, scale, input, length) }
    }
}

#[cfg(target_arch = "x86_64")]
impl AvxSample for f64 {
    #[inline]
    unsafe fn get_sinc_dot_product_avx(
        wave: &[f64],
        index: usize,
        sinc: &[f64],
        length: usize,
    ) -> f64 {
        unsafe { simd_x86::dot_avx_f64_dyn(wave, index, sinc, length) }
    }

    #[inline]
    unsafe fn accumulate_scaled_avx(out: &mut [f64], scale: f64, input: &[f64], length: usize) {
        unsafe { simd_x86::accum_avx_f64(out, scale, input, length) }
    }
}

#[cfg(target_arch = "x86_64")]
impl SseSample for f32 {
    #[inline]
    unsafe fn get_sinc_dot_product_sse(
        wave: &[f32],
        index: usize,
        sinc: &[f32],
        length: usize,
    ) -> f32 {
        unsafe { simd_x86::dot_sse_f32_dyn(wave, index, sinc, length) }
    }

    #[inline]
    unsafe fn accumulate_scaled_sse(out: &mut [f32], scale: f32, input: &[f32], length: usize) {
        unsafe { simd_x86::accum_sse_f32(out, scale, input, length) }
    }
}

#[cfg(target_arch = "x86_64")]
impl SseSample for f64 {
    #[inline]
    unsafe fn get_sinc_dot_product_sse(
        wave: &[f64],
        index: usize,
        sinc: &[f64],
        length: usize,
    ) -> f64 {
        unsafe { simd_x86::dot_sse_f64_dyn(wave, index, sinc, length) }
    }

    #[inline]
    unsafe fn accumulate_scaled_sse(out: &mut [f64], scale: f64, input: &[f64], length: usize) {
        unsafe { simd_x86::accum_sse_f64(out, scale, input, length) }
    }
}

#[cfg(not(target_arch = "x86_64"))]
impl<T: Sample> AvxSample for T {
    unsafe fn get_sinc_dot_product_avx(wave: &[T], index: usize, sinc: &[T], length: usize) -> T {
        scalar_dot_product(&wave[index..index + length], &sinc[..length])
    }
    unsafe fn accumulate_scaled_avx(out: &mut [T], scale: T, input: &[T], length: usize) {
        for k in 0..length {
            out[k] += scale * input[k];
        }
    }
}

#[cfg(not(target_arch = "x86_64"))]
impl<T: Sample> SseSample for T {
    unsafe fn get_sinc_dot_product_sse(wave: &[T], index: usize, sinc: &[T], length: usize) -> T {
        scalar_dot_product(&wave[index..index + length], &sinc[..length])
    }
    unsafe fn accumulate_scaled_sse(out: &mut [T], scale: T, input: &[T], length: usize) {
        for k in 0..length {
            out[k] += scale * input[k];
        }
    }
}

/// Scalar 8-accumulator dot product kernel matching `ScalarInterpolator`.
#[inline]
pub fn scalar_dot_product<T: Sample>(wave_cut: &[T], sinc: &[T]) -> T {
    let mut acc0 = T::zero();
    let mut acc1 = T::zero();
    let mut acc2 = T::zero();
    let mut acc3 = T::zero();
    let mut acc4 = T::zero();
    let mut acc5 = T::zero();
    let mut acc6 = T::zero();
    let mut acc7 = T::zero();
    let mut idx = 0;
    let chunks = wave_cut.len() / 8;
    for _ in 0..chunks {
        acc0 += wave_cut[idx] * sinc[idx];
        acc1 += wave_cut[idx + 1] * sinc[idx + 1];
        acc2 += wave_cut[idx + 2] * sinc[idx + 2];
        acc3 += wave_cut[idx + 3] * sinc[idx + 3];
        acc4 += wave_cut[idx + 4] * sinc[idx + 4];
        acc5 += wave_cut[idx + 5] * sinc[idx + 5];
        acc6 += wave_cut[idx + 6] * sinc[idx + 6];
        acc7 += wave_cut[idx + 7] * sinc[idx + 7];
        idx += 8;
    }
    acc0 + acc1 + acc2 + acc3 + acc4 + acc5 + acc6 + acc7
}

// ============================================================================
// Public narrow slice hot kernels (Stage 3 Rattle extraction boundaries)
// ============================================================================

/// Slice-based sinc dot product kernel for `f32` (`sinc.len()` multiple of 8).
#[inline]
pub fn sinc_dot_f32(wave: &[f32], index: usize, sinc: &[f32]) -> f32 {
    let len = sinc.len();
    assert!(len.is_multiple_of(8) && index + len <= wave.len());
    #[cfg(feature = "rattle")]
    {
        let mode = crate::rattle_bridge::current_mode();
        if mode != crate::rattle_bridge::RattleMode::Rust {
            return crate::rattle_bridge::sinc_dot_f32(mode, wave, index, sinc);
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx") && is_x86_feature_detected!("fma") {
            return unsafe { simd_x86::dot_avx_f32_dyn(wave, index, sinc, len) };
        }
        if is_x86_feature_detected!("sse3") {
            return unsafe { simd_x86::dot_sse_f32_dyn(wave, index, sinc, len) };
        }
    }
    scalar_dot_product(&wave[index..index + len], sinc)
}

/// Slice-based sinc dot product kernel for `f64` (`sinc.len()` multiple of 8).
#[inline]
pub fn sinc_dot_f64(wave: &[f64], index: usize, sinc: &[f64]) -> f64 {
    let len = sinc.len();
    assert!(len.is_multiple_of(8) && index + len <= wave.len());
    #[cfg(feature = "rattle")]
    {
        let mode = crate::rattle_bridge::current_mode();
        if mode != crate::rattle_bridge::RattleMode::Rust {
            return crate::rattle_bridge::sinc_dot_f64(mode, wave, index, sinc);
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx") && is_x86_feature_detected!("fma") {
            return unsafe { simd_x86::dot_avx_f64_dyn(wave, index, sinc, len) };
        }
        if is_x86_feature_detected!("sse3") {
            return unsafe { simd_x86::dot_sse_f64_dyn(wave, index, sinc, len) };
        }
    }
    scalar_dot_product(&wave[index..index + len], sinc)
}

/// Slice-based scaled-accumulate kernel for `f32` combined-sinc blending.
#[inline]
pub fn sinc_accumulate_scaled_f32(out: &mut [f32], scale: f32, input: &[f32]) {
    let len = input.len();
    assert!(len.is_multiple_of(8) && out.len() >= len);
    #[cfg(feature = "rattle")]
    {
        let mode = crate::rattle_bridge::current_mode();
        if mode != crate::rattle_bridge::RattleMode::Rust {
            crate::rattle_bridge::sinc_accum_scaled_f32(mode, out, scale, input);
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx") && is_x86_feature_detected!("fma") {
            unsafe { simd_x86::accum_avx_f32(out, scale, input, len) };
            return;
        }
        if is_x86_feature_detected!("sse3") {
            unsafe { simd_x86::accum_sse_f32(out, scale, input, len) };
            return;
        }
    }
    for k in 0..len {
        out[k] += scale * input[k];
    }
}

/// Slice-based scaled-accumulate kernel for `f64` combined-sinc blending.
#[inline]
pub fn sinc_accumulate_scaled_f64(out: &mut [f64], scale: f64, input: &[f64]) {
    let len = input.len();
    assert!(len.is_multiple_of(8) && out.len() >= len);
    #[cfg(feature = "rattle")]
    {
        let mode = crate::rattle_bridge::current_mode();
        if mode != crate::rattle_bridge::RattleMode::Rust {
            crate::rattle_bridge::sinc_accum_scaled_f64(mode, out, scale, input);
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx") && is_x86_feature_detected!("fma") {
            unsafe { simd_x86::accum_avx_f64(out, scale, input, len) };
            return;
        }
        if is_x86_feature_detected!("sse3") {
            unsafe { simd_x86::accum_sse_f64(out, scale, input, len) };
            return;
        }
    }
    for k in 0..len {
        out[k] += scale * input[k];
    }
}

/// Optional monomorphized dispatch into proved Rattle kernels (`--features rattle`).
pub trait RattleSample: Sized {
    #[cfg(feature = "rattle")]
    #[allow(clippy::too_many_arguments)]
    fn rattle_sinc_cubic_2ch_block(
        mode: crate::rattle_bridge::RattleMode,
        sincs: &[Self],
        sinc_len: usize,
        wave0: &[Self],
        wave1: &[Self],
        bases: &[usize],
        subs: &[usize],
        shifts: &[usize],
        weights: &[Self],
        combined: &mut [Self],
        out: &mut [Self],
        output_offset: usize,
        nbr_frames: usize,
    );

    #[cfg(feature = "rattle")]
    #[allow(clippy::too_many_arguments)]
    fn rattle_sinc_cubic_1ch_block(
        mode: crate::rattle_bridge::RattleMode,
        sincs: &[Self],
        sinc_len: usize,
        wave: &[Self],
        bases: &[usize],
        subs: &[usize],
        fracs: &[Self],
        out: &mut [Self],
        output_offset: usize,
        nbr_frames: usize,
    );

    #[cfg(feature = "rattle")]
    #[allow(clippy::too_many_arguments)]
    fn rattle_sinc_linear_2ch_block(
        mode: crate::rattle_bridge::RattleMode,
        sincs: &[Self],
        sinc_len: usize,
        wave0: &[Self],
        wave1: &[Self],
        bases: &[usize],
        subs: &[usize],
        fracs: &[Self],
        out: &mut [Self],
        output_offset: usize,
        nbr_frames: usize,
    ) -> bool;

    #[cfg(feature = "rattle")]
    #[allow(clippy::too_many_arguments)]
    fn rattle_poly_cubic_2ch_block(
        mode: crate::rattle_bridge::RattleMode,
        wave0: &[Self],
        wave1: &[Self],
        starts: &[usize],
        fracs: &[Self],
        out: &mut [Self],
        output_offset: usize,
        nbr_frames: usize,
    );

    #[cfg(feature = "rattle")]
    fn rattle_poly_cubic_1ch_block(
        mode: crate::rattle_bridge::RattleMode,
        wave: &[Self],
        starts: &[usize],
        fracs: &[Self],
        out: &mut [Self],
        output_offset: usize,
        nbr_frames: usize,
    ) -> bool;

    #[cfg(feature = "rattle")]
    fn rattle_poly_quintic_1ch_block(
        mode: crate::rattle_bridge::RattleMode,
        wave: &[Self],
        starts: &[usize],
        fracs: &[Self],
        out: &mut [Self],
        output_offset: usize,
        nbr_frames: usize,
    ) -> bool;

    #[cfg(feature = "rattle")]
    #[allow(clippy::too_many_arguments)]
    fn rattle_fft_spec_mul(
        mode: crate::rattle_bridge::RattleMode,
        in_re: &[Self],
        in_im: &[Self],
        flt_re: &[Self],
        flt_im: &[Self],
        out_re: &mut [Self],
        out_im: &mut [Self],
        new_len: usize,
    );

    #[cfg(feature = "rattle")]
    fn rattle_fft_ola(
        mode: crate::rattle_bridge::RattleMode,
        output_buf: &[Self],
        overlap: &mut [Self],
        wave_out: &mut [Self],
        n_out: usize,
    );

    #[cfg(feature = "rattle")]
    #[allow(clippy::too_many_arguments)]
    fn rattle_real_fft_fwd_unpack(
        mode: crate::rattle_bridge::RattleMode,
        work_re: &[Self],
        work_im: &[Self],
        tw_re: &[Self],
        tw_im: &[Self],
        out_re: &mut [Self],
        out_im: &mut [Self],
        half: usize,
    );

    #[cfg(feature = "rattle")]
    #[allow(clippy::too_many_arguments)]
    fn rattle_real_fft_inv_pack(
        mode: crate::rattle_bridge::RattleMode,
        in_re: &[Self],
        in_im: &[Self],
        tw_re: &[Self],
        tw_im: &[Self],
        work_re: &mut [Self],
        work_im: &mut [Self],
        half: usize,
    );

    #[cfg(feature = "rattle")]
    #[allow(clippy::too_many_arguments)]
    fn rattle_cfft_mixed_radix(
        mode: crate::rattle_bridge::RattleMode,
        n: usize,
        inverse: usize,
        radices: &[usize],
        ms: &[usize],
        tw_offs: &[usize],
        tw_re: &[Self],
        tw_im: &[Self],
        c_consts: &[Self],
        data_re: &mut [Self],
        data_im: &mut [Self],
        scratch_re: &mut [Self],
        scratch_im: &mut [Self],
    );
}

impl RattleSample for f32 {
    #[cfg(feature = "rattle")]
    #[inline]
    fn rattle_sinc_cubic_2ch_block(
        mode: crate::rattle_bridge::RattleMode,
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
        crate::rattle_bridge::sinc_cubic_2ch_block_f32(
            mode,
            sincs,
            sinc_len,
            wave0,
            wave1,
            bases,
            subs,
            shifts,
            weights,
            combined,
            out,
            output_offset,
            nbr_frames,
        );
    }

    #[cfg(feature = "rattle")]
    #[inline]
    fn rattle_sinc_cubic_1ch_block(
        mode: crate::rattle_bridge::RattleMode,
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
        crate::rattle_bridge::sinc_cubic_1ch_block_f32(
            mode,
            sincs,
            sinc_len,
            wave,
            bases,
            subs,
            fracs,
            out,
            output_offset,
            nbr_frames,
        );
    }

    #[cfg(feature = "rattle")]
    #[inline]
    fn rattle_sinc_linear_2ch_block(
        _mode: crate::rattle_bridge::RattleMode,
        _sincs: &[f32],
        _sinc_len: usize,
        _wave0: &[f32],
        _wave1: &[f32],
        _bases: &[usize],
        _subs: &[usize],
        _fracs: &[f32],
        _out: &mut [f32],
        _output_offset: usize,
        _nbr_frames: usize,
    ) -> bool {
        false
    }

    #[cfg(feature = "rattle")]
    #[inline]
    fn rattle_poly_cubic_2ch_block(
        mode: crate::rattle_bridge::RattleMode,
        wave0: &[f32],
        wave1: &[f32],
        starts: &[usize],
        fracs: &[f32],
        out: &mut [f32],
        output_offset: usize,
        nbr_frames: usize,
    ) {
        crate::rattle_bridge::poly_cubic_2ch_block_f32(
            mode,
            wave0,
            wave1,
            starts,
            fracs,
            out,
            output_offset,
            nbr_frames,
        );
    }

    #[cfg(feature = "rattle")]
    #[inline]
    fn rattle_poly_cubic_1ch_block(
        _mode: crate::rattle_bridge::RattleMode,
        _wave: &[f32],
        _starts: &[usize],
        _fracs: &[f32],
        _out: &mut [f32],
        _output_offset: usize,
        _nbr_frames: usize,
    ) -> bool {
        false
    }

    #[cfg(feature = "rattle")]
    #[inline]
    fn rattle_poly_quintic_1ch_block(
        _mode: crate::rattle_bridge::RattleMode,
        _wave: &[f32],
        _starts: &[usize],
        _fracs: &[f32],
        _out: &mut [f32],
        _output_offset: usize,
        _nbr_frames: usize,
    ) -> bool {
        false
    }

    #[cfg(feature = "rattle")]
    #[inline]
    fn rattle_fft_spec_mul(
        mode: crate::rattle_bridge::RattleMode,
        in_re: &[f32],
        in_im: &[f32],
        flt_re: &[f32],
        flt_im: &[f32],
        out_re: &mut [f32],
        out_im: &mut [f32],
        new_len: usize,
    ) {
        crate::rattle_bridge::fft_spec_mul_f32(
            mode, in_re, in_im, flt_re, flt_im, out_re, out_im, new_len,
        );
    }

    #[cfg(feature = "rattle")]
    #[inline]
    fn rattle_fft_ola(
        mode: crate::rattle_bridge::RattleMode,
        output_buf: &[f32],
        overlap: &mut [f32],
        wave_out: &mut [f32],
        n_out: usize,
    ) {
        crate::rattle_bridge::fft_ola_f32(mode, output_buf, overlap, wave_out, n_out);
    }

    #[cfg(feature = "rattle")]
    #[inline]
    fn rattle_real_fft_fwd_unpack(
        mode: crate::rattle_bridge::RattleMode,
        work_re: &[f32],
        work_im: &[f32],
        tw_re: &[f32],
        tw_im: &[f32],
        out_re: &mut [f32],
        out_im: &mut [f32],
        half: usize,
    ) {
        crate::rattle_bridge::real_fft_fwd_unpack_f32(
            mode, work_re, work_im, tw_re, tw_im, out_re, out_im, half,
        );
    }

    #[cfg(feature = "rattle")]
    #[inline]
    fn rattle_real_fft_inv_pack(
        mode: crate::rattle_bridge::RattleMode,
        in_re: &[f32],
        in_im: &[f32],
        tw_re: &[f32],
        tw_im: &[f32],
        work_re: &mut [f32],
        work_im: &mut [f32],
        half: usize,
    ) {
        crate::rattle_bridge::real_fft_inv_pack_f32(
            mode, in_re, in_im, tw_re, tw_im, work_re, work_im, half,
        );
    }

    #[cfg(feature = "rattle")]
    #[inline]
    fn rattle_cfft_mixed_radix(
        mode: crate::rattle_bridge::RattleMode,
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
        crate::rattle_bridge::cfft_mixed_radix_f32(
            mode, n, inverse, radices, ms, tw_offs, tw_re, tw_im, c_consts, data_re, data_im,
            scratch_re, scratch_im,
        );
    }
}

impl RattleSample for f64 {
    #[cfg(feature = "rattle")]
    #[inline]
    fn rattle_sinc_cubic_2ch_block(
        mode: crate::rattle_bridge::RattleMode,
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
        crate::rattle_bridge::sinc_cubic_2ch_block_f64(
            mode,
            sincs,
            sinc_len,
            wave0,
            wave1,
            bases,
            subs,
            shifts,
            weights,
            combined,
            out,
            output_offset,
            nbr_frames,
        );
    }

    #[cfg(feature = "rattle")]
    #[inline]
    fn rattle_sinc_cubic_1ch_block(
        mode: crate::rattle_bridge::RattleMode,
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
        crate::rattle_bridge::sinc_cubic_1ch_block_f64(
            mode,
            sincs,
            sinc_len,
            wave,
            bases,
            subs,
            fracs,
            out,
            output_offset,
            nbr_frames,
        );
    }

    #[cfg(feature = "rattle")]
    #[inline]
    fn rattle_sinc_linear_2ch_block(
        mode: crate::rattle_bridge::RattleMode,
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
    ) -> bool {
        crate::rattle_bridge::sinc_linear_2ch_block_f64(
            mode,
            sincs,
            sinc_len,
            wave0,
            wave1,
            bases,
            subs,
            fracs,
            out,
            output_offset,
            nbr_frames,
        );
        true
    }

    #[cfg(feature = "rattle")]
    #[inline]
    fn rattle_poly_cubic_2ch_block(
        mode: crate::rattle_bridge::RattleMode,
        wave0: &[f64],
        wave1: &[f64],
        starts: &[usize],
        fracs: &[f64],
        out: &mut [f64],
        output_offset: usize,
        nbr_frames: usize,
    ) {
        crate::rattle_bridge::poly_cubic_2ch_block_f64(
            mode,
            wave0,
            wave1,
            starts,
            fracs,
            out,
            output_offset,
            nbr_frames,
        );
    }

    #[cfg(feature = "rattle")]
    #[inline]
    fn rattle_poly_cubic_1ch_block(
        mode: crate::rattle_bridge::RattleMode,
        wave: &[f64],
        starts: &[usize],
        fracs: &[f64],
        out: &mut [f64],
        output_offset: usize,
        nbr_frames: usize,
    ) -> bool {
        crate::rattle_bridge::poly_cubic_1ch_block_f64(
            mode,
            wave,
            starts,
            fracs,
            out,
            output_offset,
            nbr_frames,
        );
        true
    }

    #[cfg(feature = "rattle")]
    #[inline]
    fn rattle_poly_quintic_1ch_block(
        mode: crate::rattle_bridge::RattleMode,
        wave: &[f64],
        starts: &[usize],
        fracs: &[f64],
        out: &mut [f64],
        output_offset: usize,
        nbr_frames: usize,
    ) -> bool {
        crate::rattle_bridge::poly_quintic_1ch_block_f64(
            mode,
            wave,
            starts,
            fracs,
            out,
            output_offset,
            nbr_frames,
        );
        true
    }

    #[cfg(feature = "rattle")]
    #[inline]
    fn rattle_fft_spec_mul(
        mode: crate::rattle_bridge::RattleMode,
        in_re: &[f64],
        in_im: &[f64],
        flt_re: &[f64],
        flt_im: &[f64],
        out_re: &mut [f64],
        out_im: &mut [f64],
        new_len: usize,
    ) {
        crate::rattle_bridge::fft_spec_mul_f64(
            mode, in_re, in_im, flt_re, flt_im, out_re, out_im, new_len,
        );
    }

    #[cfg(feature = "rattle")]
    #[inline]
    fn rattle_fft_ola(
        mode: crate::rattle_bridge::RattleMode,
        output_buf: &[f64],
        overlap: &mut [f64],
        wave_out: &mut [f64],
        n_out: usize,
    ) {
        crate::rattle_bridge::fft_ola_f64(mode, output_buf, overlap, wave_out, n_out);
    }

    #[cfg(feature = "rattle")]
    #[inline]
    fn rattle_real_fft_fwd_unpack(
        mode: crate::rattle_bridge::RattleMode,
        work_re: &[f64],
        work_im: &[f64],
        tw_re: &[f64],
        tw_im: &[f64],
        out_re: &mut [f64],
        out_im: &mut [f64],
        half: usize,
    ) {
        crate::rattle_bridge::real_fft_fwd_unpack_f64(
            mode, work_re, work_im, tw_re, tw_im, out_re, out_im, half,
        );
    }

    #[cfg(feature = "rattle")]
    #[inline]
    fn rattle_real_fft_inv_pack(
        mode: crate::rattle_bridge::RattleMode,
        in_re: &[f64],
        in_im: &[f64],
        tw_re: &[f64],
        tw_im: &[f64],
        work_re: &mut [f64],
        work_im: &mut [f64],
        half: usize,
    ) {
        crate::rattle_bridge::real_fft_inv_pack_f64(
            mode, in_re, in_im, tw_re, tw_im, work_re, work_im, half,
        );
    }

    #[cfg(feature = "rattle")]
    #[inline]
    fn rattle_cfft_mixed_radix(
        mode: crate::rattle_bridge::RattleMode,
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
        crate::rattle_bridge::cfft_mixed_radix_f64(
            mode, n, inverse, radices, ms, tw_offs, tw_re, tw_im, c_consts, data_re, data_im,
            scratch_re, scratch_im,
        );
    }
}

pub enum AnyInterpolator<T: Sample> {
    Avx(AvxInterpolator<T>),
    Sse(SseInterpolator<T>),
    Scalar(ScalarInterpolator<T>),
}

pub struct AvxInterpolator<T: Sample> {
    sincs: Vec<AlignedBuf<T>>,
    sincs_flat: AlignedBuf<T>,
    length: usize,
    nbr_sincs: usize,
}

pub struct SseInterpolator<T: Sample> {
    sincs: Vec<AlignedBuf<T>>,
    sincs_flat: AlignedBuf<T>,
    length: usize,
    nbr_sincs: usize,
}

pub struct ScalarInterpolator<T: Sample> {
    sincs: Vec<AlignedBuf<T>>,
    sincs_flat: AlignedBuf<T>,
    length: usize,
    nbr_sincs: usize,
}

impl<T: Sample> AnyInterpolator<T> {
    #[inline]
    pub fn sincs_flat(&self) -> &[T] {
        match self {
            Self::Avx(i) => &i.sincs_flat,
            Self::Sse(i) => &i.sincs_flat,
            Self::Scalar(i) => &i.sincs_flat,
        }
    }
    #[inline]
    pub fn nbr_points(&self) -> usize {
        match self {
            Self::Avx(i) => i.length,
            Self::Sse(i) => i.length,
            Self::Scalar(i) => i.length,
        }
    }

    #[inline]
    pub fn nbr_sincs(&self) -> usize {
        match self {
            Self::Avx(i) => i.nbr_sincs,
            Self::Sse(i) => i.nbr_sincs,
            Self::Scalar(i) => i.nbr_sincs,
        }
    }

    #[inline]
    pub fn prefetch_sinc(&self, subindex: usize) {
        #[cfg(target_arch = "x86_64")]
        if let Self::Avx(i) = self
            && subindex < i.nbr_sincs
        {
            simd_x86::prefetch_row(&i.sincs[subindex]);
        }
        let _ = subindex;
    }

    #[inline]
    pub fn get_sinc_dot_product(&self, wave: &[T], index: usize, sinc: &[T]) -> T {
        match self {
            Self::Avx(i) => unsafe { T::get_sinc_dot_product_avx(wave, index, sinc, i.length) },
            Self::Sse(i) => unsafe { T::get_sinc_dot_product_sse(wave, index, sinc, i.length) },
            Self::Scalar(i) => scalar_dot_product(&wave[index..index + i.length], sinc),
        }
    }

    #[inline]
    pub fn get_sinc_interpolated(&self, wave: &[T], index: usize, subindex: usize) -> T {
        let len = self.nbr_points();
        let sincs = match self {
            Self::Avx(i) => &i.sincs,
            Self::Sse(i) => &i.sincs,
            Self::Scalar(i) => &i.sincs,
        };
        assert!(index + len < wave.len());
        assert!(subindex < sincs.len());
        self.get_sinc_dot_product(wave, index, &sincs[subindex])
    }

    pub fn make_combined_sinc(
        &self,
        nearest: &[(isize, isize)],
        weights: &[T],
        combined: &mut [T],
    ) -> isize {
        let len = self.nbr_points();
        debug_assert_eq!(combined.len(), len + 1);
        let min_idx = nearest.iter().map(|n| n.0).min().unwrap();
        unsafe {
            std::ptr::write_bytes(combined.as_mut_ptr(), 0, combined.len());
        }
        match self {
            Self::Avx(i) => {
                for (n, &w) in nearest.iter().zip(weights.iter()) {
                    let shift = (n.0 - min_idx) as usize;
                    unsafe {
                        T::accumulate_scaled_avx(
                            &mut combined[shift..shift + len],
                            w,
                            &i.sincs[n.1 as usize],
                            len,
                        );
                    }
                }
            }
            Self::Sse(i) => {
                for (n, &w) in nearest.iter().zip(weights.iter()) {
                    let shift = (n.0 - min_idx) as usize;
                    unsafe {
                        T::accumulate_scaled_sse(
                            &mut combined[shift..shift + len],
                            w,
                            &i.sincs[n.1 as usize],
                            len,
                        );
                    }
                }
            }
            Self::Scalar(i) => {
                for (n, &w) in nearest.iter().zip(weights.iter()) {
                    let shift = (n.0 - min_idx) as usize;
                    for (k, &s) in i.sincs[n.1 as usize].iter().enumerate() {
                        combined[shift + k] += w * s;
                    }
                }
            }
        }
        min_idx
    }
}

fn build_aligned_sincs<T: Sample>(
    sinc_len: usize,
    oversampling_factor: usize,
    f_cutoff: f32,
    window: WindowFunction,
) -> (Vec<AlignedBuf<T>>, AlignedBuf<T>) {
    assert!(
        sinc_len.is_multiple_of(8),
        "Sinc length must be a multiple of 8"
    );
    let rows = make_sincs::<T>(sinc_len, oversampling_factor, f_cutoff, window);
    let mut flat = Vec::with_capacity(oversampling_factor * sinc_len);
    for row in &rows {
        flat.extend_from_slice(row);
    }
    let sincs_flat = AlignedBuf::from_slice(&flat);
    let sincs = rows
        .into_iter()
        .map(|row| AlignedBuf::from_slice(&row))
        .collect();
    (sincs, sincs_flat)
}

pub(crate) fn round_sinc_len(sinc_len: usize) -> usize {
    sinc_len.next_multiple_of(8)
}

pub(crate) fn resolve_cutoff(
    sinc_len: usize,
    resample_ratio: f64,
    f_cutoff: Option<f32>,
    window: WindowFunction,
) -> f32 {
    let f_cutoff = f_cutoff.unwrap_or_else(|| calculate_cutoff(round_sinc_len(sinc_len), window));
    if resample_ratio >= 1.0 {
        f_cutoff
    } else {
        f_cutoff * resample_ratio as f32
    }
}

pub fn make_interpolator<T: Sample>(
    sinc_len: usize,
    resample_ratio: f64,
    f_cutoff: Option<f32>,
    oversampling_factor: usize,
    window: WindowFunction,
) -> AnyInterpolator<T> {
    let f_cutoff = resolve_cutoff(sinc_len, resample_ratio, f_cutoff, window);
    let sinc_len = round_sinc_len(sinc_len);
    let (sincs, sincs_flat) =
        build_aligned_sincs::<T>(sinc_len, oversampling_factor, f_cutoff, window);

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx") && is_x86_feature_detected!("fma") {
            return AnyInterpolator::Avx(AvxInterpolator {
                sincs,
                sincs_flat,
                length: sinc_len,
                nbr_sincs: oversampling_factor,
            });
        }
        if is_x86_feature_detected!("sse3") {
            return AnyInterpolator::Sse(SseInterpolator {
                sincs,
                sincs_flat,
                length: sinc_len,
                nbr_sincs: oversampling_factor,
            });
        }
    }

    AnyInterpolator::Scalar(ScalarInterpolator {
        sincs,
        sincs_flat,
        length: sinc_len,
        nbr_sincs: oversampling_factor,
    })
}

// ============================================================================
// Positional & Polynomial Interpolation
// ============================================================================

#[inline]
pub fn get_nearest_times_2(t: f64, factor: isize, points: &mut [(isize, isize); 2]) {
    let mut index = t.floor() as isize;
    let mut subindex = ((t - t.floor()) * (factor as f64)).floor() as isize;
    points[0] = (index, subindex);
    subindex += 1;
    if subindex >= factor {
        subindex -= factor;
        index += 1;
    }
    points[1] = (index, subindex);
}

#[inline]
pub fn get_nearest_times_3(t: f64, factor: isize, points: &mut [(isize, isize); 3]) {
    let start = t.floor() as isize;
    let frac = ((t - t.floor()) * (factor as f64)).floor() as isize;
    for (idx, sub) in (0..3).enumerate() {
        let mut index = start;
        let mut subindex = frac + sub;
        if subindex < 0 {
            subindex += factor;
            index -= 1;
        } else if subindex >= factor {
            subindex -= factor;
            index += 1;
        }
        points[idx] = (index, subindex);
    }
}

#[inline]
pub fn get_nearest_times_4(t: f64, factor: isize, points: &mut [(isize, isize); 4]) {
    let start = t.floor() as isize;
    let frac = ((t - t.floor()) * (factor as f64)).floor() as isize;
    for (idx, sub) in (-1..3).enumerate() {
        let mut index = start;
        let mut subindex = frac + sub;
        if subindex < 0 {
            subindex += factor;
            index -= 1;
        } else if subindex >= factor {
            subindex -= factor;
            index += 1;
        }
        points[idx] = (index, subindex);
    }
}

#[inline]
pub fn get_nearest_time(t: f64, factor: isize) -> (isize, isize) {
    let mut index = t.floor() as isize;
    let mut subindex = ((t - t.floor()) * (factor as f64)).round() as isize;
    if subindex >= factor {
        subindex -= factor;
        index += 1;
    }
    (index, subindex)
}

#[inline]
pub fn sinc_interp_cubic<T: Sample>(x: T, yvals: &[T; 4]) -> T {
    let a0 = yvals[1];
    let a1 = -T::coerce(1.0 / 3.0) * yvals[0] - T::coerce(0.5) * yvals[1] + yvals[2]
        - T::coerce(1.0 / 6.0) * yvals[3];
    let a2 = T::coerce(0.5) * (yvals[0] + yvals[2]) - yvals[1];
    let a3 = T::coerce(0.5) * (yvals[1] - yvals[2]) + T::coerce(1.0 / 6.0) * (yvals[3] - yvals[0]);
    let x2 = x * x;
    let x3 = x2 * x;
    a0 + a1 * x + a2 * x2 + a3 * x3
}

#[inline]
pub fn interp_cubic_weights<T: Sample>(x: T) -> [T; 4] {
    let x2 = x * x;
    let x3 = x2 * x;
    [
        T::coerce(-1.0 / 3.0) * x + T::coerce(0.5) * x2 - T::coerce(1.0 / 6.0) * x3,
        T::coerce(1.0) - T::coerce(0.5) * x - x2 + T::coerce(0.5) * x3,
        x + T::coerce(0.5) * x2 - T::coerce(0.5) * x3,
        -T::coerce(1.0 / 6.0) * x + T::coerce(1.0 / 6.0) * x3,
    ]
}

#[inline]
pub fn sinc_interp_quad<T: Sample>(x: T, yvals: &[T; 3]) -> T {
    let a2 = yvals[0] - T::coerce(2.0) * yvals[1] + yvals[2];
    let a1 = -T::coerce(3.0) * yvals[0] + T::coerce(4.0) * yvals[1] - yvals[2];
    let a0 = T::coerce(2.0) * yvals[0];
    let x2 = x * x;
    T::coerce(0.5) * (a0 + a1 * x + a2 * x2)
}

#[inline]
pub fn interp_quad_weights<T: Sample>(x: T) -> [T; 3] {
    let x2 = x * x;
    [
        T::coerce(0.5) * (T::coerce(2.0) - T::coerce(3.0) * x + x2),
        T::coerce(0.5) * (T::coerce(4.0) * x - T::coerce(2.0) * x2),
        T::coerce(0.5) * (x2 - x),
    ]
}

#[inline]
pub fn sinc_interp_lin<T: Sample>(x: T, yvals: &[T; 2]) -> T {
    yvals[0] + x * (yvals[1] - yvals[0])
}

#[inline]
pub fn interp_lin_weights<T: Sample>(x: T) -> [T; 2] {
    [T::coerce(1.0) - x, x]
}

#[derive(Debug, Clone, Copy)]
pub struct SincInterpolationParameters {
    pub sinc_len: usize,
    pub f_cutoff: Option<f32>,
    pub oversampling_factor: usize,
    pub interpolation: SincInterpolationType,
    pub window: WindowFunction,
}

impl Default for SincInterpolationParameters {
    fn default() -> Self {
        Self::new(256, WindowFunction::BlackmanHarris2)
    }
}

impl SincInterpolationParameters {
    pub fn new(sinc_len: usize, window: WindowFunction) -> Self {
        Self {
            sinc_len,
            f_cutoff: None,
            oversampling_factor: 128,
            interpolation: SincInterpolationType::Cubic,
            window,
        }
    }

    pub fn sinc_len(mut self, sinc_len: usize) -> Self {
        self.sinc_len = sinc_len;
        self
    }

    pub fn window(mut self, window: WindowFunction) -> Self {
        self.window = window;
        self
    }

    pub fn f_cutoff(mut self, f_cutoff: f32) -> Self {
        self.f_cutoff = Some(f_cutoff);
        self
    }

    pub fn oversampling_factor(mut self, oversampling_factor: usize) -> Self {
        self.oversampling_factor = oversampling_factor;
        self
    }

    pub fn interpolation(mut self, interpolation: SincInterpolationType) -> Self {
        self.interpolation = interpolation;
        self
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SincInterpolationType {
    Cubic,
    Quadratic,
    Linear,
    Nearest,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PolynomialDegree {
    Septic,
    Quintic,
    Cubic,
    Linear,
    Nearest,
}

impl PolynomialDegree {
    pub fn nbr_points(&self) -> usize {
        match self {
            Self::Nearest => 1,
            Self::Linear => 2,
            Self::Cubic => 4,
            Self::Quintic => 6,
            Self::Septic => 8,
        }
    }
}

#[inline]
pub fn poly_interp_septic<T: Sample>(x: T, yvals: &[T]) -> T {
    let a = yvals[0];
    let b = yvals[1];
    let c = yvals[2];
    let d = yvals[3];
    let e = yvals[4];
    let f = yvals[5];
    let g = yvals[6];
    let h = yvals[7];
    let k7 = -a + T::coerce(7.0) * b - T::coerce(21.0) * c + T::coerce(35.0) * d
        - T::coerce(35.0) * e
        + T::coerce(21.0) * f
        - T::coerce(7.0) * g
        + h;
    let k6 = T::coerce(7.0) * a - T::coerce(42.0) * b + T::coerce(105.0) * c - T::coerce(140.0) * d
        + T::coerce(105.0) * e
        - T::coerce(42.0) * f
        + T::coerce(7.0) * g;
    let k5 = -T::coerce(7.0) * a - T::coerce(14.0) * b + T::coerce(189.0) * c
        - T::coerce(490.0) * d
        + T::coerce(595.0) * e
        - T::coerce(378.0) * f
        + T::coerce(119.0) * g
        - T::coerce(14.0) * h;
    let k4 = -T::coerce(35.0) * a + T::coerce(420.0) * b - T::coerce(1365.0) * c
        + T::coerce(1960.0) * d
        - T::coerce(1365.0) * e
        + T::coerce(420.0) * f
        - T::coerce(35.0) * g;
    let k3 =
        T::coerce(56.0) * a - T::coerce(497.0) * b + T::coerce(336.0) * c + T::coerce(1715.0) * d
            - T::coerce(3080.0) * e
            + T::coerce(1869.0) * f
            - T::coerce(448.0) * g
            + T::coerce(49.0) * h;
    let k2 = T::coerce(28.0) * a - T::coerce(378.0) * b + T::coerce(3780.0) * c
        - T::coerce(6860.0) * d
        + T::coerce(3780.0) * e
        - T::coerce(378.0) * f
        + T::coerce(28.0) * g;
    let k1 =
        -T::coerce(48.0) * a + T::coerce(504.0) * b - T::coerce(3024.0) * c - T::coerce(1260.0) * d
            + T::coerce(5040.0) * e
            - T::coerce(1512.0) * f
            + T::coerce(336.0) * g
            - T::coerce(36.0) * h;
    let k0 = T::coerce(5040.0) * d;
    let val = k0 + x * (k1 + x * (k2 + x * (k3 + x * (k4 + x * (k5 + x * (k6 + x * k7))))));
    T::coerce(1.0 / 5040.0) * val
}

#[inline]
pub fn poly_interp_quintic<T: Sample>(x: T, yvals: &[T]) -> T {
    let a = yvals[0];
    let b = yvals[1];
    let c = yvals[2];
    let d = yvals[3];
    let e = yvals[4];
    let f = yvals[5];
    let k5 = -a + T::coerce(5.0) * b - T::coerce(10.0) * c + T::coerce(10.0) * d
        - T::coerce(5.0) * e
        + f;
    let k4 = T::coerce(5.0) * a - T::coerce(20.0) * b + T::coerce(30.0) * c - T::coerce(20.0) * d
        + T::coerce(5.0) * e;
    let k3 = -T::coerce(5.0) * a - T::coerce(5.0) * b + T::coerce(50.0) * c - T::coerce(70.0) * d
        + T::coerce(35.0) * e
        - T::coerce(5.0) * f;
    let k2 = -T::coerce(5.0) * a + T::coerce(80.0) * b - T::coerce(150.0) * c + T::coerce(80.0) * d
        - T::coerce(5.0) * e;
    let k1 = T::coerce(6.0) * a - T::coerce(60.0) * b - T::coerce(40.0) * c + T::coerce(120.0) * d
        - T::coerce(30.0) * e
        + T::coerce(4.0) * f;
    let k0 = T::coerce(120.0) * c;
    let val = k0 + x * (k1 + x * (k2 + x * (k3 + x * (k4 + x * k5))));
    T::coerce(1.0 / 120.0) * val
}

#[inline]
pub fn poly_interp_cubic<T: Sample>(x: T, yvals: &[T]) -> T {
    let a0 = yvals[1];
    let a1 = -T::coerce(1.0 / 3.0) * yvals[0] - T::coerce(0.5) * yvals[1] + yvals[2]
        - T::coerce(1.0 / 6.0) * yvals[3];
    let a2 = T::coerce(0.5) * (yvals[0] + yvals[2]) - yvals[1];
    let a3 = T::coerce(0.5) * (yvals[1] - yvals[2]) + T::coerce(1.0 / 6.0) * (yvals[3] - yvals[0]);
    a0 + x * (a1 + x * (a2 + x * a3))
}

#[inline]
pub fn poly_interp_lin<T: Sample>(x: T, yvals: &[T]) -> T {
    yvals[0] + x * (yvals[1] - yvals[0])
}

#[inline]
pub fn poly_interp_cubic_f32(x: f32, yvals: &[f32]) -> f32 {
    poly_interp_cubic(x, yvals)
}

#[inline]
pub fn poly_interp_cubic_f64(x: f64, yvals: &[f64]) -> f64 {
    poly_interp_cubic(x, yvals)
}

#[inline]
pub fn poly_interp_quintic_f64(x: f64, yvals: &[f64]) -> f64 {
    poly_interp_quintic(x, yvals)
}

// ============================================================================
// Asynchronous Resampler (Async<T> with InnerSinc & InnerPoly)
// ============================================================================

#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum FixedAsync {
    Input,
    Output,
}

#[inline(always)]
fn step_index(idx: f64, t_ratio: f64, t_ratio_increment: f64) -> (f64, f64) {
    let new_t_ratio = t_ratio + t_ratio_increment;
    (idx + new_t_ratio, new_t_ratio)
}

fn validate_ratios(
    resample_ratio: f64,
    max_resample_ratio_relative: f64,
) -> Result<(), ResamplerConstructionError> {
    if !resample_ratio.is_finite() || resample_ratio <= 0.0 {
        return Err(ResamplerConstructionError::InvalidRatio(resample_ratio));
    }
    if !max_resample_ratio_relative.is_finite() || max_resample_ratio_relative < 1.0 {
        return Err(ResamplerConstructionError::InvalidRelativeRatio(
            max_resample_ratio_relative,
        ));
    }
    Ok(())
}

fn size_as_usize(size: f64) -> usize {
    let frames = size as i128;
    assert!(
        !size.is_nan() && frames <= usize::MAX as i128,
        "Computed size {size} does not fit in usize"
    );
    frames.max(0) as usize
}

enum InnerResampler<T: Sample> {
    Sinc(InnerSinc<T>),
    Poly(PolynomialDegree),
}

struct InnerSinc<T: Sample> {
    interpolator: AnyInterpolator<T>,
    interpolation: SincInterpolationType,
    combined: AlignedBuf<T>,
    sched_bases: Vec<usize>,
    sched_subs: Vec<usize>,
    sched_shifts: Vec<usize>,
    sched_weights: Vec<T>,
    sched_fracs: Vec<T>,
}

impl<T: Sample> InnerSinc<T> {
    fn new(interpolator: AnyInterpolator<T>, interpolation: SincInterpolationType) -> Self {
        let len = interpolator.nbr_points() + 1;
        Self {
            interpolator,
            interpolation,
            combined: AlignedBuf::zeroed(len),
            sched_bases: Vec::new(),
            sched_subs: Vec::new(),
            sched_shifts: Vec::new(),
            sched_weights: Vec::new(),
            sched_fracs: Vec::new(),
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn process_combined_frame(
        &mut self,
        nearest: &[(isize, isize)],
        weights: &[T],
        interpolator_len: usize,
        channel_mask: &[bool],
        wave_in: &[Vec<T>],
        wave_out: &mut InterleavedSliceMut<'_, T>,
        frame: usize,
        output_offset: usize,
    ) {
        for n in nearest {
            self.interpolator.prefetch_sinc(n.1 as usize);
        }
        let min_idx = self
            .interpolator
            .make_combined_sinc(nearest, weights, &mut self.combined);
        let base = (min_idx + 2 * interpolator_len as isize) as usize;
        for (chan, active) in channel_mask.iter().enumerate() {
            if *active {
                let buf = &wave_in[chan];
                let result = self.interpolator.get_sinc_dot_product(
                    buf,
                    base,
                    &self.combined[..interpolator_len],
                ) + self.combined[interpolator_len] * buf[base + interpolator_len];
                wave_out.write_sample(chan, frame + output_offset, result);
            }
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn process_direct_frame(
        &self,
        nearest: &[(isize, isize)],
        interpolator_len: usize,
        channel_mask: &[bool],
        wave_in: &[Vec<T>],
        wave_out: &mut InterleavedSliceMut<'_, T>,
        frame: usize,
        output_offset: usize,
        interp: impl Fn(&[T]) -> T,
    ) {
        let n = nearest.len();
        let mut points = [T::zero(); 4];
        for (chan, active) in channel_mask.iter().enumerate() {
            if *active {
                let buf = &wave_in[chan];
                for (ni, p) in nearest.iter().zip(points[..n].iter_mut()) {
                    *p = self.interpolator.get_sinc_interpolated(
                        buf,
                        (ni.0 + 2 * interpolator_len as isize) as usize,
                        ni.1 as usize,
                    );
                }
                wave_out.write_sample(chan, frame + output_offset, interp(&points[..n]));
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn process(
        &mut self,
        mut idx: f64,
        nbr_frames: usize,
        channel_mask: &[bool],
        mut t_ratio: f64,
        t_ratio_increment: f64,
        wave_in: &[Vec<T>],
        wave_out: &mut InterleavedSliceMut<'_, T>,
        output_offset: usize,
    ) -> f64 {
        let interpolator_len = self.interpolator.nbr_points();
        let oversampling_factor = self.interpolator.nbr_sincs();
        let active_count = channel_mask.iter().filter(|&&a| a).count();
        #[cfg(feature = "rattle")]
        {
            let mode = crate::rattle_bridge::current_mode();
            if mode != crate::rattle_bridge::RattleMode::Rust && nbr_frames > 0 {
                let pad = 2 * interpolator_len as isize;
                let os_isize = oversampling_factor as isize;
                let os_f64 = oversampling_factor as f64;
                match self.interpolation {
                    SincInterpolationType::Cubic
                        if channel_mask.len() == 2
                            && channel_mask[0]
                            && channel_mask[1]
                            && wave_in.len() == 2
                            && wave_out.channels() == 2 =>
                    {
                        self.sched_bases.resize(nbr_frames, 0);
                        self.sched_subs.resize(4 * nbr_frames, 0);
                        self.sched_shifts.resize(4 * nbr_frames, 0);
                        self.sched_weights.resize(4 * nbr_frames, T::zero());
                        let mut nearest = [(0isize, 0isize); 4];
                        for frame in 0..nbr_frames {
                            (idx, t_ratio) = step_index(idx, t_ratio, t_ratio_increment);
                            get_nearest_times_4(idx, os_isize, &mut nearest);
                            let frac_offset =
                                T::coerce(idx * os_f64 - (idx * os_f64).floor());
                            let w = interp_cubic_weights(frac_offset);
                            let min_idx = nearest[0]
                                .0
                                .min(nearest[1].0)
                                .min(nearest[2].0)
                                .min(nearest[3].0);
                            self.sched_bases[frame] = (min_idx + pad) as usize;
                            let f4 = 4 * frame;
                            for p in 0..4 {
                                self.sched_shifts[f4 + p] = (nearest[p].0 - min_idx) as usize;
                                self.sched_subs[f4 + p] =
                                    (nearest[p].1 as usize) * interpolator_len;
                                self.sched_weights[f4 + p] = w[p];
                            }
                        }
                        T::rattle_sinc_cubic_2ch_block(
                            mode,
                            self.interpolator.sincs_flat(),
                            interpolator_len,
                            &wave_in[0],
                            &wave_in[1],
                            &self.sched_bases[..nbr_frames],
                            &self.sched_subs[..4 * nbr_frames],
                            &self.sched_shifts[..4 * nbr_frames],
                            &self.sched_weights[..4 * nbr_frames],
                            &mut self.combined,
                            wave_out.data_mut(),
                            output_offset,
                            nbr_frames,
                        );
                        return idx;
                    }
                    SincInterpolationType::Cubic
                        if channel_mask.len() == 1
                            && channel_mask[0]
                            && wave_in.len() == 1
                            && wave_out.channels() == 1 =>
                    {
                        self.sched_bases.resize(4 * nbr_frames, 0);
                        self.sched_subs.resize(4 * nbr_frames, 0);
                        self.sched_fracs.resize(nbr_frames, T::zero());
                        let mut nearest = [(0isize, 0isize); 4];
                        for frame in 0..nbr_frames {
                            (idx, t_ratio) = step_index(idx, t_ratio, t_ratio_increment);
                            get_nearest_times_4(idx, os_isize, &mut nearest);
                            self.sched_fracs[frame] =
                                T::coerce(idx * os_f64 - (idx * os_f64).floor());
                            let f4 = 4 * frame;
                            for p in 0..4 {
                                self.sched_bases[f4 + p] = (nearest[p].0 + pad) as usize;
                                self.sched_subs[f4 + p] =
                                    (nearest[p].1 as usize) * interpolator_len;
                            }
                        }
                        T::rattle_sinc_cubic_1ch_block(
                            mode,
                            self.interpolator.sincs_flat(),
                            interpolator_len,
                            &wave_in[0],
                            &self.sched_bases[..4 * nbr_frames],
                            &self.sched_subs[..4 * nbr_frames],
                            &self.sched_fracs[..nbr_frames],
                            wave_out.data_mut(),
                            output_offset,
                            nbr_frames,
                        );
                        return idx;
                    }
                    SincInterpolationType::Linear
                        if channel_mask.len() == 2
                            && channel_mask[0]
                            && channel_mask[1]
                            && wave_in.len() == 2
                            && wave_out.channels() == 2 =>
                    {
                        let saved_idx = idx;
                        let saved_t_ratio = t_ratio;
                        self.sched_bases.resize(2 * nbr_frames, 0);
                        self.sched_subs.resize(2 * nbr_frames, 0);
                        self.sched_fracs.resize(nbr_frames, T::zero());
                        let mut nearest = [(0isize, 0isize); 2];
                        for frame in 0..nbr_frames {
                            (idx, t_ratio) = step_index(idx, t_ratio, t_ratio_increment);
                            get_nearest_times_2(idx, os_isize, &mut nearest);
                            self.sched_fracs[frame] =
                                T::coerce(idx * os_f64 - (idx * os_f64).floor());
                            let f2 = 2 * frame;
                            self.sched_bases[f2] = (nearest[0].0 + pad) as usize;
                            self.sched_bases[f2 + 1] = (nearest[1].0 + pad) as usize;
                            self.sched_subs[f2] = (nearest[0].1 as usize) * interpolator_len;
                            self.sched_subs[f2 + 1] = (nearest[1].1 as usize) * interpolator_len;
                        }
                        if T::rattle_sinc_linear_2ch_block(
                            mode,
                            self.interpolator.sincs_flat(),
                            interpolator_len,
                            &wave_in[0],
                            &wave_in[1],
                            &self.sched_bases[..2 * nbr_frames],
                            &self.sched_subs[..2 * nbr_frames],
                            &self.sched_fracs[..nbr_frames],
                            wave_out.data_mut(),
                            output_offset,
                            nbr_frames,
                        ) {
                            return idx;
                        }
                        idx = saved_idx;
                        t_ratio = saved_t_ratio;
                    }
                    _ => {}
                }
            }
        }
        match self.interpolation {
            SincInterpolationType::Cubic => {
                let use_combined = active_count >= 2;
                let mut nearest = [(0isize, 0isize); 4];
                for frame in 0..nbr_frames {
                    (idx, t_ratio) = step_index(idx, t_ratio, t_ratio_increment);
                    get_nearest_times_4(idx, oversampling_factor as isize, &mut nearest);
                    let frac_offset = T::coerce(
                        idx * oversampling_factor as f64
                            - (idx * oversampling_factor as f64).floor(),
                    );
                    if use_combined {
                        let weights = interp_cubic_weights(frac_offset);
                        self.process_combined_frame(
                            &nearest,
                            &weights,
                            interpolator_len,
                            channel_mask,
                            wave_in,
                            wave_out,
                            frame,
                            output_offset,
                        );
                    } else {
                        self.process_direct_frame(
                            &nearest,
                            interpolator_len,
                            channel_mask,
                            wave_in,
                            wave_out,
                            frame,
                            output_offset,
                            |pts| sinc_interp_cubic(frac_offset, &[pts[0], pts[1], pts[2], pts[3]]),
                        );
                    }
                }
            }
            SincInterpolationType::Quadratic => {
                let use_combined = active_count > 2;
                let mut nearest = [(0isize, 0isize); 3];
                for frame in 0..nbr_frames {
                    (idx, t_ratio) = step_index(idx, t_ratio, t_ratio_increment);
                    get_nearest_times_3(idx, oversampling_factor as isize, &mut nearest);
                    let frac_offset = T::coerce(
                        idx * oversampling_factor as f64
                            - (idx * oversampling_factor as f64).floor(),
                    );
                    if use_combined {
                        let weights = interp_quad_weights(frac_offset);
                        self.process_combined_frame(
                            &nearest,
                            &weights,
                            interpolator_len,
                            channel_mask,
                            wave_in,
                            wave_out,
                            frame,
                            output_offset,
                        );
                    } else {
                        self.process_direct_frame(
                            &nearest,
                            interpolator_len,
                            channel_mask,
                            wave_in,
                            wave_out,
                            frame,
                            output_offset,
                            |pts| sinc_interp_quad(frac_offset, &[pts[0], pts[1], pts[2]]),
                        );
                    }
                }
            }
            SincInterpolationType::Linear => {
                let use_combined = active_count > 2;
                let mut nearest = [(0isize, 0isize); 2];
                for frame in 0..nbr_frames {
                    (idx, t_ratio) = step_index(idx, t_ratio, t_ratio_increment);
                    get_nearest_times_2(idx, oversampling_factor as isize, &mut nearest);
                    let frac_offset = T::coerce(
                        idx * oversampling_factor as f64
                            - (idx * oversampling_factor as f64).floor(),
                    );
                    if use_combined {
                        let weights = interp_lin_weights(frac_offset);
                        self.process_combined_frame(
                            &nearest,
                            &weights,
                            interpolator_len,
                            channel_mask,
                            wave_in,
                            wave_out,
                            frame,
                            output_offset,
                        );
                    } else {
                        self.process_direct_frame(
                            &nearest,
                            interpolator_len,
                            channel_mask,
                            wave_in,
                            wave_out,
                            frame,
                            output_offset,
                            |pts| sinc_interp_lin(frac_offset, &[pts[0], pts[1]]),
                        );
                    }
                }
            }
            SincInterpolationType::Nearest => {
                for frame in 0..nbr_frames {
                    (idx, t_ratio) = step_index(idx, t_ratio, t_ratio_increment);
                    let nearest = get_nearest_time(idx, oversampling_factor as isize);
                    for (chan, active) in channel_mask.iter().enumerate() {
                        if *active {
                            let buf = &wave_in[chan];
                            let point = self.interpolator.get_sinc_interpolated(
                                buf,
                                (nearest.0 + 2 * interpolator_len as isize) as usize,
                                nearest.1 as usize,
                            );
                            wave_out.write_sample(chan, frame + output_offset, point);
                        }
                    }
                }
            }
        }
        idx
    }
}

#[allow(clippy::too_many_arguments)]
fn process_poly<T: Sample>(
    degree: PolynomialDegree,
    mut idx: f64,
    nbr_frames: usize,
    channel_mask: &[bool],
    mut t_ratio: f64,
    t_ratio_increment: f64,
    wave_in: &[Vec<T>],
    wave_out: &mut InterleavedSliceMut<'_, T>,
    output_offset: usize,
    poly_starts: &mut Vec<usize>,
    poly_fracs: &mut Vec<T>,
) -> f64 {
    let interpolator_len = degree.nbr_points();
    let pad = 2 * interpolator_len as isize;
    #[cfg(feature = "rattle")]
    {
        let mode = crate::rattle_bridge::current_mode();
        if mode != crate::rattle_bridge::RattleMode::Rust && nbr_frames > 0 {
            match degree {
                PolynomialDegree::Cubic
                    if channel_mask.len() == 2
                        && channel_mask[0]
                        && channel_mask[1]
                        && wave_in.len() == 2
                        && wave_out.channels() == 2 =>
                {
                    poly_starts.resize(nbr_frames, 0);
                    poly_fracs.resize(nbr_frames, T::zero());
                    for frame in 0..nbr_frames {
                        (idx, t_ratio) = step_index(idx, t_ratio, t_ratio_increment);
                        let idx_floor = idx.floor();
                        poly_starts[frame] = (idx_floor as isize - 1 + pad) as usize;
                        poly_fracs[frame] = T::coerce(idx - idx_floor);
                    }
                    T::rattle_poly_cubic_2ch_block(
                        mode,
                        &wave_in[0],
                        &wave_in[1],
                        &poly_starts[..nbr_frames],
                        &poly_fracs[..nbr_frames],
                        wave_out.data_mut(),
                        output_offset,
                        nbr_frames,
                    );
                    return idx;
                }
                PolynomialDegree::Cubic
                    if channel_mask.len() == 1
                        && channel_mask[0]
                        && wave_in.len() == 1
                        && wave_out.channels() == 1 =>
                {
                    let saved_idx = idx;
                    let saved_t_ratio = t_ratio;
                    poly_starts.resize(nbr_frames, 0);
                    poly_fracs.resize(nbr_frames, T::zero());
                    for frame in 0..nbr_frames {
                        (idx, t_ratio) = step_index(idx, t_ratio, t_ratio_increment);
                        let idx_floor = idx.floor();
                        poly_starts[frame] = (idx_floor as isize - 1 + pad) as usize;
                        poly_fracs[frame] = T::coerce(idx - idx_floor);
                    }
                    if T::rattle_poly_cubic_1ch_block(
                        mode,
                        &wave_in[0],
                        &poly_starts[..nbr_frames],
                        &poly_fracs[..nbr_frames],
                        wave_out.data_mut(),
                        output_offset,
                        nbr_frames,
                    ) {
                        return idx;
                    }
                    idx = saved_idx;
                    t_ratio = saved_t_ratio;
                }
                PolynomialDegree::Quintic
                    if channel_mask.len() == 1
                        && channel_mask[0]
                        && wave_in.len() == 1
                        && wave_out.channels() == 1 =>
                {
                    let saved_idx = idx;
                    let saved_t_ratio = t_ratio;
                    poly_starts.resize(nbr_frames, 0);
                    poly_fracs.resize(nbr_frames, T::zero());
                    for frame in 0..nbr_frames {
                        (idx, t_ratio) = step_index(idx, t_ratio, t_ratio_increment);
                        let idx_floor = idx.floor();
                        poly_starts[frame] = (idx_floor as isize - 2 + pad) as usize;
                        poly_fracs[frame] = T::coerce(idx - idx_floor);
                    }
                    if T::rattle_poly_quintic_1ch_block(
                        mode,
                        &wave_in[0],
                        &poly_starts[..nbr_frames],
                        &poly_fracs[..nbr_frames],
                        wave_out.data_mut(),
                        output_offset,
                        nbr_frames,
                    ) {
                        return idx;
                    }
                    idx = saved_idx;
                    t_ratio = saved_t_ratio;
                }
                _ => {}
            }
        }
    }
    let _ = (poly_starts, poly_fracs);
    match degree {
        PolynomialDegree::Septic => {
            for frame in 0..nbr_frames {
                (idx, t_ratio) = step_index(idx, t_ratio, t_ratio_increment);
                let idx_floor = idx.floor();
                let start_idx = (idx_floor as isize - 3 + pad) as usize;
                let frac_offset = T::coerce(idx - idx_floor);
                for (chan, active) in channel_mask.iter().enumerate() {
                    if *active {
                        let buf = &wave_in[chan][start_idx..start_idx + 8];
                        wave_out.write_sample(
                            chan,
                            frame + output_offset,
                            poly_interp_septic(frac_offset, buf),
                        );
                    }
                }
            }
        }
        PolynomialDegree::Quintic => {
            for frame in 0..nbr_frames {
                (idx, t_ratio) = step_index(idx, t_ratio, t_ratio_increment);
                let idx_floor = idx.floor();
                let start_idx = (idx_floor as isize - 2 + pad) as usize;
                let frac_offset = T::coerce(idx - idx_floor);
                for (chan, active) in channel_mask.iter().enumerate() {
                    if *active {
                        let buf = &wave_in[chan][start_idx..start_idx + 6];
                        wave_out.write_sample(
                            chan,
                            frame + output_offset,
                            poly_interp_quintic(frac_offset, buf),
                        );
                    }
                }
            }
        }
        PolynomialDegree::Cubic => {
            for frame in 0..nbr_frames {
                (idx, t_ratio) = step_index(idx, t_ratio, t_ratio_increment);
                let idx_floor = idx.floor();
                let start_idx = (idx_floor as isize - 1 + pad) as usize;
                let frac_offset = T::coerce(idx - idx_floor);
                for (chan, active) in channel_mask.iter().enumerate() {
                    if *active {
                        let buf = &wave_in[chan][start_idx..start_idx + 4];
                        wave_out.write_sample(
                            chan,
                            frame + output_offset,
                            poly_interp_cubic(frac_offset, buf),
                        );
                    }
                }
            }
        }
        PolynomialDegree::Linear => {
            for frame in 0..nbr_frames {
                (idx, t_ratio) = step_index(idx, t_ratio, t_ratio_increment);
                let idx_floor = idx.floor();
                let start_idx = (idx_floor as isize + pad) as usize;
                let frac_offset = T::coerce(idx - idx_floor);
                for (chan, active) in channel_mask.iter().enumerate() {
                    if *active {
                        let buf = &wave_in[chan][start_idx..start_idx + 2];
                        wave_out.write_sample(
                            chan,
                            frame + output_offset,
                            poly_interp_lin(frac_offset, buf),
                        );
                    }
                }
            }
        }
        PolynomialDegree::Nearest => {
            for frame in 0..nbr_frames {
                (idx, t_ratio) = step_index(idx, t_ratio, t_ratio_increment);
                let start_idx = (idx.floor() as isize + pad) as usize;
                for (chan, active) in channel_mask.iter().enumerate() {
                    if *active {
                        wave_out.write_sample(
                            chan,
                            frame + output_offset,
                            wave_in[chan][start_idx],
                        );
                    }
                }
            }
        }
    }
    idx
}

impl<T: Sample> InnerResampler<T> {
    fn nbr_points(&self) -> usize {
        match self {
            Self::Sinc(s) => s.interpolator.nbr_points(),
            Self::Poly(deg) => deg.nbr_points(),
        }
    }

    fn init_last_index(&self) -> f64 {
        match self {
            Self::Sinc(s) => -(s.interpolator.nbr_points() as f64 - 1.0),
            Self::Poly(deg) => -(deg.nbr_points() as f64 / 2.0),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn process(
        &mut self,
        idx: f64,
        nbr_frames: usize,
        channel_mask: &[bool],
        t_ratio: f64,
        t_ratio_increment: f64,
        wave_in: &[Vec<T>],
        wave_out: &mut InterleavedSliceMut<'_, T>,
        output_offset: usize,
        poly_starts: &mut Vec<usize>,
        poly_fracs: &mut Vec<T>,
    ) -> f64 {
        match self {
            Self::Sinc(s) => s.process(
                idx,
                nbr_frames,
                channel_mask,
                t_ratio,
                t_ratio_increment,
                wave_in,
                wave_out,
                output_offset,
            ),
            Self::Poly(deg) => process_poly(
                *deg,
                idx,
                nbr_frames,
                channel_mask,
                t_ratio,
                t_ratio_increment,
                wave_in,
                wave_out,
                output_offset,
                poly_starts,
                poly_fracs,
            ),
        }
    }
}

pub struct Async<T: Sample> {
    nbr_channels: usize,
    chunk_size: usize,
    max_chunk_size: usize,
    needed_input_size: usize,
    needed_output_size: usize,
    last_index: f64,
    current_buffer_fill: usize,
    resample_ratio: f64,
    resample_ratio_original: f64,
    target_ratio: f64,
    max_relative_ratio: f64,
    buffer: Vec<Vec<T>>,
    inner_resampler: InnerResampler<T>,
    channel_mask: Vec<bool>,
    fixed: FixedAsync,
    sinc_cutoff: Option<f32>,
    poly_starts: Vec<usize>,
    poly_fracs: Vec<T>,
}

impl<T: Sample> Async<T> {
    pub fn new_poly(
        resample_ratio: f64,
        max_resample_ratio_relative: f64,
        interpolation_type: PolynomialDegree,
        chunk_size: usize,
        nbr_channels: usize,
        fixed: FixedAsync,
    ) -> Result<Self, ResamplerConstructionError> {
        validate_ratios(resample_ratio, max_resample_ratio_relative)?;
        if chunk_size == 0 {
            return Err(ResamplerConstructionError::InvalidChunkSize(chunk_size));
        }

        let inner_resampler = InnerResampler::Poly(interpolation_type);
        let interpolator_len = inner_resampler.nbr_points();
        let last_index = inner_resampler.init_last_index();
        let needed_input_size = Self::calculate_input_size(
            chunk_size,
            resample_ratio,
            resample_ratio,
            last_index,
            interpolator_len,
            &fixed,
        );
        let needed_output_size = Self::calculate_output_size(
            chunk_size,
            resample_ratio,
            resample_ratio,
            last_index,
            interpolator_len,
            &fixed,
        );
        let buffer_len = Self::calculate_max_input_size(
            chunk_size,
            resample_ratio,
            max_resample_ratio_relative,
            interpolator_len,
            &fixed,
        )
        .saturating_add(2 * interpolator_len);

        Ok(Self {
            nbr_channels,
            chunk_size,
            max_chunk_size: chunk_size,
            needed_input_size,
            needed_output_size,
            last_index,
            current_buffer_fill: needed_input_size,
            resample_ratio,
            resample_ratio_original: resample_ratio,
            target_ratio: resample_ratio,
            max_relative_ratio: max_resample_ratio_relative,
            buffer: vec![vec![T::zero(); buffer_len]; nbr_channels],
            inner_resampler,
            channel_mask: vec![true; nbr_channels],
            fixed,
            sinc_cutoff: None,
            poly_starts: Vec::new(),
            poly_fracs: Vec::new(),
        })
    }

    pub fn new_sinc(
        resample_ratio: f64,
        max_resample_ratio_relative: f64,
        parameters: &SincInterpolationParameters,
        chunk_size: usize,
        nbr_channels: usize,
        fixed: FixedAsync,
    ) -> Result<Self, ResamplerConstructionError> {
        validate_ratios(resample_ratio, max_resample_ratio_relative)?;
        if chunk_size == 0 {
            return Err(ResamplerConstructionError::InvalidChunkSize(chunk_size));
        }

        let cutoff = resolve_cutoff(
            parameters.sinc_len,
            resample_ratio,
            parameters.f_cutoff,
            parameters.window,
        );
        let interpolator = make_interpolator::<T>(
            parameters.sinc_len,
            resample_ratio,
            parameters.f_cutoff,
            parameters.oversampling_factor,
            parameters.window,
        );
        let inner_resampler =
            InnerResampler::Sinc(InnerSinc::new(interpolator, parameters.interpolation));
        let interpolator_len = inner_resampler.nbr_points();
        let last_index = inner_resampler.init_last_index();
        let needed_input_size = Self::calculate_input_size(
            chunk_size,
            resample_ratio,
            resample_ratio,
            last_index,
            interpolator_len,
            &fixed,
        );
        let needed_output_size = Self::calculate_output_size(
            chunk_size,
            resample_ratio,
            resample_ratio,
            last_index,
            interpolator_len,
            &fixed,
        );
        let buffer_len = Self::calculate_max_input_size(
            chunk_size,
            resample_ratio,
            max_resample_ratio_relative,
            interpolator_len,
            &fixed,
        )
        .saturating_add(2 * interpolator_len);

        Ok(Self {
            nbr_channels,
            chunk_size,
            max_chunk_size: chunk_size,
            needed_input_size,
            needed_output_size,
            last_index,
            current_buffer_fill: needed_input_size,
            resample_ratio,
            resample_ratio_original: resample_ratio,
            target_ratio: resample_ratio,
            max_relative_ratio: max_resample_ratio_relative,
            buffer: vec![vec![T::zero(); buffer_len]; nbr_channels],
            inner_resampler,
            channel_mask: vec![true; nbr_channels],
            fixed,
            sinc_cutoff: Some(cutoff),
            poly_starts: Vec::new(),
            poly_fracs: Vec::new(),
        })
    }

    pub fn cutoff(&self) -> Option<f32> {
        self.sinc_cutoff
    }

    #[inline(always)]
    fn avg_t_ratio(resample_ratio: f64, target_ratio: f64) -> f64 {
        0.5 * (1.0 / resample_ratio + 1.0 / target_ratio)
    }

    #[inline(always)]
    fn compute_t_ratio_increment(resample_ratio: f64, target_ratio: f64, nbr_frames: usize) -> f64 {
        (1.0 / target_ratio - 1.0 / resample_ratio) / nbr_frames as f64
    }

    fn calculate_input_size(
        chunk_size: usize,
        resample_ratio: f64,
        target_ratio: f64,
        last_index: f64,
        interpolator_len: usize,
        fixed: &FixedAsync,
    ) -> usize {
        match fixed {
            FixedAsync::Input => chunk_size,
            FixedAsync::Output => {
                let ramp_overshoot = 0.5 * (1.0 / target_ratio - 1.0 / resample_ratio);
                size_as_usize(
                    (last_index
                        + chunk_size as f64 * Self::avg_t_ratio(resample_ratio, target_ratio)
                        + ramp_overshoot
                        + interpolator_len as f64)
                        .ceil(),
                )
            }
        }
    }

    fn calculate_output_size(
        chunk_size: usize,
        resample_ratio: f64,
        target_ratio: f64,
        last_index: f64,
        interpolator_len: usize,
        fixed: &FixedAsync,
    ) -> usize {
        match fixed {
            FixedAsync::Output => chunk_size,
            FixedAsync::Input => {
                let space = chunk_size as f64 - (interpolator_len + 1) as f64 - last_index;
                let ramp_overshoot = 0.5 * (1.0 / target_ratio - 1.0 / resample_ratio);
                size_as_usize(
                    ((space - ramp_overshoot) / Self::avg_t_ratio(resample_ratio, target_ratio))
                        .floor(),
                )
            }
        }
    }

    fn calculate_max_input_size(
        chunk_size: usize,
        resample_ratio_original: f64,
        max_relative_ratio: f64,
        interpolator_len: usize,
        fixed: &FixedAsync,
    ) -> usize {
        let size = match fixed {
            FixedAsync::Input => chunk_size as f64,
            FixedAsync::Output => {
                (chunk_size as f64 / resample_ratio_original * max_relative_ratio).ceil()
                    + 2.0
                    + (interpolator_len / 2) as f64
            }
        };
        size_as_usize(size)
    }

    fn calculate_max_output_size(
        chunk_size: usize,
        resample_ratio_original: f64,
        max_relative_ratio: f64,
        fixed: &FixedAsync,
    ) -> usize {
        let size = match fixed {
            FixedAsync::Output => chunk_size as f64,
            FixedAsync::Input => {
                chunk_size as f64 * resample_ratio_original * max_relative_ratio + 10.0
            }
        };
        size_as_usize(size)
    }

    fn update_lengths(&mut self) {
        self.needed_input_size = Self::calculate_input_size(
            self.chunk_size,
            self.resample_ratio,
            self.target_ratio,
            self.last_index,
            self.inner_resampler.nbr_points(),
            &self.fixed,
        );
        self.needed_output_size = Self::calculate_output_size(
            self.chunk_size,
            self.resample_ratio,
            self.target_ratio,
            self.last_index,
            self.inner_resampler.nbr_points(),
            &self.fixed,
        );
    }
}

impl<T: Sample> Resampler<T> for Async<T> {
    fn process_into_buffer(
        &mut self,
        buffer_in: &InterleavedSlice<'_, T>,
        buffer_out: &mut InterleavedSliceMut<'_, T>,
        indexing: Option<&Indexing>,
    ) -> ResampleResult<(usize, usize)> {
        update_mask(&indexing, &mut self.channel_mask)?;
        let (input_offset, output_offset) = get_offsets(&indexing);
        let partial_input_len = get_partial_len(&indexing);
        let frames_to_read = match partial_input_len {
            Some(frames) => frames.min(self.needed_input_size),
            None => self.needed_input_size,
        };

        validate_buffers(
            buffer_in,
            buffer_out,
            self.nbr_channels,
            frames_to_read + input_offset,
            self.needed_output_size + output_offset,
        )?;

        let interpolator_len = self.inner_resampler.nbr_points();
        let t_ratio = 1.0 / self.resample_ratio;
        let t_ratio_increment = Self::compute_t_ratio_increment(
            self.resample_ratio,
            self.target_ratio,
            self.needed_output_size,
        );

        for buf in self.buffer.iter_mut() {
            buf.copy_within(
                self.current_buffer_fill..self.current_buffer_fill + 2 * interpolator_len,
                0,
            );
        }

        for (chan, active) in self.channel_mask.iter().enumerate() {
            if *active {
                let slice = &mut self.buffer[chan]
                    [2 * interpolator_len..2 * interpolator_len + frames_to_read];
                buffer_in.copy_from_channel_to_slice(chan, input_offset, slice);
                if frames_to_read < self.needed_input_size {
                    for v in self.buffer[chan][2 * interpolator_len + frames_to_read
                        ..2 * interpolator_len + self.needed_input_size]
                        .iter_mut()
                    {
                        *v = T::zero();
                    }
                }
            }
        }

        self.current_buffer_fill = self.needed_input_size;
        let idx = self.inner_resampler.process(
            self.last_index,
            self.needed_output_size,
            &self.channel_mask,
            t_ratio,
            t_ratio_increment,
            &self.buffer,
            buffer_out,
            output_offset,
            &mut self.poly_starts,
            &mut self.poly_fracs,
        );
        self.last_index = idx - self.needed_input_size as f64;
        self.resample_ratio = self.target_ratio;
        let input_size = self.needed_input_size;
        let output_size = self.needed_output_size;
        self.update_lengths();
        Ok((input_size, output_size))
    }

    fn output_frames_max(&self) -> usize {
        Self::calculate_max_output_size(
            self.max_chunk_size,
            self.resample_ratio_original,
            self.max_relative_ratio,
            &self.fixed,
        )
    }

    fn output_frames_next(&self) -> usize {
        self.needed_output_size
    }

    fn output_delay(&self) -> usize {
        (self.inner_resampler.nbr_points() as f64 * self.resample_ratio / 2.0) as usize
    }

    fn nbr_channels(&self) -> usize {
        self.nbr_channels
    }

    fn input_frames_max(&self) -> usize {
        Self::calculate_max_input_size(
            self.max_chunk_size,
            self.resample_ratio_original,
            self.max_relative_ratio,
            self.inner_resampler.nbr_points(),
            &self.fixed,
        )
    }

    fn input_frames_next(&self) -> usize {
        self.needed_input_size
    }

    fn resample_ratio(&self) -> f64 {
        self.resample_ratio
    }

    fn reset(&mut self) {
        self.buffer
            .iter_mut()
            .for_each(|ch| ch.iter_mut().for_each(|s| *s = T::zero()));
        self.channel_mask.iter_mut().for_each(|val| *val = true);
        self.last_index = self.inner_resampler.init_last_index();
        self.resample_ratio = self.resample_ratio_original;
        self.target_ratio = self.resample_ratio_original;
        self.chunk_size = self.max_chunk_size;
        self.update_lengths();
    }
}

// ============================================================================
// Self-contained pure-Rust Complex + Mixed-Radix / Bluestein Real FFT
// ============================================================================

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Complex<T> {
    pub re: T,
    pub im: T,
}

impl<T: Sample> Complex<T> {
    #[inline]
    pub fn new(re: T, im: T) -> Self {
        Self { re, im }
    }

    #[inline]
    pub fn zero() -> Self {
        Self {
            re: T::zero(),
            im: T::zero(),
        }
    }

    #[inline]
    pub fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }

    #[inline]
    pub fn mul(self, rhs: Self) -> Self {
        Self {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }
}

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

fn factor_smooth(mut n: usize) -> Option<Vec<usize>> {
    if n <= 1 {
        return Some(Vec::new());
    }
    let mut factors = Vec::new();
    for &r in &[4usize, 2, 3, 5, 7] {
        while n.is_multiple_of(r) {
            factors.push(r);
            n /= r;
        }
    }
    if n == 1 { Some(factors) } else { None }
}

struct StageTwiddles<T> {
    radix: usize,
    m: usize,
    /// Flat `[k * (radix - 1) + (p - 1)]` for `k in 0..m`, `p in 1..radix`.
    tw: Vec<Complex<T>>,
}

struct BluesteinPlan<T: Sample> {
    n: usize,
    fft_len: usize,
    chirp: Vec<Complex<T>>,
    chirp_fft: Vec<Complex<T>>,
    inner_fwd: ComplexFft<T>,
    inner_inv: ComplexFft<T>,
    buf_a: Vec<Complex<T>>,
    buf_b: Vec<Complex<T>>,
    scratch: Vec<Complex<T>>,
}

enum ComplexFftKind<T: Sample> {
    Trivial,
    MixedRadix {
        stages: Vec<StageTwiddles<T>>,
        /// Precomputed small-prime DFT root constants (for radices 3, 5, 7).
        c3: (T, T),
        c5: (T, T, T, T),
        c7: (T, T, T, T, T, T),
        /// Flattened SoA stage metadata for split-complex mixed-radix execution.
        stage_radices: Vec<usize>,
        stage_ms: Vec<usize>,
        stage_tw_offs: Vec<usize>,
        stage_tw_re: Vec<T>,
        stage_tw_im: Vec<T>,
        c_consts: [T; 12],
    },
    Bluestein(Box<BluesteinPlan<T>>),
}

/// Self-contained complex FFT supporting arbitrary sizes (exact unnormalized DFT).
pub struct ComplexFft<T: Sample> {
    len: usize,
    inverse: bool,
    kind: ComplexFftKind<T>,
}

impl<T: Sample> ComplexFft<T> {
    pub fn new(len: usize, inverse: bool) -> Self {
        let sign = if inverse { 1.0 } else { -1.0 };
        let pi = std::f64::consts::PI;

        if len <= 1 {
            return Self {
                len,
                inverse,
                kind: ComplexFftKind::Trivial,
            };
        }

        if let Some(factors) = factor_smooth(len) {
            let mut stages = Vec::with_capacity(factors.len());
            let mut stage_radices = Vec::with_capacity(factors.len());
            let mut stage_ms = Vec::with_capacity(factors.len());
            let mut stage_tw_offs = Vec::with_capacity(factors.len());
            let mut stage_tw_re = Vec::new();
            let mut stage_tw_im = Vec::new();
            let mut m = 1usize;
            for r in factors {
                let mut tw = Vec::with_capacity(m * (r - 1));
                let denom = (r * m) as f64;
                for k in 0..m {
                    for p in 1..r {
                        let angle = sign * 2.0 * pi * (p * k) as f64 / denom;
                        tw.push(Complex::new(T::coerce(angle.cos()), T::coerce(angle.sin())));
                    }
                }
                let tw_off = stage_tw_re.len();
                stage_radices.push(r);
                stage_ms.push(m);
                stage_tw_offs.push(tw_off);
                for p in 1..r {
                    for k in 0..m {
                        let angle = sign * 2.0 * pi * (p * k) as f64 / denom;
                        stage_tw_re.push(T::coerce(angle.cos()));
                        stage_tw_im.push(T::coerce(angle.sin()));
                    }
                }
                stages.push(StageTwiddles { radix: r, m, tw });
                m *= r;
            }
            let w = |k: usize, r: usize| -> (T, T) {
                let a = sign * 2.0 * pi * (k as f64) / (r as f64);
                (T::coerce(a.cos()), T::coerce(a.sin()))
            };
            let (c3_re, c3_im) = w(1, 3);
            let (c5_1r, c5_1i) = w(1, 5);
            let (c5_2r, c5_2i) = w(2, 5);
            let (c7_1r, c7_1i) = w(1, 7);
            let (c7_2r, c7_2i) = w(2, 7);
            let (c7_3r, c7_3i) = w(3, 7);
            let c_consts = [
                c3_re, c3_im, c5_1r, c5_1i, c5_2r, c5_2i, c7_1r, c7_1i, c7_2r, c7_2i, c7_3r, c7_3i,
            ];
            return Self {
                len,
                inverse,
                kind: ComplexFftKind::MixedRadix {
                    stages,
                    c3: (c3_re, c3_im),
                    c5: (c5_1r, c5_1i, c5_2r, c5_2i),
                    c7: (c7_1r, c7_1i, c7_2r, c7_2i, c7_3r, c7_3i),
                    stage_radices,
                    stage_ms,
                    stage_tw_offs,
                    stage_tw_re,
                    stage_tw_im,
                    c_consts,
                },
            };
        }

        // Bluestein chirp-z fallback for sizes with prime factors > 7.
        let min_len = 2 * len - 1;
        let fft_len = min_len.next_power_of_two();
        let mut chirp = Vec::with_capacity(len);
        for k in 0..len {
            let kk = ((k as u64) * (k as u64)) % ((2 * len) as u64);
            let angle = sign * pi * (kk as f64) / (len as f64);
            chirp.push(Complex::new(T::coerce(angle.cos()), T::coerce(angle.sin())));
        }
        let mut kernel = vec![Complex::zero(); fft_len];
        kernel[0] = chirp[0].conj();
        for k in 1..len {
            let c = chirp[k].conj();
            kernel[k] = c;
            kernel[fft_len - k] = c;
        }
        let mut inner_fwd = ComplexFft::new(fft_len, false);
        let inner_inv = ComplexFft::new(fft_len, true);
        let mut chirp_fft = vec![Complex::zero(); fft_len];
        let mut tmp = vec![Complex::zero(); fft_len];
        chirp_fft.copy_from_slice(&kernel);
        inner_fwd.process_inplace(&mut chirp_fft, &mut tmp);

        Self {
            len,
            inverse,
            kind: ComplexFftKind::Bluestein(Box::new(BluesteinPlan {
                n: len,
                fft_len,
                chirp,
                chirp_fft,
                inner_fwd,
                inner_inv,
                buf_a: vec![Complex::zero(); fft_len],
                buf_b: vec![Complex::zero(); fft_len],
                scratch: tmp,
            })),
        }
    }

    pub fn process_inplace(&mut self, data: &mut [Complex<T>], scratch: &mut [Complex<T>]) {
        self.process_with_scratch(data, scratch);
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl<T: Sample> ComplexFft<T> {
    fn process_immutable_inplace(&self, data: &mut [Complex<T>], scratch: &mut [Complex<T>]) {
        let n = self.len;
        if n <= 1 {
            return;
        }
        let ComplexFftKind::MixedRadix {
            stages, c3, c5, c7, ..
        } = &self.kind
        else {
            unreachable!("Bluestein requires mutable plan");
        };
        let inv_sign = self.inverse;
        let mut cur_in_data = true;
        for st in stages {
            let r = st.radix;
            let m = st.m;
            let q = n / (r * m);
            let qm = q * m;
            let (src, dst): (&[Complex<T>], &mut [Complex<T>]) = if cur_in_data {
                (&data[..n], &mut scratch[..n])
            } else {
                (&scratch[..n], &mut data[..n])
            };
            match r {
                2 => {
                    for k in 0..m {
                        let tw = if k == 0 {
                            Complex::new(T::one(), T::zero())
                        } else {
                            st.tw[k]
                        };
                        for t in 0..q {
                            let i0 = t * m + k;
                            let a = src[i0];
                            let b = if k == 0 {
                                src[i0 + qm]
                            } else {
                                src[i0 + qm].mul(tw)
                            };
                            let o0 = t * (2 * m) + k;
                            dst[o0] = Complex::new(a.re + b.re, a.im + b.im);
                            dst[o0 + m] = Complex::new(a.re - b.re, a.im - b.im);
                        }
                    }
                }
                4 => {
                    let s4 = if inv_sign { T::one() } else { -T::one() };
                    for k in 0..m {
                        let (tw1, tw2, tw3) = if k == 0 {
                            let one = Complex::new(T::one(), T::zero());
                            (one, one, one)
                        } else {
                            let base = k * 3;
                            (st.tw[base], st.tw[base + 1], st.tw[base + 2])
                        };
                        for t in 0..q {
                            let i0 = t * m + k;
                            let x0 = src[i0];
                            let (x1, x2, x3) = if k == 0 {
                                (src[i0 + qm], src[i0 + 2 * qm], src[i0 + 3 * qm])
                            } else {
                                (
                                    src[i0 + qm].mul(tw1),
                                    src[i0 + 2 * qm].mul(tw2),
                                    src[i0 + 3 * qm].mul(tw3),
                                )
                            };
                            let t0 = Complex::new(x0.re + x2.re, x0.im + x2.im);
                            let t1 = Complex::new(x0.re - x2.re, x0.im - x2.im);
                            let t2 = Complex::new(x1.re + x3.re, x1.im + x3.im);
                            let t3 = Complex::new(x1.re - x3.re, x1.im - x3.im);
                            let o0 = t * (4 * m) + k;
                            dst[o0] = Complex::new(t0.re + t2.re, t0.im + t2.im);
                            dst[o0 + m] = Complex::new(t1.re - s4 * t3.im, t1.im + s4 * t3.re);
                            dst[o0 + 2 * m] = Complex::new(t0.re - t2.re, t0.im - t2.im);
                            dst[o0 + 3 * m] = Complex::new(t1.re + s4 * t3.im, t1.im - s4 * t3.re);
                        }
                    }
                }
                3 => {
                    let (cr, ci) = *c3;
                    for k in 0..m {
                        let base = k * 2;
                        let (tw1, tw2) = if k == 0 {
                            let one = Complex::new(T::one(), T::zero());
                            (one, one)
                        } else {
                            (st.tw[base], st.tw[base + 1])
                        };
                        for t in 0..q {
                            let i0 = t * m + k;
                            let x0 = src[i0];
                            let (x1, x2) = if k == 0 {
                                (src[i0 + qm], src[i0 + 2 * qm])
                            } else {
                                (src[i0 + qm].mul(tw1), src[i0 + 2 * qm].mul(tw2))
                            };
                            let sum_r = x1.re + x2.re;
                            let sum_i = x1.im + x2.im;
                            let dif_r = x1.re - x2.re;
                            let dif_i = x1.im - x2.im;
                            let m_r = x0.re + cr * sum_r;
                            let m_i = x0.im + cr * sum_i;
                            let s_r = -ci * dif_i;
                            let s_i = ci * dif_r;
                            let o0 = t * (3 * m) + k;
                            dst[o0] = Complex::new(x0.re + sum_r, x0.im + sum_i);
                            dst[o0 + m] = Complex::new(m_r + s_r, m_i + s_i);
                            dst[o0 + 2 * m] = Complex::new(m_r - s_r, m_i - s_i);
                        }
                    }
                }
                5 => {
                    let (c1r, c1i, c2r, c2i) = *c5;
                    for k in 0..m {
                        let base = k * 4;
                        let (tw1, tw2, tw3, tw4) = if k == 0 {
                            let one = Complex::new(T::one(), T::zero());
                            (one, one, one, one)
                        } else {
                            (
                                st.tw[base],
                                st.tw[base + 1],
                                st.tw[base + 2],
                                st.tw[base + 3],
                            )
                        };
                        for t in 0..q {
                            let i0 = t * m + k;
                            let x0 = src[i0];
                            let (x1, x2, x3, x4) = if k == 0 {
                                (
                                    src[i0 + qm],
                                    src[i0 + 2 * qm],
                                    src[i0 + 3 * qm],
                                    src[i0 + 4 * qm],
                                )
                            } else {
                                (
                                    src[i0 + qm].mul(tw1),
                                    src[i0 + 2 * qm].mul(tw2),
                                    src[i0 + 3 * qm].mul(tw3),
                                    src[i0 + 4 * qm].mul(tw4),
                                )
                            };
                            let s1r = x1.re + x4.re;
                            let s1i = x1.im + x4.im;
                            let d1r = x1.re - x4.re;
                            let d1i = x1.im - x4.im;
                            let s2r = x2.re + x3.re;
                            let s2i = x2.im + x3.im;
                            let d2r = x2.re - x3.re;
                            let d2i = x2.im - x3.im;

                            let m1r = x0.re + c1r * s1r + c2r * s2r;
                            let m1i = x0.im + c1r * s1i + c2r * s2i;
                            let m2r = x0.re + c2r * s1r + c1r * s2r;
                            let m2i = x0.im + c2r * s1i + c1r * s2i;

                            let i1r = -(c1i * d1i + c2i * d2i);
                            let i1i = c1i * d1r + c2i * d2r;
                            let i2r = -(c2i * d1i - c1i * d2i);
                            let i2i = c2i * d1r - c1i * d2r;

                            let o0 = t * (5 * m) + k;
                            dst[o0] = Complex::new(x0.re + s1r + s2r, x0.im + s1i + s2i);
                            dst[o0 + m] = Complex::new(m1r + i1r, m1i + i1i);
                            dst[o0 + 2 * m] = Complex::new(m2r + i2r, m2i + i2i);
                            dst[o0 + 3 * m] = Complex::new(m2r - i2r, m2i - i2i);
                            dst[o0 + 4 * m] = Complex::new(m1r - i1r, m1i - i1i);
                        }
                    }
                }
                7 => {
                    let (c1r, c1i, c2r, c2i, c3r, c3i) = *c7;
                    for k in 0..m {
                        let base = k * 6;
                        let (tw1, tw2, tw3, tw4, tw5, tw6) = if k == 0 {
                            let one = Complex::new(T::one(), T::zero());
                            (one, one, one, one, one, one)
                        } else {
                            (
                                st.tw[base],
                                st.tw[base + 1],
                                st.tw[base + 2],
                                st.tw[base + 3],
                                st.tw[base + 4],
                                st.tw[base + 5],
                            )
                        };
                        for t in 0..q {
                            let i0 = t * m + k;
                            let x0 = src[i0];
                            let (x1, x2, x3, x4, x5, x6) = if k == 0 {
                                (
                                    src[i0 + qm],
                                    src[i0 + 2 * qm],
                                    src[i0 + 3 * qm],
                                    src[i0 + 4 * qm],
                                    src[i0 + 5 * qm],
                                    src[i0 + 6 * qm],
                                )
                            } else {
                                (
                                    src[i0 + qm].mul(tw1),
                                    src[i0 + 2 * qm].mul(tw2),
                                    src[i0 + 3 * qm].mul(tw3),
                                    src[i0 + 4 * qm].mul(tw4),
                                    src[i0 + 5 * qm].mul(tw5),
                                    src[i0 + 6 * qm].mul(tw6),
                                )
                            };
                            let s1r = x1.re + x6.re;
                            let s1i = x1.im + x6.im;
                            let d1r = x1.re - x6.re;
                            let d1i = x1.im - x6.im;
                            let s2r = x2.re + x5.re;
                            let s2i = x2.im + x5.im;
                            let d2r = x2.re - x5.re;
                            let d2i = x2.im - x5.im;
                            let s3r = x3.re + x4.re;
                            let s3i = x3.im + x4.im;
                            let d3r = x3.re - x4.re;
                            let d3i = x3.im - x4.im;

                            let m1r = x0.re + c1r * s1r + c2r * s2r + c3r * s3r;
                            let m1i = x0.im + c1r * s1i + c2r * s2i + c3r * s3i;
                            let m2r = x0.re + c2r * s1r + c3r * s2r + c1r * s3r;
                            let m2i = x0.im + c2r * s1i + c3r * s2i + c1r * s3i;
                            let m3r = x0.re + c3r * s1r + c1r * s2r + c2r * s3r;
                            let m3i = x0.im + c3r * s1i + c1r * s2i + c2r * s3i;

                            let i1r = -(c1i * d1i + c2i * d2i + c3i * d3i);
                            let i1i = c1i * d1r + c2i * d2r + c3i * d3r;
                            let i2r = -(c2i * d1i - c3i * d2i - c1i * d3i);
                            let i2i = c2i * d1r - c3i * d2r - c1i * d3r;
                            let i3r = -(c3i * d1i - c1i * d2i + c2i * d3i);
                            let i3i = c3i * d1r - c1i * d2r + c2i * d3r;

                            let o0 = t * (7 * m) + k;
                            dst[o0] =
                                Complex::new(x0.re + s1r + s2r + s3r, x0.im + s1i + s2i + s3i);
                            dst[o0 + m] = Complex::new(m1r + i1r, m1i + i1i);
                            dst[o0 + 2 * m] = Complex::new(m2r + i2r, m2i + i2i);
                            dst[o0 + 3 * m] = Complex::new(m3r + i3r, m3i + i3i);
                            dst[o0 + 4 * m] = Complex::new(m3r - i3r, m3i - i3i);
                            dst[o0 + 5 * m] = Complex::new(m2r - i2r, m2i - i2i);
                            dst[o0 + 6 * m] = Complex::new(m1r - i1r, m1i - i1i);
                        }
                    }
                }
                _ => unreachable!("unsupported radix"),
            }
            cur_in_data = !cur_in_data;
        }
        if !cur_in_data {
            data[..n].copy_from_slice(&scratch[..n]);
        }
    }

    pub fn process_with_scratch(&mut self, data: &mut [Complex<T>], scratch: &mut [Complex<T>]) {
        match &mut self.kind {
            ComplexFftKind::Trivial => {}
            ComplexFftKind::MixedRadix { .. } => self.process_immutable_inplace(data, scratch),
            ComplexFftKind::Bluestein(plan) => {
                let n = plan.n;
                let fft_len = plan.fft_len;
                for k in 0..n {
                    plan.buf_a[k] = data[k].mul(plan.chirp[k]);
                }
                for v in plan.buf_a[n..fft_len].iter_mut() {
                    *v = Complex::zero();
                }
                plan.inner_fwd
                    .process_immutable_inplace(&mut plan.buf_a, &mut plan.scratch);
                for k in 0..fft_len {
                    plan.buf_b[k] = plan.buf_a[k].mul(plan.chirp_fft[k]);
                }
                plan.inner_inv
                    .process_immutable_inplace(&mut plan.buf_b, &mut plan.scratch);
                let inv_fft_len = T::coerce(1.0 / fft_len as f64);
                for k in 0..n {
                    let y = plan.buf_b[k].mul(plan.chirp[k]);
                    data[k] = Complex::new(y.re * inv_fft_len, y.im * inv_fft_len);
                }
            }
        }
    }
}

/// Real-to-complex and complex-to-real FFT for even lengths via half-size complex FFT.
pub struct RealFft<T: Sample> {
    len: usize,
    inverse: bool,
    half_fft: ComplexFft<T>,
    twiddles: Vec<Complex<T>>,
    work: Vec<Complex<T>>,
    scratch: Vec<Complex<T>>,
    tw_re: Vec<T>,
    tw_im: Vec<T>,
    work_re: Vec<T>,
    work_im: Vec<T>,
    scratch_re: Vec<T>,
    scratch_im: Vec<T>,
}

impl<T: Sample> RealFft<T> {
    pub fn new_forward(len: usize) -> Self {
        assert!(len.is_multiple_of(2) && len >= 2);
        let half = len / 2;
        let pi = std::f64::consts::PI;
        let twiddles: Vec<Complex<T>> = (0..half)
            .map(|k| {
                let angle = -2.0 * pi * (k as f64) / (len as f64);
                Complex::new(T::coerce(angle.cos()), T::coerce(angle.sin()))
            })
            .collect();
        let tw_re: Vec<T> = twiddles.iter().map(|c| c.re).collect();
        let tw_im: Vec<T> = twiddles.iter().map(|c| c.im).collect();
        Self {
            len,
            inverse: false,
            half_fft: ComplexFft::new(half, false),
            twiddles,
            work: vec![Complex::zero(); half],
            scratch: vec![Complex::zero(); half],
            tw_re,
            tw_im,
            work_re: vec![T::zero(); half],
            work_im: vec![T::zero(); half],
            scratch_re: vec![T::zero(); half],
            scratch_im: vec![T::zero(); half],
        }
    }

    pub fn new_inverse(len: usize) -> Self {
        assert!(len.is_multiple_of(2) && len >= 2);
        let half = len / 2;
        let pi = std::f64::consts::PI;
        let twiddles: Vec<Complex<T>> = (0..half)
            .map(|k| {
                let angle = 2.0 * pi * (k as f64) / (len as f64);
                Complex::new(T::coerce(angle.cos()), T::coerce(angle.sin()))
            })
            .collect();
        let tw_re: Vec<T> = twiddles.iter().map(|c| c.re).collect();
        let tw_im: Vec<T> = twiddles.iter().map(|c| c.im).collect();
        Self {
            len,
            inverse: true,
            half_fft: ComplexFft::new(half, true),
            twiddles,
            work: vec![Complex::zero(); half],
            scratch: vec![Complex::zero(); half],
            tw_re,
            tw_im,
            work_re: vec![T::zero(); half],
            work_im: vec![T::zero(); half],
            scratch_re: vec![T::zero(); half],
            scratch_im: vec![T::zero(); half],
        }
    }

    /// Forward unnormalized real-to-complex FFT (`input.len() == len`, `output.len() == len/2 + 1`).
    pub fn process_forward(&mut self, input: &[T], output: &mut [Complex<T>]) {
        debug_assert!(!self.inverse);
        let half = self.len / 2;
        debug_assert_eq!(input.len(), self.len);
        debug_assert_eq!(output.len(), half + 1);
        for m in 0..half {
            self.work[m] = Complex::new(input[2 * m], input[2 * m + 1]);
        }
        self.half_fft
            .process_with_scratch(&mut self.work, &mut self.scratch);

        let z0 = self.work[0];
        output[0] = Complex::new(z0.re + z0.im, T::zero());
        output[half] = Complex::new(z0.re - z0.im, T::zero());
        let h = T::coerce(0.5);
        for k in 1..half {
            let zk = self.work[k];
            let zn = self.work[half - k].conj();
            let even = Complex::new(h * (zk.re + zn.re), h * (zk.im + zn.im));
            let diff = Complex::new(zk.re - zn.re, zk.im - zn.im);
            // -0.5i * (zk - conj(z_{M-k})) = 0.5 * (diff.im, -diff.re)
            let odd = Complex::new(h * diff.im, -h * diff.re);
            let tw_odd = odd.mul(self.twiddles[k]);
            output[k] = Complex::new(even.re + tw_odd.re, even.im + tw_odd.im);
        }
    }

    /// Inverse unnormalized complex-to-real FFT (`input.len() == len/2 + 1`, `output.len() == len`).
    pub fn process_inverse(&mut self, input: &[Complex<T>], output: &mut [T]) {
        debug_assert!(self.inverse);
        let half = self.len / 2;
        debug_assert_eq!(input.len(), half + 1);
        debug_assert_eq!(output.len(), self.len);
        self.work[0] = Complex::new(input[0].re + input[half].re, input[0].re - input[half].re);
        for k in 1..half {
            let xk = input[k];
            let xn = input[half - k].conj();
            let even = Complex::new(xk.re + xn.re, xk.im + xn.im);
            let diff = Complex::new(xk.re - xn.re, xk.im - xn.im);
            // i * tw_inv * diff
            let td = diff.mul(self.twiddles[k]);
            let odd = Complex::new(-td.im, td.re);
            self.work[k] = Complex::new(even.re + odd.re, even.im + odd.im);
        }
        self.half_fft
            .process_with_scratch(&mut self.work, &mut self.scratch);
        for m in 0..half {
            let z = self.work[m];
            output[2 * m] = z.re;
            output[2 * m + 1] = z.im;
        }
    }
}

// ============================================================================
// Synchronous FFT Resampler (Fft<T>)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FixedSync {
    Input,
    Output,
    Both,
}

struct FftResampler<T: Sample> {
    fft_size_in: usize,
    fft_size_out: usize,
    cutoff: f32,
    filter_f: Vec<Complex<T>>,
    filter_re: Vec<T>,
    filter_im: Vec<T>,
    fft: RealFft<T>,
    ifft: RealFft<T>,
    input_buf: Vec<T>,
    input_f: Vec<Complex<T>>,
    input_f_re: Vec<T>,
    input_f_im: Vec<T>,
    output_f: Vec<Complex<T>>,
    output_f_re: Vec<T>,
    output_f_im: Vec<T>,
    output_buf: Vec<T>,
}

impl<T: Sample> FftResampler<T> {
    fn new(fft_size_in: usize, fft_size_out: usize, window: WindowFunction) -> Self {
        let cutoff = if fft_size_in > fft_size_out {
            calculate_cutoff::<f32>(fft_size_out, window) * fft_size_out as f32 / fft_size_in as f32
        } else {
            calculate_cutoff::<f32>(fft_size_in, window)
        };
        let sinc = make_sincs::<T>(fft_size_in, 1, cutoff, window);
        let mut filter_t = vec![T::zero(); 2 * fft_size_in];
        let mut filter_f = vec![Complex::zero(); fft_size_in + 1];
        let scale = T::coerce(2 * fft_size_in);
        for (n, f) in filter_t.iter_mut().enumerate().take(fft_size_in) {
            *f = sinc[0][n] / scale;
        }
        let mut fft = RealFft::new_forward(2 * fft_size_in);
        let ifft = RealFft::new_inverse(2 * fft_size_out);
        fft.process_forward(&filter_t, &mut filter_f);
        let filter_re: Vec<T> = filter_f.iter().map(|c| c.re).collect();
        let filter_im: Vec<T> = filter_f.iter().map(|c| c.im).collect();

        Self {
            fft_size_in,
            fft_size_out,
            cutoff,
            filter_f,
            filter_re,
            filter_im,
            fft,
            ifft,
            input_buf: vec![T::zero(); 2 * fft_size_in],
            input_f: vec![Complex::zero(); fft_size_in + 1],
            input_f_re: vec![T::zero(); fft_size_in + 1],
            input_f_im: vec![T::zero(); fft_size_in + 1],
            output_f: vec![Complex::zero(); fft_size_out + 1],
            output_f_re: vec![T::zero(); fft_size_out + 1],
            output_f_im: vec![T::zero(); fft_size_out + 1],
            output_buf: vec![T::zero(); 2 * fft_size_out],
        }
    }

    fn resample_unit(&mut self, wave_in: &[T], wave_out: &mut [T], overlap: &mut [T]) {
        let n_in = self.fft_size_in;
        let n_out = self.fft_size_out;
        #[cfg(feature = "rattle")]
        {
            let mode = crate::rattle_bridge::current_mode();
            if mode != crate::rattle_bridge::RattleMode::Rust
                && let (
                    ComplexFftKind::MixedRadix {
                        stage_radices: f_rad,
                        stage_ms: f_ms,
                        stage_tw_offs: f_offs,
                        stage_tw_re: f_tw_re,
                        stage_tw_im: f_tw_im,
                        c_consts: f_c,
                        ..
                    },
                    ComplexFftKind::MixedRadix {
                        stage_radices: i_rad,
                        stage_ms: i_ms,
                        stage_tw_offs: i_offs,
                        stage_tw_re: i_tw_re,
                        stage_tw_im: i_tw_im,
                        c_consts: i_c,
                        ..
                    },
                ) = (&self.fft.half_fft.kind, &self.ifft.half_fft.kind)
            {
                let pairs = n_in / 2;
                for m in 0..pairs {
                    self.fft.work_re[m] = wave_in[2 * m];
                    self.fft.work_im[m] = wave_in[2 * m + 1];
                }
                let mut m0 = pairs;
                if n_in % 2 == 1 {
                    self.fft.work_re[m0] = wave_in[n_in - 1];
                    self.fft.work_im[m0] = T::zero();
                    m0 += 1;
                }
                self.fft.work_re[m0..n_in].fill(T::zero());
                self.fft.work_im[m0..n_in].fill(T::zero());

                T::rattle_cfft_mixed_radix(
                    mode,
                    n_in,
                    0,
                    f_rad,
                    f_ms,
                    f_offs,
                    f_tw_re,
                    f_tw_im,
                    f_c,
                    &mut self.fft.work_re,
                    &mut self.fft.work_im,
                    &mut self.fft.scratch_re,
                    &mut self.fft.scratch_im,
                );
                T::rattle_real_fft_fwd_unpack(
                    mode,
                    &self.fft.work_re,
                    &self.fft.work_im,
                    &self.fft.tw_re,
                    &self.fft.tw_im,
                    &mut self.input_f_re,
                    &mut self.input_f_im,
                    n_in,
                );
                let new_len = if n_in < n_out { n_in + 1 } else { n_out };
                T::rattle_fft_spec_mul(
                    mode,
                    &self.input_f_re,
                    &self.input_f_im,
                    &self.filter_re,
                    &self.filter_im,
                    &mut self.output_f_re,
                    &mut self.output_f_im,
                    new_len,
                );
                T::rattle_real_fft_inv_pack(
                    mode,
                    &self.output_f_re,
                    &self.output_f_im,
                    &self.ifft.tw_re,
                    &self.ifft.tw_im,
                    &mut self.ifft.work_re,
                    &mut self.ifft.work_im,
                    n_out,
                );
                T::rattle_cfft_mixed_radix(
                    mode,
                    n_out,
                    1,
                    i_rad,
                    i_ms,
                    i_offs,
                    i_tw_re,
                    i_tw_im,
                    i_c,
                    &mut self.ifft.work_re,
                    &mut self.ifft.work_im,
                    &mut self.ifft.scratch_re,
                    &mut self.ifft.scratch_im,
                );
                for m in 0..n_out {
                    self.output_buf[2 * m] = self.ifft.work_re[m];
                    self.output_buf[2 * m + 1] = self.ifft.work_im[m];
                }
                T::rattle_fft_ola(mode, &self.output_buf, overlap, wave_out, n_out);
                return;
            }
        }
        self.input_buf[..n_in].copy_from_slice(&wave_in[..n_in]);
        self.input_buf[n_in..2 * n_in].fill(T::zero());

        self.fft.process_forward(&self.input_buf, &mut self.input_f);

        let new_len = if n_in < n_out { n_in + 1 } else { n_out };
        for k in 0..new_len {
            self.output_f[k] = self.input_f[k].mul(self.filter_f[k]);
        }
        self.output_f[new_len..].fill(Complex::zero());

        self.ifft
            .process_inverse(&self.output_f, &mut self.output_buf);
        for n in 0..n_out {
            let v = self.output_buf[n] + overlap[n];
            wave_out[n] = if v == T::zero() { T::zero() } else { v };
        }
        overlap.copy_from_slice(&self.output_buf[n_out..]);
    }
}

pub struct Fft<T: Sample> {
    nbr_channels: usize,
    chunk_size_in: usize,
    chunk_size_out: usize,
    fft_size_in: usize,
    fft_size_out: usize,
    overlaps: Vec<Vec<T>>,
    input_scratch: Vec<Vec<T>>,
    output_scratch: Vec<Vec<T>>,
    channel_mask: Vec<bool>,
    saved_frames: usize,
    resampler: FftResampler<T>,
    fixed: FixedSync,
}

impl<T: Sample> Fft<T> {
    pub fn new(
        sample_rate_input: usize,
        sample_rate_output: usize,
        chunk_size: usize,
        nbr_channels: usize,
        fixed: FixedSync,
    ) -> Result<Self, ResamplerConstructionError> {
        let sub_chunks = (chunk_size / 256).max(1);
        Self::new_custom(
            sample_rate_input,
            sample_rate_output,
            chunk_size,
            sub_chunks,
            nbr_channels,
            WindowFunction::BlackmanHarris2,
            fixed,
        )
    }

    pub fn new_custom(
        sample_rate_input: usize,
        sample_rate_output: usize,
        chunk_size: usize,
        sub_chunks: usize,
        nbr_channels: usize,
        window: WindowFunction,
        fixed: FixedSync,
    ) -> Result<Self, ResamplerConstructionError> {
        if sample_rate_input == 0 || sample_rate_output == 0 {
            return Err(ResamplerConstructionError::InvalidSampleRate {
                input: sample_rate_input,
                output: sample_rate_output,
            });
        }
        if chunk_size == 0 {
            return Err(ResamplerConstructionError::InvalidChunkSize(chunk_size));
        }

        let sub_chunks = sub_chunks.max(1);
        let g = gcd(sample_rate_input, sample_rate_output);
        let fft_chunks = match fixed {
            FixedSync::Input => {
                let min_chunk_in = sample_rate_input / g;
                let wanted_subsize = chunk_size / sub_chunks;
                wanted_subsize.div_ceil(min_chunk_in)
            }
            FixedSync::Output => {
                let min_chunk_out = sample_rate_output / g;
                let wanted_subsize = chunk_size / sub_chunks;
                wanted_subsize.div_ceil(min_chunk_out)
            }
            FixedSync::Both => {
                let min_chunk_in = sample_rate_input / g;
                chunk_size.div_ceil(min_chunk_in)
            }
        }
        .max(1);

        let fft_size_out = fft_chunks * sample_rate_output / g;
        let fft_size_in = fft_chunks * sample_rate_input / g;
        let resampler = FftResampler::<T>::new(fft_size_in, fft_size_out, window);
        let overlaps = vec![vec![T::zero(); fft_size_out]; nbr_channels];
        let saved_frames = 0;
        let (chunk_size_in, chunk_size_out) =
            Self::calc_chunk_sizes(fft_size_in, fft_size_out, chunk_size, saved_frames, &fixed);
        let needed_input_buffer_size = Self::calc_input_frames_max(
            &fixed,
            chunk_size_in,
            chunk_size_out,
            fft_size_in,
            fft_size_out,
        ) + fft_size_in;
        let needed_output_buffer_size = Self::calc_output_frames_max(
            &fixed,
            chunk_size_in,
            chunk_size_out,
            fft_size_in,
            fft_size_out,
        ) + fft_size_out;

        Ok(Self {
            nbr_channels,
            chunk_size_in,
            chunk_size_out,
            fft_size_in,
            fft_size_out,
            overlaps,
            input_scratch: vec![vec![T::zero(); needed_input_buffer_size]; nbr_channels],
            output_scratch: vec![vec![T::zero(); needed_output_buffer_size]; nbr_channels],
            channel_mask: vec![true; nbr_channels],
            saved_frames,
            resampler,
            fixed,
        })
    }

    pub fn fft_size_in(&self) -> usize {
        self.fft_size_in
    }

    pub fn fft_size_out(&self) -> usize {
        self.fft_size_out
    }

    pub fn cutoff(&self) -> f32 {
        self.resampler.cutoff
    }

    fn calc_chunk_sizes(
        fft_size_in: usize,
        fft_size_out: usize,
        chunk_size: usize,
        saved_frames: usize,
        fixed: &FixedSync,
    ) -> (usize, usize) {
        match fixed {
            FixedSync::Input => {
                let subchunks_available = (chunk_size + saved_frames) / fft_size_in;
                (chunk_size, subchunks_available * fft_size_out)
            }
            FixedSync::Output => {
                let subchunks_needed = chunk_size
                    .saturating_sub(saved_frames)
                    .div_ceil(fft_size_out);
                (subchunks_needed * fft_size_in, chunk_size)
            }
            FixedSync::Both => {
                let subchunks_needed = chunk_size.div_ceil(fft_size_in);
                (
                    subchunks_needed * fft_size_in,
                    subchunks_needed * fft_size_out,
                )
            }
        }
    }

    fn update_chunk_sizes(&mut self) {
        match self.fixed {
            FixedSync::Input => {
                (self.chunk_size_in, self.chunk_size_out) = Self::calc_chunk_sizes(
                    self.fft_size_in,
                    self.fft_size_out,
                    self.chunk_size_in,
                    self.saved_frames,
                    &self.fixed,
                );
            }
            FixedSync::Output => {
                (self.chunk_size_in, self.chunk_size_out) = Self::calc_chunk_sizes(
                    self.fft_size_in,
                    self.fft_size_out,
                    self.chunk_size_out,
                    self.saved_frames,
                    &self.fixed,
                );
            }
            FixedSync::Both => {}
        }
    }

    fn calc_input_frames_max(
        fixed: &FixedSync,
        chunk_size_in: usize,
        chunk_size_out: usize,
        fft_size_in: usize,
        fft_size_out: usize,
    ) -> usize {
        match fixed {
            FixedSync::Both | FixedSync::Input => chunk_size_in,
            FixedSync::Output => chunk_size_out.div_ceil(fft_size_out) * fft_size_in,
        }
    }

    fn calc_output_frames_max(
        fixed: &FixedSync,
        chunk_size_in: usize,
        chunk_size_out: usize,
        fft_size_in: usize,
        fft_size_out: usize,
    ) -> usize {
        match fixed {
            FixedSync::Both | FixedSync::Output => chunk_size_out,
            FixedSync::Input => {
                let max_stored_frames = fft_size_in - 1;
                let max_available_frames = max_stored_frames + chunk_size_in;
                (max_available_frames / fft_size_in) * fft_size_out
            }
        }
    }
}

impl<T: Sample> Resampler<T> for Fft<T> {
    fn process_into_buffer(
        &mut self,
        buffer_in: &InterleavedSlice<'_, T>,
        buffer_out: &mut InterleavedSliceMut<'_, T>,
        indexing: Option<&Indexing>,
    ) -> ResampleResult<(usize, usize)> {
        update_mask(&indexing, &mut self.channel_mask)?;
        let (input_offset, output_offset) = get_offsets(&indexing);
        let partial_input_len = get_partial_len(&indexing);
        let frames_to_read = match partial_input_len {
            Some(frames) => frames.min(self.chunk_size_in),
            None => self.chunk_size_in,
        };

        validate_buffers(
            buffer_in,
            buffer_out,
            self.nbr_channels,
            frames_to_read + input_offset,
            self.chunk_size_out + output_offset,
        )?;

        let (subchunks_to_process, output_scratch_offset) = match self.fixed {
            FixedSync::Input => {
                let available_input_frames = self.saved_frames + self.chunk_size_in;
                let nbr_chunks_ready = self.chunk_size_out / self.fft_size_out;
                let input_frames_to_process = nbr_chunks_ready * self.fft_size_in;

                for (chan, active) in self.channel_mask.iter().enumerate() {
                    if *active {
                        buffer_in.copy_from_channel_to_slice(
                            chan,
                            input_offset,
                            &mut self.input_scratch[chan]
                                [self.saved_frames..self.saved_frames + frames_to_read],
                        );
                        if frames_to_read < self.chunk_size_in {
                            self.input_scratch[chan][self.saved_frames + frames_to_read
                                ..self.saved_frames + self.chunk_size_in]
                                .fill(T::zero());
                        }
                    }
                }
                self.saved_frames = available_input_frames - input_frames_to_process;
                (nbr_chunks_ready, 0)
            }
            FixedSync::Output | FixedSync::Both => {
                for (chan, active) in self.channel_mask.iter().enumerate() {
                    if *active {
                        buffer_in.copy_from_channel_to_slice(
                            chan,
                            input_offset,
                            &mut self.input_scratch[chan][..frames_to_read],
                        );
                        if frames_to_read < self.chunk_size_in {
                            self.input_scratch[chan][frames_to_read..self.chunk_size_in]
                                .fill(T::zero());
                        }
                    }
                }
                (self.chunk_size_in / self.fft_size_in, self.saved_frames)
            }
        };

        for (chan, active) in self.channel_mask.iter().enumerate() {
            if *active {
                for (in_chunk, out_chunk) in self.input_scratch[chan]
                    .chunks(self.fft_size_in)
                    .take(subchunks_to_process)
                    .zip(
                        self.output_scratch[chan][output_scratch_offset..]
                            .chunks_mut(self.fft_size_out),
                    )
                {
                    self.resampler
                        .resample_unit(in_chunk, out_chunk, &mut self.overlaps[chan]);
                }
            }
        }

        for (chan, active) in self.channel_mask.iter().enumerate() {
            if *active {
                buffer_out.copy_from_slice_to_channel(
                    chan,
                    output_offset,
                    &self.output_scratch[chan][..self.chunk_size_out],
                );
            }
        }

        match self.fixed {
            FixedSync::Input => {
                let nbr_input_frames_used = subchunks_to_process * self.fft_size_in;
                for (chan, active) in self.channel_mask.iter().enumerate() {
                    if *active {
                        self.input_scratch[chan].copy_within(
                            nbr_input_frames_used..(nbr_input_frames_used + self.saved_frames),
                            0,
                        );
                    }
                }
            }
            FixedSync::Output => {
                let available_output_frames =
                    self.saved_frames + self.fft_size_out * subchunks_to_process;
                self.saved_frames = available_output_frames - self.chunk_size_out;
                for (chan, active) in self.channel_mask.iter().enumerate() {
                    if *active {
                        self.output_scratch[chan].copy_within(
                            self.chunk_size_out..(self.chunk_size_out + self.saved_frames),
                            0,
                        );
                    }
                }
            }
            FixedSync::Both => {}
        }

        let input_size = self.chunk_size_in;
        let output_size = self.chunk_size_out;
        self.update_chunk_sizes();
        Ok((input_size, output_size))
    }

    fn input_frames_max(&self) -> usize {
        Self::calc_input_frames_max(
            &self.fixed,
            self.chunk_size_in,
            self.chunk_size_out,
            self.fft_size_in,
            self.fft_size_out,
        )
    }

    fn input_frames_next(&self) -> usize {
        self.chunk_size_in
    }

    fn nbr_channels(&self) -> usize {
        self.nbr_channels
    }

    fn output_frames_max(&self) -> usize {
        Self::calc_output_frames_max(
            &self.fixed,
            self.chunk_size_in,
            self.chunk_size_out,
            self.fft_size_in,
            self.fft_size_out,
        )
    }

    fn output_frames_next(&self) -> usize {
        self.chunk_size_out
    }

    fn output_delay(&self) -> usize {
        self.fft_size_out / 2
    }

    fn resample_ratio(&self) -> f64 {
        self.fft_size_out as f64 / self.fft_size_in as f64
    }

    fn reset(&mut self) {
        self.overlaps
            .iter_mut()
            .for_each(|ch| ch.iter_mut().for_each(|s| *s = T::zero()));
        self.input_scratch
            .iter_mut()
            .for_each(|ch| ch.iter_mut().for_each(|s| *s = T::zero()));
        self.output_scratch
            .iter_mut()
            .for_each(|ch| ch.iter_mut().for_each(|s| *s = T::zero()));
        self.channel_mask.iter_mut().for_each(|val| *val = true);
        self.saved_frames = 0;
        self.update_chunk_sizes();
    }
}

// ============================================================================
// Binary vector parsers for oracle parity & benchmark drivers
// ============================================================================

pub fn parse_f32_le(bytes: &[u8]) -> Vec<f32> {
    assert!(
        bytes.len().is_multiple_of(4),
        "f32 byte length must be multiple of 4"
    );
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

pub fn parse_f64_le(bytes: &[u8]) -> Vec<f64> {
    assert!(
        bytes.len().is_multiple_of(8),
        "f64 byte length must be multiple of 8"
    );
    bytes
        .chunks_exact(8)
        .map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
        .collect()
}
