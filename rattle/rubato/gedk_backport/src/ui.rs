use gedk::prelude::*;

/// Minimal headless-safe GEDK view reporting active `rubato` resampler configuration.
pub struct RubatoView {
    pub backend: &'static str,
    pub mode: &'static str,
    pub sample_rate_in: usize,
    pub sample_rate_out: usize,
    pub channels: usize,
    pub chunk_size: usize,
}

impl Default for RubatoView {
    fn default() -> Self {
        Self {
            backend: "rust",
            mode: "sinc_cubic",
            sample_rate_in: 44100,
            sample_rate_out: 48000,
            channels: 2,
            chunk_size: 1024,
        }
    }
}

impl Render for RubatoView {
    fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        div().flex().flex_col().child(format!(
            "rubato [{}] mode={} {} -> {} Hz ch={} chunk={}",
            self.backend,
            self.mode,
            self.sample_rate_in,
            self.sample_rate_out,
            self.channels,
            self.chunk_size,
        ))
    }
}
