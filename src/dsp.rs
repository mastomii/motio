//! Audio effects, run in the output callback on the stereo stream right
//! before the device, so every change is heard at once (the 2 s decode buffer
//! sits upstream of this). Order:
//!
//! preamp → 10-band EQ + bass shelf → dialogue (mid boost) → night mode
//! (compressor) → leveler (slow AGC) → 3D headphone surround → volume →
//! peak limiter.
//!
//! Everything is plain biquads and envelope followers: a few hundred flops a
//! sample, nothing that could glitch the device.

use std::f32::consts::PI;

pub const EQ_BANDS: [f32; 10] = [31.0, 62.0, 125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0, 16000.0];

/// User-facing audio settings.
#[derive(Clone, Debug, PartialEq)]
pub struct DspParams {
    /// Gain per EQ band, dB (−12..12).
    pub eq: [f32; 10],
    /// Low shelf at 100 Hz, dB (0..12).
    pub bass: f32,
    /// Dialogue boost, 0..1.
    pub dialogue: f32,
    /// Night mode: squeeze loud and quiet together.
    pub night: bool,
    /// Keep loudness even across scenes and files.
    pub leveler: bool,
    /// Headphone 3D surround, 0..1.
    pub surround: f32,
}

impl Default for DspParams {
    fn default() -> Self {
        Self { eq: [0.0; 10], bass: 0.0, dialogue: 0.0, night: false, leveler: false, surround: 0.0 }
    }
}

impl DspParams {
    pub fn is_neutral(&self) -> bool {
        *self == Self::default()
    }
}

/// EQ presets: name and gains.
/// Presets, after common player presets (VLC's Large Hall, Live, Pop, Full
/// bass, Full treble, Headphones — scaled to about half) and dialogue-mixing
/// practice: speech intelligibility lives at 2–4 kHz, "mud" at 250–500 Hz,
/// film punch at 60–125 Hz. Moves stay within about ±6 dB so they shape the
/// sound without distorting it; the audible signature of each is in the
/// 125 Hz–8 kHz range that every speaker reproduces.
pub const PRESETS: &[(&str, [f32; 10])] = &[
    ("Flat", [0.0; 10]),
    ("Cinema", [4.0, 5.0, 3.0, -1.0, -2.0, 0.0, 2.0, 3.0, 3.0, 2.0]),
    ("Music", [3.0, 3.0, 1.0, 0.0, -1.0, 0.0, 1.0, 2.0, 3.0, 3.0]),
    ("Voice", [-6.0, -5.0, -3.0, -2.0, 0.0, 1.0, 3.0, 4.0, 2.0, 0.0]),
    ("Bass boost", [5.0, 6.0, 5.0, 3.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    ("Treble boost", [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 3.0, 5.0, 6.0, 6.0]),
    ("Loudness", [6.0, 5.0, 3.0, 1.0, 0.0, 0.0, 0.0, 1.0, 3.0, 4.0]),
];

pub fn preset_name(eq: &[f32; 10]) -> &'static str {
    PRESETS.iter().find(|(_, g)| g.iter().zip(eq).all(|(a, b)| (a - b).abs() < 0.05)).map(|p| p.0).unwrap_or("Custom")
}

#[derive(Clone, Copy, Default)]
pub struct Biquad {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
}

impl Biquad {
    fn set(&mut self, b: [f32; 3], a: [f32; 3]) {
        self.b0 = b[0] / a[0];
        self.b1 = b[1] / a[0];
        self.b2 = b[2] / a[0];
        self.a1 = a[1] / a[0];
        self.a2 = a[2] / a[0];
    }
    /// RBJ cookbook peaking EQ.
    fn peaking(&mut self, rate: f32, f: f32, q: f32, db: f32) {
        let f = f.min(rate * 0.45);
        let a = 10f32.powf(db / 40.0);
        let w = 2.0 * PI * f / rate;
        let alpha = w.sin() / (2.0 * q);
        let c = w.cos();
        self.set([1.0 + alpha * a, -2.0 * c, 1.0 - alpha * a], [1.0 + alpha / a, -2.0 * c, 1.0 - alpha / a]);
    }
    fn low_shelf(&mut self, rate: f32, f: f32, db: f32) {
        let a = 10f32.powf(db / 40.0);
        let w = 2.0 * PI * f / rate;
        let (c, s) = (w.cos(), w.sin());
        let alpha = s / 2.0 * (2.0f32).sqrt(); // S = 1
        let k = 2.0 * a.sqrt() * alpha;
        self.set(
            [a * ((a + 1.0) - (a - 1.0) * c + k), 2.0 * a * ((a - 1.0) - (a + 1.0) * c), a * ((a + 1.0) - (a - 1.0) * c - k)],
            [(a + 1.0) + (a - 1.0) * c + k, -2.0 * ((a - 1.0) + (a + 1.0) * c), (a + 1.0) + (a - 1.0) * c - k],
        );
    }
    pub fn high_pass(&mut self, rate: f32, f: f32, q: f32) {
        let w = 2.0 * PI * f / rate;
        let alpha = w.sin() / (2.0 * q);
        let c = w.cos();
        self.set([(1.0 + c) / 2.0, -(1.0 + c), (1.0 + c) / 2.0], [1.0 + alpha, -2.0 * c, 1.0 - alpha]);
    }
    pub fn low_pass(&mut self, rate: f32, f: f32, q: f32) {
        let w = 2.0 * PI * f / rate;
        let alpha = w.sin() / (2.0 * q);
        let c = w.cos();
        self.set([(1.0 - c) / 2.0, 1.0 - c, (1.0 - c) / 2.0], [1.0 + alpha, -2.0 * c, 1.0 - alpha]);
    }
    #[inline]
    pub fn run(&mut self, x: f32) -> f32 {
        // transposed direct form II
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }
}

/// Short delay line for the surround stage.
struct Delay {
    buf: Vec<f32>,
    pos: usize,
}

impl Delay {
    fn new(len: usize) -> Self {
        Self { buf: vec![0.0; len.max(1)], pos: 0 }
    }
    #[inline]
    fn push(&mut self, x: f32) {
        self.pos = (self.pos + 1) % self.buf.len();
        self.buf[self.pos] = x;
    }
    #[inline]
    fn tap(&self, d: usize) -> f32 {
        let n = self.buf.len();
        self.buf[(self.pos + n - d.min(n - 1)) % n]
    }
}

fn db(x: f32) -> f32 {
    10f32.powf(x / 20.0)
}

pub struct Dsp {
    rate: f32,
    p: DspParams,
    eq: [[Biquad; 2]; 10],
    eq_on: [bool; 10],
    bass: [Biquad; 2],
    voice: [Biquad; 2],
    /// compressor envelope (linear peak)
    comp_env: f32,
    /// leveler: mean square and current gain
    lev_ms: f32,
    lev_gain: f32,
    // surround
    xf_lp: [Biquad; 2],
    dl: Delay,
    dr: Delay,
    /// limiter gain
    lim: f32,
    /// headroom taken before boosts, so the limiter doesn't flatten them
    pre: f32,
}

impl Dsp {
    pub fn new(rate: u32) -> Self {
        let rate = rate as f32;
        let max_delay = (rate * 0.03) as usize + 2;
        let mut d = Self {
            rate,
            p: DspParams::default(),
            eq: [[Biquad::default(); 2]; 10],
            eq_on: [false; 10],
            bass: [Biquad::default(); 2],
            voice: [Biquad::default(); 2],
            comp_env: 0.0,
            lev_ms: 0.0,
            lev_gain: 1.0,
            xf_lp: [Biquad::default(); 2],
            dl: Delay::new(max_delay),
            dr: Delay::new(max_delay),
            lim: 1.0,
            pre: 1.0,
        };
        d.configure(&DspParams::default());
        d
    }

    pub fn configure(&mut self, p: &DspParams) {
        let r = self.rate;
        for (i, &f) in EQ_BANDS.iter().enumerate() {
            let g = p.eq[i].clamp(-15.0, 15.0);
            self.eq_on[i] = g.abs() > 0.05;
            for ch in 0..2 {
                let z = (self.eq[i][ch].z1, self.eq[i][ch].z2);
                self.eq[i][ch].peaking(r, f, 1.41, g);
                (self.eq[i][ch].z1, self.eq[i][ch].z2) = z;
            }
        }
        for b in &mut self.bass {
            b.low_shelf(r, 110.0, p.bass.clamp(0.0, 15.0));
        }
        // dialogue: presence boost on the centre (mid) signal
        let g = 14.0 * p.dialogue.clamp(0.0, 1.0);
        self.voice[0].peaking(r, 2600.0, 0.9, g);
        self.voice[1].peaking(r, 1100.0, 0.8, g * 0.6);
        for b in &mut self.xf_lp {
            b.low_pass(r, 750.0, 0.6);
        }
        // Half of the largest boost comes off up front: the boosted band still
        // stands out clearly, but loud passages no longer slam into the limiter
        // (which would pull everything back down and hide the change).
        let boost = p.eq.iter().copied().fold(0.0f32, f32::max) + p.bass.clamp(0.0, 15.0) * 0.5;
        self.pre = db(-0.5 * boost.max(0.0));
        self.p = p.clone();
    }

    /// Process interleaved stereo in place. `vol` is the user volume (0..2).
    /// Returns nothing; the visualizer reads the output afterwards.
    pub fn process(&mut self, buf: &mut [f32], vol: f32) {
        let p = &self.p;
        let r = self.rate;
        let bass = p.bass > 0.05;
        let dialogue = p.dialogue > 0.01;
        let side_keep = 1.0 - 0.75 * p.dialogue.clamp(0.0, 1.0);
        // compressor: −32 dBFS threshold, 6:1, fast attack, 200 ms release, +14 dB makeup
        let (thr, ratio, makeup) = (db(-32.0), 6.0f32, db(14.0));
        let att = (-1.0 / (0.004 * r)).exp();
        let rel = (-1.0 / (0.2 * r)).exp();
        // leveler: ~0.4 s loudness window; gain moves slowly
        let ms_a = (-1.0 / (0.4 * r)).exp();
        let up = (-1.0 / (2.5 * r)).exp();
        let down = (-1.0 / (0.35 * r)).exp();
        let target = db(-20.0);
        // surround
        let sur = p.surround.clamp(0.0, 1.0);
        let xf_d = (0.00028 * r) as usize; // interaural delay
        let refl = [((0.0071 * r) as usize, 0.22f32), ((0.0113 * r) as usize, 0.16), ((0.0173 * r) as usize, 0.11), ((0.0247 * r) as usize, 0.07)];
        let lim_rel = (-1.0 / (0.08 * r)).exp();

        for fr in buf.chunks_exact_mut(2) {
            let (mut l, mut rr) = (fr[0] * self.pre, fr[1] * self.pre);
            for i in 0..10 {
                if self.eq_on[i] {
                    l = self.eq[i][0].run(l);
                    rr = self.eq[i][1].run(rr);
                }
            }
            if bass {
                l = self.bass[0].run(l);
                rr = self.bass[1].run(rr);
            }
            if dialogue {
                let m = (l + rr) * 0.5;
                let s = (l - rr) * 0.5 * side_keep;
                let m = self.voice[0].run(m);
                let m = self.voice[1].run(m);
                l = m + s;
                rr = m - s;
            }
            if p.night {
                let peak = l.abs().max(rr.abs());
                let c = if peak > self.comp_env { att } else { rel };
                self.comp_env = c * self.comp_env + (1.0 - c) * peak;
                let g = if self.comp_env > thr { (thr / self.comp_env).powf(1.0 - 1.0 / ratio) } else { 1.0 };
                l *= g * makeup;
                rr *= g * makeup;
            }
            if p.leveler {
                let x = (l * l + rr * rr) * 0.5;
                self.lev_ms = ms_a * self.lev_ms + (1.0 - ms_a) * x;
                let rms = self.lev_ms.sqrt();
                if rms > db(-55.0) {
                    let want = (target / rms).clamp(db(-8.0), db(12.0));
                    let c = if want > self.lev_gain { up } else { down };
                    self.lev_gain = c * self.lev_gain + (1.0 - c) * want;
                }
                l *= self.lev_gain;
                rr *= self.lev_gain;
            }
            if sur > 0.01 {
                self.dl.push(l);
                self.dr.push(rr);
                // crossfeed: each ear hears the other channel late and dulled
                let xl = self.xf_lp[0].run(self.dr.tap(xf_d));
                let xr = self.xf_lp[1].run(self.dl.tap(xf_d));
                // widen, then a few early reflections for a room
                let m = (l + rr) * 0.5;
                let s = (l - rr) * 0.5 * (1.0 + 1.2 * sur);
                let (mut ol, mut or) = (m + s, m - s);
                ol += xl * 0.45 * sur;
                or += xr * 0.45 * sur;
                for &(d, g) in &refl {
                    ol += (self.dr.tap(d) * 0.6 + self.dl.tap(d + 3) * 0.4) * g * 1.6 * sur;
                    or += (self.dl.tap(d) * 0.6 + self.dr.tap(d + 3) * 0.4) * g * 1.6 * sur;
                }
                let norm = 1.0 / (1.0 + 0.8 * sur);
                l = ol * norm;
                rr = or * norm;
            }
            l *= vol;
            rr *= vol;
            // peak limiter (instant attack, smooth release), then a hard ceiling
            let peak = l.abs().max(rr.abs()) * self.lim;
            if peak > 0.97 {
                self.lim *= 0.97 / peak;
            } else {
                self.lim = lim_rel * self.lim + (1.0 - lim_rel);
            }
            fr[0] = (l * self.lim).clamp(-1.0, 1.0);
            fr[1] = (rr * self.lim).clamp(-1.0, 1.0);
        }
    }

    /// Forget filter state (after a seek, so old audio doesn't ring on).
    pub fn reset(&mut self) {
        for b in self.eq.iter_mut().flatten().chain(self.bass.iter_mut()).chain(self.voice.iter_mut()).chain(self.xf_lp.iter_mut()) {
            b.z1 = 0.0;
            b.z2 = 0.0;
        }
        self.dl.buf.fill(0.0);
        self.dr.buf.fill(0.0);
        self.comp_env = 0.0;
        self.lim = 1.0;
    }
}

// ------------------------------------------------------------------ spectrum

/// In-place radix-2 FFT (n a power of two).
fn fft(re: &mut [f32], im: &mut [f32]) {
    let n = re.len();
    let mut j = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let ang = -2.0 * PI / len as f32;
        let (wr, wi) = (ang.cos(), ang.sin());
        for start in (0..n).step_by(len) {
            let (mut cr, mut ci) = (1.0f32, 0.0f32);
            for k in 0..len / 2 {
                let (a, b) = (start + k, start + k + len / 2);
                let (tr, ti) = (re[b] * cr - im[b] * ci, re[b] * ci + im[b] * cr);
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] += tr;
                im[a] += ti;
                let ncr = cr * wr - ci * wi;
                ci = cr * wi + ci * wr;
                cr = ncr;
            }
        }
        len <<= 1;
    }
}

/// Turns the latest output samples into `bands` log-spaced levels (0..1),
/// smoothed over time: fast rise, slow fall.
pub struct Spectrum {
    pub levels: Vec<f32>,
    pub peaks: Vec<f32>,
    re: Vec<f32>,
    im: Vec<f32>,
}

impl Spectrum {
    pub const N: usize = 2048;

    pub fn new(bands: usize) -> Self {
        Self { levels: vec![0.0; bands], peaks: vec![0.0; bands], re: vec![0.0; Self::N], im: vec![0.0; Self::N] }
    }

    /// `mono`: the last N samples, oldest first. `dt`: seconds since last call.
    pub fn update(&mut self, mono: &[f32], rate: u32, dt: f32) {
        let n = Self::N;
        if mono.len() < n {
            return;
        }
        for i in 0..n {
            let w = 0.5 - 0.5 * (2.0 * PI * i as f32 / (n - 1) as f32).cos();
            self.re[i] = mono[mono.len() - n + i] * w;
            self.im[i] = 0.0;
        }
        fft(&mut self.re, &mut self.im);
        let bands = self.levels.len();
        let (f_lo, f_hi) = (35.0f32, 16000.0f32.min(rate as f32 * 0.45));
        let bin_hz = rate as f32 / n as f32;
        let fall = (-dt / 0.35).exp();
        let peak_fall = (-dt / 0.9).exp();
        for b in 0..bands {
            let f0 = f_lo * (f_hi / f_lo).powf(b as f32 / bands as f32);
            let f1 = f_lo * (f_hi / f_lo).powf((b + 1) as f32 / bands as f32);
            let (k0, k1) = ((f0 / bin_hz) as usize, ((f1 / bin_hz) as usize).max((f0 / bin_hz) as usize + 1));
            let mut p = 0.0f32;
            for k in k0..k1.min(n / 2) {
                p = p.max(self.re[k] * self.re[k] + self.im[k] * self.im[k]);
            }
            // magnitude in dB, mapped −70..−10 dB → 0..1, with a gentle tilt so
            // highs (which carry less energy) still move
            let mag = (p.sqrt() / (n as f32 * 0.25)).max(1e-9);
            let tilt = 4.5 * (b as f32 / bands as f32);
            let v = ((20.0 * mag.log10() + tilt + 70.0) / 60.0).clamp(0.0, 1.0);
            let cur = self.levels[b];
            self.levels[b] = if v > cur { cur + (v - cur) * 0.6 } else { v + (cur - v) * fall };
            self.peaks[b] = if self.levels[b] > self.peaks[b] { self.levels[b] } else { self.peaks[b] * peak_fall };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rms_after(p: &DspParams, freq: f32) -> f32 {
        let rate = 48000.0;
        let mut d = Dsp::new(rate as u32);
        d.configure(p);
        let mut buf: Vec<f32> = (0..48000).flat_map(|i| {
            let s = 0.05 * (2.0 * std::f32::consts::PI * freq * i as f32 / rate).sin();
            [s, s]
        }).collect();
        d.process(&mut buf, 1.0);
        let tail = &buf[48000..];
        (tail.iter().map(|x| x * x).sum::<f32>() / tail.len() as f32).sqrt()
    }

    #[test]
    fn preset_response() {
        for (name, g) in PRESETS {
            let p = DspParams { eq: *g, ..Default::default() };
            let row: Vec<String> = [60.0, 120.0, 250.0, 1000.0, 3000.0, 8000.0]
                .iter()
                .map(|&f| format!("{f:>5}Hz {:+5.1}", 20.0 * (rms_after(&p, f) / rms_after(&DspParams::default(), f)).log10()))
                .collect();
            println!("{name:<13} {}", row.join("  "));
        }
    }

    #[test]
    fn eq_changes_level() {
        let flat = DspParams::default();
        let mut boost = DspParams::default();
        boost.eq[1] = 12.0; // 62 Hz
        let a = rms_after(&flat, 62.0);
        let b = rms_after(&boost, 62.0);
        println!("flat {a:.4} boosted {b:.4} ratio {:.2} dB", 20.0 * (b / a).log10());
        // +12 dB band, minus 6 dB headroom
        assert!(b / a > 1.8);
    }
}
