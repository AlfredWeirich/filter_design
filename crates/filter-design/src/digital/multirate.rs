//! Multirate-DSP und rationales Resampling auf Basis einer zweifach gespiegelten,
//! allokationsfreien Polyphasen-FIR-Engine:
//! * Streaming- und Batch-[`PolyphaseFir`] für Dezimation (`1/M`), Interpolation (`L`)
//!   und rationales Resampling (`L/M`) mit `f64`- und `f32`-Schnittstelle
//! * Offline-Funktionen [`upfirdn`], [`resample_poly`], [`resample_poly_with_fir`],
//!   [`decimate_fir`] und [`decimate_zero_phase_iir`] (analog `scipy.signal`)

use crate::digital::fir::{FirFilter, FirWindow, MAX_FIR_TAPS, kaiserord};
use crate::digital::filtfilt::FiltfiltConfig;
use crate::digital::sos::SosFilter;
use crate::error::{FilterError, FilterResult};
#[allow(unused_imports)]
use crate::prelude::*;
use crate::prototypes::FilterFamily;
use crate::transform::FilterBand;

/// Standard-Sperrdämpfung für automatische Anti-Aliasing-/Anti-Imaging-FIR-Prototypen.
const DEFAULT_RESAMPLE_ATTEN_DB: f64 = 60.0;

/// Halbe Filterlänge je Faktor-Einheit (`num_taps = 2 * HALF_LEN_PER_FACTOR * max(L, M) + 1`).
const HALF_LEN_PER_FACTOR: usize = 10;

/// Größter gemeinsamer Teiler (Euklidischer Algorithmus).
#[inline]
fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

fn validate_ratio(up: usize, down: usize) -> FilterResult<()> {
    if up == 0 {
        return Err(FilterError::InvalidParameter {
            name: "up",
            value: 0.0,
            reason: "Interpolationsfaktor up muss >= 1 sein",
        });
    }
    if down == 0 {
        return Err(FilterError::InvalidParameter {
            name: "down",
            value: 0.0,
            reason: "Dezimationsfaktor down muss >= 1 sein",
        });
    }
    Ok(())
}

/// Baut das symmetrische Kaiser-Tiefpass-Prototypfilter (Verstärkung `1.0` bei DC)
/// für den maximalen Ratenfaktor `max_factor = max(up, down)`.
fn design_resample_prototype(max_factor: usize, stopband_atten_db: f64) -> FilterResult<FirFilter> {
    if !stopband_atten_db.is_finite() || stopband_atten_db <= 0.0 {
        return Err(FilterError::InvalidStopbandAttenuation(stopband_atten_db));
    }
    if max_factor <= 1 {
        return FirFilter::from_taps(vec![1.0]);
    }
    let half_len = HALF_LEN_PER_FACTOR.saturating_mul(max_factor);
    let num_taps = half_len.saturating_mul(2).saturating_add(1);
    if num_taps > MAX_FIR_TAPS {
        return Err(FilterError::OrderTooHigh {
            order: num_taps,
            max: MAX_FIR_TAPS,
        });
    }
    let est = kaiserord(stopband_atten_db, 0.5 / (max_factor as f64), 2.0)?;
    let cutoff = 0.5 / (max_factor as f64);
    FirFilter::lowpass(num_taps, cutoff, 1.0, FirWindow::Kaiser { beta: est.beta })
}

/// Zweifach gespiegelter, allokationsfreier Polyphasen-FIR-Resampler (`L / M`).
///
/// Nach Konstruktion arbeiten [`Self::process_into`] und [`Self::process_into_f32`]
/// vollständig allokationsfrei mit interner `f64`-Zustandsarithmetik und unterstützen
/// beliebige Chunk-Größen.
#[derive(Debug, Clone)]
pub struct PolyphaseFir {
    up: usize,
    down: usize,
    taps_per_phase: usize,
    num_taps: usize,
    /// Abgeflachte Zweige `branches_rev[phi * P .. (phi + 1) * P]`, jeweils in umgekehrter
    /// Tap-Reihenfolge für zusammenhängendes Vorwärts-Skalarprodukt (`as_chunks::<4>()`).
    branches_rev: Vec<f64>,
    /// Doppelt gespiegelter Verlaufspuffer der Länge `2 * P`.
    buf: Vec<f64>,
    pos: usize,
    phase: usize,
}

impl PolyphaseFir {
    /// Erzeugt eine Polyphasen-Engine aus rohen, unskalierten Filterkoeffizienten `taps`
    /// (exakte Streaming-Semantik von [`upfirdn`]).
    pub fn from_raw_taps(taps: &[f64], up: usize, down: usize) -> FilterResult<Self> {
        validate_ratio(up, down)?;
        if taps.is_empty() {
            return Err(FilterError::InvalidOrder(0));
        }
        if !taps.iter().all(|h| h.is_finite()) {
            return Err(FilterError::InvalidCoefficients {
                context: "PolyphaseFir::from_raw_taps",
            });
        }

        let num_taps = taps.len();
        let taps_per_phase = num_taps.div_ceil(up);
        let mut branches_rev = vec![0.0_f64; up * taps_per_phase];
        for phi in 0..up {
            let base = phi * taps_per_phase;
            for p in 0..taps_per_phase {
                let idx = p * up + phi;
                if idx < num_taps {
                    branches_rev[base + taps_per_phase - 1 - p] = taps[idx];
                }
            }
        }

        Ok(Self {
            up,
            down,
            taps_per_phase,
            num_taps,
            branches_rev,
            buf: vec![0.0; 2 * taps_per_phase],
            pos: 0,
            phase: 0,
        })
    }

    /// Erzeugt eine Polyphasen-Engine aus einem [`FirFilter`] und skaliert dessen
    /// Koeffizienten automatisch mit `up`, sodass Einheitsverstärkung im Durchlassbereich
    /// erhalten bleibt.
    pub fn from_fir(fir: &FirFilter, up: usize, down: usize) -> FilterResult<Self> {
        validate_ratio(up, down)?;
        let gain = up as f64;
        let scaled: Vec<f64> = fir.taps().iter().map(|&h| h * gain).collect();
        Self::from_raw_taps(&scaled, up, down)
    }

    /// Erzeugt einen Anti-Aliasing-Dezimator (`1 / down`) mit `60 dB` Sperrdämpfung.
    pub fn decimator(down: usize) -> FilterResult<Self> {
        Self::decimator_with_atten(down, DEFAULT_RESAMPLE_ATTEN_DB)
    }

    /// Erzeugt einen Anti-Aliasing-Dezimator (`1 / down`) mit wählbarer Sperrdämpfung.
    pub fn decimator_with_atten(down: usize, stopband_atten_db: f64) -> FilterResult<Self> {
        Self::resampler_with_atten(1, down, stopband_atten_db)
    }

    /// Erzeugt einen Anti-Imaging-Interpolator (`up / 1`) mit `60 dB` Sperrdämpfung.
    pub fn interpolator(up: usize) -> FilterResult<Self> {
        Self::interpolator_with_atten(up, DEFAULT_RESAMPLE_ATTEN_DB)
    }

    /// Erzeugt einen Anti-Imaging-Interpolator (`up / 1`) mit wählbarer Sperrdämpfung.
    pub fn interpolator_with_atten(up: usize, stopband_atten_db: f64) -> FilterResult<Self> {
        Self::resampler_with_atten(up, 1, stopband_atten_db)
    }

    /// Erzeugt einen rationalen Resampler (`up / down`) mit `60 dB` Sperrdämpfung.
    ///
    /// Das Verhältnis `(up, down)` wird automatisch durch `gcd(up, down)` gekürzt.
    pub fn resampler(up: usize, down: usize) -> FilterResult<Self> {
        Self::resampler_with_atten(up, down, DEFAULT_RESAMPLE_ATTEN_DB)
    }

    /// Erzeugt einen rationalen Resampler (`up / down`) mit wählbarer Sperrdämpfung.
    pub fn resampler_with_atten(
        up: usize,
        down: usize,
        stopband_atten_db: f64,
    ) -> FilterResult<Self> {
        validate_ratio(up, down)?;
        let g = gcd(up, down);
        let u = up / g;
        let d = down / g;
        let fir = design_resample_prototype(u.max(d), stopband_atten_db)?;
        Self::from_fir(&fir, u, d)
    }

    /// Gekürzter Interpolationsfaktor `L`.
    #[inline]
    pub fn up(&self) -> usize {
        self.up
    }

    /// Gekürzter Dezimationsfaktor `M`.
    #[inline]
    pub fn down(&self) -> usize {
        self.down
    }

    /// Anzahl der Koeffizienten je Polyphasenzweig `P = ceil(N_h / L)`.
    #[inline]
    pub fn taps_per_phase(&self) -> usize {
        self.taps_per_phase
    }

    /// Gesamtzahl der Prototyp-Koeffizienten `N_h`.
    #[inline]
    pub fn num_taps(&self) -> usize {
        self.num_taps
    }

    /// Setzt Verlaufspuffer und Polyphasenzustand auf Null zurück.
    #[inline]
    pub fn reset(&mut self) {
        self.buf.fill(0.0);
        self.pos = 0;
        self.phase = 0;
    }

    /// Initialisiert den Verlaufspuffer auf den stationären Gleichanteil `x0`.
    #[inline]
    pub fn set_steady_state(&mut self, x0: f64) {
        self.buf.fill(x0);
        self.pos = 0;
        self.phase = 0;
    }

    /// Initialisiert den internen `f64`-Verlaufspuffer auf den stationären `f32`-Gleichanteil `x0`.
    #[inline]
    pub fn set_steady_state_f32(&mut self, x0: f32) {
        self.set_steady_state(f64::from(x0));
    }

    /// Exakte Anzahl der Ausgabesamples, die [`Self::process_into`] beim nächsten Block der
    /// Länge `input_len` im aktuellen Phasenzustand erzeugen wird.
    #[inline]
    pub fn next_output_len(&self, input_len: usize) -> usize {
        let ticks = input_len.saturating_mul(self.up);
        if ticks <= self.phase {
            0
        } else {
            (ticks - self.phase).div_ceil(self.down)
        }
    }

    /// Sichere obere Schranke für die Ausgabepuffergröße unabhängig von der aktuellen Phase.
    #[inline]
    pub fn max_output_len(&self, input_len: usize) -> usize {
        input_len.saturating_mul(self.up).div_ceil(self.down)
    }

    /// Verarbeitet `input` zustandsbehaftet und allokationsfrei nach `out`
    /// und liefert die Anzahl tatsächlich geschriebener Samples zurück.
    pub fn process_into(&mut self, input: &[f64], out: &mut [f64]) -> FilterResult<usize> {
        let needed = self.next_output_len(input.len());
        if out.len() < needed {
            return Err(FilterError::BufferLengthMismatch {
                expected: needed,
                actual: out.len(),
            });
        }

        let p_len = self.taps_per_phase;
        let up = self.up;
        let down = self.down;
        let mut written = 0usize;

        for &x in input {
            let p = self.pos;
            self.buf[p] = x;
            self.buf[p + p_len] = x;
            let window = &self.buf[(p + 1)..(p + 1 + p_len)];

            while self.phase < up {
                let start = self.phase * p_len;
                let branch = &self.branches_rev[start..(start + p_len)];
                out[written] = dot_f64_unrolled(branch, window);
                written += 1;
                self.phase += down;
            }
            self.phase -= up;
            self.pos = if p + 1 == p_len { 0 } else { p + 1 };
        }

        Ok(written)
    }

    /// Verarbeitet `input` (`f32`) zustandsbehaftet und allokationsfrei nach `out` (`f32`)
    /// mit interner `f64`-Zustandsarithmetik.
    pub fn process_into_f32(&mut self, input: &[f32], out: &mut [f32]) -> FilterResult<usize> {
        let needed = self.next_output_len(input.len());
        if out.len() < needed {
            return Err(FilterError::BufferLengthMismatch {
                expected: needed,
                actual: out.len(),
            });
        }

        let p_len = self.taps_per_phase;
        let up = self.up;
        let down = self.down;
        let mut written = 0usize;

        for &x_f32 in input {
            let x = f64::from(x_f32);
            let p = self.pos;
            self.buf[p] = x;
            self.buf[p + p_len] = x;
            let window = &self.buf[(p + 1)..(p + 1 + p_len)];

            while self.phase < up {
                let start = self.phase * p_len;
                let branch = &self.branches_rev[start..(start + p_len)];
                out[written] = dot_f64_unrolled(branch, window) as f32;
                written += 1;
                self.phase += down;
            }
            self.phase -= up;
            self.pos = if p + 1 == p_len { 0 } else { p + 1 };
        }

        Ok(written)
    }

    /// Verarbeitet `input` zustandsbehaftet und gibt das Ergebnis als neuen `Vec<f64>` zurück.
    pub fn process(&mut self, input: &[f64]) -> Vec<f64> {
        let needed = self.next_output_len(input.len());
        let mut out = vec![0.0_f64; needed];
        let _ = self.process_into(input, &mut out);
        out
    }

    /// Verarbeitet `input` (`f32`) zustandsbehaftet und gibt das Ergebnis als neuen `Vec<f32>` zurück.
    pub fn process_f32(&mut self, input: &[f32]) -> Vec<f32> {
        let needed = self.next_output_len(input.len());
        let mut out = vec![0.0_f32; needed];
        let _ = self.process_into_f32(input, &mut out);
        out
    }
}

#[inline]
fn dot_f64_unrolled(a: &[f64], b: &[f64]) -> f64 {
    let mut a0 = 0.0;
    let mut a1 = 0.0;
    let mut a2 = 0.0;
    let mut a3 = 0.0;
    let (ac, ar) = a.as_chunks::<4>();
    let (bc, br) = b.as_chunks::<4>();
    for (x, y) in ac.iter().zip(bc.iter()) {
        a0 += x[0] * y[0];
        a1 += x[1] * y[1];
        a2 += x[2] * y[2];
        a3 += x[3] * y[3];
    }
    let mut acc = (a0 + a1) + (a2 + a3);
    for (&x, &y) in ar.iter().zip(br.iter()) {
        acc += x * y;
    }
    acc
}

/// Offline-Upsampling um `up`, FIR-Filterung mit `taps` und Downsampling um `down`
/// (konventionsgleich zu `scipy.signal.upfirdn`).
pub fn upfirdn(input: &[f64], taps: &[f64], up: usize, down: usize) -> FilterResult<Vec<f64>> {
    validate_ratio(up, down)?;
    if taps.is_empty() {
        return Err(FilterError::InvalidOrder(0));
    }
    if !taps.iter().all(|h| h.is_finite()) {
        return Err(FilterError::InvalidCoefficients { context: "upfirdn" });
    }
    if input.is_empty() {
        return Ok(Vec::new());
    }

    let n_out = ((input.len() - 1) * up + taps.len()).div_ceil(down);
    let mut engine = PolyphaseFir::from_raw_taps(taps, up, down)?;
    let mut out = vec![0.0_f64; n_out];

    let mut written = engine.process_into(input, &mut out)?;
    let zero_chunk = [0.0_f64; 64];
    while written < n_out {
        let rem_in = ((n_out - written).saturating_mul(down) + engine.phase).div_ceil(up);
        let feed = rem_in.clamp(1, zero_chunk.len());
        let cap = out.len() - written;
        let next = engine.next_output_len(feed);
        if next <= cap {
            written += engine.process_into(&zero_chunk[..feed], &mut out[written..])?;
        } else {
            let mut tmp = vec![0.0_f64; next];
            let produced = engine.process_into(&zero_chunk[..feed], &mut tmp)?;
            let take = produced.min(cap);
            out[written..written + take].copy_from_slice(&tmp[..take]);
            break;
        }
    }
    Ok(out)
}

/// Rationales Offline-Resampling (`up / down`) mit laufzeitkompensiertem Kaiser-FIR-Filter
/// (`scipy.signal.resample_poly`).
pub fn resample_poly(input: &[f64], up: usize, down: usize) -> FilterResult<Vec<f64>> {
    validate_ratio(up, down)?;
    if input.is_empty() {
        return Ok(Vec::new());
    }
    let g = gcd(up, down);
    let u = up / g;
    let d = down / g;
    if u == 1 && d == 1 {
        return Ok(input.to_vec());
    }
    let fir = design_resample_prototype(u.max(d), DEFAULT_RESAMPLE_ATTEN_DB)?;
    resample_poly_with_fir(input, u, d, &fir)
}

/// Rationales Offline-Resampling (`up / down`) mit benutzerdefiniertem Prototyp-[`FirFilter`]
/// und automatischer Gruppenlaufzeitkompensation.
pub fn resample_poly_with_fir(
    input: &[f64],
    up: usize,
    down: usize,
    fir: &FirFilter,
) -> FilterResult<Vec<f64>> {
    validate_ratio(up, down)?;
    if input.is_empty() {
        return Ok(Vec::new());
    }
    let g = gcd(up, down);
    let u = up / g;
    let d = down / g;

    let half_len = (fir.num_taps() - 1) / 2;
    let n_pre_pad = (d - (half_len % d)) % d;
    let gain = u as f64;
    let mut padded_taps = Vec::with_capacity(n_pre_pad + fir.num_taps());
    padded_taps.resize(n_pre_pad, 0.0);
    padded_taps.extend(fir.taps().iter().map(|&h| h * gain));

    let full = upfirdn(input, &padded_taps, u, d)?;
    let offset = (half_len + n_pre_pad) / d;
    let n_out = (input.len() * u).div_ceil(d);
    let end = (offset + n_out).min(full.len());
    let mut out = vec![0.0_f64; n_out];
    if offset < end {
        let len = end - offset;
        out[..len].copy_from_slice(&full[offset..end]);
    }
    Ok(out)
}

/// FIR-basierte Anti-Aliasing-Dezimation um den ganzzahligen Faktor `factor`.
pub fn decimate_fir(input: &[f64], factor: usize) -> FilterResult<Vec<f64>> {
    resample_poly(input, 1, factor)
}

/// Nullphasige IIR-Dezimation um `factor` mittels Chebyshev-Typ-I-Filter 8. Ordnung
/// (`ripple_db = 0.05 dB`, `cutoff = 0.8 * nyquist / factor`) und `filtfilt`
/// (Fallback auf Gustafsson bei sehr kurzen Signalen; analog `scipy.signal.decimate`).
pub fn decimate_zero_phase_iir(input: &[f64], factor: usize) -> FilterResult<Vec<f64>> {
    if factor == 0 {
        return Err(FilterError::InvalidParameter {
            name: "factor",
            value: 0.0,
            reason: "Dezimationsfaktor muss >= 1 sein",
        });
    }
    if input.is_empty() || factor == 1 {
        return Ok(input.to_vec());
    }
    let cutoff = 0.8 / (factor as f64);
    let sos = SosFilter::design(
        FilterFamily::Chebyshev1 { ripple_db: 0.05 },
        8,
        FilterBand::Lowpass { cutoff_hz: cutoff },
        2.0,
    )?;
    let filtered = if input.len() > sos.default_padlen() {
        sos.filtfilt(input)?
    } else {
        sos.filtfilt_with_config(input, FiltfiltConfig::gust())?
    };
    Ok(filtered.into_iter().step_by(factor).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use core::f64::consts::TAU;

    fn naive_upfirdn(x: &[f64], h: &[f64], up: usize, down: usize) -> Vec<f64> {
        if x.is_empty() {
            return Vec::new();
        }
        let up_len = (x.len() - 1) * up + 1;
        let mut xu = vec![0.0_f64; up_len];
        for (i, &v) in x.iter().enumerate() {
            xu[i * up] = v;
        }
        let conv_len = up_len + h.len() - 1;
        let mut y = vec![0.0_f64; conv_len];
        for (u, dst) in y.iter_mut().enumerate() {
            let mut acc = 0.0;
            for (k, &hk) in h.iter().enumerate() {
                if k <= u && u - k < up_len {
                    acc += hk * xu[u - k];
                }
            }
            *dst = acc;
        }
        y.into_iter().step_by(down).collect()
    }

    #[test]
    fn upfirdn_matches_naive_reference_across_ratios() {
        for &(nx, nh, up, down) in &[
            (1, 1, 1, 1),
            (17, 13, 1, 4),
            (19, 16, 4, 1),
            (25, 31, 3, 2),
            (30, 24, 5, 7),
        ] {
            let x: Vec<f64> = (0..nx).map(|i| (0.37 * (i as f64) + 0.1).sin()).collect();
            let h: Vec<f64> = (0..nh).map(|k| (0.23 * (k as f64) - 0.4).cos()).collect();
            let expected = naive_upfirdn(&x, &h, up, down);
            let actual = upfirdn(&x, &h, up, down).unwrap();
            assert_eq!(actual.len(), expected.len());
            for (&a, &b) in actual.iter().zip(&expected) {
                assert_abs_diff_eq!(a, b, epsilon = 1e-13);
            }
        }
        assert!(upfirdn(&[1.0], &[1.0], 0, 1).is_err());
        assert!(upfirdn(&[1.0], &[1.0], 1, 0).is_err());
        assert!(upfirdn(&[1.0], &[], 1, 1).is_err());
    }

    #[test]
    fn polyphase_streaming_f64_and_f32_match_batch_across_irregular_chunks() {
        let mut batch_engine = PolyphaseFir::resampler(3, 5).unwrap();
        let mut stream_f64 = PolyphaseFir::resampler(3, 5).unwrap();
        let mut stream_f32 = PolyphaseFir::resampler(3, 5).unwrap();
        assert_eq!(stream_f64.up(), 3);
        assert_eq!(stream_f64.down(), 5);

        let sig: Vec<f64> = (0..512)
            .map(|n| (0.11 * (n as f64)).sin() + 0.25 * (0.31 * (n as f64)).cos())
            .collect();
        let sig_f32: Vec<f32> = sig.iter().map(|&v| v as f32).collect();

        let ref_out = batch_engine.process(&sig);
        let mut chunked_f64 = Vec::with_capacity(ref_out.len());
        let mut chunked_f32 = Vec::with_capacity(ref_out.len());
        let mut scratch_f64 = vec![0.0_f64; 256];
        let mut scratch_f32 = vec![0.0_f32; 256];

        let sizes = [1, 3, 7, 19, 37, 53];
        let mut pos = 0usize;
        let mut step = 0usize;
        while pos < sig.len() {
            let len = sizes[step % sizes.len()].min(sig.len() - pos);
            let w64 = stream_f64
                .process_into(&sig[pos..pos + len], &mut scratch_f64)
                .unwrap();
            let w32 = stream_f32
                .process_into_f32(&sig_f32[pos..pos + len], &mut scratch_f32)
                .unwrap();
            assert_eq!(w64, w32);
            chunked_f64.extend_from_slice(&scratch_f64[..w64]);
            chunked_f32.extend_from_slice(&scratch_f32[..w32]);
            pos += len;
            step += 1;
        }

        assert_eq!(chunked_f64.len(), ref_out.len());
        for i in 0..ref_out.len() {
            assert_abs_diff_eq!(chunked_f64[i], ref_out[i], epsilon = 1e-13);
            assert_abs_diff_eq!(f64::from(chunked_f32[i]), ref_out[i], epsilon = 1e-5);
        }

        // BufferLengthMismatch darf den Phasenzustand nicht verändern.
        let mut tiny = [0.0_f64; 0];
        let err = stream_f64.process_into(&sig[..10], &mut tiny);
        assert!(matches!(err, Err(FilterError::BufferLengthMismatch { .. })));
    }

    #[test]
    fn resample_48k_to_44k1_preserves_tone_and_suppresses_aliasing() {
        let fs_in = 48_000.0;
        let fs_out = 44_100.0;
        let n_in = 4_800usize;
        let x: Vec<f64> = (0..n_in)
            .map(|n| (TAU * 1_000.0 * (n as f64) / fs_in).sin())
            .collect();

        let y = resample_poly(&x, 147, 160).unwrap();
        assert_eq!(y.len(), 4_410);
        for (i, &val) in y.iter().enumerate().take(4_200).skip(200) {
            let expected = (TAU * 1_000.0 * (i as f64) / fs_out).sin();
            assert_abs_diff_eq!(val, expected, epsilon = 2e-3);
        }

        // Dezimation (1/4): 20 kHz Aliasing-Ton wird um > 55 dB unterdrückt.
        let hi: Vec<f64> = (0..1_200)
            .map(|n| (TAU * 20_000.0 * (n as f64) / fs_in).sin())
            .collect();
        let d_fir = decimate_fir(&hi, 4).unwrap();
        let d_iir = decimate_zero_phase_iir(&hi, 4).unwrap();
        assert_eq!(d_fir.len(), 300);
        assert_eq!(d_iir.len(), 300);
        let rms_fir = (d_fir[60..240].iter().map(|v| v * v).sum::<f64>() / 180.0).sqrt();
        let rms_iir = (d_iir[60..240].iter().map(|v| v * v).sum::<f64>() / 180.0).sqrt();
        let db_fir = 20.0 * (rms_fir / core::f64::consts::FRAC_1_SQRT_2).log10();
        let db_iir = 20.0 * (rms_iir / core::f64::consts::FRAC_1_SQRT_2).log10();
        assert!(db_fir < -55.0, "FIR Alias-Dämpfung zu gering: {db_fir:.1} dB");
        assert!(db_iir < -55.0, "IIR Alias-Dämpfung zu gering: {db_iir:.1} dB");

        // Kurzes Signal nutzt automatisch Gustafsson-Fallback in decimate_zero_phase_iir.
        let short: Vec<f64> = (0..24).map(|n| (0.1 * (n as f64)).sin()).collect();
        let d_short = decimate_zero_phase_iir(&short, 3).unwrap();
        assert_eq!(d_short.len(), 8);
    }
}
