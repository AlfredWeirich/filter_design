//! Erweiterte Fensterfunktionen und optimale digitale FIR-Entwurfsverfahren:
//! * Fensterfunktionen: `Tukey`, `FlatTop`, `Gaussian`, `DolphChebyshev`
//! * Gewichtetes Least-Squares-FIR-Design ([`firls`], Typ I–IV)
//! * Parks-McClellan / Remez-Austauschverfahren mit baryzentrischer Interpolation
//!   ([`remez`], [`remez_with_config`], [`remezord`], Multi-Band, Hilbert, Differenzierer)
//! * Homomorphe Cepstrum-Minimalphasen-Faktorisierung ([`minimum_phase`])

use core::f64::consts::{PI, TAU};
use num_complex::Complex64;

use crate::digital::fir::{
    FirFilter, FirSymmetry, MAX_FIR_TAPS, mask_check_points, type1_mag_db_omega,
    validate_digital_band, validate_sample_rate,
};
use crate::error::{FilterError, FilterResult};
use crate::math::fft::fft_in_place;
use crate::order::{BandEdgesSpec, FilterMaskSpec};
#[allow(unused_imports)]
use crate::prelude::*;
use crate::zpk::mag_to_db;

/// Maximale Nachjustier-Schritte für `FirFilter::design_remez_from_mask`.
const MAX_REMEZ_MASK_REFINE_ITERS: usize = 24;

// ---------------------------------------------------------------------------
// Erweiterte Fensterfunktionen (Helfer für FirWindow::coefficients)
// ---------------------------------------------------------------------------

/// Prüft den Tukey-Formparameter `0.0 <= alpha <= 1.0`.
pub(crate) fn validate_tukey_alpha(alpha: f64) -> FilterResult<()> {
    if !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) {
        return Err(FilterError::InvalidParameter {
            name: "alpha",
            value: alpha,
            reason: "erfordert 0.0 <= alpha <= 1.0",
        });
    }
    Ok(())
}

/// Prüft die Gauß-Standardabweichung `std > 0.0`.
pub(crate) fn validate_gaussian_std(std: f64) -> FilterResult<()> {
    if !std.is_finite() || std <= 0.0 {
        return Err(FilterError::InvalidParameter {
            name: "std",
            value: std,
            reason: "erfordert endliche Standardabweichung > 0.0",
        });
    }
    Ok(())
}

/// Prüft die Dolph-Chebyshev-Nebenkeulendämpfung `0.0 < atten_db <= 300.0`.
pub(crate) fn validate_dolph_atten(atten_db: f64) -> FilterResult<()> {
    if !atten_db.is_finite() || atten_db <= 0.0 {
        return Err(FilterError::InvalidStopbandAttenuation(atten_db));
    }
    if atten_db > 300.0 {
        return Err(FilterError::InvalidParameter {
            name: "atten_db",
            value: atten_db,
            reason: "erfordert 0.0 < atten_db <= 300.0 dB",
        });
    }
    Ok(())
}

/// Symmetrisches Tukey-Fenster (abgeflachtes Kosinusfenster).
pub(crate) fn tukey_window(num_taps: usize, alpha: f64) -> Vec<f64> {
    if alpha <= 0.0 {
        return vec![1.0; num_taps];
    }
    let m = (num_taps - 1) as f64;
    let mut out = vec![0.0_f64; num_taps];
    let half_alpha = 0.5 * alpha;
    for (n, dst) in out.iter_mut().enumerate() {
        let x = (n as f64) / m;
        *dst = if x < half_alpha {
            0.5 * (1.0 + (PI * (2.0 * x / alpha - 1.0)).cos())
        } else if x <= 1.0 - half_alpha {
            1.0
        } else {
            0.5 * (1.0 + (PI * (2.0 * x / alpha - 2.0 / alpha + 1.0)).cos())
        };
    }
    enforce_even_window_symmetry(&mut out);
    out
}

/// Symmetrisches 5-Term-Flat-Top-Fenster (ISO/SciPy-Koeffizienten).
pub(crate) fn flattop_window(num_taps: usize) -> Vec<f64> {
    const A0: f64 = 0.215_578_95;
    const A1: f64 = 0.416_631_58;
    const A2: f64 = 0.277_263_158;
    const A3: f64 = 0.083_578_947;
    const A4: f64 = 0.006_947_368;

    let m = (num_taps - 1) as f64;
    let mut out = Vec::with_capacity(num_taps);
    for n in 0..num_taps {
        let theta = TAU * (n as f64) / m;
        let v = A0 - A1 * theta.cos() + A2 * (2.0 * theta).cos() - A3 * (3.0 * theta).cos()
            + A4 * (4.0 * theta).cos();
        out.push(v);
    }
    enforce_even_window_symmetry(&mut out);
    out
}

/// Symmetrisches Gauß-Fenster `exp(-0.5 * ((n - (N-1)/2) / std)^2)`.
pub(crate) fn gaussian_window(num_taps: usize, std: f64) -> Vec<f64> {
    let center = 0.5 * ((num_taps - 1) as f64);
    let mut out = Vec::with_capacity(num_taps);
    for n in 0..num_taps {
        let u = ((n as f64) - center) / std;
        out.push((-0.5 * u * u).exp());
    }
    enforce_even_window_symmetry(&mut out);
    out
}

/// Symmetrisches Dolph-Chebyshev-Fenster (equiripple Nebenkeulen bei `-atten_db`).
pub(crate) fn dolph_chebyshev_window(num_taps: usize, atten_db: f64) -> Vec<f64> {
    let p = (num_taps - 1) as f64;
    let r = 10.0_f64.powf(atten_db / 20.0);
    let beta = (r.acosh() / p).cosh();

    let mut w_spec = Vec::with_capacity(num_taps);
    for k in 0..num_taps {
        let xk = beta * (PI * (k as f64) / (num_taps as f64)).cos();
        let ak = chebyshev_poly(num_taps - 1, xk);
        let phase = -PI * (k as f64) * p / (num_taps as f64);
        let (s, c) = phase.sin_cos();
        w_spec.push(Complex64::new(ak * c, ak * s));
    }

    fft_in_place(&mut w_spec, true);
    let mut out: Vec<f64> = w_spec.into_iter().map(|z| z.re).collect();
    enforce_even_window_symmetry(&mut out);

    let max_val = out.iter().copied().fold(0.0_f64, |acc, v| acc.max(v.abs()));
    if max_val > 0.0 {
        // Auf positives Maximum normieren (Hauptkeule positiv).
        let peak = out
            .iter()
            .copied()
            .fold(0.0_f64, |best, v| if v.abs() > best.abs() { v } else { best });
        for v in &mut out {
            *v /= peak;
        }
    }
    out
}

#[inline]
fn enforce_even_window_symmetry(w: &mut [f64]) {
    let n = w.len();
    for i in 0..(n / 2) {
        let avg = 0.5 * (w[i] + w[n - 1 - i]);
        w[i] = avg;
        w[n - 1 - i] = avg;
    }
}

#[inline]
fn chebyshev_poly(order: usize, x: f64) -> f64 {
    let p = order as f64;
    if x.abs() <= 1.0 {
        (p * x.acos()).cos()
    } else if x > 1.0 {
        (p * x.acosh()).cosh()
    } else {
        let sign = if order.is_multiple_of(2) { 1.0 } else { -1.0 };
        sign * (p * (-x).acosh()).cosh()
    }
}

// ---------------------------------------------------------------------------
// Spezifikations- und Konfigurationstypen
// ---------------------------------------------------------------------------

/// Frequenzband-Spezifikation für [`firls`] und [`remez`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FirBandSpec {
    /// Untere Bandgrenze in Hz (`0.0 <= freq_start_hz < freq_end_hz <= fs / 2`).
    pub freq_start_hz: f64,
    /// Obere Bandgrenze in Hz.
    pub freq_end_hz: f64,
    /// Gewünschte Amplitude bei `freq_start_hz`.
    pub gain_start: f64,
    /// Gewünschte Amplitude bei `freq_end_hz`.
    pub gain_end: f64,
    /// Positives Bandgewicht (`> 0.0`) für die gewichtete Fehlerfunktion.
    pub weight: f64,
}

impl FirBandSpec {
    /// Erzeugt ein Band mit konstanter Zielamplitude und Gewicht.
    #[inline]
    pub fn flat(freq_start_hz: f64, freq_end_hz: f64, gain: f64, weight: f64) -> Self {
        Self {
            freq_start_hz,
            freq_end_hz,
            gain_start: gain,
            gain_end: gain,
            weight,
        }
    }

    /// Erzeugt ein Durchlassband mit Zielamplitude `1.0`.
    #[inline]
    pub fn passband(freq_start_hz: f64, freq_end_hz: f64, weight: f64) -> Self {
        Self::flat(freq_start_hz, freq_end_hz, 1.0, weight)
    }

    /// Erzeugt ein Sperrband mit Zielamplitude `0.0`.
    #[inline]
    pub fn stopband(freq_start_hz: f64, freq_end_hz: f64, weight: f64) -> Self {
        Self::flat(freq_start_hz, freq_end_hz, 0.0, weight)
    }

    /// Erzeugt ein Band mit linear verlaufender Zielamplitude (z. B. Differenzierer).
    #[inline]
    pub fn linear(
        freq_start_hz: f64,
        freq_end_hz: f64,
        gain_start: f64,
        gain_end: f64,
        weight: f64,
    ) -> Self {
        Self {
            freq_start_hz,
            freq_end_hz,
            gain_start,
            gain_end,
            weight,
        }
    }
}

/// Filtertyp für den Parks-McClellan-/Remez-Entwurf ([`remez_with_config`]).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum RemezType {
    /// Symmetrisches Linearphasen-Filter (Typ I/II: Tief-, Hoch-, Bandpass, Bandsperre, Multi-Band).
    Bandpass,
    /// Antisymmetrischer Differenzierer (Typ III/IV, `H(e^{jω}) ≈ +jω`).
    Differentiator,
    /// Antisymmetrischer Hilbert-Transformator (Typ III/IV, `H(e^{jω}) ≈ -j`).
    Hilbert,
}

/// Konfiguration für das Parks-McClellan-/Remez-Austauschverfahren.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RemezConfig {
    /// Filtertyp (Symmetrieklasse und gewünschte Phasendrehung).
    pub filter_type: RemezType,
    /// Dichte des Frequenzgitters pro Extremwert (`>= 4`, Standard `16`).
    pub grid_density: usize,
    /// Maximale Anzahl an Austausch-Iterationen (`>= 1`, Standard `128`).
    pub max_iter: usize,
}

impl Default for RemezConfig {
    fn default() -> Self {
        Self {
            filter_type: RemezType::Bandpass,
            grid_density: 16,
            max_iter: 128,
        }
    }
}

impl RemezConfig {
    /// Erzeugt eine Standard-Konfiguration für den gewünschten [`RemezType`].
    #[inline]
    pub fn new(filter_type: RemezType) -> Self {
        Self {
            filter_type,
            ..Self::default()
        }
    }

    /// Setzt die Gitterdichte (`>= 4`).
    #[inline]
    pub fn with_grid_density(mut self, grid_density: usize) -> Self {
        self.grid_density = grid_density;
        self
    }

    /// Setzt die maximale Iterationsanzahl (`>= 1`).
    #[inline]
    pub fn with_max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter;
        self
    }
}

/// Ergebnis der Herrmann-Rabiner-Chan-Ordnungsabschätzung ([`remezord`]).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RemezOrderEstimate {
    /// Geschätzte Tap-Zahl für den Equiripple-Entwurf.
    pub num_taps: usize,
    /// Abgeleitete Band-Spezifikationen inkl. optimierter Gewichtung.
    pub bands: Vec<FirBandSpec>,
}

/// Konfiguration für die homomorphe Minimalphasen-Transformation ([`minimum_phase`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MinimumPhaseConfig {
    /// Bei `false` bleibt `|H(e^{jω})|` erhalten (gleiche Tap-Zahl).
    /// Bei `true` wird die Quadratwurzel-Faktorisierung `sqrt(|H|)` mit halbierter Länge erzeugt.
    pub half_magnitude: bool,
    /// Optionale FFT-Größe (muss `>= num_taps` sein, wird auf die nächste Zweierpotenz aufgerundet).
    pub n_fft: Option<usize>,
}

impl Default for MinimumPhaseConfig {
    fn default() -> Self {
        Self::preserve_magnitude()
    }
}

impl MinimumPhaseConfig {
    /// Erhält den vollen Betragsgang `|H(e^{jω})|` bei gleicher Tap-Zahl.
    #[inline]
    pub fn preserve_magnitude() -> Self {
        Self {
            half_magnitude: false,
            n_fft: None,
        }
    }

    /// Erzeugt das halb-ordnige Quadratwurzelfilter mit Betragsgang `sqrt(|H(e^{jω})|)`.
    #[inline]
    pub fn half_order_sqrt() -> Self {
        Self {
            half_magnitude: true,
            n_fft: None,
        }
    }

    /// Legt eine benutzerdefinierte FFT-Länge für das Cepstrum fest.
    #[inline]
    pub fn with_n_fft(mut self, n_fft: usize) -> Self {
        self.n_fft = Some(n_fft);
        self
    }
}

// ---------------------------------------------------------------------------
// Band-Validierung
// ---------------------------------------------------------------------------

fn validate_bands(
    bands: &[FirBandSpec],
    sample_rate_hz: f64,
    symmetry: FirSymmetry,
    num_taps: usize,
) -> FilterResult<()> {
    validate_sample_rate(sample_rate_hz)?;
    if bands.is_empty() {
        return Err(FilterError::InvalidGridSize { count: 0, min: 1 });
    }
    let nyquist = 0.5 * sample_rate_hz;
    let even = num_taps.is_multiple_of(2);

    let mut prev_end = -1.0_f64;
    for (idx, b) in bands.iter().enumerate() {
        if !b.freq_start_hz.is_finite()
            || !b.freq_end_hz.is_finite()
            || b.freq_start_hz < 0.0
            || b.freq_end_hz > nyquist
            || b.freq_start_hz >= b.freq_end_hz
        {
            return Err(FilterError::InvalidBandEdges {
                low_hz: b.freq_start_hz,
                high_hz: b.freq_end_hz,
            });
        }
        if idx > 0 && b.freq_start_hz < prev_end {
            return Err(FilterError::InvalidBandEdges {
                low_hz: prev_end,
                high_hz: b.freq_start_hz,
            });
        }
        prev_end = b.freq_end_hz;

        if !b.gain_start.is_finite() || !b.gain_end.is_finite() {
            return Err(FilterError::InvalidCoefficients {
                context: "FirBandSpec (nicht-endliche Zielamplitude)",
            });
        }
        if !b.weight.is_finite() || b.weight <= 0.0 {
            return Err(FilterError::InvalidParameter {
                name: "weight",
                value: b.weight,
                reason: "erfordert endliches Bandgewicht > 0.0",
            });
        }

        // Strukturelle Nullstellen an DC (Typ III/IV) und Nyquist (Typ II/III).
        if symmetry == FirSymmetry::Antisymmetric && b.freq_start_hz == 0.0 && b.gain_start != 0.0 {
            return Err(FilterError::InvalidParameter {
                name: "gain_start",
                value: b.gain_start,
                reason: "antisymmetrisches FIR erfordert Amplitude 0 bei DC (0 Hz)",
            });
        }
        let has_nyquist_zero = (symmetry == FirSymmetry::Symmetric && even)
            || (symmetry == FirSymmetry::Antisymmetric && !even);
        if has_nyquist_zero && (b.freq_end_hz - nyquist).abs() <= 0.0 && b.gain_end != 0.0 {
            return Err(FilterError::InvalidParameter {
                name: "gain_end",
                value: b.gain_end,
                reason: "Typ-II/III-FIR erfordert Amplitude 0 bei Nyquist (fs / 2)",
            });
        }
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Gewichtetes Least-Squares-FIR-Design (firls, Typ I–IV)
// ---------------------------------------------------------------------------

/// Entwirft ein symmetrisches gewichtetes Least-Squares-FIR-Filter (Typ I für ungerade,
/// Typ II für gerade Tap-Zahl; `scipy.signal.firls`).
pub fn firls(
    num_taps: usize,
    bands: &[FirBandSpec],
    sample_rate_hz: f64,
) -> FilterResult<FirFilter> {
    firls_with_symmetry(num_taps, bands, FirSymmetry::Symmetric, sample_rate_hz)
}

/// Entwirft ein gewichtetes Least-Squares-FIR-Filter mit vorgegebener Symmetrieklasse
/// ([`FirSymmetry::Symmetric`] für Typ I/II oder [`FirSymmetry::Antisymmetric`] für Typ III/IV).
pub fn firls_with_symmetry(
    num_taps: usize,
    bands: &[FirBandSpec],
    symmetry: FirSymmetry,
    sample_rate_hz: f64,
) -> FilterResult<FirFilter> {
    if num_taps == 0 {
        return Err(FilterError::InvalidOrder(0));
    }
    if num_taps > MAX_FIR_TAPS {
        return Err(FilterError::OrderTooHigh {
            order: num_taps,
            max: MAX_FIR_TAPS,
        });
    }
    if symmetry == FirSymmetry::General {
        return Err(FilterError::InvalidParameter {
            name: "symmetry",
            value: 0.0,
            reason: "firls unterstützt nur Symmetric (Typ I/II) oder Antisymmetric (Typ III/IV)",
        });
    }
    if symmetry == FirSymmetry::Antisymmetric && num_taps < 2 {
        return Err(FilterError::InvalidOrder(num_taps));
    }
    validate_bands(bands, sample_rate_hz, symmetry, num_taps)?;

    let even = num_taps.is_multiple_of(2);
    let m = match (symmetry, even) {
        (FirSymmetry::Symmetric, false) => num_taps.div_ceil(2),
        (FirSymmetry::Symmetric, true) => num_taps / 2,
        (FirSymmetry::Antisymmetric, false) => (num_taps - 1) / 2,
        (FirSymmetry::Antisymmetric, true) => num_taps / 2,
        (FirSymmetry::General, _) => unreachable!(),
    };

    if m == 0 {
        return FirFilter::from_taps_with_symmetry(vec![0.0; num_taps], symmetry);
    }

    // Basisfrequenzen alpha_k:
    // Typ I: 0, 1, ..., m-1        | Typ II: 0.5, 1.5, ..., m-0.5
    // Typ III: 1, 2, ..., m        | Typ IV: 0.5, 1.5, ..., m-0.5
    let alpha_of = |k: usize| -> f64 {
        match (symmetry, even) {
            (FirSymmetry::Symmetric, false) => k as f64,
            (FirSymmetry::Antisymmetric, false) => (k + 1) as f64,
            (_, true) => (k as f64) + 0.5,
            (FirSymmetry::General, _) => unreachable!(),
        }
    };

    let mut q_mat = vec![0.0_f64; m * m];
    let mut rhs = vec![0.0_f64; m];
    let sign_hankel = if symmetry == FirSymmetry::Symmetric {
        1.0
    } else {
        -1.0
    };

    for band in bands {
        let w0 = TAU * band.freq_start_hz / sample_rate_hz;
        let w1 = TAU * band.freq_end_hz / sample_rate_hz;
        let w_sq = band.weight * band.weight;

        for r in 0..m {
            let ar = alpha_of(r);
            let int_d = if symmetry == FirSymmetry::Symmetric {
                integrate_linear_cos(ar, w0, w1, band.gain_start, band.gain_end)
            } else {
                integrate_linear_sin(ar, w0, w1, band.gain_start, band.gain_end)
            };
            rhs[r] += w_sq * int_d;

            for c in r..m {
                let ac = alpha_of(c);
                let q_val =
                    0.5 * (integrate_cos(ar - ac, w0, w1) + sign_hankel * integrate_cos(ar + ac, w0, w1));
                q_mat[r * m + c] += w_sq * q_val;
            }
        }
    }

    for r in 0..m {
        for c in 0..r {
            q_mat[r * m + c] = q_mat[c * m + r];
        }
    }

    let coeffs = solve_spd_or_pivoted(&q_mat, &rhs, m)?;
    let mut taps = vec![0.0_f64; num_taps];

    match (symmetry, even) {
        (FirSymmetry::Symmetric, false) => {
            let center = (num_taps - 1) / 2;
            taps[center] = coeffs[0];
            for (k, &ak) in coeffs.iter().enumerate().skip(1) {
                let half = 0.5 * ak;
                taps[center - k] = half;
                taps[center + k] = half;
            }
        }
        (FirSymmetry::Symmetric, true) => {
            let half_n = num_taps / 2;
            for (k, &ak) in coeffs.iter().enumerate() {
                let half = 0.5 * ak;
                taps[half_n - 1 - k] = half;
                taps[half_n + k] = half;
            }
        }
        (FirSymmetry::Antisymmetric, false) => {
            let center = (num_taps - 1) / 2;
            taps[center] = 0.0;
            for (k, &ak) in coeffs.iter().enumerate() {
                let dist = k + 1;
                let half = 0.5 * ak;
                taps[center - dist] = half;
                taps[center + dist] = -half;
            }
        }
        (FirSymmetry::Antisymmetric, true) => {
            let half_n = num_taps / 2;
            for (k, &ak) in coeffs.iter().enumerate() {
                let half = 0.5 * ak;
                taps[half_n - 1 - k] = half;
                taps[half_n + k] = -half;
            }
        }
        (FirSymmetry::General, _) => unreachable!(),
    }

    FirFilter::from_taps_with_symmetry(taps, symmetry)
}

#[inline]
fn integrate_cos(alpha: f64, w0: f64, w1: f64) -> f64 {
    let half = 0.5 * (w1 - w0);
    let mid = 0.5 * (w0 + w1);
    let ah = alpha * half;
    if ah.abs() < 1e-4 {
        let ah2 = ah * ah;
        let sinc = 1.0 - ah2 / 6.0 + ah2 * ah2 / 120.0;
        2.0 * half * sinc * (alpha * mid).cos()
    } else {
        2.0 * (alpha * mid).cos() * ah.sin() / alpha
    }
}

/// Auslöschungsfreies Integral $\int_{w_0}^{w_1} D(w) \cos(\alpha w)\,dw$ für lineares $D(w)$.
#[inline]
fn integrate_linear_cos(alpha: f64, w0: f64, w1: f64, d0: f64, d1: f64) -> f64 {
    let dw = w1 - w0;
    let half = 0.5 * dw;
    let mid = 0.5 * (w0 + w1);
    let d_mid = 0.5 * (d0 + d1);
    let slope = (d1 - d0) / dw;
    let ah = alpha * half;
    let (s_mid, c_mid) = (alpha * mid).sin_cos();

    if ah.abs() < 1e-3 {
        let ah2 = ah * ah;
        let sinc = 1.0 - ah2 / 6.0 + ah2 * ah2 / 120.0;
        let u_int =
            2.0 * half * half * half * alpha * (1.0 / 3.0 - ah2 / 30.0 + ah2 * ah2 / 840.0);
        d_mid * c_mid * (2.0 * half * sinc) - slope * s_mid * u_int
    } else {
        let (s_ah, c_ah) = ah.sin_cos();
        let c_term = d_mid * c_mid * (2.0 * s_ah / alpha);
        let u_int = 2.0 * (s_ah - ah * c_ah) / (alpha * alpha);
        c_term - slope * s_mid * u_int
    }
}

/// Auslöschungsfreies Integral $\int_{w_0}^{w_1} D(w) \sin(\alpha w)\,dw$ für lineares $D(w)$.
#[inline]
fn integrate_linear_sin(alpha: f64, w0: f64, w1: f64, d0: f64, d1: f64) -> f64 {
    let dw = w1 - w0;
    let half = 0.5 * dw;
    let mid = 0.5 * (w0 + w1);
    let d_mid = 0.5 * (d0 + d1);
    let slope = (d1 - d0) / dw;
    let ah = alpha * half;
    let (s_mid, c_mid) = (alpha * mid).sin_cos();

    if ah.abs() < 1e-3 {
        let ah2 = ah * ah;
        let sinc = 1.0 - ah2 / 6.0 + ah2 * ah2 / 120.0;
        let u_int =
            2.0 * half * half * half * alpha * (1.0 / 3.0 - ah2 / 30.0 + ah2 * ah2 / 840.0);
        d_mid * s_mid * (2.0 * half * sinc) + slope * c_mid * u_int
    } else {
        let (s_ah, c_ah) = ah.sin_cos();
        let s_term = d_mid * s_mid * (2.0 * s_ah / alpha);
        let u_int = 2.0 * (s_ah - ah * c_ah) / (alpha * alpha);
        s_term + slope * c_mid * u_int
    }
}

/// Löst $Q x = b$ über Cholesky-Faktorisierung mit Fallback auf Gauß-Elimination mit Teilpivotisierung.
fn solve_spd_or_pivoted(q_mat: &[f64], rhs: &[f64], n: usize) -> FilterResult<Vec<f64>> {
    // 1. Direkter Cholesky-Versuch (SPD-Gram-Matrix).
    if let Some(x) = try_cholesky_solve(q_mat, rhs, n) {
        return Ok(x);
    }

    // 2. Fallback: Gauß-Elimination mit Teilpivotisierung und leichter Diagonalregularisierung.
    let q_max = (0..n)
        .map(|i| q_mat[i * n + i].abs())
        .fold(0.0_f64, f64::max)
        .max(1.0);
    let mut a = q_mat.to_vec();
    for i in 0..n {
        a[i * n + i] += 1e-15 * q_max;
    }
    let mut b = rhs.to_vec();

    for col in 0..n {
        let mut pivot_row = col;
        let mut pivot_abs = a[col * n + col].abs();
        for row in (col + 1)..n {
            let v = a[row * n + col].abs();
            if v > pivot_abs {
                pivot_abs = v;
                pivot_row = row;
            }
        }
        if !pivot_abs.is_finite() || pivot_abs <= 1e-18 * q_max {
            return Err(FilterError::InvalidCoefficients {
                context: "firls: Gram-Matrix ist singulär (Bandbreite zu schmal)",
            });
        }
        if pivot_row != col {
            for k in col..n {
                a.swap(col * n + k, pivot_row * n + k);
            }
            b.swap(col, pivot_row);
        }
        let piv = a[col * n + col];
        for row in (col + 1)..n {
            let factor = a[row * n + col] / piv;
            if factor == 0.0 {
                continue;
            }
            a[row * n + col] = 0.0;
            for k in (col + 1)..n {
                a[row * n + k] -= factor * a[col * n + k];
            }
            b[row] -= factor * b[col];
        }
    }

    let mut x = vec![0.0_f64; n];
    for row in (0..n).rev() {
        let mut sum = b[row];
        for k in (row + 1)..n {
            sum -= a[row * n + k] * x[k];
        }
        let val = sum / a[row * n + row];
        if !val.is_finite() {
            return Err(FilterError::InvalidCoefficients {
                context: "firls: Lösung enthält nicht-endliche Werte",
            });
        }
        x[row] = val;
    }
    Ok(x)
}

fn try_cholesky_solve(q_mat: &[f64], rhs: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut l = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = q_mat[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 1e-18 {
                    return None;
                }
                l[i * n + j] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }

    let mut y = vec![0.0_f64; n];
    for i in 0..n {
        let mut sum = rhs[i];
        for k in 0..i {
            sum -= l[i * n + k] * y[k];
        }
        y[i] = sum / l[i * n + i];
    }

    let mut x = vec![0.0_f64; n];
    for i in (0..n).rev() {
        let mut sum = y[i];
        for k in (i + 1)..n {
            sum -= l[k * n + i] * x[k];
        }
        let v = sum / l[i * n + i];
        if !v.is_finite() {
            return None;
        }
        x[i] = v;
    }
    Some(x)
}

// ---------------------------------------------------------------------------
// Parks-McClellan / Baryzentrischer Remez-Austausch (remez, remezord)
// ---------------------------------------------------------------------------

/// Entwirft ein optimales Equiripple-Linearphasen-FIR-Filter (`RemezType::Bandpass`,
/// Typ I/II; `scipy.signal.remez`).
pub fn remez(
    num_taps: usize,
    bands: &[FirBandSpec],
    sample_rate_hz: f64,
) -> FilterResult<FirFilter> {
    remez_with_config(num_taps, bands, sample_rate_hz, RemezConfig::default())
}

/// Entwirft ein optimales Equiripple-FIR-Filter mittels baryzentrischem Remez-Austausch
/// (unterstützt `Bandpass`, `Differentiator` und `Hilbert` für Typ I–IV).
pub fn remez_with_config(
    num_taps: usize,
    bands: &[FirBandSpec],
    sample_rate_hz: f64,
    config: RemezConfig,
) -> FilterResult<FirFilter> {
    if config.grid_density < 4 {
        return Err(FilterError::InvalidGridSize {
            count: config.grid_density,
            min: 4,
        });
    }
    if config.max_iter == 0 {
        return Err(FilterError::InvalidOrder(0));
    }
    if num_taps == 0 {
        return Err(FilterError::InvalidOrder(0));
    }
    if num_taps > MAX_FIR_TAPS {
        return Err(FilterError::OrderTooHigh {
            order: num_taps,
            max: MAX_FIR_TAPS,
        });
    }

    let symmetry = match config.filter_type {
        RemezType::Bandpass => FirSymmetry::Symmetric,
        RemezType::Differentiator | RemezType::Hilbert => FirSymmetry::Antisymmetric,
    };
    if symmetry == FirSymmetry::Antisymmetric && num_taps < 2 {
        return Err(FilterError::InvalidOrder(num_taps));
    }
    validate_bands(bands, sample_rate_hz, symmetry, num_taps)?;

    let even = num_taps.is_multiple_of(2);
    let r = match (symmetry, even) {
        (FirSymmetry::Symmetric, false) => num_taps.div_ceil(2),
        (FirSymmetry::Symmetric, true) => num_taps / 2,
        (FirSymmetry::Antisymmetric, _) => num_taps / 2,
        (FirSymmetry::General, _) => unreachable!(),
    };
    if r == 0 {
        return FirFilter::from_taps_with_symmetry(vec![0.0; num_taps], symmetry);
    }

    let q_fn = |w: f64| -> f64 {
        match (symmetry, even) {
            (FirSymmetry::Symmetric, false) => 1.0,
            (FirSymmetry::Symmetric, true) => (0.5 * w).cos(),
            (FirSymmetry::Antisymmetric, false) => w.sin(),
            (FirSymmetry::Antisymmetric, true) => (0.5 * w).sin(),
            (FirSymmetry::General, _) => unreachable!(),
        }
    };

    // Dichtes Frequenzgitter je Band erstellen und Bandgrenzen merken.
    let total_w: f64 = bands
        .iter()
        .map(|b| TAU * (b.freq_end_hz - b.freq_start_hz) / sample_rate_hz)
        .sum();
    let target_pts = (config.grid_density * r).max(64) as f64;
    let dw = (total_w / target_pts).min(PI / target_pts);

    let mut grid_w = Vec::new();
    let mut grid_d = Vec::new();
    let mut grid_wt = Vec::new();
    let mut band_ranges: Vec<(usize, usize)> = Vec::with_capacity(bands.len());

    let has_dc_zero = symmetry == FirSymmetry::Antisymmetric;
    let has_nyq_zero = (symmetry == FirSymmetry::Symmetric && even)
        || (symmetry == FirSymmetry::Antisymmetric && !even);

    for b in bands {
        let w0 = TAU * b.freq_start_hz / sample_rate_hz;
        let w1 = TAU * b.freq_end_hz / sample_rate_hz;
        let mut w_start = w0;
        let mut w_end = w1;

        if has_dc_zero && w_start < 1e-9 {
            w_start = (0.5 * dw).min(0.25 * w1);
        }
        if has_nyq_zero && (PI - w_end) < 1e-9 {
            w_end = (PI - 0.5 * dw).max(0.75 * PI + 0.25 * w0);
        }

        let n_pts = (((w_end - w_start) / dw).ceil() as usize + 1).max(8);
        let start_idx = grid_w.len();
        let is_nonzero_band = b.gain_start.abs().max(b.gain_end.abs()) > 1e-12;

        for k in 0..n_pts {
            let w = w_start + (w_end - w_start) * (k as f64) / ((n_pts - 1) as f64);
            let frac = if w1 > w0 { (w - w0) / (w1 - w0) } else { 0.0 };
            let d = b.gain_start + (b.gain_end - b.gain_start) * frac;
            let eff_wt = if config.filter_type == RemezType::Differentiator && is_nonzero_band {
                b.weight / (w / PI).max(1e-5)
            } else {
                b.weight
            };
            let qw = q_fn(w);
            grid_w.push(w);
            grid_d.push(d / qw);
            grid_wt.push(eff_wt * qw);
        }
        band_ranges.push((start_idx, grid_w.len()));
    }

    let ng = grid_w.len();
    if ng < r + 1 {
        return Err(FilterError::InvalidGridSize {
            count: ng,
            min: r + 1,
        });
    }
    let grid_x: Vec<f64> = grid_w.iter().map(|&w| w.cos()).collect();

    // Leicht asymmetrische Initialisierung vermeidet Paritäts-Entartung (z. B. Hilbert N = 4k + 3).
    let mut ext = Vec::with_capacity(r + 1);
    for i in 0..=r {
        let idx = (((i as f64) + 0.23) * ((ng - 1) as f64) / ((r as f64) + 0.61)).round() as usize;
        let idx = idx.min(ng - 1);
        ext.push(idx);
    }
    for i in 1..=r {
        if ext[i] <= ext[i - 1] {
            ext[i] = ext[i - 1] + 1;
        }
    }
    if ext[r] >= ng {
        ext[r] = ng - 1;
        for i in (0..r).rev() {
            if ext[i] >= ext[i + 1] {
                ext[i] = ext[i + 1] - 1;
            }
        }
    }

    let mut converged = false;
    let mut final_xs = Vec::with_capacity(r);
    let mut final_gamma = Vec::with_capacity(r);
    let mut final_y = Vec::with_capacity(r);

    let mut ln_b = vec![0.0_f64; r + 1];
    let mut beta = vec![0.0_f64; r + 1];
    let mut err = vec![0.0_f64; ng];

    for _ in 0..config.max_iter {
        let xs: Vec<f64> = ext.iter().map(|&idx| grid_x[idx]).collect();

        // Logarithmisch skalierte baryzentrische Gewichte (über-/unterlaufsicher für hohes r).
        let mut mx_ln = f64::NEG_INFINITY;
        for i in 0..=r {
            let mut s = 0.0_f64;
            for j in 0..=r {
                if i != j {
                    let diff = (xs[i] - xs[j]).abs().max(f64::MIN_POSITIVE);
                    s -= diff.ln();
                }
            }
            ln_b[i] = s;
            if s > mx_ln {
                mx_ln = s;
            }
        }
        for i in 0..=r {
            let sign = if i.is_multiple_of(2) { 1.0 } else { -1.0 };
            beta[i] = sign * (ln_b[i] - mx_ln).exp();
        }

        let mut num_d = 0.0_f64;
        let mut den_d = 0.0_f64;
        for i in 0..=r {
            let sign = if i.is_multiple_of(2) { 1.0 } else { -1.0 };
            let idx = ext[i];
            num_d += beta[i] * grid_d[idx];
            den_d += beta[i] * sign / grid_wt[idx];
        }
        if !den_d.is_finite() || den_d == 0.0 {
            return Err(FilterError::ConvergenceFailure {
                context: "FirFilter::design_remez (baryzentrischer Nenner Null)",
                iterations: config.max_iter,
            });
        }
        let delta = num_d / den_d;

        let xr = xs[r];
        final_xs.clear();
        final_gamma.clear();
        final_y.clear();
        for i in 0..r {
            let sign = if i.is_multiple_of(2) { 1.0 } else { -1.0 };
            final_xs.push(xs[i]);
            final_gamma.push(beta[i] * (xs[i] - xr));
            final_y.push(grid_d[ext[i]] - sign * delta / grid_wt[ext[i]]);
        }

        let mut max_abs_err = 0.0_f64;
        for g in 0..ng {
            let px = eval_barycentric(grid_x[g], &final_xs, &final_gamma, &final_y);
            let e = grid_wt[g] * (grid_d[g] - px);
            err[g] = e;
            let ae = e.abs();
            if ae > max_abs_err {
                max_abs_err = ae;
            }
        }

        // Bandweise lokale Extrema sammeln (jede Bandkante ist einseitiges Randextremum).
        let mut cand: Vec<usize> = Vec::with_capacity(r + 4);
        for &(start, end) in &band_ranges {
            let len = end - start;
            if len == 0 {
                continue;
            }
            for g in start..end {
                let e = err[g];
                let is_ext = if len == 1 {
                    true
                } else if g == start {
                    (e >= 0.0 && e >= err[g + 1]) || (e < 0.0 && e <= err[g + 1])
                } else if g + 1 == end {
                    (e >= 0.0 && e >= err[g - 1]) || (e < 0.0 && e <= err[g - 1])
                } else {
                    (e >= 0.0
                        && e >= err[g - 1]
                        && e >= err[g + 1]
                        && (e > err[g - 1] || e > err[g + 1]))
                        || (e < 0.0
                            && e <= err[g - 1]
                            && e <= err[g + 1]
                            && (e < err[g - 1] || e < err[g + 1]))
                };
                if is_ext {
                    if let Some(&last) = cand.last()
                        && (err[last] >= 0.0) == (e >= 0.0)
                    {
                        if e.abs() > err[last].abs()
                            && let Some(slot) = cand.last_mut()
                        {
                            *slot = g;
                        }
                    } else {
                        cand.push(g);
                    }
                }
            }
        }

        trim_extrema_pmc(&mut cand, &err, r + 1);

        let abs_delta = delta.abs();
        if (max_abs_err - abs_delta) <= 1e-9 * abs_delta.max(1e-12) {
            converged = true;
            break;
        }
        if cand.len() < r + 1 {
            break;
        }
        if cand == ext {
            converged = (max_abs_err - abs_delta) <= 1e-6 * abs_delta.max(1e-12);
            break;
        }
        ext = cand;
    }

    if !converged {
        return Err(FilterError::ConvergenceFailure {
            context: "FirFilter::design_remez",
            iterations: config.max_iter,
        });
    }

    // Koeffizienten über exakte N-Punkt-IFFT von H(e^{j 2π m / N}) rekonstruieren.
    let mut h_spec = vec![Complex64::new(0.0, 0.0); num_taps];
    let tau = 0.5 * ((num_taps - 1) as f64);
    for m in 0..=(num_taps / 2) {
        let wm = TAU * (m as f64) / (num_taps as f64);
        let amp = q_fn(wm) * eval_barycentric(wm.cos(), &final_xs, &final_gamma, &final_y);
        let (sp, cp) = (-wm * tau).sin_cos();
        let phase = Complex64::new(cp, sp);
        let val = match config.filter_type {
            RemezType::Bandpass => phase * amp,
            RemezType::Differentiator => Complex64::new(0.0, amp) * phase,
            RemezType::Hilbert => Complex64::new(0.0, -amp) * phase,
        };
        h_spec[m] = val;
        if m > 0 && 2 * m != num_taps {
            h_spec[num_taps - m] = val.conj();
        }
    }
    if even {
        let nyq_idx = num_taps / 2;
        if config.filter_type == RemezType::Bandpass {
            h_spec[nyq_idx] = Complex64::new(0.0, 0.0);
        } else {
            h_spec[nyq_idx] = Complex64::new(h_spec[nyq_idx].re, 0.0);
        }
    }

    fft_in_place(&mut h_spec, true);
    let mut taps: Vec<f64> = h_spec.into_iter().map(|z| z.re).collect();

    // Exakte Symmetrie / Antisymmetrie erzwingen.
    for i in 0..(num_taps / 2) {
        match symmetry {
            FirSymmetry::Symmetric => {
                let avg = 0.5 * (taps[i] + taps[num_taps - 1 - i]);
                taps[i] = avg;
                taps[num_taps - 1 - i] = avg;
            }
            FirSymmetry::Antisymmetric => {
                let avg = 0.5 * (taps[i] - taps[num_taps - 1 - i]);
                taps[i] = avg;
                taps[num_taps - 1 - i] = -avg;
            }
            FirSymmetry::General => unreachable!(),
        }
    }
    if symmetry == FirSymmetry::Antisymmetric && !even {
        taps[num_taps / 2] = 0.0;
    }

    FirFilter::from_taps_with_symmetry(taps, symmetry)
}

/// Kürzt überzählige alternierende Extrema nach Parks-McClellan (1972):
/// bei `>= 2` Überschuss wird das betragskleinste Extremum samt kleinerem Nachbarn entfernt,
/// sodass die strenge Vorzeichenalternation und alle größten Spitzen erhalten bleiben.
fn trim_extrema_pmc(cand: &mut Vec<usize>, err: &[f64], target: usize) {
    while cand.len() > target {
        let extra = cand.len() - target;
        if extra >= 2 {
            let mut j_min = 0usize;
            let mut min_abs = err[cand[0]].abs();
            for (j, &idx) in cand.iter().enumerate().skip(1) {
                let a = err[idx].abs();
                if a < min_abs {
                    min_abs = a;
                    j_min = j;
                }
            }
            if j_min == 0 {
                cand.remove(0);
            } else if j_min + 1 == cand.len() {
                cand.pop();
            } else if err[cand[j_min - 1]].abs() <= err[cand[j_min + 1]].abs() {
                cand.remove(j_min);
                cand.remove(j_min - 1);
            } else {
                cand.remove(j_min + 1);
                cand.remove(j_min);
            }
        } else if err[cand[0]].abs() <= err[cand[cand.len() - 1]].abs() {
            cand.remove(0);
        } else {
            cand.pop();
        }
    }
}

#[inline]
fn eval_barycentric(x: f64, xs: &[f64], gamma: &[f64], y: &[f64]) -> f64 {
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for i in 0..xs.len() {
        let diff = x - xs[i];
        if diff.abs() <= 1e-14 {
            return y[i];
        }
        let t = gamma[i] / diff;
        num += t * y[i];
        den += t;
    }
    num / den
}

/// Schätzt die benötigte Tap-Zahl für ein Equiripple-FIR-Filter nach Herrmann-Rabiner-Chan (1973)
/// anhand von Übergangsbreite und maximalen linearen Abweichungen `delta_pass` / `delta_stop`.
pub fn remezord_bands(
    transition_width_hz: f64,
    delta_pass: f64,
    delta_stop: f64,
    sample_rate_hz: f64,
) -> FilterResult<usize> {
    validate_sample_rate(sample_rate_hz)?;
    let nyquist = 0.5 * sample_rate_hz;
    if !transition_width_hz.is_finite()
        || transition_width_hz <= 0.0
        || transition_width_hz >= nyquist
    {
        return Err(FilterError::InvalidCutoff {
            cutoff_hz: transition_width_hz,
            nyquist_hz: nyquist,
        });
    }
    if !delta_pass.is_finite() || delta_pass <= 0.0 || delta_pass >= 1.0 {
        return Err(FilterError::InvalidParameter {
            name: "delta_pass",
            value: delta_pass,
            reason: "erfordert 0.0 < delta_pass < 1.0",
        });
    }
    if !delta_stop.is_finite() || delta_stop <= 0.0 || delta_stop >= 1.0 {
        return Err(FilterError::InvalidParameter {
            name: "delta_stop",
            value: delta_stop,
            reason: "erfordert 0.0 < delta_stop < 1.0",
        });
    }

    let df = transition_width_hz / sample_rate_hz;
    let lp = delta_pass.log10();
    let ls = delta_stop.log10();

    let d_inf = (0.005_309 * lp * lp + 0.071_14 * lp - 0.476_1) * ls
        - (0.002_66 * lp * lp + 0.594_1 * lp + 0.427_8);
    let f_k = 11.012_17 + 0.512_44 * (lp - ls);
    let order = ((d_inf - f_k * df * df) / df).ceil().max(2.0) as usize;
    let num_taps = order.saturating_add(1);
    if num_taps > MAX_FIR_TAPS {
        return Err(FilterError::OrderTooHigh {
            order: num_taps,
            max: MAX_FIR_TAPS,
        });
    }
    Ok(num_taps)
}

/// Schätzt minimale Equiripple-Tap-Zahl und Band-Spezifikationen für eine digitale [`FilterMaskSpec`].
pub fn remezord(spec: &FilterMaskSpec) -> FilterResult<RemezOrderEstimate> {
    let fs = spec.sample_rate_hz.ok_or(FilterError::MissingSampleRate)?;
    validate_sample_rate(fs)?;
    if !spec.gpass_db.is_finite()
        || !spec.gstop_db.is_finite()
        || spec.gpass_db <= 0.0
        || spec.gpass_db >= spec.gstop_db
    {
        return Err(FilterError::InvalidRippleSpec {
            gpass_db: spec.gpass_db,
            gstop_db: spec.gstop_db,
        });
    }

    let nyquist = 0.5 * fs;
    let hi_p = 10.0_f64.powf(spec.gpass_db / 20.0);
    let lo_p = 10.0_f64.powf(-spec.gpass_db / 20.0);
    let d_pass = 0.5 * (hi_p + lo_p);
    let delta_p_abs = 0.5 * (hi_p - lo_p);
    let delta_p_rel = (hi_p - 1.0) / (hi_p + 1.0);
    let delta_s_abs = 10.0_f64.powf(-spec.gstop_db / 20.0);
    let delta_s_rel = delta_s_abs / d_pass;
    let stop_weight = delta_p_abs / delta_s_abs;

    let (bands, transition_hz, force_odd) = match spec.edges {
        BandEdgesSpec::Lowpass { pass_hz, stop_hz } => {
            if !pass_hz.is_finite()
                || !stop_hz.is_finite()
                || pass_hz <= 0.0
                || pass_hz >= stop_hz
                || stop_hz >= nyquist
            {
                return Err(FilterError::InvalidBandEdges {
                    low_hz: pass_hz,
                    high_hz: stop_hz,
                });
            }
            (
                vec![
                    FirBandSpec::flat(0.0, pass_hz, d_pass, 1.0),
                    FirBandSpec::stopband(stop_hz, nyquist, stop_weight),
                ],
                stop_hz - pass_hz,
                false,
            )
        }
        BandEdgesSpec::Highpass { stop_hz, pass_hz } => {
            if !stop_hz.is_finite()
                || !pass_hz.is_finite()
                || stop_hz <= 0.0
                || stop_hz >= pass_hz
                || pass_hz >= nyquist
            {
                return Err(FilterError::InvalidBandEdges {
                    low_hz: stop_hz,
                    high_hz: pass_hz,
                });
            }
            (
                vec![
                    FirBandSpec::stopband(0.0, stop_hz, stop_weight),
                    FirBandSpec::flat(pass_hz, nyquist, d_pass, 1.0),
                ],
                pass_hz - stop_hz,
                true,
            )
        }
        BandEdgesSpec::Bandpass {
            stop_low_hz,
            pass_low_hz,
            pass_high_hz,
            stop_high_hz,
        } => {
            if !stop_low_hz.is_finite()
                || !pass_low_hz.is_finite()
                || !pass_high_hz.is_finite()
                || !stop_high_hz.is_finite()
                || stop_low_hz <= 0.0
                || stop_low_hz >= pass_low_hz
                || pass_low_hz >= pass_high_hz
                || pass_high_hz >= stop_high_hz
                || stop_high_hz >= nyquist
            {
                return Err(FilterError::InvalidBandEdges {
                    low_hz: stop_low_hz,
                    high_hz: stop_high_hz,
                });
            }
            (
                vec![
                    FirBandSpec::stopband(0.0, stop_low_hz, stop_weight),
                    FirBandSpec::flat(pass_low_hz, pass_high_hz, d_pass, 1.0),
                    FirBandSpec::stopband(stop_high_hz, nyquist, stop_weight),
                ],
                (pass_low_hz - stop_low_hz).min(stop_high_hz - pass_high_hz),
                false,
            )
        }
        BandEdgesSpec::Bandstop {
            pass_low_hz,
            stop_low_hz,
            stop_high_hz,
            pass_high_hz,
        } => {
            if !pass_low_hz.is_finite()
                || !stop_low_hz.is_finite()
                || !stop_high_hz.is_finite()
                || !pass_high_hz.is_finite()
                || pass_low_hz <= 0.0
                || pass_low_hz >= stop_low_hz
                || stop_low_hz >= stop_high_hz
                || stop_high_hz >= pass_high_hz
                || pass_high_hz >= nyquist
            {
                return Err(FilterError::InvalidBandEdges {
                    low_hz: pass_low_hz,
                    high_hz: pass_high_hz,
                });
            }
            (
                vec![
                    FirBandSpec::flat(0.0, pass_low_hz, d_pass, 1.0),
                    FirBandSpec::stopband(stop_low_hz, stop_high_hz, stop_weight),
                    FirBandSpec::flat(pass_high_hz, nyquist, d_pass, 1.0),
                ],
                (stop_low_hz - pass_low_hz).min(pass_high_hz - stop_high_hz),
                true,
            )
        }
    };

    let mut num_taps = remezord_bands(transition_hz, delta_p_rel, delta_s_rel, fs)?;
    if force_odd && num_taps.is_multiple_of(2) {
        num_taps = num_taps.saturating_add(1);
    }
    if num_taps > MAX_FIR_TAPS {
        return Err(FilterError::OrderTooHigh {
            order: num_taps,
            max: MAX_FIR_TAPS,
        });
    }

    Ok(RemezOrderEstimate { num_taps, bands })
}

// ---------------------------------------------------------------------------
// Homomorphe Cepstrum-Minimalphasen-Faktorisierung
// ---------------------------------------------------------------------------

/// Wandelt ein FIR-Filter mittels homomorpher Cepstrum-Faktorisierung in ein
/// minimalphasiges FIR-Filter mit gleichem Betragsgang um.
pub fn minimum_phase(fir: &FirFilter) -> FilterResult<FirFilter> {
    minimum_phase_with_config(fir, MinimumPhaseConfig::default())
}

/// Wandelt ein FIR-Filter gemäß [`MinimumPhaseConfig`] in ein minimalphasiges FIR-Filter um
/// (`preserve_magnitude` oder `half_order_sqrt`).
pub fn minimum_phase_with_config(
    fir: &FirFilter,
    config: MinimumPhaseConfig,
) -> FilterResult<FirFilter> {
    let taps = fir.taps();
    let n = taps.len();
    if n == 1 {
        return FirFilter::from_taps(vec![taps[0].abs()]);
    }

    let n_fft = match config.n_fft {
        Some(custom) => {
            if custom < n {
                return Err(FilterError::InvalidGridSize {
                    count: custom,
                    min: n,
                });
            }
            custom.max(4).next_power_of_two()
        }
        None => (256usize.saturating_mul(n))
            .clamp(4_096, 65_536)
            .next_power_of_two(),
    };

    let mut buf = vec![Complex64::new(0.0, 0.0); n_fft];
    for (dst, &h) in buf.iter_mut().zip(taps.iter()) {
        dst.re = h;
    }

    fft_in_place(&mut buf, false);
    let m_max = buf.iter().map(|z| z.norm()).fold(0.0_f64, f64::max);
    if m_max == 0.0 {
        let out_len = if config.half_magnitude {
            n.div_ceil(2)
        } else {
            n
        };
        return FirFilter::from_taps(vec![0.0; out_len]);
    }

    let eps_sq = (1e-10 * m_max).powi(2);
    let scale = if config.half_magnitude { 0.25 } else { 0.5 };
    for bin in &mut buf {
        let mag_sq = bin.norm_sqr();
        *bin = Complex64::new(scale * (mag_sq + eps_sq).ln(), 0.0);
    }

    // Reelles Cepstrum und kausale Minimalphasen-Faltung.
    fft_in_place(&mut buf, true);
    let half = n_fft / 2;
    for bin in &mut buf[1..half] {
        *bin *= 2.0;
    }
    for bin in &mut buf[(half + 1)..n_fft] {
        *bin = Complex64::new(0.0, 0.0);
    }

    // Zurück in den Frequenzbereich, exponentieren und ins Zeitbereichsfilter transformieren.
    fft_in_place(&mut buf, false);
    for bin in &mut buf {
        *bin = bin.exp();
    }
    fft_in_place(&mut buf, true);

    let out_len = if config.half_magnitude {
        n.div_ceil(2)
    } else {
        n
    };
    let out: Vec<f64> = buf.into_iter().take(out_len).map(|z| z.re).collect();
    FirFilter::from_taps(out)
}

// ---------------------------------------------------------------------------
// Komfort-Methoden direkt auf FirFilter
// ---------------------------------------------------------------------------

impl FirFilter {
    /// Entwirft ein symmetrisches gewichtetes Least-Squares-FIR-Filter ([`firls`]).
    pub fn design_ls(
        num_taps: usize,
        bands: &[FirBandSpec],
        sample_rate_hz: f64,
    ) -> FilterResult<Self> {
        firls(num_taps, bands, sample_rate_hz)
    }

    /// Entwirft ein gewichtetes Least-Squares-FIR-Filter mit expliziter [`FirSymmetry`].
    pub fn design_ls_with_symmetry(
        num_taps: usize,
        bands: &[FirBandSpec],
        symmetry: FirSymmetry,
        sample_rate_hz: f64,
    ) -> FilterResult<Self> {
        firls_with_symmetry(num_taps, bands, symmetry, sample_rate_hz)
    }

    /// Entwirft ein optimales Equiripple-Linearphasen-FIR-Filter ([`remez`]).
    pub fn design_remez(
        num_taps: usize,
        bands: &[FirBandSpec],
        sample_rate_hz: f64,
    ) -> FilterResult<Self> {
        remez(num_taps, bands, sample_rate_hz)
    }

    /// Entwirft ein optimales Equiripple-FIR-Filter mit expliziter [`RemezConfig`].
    pub fn design_remez_with_config(
        num_taps: usize,
        bands: &[FirBandSpec],
        sample_rate_hz: f64,
        config: RemezConfig,
    ) -> FilterResult<Self> {
        remez_with_config(num_taps, bands, sample_rate_hz, config)
    }

    /// Entwirft ein optimales Equiripple-FIR-Filter direkt aus einer digitalen [`FilterMaskSpec`]
    /// (Herrmann-Schätzung [`remezord`] + dichte Masken-Nachprüfung).
    pub fn design_remez_from_mask(
        spec: &FilterMaskSpec,
    ) -> FilterResult<(RemezOrderEstimate, Self)> {
        let mut est = remezord(spec)?;
        let fs = spec.sample_rate_hz.ok_or(FilterError::MissingSampleRate)?;
        let nyquist = 0.5 * fs;
        let (transition_hz, force_odd) = match spec.edges {
            BandEdgesSpec::Lowpass { pass_hz, stop_hz } => (stop_hz - pass_hz, false),
            BandEdgesSpec::Highpass { stop_hz, pass_hz } => (pass_hz - stop_hz, true),
            BandEdgesSpec::Bandpass {
                stop_low_hz,
                pass_low_hz,
                pass_high_hz,
                stop_high_hz,
            } => (
                (pass_low_hz - stop_low_hz).min(stop_high_hz - pass_high_hz),
                false,
            ),
            BandEdgesSpec::Bandstop {
                pass_low_hz,
                stop_low_hz,
                stop_high_hz,
                pass_high_hz,
            } => (
                (stop_low_hz - pass_low_hz).min(pass_high_hz - stop_high_hz),
                true,
            ),
        };
        let step = if force_odd { 2 } else { 1 };

        for _ in 0..MAX_REMEZ_MASK_REFINE_ITERS {
            let filter = remez(est.num_taps, &est.bands, fs)?;
            let checks = mask_check_points(spec.edges, transition_hz, nyquist, est.num_taps);
            let eval_db = |f_hz: f64| {
                let w = PI * f_hz / nyquist;
                if filter.num_taps() % 2 == 1 {
                    type1_mag_db_omega(filter.taps(), w)
                } else {
                    mag_to_db(filter.freq_response(w).norm())
                }
            };

            let pass_ok = checks
                .pass_edges
                .iter()
                .chain(&checks.pass_interior)
                .all(|&f| (-spec.gpass_db..=spec.gpass_db).contains(&eval_db(f)));
            let stop_ok = checks
                .stop_edges
                .iter()
                .chain(&checks.stop_interior)
                .all(|&f| eval_db(f) <= -spec.gstop_db);

            if pass_ok && stop_ok {
                return Ok((est, filter));
            }

            let next_taps = est.num_taps.saturating_add(step);
            if next_taps > MAX_FIR_TAPS {
                return Err(FilterError::OrderTooHigh {
                    order: next_taps,
                    max: MAX_FIR_TAPS,
                });
            }
            est.num_taps = next_taps;
        }

        Err(FilterError::ConvergenceFailure {
            context: "FirFilter::design_remez_from_mask",
            iterations: MAX_REMEZ_MASK_REFINE_ITERS,
        })
    }

    /// Entwirft einen equiripple Hilbert-Transformator (`H(e^{jω}) ≈ -j` auf `[low_hz, high_hz]`).
    pub fn hilbert(
        num_taps: usize,
        low_hz: f64,
        high_hz: f64,
        sample_rate_hz: f64,
    ) -> FilterResult<Self> {
        validate_sample_rate(sample_rate_hz)?;
        validate_digital_band(low_hz, high_hz, 0.5 * sample_rate_hz)?;
        let bands = [FirBandSpec::flat(low_hz, high_hz, 1.0, 1.0)];
        remez_with_config(
            num_taps,
            &bands,
            sample_rate_hz,
            RemezConfig::new(RemezType::Hilbert),
        )
    }

    /// Entwirft einen equiripple Differenzierer (`H(e^{jω}) ≈ +jω` auf `[0, pass_end_hz]`).
    pub fn differentiator(
        num_taps: usize,
        pass_end_hz: f64,
        sample_rate_hz: f64,
    ) -> FilterResult<Self> {
        validate_sample_rate(sample_rate_hz)?;
        let nyquist = 0.5 * sample_rate_hz;
        if !pass_end_hz.is_finite() || pass_end_hz <= 0.0 || pass_end_hz > nyquist {
            return Err(FilterError::InvalidCutoff {
                cutoff_hz: pass_end_hz,
                nyquist_hz: nyquist,
            });
        }
        let w_end = TAU * pass_end_hz / sample_rate_hz;
        let bands = [FirBandSpec::linear(0.0, pass_end_hz, 0.0, w_end, 1.0)];
        remez_with_config(
            num_taps,
            &bands,
            sample_rate_hz,
            RemezConfig::new(RemezType::Differentiator),
        )
    }

    /// Wandelt dieses FIR-Filter in seine minimalphasige Variante mit identischem Betragsgang um.
    pub fn to_minimum_phase(&self) -> FilterResult<Self> {
        minimum_phase(self)
    }

    /// Wandelt dieses FIR-Filter gemäß [`MinimumPhaseConfig`] in ein minimalphasiges Filter um.
    pub fn to_minimum_phase_with_config(
        &self,
        config: MinimumPhaseConfig,
    ) -> FilterResult<Self> {
        minimum_phase_with_config(self, config)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::digital::fir::FirWindow;
    use crate::math::poly::Poly;
    use approx::assert_abs_diff_eq;

    #[test]
    fn extended_windows_satisfy_symmetry_and_chebyshev_sidelobes() {
        assert_eq!(
            FirWindow::Tukey { alpha: -0.1 }.coefficients(1),
            Err(FilterError::InvalidParameter {
                name: "alpha",
                value: -0.1,
                reason: "erfordert 0.0 <= alpha <= 1.0"
            })
        );
        assert!(FirWindow::Gaussian { std: 0.0 }.coefficients(1).is_err());
        assert!(
            FirWindow::DolphChebyshev { atten_db: -10.0 }
                .coefficients(1)
                .is_err()
        );
        assert!(
            FirWindow::DolphChebyshev { atten_db: 400.0 }
                .coefficients(1)
                .is_err()
        );

        for win in [
            FirWindow::Tukey { alpha: 0.5 },
            FirWindow::FlatTop,
            FirWindow::Gaussian { std: 7.0 },
            FirWindow::DolphChebyshev { atten_db: 80.0 },
        ] {
            for &n in &[32, 33] {
                let c = win.coefficients(n).unwrap();
                assert_eq!(c.len(), n);
                for i in 0..(n / 2) {
                    assert_abs_diff_eq!(c[i], c[n - 1 - i], epsilon = 1e-13);
                }
            }
        }

        // Dolph-Chebyshev erreicht gleichmäßige -80-dB-Nebenkeulen.
        let dc_win = FirWindow::DolphChebyshev { atten_db: 80.0 }
            .coefficients(65)
            .unwrap();
        let f_win = FirFilter::from_taps(dc_win).unwrap();
        let (_omegas, spec) = f_win.freqz_fft(2048).unwrap();
        let peak0 = spec[0].norm();
        let mut idx = 1usize;
        while idx + 1 < spec.len() && spec[idx].norm() <= spec[idx - 1].norm() {
            idx += 1;
        }
        let mut lobes = Vec::new();
        for k in idx..(spec.len() - 1) {
            let m = spec[k].norm();
            if m > spec[k - 1].norm() && m >= spec[k + 1].norm() {
                lobes.push(20.0 * (m / peak0).log10());
            }
        }
        assert!(lobes.len() >= 10);
        for &lobe_db in &lobes {
            assert_abs_diff_eq!(lobe_db, -80.0, epsilon = 0.05);
        }
    }

    #[test]
    fn firls_types_1_to_4_are_locally_optimal_in_weighted_l2() {
        let fs = 48_000.0;
        let cases = [
            (
                21,
                FirSymmetry::Symmetric,
                vec![
                    FirBandSpec::passband(0.0, 4_000.0, 1.0),
                    FirBandSpec::stopband(7_000.0, 24_000.0, 3.0),
                ],
            ),
            (
                20,
                FirSymmetry::Symmetric,
                vec![
                    FirBandSpec::passband(0.0, 4_000.0, 1.0),
                    FirBandSpec::stopband(7_000.0, 24_000.0, 3.0),
                ],
            ),
            (
                21,
                FirSymmetry::Antisymmetric,
                vec![FirBandSpec::flat(3_000.0, 20_000.0, 1.0, 2.0)],
            ),
            (
                20,
                FirSymmetry::Antisymmetric,
                vec![FirBandSpec::linear(
                    0.0,
                    24_000.0,
                    0.0,
                    PI,
                    1.0,
                )],
            ),
        ];

        for (num_taps, sym, bands) in cases {
            let fir = FirFilter::design_ls_with_symmetry(num_taps, &bands, sym, fs).unwrap();
            assert_eq!(fir.symmetry(), sym);
            assert!(fir.is_linear_phase());

            let l2_err = |taps: &[f64]| -> f64 {
                let f = FirFilter::from_taps(taps.to_vec()).unwrap();
                let mut total = 0.0_f64;
                for b in &bands {
                    let m = 400usize;
                    let dw = TAU * (b.freq_end_hz - b.freq_start_hz) / fs / (m as f64);
                    for i in 0..=m {
                        let frac = (i as f64) / (m as f64);
                        let freq = b.freq_start_hz + frac * (b.freq_end_hz - b.freq_start_hz);
                        let w = TAU * freq / fs;
                        let target = b.gain_start + frac * (b.gain_end - b.gain_start);
                        let resp = f.freq_response(w);
                        let tau = 0.5 * ((num_taps - 1) as f64);
                        let (sp, cp) = (w * tau).sin_cos();
                        let centered = resp * Complex64::new(cp, sp);
                        let amp = if sym == FirSymmetry::Symmetric {
                            centered.re
                        } else {
                            centered.im.abs()
                        };
                        let wt_pt = if i == 0 || i == m { 0.5 } else { 1.0 };
                        let e = b.weight * (amp - target);
                        total += wt_pt * e * e * dw;
                    }
                }
                total
            };

            let base_err = l2_err(fir.taps());
            let mut perturbed = fir.taps().to_vec();
            let step = 5e-4;
            for i in 0..(num_taps / 2) {
                perturbed[i] += step;
                perturbed[num_taps - 1 - i] += if sym == FirSymmetry::Symmetric {
                    step
                } else {
                    -step
                };
                assert!(
                    l2_err(&perturbed) > base_err,
                    "Störung bei num_taps={num_taps}, sym={sym:?}, i={i} hat L2-Fehler nicht erhöht"
                );
                perturbed[i] = fir.taps()[i];
                perturbed[num_taps - 1 - i] = fir.taps()[num_taps - 1 - i];
            }
        }
    }

    #[test]
    fn remez_satisfies_chebyshev_alternation_theorem() {
        let fs = 48_000.0;
        let verify_alternation = |fir: &FirFilter,
                                  bands: &[FirBandSpec],
                                  cfg: RemezConfig,
                                  r: usize| {
            let sym = fir.symmetry();
            let n = fir.num_taps();
            let tau = 0.5 * ((n - 1) as f64);
            let mut ext_vals: Vec<f64> = Vec::new();
            let mut global_max = 0.0_f64;

            for b in bands {
                let m = 600usize;
                let mut errs = Vec::with_capacity(m + 1);
                let is_nz = b.gain_start.abs().max(b.gain_end.abs()) > 1e-12;
                for i in 0..=m {
                    let frac = (i as f64) / (m as f64);
                    let f = b.freq_start_hz + frac * (b.freq_end_hz - b.freq_start_hz);
                    let w = TAU * f / fs;
                    let target = b.gain_start + frac * (b.gain_end - b.gain_start);
                    let (sp, cp) = (w * tau).sin_cos();
                    let centered = fir.freq_response(w) * Complex64::new(cp, sp);
                    let amp = match cfg.filter_type {
                        RemezType::Bandpass => centered.re,
                        RemezType::Differentiator => centered.im,
                        RemezType::Hilbert => -centered.im,
                    };
                    let eff_wt = if cfg.filter_type == RemezType::Differentiator && is_nz {
                        b.weight / (w / PI).max(1e-5)
                    } else {
                        b.weight
                    };
                    let e = eff_wt * (target - amp);
                    global_max = global_max.max(e.abs());
                    errs.push(e);
                }

                for i in 0..=m {
                    let e = errs[i];
                    let is_ext = if i == 0 {
                        (e >= 0.0 && e >= errs[1]) || (e < 0.0 && e <= errs[1])
                    } else if i == m {
                        (e >= 0.0 && e >= errs[m - 1]) || (e < 0.0 && e <= errs[m - 1])
                    } else {
                        (e >= 0.0 && e >= errs[i - 1] && e >= errs[i + 1])
                            || (e < 0.0 && e <= errs[i - 1] && e <= errs[i + 1])
                    };
                    if is_ext && e.abs() >= 0.90 * global_max {
                        if let Some(&prev) = ext_vals.last()
                            && (prev >= 0.0) == (e >= 0.0)
                        {
                            if e.abs() > prev.abs()
                                && let Some(slot) = ext_vals.last_mut()
                            {
                                *slot = e;
                            }
                        } else {
                            ext_vals.push(e);
                        }
                    }
                }
            }

            // Einmalige Nachfilterung anhand des endgültigen global_max (verhindert Band-1-Drift).
            let peaks: Vec<f64> = ext_vals
                .into_iter()
                .filter(|&e| e.abs() >= 0.96 * global_max)
                .collect();
            assert!(
                peaks.len() > r,
                "Alternationstheorem verletzt ({:?}, sym={sym:?}, N={n}): nur {} Extrema, erwartet >= {}",
                cfg.filter_type,
                peaks.len(),
                r + 1
            );
            for pair in peaks.windows(2) {
                assert!(
                    (pair[0] >= 0.0) != (pair[1] >= 0.0),
                    "Fehlender Vorzeichenwechsel bei {:?} N={n}: {:?}",
                    cfg.filter_type,
                    pair
                );
            }
        };

        // Typ I Tiefpass (N = 33 -> r = 17)
        let lp_bands = [
            FirBandSpec::passband(0.0, 4_000.0, 1.0),
            FirBandSpec::stopband(6_500.0, 24_000.0, 5.0),
        ];
        let lp1 = remez(33, &lp_bands, fs).unwrap();
        verify_alternation(&lp1, &lp_bands, RemezConfig::default(), 17);

        // Typ II Tiefpass (N = 32 -> r = 16)
        let lp2 = remez(32, &lp_bands, fs).unwrap();
        verify_alternation(&lp2, &lp_bands, RemezConfig::default(), 16);

        // 3-Band Bandpass (N = 45 -> r = 23)
        let bp_bands = [
            FirBandSpec::stopband(0.0, 2_500.0, 8.0),
            FirBandSpec::passband(4_500.0, 9_000.0, 1.0),
            FirBandSpec::stopband(11_000.0, 24_000.0, 8.0),
        ];
        let bp = remez(45, &bp_bands, fs).unwrap();
        verify_alternation(&bp, &bp_bands, RemezConfig::default(), 23);

        // Hilbert Typ III (N = 31 -> r = 15) & Typ IV (N = 32 -> r = 16)
        let h_bands = [FirBandSpec::flat(2_400.0, 21_600.0, 1.0, 1.0)];
        let h31 = FirFilter::hilbert(31, 2_400.0, 21_600.0, fs).unwrap();
        let h32 = FirFilter::hilbert(32, 2_400.0, 21_600.0, fs).unwrap();
        verify_alternation(&h31, &h_bands, RemezConfig::new(RemezType::Hilbert), 15);
        verify_alternation(&h32, &h_bands, RemezConfig::new(RemezType::Hilbert), 16);
        let resp_h = h31.freq_response(TAU * 6_000.0 / fs) * Complex64::from_polar(1.0, TAU * 6_000.0 / fs * 15.0);
        assert_abs_diff_eq!(resp_h.im, -1.0, epsilon = 1e-2);

        // Differenzierer Typ III (N = 31 -> r = 15) & Typ IV (N = 32 -> r = 16)
        let d31_bands = [FirBandSpec::linear(0.0, 20_000.0, 0.0, TAU * 20_000.0 / fs, 1.0)];
        let d32_bands = [FirBandSpec::linear(0.0, 24_000.0, 0.0, PI, 1.0)];
        let d31 = FirFilter::differentiator(31, 20_000.0, fs).unwrap();
        let d32 = FirFilter::differentiator(32, 24_000.0, fs).unwrap();
        verify_alternation(&d31, &d31_bands, RemezConfig::new(RemezType::Differentiator), 15);
        verify_alternation(&d32, &d32_bands, RemezConfig::new(RemezType::Differentiator), 16);
    }

    #[test]
    fn remez_saves_at_least_25_percent_taps_vs_kaiser_on_all_four_masks() {
        let fs = 48_000.0;
        let masks = [
            FilterMaskSpec {
                edges: BandEdgesSpec::Lowpass {
                    pass_hz: 1_500.0,
                    stop_hz: 3_000.0,
                },
                gpass_db: 0.5,
                gstop_db: 60.0,
                sample_rate_hz: Some(fs),
            },
            FilterMaskSpec {
                edges: BandEdgesSpec::Highpass {
                    stop_hz: 1_500.0,
                    pass_hz: 3_000.0,
                },
                gpass_db: 0.5,
                gstop_db: 60.0,
                sample_rate_hz: Some(fs),
            },
            FilterMaskSpec {
                edges: BandEdgesSpec::Bandpass {
                    stop_low_hz: 1_000.0,
                    pass_low_hz: 2_500.0,
                    pass_high_hz: 6_000.0,
                    stop_high_hz: 8_000.0,
                },
                gpass_db: 0.5,
                gstop_db: 55.0,
                sample_rate_hz: Some(fs),
            },
            FilterMaskSpec {
                edges: BandEdgesSpec::Bandstop {
                    pass_low_hz: 1_000.0,
                    stop_low_hz: 2_500.0,
                    stop_high_hz: 6_000.0,
                    pass_high_hz: 8_000.0,
                },
                gpass_db: 0.5,
                gstop_db: 55.0,
                sample_rate_hz: Some(fs),
            },
        ];

        for spec in &masks {
            let (est_k, _) = FirFilter::design_from_mask(spec).unwrap();
            let (est_r, fir_r) = FirFilter::design_remez_from_mask(spec).unwrap();
            assert_eq!(fir_r.symmetry(), FirSymmetry::Symmetric);
            assert!(
                est_r.num_taps * 4 <= est_k.num_taps * 3,
                "Erwartete >= 25% Tap-Einsparung: remez={}, kaiser={}",
                est_r.num_taps,
                est_k.num_taps
            );

            let nyq = 0.5 * fs;
            let assert_band = |start: f64, end: f64, is_pass: bool| {
                for i in 0..500 {
                    let f = start + (end - start) * (i as f64) / 499.0;
                    let db = fir_r.magnitude_db_hz(f, fs).unwrap();
                    if is_pass {
                        assert!(
                            (-spec.gpass_db..=spec.gpass_db).contains(&db),
                            "Durchlassverletzung bei {f:.1} Hz: {db:.4} dB"
                        );
                    } else {
                        assert!(
                            db <= -spec.gstop_db,
                            "Sperrverletzung bei {f:.1} Hz: {db:.4} dB > -{:.3} dB",
                            spec.gstop_db
                        );
                    }
                }
            };
            match spec.edges {
                BandEdgesSpec::Lowpass { pass_hz, stop_hz } => {
                    assert_band(0.0, pass_hz, true);
                    assert_band(stop_hz, nyq, false);
                }
                BandEdgesSpec::Highpass { stop_hz, pass_hz } => {
                    assert_band(0.0, stop_hz, false);
                    assert_band(pass_hz, nyq, true);
                }
                BandEdgesSpec::Bandpass {
                    stop_low_hz,
                    pass_low_hz,
                    pass_high_hz,
                    stop_high_hz,
                } => {
                    assert_band(0.0, stop_low_hz, false);
                    assert_band(pass_low_hz, pass_high_hz, true);
                    assert_band(stop_high_hz, nyq, false);
                }
                BandEdgesSpec::Bandstop {
                    pass_low_hz,
                    stop_low_hz,
                    stop_high_hz,
                    pass_high_hz,
                } => {
                    assert_band(0.0, pass_low_hz, true);
                    assert_band(stop_low_hz, stop_high_hz, false);
                    assert_band(pass_high_hz, nyq, true);
                }
            }
        }
    }

    #[test]
    fn minimum_phase_preserves_magnitude_roots_and_frontloads_energy() {
        let fs = 48_000.0;
        let lin = FirFilter::lowpass(65, 4_800.0, fs, FirWindow::BlackmanHarris).unwrap();
        let mp = lin.to_minimum_phase().unwrap();
        assert_eq!(mp.num_taps(), lin.num_taps());
        assert_eq!(mp.symmetry(), FirSymmetry::General);

        // Betragsgang erhalten (< 1e-4).
        for k in 0..=400 {
            let w = PI * (k as f64) / 400.0;
            let m0 = lin.freq_response(w).norm();
            let m1 = mp.freq_response(w).norm();
            assert!((m1 - m0).abs() < 1e-4, "Betragsabweichung bei w={w}: {:e}", (m1 - m0).abs());
        }

        // Alle Nullstellen liegen innerhalb/auf dem Einheitskreis.
        let mut poly_coeffs = mp.taps().to_vec();
        poly_coeffs.reverse();
        let roots = Poly::new(poly_coeffs).roots().unwrap();
        for z in &roots {
            assert!(
                z.norm() <= 1.0 + 5e-4,
                "Nullstelle außerhalb des Einheitskreises: {z}"
            );
        }

        // Partialenergie-Theorem: Minimalphase konzentriert Energie am Anfang.
        let mut e_lin = 0.0_f64;
        let mut e_mp = 0.0_f64;
        for m in 0..lin.num_taps() {
            e_lin += lin.taps()[m] * lin.taps()[m];
            e_mp += mp.taps()[m] * mp.taps()[m];
            assert!(e_mp + 1e-7 >= e_lin);
        }
        let early_mp: f64 = mp.taps()[..(mp.num_taps() / 4)].iter().map(|h| h * h).sum();
        let half_mp: f64 = mp.taps()[..(mp.num_taps() / 2)].iter().map(|h| h * h).sum();
        assert!(early_mp / e_mp > 0.85);
        assert!(half_mp / e_mp > 0.99);

        // half_order_sqrt: halbierte Länge und |H_half|^2 == |H_lin|.
        let half = lin
            .to_minimum_phase_with_config(MinimumPhaseConfig::half_order_sqrt())
            .unwrap();
        assert_eq!(half.num_taps(), 33);
        for k in 0..=200 {
            let w = PI * (k as f64) / 200.0;
            let m0 = lin.freq_response(w).norm();
            let m_sq = half.freq_response(w).norm().powi(2);
            assert!((m_sq - m0).abs() < 5e-3);
        }

        // Fehlerbehandlung bei zu kleiner FFT-Größe.
        assert!(
            lin.to_minimum_phase_with_config(MinimumPhaseConfig::preserve_magnitude().with_n_fft(16))
                .is_err()
        );
    }
}
