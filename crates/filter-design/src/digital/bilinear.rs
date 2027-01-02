//! Bilinear transform ([`bilinear_zpk`]) and frequency pre-warping for digital IIR filters.
//!
//! [`design_digital_zpk`] designs a digital filter directly from an analog prototype family with
//! exact corner-frequency pre-warping; the all-pass helpers produce first- and second-order
//! phase correctors.

use core::f64::consts::{PI, TAU};
use num_complex::Complex64;

use crate::error::{FilterError, FilterResult};
#[allow(unused_imports)]
use crate::prelude::*;
use crate::prototypes::{FilterFamily, prototype_zpk};
use crate::transform::{
    FilterBand, allpass_1st_order_zpk, allpass_2nd_order_zpk, map_quadratic_roots,
    partition_nonzero_zeros,
};
use crate::zpk::{AnalogZpk, DigitalZpk};

/// Maps an analog ZPK transfer function into the digital $z$-domain with the bilinear transform
/// $$s = 2 f_s \frac{1 - z^{-1}}{1 + z^{-1}} \quad \Longleftrightarrow \quad z = \frac{2 f_s + s}{2 f_s - s}.$$
///
/// Missing finite zeros ($\deg P - \deg Z$) are mapped to the Nyquist frequency $z = -1$. The gain
/// is accumulated factor by factor to avoid overflow at high orders and sample rates.
///
/// Note that this function does **not** pre-warp; use [`design_digital_zpk`] for designs
/// that must hit exact corner frequencies.
///
/// # Arguments
/// * `analog` - Proper analog ZPK system (no more zeros than poles).
/// * `sample_rate_hz` - Sample rate $f_s$ in Hz (finite and positive).
///
/// # Returns
/// The digital ZPK system with the same number of poles.
///
/// # Errors
/// * [`FilterError::InvalidSampleRate`] if `sample_rate_hz` is not finite and positive.
/// * [`FilterError::ImproperTransferFunction`] if there are more zeros than poles.
/// * [`FilterError::DegeneratePolynomial`] if a pole lies exactly at $s = 2 f_s$.
///
/// # Examples
/// ```
/// use filter_design::{bilinear_zpk, AnalogZpk};
/// use num_complex::Complex64;
///
/// // First-order low-pass H(s) = 1000 / (s + 1000).
/// let analog = AnalogZpk::new(vec![], vec![Complex64::new(-1000.0, 0.0)], 1000.0)?;
/// let digital = bilinear_zpk(&analog, 48_000.0)?;
/// assert_eq!(digital.poles().len(), 1);
/// assert_eq!(digital.zeros().len(), 1);
/// // The missing zero is placed at z = -1 (Nyquist).
/// assert!((digital.zeros()[0] + 1.0).norm() < 1e-12);
/// // Unity DC gain is preserved.
/// assert!((digital.magnitude(0.0) - 1.0).abs() < 1e-12);
/// // Invalid sample rates are rejected.
/// assert!(bilinear_zpk(&analog, 0.0).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn bilinear_zpk(analog: &AnalogZpk, sample_rate_hz: f64) -> FilterResult<DigitalZpk> {
    if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
        return Err(FilterError::InvalidSampleRate(sample_rate_hz));
    }
    if analog.zeros().len() > analog.poles().len() {
        return Err(FilterError::ImproperTransferFunction {
            num_zeros: analog.zeros().len(),
            num_poles: analog.poles().len(),
        });
    }

    let c = 2.0 * sample_rate_hz;
    bilinear_zpk_with_c(analog, c)
}

fn bilinear_zpk_with_c(analog: &AnalogZpk, c: f64) -> FilterResult<DigitalZpk> {
    let c_c = Complex64::new(c, 0.0);
    let pole_tol = 1e-14 * c;
    let rel_deg = analog.poles().len() - analog.zeros().len();

    let mut d_poles = Vec::with_capacity(analog.poles().len());
    for &p in analog.poles() {
        if (c_c - p).norm() <= pole_tol {
            return Err(FilterError::DegeneratePolynomial {
                context: "bilinear_zpk: Pol liegt exakt bei s = +2*fs",
            });
        }
        d_poles.push(map_bilinear_sym(p, c_c));
    }

    let mut d_zeros = Vec::with_capacity(analog.poles().len());
    let mut num_factors = Vec::with_capacity(analog.zeros().len());
    for &z in analog.zeros() {
        let diff = c_c - z;
        if diff.norm() <= pole_tol {
            // Exact zero at s = +2*fs (e.g., 1st-order all-pass at fs/4):
            // maps to z = ∞ (pure delay z^-1).
            num_factors.push(Complex64::new(-2.0 * c, 0.0));
        } else {
            d_zeros.push(map_bilinear_sym(z, c_c));
            num_factors.push(diff);
        }
    }

    for _ in 0..rel_deg {
        d_zeros.push(Complex64::new(-1.0, 0.0));
    }

    // Interleaved multiplication/division prevents overflow of (2*fs)^(2N).
    let mut gain_acc = Complex64::new(analog.gain(), 0.0);
    let pairs = num_factors.len().min(analog.poles().len());
    for (&nf, &p) in num_factors.iter().zip(analog.poles()).take(pairs) {
        gain_acc *= nf / (c_c - p);
    }
    for &nf in &num_factors[pairs..] {
        gain_acc *= nf;
    }
    for &p in &analog.poles()[pairs..] {
        gain_acc /= c_c - p;
    }

    DigitalZpk::new(d_zeros, d_poles, gain_acc.re)
}

/// Designs a digital IIR filter in ZPK form with exact frequency pre-warping.
///
/// The analog prototype of the given family is frequency-transformed with the pre-warped
/// corner frequencies $\tilde\omega = \tan(\pi f / f_s)$ and then mapped to the $z$-domain with
/// the bilinear transform, so the digital filter hits the requested corner frequencies exactly.
/// The normalized pre-warping avoids intermediate overflow at extreme sample rates.
///
/// # Arguments
/// * `family` - Prototype family (Butterworth, Chebyshev, Elliptic, Bessel, ...).
/// * `order` - Prototype order (the band-pass and band-stop filters have twice this order).
/// * `band` - Band type together with its corner frequencies in Hz.
/// * `sample_rate_hz` - Sample rate in Hz (finite and positive).
///
/// # Returns
/// The digital ZPK system.
///
/// # Errors
/// * [`FilterError::InvalidSampleRate`] for a non-positive or non-finite sample rate.
/// * [`FilterError::InvalidCutoff`] if a corner frequency is not within $(0, f_s/2)$.
/// * [`FilterError::InvalidBandEdges`] if `low_hz >= high_hz` for band filters.
/// * Any error of the prototype generation (e.g. an invalid order).
///
/// # Examples
/// ```
/// use filter_design::{design_digital_zpk, FilterBand, FilterFamily};
///
/// let fs = 48_000.0;
/// let zpk = design_digital_zpk(
///     FilterFamily::Butterworth,
///     4,
///     FilterBand::Lowpass { cutoff_hz: 1_000.0 },
///     fs,
/// )?;
/// assert_eq!(zpk.poles().len(), 4);
/// // Butterworth: exactly -3.01 dB at the pre-warped cutoff.
/// let db = zpk.magnitude_db_hz(1_000.0, fs)?;
/// assert!((db + 3.0103).abs() < 1e-3);
/// // Unity DC gain.
/// assert!((zpk.magnitude(0.0) - 1.0).abs() < 1e-9);
/// // A cutoff above Nyquist is rejected.
/// assert!(design_digital_zpk(
///     FilterFamily::Butterworth,
///     4,
///     FilterBand::Lowpass { cutoff_hz: 30_000.0 },
///     fs
/// )
/// .is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
/// Accumulates `ln |prod (-nz) / prod (-p)|` and the real sign into `(phase, ln_abs)` without
/// intermediate scalar `f64` overflow or underflow.
fn accumulate_neg_ratio_log(
    non_zero_zeros: &[Complex64],
    poles: &[Complex64],
    phase: &mut Complex64,
    ln_abs: &mut f64,
) {
    for &z in non_zero_zeros {
        let f = -z;
        let n = f.norm();
        if n > 0.0 {
            *ln_abs += n.ln();
            *phase *= f / n;
        } else {
            *phase = Complex64::new(0.0, 0.0);
            *ln_abs = f64::NEG_INFINITY;
            return;
        }
    }
    for &p in poles {
        let f = -p;
        let n = f.norm();
        *ln_abs -= n.ln();
        *phase *= (f / n).conj();
    }
}

/// Designs digital poles, zeros, and gain in log-magnitude form `(zeros, poles, sign, ln_abs_gain)`.
///
/// Keeping the gain in log-domain prevents intermediate `wc^N` or `(bw)^N` underflow to `0.0`
/// (dead filters) or overflow to `Inf` at high prototype orders and extreme `fc / fs` ratios.
pub(crate) fn design_digital_zpk_log_gain(
    family: FilterFamily,
    order: usize,
    band: FilterBand,
    sample_rate_hz: f64,
) -> FilterResult<(Vec<Complex64>, Vec<Complex64>, f64, f64)> {
    if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
        return Err(FilterError::InvalidSampleRate(sample_rate_hz));
    }
    let nyquist_hz = 0.5 * sample_rate_hz;
    let one = Complex64::new(1.0, 0.0);

    // Pre-warp to normalized s-plane (`c = 1.0`) and accumulate gain in log domain.
    let (a_zeros, a_poles, mut phase, mut ln_abs) = match band {
        FilterBand::Lowpass { cutoff_hz } => {
            let wc = prewarp_norm(cutoff_hz, sample_rate_hz, nyquist_hz)?;
            let proto = prototype_zpk(family, order)?;
            let rel_deg = proto.poles().len() - proto.zeros().len();
            let zeros: Vec<Complex64> = proto.zeros().iter().map(|&z| z * wc).collect();
            let poles: Vec<Complex64> = proto.poles().iter().map(|&p| p * wc).collect();
            let (ph, ln_g) = if proto.gain() == 0.0 {
                (Complex64::new(0.0, 0.0), f64::NEG_INFINITY)
            } else {
                (
                    Complex64::new(proto.gain().signum(), 0.0),
                    proto.gain().abs().ln() + (rel_deg as f64) * wc.ln(),
                )
            };
            (zeros, poles, ph, ln_g)
        }
        FilterBand::Highpass { cutoff_hz } => {
            let wc = prewarp_norm(cutoff_hz, sample_rate_hz, nyquist_hz)?;
            let proto = prototype_zpk(family, order)?;
            if proto.poles().iter().any(|p| p.norm_sqr() == 0.0) {
                return Err(FilterError::DegeneratePolynomial {
                    context: "lp2hp_zpk: pole at s = 0",
                });
            }
            let rel_deg = proto.poles().len() - proto.zeros().len();
            let (nz_zeros, origin_zero_count) = partition_nonzero_zeros(proto.zeros());
            let mut ph = Complex64::new(proto.gain().signum(), 0.0);
            let mut ln_g = if proto.gain() == 0.0 {
                f64::NEG_INFINITY
            } else {
                proto.gain().abs().ln() + (origin_zero_count as f64) * wc.ln()
            };
            if proto.gain() != 0.0 {
                accumulate_neg_ratio_log(&nz_zeros, proto.poles(), &mut ph, &mut ln_g);
            }
            let wc_c = Complex64::new(wc, 0.0);
            let mut zeros = Vec::with_capacity(nz_zeros.len() + rel_deg);
            for z in nz_zeros {
                zeros.push(wc_c / z);
            }
            for _ in 0..rel_deg {
                zeros.push(Complex64::new(0.0, 0.0));
            }
            let poles: Vec<Complex64> = proto.poles().iter().map(|&p| wc_c / p).collect();
            (zeros, poles, ph, ln_g)
        }
        FilterBand::Bandpass { low_hz, high_hz } => {
            let (w0, bw) = prewarp_band_edges_norm(low_hz, high_hz, sample_rate_hz, nyquist_hz)?;
            let proto = prototype_zpk(family, order)?;
            let rel_deg = proto.poles().len() - proto.zeros().len();
            let mut zeros = Vec::with_capacity(2 * proto.zeros().len() + rel_deg);
            for &z in proto.zeros() {
                let (z1, z2) = map_quadratic_roots(z, bw, w0);
                zeros.push(z1);
                zeros.push(z2);
            }
            for _ in 0..rel_deg {
                zeros.push(Complex64::new(0.0, 0.0));
            }
            let mut poles = Vec::with_capacity(2 * proto.poles().len());
            for &p in proto.poles() {
                let (p1, p2) = map_quadratic_roots(p, bw, w0);
                poles.push(p1);
                poles.push(p2);
            }
            let (ph, ln_g) = if proto.gain() == 0.0 {
                (Complex64::new(0.0, 0.0), f64::NEG_INFINITY)
            } else {
                (
                    Complex64::new(proto.gain().signum(), 0.0),
                    proto.gain().abs().ln() + (rel_deg as f64) * bw.ln(),
                )
            };
            (zeros, poles, ph, ln_g)
        }
        FilterBand::Bandstop { low_hz, high_hz } => {
            let (w0, bw) = prewarp_band_edges_norm(low_hz, high_hz, sample_rate_hz, nyquist_hz)?;
            let proto = prototype_zpk(family, order)?;
            if proto.poles().iter().any(|p| p.norm_sqr() == 0.0) {
                return Err(FilterError::DegeneratePolynomial {
                    context: "lp2bs_zpk: pole at s = 0",
                });
            }
            let rel_deg = proto.poles().len() - proto.zeros().len();
            let (nz_zeros, origin_zero_count) = partition_nonzero_zeros(proto.zeros());
            let mut ph = Complex64::new(proto.gain().signum(), 0.0);
            let mut ln_g = if proto.gain() == 0.0 {
                f64::NEG_INFINITY
            } else {
                proto.gain().abs().ln() + (origin_zero_count as f64) * bw.ln()
            };
            if proto.gain() != 0.0 {
                accumulate_neg_ratio_log(&nz_zeros, proto.poles(), &mut ph, &mut ln_g);
            }
            let mut zeros = Vec::with_capacity(2 * proto.poles().len());
            for &z in &nz_zeros {
                let (z1, z2) = map_quadratic_roots(one / z, bw, w0);
                zeros.push(z1);
                zeros.push(z2);
            }
            for _ in 0..origin_zero_count {
                zeros.push(Complex64::new(0.0, 0.0));
            }
            for _ in 0..rel_deg {
                zeros.push(Complex64::new(0.0, w0));
                zeros.push(Complex64::new(0.0, -w0));
            }
            let mut poles = Vec::with_capacity(2 * proto.poles().len());
            for &p in proto.poles() {
                let (p1, p2) = map_quadratic_roots(one / p, bw, w0);
                poles.push(p1);
                poles.push(p2);
            }
            (zeros, poles, ph, ln_g)
        }
    };

    // Bilinear map at c = 1.0, accumulating gain in log-magnitude + unit-phasor form.
    let pole_tol = 1e-14;
    let rel_deg = a_poles.len() - a_zeros.len();
    let mut d_poles = Vec::with_capacity(a_poles.len());
    for &p in &a_poles {
        let diff = one - p;
        let n = diff.norm();
        if n <= pole_tol {
            return Err(FilterError::DegeneratePolynomial {
                context: "bilinear_zpk: pole lies exactly at s = +2*fs",
            });
        }
        d_poles.push(map_bilinear_sym(p, one));
        if ln_abs.is_finite() {
            ln_abs -= n.ln();
            phase *= (diff / n).conj();
        }
    }

    let mut d_zeros = Vec::with_capacity(a_poles.len());
    for &z in &a_zeros {
        let diff = one - z;
        let n = diff.norm();
        if n <= pole_tol {
            if ln_abs.is_finite() {
                ln_abs += 2.0_f64.ln();
                phase = -phase;
            }
        } else {
            d_zeros.push(map_bilinear_sym(z, one));
            if ln_abs.is_finite() {
                ln_abs += n.ln();
                phase *= diff / n;
            }
        }
    }
    for _ in 0..rel_deg {
        d_zeros.push(Complex64::new(-1.0, 0.0));
    }

    // Validate poles and zeros are finite.
    if d_zeros.iter().chain(&d_poles).any(|c| !c.re.is_finite() || !c.im.is_finite()) {
        return Err(FilterError::NonFinitePoleOrZero);
    }

    let gain_sign = if !ln_abs.is_finite() {
        0.0
    } else if phase.re >= 0.0 {
        1.0
    } else {
        -1.0
    };
    Ok((d_zeros, d_poles, gain_sign, ln_abs))
}

pub fn design_digital_zpk(
    family: FilterFamily,
    order: usize,
    band: FilterBand,
    sample_rate_hz: f64,
) -> FilterResult<DigitalZpk> {
    let (d_zeros, d_poles, gain_sign, ln_abs_gain) =
        design_digital_zpk_log_gain(family, order, band, sample_rate_hz)?;
    let gain = if gain_sign == 0.0 {
        0.0
    } else {
        gain_sign * ln_abs_gain.exp()
    };
    if gain_sign != 0.0 && (gain == 0.0 || !gain.is_finite()) {
        return Err(FilterError::InvalidTransferGain(gain));
    }
    DigitalZpk::new(d_zeros, d_poles, gain)
}

/// Designs a first-order digital all-pass phase corrector in ZPK form.
///
/// For `break_hz == sample_rate_hz / 4` the result is exactly the pure delay $H(z) = -z^{-1}$.
///
/// # Arguments
/// * `break_hz` - Break frequency in Hz, within $(0, f_s/2)$.
/// * `sample_rate_hz` - Sample rate in Hz (finite and positive).
///
/// # Returns
/// A one-pole digital all-pass system with $|H(e^{j\omega})| \equiv 1$.
///
/// # Errors
/// * [`FilterError::InvalidSampleRate`] for an invalid sample rate.
/// * [`FilterError::InvalidCutoff`] if `break_hz` is not within $(0, f_s/2)$.
///
/// # Examples
/// ```
/// use filter_design::design_digital_allpass_1st_zpk;
///
/// let fs = 48_000.0;
/// let ap = design_digital_allpass_1st_zpk(2_000.0, fs)?;
/// assert_eq!(ap.poles().len(), 1);
/// // All-pass: unity magnitude everywhere.
/// for f in [100.0, 2_000.0, 10_000.0] {
///     assert!((ap.magnitude_hz(f, fs)? - 1.0).abs() < 1e-9);
/// }
/// // Break at fs/4 gives a pure (inverting) delay.
/// let delay = design_digital_allpass_1st_zpk(fs / 4.0, fs)?;
/// assert!(delay.poles()[0].norm() < 1e-9);
/// assert!(design_digital_allpass_1st_zpk(fs, fs).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn design_digital_allpass_1st_zpk(
    break_hz: f64,
    sample_rate_hz: f64,
) -> FilterResult<DigitalZpk> {
    if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
        return Err(FilterError::InvalidSampleRate(sample_rate_hz));
    }
    let nyquist_hz = 0.5 * sample_rate_hz;
    let w0 = prewarp_norm(break_hz, sample_rate_hz, nyquist_hz)?;
    let analog = allpass_1st_order_zpk(w0 / TAU)?;
    bilinear_zpk_with_c(&analog, 1.0)
}

/// Designs a second-order digital all-pass phase corrector in ZPK form.
///
/// At `center_hz` the phase rotation is exactly $-180^\circ$ while $|H(e^{j\omega})| \equiv 1$.
///
/// # Arguments
/// * `center_hz` - Center frequency in Hz, within $(0, f_s/2)$.
/// * `q` - Quality factor (sharpness of the phase transition; must be positive).
/// * `sample_rate_hz` - Sample rate in Hz (finite and positive).
///
/// # Returns
/// A two-pole digital all-pass system.
///
/// # Errors
/// * [`FilterError::InvalidSampleRate`] for an invalid sample rate.
/// * [`FilterError::InvalidCutoff`] if `center_hz` is not within $(0, f_s/2)$.
/// * Any error of the analog all-pass design (e.g. invalid `q`).
///
/// # Examples
/// ```
/// use filter_design::design_digital_allpass_2nd_zpk;
///
/// let fs = 48_000.0;
/// let ap = design_digital_allpass_2nd_zpk(1_000.0, 0.707, fs)?;
/// assert_eq!(ap.poles().len(), 2);
/// assert!((ap.magnitude_hz(1_000.0, fs)? - 1.0).abs() < 1e-9);
/// // Phase is -180 degrees at the center frequency.
/// let h = ap.freq_response_hz(1_000.0, fs)?;
/// assert!((h.re + 1.0).abs() < 1e-6 && h.im.abs() < 1e-6);
/// assert!(design_digital_allpass_2nd_zpk(1_000.0, 0.707, -1.0).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn design_digital_allpass_2nd_zpk(
    center_hz: f64,
    q: f64,
    sample_rate_hz: f64,
) -> FilterResult<DigitalZpk> {
    if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
        return Err(FilterError::InvalidSampleRate(sample_rate_hz));
    }
    let nyquist_hz = 0.5 * sample_rate_hz;
    let w0 = prewarp_norm(center_hz, sample_rate_hz, nyquist_hz)?;
    let analog = allpass_2nd_order_zpk(w0 / TAU, q)?;
    bilinear_zpk_with_c(&analog, 1.0)
}

fn prewarp_norm(freq_hz: f64, sample_rate_hz: f64, nyquist_hz: f64) -> FilterResult<f64> {
    if !freq_hz.is_finite() || freq_hz <= 0.0 || freq_hz >= nyquist_hz {
        return Err(FilterError::InvalidCutoff {
            cutoff_hz: freq_hz,
            nyquist_hz,
        });
    }
    Ok((PI * freq_hz / sample_rate_hz).tan())
}

fn prewarp_band_edges_norm(
    low_hz: f64,
    high_hz: f64,
    sample_rate_hz: f64,
    nyquist_hz: f64,
) -> FilterResult<(f64, f64)> {
    let w1 = prewarp_norm(low_hz, sample_rate_hz, nyquist_hz)?;
    let w2 = prewarp_norm(high_hz, sample_rate_hz, nyquist_hz)?;
    if low_hz >= high_hz {
        return Err(FilterError::InvalidBandEdges { low_hz, high_hz });
    }
    Ok(((w1 * w2).sqrt(), w2 - w1))
}

#[inline]
fn map_bilinear_sym(s: Complex64, c_c: Complex64) -> Complex64 {
    if s.im < 0.0 {
        let sc = s.conj();
        ((c_c + sc) / (c_c - sc)).conj()
    } else {
        (c_c + s) / (c_c - s)
    }
}
