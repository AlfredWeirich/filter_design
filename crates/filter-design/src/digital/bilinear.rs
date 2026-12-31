//! Bilineare Transformation (`bilinear_zpk`) und Pre-Warping für digitale IIR-Filter.

use core::f64::consts::{PI, TAU};
use num_complex::Complex64;

use crate::error::{FilterError, FilterResult};
#[allow(unused_imports)]
use crate::prelude::*;
use crate::prototypes::{FilterFamily, prototype_zpk};
use crate::transform::{
    FilterBand, allpass_1st_order_zpk, allpass_2nd_order_zpk, lp2bp_zpk, lp2bs_zpk, lp2hp_zpk,
    lp2lp_zpk,
};
use crate::zpk::{AnalogZpk, DigitalZpk};

/// Bildet eine analoge ZPK-Übertragungsfunktion per bilinearer Transformation
/// $$s = 2 f_s \frac{1 - z^{-1}}{1 + z^{-1}} \quad \Longleftrightarrow \quad z = \frac{2 f_s + s}{2 f_s - s}$$
/// in den digitalen $z$-Bereich ab.
///
/// Fehlende endliche Nullstellen ($\deg P - \deg Z$) werden auf die Nyquist-Frequenz
/// $z = -1$ abgebildet. Die Verstärkung wird verschachtelt berechnet, um Überlauf bei
/// hohen Ordnungen und Abtastraten zu vermeiden.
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
            // Exakte Nullstelle bei s = +2*fs (z. B. Allpass 1. Ordnung bei fs/4):
            // bildet auf z = ∞ ab (reines Verzögerungsglied z^-1).
            num_factors.push(Complex64::new(-2.0 * c, 0.0));
        } else {
            d_zeros.push(map_bilinear_sym(z, c_c));
            num_factors.push(diff);
        }
    }

    for _ in 0..rel_deg {
        d_zeros.push(Complex64::new(-1.0, 0.0));
    }

    // Verschachtelte Multiplikation/Division verhindert Überlauf von (2*fs)^(2N).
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

/// Entwirft ein digitales IIR-Filter in ZPK-Form mit exaktem Frequenz-Pre-Warping.
pub fn design_digital_zpk(
    family: FilterFamily,
    order: usize,
    band: FilterBand,
    sample_rate_hz: f64,
) -> FilterResult<DigitalZpk> {
    if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
        return Err(FilterError::InvalidSampleRate(sample_rate_hz));
    }
    let nyquist_hz = 0.5 * sample_rate_hz;

    // Skalierungsinvariantes normiertes Pre-Warping w_tilde = tan(pi * f / fs) mit c = 1.0
    // vermeidet jeden (2 * fs)^N-Zwischenüberlauf oder -unterlauf bei extremen Abtastraten.
    let analog = match band {
        FilterBand::Lowpass { cutoff_hz } => {
            let wc = prewarp_norm(cutoff_hz, sample_rate_hz, nyquist_hz)?;
            let proto = prototype_zpk(family, order)?;
            lp2lp_zpk(&proto, wc)?
        }
        FilterBand::Highpass { cutoff_hz } => {
            let wc = prewarp_norm(cutoff_hz, sample_rate_hz, nyquist_hz)?;
            let proto = prototype_zpk(family, order)?;
            lp2hp_zpk(&proto, wc)?
        }
        FilterBand::Bandpass { low_hz, high_hz } => {
            let (w0, bw) = prewarp_band_edges_norm(low_hz, high_hz, sample_rate_hz, nyquist_hz)?;
            let proto = prototype_zpk(family, order)?;
            lp2bp_zpk(&proto, w0, bw)?
        }
        FilterBand::Bandstop { low_hz, high_hz } => {
            let (w0, bw) = prewarp_band_edges_norm(low_hz, high_hz, sample_rate_hz, nyquist_hz)?;
            let proto = prototype_zpk(family, order)?;
            lp2bs_zpk(&proto, w0, bw)?
        }
    };

    bilinear_zpk_with_c(&analog, 1.0)
}

/// Entwirft ein digitales Allpass-Phasenkorrekturglied 1. Ordnung in ZPK-Form.
///
/// Bei `break_hz == sample_rate_hz / 4` entsteht exakt das reine Verzögerungsglied $H(z) = -z^{-1}$.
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

/// Entwirft ein digitales Allpass-Phasenkorrekturglied 2. Ordnung in ZPK-Form.
///
/// Bei `center_hz` beträgt die Phasendrehung exakt $-180^\circ$ bei $|H(e^{j\omega})| \equiv 1$.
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
