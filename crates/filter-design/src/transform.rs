//! Frequenztransformationen im $s$-Bereich (`LP`, `HP`, `BP`, `BS`) sowie
//! Allpass-Phasenkorrekturglieder 1. und 2. Ordnung.
//!
//! Sämtliche Transformationen arbeiten exakt auf der [`AnalogZpk`]-Darstellung
//! (einschließlich endlicher Sperrbereichs-Nullstellen bei Chebyshev II und Elliptisch)
//! und erhalten die exakte konjugiert-komplexe Pol-/Nullstellensymmetrie.

use core::f64::consts::TAU;
use num_complex::Complex64;

use crate::error::{FilterError, FilterResult};
use crate::prototypes::{FilterFamily, prototype_zpk};
use crate::zpk::AnalogZpk;

/// Ziel-Frequenzband und Eckfrequenzen in $\text{Hz}$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FilterBand {
    /// Tiefpass: lässt Frequenzen unterhalb `cutoff_hz` passieren.
    Lowpass {
        /// Grenzfrequenz in $\text{Hz}$ ($> 0$).
        cutoff_hz: f64,
    },
    /// Hochpass: lässt Frequenzen oberhalb `cutoff_hz` passieren.
    Highpass {
        /// Grenzfrequenz in $\text{Hz}$ ($> 0$).
        cutoff_hz: f64,
    },
    /// Bandpass: lässt Frequenzen im Intervall `[low_hz, high_hz]` passieren.
    Bandpass {
        /// Untere Grenzfrequenz in $\text{Hz}$ ($> 0$).
        low_hz: f64,
        /// Obere Grenzfrequenz in $\text{Hz}$ ($> \text{low\_hz}$).
        high_hz: f64,
    },
    /// Bandsperre (Notch): unterdrückt Frequenzen im Intervall `[low_hz, high_hz]`.
    Bandstop {
        /// Untere Grenzfrequenz in $\text{Hz}$ ($> 0$).
        low_hz: f64,
        /// Obere Grenzfrequenz in $\text{Hz}$ ($> \text{low\_hz}$).
        high_hz: f64,
    },
    /// Phasenkorrektur-Allpass 2. Ordnung ($|H(j\omega)| \equiv 1$).
    Allpass {
        /// Mittenfrequenz ($-180^\circ$-Phasendrehung) in $\text{Hz}$ ($> 0$).
        center_hz: f64,
        /// Gütefaktor $Q > 0$.
        q: f64,
    },
}

/// Transformiert einen normierten Tiefpass-Prototyp in einen Tiefpass mit
/// Grenz-Kreisfrequenz `wc_rad_s` ($S = s / \omega_c$).
pub fn lp2lp_zpk(proto: &AnalogZpk, wc_rad_s: f64) -> FilterResult<AnalogZpk> {
    validate_omega(wc_rad_s)?;
    if proto.zeros.len() > proto.poles.len() {
        return Err(FilterError::ImproperTransferFunction {
            num_zeros: proto.zeros.len(),
            num_poles: proto.poles.len(),
        });
    }

    let rel_deg = proto.poles.len() - proto.zeros.len();
    let zeros = proto.zeros.iter().map(|&z| z * wc_rad_s).collect();
    let poles = proto.poles.iter().map(|&p| p * wc_rad_s).collect();
    let gain = proto.gain * wc_rad_s.powi(rel_deg as i32);

    AnalogZpk::new(zeros, poles, gain)
}

/// Transformiert einen normierten Tiefpass-Prototyp in einen Hochpass mit
/// Grenz-Kreisfrequenz `wc_rad_s` ($S = \omega_c / s$).
pub fn lp2hp_zpk(proto: &AnalogZpk, wc_rad_s: f64) -> FilterResult<AnalogZpk> {
    validate_omega(wc_rad_s)?;
    if proto.zeros.len() > proto.poles.len() {
        return Err(FilterError::ImproperTransferFunction {
            num_zeros: proto.zeros.len(),
            num_poles: proto.poles.len(),
        });
    }
    if proto.poles.iter().any(|p| p.norm_sqr() == 0.0) {
        return Err(FilterError::DegeneratePolynomial {
            context: "lp2hp_zpk: Polstelle bei s = 0",
        });
    }

    let rel_deg = proto.poles.len() - proto.zeros.len();
    let (nz_zeros, origin_zero_count) = partition_nonzero_zeros(&proto.zeros);
    let ratio_at_zero = interleaved_neg_ratio(&nz_zeros, &proto.poles);

    let wc = Complex64::new(wc_rad_s, 0.0);
    let mut zeros = Vec::with_capacity(nz_zeros.len() + rel_deg);
    for z in nz_zeros {
        zeros.push(wc / z);
    }
    for _ in 0..rel_deg {
        zeros.push(Complex64::new(0.0, 0.0));
    }

    let poles = proto.poles.iter().map(|&p| wc / p).collect();
    let gain = proto.gain * wc_rad_s.powi(origin_zero_count as i32) * ratio_at_zero;

    AnalogZpk::new(zeros, poles, gain)
}

/// Transformiert einen normierten Tiefpass-Prototyp in einen Bandpass mit
/// geometrischer Mitten-Kreisfrequenz `w0_rad_s` und Bandbreite `bw_rad_s`
/// ($S = (s^2 + \omega_0^2) / (B s)$).
///
/// Die Filterordnung verdoppelt sich von $N$ auf $2N$.
pub fn lp2bp_zpk(proto: &AnalogZpk, w0_rad_s: f64, bw_rad_s: f64) -> FilterResult<AnalogZpk> {
    validate_omega(w0_rad_s)?;
    validate_omega(bw_rad_s)?;
    if proto.zeros.len() > proto.poles.len() {
        return Err(FilterError::ImproperTransferFunction {
            num_zeros: proto.zeros.len(),
            num_poles: proto.poles.len(),
        });
    }

    let rel_deg = proto.poles.len() - proto.zeros.len();
    let mut zeros = Vec::with_capacity(2 * proto.zeros.len() + rel_deg);
    for &z in &proto.zeros {
        let (z1, z2) = map_quadratic_roots(z, bw_rad_s, w0_rad_s);
        zeros.push(z1);
        zeros.push(z2);
    }
    for _ in 0..rel_deg {
        zeros.push(Complex64::new(0.0, 0.0));
    }

    let mut poles = Vec::with_capacity(2 * proto.poles.len());
    for &p in &proto.poles {
        let (p1, p2) = map_quadratic_roots(p, bw_rad_s, w0_rad_s);
        poles.push(p1);
        poles.push(p2);
    }

    let gain = proto.gain * bw_rad_s.powi(rel_deg as i32);
    AnalogZpk::new(zeros, poles, gain)
}

/// Transformiert einen normierten Tiefpass-Prototyp in eine Bandsperre (Notch) mit
/// geometrischer Mitten-Kreisfrequenz `w0_rad_s` und Bandbreite `bw_rad_s`
/// ($S = (B s) / (s^2 + \omega_0^2)$).
///
/// Die Filterordnung verdoppelt sich von $N$ auf $2N$; jede Polüberschuss-Stelle
/// erzeugt ein Nullstellenpaar bei $s = \pm j\omega_0$.
pub fn lp2bs_zpk(proto: &AnalogZpk, w0_rad_s: f64, bw_rad_s: f64) -> FilterResult<AnalogZpk> {
    validate_omega(w0_rad_s)?;
    validate_omega(bw_rad_s)?;
    if proto.zeros.len() > proto.poles.len() {
        return Err(FilterError::ImproperTransferFunction {
            num_zeros: proto.zeros.len(),
            num_poles: proto.poles.len(),
        });
    }
    if proto.poles.iter().any(|p| p.norm_sqr() == 0.0) {
        return Err(FilterError::DegeneratePolynomial {
            context: "lp2bs_zpk: Polstelle bei s = 0",
        });
    }

    let rel_deg = proto.poles.len() - proto.zeros.len();
    let (nz_zeros, origin_zero_count) = partition_nonzero_zeros(&proto.zeros);
    let ratio_at_zero = interleaved_neg_ratio(&nz_zeros, &proto.poles);

    let one = Complex64::new(1.0, 0.0);
    let mut zeros = Vec::with_capacity(2 * proto.poles.len());
    for &z in &nz_zeros {
        let (z1, z2) = map_quadratic_roots(one / z, bw_rad_s, w0_rad_s);
        zeros.push(z1);
        zeros.push(z2);
    }
    for _ in 0..origin_zero_count {
        zeros.push(Complex64::new(0.0, 0.0));
    }
    for _ in 0..rel_deg {
        zeros.push(Complex64::new(0.0, w0_rad_s));
        zeros.push(Complex64::new(0.0, -w0_rad_s));
    }

    let mut poles = Vec::with_capacity(2 * proto.poles.len());
    for &p in &proto.poles {
        let (p1, p2) = map_quadratic_roots(one / p, bw_rad_s, w0_rad_s);
        poles.push(p1);
        poles.push(p2);
    }

    let gain = proto.gain * bw_rad_s.powi(origin_zero_count as i32) * ratio_at_zero;
    AnalogZpk::new(zeros, poles, gain)
}

/// Erzeugt ein analoges Allpass-Phasenkorrekturglied 1. Ordnung ($|H(j\omega)| \equiv 1$):
/// $$H(s) = -\frac{s - \omega_0}{s + \omega_0}, \quad \omega_0 = 2\pi f_0.$$
///
/// Bei DC gilt $H(0) = +1$ ($0^\circ$), bei `break_hz` beträgt die Phase exakt $-90^\circ$.
pub fn allpass_1st_order_zpk(break_hz: f64) -> FilterResult<AnalogZpk> {
    validate_hz(break_hz)?;
    let w0 = TAU * break_hz;
    AnalogZpk::new(
        vec![Complex64::new(w0, 0.0)],
        vec![Complex64::new(-w0, 0.0)],
        -1.0,
    )
}

/// Erzeugt ein analoges Allpass-Phasenkorrekturglied 2. Ordnung ($|H(j\omega)| \equiv 1$):
/// $$H(s) = \frac{s^2 - (\omega_0 / Q) s + \omega_0^2}{s^2 + (\omega_0 / Q) s + \omega_0^2}, \quad \omega_0 = 2\pi f_0.$$
///
/// Bei DC gilt $H(0) = +1$ ($0^\circ$), bei `center_hz` beträgt die Phase exakt $-180^\circ$.
pub fn allpass_2nd_order_zpk(center_hz: f64, q: f64) -> FilterResult<AnalogZpk> {
    validate_hz(center_hz)?;
    if !q.is_finite() || q <= 0.0 {
        return Err(FilterError::InvalidQualityFactor(q));
    }

    let w0 = TAU * center_hz;
    let (p1, p2) = map_quadratic_roots(Complex64::new(-1.0, 0.0), w0 / q, w0);
    let z1 = Complex64::new(-p1.re, p1.im);
    let z2 = Complex64::new(-p2.re, p2.im);

    AnalogZpk::new(vec![z1, z2], vec![p1, p2], 1.0)
}

/// Transformiert einen normierten Tiefpass-Prototyp gemäß [`FilterBand`].
///
/// Für [`FilterBand::Allpass`] wird ein Allpass 2. Ordnung unabhängig von `proto` geliefert.
pub fn transform_analog_zpk(proto: &AnalogZpk, band: FilterBand) -> FilterResult<AnalogZpk> {
    match band {
        FilterBand::Lowpass { cutoff_hz } => {
            validate_hz(cutoff_hz)?;
            lp2lp_zpk(proto, TAU * cutoff_hz)
        }
        FilterBand::Highpass { cutoff_hz } => {
            validate_hz(cutoff_hz)?;
            lp2hp_zpk(proto, TAU * cutoff_hz)
        }
        FilterBand::Bandpass { low_hz, high_hz } => {
            let (w0, bw) = band_edges_to_w0_bw_rad(low_hz, high_hz)?;
            lp2bp_zpk(proto, w0, bw)
        }
        FilterBand::Bandstop { low_hz, high_hz } => {
            let (w0, bw) = band_edges_to_w0_bw_rad(low_hz, high_hz)?;
            lp2bs_zpk(proto, w0, bw)
        }
        FilterBand::Allpass { center_hz, q } => allpass_2nd_order_zpk(center_hz, q),
    }
}

/// Entwirft direkt ein analoges Filter in ZPK-Form für gegebene [`FilterFamily`],
/// Ordnung `order` und Zielband [`FilterBand`].
pub fn design_analog_zpk(
    family: FilterFamily,
    order: usize,
    band: FilterBand,
) -> FilterResult<AnalogZpk> {
    if let FilterBand::Allpass { center_hz, q } = band {
        return allpass_2nd_order_zpk(center_hz, q);
    }
    let proto = prototype_zpk(family, order)?;
    transform_analog_zpk(&proto, band)
}

/// Wandelt Bandgrenzen `(low_hz, high_hz)` in $\text{Hz}$ validiert in
/// Mittenkreisfrequenz und Bandbreite `(w0_rad_s, bw_rad_s)` in $\text{rad/s}$ um.
///
/// Gibt [`FilterError::InvalidBandEdges`] zurück, falls nicht `0 < low_hz < high_hz`
/// gilt oder ein Wert nicht endlich ist.
pub fn band_edges_to_w0_bw_rad(low_hz: f64, high_hz: f64) -> FilterResult<(f64, f64)> {
    if !low_hz.is_finite() || !high_hz.is_finite() || low_hz <= 0.0 || low_hz >= high_hz {
        return Err(FilterError::InvalidBandEdges { low_hz, high_hz });
    }
    let w0 = TAU * (low_hz * high_hz).sqrt();
    let bw = TAU * (high_hz - low_hz);
    Ok((w0, bw))
}

/// Löst $s^2 - r_{\text{eff}} B s + \omega_0^2 = 0$ auslöschungsfrei unter exakter
/// Erhaltung der konjugiert-komplexen Symmetrie.
fn map_quadratic_roots(r_eff: Complex64, bw: f64, w0: f64) -> (Complex64, Complex64) {
    if r_eff.im < 0.0 {
        let (s1, s2) = map_quadratic_roots(r_eff.conj(), bw, w0);
        return (s1.conj(), s2.conj());
    }

    if r_eff.im == 0.0 {
        let hb = 0.5 * bw * r_eff.re;
        let disc = hb * hb - w0 * w0;
        if disc < 0.0 {
            let im = (-disc).sqrt();
            (Complex64::new(hb, im), Complex64::new(hb, -im))
        } else {
            let root_d = disc.sqrt();
            let s1 = if hb >= 0.0 { hb + root_d } else { hb - root_d };
            let s2 = (w0 * w0) / s1;
            (Complex64::new(s1, 0.0), Complex64::new(s2, 0.0))
        }
    } else if r_eff.re == 0.0 {
        let hi = 0.5 * bw * r_eff.im;
        let rad = hi.hypot(w0);
        (Complex64::new(0.0, hi + rad), Complex64::new(0.0, hi - rad))
    } else {
        let hb = 0.5 * bw * r_eff;
        let disc = (hb * hb - Complex64::new(w0 * w0, 0.0)).sqrt();
        let sign = if hb.re * disc.re + hb.im * disc.im >= 0.0 {
            1.0
        } else {
            -1.0
        };
        let s1 = hb + sign * disc;
        let s2 = Complex64::new(w0 * w0, 0.0) / s1;
        (s1, s2)
    }
}

fn partition_nonzero_zeros(zeros: &[Complex64]) -> (Vec<Complex64>, usize) {
    let mut non_zero = Vec::with_capacity(zeros.len());
    let mut origin_count = 0;
    for &z in zeros {
        if z.norm_sqr() == 0.0 {
            origin_count += 1;
        } else {
            non_zero.push(z);
        }
    }
    (non_zero, origin_count)
}

fn interleaved_neg_ratio(non_zero_zeros: &[Complex64], poles: &[Complex64]) -> f64 {
    let mut acc = Complex64::new(1.0, 0.0);
    let pairs = non_zero_zeros.len().min(poles.len());
    for i in 0..pairs {
        acc *= (-non_zero_zeros[i]) / (-poles[i]);
    }
    for &z in &non_zero_zeros[pairs..] {
        acc *= -z;
    }
    for &p in &poles[pairs..] {
        acc /= -p;
    }
    acc.re
}

fn validate_hz(freq_hz: f64) -> FilterResult<()> {
    if !freq_hz.is_finite() || freq_hz <= 0.0 {
        return Err(FilterError::InvalidAnalogFrequency(freq_hz));
    }
    Ok(())
}

fn validate_omega(omega: f64) -> FilterResult<()> {
    if !omega.is_finite() || omega <= 0.0 {
        return Err(FilterError::InvalidAnalogFrequency(omega / TAU));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prototypes::BesselNorm;
    use approx::assert_abs_diff_eq;

    #[test]
    fn all_families_satisfy_exact_s_domain_substitution_for_lp_hp_bp_bs() {
        let families = [
            FilterFamily::Butterworth,
            FilterFamily::Chebyshev1 { ripple_db: 1.0 },
            FilterFamily::Chebyshev2 {
                stopband_atten_db: 40.0,
            },
            FilterFamily::Elliptic {
                ripple_db: 1.0,
                stopband_atten_db: 45.0,
            },
            FilterFamily::Bessel {
                norm: BesselNorm::Cutoff3dB,
            },
            FilterFamily::LinkwitzRiley,
        ];

        let order = 4;
        let fc = 1_200.0;
        let f_lo = 450.0_f64;
        let f_hi = 3_500.0_f64;
        let wc = TAU * fc;
        let w0 = TAU * (f_lo * f_hi).sqrt();
        let bw = TAU * (f_hi - f_lo);

        for &family in &families {
            let proto = prototype_zpk(family, order).unwrap();

            let lp = transform_analog_zpk(&proto, FilterBand::Lowpass { cutoff_hz: fc }).unwrap();
            let hp = transform_analog_zpk(&proto, FilterBand::Highpass { cutoff_hz: fc }).unwrap();
            let bp = transform_analog_zpk(
                &proto,
                FilterBand::Bandpass {
                    low_hz: f_lo,
                    high_hz: f_hi,
                },
            )
            .unwrap();
            let bs = transform_analog_zpk(
                &proto,
                FilterBand::Bandstop {
                    low_hz: f_lo,
                    high_hz: f_hi,
                },
            )
            .unwrap();

            assert!(lp.is_stable() && hp.is_stable() && bp.is_stable() && bs.is_stable());
            assert_eq!(lp.poles.len(), order);
            assert_eq!(hp.poles.len(), order);
            assert_eq!(bp.poles.len(), 2 * order);
            assert_eq!(bs.poles.len(), 2 * order);
            assert_eq!(bs.zeros.len(), 2 * order);

            for i in 0..25 {
                let f = 25.0 * 800.0_f64.powf(i as f64 / 24.0);
                let s = Complex64::new(0.0, TAU * f);

                let ref_lp = proto.eval_s(s / wc);
                let ref_hp = proto.eval_s(Complex64::new(wc, 0.0) / s);
                let ref_bp = proto.eval_s((s * s + w0 * w0) / (s * bw));
                let ref_bs = proto.eval_s((s * bw) / (s * s + w0 * w0));

                assert_abs_diff_eq!((lp.freq_response_hz(f) - ref_lp).norm(), 0.0, epsilon = 1e-11);
                assert_abs_diff_eq!((hp.freq_response_hz(f) - ref_hp).norm(), 0.0, epsilon = 1e-11);
                assert_abs_diff_eq!((bp.freq_response_hz(f) - ref_bp).norm(), 0.0, epsilon = 1e-11);
                assert_abs_diff_eq!((bs.freq_response_hz(f) - ref_bs).norm(), 0.0, epsilon = 1e-11);
            }
        }
    }

    #[test]
    fn allpass_1st_and_2nd_order_preserve_unit_magnitude_and_phase_points() {
        let ap1 = allpass_1st_order_zpk(1_000.0).unwrap();
        let ap2 = allpass_2nd_order_zpk(1_000.0, 0.707).unwrap();

        assert!(ap1.is_stable() && ap2.is_stable());
        assert_abs_diff_eq!(ap1.freq_response_hz(0.0).re, 1.0, epsilon = 1e-14);
        assert_abs_diff_eq!(ap2.freq_response_hz(0.0).re, 1.0, epsilon = 1e-14);

        assert_abs_diff_eq!(ap1.phase_deg_hz(1_000.0), -90.0, epsilon = 1e-12);
        assert_abs_diff_eq!(ap2.phase_deg_hz(1_000.0).abs(), 180.0, epsilon = 1e-12);

        for i in 0..=80 {
            let f = 10.0 * 10_000.0_f64.powf(i as f64 / 80.0);
            assert_abs_diff_eq!(ap1.magnitude_hz(f), 1.0, epsilon = 1e-14);
            assert_abs_diff_eq!(ap2.magnitude_hz(f), 1.0, epsilon = 1e-14);
            assert!(ap1.group_delay_hz(f) > 0.0);
            assert!(ap2.group_delay_hz(f) > 0.0);
        }
    }

    #[test]
    fn rejects_invalid_band_parameters() {
        let proto = prototype_zpk(FilterFamily::Butterworth, 2).unwrap();
        assert!(matches!(
            transform_analog_zpk(&proto, FilterBand::Lowpass { cutoff_hz: 0.0 }),
            Err(FilterError::InvalidAnalogFrequency(_))
        ));
        assert!(matches!(
            transform_analog_zpk(
                &proto,
                FilterBand::Bandpass {
                    low_hz: 1_000.0,
                    high_hz: 500.0
                }
            ),
            Err(FilterError::InvalidBandEdges { .. })
        ));
        assert!(matches!(
            allpass_2nd_order_zpk(1_000.0, 0.0),
            Err(FilterError::InvalidQualityFactor(_))
        ));
    }
}
