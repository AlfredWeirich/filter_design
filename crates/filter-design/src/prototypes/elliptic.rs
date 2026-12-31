//! Normierter analoger elliptischer Tiefpass-Prototyp (Cauer-Filter, $\Omega_p = 1\,\text{rad/s}$).
//!
//! Implementierung nach der exakten Jacobi-elliptischen Synthese (Orfanidis / Parks-Burrus),
//! konventionsgleich zu `scipy.signal.ellipap`.

use core::f64::consts::{LN_10, PI};
use num_complex::Complex64;

use crate::error::{FilterError, FilterResult};
use crate::math::elliptic_fn::{
    ellipk, ellipk_comp, jacobi_asn_imag, jacobi_elliptic_complex_with_comp,
    jacobi_elliptic_with_comp,
};
#[allow(unused_imports)]
use crate::prelude::*;
use crate::prototypes::chebyshev1::cheb1ap;
use crate::zpk::AnalogZpk;

/// Maximal unterstützte Ordnung für elliptische Prototypen.
pub const MAX_ELLIPTIC_ORDER: usize = 32;

/// Berechnet den elliptischen Modul $k = 1 / \Omega_s \in (0, 1)$ für ein gegebenes
/// elliptisches Filter `(order, ripple_db, stopband_atten_db)` mit `order >= 2`.
///
/// Daraus folgt unmittelbar die exakte Sperrbereichskante $\Omega_s = 1 / k\,\text{rad/s}$,
/// ab der $|H(j\Omega)|_{\text{dB}} \le -R_s\,\text{dB}$ gilt.
pub fn elliptic_selectivity_k(
    order: usize,
    ripple_db: f64,
    stopband_atten_db: f64,
) -> FilterResult<f64> {
    validate_elliptic_params(order, ripple_db, stopband_atten_db)?;
    if order == 1 {
        let eps_p = (0.1 * ripple_db * LN_10).exp_m1().sqrt();
        let eps_s = (0.1 * stopband_atten_db * LN_10).exp_m1().sqrt();
        return Ok(eps_p / eps_s);
    }

    let eps_p = (0.1 * ripple_db * LN_10).exp_m1().sqrt();
    let eps_s = (0.1 * stopband_atten_db * LN_10).exp_m1().sqrt();
    let k1 = eps_p / eps_s;
    let (k, _) = solve_degree_moduli(order, k1)?;
    Ok(k)
}

/// Erzeugt einen normierten analogen elliptischen Tiefpass-Prototyp (Cauer-Filter)
/// der Ordnung `order` mit Durchlass-Welligkeit `ripple_db` und minimaler Sperrdämpfung
/// `stopband_atten_db`.
///
/// Normiert auf die **Durchlassbereichskante $\Omega_p = 1\,\text{rad/s}$**:
/// * $-R_p \le |H(j\Omega)|_{\text{dB}} \le 0$ für $\Omega \in [0, 1]$
/// * $|H(j\cdot 1)|_{\text{dB}} = -R_p\,\text{dB}$
/// * $|H(j\Omega)|_{\text{dB}} \le -R_s\,\text{dB}$ für $\Omega \ge \Omega_s = 1 / k$
pub fn ellipap(order: usize, ripple_db: f64, stopband_atten_db: f64) -> FilterResult<AnalogZpk> {
    validate_elliptic_params(order, ripple_db, stopband_atten_db)?;

    // Ein Cauer-Filter 1. Ordnung besitzt keine endlichen Nullstellen und ist identisch zu Cheby1.
    if order == 1 {
        return cheb1ap(1, ripple_db);
    }

    let eps_p_sq = (0.1 * ripple_db * LN_10).exp_m1();
    let eps_p = eps_p_sq.sqrt();
    let eps_s = (0.1 * stopband_atten_db * LN_10).exp_m1().sqrt();
    let k1 = eps_p / eps_s;

    let (k, kp) = solve_degree_moduli(order, k1)?;
    let cap_k = ellipk_comp(kp)?;
    let cap_k1 = ellipk(k1)?;

    // Imaginaere Nullstellen-Verschiebung v0 = -j * asn(j / eps_p, k1) / (N * K(k1)).
    let v0 = jacobi_asn_imag(1.0 / eps_p, k1)? / (order as f64 * cap_k1);

    let num_pairs = order / 2;
    let mut zeros = Vec::with_capacity(2 * num_pairs);
    let mut poles = Vec::with_capacity(order);
    let mut gain = 1.0_f64;

    for m in 1..=num_pairs {
        let u_m = (2 * m - 1) as f64 / order as f64;

        // Endliche Sperrbereichs-Nullstellen: z_m = ±j / (k * cd(u_m * K, k)).
        let cd_real = jacobi_elliptic_with_comp(u_m * cap_k, k, kp)?.cd;
        let wz = 1.0 / (k * cd_real);
        zeros.push(Complex64::new(0.0, wz));
        zeros.push(Complex64::new(0.0, -wz));

        // Polstellen: s_m = j * cd((u_m - j * v0) * K, k) in der linken Halbebene.
        let arg = Complex64::new(u_m * cap_k, -v0 * cap_k);
        let cd_c = jacobi_elliptic_complex_with_comp(arg, k, kp)?.cd;
        let p_re = -cd_c.im.abs();
        let p_im = cd_c.re.abs();
        poles.push(Complex64::new(p_re, p_im));
        poles.push(Complex64::new(p_re, -p_im));
        gain *= (p_re * p_re + p_im * p_im) / (wz * wz);
    }

    if order % 2 == 1 {
        let arg0 = Complex64::new(cap_k, -v0 * cap_k);
        let cd0 = jacobi_elliptic_complex_with_comp(arg0, k, kp)?.cd;
        let p_real = -cd0.im.abs();
        poles.push(Complex64::new(p_real, 0.0));
        gain *= -p_real;
    }

    if order.is_multiple_of(2) {
        gain /= (1.0 + eps_p_sq).sqrt();
    }

    AnalogZpk::new(zeros, poles, gain)
}

fn validate_elliptic_params(
    order: usize,
    ripple_db: f64,
    stopband_atten_db: f64,
) -> FilterResult<()> {
    if order == 0 {
        return Err(FilterError::InvalidOrder(0));
    }
    if !ripple_db.is_finite()
        || !stopband_atten_db.is_finite()
        || ripple_db <= 0.0
        || stopband_atten_db <= ripple_db
    {
        return Err(FilterError::InvalidRippleSpec {
            gpass_db: ripple_db,
            gstop_db: stopband_atten_db,
        });
    }
    if order > MAX_ELLIPTIC_ORDER {
        return Err(FilterError::OrderTooHigh {
            order,
            max: MAX_ELLIPTIC_ORDER,
        });
    }
    Ok(())
}

/// Löst die Gradgleichung $K'(k) / K(k) = \frac{1}{N} \frac{K'(k_1)}{K(k_1)}$ über die
/// schnell konvergierenden Jacobi-Theta-Reihen des Nomes $q = e^{-\pi r}$ ($r \ge 1$) und
/// gibt sowohl den Modul $k$ als auch den auslöschungsfreien komplementären Modul $k'$ zurück.
fn solve_degree_moduli(order: usize, k1: f64) -> FilterResult<(f64, f64)> {
    if !k1.is_finite() || k1 <= 0.0 || k1 >= 1.0 {
        return Err(FilterError::InvalidEllipticModulus(k1));
    }
    let rho = ellipk_comp(k1)? / (order as f64 * ellipk(k1)?);
    let (k, kp) = if rho >= 1.0 {
        let k = theta_modulus_from_nome_ratio(rho);
        let kp = ((1.0 - k) * (1.0 + k)).max(0.0).sqrt();
        (k, kp)
    } else {
        let kp = theta_modulus_from_nome_ratio(1.0 / rho);
        let k = ((1.0 - kp) * (1.0 + kp)).max(0.0).sqrt();
        (k, kp)
    };

    if !k.is_finite() || !kp.is_finite() || !(0.0..1.0).contains(&k) || k <= 0.0 || kp <= 0.0 {
        return Err(FilterError::OrderTooHigh {
            order,
            max: order.saturating_sub(1),
        });
    }
    Ok((k, kp))
}

/// Berechnet $k(r)$ aus $r = K'(k) / K(k) \ge 1$ via Jacobi-Theta-Funktionen:
/// $$k = \left(\frac{\vartheta_2(0, q)}{\vartheta_3(0, q)}\right)^2 = 4\sqrt{q}\left(\frac{\sum_{m=0}^\infty q^{m(m+1)}}{1 + 2\sum_{m=1}^\infty q^{m^2}}\right)^2, \quad q = e^{-\pi r}.$$
fn theta_modulus_from_nome_ratio(r: f64) -> f64 {
    let q = (-PI * r).exp();
    let mut num = 1.0;
    for m in 1..=6 {
        let t = q.powi(m * (m + 1));
        if t == 0.0 {
            break;
        }
        num += t;
    }
    let mut den = 1.0;
    for m in 1..=6 {
        let t = q.powi(m * m);
        if t == 0.0 {
            break;
        }
        den += 2.0 * t;
    }
    let ratio = num / den;
    4.0 * q.sqrt() * ratio * ratio
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    #[test]
    fn rejects_invalid_parameters() {
        assert_eq!(ellipap(0, 1.0, 40.0), Err(FilterError::InvalidOrder(0)));
        assert!(matches!(
            ellipap(4, 10.0, 10.0),
            Err(FilterError::InvalidRippleSpec { .. })
        ));
        assert!(matches!(
            ellipap(4, 0.0, 40.0),
            Err(FilterError::InvalidRippleSpec { .. })
        ));
        assert!(matches!(
            ellipap(33, 1.0, 40.0),
            Err(FilterError::OrderTooHigh { order: 33, max: 32 })
        ));
    }

    #[test]
    fn elliptic_passband_stopband_and_gain_invariants_hold() {
        let cases = [(1.0, 50.0), (0.1, 80.0)];

        for &(rp, rs) in &cases {
            for order in 1..=10 {
                let zpk = ellipap(order, rp, rs).unwrap();
                assert!(zpk.is_stable());
                assert_eq!(zpk.poles().len(), order);
                assert_eq!(zpk.zeros().len(), 2 * (order / 2));

                let expected_dc_db = if order % 2 == 0 { -rp } else { 0.0 };
                assert_abs_diff_eq!(zpk.magnitude_db_omega(0.0), expected_dc_db, epsilon = 1e-11);
                assert_abs_diff_eq!(zpk.magnitude_db_omega(1.0), -rp, epsilon = 1e-11);

                // Durchlassbereich [0, 1]
                for i in 0..=200 {
                    let w = i as f64 / 200.0;
                    let db = zpk.magnitude_db_omega(w);
                    assert!(
                        (-rp - 1e-11..=1e-11).contains(&db),
                        "Ellip Passband-Verletzung (N={order}, Rp={rp}, Rs={rs}, w={w}): {db} dB"
                    );
                }

                // Sperrbereich ab ws = 1 / k
                if order >= 2 {
                    let k = elliptic_selectivity_k(order, rp, rs).unwrap();
                    let ws = 1.0 / k;
                    assert_abs_diff_eq!(zpk.magnitude_db_omega(ws), -rs, epsilon = 1e-10);

                    if order.is_multiple_of(2) {
                        assert_abs_diff_eq!(
                            zpk.gain(),
                            10.0_f64.powf(-rs / 20.0),
                            epsilon = 1e-11
                        );
                    }

                    for i in 0..=200 {
                        let w = ws * 50.0_f64.powf(i as f64 / 200.0);
                        let db = zpk.magnitude_db_omega(w);
                        assert!(
                            db <= -rs + 1e-10,
                            "Ellip Sperrbereich-Verletzung (N={order}, Rp={rp}, Rs={rs}, w={w}): {db} dB"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn elliptic_order_4_matches_reference_zeros_and_stopband_edge() {
        // Unabhängig per AGM + Bisektion verifizierte Werte für ellipap(4, 1.0, 40.0):
        // ws = 1 / k = 1.515484074322, Nullstellen bei ±j*1.609550401225 und ±j*3.525287432996.
        let zpk = ellipap(4, 1.0, 40.0).unwrap();
        let mut pos_zeros: Vec<f64> = zpk
            .zeros()
            .iter()
            .filter(|z| z.im > 0.0)
            .map(|z| z.im)
            .collect();
        pos_zeros.sort_by(f64::total_cmp);

        assert_eq!(pos_zeros.len(), 2);
        assert_abs_diff_eq!(pos_zeros[0], 1.609_550_401_225, epsilon = 1e-11);
        assert_abs_diff_eq!(pos_zeros[1], 3.525_287_432_996, epsilon = 1e-11);

        // Außerdem exakte Gleichstrom- und Grenzkontrolle
        assert_abs_diff_eq!(zpk.magnitude_db_omega(0.0), -1.0, epsilon = 1e-12);
        assert_abs_diff_eq!(zpk.magnitude_db_omega(1.0), -1.0, epsilon = 1e-12);
        let ws = 1.0 / elliptic_selectivity_k(4, 1.0, 40.0).unwrap();
        assert_abs_diff_eq!(ws, 1.515_484_074_322, epsilon = 1e-11);
        assert_abs_diff_eq!(zpk.magnitude_db_omega(ws), -40.0, epsilon = 1e-11);
    }

    #[test]
    fn high_order_elliptic_up_to_32_preserves_stability_and_precision() {
        // Bis N = 32 (inkl. extrem kleinem k' ~ 4e-7 bei N=24, Rp=1, Rs=40 mit ws - 1 ~ 8e-14).
        for &(order, rp, rs) in &[(20, 0.5, 60.0), (24, 1.0, 40.0), (32, 0.5, 100.0)] {
            let zpk = ellipap(order, rp, rs).unwrap();
            assert!(zpk.is_stable(), "Instabil bei N={order}");
            assert_eq!(zpk.poles().len(), order);
            assert_eq!(zpk.zeros().len(), 2 * (order / 2));
            let expected_dc = if order.is_multiple_of(2) { -rp } else { 0.0 };
            assert_abs_diff_eq!(zpk.magnitude_db_omega(0.0), expected_dc, epsilon = 1e-9);
            assert_abs_diff_eq!(zpk.magnitude_db_omega(1.0), -rp, epsilon = 1e-8);
            let ws = 1.0 / elliptic_selectivity_k(order, rp, rs).unwrap();
            assert_abs_diff_eq!(zpk.magnitude_db_omega(ws), -rs, epsilon = 1e-7);
        }

        // Wenn ws - 1 unterhalb der IEEE-754-f64-Auflösung (< ULP(1.0)) kollabiert, sauber OrderTooHigh liefern.
        assert!(matches!(
            ellipap(32, 3.0, 20.0),
            Err(FilterError::OrderTooHigh { .. })
        ));
    }
}
