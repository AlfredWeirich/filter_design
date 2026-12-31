//! Numerisch optimale Faktorisierung einer digitalen [`DigitalZpk`]-Übertragungsfunktion
//! in kaskadierte Second-Order Sections ([`Biquad`]) mit gemeinsamer Pol-Sortierung,
//! [`SosPairing`]-Modi (`Nearest`, `KeepOdd`, `Minimal`) und kumulativer $L_\infty$-Knotenskalierung.

use core::f64::consts::PI;
use num_complex::Complex64;

use crate::digital::biquad::Biquad;
use crate::error::{FilterError, FilterResult};
#[allow(unused_imports)]
use crate::prelude::*;
use crate::zpk::{DigitalZpk, split_conjugate_pairs};

/// Paarungs- und Ordnungsstrategie für [`zpk2sos_with_pairing`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SosPairing {
    /// Gemeinsame Pol-Sortierung nach Einheitskreis-Nähe; paart reelle Pole bevorzugt zu
    /// Sektionen 2. Ordnung, sodass bei ungerader Ordnung der unkritischste Pol 1. Ordnung bleibt
    /// (analog `scipy.signal.zpk2sos(..., pairing='nearest')`).
    #[default]
    Nearest,
    /// Behält bei ungerader Gesamtordnung den Einheitskreis-nächsten reellen Pol direkt als
    /// Sektion 1. Ordnung bei (analog `scipy.signal.zpk2sos(..., pairing='keep_odd')`).
    KeepOdd,
    /// Kürzt vorab exakte Pol-Nullstellen-Paare im Ursprung (`z = 0`) und nutzt anschließend
    /// [`Self::KeepOdd`] für minimale Sektions- und Verzögerungsordnung (`pairing='minimal'`).
    Minimal,
}

/// Token für eine reelle oder im Unendlichen liegende digitale Nullstelle.
#[derive(Debug, Clone, Copy, PartialEq)]
enum RealZeroToken {
    /// Endliche reelle Nullstelle `r`: Faktor $(1 - r z^{-1})$.
    Finite(f64),
    /// Fehlende endliche Nullstelle (bei `poles.len() > zeros.len()`): Faktor $z^{-1}$.
    Infinity,
}

impl RealZeroToken {
    fn distance_to(self, target: Complex64) -> f64 {
        match self {
            Self::Finite(r) => (target - Complex64::new(r, 0.0)).norm(),
            Self::Infinity => f64::MAX * 0.5,
        }
    }
}

/// Eintrag im gemeinsamen Pol-Pool für einheitskreisbasierte Sortierung.
#[derive(Debug, Clone, Copy)]
enum PoleItem {
    Complex(Complex64),
    Real(f64),
}

impl PoleItem {
    fn radius(self) -> f64 {
        match self {
            Self::Complex(p) => p.norm(),
            Self::Real(r) => r.abs(),
        }
    }
}

/// Wandelt eine digitale ZPK-Übertragungsfunktion mit Standard-Strategie [`SosPairing::Nearest`]
/// in eine numerisch stabile Kaskade aus Biquad-Sektionen (SOS) um.
pub fn zpk2sos(zpk: &DigitalZpk) -> FilterResult<Vec<Biquad>> {
    zpk2sos_with_pairing(zpk, SosPairing::Nearest)
}

/// Wandelt eine digitale ZPK-Übertragungsfunktion gemäß `pairing` in eine numerisch stabile
/// Kaskade aus Biquad-Sektionen (SOS) um.
///
/// Vorgehensweise:
/// 1. Gruppierung konjugiert-komplexer Paare und reeller Wurzeln (bei [`SosPairing::Minimal`]
///    mit vorangehender Ursprungskürzung $z = 0$).
/// 2. Gemeinsame Sortierung komplexer und reeller Pole nach Nähe zum Einheitskreis.
/// 3. Greedy-Zuordnung des nächstgelegenen Nullstellenpaars unter Wahrung der Parität.
/// 4. Kumulative $L_\infty$-Knotenskalierung über ein logarithmisch verdichtetes Testgitter
///    mit abschließender Durchlassbereichs-Nachpolierung.
pub fn zpk2sos_with_pairing(zpk: &DigitalZpk, pairing: SosPairing) -> FilterResult<Vec<Biquad>> {
    if zpk.zeros().len() > zpk.poles().len() {
        return Err(FilterError::ImproperTransferFunction {
            num_zeros: zpk.zeros().len(),
            num_poles: zpk.poles().len(),
        });
    }
    if zpk.poles().is_empty() {
        return Ok(vec![Biquad::new([zpk.gain(), 0.0, 0.0], [1.0, 0.0, 0.0])?]);
    }

    let (complex_poles, mut real_poles) = split_conjugate_pairs(zpk.poles())?;
    let (mut complex_zeros, mut finite_real_zeros) = split_conjugate_pairs(zpk.zeros())?;

    if pairing == SosPairing::Minimal {
        let mut zero_poles = real_poles.iter().filter(|p| p.abs() <= 1e-14).count();
        let mut zero_zeros = finite_real_zeros
            .iter()
            .filter(|z| z.abs() <= 1e-14)
            .count();
        let mut cancel = zero_poles.min(zero_zeros);
        if cancel > 0 {
            let mut rem_p = cancel;
            real_poles.retain(|p| {
                if rem_p > 0 && p.abs() <= 1e-14 {
                    rem_p -= 1;
                    false
                } else {
                    true
                }
            });
            zero_poles -= cancel;
            let _ = zero_poles;
            let mut rem_z = cancel;
            finite_real_zeros.retain(|z| {
                if rem_z > 0 && z.abs() <= 1e-14 {
                    rem_z -= 1;
                    false
                } else {
                    true
                }
            });
            zero_zeros -= cancel;
            let _ = zero_zeros;
            cancel = 0;
            let _ = cancel;
        }
        if complex_poles.is_empty() && real_poles.is_empty() {
            return Ok(vec![Biquad::new([zpk.gain(), 0.0, 0.0], [1.0, 0.0, 0.0])?]);
        }
    }

    let total_poles = 2 * complex_poles.len() + real_poles.len();
    let total_zeros = 2 * complex_zeros.len() + finite_real_zeros.len();

    let mut real_zeros: Vec<RealZeroToken> = finite_real_zeros
        .into_iter()
        .map(RealZeroToken::Finite)
        .collect();
    for _ in 0..(total_poles.saturating_sub(total_zeros)) {
        real_zeros.push(RealZeroToken::Infinity);
    }

    // Gemeinsamer Pol-Pool, aufsteigend nach Betrag sortiert; `.pop()` liefert den
    // Einheitskreis-nächsten (kritischsten) Pol zuerst. Nach `.reverse()` steht er zuletzt.
    let mut poles: Vec<PoleItem> = Vec::with_capacity(complex_poles.len() + real_poles.len());
    poles.extend(complex_poles.into_iter().map(PoleItem::Complex));
    poles.extend(real_poles.into_iter().map(PoleItem::Real));
    poles.sort_by(|a, b| a.radius().total_cmp(&b.radius()));

    let mut sections = Vec::with_capacity(total_poles.div_ceil(2));

    while let Some(item) = poles.pop() {
        let rem_deg_after = poles
            .iter()
            .map(|p| match p {
                PoleItem::Complex(_) => 2,
                PoleItem::Real(_) => 1,
            })
            .sum::<usize>();
        let rem_deg = rem_deg_after
            + match item {
                PoleItem::Complex(_) => 2,
                PoleItem::Real(_) => 1,
            };

        match item {
            PoleItem::Complex(p) => {
                let a = [1.0, -2.0 * p.re, p.norm_sqr()];
                let b = pick_zero_quad(p, p, &mut complex_zeros, &mut real_zeros);
                sections.push(Biquad::new(b, a)?);
            }
            PoleItem::Real(p1) => {
                let best_real_partner = poles
                    .iter()
                    .enumerate()
                    .filter_map(|(idx, it)| match it {
                        PoleItem::Real(p2) => Some((idx, *p2, (p1 - p2).abs())),
                        PoleItem::Complex(_) => None,
                    })
                    .min_by(|a, b| a.2.total_cmp(&b.2));

                let keep_single = (matches!(pairing, SosPairing::KeepOdd | SosPairing::Minimal)
                    && !rem_deg.is_multiple_of(2))
                    || best_real_partner.is_none();

                if keep_single {
                    let b = match take_nearest_real_token(&mut real_zeros, Complex64::new(p1, 0.0))
                    {
                        Some(RealZeroToken::Finite(r1)) => [1.0, -r1, 0.0],
                        Some(RealZeroToken::Infinity) | None => [0.0, 1.0, 0.0],
                    };
                    let a = [1.0, -p1, 0.0];
                    sections.push(Biquad::new(b, a)?);
                } else if let Some((partner_idx, p2, _)) = best_real_partner {
                    poles.remove(partner_idx);
                    let a = [1.0, -(p1 + p2), p1 * p2];
                    let b = pick_zero_quad(
                        Complex64::new(p1, 0.0),
                        Complex64::new(p2, 0.0),
                        &mut complex_zeros,
                        &mut real_zeros,
                    );
                    sections.push(Biquad::new(b, a)?);
                }
            }
        }
    }

    sections.reverse();

    if zpk.gain() == 0.0 {
        sections[0].scale_b(0.0);
        return Ok(sections);
    }

    distribute_and_polish_gain(zpk, &mut sections);
    Ok(sections)
}

fn pick_zero_quad(
    target1: Complex64,
    target2: Complex64,
    complex_zeros: &mut Vec<Complex64>,
    real_zeros: &mut Vec<RealZeroToken>,
) -> [f64; 3] {
    let best_c = complex_zeros
        .iter()
        .enumerate()
        .map(|(i, &z)| {
            let d = (target1 - z).norm().min((target1 - z.conj()).norm());
            (i, d)
        })
        .min_by(|a, b| a.1.total_cmp(&b.1));

    let finite_reals = real_zeros
        .iter()
        .filter(|t| matches!(t, RealZeroToken::Finite(_)))
        .count();
    let can_pick_real_pair =
        real_zeros.len() >= 2 && (complex_zeros.is_empty() || finite_reals >= 2);
    let best_r_dist = if can_pick_real_pair {
        real_zeros
            .iter()
            .map(|t| t.distance_to(target1))
            .fold(f64::INFINITY, f64::min)
    } else {
        f64::INFINITY
    };

    if let Some((idx, dist_c)) = best_c
        && (!can_pick_real_pair || dist_c <= best_r_dist)
    {
        let z = complex_zeros.swap_remove(idx);
        return [1.0, -2.0 * z.re, z.norm_sqr()];
    }

    let t1 = take_nearest_real_token(real_zeros, target1);
    let t2 = take_nearest_real_token(real_zeros, target2);
    match (t1, t2) {
        (Some(RealZeroToken::Finite(r1)), Some(RealZeroToken::Finite(r2))) => {
            [1.0, -(r1 + r2), r1 * r2]
        }
        (Some(RealZeroToken::Finite(r1)), Some(RealZeroToken::Infinity))
        | (Some(RealZeroToken::Infinity), Some(RealZeroToken::Finite(r1))) => [0.0, 1.0, -r1],
        (Some(RealZeroToken::Infinity), Some(RealZeroToken::Infinity)) => [0.0, 0.0, 1.0],
        (Some(RealZeroToken::Finite(r1)), None) => [1.0, -r1, 0.0],
        (Some(RealZeroToken::Infinity), None) => [0.0, 1.0, 0.0],
        (None, _) => [1.0, 0.0, 0.0],
    }
}

fn take_nearest_real_token(
    tokens: &mut Vec<RealZeroToken>,
    target: Complex64,
) -> Option<RealZeroToken> {
    let best_idx = tokens
        .iter()
        .enumerate()
        .min_by(|a, b| a.1.distance_to(target).total_cmp(&b.1.distance_to(target)))
        .map(|(i, _)| i)?;
    Some(tokens.swap_remove(best_idx))
}

/// Erzeugt ein logarithmisch um DC und Nyquist verdichtetes Frequenzraster inklusive
/// Umgebung aller Pol- und Nullstellenwinkel für robuste $L_\infty$-Skalierung.
fn build_scaling_omegas(zpk: &DigitalZpk) -> Vec<f64> {
    let mut omegas = Vec::with_capacity(260 + 3 * (zpk.poles().len() + zpk.zeros().len()));
    omegas.push(0.0);
    omegas.push(PI);

    // 96 logarithmische Stützstellen in [1e-7 * pi, 0.5 * pi] und Spiegelung nahe Nyquist.
    let base = 1e-7 * PI;
    let ratio = 0.5e7_f64;
    for j in 0..96 {
        let w = base * ratio.powf(j as f64 / 95.0);
        omegas.push(w);
        omegas.push(PI - w);
    }
    for j in 0..=64 {
        omegas.push(PI * j as f64 / 64.0);
    }
    for &p in zpk.poles().iter().chain(zpk.zeros().iter()) {
        let w0 = p.arg().abs().clamp(0.0, PI);
        let bw = (1.0 - p.norm()).abs().max(1e-6);
        omegas.push(w0);
        omegas.push((w0 - bw).max(0.0));
        omegas.push((w0 + bw).min(PI));
    }
    omegas
}

/// Führt kumulative $L_\infty$-Knotenskalierung über alle Zwischenknoten der Kaskade durch
/// und poliert die letzte Sektion am Maximum des ZPK-Betragsgangs nach.
fn distribute_and_polish_gain(zpk: &DigitalZpk, sections: &mut [Biquad]) {
    let k_len = sections.len();
    if k_len == 1 {
        sections[0].scale_b(zpk.gain());
        return;
    }

    let test_omegas = build_scaling_omegas(zpk);
    let mut g_target = 0.0_f64;
    let mut w_best = 0.0_f64;
    for &w in &test_omegas {
        let mag = zpk.magnitude(w);
        if mag > g_target {
            g_target = mag;
            w_best = w;
        }
    }

    let ln_gain = zpk.gain().abs().ln();
    let sign = zpk.gain().signum();

    if !g_target.is_finite() || g_target <= 0.0 {
        let s_each = (ln_gain / k_len as f64).exp();
        for sec in sections.iter_mut() {
            sec.scale_b(s_each);
        }
        sections[0].scale_b(sign);
        return;
    }

    let ln_target = g_target.ln();
    let mut cum_h = vec![Complex64::new(1.0, 0.0); test_omegas.len()];
    let mut applied_scales = vec![1.0_f64; k_len - 1];
    let mut log_s_sum = 0.0_f64;
    let mut ok = true;

    for (m, applied) in applied_scales.iter_mut().enumerate() {
        let mut peak_m = 0.0_f64;
        for (ch, &w) in cum_h.iter_mut().zip(&test_omegas) {
            *ch *= sections[m].freq_response(w);
            peak_m = peak_m.max(ch.norm());
        }
        let desired_ln_m = ln_target * ((m + 1) as f64 / k_len as f64);
        if peak_m.is_finite() && peak_m > 1e-300 {
            let ln_s = desired_ln_m - peak_m.ln();
            if (-700.0..=700.0).contains(&ln_s) {
                let s_m = ln_s.exp();
                sections[m].scale_b(s_m);
                for ch in &mut cum_h {
                    *ch *= s_m;
                }
                *applied = s_m;
                log_s_sum += ln_s;
            } else {
                ok = false;
                break;
            }
        }
    }

    let ln_last = ln_gain - log_s_sum;
    if ok && (-700.0..=700.0).contains(&ln_last) {
        sections[k_len - 1].scale_b(sign * ln_last.exp());
    } else {
        // Fallback: kumulative Zwischenskalierung zurücknehmen und logarithmisch gleichverteilen.
        for (sec, &s_m) in sections.iter_mut().zip(&applied_scales) {
            sec.scale_b(1.0 / s_m);
        }
        let s_each = (ln_gain / k_len as f64).exp();
        for sec in sections.iter_mut() {
            sec.scale_b(s_each);
        }
        sections[0].scale_b(sign);
    }

    // Feinkorrektur der letzten Sektion am Maximum des ZPK-Betragsgangs.
    let target_h = zpk.freq_response(w_best);
    let actual_h = sections.iter().fold(Complex64::new(1.0, 0.0), |acc, s| {
        acc * s.freq_response(w_best)
    });
    if target_h.norm() > 0.0 && actual_h.norm() > 0.0 {
        let corr = (target_h / actual_h).re;
        if corr.is_finite() && (corr - 1.0).abs() < 1e-4 {
            sections[k_len - 1].scale_b(corr);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::digital::design_digital_zpk;
    use crate::prototypes::FilterFamily;
    use crate::transform::FilterBand;
    use approx::assert_abs_diff_eq;

    #[test]
    fn sos_pairing_modes_and_origin_cancellation() {
        let fs = 48_000.0;
        let zpk5 = design_digital_zpk(
            FilterFamily::Butterworth,
            5,
            FilterBand::Lowpass { cutoff_hz: 2_000.0 },
            fs,
        )
        .unwrap();
        let s_near = zpk2sos_with_pairing(&zpk5, SosPairing::Nearest).unwrap();
        let s_keep = zpk2sos_with_pairing(&zpk5, SosPairing::KeepOdd).unwrap();
        assert_eq!(s_near.len(), 3);
        assert_eq!(s_keep.len(), 3);

        // Minimal kürzt exakte Pol-Nullstellen-Paare im Ursprung z = 0.
        let zpk_cancel = DigitalZpk::new(
            vec![Complex64::new(0.0, 0.0), Complex64::new(-1.0, 0.0)],
            vec![Complex64::new(0.0, 0.0), Complex64::new(0.5, 0.0)],
            0.25,
        )
        .unwrap();
        let s_min = zpk2sos_with_pairing(&zpk_cancel, SosPairing::Minimal).unwrap();
        assert_eq!(s_min.len(), 1);
        assert_eq!(s_min[0].a()[2], 0.0);
        assert_eq!(s_min[0].b()[2], 0.0);
        for k in 0..=20 {
            let w = PI * (k as f64) / 20.0;
            let h_ref = zpk_cancel.freq_response(w);
            let h_min = s_min[0].freq_response(w);
            assert!((h_ref - h_min).norm() < 1e-13);
        }
    }

    #[test]
    fn ultra_low_cutoff_cumulative_scaling_stays_exact_and_bounded() {
        let fs = 192_000.0;
        let zpk = design_digital_zpk(
            FilterFamily::Elliptic {
                ripple_db: 0.5,
                stopband_atten_db: 60.0,
            },
            6,
            FilterBand::Lowpass { cutoff_hz: 20.0 },
            fs,
        )
        .unwrap();
        let sos = zpk2sos_with_pairing(&zpk, SosPairing::Nearest).unwrap();
        assert_eq!(sos.len(), 3);

        // Betragsgang muss auf DC..20 Hz exakt mit ZPK übereinstimmen.
        for f in [0.0, 5.0, 15.0, 20.0, 60.0, 1_000.0] {
            let db_ref = zpk.magnitude_db_hz(f, fs).unwrap();
            let db_sos = sos
                .iter()
                .fold(Complex64::new(1.0, 0.0), |acc, s| {
                    acc * s.freq_response(2.0 * PI * f / fs)
                })
                .norm();
            let db_got = 20.0 * db_sos.log10();
            if db_ref.is_finite() && db_ref > -120.0 {
                assert_abs_diff_eq!(db_got, db_ref, epsilon = 1e-6);
            }
        }
    }
}
