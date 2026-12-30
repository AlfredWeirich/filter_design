//! Numerisch optimale Faktorisierung einer digitalen [`DigitalZpk`]-Übertragungsfunktion
//! in kaskadierte Second-Order Sections ([`Biquad`]) nach der `nearest`-Paarungsstrategie.

use core::f64::consts::PI;
use num_complex::Complex64;

use crate::digital::biquad::Biquad;
use crate::error::{FilterError, FilterResult};
use crate::zpk::DigitalZpk;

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

/// Wandelt eine digitale ZPK-Übertragungsfunktion in eine numerisch stabile Kaskade
/// aus Biquad-Sektionen (SOS) um.
///
/// Vorgehensweise:
/// 1. Gruppierung konjugiert-komplexer Paare und reeller Wurzeln.
/// 2. Sortierung der Pole nach Nähe zum Einheitskreis (höchste Güte zuletzt).
/// 3. Greedy-Zuordnung des nächstgelegenen Nullstellenpaars unter Wahrung der Parität.
/// 4. Logarithmisch skalierte Gleichverteilung des Gesamt-Gains über alle Sektionen
///    mit abschließender Durchlassbereichs-Nachpolierung.
pub fn zpk2sos(zpk: &DigitalZpk) -> FilterResult<Vec<Biquad>> {
    if zpk.zeros.len() > zpk.poles.len() {
        return Err(FilterError::ImproperTransferFunction {
            num_zeros: zpk.zeros.len(),
            num_poles: zpk.poles.len(),
        });
    }
    if zpk.poles.is_empty() {
        return Ok(vec![Biquad::new([zpk.gain, 0.0, 0.0], [1.0, 0.0, 0.0])?]);
    }

    let (mut complex_poles, mut real_poles) = split_conjugate_pairs(&zpk.poles)?;
    let (mut complex_zeros, finite_real_zeros) = split_conjugate_pairs(&zpk.zeros)?;
    let mut real_zeros: Vec<RealZeroToken> = finite_real_zeros
        .into_iter()
        .map(RealZeroToken::Finite)
        .collect();
    for _ in 0..(zpk.poles.len() - zpk.zeros.len()) {
        real_zeros.push(RealZeroToken::Infinity);
    }

    // Höchste Güte zuerst paaren, am Ende invertieren -> niedrigste Güte zuerst in der Kaskade.
    complex_poles.sort_by(|a, b| b.norm_sqr().total_cmp(&a.norm_sqr()));
    real_poles.sort_by(|a, b| b.abs().total_cmp(&a.abs()));

    let mut sections = Vec::with_capacity(zpk.poles.len().div_ceil(2));

    // 1. Konjugiert-komplexe Polpaare.
    for p in complex_poles {
        let a = [1.0, -2.0 * p.re, p.norm_sqr()];
        let b = pick_zero_quad_for_target(p, &mut complex_zeros, &mut real_zeros);
        sections.push(Biquad::new(b, a)?);
    }

    // 2. Paare reeller Pole.
    let mut rp_idx = 0;
    while real_poles.len() - rp_idx >= 2 {
        let p1 = real_poles[rp_idx];
        let p2 = real_poles[rp_idx + 1];
        rp_idx += 2;
        let a = [1.0, -(p1 + p2), p1 * p2];
        let target = Complex64::new(0.5 * (p1 + p2), 0.0);
        let b = pick_zero_quad_for_target(target, &mut complex_zeros, &mut real_zeros);
        sections.push(Biquad::new(b, a)?);
    }

    // 3. Verbleibender einzelner reeller Pol bei ungerader Gesamtordnung.
    if rp_idx < real_poles.len() {
        let p1 = real_poles[rp_idx];
        let b = match real_zeros.pop() {
            Some(RealZeroToken::Finite(r1)) => [1.0, -r1, 0.0],
            Some(RealZeroToken::Infinity) | None => [0.0, 1.0, 0.0],
        };
        let a = [1.0, -p1, 0.0];
        sections.push(Biquad::new(b, a)?);
    }

    sections.reverse();

    if zpk.gain == 0.0 {
        sections[0].b = [0.0, 0.0, 0.0];
        return Ok(sections);
    }

    distribute_and_polish_gain(zpk, &mut sections);
    Ok(sections)
}

fn split_conjugate_pairs(roots: &[Complex64]) -> FilterResult<(Vec<Complex64>, Vec<f64>)> {
    let mut reals = Vec::new();
    let mut pos = Vec::new();
    let mut neg = Vec::new();

    for &r in roots {
        let tol = 1e-12 * (1.0 + r.re.abs());
        if r.im.abs() <= tol {
            reals.push(r.re);
        } else if r.im > 0.0 {
            pos.push(r);
        } else {
            neg.push(r);
        }
    }

    if pos.len() != neg.len() {
        return Err(FilterError::SynthesisFailed(
            "Nicht-konjugierte komplexe Wurzeln in zpk2sos".into(),
        ));
    }

    let cmp = |a: &Complex64, b: &Complex64| {
        a.re.total_cmp(&b.re)
            .then_with(|| a.im.abs().total_cmp(&b.im.abs()))
    };
    pos.sort_by(cmp);
    neg.sort_by(cmp);

    let mut pairs = Vec::with_capacity(pos.len());
    for (p, n) in pos.into_iter().zip(neg) {
        if (p - n.conj()).norm() > 1e-6 * (1.0 + p.norm()) {
            return Err(FilterError::SynthesisFailed(
                "Nicht-konjugierte komplexe Wurzeln in zpk2sos".into(),
            ));
        }
        pairs.push(Complex64::new(0.5 * (p.re + n.re), 0.5 * (p.im - n.im)));
    }

    Ok((pairs, reals))
}

fn pick_zero_quad_for_target(
    target: Complex64,
    complex_zeros: &mut Vec<Complex64>,
    real_zeros: &mut Vec<RealZeroToken>,
) -> [f64; 3] {
    let best_c = complex_zeros
        .iter()
        .enumerate()
        .map(|(i, &z)| {
            let d = (target - z).norm().min((target - z.conj()).norm());
            (i, d)
        })
        .min_by(|a, b| a.1.total_cmp(&b.1));

    let can_pick_real_pair = real_zeros.len() >= 2;
    let best_r_dist = if can_pick_real_pair {
        real_zeros
            .iter()
            .map(|t| t.distance_to(target))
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

    let t1 = take_nearest_real_token(real_zeros, target);
    let t2 = take_nearest_real_token(real_zeros, target);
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

/// Verteilt `zpk.gain` im Log-Raum über alle Sektionen (überlaufsicher) und poliert
/// die erste Sektion im Maximum des Durchlassbereichs nach.
fn distribute_and_polish_gain(zpk: &DigitalZpk, sections: &mut [Biquad]) {
    let mut test_omegas: Vec<f64> = (0..=64).map(|j| PI * j as f64 / 64.0).collect();
    for sec in sections.iter() {
        if sec.a[2] > 0.0 {
            let cos_th = (-sec.a[1] / (2.0 * sec.a[2].sqrt())).clamp(-1.0, 1.0);
            test_omegas.push(cos_th.acos());
        }
    }

    let mut log_g_sum = 0.0_f64;
    for sec in sections.iter_mut() {
        let g_max = test_omegas
            .iter()
            .map(|&w| sec.freq_response(w).norm())
            .fold(0.0_f64, f64::max);
        if g_max.is_finite() && g_max > 0.0 {
            let inv = 1.0 / g_max;
            for coeff in &mut sec.b {
                *coeff *= inv;
            }
            log_g_sum += g_max.ln();
        }
    }

    let s_each = ((zpk.gain.abs().ln() + log_g_sum) / sections.len() as f64).exp();
    for sec in sections.iter_mut() {
        for coeff in &mut sec.b {
            *coeff *= s_each;
        }
    }
    let sign = zpk.gain.signum();
    for coeff in &mut sections[0].b {
        *coeff *= sign;
    }

    // Feinkorrektur der ersten Sektion am Maximum des ZPK-Betragsgangs.
    if let Some((w_best, _)) = test_omegas
        .iter()
        .map(|&w| (w, zpk.magnitude(w)))
        .max_by(|a, b| a.1.total_cmp(&b.1))
    {
        let target_h = zpk.freq_response(w_best);
        let actual_h = sections.iter().fold(Complex64::new(1.0, 0.0), |acc, s| {
            acc * s.freq_response(w_best)
        });
        if target_h.norm() > 0.0 && actual_h.norm() > 0.0 {
            let corr = (target_h / actual_h).re;
            if corr.is_finite() && (corr - 1.0).abs() < 1e-3 {
                for coeff in &mut sections[0].b {
                    *coeff *= corr;
                }
            }
        }
    }
}
