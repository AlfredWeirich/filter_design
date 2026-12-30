//! Normierte passive LC-Abzweigsynthese ($R_{\text{ref}} = 1\,\Omega, \Omega_c = 1\,\text{rad/s}$).
//!
//! Unterstützt sowohl:
//! * **Einseitig abgeschlossene Spannungsquellen-Filter** (`VoltageSource`, $R_S = 0$) über
//!   Port-2-Kurzschluss-Reaktanzsynthese $Z_2(s) = O(s) / E(s)$, als auch
//! * **Beidseitig abgeschlossene Filter** (`DoublyTerminated`, $R_S, R_L > 0$) über
//!   geschlossene $g_k$-Formeln (Butterworth, Chebyshev I) sowie allgemeine
//!   **Darlington- & Fujisawa-Zero-Shifting-Synthese** (Bessel, Linkwitz-Riley,
//!   Chebyshev II, ungeradzahlige Elliptische/Cauer-Filter und ungleiche $R_L / R_S$).

use core::f64::consts::{LN_10, PI};
use num_complex::Complex64;

use crate::error::{FilterError, FilterResult};
use crate::lc::topology::{LcTopology, StagePlacement, TerminationSpec};
use crate::math::elliptic_fn::{ellipk, jacobi_elliptic};
use crate::math::poly::Poly;
use crate::prototypes::{FilterFamily, elliptic_selectivity_k, prototype_zpk};

/// Maximal unterstützte Ordnung für die passive LC-Netzwerksynthese.
const MAX_LC_ORDER: usize = 12;

/// Normierter passiver Zweipol ($R_{\text{ref}} = 1\,\Omega, \Omega_c = 1\,\text{rad/s}$).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum NormBranch {
    /// Einzelne Induktivität $g_L$.
    Inductor(f64),
    /// Einzelne Kapazität $g_C$.
    Capacitor(f64),
    /// Serienschwingkreis ($L_t + C_t$), typischerweise als Querzweig-Sperrkreis (Trap).
    SeriesLc {
        /// Normierte Induktivität $L_t$.
        l: f64,
        /// Normierte Kapazität $C_t$.
        c: f64,
    },
    /// Parallelschwingkreis ($L_t \parallel C_t$), typischerweise als Längszweig-Sperrkreis.
    ParallelLc {
        /// Normierte Induktivität $L_t$.
        l: f64,
        /// Normierte Kapazität $C_t$.
        c: f64,
    },
}

/// Einzelne Stufe eines normierten LC-Prototyp-Leiternetzwerks (in Reihenfolge Quelle → Last).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NormLadderStage {
    /// Einbaulage (Serie oder Shunt gegen Masse).
    pub placement: StagePlacement,
    /// Normiertes Bauteil bzw. Schwingkreis.
    pub branch: NormBranch,
}

/// Synthetisiert eine normierte passive Tiefpass-Abzweigschaltung für beliebige
/// [`FilterFamily`], Ordnung `order`, [`TerminationSpec`] und [`LcTopology`].
///
/// Die zurückgegebenen Stufen sind von der **Quelle (Port 1) zur Last (Port 2)** geordnet.
pub fn synthesize_normalized_lowpass(
    family: FilterFamily,
    order: usize,
    termination: TerminationSpec,
    topology: LcTopology,
) -> FilterResult<Vec<NormLadderStage>> {
    if order == 0 {
        return Err(FilterError::InvalidOrder(0));
    }
    if order > MAX_LC_ORDER {
        return Err(FilterError::OrderTooHigh {
            order,
            max: MAX_LC_ORDER,
        });
    }
    termination.validate()?;

    let proto = prototype_zpk(family, order)?;
    let mut wzs: Vec<f64> = proto
        .zeros
        .iter()
        .filter(|z| z.im > 0.0)
        .map(|z| z.im)
        .collect();
    wzs.sort_by(f64::total_cmp);

    let d_poly = build_dc_normalized_hurwitz(&proto.poles);

    match termination {
        TerminationSpec::VoltageSource { .. } => {
            if topology != LcTopology::TSeriesFirst {
                return Err(FilterError::SynthesisFailed(
                    "VoltageSource (R_s = 0) erfordert LcTopology::TSeriesFirst".into(),
                ));
            }
            // Blick von der Last (Port 2) in den quellseitig kurzgeschlossenen Zweipol: Z2(s) = O(s) / E(s).
            let (e_poly, o_poly) = d_poly.even_odd_parts();
            let mut stages = extract_foster_zero_shifted_ladder(&o_poly, &e_poly, &wzs)?;
            stages.reverse();
            Ok(stages)
        }
        TerminationSpec::DoublyTerminated {
            source_ohm,
            load_ohm,
        } => synthesize_doubly_terminated(family, order, source_ohm, load_ohm, topology, &d_poly, &wzs),
    }
}

fn synthesize_doubly_terminated(
    family: FilterFamily,
    order: usize,
    source_ohm: f64,
    load_ohm: f64,
    topology: LcTopology,
    d_poly: &Poly,
    wzs: &[f64],
) -> FilterResult<Vec<NormLadderStage>> {
    if order.is_multiple_of(2)
        && matches!(
            family,
            FilterFamily::Chebyshev2 { .. } | FilterFamily::Elliptic { .. }
        )
    {
        return Err(FilterError::SynthesisFailed(
            "Geradzahlige Chebyshev-II- und Elliptische Prototypen besitzen H(∞) != 0 und benötigen ohne Übertrager ungerade Ordnung oder VoltageSource-Speisung".into(),
        ));
    }

    let r_l = load_ohm / source_ohm;
    let s21_dc_sq = 4.0 * r_l / ((1.0 + r_l) * (1.0 + r_l));

    // Schneller geschlossener Pfad für beidseitig angepasste Butterworth-Filter (r_L == 1).
    if matches!(family, FilterFamily::Butterworth) && (r_l - 1.0).abs() <= 1e-11 {
        return Ok(closed_form_butterworth(order, topology));
    }

    // Passivitätsprüfung und geschlossener Zverev-Pfad für Chebyshev Typ I.
    if let FilterFamily::Chebyshev1 { ripple_db } = family {
        let eps_sq = (0.1 * ripple_db * LN_10).exp_m1();
        if order.is_multiple_of(2) && s21_dc_sq > 1.0 / (1.0 + eps_sq) + 1e-10 {
            return Err(FilterError::SynthesisFailed(
                "Geradzahliges Chebyshev-I-Filter mit R_s = R_L verletzt Passivität; nutze TerminationSpec::chebyshev1_even_matched oder ungerade Ordnung".into(),
            ));
        }

        let matched = TerminationSpec::chebyshev1_even_matched(1.0, ripple_db, topology)?;
        let expected_r_l = if order.is_multiple_of(2) {
            matched.load_ohm()
        } else {
            1.0
        };
        if (r_l - expected_r_l).abs() <= 1e-9 {
            return Ok(closed_form_chebyshev1(order, ripple_db, topology));
        }
    }

    // Allgemeiner Darlington-Ansatz über den Eingangsreflexionsfaktor rho(s) = N_rho(s) / D(s)
    // mit unabhängiger Vorzeichenwahl für rho(∞) (Topologie) und rho(0) = (r_L - 1)/(r_L + 1).
    let n_rho =
        build_reflection_numerator(family, order, r_l, s21_dc_sq, topology, d_poly, wzs)?;

    let num_z = d_poly + &n_rho;
    let den_z = d_poly - &n_rho;
    let (m1, n1) = num_z.even_odd_parts();
    let (m2, n2) = den_z.even_odd_parts();

    let (r_num, r_den) = if m1.degree().max(n2.degree()) >= n1.degree().max(m2.degree()) {
        (m1, n2)
    } else {
        (n1, m2)
    };

    extract_foster_zero_shifted_ladder(&r_num, &r_den, wzs)
}

fn closed_form_butterworth(order: usize, topology: LcTopology) -> Vec<NormLadderStage> {
    let g_values: Vec<f64> = (1..=order)
        .map(|k| 2.0 * ((2 * k - 1) as f64 * PI / (2 * order) as f64).sin())
        .collect();
    g_values_to_stages(&g_values, topology)
}

fn closed_form_chebyshev1(
    order: usize,
    ripple_db: f64,
    topology: LcTopology,
) -> Vec<NormLadderStage> {
    let x = ripple_db * LN_10 / 40.0;
    let beta = (x.cosh() / x.sinh()).ln();
    let gamma = (beta / (2.0 * order as f64)).sinh();

    let mut a = Vec::with_capacity(order);
    let mut b = Vec::with_capacity(order);
    for k in 1..=order {
        a.push(((2 * k - 1) as f64 * PI / (2 * order) as f64).sin());
        let s = (k as f64 * PI / order as f64).sin();
        b.push(gamma * gamma + s * s);
    }

    let mut g = Vec::with_capacity(order);
    g.push(2.0 * a[0] / gamma);
    for k in 1..order {
        g.push((4.0 * a[k - 1] * a[k]) / (b[k - 1] * g[k - 1]));
    }
    g_values_to_stages(&g, topology)
}

fn g_values_to_stages(g_values: &[f64], topology: LcTopology) -> Vec<NormLadderStage> {
    g_values
        .iter()
        .enumerate()
        .map(|(i, &g)| {
            let is_shunt = match topology {
                LcTopology::PiShuntFirst => i.is_multiple_of(2),
                LcTopology::TSeriesFirst => !i.is_multiple_of(2),
            };
            if is_shunt {
                NormLadderStage {
                    placement: StagePlacement::Shunt,
                    branch: NormBranch::Capacitor(g),
                }
            } else {
                NormLadderStage {
                    placement: StagePlacement::Series,
                    branch: NormBranch::Inductor(g),
                }
            }
        })
        .collect()
}

fn build_reflection_numerator(
    family: FilterFamily,
    order: usize,
    r_l: f64,
    s21_dc_sq: f64,
    topology: LcTopology,
    d_poly: &Poly,
    wzs: &[f64],
) -> FilterResult<Poly> {
    let desired_lead_sign = match topology {
        LcTopology::TSeriesFirst => 1.0,
        LcTopology::PiShuntFirst => -1.0,
    };
    let equal_loads = (r_l - 1.0).abs() <= 1e-11;

    // Exakte analytische Reflexions-Nullstellen für ungeradzahliges angepasstes Elliptic-Filter
    // vermeiden numerische Verluste durch doppelte Wurzeln auf den Durchlass-Maxima.
    if !order.is_multiple_of(2)
        && equal_loads
        && let FilterFamily::Elliptic {
            ripple_db,
            stopband_atten_db,
        } = family
    {
        let k = elliptic_selectivity_k(order, ripple_db, stopband_atten_db)?;
        let cap_k = ellipk(k)?;
        let mut refl_roots = Vec::with_capacity(order);
        refl_roots.push(Complex64::new(0.0, 0.0));
        for m in 1..=(order / 2) {
            let u = (2 * m - 1) as f64 / order as f64;
            let wp = jacobi_elliptic(u * cap_k, k)?.cd;
            refl_roots.push(Complex64::new(0.0, wp));
            refl_roots.push(Complex64::new(0.0, -wp));
        }
        let raw = Poly::from_roots_symmetric(&refl_roots);
        let scale =
            desired_lead_sign * d_poly.leading_coeff().abs() / raw.leading_coeff().abs();
        return Ok(raw.scale(scale));
    }

    // Allgemein: F(s) = D(s)*D(-s) - s21_dc_sq * N(s)^2 = sum G_k s^(2k).
    let d_neg = negate_odd_coeffs(d_poly);
    let mut n_poly = Poly::one();
    for &wz in wzs {
        let factor = Poly::new(vec![1.0, 0.0, 1.0 / (wz * wz)]);
        n_poly = &n_poly * &factor;
    }

    let dd = d_poly * &d_neg;
    let nn = &n_poly * &n_poly;
    let f_poly = &dd - &nn.scale(s21_dc_sq);

    let g_len = order + 1;
    let mut g_coeffs = vec![0.0; g_len];
    let fc = f_poly.coeffs();
    for (k, gc) in g_coeffs.iter_mut().enumerate() {
        let idx = 2 * k;
        if idx < fc.len() {
            *gc = fc[idx];
        }
    }

    let g_lead = g_coeffs[order];
    if !g_lead.is_finite() || g_lead == 0.0 {
        return Err(FilterError::SynthesisFailed(
            "Entartetes Feldtkeller-Polynom in Darlington-Synthese".into(),
        ));
    }
    let lead_mag = g_lead.abs().sqrt();

    // Wenn R_S == R_L und alle niedrigeren Terme verschwinden (Butterworth, Chebyshev II),
    // liegen alle N Reflexions-Nullstellen exakt im Ursprung s = 0.
    let lower_zero = equal_loads
        && g_coeffs[..order]
            .iter()
            .all(|&c| c.abs() <= 1e-11 * g_lead.abs());
    if lower_zero {
        return Ok(Poly::monomial(desired_lead_sign * lead_mag, order));
    }

    let g_poly = Poly::new(g_coeffs);
    let u_roots = g_poly.roots()?;
    let mut rho_roots = Vec::with_capacity(order);
    for u in u_roots {
        if u.norm() == 0.0 {
            rho_roots.push(Complex64::new(0.0, 0.0));
        } else {
            let rt = u.sqrt();
            rho_roots.push(if rt.re <= 0.0 { rt } else { -rt });
        }
    }

    let lhp_poly = Poly::from_roots_symmetric(&rho_roots).scale(lead_mag);
    if equal_loads {
        return Ok(lhp_poly.scale(desired_lead_sign));
    }

    // Für R_L != R_S muss Z_1(0) = (1 + N_rho(0)) / (1 - N_rho(0)) == r_L gelten,
    // also sign(N_rho(0)) == sign(r_L - 1), während sign(lead(N_rho)) durch die Topologie festgelegt ist.
    let desired_dc_sign = if r_l > 1.0 { 1.0 } else { -1.0 };
    if desired_lead_sign * desired_dc_sign > 0.0 {
        return Ok(lhp_poly.scale(desired_lead_sign));
    }

    if !order.is_multiple_of(2) {
        // Bei ungerader Ordnung kehrt N_rho(-s) das Vorzeichen des Leitkoeffizienten s^N um,
        // lässt den DC-Term N_rho(0) jedoch unverändert (entspricht dem portgespiegelten Dualnetzwerk).
        return Ok(negate_odd_coeffs(&lhp_poly).scale(desired_dc_sign));
    }

    // Bei gerader Ordnung erfordert ein Vorzeichenwechsel zwischen s = 0 und s -> +∞ zwingend
    // mindestens eine reelle Nullstelle von N_rho(s), die in die rechte Halbebene gespiegelt werden kann.
    if let Some(real_idx) = rho_roots
        .iter()
        .position(|r| r.re < -1e-12 && r.im.abs() <= 1e-10 * r.re.abs())
    {
        rho_roots[real_idx] = Complex64::new(-rho_roots[real_idx].re, 0.0);
        let flipped = Poly::from_roots_symmetric(&rho_roots).scale(lead_mag);
        return Ok(flipped.scale(desired_lead_sign));
    }

    let required_topo = if r_l > 1.0 {
        "LcTopology::TSeriesFirst"
    } else {
        "LcTopology::PiShuntFirst"
    };
    Err(FilterError::SynthesisFailed(format!(
        "Geradzahliges beidseitig abgeschlossenes LC-Filter (N = {order}) mit R_L != R_S (r_L = {r_l:.4}) ist ohne Übertrager nur mit {required_topo} passiv realisierbar"
    )))
}

/// Fujisawa-Zero-Shifting + Cauer-Kettenbruchsynthese aus einer Reaktanzfunktion
/// $Z(s) = \text{num}(s) / \text{den}(s)$ und den positiven Übertragungsnullstellen `wzs`.
fn extract_foster_zero_shifted_ladder(
    num_init: &Poly,
    den_init: &Poly,
    wzs: &[f64],
) -> FilterResult<Vec<NormLadderStage>> {
    let mut num = num_init.clone();
    let mut den = den_init.clone();
    let mut rem_zeros: Vec<f64> = wzs.to_vec();
    rem_zeros.sort_by(f64::total_cmp);

    let mut stages = Vec::with_capacity(rem_zeros.len() + num.degree().max(den.degree()));

    while !rem_zeros.is_empty() {
        if num.degree() > den.degree() {
            let l_inf = num.leading_coeff() / den.leading_coeff();
            let best = rem_zeros
                .iter()
                .enumerate()
                .filter_map(|(idx, &wz)| {
                    let jw = Complex64::new(0.0, wz);
                    let ls = (num.eval_complex(jw) / (den.eval_complex(jw) * jw)).re;
                    if ls.is_finite() && ls > 1e-13 && ls <= l_inf + 1e-10 {
                        Some((ls, idx, wz))
                    } else {
                        None
                    }
                })
                .min_by(|a, b| a.0.total_cmp(&b.0));

            let Some((l_shift_raw, idx, wz)) = best else {
                if !l_inf.is_finite() || l_inf <= 0.0 {
                    return Err(FilterError::SynthesisFailed(
                        "Negative oder ungültige Serieninduktivität bei Unendlichkeits-Polabspaltung".into(),
                    ));
                }
                stages.push(NormLadderStage {
                    placement: StagePlacement::Series,
                    branch: NormBranch::Inductor(l_inf),
                });
                num = sub_s_times(&num, l_inf, &den);
                continue;
            };

            rem_zeros.remove(idx);
            let l_shift = l_shift_raw.min(l_inf);
            if l_shift > 1e-12 {
                stages.push(NormLadderStage {
                    placement: StagePlacement::Series,
                    branch: NormBranch::Inductor(l_shift),
                });
            }

            let num1 = sub_s_times(&num, l_shift, &den);
            let num2 = div_exact_one_plus_s2_over_w2(&num1, wz);
            let jw = Complex64::new(0.0, wz);
            let c_t = (den.eval_complex(jw) / (jw * num2.eval_complex(jw))).re;
            let l_t = 1.0 / (wz * wz * c_t);
            if !c_t.is_finite() || !l_t.is_finite() || c_t <= 0.0 || l_t <= 0.0 {
                return Err(FilterError::SynthesisFailed(
                    "Ungültiger Parallel-Sperrkreis (Shunt Series-LC) in Zero-Shifting-Synthese".into(),
                ));
            }
            stages.push(NormLadderStage {
                placement: StagePlacement::Shunt,
                branch: NormBranch::SeriesLc { l: l_t, c: c_t },
            });

            let den_next = div_exact_one_plus_s2_over_w2(&sub_s_times(&den, c_t, &num2), wz);
            num = num2;
            den = den_next;
        } else {
            let c_inf = den.leading_coeff() / num.leading_coeff();
            let best = rem_zeros
                .iter()
                .enumerate()
                .filter_map(|(idx, &wz)| {
                    let jw = Complex64::new(0.0, wz);
                    let cs = (den.eval_complex(jw) / (num.eval_complex(jw) * jw)).re;
                    if cs.is_finite() && cs > 1e-13 && cs <= c_inf + 1e-10 {
                        Some((cs, idx, wz))
                    } else {
                        None
                    }
                })
                .min_by(|a, b| a.0.total_cmp(&b.0));

            let Some((c_shift_raw, idx, wz)) = best else {
                if !c_inf.is_finite() || c_inf <= 0.0 {
                    return Err(FilterError::SynthesisFailed(
                        "Negative oder ungültige Parallelkapazität bei Unendlichkeits-Polabspaltung".into(),
                    ));
                }
                stages.push(NormLadderStage {
                    placement: StagePlacement::Shunt,
                    branch: NormBranch::Capacitor(c_inf),
                });
                den = sub_s_times(&den, c_inf, &num);
                continue;
            };

            rem_zeros.remove(idx);
            let c_shift = c_shift_raw.min(c_inf);
            if c_shift > 1e-12 {
                stages.push(NormLadderStage {
                    placement: StagePlacement::Shunt,
                    branch: NormBranch::Capacitor(c_shift),
                });
            }

            let den1 = sub_s_times(&den, c_shift, &num);
            let den2 = div_exact_one_plus_s2_over_w2(&den1, wz);
            let jw = Complex64::new(0.0, wz);
            let l_t = (num.eval_complex(jw) / (jw * den2.eval_complex(jw))).re;
            let c_t = 1.0 / (wz * wz * l_t);
            if !l_t.is_finite() || !c_t.is_finite() || l_t <= 0.0 || c_t <= 0.0 {
                return Err(FilterError::SynthesisFailed(
                    "Ungültiger Serien-Sperrkreis (Series Parallel-LC) in Zero-Shifting-Synthese".into(),
                ));
            }
            stages.push(NormLadderStage {
                placement: StagePlacement::Series,
                branch: NormBranch::ParallelLc { l: l_t, c: c_t },
            });

            let num_next = div_exact_one_plus_s2_over_w2(&sub_s_times(&num, l_t, &den2), wz);
            num = num_next;
            den = den2;
        }
    }

    // Restliche Pole im Unendlichen per Cauer-Kettenbruchentwicklung extrahieren.
    let mut safety = 0usize;
    while !num.is_zero() && !den.is_zero() && (num.degree() > 0 || den.degree() > 0) {
        safety += 1;
        if safety > MAX_LC_ORDER * 2 {
            return Err(FilterError::SynthesisFailed(
                "Cauer-Kettenbruchentwicklung überschritt Sicherheitslimit".into(),
            ));
        }

        if num.degree() > den.degree() {
            let l_val = num.leading_coeff() / den.leading_coeff();
            if !l_val.is_finite() || l_val <= 0.0 {
                return Err(FilterError::SynthesisFailed(format!(
                    "Ungültige Induktivität in Cauer-Entwicklung: {l_val}"
                )));
            }
            stages.push(NormLadderStage {
                placement: StagePlacement::Series,
                branch: NormBranch::Inductor(l_val),
            });
            num = sub_s_times(&num, l_val, &den);
        } else if den.degree() > num.degree() {
            let c_val = den.leading_coeff() / num.leading_coeff();
            if !c_val.is_finite() || c_val <= 0.0 {
                return Err(FilterError::SynthesisFailed(format!(
                    "Ungültige Kapazität in Cauer-Entwicklung: {c_val}"
                )));
            }
            stages.push(NormLadderStage {
                placement: StagePlacement::Shunt,
                branch: NormBranch::Capacitor(c_val),
            });
            den = sub_s_times(&den, c_val, &num);
        } else {
            break;
        }
    }

    Ok(stages)
}

fn build_dc_normalized_hurwitz(poles: &[Complex64]) -> Poly {
    let mut coeffs = vec![Complex64::new(1.0, 0.0)];
    let one = Complex64::new(1.0, 0.0);
    for &p in poles {
        let inv_p = one / p;
        let mut next = vec![Complex64::new(0.0, 0.0); coeffs.len() + 1];
        for (i, &c) in coeffs.iter().enumerate() {
            next[i] += c;
            next[i + 1] -= c * inv_p;
        }
        coeffs = next;
    }
    Poly::new(coeffs.into_iter().map(|c| c.re).collect())
}

fn negate_odd_coeffs(p: &Poly) -> Poly {
    let coeffs = p
        .coeffs()
        .iter()
        .enumerate()
        .map(|(i, &c)| if i.is_multiple_of(2) { c } else { -c })
        .collect();
    Poly::new(coeffs)
}

fn sub_s_times(a: &Poly, scale: f64, b: &Poly) -> Poly {
    let ac = a.coeffs();
    let bc = b.coeffs();
    let max_a = ac.iter().fold(1e-30_f64, |acc, &c| acc.max(c.abs()));
    let tol = 1e-12 * max_a;

    let out_len = ac.len().max(bc.len() + 1);
    let mut out = vec![0.0; out_len];
    for (i, &c) in ac.iter().enumerate() {
        out[i] += c;
    }
    for (i, &c) in bc.iter().enumerate() {
        out[i + 1] -= scale * c;
    }
    trim_tol(&mut out, tol);
    Poly::new(out)
}

fn div_exact_one_plus_s2_over_w2(p: &Poly, wz: f64) -> Poly {
    let pc = p.coeffs();
    if pc.len() < 3 {
        return Poly::zero();
    }
    let max_p = pc.iter().fold(1e-30_f64, |acc, &c| acc.max(c.abs()));
    let tol = 1e-12 * max_p;

    let inv_w2 = 1.0 / (wz * wz);
    let mut rem = pc.to_vec();
    let mut q = vec![0.0; rem.len() - 2];
    for k in (0..q.len()).rev() {
        let coeff = rem[k + 2] / inv_w2;
        q[k] = coeff;
        rem[k + 2] = 0.0;
        rem[k] -= coeff;
    }
    trim_tol(&mut q, tol);
    Poly::new(q)
}

fn trim_tol(coeffs: &mut Vec<f64>, tol: f64) {
    while coeffs.len() > 1 && coeffs.last().is_some_and(|&c| c.abs() <= tol) {
        coeffs.pop();
    }
}
