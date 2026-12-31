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

use filter_design::{AnalogZpk, FilterError};

use crate::error::{LspError, LspResult};
use crate::lc::topology::{LcTopology, StagePlacement, TerminationSpec};
use crate::math::elliptic_fn::{ellipk, jacobi_elliptic};
use crate::math::poly::Poly;
use crate::prototypes::{FilterFamily, elliptic_selectivity_k, prototype_zpk};

/// Maximal unterstützte Ordnung für die passive LC-Netzwerksynthese.
pub const MAX_LC_ORDER: usize = 12;

/// Modus zur Behandlung geradzahliger Chebyshev-II- und Cauer-(Elliptic-)Prototypen.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvenOrderPrototypeMode {
    /// Unveränderter Standard-Prototyp (Typ A); besitzt bei gerader Ordnung $H(\infty) \neq 0$.
    ExactTypeA,
    /// Wählt für beidseitig abgeschlossene geradzahlige Filter automatisch die übertragerlose
    /// Realisierung: `TypeB` für Chebyshev II, `TypeC` für Elliptic mit $R_S = R_L$, sonst `TypeB`.
    AutoTransformerless,
    /// Möbius-Transformation Typ B: bildet die höchste endliche Übertragungsnullstelle
    /// $\omega_{z,m}$ nach $\infty$ ab ($\Omega = 0 \mapsto 0$, $\Omega = 1 \mapsto 1$, $H(\infty) = 0$).
    TypeB,
    /// Möbius-Transformation Typ C (nur geradzahlige Elliptic-Filter): bildet zusätzlich die
    /// niedrigste positive Reflexionsnullstelle $\omega_0$ nach $0$ ab ($|H(0)| = 1$, $H(\infty) = 0$,
    /// somit exakt $R_S = R_L$ ohne Übertrager).
    TypeC,
}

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

/// Berechnet die (ggf. per Typ-B-/Typ-C-Möbius-Transformation umgeformte) normierte
/// Tiefpass-Übertragungsfunktion [`AnalogZpk`] als exakte analytische Referenz.
pub fn transformed_prototype_zpk(
    family: FilterFamily,
    order: usize,
    mode: EvenOrderPrototypeMode,
) -> LspResult<AnalogZpk> {
    if order == 0 {
        return Err(FilterError::InvalidOrder(0).into());
    }
    if order > MAX_LC_ORDER {
        return Err(FilterError::OrderTooHigh {
            order,
            max: MAX_LC_ORDER,
        }
        .into());
    }

    let proto = prototype_zpk(family, order)?;
    match mode {
        EvenOrderPrototypeMode::ExactTypeA => Ok(proto),
        EvenOrderPrototypeMode::AutoTransformerless => {
            if !order.is_multiple_of(2) {
                return Ok(proto);
            }
            match family {
                FilterFamily::Chebyshev2 { .. } => {
                    Ok(transform_prototype_internal(family, order, &proto, EvenOrderPrototypeMode::TypeB)?.0)
                }
                FilterFamily::Elliptic { .. } => {
                    Ok(transform_prototype_internal(family, order, &proto, EvenOrderPrototypeMode::TypeC)?.0)
                }
                _ => Ok(proto),
            }
        }
        EvenOrderPrototypeMode::TypeB | EvenOrderPrototypeMode::TypeC => {
            Ok(transform_prototype_internal(family, order, &proto, mode)?.0)
        }
    }
}

/// Ergebnis der Typ-B-/Typ-C-Transformation inkl. analytisch transformierter Reflexions-Nullstellen.
struct TransformedPrototypeInfo {
    effective_mode: EvenOrderPrototypeMode,
    transformed_refl_zeros: Option<Vec<f64>>,
    has_dc_refl_zero_pair: bool,
}

fn transform_prototype_internal(
    family: FilterFamily,
    order: usize,
    proto: &AnalogZpk,
    mode: EvenOrderPrototypeMode,
) -> LspResult<(AnalogZpk, TransformedPrototypeInfo)> {
    if mode == EvenOrderPrototypeMode::ExactTypeA {
        return Ok((
            proto.clone(),
            TransformedPrototypeInfo {
                effective_mode: EvenOrderPrototypeMode::ExactTypeA,
                transformed_refl_zeros: None,
                has_dc_refl_zero_pair: false,
            },
        ));
    }

    if !order.is_multiple_of(2) || order < 2 {
        return Err(LspError::SynthesisFailed(format!(
            "Typ-B-/Typ-C-Transformation erfordert gerade Ordnung >= 2, erhalten: {order}"
        )));
    }
    if !matches!(
        family,
        FilterFamily::Chebyshev2 { .. } | FilterFamily::Elliptic { .. }
    ) {
        return Err(LspError::SynthesisFailed(
            "Typ-B-/Typ-C-Transformation ist nur für Chebyshev2 und Elliptic definiert".into(),
        ));
    }
    if mode == EvenOrderPrototypeMode::TypeC && !matches!(family, FilterFamily::Elliptic { .. }) {
        return Err(LspError::SynthesisFailed(
            "Typ-C-Transformation ist nur für geradzahlige Elliptic-Filter definiert".into(),
        ));
    }

    let mut wzs: Vec<f64> = proto
        .zeros()
        .iter()
        .filter(|z| z.im > 0.0)
        .map(|z| z.im)
        .collect();
    wzs.sort_by(f64::total_cmp);
    let Some(&w_inf) = wzs.last() else {
        return Err(LspError::SynthesisFailed(
            "Prototyp besitzt keine endlichen Sperrbereichs-Nullstellen für Typ B/C".into(),
        ));
    };
    let w_inf_sq = w_inf * w_inf;

    // Optional: bei Elliptic die analytischen Durchlassbereichs-Reflexionsnullstellen bestimmen.
    let (ellip_refl_zeros, w0, dc_gain) = match family {
        FilterFamily::Elliptic {
            ripple_db,
            stopband_atten_db,
        } => {
            let k = elliptic_selectivity_k(order, ripple_db, stopband_atten_db)?;
            let cap_k = ellipk(k)?;
            let mut rzs = Vec::with_capacity(order / 2);
            for m in 1..=(order / 2) {
                let u = (2 * m - 1) as f64 / order as f64;
                let wp = jacobi_elliptic(u * cap_k, k)?.cd;
                rzs.push(wp);
            }
            rzs.sort_by(f64::total_cmp);
            let eps_p_sq = (0.1 * ripple_db * LN_10).exp_m1();
            if mode == EvenOrderPrototypeMode::TypeC {
                (Some(rzs.clone()), rzs[0], 1.0)
            } else {
                (Some(rzs), 0.0, 1.0 / (1.0 + eps_p_sq).sqrt())
            }
        }
        _ => (None, 0.0, 1.0),
    };

    let w0_sq = w0 * w0;
    let alpha = (w_inf_sq - 1.0) / (1.0 - w0_sq);

    // Pole abbilden: s_hat^2 = alpha * (s^2 + w0^2) / (w_inf^2 + s^2), LHP-Wurzel wählen.
    let mut new_poles = Vec::with_capacity(order);
    let mut prod_poles_sq = 1.0_f64;
    for &p in proto.poles() {
        if p.im < -1e-12 {
            continue;
        }
        let p_sq = p * p;
        let num = p_sq + Complex64::new(w0_sq, 0.0);
        let den = p_sq + Complex64::new(w_inf_sq, 0.0);
        let s_hat_sq = (num / den) * alpha;
        let rt = s_hat_sq.sqrt();
        let p_hat = if rt.re <= 0.0 { rt } else { -rt };
        if p.im.abs() <= 1e-12 {
            new_poles.push(Complex64::new(p_hat.re, 0.0));
            prod_poles_sq *= p_hat.re.abs();
        } else {
            let p_lhp = Complex64::new(p_hat.re, p_hat.im.abs());
            new_poles.push(p_lhp);
            new_poles.push(p_lhp.conj());
            prod_poles_sq *= p_lhp.norm_sqr();
        }
    }

    // Verbleibende (order/2 - 1) endliche Nullstellenpaare abbilden.
    let mut new_zeros = Vec::with_capacity(2 * (wzs.len() - 1));
    let mut prod_zeros_sq = 1.0_f64;
    for &wz in &wzs[..wzs.len() - 1] {
        let wz_sq = wz * wz;
        let w_hat_sq = alpha * (wz_sq - w0_sq) / (w_inf_sq - wz_sq);
        if !w_hat_sq.is_finite() || w_hat_sq <= 0.0 {
            return Err(LspError::SynthesisFailed(
                "Ungültige transformierte Übertragungsnullstelle in Typ-B-/Typ-C-Synthese".into(),
            ));
        }
        let w_hat = w_hat_sq.sqrt();
        new_zeros.push(Complex64::new(0.0, w_hat));
        new_zeros.push(Complex64::new(0.0, -w_hat));
        prod_zeros_sq *= w_hat_sq;
    }

    let gain = dc_gain * prod_poles_sq / prod_zeros_sq;
    let zpk = AnalogZpk::new(new_zeros, new_poles, gain)?;

    let (transformed_refl_zeros, has_dc_refl_zero_pair) = if let Some(rzs) = ellip_refl_zeros {
        let start_idx = usize::from(mode == EvenOrderPrototypeMode::TypeC);
        let mut mapped = Vec::with_capacity(rzs.len() - start_idx);
        for &wr in &rzs[start_idx..] {
            let wr_sq = wr * wr;
            let w_hat_sq = alpha * (wr_sq - w0_sq) / (w_inf_sq - wr_sq);
            if !w_hat_sq.is_finite() || w_hat_sq <= 0.0 {
                return Err(LspError::SynthesisFailed(
                    "Ungültige transformierte Reflexionsnullstelle in Typ-B-/Typ-C-Synthese"
                        .into(),
                ));
            }
            mapped.push(w_hat_sq.sqrt());
        }
        (Some(mapped), mode == EvenOrderPrototypeMode::TypeC)
    } else {
        (None, false)
    };

    Ok((
        zpk,
        TransformedPrototypeInfo {
            effective_mode: mode,
            transformed_refl_zeros,
            has_dc_refl_zero_pair,
        },
    ))
}

/// Synthetisiert eine normierte passive Tiefpass-Abzweigschaltung für beliebige
/// [`FilterFamily`], Ordnung `order`, [`TerminationSpec`] und [`LcTopology`]
/// (verwendet [`EvenOrderPrototypeMode::AutoTransformerless`]).
///
/// Die zurückgegebenen Stufen sind von der **Quelle (Port 1) zur Last (Port 2)** geordnet.
pub fn synthesize_normalized_lowpass(
    family: FilterFamily,
    order: usize,
    termination: TerminationSpec,
    topology: LcTopology,
) -> LspResult<Vec<NormLadderStage>> {
    synthesize_normalized_lowpass_with_mode(
        family,
        order,
        termination,
        topology,
        EvenOrderPrototypeMode::AutoTransformerless,
    )
}

/// Synthetisiert eine normierte passive Tiefpass-Abzweigschaltung mit expliziter Wahl des
/// [`EvenOrderPrototypeMode`] (z. B. übertragerlose Cauer-/Chebyshev-II-Synthese Typ B/C).
pub fn synthesize_normalized_lowpass_with_mode(
    family: FilterFamily,
    order: usize,
    termination: TerminationSpec,
    topology: LcTopology,
    mode: EvenOrderPrototypeMode,
) -> LspResult<Vec<NormLadderStage>> {
    if order == 0 {
        return Err(FilterError::InvalidOrder(0).into());
    }
    if order > MAX_LC_ORDER {
        return Err(FilterError::OrderTooHigh {
            order,
            max: MAX_LC_ORDER,
        }
        .into());
    }
    termination.validate()?;

    let raw_proto = prototype_zpk(family, order)?;

    let (proto, info) = match termination {
        TerminationSpec::VoltageSource { .. } => {
            if mode == EvenOrderPrototypeMode::TypeB || mode == EvenOrderPrototypeMode::TypeC {
                transform_prototype_internal(family, order, &raw_proto, mode)?
            } else {
                (
                    raw_proto,
                    TransformedPrototypeInfo {
                        effective_mode: EvenOrderPrototypeMode::ExactTypeA,
                        transformed_refl_zeros: None,
                        has_dc_refl_zero_pair: false,
                    },
                )
            }
        }
        TerminationSpec::DoublyTerminated {
            source_ohm,
            load_ohm,
        } => {
            let r_l = load_ohm / source_ohm;
            let resolved_mode = match mode {
                EvenOrderPrototypeMode::AutoTransformerless => {
                    if order.is_multiple_of(2) {
                        match family {
                            FilterFamily::Chebyshev2 { .. } => EvenOrderPrototypeMode::TypeB,
                            FilterFamily::Elliptic { .. } => {
                                if (r_l - 1.0).abs() <= 1e-9 {
                                    EvenOrderPrototypeMode::TypeC
                                } else {
                                    EvenOrderPrototypeMode::TypeB
                                }
                            }
                            _ => EvenOrderPrototypeMode::ExactTypeA,
                        }
                    } else {
                        EvenOrderPrototypeMode::ExactTypeA
                    }
                }
                other => other,
            };
            transform_prototype_internal(family, order, &raw_proto, resolved_mode)?
        }
    };

    let mut wzs: Vec<f64> = proto
        .zeros()
        .iter()
        .filter(|z| z.im > 0.0)
        .map(|z| z.im)
        .collect();
    wzs.sort_by(f64::total_cmp);

    let d_poly = build_dc_normalized_hurwitz(proto.poles());

    match termination {
        TerminationSpec::VoltageSource { .. } => {
            if topology != LcTopology::TSeriesFirst {
                return Err(LspError::SynthesisFailed(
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
        } => synthesize_doubly_terminated(
            family,
            order,
            source_ohm,
            load_ohm,
            topology,
            &d_poly,
            &wzs,
            &info,
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn synthesize_doubly_terminated(
    family: FilterFamily,
    order: usize,
    source_ohm: f64,
    load_ohm: f64,
    topology: LcTopology,
    d_poly: &Poly,
    wzs: &[f64],
    info: &TransformedPrototypeInfo,
) -> LspResult<Vec<NormLadderStage>> {
    if order.is_multiple_of(2)
        && info.effective_mode == EvenOrderPrototypeMode::ExactTypeA
        && matches!(
            family,
            FilterFamily::Chebyshev2 { .. } | FilterFamily::Elliptic { .. }
        )
    {
        return Err(LspError::SynthesisFailed(
            "Geradzahlige Chebyshev-II- und Elliptische Prototypen (Typ A) besitzen H(∞) != 0 und benötigen ohne Übertrager Typ B/C, ungerade Ordnung oder VoltageSource-Speisung".into(),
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
            return Err(LspError::SynthesisFailed(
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

    // Passivitätsprüfung für geradzahlige Elliptic-Filter vom Typ B.
    if info.effective_mode == EvenOrderPrototypeMode::TypeB
        && let FilterFamily::Elliptic { ripple_db, .. } = family
    {
        let eps_sq = (0.1 * ripple_db * LN_10).exp_m1();
        if s21_dc_sq > 1.0 / (1.0 + eps_sq) + 1e-10 {
            return Err(LspError::SynthesisFailed(
                "Geradzahliges Elliptic-Typ-B-Filter mit R_s = R_L verletzt Passivität; nutze Typ C (R_s = R_L) oder TerminationSpec::chebyshev1_even_matched".into(),
            ));
        }
    }

    // Allgemeiner Darlington-Ansatz über den Eingangsreflexionsfaktor rho(s) = N_rho(s) / D(s)
    // mit unabhängiger Vorzeichenwahl für rho(∞) (Topologie) und rho(0) = (r_L - 1)/(r_L + 1).
    let n_rho = build_reflection_numerator(
        family, order, r_l, s21_dc_sq, topology, d_poly, wzs, info,
    )?;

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

#[allow(clippy::too_many_arguments)]
fn build_reflection_numerator(
    family: FilterFamily,
    order: usize,
    r_l: f64,
    s21_dc_sq: f64,
    topology: LcTopology,
    d_poly: &Poly,
    wzs: &[f64],
    info: &TransformedPrototypeInfo,
) -> LspResult<Poly> {
    let desired_lead_sign = match topology {
        LcTopology::TSeriesFirst => 1.0,
        LcTopology::PiShuntFirst => -1.0,
    };
    let equal_loads = (r_l - 1.0).abs() <= 1e-11;

    // Exakte analytische Reflexions-Nullstellen für geradzahlige Elliptic-Filter vom Typ B / Typ C.
    if let FilterFamily::Elliptic { ripple_db, .. } = family
        && let Some(ref mapped_rzs) = info.transformed_refl_zeros
    {
        let use_exact_analytic = if info.effective_mode == EvenOrderPrototypeMode::TypeC {
            equal_loads
        } else if info.effective_mode == EvenOrderPrototypeMode::TypeB {
            let matched = TerminationSpec::chebyshev1_even_matched(1.0, ripple_db, topology)?;
            (r_l - matched.load_ohm()).abs() <= 1e-9
        } else {
            false
        };

        if use_exact_analytic {
            let mut refl_roots = Vec::with_capacity(order);
            if info.has_dc_refl_zero_pair {
                refl_roots.push(Complex64::new(0.0, 0.0));
                refl_roots.push(Complex64::new(0.0, 0.0));
            }
            for &wp in mapped_rzs {
                refl_roots.push(Complex64::new(0.0, wp));
                refl_roots.push(Complex64::new(0.0, -wp));
            }
            let raw = Poly::from_roots_symmetric(&refl_roots);
            let scale =
                desired_lead_sign * d_poly.leading_coeff().abs() / raw.leading_coeff().abs();
            return Ok(raw.scale(scale));
        }
    }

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
        return Err(LspError::SynthesisFailed(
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
    Err(LspError::SynthesisFailed(format!(
        "Geradzahliges beidseitig abgeschlossenes LC-Filter (N = {order}) mit R_L != R_S (r_L = {r_l:.4}) ist ohne Übertrager nur mit {required_topo} passiv realisierbar"
    )))
}

/// Fujisawa-Zero-Shifting + Cauer-Kettenbruchsynthese aus einer Reaktanzfunktion
/// $Z(s) = \text{num}(s) / \text{den}(s)$ und den positiven Übertragungsnullstellen `wzs`.
fn extract_foster_zero_shifted_ladder(
    num_init: &Poly,
    den_init: &Poly,
    wzs: &[f64],
) -> LspResult<Vec<NormLadderStage>> {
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
                    return Err(LspError::SynthesisFailed(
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
                return Err(LspError::SynthesisFailed(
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
                    return Err(LspError::SynthesisFailed(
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
                return Err(LspError::SynthesisFailed(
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
            return Err(LspError::SynthesisFailed(
                "Cauer-Kettenbruchentwicklung überschritt Sicherheitslimit".into(),
            ));
        }

        if num.degree() > den.degree() {
            let l_val = num.leading_coeff() / den.leading_coeff();
            if !l_val.is_finite() || l_val <= 0.0 {
                return Err(LspError::SynthesisFailed(format!(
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
                return Err(LspError::SynthesisFailed(format!(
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lc::LcFilter;
    use crate::transform::FilterBand;
    use approx::assert_abs_diff_eq;

    #[test]
    fn even_order_chebyshev2_type_b_and_elliptic_type_b_c_match_exact_zpk() {
        let eq_50 = TerminationSpec::DoublyTerminated {
            source_ohm: 50.0,
            load_ohm: 50.0,
        };
        let band_lp = FilterBand::Lowpass { cutoff_hz: 1_000.0 };

        // 1. Geradzahliges Chebyshev-II (N = 4, 6), Typ B, R_S = R_L = 50 Ohm.
        for order in [4usize, 6] {
            let fam = FilterFamily::Chebyshev2 {
                stopband_atten_db: 45.0,
            };
            let ref_zpk =
                transformed_prototype_zpk(fam, order, EvenOrderPrototypeMode::TypeB).unwrap();
            let ref_scaled = filter_design::transform::lp2lp_zpk(&ref_zpk, 2.0 * PI * 1_000.0).unwrap();

            for topo in [LcTopology::TSeriesFirst, LcTopology::PiShuntFirst] {
                let stages = synthesize_normalized_lowpass_with_mode(
                    fam,
                    order,
                    eq_50,
                    topo,
                    EvenOrderPrototypeMode::TypeB,
                )
                .unwrap();
                let lc = LcFilter {
                    termination: eq_50,
                    stages: crate::lc::scale_normalized_ladder(&stages, 50.0, band_lp).unwrap(),
                    load: crate::lc::LoadModel::resistive(50.0).unwrap(),
                };
                assert_abs_diff_eq!(lc.s21_transducer_db_hz(1.0), 0.0, epsilon = 1e-8);
                assert!(lc.s21_transducer_db_hz(50_000.0) < -60.0);

                for i in 0..40 {
                    let f = 50.0 * 200.0_f64.powf(i as f64 / 39.0);
                    let ref_db = ref_scaled.magnitude_db_hz(f);
                    if ref_db.is_finite() && ref_db > -80.0 {
                        let got_db = lc.s21_transducer_db_hz(f);
                        assert!(
                            (got_db - ref_db).abs() < 1e-7,
                            "Cheb2 Typ-B Abweichung (N={order}, {topo:?}, f={f:.1}): got={got_db}, ref={ref_db}"
                        );
                    }
                }
            }
        }

        // 2. Geradzahliges Elliptic (N = 4, 6), Typ C, übertragerlos R_S = R_L = 50 Ohm.
        for order in [4usize, 6] {
            let fam = FilterFamily::Elliptic {
                ripple_db: 0.5,
                stopband_atten_db: 45.0,
            };
            let ref_zpk =
                transformed_prototype_zpk(fam, order, EvenOrderPrototypeMode::TypeC).unwrap();
            let ref_scaled = filter_design::transform::lp2lp_zpk(&ref_zpk, 2.0 * PI * 1_000.0).unwrap();

            for topo in [LcTopology::TSeriesFirst, LcTopology::PiShuntFirst] {
                let lc = LcFilter::design(fam, order, band_lp, eq_50, topo).unwrap();
                assert_abs_diff_eq!(lc.s21_transducer_db_hz(1.0), 0.0, epsilon = 1e-8);
                assert!(lc.s21_transducer_db_hz(50_000.0) < -60.0);

                for i in 0..50 {
                    let f = 50.0 * 200.0_f64.powf(i as f64 / 49.0);
                    let ref_db = ref_scaled.magnitude_db_hz(f);
                    if ref_db.is_finite() && ref_db > -80.0 {
                        let got_db = lc.s21_transducer_db_hz(f);
                        assert!(
                            (got_db - ref_db).abs() < 1e-7,
                            "Ellip Typ-C Abweichung (N={order}, {topo:?}, f={f:.1}): got={got_db}, ref={ref_db}"
                        );
                    }
                }
            }
        }

        // 3. Geradzahliges Elliptic (N = 4), Typ B, Chebyshev-angepasste Lasten (R_L != R_S).
        let fam_e4 = FilterFamily::Elliptic {
            ripple_db: 1.0,
            stopband_atten_db: 45.0,
        };
        let ref_b =
            transformed_prototype_zpk(fam_e4, 4, EvenOrderPrototypeMode::TypeB).unwrap();
        let ref_b_scaled = filter_design::transform::lp2lp_zpk(&ref_b, 2.0 * PI * 1_000.0).unwrap();
        for topo in [LcTopology::TSeriesFirst, LcTopology::PiShuntFirst] {
            let term = TerminationSpec::chebyshev1_even_matched(50.0, 1.0, topo).unwrap();
            let lc = LcFilter::design_with_even_mode(
                fam_e4,
                4,
                band_lp,
                term,
                topo,
                EvenOrderPrototypeMode::TypeB,
            )
            .unwrap();
            assert_abs_diff_eq!(lc.s21_transducer_db_hz(1e-3), -1.0, epsilon = 1e-6);
            assert!(lc.s21_transducer_db_hz(50_000.0) < -60.0);

            for i in 0..40 {
                let f = 50.0 * 200.0_f64.powf(i as f64 / 39.0);
                let ref_db = ref_b_scaled.magnitude_db_hz(f);
                if ref_db.is_finite() && ref_db > -80.0 {
                    let got_db = lc.s21_transducer_db_hz(f);
                    assert!(
                        (got_db - ref_db).abs() < 1e-7,
                        "Ellip Typ-B Abweichung ({topo:?}, f={f:.1}): got={got_db}, ref={ref_db}"
                    );
                }
            }
        }

        // 4. Explizites ExactTypeA wird für geradzahlige DT-Cauer weiterhin abgelehnt.
        assert!(
            LcFilter::design_with_even_mode(
                fam_e4,
                4,
                band_lp,
                eq_50,
                LcTopology::TSeriesFirst,
                EvenOrderPrototypeMode::ExactTypeA,
            )
            .is_err()
        );
    }
}
