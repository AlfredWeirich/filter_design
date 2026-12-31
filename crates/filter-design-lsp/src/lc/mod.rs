//! Passive LC-Filter: Synthese (geschlossene $g_k$-Formeln & Darlington-/Fujisawa-Synthese),
//! reale Verlustmodelle, IEC-E-Reihen, Lautsprecher-Lasten und Zweipol-AC-Analyse.

pub mod components;
pub mod eseries;
pub mod load;
pub mod scaling;
#[cfg(feature = "schematic")]
pub mod schematic;
pub mod spice;
pub mod synthesis;
pub mod topology;

pub use components::{LPadAttenuator, PassiveComponent, RealCapacitor, RealInductor, TwoTerminal};
pub use eseries::{ESeries, ParallelCapPair};
pub use load::{BassReflexPort, DriverResonance, LoadModel, SpeakerDriverLoad, VoiceCoilHfModel};
pub use scaling::scale_normalized_ladder;
#[cfg(feature = "schematic")]
pub use schematic::{
    crossover_render_schematic_rgb, crossover_to_ascii_schematic, crossover_to_svg_schematic,
    lc_render_schematic_rgb, lc_to_ascii_schematic, lc_to_svg_schematic,
};
pub use synthesis::{
    EvenOrderPrototypeMode, MAX_LC_ORDER, NormBranch, NormLadderStage,
    synthesize_normalized_lowpass, synthesize_normalized_lowpass_with_mode,
    transformed_prototype_zpk,
};
pub use topology::{LcTopology, StagePlacement, TerminationSpec};

use core::f64::consts::TAU;
use std::collections::HashSet;
use filter_design::{FilterError, mag_to_db};
use num_complex::Complex64;

use crate::error::{LspError, LspResult};

/// Formatiert eine physikalische Bauteilgröße (`H`, `F`, `Ω`) ingenieurmäßig mit SI-Präfix.
pub fn format_si(val: f64, unit: &str) -> String {
    if !val.is_finite() {
        return format!("{val} {unit}");
    }
    let a = val.abs();
    match unit {
        "H" => {
            if a >= 1.0 {
                format!("{val:.2} H")
            } else if a >= 1e-3 {
                format!("{:.2} mH", val * 1e3)
            } else if a >= 1e-6 {
                format!("{:.1} µH", val * 1e6)
            } else {
                format!("{:.1} nH", val * 1e9)
            }
        }
        "F" => {
            if a >= 1e-3 {
                format!("{:.2} mF", val * 1e3)
            } else if a >= 10e-6 {
                format!("{:.1} µF", val * 1e6)
            } else if a >= 1e-6 {
                format!("{:.2} µF", val * 1e6)
            } else if a >= 1e-9 {
                format!("{:.1} nF", val * 1e9)
            } else {
                format!("{:.1} pF", val * 1e12)
            }
        }
        "Ω" => {
            if a >= 1e3 {
                format!("{:.2} kΩ", val * 1e-3)
            } else if a >= 10.0 {
                format!("{val:.1} Ω")
            } else {
                format!("{val:.2} Ω")
            }
        }
        _ => format!("{val:.3} {unit}"),
    }
}
use crate::order::{FilterMaskSpec, OrderEstimate, OrderFamily, estimate_filter_order};
use crate::prototypes::FilterFamily;
use crate::transform::FilterBand;

/// Leih-Ansicht der vier Zweipol-Arme eines überbrückten T-Glieds ([`StagePlacement::BridgedT`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BridgedTRef<'a> {
    /// Linker Längsarm des T-Glieds (Eingang → Mittenknoten).
    pub left_series: &'a TwoTerminal,
    /// Rechter Längsarm des T-Glieds (Mittenknoten → Ausgang).
    pub right_series: &'a TwoTerminal,
    /// Querzweig vom Mittenknoten gegen Masse.
    pub center_shunt: &'a TwoTerminal,
    /// Überbrückender Längszweig direkt vom Eingang zum Ausgang.
    pub bridge: &'a TwoTerminal,
}

/// Einzelnes Pi-Glied (`C_in` nach Masse – `L` in Serie – `C_out` nach Masse)
/// zum Aufbau kaskadierter EMV-, Netzteil- oder Bildwellen-Pi-Ketten.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PiSection {
    /// Eingangsseitige Querkapazität in Farad ($> 0$).
    pub c_in_farad: f64,
    /// Längsinduktivität in Henry ($> 0$).
    pub l_henry: f64,
    /// Ausgangsseitige Querkapazität in Farad ($> 0$).
    pub c_out_farad: f64,
}

impl PiSection {
    /// Erzeugt ein validiertes Pi-Glied (`C_in`, `L`, `C_out`).
    pub fn new(c_in_farad: f64, l_henry: f64, c_out_farad: f64) -> LspResult<Self> {
        validate_pos_lc("c_in_farad", c_in_farad)?;
        validate_pos_lc("l_henry", l_henry)?;
        validate_pos_lc("c_out_farad", c_out_farad)?;
        Ok(Self {
            c_in_farad,
            l_henry,
            c_out_farad,
        })
    }

    /// Erzeugt ein symmetrisches Pi-Glied mit identischen Querkapazitäten `c_shunt_farad`.
    pub fn symmetric(c_shunt_farad: f64, l_series_henry: f64) -> LspResult<Self> {
        Self::new(c_shunt_farad, l_series_henry, c_shunt_farad)
    }

    /// Erzeugt ein klassisches Konstant-k-Bildwellen-Pi-Tiefpassglied (Zobel / m-Grundglied)
    /// für Grenzfrequenz `cutoff_hz` und Nennimpedanz `r0_ohm`.
    pub fn image_lowpass(cutoff_hz: f64, r0_ohm: f64) -> LspResult<Self> {
        validate_pos_lc("cutoff_hz", cutoff_hz)?;
        validate_pos_lc("r0_ohm", r0_ohm)?;
        let l = r0_ohm / (core::f64::consts::PI * cutoff_hz);
        let c = 1.0 / (TAU * cutoff_hz * r0_ohm);
        Self::symmetric(c, l)
    }
}

fn validate_pos_lc(name: &'static str, value: f64) -> LspResult<()> {
    if !value.is_finite() || value <= 0.0 {
        return Err(LspError::InvalidComponentValue { name, value });
    }
    Ok(())
}

/// Eine einzelne Längs-, Querzweig- oder Bridged-T-Stufe innerhalb eines [`LcFilter`].
#[derive(Debug, Clone, PartialEq)]
pub struct LadderStage {
    /// Einbaulage (Serie, Shunt gegen Masse oder überbrücktes T-Glied).
    pub placement: StagePlacement,
    /// Passiver Zweipol dieser Stufe.
    pub branch: TwoTerminal,
}

impl LadderStage {
    /// Erzeugt eine [`StagePlacement::BridgedT`]-Stufe aus den vier Teil-Zweipolen.
    pub fn bridged_t(
        left_series: TwoTerminal,
        right_series: TwoTerminal,
        center_shunt: TwoTerminal,
        bridge: TwoTerminal,
    ) -> Self {
        Self {
            placement: StagePlacement::BridgedT,
            branch: TwoTerminal::Series(vec![left_series, right_series, center_shunt, bridge]),
        }
    }

    /// Liefert eine typisierte Ansicht auf die vier Arme, sofern es sich um eine gültige
    /// [`StagePlacement::BridgedT`]-Stufe handelt.
    pub fn as_bridged_t(&self) -> Option<BridgedTRef<'_>> {
        if self.placement != StagePlacement::BridgedT {
            return None;
        }
        if let TwoTerminal::Series(arms) = &self.branch
            && arms.len() == 4
        {
            return Some(BridgedTRef {
                left_series: &arms[0],
                right_series: &arms[1],
                center_shunt: &arms[2],
                bridge: &arms[3],
            });
        }
        None
    }
}

/// Löst eine belastete [`BridgedTRef`]-Stufe exakt (inkl. degenerierter DC-/Kurzschlussfälle).
pub(crate) struct BridgedTSolution {
    pub z_in: Complex64,
    pub v_right_over_v_left: Complex64,
    pub z_arms: [Complex64; 4],
}

impl BridgedTSolution {
    /// Berechnet Knoten- und Armgrößen `[v_left_arm, v_right_arm, v_shunt_arm, v_bridge_arm]`
    /// und `[i1, i2, i3, i4]` (mit `i1`: L→M, `i2`: M→R, `i3`: M→GND, `i4`: L→R) sowie `i_right`.
    pub(crate) fn solve_with_v_left(
        &self,
        v_left: Complex64,
        i_left: Complex64,
        z_after: Complex64,
    ) -> (Complex64, Complex64, [Complex64; 4], [Complex64; 4]) {
        let [z1, z2, z3, z4] = self.z_arms;
        let zero = Complex64::new(0.0, 0.0);

        // Fall A: Brücke kurzgeschlossen (z. B. ideale Brückenspule bei DC).
        if z4.norm_sqr() <= 1e-50 {
            let v_right = v_left;
            let z12 = parallel_z(z1, z2);
            let z_t = z12 + z3;
            let (v_mid, i_t) = if z_t.norm_sqr() <= 1e-60 {
                (zero, zero)
            } else {
                (v_left * (z3 / z_t), v_left / z_t)
            };
            let (i1, i_r_to_m) = if z1.norm_sqr() <= 1e-60 && z2.norm_sqr() <= 1e-60 {
                (0.5 * i_t, 0.5 * i_t)
            } else if z1.norm_sqr() <= 1e-60 {
                (i_t, zero)
            } else if z2.norm_sqr() <= 1e-60 {
                (zero, i_t)
            } else {
                let d_vm = v_left - v_mid;
                (d_vm / z1, d_vm / z2)
            };
            let i2 = -i_r_to_m;
            let i3 = i1 - i2;
            let i_right = if z_after.norm_sqr() <= 1e-60 {
                i_left - i3
            } else {
                v_right / z_after
            };
            let i4 = i_right - i2;
            return (
                v_right,
                i_right,
                [v_left - v_mid, v_mid - v_right, v_mid, zero],
                [i1, i2, i3, i4],
            );
        }

        // Fall B: Nachgeschalteter Kurzschluss (V_R = 0).
        if z_after.norm_sqr() <= 1e-50 {
            let v_right = zero;
            let i4 = v_left / z4;
            let z23 = parallel_z(z2, z3);
            let z_t = z1 + z23;
            let (v_mid, i1) = if z_t.norm_sqr() <= 1e-60 {
                (zero, zero)
            } else {
                (v_left * (z23 / z_t), v_left / z_t)
            };
            let (i2, i3) = if z2.norm_sqr() <= 1e-60 && z3.norm_sqr() <= 1e-60 {
                (0.5 * i1, 0.5 * i1)
            } else if z2.norm_sqr() <= 1e-60 {
                (i1, zero)
            } else if z3.norm_sqr() <= 1e-60 {
                (zero, i1)
            } else {
                (v_mid / z2, v_mid / z3)
            };
            let i_right = i2 + i4;
            return (
                v_right,
                i_right,
                [v_left - v_mid, v_mid, v_mid, v_left],
                [i1, i2, i3, i4],
            );
        }

        // Fall C: Exakte 2×2-Knotenanalyse für (V_M, V_R) — umgeht die Singularität Σ = 0
        // bei interner T-Serienresonanz (z. B. Bridged-T-Allpass exakt auf f_0).
        if z3.norm_sqr() <= 1e-50 {
            let v_right = v_left * self.v_right_over_v_left;
            let i_right = v_right / z_after;
            let i1 = if z1.norm_sqr() <= 1e-60 {
                zero
            } else {
                v_left / z1
            };
            let i2 = if z2.norm_sqr() <= 1e-60 {
                zero
            } else {
                -v_right / z2
            };
            let i3 = i1 - i2;
            let i4 = (v_left - v_right) / z4;
            return (
                v_right,
                i_right,
                [v_left, -v_right, zero, v_left - v_right],
                [i1, i2, i3, i4],
            );
        }

        if z1.norm_sqr() > 1e-50 && z2.norm_sqr() > 1e-50 {
            let one = Complex64::new(1.0, 0.0);
            let y1 = if z1.norm_sqr() >= 1e50 { zero } else { one / z1 };
            let y2 = if z2.norm_sqr() >= 1e50 { zero } else { one / z2 };
            let y3 = if z3.norm_sqr() >= 1e50 { zero } else { one / z3 };
            let y4 = if z4.norm_sqr() >= 1e50 { zero } else { one / z4 };
            let ya = if z_after.norm_sqr() >= 1e50 { zero } else { one / z_after };

            let a11 = y1 + y2 + y3;
            let a22 = y2 + y4 + ya;
            let det = a11 * a22 - y2 * y2;
            if det.norm_sqr() > 1e-60 {
                let v_mid = v_left * (a22 * y1 + y2 * y4) / det;
                let v_right = v_left * (y2 * y1 + a11 * y4) / det;
                let i1 = (v_left - v_mid) * y1;
                let i2 = (v_mid - v_right) * y2;
                let i3 = v_mid * y3;
                let i4 = (v_left - v_right) * y4;
                let i_right = v_right * ya;
                return (
                    v_right,
                    i_right,
                    [v_left - v_mid, v_mid - v_right, v_mid, v_left - v_right],
                    [i1, i2, i3, i4],
                );
            }
        }

        // Fall D: Fallback über Stern-Dreieck-Transformation (z. B. wenn z1 == 0 oder z2 == 0).
        let sigma = z1 * z2 + z2 * z3 + z3 * z1;
        if sigma.norm_sqr() <= 1e-60 {
            let v_right = v_left * self.v_right_over_v_left;
            let i_right = v_right / z_after;
            let i4 = (v_left - v_right) / z4;
            let i2 = i_right - i4;
            let i1 = i_left - i4;
            let i3 = i1 - i2;
            return (
                v_right,
                i_right,
                [i1 * z1, i2 * z2, i3 * z3, v_left - v_right],
                [i1, i2, i3, i4],
            );
        }

        let v_right = v_left * self.v_right_over_v_left;
        let dv = v_left - v_right;
        let v_mid = z3 * (z2 * v_left + z1 * v_right) / sigma;
        let i1 = (z2 * v_left + z3 * dv) / sigma;
        let i2 = (z3 * dv - z1 * v_right) / sigma;
        let i3 = (z2 * v_left + z1 * v_right) / sigma;
        let i4 = dv / z4;
        let i_right = v_right / z_after;

        (
            v_right,
            i_right,
            [v_left - v_mid, v_mid - v_right, v_mid, dv],
            [i1, i2, i3, i4],
        )
    }
}

pub(crate) fn analyze_bridged_t_loaded(
    bt: BridgedTRef<'_>,
    omega: f64,
    z_after: Complex64,
) -> BridgedTSolution {
    let z1 = bt.left_series.impedance(omega);
    let z2 = bt.right_series.impedance(omega);
    let z3 = bt.center_shunt.impedance(omega);
    let z4 = bt.bridge.impedance(omega);
    let z_arms = [z1, z2, z3, z4];
    let one = Complex64::new(1.0, 0.0);
    let zero = Complex64::new(0.0, 0.0);

    // Fall A: Brücke kurzgeschlossen.
    if z4.norm_sqr() <= 1e-50 {
        let z_t = parallel_z(z1, z2) + z3;
        return BridgedTSolution {
            z_in: parallel_z(z_after, z_t),
            v_right_over_v_left: one,
            z_arms,
        };
    }

    // Fall B: Lastseitig kurzgeschlossen.
    if z_after.norm_sqr() <= 1e-50 {
        let z_t = z1 + parallel_z(z2, z3);
        return BridgedTSolution {
            z_in: parallel_z(z4, z_t),
            v_right_over_v_left: zero,
            z_arms,
        };
    }

    // Fall C1: Mitten-Querzweig kurzgeschlossen (V_M = 0).
    if z3.norm_sqr() <= 1e-50 {
        let z_right = parallel_z(z2, z_after);
        let z_tot = z4 + z_right;
        let h = if z_tot.norm_sqr() <= 1e-60 {
            zero
        } else {
            z_right / z_tot
        };
        return BridgedTSolution {
            z_in: parallel_z(z1, z_tot),
            v_right_over_v_left: h,
            z_arms,
        };
    }

    // Fall C2: Reguläre 2×2-Knotenanalyse (frei von der Σ = 0-Singularität bei T-Serienresonanz).
    if z1.norm_sqr() > 1e-50 && z2.norm_sqr() > 1e-50 {
        let y1 = if z1.norm_sqr() >= 1e50 { zero } else { one / z1 };
        let y2 = if z2.norm_sqr() >= 1e50 { zero } else { one / z2 };
        let y3 = if z3.norm_sqr() >= 1e50 { zero } else { one / z3 };
        let y4 = if z4.norm_sqr() >= 1e50 { zero } else { one / z4 };
        let ya = if z_after.norm_sqr() >= 1e50 { zero } else { one / z_after };

        let a11 = y1 + y2 + y3;
        let a22 = y2 + y4 + ya;
        let det = a11 * a22 - y2 * y2;
        if det.norm_sqr() > 1e-60 {
            let v_mid_r = (a22 * y1 + y2 * y4) / det;
            let h = (y2 * y1 + a11 * y4) / det;
            let y_in = (one - v_mid_r) * y1 + (one - h) * y4;
            let z_in = if y_in.norm_sqr() <= 1e-60 {
                Complex64::new(1e30, 0.0)
            } else {
                one / y_in
            };
            return BridgedTSolution {
                z_in,
                v_right_over_v_left: h,
                z_arms,
            };
        }
    }

    // Fall D: Stern-Dreieck-Fallback für kurzgeschlossenen linken/rechten T-Arm.
    let sigma = z1 * z2 + z2 * z3 + z3 * z1;
    if sigma.norm_sqr() <= 1e-60 {
        let z_l0 = if z1.norm_sqr() <= 1e-60 && z3.norm_sqr() <= 1e-60 {
            zero
        } else {
            Complex64::new(1e30, 0.0)
        };
        let z_r0 = if z2.norm_sqr() <= 1e-60 && z3.norm_sqr() <= 1e-60 {
            zero
        } else {
            Complex64::new(1e30, 0.0)
        };
        let z_lr = if z1.norm_sqr() <= 1e-60 && z2.norm_sqr() <= 1e-60 {
            zero
        } else {
            z4
        };
        let z_right = parallel_z(z_r0, z_after);
        let z_tot = z_lr + z_right;
        let h = if z_lr.norm_sqr() <= 1e-60 {
            if z_right.norm_sqr() <= 1e-60 { zero } else { one }
        } else if z_tot.norm_sqr() <= 1e-60 {
            zero
        } else {
            z_right / z_tot
        };
        return BridgedTSolution {
            z_in: parallel_z(z_l0, z_tot),
            v_right_over_v_left: h,
            z_arms,
        };
    }

    let y_l0 = z2 / sigma;
    let y_r0 = z1 / sigma;
    let y_lr = z3 / sigma + if z4.norm_sqr() >= 1e50 { zero } else { one / z4 };
    let y_a = if z_after.norm_sqr() >= 1e50 {
        zero
    } else {
        one / z_after
    };
    let denom = y_lr + y_r0 + y_a;
    if denom.norm_sqr() <= 1e-60 {
        return BridgedTSolution {
            z_in: Complex64::new(1e30, 0.0),
            v_right_over_v_left: zero,
            z_arms,
        };
    }
    let h = y_lr / denom;
    let y_in = y_l0 + y_lr * (y_r0 + y_a) / denom;
    let z_in = if y_in.norm_sqr() <= 1e-60 {
        Complex64::new(1e30, 0.0)
    } else {
        one / y_in
    };

    BridgedTSolution {
        z_in,
        v_right_over_v_left: h,
        z_arms,
    }
}

/// Passives LC-Filter mit Abschlussbedingungen, optionalen Bauteilverlusten und Lastmodell.
#[derive(Debug, Clone, PartialEq)]
pub struct LcFilter {
    /// Quell- und Nennlast-Abschlussbedingungen.
    pub termination: TerminationSpec,
    /// Geordnete Filterstufen von der Quelle (Port 1) zur Last (Port 2).
    pub stages: Vec<LadderStage>,
    /// Reale oder ohmsche Abschlusslast am Ausgang.
    pub load: LoadModel,
}

impl LcFilter {
    /// Synthetisiert ein passives LC-Filter für beliebige [`FilterFamily`], Ordnung `order`,
    /// Zielband [`FilterBand`], [`TerminationSpec`] und [`LcTopology`]
    /// (verwendet [`EvenOrderPrototypeMode::AutoTransformerless`]).
    pub fn design(
        family: FilterFamily,
        order: usize,
        band: FilterBand,
        termination: TerminationSpec,
        topology: LcTopology,
    ) -> LspResult<Self> {
        Self::design_with_even_mode(
            family,
            order,
            band,
            termination,
            topology,
            EvenOrderPrototypeMode::AutoTransformerless,
        )
    }

    /// Synthetisiert ein passives LC-Filter mit expliziter Wahl des [`EvenOrderPrototypeMode`]
    /// (ermöglicht übertragerlose geradzahlige Cauer-/Chebyshev-II-Filter vom Typ B und Typ C).
    pub fn design_with_even_mode(
        family: FilterFamily,
        order: usize,
        band: FilterBand,
        termination: TerminationSpec,
        topology: LcTopology,
        mode: EvenOrderPrototypeMode,
    ) -> LspResult<Self> {
        let norm_stages =
            synthesize_normalized_lowpass_with_mode(family, order, termination, topology, mode)?;
        let r0 = termination.reference_impedance_ohm();
        let stages = scale_normalized_ladder(&norm_stages, r0, band)?;
        let load = LoadModel::resistive(termination.load_ohm())?;
        Ok(Self {
            termination,
            stages,
            load,
        })
    }

    /// Baut eine Kette aus expliziten [`PiSection`]-Gliedern (`C–L–C`) auf.
    ///
    /// Bei `merge_adjacent_shunts = true` werden benachbarte Querkapazitäten
    /// ($C_{\text{out},k} + C_{\text{in},k+1}$) zu einem einzelnen Kondensator zusammengelegt
    /// (`"P1_C1"`, `"P1_L"`, `"P1_C2"`, `"P2_L"`, `"P2_C2"`, ...).
    pub fn from_pi_sections(
        sections: &[PiSection],
        termination: TerminationSpec,
        merge_adjacent_shunts: bool,
    ) -> LspResult<Self> {
        if sections.is_empty() {
            return Err(LspError::SynthesisFailed(
                "Pi-Kette benötigt mindestens ein PiSection-Glied".into(),
            ));
        }
        termination.validate()?;

        let mut stages = Vec::with_capacity(if merge_adjacent_shunts {
            2 * sections.len() + 1
        } else {
            3 * sections.len()
        });

        for (i, sec) in sections.iter().enumerate() {
            let p = i + 1;
            if i == 0 || !merge_adjacent_shunts {
                let c_in = RealCapacitor::ideal(format!("P{p}_C1"), sec.c_in_farad)?;
                stages.push(LadderStage {
                    placement: StagePlacement::Shunt,
                    branch: TwoTerminal::Element(PassiveComponent::Capacitor(c_in)),
                });
            }
            let l_ser = RealInductor::ideal(format!("P{p}_L"), sec.l_henry)?;
            stages.push(LadderStage {
                placement: StagePlacement::Series,
                branch: TwoTerminal::Element(PassiveComponent::Inductor(l_ser)),
            });
            let c_out_val = if merge_adjacent_shunts && i + 1 < sections.len() {
                sec.c_out_farad + sections[i + 1].c_in_farad
            } else {
                sec.c_out_farad
            };
            let c_out = RealCapacitor::ideal(format!("P{p}_C2"), c_out_val)?;
            stages.push(LadderStage {
                placement: StagePlacement::Shunt,
                branch: TwoTerminal::Element(PassiveComponent::Capacitor(c_out)),
            });
        }

        let load = LoadModel::resistive(termination.load_ohm())?;
        Ok(Self {
            termination,
            stages,
            load,
        })
    }

    /// Erzeugt eine Kette aus `n` kaskadierten Pi-Gliedern (`C–L–C`) mit fester Dimensionierung
    /// und bereits zusammengelegten inneren Querkapazitäten `c_mid_farad`
    /// (Labels: `"P1_C1"`, `"P1_L"`, `"P1_C2"`, `"P2_L"`, `"P2_C2"`, ...).
    pub fn pi_chain(
        n: usize,
        c_in_farad: f64,
        l_henry: f64,
        c_mid_farad: f64,
        c_out_farad: f64,
        termination: TerminationSpec,
    ) -> LspResult<Self> {
        if n == 0 {
            return Err(LspError::InvalidComponentValue {
                name: "n",
                value: 0.0,
            });
        }
        validate_pos_lc("c_in_farad", c_in_farad)?;
        validate_pos_lc("l_henry", l_henry)?;
        validate_pos_lc("c_mid_farad", c_mid_farad)?;
        validate_pos_lc("c_out_farad", c_out_farad)?;
        termination.validate()?;

        let mut stages = Vec::with_capacity(2 * n + 1);
        let c1 = RealCapacitor::ideal("P1_C1", c_in_farad)?;
        stages.push(LadderStage {
            placement: StagePlacement::Shunt,
            branch: TwoTerminal::Element(PassiveComponent::Capacitor(c1)),
        });

        for k in 1..=n {
            let l_k = RealInductor::ideal(format!("P{k}_L"), l_henry)?;
            stages.push(LadderStage {
                placement: StagePlacement::Series,
                branch: TwoTerminal::Element(PassiveComponent::Inductor(l_k)),
            });
            let c_val = if k < n { c_mid_farad } else { c_out_farad };
            let c_k = RealCapacitor::ideal(format!("P{k}_C2"), c_val)?;
            stages.push(LadderStage {
                placement: StagePlacement::Shunt,
                branch: TwoTerminal::Element(PassiveComponent::Capacitor(c_k)),
            });
        }

        let load = LoadModel::resistive(termination.load_ohm())?;
        Ok(Self {
            termination,
            stages,
            load,
        })
    }

    /// Entwirft ein passives LC-Filter minimaler Ordnung aus einer analogen Toleranzmaske
    /// (`spec.sample_rate_hz` muss `None` sein).
    pub fn design_from_mask(
        order_family: OrderFamily,
        spec: &FilterMaskSpec,
        termination: TerminationSpec,
        topology: LcTopology,
    ) -> LspResult<(OrderEstimate, Self)> {
        if let Some(fs) = spec.sample_rate_hz {
            return Err(FilterError::InvalidSampleRate(fs).into());
        }
        let est = estimate_filter_order(order_family, spec)?;
        let filter = Self::design(est.family, est.order, est.band, termination, topology)?;
        Ok((est, filter))
    }

    /// Quantisiert alle Induktivitäten und Kapazitäten *in-place* auf die gegebene [`ESeries`].
    pub fn quantize_lc_in_place(&mut self, series: ESeries) -> LspResult<()> {
        for stage in &mut self.stages {
            stage
                .branch
                .try_for_each_component_mut(&mut |c| c.quantize_lc_in_place(series))?;
        }
        Ok(())
    }

    /// Gibt eine Kopie dieses Filters mit auf `series` quantisierten LC-Werten zurück.
    pub fn quantized(&self, series: ESeries) -> LspResult<Self> {
        let mut cloned = self.clone();
        cloned.quantize_lc_in_place(series)?;
        Ok(cloned)
    }

    /// Quantisiert sämtliche Bauteile (`L`, `C` und `R`, z. B. Zobel-/L-Pad-Widerstände)
    /// *in-place* auf die gegebene [`ESeries`].
    pub fn quantize_all_in_place(&mut self, series: ESeries) -> LspResult<()> {
        for stage in &mut self.stages {
            stage
                .branch
                .try_for_each_component_mut(&mut |c| c.quantize_all_in_place(series))?;
        }
        Ok(())
    }

    /// Gibt eine Kopie dieses Filters mit auf `series` quantisierten `L`-, `C`- und `R`-Werten zurück.
    pub fn quantized_all(&self, series: ESeries) -> LspResult<Self> {
        let mut cloned = self.clone();
        cloned.quantize_all_in_place(series)?;
        Ok(cloned)
    }

    /// Prägt sämtlichen Spulen den Gleichstromwiderstand `r_dc_ohm` und optional eine AC-Güte `q_loss` auf.
    pub fn with_inductor_losses(
        mut self,
        r_dc_ohm: f64,
        q_loss: Option<f64>,
    ) -> LspResult<Self> {
        if !r_dc_ohm.is_finite() || r_dc_ohm < 0.0 {
            return Err(LspError::InvalidComponentValue {
                name: "r_dc_ohm",
                value: r_dc_ohm,
            });
        }
        if let Some(q) = q_loss
            && (!q.is_finite() || q <= 0.0)
        {
            return Err(FilterError::InvalidQualityFactor(q).into());
        }

        for stage in &mut self.stages {
            stage.branch.try_for_each_component_mut(&mut |comp| {
                if let PassiveComponent::Inductor(ind) = comp {
                    ind.r_dc_ohm = r_dc_ohm;
                    ind.q_loss = q_loss;
                }
                Ok(())
            })?;
        }
        Ok(self)
    }

    /// Prägt jeder Spule einen induktivitätsproportionalen Gleichstromwiderstand
    /// `R_DC = r_dc_ohm_per_henry * L` sowie optional eine AC-Güte `q_loss` auf.
    pub fn with_inductor_losses_scaled(
        mut self,
        r_dc_ohm_per_henry: f64,
        q_loss: Option<f64>,
    ) -> LspResult<Self> {
        if !r_dc_ohm_per_henry.is_finite() || r_dc_ohm_per_henry < 0.0 {
            return Err(LspError::InvalidComponentValue {
                name: "r_dc_ohm_per_henry",
                value: r_dc_ohm_per_henry,
            });
        }
        if let Some(q) = q_loss
            && (!q.is_finite() || q <= 0.0)
        {
            return Err(FilterError::InvalidQualityFactor(q).into());
        }

        for stage in &mut self.stages {
            stage.branch.try_for_each_component_mut(&mut |comp| {
                if let PassiveComponent::Inductor(ind) = comp {
                    ind.r_dc_ohm = r_dc_ohm_per_henry * ind.henry;
                    ind.q_loss = q_loss;
                }
                Ok(())
            })?;
        }
        Ok(self)
    }

    /// Prägt sämtlichen Kondensatoren den Serienwiderstand `esr_ohm` und Verlustfaktor `tan_delta` auf.
    pub fn with_capacitor_losses(mut self, esr_ohm: f64, tan_delta: f64) -> LspResult<Self> {
        if !esr_ohm.is_finite() || esr_ohm < 0.0 {
            return Err(LspError::InvalidComponentValue {
                name: "esr_ohm",
                value: esr_ohm,
            });
        }
        if !tan_delta.is_finite() || tan_delta < 0.0 {
            return Err(LspError::InvalidComponentValue {
                name: "tan_delta",
                value: tan_delta,
            });
        }

        for stage in &mut self.stages {
            stage.branch.try_for_each_component_mut(&mut |comp| {
                if let PassiveComponent::Capacitor(cap) = comp {
                    cap.esr_ohm = esr_ohm;
                    cap.tan_delta = tan_delta;
                }
                Ok(())
            })?;
        }
        Ok(self)
    }

    /// Ersetzt die Abschlusslast durch ein beliebiges [`LoadModel`] (z. B. Lautsprecher-Treiber).
    pub fn with_load(mut self, load: LoadModel) -> Self {
        self.load = load;
        self
    }

    /// Präfixiert rekursiv alle Bauteil-Labels dieses Filters in-place zu `"{prefix}_{label}"`.
    ///
    /// Ein leeres Präfix lässt alle bestehenden Bezeichnungen unverändert.
    pub fn prefix_labels_in_place(&mut self, prefix: &str) {
        if prefix.is_empty() {
            return;
        }
        for stage in &mut self.stages {
            let _ = stage.branch.try_for_each_component_mut(&mut |comp| {
                let updated = format!("{prefix}_{}", comp.label());
                comp.set_label(updated);
                Ok(())
            });
        }
    }

    /// Gibt eine Kopie dieses Filters mit präfixierten Bauteil-Labels zurück.
    pub fn with_label_prefix(mut self, prefix: &str) -> Self {
        self.prefix_labels_in_place(prefix);
        self
    }

    /// Sammelt alle Bauteil-Labels dieses Filters in Topologie-Reihenfolge (von Quelle zur Last).
    pub fn component_labels(&self) -> Vec<String> {
        let mut labels = Vec::new();
        for stage in &self.stages {
            stage
                .branch
                .for_each_component(&mut |comp| labels.push(comp.label().to_owned()));
        }
        labels
    }

    /// Kaskadiert dieses Filter mit einem nachfolgenden passiven Filter `next`
    /// (z. B. passiver Hochpass gefolgt von Tiefpass als Mitteltöner-Bandpass).
    ///
    /// Die Abschlussbedingung wird von `self` übernommen, die Abschlusslast von `next`.
    /// Die Bauteil-Labels beider Teilfilter werden mit `first_prefix` bzw. `second_prefix` präfixiert.
    ///
    /// Gibt [`LspError::DuplicateComponentLabel`] zurück, falls nach dem Präfixieren zwei
    /// Bauteile identische Labels besitzen.
    pub fn cascade(
        &self,
        next: &LcFilter,
        first_prefix: &str,
        second_prefix: &str,
    ) -> LspResult<Self> {
        self.termination.validate()?;
        let mut first = self.clone();
        first.prefix_labels_in_place(first_prefix);
        let mut second = next.clone();
        second.prefix_labels_in_place(second_prefix);

        let mut stages = Vec::with_capacity(first.stages.len() + second.stages.len());
        stages.extend(first.stages);
        stages.extend(second.stages);

        let combined = Self {
            termination: self.termination,
            stages,
            load: next.load,
        };
        let mut seen = HashSet::new();
        for lbl in combined.component_labels() {
            if !seen.insert(lbl.clone()) {
                return Err(LspError::DuplicateComponentLabel(lbl));
            }
        }

        Ok(combined)
    }

    /// Kaskadiert `self` mit `next` und stimmt anschließend alle reaktiven Bauteile (`L`, `C`)
    /// im Log-Raum nach, sodass das gekoppelte Gesamtfilter unter Berücksichtigung der realen
    /// Eingangsimpedanz $Z_{\text{in,2}}(j\omega)$ die ideale Produkt-Übertragungsfunktion
    /// $H_1^{\text{(nom)}}(j\omega)\cdot H_2^{\text{(bus)}}(j\omega)$ bestmöglich annähert.
    #[cfg(feature = "fitting")]
    pub fn cascade_coupled(
        &self,
        next: &LcFilter,
        first_prefix: &str,
        second_prefix: &str,
        freqs_hz: &[f64],
    ) -> LspResult<Self> {
        if freqs_hz.is_empty() || freqs_hz.iter().any(|f| !f.is_finite() || *f <= 0.0) {
            return Err(FilterError::SignalTooShort {
                len: freqs_hz.len(),
                min_len: 1,
            }
            .into());
        }

        let combined = self.cascade(next, first_prefix, second_prefix)?;
        let first_nom = self
            .clone()
            .with_load(LoadModel::resistive(self.termination.load_ohm())?);

        let mut target_all_db = Vec::with_capacity(freqs_hz.len());
        let mut max_target = f64::NEG_INFINITY;
        for &f in freqs_hz {
            let h1 = first_nom.transfer_function_hz(f);
            let h2 = next.eval_bus_port_hz(f).0;
            let mag = (h1 * h2).norm().max(1e-5);
            let db = 20.0 * mag.log10();
            max_target = max_target.max(db);
            target_all_db.push(db);
        }

        let mut active_freqs = Vec::new();
        let mut active_targets = Vec::new();
        for (&f, &tdb) in freqs_hz.iter().zip(&target_all_db) {
            if tdb >= max_target - 35.0 {
                active_freqs.push(f);
                active_targets.push(tdb);
            }
        }
        if active_freqs.is_empty() {
            return Ok(combined);
        }

        let mut labels = Vec::new();
        let mut theta0 = Vec::new();
        for stage in &combined.stages {
            stage.branch.for_each_component(&mut |comp| match comp {
                PassiveComponent::Inductor(l) => {
                    labels.push(l.label.clone());
                    theta0.push(l.henry.ln());
                }
                PassiveComponent::Capacitor(c) => {
                    labels.push(c.label.clone());
                    theta0.push(c.farad.ln());
                }
                PassiveComponent::Resistor { .. } => {}
            });
        }
        if labels.is_empty() {
            return Ok(combined);
        }

        let rms_err = |flt: &LcFilter| -> f64 {
            let mut sum_sq = 0.0_f64;
            for (&f, &tdb) in active_freqs.iter().zip(&active_targets) {
                let g = flt.transfer_function_hz(f).norm().max(1e-5);
                let err = 20.0 * g.log10() - tdb;
                sum_sq += err * err;
            }
            (sum_sq / (active_freqs.len() as f64)).sqrt()
        };

        let before_rms = rms_err(&combined);

        struct CoupledCascadeModel {
            labels: Vec<String>,
            freqs_hz: Vec<f64>,
            work: std::cell::RefCell<(Vec<f64>, LcFilter)>,
        }

        impl CoupledCascadeModel {
            fn apply(&self, params: &[f64]) {
                let mut guard = self.work.borrow_mut();
                if guard.0.as_slice() == params {
                    return;
                }
                guard.0.clear();
                guard.0.extend_from_slice(params);
                for (lbl, &t) in self.labels.iter().zip(params.iter()) {
                    let val = t.exp();
                    for stage in &mut guard.1.stages {
                        let _ = stage.branch.try_for_each_component_mut(&mut |comp| {
                            if comp.label() == lbl {
                                match comp {
                                    PassiveComponent::Inductor(l) => l.henry = val,
                                    PassiveComponent::Capacitor(c) => c.farad = val,
                                    PassiveComponent::Resistor { .. } => {}
                                }
                            }
                            Ok(())
                        });
                    }
                }
            }
        }

        impl filter_design::fit::DynamicFitModel<usize> for CoupledCascadeModel {
            fn num_params(&self) -> usize {
                self.labels.len()
            }

            fn eval(&self, &idx: &usize, params: &[f64]) -> f64 {
                if idx < self.freqs_hz.len() {
                    self.apply(params);
                    let f = self.freqs_hz[idx];
                    let guard = self.work.borrow();
                    let g = guard.1.transfer_function_hz(f).norm().max(1e-5);
                    20.0 * g.log10()
                } else {
                    let k = idx - self.freqs_hz.len();
                    params.get(k).copied().unwrap_or(f64::NAN)
                }
            }
        }

        let n_f = active_freqs.len();
        let n_p = labels.len();
        let mut x = Vec::with_capacity(n_f + n_p);
        let mut y = Vec::with_capacity(n_f + n_p);
        let mut sigma = Vec::with_capacity(n_f + n_p);
        for (i, &tdb) in active_targets.iter().enumerate() {
            x.push(i);
            y.push(tdb);
            sigma.push(0.1);
        }
        for (k, &t0) in theta0.iter().enumerate() {
            x.push(n_f + k);
            y.push(t0);
            sigma.push(0.8);
        }

        let model = CoupledCascadeModel {
            labels: labels.clone(),
            freqs_hz: active_freqs.clone(),
            work: std::cell::RefCell::new((Vec::new(), combined.clone())),
        };

        if let Ok(out) = filter_design::fit::run_dynamic_weighted_lm(model, x, y, sigma, &theta0, 80)
        {
            let mut tuned = combined.clone();
            for (lbl, &t) in labels.iter().zip(out.params.iter()) {
                let val = t.exp();
                if !val.is_finite() || val <= 0.0 {
                    return Ok(combined);
                }
                for stage in &mut tuned.stages {
                    stage.branch.try_for_each_component_mut(&mut |comp| {
                        if comp.label() == lbl {
                            match comp {
                                PassiveComponent::Inductor(l) => l.henry = val,
                                PassiveComponent::Capacitor(c) => c.farad = val,
                                PassiveComponent::Resistor { .. } => {}
                            }
                        }
                        Ok(())
                    })?;
                }
            }
            if rms_err(&tuned) < before_rms {
                return Ok(tuned);
            }
        }

        Ok(combined)
    }

    /// Exportiert dieses Filter als LTspice-/ngspice-kompatible `.cir`-Netzliste.
    pub fn to_spice_netlist(&self) -> String {
        spice::lc_to_spice_netlist(self)
    }

    /// Berechnet sämtliche Knoten-, Zweig- und Bauteilströme sowie Verlustleistungen dieses Filters
    /// bei Frequenz `freq_hz` ($\text{Hz}$) und Quellen-EMK `v_source_rms` ($\text{V}_{\text{rms}}$).
    pub fn simulate_ac_hz(
        &self,
        freq_hz: f64,
        v_source_rms: Complex64,
    ) -> LspResult<crate::sim::BranchAcSnapshot> {
        crate::sim::solve_branch_from_source_hz(self, freq_hz, v_source_rms)
    }

    /// Erzeugt einen mehrzeiligen Unicode-/ASCII-Schaltplan inklusive Stückliste (BOM).
    #[cfg(feature = "schematic")]
    pub fn to_ascii_schematic(&self) -> String {
        schematic::lc_to_ascii_schematic(self)
    }

    /// Rendert dieses Filter als eigenständigen Vektor-SVG-Schaltplan.
    #[cfg(feature = "schematic")]
    pub fn to_svg_schematic(&self, dark_theme: bool) -> String {
        schematic::lc_to_svg_schematic(self, dark_theme)
    }

    /// Rendert dieses Filter als anti-aliased RGB8-Bild (`width * height * 3` Bytes)
    /// zur direkten Anzeige als `cartesius::RawImage`-Kachel.
    #[cfg(feature = "schematic")]
    pub fn render_schematic_rgb(
        &self,
        width: u32,
        height: u32,
        dark_theme: bool,
    ) -> LspResult<Vec<u8>> {
        schematic::lc_render_schematic_rgb(self, width, height, dark_theme)
    }

    /// Hängt ein impedanzneutrales L-Pad zur Pegelabsenkung unmittelbar vor die Last an.
    ///
    /// Beim ersten Aufruf lauten die Labels `"LPad_Rser"` und `"LPad_Rpar"`, bei weiteren
    /// Aufrufen automatisch `"LPad2_Rser"` / `"LPad2_Rpar"` usw., sodass Bauteilnamen
    /// innerhalb eines Zweigs eindeutig bleiben.
    pub fn append_lpad(&mut self, attenuation_db: f64, nominal_ohm: f64) -> LspResult<()> {
        let lpad = LPadAttenuator::design(attenuation_db, nominal_ohm)?;
        let prefix = self.unique_group_prefix("LPad", &["_Rser", "_Rpar"]);
        let r_ser = PassiveComponent::resistor(format!("{prefix}_Rser"), lpad.r_series_ohm)?;
        let r_par = PassiveComponent::resistor(format!("{prefix}_Rpar"), lpad.r_parallel_ohm)?;
        self.stages.push(LadderStage {
            placement: StagePlacement::Series,
            branch: TwoTerminal::Element(r_ser),
        });
        self.stages.push(LadderStage {
            placement: StagePlacement::Shunt,
            branch: TwoTerminal::Element(r_par),
        });
        Ok(())
    }

    /// Hängt ein paralleles RC-Zobel-Glied unmittelbar vor die Last zur Impedanzlinearisierung an.
    ///
    /// Beim ersten Aufruf lauten die Labels `"Zobel_R"` und `"Zobel_C"`, bei weiteren
    /// Aufrufen automatisch `"Zobel2_R"` / `"Zobel2_C"` usw.
    pub fn append_zobel(&mut self, r_ohm: f64, c_farad: f64) -> LspResult<()> {
        let prefix = self.unique_group_prefix("Zobel", &["_R", "_C"]);
        let r = PassiveComponent::resistor(format!("{prefix}_R"), r_ohm)?;
        let c = RealCapacitor::ideal(format!("{prefix}_C"), c_farad)?;
        self.stages.push(LadderStage {
            placement: StagePlacement::Shunt,
            branch: TwoTerminal::Series(vec![
                TwoTerminal::Element(r),
                TwoTerminal::Element(PassiveComponent::Capacitor(c)),
            ]),
        });
        Ok(())
    }

    /// Hängt einen parallelen Serien-RLC-Saugkreis (Impedanzlinearisierung z. B. auf Treiber-$f_s$)
    /// im Querzweig unmittelbar vor die Last an (`"Notch_R"`, `"Notch_L"`, `"Notch_C"`).
    pub fn append_series_notch(
        &mut self,
        r_ohm: f64,
        l_henry: f64,
        c_farad: f64,
    ) -> LspResult<()> {
        let prefix = self.unique_group_prefix("Notch", &["_R", "_L", "_C"]);
        let r = PassiveComponent::resistor(format!("{prefix}_R"), r_ohm)?;
        let l = RealInductor::ideal(format!("{prefix}_L"), l_henry)?;
        let c = RealCapacitor::ideal(format!("{prefix}_C"), c_farad)?;
        self.stages.push(LadderStage {
            placement: StagePlacement::Shunt,
            branch: TwoTerminal::Series(vec![
                TwoTerminal::Element(r),
                TwoTerminal::Element(PassiveComponent::Inductor(l)),
                TwoTerminal::Element(PassiveComponent::Capacitor(c)),
            ]),
        });
        Ok(())
    }

    /// Hängt einen exakt dimensionierten Saugkreis zur vollständigen Kompensation einer
    /// mechanischen Treiber-Impedanzspitze ([`DriverResonance`]) bei $f_s$ an:
    /// $R = R_e (1 + R_e / R_{\text{es}})$, $L = R_e^2 C_{\text{mes}}$, $C = L_{\text{ces}} / R_e^2$.
    ///
    /// Parallelschaltung aus `Z_driver` ($R_e + R_{\text{es}} \parallel L_{\text{ces}} \parallel C_{\text{mes}}$)
    /// und diesem Saugkreis ergibt frequenzunabhängig exakt $R_e$!
    pub fn append_driver_resonance_notch(
        &mut self,
        re_ohm: f64,
        resonance: &DriverResonance,
    ) -> LspResult<()> {
        validate_pos_lc("re_ohm", re_ohm)?;
        validate_pos_lc("r_es_ohm", resonance.r_es_ohm)?;
        validate_pos_lc("l_ces_henry", resonance.l_ces_henry)?;
        validate_pos_lc("c_mes_farad", resonance.c_mes_farad)?;
        let r = re_ohm * (1.0 + re_ohm / resonance.r_es_ohm);
        let l = re_ohm * re_ohm * resonance.c_mes_farad;
        let c = resonance.l_ces_henry / (re_ohm * re_ohm);
        self.append_series_notch(r, l, c)
    }

    /// Hängt einen in Serie liegenden Parallel-RLC-Sperrkreis (Resonanz-Notch / Breakup-Trap)
    /// an (`"Trap_R"`, `"Trap_L"`, `"Trap_C"`).
    pub fn append_parallel_notch(
        &mut self,
        r_ohm: f64,
        l_henry: f64,
        c_farad: f64,
    ) -> LspResult<()> {
        let prefix = self.unique_group_prefix("Trap", &["_R", "_L", "_C"]);
        let r = PassiveComponent::resistor(format!("{prefix}_R"), r_ohm)?;
        let l = RealInductor::ideal(format!("{prefix}_L"), l_henry)?;
        let c = RealCapacitor::ideal(format!("{prefix}_C"), c_farad)?;
        self.stages.push(LadderStage {
            placement: StagePlacement::Series,
            branch: TwoTerminal::Parallel(vec![
                TwoTerminal::Element(r),
                TwoTerminal::Element(PassiveComponent::Inductor(l)),
                TwoTerminal::Element(PassiveComponent::Capacitor(c)),
            ]),
        });
        Ok(())
    }

    /// Dimensioniert und hängt einen seriellen Parallel-RLC-Sperrkreis für Mittenfrequenz
    /// `center_hz`, Kerbentiefe `attenuation_db` ($> 0$) und Güte `q_notch` an Nennlast `load_ohm` an.
    pub fn append_parallel_notch_from_spec(
        &mut self,
        center_hz: f64,
        attenuation_db: f64,
        q_notch: f64,
        load_ohm: f64,
    ) -> LspResult<()> {
        validate_pos_lc("center_hz", center_hz)?;
        validate_pos_lc("attenuation_db", attenuation_db)?;
        validate_pos_lc("q_notch", q_notch)?;
        validate_pos_lc("load_ohm", load_ohm)?;
        let w0 = TAU * center_hz;
        let r = load_ohm * (10.0_f64.powf(attenuation_db / 20.0) - 1.0);
        let c = q_notch / (w0 * load_ohm);
        let l = load_ohm / (w0 * q_notch);
        self.append_parallel_notch(r, l, c)
    }

    /// Hängt ein serielles Baffle-Step-Korrekturglied ($R \parallel L$) an (`"BSC_R"`, `"BSC_L"`).
    pub fn append_baffle_step(&mut self, r_ohm: f64, l_henry: f64) -> LspResult<()> {
        let prefix = self.unique_group_prefix("BSC", &["_R", "_L"]);
        let r = PassiveComponent::resistor(format!("{prefix}_R"), r_ohm)?;
        let l = RealInductor::ideal(format!("{prefix}_L"), l_henry)?;
        self.stages.push(LadderStage {
            placement: StagePlacement::Series,
            branch: TwoTerminal::Parallel(vec![
                TwoTerminal::Element(r),
                TwoTerminal::Element(PassiveComponent::Inductor(l)),
            ]),
        });
        Ok(())
    }

    /// Dimensioniert und hängt ein Baffle-Step-Korrekturglied ($R \parallel L$) für eine
    /// Schallwandbreite `baffle_width_m` (in $\text{m}$), Absenkung `step_db` ($> 0\,\text{dB}$)
    /// und Nennlast `load_ohm` an ($f_3 = 115 / W$).
    pub fn append_baffle_step_for_width(
        &mut self,
        baffle_width_m: f64,
        step_db: f64,
        load_ohm: f64,
    ) -> LspResult<()> {
        validate_pos_lc("baffle_width_m", baffle_width_m)?;
        validate_pos_lc("step_db", step_db)?;
        validate_pos_lc("load_ohm", load_ohm)?;
        let f3 = 115.0 / baffle_width_m;
        let r = load_ohm * (10.0_f64.powf(step_db / 20.0) - 1.0);
        let l = r / (TAU * f3 * (1.0 + r / load_ohm).sqrt());
        self.append_baffle_step(r, l)
    }

    /// Hängt einen passiven, konstant-resistiven überbrückten T-Allpass 2. Ordnung
    /// (`Z_in(jω) ≡ nominal_ohm`, `|H(jω)| ≡ 1`, `∠H(f0) = -180°`) an (`"BT_C1"`, `"BT_C2"`,
    /// `"BT_Lsh"`, optional `"BT_Csh"` für `Q > 1`, `"BT_Lbr"`).
    ///
    /// Ohne Übertrager passiv realisierbar für Güten $Q \ge 1$.
    pub fn append_bridged_t_allpass(
        &mut self,
        center_hz: f64,
        q: f64,
        nominal_ohm: f64,
    ) -> LspResult<()> {
        validate_pos_lc("center_hz", center_hz)?;
        validate_pos_lc("nominal_ohm", nominal_ohm)?;
        if !q.is_finite() || q < 1.0 {
            return Err(LspError::InvalidComponentValue { name: "q", value: q });
        }

        let w0 = TAU * center_hz;
        let c_a = q / (nominal_ohm * w0);
        let l_br = 2.0 * nominal_ohm / (q * w0);
        let l_sh = q * nominal_ohm / (2.0 * w0);

        let prefix = self.unique_group_prefix("BT", &["_C1", "_C2", "_Lsh", "_Csh", "_Lbr"]);
        let c1 = RealCapacitor::ideal(format!("{prefix}_C1"), c_a)?;
        let c2 = RealCapacitor::ideal(format!("{prefix}_C2"), c_a)?;
        let l_sh_comp = RealInductor::ideal(format!("{prefix}_Lsh"), l_sh)?;
        let l_br_comp = RealInductor::ideal(format!("{prefix}_Lbr"), l_br)?;

        let center_shunt = if (q - 1.0).abs() <= 1e-12 {
            TwoTerminal::Element(PassiveComponent::Inductor(l_sh_comp))
        } else {
            let c_sh = 2.0 * q / (nominal_ohm * w0 * (q * q - 1.0));
            let c_sh_comp = RealCapacitor::ideal(format!("{prefix}_Csh"), c_sh)?;
            TwoTerminal::Series(vec![
                TwoTerminal::Element(PassiveComponent::Inductor(l_sh_comp)),
                TwoTerminal::Element(PassiveComponent::Capacitor(c_sh_comp)),
            ])
        };

        self.stages.push(LadderStage::bridged_t(
            TwoTerminal::Element(PassiveComponent::Capacitor(c1)),
            TwoTerminal::Element(PassiveComponent::Capacitor(c2)),
            center_shunt,
            TwoTerminal::Element(PassiveComponent::Inductor(l_br_comp)),
        ));
        Ok(())
    }

    fn unique_group_prefix(&self, base: &str, suffixes: &[&str]) -> String {
        let existing = self.component_labels();
        let collides = |cand: &str| {
            suffixes.iter().any(|sfx| {
                let target = format!("{cand}{sfx}");
                existing.iter().any(|lbl| lbl == &target)
            })
        };
        if !collides(base) {
            return base.to_owned();
        }
        let mut idx = 2usize;
        loop {
            let cand = format!("{base}{idx}");
            if !collides(&cand) {
                return cand;
            }
            idx += 1;
        }
    }

    /// Gibt `(V_load / V_source, Z_in)` bei Frequenz `freq_hz` in $\text{Hz}$ zurück.
    ///
    /// Behandelt exakte Übertragungsnullstellen (Kurzschluss im Querzweig oder Leerlauf im
    /// Längszweig) sauber ohne `NaN`.
    pub fn eval_port_hz(&self, freq_hz: f64) -> (Complex64, Complex64) {
        self.eval_port_inner(freq_hz, self.termination.source_ohm())
    }

    /// Allokationsfreie Bus-Auswertung `(V_load / V_in, Z_in)` direkt ab den Filter-Eingangsklemmen
    /// (ohne vorgeschalteten Quellenwiderstand $R_S$).
    pub(crate) fn eval_bus_port_hz(&self, freq_hz: f64) -> (Complex64, Complex64) {
        self.eval_port_inner(freq_hz, 0.0)
    }

    fn eval_port_inner(&self, freq_hz: f64, r_source_ohm: f64) -> (Complex64, Complex64) {
        let omega = TAU * freq_hz;
        let z_load = self.load.impedance(omega);
        let mut v = Complex64::new(1.0, 0.0);
        let mut i = if z_load.norm_sqr() <= 1e-60 {
            return (
                Complex64::new(0.0, 0.0),
                self.input_impedance_shorted_fallback(omega),
            );
        } else {
            v / z_load
        };
        let mut z_acc = z_load;
        let mut blocked = false;

        for stage in self.stages.iter().rev() {
            match stage.placement {
                StagePlacement::Shunt => {
                    let z_branch = stage.branch.impedance(omega);
                    if z_branch.norm_sqr() <= 1e-50 {
                        blocked = true;
                        z_acc = Complex64::new(0.0, 0.0);
                    } else {
                        if !blocked {
                            i += v / z_branch;
                        }
                        z_acc = parallel_z(z_acc, z_branch);
                    }
                }
                StagePlacement::Series => {
                    let z_branch = stage.branch.impedance(omega);
                    if z_branch.norm_sqr() >= 1e50 {
                        blocked = true;
                        z_acc = Complex64::new(1e30, 0.0);
                    } else {
                        if !blocked {
                            v += i * z_branch;
                        }
                        z_acc += z_branch;
                    }
                }
                StagePlacement::BridgedT => {
                    let Some(bt) = stage.as_bridged_t() else {
                        blocked = true;
                        z_acc = Complex64::new(1e30, 0.0);
                        continue;
                    };
                    let sol = analyze_bridged_t_loaded(bt, omega, z_acc);
                    z_acc = sol.z_in;
                    if !blocked {
                        if sol.v_right_over_v_left.norm_sqr() <= 1e-60 {
                            blocked = true;
                        } else {
                            v /= sol.v_right_over_v_left;
                            i = if z_acc.norm_sqr() <= 1e-60 {
                                blocked = true;
                                Complex64::new(0.0, 0.0)
                            } else {
                                v / z_acc
                            };
                        }
                    }
                }
            }
        }

        let h = if blocked {
            Complex64::new(0.0, 0.0)
        } else {
            let v_src = v + i * r_source_ohm;
            if v_src.norm_sqr() <= 1e-60 {
                Complex64::new(0.0, 0.0)
            } else {
                Complex64::new(1.0, 0.0) / v_src
            }
        };

        (h, z_acc)
    }

    fn input_impedance_shorted_fallback(&self, omega: f64) -> Complex64 {
        let mut z_acc = Complex64::new(0.0, 0.0);
        for stage in self.stages.iter().rev() {
            z_acc = match stage.placement {
                StagePlacement::Shunt => parallel_z(z_acc, stage.branch.impedance(omega)),
                StagePlacement::Series => z_acc + stage.branch.impedance(omega),
                StagePlacement::BridgedT => match stage.as_bridged_t() {
                    Some(bt) => analyze_bridged_t_loaded(bt, omega, z_acc).z_in,
                    None => Complex64::new(1e30, 0.0),
                },
            };
        }
        z_acc
    }

    /// Komplexes Spannungsübertragungsverhältnis $H(j\omega) = V_{\text{load}} / V_{\text{source}}$.
    pub fn transfer_function_hz(&self, freq_hz: f64) -> Complex64 {
        self.eval_port_hz(freq_hz).0
    }

    /// Spannungsübertragungsmaß $20\log_{10}|V_{\text{load}} / V_{\text{source}}|$ in $\text{dB}$.
    pub fn voltage_gain_db_hz(&self, freq_hz: f64) -> f64 {
        mag_to_db(self.transfer_function_hz(freq_hz).norm())
    }

    /// Leistungsverstärkungs-Transmissionsparameter $S_{21}$ in $\text{dB}$.
    ///
    /// Bei [`TerminationSpec::DoublyTerminated`] wird das tatsächliche Transducer Power Gain
    /// $|S_{21}(\omega)|^2 = P_{\text{load}}(\omega) / P_{\text{avail}}$ bezüglich `self.load`
    /// ausgewertet (für ohmsche Nennlast $R_L$ identisch zu $2\sqrt{R_S / R_L}\,|V_{\text{load}} / V_{\text{source}}|$).
    /// Bei [`TerminationSpec::VoltageSource`] entspricht $S_{21}$ dem Spannungsmaß `voltage_gain_db_hz`.
    pub fn s21_transducer_db_hz(&self, freq_hz: f64) -> f64 {
        let h = self.transfer_function_hz(freq_hz);
        let scale = match self.termination {
            TerminationSpec::VoltageSource { .. } => 1.0,
            TerminationSpec::DoublyTerminated { source_ohm, .. } => {
                let z_load = self.load.impedance(TAU * freq_hz);
                if z_load.norm_sqr() <= 1e-60 {
                    0.0
                } else {
                    let g_load = (Complex64::new(1.0, 0.0) / z_load).re.max(0.0);
                    2.0 * (source_ohm * g_load).sqrt()
                }
            }
        };
        mag_to_db((scale * h).norm())
    }

    /// Komplexe Eingangsimpedanz $Z_{\text{in}}(j\omega)$ an den Eingangsklemmen (ohne $R_S$) in $\Omega$.
    pub fn input_impedance_hz(&self, freq_hz: f64) -> Complex64 {
        self.eval_port_hz(freq_hz).1
    }

    /// Eingangs-Reflexionsfaktor $S_{11}$ in $\text{dB}$ bezogen auf `termination.reference_impedance_ohm()`.
    pub fn s11_return_loss_db_hz(&self, freq_hz: f64) -> f64 {
        let z_in = self.input_impedance_hz(freq_hz);
        let r_ref = Complex64::new(self.termination.reference_impedance_ohm(), 0.0);
        let gamma = (z_in - r_ref) / (z_in + r_ref);
        mag_to_db(gamma.norm())
    }
}

pub(crate) fn parallel_z(z1: Complex64, z2: Complex64) -> Complex64 {
    if z1.norm_sqr() <= 1e-60 || z2.norm_sqr() <= 1e-60 {
        return Complex64::new(0.0, 0.0);
    }
    let y = Complex64::new(1.0, 0.0) / z1 + Complex64::new(1.0, 0.0) / z2;
    if y.norm_sqr() <= 1e-60 {
        Complex64::new(1e30, 0.0)
    } else {
        Complex64::new(1.0, 0.0) / y
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prototypes::BesselNorm;
    use crate::transform::design_analog_zpk;
    use approx::assert_abs_diff_eq;

    #[test]
    fn voltage_source_lc_matches_analytical_zpk_across_all_families_and_bands() {
        let cases: &[(FilterFamily, usize)] = &[
            (FilterFamily::Butterworth, 3),
            (FilterFamily::Butterworth, 4),
            (FilterFamily::Chebyshev1 { ripple_db: 1.0 }, 3),
            (FilterFamily::Chebyshev1 { ripple_db: 1.0 }, 4),
            (
                FilterFamily::Chebyshev2 {
                    stopband_atten_db: 45.0,
                },
                3,
            ),
            (
                FilterFamily::Chebyshev2 {
                    stopband_atten_db: 45.0,
                },
                4,
            ),
            (
                FilterFamily::Elliptic {
                    ripple_db: 1.0,
                    stopband_atten_db: 45.0,
                },
                3,
            ),
            (
                FilterFamily::Elliptic {
                    ripple_db: 1.0,
                    stopband_atten_db: 45.0,
                },
                4,
            ),
            (
                FilterFamily::Elliptic {
                    ripple_db: 1.0,
                    stopband_atten_db: 45.0,
                },
                5,
            ),
            (
                FilterFamily::Bessel {
                    norm: BesselNorm::Cutoff3dB,
                },
                4,
            ),
            (
                FilterFamily::Bessel {
                    norm: BesselNorm::Cutoff3dB,
                },
                5,
            ),
            (FilterFamily::LinkwitzRiley, 2),
            (FilterFamily::LinkwitzRiley, 4),
            (FilterFamily::LinkwitzRiley, 6),
        ];

        let bands = [
            FilterBand::Lowpass { cutoff_hz: 1_000.0 },
            FilterBand::Highpass { cutoff_hz: 1_000.0 },
            FilterBand::Bandpass {
                low_hz: 450.0,
                high_hz: 3_500.0,
            },
            FilterBand::Bandstop {
                low_hz: 450.0,
                high_hz: 3_500.0,
            },
        ];

        let term = TerminationSpec::VoltageSource { load_ohm: 8.0 };

        for &(family, order) in cases {
            for &band in &bands {
                let lc = LcFilter::design(family, order, band, term, LcTopology::TSeriesFirst)
                    .unwrap();
                let zpk = design_analog_zpk(family, order, band).unwrap();

                // Referenzpegel bei passender Durchlassfrequenz (DC/Nyquist/Mitte) gegen
                // geradzahligen -Rp-dB-Offset von cheb1ap/ellipap ausgleichen.
                let ref_f = match band {
                    FilterBand::Lowpass { .. } => 10.0,
                    FilterBand::Highpass { .. } => 50_000.0,
                    FilterBand::Bandpass { low_hz, high_hz } => (low_hz * high_hz).sqrt(),
                    FilterBand::Bandstop { .. } => 10.0,
                    _ => unreachable!(),
                };
                let offset_db = lc.voltage_gain_db_hz(ref_f) - zpk.magnitude_db_hz(ref_f);

                for i in 0..80 {
                    let f = 20.0 * 1_000.0_f64.powf(i as f64 / 79.0);
                    let ref_db = zpk.magnitude_db_hz(f) + offset_db;
                    if ref_db.is_finite() && ref_db > -90.0 {
                        let got_db = lc.voltage_gain_db_hz(f);
                        assert!(
                            (got_db - ref_db).abs() < 1e-8,
                            "VS-Abweichung ({family:?}, N={order}, {band:?}, f={f:.1}): got={got_db:.6}, ref={ref_db:.6}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn doubly_terminated_lc_matches_analytical_zpk_for_t_and_pi() {
        let bands = [
            FilterBand::Lowpass { cutoff_hz: 1_000.0 },
            FilterBand::Highpass { cutoff_hz: 1_000.0 },
            FilterBand::Bandpass {
                low_hz: 450.0,
                high_hz: 3_500.0,
            },
            FilterBand::Bandstop {
                low_hz: 450.0,
                high_hz: 3_500.0,
            },
        ];

        let eq_50 = TerminationSpec::DoublyTerminated {
            source_ohm: 50.0,
            load_ohm: 50.0,
        };

        let cases: Vec<(FilterFamily, usize, LcTopology, TerminationSpec)> = vec![
            (FilterFamily::Butterworth, 3, LcTopology::TSeriesFirst, eq_50),
            (FilterFamily::Butterworth, 4, LcTopology::PiShuntFirst, eq_50),
            (
                FilterFamily::Bessel {
                    norm: BesselNorm::Cutoff3dB,
                },
                3,
                LcTopology::TSeriesFirst,
                eq_50,
            ),
            (
                FilterFamily::Bessel {
                    norm: BesselNorm::Cutoff3dB,
                },
                4,
                LcTopology::PiShuntFirst,
                eq_50,
            ),
            (FilterFamily::LinkwitzRiley, 4, LcTopology::TSeriesFirst, eq_50),
            (FilterFamily::LinkwitzRiley, 4, LcTopology::PiShuntFirst, eq_50),
            (
                FilterFamily::Chebyshev1 { ripple_db: 1.0 },
                3,
                LcTopology::TSeriesFirst,
                eq_50,
            ),
            (
                FilterFamily::Chebyshev1 { ripple_db: 1.0 },
                4,
                LcTopology::TSeriesFirst,
                TerminationSpec::chebyshev1_even_matched(50.0, 1.0, LcTopology::TSeriesFirst)
                    .unwrap(),
            ),
            (
                FilterFamily::Chebyshev1 { ripple_db: 1.0 },
                4,
                LcTopology::PiShuntFirst,
                TerminationSpec::chebyshev1_even_matched(50.0, 1.0, LcTopology::PiShuntFirst)
                    .unwrap(),
            ),
            (
                FilterFamily::Chebyshev2 {
                    stopband_atten_db: 45.0,
                },
                3,
                LcTopology::TSeriesFirst,
                eq_50,
            ),
            (
                FilterFamily::Chebyshev2 {
                    stopband_atten_db: 45.0,
                },
                5,
                LcTopology::PiShuntFirst,
                eq_50,
            ),
            (
                FilterFamily::Elliptic {
                    ripple_db: 1.0,
                    stopband_atten_db: 45.0,
                },
                3,
                LcTopology::TSeriesFirst,
                eq_50,
            ),
            (
                FilterFamily::Elliptic {
                    ripple_db: 1.0,
                    stopband_atten_db: 45.0,
                },
                5,
                LcTopology::PiShuntFirst,
                eq_50,
            ),
        ];

        for (family, order, topology, term) in cases {
            for &band in &bands {
                let lc = LcFilter::design(family, order, band, term, topology).unwrap();
                let zpk = design_analog_zpk(family, order, band).unwrap();

                for i in 0..80 {
                    let f = 20.0 * 1_000.0_f64.powf(i as f64 / 79.0);
                    let ref_db = zpk.magnitude_db_hz(f);
                    if ref_db.is_finite() && ref_db > -90.0 {
                        let got_db = lc.s21_transducer_db_hz(f);
                        assert!(
                            (got_db - ref_db).abs() < 1e-8,
                            "DT-Abweichung ({family:?}, N={order}, {topology:?}, {band:?}, f={f:.1}): got={got_db:.6}, ref={ref_db:.6}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn zobel_lpad_and_losses_behave_physically() {
        // 1. Zobel-Kompensation linearisiert Schwingspule (Re = 8 Ohm, Le = 1.2 mH) exakt.
        let driver = SpeakerDriverLoad::new(8.0, 1.2e-3, None).unwrap();
        let (rz, cz) = driver.recommended_zobel().unwrap();
        let zobel_branch = TwoTerminal::Series(vec![
            TwoTerminal::Element(PassiveComponent::resistor("Rz", rz).unwrap()),
            TwoTerminal::Element(PassiveComponent::Capacitor(
                RealCapacitor::ideal("Cz", cz).unwrap(),
            )),
        ]);
        for i in 0..50 {
            let f = 10.0 * 5_000.0_f64.powf(i as f64 / 49.0);
            let omega = TAU * f;
            let z_tot = parallel_z(driver.impedance(omega), zobel_branch.impedance(omega));
            assert_abs_diff_eq!(z_tot.re, 8.0, epsilon = 1e-12);
            assert_abs_diff_eq!(z_tot.im, 0.0, epsilon = 1e-12);
        }

        // 2. L-Pad (-6 dB an 8 Ohm): hält Zin == 8 Ohm und senkt Pegel um genau -6 dB.
        let mut lpad_only = LcFilter {
            termination: TerminationSpec::VoltageSource { load_ohm: 8.0 },
            stages: Vec::new(),
            load: LoadModel::resistive(8.0).unwrap(),
        };
        lpad_only.append_lpad(6.0, 8.0).unwrap();
        assert_abs_diff_eq!(lpad_only.input_impedance_hz(1_000.0).re, 8.0, epsilon = 1e-12);
        assert_abs_diff_eq!(lpad_only.voltage_gain_db_hz(1_000.0), -6.0, epsilon = 1e-12);

        // 3. Verluste erhöhen Einfügedämpfung im Durchlassbereich bei passivem |S11| <= 1.
        let term = TerminationSpec::DoublyTerminated {
            source_ohm: 50.0,
            load_ohm: 50.0,
        };
        let ideal = LcFilter::design(
            FilterFamily::Butterworth,
            5,
            FilterBand::Lowpass { cutoff_hz: 1_000.0 },
            term,
            LcTopology::TSeriesFirst,
        )
        .unwrap();
        let lossy = ideal
            .clone()
            .with_inductor_losses(1.5, Some(40.0))
            .unwrap()
            .with_capacitor_losses(0.1, 0.005)
            .unwrap();
        assert!(lossy.s21_transducer_db_hz(500.0) < ideal.s21_transducer_db_hz(500.0));
        assert!(lossy.s11_return_loss_db_hz(500.0) <= 0.0);
    }

    #[test]
    fn unequal_terminations_match_darlington_theory_for_both_topologies() {
        let r_up = TerminationSpec::DoublyTerminated {
            source_ohm: 50.0,
            load_ohm: 100.0,
        };
        let r_down = TerminationSpec::DoublyTerminated {
            source_ohm: 100.0,
            load_ohm: 50.0,
        };
        let dc_mismatch_db = 10.0 * (4.0 * 2.0 / 9.0_f64).log10(); // -0.511525 dB

        // 1. Ungerade Ordnungen: sowohl TSeriesFirst als auch PiShuntFirst müssen für R_L > R_S und R_L < R_S exakt funktionieren.
        let odd_families = [
            FilterFamily::Butterworth,
            FilterFamily::Bessel {
                norm: BesselNorm::Cutoff3dB,
            },
            FilterFamily::Chebyshev1 { ripple_db: 0.5 },
            FilterFamily::Chebyshev2 {
                stopband_atten_db: 40.0,
            },
            FilterFamily::Elliptic {
                ripple_db: 0.5,
                stopband_atten_db: 40.0,
            },
        ];

        for &family in &odd_families {
            for &term in &[r_up, r_down] {
                for &topo in &[LcTopology::TSeriesFirst, LcTopology::PiShuntFirst] {
                    let band = FilterBand::Lowpass { cutoff_hz: 1_000.0 };
                    let lc = LcFilter::design(family, 3, band, term, topo).unwrap();
                    let zpk = design_analog_zpk(family, 3, band).unwrap();

                    // DC-Eingangsimpedanz muss exakt load_ohm entsprechen.
                    assert_abs_diff_eq!(
                        lc.input_impedance_hz(1e-3).re,
                        term.load_ohm(),
                        epsilon = 1e-5
                    );

                    for i in 0..40 {
                        let f = 20.0 * 500.0_f64.powf(i as f64 / 39.0);
                        let expected_s21 = zpk.magnitude_db_hz(f) + dc_mismatch_db;
                        if expected_s21.is_finite() && expected_s21 > -80.0 {
                            let got_s21 = lc.s21_transducer_db_hz(f);
                            assert!(
                                (got_s21 - expected_s21).abs() < 1e-7,
                                "Unequal-DT Fehler ({family:?}, {term:?}, {topo:?}, f={f:.1}): got={got_s21}, exp={expected_s21}"
                            );
                        }
                        // Feldtkeller-Leistungserhaltung im verlustfreien Zweitor: |S11|^2 + |S21|^2 == 1
                        let s11_lin = 10.0_f64.powf(lc.s11_return_loss_db_hz(f) / 10.0);
                        let s21_lin = 10.0_f64.powf(lc.s21_transducer_db_hz(f) / 10.0);
                        assert_abs_diff_eq!(s11_lin + s21_lin, 1.0, epsilon = 1e-9);
                    }
                }
            }
        }

        // 2. Gerade Ordnungen ohne Übertrager: R_L > R_S -> TSeriesFirst ok, PiShuntFirst abgelehnt (und umgekehrt).
        let bw4_up = LcFilter::design(
            FilterFamily::Butterworth,
            4,
            FilterBand::Lowpass { cutoff_hz: 1_000.0 },
            r_up,
            LcTopology::TSeriesFirst,
        )
        .unwrap();
        assert_abs_diff_eq!(bw4_up.input_impedance_hz(1e-3).re, 100.0, epsilon = 1e-5);
        assert_abs_diff_eq!(
            bw4_up.s21_transducer_db_hz(1_000.0),
            -3.010_299_956_6 + dc_mismatch_db,
            epsilon = 1e-6
        );
        assert!(
            LcFilter::design(
                FilterFamily::Butterworth,
                4,
                FilterBand::Lowpass { cutoff_hz: 1_000.0 },
                r_up,
                LcTopology::PiShuntFirst,
            )
            .is_err()
        );

        let bw4_down = LcFilter::design(
            FilterFamily::Butterworth,
            4,
            FilterBand::Lowpass { cutoff_hz: 1_000.0 },
            r_down,
            LcTopology::PiShuntFirst,
        )
        .unwrap();
        assert_abs_diff_eq!(bw4_down.input_impedance_hz(1e-3).re, 50.0, epsilon = 1e-5);
        assert!(
            LcFilter::design(
                FilterFamily::Butterworth,
                4,
                FilterBand::Lowpass { cutoff_hz: 1_000.0 },
                r_down,
                LcTopology::TSeriesFirst,
            )
            .is_err()
        );

        // 3. Mehrfaches append_zobel / append_lpad erzeugt eindeutige Bauteil-Labels.
        let mut multi = bw4_up.clone();
        multi.append_zobel(8.0, 10e-6).unwrap();
        multi.append_zobel(12.0, 4.7e-6).unwrap();
        multi.append_lpad(3.0, 8.0).unwrap();
        multi.append_lpad(2.0, 8.0).unwrap();
        let labels = multi.component_labels();
        let mut unique = labels.clone();
        unique.sort();
        unique.dedup();
        assert_eq!(labels.len(), unique.len());

        // 4. Kaskadieren ohne Präfixe lehnt doppelte Labels explizit ab.
        let dup_err = bw4_up.cascade(&bw4_up, "", "");
        assert!(matches!(dup_err, Err(LspError::DuplicateComponentLabel(_))));
    }

    #[test]
    fn leach_eddy_bass_reflex_and_scaled_inductor_losses_are_physical() {
        // 1) Induktivitätsproportionale Spulenverluste.
        let lp = LcFilter::design(
            FilterFamily::Butterworth,
            3,
            FilterBand::Lowpass { cutoff_hz: 1_000.0 },
            TerminationSpec::VoltageSource { load_ohm: 8.0 },
            LcTopology::TSeriesFirst,
        )
        .unwrap()
        .with_inductor_losses_scaled(250.0, Some(45.0))
        .unwrap();
        let mut inductors = Vec::new();
        for stage in &lp.stages {
            stage.branch.for_each_component(&mut |comp| {
                if let PassiveComponent::Inductor(ind) = comp {
                    inductors.push(ind.clone());
                }
            });
        }
        assert_eq!(inductors.len(), 2);
        assert!(inductors[0].r_dc_ohm > 0.0 && inductors[1].r_dc_ohm > 0.0);
        assert_abs_diff_eq!(
            inductors[0].r_dc_ohm / inductors[0].henry,
            250.0,
            epsilon = 1e-12
        );
        assert_abs_diff_eq!(
            inductors[1].r_dc_ohm / inductors[1].henry,
            250.0,
            epsilon = 1e-12
        );
        assert!(inductors[0].r_dc_ohm != inductors[1].r_dc_ohm);

        // 2) Passivität und Konjugatsymmetrie für Leach & EddyLr2.
        let leach = SpeakerDriverLoad::new(6.2, 0.0, None)
            .unwrap()
            .with_leach(0.012, 0.68)
            .unwrap();
        let eddy = SpeakerDriverLoad::new(6.2, 0.45e-3, None)
            .unwrap()
            .with_eddy_lr2(0.95e-3, 14.0)
            .unwrap();
        for drv in [leach, eddy] {
            for f in [20.0, 200.0, 2_000.0, 20_000.0] {
                let w = TAU * f;
                let zp = drv.impedance(w);
                let zm = drv.impedance(-w);
                assert!(zp.re >= drv.re_ohm - 1e-12);
                assert!(zp.im > 0.0);
                assert!((zp - zm.conj()).norm() < 1e-12);
            }
            assert!(drv.recommended_zobel().is_some());
        }

        // 3) Bassreflex-Doppelhöcker: Small (1973) f_L * f_H ≈ f_s * f_B und Tal bei f_B.
        let fs_hz = 40.0;
        let fb_hz = 35.0;
        let res = DriverResonance::from_thiele_small(6.0, fs_hz, 4.0, 0.4).unwrap();
        let br = SpeakerDriverLoad::new(6.0, 0.0, Some(res))
            .unwrap()
            .with_bass_reflex_ts(fb_hz, 1.0, 7.0)
            .unwrap();
        let freqs = filter_design::log_freq_grid(10.0, 150.0, 1400).unwrap();
        let mags: Vec<f64> = freqs.iter().map(|&f| br.impedance(TAU * f).norm()).collect();
        let mut peaks = Vec::new();
        for i in 1..(mags.len() - 1) {
            if mags[i] > mags[i - 1] && mags[i] > mags[i + 1] {
                peaks.push(freqs[i]);
            }
        }
        assert_eq!(peaks.len(), 2, "erwartet Doppelhöcker, gefunden: {peaks:?}");
        let f_l = peaks[0];
        let f_h = peaks[1];
        assert!(f_l < fb_hz && fb_hz < f_h);
        let rel_prod_err = ((f_l * f_h) - (fs_hz * fb_hz)).abs() / (fs_hz * fb_hz);
        assert!(
            rel_prod_err < 0.02,
            "Small-Identität verletzt: f_L={f_l:.2}, f_H={f_h:.2}, rel_err={rel_prod_err:.4}"
        );

        let valley_idx = mags
            .iter()
            .enumerate()
            .filter(|(i, _)| freqs[*i] > f_l && freqs[*i] < f_h)
            .min_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        assert!(
            (freqs[valley_idx] - fb_hz).abs() < 1.5,
            "Tal nicht bei f_B={fb_hz}: gefunden {:.2} Hz",
            freqs[valley_idx]
        );

        // Verlustfreier Port genau auf f_B liefert Z_driver = R_e (ohne NaN).
        let br_lossless = SpeakerDriverLoad::new(6.0, 0.0, Some(res))
            .unwrap()
            .with_bass_reflex(
                BassReflexPort::new(
                    0.0,
                    br.bass_reflex.unwrap().l_ceb_henry,
                    br.bass_reflex.unwrap().c_mep_farad,
                )
                .unwrap(),
            )
            .unwrap();
        let z_fb = br_lossless.impedance(TAU * br_lossless.bass_reflex.unwrap().tuning_frequency_hz());
        assert!(z_fb.re.is_finite() && z_fb.im.is_finite());
        assert!((z_fb.re - 6.0).abs() < 1e-10);
    }

    #[test]
    fn pi_chains_notches_baffle_step_and_bridged_t_allpass_are_exact() {
        let term_50 = TerminationSpec::DoublyTerminated {
            source_ohm: 50.0,
            load_ohm: 50.0,
        };
        let sec = PiSection::image_lowpass(10_000.0, 50.0).unwrap();
        let merged = LcFilter::from_pi_sections(&[sec, sec, sec], term_50, true).unwrap();
        let unmerged = LcFilter::from_pi_sections(&[sec, sec, sec], term_50, false).unwrap();
        let chain = LcFilter::pi_chain(
            3,
            sec.c_in_farad,
            sec.l_henry,
            2.0 * sec.c_in_farad,
            sec.c_out_farad,
            term_50,
        )
        .unwrap();
        assert_eq!(merged.stages.len(), 7);
        assert_eq!(unmerged.stages.len(), 9);
        assert_eq!(merged, chain);
        assert_eq!(
            merged.component_labels(),
            vec!["P1_C1", "P1_L", "P1_C2", "P2_L", "P2_C2", "P3_L", "P3_C2"]
        );
        for f in [100.0, 2_000.0, 10_000.0, 40_000.0] {
            let hm = merged.transfer_function_hz(f);
            let hu = unmerged.transfer_function_hz(f);
            assert!((hm - hu).norm() < 1e-13);
        }

        // Saugkreis kompensiert mechanische Treiberresonanz exakt zu Re.
        let res = DriverResonance::from_thiele_small(6.0, 48.0, 4.2, 0.38).unwrap();
        let drv = SpeakerDriverLoad::new(6.0, 0.0, Some(res)).unwrap();
        let mut notch_only = LcFilter {
            termination: TerminationSpec::VoltageSource { load_ohm: 6.0 },
            stages: Vec::new(),
            load: LoadModel::SpeakerDriver(drv),
        };
        notch_only.append_driver_resonance_notch(6.0, &res).unwrap();
        for f in [15.0, 48.0, 120.0, 1_000.0] {
            let z = notch_only.input_impedance_hz(f);
            assert_abs_diff_eq!(z.re, 6.0, epsilon = 1e-11);
            assert_abs_diff_eq!(z.im, 0.0, epsilon = 1e-11);
        }

        // Parallel-RLC-Sperrkreis erzielt bei f0 exakt die angegebene Dämpfung.
        let mut trap = LcFilter {
            termination: TerminationSpec::VoltageSource { load_ohm: 8.0 },
            stages: Vec::new(),
            load: LoadModel::resistive(8.0).unwrap(),
        };
        trap.append_parallel_notch_from_spec(4_000.0, 10.0, 3.0, 8.0)
            .unwrap();
        assert_abs_diff_eq!(trap.voltage_gain_db_hz(4_000.0), -10.0, epsilon = 1e-10);
        assert!(trap.voltage_gain_db_hz(200.0) > -0.01);

        // Baffle-Step: 0 dB bei DC, -step_db bei HF, -step_db/2 bei f3 = 115 / W.
        let mut bsc = LcFilter {
            termination: TerminationSpec::VoltageSource { load_ohm: 8.0 },
            stages: Vec::new(),
            load: LoadModel::resistive(8.0).unwrap(),
        };
        let width_m = 0.23;
        bsc.append_baffle_step_for_width(width_m, 4.0, 8.0).unwrap();
        assert_abs_diff_eq!(bsc.voltage_gain_db_hz(1.0), 0.0, epsilon = 1e-3);
        assert_abs_diff_eq!(bsc.voltage_gain_db_hz(115.0 / width_m), -2.0, epsilon = 1e-10);
        assert_abs_diff_eq!(bsc.voltage_gain_db_hz(100_000.0), -4.0, epsilon = 1e-3);

        // Passiver konstant-resistiver Bridged-T-Allpass (Q = 1 und Q = 2).
        for q in [1.0, 2.0] {
            let mut bt = LcFilter {
                termination: TerminationSpec::VoltageSource { load_ohm: 8.0 },
                stages: Vec::new(),
                load: LoadModel::resistive(8.0).unwrap(),
            };
            bt.append_bridged_t_allpass(1_000.0, q, 8.0).unwrap();
            assert!(bt.append_bridged_t_allpass(1_000.0, 0.8, 8.0).is_err());

            for f in [50.0, 300.0, 1_000.0, 3_000.0, 15_000.0] {
                let z = bt.input_impedance_hz(f);
                let h = bt.transfer_function_hz(f);
                assert_abs_diff_eq!(z.re, 8.0, epsilon = 1e-11);
                assert_abs_diff_eq!(z.im, 0.0, epsilon = 1e-11);
                assert_abs_diff_eq!(h.norm(), 1.0, epsilon = 1e-11);
                let snap = bt.simulate_ac_hz(f, Complex64::new(10.0, 0.0)).unwrap();
                assert_abs_diff_eq!(snap.p_in_watts, snap.p_load_watts, epsilon = 1e-10);
                assert_abs_diff_eq!(snap.p_loss_components_watts, 0.0, epsilon = 1e-10);
            }
            let phase_f0 = bt.transfer_function_hz(1_000.0).arg().to_degrees();
            assert_abs_diff_eq!(phase_f0.abs(), 180.0, epsilon = 1e-9);
        }

        #[cfg(feature = "fitting")]
        {
            let hp = LcFilter::design(
                FilterFamily::Butterworth,
                2,
                FilterBand::Highpass { cutoff_hz: 400.0 },
                TerminationSpec::VoltageSource { load_ohm: 8.0 },
                LcTopology::TSeriesFirst,
            )
            .unwrap();
            let lp = LcFilter::design(
                FilterFamily::Butterworth,
                2,
                FilterBand::Lowpass { cutoff_hz: 3_200.0 },
                TerminationSpec::VoltageSource { load_ohm: 8.0 },
                LcTopology::TSeriesFirst,
            )
            .unwrap();
            let freqs = filter_design::log_freq_grid(200.0, 6_400.0, 40).unwrap();
            let raw = hp.cascade(&lp, "HP", "LP").unwrap();
            let coupled = hp.cascade_coupled(&lp, "HP", "LP", &freqs).unwrap();
            let rms = |flt: &LcFilter| -> f64 {
                let mut sum_sq = 0.0;
                for &f in &freqs {
                    let target = (hp.transfer_function_hz(f) * lp.transfer_function_hz(f)).norm();
                    let err = 20.0 * (flt.transfer_function_hz(f).norm().max(1e-5) / target.max(1e-5)).log10();
                    sum_sq += err * err;
                }
                (sum_sq / freqs.len() as f64).sqrt()
            };
            assert!(
                rms(&coupled) < rms(&raw),
                "coupled RMS {:.4} should beat raw RMS {:.4}",
                rms(&coupled),
                rms(&raw)
            );
        }

        // Schaltbilder lassen sich auch mit Bridged-T ohne Panic erzeugen.
        #[cfg(feature = "schematic")]
        {
            let mut flt = LcFilter {
                termination: TerminationSpec::VoltageSource { load_ohm: 8.0 },
                stages: Vec::new(),
                load: LoadModel::resistive(8.0).unwrap(),
            };
            flt.append_bridged_t_allpass(1_000.0, 1.5, 8.0).unwrap();
            let ascii = flt.to_ascii_schematic();
            let svg = flt.to_svg_schematic(true);
            let rgb = flt.render_schematic_rgb(640, 240, false).unwrap();
            assert!(ascii.contains("BT(") && ascii.contains("BrdT"));
            assert!(svg.contains("<svg"));
            assert_eq!(rgb.len(), 640 * 240 * 3);
        }
    }
}
