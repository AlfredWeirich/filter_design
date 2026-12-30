//! Passive LC-Filter: Synthese (geschlossene $g_k$-Formeln & Darlington-/Fujisawa-Synthese),
//! reale Verlustmodelle, IEC-E-Reihen, Lautsprecher-Lasten und Zweipol-AC-Analyse.

pub mod components;
pub mod eseries;
pub mod load;
pub mod scaling;
pub mod schematic;
pub mod synthesis;
pub mod topology;

pub use components::{LPadAttenuator, PassiveComponent, RealCapacitor, RealInductor, TwoTerminal};
pub use eseries::ESeries;
pub use load::{DriverResonance, LoadModel, SpeakerDriverLoad};
pub use scaling::scale_normalized_ladder;
pub use schematic::{
    crossover_render_schematic_rgb, crossover_to_ascii_schematic, crossover_to_svg_schematic,
    format_si, lc_render_schematic_rgb, lc_to_ascii_schematic, lc_to_svg_schematic,
};
pub use synthesis::{NormBranch, NormLadderStage, synthesize_normalized_lowpass};
pub use topology::{LcTopology, StagePlacement, TerminationSpec};

use core::f64::consts::TAU;
use num_complex::Complex64;

use crate::error::{FilterError, FilterResult};
use crate::order::{FilterMaskSpec, OrderEstimate, OrderFamily, estimate_filter_order};
use crate::prototypes::FilterFamily;
use crate::transform::FilterBand;

/// Eine einzelne Längs- oder Querzweig-Stufe innerhalb eines [`LcFilter`].
#[derive(Debug, Clone, PartialEq)]
pub struct LadderStage {
    /// Einbaulage (Serie oder Shunt gegen Masse).
    pub placement: StagePlacement,
    /// Passiver Zweipol dieser Stufe.
    pub branch: TwoTerminal,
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
    /// Zielband [`FilterBand`], [`TerminationSpec`] und [`LcTopology`].
    pub fn design(
        family: FilterFamily,
        order: usize,
        band: FilterBand,
        termination: TerminationSpec,
        topology: LcTopology,
    ) -> FilterResult<Self> {
        let norm_stages = synthesize_normalized_lowpass(family, order, termination, topology)?;
        let r0 = termination.reference_impedance_ohm();
        let stages = scale_normalized_ladder(&norm_stages, r0, band)?;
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
    ) -> FilterResult<(OrderEstimate, Self)> {
        if let Some(fs) = spec.sample_rate_hz {
            return Err(FilterError::InvalidSampleRate(fs));
        }
        let est = estimate_filter_order(order_family, spec)?;
        let filter = Self::design(est.family, est.order, est.band, termination, topology)?;
        Ok((est, filter))
    }

    /// Quantisiert alle Induktivitäten und Kapazitäten *in-place* auf die gegebene [`ESeries`].
    pub fn quantize_lc_in_place(&mut self, series: ESeries) -> FilterResult<()> {
        for stage in &mut self.stages {
            stage
                .branch
                .try_for_each_component_mut(&mut |c| c.quantize_lc_in_place(series))?;
        }
        Ok(())
    }

    /// Gibt eine Kopie dieses Filters mit auf `series` quantisierten LC-Werten zurück.
    pub fn quantized(&self, series: ESeries) -> FilterResult<Self> {
        let mut cloned = self.clone();
        cloned.quantize_lc_in_place(series)?;
        Ok(cloned)
    }

    /// Quantisiert sämtliche Bauteile (`L`, `C` und `R`, z. B. Zobel-/L-Pad-Widerstände)
    /// *in-place* auf die gegebene [`ESeries`].
    pub fn quantize_all_in_place(&mut self, series: ESeries) -> FilterResult<()> {
        for stage in &mut self.stages {
            stage
                .branch
                .try_for_each_component_mut(&mut |c| c.quantize_all_in_place(series))?;
        }
        Ok(())
    }

    /// Gibt eine Kopie dieses Filters mit auf `series` quantisierten `L`-, `C`- und `R`-Werten zurück.
    pub fn quantized_all(&self, series: ESeries) -> FilterResult<Self> {
        let mut cloned = self.clone();
        cloned.quantize_all_in_place(series)?;
        Ok(cloned)
    }

    /// Prägt sämtlichen Spulen den Gleichstromwiderstand `r_dc_ohm` und optional eine AC-Güte `q_loss` auf.
    pub fn with_inductor_losses(
        mut self,
        r_dc_ohm: f64,
        q_loss: Option<f64>,
    ) -> FilterResult<Self> {
        if !r_dc_ohm.is_finite() || r_dc_ohm < 0.0 {
            return Err(FilterError::InvalidComponentValue {
                name: "r_dc_ohm",
                value: r_dc_ohm,
            });
        }
        if let Some(q) = q_loss
            && (!q.is_finite() || q <= 0.0)
        {
            return Err(FilterError::InvalidQualityFactor(q));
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

    /// Prägt sämtlichen Kondensatoren den Serienwiderstand `esr_ohm` und Verlustfaktor `tan_delta` auf.
    pub fn with_capacitor_losses(mut self, esr_ohm: f64, tan_delta: f64) -> FilterResult<Self> {
        if !esr_ohm.is_finite() || esr_ohm < 0.0 {
            return Err(FilterError::InvalidComponentValue {
                name: "esr_ohm",
                value: esr_ohm,
            });
        }
        if !tan_delta.is_finite() || tan_delta < 0.0 {
            return Err(FilterError::InvalidComponentValue {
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
    pub fn cascade(
        &self,
        next: &LcFilter,
        first_prefix: &str,
        second_prefix: &str,
    ) -> FilterResult<Self> {
        self.termination.validate()?;
        let mut first = self.clone();
        first.prefix_labels_in_place(first_prefix);
        let mut second = next.clone();
        second.prefix_labels_in_place(second_prefix);

        let mut stages = Vec::with_capacity(first.stages.len() + second.stages.len());
        stages.extend(first.stages);
        stages.extend(second.stages);

        Ok(Self {
            termination: self.termination,
            stages,
            load: next.load,
        })
    }

    /// Berechnet sämtliche Knoten-, Zweig- und Bauteilströme sowie Verlustleistungen dieses Filters
    /// bei Frequenz `freq_hz` ($\text{Hz}$) und Quellen-EMK `v_source_rms` ($\text{V}_{\text{rms}}$).
    pub fn simulate_ac_hz(
        &self,
        freq_hz: f64,
        v_source_rms: Complex64,
    ) -> FilterResult<crate::sim::BranchAcSnapshot> {
        crate::sim::solve_branch_from_source_hz(self, freq_hz, v_source_rms)
    }

    /// Erzeugt einen mehrzeiligen Unicode-/ASCII-Schaltplan inklusive Stückliste (BOM).
    pub fn to_ascii_schematic(&self) -> String {
        schematic::lc_to_ascii_schematic(self)
    }

    /// Rendert dieses Filter als eigenständigen Vektor-SVG-Schaltplan.
    pub fn to_svg_schematic(&self, dark_theme: bool) -> String {
        schematic::lc_to_svg_schematic(self, dark_theme)
    }

    /// Rendert dieses Filter als anti-aliased RGB8-Bild (`width * height * 3` Bytes)
    /// zur direkten Anzeige als `cartesius::RawImage`-Kachel.
    pub fn render_schematic_rgb(
        &self,
        width: u32,
        height: u32,
        dark_theme: bool,
    ) -> FilterResult<Vec<u8>> {
        schematic::lc_render_schematic_rgb(self, width, height, dark_theme)
    }

    /// Hängt ein impedanzneutrales L-Pad zur Pegelabsenkung unmittelbar vor die Last an.
    ///
    /// Beim ersten Aufruf lauten die Labels `"LPad_Rser"` und `"LPad_Rpar"`, bei weiteren
    /// Aufrufen automatisch `"LPad2_Rser"` / `"LPad2_Rpar"` usw., sodass Bauteilnamen
    /// innerhalb eines Zweigs eindeutig bleiben.
    pub fn append_lpad(&mut self, attenuation_db: f64, nominal_ohm: f64) -> FilterResult<()> {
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
    pub fn append_zobel(&mut self, r_ohm: f64, c_farad: f64) -> FilterResult<()> {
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
    #[cfg(feature = "fitting")]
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
            let z_branch = stage.branch.impedance(omega);
            match stage.placement {
                StagePlacement::Shunt => {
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
            let zb = stage.branch.impedance(omega);
            z_acc = match stage.placement {
                StagePlacement::Shunt => parallel_z(z_acc, zb),
                StagePlacement::Series => z_acc + zb,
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

fn parallel_z(z1: Complex64, z2: Complex64) -> Complex64 {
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

#[inline]
fn mag_to_db(mag: f64) -> f64 {
    if mag == 0.0 {
        f64::NEG_INFINITY
    } else {
        20.0 * mag.log10()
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
                    FilterBand::Allpass { .. } => unreachable!(),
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
    }
}
