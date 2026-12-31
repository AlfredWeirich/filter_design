//! Deterministische Monte-Carlo-Toleranzanalyse und Bauteil-Sensitivitätsranking
//! für parallele Mehrwege-Lautsprecher-Frequenzweichen.

use core::f64::consts::TAU;

use filter_design::{FilterError, mag_to_db};
use num_complex::Complex64;

use crate::error::{LspError, LspResult};
use crate::lc::{ESeries, PassiveComponent};
use crate::sim::ac_branch::ComponentKind;
use crate::sim::crossover::{
    MultiWayCrossover, eval_way_acoustic_pressure, validate_radiation_params,
};

/// Wahrscheinlichkeitsverteilung der relativen Bauteilabweichung innerhalb `[-tol, +tol]`.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToleranceDistribution {
    /// Gleichverteilung über `[-tol, +tol]`.
    Uniform,
    /// Auf `[-3σ, +3σ]` gestutzte Normalverteilung mit `σ = tol / 3`.
    TruncatedGaussian3Sigma,
}

/// Relative Bauteil-Toleranzen getrennt nach Spulen, Kondensatoren und Widerständen.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ToleranceSpec {
    /// Relative Toleranz der Induktivitäten (`0.05` = $\pm 5\,\%$).
    pub inductor_tol: f64,
    /// Relative Toleranz der Kondensatoren (`0.05` = $\pm 5\,\%$).
    pub capacitor_tol: f64,
    /// Relative Toleranz der Widerstände (`0.01` = $\pm 1\,\%$).
    pub resistor_tol: f64,
}

impl ToleranceSpec {
    /// Übernimmt die Nenn-Toleranz der angegebenen IEC-[`ESeries`] für alle Bauteilarten.
    pub fn from_eseries(series: ESeries) -> Self {
        let t = series.nominal_tolerance();
        Self {
            inductor_tol: t,
            capacitor_tol: t,
            resistor_tol: t,
        }
    }

    /// Erzeugt eine benutzerdefinierte Toleranzspezifikation (`0.0 <= tol < 1.0`).
    pub fn custom(inductor_tol: f64, capacitor_tol: f64, resistor_tol: f64) -> LspResult<Self> {
        for (name, v) in [
            ("inductor_tol", inductor_tol),
            ("capacitor_tol", capacitor_tol),
            ("resistor_tol", resistor_tol),
        ] {
            if !v.is_finite() || v < 0.0 || v >= 1.0 {
                return Err(LspError::InvalidComponentValue { name, value: v });
            }
        }
        Ok(Self {
            inductor_tol,
            capacitor_tol,
            resistor_tol,
        })
    }

    fn tol_for(&self, kind: ComponentKind) -> f64 {
        match kind {
            ComponentKind::Inductor => self.inductor_tol,
            ComponentKind::Capacitor => self.capacitor_tol,
            ComponentKind::Resistor => self.resistor_tol,
        }
    }
}

/// Konfiguration einer deterministischen Monte-Carlo-Toleranzanalyse.
#[derive(Debug, Clone, PartialEq)]
pub struct MonteCarloConfig {
    /// Auswerte-Frequenzraster in $\text{Hz}$.
    pub freqs_hz: Vec<f64>,
    /// Anzahl der Zufalls-Realisierungen (`>= 1`).
    pub num_trials: usize,
    /// Deterministischer PRNG-Seed (`SplitMix64`).
    pub seed: u64,
    /// Bauteil-Toleranzen für `L`, `C` und `R`.
    pub tolerances: ToleranceSpec,
    /// Verteilungsmodell der Bauteilabweichungen.
    pub distribution: ToleranceDistribution,
    /// Vertikaler Abstrahlwinkel in Grad (genutzt, falls alle Zweige `acoustics` besitzen).
    pub angle_deg: f64,
    /// Messabstand in Metern (genutzt, falls alle Zweige `acoustics` besitzen).
    pub distance_m: f64,
}

impl MonteCarloConfig {
    /// Standard-Konfiguration abgeleitet aus einer IEC-[`ESeries`] (Gleichverteilung, Seed `0x5EED_C0DE`).
    pub fn from_eseries(freqs_hz: Vec<f64>, series: ESeries, num_trials: usize) -> Self {
        Self {
            freqs_hz,
            num_trials,
            seed: 0x5EED_C0DE_u64,
            tolerances: ToleranceSpec::from_eseries(series),
            distribution: ToleranceDistribution::TruncatedGaussian3Sigma,
            angle_deg: 0.0,
            distance_m: 1.0,
        }
    }
}

/// Statistische Hüllkurve über dem Frequenzraster.
#[derive(Debug, Clone, PartialEq)]
pub struct BandEnvelope {
    /// Nennwert (ohne Bauteilabweichung).
    pub nominal: Vec<f64>,
    /// Punktweises Minimum über alle Durchläufe.
    pub min: Vec<f64>,
    /// 5-%-Perzentil je Frequenzpunkt.
    pub p05: Vec<f64>,
    /// Median (50-%-Perzentil) je Frequenzpunkt.
    pub median: Vec<f64>,
    /// 95-%-Perzentil je Frequenzpunkt.
    pub p95: Vec<f64>,
    /// Punktweises Maximum über alle Durchläufe.
    pub max: Vec<f64>,
}

/// Kompakte Skalar-Statistik über alle Monte-Carlo-Durchläufe.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScalarStats {
    /// Nennwert.
    pub nominal: f64,
    /// Minimum.
    pub min: f64,
    /// 5-%-Perzentil.
    pub p05: f64,
    /// Median (50-%-Perzentil).
    pub median: f64,
    /// 95-%-Perzentil.
    pub p95: f64,
    /// Maximum.
    pub max: f64,
}

/// Deterministisches One-At-a-Time-Sensitivitätsmaß eines einzelnen Bauteils bei $\pm\text{tol}$.
#[derive(Debug, Clone, PartialEq)]
pub struct ComponentSensitivity {
    /// Index des Weichenzweigs.
    pub way: usize,
    /// Name des Weichenzweigs.
    pub way_name: String,
    /// Bauteil-Label.
    pub label: String,
    /// Bauteilart.
    pub kind: ComponentKind,
    /// Nennwert in SI-Einheiten.
    pub nominal_value: f64,
    /// Verwendete relative Toleranz.
    pub tolerance: f64,
    /// Maximale absolute Pegelabweichung in $\text{dB}$ bei $\pm\text{tol}$.
    pub max_response_dev_db: f64,
    /// RMS-Pegelabweichung in $\text{dB}$ bei $\pm\text{tol}$.
    pub rms_response_dev_db: f64,
    /// Maximale Absenkung des Impedanzminimums $Z_{\min}$ in $\Omega$ gegenüber dem Nennwert.
    pub z_min_drop_ohm: f64,
}

/// Gesamtergebnis einer Monte-Carlo-Toleranzanalyse.
#[derive(Debug, Clone, PartialEq)]
pub struct MonteCarloResult {
    /// Ausgewertete Frequenzen in $\text{Hz}$.
    pub freqs_hz: Vec<f64>,
    /// Anzahl durchgeführter Ensembles.
    pub num_trials: usize,
    /// `true`, wenn akustische SPL-Summen ausgewertet wurden (`acoustics` bei allen Zweigen gesetzt).
    pub uses_acoustic_spl: bool,
    /// Hüllkurve der Summenantwort in $\text{dB}$ (SPL oder elektrisch).
    pub response_db: BandEnvelope,
    /// Hüllkurve der Gesamtimpedanz $|Z_{\text{total}}(f)|$ in $\Omega$.
    pub impedance_ohm: BandEnvelope,
    /// Verteilung des globalen Impedanzminimums $Z_{\min}$ im Frequenzraster.
    pub z_min_ohm: ScalarStats,
    /// Verteilung der Spitze-Spitze-Welligkeit (Ripple) im Frequenzraster.
    pub ripple_pk_pk_db: ScalarStats,
    /// Verteilung der maximalen absoluten Abweichung gegenüber der Nennkurve in $\text{dB}$.
    pub max_abs_deviation_db: ScalarStats,
    /// Absteigend nach `max_response_dev_db` sortiertes Sensitivitätsranking.
    pub sensitivity_ranking: Vec<ComponentSensitivity>,
}

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_uniform_01(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        ((bits as f64) + 0.5) / ((1u64 << 53) as f64)
    }

    fn sample_rel_delta(&mut self, tol: f64, dist: ToleranceDistribution) -> f64 {
        if tol <= 0.0 {
            return 0.0;
        }
        match dist {
            ToleranceDistribution::Uniform => (2.0 * self.next_uniform_01() - 1.0) * tol,
            ToleranceDistribution::TruncatedGaussian3Sigma => {
                // Box-Muller mit Stutzung auf [-3, +3] Sigma.
                loop {
                    let u1 = self.next_uniform_01().max(1e-12);
                    let u2 = self.next_uniform_01();
                    let g = (-2.0 * u1.ln()).sqrt() * (TAU * u2).cos();
                    if g.abs() <= 3.0 {
                        return (g / 3.0) * tol;
                    }
                }
            }
        }
    }
}

struct CompRef {
    way: usize,
    way_name: String,
    label: String,
    kind: ComponentKind,
    nominal: f64,
}

fn collect_components(xo: &MultiWayCrossover) -> Vec<CompRef> {
    let mut out = Vec::new();
    for (w, way) in xo.ways.iter().enumerate() {
        for stage in &way.filter.stages {
            stage.branch.for_each_component(&mut |comp| {
                let nominal = match comp {
                    PassiveComponent::Inductor(l) => l.henry,
                    PassiveComponent::Capacitor(c) => c.farad,
                    PassiveComponent::Resistor { ohm, .. } => *ohm,
                };
                out.push(CompRef {
                    way: w,
                    way_name: way.name.clone(),
                    label: comp.label().to_owned(),
                    kind: ComponentKind::from(comp),
                    nominal,
                });
            });
        }
    }
    out
}

fn set_component_by_label(xo: &mut MultiWayCrossover, way_idx: usize, label: &str, value: f64) {
    if let Some(way) = xo.ways.get_mut(way_idx) {
        for stage in &mut way.filter.stages {
            let _ = stage.branch.try_for_each_component_mut(&mut |comp| {
                if comp.label() == label {
                    match comp {
                        PassiveComponent::Inductor(l) => l.henry = value,
                        PassiveComponent::Capacitor(c) => c.farad = value,
                        PassiveComponent::Resistor { ohm, .. } => *ohm = value,
                    }
                }
                Ok(())
            });
        }
    }
}

fn eval_crossover_curves(
    xo: &MultiWayCrossover,
    freqs_hz: &[f64],
    uses_acoustic_spl: bool,
    angle_deg: f64,
    distance_m: f64,
    resp_out: &mut [f64],
    z_out: &mut [f64],
) -> LspResult<(f64, f64)> {
    let mut z_min = f64::INFINITY;
    let mut r_min = f64::INFINITY;
    let mut r_max = f64::NEG_INFINITY;
    let r_amp = xo.amp_output_ohm;

    for (idx, &f) in freqs_hz.iter().enumerate() {
        let mut y_total = Complex64::new(0.0, 0.0);
        let mut short_count = 0usize;
        let mut ports = Vec::with_capacity(xo.ways.len());
        for way in &xo.ways {
            let (h_bus, z_in) = way.filter.eval_bus_port_hz(f);
            if z_in.norm_sqr() <= 1e-60 {
                short_count += 1;
            } else {
                y_total += Complex64::new(1.0, 0.0) / z_in;
            }
            ports.push(h_bus);
        }

        let z_total_mag = if short_count > 0 {
            0.0
        } else if y_total.norm_sqr() <= 1e-60 {
            1e30
        } else {
            (Complex64::new(1.0, 0.0) / y_total).norm()
        };

        let db = if short_count > 0 && r_amp <= 0.0 {
            -120.0
        } else {
            let bus_ratio = if short_count > 0 {
                Complex64::new(0.0, 0.0)
            } else {
                Complex64::new(1.0, 0.0) / (Complex64::new(1.0, 0.0) + y_total * r_amp)
            };
            if uses_acoustic_spl {
                let v_bus = bus_ratio * xo.amp_voltage_rms;
                let mut p_sum = Complex64::new(0.0, 0.0);
                for (way, &h_bus) in xo.ways.iter().zip(&ports) {
                    if let Some(ref ac) = way.acoustics {
                        p_sum += eval_way_acoustic_pressure(
                            way.polarity,
                            ac,
                            h_bus * v_bus,
                            f,
                            angle_deg,
                            distance_m,
                        )?;
                    }
                }
                mag_to_db(p_sum.norm()).max(-120.0)
            } else {
                let mut h_sum = Complex64::new(0.0, 0.0);
                for (way, &h_bus) in xo.ways.iter().zip(&ports) {
                    h_sum += way.polarity.sign() * (h_bus * bus_ratio);
                }
                mag_to_db(h_sum.norm()).max(-120.0)
            }
        };

        resp_out[idx] = db;
        z_out[idx] = z_total_mag;
        z_min = z_min.min(z_total_mag);
        r_min = r_min.min(db);
        r_max = r_max.max(db);
    }

    Ok((z_min, r_max - r_min))
}

fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = p.clamp(0.0, 1.0) * ((sorted.len() - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        let frac = pos - (lo as f64);
        sorted[lo] * (1.0 - frac) + sorted[hi] * frac
    }
}

fn summarize_scalar(nominal: f64, values: &mut [f64]) -> ScalarStats {
    values.sort_by(f64::total_cmp);
    ScalarStats {
        nominal,
        min: values[0],
        p05: percentile_sorted(values, 0.05),
        median: percentile_sorted(values, 0.50),
        p95: percentile_sorted(values, 0.95),
        max: values[values.len() - 1],
    }
}

fn summarize_band(nominal: Vec<f64>, cols: &mut [Vec<f64>]) -> BandEnvelope {
    let n_f = nominal.len();
    let mut min = Vec::with_capacity(n_f);
    let mut p05 = Vec::with_capacity(n_f);
    let mut median = Vec::with_capacity(n_f);
    let mut p95 = Vec::with_capacity(n_f);
    let mut max = Vec::with_capacity(n_f);

    for col in cols {
        col.sort_by(f64::total_cmp);
        min.push(col[0]);
        p05.push(percentile_sorted(col, 0.05));
        median.push(percentile_sorted(col, 0.50));
        p95.push(percentile_sorted(col, 0.95));
        max.push(col[col.len() - 1]);
    }

    BandEnvelope {
        nominal,
        min,
        p05,
        median,
        p95,
        max,
    }
}

/// Führt eine deterministische Monte-Carlo-Toleranzanalyse inkl. One-At-a-Time-Sensitivitätsranking aus.
pub fn run_monte_carlo(
    xo: &MultiWayCrossover,
    config: &MonteCarloConfig,
) -> LspResult<MonteCarloResult> {
    if config.num_trials == 0 {
        return Err(LspError::InvalidComponentValue {
            name: "num_trials",
            value: 0.0,
        });
    }
    let n_f = config.freqs_hz.len();
    if n_f == 0 || config.freqs_hz.iter().any(|f| !f.is_finite() || *f <= 0.0) {
        return Err(FilterError::SignalTooShort { len: n_f, min_len: 1 }.into());
    }
    validate_radiation_params(config.angle_deg, config.distance_m)?;
    // Validiert Toleranzwerte erneut.
    ToleranceSpec::custom(
        config.tolerances.inductor_tol,
        config.tolerances.capacitor_tol,
        config.tolerances.resistor_tol,
    )?;

    let uses_acoustic_spl = !xo.ways.is_empty() && xo.ways.iter().all(|w| w.acoustics.is_some());
    let comps = collect_components(xo);

    let mut nom_resp = vec![0.0; n_f];
    let mut nom_z = vec![0.0; n_f];
    let (nom_z_min, nom_ripple) = eval_crossover_curves(
        xo,
        &config.freqs_hz,
        uses_acoustic_spl,
        config.angle_deg,
        config.distance_m,
        &mut nom_resp,
        &mut nom_z,
    )?;

    let mut resp_cols = vec![Vec::with_capacity(config.num_trials); n_f];
    let mut z_cols = vec![Vec::with_capacity(config.num_trials); n_f];
    let mut z_mins = Vec::with_capacity(config.num_trials);
    let mut ripples = Vec::with_capacity(config.num_trials);
    let mut max_devs = Vec::with_capacity(config.num_trials);

    let mut rng = SplitMix64::new(config.seed);
    let mut work = xo.clone();
    let mut trial_resp = vec![0.0; n_f];
    let mut trial_z = vec![0.0; n_f];

    for _ in 0..config.num_trials {
        for c in &comps {
            let tol = config.tolerances.tol_for(c.kind);
            let rel = rng.sample_rel_delta(tol, config.distribution);
            set_component_by_label(&mut work, c.way, &c.label, c.nominal * (1.0 + rel));
        }

        let (z_min, ripple) = eval_crossover_curves(
            &work,
            &config.freqs_hz,
            uses_acoustic_spl,
            config.angle_deg,
            config.distance_m,
            &mut trial_resp,
            &mut trial_z,
        )?;
        let mut max_abs_dev = 0.0_f64;
        for i in 0..n_f {
            resp_cols[i].push(trial_resp[i]);
            z_cols[i].push(trial_z[i]);
            max_abs_dev = max_abs_dev.max((trial_resp[i] - nom_resp[i]).abs());
        }
        z_mins.push(z_min);
        ripples.push(ripple);
        max_devs.push(max_abs_dev);
    }

    // Deterministisches One-At-a-Time-Sensitivitätsranking bei ±tol.
    let mut sensitivity_ranking = Vec::with_capacity(comps.len());
    for c in &comps {
        set_component_by_label(&mut work, c.way, &c.label, c.nominal);
    }
    for c in &comps {
        let tol = config.tolerances.tol_for(c.kind);
        let mut max_dev = 0.0_f64;
        let mut sum_sq = 0.0_f64;
        let mut worst_z_min = nom_z_min;
        for sign in [-1.0_f64, 1.0_f64] {
            set_component_by_label(&mut work, c.way, &c.label, c.nominal * (1.0 + sign * tol));
            let (z_min, _) = eval_crossover_curves(
                &work,
                &config.freqs_hz,
                uses_acoustic_spl,
                config.angle_deg,
                config.distance_m,
                &mut trial_resp,
                &mut trial_z,
            )?;
            worst_z_min = worst_z_min.min(z_min);
            for i in 0..n_f {
                let d = (trial_resp[i] - nom_resp[i]).abs();
                max_dev = max_dev.max(d);
                sum_sq += d * d;
            }
        }
        set_component_by_label(&mut work, c.way, &c.label, c.nominal);
        sensitivity_ranking.push(ComponentSensitivity {
            way: c.way,
            way_name: c.way_name.clone(),
            label: c.label.clone(),
            kind: c.kind,
            nominal_value: c.nominal,
            tolerance: tol,
            max_response_dev_db: max_dev,
            rms_response_dev_db: (sum_sq / ((2 * n_f) as f64)).sqrt(),
            z_min_drop_ohm: (nom_z_min - worst_z_min).max(0.0),
        });
    }
    sensitivity_ranking.sort_by(|a, b| b.max_response_dev_db.total_cmp(&a.max_response_dev_db));

    Ok(MonteCarloResult {
        freqs_hz: config.freqs_hz.clone(),
        num_trials: config.num_trials,
        uses_acoustic_spl,
        response_db: summarize_band(nom_resp, &mut resp_cols),
        impedance_ohm: summarize_band(nom_z, &mut z_cols),
        z_min_ohm: summarize_scalar(nom_z_min, &mut z_mins),
        ripple_pk_pk_db: summarize_scalar(nom_ripple, &mut ripples),
        max_abs_deviation_db: summarize_scalar(0.0, &mut max_devs),
        sensitivity_ranking,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::crossover::tests::sample_lossy_three_way;
    use crate::sim::log_freq_grid;

    #[test]
    fn monte_carlo_is_deterministic_and_shrinks_from_e6_to_e96() {
        let xo = sample_lossy_three_way();
        let freqs = log_freq_grid(120.0, 10_000.0, 48).unwrap();

        let cfg_e6 = MonteCarloConfig::from_eseries(freqs.clone(), ESeries::E6, 80);
        let cfg_e24 = MonteCarloConfig::from_eseries(freqs.clone(), ESeries::E24, 80);
        let cfg_e96 = MonteCarloConfig::from_eseries(freqs, ESeries::E96, 80);

        let r_e6_a = run_monte_carlo(&xo, &cfg_e6).unwrap();
        let r_e6_b = xo.monte_carlo(&cfg_e6).unwrap();
        assert_eq!(r_e6_a, r_e6_b);

        let r_e24 = run_monte_carlo(&xo, &cfg_e24).unwrap();
        let r_e96 = run_monte_carlo(&xo, &cfg_e96).unwrap();

        assert!(r_e6_a.max_abs_deviation_db.p95 > r_e24.max_abs_deviation_db.p95);
        assert!(r_e24.max_abs_deviation_db.p95 > r_e96.max_abs_deviation_db.p95);
        assert!(!r_e6_a.sensitivity_ranking.is_empty());
        assert!(r_e6_a.sensitivity_ranking[0].max_response_dev_db > 0.1);

        // Sortierungs-Invarianten über alle Frequenzpunkte.
        for i in 0..r_e6_a.freqs_hz.len() {
            assert!(r_e6_a.response_db.min[i] <= r_e6_a.response_db.p05[i]);
            assert!(r_e6_a.response_db.p05[i] <= r_e6_a.response_db.median[i]);
            assert!(r_e6_a.response_db.median[i] <= r_e6_a.response_db.p95[i]);
            assert!(r_e6_a.response_db.p95[i] <= r_e6_a.response_db.max[i]);
        }
        // Ranking ist absteigend sortiert.
        for pair in r_e6_a.sensitivity_ranking.windows(2) {
            assert!(pair[0].max_response_dev_db >= pair[1].max_response_dev_db);
        }
    }
}
