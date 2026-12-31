//! Deterministic Monte-Carlo tolerance analysis and component sensitivity ranking
//! for parallel multi-way loudspeaker crossovers.

use core::f64::consts::TAU;

use filter_design::{FilterError, mag_to_db};
use num_complex::Complex64;

use crate::error::{LspError, LspResult};
use crate::lc::{ESeries, PassiveComponent};
use crate::sim::ac_branch::ComponentKind;
use crate::sim::crossover::{
    MultiWayCrossover, eval_way_acoustic_pressure, validate_radiation_params,
};

/// Probability distribution of the relative component deviation within `[-tol, +tol]`.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToleranceDistribution {
    /// Uniform distribution over `[-tol, +tol]`.
    Uniform,
    /// Normal distribution truncated to `[-3 sigma, +3 sigma]` with `sigma = tol / 3`.
    TruncatedGaussian3Sigma,
}

/// Relative component tolerances, separately for inductors, capacitors and resistors.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ToleranceSpec {
    /// Relative inductor tolerance (`0.05` = +/-5 %).
    pub inductor_tol: f64,
    /// Relative capacitor tolerance (`0.05` = +/-5 %).
    pub capacitor_tol: f64,
    /// Relative resistor tolerance (`0.01` = +/-1 %).
    pub resistor_tol: f64,
}

impl ToleranceSpec {
    /// Uses the nominal tolerance of the given IEC [`ESeries`] for all component kinds.
    ///
    /// # Arguments
    /// * `series` - E-series whose nominal tolerance is applied to `L`, `C` and `R`.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design_lsp::{ESeries, ToleranceSpec};
    /// let t = ToleranceSpec::from_eseries(ESeries::E24);
    /// assert_eq!(t.inductor_tol, 0.05);
    /// assert_eq!(t.capacitor_tol, 0.05);
    /// assert_eq!(t.resistor_tol, 0.05);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn from_eseries(series: ESeries) -> Self {
        let t = series.nominal_tolerance();
        Self {
            inductor_tol: t,
            capacitor_tol: t,
            resistor_tol: t,
        }
    }

    /// Creates a custom tolerance specification.
    ///
    /// # Arguments
    /// * `inductor_tol`, `capacitor_tol`, `resistor_tol` - Relative tolerances, each in `0.0..1.0`.
    ///
    /// # Errors
    /// Returns [`LspError::InvalidComponentValue`] if any value is non-finite, negative or `>= 1`.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design_lsp::ToleranceSpec;
    /// let t = ToleranceSpec::custom(0.05, 0.10, 0.01)?;
    /// assert_eq!(t.capacitor_tol, 0.10);
    /// assert!(ToleranceSpec::custom(1.0, 0.1, 0.01).is_err());
    /// assert!(ToleranceSpec::custom(0.05, -0.1, 0.01).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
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

/// Configuration of a deterministic Monte-Carlo tolerance analysis.
#[derive(Debug, Clone, PartialEq)]
pub struct MonteCarloConfig {
    /// Evaluation frequency grid in hertz (in a configuration: non-empty, each `> 0`).
    pub freqs_hz: Vec<f64>,
    /// Number of Monte-Carlo trials (random realisations; must be `>= 1` in a configuration).
    pub num_trials: usize,
    /// Seed of the deterministic `SplitMix64` PRNG.
    pub seed: u64,
    /// Component tolerances for `L`, `C` and `R`.
    pub tolerances: ToleranceSpec,
    /// Distribution model of the component deviations.
    pub distribution: ToleranceDistribution,
    /// Vertical radiation angle in degrees (used when all ways have `acoustics`).
    pub angle_deg: f64,
    /// Measurement distance in metres (used when all ways have `acoustics`).
    pub distance_m: f64,
}

impl MonteCarloConfig {
    /// Default configuration derived from an IEC [`ESeries`]: truncated-Gaussian deviations,
    /// seed `0x5EED_C0DE`, on-axis (`0 deg`) at `1 m`.
    ///
    /// # Arguments
    /// * `freqs_hz` - Evaluation frequency grid in hertz.
    /// * `series` - E-series providing the nominal tolerance.
    /// * `num_trials` - Number of random realisations.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design_lsp::{ESeries, MonteCarloConfig, ToleranceDistribution};
    /// let cfg = MonteCarloConfig::from_eseries(vec![100.0, 1_000.0], ESeries::E12, 32);
    /// assert_eq!(cfg.num_trials, 32);
    /// assert_eq!(cfg.seed, 0x5EED_C0DE);
    /// assert_eq!(cfg.tolerances.inductor_tol, 0.10);
    /// assert_eq!(cfg.distribution, ToleranceDistribution::TruncatedGaussian3Sigma);
    /// assert_eq!(cfg.distance_m, 1.0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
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

/// Statistical envelope over the frequency grid (one value per frequency point).
#[derive(Debug, Clone, PartialEq)]
pub struct BandEnvelope {
    /// Nominal curve (no component deviation).
    pub nominal: Vec<f64>,
    /// Point-wise minimum over all trials.
    pub min: Vec<f64>,
    /// 5th percentile per frequency point.
    pub p05: Vec<f64>,
    /// Median (50th percentile) per frequency point.
    pub median: Vec<f64>,
    /// 95th percentile per frequency point.
    pub p95: Vec<f64>,
    /// Point-wise maximum over all trials.
    pub max: Vec<f64>,
}

/// Compact scalar statistics over all Monte-Carlo trials.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScalarStats {
    /// Nominal value.
    pub nominal: f64,
    /// Minimum.
    pub min: f64,
    /// 5th percentile.
    pub p05: f64,
    /// Median (50th percentile).
    pub median: f64,
    /// 95th percentile.
    pub p95: f64,
    /// Maximum.
    pub max: f64,
}

/// Deterministic one-at-a-time sensitivity of a single component at `+/- tol`.
#[derive(Debug, Clone, PartialEq)]
pub struct ComponentSensitivity {
    /// Index of the crossover way.
    pub way: usize,
    /// Name of the crossover way.
    pub way_name: String,
    /// Component label.
    pub label: String,
    /// Component kind.
    pub kind: ComponentKind,
    /// Nominal value in SI units (H, F or ohm).
    pub nominal_value: f64,
    /// Relative tolerance used.
    pub tolerance: f64,
    /// Maximum absolute response deviation in dB at `+/- tol`.
    pub max_response_dev_db: f64,
    /// RMS response deviation in dB at `+/- tol`.
    pub rms_response_dev_db: f64,
    /// Maximum drop of the impedance minimum `Z_min` in ohms relative to nominal.
    pub z_min_drop_ohm: f64,
}

/// Overall result of a Monte-Carlo tolerance analysis.
#[derive(Debug, Clone, PartialEq)]
pub struct MonteCarloResult {
    /// Evaluation frequency grid in hertz (in a configuration: non-empty, each `> 0`).
    pub freqs_hz: Vec<f64>,
    /// Number of Monte-Carlo trials (random realisations; must be `>= 1` in a configuration).
    pub num_trials: usize,
    /// `true` if acoustic SPL sums were evaluated (all ways have `acoustics`).
    pub uses_acoustic_spl: bool,
    /// Envelope of the summed response in dB (SPL or electrical).
    pub response_db: BandEnvelope,
    /// Envelope of the total impedance magnitude in ohms.
    pub impedance_ohm: BandEnvelope,
    /// Distribution of the global impedance minimum over the grid, in ohms.
    pub z_min_ohm: ScalarStats,
    /// Distribution of the peak-to-peak response ripple over the grid, in dB.
    pub ripple_pk_pk_db: ScalarStats,
    /// Distribution of the maximum absolute deviation from the nominal curve, in dB.
    pub max_abs_deviation_db: ScalarStats,
    /// Sensitivity ranking sorted by descending `max_response_dev_db`.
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
                // Box–Muller transform truncated to [-3, +3] sigma.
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

/// Runs a deterministic Monte-Carlo tolerance analysis including a one-at-a-time sensitivity ranking.
///
/// The same `seed` always yields identical results.
///
/// # Arguments
/// * `xo` - The multi-way crossover to analyse.
/// * `config` - Frequency grid, trial count, seed, tolerances and radiation parameters.
///
/// # Returns
/// A [`MonteCarloResult`] with response/impedance envelopes, scalar statistics and the ranking.
///
/// # Errors
/// Returns an error if `num_trials == 0`, the frequency grid is empty or contains invalid
/// values, tolerances or radiation parameters are invalid, or an AC solve fails.
///
/// # Examples
///
/// ```
/// # use filter_design_lsp::{CrossoverWay, FilterBand, FilterFamily, LcFilter, LcTopology, MultiWayCrossover, Polarity, TerminationSpec};
/// # let way = |band| LcFilter::design(FilterFamily::Butterworth, 2, band, TerminationSpec::VoltageSource { load_ohm: 8.0 }, LcTopology::TSeriesFirst);
/// # let xo = MultiWayCrossover::new(
/// #     2.83,
/// #     0.0,
/// #     vec![
/// #         CrossoverWay::new("woofer", way(FilterBand::Lowpass { cutoff_hz: 1_000.0 })?, Polarity::Normal),
/// #         CrossoverWay::new("tweeter", way(FilterBand::Highpass { cutoff_hz: 1_000.0 })?, Polarity::Normal),
/// #     ],
/// # )?;
/// # use filter_design_lsp::{ESeries, MonteCarloConfig, log_freq_grid, run_monte_carlo};
/// let freqs = log_freq_grid(100.0, 10_000.0, 16)?;
/// let cfg = MonteCarloConfig::from_eseries(freqs.clone(), ESeries::E24, 12);
/// let res = run_monte_carlo(&xo, &cfg)?;
/// assert_eq!(res.num_trials, 12);
/// assert_eq!(res.response_db.median.len(), freqs.len());
/// assert!(!res.uses_acoustic_spl);
/// assert!(!res.sensitivity_ranking.is_empty());
/// // Envelope ordering and determinism.
/// assert!(res.response_db.min.iter().zip(&res.response_db.max).all(|(a, b)| a <= b));
/// assert_eq!(run_monte_carlo(&xo, &cfg)?, res);
/// let bad = MonteCarloConfig::from_eseries(freqs, ESeries::E24, 0);
/// assert!(run_monte_carlo(&xo, &bad).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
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
    // Validates the tolerance values again.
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

    // Deterministic one-at-a-time sensitivity ranking at ±tol.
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

        // Ordering invariants across all frequency points.
        for i in 0..r_e6_a.freqs_hz.len() {
            assert!(r_e6_a.response_db.min[i] <= r_e6_a.response_db.p05[i]);
            assert!(r_e6_a.response_db.p05[i] <= r_e6_a.response_db.median[i]);
            assert!(r_e6_a.response_db.median[i] <= r_e6_a.response_db.p95[i]);
            assert!(r_e6_a.response_db.p95[i] <= r_e6_a.response_db.max[i]);
        }
        // Ranking is sorted in descending order.
        for pair in r_e6_a.sensitivity_ranking.windows(2) {
            assert!(pair[0].max_response_dev_db >= pair[1].max_response_dev_db);
        }
    }
}
