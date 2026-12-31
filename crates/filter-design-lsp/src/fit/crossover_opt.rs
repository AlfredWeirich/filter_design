//! Post-optimisation of real multi-way crossovers with `chifit` (Levenberg-Marquardt).
//!
//! The free components (`L`, `C`, `R`) are optimised as $\theta_k = \ln x_k$. The target model is
//! a coupled multi-channel WLS fit with the channels
//!
//! * `Sum`: level of the polarity-correct total sum → target level (typ. $0\,\text{dB}$),
//! * `Way`: level of a way → ideal target curve (optional),
//! * `ImpedanceFloor`: smooth penalty term $\max(0, Z_{\min} - |Z_{\text{in,total}}|)$ → $0$,
//! * `Prior`: weak regularisation $\theta_k \to \ln x_{k,0}$ (keeps values close to the initial design).
//!
//! Typical practical workflow: quantise the inductors to E12 and freeze them, then only retune the capacitors
//! and resistors ([`ParamSelector::CAPACITORS_AND_RESISTORS`]).

use std::cell::RefCell;

use chifit::nalgebra::SVector;
use chifit::FitModel;
use num_complex::Complex64;

use filter_design::fit::{DynamicFitModel, run_dynamic_weighted_lm};
use filter_design::{FilterError, mag_to_db};

use crate::error::{LspError, LspResult};
use crate::lc::{ESeries, ParallelCapPair, PassiveComponent, RealCapacitor, TwoTerminal};
use crate::sim::crossover::{eval_way_acoustic_pressure, validate_radiation_params};
use crate::sim::{ComponentKind, MultiWayCrossover};

/// A free optimisation parameter: the main value of a named component in a crossover way.
#[derive(Debug, Clone, PartialEq)]
pub struct CrossoverParam {
    /// Index of the crossover way in `MultiWayCrossover::ways`.
    pub way: usize,
    /// Component label within the way (e.g. `"S1_C"`).
    pub label: String,
    /// Component kind (`L` → henry, `C` → farad, `R` → ohm).
    pub kind: ComponentKind,
}

/// Selection of which component kinds are released for optimisation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParamSelector {
    /// Release inductors.
    pub inductors: bool,
    /// Release capacitors.
    pub capacitors: bool,
    /// Release resistors (L-pad, Zobel).
    pub resistors: bool,
}

impl ParamSelector {
    /// All inductors and capacitors.
    pub const REACTIVE: Self = Self {
        inductors: true,
        capacitors: true,
        resistors: false,
    };
    /// Capacitors and resistors only (inductors frozen, e.g. to E12 values).
    pub const CAPACITORS_AND_RESISTORS: Self = Self {
        inductors: false,
        capacitors: true,
        resistors: true,
    };
    /// All components.
    pub const ALL: Self = Self {
        inductors: true,
        capacitors: true,
        resistors: true,
    };

    fn accepts(&self, kind: ComponentKind) -> bool {
        match kind {
            ComponentKind::Inductor => self.inductors,
            ComponentKind::Capacitor => self.capacitors,
            ComponentKind::Resistor => self.resistors,
        }
    }
}

fn kind_of(comp: &PassiveComponent) -> ComponentKind {
    ComponentKind::from(comp)
}

fn component_value(comp: &PassiveComponent) -> f64 {
    match comp {
        PassiveComponent::Inductor(l) => l.henry,
        PassiveComponent::Capacitor(c) => c.farad,
        PassiveComponent::Resistor { ohm, .. } => *ohm,
    }
}

fn set_component_value(comp: &mut PassiveComponent, value: f64) {
    match comp {
        PassiveComponent::Inductor(l) => l.henry = value,
        PassiveComponent::Capacitor(c) => c.farad = value,
        PassiveComponent::Resistor { ohm, .. } => *ohm = value,
    }
}

/// Lists all components of the crossover released by `selector`, in topology order.
///
/// # Arguments
/// * `xo` - Crossover whose components are enumerated.
/// * `selector` - Which component kinds (L, C, R) are released.
///
/// # Returns
/// One [`CrossoverParam`] per released component, in topology order (way by way).
///
/// # Examples
///
/// ```
/// # use filter_design_lsp::*;
/// # fn two_way() -> Result<MultiWayCrossover, Box<dyn std::error::Error>> {
/// #     let term = TerminationSpec::VoltageSource { load_ohm: 8.0 };
/// #     let lp = LcFilter::design(FilterFamily::LinkwitzRiley, 2, FilterBand::Lowpass { cutoff_hz: 2000.0 }, term, LcTopology::TSeriesFirst)?;
/// #     let hp = LcFilter::design(FilterFamily::LinkwitzRiley, 2, FilterBand::Highpass { cutoff_hz: 2000.0 }, term, LcTopology::TSeriesFirst)?;
/// #     Ok(MultiWayCrossover::new(2.83, 0.0, vec![
/// #         CrossoverWay::normal("Woofer", lp),
/// #         CrossoverWay::new("Tweeter", hp, Polarity::Inverted),
/// #     ])?)
/// # }
/// let xo = two_way()?;
/// let reactive = free_params(&xo, ParamSelector::REACTIVE);
/// let all = free_params(&xo, ParamSelector::ALL);
/// // A 2nd-order LR section has one L and one C per way.
/// assert_eq!(reactive.len(), 4);
/// assert!(reactive.iter().all(|p| p.kind != ComponentKind::Resistor));
/// assert!(all.len() >= reactive.len());
/// // Capacitors-only selection excludes every inductor.
/// let caps = free_params(&xo, ParamSelector { inductors: false, capacitors: true, resistors: false });
/// assert!(caps.iter().all(|p| p.kind == ComponentKind::Capacitor));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn free_params(xo: &MultiWayCrossover, selector: ParamSelector) -> Vec<CrossoverParam> {
    let mut out = Vec::new();
    for (way_idx, way) in xo.ways.iter().enumerate() {
        for stage in &way.filter.stages {
            stage.branch.for_each_component(&mut |comp| {
                let kind = kind_of(comp);
                if selector.accepts(kind) {
                    out.push(CrossoverParam {
                        way: way_idx,
                        label: comp.label().to_owned(),
                        kind,
                    });
                }
            });
        }
    }
    out
}

fn read_value(xo: &MultiWayCrossover, p: &CrossoverParam) -> LspResult<f64> {
    let way = xo.ways.get(p.way).ok_or(LspError::WayIndexOutOfBounds {
        index: p.way,
        num_ways: xo.ways.len(),
    })?;
    let mut found = None;
    let mut count = 0usize;
    for stage in &way.filter.stages {
        stage.branch.for_each_component(&mut |comp| {
            if comp.label() == p.label {
                count += 1;
                if found.is_none() {
                    found = Some(component_value(comp));
                }
            }
        });
    }
    if count > 1 {
        return Err(LspError::OptimizationFailed(format!(
            "Mehrdeutiges Bauteil-Label '{}' kommt in Zweig {} mehrfach ({count}x) vor",
            p.label, p.way
        )));
    }
    found.ok_or_else(|| LspError::ComponentNotFound(p.label.clone()))
}

fn write_values(
    xo: &mut MultiWayCrossover,
    params: &[CrossoverParam],
    values: impl Iterator<Item = f64>,
) -> LspResult<()> {
    for (p, v) in params.iter().zip(values) {
        let num_ways = xo.ways.len();
        let way = xo
            .ways
            .get_mut(p.way)
            .ok_or(LspError::WayIndexOutOfBounds {
                index: p.way,
                num_ways,
            })?;
        for stage in &mut way.filter.stages {
            stage.branch.try_for_each_component_mut(&mut |comp| {
                if comp.label() == p.label {
                    set_component_value(comp, v);
                }
                Ok(())
            })?;
        }
    }
    Ok(())
}

/// Data point (measurement channel) of the crossover fit; the number is the index into the fit frequency grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CrossoverFitChannel {
    /// Level of the total sum at `freqs_hz[idx]`.
    Sum(usize),
    /// Level of way `way` at `freqs_hz[idx]`.
    Way(usize, usize),
    /// Impedance penalty term at `freqs_hz[idx]`.
    ImpedanceFloor(usize),
    /// Regularisation of free parameter `k` towards its initial value.
    Prior(usize),
}

struct ParamSlot {
    params: Vec<f64>,
    sum_ready: Vec<bool>,
    sum_db: Vec<f64>,
    way_db: Vec<Vec<f64>>,
    z_ready: Vec<bool>,
    z_penalty: Vec<f64>,
}

impl ParamSlot {
    fn new(n_params: usize, n_f: usize, n_z: usize, num_ways: usize, has_way_targets: bool, has_z_floor: bool) -> Self {
        Self {
            params: Vec::with_capacity(n_params),
            sum_ready: vec![false; n_f],
            sum_db: vec![0.0; n_f],
            way_db: if has_way_targets {
                vec![vec![0.0; n_f]; num_ways]
            } else {
                Vec::new()
            },
            z_ready: if has_z_floor {
                vec![false; n_z]
            } else {
                Vec::new()
            },
            z_penalty: if has_z_floor {
                vec![0.0; n_z]
            } else {
                Vec::new()
            },
        }
    }

    fn reset_for(&mut self, p_slice: &[f64]) {
        self.params.clear();
        self.params.extend_from_slice(p_slice);
        self.sum_ready.fill(false);
        self.z_ready.fill(false);
    }
}

struct CrossoverEvalCache {
    xo_work: MultiWayCrossover,
    applied_params: Vec<f64>,
    applied_ok: bool,
    slots: Vec<ParamSlot>,
    next_evict: usize,
    way_ports: Vec<(Complex64, Complex64)>,
}

struct CrossoverFitModel {
    params: Vec<CrossoverParam>,
    freqs_hz: Vec<f64>,
    z_freqs_hz: Vec<f64>,
    z_min_ohm: f64,
    has_way_targets: bool,
    has_z_floor: bool,
    cache: RefCell<CrossoverEvalCache>,
}

impl CrossoverFitModel {
    /// Finds or allocates a ring-buffer slot for `p_slice` (covers the base vector + all `2*N`
    /// finite-difference columns of one LM iteration without thrashing).
    fn ensure_slot(cache: &mut CrossoverEvalCache, p_slice: &[f64]) -> usize {
        if let Some(idx) = cache
            .slots
            .iter()
            .position(|s| s.params.as_slice() == p_slice)
        {
            return idx;
        }
        let idx = cache.next_evict;
        cache.next_evict = (cache.next_evict + 1) % cache.slots.len();
        cache.slots[idx].reset_for(p_slice);
        idx
    }

    fn ensure_xo_applied(&self, cache: &mut CrossoverEvalCache, p_slice: &[f64]) -> bool {
        if cache.applied_params.as_slice() == p_slice {
            return cache.applied_ok;
        }
        cache.applied_params.clear();
        cache.applied_params.extend_from_slice(p_slice);
        cache.applied_ok =
            write_values(&mut cache.xo_work, &self.params, p_slice.iter().map(|t| t.exp()))
                .is_ok();
        cache.applied_ok
    }

    fn eval_freq_point(&self, p_slice: &[f64], freq_idx: usize) -> Option<usize> {
        let f = *self.freqs_hz.get(freq_idx)?;
        let mut cache = self.cache.borrow_mut();
        let slot_idx = Self::ensure_slot(&mut cache, p_slice);
        if cache.slots[slot_idx].sum_ready[freq_idx] {
            return Some(slot_idx);
        }
        if !self.ensure_xo_applied(&mut cache, p_slice) {
            return None;
        }

        let CrossoverEvalCache {
            xo_work,
            slots,
            way_ports,
            ..
        } = &mut *cache;
        let slot = &mut slots[slot_idx];
        let num_ways = xo_work.ways.len();
        let r_amp = xo_work.amp_output_ohm;

        let mut y_total = Complex64::new(0.0, 0.0);
        let mut short_count = 0usize;
        way_ports.clear();
        for way in &xo_work.ways {
            let (h_bus, z_in) = way.filter.eval_bus_port_hz(f);
            if z_in.norm_sqr() <= 1e-60 {
                short_count += 1;
            } else {
                y_total += Complex64::new(1.0, 0.0) / z_in;
            }
            way_ports.push((h_bus, z_in));
        }

        if short_count > 0 {
            if r_amp <= 0.0 {
                return None;
            }
            slot.sum_db[freq_idx] = -100.0;
            if self.has_way_targets {
                for row in slot.way_db.iter_mut().take(num_ways) {
                    row[freq_idx] = -100.0;
                }
            }
            slot.sum_ready[freq_idx] = true;
            return Some(slot_idx);
        }

        let bus_ratio =
            Complex64::new(1.0, 0.0) / (Complex64::new(1.0, 0.0) + y_total * r_amp);
        let mut h_sum = Complex64::new(0.0, 0.0);
        for (w, (way, &(h_bus, _))) in xo_work.ways.iter().zip(way_ports.iter()).enumerate() {
            let h_way = h_bus * bus_ratio;
            h_sum += way.polarity.sign() * h_way;
            if self.has_way_targets {
                let g = h_way.norm();
                slot.way_db[w][freq_idx] = if g > 0.0 {
                    (20.0 * g.log10()).max(-100.0)
                } else {
                    -100.0
                };
            }
        }
        let gs = h_sum.norm();
        slot.sum_db[freq_idx] = if gs > 0.0 {
            (20.0 * gs.log10()).max(-100.0)
        } else {
            -100.0
        };
        slot.sum_ready[freq_idx] = true;
        Some(slot_idx)
    }

    fn eval_z_point(&self, p_slice: &[f64], z_idx: usize) -> Option<f64> {
        if !self.has_z_floor {
            return None;
        }
        let fz = *self.z_freqs_hz.get(z_idx)?;
        let mut cache = self.cache.borrow_mut();
        let slot_idx = Self::ensure_slot(&mut cache, p_slice);
        if cache.slots[slot_idx].z_ready[z_idx] {
            return Some(cache.slots[slot_idx].z_penalty[z_idx]);
        }
        if !self.ensure_xo_applied(&mut cache, p_slice) {
            return None;
        }

        let mut y_total = Complex64::new(0.0, 0.0);
        let mut short_count = 0usize;
        for way in &cache.xo_work.ways {
            let z_in = way.filter.input_impedance_hz(fz);
            if z_in.norm_sqr() <= 1e-60 {
                short_count += 1;
            } else {
                y_total += Complex64::new(1.0, 0.0) / z_in;
            }
        }
        let z_norm = if short_count > 0 {
            0.0
        } else if y_total.norm_sqr() <= 1e-60 {
            1e30
        } else {
            (Complex64::new(1.0, 0.0) / y_total).norm()
        };
        let penalty = (self.z_min_ohm - z_norm).max(0.0);
        cache.slots[slot_idx].z_penalty[z_idx] = penalty;
        cache.slots[slot_idx].z_ready[z_idx] = true;
        Some(penalty)
    }

    fn eval_channel(&self, x: &CrossoverFitChannel, p_slice: &[f64]) -> f64 {
        match *x {
            CrossoverFitChannel::Prior(k) => p_slice.get(k).copied().unwrap_or(f64::NAN),
            CrossoverFitChannel::Sum(i) => {
                let Some(slot_idx) = self.eval_freq_point(p_slice, i) else {
                    return f64::NAN;
                };
                self.cache.borrow().slots[slot_idx].sum_db[i]
            }
            CrossoverFitChannel::Way(w, i) => {
                let Some(slot_idx) = self.eval_freq_point(p_slice, i) else {
                    return f64::NAN;
                };
                self.cache.borrow().slots[slot_idx]
                    .way_db
                    .get(w)
                    .and_then(|v| v.get(i))
                    .copied()
                    .unwrap_or(f64::NAN)
            }
            CrossoverFitChannel::ImpedanceFloor(i) => {
                self.eval_z_point(p_slice, i).unwrap_or(f64::NAN)
            }
        }
    }
}

impl<const N: usize> FitModel<CrossoverFitChannel, N> for CrossoverFitModel {
    fn eval(&self, x: &CrossoverFitChannel, p: &SVector<f64, N>) -> f64 {
        self.eval_channel(x, p.as_slice())
    }
}

impl DynamicFitModel<CrossoverFitChannel> for CrossoverFitModel {
    fn num_params(&self) -> usize {
        self.params.len()
    }

    fn eval(&self, x: &CrossoverFitChannel, params: &[f64]) -> f64 {
        self.eval_channel(x, params)
    }
}

/// Configuration of the crossover post-optimisation.
#[derive(Debug, Clone, PartialEq)]
pub struct CrossoverOptConfig {
    /// Fit frequency grid in $\text{Hz}$.
    pub freqs_hz: Vec<f64>,
    /// Target level of the total sum in $\text{dB}$ (typ. `0.0`).
    pub sum_target_db: f64,
    /// Uncertainty of the sum target in $\text{dB}$ (smaller = stronger weighting).
    pub sum_sigma_db: f64,
    /// Optional target level curves per way in $\text{dB}$ (length = number of ways; each entry has `freqs_hz.len()` values).
    pub way_targets_db: Vec<Option<Vec<f64>>>,
    /// Uncertainty of the per-way target curves in $\text{dB}$.
    pub way_sigma_db: f64,
    /// Minimum permitted total impedance $Z_{\min}$ in $\Omega$ (`None` = no impedance floor).
    pub z_min_ohm: Option<f64>,
    /// Uncertainty of the impedance penalty term in $\Omega$.
    pub z_sigma_ohm: f64,
    /// Frequency grid of the impedance floor in $\text{Hz}$ (empty = `freqs_hz`); should cover the entire
    /// audible range, since the impedance minimum usually lies outside the fit band.
    pub z_freqs_hz: Vec<f64>,
    /// Regularisation: permitted log deviation per parameter (`0.7` ≈ factor 2); `None` = off.
    pub prior_sigma_log: Option<f64>,
    /// Patience of the Levenberg-Marquardt solver.
    pub patience: usize,
}

impl CrossoverOptConfig {
    /// Default configuration: sum flat at $0\,\text{dB}$ (`σ = 0.1 dB`), regularisation `σ = 0.7`.
    ///
    /// # Arguments
    /// * `freqs_hz` - Fit frequency grid in Hz.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design_lsp::CrossoverOptConfig;
    /// let cfg = CrossoverOptConfig::new(vec![500.0, 1_000.0, 2_000.0]);
    /// assert_eq!(cfg.freqs_hz.len(), 3);
    /// assert_eq!(cfg.sum_target_db, 0.0);
    /// assert_eq!(cfg.sum_sigma_db, 0.1);
    /// assert!(cfg.z_min_ohm.is_none());
    /// assert_eq!(cfg.prior_sigma_log, Some(0.7));
    /// ```
    pub fn new(freqs_hz: Vec<f64>) -> Self {
        Self {
            freqs_hz,
            sum_target_db: 0.0,
            sum_sigma_db: 0.1,
            way_targets_db: Vec::new(),
            way_sigma_db: 0.5,
            z_min_ohm: None,
            z_sigma_ohm: 0.05,
            z_freqs_hz: Vec::new(),
            prior_sigma_log: Some(0.7),
            patience: 100,
        }
    }
}

/// Result of the crossover post-optimisation.
#[derive(Debug, Clone, PartialEq)]
pub struct OptimizedCrossover {
    /// Optimised crossover.
    pub crossover: MultiWayCrossover,
    /// Optimised parameters (order as in `initial_values` / `final_values`).
    pub params: Vec<CrossoverParam>,
    /// Component values before the optimisation (SI units).
    pub initial_values: Vec<f64>,
    /// Component values after the optimisation (SI units).
    pub final_values: Vec<f64>,
    /// Relative $1\sigma$ errors of the component values (sensitivity; `None` if the statistics are singular).
    pub rel_std_errors: Option<Vec<f64>>,
    /// Reduced $\chi^2_\nu$ (if computable).
    pub reduced_chi_squared: Option<f64>,
    /// `true` if the solver converged regularly.
    pub converged: bool,
    /// Number of model evaluations.
    pub evaluations: usize,
}

/// Optimises the free components `params` of the crossover `xo` according to `config`
/// (supports any parameter count `n >= 1`; for `n > 16` via the dynamic LM solver).
///
/// # Arguments
/// * `xo` - Starting crossover (left unchanged; the result holds a modified copy).
/// * `params` - Free parameters to tune (non-empty, no duplicates), e.g. from [`free_params`].
/// * `config` - Fit grid, targets and uncertainties.
///
/// # Returns
/// An [`OptimizedCrossover`] with the tuned crossover, initial/final values and solver statistics.
///
/// # Errors
/// [`LspError::OptimizationFailed`] for an empty or duplicate
/// parameter list or an unknown component; a [`FilterError`]
/// for an invalid grid, mismatched target lengths or non-positive sigmas.
///
/// # Examples
///
/// ```
/// # use filter_design_lsp::*;
/// # fn two_way() -> Result<MultiWayCrossover, Box<dyn std::error::Error>> {
/// #     let term = TerminationSpec::VoltageSource { load_ohm: 8.0 };
/// #     let lp = LcFilter::design(FilterFamily::LinkwitzRiley, 2, FilterBand::Lowpass { cutoff_hz: 2000.0 }, term, LcTopology::TSeriesFirst)?;
/// #     let hp = LcFilter::design(FilterFamily::LinkwitzRiley, 2, FilterBand::Highpass { cutoff_hz: 2000.0 }, term, LcTopology::TSeriesFirst)?;
/// #     Ok(MultiWayCrossover::new(2.83, 0.0, vec![
/// #         CrossoverWay::normal("Woofer", lp),
/// #         CrossoverWay::new("Tweeter", hp, Polarity::Inverted),
/// #     ])?)
/// # }
/// use filter_design_lsp::sim::log_freq_grid;
/// let xo = two_way()?;
/// let params = free_params(&xo, ParamSelector::REACTIVE);
/// let mut cfg = CrossoverOptConfig::new(log_freq_grid(800.0, 5_000.0, 10)?);
/// cfg.patience = 20;
/// let opt = optimize_crossover(&xo, &params, &cfg)?;
/// assert_eq!(opt.final_values.len(), params.len());
/// assert_eq!(opt.initial_values.len(), params.len());
/// assert!(opt.final_values.iter().all(|v| v.is_finite() && *v > 0.0));
/// assert!(opt.evaluations > 0);
/// assert_eq!(opt.crossover.ways.len(), 2);
///
/// // An empty parameter list is rejected.
/// assert!(optimize_crossover(&xo, &[], &cfg).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn optimize_crossover(
    xo: &MultiWayCrossover,
    params: &[CrossoverParam],
    config: &CrossoverOptConfig,
) -> LspResult<OptimizedCrossover> {
    let n = params.len();
    if n == 0 {
        return Err(LspError::OptimizationFailed(
            "Anzahl freier Parameter muss mindestens 1 sein".into(),
        ));
    }
    let n_f = config.freqs_hz.len();
    if n_f == 0 || config.freqs_hz.iter().any(|f| !f.is_finite() || *f <= 0.0) {
        return Err(FilterError::SignalTooShort { len: n_f, min_len: 1 }.into());
    }
    if !config.way_targets_db.is_empty() && config.way_targets_db.len() != xo.ways.len() {
        return Err(FilterError::BufferLengthMismatch {
            expected: xo.ways.len(),
            actual: config.way_targets_db.len(),
        }
        .into());
    }
    for (name, v) in [
        ("sum_sigma_db", config.sum_sigma_db),
        ("way_sigma_db", config.way_sigma_db),
        ("z_sigma_ohm", config.z_sigma_ohm),
    ] {
        if !v.is_finite() || v <= 0.0 {
            return Err(LspError::InvalidComponentValue { name, value: v });
        }
    }

    // Check uniqueness of the given parameter list (no duplicate (way, label) pairs).
    for (idx, p) in params.iter().enumerate() {
        if params[..idx]
            .iter()
            .any(|prev| prev.way == p.way && prev.label == p.label)
        {
            return Err(LspError::OptimizationFailed(format!(
                "Doppelter Optimierungsparameter '{}' in Zweig {}",
                p.label, p.way
            )));
        }
    }

    let initial_values = params
        .iter()
        .map(|p| read_value(xo, p))
        .collect::<LspResult<Vec<f64>>>()?;
    let theta0: Vec<f64> = initial_values.iter().map(|v| v.ln()).collect();

    let mut x = Vec::new();
    let mut y = Vec::new();
    let mut sigma = Vec::new();
    for i in 0..n_f {
        x.push(CrossoverFitChannel::Sum(i));
        y.push(config.sum_target_db);
        sigma.push(config.sum_sigma_db);
    }
    for (w, target) in config.way_targets_db.iter().enumerate() {
        if let Some(t) = target {
            if t.len() != n_f {
                return Err(FilterError::BufferLengthMismatch {
                    expected: n_f,
                    actual: t.len(),
                }
                .into());
            }
            for (i, &db) in t.iter().enumerate() {
                x.push(CrossoverFitChannel::Way(w, i));
                y.push(db);
                sigma.push(config.way_sigma_db);
            }
        }
    }
    let z_freqs: Vec<f64> = if config.z_freqs_hz.is_empty() {
        config.freqs_hz.clone()
    } else {
        config.z_freqs_hz.clone()
    };
    if z_freqs.iter().any(|f| !f.is_finite() || *f <= 0.0) {
        return Err(FilterError::InvalidAnalogFrequency(0.0).into());
    }
    if config.z_min_ohm.is_some() {
        for i in 0..z_freqs.len() {
            x.push(CrossoverFitChannel::ImpedanceFloor(i));
            y.push(0.0);
            sigma.push(config.z_sigma_ohm);
        }
    }
    if let Some(s) = config.prior_sigma_log {
        if !s.is_finite() || s <= 0.0 {
            return Err(LspError::InvalidComponentValue {
                name: "prior_sigma_log",
                value: s,
            });
        }
        for (k, t0) in theta0.iter().enumerate() {
            x.push(CrossoverFitChannel::Prior(k));
            y.push(*t0);
            sigma.push(s);
        }
    }

    let has_way_targets = config.way_targets_db.iter().any(Option::is_some);
    let has_z_floor = config.z_min_ohm.is_some();
    let num_ways = xo.ways.len();
    let z_len = z_freqs.len();
    let num_slots = 2 * n + 4;
    let slots = (0..num_slots)
        .map(|_| ParamSlot::new(n, n_f, z_len, num_ways, has_way_targets, has_z_floor))
        .collect();
    let model = CrossoverFitModel {
        params: params.to_vec(),
        freqs_hz: config.freqs_hz.clone(),
        z_freqs_hz: z_freqs,
        z_min_ohm: config.z_min_ohm.unwrap_or(0.0),
        has_way_targets,
        has_z_floor,
        cache: RefCell::new(CrossoverEvalCache {
            xo_work: xo.clone(),
            applied_params: Vec::with_capacity(n),
            applied_ok: false,
            slots,
            next_evict: 0,
            way_ports: Vec::with_capacity(num_ways),
        }),
    };
    let out = if n <= 16 {
        filter_design::dispatch_weighted_lm!(n, model, x, y, sigma, &theta0, config.patience)?
    } else {
        run_dynamic_weighted_lm(model, x, y, sigma, &theta0, config.patience)?
    };

    let final_values: Vec<f64> = out.params.iter().map(|t| t.exp()).collect();
    let mut optimized = xo.clone();
    write_values(&mut optimized, params, final_values.iter().copied())?;

    Ok(OptimizedCrossover {
        crossover: optimized,
        params: params.to_vec(),
        initial_values,
        final_values,
        rel_std_errors: out.std_errors,
        reduced_chi_squared: out.reduced_chi_squared,
        converged: out.converged,
        evaluations: out.evaluations,
    })
}

/// Data point (measurement channel) of the acoustic crossover optimisation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AcousticFitChannel {
    OnAxisSum(usize),
    WaySpl(usize, usize),
    OffAxisPower(usize),
    ImpedanceFloor(usize),
    LossCeiling(usize),
    Prior(usize),
}

/// Configuration for the acoustic crossover optimisation towards target sound-pressure curves,
/// off-axis energy response, impedance floor and thermal loss limit.
#[derive(Debug, Clone, PartialEq)]
pub struct CrossoverAcousticOptConfig {
    /// Fit frequency grid in $\text{Hz}$.
    pub freqs_hz: Vec<f64>,
    /// Measurement distance in metres (`> 0.05`, typ. `1.0`).
    pub distance_m: f64,
    /// Vertical on-axis reference angle in degrees (typ. `0.0`).
    pub on_axis_angle_deg: f64,
    /// Target on-axis sound pressure level in $\text{dB SPL}$ (length = `freqs_hz.len()`).
    pub on_axis_target_spl_db: Vec<f64>,
    /// Uncertainty of the on-axis target in $\text{dB}$.
    pub on_axis_sigma_db: f64,
    /// Optional acoustic target curves per way in $\text{dB SPL}$.
    pub way_targets_spl_db: Vec<Option<Vec<f64>>>,
    /// Uncertainty of the per-way target curves in $\text{dB}$.
    pub way_sigma_db: f64,
    /// Vertical radiation angles in degrees for the energetic off-axis average.
    pub off_axis_angles_deg: Vec<f64>,
    /// Optional target curve for the energetic off-axis energy response in $\text{dB SPL}$.
    pub off_axis_target_spl_db: Option<Vec<f64>>,
    /// Uncertainty of the off-axis energy target in $\text{dB}$.
    pub off_axis_sigma_db: f64,
    /// Minimum permitted total impedance $Z_{\min}$ in $\Omega$.
    pub z_min_ohm: Option<f64>,
    /// Uncertainty of the impedance penalty term in $\Omega$.
    pub z_sigma_ohm: f64,
    /// Frequency grid for the impedance floor (empty = `freqs_hz`).
    pub z_freqs_hz: Vec<f64>,
    /// Maximum permitted total active power loss in the crossover components per frequency in $\text{W}$.
    pub max_crossover_loss_watts: Option<f64>,
    /// Uncertainty of the loss-power penalty term in $\text{W}$.
    pub loss_sigma_watts: f64,
    /// Weak regularisation $\sigma$ in log-parameter space (`None` = off).
    pub prior_sigma_log: Option<f64>,
    /// Patience of the Levenberg-Marquardt solver.
    pub patience: usize,
}

impl CrossoverAcousticOptConfig {
    /// Default configuration with a flat acoustic on-axis target `target_spl_db`.
    ///
    /// # Arguments
    /// * `freqs_hz` - Fit frequency grid in Hz.
    /// * `target_spl_db` - Flat on-axis target in dB SPL (replicated per grid point).
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design_lsp::CrossoverAcousticOptConfig;
    /// let cfg = CrossoverAcousticOptConfig::flat_spl(vec![500.0, 1_000.0, 2_000.0], 85.0);
    /// assert_eq!(cfg.on_axis_target_spl_db, vec![85.0; 3]);
    /// assert_eq!(cfg.distance_m, 1.0);
    /// assert!(cfg.off_axis_target_spl_db.is_none());
    /// assert!(cfg.max_crossover_loss_watts.is_none());
    /// ```
    pub fn flat_spl(freqs_hz: Vec<f64>, target_spl_db: f64) -> Self {
        let len = freqs_hz.len();
        Self {
            freqs_hz,
            distance_m: 1.0,
            on_axis_angle_deg: 0.0,
            on_axis_target_spl_db: vec![target_spl_db; len],
            on_axis_sigma_db: 0.15,
            way_targets_spl_db: Vec::new(),
            way_sigma_db: 0.5,
            off_axis_angles_deg: Vec::new(),
            off_axis_target_spl_db: None,
            off_axis_sigma_db: 0.4,
            z_min_ohm: None,
            z_sigma_ohm: 0.05,
            z_freqs_hz: Vec::new(),
            max_crossover_loss_watts: None,
            loss_sigma_watts: 0.25,
            prior_sigma_log: Some(0.7),
            patience: 100,
        }
    }
}

struct AcousticSlot {
    params: Vec<f64>,
    freq_ready: Vec<bool>,
    on_axis_spl: Vec<f64>,
    way_spl: Vec<Vec<f64>>,
    off_axis_spl: Vec<f64>,
    loss_penalty: Vec<f64>,
    z_ready: Vec<bool>,
    z_penalty: Vec<f64>,
}

impl AcousticSlot {
    #[allow(clippy::too_many_arguments)]
    fn new(
        n_params: usize,
        n_f: usize,
        n_z: usize,
        num_ways: usize,
        has_way_targets: bool,
        has_off_axis: bool,
        has_z_floor: bool,
        has_loss_ceiling: bool,
    ) -> Self {
        Self {
            params: Vec::with_capacity(n_params),
            freq_ready: vec![false; n_f],
            on_axis_spl: vec![0.0; n_f],
            way_spl: if has_way_targets {
                vec![vec![0.0; n_f]; num_ways]
            } else {
                Vec::new()
            },
            off_axis_spl: if has_off_axis {
                vec![0.0; n_f]
            } else {
                Vec::new()
            },
            loss_penalty: if has_loss_ceiling {
                vec![0.0; n_f]
            } else {
                Vec::new()
            },
            z_ready: if has_z_floor {
                vec![false; n_z]
            } else {
                Vec::new()
            },
            z_penalty: if has_z_floor {
                vec![0.0; n_z]
            } else {
                Vec::new()
            },
        }
    }

    fn reset_for(&mut self, p_slice: &[f64]) {
        self.params.clear();
        self.params.extend_from_slice(p_slice);
        self.freq_ready.fill(false);
        self.z_ready.fill(false);
    }
}

struct AcousticCache {
    xo_work: MultiWayCrossover,
    applied_params: Vec<f64>,
    applied_ok: bool,
    slots: Vec<AcousticSlot>,
    next_evict: usize,
}

struct AcousticFitModel {
    params: Vec<CrossoverParam>,
    freqs_hz: Vec<f64>,
    z_freqs_hz: Vec<f64>,
    distance_m: f64,
    on_axis_angle_deg: f64,
    off_axis_angles_deg: Vec<f64>,
    z_min_ohm: f64,
    max_crossover_loss_watts: f64,
    has_way_targets: bool,
    has_off_axis: bool,
    has_z_floor: bool,
    has_loss_ceiling: bool,
    cache: RefCell<AcousticCache>,
}

impl AcousticFitModel {
    fn ensure_slot(cache: &mut AcousticCache, p_slice: &[f64]) -> usize {
        if let Some(idx) = cache
            .slots
            .iter()
            .position(|s| s.params.as_slice() == p_slice)
        {
            return idx;
        }
        let idx = cache.next_evict;
        cache.next_evict = (cache.next_evict + 1) % cache.slots.len();
        cache.slots[idx].reset_for(p_slice);
        idx
    }

    fn ensure_xo_applied(&self, cache: &mut AcousticCache, p_slice: &[f64]) -> bool {
        if cache.applied_params.as_slice() == p_slice {
            return cache.applied_ok;
        }
        cache.applied_params.clear();
        cache.applied_params.extend_from_slice(p_slice);
        cache.applied_ok =
            write_values(&mut cache.xo_work, &self.params, p_slice.iter().map(|t| t.exp()))
                .is_ok();
        cache.applied_ok
    }

    fn eval_freq_point(&self, p_slice: &[f64], freq_idx: usize) -> Option<usize> {
        let f = *self.freqs_hz.get(freq_idx)?;
        let mut cache = self.cache.borrow_mut();
        let slot_idx = Self::ensure_slot(&mut cache, p_slice);
        if cache.slots[slot_idx].freq_ready[freq_idx] {
            return Some(slot_idx);
        }
        if !self.ensure_xo_applied(&mut cache, p_slice) {
            return None;
        }

        let AcousticCache { xo_work, slots, .. } = &mut *cache;
        let slot = &mut slots[slot_idx];

        let (v_loads, p_loss) = if self.has_loss_ceiling {
            let snap = xo_work.solve_ac_hz(f).ok()?;
            let vl: Vec<Complex64> = snap.branches.iter().map(|b| b.v_load_rms).collect();
            (vl, snap.p_crossover_loss_watts)
        } else {
            let r_amp = xo_work.amp_output_ohm;
            let mut y_total = Complex64::new(0.0, 0.0);
            let mut short_count = 0usize;
            let mut h_buses = Vec::with_capacity(xo_work.ways.len());
            for way in &xo_work.ways {
                let (h_bus, z_in) = way.filter.eval_bus_port_hz(f);
                if z_in.norm_sqr() <= 1e-60 {
                    short_count += 1;
                } else {
                    y_total += Complex64::new(1.0, 0.0) / z_in;
                }
                h_buses.push(h_bus);
            }
            if short_count > 0 && r_amp <= 0.0 {
                return None;
            }
            let v_bus = if short_count > 0 {
                Complex64::new(0.0, 0.0)
            } else {
                Complex64::new(xo_work.amp_voltage_rms, 0.0)
                    / (Complex64::new(1.0, 0.0) + y_total * r_amp)
            };
            let vl: Vec<Complex64> = h_buses.into_iter().map(|h| h * v_bus).collect();
            (vl, 0.0)
        };

        let mut p_on = Complex64::new(0.0, 0.0);
        for (w, (way, &v_load)) in xo_work.ways.iter().zip(&v_loads).enumerate() {
            let ac = way.acoustics.as_ref()?;
            let pw = eval_way_acoustic_pressure(
                way.polarity,
                ac,
                v_load,
                f,
                self.on_axis_angle_deg,
                self.distance_m,
            )
            .ok()?;
            p_on += pw;
            if self.has_way_targets {
                slot.way_spl[w][freq_idx] = mag_to_db(pw.norm()).max(-100.0);
            }
        }
        slot.on_axis_spl[freq_idx] = mag_to_db(p_on.norm()).max(-100.0);

        if self.has_off_axis && !self.off_axis_angles_deg.is_empty() {
            let mut p_sq_sum = 0.0_f64;
            for &ang in &self.off_axis_angles_deg {
                let mut p_ang = Complex64::new(0.0, 0.0);
                for (way, &v_load) in xo_work.ways.iter().zip(&v_loads) {
                    let ac = way.acoustics.as_ref()?;
                    p_ang += eval_way_acoustic_pressure(
                        way.polarity,
                        ac,
                        v_load,
                        f,
                        ang,
                        self.distance_m,
                    )
                    .ok()?;
                }
                p_sq_sum += p_ang.norm_sqr();
            }
            let p_rms = (p_sq_sum / (self.off_axis_angles_deg.len() as f64)).sqrt();
            slot.off_axis_spl[freq_idx] = mag_to_db(p_rms).max(-100.0);
        }

        if self.has_loss_ceiling {
            slot.loss_penalty[freq_idx] = (p_loss - self.max_crossover_loss_watts).max(0.0);
        }

        slot.freq_ready[freq_idx] = true;
        Some(slot_idx)
    }

    fn eval_z_point(&self, p_slice: &[f64], z_idx: usize) -> Option<f64> {
        if !self.has_z_floor {
            return None;
        }
        let fz = *self.z_freqs_hz.get(z_idx)?;
        let mut cache = self.cache.borrow_mut();
        let slot_idx = Self::ensure_slot(&mut cache, p_slice);
        if cache.slots[slot_idx].z_ready[z_idx] {
            return Some(cache.slots[slot_idx].z_penalty[z_idx]);
        }
        if !self.ensure_xo_applied(&mut cache, p_slice) {
            return None;
        }
        let mut y_total = Complex64::new(0.0, 0.0);
        let mut short_count = 0usize;
        for way in &cache.xo_work.ways {
            let z_in = way.filter.input_impedance_hz(fz);
            if z_in.norm_sqr() <= 1e-60 {
                short_count += 1;
            } else {
                y_total += Complex64::new(1.0, 0.0) / z_in;
            }
        }
        let z_norm = if short_count > 0 {
            0.0
        } else if y_total.norm_sqr() <= 1e-60 {
            1e30
        } else {
            (Complex64::new(1.0, 0.0) / y_total).norm()
        };
        let penalty = (self.z_min_ohm - z_norm).max(0.0);
        cache.slots[slot_idx].z_penalty[z_idx] = penalty;
        cache.slots[slot_idx].z_ready[z_idx] = true;
        Some(penalty)
    }
}

impl DynamicFitModel<AcousticFitChannel> for AcousticFitModel {
    fn num_params(&self) -> usize {
        self.params.len()
    }

    fn eval(&self, x: &AcousticFitChannel, params: &[f64]) -> f64 {
        match *x {
            AcousticFitChannel::Prior(k) => params.get(k).copied().unwrap_or(f64::NAN),
            AcousticFitChannel::OnAxisSum(i) => {
                let Some(slot_idx) = self.eval_freq_point(params, i) else {
                    return f64::NAN;
                };
                self.cache.borrow().slots[slot_idx].on_axis_spl[i]
            }
            AcousticFitChannel::WaySpl(w, i) => {
                let Some(slot_idx) = self.eval_freq_point(params, i) else {
                    return f64::NAN;
                };
                self.cache.borrow().slots[slot_idx]
                    .way_spl
                    .get(w)
                    .and_then(|v| v.get(i))
                    .copied()
                    .unwrap_or(f64::NAN)
            }
            AcousticFitChannel::OffAxisPower(i) => {
                let Some(slot_idx) = self.eval_freq_point(params, i) else {
                    return f64::NAN;
                };
                self.cache.borrow().slots[slot_idx].off_axis_spl[i]
            }
            AcousticFitChannel::LossCeiling(i) => {
                let Some(slot_idx) = self.eval_freq_point(params, i) else {
                    return f64::NAN;
                };
                self.cache.borrow().slots[slot_idx].loss_penalty[i]
            }
            AcousticFitChannel::ImpedanceFloor(i) => {
                self.eval_z_point(params, i).unwrap_or(f64::NAN)
            }
        }
    }
}

/// Optimises a multi-way crossover towards acoustic target curves (per-way targets, on-axis sum,
/// vertical off-axis energy response, $Z_{\min}$ floor and maximum power loss).
///
/// # Arguments
/// * `xo` - Starting crossover; every way needs `acoustics` set.
/// * `params` - Free parameters (non-empty, no duplicates).
/// * `config` - Acoustic targets, off-axis settings, impedance floor and loss limit.
///
/// # Returns
/// An [`OptimizedCrossover`] (same structure as for [`optimize_crossover`]).
///
/// # Errors
/// [`LspError::OptimizationFailed`] for empty/duplicate parameters;
/// [`LspError::InvalidComponentValue`] for non-positive sigmas;
/// a [`FilterError`] for an invalid grid or length mismatch
/// of `on_axis_target_spl_db`.
///
/// # Examples
///
/// ```
/// # use filter_design_lsp::*;
/// # fn two_way() -> Result<MultiWayCrossover, Box<dyn std::error::Error>> {
/// #     let term = TerminationSpec::VoltageSource { load_ohm: 8.0 };
/// #     let lp = LcFilter::design(FilterFamily::LinkwitzRiley, 2, FilterBand::Lowpass { cutoff_hz: 2000.0 }, term, LcTopology::TSeriesFirst)?;
/// #     let hp = LcFilter::design(FilterFamily::LinkwitzRiley, 2, FilterBand::Highpass { cutoff_hz: 2000.0 }, term, LcTopology::TSeriesFirst)?;
/// #     Ok(MultiWayCrossover::new(2.83, 0.0, vec![
/// #         CrossoverWay::normal("Woofer", lp),
/// #         CrossoverWay::new("Tweeter", hp, Polarity::Inverted),
/// #     ])?)
/// # }
/// # fn with_acoustics(mut xo: MultiWayCrossover) -> Result<MultiWayCrossover, Box<dyn std::error::Error>> {
/// #     for way in &mut xo.ways {
/// #         way.acoustics = Some(filter_design_lsp::sim::DriverAcoustics::ideal_flat(88.0, 0.0)?);
/// #     }
/// #     Ok(xo)
/// # }
/// use filter_design_lsp::sim::log_freq_grid;
/// let xo = with_acoustics(two_way()?)?;
/// let params = free_params(&xo, ParamSelector::REACTIVE);
/// let mut cfg = CrossoverAcousticOptConfig::flat_spl(log_freq_grid(800.0, 5_000.0, 8)?, 85.0);
/// cfg.patience = 15;
/// let opt = optimize_crossover_acoustic(&xo, &params, &cfg)?;
/// assert_eq!(opt.final_values.len(), params.len());
/// assert!(opt.final_values.iter().all(|v| v.is_finite() && *v > 0.0));
///
/// // Mismatched target length is an error.
/// cfg.on_axis_target_spl_db.pop();
/// assert!(optimize_crossover_acoustic(&xo, &params, &cfg).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn optimize_crossover_acoustic(
    xo: &MultiWayCrossover,
    params: &[CrossoverParam],
    config: &CrossoverAcousticOptConfig,
) -> LspResult<OptimizedCrossover> {
    let n = params.len();
    if n == 0 {
        return Err(LspError::OptimizationFailed(
            "Anzahl freier Parameter muss mindestens 1 sein".into(),
        ));
    }
    let n_f = config.freqs_hz.len();
    if n_f == 0 || config.freqs_hz.iter().any(|f| !f.is_finite() || *f <= 0.0) {
        return Err(FilterError::SignalTooShort { len: n_f, min_len: 1 }.into());
    }
    if config.on_axis_target_spl_db.len() != n_f {
        return Err(FilterError::BufferLengthMismatch {
            expected: n_f,
            actual: config.on_axis_target_spl_db.len(),
        }
        .into());
    }
    validate_radiation_params(config.on_axis_angle_deg, config.distance_m)?;
    for way in &xo.ways {
        if way.acoustics.is_none() {
            return Err(LspError::SynthesisFailed(format!(
                "Akustische Optimierung erfordert DriverAcoustics auf allen Zweigen (fehlt bei '{}')",
                way.name
            )));
        }
    }
    if !config.way_targets_spl_db.is_empty() && config.way_targets_spl_db.len() != xo.ways.len() {
        return Err(FilterError::BufferLengthMismatch {
            expected: xo.ways.len(),
            actual: config.way_targets_spl_db.len(),
        }
        .into());
    }
    for (name, v) in [
        ("on_axis_sigma_db", config.on_axis_sigma_db),
        ("way_sigma_db", config.way_sigma_db),
        ("off_axis_sigma_db", config.off_axis_sigma_db),
        ("z_sigma_ohm", config.z_sigma_ohm),
        ("loss_sigma_watts", config.loss_sigma_watts),
    ] {
        if !v.is_finite() || v <= 0.0 {
            return Err(LspError::InvalidComponentValue { name, value: v });
        }
    }
    for (idx, p) in params.iter().enumerate() {
        if params[..idx]
            .iter()
            .any(|prev| prev.way == p.way && prev.label == p.label)
        {
            return Err(LspError::OptimizationFailed(format!(
                "Doppelter Optimierungsparameter '{}' in Zweig {}",
                p.label, p.way
            )));
        }
    }

    let initial_values = params
        .iter()
        .map(|p| read_value(xo, p))
        .collect::<LspResult<Vec<f64>>>()?;
    let theta0: Vec<f64> = initial_values.iter().map(|v| v.ln()).collect();

    let mut x = Vec::new();
    let mut y = Vec::new();
    let mut sigma = Vec::new();
    for (i, &tdb) in config.on_axis_target_spl_db.iter().enumerate() {
        x.push(AcousticFitChannel::OnAxisSum(i));
        y.push(tdb);
        sigma.push(config.on_axis_sigma_db);
    }
    for (w, target) in config.way_targets_spl_db.iter().enumerate() {
        if let Some(t) = target {
            if t.len() != n_f {
                return Err(FilterError::BufferLengthMismatch {
                    expected: n_f,
                    actual: t.len(),
                }
                .into());
            }
            for (i, &db) in t.iter().enumerate() {
                x.push(AcousticFitChannel::WaySpl(w, i));
                y.push(db);
                sigma.push(config.way_sigma_db);
            }
        }
    }
    let has_off_axis = config.off_axis_target_spl_db.is_some()
        && !config.off_axis_angles_deg.is_empty();
    if let Some(ref off_target) = config.off_axis_target_spl_db {
        if off_target.len() != n_f {
            return Err(FilterError::BufferLengthMismatch {
                expected: n_f,
                actual: off_target.len(),
            }
            .into());
        }
        for &ang in &config.off_axis_angles_deg {
            validate_radiation_params(ang, config.distance_m)?;
        }
        if !config.off_axis_angles_deg.is_empty() {
            for (i, &tdb) in off_target.iter().enumerate() {
                x.push(AcousticFitChannel::OffAxisPower(i));
                y.push(tdb);
                sigma.push(config.off_axis_sigma_db);
            }
        }
    }
    let z_freqs: Vec<f64> = if config.z_freqs_hz.is_empty() {
        config.freqs_hz.clone()
    } else {
        config.z_freqs_hz.clone()
    };
    if z_freqs.iter().any(|f| !f.is_finite() || *f <= 0.0) {
        return Err(FilterError::InvalidAnalogFrequency(0.0).into());
    }
    let has_z_floor = config.z_min_ohm.is_some();
    if has_z_floor {
        for i in 0..z_freqs.len() {
            x.push(AcousticFitChannel::ImpedanceFloor(i));
            y.push(0.0);
            sigma.push(config.z_sigma_ohm);
        }
    }
    let has_loss_ceiling = config.max_crossover_loss_watts.is_some();
    if let Some(p_max) = config.max_crossover_loss_watts {
        if !p_max.is_finite() || p_max < 0.0 {
            return Err(LspError::InvalidComponentValue {
                name: "max_crossover_loss_watts",
                value: p_max,
            });
        }
        for i in 0..n_f {
            x.push(AcousticFitChannel::LossCeiling(i));
            y.push(0.0);
            sigma.push(config.loss_sigma_watts);
        }
    }
    if let Some(s) = config.prior_sigma_log {
        if !s.is_finite() || s <= 0.0 {
            return Err(LspError::InvalidComponentValue {
                name: "prior_sigma_log",
                value: s,
            });
        }
        for (k, t0) in theta0.iter().enumerate() {
            x.push(AcousticFitChannel::Prior(k));
            y.push(*t0);
            sigma.push(s);
        }
    }

    let has_way_targets = config.way_targets_spl_db.iter().any(Option::is_some);
    let num_ways = xo.ways.len();
    let z_len = z_freqs.len();
    let num_slots = 2 * n + 4;
    let slots = (0..num_slots)
        .map(|_| {
            AcousticSlot::new(
                n,
                n_f,
                z_len,
                num_ways,
                has_way_targets,
                has_off_axis,
                has_z_floor,
                has_loss_ceiling,
            )
        })
        .collect();
    let model = AcousticFitModel {
        params: params.to_vec(),
        freqs_hz: config.freqs_hz.clone(),
        z_freqs_hz: z_freqs,
        distance_m: config.distance_m,
        on_axis_angle_deg: config.on_axis_angle_deg,
        off_axis_angles_deg: config.off_axis_angles_deg.clone(),
        z_min_ohm: config.z_min_ohm.unwrap_or(0.0),
        max_crossover_loss_watts: config.max_crossover_loss_watts.unwrap_or(f64::INFINITY),
        has_way_targets,
        has_off_axis,
        has_z_floor,
        has_loss_ceiling,
        cache: RefCell::new(AcousticCache {
            xo_work: xo.clone(),
            applied_params: Vec::with_capacity(n),
            applied_ok: false,
            slots,
            next_evict: 0,
        }),
    };

    let out = run_dynamic_weighted_lm(model, x, y, sigma, &theta0, config.patience)?;
    let final_values: Vec<f64> = out.params.iter().map(|t| t.exp()).collect();
    let mut optimized = xo.clone();
    write_values(&mut optimized, params, final_values.iter().copied())?;

    Ok(OptimizedCrossover {
        crossover: optimized,
        params: params.to_vec(),
        initial_values,
        final_values,
        rel_std_errors: out.std_errors,
        reduced_chi_squared: out.reduced_chi_squared,
        converged: out.converged,
        evaluations: out.evaluations,
    })
}

/// Configuration for the discrete E-series polishing (coordinate descent + optional $C_1 \parallel C_2$ matching).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ESeriesPolishConfig {
    /// Target preferred-value series (e.g. `ESeries::E12` or `ESeries::E24`).
    pub series: ESeries,
    /// Search radius in E-series steps for 1-D coordinate descent.
    pub search_radius: usize,
    /// Search radius for correlated two-parameter steps within the same way.
    pub pair_radius: usize,
    /// Maximum number of polishing passes.
    pub max_passes: usize,
    /// Additionally tests inductor rounding followed by continuous C/R retuning as a starting point.
    pub retune_caps_after_inductor_round: bool,
    /// Allows replacing individual capacitors by parallel E-series pairs ($C_1 \parallel C_2$).
    pub allow_parallel_capacitors: bool,
    /// Maximum capacitance ratio $C_1 / C_2$ for parallel pairs.
    pub max_parallel_cap_ratio: f64,
    /// Weight of an additional peak-to-peak ripple penalty term
    /// `(ripple_peak_weight * (max_err - min_err) / sigma)^2` (`0.0` = pure WLS).
    pub ripple_peak_weight: f64,
}

impl ESeriesPolishConfig {
    /// Default configuration for discrete E-series polishing.
    ///
    /// # Arguments
    /// * `series` - Target preferred-value series.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design_lsp::{ESeries, ESeriesPolishConfig};
    /// let cfg = ESeriesPolishConfig::new(ESeries::E12);
    /// assert_eq!(cfg.series, ESeries::E12);
    /// assert_eq!(cfg.search_radius, 2);
    /// assert!(!cfg.allow_parallel_capacitors);
    /// assert!(cfg.max_passes > 0);
    /// ```
    pub fn new(series: ESeries) -> Self {
        Self {
            series,
            search_radius: 2,
            pair_radius: 1,
            max_passes: 8,
            retune_caps_after_inductor_round: true,
            allow_parallel_capacitors: false,
            max_parallel_cap_ratio: 10.0,
            ripple_peak_weight: 3.0,
        }
    }

    /// Enables or disables parallel capacitor matching ($C_1 \parallel C_2$).
    ///
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design_lsp::{ESeries, ESeriesPolishConfig};
    /// let cfg = ESeriesPolishConfig::new(ESeries::E24).with_parallel_capacitors(true);
    /// assert!(cfg.allow_parallel_capacitors);
    /// assert!(!cfg.with_parallel_capacitors(false).allow_parallel_capacitors);
    /// ```
    pub fn with_parallel_capacitors(mut self, allow: bool) -> Self {
        self.allow_parallel_capacitors = allow;
        self
    }

    /// Sets the weight of the additional peak-to-peak ripple penalty term (`>= 0.0`).
    ///
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design_lsp::{ESeries, ESeriesPolishConfig};
    /// let cfg = ESeriesPolishConfig::new(ESeries::E12).with_ripple_peak_weight(1.5);
    /// assert_eq!(cfg.ripple_peak_weight, 1.5);
    /// // Negative weights are clamped to zero.
    /// assert_eq!(cfg.with_ripple_peak_weight(-2.0).ripple_peak_weight, 0.0);
    /// ```
    pub fn with_ripple_peak_weight(mut self, weight: f64) -> Self {
        self.ripple_peak_weight = weight.max(0.0);
        self
    }
}

/// Result of the discrete E-series polishing.
#[derive(Debug, Clone, PartialEq)]
pub struct ESeriesPolishResult {
    /// Discretely realised crossover (every optimised component is an exact E-series value).
    pub crossover: MultiWayCrossover,
    /// IEC E-series used.
    pub series: ESeries,
    /// Optimised parameter list.
    pub params: Vec<CrossoverParam>,
    /// Naively rounded starting values (SI units).
    pub naive_quantized_values: Vec<f64>,
    /// Polished component values (for a parallel pair the entry equals `C1 + C2`).
    pub polished_values: Vec<f64>,
    /// Parallel E-series capacitor pairs that were used (`(param, pair)`).
    pub parallel_cap_pairs: Vec<(CrossoverParam, ParallelCapPair)>,
    /// Objective value (sum of squared weighted residuals) of the continuous design.
    pub continuous_cost: f64,
    /// Objective value after naive quantisation.
    pub naive_quantized_cost: f64,
    /// Objective value after discrete polishing.
    pub polished_cost: f64,
    /// Total number of model evaluations performed.
    pub evaluations: usize,
    /// Number of polishing passes performed.
    pub passes: usize,
}

impl OptimizedCrossover {
    /// Polishes the continuously optimised result directly onto the given [`ESeries`].
    ///
    /// # Arguments
    /// * `series` - Target E-series.
    /// * `config` - The same configuration used for the continuous optimisation.
    ///
    /// # Errors
    /// Propagates the errors of [`polish_on_eseries_with_config`].
    ///
    /// # Examples
    ///
    /// ```
    /// # use filter_design_lsp::*;
    /// # fn two_way() -> Result<MultiWayCrossover, Box<dyn std::error::Error>> {
    /// #     let term = TerminationSpec::VoltageSource { load_ohm: 8.0 };
    /// #     let lp = LcFilter::design(FilterFamily::LinkwitzRiley, 2, FilterBand::Lowpass { cutoff_hz: 2000.0 }, term, LcTopology::TSeriesFirst)?;
    /// #     let hp = LcFilter::design(FilterFamily::LinkwitzRiley, 2, FilterBand::Highpass { cutoff_hz: 2000.0 }, term, LcTopology::TSeriesFirst)?;
    /// #     Ok(MultiWayCrossover::new(2.83, 0.0, vec![
    /// #         CrossoverWay::normal("Woofer", lp),
    /// #         CrossoverWay::new("Tweeter", hp, Polarity::Inverted),
    /// #     ])?)
    /// # }
    /// use filter_design_lsp::sim::log_freq_grid;
    /// let xo = two_way()?;
    /// let params = free_params(&xo, ParamSelector::CAPACITORS_AND_RESISTORS);
    /// let mut cfg = CrossoverOptConfig::new(log_freq_grid(800.0, 5_000.0, 8)?);
    /// cfg.patience = 15;
    /// let opt = optimize_crossover(&xo, &params, &cfg)?;
    /// let res = opt.polish_on_eseries(ESeries::E12, &cfg)?;
    /// assert_eq!(res.series, ESeries::E12);
    /// assert_eq!(res.polished_values.len(), params.len());
    /// assert!(res.polished_cost.is_finite());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn polish_on_eseries(
        &self,
        series: ESeries,
        config: &CrossoverOptConfig,
    ) -> LspResult<ESeriesPolishResult> {
        polish_on_eseries(&self.crossover, &self.params, series, config)
    }

    /// Polishes the continuously optimised result using a detailed [`ESeriesPolishConfig`].
    ///
    /// # Arguments
    /// * `polish_config` - Search radii, pass limit and parallel-capacitor options.
    /// * `config` - The same configuration used for the continuous optimisation.
    ///
    /// # Errors
    /// Propagates the errors of [`polish_on_eseries_with_config`].
    ///
    /// # Examples
    ///
    /// ```
    /// # use filter_design_lsp::*;
    /// # fn two_way() -> Result<MultiWayCrossover, Box<dyn std::error::Error>> {
    /// #     let term = TerminationSpec::VoltageSource { load_ohm: 8.0 };
    /// #     let lp = LcFilter::design(FilterFamily::LinkwitzRiley, 2, FilterBand::Lowpass { cutoff_hz: 2000.0 }, term, LcTopology::TSeriesFirst)?;
    /// #     let hp = LcFilter::design(FilterFamily::LinkwitzRiley, 2, FilterBand::Highpass { cutoff_hz: 2000.0 }, term, LcTopology::TSeriesFirst)?;
    /// #     Ok(MultiWayCrossover::new(2.83, 0.0, vec![
    /// #         CrossoverWay::normal("Woofer", lp),
    /// #         CrossoverWay::new("Tweeter", hp, Polarity::Inverted),
    /// #     ])?)
    /// # }
    /// use filter_design_lsp::sim::log_freq_grid;
    /// let xo = two_way()?;
    /// let params = free_params(&xo, ParamSelector::CAPACITORS_AND_RESISTORS);
    /// let mut cfg = CrossoverOptConfig::new(log_freq_grid(800.0, 5_000.0, 8)?);
    /// cfg.patience = 15;
    /// let opt = optimize_crossover(&xo, &params, &cfg)?;
    /// let pc = ESeriesPolishConfig::new(ESeries::E24);
    /// let res = opt.polish_on_eseries_with(&pc, &cfg)?;
    /// assert_eq!(res.series, ESeries::E24);
    /// assert_eq!(res.naive_quantized_values.len(), params.len());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn polish_on_eseries_with(
        &self,
        polish_config: &ESeriesPolishConfig,
        config: &CrossoverOptConfig,
    ) -> LspResult<ESeriesPolishResult> {
        polish_on_eseries_with_config(&self.crossover, &self.params, polish_config, config)
    }
}

fn eval_electrical_cost(
    xo: &MultiWayCrossover,
    config: &CrossoverOptConfig,
    z_freqs: &[f64],
    theta0: &[f64],
    cur_values: &[f64],
    ripple_peak_weight: f64,
) -> f64 {
    let mut cost = 0.0_f64;
    let r_amp = xo.amp_output_ohm;
    let inv_sum_s = 1.0 / config.sum_sigma_db;
    let inv_way_s = 1.0 / config.way_sigma_db;
    let has_way = config.way_targets_db.iter().any(Option::is_some);
    let mut min_err = f64::INFINITY;
    let mut max_err = f64::NEG_INFINITY;

    for (i, &f) in config.freqs_hz.iter().enumerate() {
        let mut y_total = Complex64::new(0.0, 0.0);
        let mut short_count = 0usize;
        let mut h_buses = Vec::with_capacity(xo.ways.len());
        for way in &xo.ways {
            let (h_bus, z_in) = way.filter.eval_bus_port_hz(f);
            if z_in.norm_sqr() <= 1e-60 {
                short_count += 1;
            } else {
                y_total += Complex64::new(1.0, 0.0) / z_in;
            }
            h_buses.push(h_bus);
        }
        let (sum_db, bus_ratio) = if short_count > 0 {
            (-100.0, Complex64::new(0.0, 0.0))
        } else {
            let br = Complex64::new(1.0, 0.0) / (Complex64::new(1.0, 0.0) + y_total * r_amp);
            let mut h_sum = Complex64::new(0.0, 0.0);
            for (way, &h_bus) in xo.ways.iter().zip(&h_buses) {
                h_sum += way.polarity.sign() * (h_bus * br);
            }
            let g = h_sum.norm();
            let db = if g > 0.0 {
                (20.0 * g.log10()).max(-100.0)
            } else {
                -100.0
            };
            (db, br)
        };
        let err_db = sum_db - config.sum_target_db;
        min_err = min_err.min(err_db);
        max_err = max_err.max(err_db);
        let r = err_db * inv_sum_s;
        cost += r * r;

        if has_way {
            for (w, target) in config.way_targets_db.iter().enumerate() {
                if let Some(t) = target {
                    let g = (h_buses[w] * bus_ratio).norm();
                    let db = if g > 0.0 {
                        (20.0 * g.log10()).max(-100.0)
                    } else {
                        -100.0
                    };
                    let rw = (db - t[i]) * inv_way_s;
                    cost += rw * rw;
                }
            }
        }
    }

    if ripple_peak_weight > 0.0 && max_err > min_err {
        let rp = ripple_peak_weight * (max_err - min_err) * inv_sum_s;
        cost += rp * rp;
    }

    if let Some(z_min) = config.z_min_ohm {
        let inv_z_s = 1.0 / config.z_sigma_ohm;
        for &fz in z_freqs {
            let mut y_total = Complex64::new(0.0, 0.0);
            let mut short_count = 0usize;
            for way in &xo.ways {
                let z_in = way.filter.input_impedance_hz(fz);
                if z_in.norm_sqr() <= 1e-60 {
                    short_count += 1;
                } else {
                    y_total += Complex64::new(1.0, 0.0) / z_in;
                }
            }
            let z_norm = if short_count > 0 {
                0.0
            } else if y_total.norm_sqr() <= 1e-60 {
                1e30
            } else {
                (Complex64::new(1.0, 0.0) / y_total).norm()
            };
            let pen = (z_min - z_norm).max(0.0) * inv_z_s;
            cost += pen * pen;
        }
    }

    if let Some(ps) = config.prior_sigma_log {
        let inv_ps = 1.0 / ps;
        for (&v, &t0) in cur_values.iter().zip(theta0.iter()) {
            let rp = (v.ln() - t0) * inv_ps;
            cost += rp * rp;
        }
    }
    cost
}

fn eval_acoustic_cost(
    xo: &MultiWayCrossover,
    config: &CrossoverAcousticOptConfig,
    z_freqs: &[f64],
    theta0: &[f64],
    cur_values: &[f64],
    ripple_peak_weight: f64,
) -> f64 {
    let mut cost = 0.0_f64;
    let inv_on = 1.0 / config.on_axis_sigma_db;
    let inv_way = 1.0 / config.way_sigma_db;
    let inv_off = 1.0 / config.off_axis_sigma_db;
    let has_way = config.way_targets_spl_db.iter().any(Option::is_some);
    let has_off =
        config.off_axis_target_spl_db.is_some() && !config.off_axis_angles_deg.is_empty();
    let mut min_err = f64::INFINITY;
    let mut max_err = f64::NEG_INFINITY;

    for (i, &f) in config.freqs_hz.iter().enumerate() {
        let (v_loads, p_loss) = if config.max_crossover_loss_watts.is_some() {
            let Ok(snap) = xo.solve_ac_hz(f) else {
                return f64::INFINITY;
            };
            (
                snap.branches.iter().map(|b| b.v_load_rms).collect::<Vec<_>>(),
                snap.p_crossover_loss_watts,
            )
        } else {
            let mut y_total = Complex64::new(0.0, 0.0);
            let mut short_count = 0usize;
            let mut h_buses = Vec::with_capacity(xo.ways.len());
            for way in &xo.ways {
                let (h_bus, z_in) = way.filter.eval_bus_port_hz(f);
                if z_in.norm_sqr() <= 1e-60 {
                    short_count += 1;
                } else {
                    y_total += Complex64::new(1.0, 0.0) / z_in;
                }
                h_buses.push(h_bus);
            }
            if short_count > 0 && xo.amp_output_ohm <= 0.0 {
                return f64::INFINITY;
            }
            let v_bus = if short_count > 0 {
                Complex64::new(0.0, 0.0)
            } else {
                Complex64::new(xo.amp_voltage_rms, 0.0)
                    / (Complex64::new(1.0, 0.0) + y_total * xo.amp_output_ohm)
            };
            (h_buses.into_iter().map(|h| h * v_bus).collect(), 0.0)
        };

        let mut p_on = Complex64::new(0.0, 0.0);
        for (w, (way, &v_load)) in xo.ways.iter().zip(&v_loads).enumerate() {
            let Some(ref ac) = way.acoustics else {
                return f64::INFINITY;
            };
            let Ok(pw) = eval_way_acoustic_pressure(
                way.polarity,
                ac,
                v_load,
                f,
                config.on_axis_angle_deg,
                config.distance_m,
            ) else {
                return f64::INFINITY;
            };
            p_on += pw;
            if has_way
                && let Some(Some(t)) = config.way_targets_spl_db.get(w)
            {
                let rw = (mag_to_db(pw.norm()).max(-100.0) - t[i]) * inv_way;
                cost += rw * rw;
            }
        }
        let err_db = mag_to_db(p_on.norm()).max(-100.0) - config.on_axis_target_spl_db[i];
        min_err = min_err.min(err_db);
        max_err = max_err.max(err_db);
        let r = err_db * inv_on;
        cost += r * r;

        if has_off && let Some(ref off_t) = config.off_axis_target_spl_db {
            let mut p_sq = 0.0_f64;
            for &ang in &config.off_axis_angles_deg {
                let mut p_ang = Complex64::new(0.0, 0.0);
                for (way, &v_load) in xo.ways.iter().zip(&v_loads) {
                    let Some(ref ac) = way.acoustics else {
                        return f64::INFINITY;
                    };
                    let Ok(pw) = eval_way_acoustic_pressure(
                        way.polarity,
                        ac,
                        v_load,
                        f,
                        ang,
                        config.distance_m,
                    ) else {
                        return f64::INFINITY;
                    };
                    p_ang += pw;
                }
                p_sq += p_ang.norm_sqr();
            }
            let p_rms = (p_sq / (config.off_axis_angles_deg.len() as f64)).sqrt();
            let ro = (mag_to_db(p_rms).max(-100.0) - off_t[i]) * inv_off;
            cost += ro * ro;
        }

        if let Some(p_max) = config.max_crossover_loss_watts {
            let rl = (p_loss - p_max).max(0.0) / config.loss_sigma_watts;
            cost += rl * rl;
        }
    }

    if ripple_peak_weight > 0.0 && max_err > min_err {
        let rp = ripple_peak_weight * (max_err - min_err) * inv_on;
        cost += rp * rp;
    }

    if let Some(z_min) = config.z_min_ohm {
        let inv_z_s = 1.0 / config.z_sigma_ohm;
        for &fz in z_freqs {
            let mut y_total = Complex64::new(0.0, 0.0);
            let mut short_count = 0usize;
            for way in &xo.ways {
                let z_in = way.filter.input_impedance_hz(fz);
                if z_in.norm_sqr() <= 1e-60 {
                    short_count += 1;
                } else {
                    y_total += Complex64::new(1.0, 0.0) / z_in;
                }
            }
            let z_norm = if short_count > 0 {
                0.0
            } else if y_total.norm_sqr() <= 1e-60 {
                1e30
            } else {
                (Complex64::new(1.0, 0.0) / y_total).norm()
            };
            let pen = (z_min - z_norm).max(0.0) * inv_z_s;
            cost += pen * pen;
        }
    }

    if let Some(ps) = config.prior_sigma_log {
        let inv_ps = 1.0 / ps;
        for (&v, &t0) in cur_values.iter().zip(theta0.iter()) {
            let rp = (v.ln() - t0) * inv_ps;
            cost += rp * rp;
        }
    }
    cost
}

fn replace_capacitor_with_parallel_pair(
    branch: &mut TwoTerminal,
    target_label: &str,
    pair: ParallelCapPair,
) -> bool {
    match branch {
        TwoTerminal::Element(PassiveComponent::Capacitor(cap)) if cap.label == target_label => {
            let base = cap.label.clone();
            let total = pair.c1_farad + pair.c2_farad;
            let c1 = RealCapacitor {
                label: format!("{base}_a"),
                farad: pair.c1_farad,
                esr_ohm: cap.esr_ohm * (total / pair.c1_farad),
                tan_delta: cap.tan_delta,
                esl_henry: cap.esl_henry * (total / pair.c1_farad),
            };
            let c2 = RealCapacitor {
                label: format!("{base}_b"),
                farad: pair.c2_farad,
                esr_ohm: cap.esr_ohm * (total / pair.c2_farad),
                tan_delta: cap.tan_delta,
                esl_henry: cap.esl_henry * (total / pair.c2_farad),
            };
            *branch = TwoTerminal::Parallel(vec![
                TwoTerminal::Element(PassiveComponent::Capacitor(c1)),
                TwoTerminal::Element(PassiveComponent::Capacitor(c2)),
            ]);
            true
        }
        TwoTerminal::Element(_) => false,
        TwoTerminal::Series(children) | TwoTerminal::Parallel(children) => {
            for ch in children {
                if replace_capacitor_with_parallel_pair(ch, target_label, pair) {
                    return true;
                }
            }
            false
        }
    }
}

fn run_discrete_single_polish<F>(
    xo: &MultiWayCrossover,
    params: &[CrossoverParam],
    polish_config: &ESeriesPolishConfig,
    start_values: &[f64],
    max_passes: usize,
    cost_fn: &mut F,
) -> LspResult<(Vec<f64>, f64, MultiWayCrossover, usize, usize)>
where
    F: FnMut(&MultiWayCrossover, &[f64]) -> f64,
{
    let n = params.len();
    let series = polish_config.series;
    let mut work = xo.clone();
    let mut cur_vals = start_values.to_vec();
    write_values(&mut work, params, cur_vals.iter().copied())?;
    let mut cur_cost = cost_fn(&work, &cur_vals);
    let mut evals = 1usize;
    let mut passes = 0usize;

    let set_single = |xo_w: &mut MultiWayCrossover, p: &CrossoverParam, v: f64| {
        if let Some(way) = xo_w.ways.get_mut(p.way) {
            for st in &mut way.filter.stages {
                let _ = st.branch.try_for_each_component_mut(&mut |c| {
                    if c.label() == p.label {
                        set_component_value(c, v);
                    }
                    Ok(())
                });
            }
        }
    };

    for _ in 0..max_passes {
        passes += 1;
        let mut improved = false;

        // 1) Coordinate descent over individual parameters.
        for i in 0..n {
            let orig = cur_vals[i];
            let cands = series.neighbors(orig, polish_config.search_radius)?;
            let mut best_v = orig;
            let mut best_c = cur_cost;
            for cand in cands {
                if (cand - orig).abs() / orig.max(1e-30) < 1e-12 {
                    continue;
                }
                cur_vals[i] = cand;
                set_single(&mut work, &params[i], cand);
                let c = cost_fn(&work, &cur_vals);
                evals += 1;
                if c + 1e-9 < best_c {
                    best_c = c;
                    best_v = cand;
                }
            }
            cur_vals[i] = best_v;
            set_single(&mut work, &params[i], best_v);
            if best_c + 1e-9 < cur_cost {
                cur_cost = best_c;
                improved = true;
            }
        }

        // 2) Correlated two-parameter steps within the same or neighbouring crossover ways.
        if polish_config.pair_radius > 0 {
            for i in 0..n {
                for j in (i + 1)..n {
                    if params[i].way.abs_diff(params[j].way) > 1 {
                        continue;
                    }
                    let orig_i = cur_vals[i];
                    let orig_j = cur_vals[j];
                    let cands_i = series.neighbors(orig_i, polish_config.pair_radius)?;
                    let cands_j = series.neighbors(orig_j, polish_config.pair_radius)?;
                    let mut best = (orig_i, orig_j, cur_cost);

                    for &vi in &cands_i {
                        for &vj in &cands_j {
                            if (vi - orig_i).abs() / orig_i.max(1e-30) < 1e-12
                                && (vj - orig_j).abs() / orig_j.max(1e-30) < 1e-12
                            {
                                continue;
                            }
                            cur_vals[i] = vi;
                            cur_vals[j] = vj;
                            set_single(&mut work, &params[i], vi);
                            set_single(&mut work, &params[j], vj);
                            let c = cost_fn(&work, &cur_vals);
                            evals += 1;
                            if c + 1e-9 < best.2 {
                                best = (vi, vj, c);
                            }
                        }
                    }

                    cur_vals[i] = best.0;
                    cur_vals[j] = best.1;
                    set_single(&mut work, &params[i], best.0);
                    set_single(&mut work, &params[j], best.1);
                    if best.2 + 1e-9 < cur_cost {
                        cur_cost = best.2;
                        improved = true;
                    }
                }
            }
        }

        // 2b) If no improvement was found, run a targeted intra-way pair search with radius 2.
        if !improved && polish_config.search_radius >= 2 && n <= 24 {
            for i in 0..n {
                for j in (i + 1)..n {
                    if params[i].way != params[j].way {
                        continue;
                    }
                    let orig_i = cur_vals[i];
                    let orig_j = cur_vals[j];
                    let cands_i = series.neighbors(orig_i, 2)?;
                    let cands_j = series.neighbors(orig_j, 2)?;
                    let mut best = (orig_i, orig_j, cur_cost);

                    for &vi in &cands_i {
                        for &vj in &cands_j {
                            if (vi - orig_i).abs() / orig_i.max(1e-30) < 1e-12
                                && (vj - orig_j).abs() / orig_j.max(1e-30) < 1e-12
                            {
                                continue;
                            }
                            cur_vals[i] = vi;
                            cur_vals[j] = vj;
                            set_single(&mut work, &params[i], vi);
                            set_single(&mut work, &params[j], vj);
                            let c = cost_fn(&work, &cur_vals);
                            evals += 1;
                            if c + 1e-9 < best.2 {
                                best = (vi, vj, c);
                            }
                        }
                    }

                    cur_vals[i] = best.0;
                    cur_vals[j] = best.1;
                    set_single(&mut work, &params[i], best.0);
                    set_single(&mut work, &params[j], best.1);
                    if best.2 + 1e-9 < cur_cost {
                        cur_cost = best.2;
                        improved = true;
                    }
                }
            }
        }

        if !improved {
            break;
        }
    }

    Ok((cur_vals, cur_cost, work, evals, passes))
}

fn build_simul_parallel_candidate(
    series: ESeries,
    params: &[CrossoverParam],
    base_values: &[f64],
    cap_targets: &[f64],
    max_ratio: f64,
) -> LspResult<(Vec<f64>, Vec<Option<ParallelCapPair>>)> {
    let n = params.len();
    let mut vals = base_values.to_vec();
    let mut pairs = vec![None; n];
    for i in 0..n {
        if params[i].kind != ComponentKind::Capacitor {
            continue;
        }
        let target = cap_targets[i].max(1e-18);
        let q = series.quantize(target)?;
        let q_err = ((q - target) / target).abs();
        let pair = series.best_parallel_pair(target, max_ratio)?;
        if pair.rel_error + 1e-12 < q_err {
            vals[i] = pair.total_farad;
            pairs[i] = Some(pair);
        } else {
            vals[i] = q;
            pairs[i] = None;
        }
    }
    Ok((vals, pairs))
}

type ParallelCapPolishOutput = (
    Vec<f64>,
    f64,
    Vec<(CrossoverParam, ParallelCapPair)>,
    MultiWayCrossover,
    usize,
);

#[allow(clippy::too_many_arguments)]
fn run_parallel_cap_polish<F>(
    xo_single: &MultiWayCrossover,
    params: &[CrossoverParam],
    polish_config: &ESeriesPolishConfig,
    single_values: &[f64],
    single_cost: f64,
    cap_targets: &[f64],
    extra_warm_starts: &[(Vec<f64>, Vec<Option<ParallelCapPair>>)],
    cost_fn: &mut F,
) -> LspResult<ParallelCapPolishOutput>
where
    F: FnMut(&MultiWayCrossover, &[f64]) -> f64,
{
    let n = params.len();
    let series = polish_config.series;
    let mut work = xo_single.clone();
    let mut cur_vals = single_values.to_vec();
    let mut cur_cost = single_cost;
    let mut cur_pairs: Vec<Option<ParallelCapPair>> = vec![None; n];
    let mut evals = 0usize;

    let set_single = |xo_w: &mut MultiWayCrossover, p: &CrossoverParam, v: f64| {
        if let Some(way) = xo_w.ways.get_mut(p.way) {
            for st in &mut way.filter.stages {
                let _ = st.branch.try_for_each_component_mut(&mut |c| {
                    if c.label() == p.label {
                        set_component_value(c, v);
                    }
                    Ok(())
                });
            }
        }
    };

    // Test simultaneous warm-start candidate matching for all capacitors.
    let (simul_vals, simul_pairs) = build_simul_parallel_candidate(
        series,
        params,
        single_values,
        cap_targets,
        polish_config.max_parallel_cap_ratio,
    )?;
    for (cand_vals, cand_pairs) in std::iter::once((simul_vals, simul_pairs))
        .chain(extra_warm_starts.iter().cloned())
    {
        write_values(&mut work, params, cand_vals.iter().copied())?;
        let c = cost_fn(&work, &cand_vals);
        evals += 1;
        if c + 1e-9 < cur_cost {
            cur_cost = c;
            cur_vals = cand_vals;
            cur_pairs = cand_pairs;
        }
    }
    write_values(&mut work, params, cur_vals.iter().copied())?;

    // Prepare candidate lists per parameter (capacitors: single values + parallel pairs).
    let mut param_cands: Vec<Vec<(f64, Option<ParallelCapPair>)>> = Vec::with_capacity(n);
    for i in 0..n {
        let mut cands: Vec<(f64, Option<ParallelCapPair>)> = series
            .neighbors(cur_vals[i], polish_config.search_radius)?
            .into_iter()
            .map(|v| (v, None))
            .collect();
        if let Some(pair) = cur_pairs[i] {
            cands.push((pair.total_farad, Some(pair)));
        }
        if params[i].kind == ComponentKind::Capacitor {
            let target = cap_targets[i].max(1e-18);
            for pair in series.parallel_pair_candidates(
                target,
                12,
                polish_config.max_parallel_cap_ratio,
            )? {
                cands.push((pair.total_farad, Some(pair)));
            }
            if let Ok(local_cands) =
                series.parallel_pair_candidates(cur_vals[i], 8, polish_config.max_parallel_cap_ratio)
            {
                for pair in local_cands {
                    cands.push((pair.total_farad, Some(pair)));
                }
            }
        }
        param_cands.push(cands);
    }

    for _ in 0..3 {
        let mut improved = false;
        for i in 0..n {
            let orig_v = cur_vals[i];
            let orig_p = cur_pairs[i];
            let mut best_v = orig_v;
            let mut best_p = orig_p;
            let mut best_c = cur_cost;

            for &(cand_v, cand_pair) in &param_cands[i] {
                if (cand_v - orig_v).abs() / orig_v.max(1e-30) < 1e-12 {
                    continue;
                }
                cur_vals[i] = cand_v;
                set_single(&mut work, &params[i], cand_v);
                let c = cost_fn(&work, &cur_vals);
                evals += 1;
                let tie_prefers_single = (c - best_c).abs() <= 1e-9 && best_p.is_some() && cand_pair.is_none();
                if c + 1e-9 < best_c || tie_prefers_single {
                    best_c = c;
                    best_v = cand_v;
                    best_p = cand_pair;
                }
            }

            cur_vals[i] = best_v;
            cur_pairs[i] = best_p;
            set_single(&mut work, &params[i], best_v);
            if best_c + 1e-9 < cur_cost {
                cur_cost = best_c;
                improved = true;
            }
        }
        if !improved {
            break;
        }
    }

    let mut chosen_pairs = Vec::new();
    for (i, pair_opt) in cur_pairs.into_iter().enumerate() {
        if let Some(pair) = pair_opt {
            chosen_pairs.push((params[i].clone(), pair));
            if let Some(way) = work.ways.get_mut(params[i].way) {
                for st in &mut way.filter.stages {
                    if replace_capacitor_with_parallel_pair(&mut st.branch, &params[i].label, pair)
                    {
                        break;
                    }
                }
            }
        }
    }

    Ok((cur_vals, cur_cost, chosen_pairs, work, evals))
}

/// Polishes the parameters `params` of a crossover onto the given [`ESeries`] using default settings.
///
/// # Arguments
/// * `xo` - Crossover to quantise.
/// * `params` - Parameters to snap to the series (non-empty).
/// * `series` - Target E-series.
/// * `config` - Electrical fit configuration (grid, targets, impedance floor).
///
/// # Errors
/// [`LspError::OptimizationFailed`] if `params` is empty, plus
/// any evaluation error.
///
/// # Examples
///
/// ```
/// # use filter_design_lsp::*;
/// # fn two_way() -> Result<MultiWayCrossover, Box<dyn std::error::Error>> {
/// #     let term = TerminationSpec::VoltageSource { load_ohm: 8.0 };
/// #     let lp = LcFilter::design(FilterFamily::LinkwitzRiley, 2, FilterBand::Lowpass { cutoff_hz: 2000.0 }, term, LcTopology::TSeriesFirst)?;
/// #     let hp = LcFilter::design(FilterFamily::LinkwitzRiley, 2, FilterBand::Highpass { cutoff_hz: 2000.0 }, term, LcTopology::TSeriesFirst)?;
/// #     Ok(MultiWayCrossover::new(2.83, 0.0, vec![
/// #         CrossoverWay::normal("Woofer", lp),
/// #         CrossoverWay::new("Tweeter", hp, Polarity::Inverted),
/// #     ])?)
/// # }
/// use filter_design_lsp::sim::log_freq_grid;
/// let xo = two_way()?;
/// let params = free_params(&xo, ParamSelector::CAPACITORS_AND_RESISTORS);
/// let mut cfg = CrossoverOptConfig::new(log_freq_grid(800.0, 5_000.0, 8)?);
/// cfg.patience = 15;
/// let res = polish_on_eseries(&xo, &params, ESeries::E12, &cfg)?;
/// assert_eq!(res.polished_values.len(), params.len());
/// // Polishing never ends up worse than naive rounding.
/// assert!(res.polished_cost <= res.naive_quantized_cost + 1e-9);
/// assert!(polish_on_eseries(&xo, &[], ESeries::E12, &cfg).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn polish_on_eseries(
    xo: &MultiWayCrossover,
    params: &[CrossoverParam],
    series: ESeries,
    config: &CrossoverOptConfig,
) -> LspResult<ESeriesPolishResult> {
    polish_on_eseries_with_config(xo, params, &ESeriesPolishConfig::new(series), config)
}

/// Discretely polishes the parameters `params` of an electrical crossover optimisation onto an [`ESeries`].
///
/// # Arguments
/// * `xo` - Crossover to quantise.
/// * `params` - Parameters to snap to the series (non-empty).
/// * `polish_config` - Polishing options (series, radii, passes, parallel capacitors).
/// * `config` - Electrical fit configuration.
///
/// # Errors
/// [`LspError::OptimizationFailed`] if `params` is empty, plus
/// any evaluation error.
///
/// # Examples
///
/// ```
/// # use filter_design_lsp::*;
/// # fn two_way() -> Result<MultiWayCrossover, Box<dyn std::error::Error>> {
/// #     let term = TerminationSpec::VoltageSource { load_ohm: 8.0 };
/// #     let lp = LcFilter::design(FilterFamily::LinkwitzRiley, 2, FilterBand::Lowpass { cutoff_hz: 2000.0 }, term, LcTopology::TSeriesFirst)?;
/// #     let hp = LcFilter::design(FilterFamily::LinkwitzRiley, 2, FilterBand::Highpass { cutoff_hz: 2000.0 }, term, LcTopology::TSeriesFirst)?;
/// #     Ok(MultiWayCrossover::new(2.83, 0.0, vec![
/// #         CrossoverWay::normal("Woofer", lp),
/// #         CrossoverWay::new("Tweeter", hp, Polarity::Inverted),
/// #     ])?)
/// # }
/// use filter_design_lsp::sim::log_freq_grid;
/// let xo = two_way()?;
/// let params = free_params(&xo, ParamSelector::CAPACITORS_AND_RESISTORS);
/// let mut cfg = CrossoverOptConfig::new(log_freq_grid(800.0, 5_000.0, 8)?);
/// cfg.patience = 15;
/// let pc = ESeriesPolishConfig::new(ESeries::E12).with_ripple_peak_weight(0.0);
/// let res = polish_on_eseries_with_config(&xo, &params, &pc, &cfg)?;
/// assert_eq!(res.params.len(), params.len());
/// assert!(res.passes >= 1);
/// assert!(polish_on_eseries_with_config(&xo, &[], &pc, &cfg).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn polish_on_eseries_with_config(
    xo: &MultiWayCrossover,
    params: &[CrossoverParam],
    polish_config: &ESeriesPolishConfig,
    config: &CrossoverOptConfig,
) -> LspResult<ESeriesPolishResult> {
    if params.is_empty() {
        return Err(LspError::OptimizationFailed(
            "E-Reihen-Polishing benötigt mindestens 1 Parameter".into(),
        ));
    }
    let rpw = polish_config.ripple_peak_weight.max(0.0);
    let z_freqs: Vec<f64> = if config.z_freqs_hz.is_empty() {
        config.freqs_hz.clone()
    } else {
        config.z_freqs_hz.clone()
    };
    let continuous_values: Vec<f64> = params
        .iter()
        .map(|p| read_value(xo, p))
        .collect::<LspResult<Vec<f64>>>()?;
    let theta0: Vec<f64> = continuous_values.iter().map(|v| v.ln()).collect();
    let continuous_cost =
        eval_electrical_cost(xo, config, &z_freqs, &theta0, &continuous_values, rpw);

    let naive_quantized_values: Vec<f64> = continuous_values
        .iter()
        .map(|&v| polish_config.series.quantize(v))
        .collect::<LspResult<Vec<f64>>>()?;
    let mut naive_xo = xo.clone();
    write_values(&mut naive_xo, params, naive_quantized_values.iter().copied())?;
    let naive_quantized_cost = eval_electrical_cost(
        &naive_xo,
        config,
        &z_freqs,
        &theta0,
        &naive_quantized_values,
        rpw,
    );

    let mut start_values = naive_quantized_values.clone();
    let start_cost = naive_quantized_cost;

    let non_ind_params: Vec<CrossoverParam> = params
        .iter()
        .filter(|p| p.kind != ComponentKind::Inductor)
        .cloned()
        .collect();
    let has_ind = params.iter().any(|p| p.kind == ComponentKind::Inductor);

    // Optional alternative starting point: round inductors to the E-series and freeze them, retune C/R continuously, then round.
    let mut ind_rounded_opt: Option<(Vec<f64>, Vec<f64>)> = None;
    if polish_config.retune_caps_after_inductor_round && has_ind && !non_ind_params.is_empty() {
        let mut ind_rounded = xo.clone();
        for (p, &qv) in params.iter().zip(&naive_quantized_values) {
            if p.kind == ComponentKind::Inductor {
                write_values(&mut ind_rounded, std::slice::from_ref(p), std::iter::once(qv))?;
            }
        }
        if let Ok(retuned) = optimize_crossover(&ind_rounded, &non_ind_params, config) {
            let mut cont_vals = naive_quantized_values.clone();
            let mut alt_vals = naive_quantized_values.clone();
            for (p, &rv) in retuned.params.iter().zip(&retuned.final_values) {
                if let Some(idx) = params.iter().position(|x| x == p) {
                    cont_vals[idx] = rv;
                    alt_vals[idx] = polish_config.series.quantize(rv)?;
                }
            }
            ind_rounded_opt = Some((alt_vals.clone(), cont_vals));
            let mut alt_xo = xo.clone();
            write_values(&mut alt_xo, params, alt_vals.iter().copied())?;
            let alt_cost = eval_electrical_cost(&alt_xo, config, &z_freqs, &theta0, &alt_vals, rpw);
            if alt_cost < start_cost {
                start_values = alt_vals;
            }
        }
    }

    let mut cost_fn = |cur_xo: &MultiWayCrossover, cur_vals: &[f64]| {
        eval_electrical_cost(cur_xo, config, &z_freqs, &theta0, cur_vals, rpw)
    };

    let (mut best_vals, mut best_cost, mut best_xo, mut evaluations, mut passes) =
        run_discrete_single_polish(
            xo,
            params,
            polish_config,
            &start_values,
            polish_config.max_passes,
            &mut cost_fn,
        )?;

    // Two-stage inductor freezing + continuous C/R retuning after the first discrete pass.
    if polish_config.retune_caps_after_inductor_round
        && has_ind
        && !non_ind_params.is_empty()
        && let Ok(retuned) = optimize_crossover(&best_xo, &non_ind_params, config)
    {
        let mut stage2_vals = best_vals.clone();
        for (p, &rv) in retuned.params.iter().zip(&retuned.final_values) {
            if let Some(idx) = params.iter().position(|x| x == p) {
                stage2_vals[idx] = polish_config.series.quantize(rv)?;
            }
        }
        let (s2_vals, s2_cost, s2_xo, s2_evals, s2_passes) = run_discrete_single_polish(
            xo,
            params,
            polish_config,
            &stage2_vals,
            2,
            &mut cost_fn,
        )?;
        evaluations += s2_evals;
        passes += s2_passes;
        if s2_cost + 1e-9 < best_cost {
            best_vals = s2_vals;
            best_cost = s2_cost;
            best_xo = s2_xo;
        }
    }

    let parallel_cap_pairs = if polish_config.allow_parallel_capacitors {
        let mut cap_targets = best_vals.clone();
        let cap_params: Vec<CrossoverParam> = params
            .iter()
            .filter(|p| p.kind == ComponentKind::Capacitor)
            .cloned()
            .collect();
        let has_non_cap = cap_params.len() < params.len();
        if has_non_cap && !cap_params.is_empty() {
            if let Ok(retuned_caps) = optimize_crossover(&best_xo, &cap_params, config) {
                for (p, &rv) in retuned_caps.params.iter().zip(&retuned_caps.final_values) {
                    if let Some(idx) = params.iter().position(|x| x == p) {
                        cap_targets[idx] = rv;
                    }
                }
            }
        } else {
            cap_targets = continuous_values.clone();
        }
        let mut extra_warm_starts = Vec::new();
        if has_ind
            && let Some((base_alt_vals, cont_alt_vals)) = ind_rounded_opt
        {
            extra_warm_starts.push(build_simul_parallel_candidate(
                polish_config.series,
                params,
                &base_alt_vals,
                &cont_alt_vals,
                polish_config.max_parallel_cap_ratio,
            )?);
        }
        let (p_vals, p_cost, pairs, p_xo, p_evals) = run_parallel_cap_polish(
            &best_xo,
            params,
            polish_config,
            &best_vals,
            best_cost,
            &cap_targets,
            &extra_warm_starts,
            &mut cost_fn,
        )?;
        evaluations += p_evals;
        if p_cost <= best_cost + 1e-12 && !pairs.is_empty() {
            if p_cost + 1e-9 < best_cost {
                best_vals = p_vals;
                best_cost = p_cost;
                best_xo = p_xo;
            }
            pairs
        } else if p_cost + 1e-9 < best_cost {
            best_vals = p_vals;
            best_cost = p_cost;
            best_xo = p_xo;
            Vec::new()
        } else {
            Vec::new()
        }
    } else {
        Vec::new()
    };

    Ok(ESeriesPolishResult {
        crossover: best_xo,
        series: polish_config.series,
        params: params.to_vec(),
        naive_quantized_values,
        polished_values: best_vals,
        parallel_cap_pairs,
        continuous_cost,
        naive_quantized_cost,
        polished_cost: best_cost,
        evaluations,
        passes,
    })
}

/// Discretely polishes the parameters `params` of an acoustic crossover optimisation onto an [`ESeries`].
///
/// # Arguments
/// * `xo` - Crossover to quantise; every way needs `acoustics` set.
/// * `params` - Parameters to snap to the series (non-empty).
/// * `polish_config` - Polishing options.
/// * `config` - Acoustic fit configuration.
///
/// # Errors
/// [`LspError::OptimizationFailed`] if `params` is empty, plus
/// any evaluation error.
///
/// # Examples
///
/// ```
/// # use filter_design_lsp::*;
/// # fn two_way() -> Result<MultiWayCrossover, Box<dyn std::error::Error>> {
/// #     let term = TerminationSpec::VoltageSource { load_ohm: 8.0 };
/// #     let lp = LcFilter::design(FilterFamily::LinkwitzRiley, 2, FilterBand::Lowpass { cutoff_hz: 2000.0 }, term, LcTopology::TSeriesFirst)?;
/// #     let hp = LcFilter::design(FilterFamily::LinkwitzRiley, 2, FilterBand::Highpass { cutoff_hz: 2000.0 }, term, LcTopology::TSeriesFirst)?;
/// #     Ok(MultiWayCrossover::new(2.83, 0.0, vec![
/// #         CrossoverWay::normal("Woofer", lp),
/// #         CrossoverWay::new("Tweeter", hp, Polarity::Inverted),
/// #     ])?)
/// # }
/// # fn with_acoustics(mut xo: MultiWayCrossover) -> Result<MultiWayCrossover, Box<dyn std::error::Error>> {
/// #     for way in &mut xo.ways {
/// #         way.acoustics = Some(filter_design_lsp::sim::DriverAcoustics::ideal_flat(88.0, 0.0)?);
/// #     }
/// #     Ok(xo)
/// # }
/// use filter_design_lsp::sim::log_freq_grid;
/// let xo = with_acoustics(two_way()?)?;
/// let params = free_params(&xo, ParamSelector::CAPACITORS_AND_RESISTORS);
/// let cfg = CrossoverAcousticOptConfig::flat_spl(log_freq_grid(800.0, 5_000.0, 8)?, 85.0);
/// let pc = ESeriesPolishConfig::new(ESeries::E12);
/// let res = polish_acoustic_on_eseries(&xo, &params, &pc, &cfg)?;
/// assert_eq!(res.polished_values.len(), params.len());
/// assert!(res.polished_cost <= res.naive_quantized_cost + 1e-9);
/// assert!(polish_acoustic_on_eseries(&xo, &[], &pc, &cfg).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn polish_acoustic_on_eseries(
    xo: &MultiWayCrossover,
    params: &[CrossoverParam],
    polish_config: &ESeriesPolishConfig,
    config: &CrossoverAcousticOptConfig,
) -> LspResult<ESeriesPolishResult> {
    if params.is_empty() {
        return Err(LspError::OptimizationFailed(
            "E-Reihen-Polishing benötigt mindestens 1 Parameter".into(),
        ));
    }
    let rpw = polish_config.ripple_peak_weight.max(0.0);
    let z_freqs: Vec<f64> = if config.z_freqs_hz.is_empty() {
        config.freqs_hz.clone()
    } else {
        config.z_freqs_hz.clone()
    };
    let continuous_values: Vec<f64> = params
        .iter()
        .map(|p| read_value(xo, p))
        .collect::<LspResult<Vec<f64>>>()?;
    let theta0: Vec<f64> = continuous_values.iter().map(|v| v.ln()).collect();
    let continuous_cost =
        eval_acoustic_cost(xo, config, &z_freqs, &theta0, &continuous_values, rpw);

    let naive_quantized_values: Vec<f64> = continuous_values
        .iter()
        .map(|&v| polish_config.series.quantize(v))
        .collect::<LspResult<Vec<f64>>>()?;
    let mut naive_xo = xo.clone();
    write_values(&mut naive_xo, params, naive_quantized_values.iter().copied())?;
    let naive_quantized_cost = eval_acoustic_cost(
        &naive_xo,
        config,
        &z_freqs,
        &theta0,
        &naive_quantized_values,
        rpw,
    );

    let mut start_values = naive_quantized_values.clone();
    let start_cost = naive_quantized_cost;

    let non_ind_params: Vec<CrossoverParam> = params
        .iter()
        .filter(|p| p.kind != ComponentKind::Inductor)
        .cloned()
        .collect();
    let has_ind = params.iter().any(|p| p.kind == ComponentKind::Inductor);

    let mut ind_rounded_opt: Option<(Vec<f64>, Vec<f64>)> = None;
    if polish_config.retune_caps_after_inductor_round && has_ind && !non_ind_params.is_empty() {
        let mut ind_rounded = xo.clone();
        for (p, &qv) in params.iter().zip(&naive_quantized_values) {
            if p.kind == ComponentKind::Inductor {
                write_values(&mut ind_rounded, std::slice::from_ref(p), std::iter::once(qv))?;
            }
        }
        if let Ok(retuned) = optimize_crossover_acoustic(&ind_rounded, &non_ind_params, config) {
            let mut cont_vals = naive_quantized_values.clone();
            let mut alt_vals = naive_quantized_values.clone();
            for (p, &rv) in retuned.params.iter().zip(&retuned.final_values) {
                if let Some(idx) = params.iter().position(|x| x == p) {
                    cont_vals[idx] = rv;
                    alt_vals[idx] = polish_config.series.quantize(rv)?;
                }
            }
            ind_rounded_opt = Some((alt_vals.clone(), cont_vals));
            let mut alt_xo = xo.clone();
            write_values(&mut alt_xo, params, alt_vals.iter().copied())?;
            let alt_cost = eval_acoustic_cost(&alt_xo, config, &z_freqs, &theta0, &alt_vals, rpw);
            if alt_cost < start_cost {
                start_values = alt_vals;
            }
        }
    }

    let mut cost_fn = |cur_xo: &MultiWayCrossover, cur_vals: &[f64]| {
        eval_acoustic_cost(cur_xo, config, &z_freqs, &theta0, cur_vals, rpw)
    };

    let (mut best_vals, mut best_cost, mut best_xo, mut evaluations, mut passes) =
        run_discrete_single_polish(
            xo,
            params,
            polish_config,
            &start_values,
            polish_config.max_passes,
            &mut cost_fn,
        )?;

    if polish_config.retune_caps_after_inductor_round
        && has_ind
        && !non_ind_params.is_empty()
        && let Ok(retuned) = optimize_crossover_acoustic(&best_xo, &non_ind_params, config)
    {
        let mut stage2_vals = best_vals.clone();
        for (p, &rv) in retuned.params.iter().zip(&retuned.final_values) {
            if let Some(idx) = params.iter().position(|x| x == p) {
                stage2_vals[idx] = polish_config.series.quantize(rv)?;
            }
        }
        let (s2_vals, s2_cost, s2_xo, s2_evals, s2_passes) = run_discrete_single_polish(
            xo,
            params,
            polish_config,
            &stage2_vals,
            2,
            &mut cost_fn,
        )?;
        evaluations += s2_evals;
        passes += s2_passes;
        if s2_cost + 1e-9 < best_cost {
            best_vals = s2_vals;
            best_cost = s2_cost;
            best_xo = s2_xo;
        }
    }

    let parallel_cap_pairs = if polish_config.allow_parallel_capacitors {
        let mut cap_targets = best_vals.clone();
        let cap_params: Vec<CrossoverParam> = params
            .iter()
            .filter(|p| p.kind == ComponentKind::Capacitor)
            .cloned()
            .collect();
        let has_non_cap = cap_params.len() < params.len();
        if has_non_cap && !cap_params.is_empty() {
            if let Ok(retuned_caps) = optimize_crossover_acoustic(&best_xo, &cap_params, config) {
                for (p, &rv) in retuned_caps.params.iter().zip(&retuned_caps.final_values) {
                    if let Some(idx) = params.iter().position(|x| x == p) {
                        cap_targets[idx] = rv;
                    }
                }
            }
        } else {
            cap_targets = continuous_values.clone();
        }
        let mut extra_warm_starts = Vec::new();
        if has_ind
            && let Some((base_alt_vals, cont_alt_vals)) = ind_rounded_opt
        {
            extra_warm_starts.push(build_simul_parallel_candidate(
                polish_config.series,
                params,
                &base_alt_vals,
                &cont_alt_vals,
                polish_config.max_parallel_cap_ratio,
            )?);
        }
        let (p_vals, p_cost, pairs, p_xo, p_evals) = run_parallel_cap_polish(
            &best_xo,
            params,
            polish_config,
            &best_vals,
            best_cost,
            &cap_targets,
            &extra_warm_starts,
            &mut cost_fn,
        )?;
        evaluations += p_evals;
        if p_cost <= best_cost + 1e-12 && !pairs.is_empty() {
            if p_cost + 1e-9 < best_cost {
                best_vals = p_vals;
                best_cost = p_cost;
                best_xo = p_xo;
            }
            pairs
        } else if p_cost + 1e-9 < best_cost {
            best_vals = p_vals;
            best_cost = p_cost;
            best_xo = p_xo;
            Vec::new()
        } else {
            Vec::new()
        }
    } else {
        Vec::new()
    };

    Ok(ESeriesPolishResult {
        crossover: best_xo,
        series: polish_config.series,
        params: params.to_vec(),
        naive_quantized_values,
        polished_values: best_vals,
        parallel_cap_pairs,
        continuous_cost,
        naive_quantized_cost,
        polished_cost: best_cost,
        evaluations,
        passes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fit::extrema::{min_total_impedance, sum_response_ripple};
    use crate::sim::crossover::tests::sample_lossy_three_way;
    use crate::sim::log_freq_grid;

    const F_LO: f64 = 150.0;
    const F_HI: f64 = 8_000.0;

    #[test]
    fn free_params_selector_and_roundtrip() {
        let xo = sample_lossy_three_way();
        let all = free_params(&xo, ParamSelector::ALL);
        let reactive = free_params(&xo, ParamSelector::REACTIVE);
        let cr = free_params(&xo, ParamSelector::CAPACITORS_AND_RESISTORS);
        assert!(all.len() > reactive.len() && !cr.is_empty());
        assert!(
            cr.iter()
                .all(|p| p.kind != ComponentKind::Inductor)
        );

        let vals: Vec<f64> = reactive.iter().map(|p| read_value(&xo, p).unwrap()).collect();
        let mut copy = xo.clone();
        write_values(&mut copy, &reactive, vals.iter().map(|v| v * 1.0)).unwrap();
        assert_eq!(copy, xo);

        let bad = CrossoverParam {
            way: 0,
            label: "gibt_es_nicht".into(),
            kind: ComponentKind::Inductor,
        };
        assert!(matches!(
            read_value(&xo, &bad),
            Err(LspError::ComponentNotFound(_))
        ));
        let cfg = CrossoverOptConfig::new(vec![1_000.0]);
        assert!(optimize_crossover(&xo, &[], &cfg).is_err());
        assert!(optimize_crossover(&xo, &[bad], &cfg).is_err());
    }

    #[test]
    fn optimization_reduces_sum_ripple_and_keeps_impedance_floor() {
        let xo = sample_lossy_three_way();
        // Zobel elements stay fixed (the driver linearisation is part of the load).
        let params: Vec<CrossoverParam> = free_params(&xo, ParamSelector::REACTIVE)
            .into_iter()
            .filter(|p| !p.label.starts_with("Zobel"))
            .collect();
        assert_eq!(params.len(), 16);

        let before = sum_response_ripple(&xo, F_LO, F_HI, 120).unwrap();
        let z_before = min_total_impedance(&xo, 20.0, 20_000.0, 200).unwrap();

        let mut cfg = CrossoverOptConfig::new(log_freq_grid(F_LO, F_HI, 36).unwrap());
        cfg.z_min_ohm = Some(3.0);
        cfg.z_freqs_hz = log_freq_grid(20.0, 20_000.0, 80).unwrap();
        cfg.sum_sigma_db = 0.05;
        cfg.z_sigma_ohm = 0.005;
        cfg.patience = 100;
        let opt = optimize_crossover(&xo, &params, &cfg).unwrap();

        let after = sum_response_ripple(&opt.crossover, F_LO, F_HI, 120).unwrap();
        let z_after = min_total_impedance(&opt.crossover, 20.0, 20_000.0, 200).unwrap();
        println!(
            "Ripple vorher {:.3} dB -> nachher {:.3} dB | Zmin vorher {:.3} Ω -> nachher {:.3} Ω | evals={} conv={}",
            before.ripple_db, after.ripple_db, z_before.value, z_after.value, opt.evaluations, opt.converged
        );

        assert!(before.ripple_db > 2.0, "Basis-Ripple {:.2}", before.ripple_db);
        assert!(
            after.ripple_db < 0.25,
            "Ripple nachher {:.3} dB",
            after.ripple_db
        );
        assert!(z_after.value >= 3.0 - 0.1, "Zmin = {}", z_after.value);
        assert!(opt.rel_std_errors.is_none() || opt.rel_std_errors.as_ref().unwrap().len() == 16);
    }

    #[test]
    fn optimize_crossover_supports_more_than_16_parameters() {
        let mut xo = sample_lossy_three_way();
        xo.ways[2].filter.append_lpad(2.5, 8.0).unwrap();
        let params = free_params(&xo, ParamSelector::ALL);
        assert!(params.len() > 16, "erwartet >16 Parameter, erhalten {}", params.len());

        let before = sum_response_ripple(&xo, F_LO, F_HI, 100).unwrap();
        let mut cfg = CrossoverOptConfig::new(log_freq_grid(F_LO, F_HI, 32).unwrap());
        cfg.z_min_ohm = Some(2.8);
        cfg.z_freqs_hz = log_freq_grid(20.0, 20_000.0, 60).unwrap();
        cfg.sum_sigma_db = 0.08;
        cfg.z_sigma_ohm = 0.02;
        cfg.patience = 80;

        let opt = optimize_crossover(&xo, &params, &cfg).unwrap();
        let after = sum_response_ripple(&opt.crossover, F_LO, F_HI, 100).unwrap();
        assert!(
            after.ripple_db < before.ripple_db,
            "Ripple sollte sinken: vorher {:.3} -> nachher {:.3}",
            before.ripple_db,
            after.ripple_db
        );
    }

    #[test]
    fn acoustic_optimizer_flattens_unequal_sensitivity_three_way() {
        use crate::sim::DriverAcoustics;

        let mut xo = sample_lossy_three_way();
        xo.ways[0].acoustics = Some(DriverAcoustics::ideal_flat(87.0, 0.0).unwrap().with_vertical_pos_mm(-180.0).unwrap());
        xo.ways[1].acoustics = Some(DriverAcoustics::ideal_flat(89.5, 12.0).unwrap().with_vertical_pos_mm(0.0).unwrap());
        xo.ways[2].acoustics = Some(DriverAcoustics::ideal_flat(92.0, 24.0).unwrap().with_vertical_pos_mm(110.0).unwrap());
        xo.ways[2].filter.append_lpad(5.0, 8.0).unwrap();

        let params: Vec<CrossoverParam> = free_params(&xo, ParamSelector::ALL)
            .into_iter()
            .filter(|p| !p.label.starts_with("Zobel"))
            .collect();
        assert!(params.len() > 16);

        let freqs = log_freq_grid(120.0, 10_000.0, 32).unwrap();
        let before_spl = xo.spl_sum_db(&freqs, 0.0, 1.0).unwrap();
        let before_ripple = before_spl.iter().copied().fold(f64::NEG_INFINITY, f64::max)
            - before_spl.iter().copied().fold(f64::INFINITY, f64::min);

        let mut cfg = CrossoverAcousticOptConfig::flat_spl(freqs.clone(), 87.0);
        cfg.on_axis_sigma_db = 0.1;
        cfg.off_axis_angles_deg = vec![-15.0, 0.0, 15.0];
        cfg.off_axis_target_spl_db = Some(vec![86.5; freqs.len()]);
        cfg.off_axis_sigma_db = 0.8;
        cfg.z_min_ohm = Some(2.8);
        cfg.z_freqs_hz = log_freq_grid(20.0, 20_000.0, 50).unwrap();
        cfg.max_crossover_loss_watts = Some(10.0);
        cfg.patience = 80;

        let opt = optimize_crossover_acoustic(&xo, &params, &cfg).unwrap();
        let after_spl = opt.crossover.spl_sum_db(&freqs, 0.0, 1.0).unwrap();
        let after_ripple = after_spl.iter().copied().fold(f64::NEG_INFINITY, f64::max)
            - after_spl.iter().copied().fold(f64::INFINITY, f64::min);
        assert!(
            after_ripple < before_ripple * 0.5,
            "Akustischer Ripple: vorher {before_ripple:.3} dB -> nachher {after_ripple:.3} dB"
        );
    }

    #[test]
    fn polish_on_eseries_e12_recovers_continuous_target_ripple() {
        use crate::fit::extrema::acoustic_spl_ripple;
        use crate::sim::DriverAcoustics;

        let xo = sample_lossy_three_way();
        let assert_all_e12 = |xo_check: &MultiWayCrossover, include_resistors: bool| {
            for way in &xo_check.ways {
                for st in &way.filter.stages {
                    st.branch.for_each_component(&mut |comp| {
                        if comp.label().starts_with("Zobel") {
                            return;
                        }
                        let v = match comp {
                            PassiveComponent::Inductor(l) => l.henry,
                            PassiveComponent::Capacitor(c) => c.farad,
                            PassiveComponent::Resistor { ohm, .. } => {
                                if include_resistors {
                                    *ohm
                                } else {
                                    return;
                                }
                            }
                        };
                        let q = ESeries::E12.quantize(v).unwrap();
                        assert!(
                            (v - q).abs() / q < 1e-12,
                            "Bauteil '{}' = {v:e} ist kein E12-Normwert (nächster: {q:e})",
                            comp.label()
                        );
                    });
                }
            }
        };

        let mut cfg = CrossoverOptConfig::new(log_freq_grid(F_LO, F_HI, 48).unwrap());
        cfg.z_min_ohm = Some(3.0);
        cfg.z_freqs_hz = log_freq_grid(20.0, 20_000.0, 80).unwrap();
        cfg.sum_sigma_db = 0.05;
        cfg.z_sigma_ohm = 0.015;
        cfg.patience = 100;

        // Scenario A: full 20-parameter crossover (L, C and L-pad R on strict E12).
        let params_all: Vec<CrossoverParam> = free_params(&xo, ParamSelector::ALL)
            .into_iter()
            .filter(|p| !p.label.starts_with("Zobel"))
            .collect();
        assert_eq!(params_all.len(), 20);
        let opt_all = optimize_crossover(&xo, &params_all, &cfg).unwrap();
        let cont_all = sum_response_ripple(&opt_all.crossover, F_LO, F_HI, 120).unwrap();

        let mut naive_all_xo = opt_all.crossover.clone();
        write_values(
            &mut naive_all_xo,
            &params_all,
            opt_all
                .final_values
                .iter()
                .map(|&v| ESeries::E12.quantize(v).unwrap()),
        )
        .unwrap();
        let naive_all = sum_response_ripple(&naive_all_xo, F_LO, F_HI, 120).unwrap();

        let pol_all = opt_all.polish_on_eseries(ESeries::E12, &cfg).unwrap();
        let pol_all_r = sum_response_ripple(&pol_all.crossover, F_LO, F_HI, 120).unwrap();
        let z_all = min_total_impedance(&pol_all.crossover, 20.0, 20_000.0, 120).unwrap();

        let pol_all_par = opt_all
            .polish_on_eseries_with(
                &ESeriesPolishConfig::new(ESeries::E12).with_parallel_capacitors(true),
                &cfg,
            )
            .unwrap();
        let pol_all_par_r = sum_response_ripple(&pol_all_par.crossover, F_LO, F_HI, 120).unwrap();
        let z_all_par = min_total_impedance(&pol_all_par.crossover, 20.0, 20_000.0, 120).unwrap();

        println!(
            "Szenario A (20p E12): cont={:.3} dB | naive={:.3} dB | single={:.3} dB (Zmin={:.2} Ω) | par={:.3} dB (Zmin={:.2} Ω, pairs={})",
            cont_all.ripple_db,
            naive_all.ripple_db,
            pol_all_r.ripple_db,
            z_all.value,
            pol_all_par_r.ripple_db,
            z_all_par.value,
            pol_all_par.parallel_cap_pairs.len()
        );
        assert!(cont_all.ripple_db < 0.25, "cont_all={:.3}", cont_all.ripple_db);
        assert!(pol_all.polished_cost < pol_all.naive_quantized_cost);
        assert!(pol_all_r.ripple_db < naive_all.ripple_db);
        assert!(
            pol_all_r.ripple_db < 0.68,
            "Szenario A single-E12 Ripple {:.3} dB zu groß",
            pol_all_r.ripple_db
        );
        assert!(
            pol_all_par_r.ripple_db <= pol_all_r.ripple_db,
            "Szenario A par-E12 ({:.3}) > single-E12 ({:.3})",
            pol_all_par_r.ripple_db,
            pol_all_r.ripple_db
        );
        assert!(
            pol_all_par_r.ripple_db < 0.25,
            "Szenario A par-E12 Ripple {:.3} dB zu groß",
            pol_all_par_r.ripple_db
        );
        assert!(z_all.value >= 2.85 && z_all_par.value >= 2.85);
        assert_all_e12(&pol_all.crossover, true);
        assert_all_e12(&pol_all_par.crossover, true);

        let pol_all_e24 = opt_all.polish_on_eseries(ESeries::E24, &cfg).unwrap();
        let pol_all_e24_r = sum_response_ripple(&pol_all_e24.crossover, F_LO, F_HI, 120).unwrap();
        println!(
            "Szenario A (20p E24): single={:.3} dB",
            pol_all_e24_r.ripple_db
        );
        assert!(
            pol_all_e24_r.ripple_db < 0.42,
            "Szenario A single-E24 Ripple {:.3} dB zu groß",
            pol_all_e24_r.ripple_db
        );
        for way in &pol_all_e24.crossover.ways {
            for st in &way.filter.stages {
                st.branch.for_each_component(&mut |comp| {
                    if comp.label().starts_with("Zobel") {
                        return;
                    }
                    let v = match comp {
                        PassiveComponent::Inductor(l) => l.henry,
                        PassiveComponent::Capacitor(c) => c.farad,
                        PassiveComponent::Resistor { ohm, .. } => *ohm,
                    };
                    let q = ESeries::E24.quantize(v).unwrap();
                    assert!(
                        (v - q).abs() / q < 1e-12,
                        "Bauteil '{}' = {v:e} ist kein E24-Normwert (nächster: {q:e})",
                        comp.label()
                    );
                });
            }
        }

        // Scenario B: acoustic 3-way LR4 crossover (sensitivities matched to the L-pads), 16 reactive E12 components.
        let mut xo_ac = sample_lossy_three_way();
        xo_ac.ways[0].acoustics = Some(DriverAcoustics::ideal_flat(87.0, 0.0).unwrap());
        xo_ac.ways[1].acoustics = Some(DriverAcoustics::ideal_flat(90.0, 0.0).unwrap());
        xo_ac.ways[2].acoustics = Some(DriverAcoustics::ideal_flat(91.5, 0.0).unwrap());
        let params_ac: Vec<CrossoverParam> = free_params(&xo_ac, ParamSelector::REACTIVE)
            .into_iter()
            .filter(|p| !p.label.starts_with("Zobel"))
            .collect();
        let target_spl_db =
            87.0 + 20.0 * (xo_ac.amp_voltage_rms / crate::sim::SPL_REF_VOLTAGE_RMS).log10();
        let mut ac_cfg = CrossoverAcousticOptConfig::flat_spl(
            log_freq_grid(F_LO, F_HI, 48).unwrap(),
            target_spl_db,
        );
        ac_cfg.on_axis_sigma_db = 0.05;
        ac_cfg.z_min_ohm = Some(3.0);
        ac_cfg.z_sigma_ohm = 0.015;
        ac_cfg.z_freqs_hz = log_freq_grid(20.0, 20_000.0, 80).unwrap();
        ac_cfg.patience = 100;
        let opt_ac = optimize_crossover_acoustic(&xo_ac, &params_ac, &ac_cfg).unwrap();
        let pol_ac = polish_acoustic_on_eseries(
            &opt_ac.crossover,
            &params_ac,
            &ESeriesPolishConfig::new(ESeries::E12),
            &ac_cfg,
        )
        .unwrap();
        let ac_ripple =
            acoustic_spl_ripple(&pol_ac.crossover, 0.0, 1.0, F_LO, F_HI, 120).unwrap();
        let pol_ac_par = polish_acoustic_on_eseries(
            &opt_ac.crossover,
            &params_ac,
            &ESeriesPolishConfig::new(ESeries::E12).with_parallel_capacitors(true),
            &ac_cfg,
        )
        .unwrap();
        let ac_par_ripple =
            acoustic_spl_ripple(&pol_ac_par.crossover, 0.0, 1.0, F_LO, F_HI, 120).unwrap();
        println!(
            "Szenario B (akustisch 16p E12): cost {:.1} -> {:.1} | single-SPL={:.3} dB | par-SPL={:.3} dB (pairs={})",
            pol_ac.naive_quantized_cost,
            pol_ac.polished_cost,
            ac_ripple.ripple_db,
            ac_par_ripple.ripple_db,
            pol_ac_par.parallel_cap_pairs.len()
        );
        assert!(pol_ac.polished_cost < pol_ac.naive_quantized_cost);
        assert!(
            ac_ripple.ripple_db < 0.50,
            "Szenario B single-E12 SPL-Ripple {:.3} dB zu groß",
            ac_ripple.ripple_db
        );
        assert!(
            ac_par_ripple.ripple_db <= ac_ripple.ripple_db,
            "Szenario B par-E12 ({:.3}) > single-E12 ({:.3})",
            ac_par_ripple.ripple_db,
            ac_ripple.ripple_db
        );
        assert!(
            ac_par_ripple.ripple_db < 0.45,
            "Szenario B par-E12 SPL-Ripple {:.3} dB zu groß",
            ac_par_ripple.ripple_db
        );
        assert_all_e12(&pol_ac.crossover, false);
        assert_all_e12(&pol_ac_par.crossover, false);

        // Scenario C: frozen non-E12 L-pads (-3.0 / -4.5 dB), only 16 reactive E12 components.
        let params_lc: Vec<CrossoverParam> = free_params(&xo, ParamSelector::REACTIVE)
            .into_iter()
            .filter(|p| !p.label.starts_with("Zobel"))
            .collect();
        let opt_lc = optimize_crossover(&xo, &params_lc, &cfg).unwrap();
        let mut naive_lc_xo = opt_lc.crossover.clone();
        write_values(
            &mut naive_lc_xo,
            &params_lc,
            opt_lc
                .final_values
                .iter()
                .map(|&v| ESeries::E12.quantize(v).unwrap()),
        )
        .unwrap();
        let naive_lc = sum_response_ripple(&naive_lc_xo, F_LO, F_HI, 120).unwrap();
        let pol_lc = opt_lc.polish_on_eseries(ESeries::E12, &cfg).unwrap();
        let pol_lc_r = sum_response_ripple(&pol_lc.crossover, F_LO, F_HI, 120).unwrap();
        let pol_lc_par = opt_lc
            .polish_on_eseries_with(
                &ESeriesPolishConfig::new(ESeries::E12).with_parallel_capacitors(true),
                &cfg,
            )
            .unwrap();
        let pol_lc_par_r = sum_response_ripple(&pol_lc_par.crossover, F_LO, F_HI, 120).unwrap();
        println!(
            "Szenario C (Stress 16p E12): naive={:.3} dB | single={:.3} dB | par={:.3} dB (pairs={})",
            naive_lc.ripple_db,
            pol_lc_r.ripple_db,
            pol_lc_par_r.ripple_db,
            pol_lc_par.parallel_cap_pairs.len()
        );
        assert!(pol_lc_r.ripple_db < naive_lc.ripple_db);
        assert!(
            pol_lc_par_r.ripple_db <= pol_lc_r.ripple_db,
            "Szenario C par-E12 ({:.3}) > single-E12 ({:.3})",
            pol_lc_par_r.ripple_db,
            pol_lc_r.ripple_db
        );
        assert!(
            pol_lc_par_r.ripple_db < 0.65,
            "Szenario C par-E12 Ripple {:.3} dB zu groß",
            pol_lc_par_r.ripple_db
        );
        assert_all_e12(&pol_lc.crossover, false);
        assert_all_e12(&pol_lc_par.crossover, false);
    }
}
