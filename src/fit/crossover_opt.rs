//! Nachoptimierung realer Mehrwege-Weichen mit `chifit` (Levenberg-Marquardt).
//!
//! Die freien Bauteile (`L`, `C`, `R`) werden als $\theta_k = \ln x_k$ optimiert. Das Zielmodell ist
//! ein gekoppelter Multi-Channel-WLS-Fit mit den Kanälen
//!
//! * `Sum`: Pegel der polaritätsrichtigen Gesamtsumme → Zielpegel (typ. $0\,\text{dB}$),
//! * `Way`: Pegel eines Zweigs → ideale Ziel-Kurve (optional),
//! * `ImpedanceFloor`: glatter Strafterm $\max(0, Z_{\min} - |Z_{\text{in,total}}|)$ → $0$,
//! * `Prior`: schwache Regularisierung $\theta_k \to \ln x_{k,0}$ (hält Werte nahe am Startentwurf).
//!
//! Typischer Praxis-Workflow: Spulen auf E12 quantisieren und einfrieren, danach nur Kondensatoren
//! und Widerstände nachtunen ([`ParamSelector::CAPACITORS_AND_RESISTORS`]).

use chifit::nalgebra::SVector;
use chifit::FitModel;

use crate::error::{FilterError, FilterResult};
use crate::fit::run_weighted_lm;
use crate::lc::PassiveComponent;
use crate::sim::{ComponentKind, MultiWayCrossover};

/// Ein freier Optimierungsparameter: Hauptwert eines benannten Bauteils in einem Weichenzweig.
#[derive(Debug, Clone, PartialEq)]
pub struct CrossoverParam {
    /// Index des Weichenzweigs in `MultiWayCrossover::ways`.
    pub way: usize,
    /// Bauteil-Label innerhalb des Zweigs (z. B. `"S1_C"`).
    pub label: String,
    /// Bauteilart (`L` → Henry, `C` → Farad, `R` → Ohm).
    pub kind: ComponentKind,
}

/// Auswahl, welche Bauteilarten zur Optimierung freigegeben werden.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParamSelector {
    /// Induktivitäten freigeben.
    pub inductors: bool,
    /// Kapazitäten freigeben.
    pub capacitors: bool,
    /// Widerstände (L-Pad, Zobel) freigeben.
    pub resistors: bool,
}

impl ParamSelector {
    /// Alle Spulen und Kondensatoren.
    pub const REACTIVE: Self = Self {
        inductors: true,
        capacitors: true,
        resistors: false,
    };
    /// Nur Kondensatoren und Widerstände (Spulen eingefroren, z. B. auf E12-Werte).
    pub const CAPACITORS_AND_RESISTORS: Self = Self {
        inductors: false,
        capacitors: true,
        resistors: true,
    };
    /// Alle Bauteile.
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

/// Listet alle durch `selector` freigegebenen Bauteile der Weiche in Topologie-Reihenfolge auf.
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

fn read_value(xo: &MultiWayCrossover, p: &CrossoverParam) -> FilterResult<f64> {
    let way = xo.ways.get(p.way).ok_or(FilterError::WayIndexOutOfBounds {
        index: p.way,
        num_ways: xo.ways.len(),
    })?;
    let mut found = None;
    for stage in &way.filter.stages {
        stage.branch.for_each_component(&mut |comp| {
            if found.is_none() && comp.label() == p.label {
                found = Some(component_value(comp));
            }
        });
    }
    found.ok_or_else(|| FilterError::ComponentNotFound(p.label.clone()))
}

fn write_values(
    xo: &mut MultiWayCrossover,
    params: &[CrossoverParam],
    values: impl Iterator<Item = f64>,
) -> FilterResult<()> {
    for (p, v) in params.iter().zip(values) {
        let num_ways = xo.ways.len();
        let way = xo
            .ways
            .get_mut(p.way)
            .ok_or(FilterError::WayIndexOutOfBounds {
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

/// Datenpunkt (Messkanal) des Weichen-Fits; die Zahl bezeichnet den Index im Fit-Frequenzraster.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CrossoverFitChannel {
    /// Pegel der Gesamtsumme bei `freqs_hz[idx]`.
    Sum(usize),
    /// Pegel des Zweigs `way` bei `freqs_hz[idx]`.
    Way(usize, usize),
    /// Impedanz-Strafterm bei `freqs_hz[idx]`.
    ImpedanceFloor(usize),
    /// Regularisierung des freien Parameters `k` zum Startwert.
    Prior(usize),
}

struct CrossoverFitModel {
    template: MultiWayCrossover,
    params: Vec<CrossoverParam>,
    freqs_hz: Vec<f64>,
    z_freqs_hz: Vec<f64>,
    z_min_ohm: f64,
}

impl<const N: usize> FitModel<CrossoverFitChannel, N> for CrossoverFitModel {
    fn eval(&self, x: &CrossoverFitChannel, p: &SVector<f64, N>) -> f64 {
        let (idx, grid) = match *x {
            CrossoverFitChannel::Prior(k) => return p[k],
            CrossoverFitChannel::Sum(i) | CrossoverFitChannel::Way(_, i) => (i, &self.freqs_hz),
            CrossoverFitChannel::ImpedanceFloor(i) => (i, &self.z_freqs_hz),
        };
        let Some(&f) = grid.get(idx) else {
            return f64::NAN;
        };
        let mut xo = self.template.clone();
        if write_values(&mut xo, &self.params, p.iter().map(|t| t.exp())).is_err() {
            return f64::NAN;
        }
        let Ok(snap) = xo.solve_ac_hz(f) else {
            return f64::NAN;
        };
        match *x {
            CrossoverFitChannel::Sum(_) => snap.h_sum_db.max(-100.0),
            CrossoverFitChannel::Way(w, _) => {
                let Some(b) = snap.branches.get(w) else {
                    return f64::NAN;
                };
                let gain = (b.v_load_rms / snap.v_amp_rms).norm();
                if gain > 0.0 {
                    (20.0 * gain.log10()).max(-100.0)
                } else {
                    -100.0
                }
            }
            CrossoverFitChannel::ImpedanceFloor(_) => (self.z_min_ohm - snap.z_total.norm()).max(0.0),
            CrossoverFitChannel::Prior(_) => f64::NAN,
        }
    }
}

/// Konfiguration der Weichen-Nachoptimierung.
#[derive(Debug, Clone, PartialEq)]
pub struct CrossoverOptConfig {
    /// Fit-Frequenzraster in $\text{Hz}$.
    pub freqs_hz: Vec<f64>,
    /// Zielpegel der Gesamtsumme in $\text{dB}$ (typ. `0.0`).
    pub sum_target_db: f64,
    /// Unsicherheit des Summenziels in $\text{dB}$ (kleiner = stärkere Gewichtung).
    pub sum_sigma_db: f64,
    /// Optionale Ziel-Pegelkurven je Zweig in $\text{dB}$ (Länge = Anzahl Zweige; Einträge je `freqs_hz.len()` Werte).
    pub way_targets_db: Vec<Option<Vec<f64>>>,
    /// Unsicherheit der Zweig-Zielkurven in $\text{dB}$.
    pub way_sigma_db: f64,
    /// Minimal zulässige Gesamtimpedanz $Z_{\min}$ in $\Omega$ (`None` = kein Impedanz-Boden).
    pub z_min_ohm: Option<f64>,
    /// Unsicherheit des Impedanz-Strafterms in $\Omega$.
    pub z_sigma_ohm: f64,
    /// Frequenzraster des Impedanz-Bodens in $\text{Hz}$ (leer = `freqs_hz`); sollte den gesamten
    /// Hörbereich abdecken, da das Impedanzminimum meist außerhalb des Fit-Bands liegt.
    pub z_freqs_hz: Vec<f64>,
    /// Regularisierung: erlaubte Log-Abweichung je Parameter (`0.7` ≈ Faktor 2); `None` = aus.
    pub prior_sigma_log: Option<f64>,
    /// Geduld des Levenberg-Marquardt-Solvers.
    pub patience: usize,
}

impl CrossoverOptConfig {
    /// Standardkonfiguration: Summe flach auf $0\,\text{dB}$ (`σ = 0,1 dB`), Regularisierung `σ = 0,7`.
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

/// Ergebnis der Weichen-Nachoptimierung.
#[derive(Debug, Clone, PartialEq)]
pub struct OptimizedCrossover {
    /// Optimierte Weiche.
    pub crossover: MultiWayCrossover,
    /// Optimierte Parameter (Reihenfolge wie in `initial_values` / `final_values`).
    pub params: Vec<CrossoverParam>,
    /// Bauteilwerte vor der Optimierung (SI-Einheiten).
    pub initial_values: Vec<f64>,
    /// Bauteilwerte nach der Optimierung (SI-Einheiten).
    pub final_values: Vec<f64>,
    /// Relative $1\sigma$-Fehler der Bauteilwerte (Sensitivität; `None`, falls Statistik singulär).
    pub rel_std_errors: Option<Vec<f64>>,
    /// Reduziertes $\chi^2_\nu$ (falls berechenbar).
    pub reduced_chi_squared: Option<f64>,
    /// `true`, falls der Solver regulär konvergiert ist.
    pub converged: bool,
    /// Anzahl der Modellauswertungen.
    pub evaluations: usize,
}

/// Optimiert die freien Bauteile `params` der Weiche `xo` gemäß `config`.
pub fn optimize_crossover(
    xo: &MultiWayCrossover,
    params: &[CrossoverParam],
    config: &CrossoverOptConfig,
) -> FilterResult<OptimizedCrossover> {
    let n = params.len();
    if n == 0 || n > 16 {
        return Err(FilterError::OptimizationFailed(format!(
            "Anzahl freier Parameter muss 1..=16 sein, erhalten: {n}"
        )));
    }
    let n_f = config.freqs_hz.len();
    if n_f == 0 || config.freqs_hz.iter().any(|f| !f.is_finite() || *f <= 0.0) {
        return Err(FilterError::SignalTooShort { len: n_f, min_len: 1 });
    }
    if !config.way_targets_db.is_empty() && config.way_targets_db.len() != xo.ways.len() {
        return Err(FilterError::BufferLengthMismatch {
            expected: xo.ways.len(),
            actual: config.way_targets_db.len(),
        });
    }
    for (name, v) in [
        ("sum_sigma_db", config.sum_sigma_db),
        ("way_sigma_db", config.way_sigma_db),
        ("z_sigma_ohm", config.z_sigma_ohm),
    ] {
        if !v.is_finite() || v <= 0.0 {
            return Err(FilterError::InvalidComponentValue { name, value: v });
        }
    }

    let initial_values = params
        .iter()
        .map(|p| read_value(xo, p))
        .collect::<FilterResult<Vec<f64>>>()?;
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
                });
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
        return Err(FilterError::InvalidAnalogFrequency(0.0));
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
            return Err(FilterError::InvalidComponentValue {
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

    let model = CrossoverFitModel {
        template: xo.clone(),
        params: params.to_vec(),
        freqs_hz: config.freqs_hz.clone(),
        z_freqs_hz: z_freqs,
        z_min_ohm: config.z_min_ohm.unwrap_or(0.0),
    };
    let out = dispatch_const_n!(n, run_weighted_lm, model, x, y, sigma, &theta0, config.patience)?;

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
            Err(FilterError::ComponentNotFound(_))
        ));
        let cfg = CrossoverOptConfig::new(vec![1_000.0]);
        assert!(optimize_crossover(&xo, &[], &cfg).is_err());
        assert!(optimize_crossover(&xo, &[bad], &cfg).is_err());
    }

    #[test]
    fn optimization_reduces_sum_ripple_and_keeps_impedance_floor() {
        let xo = sample_lossy_three_way();
        // Zobel-Glieder bleiben fest (die Treiber-Linearisierung ist Teil der Last).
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
}
