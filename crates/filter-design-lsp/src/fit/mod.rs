//! Nonlinear optimisation, driver identification and extremum search for passive LC filters and
//! loudspeaker crossovers (feature `fitting`). Submodules: [`extrema`], [`driver_id`], [`crossover_opt`].
//!
//! Built on [`chifit`].
//!
//! * [`extrema`]: exact 1D extremum search (grid + Brent) for $Z_{\min}$, $I_{\max}$, $P_{\text{loss},\max}$ and ripple.
//! * [`driver_id`]: multi-channel (Re/Im) impedance fit of a loudspeaker driver and Zobel tuning.
//! * [`crossover_opt`]: post-optimisation of real 3-way crossovers (E-series retuning, impedance floor).
//!
//! # Log reparametrisation
//! All component values are optimised internally as $\theta = \ln x$ ($x = e^{\theta} > 0$). This keeps
//! $R$, $L$, $C$ strictly positive and maps magnitude differences of several decades onto
//! comparable relative changes.
//!
//! # Example (Zobel tuning on a real woofer)
//!
//! ```rust
//! use filter_design_lsp::{SpeakerDriverLoad, tune_zobel};
//!
//! # fn main() -> filter_design_lsp::LspResult<()> {
//! let drv = SpeakerDriverLoad::new(6.4, 1.0e-3, None)?;
//! let zobel = tune_zobel(&drv, 500.0, 20_000.0, 60, None)?;
//! assert!(zobel.r_ohm > 0.0 && zobel.c_farad > 0.0);
//! # Ok(())
//! # }
//! ```

pub mod crossover_opt;
pub mod driver_id;
pub mod extrema;

pub(crate) use filter_design::fit::run_weighted_lm;

pub use crossover_opt::{
    CrossoverAcousticOptConfig, CrossoverFitChannel, CrossoverOptConfig, CrossoverParam,
    ESeriesPolishConfig, ESeriesPolishResult, OptimizedCrossover, ParamSelector, free_params,
    optimize_crossover, optimize_crossover_acoustic, polish_acoustic_on_eseries, polish_on_eseries,
    polish_on_eseries_with_config,
};
pub use driver_id::{
    DriverFitConfig, DriverFitResult, DriverHfFitKind, ExtendedDriverFitResult, ImpedanceChannel,
    ImpedanceMeasurement, ZobelFitResult, fit_driver_impedance, fit_driver_impedance_model,
    fit_driver_zma, guess_driver_from_measurement, guess_driver_model_from_measurement, tune_zobel,
};
pub use extrema::{
    Extremum, ResponseRipple, acoustic_spl_ripple, find_max_over_freq, find_min_over_freq,
    find_ripple_over_freq, max_amp_current, max_component_current, max_component_loss,
    min_input_impedance, min_total_impedance, passband_ripple_db, sum_response_ripple,
};
