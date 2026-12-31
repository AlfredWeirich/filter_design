//! Frequency-domain extremum search for LC filters and loudspeaker crossovers (grid scan + Brent refinement).
//!
//! Re-exports the generic search functions from `filter_design::fit::extrema` and adds convenience
//! wrappers for [`LcFilter`] and [`MultiWayCrossover`] (minimum impedance, peak currents, losses, ripple).
//!

pub use filter_design::fit::extrema::{
    Extremum, ResponseRipple, find_max_over_freq, find_min_over_freq, find_ripple_over_freq,
};

use crate::error::{LspError, LspResult};
use crate::lc::LcFilter;
use crate::sim::MultiWayCrossover;

/// Exact minimum of the input impedance magnitude $|Z_{\text{in}}(f)|$ of a single [`LcFilter`] in $\Omega$.
///
/// # Returns
/// The [`Extremum`] (frequency and $|Z|_{\min}$).
///
/// # Arguments
/// * `f_lo_hz`, `f_hi_hz` – search band in $\text{Hz}$ (`0 < f_lo_hz < f_hi_hz`).
/// * `steps` – number of grid points of the coarse scan before the Brent refinement.
///
/// # Errors
/// Returns an [`LspError`] if the band or grid is invalid, or if the response is not finite.
///
/// # Examples
///
/// ```
/// # use filter_design_lsp::*;
/// # let lp = LcFilter::design(FilterFamily::Chebyshev1 { ripple_db: 0.5 }, 3,
/// #     FilterBand::Lowpass { cutoff_hz: 1_000.0 },
/// #     TerminationSpec::DoublyTerminated { source_ohm: 50.0, load_ohm: 50.0 },
/// #     LcTopology::TSeriesFirst)?;
/// let z = min_input_impedance(&lp, 50.0, 2_000.0, 80)?;
/// assert!(z.value > 0.0 && z.value <= 50.01);
/// assert!((50.0..=2_000.0).contains(&z.freq_hz));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn min_input_impedance(
    filter: &LcFilter,
    f_lo_hz: f64,
    f_hi_hz: f64,
    steps: usize,
) -> LspResult<Extremum> {
    Ok(find_min_over_freq(
        |f| filter.input_impedance_hz(f).norm(),
        f_lo_hz,
        f_hi_hz,
        steps,
    )?)
}

/// Actual passband ripple of the voltage gain of an [`LcFilter`] in $\text{dB}$ (e.g. after E-series quantisation).
///
/// # Returns
/// The [`ResponseRipple`] with maximum, minimum and their difference.
///
/// # Arguments
/// * `f_lo_hz`, `f_hi_hz` – search band in $\text{Hz}$ (`0 < f_lo_hz < f_hi_hz`).
/// * `steps` – number of grid points of the coarse scan before the Brent refinement.
///
/// # Errors
/// Returns an [`LspError`] if the band or grid is invalid, or if the response is not finite.
///
/// # Examples
///
/// ```
/// # use filter_design_lsp::*;
/// # let lp = LcFilter::design(FilterFamily::Chebyshev1 { ripple_db: 0.5 }, 3,
/// #     FilterBand::Lowpass { cutoff_hz: 1_000.0 },
/// #     TerminationSpec::DoublyTerminated { source_ohm: 50.0, load_ohm: 50.0 },
/// #     LcTopology::TSeriesFirst)?;
/// let rip = passband_ripple_db(&lp, 50.0, 1_000.0, 80)?;
/// assert!(rip.ripple_db > 0.45 && rip.ripple_db < 0.6);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn passband_ripple_db(
    filter: &LcFilter,
    f_lo_hz: f64,
    f_hi_hz: f64,
    steps: usize,
) -> LspResult<ResponseRipple> {
    Ok(find_ripple_over_freq(
        |f| filter.voltage_gain_db_hz(f),
        f_lo_hz,
        f_hi_hz,
        steps,
    )?)
}

/// Ripple of the phase-correct electrical sum response of a multi-way crossover in $\text{dB}$.
///
/// # Returns
/// The [`ResponseRipple`] of `h_sum_db`.
///
/// # Arguments
/// * `f_lo_hz`, `f_hi_hz` – search band in $\text{Hz}$ (`0 < f_lo_hz < f_hi_hz`).
/// * `xo` – the crossover under test.
/// * `steps` – number of grid points of the coarse scan before the Brent refinement.
///
/// # Errors
/// Returns an [`LspError`] if the band or grid is invalid, or if the response is not finite.
///
/// # Examples
///
/// ```
/// # use filter_design_lsp::*;
/// # let mk = |band| LcFilter::design(FilterFamily::Butterworth, 2, band,
/// #     TerminationSpec::DoublyTerminated { source_ohm: 8.0, load_ohm: 8.0 }, LcTopology::TSeriesFirst);
/// # let lp = mk(FilterBand::Lowpass { cutoff_hz: 2_000.0 })?;
/// # let hp = mk(FilterBand::Highpass { cutoff_hz: 2_000.0 })?;
/// # let spl = |w: CrossoverWay| -> Result<CrossoverWay, Box<dyn std::error::Error>> { Ok(w.with_acoustics(DriverAcoustics::ideal_flat(88.0, 0.0)?)) };
/// # let xo = MultiWayCrossover::new(2.83, 0.05, vec![spl(CrossoverWay::normal("Woofer", lp))?, spl(CrossoverWay::normal("Tweeter", hp))?])?;
/// let rip = sum_response_ripple(&xo, 100.0, 1_000.0, 60)?;
/// assert!(rip.ripple_db >= 0.0 && rip.ripple_db.is_finite());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn sum_response_ripple(
    xo: &MultiWayCrossover,
    f_lo_hz: f64,
    f_hi_hz: f64,
    steps: usize,
) -> LspResult<ResponseRipple> {
    Ok(find_ripple_over_freq(
        |f| xo.solve_ac_hz(f).map_or(f64::NAN, |s| s.h_sum_db),
        f_lo_hz,
        f_hi_hz,
        steps,
    )?)
}

/// Ripple of the acoustic summed sound pressure level in $\text{dB SPL}$ at angle `angle_deg` and distance `distance_m`.
///
/// # Arguments
/// * `xo` – crossover whose ways all carry acoustic driver models.
/// * `angle_deg` – vertical listening angle in degrees.
/// * `distance_m` – listening distance in metres.
/// * `f_lo_hz`, `f_hi_hz`, `steps` – search band and grid size.
///
/// # Returns
/// The [`ResponseRipple`] of the summed SPL.
///
/// # Errors
/// Returns an [`LspError`] if a way lacks an acoustic model, or the band/grid is invalid.
///
/// # Examples
///
/// ```
/// # use filter_design_lsp::*;
/// # let mk = |band| LcFilter::design(FilterFamily::Butterworth, 2, band,
/// #     TerminationSpec::DoublyTerminated { source_ohm: 8.0, load_ohm: 8.0 }, LcTopology::TSeriesFirst);
/// # let lp = mk(FilterBand::Lowpass { cutoff_hz: 2_000.0 })?;
/// # let hp = mk(FilterBand::Highpass { cutoff_hz: 2_000.0 })?;
/// # let spl = |w: CrossoverWay| -> Result<CrossoverWay, Box<dyn std::error::Error>> { Ok(w.with_acoustics(DriverAcoustics::ideal_flat(88.0, 0.0)?)) };
/// # let xo = MultiWayCrossover::new(2.83, 0.05, vec![spl(CrossoverWay::normal("Woofer", lp))?, spl(CrossoverWay::normal("Tweeter", hp))?])?;
/// let rip = acoustic_spl_ripple(&xo, 0.0, 1.0, 200.0, 8_000.0, 60)?;
/// assert!(rip.ripple_db >= 0.0 && rip.ripple_db.is_finite());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn acoustic_spl_ripple(
    xo: &MultiWayCrossover,
    angle_deg: f64,
    distance_m: f64,
    f_lo_hz: f64,
    f_hi_hz: f64,
    steps: usize,
) -> LspResult<ResponseRipple> {
    // Pre-validation: every way requires an acoustic driver model.
    let _ = xo.spl_sum_db_hz(f_lo_hz, angle_deg, distance_m)?;
    Ok(find_ripple_over_freq(
        |f| xo.spl_sum_db_hz(f, angle_deg, distance_m).unwrap_or(f64::NAN),
        f_lo_hz,
        f_hi_hz,
        steps,
    )?)
}

/// Exact minimum of the total input impedance $|Z_{\text{in,total}}(f)|$ of the whole crossover in $\Omega$.
///
/// # Returns
/// The [`Extremum`] (frequency and minimum magnitude).
///
/// # Arguments
/// * `xo` – the crossover under test.
/// * `f_lo_hz`, `f_hi_hz` – search band in $\text{Hz}$ (`0 < f_lo_hz < f_hi_hz`).
/// * `steps` – number of grid points of the coarse scan before the Brent refinement.
///
/// # Errors
/// Returns an [`LspError`] if the band or grid is invalid, or if the response is not finite.
///
/// # Examples
///
/// ```
/// # use filter_design_lsp::*;
/// # let mk = |band| LcFilter::design(FilterFamily::Butterworth, 2, band,
/// #     TerminationSpec::DoublyTerminated { source_ohm: 8.0, load_ohm: 8.0 }, LcTopology::TSeriesFirst);
/// # let lp = mk(FilterBand::Lowpass { cutoff_hz: 2_000.0 })?;
/// # let hp = mk(FilterBand::Highpass { cutoff_hz: 2_000.0 })?;
/// # let spl = |w: CrossoverWay| -> Result<CrossoverWay, Box<dyn std::error::Error>> { Ok(w.with_acoustics(DriverAcoustics::ideal_flat(88.0, 0.0)?)) };
/// # let xo = MultiWayCrossover::new(2.83, 0.05, vec![spl(CrossoverWay::normal("Woofer", lp))?, spl(CrossoverWay::normal("Tweeter", hp))?])?;
/// let z = min_total_impedance(&xo, 100.0, 20_000.0, 80)?;
/// assert!(z.value > 0.0 && z.value.is_finite());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn min_total_impedance(
    xo: &MultiWayCrossover,
    f_lo_hz: f64,
    f_hi_hz: f64,
    steps: usize,
) -> LspResult<Extremum> {
    Ok(find_min_over_freq(
        |f| xo.solve_ac_hz(f).map_or(f64::NAN, |s| s.z_total.norm()),
        f_lo_hz,
        f_hi_hz,
        steps,
    )?)
}

/// Exact maximum of the total amplifier current $|I_{\text{amp,rms}}(f)|$ in $\text{A}$.
///
/// # Returns
/// The [`Extremum`] (frequency and maximum current).
///
/// # Arguments
/// * `xo` – the crossover under test.
/// * `f_lo_hz`, `f_hi_hz` – search band in $\text{Hz}$ (`0 < f_lo_hz < f_hi_hz`).
/// * `steps` – number of grid points of the coarse scan before the Brent refinement.
///
/// # Errors
/// Returns an [`LspError`] if the band or grid is invalid, or if the response is not finite.
///
/// # Examples
///
/// ```
/// # use filter_design_lsp::*;
/// # let mk = |band| LcFilter::design(FilterFamily::Butterworth, 2, band,
/// #     TerminationSpec::DoublyTerminated { source_ohm: 8.0, load_ohm: 8.0 }, LcTopology::TSeriesFirst);
/// # let lp = mk(FilterBand::Lowpass { cutoff_hz: 2_000.0 })?;
/// # let hp = mk(FilterBand::Highpass { cutoff_hz: 2_000.0 })?;
/// # let spl = |w: CrossoverWay| -> Result<CrossoverWay, Box<dyn std::error::Error>> { Ok(w.with_acoustics(DriverAcoustics::ideal_flat(88.0, 0.0)?)) };
/// # let xo = MultiWayCrossover::new(2.83, 0.05, vec![spl(CrossoverWay::normal("Woofer", lp))?, spl(CrossoverWay::normal("Tweeter", hp))?])?;
/// let i = max_amp_current(&xo, 100.0, 20_000.0, 80)?;
/// assert!(i.value > 0.0 && i.value.is_finite());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn max_amp_current(
    xo: &MultiWayCrossover,
    f_lo_hz: f64,
    f_hi_hz: f64,
    steps: usize,
) -> LspResult<Extremum> {
    Ok(find_max_over_freq(
        |f| xo.solve_ac_hz(f).map_or(f64::NAN, |s| s.i_amp_rms.norm()),
        f_lo_hz,
        f_hi_hz,
        steps,
    )?)
}

fn validate_component(xo: &MultiWayCrossover, way_idx: usize, label: &str) -> LspResult<()> {
    let way = xo
        .ways
        .get(way_idx)
        .ok_or(LspError::WayIndexOutOfBounds {
            index: way_idx,
            num_ways: xo.ways.len(),
        })?;
    if way.filter.component_labels().iter().any(|l| l == label) {
        Ok(())
    } else {
        Err(LspError::ComponentNotFound(label.to_owned()))
    }
}

/// Exaktes Strommaximum $\max_f |I_{k,\text{rms}}(f)|$ eines benannten Bauteils in $\text{A}$.
/// Exact current maximum $\max_f |I_{k,\text{rms}}(f)|$ of a named component in $\text{A}$.
///
/// # Arguments
/// * `xo` – the crossover under test.
/// * `way_idx` – index of the way in `xo.ways`.
/// * `label` – component label as listed by [`LcFilter::component_labels`].
/// * `f_lo_hz`, `f_hi_hz`, `steps` – search band and grid size.
///
/// # Errors
/// Returns [`LspError::WayIndexOutOfBounds`] or [`LspError::ComponentNotFound`] for bad selectors,
/// and an [`LspError`] if the band or grid is invalid.
///
/// # Examples
///
/// ```
/// # use filter_design_lsp::*;
/// # let mk = |band| LcFilter::design(FilterFamily::Butterworth, 2, band,
/// #     TerminationSpec::DoublyTerminated { source_ohm: 8.0, load_ohm: 8.0 }, LcTopology::TSeriesFirst);
/// # let lp = mk(FilterBand::Lowpass { cutoff_hz: 2_000.0 })?;
/// # let hp = mk(FilterBand::Highpass { cutoff_hz: 2_000.0 })?;
/// # let spl = |w: CrossoverWay| -> Result<CrossoverWay, Box<dyn std::error::Error>> { Ok(w.with_acoustics(DriverAcoustics::ideal_flat(88.0, 0.0)?)) };
/// # let xo = MultiWayCrossover::new(2.83, 0.05, vec![spl(CrossoverWay::normal("Woofer", lp))?, spl(CrossoverWay::normal("Tweeter", hp))?])?;
/// let label = xo.ways[0].filter.component_labels()[0].clone();
/// let i = max_component_current(&xo, 0, &label, 100.0, 20_000.0, 80)?;
/// assert!(i.value > 0.0);
/// assert!(matches!(
///     max_component_current(&xo, 9, &label, 100.0, 20_000.0, 80),
///     Err(LspError::WayIndexOutOfBounds { .. })
/// ));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn max_component_current(
    xo: &MultiWayCrossover,
    way_idx: usize,
    label: &str,
    f_lo_hz: f64,
    f_hi_hz: f64,
    steps: usize,
) -> LspResult<Extremum> {
    validate_component(xo, way_idx, label)?;
    Ok(find_max_over_freq(
        |f| {
            xo.solve_ac_hz(f).map_or(f64::NAN, |s| {
                s.branches[way_idx]
                    .component(label)
                    .map_or(f64::NAN, |c| c.current_rms_amp())
            })
        },
        f_lo_hz,
        f_hi_hz,
        steps,
    )?)
}

/// Exaktes Verlustleistungsmaximum $\max_f P_{\text{loss},k}(f)$ eines benannten Bauteils in $\text{W}$.
/// Exact loss-power maximum $\max_f P_{\text{loss},k}(f)$ of a named component in $\text{W}$.
///
/// # Arguments
/// * `xo` – the crossover under test.
/// * `way_idx` – index of the way in `xo.ways`.
/// * `label` – component label as listed by [`LcFilter::component_labels`].
/// * `f_lo_hz`, `f_hi_hz`, `steps` – search band and grid size.
///
/// # Errors
/// Returns [`LspError::WayIndexOutOfBounds`] or [`LspError::ComponentNotFound`] for bad selectors,
/// and an [`LspError`] if the band or grid is invalid.
///
/// # Examples
///
/// ```
/// # use filter_design_lsp::*;
/// # let mk = |band| LcFilter::design(FilterFamily::Butterworth, 2, band,
/// #     TerminationSpec::DoublyTerminated { source_ohm: 8.0, load_ohm: 8.0 }, LcTopology::TSeriesFirst);
/// # let lp = mk(FilterBand::Lowpass { cutoff_hz: 2_000.0 })?;
/// # let hp = mk(FilterBand::Highpass { cutoff_hz: 2_000.0 })?;
/// # let spl = |w: CrossoverWay| -> Result<CrossoverWay, Box<dyn std::error::Error>> { Ok(w.with_acoustics(DriverAcoustics::ideal_flat(88.0, 0.0)?)) };
/// # let xo = MultiWayCrossover::new(2.83, 0.05, vec![spl(CrossoverWay::normal("Woofer", lp))?, spl(CrossoverWay::normal("Tweeter", hp))?])?;
/// let label = xo.ways[0].filter.component_labels()[0].clone();
/// let p = max_component_loss(&xo, 0, &label, 100.0, 20_000.0, 80)?;
/// assert!(p.value >= 0.0 && p.value.is_finite());
/// assert!(matches!(
///     max_component_loss(&xo, 0, "nope", 100.0, 20_000.0, 80),
///     Err(LspError::ComponentNotFound(_))
/// ));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn max_component_loss(
    xo: &MultiWayCrossover,
    way_idx: usize,
    label: &str,
    f_lo_hz: f64,
    f_hi_hz: f64,
    steps: usize,
) -> LspResult<Extremum> {
    validate_component(xo, way_idx, label)?;
    Ok(find_max_over_freq(
        |f| {
            xo.solve_ac_hz(f).map_or(f64::NAN, |s| {
                s.branches[way_idx]
                    .component(label)
                    .map_or(f64::NAN, |c| c.real_power_watts)
            })
        },
        f_lo_hz,
        f_hi_hz,
        steps,
    )?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lc::{LcTopology, TerminationSpec};
    use crate::prototypes::FilterFamily;
    use crate::transform::FilterBand;

    #[test]
    fn min_input_impedance_and_ripple_work_on_lc_filter() {
        let lp = LcFilter::design(
            FilterFamily::Chebyshev1 { ripple_db: 0.5 },
            3,
            FilterBand::Lowpass { cutoff_hz: 1_000.0 },
            TerminationSpec::DoublyTerminated {
                source_ohm: 50.0,
                load_ohm: 50.0,
            },
            LcTopology::TSeriesFirst,
        )
        .unwrap();
        let z_min = min_input_impedance(&lp, 50.0, 2_000.0, 80).unwrap();
        assert!(z_min.value > 0.0 && z_min.value <= 50.01);
        let rip = passband_ripple_db(&lp, 50.0, 1_000.0, 80).unwrap();
        assert!(rip.ripple_db > 0.45 && rip.ripple_db < 0.6);
    }
}
