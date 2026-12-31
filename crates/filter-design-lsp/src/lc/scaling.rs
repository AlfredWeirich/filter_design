//! Frequency and impedance scaling of normalized LC prototype stages to real
//! low-pass, high-pass, band-pass and band-stop ladder networks.
//!
//! The normalized prototype ($R_{\text{ref}} = 1\,\Omega$, $\Omega_c = 1\,\text{rad/s}$) is
//! produced by [`crate::lc::synthesis`]; [`scale_normalized_ladder`] maps each element to the
//! target reference impedance and frequency band using the standard LP→LP/HP/BP/BS
//! transformations.

use core::f64::consts::TAU;

use filter_design::FilterError;

use crate::error::{LspError, LspResult};
use crate::lc::LadderStage;
use crate::lc::components::{PassiveComponent, RealCapacitor, RealInductor, TwoTerminal};
use crate::lc::synthesis::{NormBranch, NormLadderStage};
use crate::transform::{FilterBand, band_edges_to_w0_bw_rad};

/// Scales a normalized low-pass ladder ($R_{\text{ref}} = 1\,\Omega$,
/// $\Omega_c = 1\,\text{rad/s}$) to the target reference impedance `r0_ohm` and the target
/// frequency band [`FilterBand`].
///
/// Normalized inductors and capacitors are transformed as follows (with $\omega_c = 2\pi f_c$,
/// bandwidth $B$ and center $\omega_0$):
///
/// * low-pass: $L = g_L R_0 / \omega_c$, $C = g_C / (\omega_c R_0)$;
/// * high-pass: inductors become capacitors and vice versa;
/// * band-pass: each inductor becomes a series LC, each capacitor a parallel LC;
/// * band-stop: each inductor becomes a parallel LC, each capacitor a series LC.
///
/// Resonant branches ([`NormBranch::SeriesLc`] / [`NormBranch::ParallelLc`]) are scaled
/// element-wise. Components are labelled `S{n}_...` where `n` is the 1-based stage index.
///
/// # Arguments
///
/// * `norm_stages` - Normalized stages ordered from source to load.
/// * `r0_ohm` - Target reference impedance $R_0$ in $\Omega$ (finite, $> 0$).
/// * `band` - Target band; only low-pass, high-pass, band-pass and band-stop are supported.
///
/// # Returns
///
/// The scaled [`LadderStage`]s in the same order as `norm_stages`.
///
/// # Errors
///
/// Returns an error if `r0_ohm` is not finite and positive, the band is unsupported, a cutoff
/// or band edge is invalid, or a scaled component value is not a valid component.
///
/// # Examples
///
/// ```
/// use filter_design_lsp::lc::{
///     scale_normalized_ladder, synthesize_normalized_lowpass, LcTopology, TerminationSpec,
/// };
/// use filter_design_lsp::prototypes::FilterFamily;
/// use filter_design_lsp::transform::FilterBand;
///
/// let norm = synthesize_normalized_lowpass(
///     FilterFamily::Butterworth,
///     3,
///     TerminationSpec::VoltageSource { load_ohm: 1.0 },
///     LcTopology::TSeriesFirst,
/// )?;
/// let stages = scale_normalized_ladder(&norm, 8.0, FilterBand::Lowpass { cutoff_hz: 2000.0 })?;
/// assert_eq!(stages.len(), 3);
/// assert!(scale_normalized_ladder(&norm, -1.0, FilterBand::Lowpass { cutoff_hz: 2000.0 }).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn scale_normalized_ladder(
    norm_stages: &[NormLadderStage],
    r0_ohm: f64,
    band: FilterBand,
) -> LspResult<Vec<LadderStage>> {
    if !r0_ohm.is_finite() || r0_ohm <= 0.0 {
        return Err(LspError::InvalidComponentValue {
            name: "r0_ohm",
            value: r0_ohm,
        });
    }
    if !matches!(
        band,
        FilterBand::Lowpass { .. }
            | FilterBand::Highpass { .. }
            | FilterBand::Bandpass { .. }
            | FilterBand::Bandstop { .. }
    ) {
        return Err(LspError::SynthesisFailed(
            "Dieses Filterband wird von der passiven Abzweig-Ladder-Skalierung nicht unterstützt"
                .into(),
        ));
    }

    let mut stages = Vec::with_capacity(norm_stages.len());
    for (idx, st) in norm_stages.iter().enumerate() {
        let n = idx + 1;
        let branch = match st.branch {
            NormBranch::Inductor(g_l) => {
                scale_norm_inductor(g_l, &format!("S{n}_"), r0_ohm, band)?
            }
            NormBranch::Capacitor(g_c) => {
                scale_norm_capacitor(g_c, &format!("S{n}_"), r0_ohm, band)?
            }
            NormBranch::SeriesLc { l, c } => TwoTerminal::Series(vec![
                scale_norm_inductor(l, &format!("S{n}_Trap1_"), r0_ohm, band)?,
                scale_norm_capacitor(c, &format!("S{n}_Trap2_"), r0_ohm, band)?,
            ]),
            NormBranch::ParallelLc { l, c } => TwoTerminal::Parallel(vec![
                scale_norm_inductor(l, &format!("S{n}_Tank1_"), r0_ohm, band)?,
                scale_norm_capacitor(c, &format!("S{n}_Tank2_"), r0_ohm, band)?,
            ]),
        };

        stages.push(LadderStage {
            placement: st.placement,
            branch,
        });
    }

    Ok(stages)
}

fn scale_norm_inductor(
    g_l: f64,
    prefix: &str,
    r0: f64,
    band: FilterBand,
) -> LspResult<TwoTerminal> {
    match band {
        FilterBand::Lowpass { cutoff_hz } => {
            let wc = validate_cutoff_rad(cutoff_hz)?;
            let l = RealInductor::ideal(format!("{prefix}L"), (g_l * r0) / wc)?;
            Ok(TwoTerminal::Element(PassiveComponent::Inductor(l)))
        }
        FilterBand::Highpass { cutoff_hz } => {
            let wc = validate_cutoff_rad(cutoff_hz)?;
            let c = RealCapacitor::ideal(format!("{prefix}C"), 1.0 / (g_l * wc * r0))?;
            Ok(TwoTerminal::Element(PassiveComponent::Capacitor(c)))
        }
        FilterBand::Bandpass { low_hz, high_hz } => {
            let (w0, bw) = band_edges_to_w0_bw_rad(low_hz, high_hz)?;
            let w0_sq = w0 * w0;
            let l = RealInductor::ideal(format!("{prefix}L"), (g_l * r0) / bw)?;
            let c = RealCapacitor::ideal(format!("{prefix}C"), bw / (g_l * r0 * w0_sq))?;
            Ok(TwoTerminal::Series(vec![
                TwoTerminal::Element(PassiveComponent::Inductor(l)),
                TwoTerminal::Element(PassiveComponent::Capacitor(c)),
            ]))
        }
        FilterBand::Bandstop { low_hz, high_hz } => {
            let (w0, bw) = band_edges_to_w0_bw_rad(low_hz, high_hz)?;
            let w0_sq = w0 * w0;
            // Z_BS = R0 * g_L * (B*s) / (s^2 + w0^2) = (1/(s*L) + s*C)^-1
            let l = RealInductor::ideal(format!("{prefix}L"), (g_l * bw * r0) / w0_sq)?;
            let c = RealCapacitor::ideal(format!("{prefix}C"), 1.0 / (g_l * bw * r0))?;
            Ok(TwoTerminal::Parallel(vec![
                TwoTerminal::Element(PassiveComponent::Inductor(l)),
                TwoTerminal::Element(PassiveComponent::Capacitor(c)),
            ]))
        }
        _ => Err(LspError::SynthesisFailed(
            "Dieses Filterband wird in scale_norm_inductor nicht unterstützt".into(),
        )),
    }
}

fn scale_norm_capacitor(
    g_c: f64,
    prefix: &str,
    r0: f64,
    band: FilterBand,
) -> LspResult<TwoTerminal> {
    match band {
        FilterBand::Lowpass { cutoff_hz } => {
            let wc = validate_cutoff_rad(cutoff_hz)?;
            let c = RealCapacitor::ideal(format!("{prefix}C"), g_c / (wc * r0))?;
            Ok(TwoTerminal::Element(PassiveComponent::Capacitor(c)))
        }
        FilterBand::Highpass { cutoff_hz } => {
            let wc = validate_cutoff_rad(cutoff_hz)?;
            let l = RealInductor::ideal(format!("{prefix}L"), r0 / (g_c * wc))?;
            Ok(TwoTerminal::Element(PassiveComponent::Inductor(l)))
        }
        FilterBand::Bandpass { low_hz, high_hz } => {
            let (w0, bw) = band_edges_to_w0_bw_rad(low_hz, high_hz)?;
            let w0_sq = w0 * w0;
            let c = RealCapacitor::ideal(format!("{prefix}C"), g_c / (r0 * bw))?;
            let l = RealInductor::ideal(format!("{prefix}L"), (r0 * bw) / (g_c * w0_sq))?;
            Ok(TwoTerminal::Parallel(vec![
                TwoTerminal::Element(PassiveComponent::Capacitor(c)),
                TwoTerminal::Element(PassiveComponent::Inductor(l)),
            ]))
        }
        FilterBand::Bandstop { low_hz, high_hz } => {
            let (w0, bw) = band_edges_to_w0_bw_rad(low_hz, high_hz)?;
            let w0_sq = w0 * w0;
            // Y_BS = (g_C / R0) * (B*s) / (s^2 + w0^2) = (s*L + 1/(s*C))^-1
            let c = RealCapacitor::ideal(format!("{prefix}C"), (g_c * bw) / (r0 * w0_sq))?;
            let l = RealInductor::ideal(format!("{prefix}L"), r0 / (g_c * bw))?;
            Ok(TwoTerminal::Series(vec![
                TwoTerminal::Element(PassiveComponent::Capacitor(c)),
                TwoTerminal::Element(PassiveComponent::Inductor(l)),
            ]))
        }
        _ => Err(LspError::SynthesisFailed(
            "Dieses Filterband wird in scale_norm_capacitor nicht unterstützt".into(),
        )),
    }
}

fn validate_cutoff_rad(cutoff_hz: f64) -> LspResult<f64> {
    if !cutoff_hz.is_finite() || cutoff_hz <= 0.0 {
        return Err(FilterError::InvalidAnalogFrequency(cutoff_hz).into());
    }
    Ok(TAU * cutoff_hz)
}
