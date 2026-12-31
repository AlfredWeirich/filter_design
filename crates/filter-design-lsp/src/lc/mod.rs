//! Passive LC filters: synthesis (closed-form $g_k$ formulas and Darlington/Fujisawa
//! synthesis), realistic loss models, IEC E-series, loudspeaker loads and two-terminal AC
//! analysis.
//!
//! The central type is [`LcFilter`]: an ordered ladder of [`LadderStage`]s (series, shunt or
//! bridged-T branches built from [`TwoTerminal`] networks of [`PassiveComponent`]s) between a
//! source/load [`TerminationSpec`] and a [`LoadModel`]. Filters are created either by synthesis
//! ([`LcFilter::design`], [`LcFilter::design_from_mask`]) or from explicit building blocks
//! ([`PiSection`], [`LcFilter::pi_chain`]) and can then be quantised to E-series values,
//! equipped with realistic losses, extended with crossover helper networks (Zobel, L-pad, notch,
//! baffle-step, bridged-T all-pass), analysed at arbitrary frequencies and exported as SPICE
//! netlists or schematics.
//!
//! # Submodules
//! * [`components`]: real inductors/capacitors, resistors, two-terminal networks, L-pads.
//! * [`eseries`]: IEC 60063 E-series rounding.
//! * [`load`]: loudspeaker driver and bass-reflex load models.
//! * [`scaling`]: de-normalisation of prototype ladders.
//! * `schematic` *(feature `schematic`)*: ASCII/SVG/raster schematics.
//! * [`spice`]: SPICE netlist export.
//! * [`synthesis`]: normalised low-pass prototype synthesis.
//! * [`topology`]: termination, topology and stage placement types.
//!
//! # Examples
//!
//! ```
//! use filter_design_lsp::{FilterBand, FilterFamily, LcFilter, LcTopology, TerminationSpec};
//!
//! let filter = LcFilter::design(
//!     FilterFamily::Butterworth,
//!     3,
//!     FilterBand::Lowpass { cutoff_hz: 1_000.0 },
//!     TerminationSpec::VoltageSource { load_ohm: 8.0 },
//!     LcTopology::TSeriesFirst,
//! )?;
//! // Butterworth is -3.01 dB at the cutoff frequency (singly terminated: 0 dB at DC).
//! assert!(filter.voltage_gain_db_hz(1.0).abs() < 0.01);
//! assert!((filter.voltage_gain_db_hz(1_000.0) + 3.01).abs() < 0.05);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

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

/// Formats a physical component value (`H`, `F`, `Ω`) in engineering style with an SI prefix.
///
/// Unknown units fall back to plain `{val:.3} {unit}` formatting; non-finite values are printed
/// unchanged.
///
/// # Arguments
/// * `val` - value in base SI units (henry, farad or ohm).
/// * `unit` - unit string; one of `"H"`, `"F"`, `"Ω"` selects prefix scaling.
///
/// # Returns
/// The formatted string, e.g. `"4.70 mH"`.
///
/// # Examples
///
/// ```
/// use filter_design_lsp::format_si;
///
/// assert_eq!(format_si(4.7e-3, "H"), "4.70 mH");
/// assert_eq!(format_si(2.2e-6, "F"), "2.20 µF");
/// assert_eq!(format_si(4_700.0, "Ω"), "4.70 kΩ");
/// assert_eq!(format_si(1.5, "V"), "1.500 V");
/// ```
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

/// Borrowed view of the four two-terminal arms of a bridged-T section
/// ([`StagePlacement::BridgedT`]).
///
/// Obtained from [`LadderStage::as_bridged_t`].
///
/// # Examples
///
/// ```
/// use filter_design_lsp::{LadderStage, PassiveComponent, RealCapacitor, TwoTerminal};
///
/// let c = |l: &str| -> Result<TwoTerminal, Box<dyn std::error::Error>> {
///     Ok(TwoTerminal::Element(PassiveComponent::Capacitor(RealCapacitor::ideal(l, 1e-6)?)))
/// };
/// let stage = LadderStage::bridged_t(c("C1")?, c("C2")?, c("C3")?, c("C4")?);
/// let arms = stage.as_bridged_t().expect("valid bridged-T stage");
/// assert_eq!(arms.bridge, &c("C4")?);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BridgedTRef<'a> {
    /// Left series arm of the T section (input → centre node).
    pub left_series: &'a TwoTerminal,
    /// Right series arm of the T section (centre node → output).
    pub right_series: &'a TwoTerminal,
    /// Shunt arm from the centre node to ground.
    pub center_shunt: &'a TwoTerminal,
    /// Bridging series arm running directly from input to output.
    pub bridge: &'a TwoTerminal,
}

/// A single pi section (`C_in` to ground – series `L` – `C_out` to ground) used to build
/// cascaded EMC, power-supply or image-parameter pi chains.
///
/// # Examples
///
/// ```
/// use filter_design_lsp::PiSection;
///
/// let sec = PiSection::new(1e-6, 100e-6, 2e-6)?;
/// assert_eq!(sec.l_henry, 100e-6);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PiSection {
    /// Input-side shunt capacitance in farads ($> 0$).
    pub c_in_farad: f64,
    /// Series inductance in henries ($> 0$).
    pub l_henry: f64,
    /// Output-side shunt capacitance in farads ($> 0$).
    pub c_out_farad: f64,
}

impl PiSection {
    /// Creates a validated pi section (`C_in`, `L`, `C_out`).
    ///
    /// # Arguments
    /// * `c_in_farad` - input shunt capacitance in F.
    /// * `l_henry` - series inductance in H.
    /// * `c_out_farad` - output shunt capacitance in F.
    ///
    /// # Errors
    /// Returns [`LspError::InvalidComponentValue`] if any value is not finite and strictly
    /// positive.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design_lsp::PiSection;
    ///
    /// let sec = PiSection::new(1e-6, 100e-6, 2e-6)?;
    /// assert_eq!((sec.c_in_farad, sec.c_out_farad), (1e-6, 2e-6));
    /// assert!(PiSection::new(1e-6, 0.0, 2e-6).is_err());
    /// assert!(PiSection::new(f64::NAN, 1e-6, 2e-6).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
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

    /// Creates a symmetric pi section with identical shunt capacitances `c_shunt_farad`.
    ///
    /// # Errors
    /// Returns [`LspError::InvalidComponentValue`] if a value is not finite and strictly
    /// positive.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design_lsp::PiSection;
    ///
    /// let sec = PiSection::symmetric(1e-6, 50e-6)?;
    /// assert_eq!(sec.c_in_farad, sec.c_out_farad);
    /// assert!(PiSection::symmetric(-1e-6, 50e-6).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn symmetric(c_shunt_farad: f64, l_series_henry: f64) -> LspResult<Self> {
        Self::new(c_shunt_farad, l_series_henry, c_shunt_farad)
    }

    /// Creates a classic constant-k image-parameter pi low-pass section (Zobel / m-derived
    /// prototype) for cutoff frequency `cutoff_hz` and nominal impedance `r0_ohm`.
    ///
    /// The element values are $L = R_0 / (\pi f_c)$ and $C = 1 / (2\pi f_c R_0)$.
    ///
    /// # Errors
    /// Returns [`LspError::InvalidComponentValue`] if `cutoff_hz` or `r0_ohm` is not finite
    /// and strictly positive.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design_lsp::PiSection;
    ///
    /// let sec = PiSection::image_lowpass(1_000.0, 8.0)?;
    /// let l_expected = 8.0 / (std::f64::consts::PI * 1_000.0);
    /// assert!((sec.l_henry - l_expected).abs() < 1e-12);
    /// assert_eq!(sec.c_in_farad, sec.c_out_farad);
    /// assert!(PiSection::image_lowpass(0.0, 8.0).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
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

/// A single series, shunt or bridged-T stage inside an [`LcFilter`].
///
/// # Examples
///
/// ```
/// use filter_design_lsp::{
///     LadderStage, PassiveComponent, RealInductor, StagePlacement, TwoTerminal,
/// };
///
/// let l = RealInductor::ideal("L1", 1e-3)?;
/// let stage = LadderStage {
///     placement: StagePlacement::Series,
///     branch: TwoTerminal::Element(PassiveComponent::Inductor(l)),
/// };
/// assert_eq!(stage.placement, StagePlacement::Series);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct LadderStage {
    /// Placement of the stage (series, shunt to ground or bridged-T section).
    pub placement: StagePlacement,
    /// Passive two-terminal network of this stage.
    pub branch: TwoTerminal,
}

impl LadderStage {
    /// Creates a [`StagePlacement::BridgedT`] stage from its four sub-networks.
    ///
    /// Internally the arms are stored as a four-element [`TwoTerminal::Series`] in the order
    /// `[left_series, right_series, center_shunt, bridge]`.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design_lsp::{
    ///     LadderStage, PassiveComponent, RealCapacitor, RealInductor, StagePlacement, TwoTerminal,
    /// };
    ///
    /// let cap = |l: &str| -> Result<TwoTerminal, Box<dyn std::error::Error>> {
    ///     Ok(TwoTerminal::Element(PassiveComponent::Capacitor(RealCapacitor::ideal(l, 1e-6)?)))
    /// };
    /// let ind = TwoTerminal::Element(PassiveComponent::Inductor(RealInductor::ideal("L1", 1e-3)?));
    /// let stage = LadderStage::bridged_t(cap("C1")?, cap("C2")?, ind.clone(), ind);
    /// assert_eq!(stage.placement, StagePlacement::BridgedT);
    /// assert!(stage.as_bridged_t().is_some());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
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

    /// Returns a typed view of the four arms if this is a valid
    /// [`StagePlacement::BridgedT`] stage, otherwise `None`.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design_lsp::{
    ///     LadderStage, PassiveComponent, RealInductor, StagePlacement, TwoTerminal,
    /// };
    ///
    /// let l = RealInductor::ideal("L1", 1e-3)?;
    /// let series = LadderStage {
    ///     placement: StagePlacement::Series,
    ///     branch: TwoTerminal::Element(PassiveComponent::Inductor(l)),
    /// };
    /// assert!(series.as_bridged_t().is_none());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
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

/// Exact solution of a loaded [`BridgedTRef`] stage (including degenerate DC/short-circuit cases).
pub(crate) struct BridgedTSolution {
    pub z_in: Complex64,
    pub v_right_over_v_left: Complex64,
    pub z_arms: [Complex64; 4],
}

impl BridgedTSolution {
    /// Computes node and arm quantities `[v_left_arm, v_right_arm, v_shunt_arm, v_bridge_arm]`
    /// and `[i1, i2, i3, i4]` (with `i1`: L→M, `i2`: M→R, `i3`: M→GND, `i4`: L→R) as well as
    /// `i_right`.
    pub(crate) fn solve_with_v_left(
        &self,
        v_left: Complex64,
        i_left: Complex64,
        z_after: Complex64,
    ) -> (Complex64, Complex64, [Complex64; 4], [Complex64; 4]) {
        let [z1, z2, z3, z4] = self.z_arms;
        let zero = Complex64::new(0.0, 0.0);

        // Case A: bridge shorted (e.g. an ideal bridge inductor at DC).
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

        // Case B: downstream short circuit (V_R = 0).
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

        // Case C: exact 2×2 nodal analysis for (V_M, V_R) — avoids the singularity Σ = 0
        // at internal T series resonance (e.g. bridged-T all-pass exactly at f_0).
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

        // Case D: fallback via star-delta transformation (e.g. when z1 == 0 or z2 == 0).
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

    // Case A: bridge shorted.
    if z4.norm_sqr() <= 1e-50 {
        let z_t = parallel_z(z1, z2) + z3;
        return BridgedTSolution {
            z_in: parallel_z(z_after, z_t),
            v_right_over_v_left: one,
            z_arms,
        };
    }

    // Case B: shorted on the load side.
    if z_after.norm_sqr() <= 1e-50 {
        let z_t = z1 + parallel_z(z2, z3);
        return BridgedTSolution {
            z_in: parallel_z(z4, z_t),
            v_right_over_v_left: zero,
            z_arms,
        };
    }

    // Case C1: centre shunt arm shorted (V_M = 0).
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

    // Case C2: regular 2×2 nodal analysis (free of the Σ = 0 singularity at T series resonance).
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

    // Case D: star-delta fallback for a shorted left/right T arm.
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

/// Passive LC filter with termination conditions, optional component losses and a load model.
///
/// # Examples
///
/// ```
/// use filter_design_lsp::{FilterBand, FilterFamily, LcFilter, LcTopology, TerminationSpec};
///
/// let filter = LcFilter::design(
///     FilterFamily::Butterworth,
///     2,
///     FilterBand::Lowpass { cutoff_hz: 2_000.0 },
///     TerminationSpec::VoltageSource { load_ohm: 8.0 },
///     LcTopology::TSeriesFirst,
/// )?;
/// assert_eq!(filter.stages.len(), 2);
/// assert!(filter.voltage_gain_db_hz(100.0) > -0.1);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct LcFilter {
    /// Source and nominal-load termination conditions.
    pub termination: TerminationSpec,
    /// Ordered filter stages from the source (port 1) to the load (port 2).
    pub stages: Vec<LadderStage>,
    /// Real or resistive termination load at the output.
    pub load: LoadModel,
}

impl LcFilter {
    /// Synthesises a passive LC filter for an arbitrary [`FilterFamily`], order `order`,
    /// target band [`FilterBand`], [`TerminationSpec`] and [`LcTopology`]
    /// (uses [`EvenOrderPrototypeMode::AutoTransformerless`]).
    ///
    /// # Arguments
    /// * `family` - approximation family (Butterworth, Chebyshev, Cauer, ...).
    /// * `order` - prototype order (at most [`MAX_LC_ORDER`]).
    /// * `band` - target band and cutoff frequencies in Hz.
    /// * `termination` - source/load termination.
    /// * `topology` - ladder topology (series-first T or shunt-first pi).
    ///
    /// # Errors
    /// Returns an [`LspError`] if the parameters are invalid or the combination of order,
    /// termination and topology is not realisable.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design_lsp::{FilterBand, FilterFamily, LcFilter, LcTopology, TerminationSpec};
    ///
    /// let filter = LcFilter::design(
    ///     FilterFamily::Butterworth,
    ///     3,
    ///     FilterBand::Lowpass { cutoff_hz: 1_000.0 },
    ///     TerminationSpec::VoltageSource { load_ohm: 8.0 },
    ///     LcTopology::TSeriesFirst,
    /// )?;
    /// assert_eq!(filter.stages.len(), 3);
    /// // Order 0 is rejected.
    /// assert!(LcFilter::design(
    ///     FilterFamily::Butterworth,
    ///     0,
    ///     FilterBand::Lowpass { cutoff_hz: 1_000.0 },
    ///     TerminationSpec::VoltageSource { load_ohm: 8.0 },
    ///     LcTopology::TSeriesFirst,
    /// )
    /// .is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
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

    /// Synthesises a passive LC filter with an explicit [`EvenOrderPrototypeMode`]
    /// (enables transformerless even-order Cauer/Chebyshev-II filters of type B and type C).
    ///
    /// Arguments are as for [`LcFilter::design`], plus `mode` selecting the even-order
    /// prototype variant.
    ///
    /// # Errors
    /// Returns an [`LspError`] if synthesis or de-normalisation fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design_lsp::{
    ///     EvenOrderPrototypeMode, FilterBand, FilterFamily, LcFilter, LcTopology, TerminationSpec,
    /// };
    ///
    /// let filter = LcFilter::design_with_even_mode(
    ///     FilterFamily::Butterworth,
    ///     3,
    ///     FilterBand::Lowpass { cutoff_hz: 1_000.0 },
    ///     TerminationSpec::VoltageSource { load_ohm: 8.0 },
    ///     LcTopology::TSeriesFirst,
    ///     EvenOrderPrototypeMode::AutoTransformerless,
    /// )?;
    /// assert_eq!(filter.stages.len(), 3);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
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

    /// Builds a chain from explicit [`PiSection`]s (`C–L–C`).
    ///
    /// With `merge_adjacent_shunts = true`, adjacent shunt capacitances
    /// ($C_{\text{out},k} + C_{\text{in},k+1}$) are merged into a single capacitor
    /// (labels `"P1_C1"`, `"P1_L"`, `"P1_C2"`, `"P2_L"`, `"P2_C2"`, ...).
    ///
    /// # Errors
    /// Returns [`LspError::SynthesisFailed`] if `sections` is empty, or another [`LspError`]
    /// if the termination or a component value is invalid.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design_lsp::{LcFilter, PiSection, TerminationSpec};
    ///
    /// let sec = PiSection::image_lowpass(10_000.0, 50.0)?;
    /// let term = TerminationSpec::DoublyTerminated { source_ohm: 50.0, load_ohm: 50.0 };
    /// let merged = LcFilter::from_pi_sections(&[sec, sec], term, true)?;
    /// assert_eq!(merged.stages.len(), 5);
    /// let separate = LcFilter::from_pi_sections(&[sec, sec], term, false)?;
    /// assert_eq!(separate.stages.len(), 6);
    /// assert!(LcFilter::from_pi_sections(&[], term, true).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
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

    /// Creates a chain of `n` cascaded pi sections (`C–L–C`) with fixed dimensioning and
    /// already merged inner shunt capacitances `c_mid_farad`
    /// (labels: `"P1_C1"`, `"P1_L"`, `"P1_C2"`, `"P2_L"`, `"P2_C2"`, ...).
    ///
    /// # Arguments
    /// * `n` - number of pi sections (must be at least 1).
    /// * `c_in_farad` - first (input) shunt capacitor.
    /// * `l_henry` - every series inductor.
    /// * `c_mid_farad` - inner shunt capacitors between sections.
    /// * `c_out_farad` - last (output) shunt capacitor.
    /// * `termination` - source/load termination.
    ///
    /// # Errors
    /// Returns [`LspError::InvalidComponentValue`] if `n == 0` or a value is not finite and
    /// strictly positive, or another [`LspError`] for an invalid termination.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design_lsp::{LcFilter, TerminationSpec};
    ///
    /// let term = TerminationSpec::VoltageSource { load_ohm: 50.0 };
    /// let chain = LcFilter::pi_chain(2, 1e-6, 10e-6, 2e-6, 1e-6, term)?;
    /// assert_eq!(chain.component_labels(), ["P1_C1", "P1_L", "P1_C2", "P2_L", "P2_C2"]);
    /// assert!(LcFilter::pi_chain(0, 1e-6, 10e-6, 2e-6, 1e-6, term).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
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

    /// Designs a minimum-order passive LC filter from an analogue tolerance mask
    /// (`spec.sample_rate_hz` must be `None`).
    ///
    /// # Returns
    /// The [`OrderEstimate`] used together with the synthesised filter.
    ///
    /// # Errors
    /// Returns an error (wrapping `FilterError::InvalidSampleRate`) if the mask specifies a
    /// sample rate, or any error of order estimation and [`LcFilter::design`].
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design_lsp::order::{BandEdgesSpec, FilterMaskSpec, OrderFamily};
    /// use filter_design_lsp::{LcFilter, LcTopology, TerminationSpec};
    ///
    /// let mut spec = FilterMaskSpec {
    ///     edges: BandEdgesSpec::Lowpass { pass_hz: 1_000.0, stop_hz: 4_000.0 },
    ///     gpass_db: 3.0,
    ///     gstop_db: 30.0,
    ///     sample_rate_hz: None,
    /// };
    /// let term = TerminationSpec::VoltageSource { load_ohm: 8.0 };
    /// let (est, filter) =
    ///     LcFilter::design_from_mask(OrderFamily::Butterworth, &spec, term, LcTopology::TSeriesFirst)?;
    /// assert_eq!(filter.stages.len(), est.order);
    /// // A digital mask is rejected.
    /// spec.sample_rate_hz = Some(48_000.0);
    /// assert!(
    ///     LcFilter::design_from_mask(OrderFamily::Butterworth, &spec, term, LcTopology::TSeriesFirst)
    ///         .is_err()
    /// );
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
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

    /// Quantises all inductances and capacitances *in place* to the given [`ESeries`].
    ///
    /// # Errors
    /// Returns an [`LspError`] if a component value cannot be quantised.
    ///
    /// # Examples
    ///
    /// ```
    /// # use filter_design_lsp::{FilterBand, FilterFamily, LcFilter, LcTopology, TerminationSpec};
    /// # let mut filter = LcFilter::design(
    /// #     FilterFamily::Butterworth, 3, FilterBand::Lowpass { cutoff_hz: 1_000.0 },
    /// #     TerminationSpec::VoltageSource { load_ohm: 8.0 }, LcTopology::TSeriesFirst,
    /// # )?;
    /// filter.quantize_lc_in_place(filter_design_lsp::ESeries::E12)?;
    /// assert_eq!(filter.stages.len(), 3);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn quantize_lc_in_place(&mut self, series: ESeries) -> LspResult<()> {
        for stage in &mut self.stages {
            stage
                .branch
                .try_for_each_component_mut(&mut |c| c.quantize_lc_in_place(series))?;
        }
        Ok(())
    }

    /// Returns a copy of this filter with LC values quantised to `series`.
    ///
    /// # Errors
    /// Returns an [`LspError`] if a component value cannot be quantised.
    ///
    /// # Examples
    ///
    /// ```
    /// # use filter_design_lsp::{FilterBand, FilterFamily, LcFilter, LcTopology, TerminationSpec};
    /// # let filter = LcFilter::design(
    /// #     FilterFamily::Butterworth, 3, FilterBand::Lowpass { cutoff_hz: 1_000.0 },
    /// #     TerminationSpec::VoltageSource { load_ohm: 8.0 }, LcTopology::TSeriesFirst,
    /// # )?;
    /// let e24 = filter.quantized(filter_design_lsp::ESeries::E24)?;
    /// assert_eq!(e24.stages.len(), filter.stages.len());
    /// assert_ne!(e24, filter); // synthesised values are practically never E24 values
    ///
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn quantized(&self, series: ESeries) -> LspResult<Self> {
        let mut cloned = self.clone();
        cloned.quantize_lc_in_place(series)?;
        Ok(cloned)
    }

    /// Quantises all components (`L`, `C` and `R`, e.g. Zobel/L-pad resistors) *in place* to
    /// the given [`ESeries`].
    ///
    /// # Errors
    /// Returns an [`LspError`] if a component value cannot be quantised.
    ///
    /// # Examples
    ///
    /// ```
    /// # use filter_design_lsp::{FilterBand, FilterFamily, LcFilter, LcTopology, TerminationSpec};
    /// # let mut filter = LcFilter::design(
    /// #     FilterFamily::Butterworth, 3, FilterBand::Lowpass { cutoff_hz: 1_000.0 },
    /// #     TerminationSpec::VoltageSource { load_ohm: 8.0 }, LcTopology::TSeriesFirst,
    /// # )?;
    /// filter.append_zobel(8.0, 4.7e-6)?;
    /// filter.quantize_all_in_place(filter_design_lsp::ESeries::E12)?;
    /// assert_eq!(filter.stages.len(), 4);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn quantize_all_in_place(&mut self, series: ESeries) -> LspResult<()> {
        for stage in &mut self.stages {
            stage
                .branch
                .try_for_each_component_mut(&mut |c| c.quantize_all_in_place(series))?;
        }
        Ok(())
    }

    /// Returns a copy of this filter with `L`, `C` and `R` values quantised to `series`.
    ///
    /// # Errors
    /// Returns an [`LspError`] if a component value cannot be quantised.
    ///
    /// # Examples
    ///
    /// ```
    /// # use filter_design_lsp::{FilterBand, FilterFamily, LcFilter, LcTopology, TerminationSpec};
    /// # let filter = LcFilter::design(
    /// #     FilterFamily::Butterworth, 3, FilterBand::Lowpass { cutoff_hz: 1_000.0 },
    /// #     TerminationSpec::VoltageSource { load_ohm: 8.0 }, LcTopology::TSeriesFirst,
    /// # )?;
    /// let q = filter.quantized_all(filter_design_lsp::ESeries::E24)?;
    /// assert_eq!(q.stages.len(), filter.stages.len());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn quantized_all(&self, series: ESeries) -> LspResult<Self> {
        let mut cloned = self.clone();
        cloned.quantize_all_in_place(series)?;
        Ok(cloned)
    }

    /// Applies the DC resistance `r_dc_ohm` and optionally an AC quality factor `q_loss` to
    /// every inductor.
    ///
    /// # Errors
    /// Returns [`LspError::InvalidComponentValue`] if `r_dc_ohm` is negative or not finite, or
    /// an invalid-quality-factor error if `q_loss` is not finite and positive.
    ///
    /// # Examples
    ///
    /// ```
    /// # use filter_design_lsp::{FilterBand, FilterFamily, LcFilter, LcTopology, TerminationSpec};
    /// # let filter = LcFilter::design(
    /// #     FilterFamily::Butterworth, 3, FilterBand::Lowpass { cutoff_hz: 1_000.0 },
    /// #     TerminationSpec::VoltageSource { load_ohm: 8.0 }, LcTopology::TSeriesFirst,
    /// # )?;
    /// let lossy = filter.clone().with_inductor_losses(0.3, Some(50.0))?;
    /// // Losses can only reduce the passband gain.
    /// assert!(lossy.voltage_gain_db_hz(500.0) < filter.voltage_gain_db_hz(500.0));
    /// assert!(filter.with_inductor_losses(-1.0, None).is_err());
    ///
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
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

    /// Applies an inductance-proportional DC resistance
    /// `R_DC = r_dc_ohm_per_henry * L` and optionally an AC quality factor `q_loss` to every
    /// inductor.
    ///
    /// # Errors
    /// Returns [`LspError::InvalidComponentValue`] if `r_dc_ohm_per_henry` is negative or not
    /// finite, or an invalid-quality-factor error if `q_loss` is not finite and positive.
    ///
    /// # Examples
    ///
    /// ```
    /// # use filter_design_lsp::{FilterBand, FilterFamily, LcFilter, LcTopology, TerminationSpec};
    /// # let filter = LcFilter::design(
    /// #     FilterFamily::Butterworth, 3, FilterBand::Lowpass { cutoff_hz: 1_000.0 },
    /// #     TerminationSpec::VoltageSource { load_ohm: 8.0 }, LcTopology::TSeriesFirst,
    /// # )?;
    /// let lossy = filter.clone().with_inductor_losses_scaled(100.0, Some(50.0))?;
    /// assert!(lossy.voltage_gain_db_hz(500.0) < filter.voltage_gain_db_hz(500.0));
    /// assert!(filter.with_inductor_losses_scaled(f64::NAN, None).is_err());
    ///
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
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

    /// Applies the series resistance `esr_ohm` and dissipation factor `tan_delta` to every
    /// capacitor.
    ///
    /// # Errors
    /// Returns [`LspError::InvalidComponentValue`] if either value is negative or not finite.
    ///
    /// # Examples
    ///
    /// ```
    /// # use filter_design_lsp::{FilterBand, FilterFamily, LcFilter, LcTopology, TerminationSpec};
    /// # let filter = LcFilter::design(
    /// #     FilterFamily::Butterworth, 3, FilterBand::Lowpass { cutoff_hz: 1_000.0 },
    /// #     TerminationSpec::VoltageSource { load_ohm: 8.0 }, LcTopology::TSeriesFirst,
    /// # )?;
    /// let lossy = filter.clone().with_capacitor_losses(0.05, 0.001)?;
    /// assert!(lossy.voltage_gain_db_hz(500.0) <= filter.voltage_gain_db_hz(500.0) + 1e-9);
    /// assert!(filter.with_capacitor_losses(-0.1, 0.0).is_err());
    ///
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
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

    /// Replaces the termination load with an arbitrary [`LoadModel`] (e.g. a loudspeaker
    /// driver).
    ///
    /// # Examples
    ///
    /// ```
    /// # use filter_design_lsp::{FilterBand, FilterFamily, LcFilter, LcTopology, TerminationSpec};
    /// # let filter = LcFilter::design(
    /// #     FilterFamily::Butterworth, 3, FilterBand::Lowpass { cutoff_hz: 1_000.0 },
    /// #     TerminationSpec::VoltageSource { load_ohm: 8.0 }, LcTopology::TSeriesFirst,
    /// # )?;
    /// use filter_design_lsp::LoadModel;
    ///
    /// let filter = filter.with_load(LoadModel::resistive(4.0)?);
    /// assert_eq!(filter.load, LoadModel::resistive(4.0)?);
    ///
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn with_load(mut self, load: LoadModel) -> Self {
        self.load = load;
        self
    }

    /// Recursively prefixes all component labels of this filter in place to
    /// `"{prefix}_{label}"`.
    ///
    /// An empty prefix leaves all existing labels unchanged.
    ///
    /// # Examples
    ///
    /// ```
    /// # use filter_design_lsp::{FilterBand, FilterFamily, LcFilter, LcTopology, TerminationSpec};
    /// # let mut filter = LcFilter::design(
    /// #     FilterFamily::Butterworth, 3, FilterBand::Lowpass { cutoff_hz: 1_000.0 },
    /// #     TerminationSpec::VoltageSource { load_ohm: 8.0 }, LcTopology::TSeriesFirst,
    /// # )?;
    /// let before = filter.component_labels();
    /// filter.prefix_labels_in_place("");
    /// assert_eq!(filter.component_labels(), before);
    /// filter.prefix_labels_in_place("LP");
    /// assert!(filter.component_labels().iter().all(|l| l.starts_with("LP_")));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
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

    /// Consumes this filter and returns it with prefixed component labels
    /// (see [`LcFilter::prefix_labels_in_place`]).
    ///
    /// # Examples
    ///
    /// ```
    /// # use filter_design_lsp::{FilterBand, FilterFamily, LcFilter, LcTopology, TerminationSpec};
    /// # let filter = LcFilter::design(
    /// #     FilterFamily::Butterworth, 3, FilterBand::Lowpass { cutoff_hz: 1_000.0 },
    /// #     TerminationSpec::VoltageSource { load_ohm: 8.0 }, LcTopology::TSeriesFirst,
    /// # )?;
    /// let n = filter.component_labels().len();
    /// let tagged = filter.with_label_prefix("W");
    /// assert_eq!(tagged.component_labels().len(), n);
    /// assert!(tagged.component_labels().iter().all(|l| l.starts_with("W_")));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn with_label_prefix(mut self, prefix: &str) -> Self {
        self.prefix_labels_in_place(prefix);
        self
    }

    /// Collects all component labels of this filter in topology order (source to load).
    ///
    /// # Examples
    ///
    /// ```
    /// # use filter_design_lsp::{FilterBand, FilterFamily, LcFilter, LcTopology, TerminationSpec};
    /// # let filter = LcFilter::design(
    /// #     FilterFamily::Butterworth, 3, FilterBand::Lowpass { cutoff_hz: 1_000.0 },
    /// #     TerminationSpec::VoltageSource { load_ohm: 8.0 }, LcTopology::TSeriesFirst,
    /// # )?;
    /// let labels = filter.component_labels();
    /// assert_eq!(labels.len(), 3); // L – C – L
    /// let unique: std::collections::HashSet<_> = labels.iter().collect();
    /// assert_eq!(unique.len(), labels.len());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn component_labels(&self) -> Vec<String> {
        let mut labels = Vec::new();
        for stage in &self.stages {
            stage
                .branch
                .for_each_component(&mut |comp| labels.push(comp.label().to_owned()));
        }
        labels
    }

    /// Cascades this filter with a following passive filter `next`
    /// (e.g. a passive high-pass followed by a low-pass forming a midrange band-pass).
    ///
    /// The termination is taken from `self`, the load from `next`. The component labels of the
    /// two partial filters are prefixed with `first_prefix` and `second_prefix` respectively.
    ///
    /// # Errors
    /// Returns [`LspError::DuplicateComponentLabel`] if two components have identical labels
    /// after prefixing, or an [`LspError`] for an invalid termination.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design_lsp::{FilterBand, FilterFamily, LcFilter, LcTopology, TerminationSpec};
    ///
    /// let term = TerminationSpec::VoltageSource { load_ohm: 8.0 };
    /// let design = |band| LcFilter::design(
    ///     FilterFamily::Butterworth, 2, band, term, LcTopology::TSeriesFirst,
    /// );
    /// let hp = design(FilterBand::Highpass { cutoff_hz: 300.0 })?;
    /// let lp = design(FilterBand::Lowpass { cutoff_hz: 3_000.0 })?;
    /// let bp = hp.cascade(&lp, "HP", "LP")?;
    /// assert_eq!(bp.stages.len(), hp.stages.len() + lp.stages.len());
    /// // Cascading a filter with itself without prefixes makes the labels collide.
    /// assert!(hp.cascade(&hp, "", "").is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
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

    /// Cascades `self` with `next` and then re-tunes all reactive components (`L`, `C`) in
    /// log space, so that the coupled overall filter — taking the real input impedance
    /// $Z_{\text{in,2}}(j\omega)$ into account — approximates the ideal product transfer
    /// function $H_1^{\text{(nom)}}(j\omega)\cdot H_2^{\text{(bus)}}(j\omega)$ as well as
    /// possible.
    ///
    /// If the optimiser does not improve the RMS dB error, the plain [`LcFilter::cascade`]
    /// result is returned.
    ///
    /// # Arguments
    /// * `next` - following filter.
    /// * `first_prefix`, `second_prefix` - label prefixes as in [`LcFilter::cascade`].
    /// * `freqs_hz` - fit frequencies in Hz (non-empty, finite, positive).
    ///
    /// # Errors
    /// Returns an error if `freqs_hz` is empty or contains non-positive / non-finite values, or
    /// if the cascade fails (see [`LcFilter::cascade`]).
    ///
    /// # Examples
    ///
    /// ```
    /// # #[cfg(feature = "fitting")]
    /// # {
    /// use filter_design_lsp::{FilterBand, FilterFamily, LcFilter, LcTopology, TerminationSpec};
    ///
    /// let term = TerminationSpec::VoltageSource { load_ohm: 8.0 };
    /// let design = |band| LcFilter::design(
    ///     FilterFamily::Butterworth, 2, band, term, LcTopology::TSeriesFirst,
    /// );
    /// let hp = design(FilterBand::Highpass { cutoff_hz: 300.0 })?;
    /// let lp = design(FilterBand::Lowpass { cutoff_hz: 3_000.0 })?;
    /// let freqs: Vec<f64> = (0..24).map(|k| 100.0 * 1.3_f64.powi(k)).collect();
    /// let tuned = hp.cascade_coupled(&lp, "HP", "LP", &freqs)?;
    /// assert_eq!(tuned.stages.len(), hp.stages.len() + lp.stages.len());
    /// assert!(hp.cascade_coupled(&lp, "HP", "LP", &[]).is_err());
    /// # }
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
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

    /// Exports this filter as an LTspice/ngspice-compatible `.cir` netlist.
    ///
    /// # Examples
    ///
    /// ```
    /// # use filter_design_lsp::{FilterBand, FilterFamily, LcFilter, LcTopology, TerminationSpec};
    /// # let filter = LcFilter::design(
    /// #     FilterFamily::Butterworth, 3, FilterBand::Lowpass { cutoff_hz: 1_000.0 },
    /// #     TerminationSpec::VoltageSource { load_ohm: 8.0 }, LcTopology::TSeriesFirst,
    /// # )?;
    /// let netlist = filter.to_spice_netlist();
    /// assert!(!netlist.is_empty());
    /// assert!(netlist.contains(".end"));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn to_spice_netlist(&self) -> String {
        spice::lc_to_spice_netlist(self)
    }

    /// Computes all node, branch and component currents as well as power dissipations of this
    /// filter at frequency `freq_hz` ($\text{Hz}$) and source EMF `v_source_rms`
    /// ($\text{V}_{\text{rms}}$).
    ///
    /// # Errors
    /// Returns an [`LspError`] if the frequency is invalid or the network cannot be solved.
    ///
    /// # Examples
    ///
    /// ```
    /// # use filter_design_lsp::{FilterBand, FilterFamily, LcFilter, LcTopology, TerminationSpec};
    /// # let filter = LcFilter::design(
    /// #     FilterFamily::Butterworth, 3, FilterBand::Lowpass { cutoff_hz: 1_000.0 },
    /// #     TerminationSpec::VoltageSource { load_ohm: 8.0 }, LcTopology::TSeriesFirst,
    /// # )?;
    /// use num_complex::Complex64;
    ///
    /// let snap = filter.simulate_ac_hz(500.0, Complex64::new(10.0, 0.0))?;
    /// assert_eq!(snap.freq_hz, 500.0);
    /// assert!(snap.i_in_rms.norm() > 0.0);
    /// assert!(filter.simulate_ac_hz(-1.0, Complex64::new(1.0, 0.0)).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn simulate_ac_hz(
        &self,
        freq_hz: f64,
        v_source_rms: Complex64,
    ) -> LspResult<crate::sim::BranchAcSnapshot> {
        crate::sim::solve_branch_from_source_hz(self, freq_hz, v_source_rms)
    }

    /// Generates a multi-line Unicode/ASCII schematic including a bill of materials (BOM).
    ///
    /// Requires the `schematic` feature.
    ///
    /// # Examples
    ///
    /// ```
    /// # #[cfg(feature = "schematic")]
    /// # {
    /// # use filter_design_lsp::{FilterBand, FilterFamily, LcFilter, LcTopology, TerminationSpec};
    /// # let filter = LcFilter::design(
    /// #     FilterFamily::Butterworth, 3, FilterBand::Lowpass { cutoff_hz: 1_000.0 },
    /// #     TerminationSpec::VoltageSource { load_ohm: 8.0 }, LcTopology::TSeriesFirst,
    /// # )?;
    /// let art = filter.to_ascii_schematic();
    /// assert!(!art.trim().is_empty());
    /// # }
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[cfg(feature = "schematic")]
    pub fn to_ascii_schematic(&self) -> String {
        schematic::lc_to_ascii_schematic(self)
    }

    /// Renders this filter as a standalone vector SVG schematic.
    ///
    /// `dark_theme` selects a colour scheme suited for dark backgrounds. Requires the
    /// `schematic` feature.
    ///
    /// # Examples
    ///
    /// ```
    /// # #[cfg(feature = "schematic")]
    /// # {
    /// # use filter_design_lsp::{FilterBand, FilterFamily, LcFilter, LcTopology, TerminationSpec};
    /// # let filter = LcFilter::design(
    /// #     FilterFamily::Butterworth, 3, FilterBand::Lowpass { cutoff_hz: 1_000.0 },
    /// #     TerminationSpec::VoltageSource { load_ohm: 8.0 }, LcTopology::TSeriesFirst,
    /// # )?;
    /// let svg = filter.to_svg_schematic(false);
    /// assert!(svg.contains("<svg"));
    /// # }
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[cfg(feature = "schematic")]
    pub fn to_svg_schematic(&self, dark_theme: bool) -> String {
        schematic::lc_to_svg_schematic(self, dark_theme)
    }

    /// Renders this filter as an anti-aliased RGB8 image (`width * height * 3` bytes) for direct
    /// display as a `cartesius::RawImage` tile. Requires the `schematic` feature.
    ///
    /// # Errors
    /// Returns an [`LspError`] if the requested image dimensions are invalid.
    ///
    /// # Examples
    ///
    /// ```
    /// # #[cfg(feature = "schematic")]
    /// # {
    /// # use filter_design_lsp::{FilterBand, FilterFamily, LcFilter, LcTopology, TerminationSpec};
    /// # let filter = LcFilter::design(
    /// #     FilterFamily::Butterworth, 3, FilterBand::Lowpass { cutoff_hz: 1_000.0 },
    /// #     TerminationSpec::VoltageSource { load_ohm: 8.0 }, LcTopology::TSeriesFirst,
    /// # )?;
    /// let rgb = filter.render_schematic_rgb(320, 160, true)?;
    /// assert_eq!(rgb.len(), 320 * 160 * 3);
    /// # }
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[cfg(feature = "schematic")]
    pub fn render_schematic_rgb(
        &self,
        width: u32,
        height: u32,
        dark_theme: bool,
    ) -> LspResult<Vec<u8>> {
        schematic::lc_render_schematic_rgb(self, width, height, dark_theme)
    }

    /// Appends an impedance-neutral L-pad for level reduction directly in front of the load.
    ///
    /// The first call uses the labels `"LPad_Rser"` and `"LPad_Rpar"`; further calls
    /// automatically use `"LPad2_Rser"` / `"LPad2_Rpar"` etc., so component names remain unique
    /// within a branch.
    ///
    /// # Errors
    /// Returns an [`LspError`] if `attenuation_db` or `nominal_ohm` is invalid.
    ///
    /// # Examples
    ///
    /// ```
    /// # use filter_design_lsp::{FilterBand, FilterFamily, LcFilter, LcTopology, TerminationSpec};
    /// # let mut filter = LcFilter::design(
    /// #     FilterFamily::Butterworth, 3, FilterBand::Lowpass { cutoff_hz: 1_000.0 },
    /// #     TerminationSpec::VoltageSource { load_ohm: 8.0 }, LcTopology::TSeriesFirst,
    /// # )?;
    /// filter.append_lpad(6.0, 8.0)?;
    /// filter.append_lpad(3.0, 8.0)?;
    /// let labels = filter.component_labels();
    /// assert!(labels.contains(&"LPad_Rser".to_string()));
    /// assert!(labels.contains(&"LPad2_Rpar".to_string()));
    /// assert!(filter.append_lpad(6.0, -8.0).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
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

    /// Appends a parallel RC Zobel network directly in front of the load for impedance
    /// linearisation.
    ///
    /// The first call uses the labels `"Zobel_R"` and `"Zobel_C"`; further calls automatically
    /// use `"Zobel2_R"` / `"Zobel2_C"` etc.
    ///
    /// # Errors
    /// Returns [`LspError::InvalidComponentValue`] if `r_ohm` or `c_farad` is not finite and
    /// strictly positive.
    ///
    /// # Examples
    ///
    /// ```
    /// # use filter_design_lsp::{FilterBand, FilterFamily, LcFilter, LcTopology, TerminationSpec};
    /// # let mut filter = LcFilter::design(
    /// #     FilterFamily::Butterworth, 3, FilterBand::Lowpass { cutoff_hz: 1_000.0 },
    /// #     TerminationSpec::VoltageSource { load_ohm: 8.0 }, LcTopology::TSeriesFirst,
    /// # )?;
    /// filter.append_zobel(8.0, 4.7e-6)?;
    /// filter.append_zobel(8.0, 4.7e-6)?;
    /// let labels = filter.component_labels();
    /// assert!(labels.contains(&"Zobel_R".to_string()));
    /// assert!(labels.contains(&"Zobel2_C".to_string()));
    /// assert!(filter.append_zobel(0.0, 1e-6).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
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

    /// Appends a shunt series-RLC absorber (notch) circuit (e.g. for impedance linearisation
    /// at the driver $f_s$) directly in front of the load (`"Notch_R"`, `"Notch_L"`,
    /// `"Notch_C"`).
    ///
    /// # Errors
    /// Returns [`LspError::InvalidComponentValue`] if a value is not finite and strictly
    /// positive.
    ///
    /// # Examples
    ///
    /// ```
    /// # use filter_design_lsp::{FilterBand, FilterFamily, LcFilter, LcTopology, TerminationSpec};
    /// # let mut filter = LcFilter::design(
    /// #     FilterFamily::Butterworth, 3, FilterBand::Lowpass { cutoff_hz: 1_000.0 },
    /// #     TerminationSpec::VoltageSource { load_ohm: 8.0 }, LcTopology::TSeriesFirst,
    /// # )?;
    /// filter.append_series_notch(2.0, 1e-3, 20e-6)?;
    /// assert!(filter.component_labels().contains(&"Notch_L".to_string()));
    /// assert!(filter.append_series_notch(2.0, 0.0, 20e-6).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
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

    /// Appends an exactly dimensioned notch circuit that fully compensates the mechanical
    /// driver impedance peak ([`DriverResonance`]) at $f_s$:
    /// $R = R_e (1 + R_e / R_{\text{es}})$, $L = R_e^2 C_{\text{mes}}$,
    /// $C = L_{\text{ces}} / R_e^2$.
    ///
    /// The parallel connection of `Z_driver`
    /// ($R_e + R_{\text{es}} \parallel L_{\text{ces}} \parallel C_{\text{mes}}$) and this notch
    /// yields exactly $R_e$, independent of frequency.
    ///
    /// # Errors
    /// Returns [`LspError::InvalidComponentValue`] if `re_ohm` or a resonance parameter is not
    /// finite and strictly positive.
    ///
    /// # Examples
    ///
    /// ```
    /// # use filter_design_lsp::{FilterBand, FilterFamily, LcFilter, LcTopology, TerminationSpec};
    /// # let mut filter = LcFilter::design(
    /// #     FilterFamily::Butterworth, 3, FilterBand::Lowpass { cutoff_hz: 1_000.0 },
    /// #     TerminationSpec::VoltageSource { load_ohm: 8.0 }, LcTopology::TSeriesFirst,
    /// # )?;
    /// use filter_design_lsp::DriverResonance;
    ///
    /// let res = DriverResonance::new(30.0, 2e-3, 400e-6)?;
    /// filter.append_driver_resonance_notch(6.0, &res)?;
    /// let labels = filter.component_labels();
    /// assert!(labels.contains(&"Notch_R".to_string()));
    /// assert!(filter.append_driver_resonance_notch(0.0, &res).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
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

    /// Appends a series-connected parallel-RLC trap (resonance notch / break-up trap)
    /// (`"Trap_R"`, `"Trap_L"`, `"Trap_C"`).
    ///
    /// # Errors
    /// Returns [`LspError::InvalidComponentValue`] if a value is not finite and strictly
    /// positive.
    ///
    /// # Examples
    ///
    /// ```
    /// # use filter_design_lsp::{FilterBand, FilterFamily, LcFilter, LcTopology, TerminationSpec};
    /// # let mut filter = LcFilter::design(
    /// #     FilterFamily::Butterworth, 3, FilterBand::Lowpass { cutoff_hz: 1_000.0 },
    /// #     TerminationSpec::VoltageSource { load_ohm: 8.0 }, LcTopology::TSeriesFirst,
    /// # )?;
    /// filter.append_parallel_notch(10.0, 100e-6, 10e-6)?;
    /// assert!(filter.component_labels().contains(&"Trap_C".to_string()));
    /// assert!(filter.append_parallel_notch(10.0, 100e-6, -1.0).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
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

    /// Dimensions and appends a series parallel-RLC trap for centre frequency `center_hz`,
    /// notch depth `attenuation_db` ($> 0$) and quality factor `q_notch` for the nominal load
    /// `load_ohm`.
    ///
    /// # Errors
    /// Returns [`LspError::InvalidComponentValue`] if an argument is not finite and strictly
    /// positive.
    ///
    /// # Examples
    ///
    /// ```
    /// # use filter_design_lsp::{FilterBand, FilterFamily, LcFilter, LcTopology, TerminationSpec};
    /// # let mut filter = LcFilter::design(
    /// #     FilterFamily::Butterworth, 3, FilterBand::Lowpass { cutoff_hz: 1_000.0 },
    /// #     TerminationSpec::VoltageSource { load_ohm: 8.0 }, LcTopology::TSeriesFirst,
    /// # )?;
    /// filter.append_parallel_notch_from_spec(5_000.0, 12.0, 2.0, 8.0)?;
    /// assert_eq!(filter.component_labels().len(), 6);
    /// assert!(filter.append_parallel_notch_from_spec(0.0, 12.0, 2.0, 8.0).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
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

    /// Appends a series baffle-step correction network ($R \parallel L$)
    /// (`"BSC_R"`, `"BSC_L"`).
    ///
    /// # Errors
    /// Returns [`LspError::InvalidComponentValue`] if a value is not finite and strictly
    /// positive.
    ///
    /// # Examples
    ///
    /// ```
    /// # use filter_design_lsp::{FilterBand, FilterFamily, LcFilter, LcTopology, TerminationSpec};
    /// # let mut filter = LcFilter::design(
    /// #     FilterFamily::Butterworth, 3, FilterBand::Lowpass { cutoff_hz: 1_000.0 },
    /// #     TerminationSpec::VoltageSource { load_ohm: 8.0 }, LcTopology::TSeriesFirst,
    /// # )?;
    /// filter.append_baffle_step(4.0, 1e-3)?;
    /// let labels = filter.component_labels();
    /// assert!(labels.contains(&"BSC_R".to_string()) && labels.contains(&"BSC_L".to_string()));
    /// assert!(filter.append_baffle_step(0.0, 1e-3).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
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

    /// Dimensions and appends a baffle-step correction network ($R \parallel L$) for a baffle
    /// width `baffle_width_m` (in $\text{m}$), step size `step_db` ($> 0\,\text{dB}$) and
    /// nominal load `load_ohm` ($f_3 = 115 / W$).
    ///
    /// # Errors
    /// Returns [`LspError::InvalidComponentValue`] if an argument is not finite and strictly
    /// positive.
    ///
    /// # Examples
    ///
    /// ```
    /// # use filter_design_lsp::{FilterBand, FilterFamily, LcFilter, LcTopology, TerminationSpec};
    /// # let mut filter = LcFilter::design(
    /// #     FilterFamily::Butterworth, 3, FilterBand::Lowpass { cutoff_hz: 1_000.0 },
    /// #     TerminationSpec::VoltageSource { load_ohm: 8.0 }, LcTopology::TSeriesFirst,
    /// # )?;
    /// filter.append_baffle_step_for_width(0.25, 4.0, 8.0)?;
    /// assert!(filter.component_labels().contains(&"BSC_L".to_string()));
    /// assert!(filter.append_baffle_step_for_width(-0.25, 4.0, 8.0).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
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

    /// Appends a passive, constant-resistance bridged-T all-pass of second order
    /// (`Z_in(jω) ≡ nominal_ohm`, `|H(jω)| ≡ 1`, `∠H(f0) = -180°`)
    /// (`"BT_C1"`, `"BT_C2"`, `"BT_Lsh"`, optionally `"BT_Csh"` for `Q > 1`, `"BT_Lbr"`).
    ///
    /// Passively realisable without a transformer for quality factors $Q \ge 1$.
    ///
    /// # Errors
    /// Returns [`LspError::InvalidComponentValue`] if `center_hz` or `nominal_ohm` is not
    /// finite and strictly positive, or if `q < 1` or not finite.
    ///
    /// # Examples
    ///
    /// ```
    /// # use filter_design_lsp::{FilterBand, FilterFamily, LcFilter, LcTopology, TerminationSpec};
    /// # let mut filter = LcFilter::design(
    /// #     FilterFamily::Butterworth, 3, FilterBand::Lowpass { cutoff_hz: 1_000.0 },
    /// #     TerminationSpec::VoltageSource { load_ohm: 8.0 }, LcTopology::TSeriesFirst,
    /// # )?;
    /// filter.append_bridged_t_allpass(2_000.0, 2.0, 8.0)?;
    /// assert!(filter.component_labels().contains(&"BT_Csh".to_string()));
    /// assert!(filter.append_bridged_t_allpass(2_000.0, 0.5, 8.0).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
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

    /// Returns `(V_load / V_source, Z_in)` at frequency `freq_hz` in $\text{Hz}$.
    ///
    /// Exact transmission zeros (short circuit in a shunt arm or open circuit in a series arm)
    /// are handled cleanly without producing `NaN`.
    ///
    /// # Examples
    ///
    /// ```
    /// # use filter_design_lsp::{FilterBand, FilterFamily, LcFilter, LcTopology, TerminationSpec};
    /// # let filter = LcFilter::design(
    /// #     FilterFamily::Butterworth, 3, FilterBand::Lowpass { cutoff_hz: 1_000.0 },
    /// #     TerminationSpec::VoltageSource { load_ohm: 8.0 }, LcTopology::TSeriesFirst,
    /// # )?;
    /// let (h, z_in) = filter.eval_port_hz(1_000.0);
    /// assert!(h.is_finite() && z_in.is_finite());
    /// // At DC the singly terminated ladder is transparent and loads the source with R_L.
    /// let (h0, z0) = filter.eval_port_hz(0.0);
    /// assert!((h0.re - 1.0).abs() < 1e-9);
    /// assert!((z0.re - 8.0).abs() < 1e-6);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn eval_port_hz(&self, freq_hz: f64) -> (Complex64, Complex64) {
        self.eval_port_inner(freq_hz, self.termination.source_ohm())
    }

    /// Allocation-free bus evaluation `(V_load / V_in, Z_in)` directly at the filter input
    /// terminals (without the upstream source resistance $R_S$).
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

    /// Complex voltage transfer ratio $H(j\omega) = V_{\text{load}} / V_{\text{source}}$.
    ///
    /// # Examples
    ///
    /// ```
    /// # use filter_design_lsp::{FilterBand, FilterFamily, LcFilter, LcTopology, TerminationSpec};
    /// # let filter = LcFilter::design(
    /// #     FilterFamily::Butterworth, 3, FilterBand::Lowpass { cutoff_hz: 1_000.0 },
    /// #     TerminationSpec::VoltageSource { load_ohm: 8.0 }, LcTopology::TSeriesFirst,
    /// # )?;
    /// let h = filter.transfer_function_hz(100.0);
    /// assert!((h.norm() - 1.0).abs() < 0.01); // passband
    /// assert!(filter.transfer_function_hz(20_000.0).norm() < 0.01); // stopband
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn transfer_function_hz(&self, freq_hz: f64) -> Complex64 {
        self.eval_port_hz(freq_hz).0
    }

    /// Voltage transfer gain $20\log_{10}|V_{\text{load}} / V_{\text{source}}|$ in
    /// $\text{dB}$.
    ///
    /// # Examples
    ///
    /// ```
    /// # use filter_design_lsp::{FilterBand, FilterFamily, LcFilter, LcTopology, TerminationSpec};
    /// # let filter = LcFilter::design(
    /// #     FilterFamily::Butterworth, 3, FilterBand::Lowpass { cutoff_hz: 1_000.0 },
    /// #     TerminationSpec::VoltageSource { load_ohm: 8.0 }, LcTopology::TSeriesFirst,
    /// # )?;
    /// assert!(filter.voltage_gain_db_hz(10.0).abs() < 0.01);
    /// assert!((filter.voltage_gain_db_hz(1_000.0) + 3.01).abs() < 0.05);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn voltage_gain_db_hz(&self, freq_hz: f64) -> f64 {
        mag_to_db(self.transfer_function_hz(freq_hz).norm())
    }

    /// Power-transmission parameter $S_{21}$ in $\text{dB}$.
    ///
    /// For [`TerminationSpec::DoublyTerminated`] the actual transducer power gain
    /// $|S_{21}(\omega)|^2 = P_{\text{load}}(\omega) / P_{\text{avail}}$ with respect to
    /// `self.load` is evaluated (for a resistive nominal load $R_L$ identical to
    /// $2\sqrt{R_S / R_L}\,|V_{\text{load}} / V_{\text{source}}|$).
    /// For [`TerminationSpec::VoltageSource`], $S_{21}$ equals the voltage gain
    /// `voltage_gain_db_hz`.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design_lsp::{FilterBand, FilterFamily, LcFilter, LcTopology, TerminationSpec};
    ///
    /// let filter = LcFilter::design(
    ///     FilterFamily::Butterworth, 3, FilterBand::Lowpass { cutoff_hz: 1_000.0 },
    ///     TerminationSpec::DoublyTerminated { source_ohm: 50.0, load_ohm: 50.0 },
    ///     LcTopology::TSeriesFirst,
    /// )?;
    /// assert!(filter.s21_transducer_db_hz(10.0).abs() < 0.01);
    /// assert!((filter.s21_transducer_db_hz(1_000.0) + 3.01).abs() < 0.05);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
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

    /// Complex input impedance $Z_{\text{in}}(j\omega)$ at the input terminals (excluding
    /// $R_S$) in $\Omega$.
    ///
    /// # Examples
    ///
    /// ```
    /// # use filter_design_lsp::{FilterBand, FilterFamily, LcFilter, LcTopology, TerminationSpec};
    /// # let filter = LcFilter::design(
    /// #     FilterFamily::Butterworth, 3, FilterBand::Lowpass { cutoff_hz: 1_000.0 },
    /// #     TerminationSpec::VoltageSource { load_ohm: 8.0 }, LcTopology::TSeriesFirst,
    /// # )?;
    /// let z = filter.input_impedance_hz(10.0);
    /// assert!((z.norm() - 8.0).abs() < 0.1);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn input_impedance_hz(&self, freq_hz: f64) -> Complex64 {
        self.eval_port_hz(freq_hz).1
    }

    /// Input reflection coefficient $S_{11}$ in $\text{dB}$ relative to
    /// `termination.reference_impedance_ohm()`.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design_lsp::{FilterBand, FilterFamily, LcFilter, LcTopology, TerminationSpec};
    ///
    /// let filter = LcFilter::design(
    ///     FilterFamily::Butterworth, 3, FilterBand::Lowpass { cutoff_hz: 1_000.0 },
    ///     TerminationSpec::DoublyTerminated { source_ohm: 50.0, load_ohm: 50.0 },
    ///     LcTopology::TSeriesFirst,
    /// )?;
    /// // Well matched in the passband, almost total reflection far into the stopband.
    /// assert!(filter.s11_return_loss_db_hz(10.0) < -30.0);
    /// assert!(filter.s11_return_loss_db_hz(50_000.0) > -1.0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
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

                // Compensate the reference level at a suitable passband frequency (DC/Nyquist/centre) against the
                // even-order -Rp dB offset of cheb1ap/ellipap.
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
        // 1. Zobel compensation exactly linearises the voice coil (Re = 8 Ohm, Le = 1.2 mH).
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

        // 2. L-pad (-6 dB at 8 Ohm): keeps Zin == 8 Ohm and lowers the level by exactly -6 dB.
        let mut lpad_only = LcFilter {
            termination: TerminationSpec::VoltageSource { load_ohm: 8.0 },
            stages: Vec::new(),
            load: LoadModel::resistive(8.0).unwrap(),
        };
        lpad_only.append_lpad(6.0, 8.0).unwrap();
        assert_abs_diff_eq!(lpad_only.input_impedance_hz(1_000.0).re, 8.0, epsilon = 1e-12);
        assert_abs_diff_eq!(lpad_only.voltage_gain_db_hz(1_000.0), -6.0, epsilon = 1e-12);

        // 3. Losses increase the passband insertion loss while |S11| <= 1 stays passive.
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

        // 1. Odd orders: both TSeriesFirst and PiShuntFirst must work exactly for R_L > R_S and R_L < R_S.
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

                    // DC input impedance must equal load_ohm exactly.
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
                        // Feldtkeller power conservation in the lossless two-port: |S11|^2 + |S21|^2 == 1
                        let s11_lin = 10.0_f64.powf(lc.s11_return_loss_db_hz(f) / 10.0);
                        let s21_lin = 10.0_f64.powf(lc.s21_transducer_db_hz(f) / 10.0);
                        assert_abs_diff_eq!(s11_lin + s21_lin, 1.0, epsilon = 1e-9);
                    }
                }
            }
        }

        // 2. Even orders without transformer: R_L > R_S -> TSeriesFirst ok, PiShuntFirst rejected (and vice versa).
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

        // 3. Repeated append_zobel / append_lpad produce unique component labels.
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

        // 4. Cascading without prefixes explicitly rejects duplicate labels.
        let dup_err = bw4_up.cascade(&bw4_up, "", "");
        assert!(matches!(dup_err, Err(LspError::DuplicateComponentLabel(_))));
    }

    #[test]
    fn leach_eddy_bass_reflex_and_scaled_inductor_losses_are_physical() {
        // 1) Inductance-proportional coil losses.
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

        // 2) Passivity and conjugate symmetry for Leach & EddyLr2.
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

        // 3) Bass-reflex double hump: Small (1973) f_L * f_H ≈ f_s * f_B and a dip at f_B.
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
        assert_eq!(peaks.len(), 2, "expected double hump, found: {peaks:?}");
        let f_l = peaks[0];
        let f_h = peaks[1];
        assert!(f_l < fb_hz && fb_hz < f_h);
        let rel_prod_err = ((f_l * f_h) - (fs_hz * fb_hz)).abs() / (fs_hz * fb_hz);
        assert!(
            rel_prod_err < 0.02,
            "Small identity violated: f_L={f_l:.2}, f_H={f_h:.2}, rel_err={rel_prod_err:.4}"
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

        // A lossless port exactly at f_B yields Z_driver = R_e (without NaN).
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

        // The series notch compensates the mechanical driver resonance exactly to Re.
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

        // The parallel-RLC trap achieves exactly the specified attenuation at f0.
        let mut trap = LcFilter {
            termination: TerminationSpec::VoltageSource { load_ohm: 8.0 },
            stages: Vec::new(),
            load: LoadModel::resistive(8.0).unwrap(),
        };
        trap.append_parallel_notch_from_spec(4_000.0, 10.0, 3.0, 8.0)
            .unwrap();
        assert_abs_diff_eq!(trap.voltage_gain_db_hz(4_000.0), -10.0, epsilon = 1e-10);
        assert!(trap.voltage_gain_db_hz(200.0) > -0.01);

        // Baffle step: 0 dB at DC, -step_db at HF, -step_db/2 at f3 = 115 / W.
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

        // Passive constant-resistance bridged-T all-pass (Q = 1 and Q = 2).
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

        // Schematics can also be generated for bridged-T without panicking.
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
