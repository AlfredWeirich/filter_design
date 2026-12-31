//! Parallel multi-way and three-way loudspeaker crossover simulator.
//!
//! Connects a real amplifier source ($V_{\text{amp,rms}}$, output resistance $R_{\text{amp}}$)
//! to any number of parallel [`CrossoverWay`] branches (e.g. woofer, midrange,
//! tweeter) and computes the total admittance, bus voltage, amplifier current, the phase-correct
//! total sum, and complete power and loss balances.

use core::f64::consts::{SQRT_2, TAU};
use num_complex::Complex64;

use filter_design::{FilterError, log_freq_grid, mag_to_db};

use crate::error::{LspError, LspResult};
use crate::io::FrdCurve;
use crate::lc::{LcFilter, LcTopology, TerminationSpec};
use crate::prototypes::FilterFamily;
use crate::sim::ac_branch::{BranchAcSnapshot, solve_branch_at_bus_hz};
use crate::transform::FilterBand;

/// Standard measurement voltage for loudspeaker sensitivity ratings ($\text{dB SPL} @ 2.83\,\text{V}_{\text{rms}} / 1\,\text{m}$).
pub const SPL_REF_VOLTAGE_RMS: f64 = 2.83;

/// Assumed speed of sound in air at $20\,^\circ\text{C}$, in $\text{m/s}$.
pub const SPEED_OF_SOUND_MPS: f64 = 343.0;

/// Intrinsic complex sound-pressure frequency response of a driver at $2.83\,\text{V}_{\text{rms}} / 1\,\text{m}$.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub enum DriverResponse {
    /// Ideal, zero-phase driver with a constant sensitivity in $\text{dB SPL}$.
    IdealFlat {
        /// Sensitivity in $\text{dB SPL} @ 2.83\,\text{V}_{\text{rms}} / 1\,\text{m}$.
        sensitivity_db: f64,
    },
    /// Measured complex frequency response loaded from an `.frd` file.
    MeasuredFrd(FrdCurve),
}

/// Acoustic description of a single crossover branch (intrinsic response and mounting geometry).
#[derive(Debug, Clone, PartialEq)]
pub struct DriverAcoustics {
    /// Complex driver frequency response at $2.83\,\text{V}_{\text{rms}} / 1\,\text{m}$.
    pub response: DriverResponse,
    /// Acoustic depth offset in $\text{mm}$ (`> 0` = acoustic centre further behind the baffle).
    pub acoustic_offset_mm: f64,
    /// Vertical position of the acoustic centre relative to the reference axis in $\text{mm}$ (`> 0` = above).
    pub vertical_pos_mm: f64,
}

impl DriverAcoustics {
    /// Creates an ideal, flat driver model with the given sensitivity and depth offset.
    ///
    /// # Arguments
    /// * `sensitivity_db` - Sensitivity in $\text{dB SPL} @ 2.83\,\text{V} / 1\,\text{m}$.
    /// * `acoustic_offset_mm` - Acoustic depth offset in $\text{mm}$.
    ///
    /// # Errors
    /// Returns [`LspError::InvalidComponentValue`] if either argument is not finite.
///
/// # Examples
///
/// ```
/// use filter_design_lsp::sim::{DriverAcoustics, DriverResponse};
/// let a = DriverAcoustics::ideal_flat(90.0, 15.0)?;
/// assert_eq!(a.response, DriverResponse::IdealFlat { sensitivity_db: 90.0 });
/// assert_eq!(a.acoustic_offset_mm, 15.0);
/// assert_eq!(a.vertical_pos_mm, 0.0);
/// // Non-finite inputs are rejected.
/// assert!(DriverAcoustics::ideal_flat(f64::NAN, 0.0).is_err());
/// assert!(DriverAcoustics::ideal_flat(90.0, f64::INFINITY).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn ideal_flat(sensitivity_db: f64, acoustic_offset_mm: f64) -> LspResult<Self> {
        if !sensitivity_db.is_finite() {
            return Err(LspError::InvalidComponentValue {
                name: "sensitivity_db",
                value: sensitivity_db,
            });
        }
        if !acoustic_offset_mm.is_finite() {
            return Err(LspError::InvalidComponentValue {
                name: "acoustic_offset_mm",
                value: acoustic_offset_mm,
            });
        }
        Ok(Self {
            response: DriverResponse::IdealFlat { sensitivity_db },
            acoustic_offset_mm,
            vertical_pos_mm: 0.0,
        })
    }

    /// Creates an acoustic driver model from a measured `.frd` curve (zero offsets).
///
/// # Examples
///
/// ```
/// use filter_design_lsp::io::FrdCurve;
/// use filter_design_lsp::sim::{DriverAcoustics, DriverResponse};
/// let curve = FrdCurve::new(
///     vec![20.0, 1_000.0, 20_000.0],
///     vec![90.0, 90.0, 90.0],
///     Some(vec![0.0, 0.0, 0.0]),
/// )?;
/// let a = DriverAcoustics::measured_frd(curve);
/// assert!(matches!(a.response, DriverResponse::MeasuredFrd(_)));
/// assert_eq!(a.acoustic_offset_mm, 0.0);
/// assert_eq!(a.vertical_pos_mm, 0.0);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn measured_frd(curve: FrdCurve) -> Self {
        Self {
            response: DriverResponse::MeasuredFrd(curve),
            acoustic_offset_mm: 0.0,
            vertical_pos_mm: 0.0,
        }
    }

    /// Sets the vertical driver position on the baffle in $\text{mm}$.
    ///
    /// # Errors
    /// Returns [`LspError::InvalidComponentValue`] if the value is not finite.
///
/// # Examples
///
/// ```
/// use filter_design_lsp::sim::DriverAcoustics;
/// let a = DriverAcoustics::ideal_flat(90.0, 0.0)?.with_vertical_pos_mm(-70.0)?;
/// assert_eq!(a.vertical_pos_mm, -70.0);
/// assert!(DriverAcoustics::ideal_flat(90.0, 0.0)?.with_vertical_pos_mm(f64::NAN).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn with_vertical_pos_mm(mut self, vertical_pos_mm: f64) -> LspResult<Self> {
        if !vertical_pos_mm.is_finite() {
            return Err(LspError::InvalidComponentValue {
                name: "vertical_pos_mm",
                value: vertical_pos_mm,
            });
        }
        self.vertical_pos_mm = vertical_pos_mm;
        Ok(self)
    }

    /// Sets the acoustic depth offset in $\text{mm}$ (`> 0` = set back).
    ///
    /// # Errors
    /// Returns [`LspError::InvalidComponentValue`] if the value is not finite.
///
/// # Examples
///
/// ```
/// use filter_design_lsp::sim::DriverAcoustics;
/// let a = DriverAcoustics::ideal_flat(90.0, 0.0)?.with_acoustic_offset_mm(25.0)?;
/// assert_eq!(a.acoustic_offset_mm, 25.0);
/// assert!(DriverAcoustics::ideal_flat(90.0, 0.0)?.with_acoustic_offset_mm(f64::NAN).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn with_acoustic_offset_mm(mut self, acoustic_offset_mm: f64) -> LspResult<Self> {
        if !acoustic_offset_mm.is_finite() {
            return Err(LspError::InvalidComponentValue {
                name: "acoustic_offset_mm",
                value: acoustic_offset_mm,
            });
        }
        self.acoustic_offset_mm = acoustic_offset_mm;
        Ok(self)
    }
}

/// Evaluation of the acoustic phase tracking and reverse-null depth of two adjacent ways.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CrossoverPairAlignment {
    /// Nominal crossover frequency in $\text{Hz}$.
    pub crossover_hz: f64,
    /// Frequency within the analysed band at which both ways give the same SPL (if any).
    pub equal_spl_freq_hz: Option<f64>,
    /// Sound pressure level of the lower way at `crossover_hz` in $\text{dB SPL}$.
    pub low_spl_db_at_xo: f64,
    /// Sound pressure level of the upper way at `crossover_hz` in $\text{dB SPL}$.
    pub high_spl_db_at_xo: f64,
    /// Summed level of both ways at `crossover_hz` in $\text{dB SPL}$.
    pub sum_spl_db_at_xo: f64,
    /// Phase difference $(\phi_{\text{high}} - \phi_{\text{low}})$ at `crossover_hz`, wrapped to $(-180^\circ, 180^\circ]$.
    pub phase_diff_deg_at_xo: f64,
    /// RMS of the phase difference over the analysed band, in degrees ($^\circ$).
    pub rms_phase_error_deg: f64,
    /// Maximum absolute phase difference within the analysed band, in degrees ($^\circ$).
    pub max_phase_error_deg: f64,
    /// Summed level with the upper way polarity-reversed (reverse null) at `crossover_hz` in $\text{dB SPL}$.
    pub reverse_null_spl_db_at_xo: f64,
    /// Depth of the reverse null at `crossover_hz` in $\text{dB}$ (clamped to `[0, 140]`).
    pub reverse_null_depth_db_at_xo: f64,
    /// Frequency of the deepest reverse null within the analysed band in $\text{Hz}$.
    pub deepest_reverse_null_freq_hz: f64,
    /// Maximum reverse-null depth within the analysed band in $\text{dB}$.
    pub max_reverse_null_depth_db: f64,
}

pub(crate) fn validate_radiation_params(angle_deg: f64, distance_m: f64) -> LspResult<()> {
    if !angle_deg.is_finite() {
        return Err(LspError::InvalidComponentValue {
            name: "angle_deg",
            value: angle_deg,
        });
    }
    if !distance_m.is_finite() || distance_m <= 0.05 {
        return Err(LspError::InvalidComponentValue {
            name: "distance_m",
            value: distance_m,
        });
    }
    Ok(())
}

fn wrap_deg_180(deg: f64) -> f64 {
    let mut w = (deg + 180.0).rem_euclid(360.0) - 180.0;
    if w <= -180.0 {
        w += 360.0;
    }
    w
}

pub(crate) fn eval_way_acoustic_pressure(
    polarity: Polarity,
    acoustics: &DriverAcoustics,
    v_load_rms: Complex64,
    freq_hz: f64,
    angle_deg: f64,
    distance_m: f64,
) -> LspResult<Complex64> {
    if !freq_hz.is_finite() || freq_hz <= 0.0 {
        return Err(FilterError::InvalidAnalogFrequency(freq_hz).into());
    }
    validate_radiation_params(angle_deg, distance_m)?;

    let theta = angle_deg.to_radians();
    let y_mic = distance_m * theta.sin();
    let z_mic = distance_m * theta.cos();
    let y_drv = acoustics.vertical_pos_mm * 1e-3;
    let z_drv = -acoustics.acoustic_offset_mm * 1e-3;
    let r_drv = ((y_mic - y_drv).powi(2) + (z_mic - z_drv).powi(2))
        .sqrt()
        .max(1e-6);

    // Relative propagation delay / distance coupling with respect to (distance_m, 1 m reference level).
    let delta_t = (r_drv - distance_m) / SPEED_OF_SOUND_MPS;
    let g_prop = (1.0 / r_drv) * Complex64::from_polar(1.0, -TAU * freq_hz * delta_t);

    let a_drv = match &acoustics.response {
        DriverResponse::IdealFlat { sensitivity_db } => {
            Complex64::new(10.0_f64.powf(*sensitivity_db / 20.0), 0.0)
        }
        DriverResponse::MeasuredFrd(frd) => frd.response_at_hz(freq_hz, 0.0),
    };

    let u_drive = polarity.sign() * (v_load_rms / SPL_REF_VOLTAGE_RMS);
    Ok(u_drive * a_drv * g_prop)
}

/// Electrical connection polarity of a loudspeaker branch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Polarity {
    /// In-phase connection (`+1`).
    Normal,
    /// Reversed connection (`-1`, e.g. the midrange of a 12 dB/oct LR2 crossover).
    Inverted,
}

impl Polarity {
    /// Sign factor: `+1.0` for [`Polarity::Normal`], `-1.0` for [`Polarity::Inverted`].
///
/// # Examples
///
/// ```
/// use filter_design_lsp::sim::Polarity;
/// assert_eq!(Polarity::Normal.sign(), 1.0);
/// assert_eq!(Polarity::Inverted.sign(), -1.0);
/// ```
    #[inline]
    pub fn sign(self) -> f64 {
        match self {
            Self::Normal => 1.0,
            Self::Inverted => -1.0,
        }
    }
}

/// Construction of a passive midrange band-pass in a three-way crossover.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MidrangeBandpassKind {
    /// LC band-pass network obtained directly via the `lp2bp` transformation.
    DirectBandpass,
    /// Common practical cascade of a passive high-pass (`low_hz`) and low-pass (`high_hz`).
    CascadedHighLow,
}

/// Designs a passive midrange band-pass filter for a voltage source (`VoltageSource`).
///
/// # Arguments
/// * `family` - Filter family (e.g. Linkwitz-Riley).
/// * `order` - Filter order of each section.
/// * `low_hz` / `high_hz` - Lower and upper band edges in $\text{Hz}$.
/// * `load_ohm` - Driver load resistance in $\Omega$.
/// * `kind` - Direct band-pass or cascaded high-pass/low-pass.
///
/// # Errors
/// Fails if the band edges are not finite or not `0 < low_hz < high_hz`, if the load is
/// invalid, or if the underlying filter synthesis fails.
///
/// # Examples
///
/// ```
/// use filter_design_lsp::lc::LcFilter;
/// use filter_design_lsp::prototypes::FilterFamily;
/// use filter_design_lsp::sim::{design_midrange_bandpass_lc, MidrangeBandpassKind};
/// let bp: LcFilter = design_midrange_bandpass_lc(
///     FilterFamily::LinkwitzRiley,
///     4,
///     450.0,
///     3_500.0,
///     8.0,
///     MidrangeBandpassKind::CascadedHighLow,
/// )?;
/// // The input impedance in the passband is finite and positive.
/// assert!(bp.input_impedance_hz(1_200.0).norm() > 0.0);
/// // Invalid band edges (low >= high) are rejected.
/// assert!(design_midrange_bandpass_lc(
///     FilterFamily::LinkwitzRiley, 4, 3_500.0, 450.0, 8.0,
///     MidrangeBandpassKind::DirectBandpass,
/// ).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn design_midrange_bandpass_lc(
    family: FilterFamily,
    order: usize,
    low_hz: f64,
    high_hz: f64,
    load_ohm: f64,
    kind: MidrangeBandpassKind,
) -> LspResult<LcFilter> {
    if !low_hz.is_finite() || !high_hz.is_finite() || low_hz <= 0.0 || low_hz >= high_hz {
        return Err(FilterError::InvalidBandEdges { low_hz, high_hz }.into());
    }
    let term = TerminationSpec::VoltageSource { load_ohm };
    term.validate()?;

    match kind {
        MidrangeBandpassKind::DirectBandpass => LcFilter::design(
            family,
            order,
            FilterBand::Bandpass { low_hz, high_hz },
            term,
            LcTopology::TSeriesFirst,
        ),
        MidrangeBandpassKind::CascadedHighLow => {
            let hp = LcFilter::design(
                family,
                order,
                FilterBand::Highpass { cutoff_hz: low_hz },
                term,
                LcTopology::TSeriesFirst,
            )?;
            let lp = LcFilter::design(
                family,
                order,
                FilterBand::Lowpass { cutoff_hz: high_hz },
                term,
                LcTopology::TSeriesFirst,
            )?;
            hp.cascade(&lp, "HP", "LP")
        }
    }
}

/// A single parallel branch of a multi-way crossover.
#[derive(Debug, Clone, PartialEq)]
pub struct CrossoverWay {
    /// Branch name (e.g. `"Woofer"`, `"Midrange"`, `"Tweeter"`).
    pub name: String,
    /// Passive LC filter including losses, L-pad, Zobel network and termination load.
    pub filter: LcFilter,
    /// Electrical polarity of the connected driver.
    pub polarity: Polarity,
    /// Optional acoustic driver model (SPL, `.frd`, depth offset, vertical position).
    pub acoustics: Option<DriverAcoustics>,
}

impl CrossoverWay {
    /// Creates a branch with an explicit polarity (no acoustic model).
///
/// # Examples
///
/// ```
/// # use filter_design_lsp::sim::*;
/// # use filter_design_lsp::lc::{LcFilter, LcTopology, TerminationSpec};
/// # use filter_design_lsp::prototypes::FilterFamily;
/// # use filter_design_lsp::transform::FilterBand;
/// # let term = TerminationSpec::VoltageSource { load_ohm: 8.0 };
/// # let lp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Lowpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// # let hp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Highpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// let way = CrossoverWay::new("Tweeter", hp, Polarity::Inverted);
/// assert_eq!(way.name, "Tweeter");
/// assert_eq!(way.polarity, Polarity::Inverted);
/// assert!(way.acoustics.is_none());
/// # let _ = lp;
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn new(name: impl Into<String>, filter: LcFilter, polarity: Polarity) -> Self {
        Self {
            name: name.into(),
            filter,
            polarity,
            acoustics: None,
        }
    }

    /// Attaches the acoustic driver and mounting model to this branch.
///
/// # Examples
///
/// ```
/// # use filter_design_lsp::sim::*;
/// # use filter_design_lsp::lc::{LcFilter, LcTopology, TerminationSpec};
/// # use filter_design_lsp::prototypes::FilterFamily;
/// # use filter_design_lsp::transform::FilterBand;
/// # let term = TerminationSpec::VoltageSource { load_ohm: 8.0 };
/// # let lp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Lowpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// # let hp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Highpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// let way = CrossoverWay::normal("Woofer", lp)
///     .with_acoustics(DriverAcoustics::ideal_flat(88.0, 0.0)?);
/// assert!(way.acoustics.is_some());
/// # let _ = hp;
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn with_acoustics(mut self, acoustics: DriverAcoustics) -> Self {
        self.acoustics = Some(acoustics);
        self
    }

    /// Creates an in-phase branch ([`Polarity::Normal`]).
///
/// # Examples
///
/// ```
/// # use filter_design_lsp::sim::*;
/// # use filter_design_lsp::lc::{LcFilter, LcTopology, TerminationSpec};
/// # use filter_design_lsp::prototypes::FilterFamily;
/// # use filter_design_lsp::transform::FilterBand;
/// # let term = TerminationSpec::VoltageSource { load_ohm: 8.0 };
/// # let lp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Lowpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// # let hp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Highpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// let way = CrossoverWay::normal("Woofer", lp);
/// assert_eq!(way.polarity, Polarity::Normal);
/// assert_eq!(way.name, "Woofer");
/// # let _ = hp;
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn normal(name: impl Into<String>, filter: LcFilter) -> Self {
        Self::new(name, filter, Polarity::Normal)
    }

    /// Creates a polarity-reversed branch ([`Polarity::Inverted`]).
///
/// # Examples
///
/// ```
/// # use filter_design_lsp::sim::*;
/// # use filter_design_lsp::lc::{LcFilter, LcTopology, TerminationSpec};
/// # use filter_design_lsp::prototypes::FilterFamily;
/// # use filter_design_lsp::transform::FilterBand;
/// # let term = TerminationSpec::VoltageSource { load_ohm: 8.0 };
/// # let lp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Lowpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// # let hp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Highpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// let way = CrossoverWay::inverted("Midrange", hp);
/// assert_eq!(way.polarity, Polarity::Inverted);
/// # let _ = lp;
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn inverted(name: impl Into<String>, filter: LcFilter) -> Self {
        Self::new(name, filter, Polarity::Inverted)
    }
}

/// Parallel multi-way loudspeaker crossover fed by a real amplifier source.
#[derive(Debug, Clone, PartialEq)]
pub struct MultiWayCrossover {
    /// Open-circuit RMS voltage of the amplifier source in $\text{V}_{\text{rms}}$ ($> 0$).
    pub amp_voltage_rms: f64,
    /// Amplifier output impedance including cable resistance in $\Omega$ ($\ge 0$).
    pub amp_output_ohm: f64,
    /// Crossover branches connected in parallel to the amplifier bus.
    pub ways: Vec<CrossoverWay>,
}

impl MultiWayCrossover {
    /// Creates a validated multi-way crossover.
    ///
    /// # Errors
    /// Fails if `amp_voltage_rms` is not finite and positive, if `amp_output_ohm` is not
    /// finite and non-negative, or if `ways` is empty.
///
/// # Examples
///
/// ```
/// # use filter_design_lsp::sim::*;
/// # use filter_design_lsp::lc::{LcFilter, LcTopology, TerminationSpec};
/// # use filter_design_lsp::prototypes::FilterFamily;
/// # use filter_design_lsp::transform::FilterBand;
/// # let term = TerminationSpec::VoltageSource { load_ohm: 8.0 };
/// # let lp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Lowpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// # let hp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Highpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// let ways = vec![CrossoverWay::normal("Woofer", lp), CrossoverWay::normal("Tweeter", hp)];
/// let xo = MultiWayCrossover::new(2.83, 0.05, ways.clone())?;
/// assert_eq!(xo.ways.len(), 2);
/// assert_eq!(xo.amp_output_ohm, 0.05);
/// // Invalid amplifier voltage and empty way lists are rejected.
/// assert!(MultiWayCrossover::new(0.0, 0.05, ways).is_err());
/// assert!(MultiWayCrossover::new(2.83, 0.05, vec![]).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn new(
        amp_voltage_rms: f64,
        amp_output_ohm: f64,
        ways: Vec<CrossoverWay>,
    ) -> LspResult<Self> {
        if !amp_voltage_rms.is_finite() || amp_voltage_rms <= 0.0 {
            return Err(LspError::InvalidComponentValue {
                name: "amp_voltage_rms",
                value: amp_voltage_rms,
            });
        }
        if !amp_output_ohm.is_finite() || amp_output_ohm < 0.0 {
            return Err(LspError::InvalidComponentValue {
                name: "amp_output_ohm",
                value: amp_output_ohm,
            });
        }
        if ways.is_empty() {
            return Err(LspError::SynthesisFailed(
                "Eine Mehrwege-Weiche benötigt mindestens einen Zweig".into(),
            ));
        }
        Ok(Self {
            amp_voltage_rms,
            amp_output_ohm,
            ways,
        })
    }

    /// Convenience constructor for a classic **three-way loudspeaker crossover**
    /// (woofer, midrange, tweeter).
    ///
    /// # Errors
    /// Same validation as [`MultiWayCrossover::new`].
///
/// # Examples
///
/// ```
/// # use filter_design_lsp::sim::*;
/// # use filter_design_lsp::lc::{LcFilter, LcTopology, TerminationSpec};
/// # use filter_design_lsp::prototypes::FilterFamily;
/// # use filter_design_lsp::transform::FilterBand;
/// # let term = TerminationSpec::VoltageSource { load_ohm: 8.0 };
/// # let mk = |band| LcFilter::design(FilterFamily::LinkwitzRiley, 4, band, term, LcTopology::TSeriesFirst);
/// let woofer = mk(FilterBand::Lowpass { cutoff_hz: 400.0 })?;
/// let mid = design_midrange_bandpass_lc(
///     FilterFamily::LinkwitzRiley, 4, 400.0, 4_000.0, 8.0, MidrangeBandpassKind::CascadedHighLow,
/// )?;
/// let tweeter = mk(FilterBand::Highpass { cutoff_hz: 4_000.0 })?;
/// let xo = MultiWayCrossover::three_way(
///     10.0,
///     0.0,
///     CrossoverWay::normal("Woofer", woofer),
///     CrossoverWay::normal("Midrange", mid),
///     CrossoverWay::normal("Tweeter", tweeter),
/// )?;
/// assert_eq!(xo.ways.len(), 3);
/// assert_eq!(xo.ways[1].name, "Midrange");
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn three_way(
        amp_voltage_rms: f64,
        amp_output_ohm: f64,
        woofer: CrossoverWay,
        midrange: CrossoverWay,
        tweeter: CrossoverWay,
    ) -> LspResult<Self> {
        Self::new(amp_voltage_rms, amp_output_ohm, vec![woofer, midrange, tweeter])
    }

    /// Computes all voltages, currents, impedances and losses of the crossover at `freq_hz`.
    ///
    /// # Errors
    /// Fails if `freq_hz` is not finite and positive, if a branch is shorted while the
    /// amplifier is ideal (`R_amp = 0`), or if a branch solve fails.
///
/// # Examples
///
/// ```
/// # use filter_design_lsp::sim::*;
/// # use filter_design_lsp::lc::{LcFilter, LcTopology, TerminationSpec};
/// # use filter_design_lsp::prototypes::FilterFamily;
/// # use filter_design_lsp::transform::FilterBand;
/// # let term = TerminationSpec::VoltageSource { load_ohm: 8.0 };
/// # let lp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Lowpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// # let hp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Highpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// # let xo = MultiWayCrossover::new(
/// #     SPL_REF_VOLTAGE_RMS,
/// #     0.0,
/// #     vec![
/// #         CrossoverWay::normal("Woofer", lp).with_acoustics(DriverAcoustics::ideal_flat(88.0, 0.0)?),
/// #         CrossoverWay::normal("Tweeter", hp).with_acoustics(DriverAcoustics::ideal_flat(88.0, 0.0)?),
/// #     ],
/// # )?;
/// let snap = xo.solve_ac_hz(2_000.0)?;
/// assert_eq!(snap.freq_hz, 2_000.0);
/// assert_eq!(snap.branches.len(), 2);
/// // Ideal source (R_amp = 0): the bus voltage equals the amplifier voltage.
/// assert!((snap.v_bus_rms - snap.v_amp_rms).norm() < 1e-12);
/// // LR4 with correct polarity sums flat (0 dB).
/// assert!(snap.h_sum_db.abs() < 1e-6);
/// assert!(xo.solve_ac_hz(0.0).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn solve_ac_hz(&self, freq_hz: f64) -> LspResult<CrossoverAcSnapshot> {
        if !freq_hz.is_finite() || freq_hz <= 0.0 {
            return Err(FilterError::InvalidAnalogFrequency(freq_hz).into());
        }

        let mut y_total = Complex64::new(0.0, 0.0);
        let mut short_way_count = 0usize;
        let mut way_z_in = Vec::with_capacity(self.ways.len());

        for way in &self.ways {
            let z_in = way.filter.input_impedance_hz(freq_hz);
            if z_in.norm_sqr() <= 1e-60 {
                short_way_count += 1;
            } else {
                y_total += Complex64::new(1.0, 0.0) / z_in;
            }
            way_z_in.push(z_in);
        }

        let v_amp = Complex64::new(self.amp_voltage_rms, 0.0);
        if short_way_count > 0 {
            if self.amp_output_ohm <= 0.0 {
                return Err(LspError::SynthesisFailed(
                    "Kurzschluss (Z_in = 0 Ω) in einem Zweig an idealer Verstärkerquelle (R_amp = 0)"
                        .into(),
                ));
            }
            let z_total = Complex64::new(0.0, 0.0);
            let v_bus = Complex64::new(0.0, 0.0);
            let i_amp = v_amp / self.amp_output_ohm;
            let mut branches = Vec::with_capacity(self.ways.len());
            for (way, z_in) in self.ways.iter().zip(way_z_in) {
                let mut snap = solve_branch_at_bus_hz(&way.filter, freq_hz, v_bus)?;
                if z_in.norm_sqr() <= 1e-60 {
                    snap.i_in_rms = i_amp / (short_way_count as f64);
                }
                branches.push(snap);
            }
            let p_amp_internal_loss_watts = i_amp.norm_sqr() * self.amp_output_ohm;
            let p_amp_total_watts = (v_amp * i_amp.conj()).re;
            return Ok(CrossoverAcSnapshot {
                freq_hz,
                v_amp_rms: v_amp,
                v_bus_rms: v_bus,
                i_amp_rms: i_amp,
                z_total,
                h_sum: Complex64::new(0.0, 0.0),
                h_sum_db: f64::NEG_INFINITY,
                p_amp_total_watts,
                p_amp_internal_loss_watts,
                p_bus_in_watts: 0.0,
                q_bus_in_var: 0.0,
                p_drivers_total_watts: 0.0,
                p_crossover_loss_watts: 0.0,
                efficiency: 0.0,
                branches,
            });
        }

        let z_total = if y_total.norm_sqr() <= 1e-60 {
            Complex64::new(1e30, 0.0)
        } else {
            Complex64::new(1.0, 0.0) / y_total
        };

        // Cancellation-free bus voltage: V_bus = V_amp / (1 + R_amp * Y_total).
        let v_bus = v_amp / (Complex64::new(1.0, 0.0) + y_total * self.amp_output_ohm);

        let mut branches = Vec::with_capacity(self.ways.len());
        let mut i_amp = Complex64::new(0.0, 0.0);
        let mut h_sum = Complex64::new(0.0, 0.0);
        let mut p_drivers_total_watts = 0.0_f64;
        let mut p_crossover_loss_watts = 0.0_f64;

        for way in &self.ways {
            let snap = solve_branch_at_bus_hz(&way.filter, freq_hz, v_bus)?;
            i_amp += snap.i_in_rms;
            h_sum += way.polarity.sign() * (snap.v_load_rms / v_amp);
            p_drivers_total_watts += snap.p_load_watts;
            p_crossover_loss_watts += snap.p_loss_components_watts;
            branches.push(snap);
        }

        let s_bus = v_bus * i_amp.conj();
        let p_bus_in_watts = s_bus.re;
        let q_bus_in_var = s_bus.im;
        let p_amp_internal_loss_watts = i_amp.norm_sqr() * self.amp_output_ohm;
        let p_amp_total_watts = (v_amp * i_amp.conj()).re;
        let efficiency = if p_bus_in_watts > 0.0 {
            (p_drivers_total_watts / p_bus_in_watts).clamp(0.0, 1.0)
        } else {
            0.0
        };

        Ok(CrossoverAcSnapshot {
            freq_hz,
            v_amp_rms: v_amp,
            v_bus_rms: v_bus,
            i_amp_rms: i_amp,
            z_total,
            h_sum,
            h_sum_db: mag_to_db(h_sum.norm()),
            p_amp_total_watts,
            p_amp_internal_loss_watts,
            p_bus_in_watts,
            q_bus_in_var,
            p_drivers_total_watts,
            p_crossover_loss_watts,
            efficiency,
            branches,
        })
    }

    /// Simulates a complete frequency sweep over `freqs_hz`.
    ///
    /// # Errors
    /// Fails if any frequency is invalid (see [`MultiWayCrossover::solve_ac_hz`]).
///
/// # Examples
///
/// ```
/// # use filter_design_lsp::sim::*;
/// # use filter_design_lsp::lc::{LcFilter, LcTopology, TerminationSpec};
/// # use filter_design_lsp::prototypes::FilterFamily;
/// # use filter_design_lsp::transform::FilterBand;
/// # let term = TerminationSpec::VoltageSource { load_ohm: 8.0 };
/// # let lp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Lowpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// # let hp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Highpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// # let xo = MultiWayCrossover::new(
/// #     SPL_REF_VOLTAGE_RMS,
/// #     0.0,
/// #     vec![
/// #         CrossoverWay::normal("Woofer", lp).with_acoustics(DriverAcoustics::ideal_flat(88.0, 0.0)?),
/// #         CrossoverWay::normal("Tweeter", hp).with_acoustics(DriverAcoustics::ideal_flat(88.0, 0.0)?),
/// #     ],
/// # )?;
/// let sweep = xo.simulate_sweep(&[100.0, 1_000.0, 10_000.0])?;
/// assert_eq!(sweep.freqs_hz.len(), 3);
/// assert_eq!(sweep.snapshots.len(), 3);
/// assert_eq!(sweep.way_names, vec!["Woofer".to_string(), "Tweeter".to_string()]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn simulate_sweep(&self, freqs_hz: &[f64]) -> LspResult<CrossoverSweepResult> {
        let mut snapshots = Vec::with_capacity(freqs_hz.len());
        for &f in freqs_hz {
            snapshots.push(self.solve_ac_hz(f)?);
        }
        Ok(CrossoverSweepResult {
            way_names: self.ways.iter().map(|w| w.name.clone()).collect(),
            freqs_hz: freqs_hz.to_vec(),
            snapshots,
            way_polarities: self.ways.iter().map(|w| w.polarity).collect(),
            way_acoustics: self.ways.iter().map(|w| w.acoustics.clone()).collect(),
        })
    }

    /// Complex acoustic sound-pressure amplitude of a single branch (relative to $1\,\text{m} / 2.83\,\text{V}_{\text{rms}}$).
    ///
    /// # Errors
    /// Fails on an out-of-range `way_idx`, a branch without acoustic model, or invalid
    /// frequency, angle or distance (`distance_m` must exceed `0.05`).
///
/// # Examples
///
/// ```
/// # use filter_design_lsp::sim::*;
/// # use filter_design_lsp::lc::{LcFilter, LcTopology, TerminationSpec};
/// # use filter_design_lsp::prototypes::FilterFamily;
/// # use filter_design_lsp::transform::FilterBand;
/// # let term = TerminationSpec::VoltageSource { load_ohm: 8.0 };
/// # let lp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Lowpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// # let hp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Highpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// # let xo = MultiWayCrossover::new(
/// #     SPL_REF_VOLTAGE_RMS,
/// #     0.0,
/// #     vec![
/// #         CrossoverWay::normal("Woofer", lp).with_acoustics(DriverAcoustics::ideal_flat(88.0, 0.0)?),
/// #         CrossoverWay::normal("Tweeter", hp).with_acoustics(DriverAcoustics::ideal_flat(88.0, 0.0)?),
/// #     ],
/// # )?;
/// let p = xo.way_acoustic_pressure_hz(0, 200.0, 0.0, 1.0)?;
/// // Passband of the woofer: |p| ~ 10^(88/20).
/// assert!((p.norm() / 10f64.powf(88.0 / 20.0) - 1.0).abs() < 0.01);
/// // Out-of-range way index is an error.
/// assert!(xo.way_acoustic_pressure_hz(5, 200.0, 0.0, 1.0).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn way_acoustic_pressure_hz(
        &self,
        way_idx: usize,
        freq_hz: f64,
        angle_deg: f64,
        distance_m: f64,
    ) -> LspResult<Complex64> {
        let way = self.ways.get(way_idx).ok_or(LspError::WayIndexOutOfBounds {
            index: way_idx,
            num_ways: self.ways.len(),
        })?;
        let acoustics = way.acoustics.as_ref().ok_or_else(|| {
            LspError::SynthesisFailed(format!(
                "Zweig '{}' besitzt kein akustisches Treibermodell (acoustics = None)",
                way.name
            ))
        })?;
        let snap = self.solve_ac_hz(freq_hz)?;
        eval_way_acoustic_pressure(
            way.polarity,
            acoustics,
            snap.branches[way_idx].v_load_rms,
            freq_hz,
            angle_deg,
            distance_m,
        )
    }

    /// Acoustic sound pressure level of a single branch in $\text{dB SPL}$.
    ///
    /// # Errors
    /// See [`MultiWayCrossover::way_acoustic_pressure_hz`].
///
/// # Examples
///
/// ```
/// # use filter_design_lsp::sim::*;
/// # use filter_design_lsp::lc::{LcFilter, LcTopology, TerminationSpec};
/// # use filter_design_lsp::prototypes::FilterFamily;
/// # use filter_design_lsp::transform::FilterBand;
/// # let term = TerminationSpec::VoltageSource { load_ohm: 8.0 };
/// # let lp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Lowpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// # let hp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Highpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// # let xo = MultiWayCrossover::new(
/// #     SPL_REF_VOLTAGE_RMS,
/// #     0.0,
/// #     vec![
/// #         CrossoverWay::normal("Woofer", lp).with_acoustics(DriverAcoustics::ideal_flat(88.0, 0.0)?),
/// #         CrossoverWay::normal("Tweeter", hp).with_acoustics(DriverAcoustics::ideal_flat(88.0, 0.0)?),
/// #     ],
/// # )?;
/// let spl = xo.way_spl_db_hz(0, 200.0, 0.0, 1.0)?;
/// assert!((spl - 88.0).abs() < 0.1);
/// // At the LR4 crossover point each way is 6 dB down.
/// let at_xo = xo.way_spl_db_hz(0, 2_000.0, 0.0, 1.0)?;
/// assert!((at_xo - 82.0).abs() < 0.1);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn way_spl_db_hz(
        &self,
        way_idx: usize,
        freq_hz: f64,
        angle_deg: f64,
        distance_m: f64,
    ) -> LspResult<f64> {
        let p = self.way_acoustic_pressure_hz(way_idx, freq_hz, angle_deg, distance_m)?;
        Ok(mag_to_db(p.norm()))
    }

    /// Complex acoustic total of all branches, taking into account
    /// sensitivity, `.frd` response, polarity, depth offset and vertical radiation angle.
    ///
    /// # Errors
    /// Fails if any branch lacks an acoustic model or on invalid frequency/angle/distance.
///
/// # Examples
///
/// ```
/// # use filter_design_lsp::sim::*;
/// # use filter_design_lsp::lc::{LcFilter, LcTopology, TerminationSpec};
/// # use filter_design_lsp::prototypes::FilterFamily;
/// # use filter_design_lsp::transform::FilterBand;
/// # let term = TerminationSpec::VoltageSource { load_ohm: 8.0 };
/// # let lp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Lowpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// # let hp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Highpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// # let xo = MultiWayCrossover::new(
/// #     SPL_REF_VOLTAGE_RMS,
/// #     0.0,
/// #     vec![
/// #         CrossoverWay::normal("Woofer", lp).with_acoustics(DriverAcoustics::ideal_flat(88.0, 0.0)?),
/// #         CrossoverWay::normal("Tweeter", hp).with_acoustics(DriverAcoustics::ideal_flat(88.0, 0.0)?),
/// #     ],
/// # )?;
/// let p = xo.acoustic_sum_hz(2_000.0, 0.0, 1.0)?;
/// // Phase-aligned LR4 sum is flat at the driver sensitivity.
/// assert!((20.0 * p.norm().log10() - 88.0).abs() < 1e-6);
/// assert!(xo.acoustic_sum_hz(2_000.0, f64::NAN, 1.0).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn acoustic_sum_hz(
        &self,
        freq_hz: f64,
        angle_deg: f64,
        distance_m: f64,
    ) -> LspResult<Complex64> {
        validate_radiation_params(angle_deg, distance_m)?;
        let snap = self.solve_ac_hz(freq_hz)?;
        let mut p_sum = Complex64::new(0.0, 0.0);
        for (way, branch) in self.ways.iter().zip(&snap.branches) {
            let acoustics = way.acoustics.as_ref().ok_or_else(|| {
                LspError::SynthesisFailed(format!(
                    "Zweig '{}' besitzt kein akustisches Treibermodell (acoustics = None)",
                    way.name
                ))
            })?;
            p_sum += eval_way_acoustic_pressure(
                way.polarity,
                acoustics,
                branch.v_load_rms,
                freq_hz,
                angle_deg,
                distance_m,
            )?;
        }
        Ok(p_sum)
    }

    /// Acoustic summed sound pressure level in $\text{dB SPL}$ at `freq_hz`.
    ///
    /// # Errors
    /// See [`MultiWayCrossover::acoustic_sum_hz`].
///
/// # Examples
///
/// ```
/// # use filter_design_lsp::sim::*;
/// # use filter_design_lsp::lc::{LcFilter, LcTopology, TerminationSpec};
/// # use filter_design_lsp::prototypes::FilterFamily;
/// # use filter_design_lsp::transform::FilterBand;
/// # let term = TerminationSpec::VoltageSource { load_ohm: 8.0 };
/// # let lp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Lowpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// # let hp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Highpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// # let xo = MultiWayCrossover::new(
/// #     SPL_REF_VOLTAGE_RMS,
/// #     0.0,
/// #     vec![
/// #         CrossoverWay::normal("Woofer", lp).with_acoustics(DriverAcoustics::ideal_flat(88.0, 0.0)?),
/// #         CrossoverWay::normal("Tweeter", hp).with_acoustics(DriverAcoustics::ideal_flat(88.0, 0.0)?),
/// #     ],
/// # )?;
/// let spl = xo.spl_sum_db_hz(2_000.0, 0.0, 1.0)?;
/// assert!((spl - 88.0).abs() < 1e-6);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn spl_sum_db_hz(
        &self,
        freq_hz: f64,
        angle_deg: f64,
        distance_m: f64,
    ) -> LspResult<f64> {
        let p = self.acoustic_sum_hz(freq_hz, angle_deg, distance_m)?;
        Ok(mag_to_db(p.norm()))
    }

    /// Acoustic summed sound pressure level in $\text{dB SPL}$ over the frequency grid `freqs_hz`.
    ///
    /// # Errors
    /// See [`MultiWayCrossover::acoustic_sum_hz`].
///
/// # Examples
///
/// ```
/// # use filter_design_lsp::sim::*;
/// # use filter_design_lsp::lc::{LcFilter, LcTopology, TerminationSpec};
/// # use filter_design_lsp::prototypes::FilterFamily;
/// # use filter_design_lsp::transform::FilterBand;
/// # let term = TerminationSpec::VoltageSource { load_ohm: 8.0 };
/// # let lp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Lowpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// # let hp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Highpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// # let xo = MultiWayCrossover::new(
/// #     SPL_REF_VOLTAGE_RMS,
/// #     0.0,
/// #     vec![
/// #         CrossoverWay::normal("Woofer", lp).with_acoustics(DriverAcoustics::ideal_flat(88.0, 0.0)?),
/// #         CrossoverWay::normal("Tweeter", hp).with_acoustics(DriverAcoustics::ideal_flat(88.0, 0.0)?),
/// #     ],
/// # )?;
/// let spl = xo.spl_sum_db(&[200.0, 2_000.0, 8_000.0], 0.0, 1.0)?;
/// assert_eq!(spl.len(), 3);
/// assert!(spl.iter().all(|s| (s - 88.0).abs() < 1e-6));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn spl_sum_db(
        &self,
        freqs_hz: &[f64],
        angle_deg: f64,
        distance_m: f64,
    ) -> LspResult<Vec<f64>> {
        let mut out = Vec::with_capacity(freqs_hz.len());
        for &f in freqs_hz {
            out.push(self.spl_sum_db_hz(f, angle_deg, distance_m)?);
        }
        Ok(out)
    }

    /// Analyses level equality, phase tracking and reverse-null depth of two adjacent ways
    /// in a band of width `bandwidth_octaves` centred on `crossover_hz`.
    ///
    /// # Errors
    /// Fails on out-of-range way indices, ways without acoustic model, or invalid
    /// `crossover_hz`, `bandwidth_octaves`, angle or distance.
///
/// # Examples
///
/// ```
/// # use filter_design_lsp::sim::*;
/// # use filter_design_lsp::lc::{LcFilter, LcTopology, TerminationSpec};
/// # use filter_design_lsp::prototypes::FilterFamily;
/// # use filter_design_lsp::transform::FilterBand;
/// # let term = TerminationSpec::VoltageSource { load_ohm: 8.0 };
/// # let lp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Lowpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// # let hp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Highpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// # let xo = MultiWayCrossover::new(
/// #     SPL_REF_VOLTAGE_RMS,
/// #     0.0,
/// #     vec![
/// #         CrossoverWay::normal("Woofer", lp).with_acoustics(DriverAcoustics::ideal_flat(88.0, 0.0)?),
/// #         CrossoverWay::normal("Tweeter", hp).with_acoustics(DriverAcoustics::ideal_flat(88.0, 0.0)?),
/// #     ],
/// # )?;
/// let al = xo.analyze_crossover_pair(0, 1, 2_000.0, 1.0, 0.0, 1.0)?;
/// assert_eq!(al.crossover_hz, 2_000.0);
/// // Identical sensitivities: both ways are equally loud at the crossover.
/// assert!((al.low_spl_db_at_xo - al.high_spl_db_at_xo).abs() < 1e-6);
/// assert!(al.phase_diff_deg_at_xo.abs() < 1e-6);
/// // Correct polarity: reversing the tweeter yields a deep null.
/// assert!(al.reverse_null_depth_db_at_xo > 50.0);
/// assert!(xo.analyze_crossover_pair(0, 9, 2_000.0, 1.0, 0.0, 1.0).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn analyze_crossover_pair(
        &self,
        low_way_idx: usize,
        high_way_idx: usize,
        crossover_hz: f64,
        bandwidth_octaves: f64,
        angle_deg: f64,
        distance_m: f64,
    ) -> LspResult<CrossoverPairAlignment> {
        let num_ways = self.ways.len();
        let low_way = self
            .ways
            .get(low_way_idx)
            .ok_or(LspError::WayIndexOutOfBounds {
                index: low_way_idx,
                num_ways,
            })?;
        let high_way = self
            .ways
            .get(high_way_idx)
            .ok_or(LspError::WayIndexOutOfBounds {
                index: high_way_idx,
                num_ways,
            })?;
        let low_ac = low_way.acoustics.as_ref().ok_or_else(|| {
            LspError::SynthesisFailed(format!(
                "Zweig '{}' besitzt kein akustisches Treibermodell (acoustics = None)",
                low_way.name
            ))
        })?;
        let high_ac = high_way.acoustics.as_ref().ok_or_else(|| {
            LspError::SynthesisFailed(format!(
                "Zweig '{}' besitzt kein akustisches Treibermodell (acoustics = None)",
                high_way.name
            ))
        })?;
        if !crossover_hz.is_finite() || crossover_hz <= 0.0 {
            return Err(FilterError::InvalidAnalogFrequency(crossover_hz).into());
        }
        if !bandwidth_octaves.is_finite() || bandwidth_octaves <= 0.0 {
            return Err(LspError::InvalidComponentValue {
                name: "bandwidth_octaves",
                value: bandwidth_octaves,
            });
        }
        validate_radiation_params(angle_deg, distance_m)?;

        let eval_pair = |f: f64| -> LspResult<(Complex64, Complex64)> {
            let snap = self.solve_ac_hz(f)?;
            let pl = eval_way_acoustic_pressure(
                low_way.polarity,
                low_ac,
                snap.branches[low_way_idx].v_load_rms,
                f,
                angle_deg,
                distance_m,
            )?;
            let ph = eval_way_acoustic_pressure(
                high_way.polarity,
                high_ac,
                snap.branches[high_way_idx].v_load_rms,
                f,
                angle_deg,
                distance_m,
            )?;
            Ok((pl, ph))
        };

        let (pl_xo, ph_xo) = eval_pair(crossover_hz)?;
        let low_spl_db_at_xo = mag_to_db(pl_xo.norm());
        let high_spl_db_at_xo = mag_to_db(ph_xo.norm());
        let sum_spl_db_at_xo = mag_to_db((pl_xo + ph_xo).norm());
        let reverse_null_spl_db_at_xo = mag_to_db((pl_xo - ph_xo).norm());
        let reverse_null_depth_db_at_xo =
            (sum_spl_db_at_xo - reverse_null_spl_db_at_xo).clamp(0.0, 140.0);
        let phase_diff_deg_at_xo = wrap_deg_180((ph_xo.arg() - pl_xo.arg()).to_degrees());

        let half_factor = 2.0_f64.powf(0.5 * bandwidth_octaves);
        let grid = log_freq_grid(crossover_hz / half_factor, crossover_hz * half_factor, 129)?;

        let mut phase_sq_sum = 0.0_f64;
        let mut max_phase_error_deg = 0.0_f64;
        let mut deepest_reverse_null_freq_hz = crossover_hz;
        let mut max_reverse_null_depth_db = reverse_null_depth_db_at_xo;
        let mut prev_f = grid[0];
        let mut prev_diff_db = 0.0_f64;
        let mut equal_spl_freq_hz: Option<f64> = None;
        let mut best_eq_dist = f64::INFINITY;

        for (idx, &f) in grid.iter().enumerate() {
            let (pl, ph) = eval_pair(f)?;
            let pd = wrap_deg_180((ph.arg() - pl.arg()).to_degrees());
            phase_sq_sum += pd * pd;
            max_phase_error_deg = max_phase_error_deg.max(pd.abs());

            let s_db = mag_to_db((pl + ph).norm());
            let rn_db = mag_to_db((pl - ph).norm());
            let depth = (s_db - rn_db).clamp(0.0, 140.0);
            if depth > max_reverse_null_depth_db {
                max_reverse_null_depth_db = depth;
                deepest_reverse_null_freq_hz = f;
            }

            let diff_db = mag_to_db(pl.norm()) - mag_to_db(ph.norm());
            if idx > 0 && (prev_diff_db == 0.0 || prev_diff_db.signum() != diff_db.signum()) {
                let denom = diff_db - prev_diff_db;
                let f_cross = if denom.abs() > 1e-18 {
                    let frac = (-prev_diff_db / denom).clamp(0.0, 1.0);
                    (prev_f.ln() + frac * (f.ln() - prev_f.ln())).exp()
                } else {
                    prev_f
                };
                let dist = (f_cross / crossover_hz).ln().abs();
                if dist < best_eq_dist {
                    best_eq_dist = dist;
                    equal_spl_freq_hz = Some(f_cross);
                }
            }
            prev_f = f;
            prev_diff_db = diff_db;
        }

        let rms_phase_error_deg = (phase_sq_sum / (grid.len() as f64)).sqrt();

        Ok(CrossoverPairAlignment {
            crossover_hz,
            equal_spl_freq_hz,
            low_spl_db_at_xo,
            high_spl_db_at_xo,
            sum_spl_db_at_xo,
            phase_diff_deg_at_xo,
            rms_phase_error_deg,
            max_phase_error_deg,
            reverse_null_spl_db_at_xo,
            reverse_null_depth_db_at_xo,
            deepest_reverse_null_freq_hz,
            max_reverse_null_depth_db,
        })
    }

    /// Exports this parallel multi-way crossover as an LTspice/ngspice-compatible `.cir` netlist.
///
/// # Examples
///
/// ```
/// # use filter_design_lsp::sim::*;
/// # use filter_design_lsp::lc::{LcFilter, LcTopology, TerminationSpec};
/// # use filter_design_lsp::prototypes::FilterFamily;
/// # use filter_design_lsp::transform::FilterBand;
/// # let term = TerminationSpec::VoltageSource { load_ohm: 8.0 };
/// # let lp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Lowpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// # let hp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Highpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// # let xo = MultiWayCrossover::new(
/// #     SPL_REF_VOLTAGE_RMS,
/// #     0.0,
/// #     vec![
/// #         CrossoverWay::normal("Woofer", lp).with_acoustics(DriverAcoustics::ideal_flat(88.0, 0.0)?),
/// #         CrossoverWay::normal("Tweeter", hp).with_acoustics(DriverAcoustics::ideal_flat(88.0, 0.0)?),
/// #     ],
/// # )?;
/// let netlist = xo.to_spice_netlist();
/// assert!(netlist.contains("Vamp"));
/// assert!(netlist.contains(".end"));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn to_spice_netlist(&self) -> String {
        crate::lc::spice::crossover_to_spice_netlist(self)
    }

    /// Runs a deterministic Monte-Carlo tolerance analysis according to `config`.
    ///
    /// # Errors
    /// Fails if the configuration is invalid or a trial cannot be solved.
///
/// # Examples
///
/// ```
/// # use filter_design_lsp::sim::*;
/// # use filter_design_lsp::lc::{LcFilter, LcTopology, TerminationSpec};
/// # use filter_design_lsp::prototypes::FilterFamily;
/// # use filter_design_lsp::transform::FilterBand;
/// # let term = TerminationSpec::VoltageSource { load_ohm: 8.0 };
/// # let lp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Lowpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// # let hp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Highpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// # let xo = MultiWayCrossover::new(
/// #     SPL_REF_VOLTAGE_RMS,
/// #     0.0,
/// #     vec![
/// #         CrossoverWay::normal("Woofer", lp).with_acoustics(DriverAcoustics::ideal_flat(88.0, 0.0)?),
/// #         CrossoverWay::normal("Tweeter", hp).with_acoustics(DriverAcoustics::ideal_flat(88.0, 0.0)?),
/// #     ],
/// # )?;
/// use filter_design_lsp::{ESeries, MonteCarloConfig};
/// let cfg = MonteCarloConfig::from_eseries(vec![500.0, 2_000.0, 8_000.0], ESeries::E24, 4);
/// let a = xo.monte_carlo(&cfg)?;
/// let b = xo.monte_carlo(&cfg)?;
/// // The analysis is deterministic for a fixed seed.
/// assert_eq!(a, b);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn monte_carlo(&self, config: &crate::sim::MonteCarloConfig) -> LspResult<crate::sim::MonteCarloResult> {
        crate::sim::run_monte_carlo(self, config)
    }

    /// Creates a multi-line Unicode/ASCII schematic of all parallel crossover branches, including a bill of materials.
///
/// # Examples
///
/// ```
/// # use filter_design_lsp::sim::*;
/// # use filter_design_lsp::lc::{LcFilter, LcTopology, TerminationSpec};
/// # use filter_design_lsp::prototypes::FilterFamily;
/// # use filter_design_lsp::transform::FilterBand;
/// # let term = TerminationSpec::VoltageSource { load_ohm: 8.0 };
/// # let lp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Lowpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// # let hp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Highpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// # let xo = MultiWayCrossover::new(
/// #     SPL_REF_VOLTAGE_RMS,
/// #     0.0,
/// #     vec![
/// #         CrossoverWay::normal("Woofer", lp).with_acoustics(DriverAcoustics::ideal_flat(88.0, 0.0)?),
/// #         CrossoverWay::normal("Tweeter", hp).with_acoustics(DriverAcoustics::ideal_flat(88.0, 0.0)?),
/// #     ],
/// # )?;
/// let art = xo.to_ascii_schematic();
/// assert!(!art.is_empty());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    #[cfg(feature = "schematic")]
    pub fn to_ascii_schematic(&self) -> String {
        crate::lc::schematic::crossover_to_ascii_schematic(self)
    }

    /// Renders the complete parallel multi-way crossover as a standalone vector SVG schematic.
///
/// # Examples
///
/// ```
/// # use filter_design_lsp::sim::*;
/// # use filter_design_lsp::lc::{LcFilter, LcTopology, TerminationSpec};
/// # use filter_design_lsp::prototypes::FilterFamily;
/// # use filter_design_lsp::transform::FilterBand;
/// # let term = TerminationSpec::VoltageSource { load_ohm: 8.0 };
/// # let lp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Lowpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// # let hp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Highpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// # let xo = MultiWayCrossover::new(
/// #     SPL_REF_VOLTAGE_RMS,
/// #     0.0,
/// #     vec![
/// #         CrossoverWay::normal("Woofer", lp).with_acoustics(DriverAcoustics::ideal_flat(88.0, 0.0)?),
/// #         CrossoverWay::normal("Tweeter", hp).with_acoustics(DriverAcoustics::ideal_flat(88.0, 0.0)?),
/// #     ],
/// # )?;
/// let svg = xo.to_svg_schematic(false);
/// assert!(svg.contains("<svg"));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    #[cfg(feature = "schematic")]
    pub fn to_svg_schematic(&self, dark_theme: bool) -> String {
        crate::lc::schematic::crossover_to_svg_schematic(self, dark_theme)
    }

    /// Renders the complete parallel multi-way crossover as an anti-aliased RGB8 image
    /// (`width * height * 3` bytes) for direct display as a `cartesius::RawImage` tile.
    ///
    /// # Errors
    /// Fails if the dimensions are invalid or rendering fails.
///
/// # Examples
///
/// ```
/// # use filter_design_lsp::sim::*;
/// # use filter_design_lsp::lc::{LcFilter, LcTopology, TerminationSpec};
/// # use filter_design_lsp::prototypes::FilterFamily;
/// # use filter_design_lsp::transform::FilterBand;
/// # let term = TerminationSpec::VoltageSource { load_ohm: 8.0 };
/// # let lp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Lowpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// # let hp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Highpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// # let xo = MultiWayCrossover::new(
/// #     SPL_REF_VOLTAGE_RMS,
/// #     0.0,
/// #     vec![
/// #         CrossoverWay::normal("Woofer", lp).with_acoustics(DriverAcoustics::ideal_flat(88.0, 0.0)?),
/// #         CrossoverWay::normal("Tweeter", hp).with_acoustics(DriverAcoustics::ideal_flat(88.0, 0.0)?),
/// #     ],
/// # )?;
/// let rgb = xo.render_schematic_rgb(320, 200, true)?;
/// assert_eq!(rgb.len(), 320 * 200 * 3);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    #[cfg(feature = "schematic")]
    pub fn render_schematic_rgb(
        &self,
        width: u32,
        height: u32,
        dark_theme: bool,
    ) -> LspResult<Vec<u8>> {
        crate::lc::schematic::crossover_render_schematic_rgb(self, width, height, dark_theme)
    }
}

/// System-wide AC state of a multi-way crossover at a single frequency.
#[derive(Debug, Clone, PartialEq)]
pub struct CrossoverAcSnapshot {
    /// Evaluated frequency in $\text{Hz}$.
    pub freq_hz: f64,
    /// Open-circuit amplifier voltage (EMF) in $\text{V}_{\text{rms}}$.
    pub v_amp_rms: Complex64,
    /// Common terminal voltage at the crossover input in $\text{V}_{\text{rms}}$.
    pub v_bus_rms: Complex64,
    /// Total current delivered by the amplifier in $\text{A}_{\text{rms}}$.
    pub i_amp_rms: Complex64,
    /// Total input impedance of the parallel crossover in $\Omega$.
    pub z_total: Complex64,
    /// Polarity-correct sum of the complex voltage transfer functions $\sum_b s_b V_{\text{load},b} / V_{\text{amp}}$.
    pub h_sum: Complex64,
    /// Level of the total sum in $\text{dB}$.
    pub h_sum_db: f64,
    /// Total real power delivered by the ideal amplifier core in $\text{W}$.
    pub p_amp_total_watts: f64,
    /// Internal power dissipated in the amplifier/cable resistance $R_{\text{amp}}$ in $\text{W}$.
    pub p_amp_internal_loss_watts: f64,
    /// Real power drawn at the crossover terminals $\operatorname{Re}\{V_{\text{bus}} I_{\text{amp}}^*\}$ in $\text{W}$.
    pub p_bus_in_watts: f64,
    /// Reactive power exchanged at the crossover terminals in $\text{var}$.
    pub q_bus_in_var: f64,
    /// Sum of the real power dissipated in all loudspeaker drivers in $\text{W}$.
    pub p_drivers_total_watts: f64,
    /// Sum of all thermal losses in the crossover components in $\text{W}$.
    pub p_crossover_loss_watts: f64,
    /// Electrical efficiency of the crossover $\eta = P_{\text{drivers}} / P_{\text{bus,in}}$.
    pub efficiency: f64,
    /// Detailed per-branch snapshots in the same order as `MultiWayCrossover::ways`.
    pub branches: Vec<BranchAcSnapshot>,
}

impl CrossoverAcSnapshot {
    /// Peak value of the total amplifier current $\hat{I}_{\text{amp}} = \sqrt{2}|I_{\text{amp,rms}}|$ in $\text{A}$.
///
/// # Examples
///
/// ```
/// # use filter_design_lsp::sim::*;
/// # use filter_design_lsp::lc::{LcFilter, LcTopology, TerminationSpec};
/// # use filter_design_lsp::prototypes::FilterFamily;
/// # use filter_design_lsp::transform::FilterBand;
/// # let term = TerminationSpec::VoltageSource { load_ohm: 8.0 };
/// # let lp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Lowpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// # let hp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Highpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// # let xo = MultiWayCrossover::new(
/// #     SPL_REF_VOLTAGE_RMS,
/// #     0.0,
/// #     vec![
/// #         CrossoverWay::normal("Woofer", lp).with_acoustics(DriverAcoustics::ideal_flat(88.0, 0.0)?),
/// #         CrossoverWay::normal("Tweeter", hp).with_acoustics(DriverAcoustics::ideal_flat(88.0, 0.0)?),
/// #     ],
/// # )?;
/// let snap = xo.solve_ac_hz(1_000.0)?;
/// let peak = snap.amp_current_peak_amp();
/// assert!((peak - 2f64.sqrt() * snap.i_amp_rms.norm()).abs() < 1e-15);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    #[inline]
    pub fn amp_current_peak_amp(&self) -> f64 {
        SQRT_2 * self.i_amp_rms.norm()
    }
}

/// Results of a frequency sweep of a [`MultiWayCrossover`], with convenient extractors.
#[derive(Debug, Clone, PartialEq)]
pub struct CrossoverSweepResult {
    /// Branch names in the same order as `MultiWayCrossover::ways`.
    pub way_names: Vec<String>,
    /// Evaluated frequencies in $\text{Hz}$.
    pub freqs_hz: Vec<f64>,
    /// Corresponding system snapshots, one per frequency.
    pub snapshots: Vec<CrossoverAcSnapshot>,
    way_polarities: Vec<Polarity>,
    way_acoustics: Vec<Option<DriverAcoustics>>,
}

impl CrossoverSweepResult {
    /// Acoustic summed sound pressure level in $\text{dB SPL}$ without re-solving the network equations.
    ///
    /// # Errors
    /// Fails if any way lacks an acoustic model or on invalid angle/distance.
///
/// # Examples
///
/// ```
/// # use filter_design_lsp::sim::*;
/// # use filter_design_lsp::lc::{LcFilter, LcTopology, TerminationSpec};
/// # use filter_design_lsp::prototypes::FilterFamily;
/// # use filter_design_lsp::transform::FilterBand;
/// # let term = TerminationSpec::VoltageSource { load_ohm: 8.0 };
/// # let lp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Lowpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// # let hp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Highpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// # let xo = MultiWayCrossover::new(
/// #     SPL_REF_VOLTAGE_RMS,
/// #     0.0,
/// #     vec![
/// #         CrossoverWay::normal("Woofer", lp).with_acoustics(DriverAcoustics::ideal_flat(88.0, 0.0)?),
/// #         CrossoverWay::normal("Tweeter", hp).with_acoustics(DriverAcoustics::ideal_flat(88.0, 0.0)?),
/// #     ],
/// # )?;
/// # let freqs = [500.0, 2_000.0, 8_000.0];
/// # let sweep = xo.simulate_sweep(&freqs)?;
/// let spl = sweep.spl_sum_db(0.0, 1.0)?;
/// assert_eq!(spl.len(), freqs.len());
/// assert!(spl.iter().all(|s| (s - 88.0).abs() < 1e-6));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn spl_sum_db(&self, angle_deg: f64, distance_m: f64) -> LspResult<Vec<f64>> {
        validate_radiation_params(angle_deg, distance_m)?;
        let mut acoustics_refs = Vec::with_capacity(self.way_acoustics.len());
        for (idx, opt) in self.way_acoustics.iter().enumerate() {
            let ac = opt.as_ref().ok_or_else(|| {
                LspError::SynthesisFailed(format!(
                    "Zweig '{}' besitzt kein akustisches Treibermodell (acoustics = None)",
                    self.way_names[idx]
                ))
            })?;
            acoustics_refs.push(ac);
        }
        let mut out = Vec::with_capacity(self.snapshots.len());
        for snap in &self.snapshots {
            let mut p_sum = Complex64::new(0.0, 0.0);
            for ((&pol, &ac), branch) in self
                .way_polarities
                .iter()
                .zip(&acoustics_refs)
                .zip(&snap.branches)
            {
                p_sum += eval_way_acoustic_pressure(
                    pol,
                    ac,
                    branch.v_load_rms,
                    snap.freq_hz,
                    angle_deg,
                    distance_m,
                )?;
            }
            out.push(mag_to_db(p_sum.norm()));
        }
        Ok(out)
    }

    /// Acoustic sound pressure level of a single branch in $\text{dB SPL}$ over the sweep grid.
    ///
    /// # Errors
    /// Fails on an out-of-range `way_idx`, a missing acoustic model, or invalid angle/distance.
///
/// # Examples
///
/// ```
/// # use filter_design_lsp::sim::*;
/// # use filter_design_lsp::lc::{LcFilter, LcTopology, TerminationSpec};
/// # use filter_design_lsp::prototypes::FilterFamily;
/// # use filter_design_lsp::transform::FilterBand;
/// # let term = TerminationSpec::VoltageSource { load_ohm: 8.0 };
/// # let lp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Lowpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// # let hp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Highpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// # let xo = MultiWayCrossover::new(
/// #     SPL_REF_VOLTAGE_RMS,
/// #     0.0,
/// #     vec![
/// #         CrossoverWay::normal("Woofer", lp).with_acoustics(DriverAcoustics::ideal_flat(88.0, 0.0)?),
/// #         CrossoverWay::normal("Tweeter", hp).with_acoustics(DriverAcoustics::ideal_flat(88.0, 0.0)?),
/// #     ],
/// # )?;
/// # let freqs = [500.0, 2_000.0, 8_000.0];
/// # let sweep = xo.simulate_sweep(&freqs)?;
/// let woofer = sweep.way_spl_db(0, 0.0, 1.0)?;
/// // Woofer: ~88 dB in the passband, ~-6 dB at the crossover, falling above.
/// assert!((woofer[0] - 88.0).abs() < 0.5);
/// assert!((woofer[1] - 82.0).abs() < 0.1);
/// assert!(woofer[2] < woofer[1]);
/// assert!(sweep.way_spl_db(7, 0.0, 1.0).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn way_spl_db(
        &self,
        way_idx: usize,
        angle_deg: f64,
        distance_m: f64,
    ) -> LspResult<Vec<f64>> {
        self.validate_way_idx(way_idx)?;
        validate_radiation_params(angle_deg, distance_m)?;
        let ac = self.way_acoustics[way_idx].as_ref().ok_or_else(|| {
            LspError::SynthesisFailed(format!(
                "Zweig '{}' besitzt kein akustisches Treibermodell (acoustics = None)",
                self.way_names[way_idx]
            ))
        })?;
        let pol = self.way_polarities[way_idx];
        let mut out = Vec::with_capacity(self.snapshots.len());
        for snap in &self.snapshots {
            let p = eval_way_acoustic_pressure(
                pol,
                ac,
                snap.branches[way_idx].v_load_rms,
                snap.freq_hz,
                angle_deg,
                distance_m,
            )?;
            out.push(mag_to_db(p.norm()));
        }
        Ok(out)
    }

    /// Acoustic phase of a single branch in degrees ($^\circ$) over the sweep grid.
    ///
    /// # Errors
    /// Fails on an out-of-range `way_idx`, a missing acoustic model, or invalid angle/distance.
///
/// # Examples
///
/// ```
/// # use filter_design_lsp::sim::*;
/// # use filter_design_lsp::lc::{LcFilter, LcTopology, TerminationSpec};
/// # use filter_design_lsp::prototypes::FilterFamily;
/// # use filter_design_lsp::transform::FilterBand;
/// # let term = TerminationSpec::VoltageSource { load_ohm: 8.0 };
/// # let lp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Lowpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// # let hp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Highpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// # let xo = MultiWayCrossover::new(
/// #     SPL_REF_VOLTAGE_RMS,
/// #     0.0,
/// #     vec![
/// #         CrossoverWay::normal("Woofer", lp).with_acoustics(DriverAcoustics::ideal_flat(88.0, 0.0)?),
/// #         CrossoverWay::normal("Tweeter", hp).with_acoustics(DriverAcoustics::ideal_flat(88.0, 0.0)?),
/// #     ],
/// # )?;
/// # let freqs = [500.0, 2_000.0, 8_000.0];
/// # let sweep = xo.simulate_sweep(&freqs)?;
/// let ph = sweep.way_acoustic_phase_deg(0, 0.0, 1.0)?;
/// assert_eq!(ph.len(), 3);
/// assert!(ph.iter().all(|p| p.abs() <= 180.0));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn way_acoustic_phase_deg(
        &self,
        way_idx: usize,
        angle_deg: f64,
        distance_m: f64,
    ) -> LspResult<Vec<f64>> {
        self.validate_way_idx(way_idx)?;
        validate_radiation_params(angle_deg, distance_m)?;
        let ac = self.way_acoustics[way_idx].as_ref().ok_or_else(|| {
            LspError::SynthesisFailed(format!(
                "Zweig '{}' besitzt kein akustisches Treibermodell (acoustics = None)",
                self.way_names[way_idx]
            ))
        })?;
        let pol = self.way_polarities[way_idx];
        let mut out = Vec::with_capacity(self.snapshots.len());
        for snap in &self.snapshots {
            let p = eval_way_acoustic_pressure(
                pol,
                ac,
                snap.branches[way_idx].v_load_rms,
                snap.freq_hz,
                angle_deg,
                distance_m,
            )?;
            out.push(p.arg().to_degrees());
        }
        Ok(out)
    }

    /// Level of the phase-correct total sum over the sweep in $\text{dB}$.
///
/// # Examples
///
/// ```
/// # use filter_design_lsp::sim::*;
/// # use filter_design_lsp::lc::{LcFilter, LcTopology, TerminationSpec};
/// # use filter_design_lsp::prototypes::FilterFamily;
/// # use filter_design_lsp::transform::FilterBand;
/// # let term = TerminationSpec::VoltageSource { load_ohm: 8.0 };
/// # let lp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Lowpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// # let hp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Highpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// # let xo = MultiWayCrossover::new(
/// #     SPL_REF_VOLTAGE_RMS,
/// #     0.0,
/// #     vec![
/// #         CrossoverWay::normal("Woofer", lp).with_acoustics(DriverAcoustics::ideal_flat(88.0, 0.0)?),
/// #         CrossoverWay::normal("Tweeter", hp).with_acoustics(DriverAcoustics::ideal_flat(88.0, 0.0)?),
/// #     ],
/// # )?;
/// # let freqs = [500.0, 2_000.0, 8_000.0];
/// # let sweep = xo.simulate_sweep(&freqs)?;
/// let g = sweep.sum_gain_db();
/// assert_eq!(g.len(), 3);
/// assert!(g.iter().all(|x| x.abs() < 1e-6)); // flat LR4 sum
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn sum_gain_db(&self) -> Vec<f64> {
        self.snapshots.iter().map(|s| s.h_sum_db).collect()
    }

    /// Voltage gain $20\log_{10}|V_{\text{load},b} / V_{\text{amp}}|$ of a branch in $\text{dB}$.
    ///
    /// # Errors
    /// Fails if `way_idx` is out of range.
///
/// # Examples
///
/// ```
/// # use filter_design_lsp::sim::*;
/// # use filter_design_lsp::lc::{LcFilter, LcTopology, TerminationSpec};
/// # use filter_design_lsp::prototypes::FilterFamily;
/// # use filter_design_lsp::transform::FilterBand;
/// # let term = TerminationSpec::VoltageSource { load_ohm: 8.0 };
/// # let lp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Lowpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// # let hp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Highpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// # let xo = MultiWayCrossover::new(
/// #     SPL_REF_VOLTAGE_RMS,
/// #     0.0,
/// #     vec![
/// #         CrossoverWay::normal("Woofer", lp).with_acoustics(DriverAcoustics::ideal_flat(88.0, 0.0)?),
/// #         CrossoverWay::normal("Tweeter", hp).with_acoustics(DriverAcoustics::ideal_flat(88.0, 0.0)?),
/// #     ],
/// # )?;
/// # let freqs = [500.0, 2_000.0, 8_000.0];
/// # let sweep = xo.simulate_sweep(&freqs)?;
/// let g = sweep.way_gain_db(1)?; // tweeter
/// // High-pass: rising towards high frequencies, -6 dB at the crossover.
/// assert!((g[1] + 6.02).abs() < 0.1);
/// assert!(g[0] < g[1] && g[1] < g[2]);
/// assert!(sweep.way_gain_db(2).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn way_gain_db(&self, way_idx: usize) -> LspResult<Vec<f64>> {
        self.validate_way_idx(way_idx)?;
        Ok(self
            .snapshots
            .iter()
            .map(|s| {
                let b = &s.branches[way_idx];
                let gain = if s.v_amp_rms.norm_sqr() <= 1e-60 {
                    0.0
                } else {
                    (b.v_load_rms / s.v_amp_rms).norm()
                };
                mag_to_db(gain)
            })
            .collect())
    }

    /// Magnitude of the total impedance $|Z_{\text{in,total}}(f)|$ in $\Omega$.
///
/// # Examples
///
/// ```
/// # use filter_design_lsp::sim::*;
/// # use filter_design_lsp::lc::{LcFilter, LcTopology, TerminationSpec};
/// # use filter_design_lsp::prototypes::FilterFamily;
/// # use filter_design_lsp::transform::FilterBand;
/// # let term = TerminationSpec::VoltageSource { load_ohm: 8.0 };
/// # let lp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Lowpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// # let hp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Highpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// # let xo = MultiWayCrossover::new(
/// #     SPL_REF_VOLTAGE_RMS,
/// #     0.0,
/// #     vec![
/// #         CrossoverWay::normal("Woofer", lp).with_acoustics(DriverAcoustics::ideal_flat(88.0, 0.0)?),
/// #         CrossoverWay::normal("Tweeter", hp).with_acoustics(DriverAcoustics::ideal_flat(88.0, 0.0)?),
/// #     ],
/// # )?;
/// # let freqs = [500.0, 2_000.0, 8_000.0];
/// # let sweep = xo.simulate_sweep(&freqs)?;
/// let z = sweep.total_impedance_mag_ohm();
/// assert_eq!(z.len(), 3);
/// assert!(z.iter().all(|x| x.is_finite() && *x > 0.0));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn total_impedance_mag_ohm(&self) -> Vec<f64> {
        self.snapshots.iter().map(|s| s.z_total.norm()).collect()
    }

    /// Phase of the total impedance $\angle Z_{\text{in,total}}(f)$ in degrees ($^\circ$).
///
/// # Examples
///
/// ```
/// # use filter_design_lsp::sim::*;
/// # use filter_design_lsp::lc::{LcFilter, LcTopology, TerminationSpec};
/// # use filter_design_lsp::prototypes::FilterFamily;
/// # use filter_design_lsp::transform::FilterBand;
/// # let term = TerminationSpec::VoltageSource { load_ohm: 8.0 };
/// # let lp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Lowpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// # let hp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Highpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// # let xo = MultiWayCrossover::new(
/// #     SPL_REF_VOLTAGE_RMS,
/// #     0.0,
/// #     vec![
/// #         CrossoverWay::normal("Woofer", lp).with_acoustics(DriverAcoustics::ideal_flat(88.0, 0.0)?),
/// #         CrossoverWay::normal("Tweeter", hp).with_acoustics(DriverAcoustics::ideal_flat(88.0, 0.0)?),
/// #     ],
/// # )?;
/// # let freqs = [500.0, 2_000.0, 8_000.0];
/// # let sweep = xo.simulate_sweep(&freqs)?;
/// let ph = sweep.total_impedance_phase_deg();
/// assert_eq!(ph.len(), 3);
/// assert!(ph.iter().all(|p| p.abs() <= 180.0));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn total_impedance_phase_deg(&self) -> Vec<f64> {
        self.snapshots
            .iter()
            .map(|s| s.z_total.arg().to_degrees())
            .collect()
    }

    /// RMS value of the total amplifier current $|I_{\text{amp,rms}}(f)|$ in $\text{A}$.
///
/// # Examples
///
/// ```
/// # use filter_design_lsp::sim::*;
/// # use filter_design_lsp::lc::{LcFilter, LcTopology, TerminationSpec};
/// # use filter_design_lsp::prototypes::FilterFamily;
/// # use filter_design_lsp::transform::FilterBand;
/// # let term = TerminationSpec::VoltageSource { load_ohm: 8.0 };
/// # let lp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Lowpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// # let hp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Highpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// # let xo = MultiWayCrossover::new(
/// #     SPL_REF_VOLTAGE_RMS,
/// #     0.0,
/// #     vec![
/// #         CrossoverWay::normal("Woofer", lp).with_acoustics(DriverAcoustics::ideal_flat(88.0, 0.0)?),
/// #         CrossoverWay::normal("Tweeter", hp).with_acoustics(DriverAcoustics::ideal_flat(88.0, 0.0)?),
/// #     ],
/// # )?;
/// # let freqs = [500.0, 2_000.0, 8_000.0];
/// # let sweep = xo.simulate_sweep(&freqs)?;
/// let i = sweep.amp_current_rms_amp();
/// assert_eq!(i.len(), 3);
/// assert!(i.iter().all(|x| *x > 0.0));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn amp_current_rms_amp(&self) -> Vec<f64> {
        self.snapshots.iter().map(|s| s.i_amp_rms.norm()).collect()
    }

    /// Phase of the total amplifier current $\angle I_{\text{amp}}(f)$ in degrees ($^\circ$).
///
/// # Examples
///
/// ```
/// # use filter_design_lsp::sim::*;
/// # use filter_design_lsp::lc::{LcFilter, LcTopology, TerminationSpec};
/// # use filter_design_lsp::prototypes::FilterFamily;
/// # use filter_design_lsp::transform::FilterBand;
/// # let term = TerminationSpec::VoltageSource { load_ohm: 8.0 };
/// # let lp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Lowpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// # let hp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Highpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// # let xo = MultiWayCrossover::new(
/// #     SPL_REF_VOLTAGE_RMS,
/// #     0.0,
/// #     vec![
/// #         CrossoverWay::normal("Woofer", lp).with_acoustics(DriverAcoustics::ideal_flat(88.0, 0.0)?),
/// #         CrossoverWay::normal("Tweeter", hp).with_acoustics(DriverAcoustics::ideal_flat(88.0, 0.0)?),
/// #     ],
/// # )?;
/// # let freqs = [500.0, 2_000.0, 8_000.0];
/// # let sweep = xo.simulate_sweep(&freqs)?;
/// let ph = sweep.amp_current_phase_deg();
/// assert_eq!(ph.len(), 3);
/// assert!(ph.iter().all(|p| p.abs() <= 180.0));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn amp_current_phase_deg(&self) -> Vec<f64> {
        self.snapshots
            .iter()
            .map(|s| s.i_amp_rms.arg().to_degrees())
            .collect()
    }

    /// Branch input current $|I_{\text{in},b}(f)|$ in $\text{A}_{\text{rms}}$.
    ///
    /// # Errors
    /// Fails if `way_idx` is out of range.
///
/// # Examples
///
/// ```
/// # use filter_design_lsp::sim::*;
/// # use filter_design_lsp::lc::{LcFilter, LcTopology, TerminationSpec};
/// # use filter_design_lsp::prototypes::FilterFamily;
/// # use filter_design_lsp::transform::FilterBand;
/// # let term = TerminationSpec::VoltageSource { load_ohm: 8.0 };
/// # let lp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Lowpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// # let hp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Highpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// # let xo = MultiWayCrossover::new(
/// #     SPL_REF_VOLTAGE_RMS,
/// #     0.0,
/// #     vec![
/// #         CrossoverWay::normal("Woofer", lp).with_acoustics(DriverAcoustics::ideal_flat(88.0, 0.0)?),
/// #         CrossoverWay::normal("Tweeter", hp).with_acoustics(DriverAcoustics::ideal_flat(88.0, 0.0)?),
/// #     ],
/// # )?;
/// # let freqs = [500.0, 2_000.0, 8_000.0];
/// # let sweep = xo.simulate_sweep(&freqs)?;
/// let i = sweep.way_current_rms_amp(0)?;
/// assert_eq!(i.len(), 3);
/// // The woofer draws more current in its passband than far above the crossover.
/// assert!(i[0] > i[2]);
/// assert!(sweep.way_current_rms_amp(2).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn way_current_rms_amp(&self, way_idx: usize) -> LspResult<Vec<f64>> {
        self.validate_way_idx(way_idx)?;
        Ok(self
            .snapshots
            .iter()
            .map(|s| s.branches[way_idx].i_in_rms.norm())
            .collect())
    }

    /// Driver load current $|I_{\text{load},b}(f)|$ in $\text{A}_{\text{rms}}$.
    ///
    /// # Errors
    /// Fails if `way_idx` is out of range.
///
/// # Examples
///
/// ```
/// # use filter_design_lsp::sim::*;
/// # use filter_design_lsp::lc::{LcFilter, LcTopology, TerminationSpec};
/// # use filter_design_lsp::prototypes::FilterFamily;
/// # use filter_design_lsp::transform::FilterBand;
/// # let term = TerminationSpec::VoltageSource { load_ohm: 8.0 };
/// # let lp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Lowpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// # let hp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Highpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// # let xo = MultiWayCrossover::new(
/// #     SPL_REF_VOLTAGE_RMS,
/// #     0.0,
/// #     vec![
/// #         CrossoverWay::normal("Woofer", lp).with_acoustics(DriverAcoustics::ideal_flat(88.0, 0.0)?),
/// #         CrossoverWay::normal("Tweeter", hp).with_acoustics(DriverAcoustics::ideal_flat(88.0, 0.0)?),
/// #     ],
/// # )?;
/// # let freqs = [500.0, 2_000.0, 8_000.0];
/// # let sweep = xo.simulate_sweep(&freqs)?;
/// let i = sweep.way_driver_current_rms_amp(1)?; // tweeter
/// assert!(i[2] > i[0]);
/// assert!(sweep.way_driver_current_rms_amp(2).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn way_driver_current_rms_amp(&self, way_idx: usize) -> LspResult<Vec<f64>> {
        self.validate_way_idx(way_idx)?;
        Ok(self
            .snapshots
            .iter()
            .map(|s| s.branches[way_idx].i_load_rms.norm())
            .collect())
    }

    /// RMS current $|I_{k,\text{rms}}(f)|$ of a single component in $\text{A}$.
    ///
    /// # Errors
    /// Fails if `way_idx` is out of range or no component has the given `label`.
///
/// # Examples
///
/// ```
/// # use filter_design_lsp::sim::*;
/// # use filter_design_lsp::lc::{LcFilter, LcTopology, TerminationSpec};
/// # use filter_design_lsp::prototypes::FilterFamily;
/// # use filter_design_lsp::transform::FilterBand;
/// # let term = TerminationSpec::VoltageSource { load_ohm: 8.0 };
/// # let lp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Lowpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// # let hp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Highpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// # let xo = MultiWayCrossover::new(
/// #     SPL_REF_VOLTAGE_RMS,
/// #     0.0,
/// #     vec![
/// #         CrossoverWay::normal("Woofer", lp).with_acoustics(DriverAcoustics::ideal_flat(88.0, 0.0)?),
/// #         CrossoverWay::normal("Tweeter", hp).with_acoustics(DriverAcoustics::ideal_flat(88.0, 0.0)?),
/// #     ],
/// # )?;
/// # let freqs = [500.0, 2_000.0, 8_000.0];
/// # let sweep = xo.simulate_sweep(&freqs)?;
/// let label = sweep.snapshots[0].branches[0].components[0].label.clone();
/// let i = sweep.component_current_rms_amp(0, &label)?;
/// assert_eq!(i.len(), 3);
/// assert!(i.iter().all(|x| x.is_finite() && *x >= 0.0));
/// assert!(sweep.component_current_rms_amp(0, "does-not-exist").is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn component_current_rms_amp(
        &self,
        way_idx: usize,
        label: &str,
    ) -> LspResult<Vec<f64>> {
        self.validate_way_idx(way_idx)?;
        let mut out = Vec::with_capacity(self.snapshots.len());
        for s in &self.snapshots {
            let comp = s.branches[way_idx]
                .component(label)
                .ok_or_else(|| LspError::ComponentNotFound(label.to_owned()))?;
            out.push(comp.current_rms_amp());
        }
        Ok(out)
    }

    /// Power loss $P_{\text{loss},k}(f)$ of a single component in $\text{W}$.
    ///
    /// # Errors
    /// Fails if `way_idx` is out of range or no component has the given `label`.
///
/// # Examples
///
/// ```
/// # use filter_design_lsp::sim::*;
/// # use filter_design_lsp::lc::{LcFilter, LcTopology, TerminationSpec};
/// # use filter_design_lsp::prototypes::FilterFamily;
/// # use filter_design_lsp::transform::FilterBand;
/// # let term = TerminationSpec::VoltageSource { load_ohm: 8.0 };
/// # let lp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Lowpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// # let hp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Highpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// # let xo = MultiWayCrossover::new(
/// #     SPL_REF_VOLTAGE_RMS,
/// #     0.0,
/// #     vec![
/// #         CrossoverWay::normal("Woofer", lp).with_acoustics(DriverAcoustics::ideal_flat(88.0, 0.0)?),
/// #         CrossoverWay::normal("Tweeter", hp).with_acoustics(DriverAcoustics::ideal_flat(88.0, 0.0)?),
/// #     ],
/// # )?;
/// # let freqs = [500.0, 2_000.0, 8_000.0];
/// # let sweep = xo.simulate_sweep(&freqs)?;
/// let label = sweep.snapshots[0].branches[0].components[0].label.clone();
/// let p = sweep.component_power_loss_watts(0, &label)?;
/// assert_eq!(p.len(), 3);
/// assert!(p.iter().all(|x| x.is_finite() && *x >= 0.0));
/// assert!(sweep.component_power_loss_watts(0, "does-not-exist").is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn component_power_loss_watts(
        &self,
        way_idx: usize,
        label: &str,
    ) -> LspResult<Vec<f64>> {
        self.validate_way_idx(way_idx)?;
        let mut out = Vec::with_capacity(self.snapshots.len());
        for s in &self.snapshots {
            let comp = s.branches[way_idx]
                .component(label)
                .ok_or_else(|| LspError::ComponentNotFound(label.to_owned()))?;
            out.push(comp.real_power_watts);
        }
        Ok(out)
    }

    /// Total thermal power loss of all crossover components over frequency in $\text{W}$.
///
/// # Examples
///
/// ```
/// # use filter_design_lsp::sim::*;
/// # use filter_design_lsp::lc::{LcFilter, LcTopology, TerminationSpec};
/// # use filter_design_lsp::prototypes::FilterFamily;
/// # use filter_design_lsp::transform::FilterBand;
/// # let term = TerminationSpec::VoltageSource { load_ohm: 8.0 };
/// # let lp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Lowpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// # let hp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Highpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// # let xo = MultiWayCrossover::new(
/// #     SPL_REF_VOLTAGE_RMS,
/// #     0.0,
/// #     vec![
/// #         CrossoverWay::normal("Woofer", lp).with_acoustics(DriverAcoustics::ideal_flat(88.0, 0.0)?),
/// #         CrossoverWay::normal("Tweeter", hp).with_acoustics(DriverAcoustics::ideal_flat(88.0, 0.0)?),
/// #     ],
/// # )?;
/// # let freqs = [500.0, 2_000.0, 8_000.0];
/// # let sweep = xo.simulate_sweep(&freqs)?;
/// let loss = sweep.crossover_loss_watts();
/// assert_eq!(loss.len(), 3);
/// assert!(loss.iter().all(|x| *x >= 0.0));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn crossover_loss_watts(&self) -> Vec<f64> {
        self.snapshots
            .iter()
            .map(|s| s.p_crossover_loss_watts)
            .collect()
    }

    /// Total real power dissipated in all drivers over frequency in $\text{W}$.
///
/// # Examples
///
/// ```
/// # use filter_design_lsp::sim::*;
/// # use filter_design_lsp::lc::{LcFilter, LcTopology, TerminationSpec};
/// # use filter_design_lsp::prototypes::FilterFamily;
/// # use filter_design_lsp::transform::FilterBand;
/// # let term = TerminationSpec::VoltageSource { load_ohm: 8.0 };
/// # let lp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Lowpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// # let hp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Highpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// # let xo = MultiWayCrossover::new(
/// #     SPL_REF_VOLTAGE_RMS,
/// #     0.0,
/// #     vec![
/// #         CrossoverWay::normal("Woofer", lp).with_acoustics(DriverAcoustics::ideal_flat(88.0, 0.0)?),
/// #         CrossoverWay::normal("Tweeter", hp).with_acoustics(DriverAcoustics::ideal_flat(88.0, 0.0)?),
/// #     ],
/// # )?;
/// # let freqs = [500.0, 2_000.0, 8_000.0];
/// # let sweep = xo.simulate_sweep(&freqs)?;
/// let p = sweep.drivers_power_watts();
/// assert_eq!(p.len(), 3);
/// assert!(p.iter().all(|x| *x > 0.0));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn drivers_power_watts(&self) -> Vec<f64> {
        self.snapshots
            .iter()
            .map(|s| s.p_drivers_total_watts)
            .collect()
    }

    /// Finds the impedance minimum `(freq_hz, z_min_ohm)` on the grid (`None` if no finite value).
///
/// # Examples
///
/// ```
/// # use filter_design_lsp::sim::*;
/// # use filter_design_lsp::lc::{LcFilter, LcTopology, TerminationSpec};
/// # use filter_design_lsp::prototypes::FilterFamily;
/// # use filter_design_lsp::transform::FilterBand;
/// # let term = TerminationSpec::VoltageSource { load_ohm: 8.0 };
/// # let lp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Lowpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// # let hp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Highpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// # let xo = MultiWayCrossover::new(
/// #     SPL_REF_VOLTAGE_RMS,
/// #     0.0,
/// #     vec![
/// #         CrossoverWay::normal("Woofer", lp).with_acoustics(DriverAcoustics::ideal_flat(88.0, 0.0)?),
/// #         CrossoverWay::normal("Tweeter", hp).with_acoustics(DriverAcoustics::ideal_flat(88.0, 0.0)?),
/// #     ],
/// # )?;
/// # let freqs = [500.0, 2_000.0, 8_000.0];
/// # let sweep = xo.simulate_sweep(&freqs)?;
/// let (f, z) = sweep.min_impedance_point().expect("non-empty sweep");
/// assert!(freqs.contains(&f));
/// assert!(sweep.total_impedance_mag_ohm().iter().all(|x| *x >= z));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn min_impedance_point(&self) -> Option<(f64, f64)> {
        self.snapshots
            .iter()
            .map(|s| (s.freq_hz, s.z_total.norm()))
            .filter(|(_, z)| z.is_finite())
            .min_by(|a, b| a.1.total_cmp(&b.1))
    }

    /// Finds the maximum amplifier current `(freq_hz, i_max_rms_amp)` on the grid (`None` if no finite value).
///
/// # Examples
///
/// ```
/// # use filter_design_lsp::sim::*;
/// # use filter_design_lsp::lc::{LcFilter, LcTopology, TerminationSpec};
/// # use filter_design_lsp::prototypes::FilterFamily;
/// # use filter_design_lsp::transform::FilterBand;
/// # let term = TerminationSpec::VoltageSource { load_ohm: 8.0 };
/// # let lp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Lowpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// # let hp = LcFilter::design(FilterFamily::LinkwitzRiley, 4, FilterBand::Highpass { cutoff_hz: 2_000.0 }, term, LcTopology::TSeriesFirst)?;
/// # let xo = MultiWayCrossover::new(
/// #     SPL_REF_VOLTAGE_RMS,
/// #     0.0,
/// #     vec![
/// #         CrossoverWay::normal("Woofer", lp).with_acoustics(DriverAcoustics::ideal_flat(88.0, 0.0)?),
/// #         CrossoverWay::normal("Tweeter", hp).with_acoustics(DriverAcoustics::ideal_flat(88.0, 0.0)?),
/// #     ],
/// # )?;
/// # let freqs = [500.0, 2_000.0, 8_000.0];
/// # let sweep = xo.simulate_sweep(&freqs)?;
/// let (f, i) = sweep.max_amp_current_point().expect("non-empty sweep");
/// assert!(freqs.contains(&f));
/// assert!(sweep.amp_current_rms_amp().iter().all(|x| *x <= i));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn max_amp_current_point(&self) -> Option<(f64, f64)> {
        self.snapshots
            .iter()
            .map(|s| (s.freq_hz, s.i_amp_rms.norm()))
            .filter(|(_, i)| i.is_finite())
            .max_by(|a, b| a.1.total_cmp(&b.1))
    }

    fn validate_way_idx(&self, way_idx: usize) -> LspResult<()> {
        if way_idx >= self.way_names.len() {
            return Err(LspError::WayIndexOutOfBounds {
                index: way_idx,
                num_ways: self.way_names.len(),
            });
        }
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::lc::{DriverResonance, LoadModel, SpeakerDriverLoad};
    use crate::sim::log_freq_grid;
    use approx::assert_abs_diff_eq;

    pub(crate) fn sample_lossy_three_way() -> MultiWayCrossover {
        let term = TerminationSpec::VoltageSource { load_ohm: 8.0 };

        let woofer_driver = SpeakerDriverLoad::new(
            6.2,
            1.2e-3,
            Some(DriverResonance::from_thiele_small(6.2, 38.0, 4.2, 0.38).unwrap()),
        )
        .unwrap();
        let (wz_r, wz_c) = woofer_driver.recommended_zobel().unwrap();
        let mut woofer = LcFilter::design(
            FilterFamily::LinkwitzRiley,
            4,
            FilterBand::Lowpass { cutoff_hz: 450.0 },
            term,
            LcTopology::TSeriesFirst,
        )
        .unwrap()
        .with_inductor_losses(0.35, Some(40.0))
        .unwrap()
        .with_capacitor_losses(0.03, 0.001)
        .unwrap()
        .with_load(LoadModel::SpeakerDriver(woofer_driver));
        woofer.append_zobel(wz_r, wz_c).unwrap();

        let mid_driver = SpeakerDriverLoad::new(
            6.8,
            0.35e-3,
            Some(DriverResonance::from_thiele_small(6.8, 110.0, 3.6, 0.48).unwrap()),
        )
        .unwrap();
        let (mz_r, mz_c) = mid_driver.recommended_zobel().unwrap();
        let mut mid = design_midrange_bandpass_lc(
            FilterFamily::LinkwitzRiley,
            4,
            450.0,
            3_500.0,
            8.0,
            MidrangeBandpassKind::CascadedHighLow,
        )
        .unwrap()
        .with_inductor_losses(0.22, Some(45.0))
        .unwrap()
        .with_capacitor_losses(0.02, 0.0008)
        .unwrap()
        .with_load(LoadModel::SpeakerDriver(mid_driver));
        mid.append_lpad(3.0, 8.0).unwrap();
        mid.append_zobel(mz_r, mz_c).unwrap();

        let tweeter_driver = SpeakerDriverLoad::new(
            6.4,
            0.05e-3,
            Some(DriverResonance::from_thiele_small(6.4, 900.0, 2.8, 0.72).unwrap()),
        )
        .unwrap();
        let mut tweeter = LcFilter::design(
            FilterFamily::LinkwitzRiley,
            4,
            FilterBand::Highpass { cutoff_hz: 3_500.0 },
            term,
            LcTopology::TSeriesFirst,
        )
        .unwrap()
        .with_inductor_losses(0.15, Some(50.0))
        .unwrap()
        .with_capacitor_losses(0.015, 0.0005)
        .unwrap()
        .with_load(LoadModel::SpeakerDriver(tweeter_driver));
        tweeter.append_lpad(4.5, 8.0).unwrap();

        MultiWayCrossover::three_way(
            20.0,
            0.08,
            CrossoverWay::normal("Woofer", woofer),
            CrossoverWay::normal("Midrange", mid),
            CrossoverWay::normal("Tweeter", tweeter),
        )
        .unwrap()
    }

    #[test]
    fn three_way_kcl_kvl_and_tellegen_energy_conservation() {
        let xo = sample_lossy_three_way();
        let freqs = log_freq_grid(20.0, 20_000.0, 200).unwrap();
        let sweep = xo.simulate_sweep(&freqs).unwrap();

        for snap in &sweep.snapshots {
            let i_sum: Complex64 = snap.branches.iter().map(|b| b.i_in_rms).sum();
            assert!((snap.i_amp_rms - i_sum).norm() < 1e-12);
            let v_check = snap.v_bus_rms + snap.i_amp_rms * xo.amp_output_ohm;
            assert!((snap.v_amp_rms - v_check).norm() < 1e-12);

            let p_rhs = snap.p_crossover_loss_watts + snap.p_drivers_total_watts;
            let rel_err = (snap.p_bus_in_watts - p_rhs).abs() / snap.p_bus_in_watts.max(1e-12);
            assert!(
                rel_err < 1e-11,
                "Tellegen-Verletzung bei f={:.1} Hz: rel_err={rel_err:e}",
                snap.freq_hz
            );

            let p_amp_rhs = snap.p_amp_internal_loss_watts + snap.p_bus_in_watts;
            let rel_amp = (snap.p_amp_total_watts - p_amp_rhs).abs() / snap.p_amp_total_watts.max(1e-12);
            assert!(rel_amp < 1e-11);
        }

        assert!(sweep.min_impedance_point().is_some());
        assert!(sweep.max_amp_current_point().is_some());
    }

    #[test]
    fn three_way_current_routing_and_dc_rdc_divider_are_physical() {
        let xo = sample_lossy_three_way();

        let s_bass = xo.solve_ac_hz(50.0).unwrap();
        let i_w_bass = s_bass.branches[0].i_in_rms.norm();
        let i_m_bass = s_bass.branches[1].i_in_rms.norm();
        let i_t_bass = s_bass.branches[2].i_in_rms.norm();
        assert!(i_w_bass > 0.90 * s_bass.i_amp_rms.norm());
        // The capacitive input current into the tweeter's first series capacitor stays small;
        // the actual tweeter driver current is practically zero.
        assert!(i_t_bass < 0.05 * i_w_bass);
        assert!(s_bass.branches[2].i_load_rms.norm() < 0.001 * s_bass.branches[0].i_load_rms.norm());
        assert!(i_m_bass < 0.1 * i_w_bass);

        let s_mid = xo.solve_ac_hz(1_200.0).unwrap();
        let i_w_mid = s_mid.branches[0].i_in_rms.norm();
        let i_m_mid = s_mid.branches[1].i_in_rms.norm();
        let i_t_mid = s_mid.branches[2].i_in_rms.norm();
        assert!(i_m_mid > i_w_mid && i_m_mid > i_t_mid);

        let s_high = xo.solve_ac_hz(12_000.0).unwrap();
        let i_w_high = s_high.branches[0].i_in_rms.norm();
        let i_m_high = s_high.branches[1].i_in_rms.norm();
        let i_t_high = s_high.branches[2].i_in_rms.norm();
        assert!(i_t_high > i_m_high && i_t_high > 10.0 * i_w_high);

        // Pure DC voltage divider at 1 Hz on an 8 ohm resistive load with two series inductors of 0.35 ohm each.
        let lp_rdc = LcFilter::design(
            FilterFamily::LinkwitzRiley,
            4,
            FilterBand::Lowpass { cutoff_hz: 450.0 },
            TerminationSpec::VoltageSource { load_ohm: 8.0 },
            LcTopology::TSeriesFirst,
        )
        .unwrap()
        .with_inductor_losses(0.35, None)
        .unwrap();
        let s_dc = lp_rdc.simulate_ac_hz(1.0, Complex64::new(10.0, 0.0)).unwrap();
        let r_dc_total = 0.70;
        let expected_v = 10.0 * 8.0 / (8.0 + r_dc_total);
        assert_abs_diff_eq!(s_dc.v_load_rms.norm(), expected_v, epsilon = 1e-3);
    }

    #[test]
    fn ideal_lr2_inverted_and_lr4_normal_sum_flat() {
        let term = TerminationSpec::VoltageSource { load_ohm: 8.0 };
        let freqs = log_freq_grid(40.0, 16_000.0, 80).unwrap();

        // Exact two-way Linkwitz-Riley summation (without cascade loading effects).
        for (order, tw_pol) in [(2usize, Polarity::Inverted), (4usize, Polarity::Normal)] {
            let wf = LcFilter::design(
                FilterFamily::LinkwitzRiley,
                order,
                FilterBand::Lowpass { cutoff_hz: 2_000.0 },
                term,
                LcTopology::TSeriesFirst,
            )
            .unwrap();
            let tw = LcFilter::design(
                FilterFamily::LinkwitzRiley,
                order,
                FilterBand::Highpass { cutoff_hz: 2_000.0 },
                term,
                LcTopology::TSeriesFirst,
            )
            .unwrap();
            let xo2 = MultiWayCrossover::new(
                10.0,
                0.0,
                vec![
                    CrossoverWay::normal("Woofer", wf),
                    CrossoverWay::new("Tweeter", tw, tw_pol),
                ],
            )
            .unwrap();
            let sweep = xo2.simulate_sweep(&freqs).unwrap();
            for (f, db) in freqs.iter().zip(sweep.sum_gain_db()) {
                assert!(
                    db.abs() < 1e-8,
                    "2-Wege LR{order} Abweichung bei {f:.1} Hz: {db:.2e} dB"
                );
            }
        }

        // Three-way Linkwitz-Riley with an unbuffered passive HP+LP midrange band-pass:
        // The real loading at the undecoupled HP/LP coupling node causes a
        // typical boost of about 2..3 dB (smoothed out with chifit in phase 7),
        // but no cancellation dip with correct polarity.
        for (order, mid_pol, max_spread_db) in [
            (2usize, Polarity::Inverted, 2.5_f64),
            (4usize, Polarity::Normal, 3.5_f64),
        ] {
            let wf = LcFilter::design(
                FilterFamily::LinkwitzRiley,
                order,
                FilterBand::Lowpass { cutoff_hz: 400.0 },
                term,
                LcTopology::TSeriesFirst,
            )
            .unwrap();
            let mid = design_midrange_bandpass_lc(
                FilterFamily::LinkwitzRiley,
                order,
                400.0,
                4_000.0,
                8.0,
                MidrangeBandpassKind::CascadedHighLow,
            )
            .unwrap();
            let tw = LcFilter::design(
                FilterFamily::LinkwitzRiley,
                order,
                FilterBand::Highpass { cutoff_hz: 4_000.0 },
                term,
                LcTopology::TSeriesFirst,
            )
            .unwrap();

            let xo = MultiWayCrossover::three_way(
                10.0,
                0.0,
                CrossoverWay::normal("Woofer", wf.clone()),
                CrossoverWay::new("Midrange", mid.clone(), mid_pol),
                CrossoverWay::normal("Tweeter", tw.clone()),
            )
            .unwrap();

            let sweep = xo.simulate_sweep(&freqs).unwrap();
            let sum_db = sweep.sum_gain_db();
            let max_db = sum_db.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let min_db = sum_db.iter().copied().fold(f64::INFINITY, f64::min);
            assert!(
                (max_db - min_db) < max_spread_db,
                "3-Wege LR{order}-Summe zu ungleichmäßig: min={min_db:.2} dB, max={max_db:.2} dB"
            );

            // Verify the LR2 polarity rule: a normal connection produces cancellation.
            if order == 2 {
                let xo_wrong = MultiWayCrossover::three_way(
                    10.0,
                    0.0,
                    CrossoverWay::normal("Woofer", wf),
                    CrossoverWay::normal("Midrange", mid),
                    CrossoverWay::normal("Tweeter", tw),
                )
                .unwrap();
                let wrong_min = xo_wrong
                    .simulate_sweep(&freqs)
                    .unwrap()
                    .sum_gain_db()
                    .into_iter()
                    .fold(f64::INFINITY, f64::min);
                assert!(wrong_min < -20.0);
            }
        }
    }

    #[test]
    fn acoustic_spl_sum_stays_flat_with_lpad_and_reverse_null_tracks_offset() {
        let term = TerminationSpec::VoltageSource { load_ohm: 8.0 };
        let wf = LcFilter::design(
            FilterFamily::LinkwitzRiley,
            4,
            FilterBand::Lowpass { cutoff_hz: 2_000.0 },
            term,
            LcTopology::TSeriesFirst,
        )
        .unwrap();
        let mut tw = LcFilter::design(
            FilterFamily::LinkwitzRiley,
            4,
            FilterBand::Highpass { cutoff_hz: 2_000.0 },
            term,
            LcTopology::TSeriesFirst,
        )
        .unwrap();
        // The tweeter is 6 dB louder and is matched with a -6 dB L-pad.
        tw.append_lpad(6.0, 8.0).unwrap();

        let xo = MultiWayCrossover::new(
            SPL_REF_VOLTAGE_RMS,
            0.0,
            vec![
                CrossoverWay::normal("Woofer", wf.clone())
                    .with_acoustics(DriverAcoustics::ideal_flat(88.0, 0.0).unwrap()),
                CrossoverWay::normal("Tweeter", tw.clone())
                    .with_acoustics(DriverAcoustics::ideal_flat(94.0, 0.0).unwrap()),
            ],
        )
        .unwrap();

        let freqs = log_freq_grid(20.0, 20_000.0, 200).unwrap();
        let sweep = xo.simulate_sweep(&freqs).unwrap();
        let elec_sum = sweep.sum_gain_db();
        assert!(
            ((elec_sum[0] - elec_sum[elec_sum.len() - 1]) - 6.0).abs() < 1e-3,
            "Elektrische Summe sollte wegen -6-dB-L-Pad abfallen"
        );

        let spl_sum = sweep.spl_sum_db(0.0, 1.0).unwrap();
        let min_spl = spl_sum.iter().copied().fold(f64::INFINITY, f64::min);
        let max_spl = spl_sum.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        assert!(
            (max_spl - min_spl) < 1e-9 && (min_spl - 88.0).abs() < 1e-9,
            "Akustische Summe nicht flach bei 88 dB: min={min_spl}, max={max_spl}"
        );

        let align = xo
            .analyze_crossover_pair(0, 1, 2_000.0, 1.0, 0.0, 1.0)
            .unwrap();
        assert!(align.phase_diff_deg_at_xo.abs() < 1e-9);
        assert!(align.rms_phase_error_deg < 1e-9);
        assert!(
            align.reverse_null_depth_db_at_xo > 100.0,
            "Reverse-Null-Tiefe = {} dB",
            align.reverse_null_depth_db_at_xo
        );

        // Vertical radiation lobe & acoustic depth offset.
        let xo_geom = MultiWayCrossover::new(
            SPL_REF_VOLTAGE_RMS,
            0.0,
            vec![
                CrossoverWay::normal("Woofer", wf).with_acoustics(
                    DriverAcoustics::ideal_flat(88.0, 25.0)
                        .unwrap()
                        .with_vertical_pos_mm(-70.0)
                        .unwrap(),
                ),
                CrossoverWay::normal("Tweeter", tw).with_acoustics(
                    DriverAcoustics::ideal_flat(94.0, 0.0)
                        .unwrap()
                        .with_vertical_pos_mm(70.0)
                        .unwrap(),
                ),
            ],
        )
        .unwrap();
        let on_axis = xo_geom.spl_sum_db_hz(2_000.0, 0.0, 2.0).unwrap();
        let off_axis = xo_geom.spl_sum_db_hz(2_000.0, 30.0, 2.0).unwrap();
        assert!((on_axis - off_axis).abs() > 1.0);
        let align_offset = xo_geom
            .analyze_crossover_pair(0, 1, 2_000.0, 1.0, 0.0, 2.0)
            .unwrap();
        assert!(align_offset.reverse_null_depth_db_at_xo < 20.0);

        // MeasuredFrd branch integration (flat 90 dB FRD at the 88 dB level with a -2 dB offset).
        let frd_flat = FrdCurve::new(
            vec![20.0, 1_000.0, 20_000.0],
            vec![90.0, 90.0, 90.0],
            Some(vec![0.0, 0.0, 0.0]),
        )
        .unwrap()
        .with_spl_offset_db(-2.0)
        .unwrap();
        let xo_frd = MultiWayCrossover::new(
            SPL_REF_VOLTAGE_RMS,
            0.0,
            vec![
                CrossoverWay::normal("Full", LcFilter::design(
                    FilterFamily::Butterworth,
                    1,
                    FilterBand::Lowpass { cutoff_hz: 100_000.0 },
                    term,
                    LcTopology::TSeriesFirst,
                ).unwrap())
                .with_acoustics(DriverAcoustics::measured_frd(frd_flat)),
            ],
        )
        .unwrap();
        let spl_frd = xo_frd.spl_sum_db_hz(1_000.0, 0.0, 1.0).unwrap();
        assert!((spl_frd - 88.0).abs() < 1e-2, "spl_frd={spl_frd}");
    }
}
