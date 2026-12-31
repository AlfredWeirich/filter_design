//! Exact two-pass AC network solver for a single passive [`LcFilter`].
//!
//! For a given frequency `freq_hz` and complex supply voltage, computes all
//! stage node voltages, branch currents and – by recursively decomposing the
//! [`TwoTerminal`] trees – the voltage, current, real loss power ($P$) and reactive power ($Q$)
//! of every individual physical component (`L`, `C`, `R`).

use core::f64::consts::{SQRT_2, TAU};
use num_complex::Complex64;

use filter_design::FilterError;

use crate::error::{LspError, LspResult};
use crate::lc::{
    LcFilter, PassiveComponent, StagePlacement, TwoTerminal, analyze_bridged_t_loaded, parallel_z,
};

/// Physical category of a simulated two-terminal element: inductor, capacitor or resistor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComponentKind {
    /// Inductor / coil (`L`).
    Inductor,
    /// Capacitor (`C`).
    Capacitor,
    /// Purely ohmic resistor (`R`).
    Resistor,
}

impl From<&PassiveComponent> for ComponentKind {
    fn from(value: &PassiveComponent) -> Self {
        match value {
            PassiveComponent::Inductor(_) => Self::Inductor,
            PassiveComponent::Capacitor(_) => Self::Capacitor,
            PassiveComponent::Resistor { .. } => Self::Resistor,
        }
    }
}

/// Complex AC quantities (RMS phasors, impedance, powers) of one passive component at a single frequency.
#[derive(Debug, Clone, PartialEq)]
pub struct ComponentAcState {
    /// Unique component label, e.g. `"S1_L"`.
    pub label: String,
    /// Physical kind of the component.
    pub kind: ComponentKind,
    /// Complex component impedance in ohms.
    pub impedance: Complex64,
    /// Complex RMS voltage phasor across the component in volts.
    pub voltage_rms: Complex64,
    /// Complex RMS current phasor through the component in amperes.
    pub current_rms: Complex64,
    /// Dissipated real power $P_{\text{loss},k} = |I_{k,\text{rms}}|^2 \operatorname{Re}\{Z_k\}$ in $\text{W}$.
    pub real_power_watts: f64,
    /// Reactive power $Q_k = |I_{k,\text{rms}}|^2 \operatorname{Im}\{Z_k\}$ in $\text{var}$.
    pub reactive_power_var: f64,
}

impl ComponentAcState {
    /// RMS current magnitude in amperes.
    ///
    /// # Returns
    /// `|I_rms|` (always `>= 0`).
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design_lsp::{ComponentAcState, ComponentKind};
    /// use num_complex::Complex64;
    /// let c = ComponentAcState {
    ///     label: "S1_L".into(),
    ///     kind: ComponentKind::Inductor,
    ///     impedance: Complex64::new(0.0, 8.0),
    ///     voltage_rms: Complex64::new(16.0, 0.0),
    ///     current_rms: Complex64::new(0.0, -2.0),
    ///     real_power_watts: 0.0,
    ///     reactive_power_var: 32.0,
    /// };
    /// assert!((c.current_rms_amp() - 2.0).abs() < 1e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    pub fn current_rms_amp(&self) -> f64 {
        self.current_rms.norm()
    }

    /// Peak current `sqrt(2) * |I_rms|` in amperes.
    ///
    /// # Returns
    /// Sinusoidal peak amplitude of the current.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design_lsp::{ComponentAcState, ComponentKind};
    /// use num_complex::Complex64;
    /// let c = ComponentAcState {
    ///     label: "S1_L".into(),
    ///     kind: ComponentKind::Inductor,
    ///     impedance: Complex64::new(0.0, 8.0),
    ///     voltage_rms: Complex64::new(16.0, 0.0),
    ///     current_rms: Complex64::new(0.0, -2.0),
    ///     real_power_watts: 0.0,
    ///     reactive_power_var: 32.0,
    /// };
    /// assert!((c.current_peak_amp() - 2.0 * 2.0_f64.sqrt()).abs() < 1e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    pub fn current_peak_amp(&self) -> f64 {
        SQRT_2 * self.current_rms.norm()
    }

    /// Current phase angle in degrees, in `(-180, 180]`.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design_lsp::{ComponentAcState, ComponentKind};
    /// use num_complex::Complex64;
    /// let c = ComponentAcState {
    ///     label: "S1_L".into(),
    ///     kind: ComponentKind::Inductor,
    ///     impedance: Complex64::new(0.0, 8.0),
    ///     voltage_rms: Complex64::new(16.0, 0.0),
    ///     current_rms: Complex64::new(0.0, -2.0),
    ///     real_power_watts: 0.0,
    ///     reactive_power_var: 32.0,
    /// };
    /// assert!((c.current_phase_deg() + 90.0).abs() < 1e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    pub fn current_phase_deg(&self) -> f64 {
        self.current_rms.arg().to_degrees()
    }

    /// RMS voltage magnitude in volts.
    ///
    /// # Returns
    /// `|V_rms|` (always `>= 0`).
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design_lsp::{ComponentAcState, ComponentKind};
    /// use num_complex::Complex64;
    /// let c = ComponentAcState {
    ///     label: "S1_L".into(),
    ///     kind: ComponentKind::Inductor,
    ///     impedance: Complex64::new(0.0, 8.0),
    ///     voltage_rms: Complex64::new(16.0, 0.0),
    ///     current_rms: Complex64::new(0.0, -2.0),
    ///     real_power_watts: 0.0,
    ///     reactive_power_var: 32.0,
    /// };
    /// assert!((c.voltage_rms_volt() - 16.0).abs() < 1e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    pub fn voltage_rms_volt(&self) -> f64 {
        self.voltage_rms.norm()
    }

    /// Peak voltage `sqrt(2) * |V_rms|` in volts.
    ///
    /// # Returns
    /// Sinusoidal peak amplitude of the voltage.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design_lsp::{ComponentAcState, ComponentKind};
    /// use num_complex::Complex64;
    /// let c = ComponentAcState {
    ///     label: "S1_L".into(),
    ///     kind: ComponentKind::Inductor,
    ///     impedance: Complex64::new(0.0, 8.0),
    ///     voltage_rms: Complex64::new(16.0, 0.0),
    ///     current_rms: Complex64::new(0.0, -2.0),
    ///     real_power_watts: 0.0,
    ///     reactive_power_var: 32.0,
    /// };
    /// assert!((c.voltage_peak_volt() - 16.0 * 2.0_f64.sqrt()).abs() < 1e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    pub fn voltage_peak_volt(&self) -> f64 {
        SQRT_2 * self.voltage_rms.norm()
    }

    /// Voltage phase angle in degrees, in `(-180, 180]`.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design_lsp::{ComponentAcState, ComponentKind};
    /// use num_complex::Complex64;
    /// let c = ComponentAcState {
    ///     label: "S1_L".into(),
    ///     kind: ComponentKind::Inductor,
    ///     impedance: Complex64::new(0.0, 8.0),
    ///     voltage_rms: Complex64::new(16.0, 0.0),
    ///     current_rms: Complex64::new(0.0, -2.0),
    ///     real_power_watts: 0.0,
    ///     reactive_power_var: 32.0,
    /// };
    /// assert!(c.voltage_phase_deg().abs() < 1e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    pub fn voltage_phase_deg(&self) -> f64 {
        self.voltage_rms.arg().to_degrees()
    }
}

/// Complex node and branch quantities (RMS phasors) of a single ladder stage.
#[derive(Debug, Clone, PartialEq)]
pub struct StageAcState {
    /// Zero-based index of the stage within `LcFilter::stages`.
    pub stage_index: usize,
    /// Placement of the stage (series, shunt, ...).
    pub placement: StagePlacement,
    /// Total complex impedance of the stage branch in ohms.
    pub z_branch: Complex64,
    /// Node voltage on the source side of the stage in volts RMS.
    pub v_left_rms: Complex64,
    /// Node voltage on the load side of the stage in volts RMS.
    pub v_right_rms: Complex64,
    /// Voltage across the stage branch in volts RMS.
    pub v_branch_rms: Complex64,
    /// Current flowing into the stage from the source side in amperes RMS.
    pub i_left_rms: Complex64,
    /// Current flowing out of the stage towards the load in amperes RMS.
    pub i_right_rms: Complex64,
    /// Current through the stage branch in amperes RMS.
    pub i_branch_rms: Complex64,
}

/// Complete AC simulation result of one [`LcFilter`] at a single frequency.
///
/// Obtained from [`solve_branch_from_source_hz`], [`solve_branch_at_bus_hz`],
/// [`simulate_branch_sweep`] or `LcFilter::simulate_ac_hz`.
#[derive(Debug, Clone, PartialEq)]
pub struct BranchAcSnapshot {
    /// Evaluated frequency in hertz.
    pub freq_hz: f64,
    /// Open-circuit source voltage (EMF) in volts RMS.
    pub v_source_rms: Complex64,
    /// Terminal voltage at the filter input (after the source resistance) in volts RMS.
    pub v_in_rms: Complex64,
    /// Input current into the filter branch in amperes RMS.
    pub i_in_rms: Complex64,
    /// Complex input impedance of the branch in ohms.
    pub z_in: Complex64,
    /// Complex load impedance in ohms.
    pub z_load: Complex64,
    /// Voltage across the termination load in volts RMS.
    pub v_load_rms: Complex64,
    /// Current through the termination load in amperes RMS.
    pub i_load_rms: Complex64,
    /// Power dissipated in the source resistance `R_S` in watts.
    pub p_source_resistor_watts: f64,
    /// Real power drawn at the filter input (excluding `R_S`) in watts.
    pub p_in_watts: f64,
    /// Reactive power at the filter input (excluding `R_S`) in var.
    pub q_in_var: f64,
    /// Real power dissipated in the load in watts.
    pub p_load_watts: f64,
    /// Reactive power in the load in var.
    pub q_load_var: f64,
    /// Sum of the real power losses of all filter components in watts.
    pub p_loss_components_watts: f64,
    /// Per-stage quantities, ordered from source to load.
    pub stages: Vec<StageAcState>,
    /// Per-component voltages, currents and losses.
    pub components: Vec<ComponentAcState>,
}

impl BranchAcSnapshot {
    /// Looks up the AC state of a component by its label.
    ///
    /// # Arguments
    /// * `label` - Component label as reported in [`ComponentAcState::label`].
    ///
    /// # Returns
    /// `Some(state)` if a component with that label exists, otherwise `None`.
    ///
    /// # Examples
    ///
    /// ```
    /// # use filter_design_lsp::{FilterBand, FilterFamily, LcFilter, LcTopology, TerminationSpec};
    /// # use num_complex::Complex64;
    /// # let filter = LcFilter::design(
    /// #     FilterFamily::Butterworth,
    /// #     2,
    /// #     FilterBand::Lowpass { cutoff_hz: 1_000.0 },
    /// #     TerminationSpec::VoltageSource { load_ohm: 8.0 },
    /// #     LcTopology::TSeriesFirst,
    /// # )?;
    /// let snap = filter.simulate_ac_hz(500.0, Complex64::new(10.0, 0.0))?;
    /// let first = snap.components[0].label.clone();
    /// assert_eq!(snap.component(&first).unwrap().label, first);
    /// assert!(snap.component("does_not_exist").is_none());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn component(&self, label: &str) -> Option<&ComponentAcState> {
        self.components.iter().find(|c| c.label == label)
    }

    /// Complex voltage transfer ratio `V_load / V_source`.
    ///
    /// # Returns
    /// The ratio, or `0` if the source voltage is (numerically) zero.
    ///
    /// # Examples
    ///
    /// ```
    /// # use filter_design_lsp::{FilterBand, FilterFamily, LcFilter, LcTopology, TerminationSpec};
    /// # use num_complex::Complex64;
    /// # let filter = LcFilter::design(
    /// #     FilterFamily::Butterworth,
    /// #     2,
    /// #     FilterBand::Lowpass { cutoff_hz: 1_000.0 },
    /// #     TerminationSpec::VoltageSource { load_ohm: 8.0 },
    /// #     LcTopology::TSeriesFirst,
    /// # )?;
    /// let snap = filter.simulate_ac_hz(500.0, Complex64::new(10.0, 0.0))?;
    /// // A 2nd-order lowpass at 500 Hz (fc = 1 kHz) passes most of the signal.
    /// let h = snap.transfer_ratio();
    /// assert!(h.norm() > 0.9 && h.norm() < 1.2);
    /// let zero = filter.simulate_ac_hz(500.0, Complex64::new(0.0, 0.0))?;
    /// assert_eq!(zero.transfer_ratio(), Complex64::new(0.0, 0.0));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn transfer_ratio(&self) -> Complex64 {
        if self.v_source_rms.norm_sqr() <= 1e-60 {
            Complex64::new(0.0, 0.0)
        } else {
            self.v_load_rms / self.v_source_rms
        }
    }

    /// Efficiency `eta = P_load / P_in` referred to the filter input terminals.
    ///
    /// # Returns
    /// A value clamped to `0..=1`; `0.0` if no input power is drawn.
    ///
    /// # Examples
    ///
    /// ```
    /// # use filter_design_lsp::{FilterBand, FilterFamily, LcFilter, LcTopology, TerminationSpec};
    /// # use num_complex::Complex64;
    /// # let filter = LcFilter::design(
    /// #     FilterFamily::Butterworth,
    /// #     2,
    /// #     FilterBand::Lowpass { cutoff_hz: 1_000.0 },
    /// #     TerminationSpec::VoltageSource { load_ohm: 8.0 },
    /// #     LcTopology::TSeriesFirst,
    /// # )?;
    /// let snap = filter.simulate_ac_hz(500.0, Complex64::new(10.0, 0.0))?;
    /// let eta = snap.efficiency();
    /// assert!((0.0..=1.0).contains(&eta));
    /// // Lossless filter: nearly all input power reaches the load.
    /// assert!(eta > 0.99);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn efficiency(&self) -> f64 {
        if self.p_in_watts > 0.0 {
            (self.p_load_watts / self.p_in_watts).clamp(0.0, 1.0)
        } else {
            0.0
        }
    }
}

/// Solves one filter branch driven by an ideal terminal voltage `v_in_rms` directly at the
/// filter input (no source resistance; used by the parallel multi-way bus solver).
///
/// # Arguments
/// * `filter` - The filter branch to analyse.
/// * `freq_hz` - Frequency in hertz (finite, `> 0`).
/// * `v_in_rms` - Complex input terminal voltage in volts RMS (finite).
///
/// # Returns
/// A [`BranchAcSnapshot`] with all stage, load and component quantities.
///
/// # Errors
/// Returns an error for a non-finite or non-positive frequency, a non-finite voltage, or an
/// ideal short circuit (`Z_in = 0`) across a non-zero voltage.
///
/// # Examples
///
/// ```
/// # use filter_design_lsp::{FilterBand, FilterFamily, LcFilter, LcTopology, TerminationSpec};
/// # use num_complex::Complex64;
/// # let filter = LcFilter::design(
/// #     FilterFamily::Butterworth,
/// #     2,
/// #     FilterBand::Lowpass { cutoff_hz: 1_000.0 },
/// #     TerminationSpec::VoltageSource { load_ohm: 8.0 },
/// #     LcTopology::TSeriesFirst,
/// # )?;
/// use filter_design_lsp::solve_branch_at_bus_hz;
/// let snap = solve_branch_at_bus_hz(&filter, 500.0, Complex64::new(10.0, 0.0))?;
/// assert!((snap.v_in_rms - Complex64::new(10.0, 0.0)).norm() < 1e-12);
/// assert_eq!(snap.p_source_resistor_watts, 0.0);
/// assert!(solve_branch_at_bus_hz(&filter, 0.0, Complex64::new(10.0, 0.0)).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn solve_branch_at_bus_hz(
    filter: &LcFilter,
    freq_hz: f64,
    v_in_rms: Complex64,
) -> LspResult<BranchAcSnapshot> {
    validate_inputs(freq_hz, v_in_rms)?;
    let omega = TAU * freq_hz;
    let (z_load, z_stage, z_after, z_in) = backward_impedances(filter, omega);

    let i_in = if z_in.norm_sqr() <= 1e-60 {
        if v_in_rms.norm_sqr() <= 1e-60 {
            Complex64::new(0.0, 0.0)
        } else {
            return Err(LspError::SynthesisFailed(
                "Kurzschluss (Z_in = 0 Ω) direkt an idealer Bus-Spannungsquelle".into(),
            ));
        }
    } else {
        v_in_rms / z_in
    };

    forward_solve(
        filter,
        freq_hz,
        omega,
        v_in_rms,
        v_in_rms,
        i_in,
        0.0,
        z_load,
        &z_stage,
        &z_after,
        z_in,
    )
}

/// Solves one filter branch driven by an open-circuit source voltage (EMF) `v_source_rms`
/// through the source resistance `R_S` stored in `filter.termination`.
///
/// # Arguments
/// * `filter` - The filter branch to analyse.
/// * `freq_hz` - Frequency in hertz (finite, `> 0`).
/// * `v_source_rms` - Complex source EMF in volts RMS (finite).
///
/// # Returns
/// A [`BranchAcSnapshot`]; power balance holds: `p_in = p_load + p_loss_components`.
///
/// # Errors
/// Returns an error for a non-finite or non-positive frequency or a non-finite voltage.
///
/// # Examples
///
/// ```
/// # use filter_design_lsp::{FilterBand, FilterFamily, LcFilter, LcTopology, TerminationSpec};
/// # use num_complex::Complex64;
/// # let filter = LcFilter::design(
/// #     FilterFamily::Butterworth,
/// #     2,
/// #     FilterBand::Lowpass { cutoff_hz: 1_000.0 },
/// #     TerminationSpec::VoltageSource { load_ohm: 8.0 },
/// #     LcTopology::TSeriesFirst,
/// # )?;
/// use filter_design_lsp::solve_branch_from_source_hz;
/// let snap = solve_branch_from_source_hz(&filter, 500.0, Complex64::new(10.0, 0.0))?;
/// let p_sum = snap.p_load_watts + snap.p_loss_components_watts;
/// assert!((snap.p_in_watts - p_sum).abs() / snap.p_in_watts < 1e-9);
/// assert!(solve_branch_from_source_hz(&filter, -1.0, Complex64::new(10.0, 0.0)).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn solve_branch_from_source_hz(
    filter: &LcFilter,
    freq_hz: f64,
    v_source_rms: Complex64,
) -> LspResult<BranchAcSnapshot> {
    validate_inputs(freq_hz, v_source_rms)?;
    let r_s = filter.termination.source_ohm();
    if r_s == 0.0 {
        return solve_branch_at_bus_hz(filter, freq_hz, v_source_rms);
    }

    let omega = TAU * freq_hz;
    let (z_load, z_stage, z_after, z_in) = backward_impedances(filter, omega);

    let (v_in, i_in) = if z_in.norm_sqr() <= 1e-60 {
        (Complex64::new(0.0, 0.0), v_source_rms / r_s)
    } else {
        let y_in = Complex64::new(1.0, 0.0) / z_in;
        let v_bus = v_source_rms / (Complex64::new(1.0, 0.0) + y_in * r_s);
        let i_bus = v_bus * y_in;
        (v_bus, i_bus)
    };
    let p_source_resistor_watts = i_in.norm_sqr() * r_s;

    forward_solve(
        filter,
        freq_hz,
        omega,
        v_source_rms,
        v_in,
        i_in,
        p_source_resistor_watts,
        z_load,
        &z_stage,
        &z_after,
        z_in,
    )
}

/// Runs a frequency sweep of one [`LcFilter`] over `freqs_hz`.
///
/// # Arguments
/// * `filter` - The filter branch to analyse.
/// * `freqs_hz` - Frequencies in hertz (each finite and `> 0`).
/// * `v_source_rms` - Complex source EMF in volts RMS.
///
/// # Returns
/// One [`BranchAcSnapshot`] per frequency, in input order.
///
/// # Errors
/// Fails on the first invalid frequency or voltage (see [`solve_branch_from_source_hz`]).
///
/// # Examples
///
/// ```
/// # use filter_design_lsp::{FilterBand, FilterFamily, LcFilter, LcTopology, TerminationSpec};
/// # use num_complex::Complex64;
/// # let filter = LcFilter::design(
/// #     FilterFamily::Butterworth,
/// #     2,
/// #     FilterBand::Lowpass { cutoff_hz: 1_000.0 },
/// #     TerminationSpec::VoltageSource { load_ohm: 8.0 },
/// #     LcTopology::TSeriesFirst,
/// # )?;
/// use filter_design_lsp::simulate_branch_sweep;
/// let freqs = [100.0, 1_000.0, 10_000.0];
/// let sweep = simulate_branch_sweep(&filter, &freqs, Complex64::new(10.0, 0.0))?;
/// assert_eq!(sweep.len(), 3);
/// // Lowpass: the load voltage falls with frequency.
/// assert!(sweep[0].v_load_rms.norm() > sweep[2].v_load_rms.norm());
/// assert!(simulate_branch_sweep(&filter, &[0.0], Complex64::new(10.0, 0.0)).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn simulate_branch_sweep(
    filter: &LcFilter,
    freqs_hz: &[f64],
    v_source_rms: Complex64,
) -> LspResult<Vec<BranchAcSnapshot>> {
    let mut out = Vec::with_capacity(freqs_hz.len());
    for &f in freqs_hz {
        out.push(solve_branch_from_source_hz(filter, f, v_source_rms)?);
    }
    Ok(out)
}

fn validate_inputs(freq_hz: f64, v_rms: Complex64) -> LspResult<()> {
    if !freq_hz.is_finite() || freq_hz <= 0.0 {
        return Err(FilterError::InvalidAnalogFrequency(freq_hz).into());
    }
    if !v_rms.re.is_finite() || !v_rms.im.is_finite() {
        return Err(LspError::InvalidComponentValue {
            name: "v_rms",
            value: v_rms.norm(),
        });
    }
    Ok(())
}

/// Pass 1: computes all stage and remaining-network impedances from right to left.
fn backward_impedances(
    filter: &LcFilter,
    omega: f64,
) -> (Complex64, Vec<Complex64>, Vec<Complex64>, Complex64) {
    let n = filter.stages.len();
    let z_load = filter.load.impedance(omega);
    let mut z_stage = vec![Complex64::new(0.0, 0.0); n];
    let mut z_after = vec![Complex64::new(0.0, 0.0); n];
    let mut z_acc = z_load;

    for m in (0..n).rev() {
        let za = z_acc;
        z_after[m] = za;
        match filter.stages[m].placement {
            StagePlacement::Series => {
                let zb = filter.stages[m].branch.impedance(omega);
                z_stage[m] = zb;
                z_acc = zb + za;
            }
            StagePlacement::Shunt => {
                let zb = filter.stages[m].branch.impedance(omega);
                z_stage[m] = zb;
                z_acc = parallel_z(zb, za);
            }
            StagePlacement::BridgedT => {
                if let Some(bt) = filter.stages[m].as_bridged_t() {
                    let sol = analyze_bridged_t_loaded(bt, omega, za);
                    z_stage[m] = sol.z_in;
                    z_acc = sol.z_in;
                } else {
                    let zb = filter.stages[m].branch.impedance(omega);
                    z_stage[m] = zb;
                    z_acc = Complex64::new(1e30, 0.0);
                }
            }
        }
    }

    (z_load, z_stage, z_after, z_acc)
}

/// Pass 2: propagates voltages and currents from left to right down to component level without cancellation.
#[allow(clippy::too_many_arguments)]
fn forward_solve(
    filter: &LcFilter,
    freq_hz: f64,
    omega: f64,
    v_source_rms: Complex64,
    v_in_rms: Complex64,
    i_in_rms: Complex64,
    p_source_resistor_watts: f64,
    z_load: Complex64,
    z_stage: &[Complex64],
    z_after: &[Complex64],
    z_in: Complex64,
) -> LspResult<BranchAcSnapshot> {
    let n = filter.stages.len();
    let mut stages = Vec::with_capacity(n);
    let mut components = Vec::new();

    let mut v_curr = v_in_rms;
    let mut i_curr = i_in_rms;

    for m in 0..n {
        let placement = filter.stages[m].placement;
        let zb = z_stage[m];
        let za = z_after[m];
        let v_left = v_curr;
        let i_left = i_curr;

        let (v_branch, v_right, i_branch, i_right) = match placement {
            StagePlacement::Series => {
                let z_tot = zb + za;
                let max_z = zb.norm().max(za.norm());
                let (vb, vr) = if i_curr.norm_sqr() > 0.0 && z_tot.norm() <= 1e-8 * max_z {
                    // Avoids cancellation near lossless series resonance.
                    (i_curr * zb, i_curr * za)
                } else if z_tot.norm_sqr() > 1e-60 {
                    // Cancellation-free voltage divider: vb + vr == v_left to machine precision.
                    (v_curr * (zb / z_tot), v_curr * (za / z_tot))
                } else {
                    (i_curr * zb, Complex64::new(0.0, 0.0))
                };
                decompose_two_terminal(&filter.stages[m].branch, omega, vb, i_curr, &mut components);
                (vb, vr, i_curr, i_curr)
            }
            StagePlacement::Shunt => {
                let (vb, vr, ib, ir) = if zb.norm_sqr() <= 1e-60 {
                    // Exact shunt short circuit (e.g. lossless Cauer series trap circuit at its transmission zero).
                    (
                        Complex64::new(0.0, 0.0),
                        Complex64::new(0.0, 0.0),
                        i_curr,
                        Complex64::new(0.0, 0.0),
                    )
                } else if za.norm_sqr() <= 1e-60 {
                    // Short circuit further to the right in the branch.
                    (
                        Complex64::new(0.0, 0.0),
                        Complex64::new(0.0, 0.0),
                        Complex64::new(0.0, 0.0),
                        i_curr,
                    )
                } else {
                    // Also captures internal reactive circulating currents at parallel resonance (Y_stage + Y_after == 0).
                    (v_curr, v_curr, v_curr / zb, v_curr / za)
                };
                decompose_two_terminal(&filter.stages[m].branch, omega, vb, ib, &mut components);
                (vb, vr, ib, ir)
            }
            StagePlacement::BridgedT => {
                if let Some(bt) = filter.stages[m].as_bridged_t() {
                    let sol = analyze_bridged_t_loaded(bt, omega, za);
                    let (vr, ir, v_arms, i_arms) = sol.solve_with_v_left(v_curr, i_curr, za);
                    decompose_two_terminal(bt.left_series, omega, v_arms[0], i_arms[0], &mut components);
                    decompose_two_terminal(bt.right_series, omega, v_arms[1], i_arms[1], &mut components);
                    decompose_two_terminal(bt.center_shunt, omega, v_arms[2], i_arms[2], &mut components);
                    decompose_two_terminal(bt.bridge, omega, v_arms[3], i_arms[3], &mut components);
                    (v_curr - vr, vr, i_curr, ir)
                } else {
                    return Err(LspError::SynthesisFailed(
                        "Ungültige BridgedT-Stufe (erwartet 4 Teil-Zweipole)".into(),
                    ));
                }
            }
        };

        stages.push(StageAcState {
            stage_index: m,
            placement,
            z_branch: zb,
            v_left_rms: v_left,
            v_right_rms: v_right,
            v_branch_rms: v_branch,
            i_left_rms: i_left,
            i_right_rms: i_right,
            i_branch_rms: i_branch,
        });

        v_curr = v_right;
        i_curr = i_right;
    }

    let v_load_rms = v_curr;
    let i_load_rms = if z_load.norm_sqr() <= 1e-60 {
        i_curr
    } else {
        v_load_rms / z_load
    };

    let s_in = v_in_rms * i_in_rms.conj();
    let s_load = i_load_rms.norm_sqr() * z_load;
    let p_loss_components_watts = components.iter().map(|c| c.real_power_watts).sum();

    Ok(BranchAcSnapshot {
        freq_hz,
        v_source_rms,
        v_in_rms,
        i_in_rms,
        z_in,
        z_load,
        v_load_rms,
        i_load_rms,
        p_source_resistor_watts,
        p_in_watts: s_in.re,
        q_in_var: s_in.im,
        p_load_watts: s_load.re.max(0.0),
        q_load_var: s_load.im,
        p_loss_components_watts,
        stages,
        components,
    })
}

/// Recursively decomposes an arbitrary [`TwoTerminal`] one-port into the currents and voltages
/// of all contained individual components.
fn decompose_two_terminal(
    branch: &TwoTerminal,
    omega: f64,
    v_across: Complex64,
    i_through: Complex64,
    out: &mut Vec<ComponentAcState>,
) {
    match branch {
        TwoTerminal::Element(comp) => {
            let z = comp.impedance(omega);
            let i_sq = i_through.norm_sqr();
            out.push(ComponentAcState {
                label: comp.label().to_owned(),
                kind: ComponentKind::from(comp),
                impedance: z,
                voltage_rms: v_across,
                current_rms: i_through,
                real_power_watts: (i_sq * z.re).max(0.0),
                reactive_power_var: i_sq * z.im,
            });
        }
        TwoTerminal::Series(children) => {
            let mut z_sum = Complex64::new(0.0, 0.0);
            let mut max_z = 0.0_f64;
            let mut z_children = Vec::with_capacity(children.len());
            for ch in children {
                let zc = ch.impedance(omega);
                z_sum += zc;
                max_z = max_z.max(zc.norm());
                z_children.push(zc);
            }

            let use_voltage_divider = z_sum.norm_sqr() > 1e-60
                && (v_across.norm_sqr() > 0.0 || i_through.norm_sqr() == 0.0)
                && !(i_through.norm_sqr() > 0.0 && z_sum.norm() <= 1e-8 * max_z);

            for (ch, zc) in children.iter().zip(z_children) {
                let v_child = if use_voltage_divider {
                    v_across * (zc / z_sum)
                } else {
                    // In particular for short-circuited Cauer series trap circuits (v_across == 0, i_through != 0).
                    i_through * zc
                };
                decompose_two_terminal(ch, omega, v_child, i_through, out);
            }
        }
        TwoTerminal::Parallel(children) => {
            let mut z_children = Vec::with_capacity(children.len());
            let mut n_short = 0usize;
            for ch in children {
                let zc = ch.impedance(omega);
                if zc.norm_sqr() <= 1e-60 {
                    n_short += 1;
                }
                z_children.push(zc);
            }

            if n_short > 0 {
                let i_short = i_through / (n_short as f64);
                for (ch, zc) in children.iter().zip(z_children) {
                    let i_child = if zc.norm_sqr() <= 1e-60 {
                        i_short
                    } else {
                        Complex64::new(0.0, 0.0)
                    };
                    decompose_two_terminal(ch, omega, Complex64::new(0.0, 0.0), i_child, out);
                }
            } else {
                for (ch, zc) in children.iter().zip(z_children) {
                    let i_child = v_across / zc;
                    decompose_two_terminal(ch, omega, v_across, i_child, out);
                }
            }
        }
    }
}

/// Allocation-free working memory for fast component-current sweeps (e.g. FFT bins in `transient.rs`).
#[derive(Debug, Default)]
pub(crate) struct FastBranchScratch {
    z_stage: Vec<Complex64>,
    z_after: Vec<Complex64>,
    comp_currents: Vec<Complex64>,
}

/// Compact AC branch result without heap/string allocations (also permits exact DC, `freq_hz == 0.0`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct FastBranchPort {
    /// Input terminal voltage.
    pub v_in: Complex64,
    /// Input current.
    pub i_in: Complex64,
    /// Load voltage.
    pub v_load: Complex64,
    /// Load current.
    pub i_load: Complex64,
}

impl FastBranchScratch {
    #[inline]
    pub(crate) fn comp_currents(&self) -> &[Complex64] {
        &self.comp_currents
    }
}

/// Solves a branch at `freq_hz >= 0.0` from a source EMF `v_source_rms` (incl. `R_S`),
/// without allocating `String` labels or new `Vec`s per frequency point.
pub(crate) fn solve_branch_from_source_fast(
    filter: &LcFilter,
    freq_hz: f64,
    v_source_rms: Complex64,
    scratch: &mut FastBranchScratch,
) -> LspResult<FastBranchPort> {
    if !freq_hz.is_finite() || freq_hz < 0.0 {
        return Err(FilterError::InvalidAnalogFrequency(freq_hz).into());
    }
    let omega = TAU * freq_hz;
    let (z_load, z_in) =
        fill_backward_impedances(filter, omega, &mut scratch.z_stage, &mut scratch.z_after);

    let r_s = filter.termination.source_ohm();
    let (v_in, i_in) = if r_s == 0.0 {
        if z_in.norm_sqr() <= 1e-60 {
            if v_source_rms.norm_sqr() <= 1e-60 {
                (Complex64::new(0.0, 0.0), Complex64::new(0.0, 0.0))
            } else {
                return Err(LspError::SynthesisFailed(
                    "Kurzschluss (Z_in = 0 Ω) direkt an idealer Bus-Spannungsquelle".into(),
                ));
            }
        } else {
            (v_source_rms, v_source_rms / z_in)
        }
    } else if z_in.norm_sqr() <= 1e-60 {
        (Complex64::new(0.0, 0.0), v_source_rms / r_s)
    } else {
        let y_in = Complex64::new(1.0, 0.0) / z_in;
        let v_bus = v_source_rms / (Complex64::new(1.0, 0.0) + y_in * r_s);
        (v_bus, v_bus * y_in)
    };

    Ok(forward_currents_only(
        filter, omega, v_in, i_in, z_load, scratch,
    ))
}

/// Computes the branch input impedance at `freq_hz >= 0.0` into the preallocated `scratch`.
pub(crate) fn prepare_branch_at_bus_fast(
    filter: &LcFilter,
    freq_hz: f64,
    scratch: &mut FastBranchScratch,
) -> (Complex64, Complex64) {
    let omega = TAU * freq_hz;
    fill_backward_impedances(filter, omega, &mut scratch.z_stage, &mut scratch.z_after)
}

/// After [`prepare_branch_at_bus_fast`], propagates the impressed bus voltage `v_in_rms` and `i_in_rms`
/// into all component currents without heap allocations.
pub(crate) fn finish_branch_at_bus_fast(
    filter: &LcFilter,
    freq_hz: f64,
    v_in: Complex64,
    i_in: Complex64,
    z_load: Complex64,
    scratch: &mut FastBranchScratch,
) -> FastBranchPort {
    forward_currents_only(filter, TAU * freq_hz, v_in, i_in, z_load, scratch)
}

fn fill_backward_impedances(
    filter: &LcFilter,
    omega: f64,
    z_stage: &mut Vec<Complex64>,
    z_after: &mut Vec<Complex64>,
) -> (Complex64, Complex64) {
    let n = filter.stages.len();
    let z_load = filter.load.impedance(omega);
    z_stage.resize(n, Complex64::new(0.0, 0.0));
    z_after.resize(n, Complex64::new(0.0, 0.0));
    let mut z_acc = z_load;

    for m in (0..n).rev() {
        let za = z_acc;
        z_after[m] = za;
        match filter.stages[m].placement {
            StagePlacement::Series => {
                let zb = filter.stages[m].branch.impedance(omega);
                z_stage[m] = zb;
                z_acc = zb + za;
            }
            StagePlacement::Shunt => {
                let zb = filter.stages[m].branch.impedance(omega);
                z_stage[m] = zb;
                z_acc = parallel_z(zb, za);
            }
            StagePlacement::BridgedT => {
                if let Some(bt) = filter.stages[m].as_bridged_t() {
                    let sol = analyze_bridged_t_loaded(bt, omega, za);
                    z_stage[m] = sol.z_in;
                    z_acc = sol.z_in;
                } else {
                    let zb = filter.stages[m].branch.impedance(omega);
                    z_stage[m] = zb;
                    z_acc = Complex64::new(1e30, 0.0);
                }
            }
        }
    }

    (z_load, z_acc)
}

fn forward_currents_only(
    filter: &LcFilter,
    omega: f64,
    v_in: Complex64,
    i_in: Complex64,
    z_load: Complex64,
    scratch: &mut FastBranchScratch,
) -> FastBranchPort {
    let FastBranchScratch {
        z_stage,
        z_after,
        comp_currents,
    } = scratch;
    comp_currents.clear();
    let mut v_curr = v_in;
    let mut i_curr = i_in;

    for m in 0..filter.stages.len() {
        let zb = z_stage[m];
        let za = z_after[m];
        let (v_right, i_right) = match filter.stages[m].placement {
            StagePlacement::Series => {
                let z_tot = zb + za;
                let max_z = zb.norm().max(za.norm());
                let (vb, vr) = if i_curr.norm_sqr() > 0.0 && z_tot.norm() <= 1e-8 * max_z {
                    (i_curr * zb, i_curr * za)
                } else if z_tot.norm_sqr() > 1e-60 {
                    (v_curr * (zb / z_tot), v_curr * (za / z_tot))
                } else {
                    (i_curr * zb, Complex64::new(0.0, 0.0))
                };
                decompose_currents_only(&filter.stages[m].branch, omega, vb, i_curr, comp_currents);
                (vr, i_curr)
            }
            StagePlacement::Shunt => {
                let (vb, vr, ib, ir) = if zb.norm_sqr() <= 1e-60 {
                    (
                        Complex64::new(0.0, 0.0),
                        Complex64::new(0.0, 0.0),
                        i_curr,
                        Complex64::new(0.0, 0.0),
                    )
                } else if za.norm_sqr() <= 1e-60 {
                    (
                        Complex64::new(0.0, 0.0),
                        Complex64::new(0.0, 0.0),
                        Complex64::new(0.0, 0.0),
                        i_curr,
                    )
                } else {
                    (v_curr, v_curr, v_curr / zb, v_curr / za)
                };
                decompose_currents_only(&filter.stages[m].branch, omega, vb, ib, comp_currents);
                (vr, ir)
            }
            StagePlacement::BridgedT => {
                if let Some(bt) = filter.stages[m].as_bridged_t() {
                    let sol = analyze_bridged_t_loaded(bt, omega, za);
                    let (vr, ir, v_arms, i_arms) = sol.solve_with_v_left(v_curr, i_curr, za);
                    decompose_currents_only(bt.left_series, omega, v_arms[0], i_arms[0], comp_currents);
                    decompose_currents_only(bt.right_series, omega, v_arms[1], i_arms[1], comp_currents);
                    decompose_currents_only(bt.center_shunt, omega, v_arms[2], i_arms[2], comp_currents);
                    decompose_currents_only(bt.bridge, omega, v_arms[3], i_arms[3], comp_currents);
                    (vr, ir)
                } else {
                    (Complex64::new(0.0, 0.0), Complex64::new(0.0, 0.0))
                }
            }
        };

        v_curr = v_right;
        i_curr = i_right;
    }

    let v_load = v_curr;
    let i_load = if z_load.norm_sqr() <= 1e-60 {
        i_curr
    } else {
        v_load / z_load
    };

    FastBranchPort {
        v_in,
        i_in,
        v_load,
        i_load,
    }
}

fn decompose_currents_only(
    branch: &TwoTerminal,
    omega: f64,
    v_across: Complex64,
    i_through: Complex64,
    out: &mut Vec<Complex64>,
) {
    match branch {
        TwoTerminal::Element(_) => out.push(i_through),
        TwoTerminal::Series(children) => {
            let mut z_sum = Complex64::new(0.0, 0.0);
            let mut max_z = 0.0_f64;
            for ch in children {
                let zc = ch.impedance(omega);
                z_sum += zc;
                max_z = max_z.max(zc.norm());
            }
            let use_voltage_divider = z_sum.norm_sqr() > 1e-60
                && (v_across.norm_sqr() > 0.0 || i_through.norm_sqr() == 0.0)
                && !(i_through.norm_sqr() > 0.0 && z_sum.norm() <= 1e-8 * max_z);

            for ch in children {
                let zc = ch.impedance(omega);
                let v_child = if use_voltage_divider {
                    v_across * (zc / z_sum)
                } else {
                    i_through * zc
                };
                decompose_currents_only(ch, omega, v_child, i_through, out);
            }
        }
        TwoTerminal::Parallel(children) => {
            let mut n_short = 0usize;
            for ch in children {
                if ch.impedance(omega).norm_sqr() <= 1e-60 {
                    n_short += 1;
                }
            }
            if n_short > 0 {
                let i_short = i_through / (n_short as f64);
                for ch in children {
                    let zc = ch.impedance(omega);
                    let i_child = if zc.norm_sqr() <= 1e-60 {
                        i_short
                    } else {
                        Complex64::new(0.0, 0.0)
                    };
                    decompose_currents_only(ch, omega, Complex64::new(0.0, 0.0), i_child, out);
                }
            } else {
                for ch in children {
                    let zc = ch.impedance(omega);
                    let i_child = v_across / zc;
                    decompose_currents_only(ch, omega, v_across, i_child, out);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lc::{LcTopology, LoadModel, SpeakerDriverLoad, TerminationSpec};
    use crate::prototypes::FilterFamily;
    use crate::transform::FilterBand;
    use approx::assert_abs_diff_eq;

    #[test]
    fn ac_solver_matches_eval_port_hz_for_vs_and_dt() {
        let cases = [
            (
                TerminationSpec::VoltageSource { load_ohm: 8.0 },
                FilterFamily::Butterworth,
                4,
                FilterBand::Lowpass { cutoff_hz: 800.0 },
            ),
            (
                TerminationSpec::DoublyTerminated {
                    source_ohm: 50.0,
                    load_ohm: 50.0,
                },
                FilterFamily::Elliptic {
                    ripple_db: 1.0,
                    stopband_atten_db: 45.0,
                },
                5,
                FilterBand::Bandpass {
                    low_hz: 500.0,
                    high_hz: 3_000.0,
                },
            ),
        ];

        for (term, family, order, band) in cases {
            let mut filter =
                LcFilter::design(family, order, band, term, LcTopology::TSeriesFirst).unwrap();
            filter = filter
                .with_inductor_losses(0.25, Some(50.0))
                .unwrap()
                .with_capacitor_losses(0.05, 0.002)
                .unwrap();
            let v_src = Complex64::new(12.0, -3.5);

            for i in 0..40 {
                let f = 25.0 * 800.0_f64.powf(i as f64 / 39.0);
                let (h_ref, z_ref) = filter.eval_port_hz(f);
                let snap = solve_branch_from_source_hz(&filter, f, v_src).unwrap();
                let h_got = snap.transfer_ratio();
                assert!((h_got - h_ref).norm() < 1e-12);
                assert!((snap.z_in - z_ref).norm() / z_ref.norm().max(1.0) < 1e-12);
            }
        }
    }

    #[test]
    fn kcl_kvl_and_tellegen_hold_on_lossy_cauer_bandpass_with_zobel() {
        let mut filter = LcFilter::design(
            FilterFamily::Elliptic {
                ripple_db: 0.5,
                stopband_atten_db: 40.0,
            },
            3,
            FilterBand::Bandpass {
                low_hz: 450.0,
                high_hz: 3_500.0,
            },
            TerminationSpec::VoltageSource { load_ohm: 8.0 },
            LcTopology::TSeriesFirst,
        )
        .unwrap()
        .with_inductor_losses(0.3, Some(45.0))
        .unwrap()
        .with_capacitor_losses(0.04, 0.001)
        .unwrap();

        let driver = SpeakerDriverLoad::new(6.8, 0.6e-3, None).unwrap();
        let (rz, cz) = driver.recommended_zobel().unwrap();
        filter.append_zobel(rz, cz).unwrap();
        filter = filter.with_load(LoadModel::SpeakerDriver(driver));

        let v_src = Complex64::new(20.0, 0.0);
        for i in 0..80 {
            let f = 20.0 * 1_000.0_f64.powf(i as f64 / 79.0);
            let snap = filter.simulate_ac_hz(f, v_src).unwrap();

            for st in &snap.stages {
                match st.placement {
                    StagePlacement::Series => {
                        assert!((st.i_left_rms - st.i_branch_rms).norm() < 1e-12);
                        assert!((st.i_left_rms - st.i_right_rms).norm() < 1e-12);
                        assert!(
                            (st.v_left_rms - (st.v_branch_rms + st.v_right_rms)).norm() < 1e-12
                        );
                    }
                    StagePlacement::Shunt => {
                        assert!((st.v_left_rms - st.v_branch_rms).norm() < 1e-12);
                        assert!((st.v_left_rms - st.v_right_rms).norm() < 1e-12);
                        assert!(
                            (st.i_left_rms - (st.i_branch_rms + st.i_right_rms)).norm() < 1e-12
                        );
                    }
                    StagePlacement::BridgedT => {
                        assert!((st.v_left_rms - st.v_right_rms - st.v_branch_rms).norm() < 1e-12);
                        assert!((st.i_left_rms - st.i_branch_rms).norm() < 1e-12);
                    }
                }
            }

            let p_total = snap.p_loss_components_watts + snap.p_load_watts;
            let rel_err = (snap.p_in_watts - p_total).abs() / snap.p_in_watts.max(1e-12);
            assert!(
                rel_err < 1e-11,
                "Tellegen-Fehler bei f={f:.1} Hz: rel_err={rel_err:e}"
            );
        }
    }

    #[test]
    fn lossless_cauer_shunt_trap_handles_exact_transmission_zero_without_nan() {
        let lp = LcFilter::design(
            FilterFamily::Elliptic {
                ripple_db: 1.0,
                stopband_atten_db: 40.0,
            },
            3,
            FilterBand::Lowpass { cutoff_hz: 1_000.0 },
            TerminationSpec::VoltageSource { load_ohm: 8.0 },
            LcTopology::TSeriesFirst,
        )
        .unwrap();

        // Determine the resonant frequency of the first shunt series trap circuit.
        let mut trap_l = None;
        let mut trap_c = None;
        for st in &lp.stages {
            if let TwoTerminal::Series(children) = &st.branch {
                for ch in children {
                    if let TwoTerminal::Element(PassiveComponent::Inductor(l)) = ch {
                        trap_l = Some(l.henry);
                    }
                    if let TwoTerminal::Element(PassiveComponent::Capacitor(c)) = ch {
                        trap_c = Some(c.farad);
                    }
                }
            }
        }
        let f_zero = 1.0 / (TAU * (trap_l.unwrap() * trap_c.unwrap()).sqrt());
        let snap = solve_branch_from_source_hz(&lp, f_zero, Complex64::new(10.0, 0.0)).unwrap();

        assert!(snap.v_load_rms.norm() < 1e-10);
        assert!(snap.i_in_rms.norm().is_finite() && snap.i_in_rms.norm() > 0.0);
        assert_abs_diff_eq!(snap.p_load_watts, 0.0, epsilon = 1e-12);
        for c in &snap.components {
            assert!(c.voltage_rms.re.is_finite() && c.voltage_rms.im.is_finite());
            assert!(c.current_rms.re.is_finite() && c.current_rms.im.is_finite());
        }
    }
}
