//! Topology, placement and termination specifications for passive LC ladder networks.
//!
//! * [`LcTopology`] selects which branch type sits next to the source.
//! * [`StagePlacement`] describes how a two-terminal branch is wired into the ladder.
//! * [`TerminationSpec`] describes the source and load resistances the filter is
//!   designed for, including the exact matched termination of even-order
//!   Chebyshev type I filters.

use core::f64::consts::LN_10;

use filter_design::FilterError;

use crate::error::{LspError, LspResult};

/// Start topology of a passive LC ladder network on the source side.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LcTopology {
    /// Starts at the source with a series branch (typical for T filters and mandatory for a
    /// low-impedance voltage source with $R_S = 0\,\Omega$).
    TSeriesFirst,
    /// Starts at the source with a shunt branch to ground (typical for Pi filters with $R_S > 0$).
    PiShuntFirst,
}

/// Placement of a two-terminal branch within a ladder network.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StagePlacement {
    /// In the series (longitudinal) arm between the input and output of the stage.
    Series,
    /// In the shunt (parallel) arm from the node to ground.
    Shunt,
    /// Bridged-T section consisting of four sub-branches
    /// (`[left_series, right_series, center_shunt, bridge]`).
    BridgedT,
}

/// Termination conditions at the source and load of a passive LC filter.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TerminationSpec {
    /// Singly terminated: ideal voltage source ($R_S = 0\,\Omega$) driving the nominal load
    /// `load_ohm`.
    ///
    /// This is the standard operating mode of passive loudspeaker crossovers driven by audio
    /// power amplifiers.
    VoltageSource {
        /// Nominal load impedance $R_L$ in $\Omega$ ($> 0$).
        load_ohm: f64,
    },
    /// Doubly terminated: source resistance `source_ohm` and load resistance `load_ohm`
    /// (e.g. $50\,\Omega$ RF systems).
    DoublyTerminated {
        /// Internal resistance of the source $R_S$ in $\Omega$ ($> 0$).
        source_ohm: f64,
        /// Load resistance $R_L$ in $\Omega$ ($> 0$).
        load_ohm: f64,
    },
}

impl TerminationSpec {
    /// Checks that all termination resistances are finite and strictly positive.
    ///
    /// # Errors
    ///
    /// Returns [`LspError::InvalidComponentValue`] naming the offending field
    /// (`load_ohm` or `source_ohm`) if a value is zero, negative, NaN or infinite.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design_lsp::lc::TerminationSpec;
    ///
    /// assert!(TerminationSpec::VoltageSource { load_ohm: 8.0 }.validate().is_ok());
    /// assert!(TerminationSpec::VoltageSource { load_ohm: 0.0 }.validate().is_err());
    /// let bad = TerminationSpec::DoublyTerminated { source_ohm: f64::NAN, load_ohm: 50.0 };
    /// assert!(bad.validate().is_err());
    /// ```
    pub fn validate(&self) -> LspResult<()> {
        match *self {
            Self::VoltageSource { load_ohm } => validate_pos("load_ohm", load_ohm),
            Self::DoublyTerminated {
                source_ohm,
                load_ohm,
            } => {
                validate_pos("source_ohm", source_ohm)?;
                validate_pos("load_ohm", load_ohm)
            }
        }
    }

    /// Returns the source resistance $R_S$ in $\Omega$ (`0.0` for [`Self::VoltageSource`]).
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design_lsp::lc::TerminationSpec;
    ///
    /// assert_eq!(TerminationSpec::VoltageSource { load_ohm: 8.0 }.source_ohm(), 0.0);
    /// let t = TerminationSpec::DoublyTerminated { source_ohm: 50.0, load_ohm: 75.0 };
    /// assert_eq!(t.source_ohm(), 50.0);
    /// ```
    #[inline]
    pub fn source_ohm(&self) -> f64 {
        match *self {
            Self::VoltageSource { .. } => 0.0,
            Self::DoublyTerminated { source_ohm, .. } => source_ohm,
        }
    }

    /// Returns the load resistance $R_L$ in $\Omega$.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design_lsp::lc::TerminationSpec;
    ///
    /// assert_eq!(TerminationSpec::VoltageSource { load_ohm: 8.0 }.load_ohm(), 8.0);
    /// let t = TerminationSpec::DoublyTerminated { source_ohm: 50.0, load_ohm: 75.0 };
    /// assert_eq!(t.load_ohm(), 75.0);
    /// ```
    #[inline]
    pub fn load_ohm(&self) -> f64 {
        match *self {
            Self::VoltageSource { load_ohm } | Self::DoublyTerminated { load_ohm, .. } => load_ohm,
        }
    }

    /// Returns the reference impedance $R_0$ in $\Omega$ used for frequency and impedance
    /// scaling.
    ///
    /// For [`Self::VoltageSource`] this is the load resistance; for
    /// [`Self::DoublyTerminated`] it is the source resistance.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design_lsp::lc::TerminationSpec;
    ///
    /// assert_eq!(TerminationSpec::VoltageSource { load_ohm: 8.0 }.reference_impedance_ohm(), 8.0);
    /// let t = TerminationSpec::DoublyTerminated { source_ohm: 50.0, load_ohm: 75.0 };
    /// assert_eq!(t.reference_impedance_ohm(), 50.0);
    /// ```
    #[inline]
    pub fn reference_impedance_ohm(&self) -> f64 {
        match *self {
            Self::VoltageSource { load_ohm } => load_ohm,
            Self::DoublyTerminated { source_ohm, .. } => source_ohm,
        }
    }

    /// Computes the doubly terminated load that exactly matches an **even-order
    /// Chebyshev type I filter**: $R_L / R_S = r$ for a T start and $R_L / R_S = 1/r$ for a Pi
    /// start, with $r = (\sqrt{1 + \varepsilon_p^2} + \varepsilon_p)^2 = \coth^2(\beta / 4)$.
    ///
    /// # Arguments
    ///
    /// * `source_ohm` - Source resistance $R_S$ in $\Omega$ ($> 0$).
    /// * `ripple_db` - Passband ripple $R_p$ in dB ($> 0$).
    /// * `topology` - Start topology, which determines whether the load is scaled up or down.
    ///
    /// # Returns
    ///
    /// A [`TerminationSpec::DoublyTerminated`] with the given source and the matched load.
    ///
    /// # Errors
    ///
    /// Returns an error if `source_ohm` is not finite and positive, or if `ripple_db` is not
    /// finite and positive (`FilterError::InvalidPassbandRipple`).
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design_lsp::lc::{LcTopology, TerminationSpec};
    ///
    /// let t = TerminationSpec::chebyshev1_even_matched(50.0, 1.0, LcTopology::TSeriesFirst)?;
    /// let p = TerminationSpec::chebyshev1_even_matched(50.0, 1.0, LcTopology::PiShuntFirst)?;
    /// assert_eq!(t.source_ohm(), 50.0);
    /// assert!(t.load_ohm() > 50.0);
    /// // The Pi load is the reciprocal ratio of the T load.
    /// assert!((t.load_ohm() * p.load_ohm() - 2500.0).abs() < 1e-9);
    /// assert!(TerminationSpec::chebyshev1_even_matched(50.0, 0.0, LcTopology::TSeriesFirst).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn chebyshev1_even_matched(
        source_ohm: f64,
        ripple_db: f64,
        topology: LcTopology,
    ) -> LspResult<Self> {
        validate_pos("source_ohm", source_ohm)?;
        if !ripple_db.is_finite() || ripple_db <= 0.0 {
            return Err(FilterError::InvalidPassbandRipple(ripple_db).into());
        }

        let eps_sq = (0.1 * ripple_db * LN_10).exp_m1();
        let eps = eps_sq.sqrt();
        let root = (1.0 + eps_sq).sqrt() + eps;
        let ratio = root * root;

        let load_ohm = match topology {
            LcTopology::TSeriesFirst => source_ohm * ratio,
            LcTopology::PiShuntFirst => source_ohm / ratio,
        };

        Ok(Self::DoublyTerminated {
            source_ohm,
            load_ohm,
        })
    }
}

fn validate_pos(name: &'static str, value: f64) -> LspResult<()> {
    if !value.is_finite() || value <= 0.0 {
        return Err(LspError::InvalidComponentValue { name, value });
    }
    Ok(())
}
