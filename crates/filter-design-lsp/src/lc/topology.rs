//! Topologie-, Platzierungs- und Abschlussspezifikationen für passive LC-Abzweigschaltungen.

use core::f64::consts::LN_10;

use filter_design::FilterError;

use crate::error::{LspError, LspResult};

/// Start-Topologie einer passiven LC-Abzweigschaltung (Ladder Network) an der Quellenseite.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LcTopology {
    /// Startet an der Quelle mit einem Serienzweig (typisch für T-Filter und zwingend bei
    /// niederohmiger Spannungsquelle $R_S = 0\,\Omega$).
    TSeriesFirst,
    /// Startet an der Quelle mit einem Parallelzweig nach Masse (typisch für Pi-Filter bei $R_S > 0$).
    PiShuntFirst,
}

/// Einbaulage eines Zweipols innerhalb einer Abzweigschaltung.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StagePlacement {
    /// Im Längszweig (Serie) zwischen Eingang und Ausgang der Stufe.
    Series,
    /// Im Querzweig (Parallel / Shunt) vom Knoten gegen Masse.
    Shunt,
    /// Überbrücktes T-Glied (Bridged-T) mit vier Teil-Zweipolen
    /// (`[left_series, right_series, center_shunt, bridge]`).
    BridgedT,
}

/// Abschlussbedingungen an Quelle und Last eines passiven LC-Filters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TerminationSpec {
    /// Einseitig abgeschlossen: ideale Spannungsquelle ($R_S = 0\,\Omega$) auf Nennlast `load_ohm`.
    ///
    /// Standardbetriebsart für passive Lautsprecher-Frequenzweichen an Audio-Leistungsverstärkern.
    VoltageSource {
        /// Nenn-Lastimpedanz $R_L$ in $\Omega$ ($> 0$).
        load_ohm: f64,
    },
    /// Beidseitig abgeschlossen: Quelle `source_ohm` und Last `load_ohm` (z. B. $50\,\Omega$-HF-Systeme).
    DoublyTerminated {
        /// Innenwiderstand der Quelle $R_S$ in $\Omega$ ($> 0$).
        source_ohm: f64,
        /// Lastwiderstand $R_L$ in $\Omega$ ($> 0$).
        load_ohm: f64,
    },
}

impl TerminationSpec {
    /// Prüft, ob alle Abschlusswiderstände endlich und strikt positiv sind.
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

    /// Quellenwiderstand $R_S$ in $\Omega$ (`0.0` bei [`Self::VoltageSource`]).
    #[inline]
    pub fn source_ohm(&self) -> f64 {
        match *self {
            Self::VoltageSource { .. } => 0.0,
            Self::DoublyTerminated { source_ohm, .. } => source_ohm,
        }
    }

    /// Lastwiderstand $R_L$ in $\Omega$.
    #[inline]
    pub fn load_ohm(&self) -> f64 {
        match *self {
            Self::VoltageSource { load_ohm } | Self::DoublyTerminated { load_ohm, .. } => load_ohm,
        }
    }

    /// Bezugsimpedanz $R_0$ in $\Omega$ für die Frequenz- und Impedanzskalierung.
    #[inline]
    pub fn reference_impedance_ohm(&self) -> f64 {
        match *self {
            Self::VoltageSource { load_ohm } => load_ohm,
            Self::DoublyTerminated { source_ohm, .. } => source_ohm,
        }
    }

    /// Berechnet den für **geradzahlige Chebyshev-I-Filter** exakt angepassten
    /// beidseitigen Abschluss ($R_L / R_S = r$ für T-Start, $R_L / R_S = 1/r$ für Pi-Start)
    /// mit $r = (\sqrt{1 + \varepsilon_p^2} + \varepsilon_p)^2 = \coth^2(\beta / 4)$.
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
