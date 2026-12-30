//! Abschlussimpedanzen und elektromechanisches Lautsprecher-Schwingspulen-Ersatzschaltbild.

use core::f64::consts::TAU;
use num_complex::Complex64;

use crate::error::{FilterError, FilterResult};

/// Mechanische Fundamentalresonanz eines dynamischen Lautsprecher-Chassis als
/// Parallelschwingkreis ($R_{\text{es}} \parallel L_{\text{ces}} \parallel C_{\text{mes}}$).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DriverResonance {
    /// Elektrisches Äquivalent der mechanischen Dämpfung $R_{\text{es}}$ in $\Omega$.
    pub r_es_ohm: f64,
    /// Elektrisches Äquivalent der Nachgiebigkeit $L_{\text{ces}}$ in Henry ($\text{H}$).
    pub l_ces_henry: f64,
    /// Elektrisches Äquivalent der bewegten Masse $C_{\text{mes}}$ in Farad ($\text{F}$).
    pub c_mes_farad: f64,
}

impl DriverResonance {
    /// Erzeugt eine validierte Resonanz-Parallelkombination.
    pub fn new(r_es_ohm: f64, l_ces_henry: f64, c_mes_farad: f64) -> FilterResult<Self> {
        validate_pos("r_es_ohm", r_es_ohm)?;
        validate_pos("l_ces_henry", l_ces_henry)?;
        validate_pos("c_mes_farad", c_mes_farad)?;
        Ok(Self {
            r_es_ohm,
            l_ces_henry,
            c_mes_farad,
        })
    }

    /// Berechnet das Ersatzschaltbild aus den Thiele-Small-Parametern:
    /// * $R_{\text{es}} = R_e \cdot \frac{Q_{ms}}{Q_{es}}$
    /// * $C_{\text{mes}} = \frac{Q_{es}}{\omega_s R_e}$
    /// * $L_{\text{ces}} = \frac{1}{\omega_s^2 C_{\text{mes}}}$
    pub fn from_thiele_small(
        re_ohm: f64,
        fs_hz: f64,
        q_ms: f64,
        q_es: f64,
    ) -> FilterResult<Self> {
        validate_pos("re_ohm", re_ohm)?;
        validate_pos("fs_hz", fs_hz)?;
        validate_pos("q_ms", q_ms)?;
        validate_pos("q_es", q_es)?;

        let ws = TAU * fs_hz;
        let r_es_ohm = re_ohm * (q_ms / q_es);
        let c_mes_farad = q_es / (ws * re_ohm);
        let l_ces_henry = 1.0 / (ws * ws * c_mes_farad);
        Ok(Self {
            r_es_ohm,
            l_ces_henry,
            c_mes_farad,
        })
    }

    /// Komplexe Resonanzimpedanz in $\Omega$ bei Kreisfrequenz $\omega$ in $\text{rad/s}$.
    pub fn impedance(&self, omega: f64) -> Complex64 {
        if omega.abs() <= 1e-30 {
            return Complex64::new(0.0, 0.0);
        }
        let y = Complex64::new(
            1.0 / self.r_es_ohm,
            omega * self.c_mes_farad - 1.0 / (omega * self.l_ces_henry),
        );
        if y.norm_sqr() <= 1e-60 {
            Complex64::new(self.r_es_ohm, 0.0)
        } else {
            Complex64::new(1.0, 0.0) / y
        }
    }
}

/// Elektrisches Ersatzschaltbild eines dynamischen Lautsprecher-Treibers:
/// $$Z_{\text{driver}}(j\omega) = R_e + j\omega L_e + Z_{\text{res}}(j\omega).$$
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpeakerDriverLoad {
    /// Gleichstromwiderstand der Schwingspule $R_e$ in $\Omega$.
    pub re_ohm: f64,
    /// Schwingspulen-Induktivität $L_e$ in Henry ($\text{H}$).
    pub le_henry: f64,
    /// Optionale mechanische Fundamentalresonanz bei $f_s$.
    pub resonance: Option<DriverResonance>,
}

impl SpeakerDriverLoad {
    /// Erzeugt ein validiertes Lautsprecher-Treibermodell.
    pub fn new(
        re_ohm: f64,
        le_henry: f64,
        resonance: Option<DriverResonance>,
    ) -> FilterResult<Self> {
        validate_pos("re_ohm", re_ohm)?;
        if !le_henry.is_finite() || le_henry < 0.0 {
            return Err(FilterError::InvalidComponentValue {
                name: "le_henry",
                value: le_henry,
            });
        }
        Ok(Self {
            re_ohm,
            le_henry,
            resonance,
        })
    }

    /// Berechnet das klassische RC-Zobel-Glied zur Kompensation von $L_e$:
    /// $$R_z = R_e, \quad C_z = \frac{L_e}{R_e^2}.$$
    pub fn recommended_zobel(&self) -> Option<(f64, f64)> {
        if self.le_henry > 0.0 {
            Some((self.re_ohm, self.le_henry / (self.re_ohm * self.re_ohm)))
        } else {
            None
        }
    }

    /// Komplexe Treiberimpedanz in $\Omega$ bei Kreisfrequenz $\omega$ in $\text{rad/s}$.
    pub fn impedance(&self, omega: f64) -> Complex64 {
        let z_vc = Complex64::new(self.re_ohm, omega * self.le_henry);
        match self.resonance {
            Some(res) => z_vc + res.impedance(omega),
            None => z_vc,
        }
    }
}

/// Abschlusslast am Ausgang eines passiven LC-Filters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LoadModel {
    /// Konstanter ohmscher Abschlusswiderstand in $\Omega$.
    Resistive {
        /// Widerstandswert in $\Omega$ ($> 0$).
        ohm: f64,
    },
    /// Frequenzabhängiges Lautsprecher-Treibermodell.
    SpeakerDriver(SpeakerDriverLoad),
}

impl LoadModel {
    /// Erzeugt eine validierte ohmsche Abschlusslast.
    pub fn resistive(ohm: f64) -> FilterResult<Self> {
        validate_pos("load_ohm", ohm)?;
        Ok(Self::Resistive { ohm })
    }

    /// Komplexe Lastimpedanz in $\Omega$ bei Kreisfrequenz $\omega$ in $\text{rad/s}$.
    pub fn impedance(&self, omega: f64) -> Complex64 {
        match self {
            Self::Resistive { ohm } => Complex64::new(*ohm, 0.0),
            Self::SpeakerDriver(driver) => driver.impedance(omega),
        }
    }

    /// Gleichstrom-Nennwiderstand der Last in $\Omega$ ($R_L$ bzw. $R_e$).
    pub fn nominal_dc_ohm(&self) -> f64 {
        match self {
            Self::Resistive { ohm } => *ohm,
            Self::SpeakerDriver(driver) => driver.re_ohm,
        }
    }
}

fn validate_pos(name: &'static str, value: f64) -> FilterResult<()> {
    if !value.is_finite() || value <= 0.0 {
        return Err(FilterError::InvalidComponentValue { name, value });
    }
    Ok(())
}
