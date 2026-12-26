//! Ideale und reale verlustbehaftete passive Bauteile sowie Zweipol-Bäume (`TwoTerminal`).

use num_complex::Complex64;

use crate::error::{FilterError, FilterResult};
use crate::lc::eseries::ESeries;

/// Reale Spule mit Induktivität $L$, Gleichstromwiderstand $R_{\text{DC}}$,
/// optionaler AC-Güte $Q_L$ und optionaler parasitärer Parallelkapazität $C_p$.
///
/// Komplexe Impedanz:
/// $$Z_L(j\omega) = \left(\frac{1}{R_{\text{DC}} + \frac{|\omega| L}{Q_L} + j\omega L} + j\omega C_p\right)^{-1}$$
#[derive(Debug, Clone, PartialEq)]
pub struct RealInductor {
    /// Eindeutige Bezeichnung des Bauteils (z. B. `"Woofer_L1"`).
    pub label: String,
    /// Induktivität $L$ in Henry ($\text{H}$, $> 0$).
    pub henry: f64,
    /// Gleichstrom-Wicklungswiderstand $R_{\text{DC}}$ in $\Omega$ ($\ge 0$).
    pub r_dc_ohm: f64,
    /// Optionaler konstanter Spulen-Gütefaktor $Q_L > 0$ für Kern-/Wirbelstromverluste.
    pub q_loss: Option<f64>,
    /// Parasitäre Parallel-/Eigenkapazität $C_p$ in Farad ($\text{F}$, $\ge 0$).
    pub c_parallel_farad: f64,
}

impl RealInductor {
    /// Erzeugt eine ideale, verlustfreie Spule.
    pub fn ideal(label: impl Into<String>, henry: f64) -> FilterResult<Self> {
        validate_pos("henry", henry)?;
        Ok(Self {
            label: label.into(),
            henry,
            r_dc_ohm: 0.0,
            q_loss: None,
            c_parallel_farad: 0.0,
        })
    }

    /// Setzt den Gleichstromwiderstand $R_{\text{DC}}$ in $\Omega$.
    pub fn with_r_dc(mut self, r_dc_ohm: f64) -> FilterResult<Self> {
        validate_non_neg("r_dc_ohm", r_dc_ohm)?;
        self.r_dc_ohm = r_dc_ohm;
        Ok(self)
    }

    /// Setzt den Gütefaktor $Q_L > 0$ für frequenzproportionale AC-Verluste.
    pub fn with_q(mut self, q: f64) -> FilterResult<Self> {
        if !q.is_finite() || q <= 0.0 {
            return Err(FilterError::InvalidQualityFactor(q));
        }
        self.q_loss = Some(q);
        Ok(self)
    }

    /// Setzt die parasitäre Parallelkapazität $C_p$ in Farad.
    pub fn with_parasitic_cap(mut self, cp_farad: f64) -> FilterResult<Self> {
        validate_non_neg("c_parallel_farad", cp_farad)?;
        self.c_parallel_farad = cp_farad;
        Ok(self)
    }

    /// Komplexe Impedanz $Z_L(j\omega)$ in $\Omega$ bei Kreisfrequenz $\omega$ in $\text{rad/s}$.
    pub fn impedance(&self, omega: f64) -> Complex64 {
        let r_ac = self.q_loss.map_or(0.0, |q| omega.abs() * self.henry / q);
        let z_rl = Complex64::new(self.r_dc_ohm + r_ac, omega * self.henry);
        if self.c_parallel_farad > 0.0 && omega != 0.0 {
            let y_cp = Complex64::new(0.0, omega * self.c_parallel_farad);
            let denom = Complex64::new(1.0, 0.0) + z_rl * y_cp;
            if denom.norm_sqr() <= 1e-60 {
                Complex64::new(1e30, 0.0)
            } else {
                z_rl / denom
            }
        } else {
            z_rl
        }
    }
}

/// Realer Kondensator mit Kapazität $C$, Serienersatzwiderstand $\text{ESR}$,
/// dielektrischem Verlustfaktor $\tan\delta$ und optionaler Serieninduktivität $\text{ESL}$.
///
/// Komplexe Impedanz:
/// $$Z_C(j\omega) = \text{ESR} + \frac{\tan\delta}{|\omega| C} + \frac{1}{j\omega C} + j\omega\,\text{ESL}$$
#[derive(Debug, Clone, PartialEq)]
pub struct RealCapacitor {
    /// Eindeutige Bezeichnung des Bauteils (z. B. `"Mid_C2"`).
    pub label: String,
    /// Kapazität $C$ in Farad ($\text{F}$, $> 0$).
    pub farad: f64,
    /// Serienersatzwiderstand $\text{ESR}$ in $\Omega$ ($\ge 0$).
    pub esr_ohm: f64,
    /// Dielektrischer Verlustfaktor $\tan\delta \ge 0$ (MKP $\approx 0{,}0005$, Elko $\approx 0{,}05$).
    pub tan_delta: f64,
    /// Parasitäre Serieninduktivität $\text{ESL}$ in Henry ($\text{H}$, $\ge 0$).
    pub esl_henry: f64,
}

impl RealCapacitor {
    /// Erzeugt einen idealen, verlustfreien Kondensator.
    pub fn ideal(label: impl Into<String>, farad: f64) -> FilterResult<Self> {
        validate_pos("farad", farad)?;
        Ok(Self {
            label: label.into(),
            farad,
            esr_ohm: 0.0,
            tan_delta: 0.0,
            esl_henry: 0.0,
        })
    }

    /// Setzt den Serienersatzwiderstand $\text{ESR}$ in $\Omega$.
    pub fn with_esr(mut self, esr_ohm: f64) -> FilterResult<Self> {
        validate_non_neg("esr_ohm", esr_ohm)?;
        self.esr_ohm = esr_ohm;
        Ok(self)
    }

    /// Setzt den dielektrischen Verlustfaktor $\tan\delta \ge 0$.
    pub fn with_tan_delta(mut self, tan_delta: f64) -> FilterResult<Self> {
        validate_non_neg("tan_delta", tan_delta)?;
        self.tan_delta = tan_delta;
        Ok(self)
    }

    /// Setzt die parasitäre Serieninduktivität $\text{ESL}$ in Henry.
    pub fn with_esl(mut self, esl_henry: f64) -> FilterResult<Self> {
        validate_non_neg("esl_henry", esl_henry)?;
        self.esl_henry = esl_henry;
        Ok(self)
    }

    /// Komplexe Impedanz $Z_C(j\omega)$ in $\Omega$ bei Kreisfrequenz $\omega$ in $\text{rad/s}$.
    pub fn impedance(&self, omega: f64) -> Complex64 {
        if omega.abs() <= 1e-30 {
            return Complex64::new(1e30, 0.0);
        }
        let r_eff = self.esr_ohm + self.tan_delta / (omega.abs() * self.farad);
        let x_eff = omega * self.esl_henry - 1.0 / (omega * self.farad);
        Complex64::new(r_eff, x_eff)
    }
}

/// Einzelnes benanntes passives Bauteil.
#[derive(Debug, Clone, PartialEq)]
pub enum PassiveComponent {
    /// Reale oder ideale Spule.
    Inductor(RealInductor),
    /// Realer oder idealer Kondensator.
    Capacitor(RealCapacitor),
    /// Rein ohmscher Widerstand in $\Omega$.
    Resistor {
        /// Eindeutige Bezeichnung des Widerstands.
        label: String,
        /// Widerstandswert in $\Omega$ ($> 0$).
        ohm: f64,
    },
}

impl PassiveComponent {
    /// Erzeugt einen validierten ohmschen Widerstand.
    pub fn resistor(label: impl Into<String>, ohm: f64) -> FilterResult<Self> {
        validate_pos("ohm", ohm)?;
        Ok(Self::Resistor {
            label: label.into(),
            ohm,
        })
    }

    /// Gibt die Bauteilbezeichnung zurück.
    pub fn label(&self) -> &str {
        match self {
            Self::Inductor(l) => &l.label,
            Self::Capacitor(c) => &c.label,
            Self::Resistor { label, .. } => label,
        }
    }

    /// Setzt die Bauteilbezeichnung.
    pub fn set_label(&mut self, new_label: String) {
        match self {
            Self::Inductor(l) => l.label = new_label,
            Self::Capacitor(c) => c.label = new_label,
            Self::Resistor { label, .. } => *label = new_label,
        }
    }

    /// Komplexe Impedanz in $\Omega$ bei Kreisfrequenz $\omega$ in $\text{rad/s}$.
    pub fn impedance(&self, omega: f64) -> Complex64 {
        match self {
            Self::Inductor(l) => l.impedance(omega),
            Self::Capacitor(c) => c.impedance(omega),
            Self::Resistor { ohm, .. } => Complex64::new(*ohm, 0.0),
        }
    }

    /// Quantisiert Induktivität bzw. Kapazität auf die angegebene [`ESeries`].
    /// Widerstände bleiben unverändert.
    pub fn quantize_lc_in_place(&mut self, series: ESeries) -> FilterResult<()> {
        match self {
            Self::Inductor(l) => {
                l.henry = series.quantize(l.henry)?;
            }
            Self::Capacitor(c) => {
                c.farad = series.quantize(c.farad)?;
            }
            Self::Resistor { .. } => {}
        }
        Ok(())
    }

    /// Quantisiert sämtliche Bauteile (`L`, `C` und `R`) auf die angegebene [`ESeries`].
    pub fn quantize_all_in_place(&mut self, series: ESeries) -> FilterResult<()> {
        match self {
            Self::Inductor(l) => {
                l.henry = series.quantize(l.henry)?;
            }
            Self::Capacitor(c) => {
                c.farad = series.quantize(c.farad)?;
            }
            Self::Resistor { ohm, .. } => {
                *ohm = series.quantize(*ohm)?;
            }
        }
        Ok(())
    }
}

/// Allgemeiner passiver Zweipol-Baum für Serien-, Parallel-, Bandpass- und Cauer-Sperrkreiszweige.
#[derive(Debug, Clone, PartialEq)]
pub enum TwoTerminal {
    /// Einzelnes passives Bauteil.
    Element(PassiveComponent),
    /// Reihenschaltung beliebig vieler Teil-Zweipole.
    Series(Vec<TwoTerminal>),
    /// Parallelschaltung beliebig vieler Teil-Zweipole.
    Parallel(Vec<TwoTerminal>),
}

impl TwoTerminal {
    /// Berechnet die komplexe Gesamtimpedanz in $\Omega$ bei Kreisfrequenz $\omega$ in $\text{rad/s}$.
    ///
    /// Behandelt Kurzschlüsse (z. B. ideale Spule bei DC) und exakte Parallelresonanzen
    /// ohne `NaN`-Divisionen.
    pub fn impedance(&self, omega: f64) -> Complex64 {
        match self {
            Self::Element(c) => c.impedance(omega),
            Self::Series(children) => children
                .iter()
                .fold(Complex64::new(0.0, 0.0), |acc, ch| acc + ch.impedance(omega)),
            Self::Parallel(children) => {
                let mut y_sum = Complex64::new(0.0, 0.0);
                for ch in children {
                    let z = ch.impedance(omega);
                    if z.norm_sqr() <= 1e-60 {
                        return Complex64::new(0.0, 0.0);
                    }
                    y_sum += Complex64::new(1.0, 0.0) / z;
                }
                if y_sum.norm_sqr() <= 1e-60 {
                    Complex64::new(1e30, 0.0)
                } else {
                    Complex64::new(1.0, 0.0) / y_sum
                }
            }
        }
    }

    /// Besucht rekursiv jedes enthaltene [`PassiveComponent`].
    pub fn for_each_component<F>(&self, f: &mut F)
    where
        F: FnMut(&PassiveComponent),
    {
        match self {
            Self::Element(c) => f(c),
            Self::Series(children) | Self::Parallel(children) => {
                for ch in children {
                    ch.for_each_component(f);
                }
            }
        }
    }

    /// Besucht rekursiv jedes enthaltene [`PassiveComponent`] veränderlich.
    pub fn try_for_each_component_mut<F>(&mut self, f: &mut F) -> FilterResult<()>
    where
        F: FnMut(&mut PassiveComponent) -> FilterResult<()>,
    {
        match self {
            Self::Element(c) => f(c),
            Self::Series(children) | Self::Parallel(children) => {
                for ch in children {
                    ch.try_for_each_component_mut(f)?;
                }
                Ok(())
            }
        }
    }
}

/// Impedanzneutraler L-Pad-Spannungsteiler zur Pegelabsenkung eines Hoch- oder Mitteltöners.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LPadAttenuator {
    /// Serienwiderstand $R_{\text{ser}}$ in $\Omega$.
    pub r_series_ohm: f64,
    /// Parallelwiderstand $R_{\text{par}}$ in $\Omega$.
    pub r_parallel_ohm: f64,
}

impl LPadAttenuator {
    /// Berechnet ein L-Pad für eine Dämpfung `attenuation_db` ($> 0\,\text{dB}$)
    /// bei konstanter Eingangsimpedanz `nominal_ohm` ($> 0\,\Omega$).
    pub fn design(attenuation_db: f64, nominal_ohm: f64) -> FilterResult<Self> {
        validate_pos("attenuation_db", attenuation_db)?;
        validate_pos("nominal_ohm", nominal_ohm)?;
        let k = 10.0_f64.powf(-attenuation_db / 20.0);
        let one_minus_k = 1.0 - k;
        Ok(Self {
            r_series_ohm: nominal_ohm * one_minus_k,
            r_parallel_ohm: nominal_ohm * k / one_minus_k,
        })
    }
}

fn validate_pos(name: &'static str, value: f64) -> FilterResult<()> {
    if !value.is_finite() || value <= 0.0 {
        return Err(FilterError::InvalidComponentValue { name, value });
    }
    Ok(())
}

fn validate_non_neg(name: &'static str, value: f64) -> FilterResult<()> {
    if !value.is_finite() || value < 0.0 {
        return Err(FilterError::InvalidComponentValue { name, value });
    }
    Ok(())
}
