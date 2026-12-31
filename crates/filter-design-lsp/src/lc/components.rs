//! Ideal and real lossy passive components as well as two-terminal trees (`TwoTerminal`).

use num_complex::Complex64;

use filter_design::FilterError;

use crate::error::{LspError, LspResult};
use crate::lc::eseries::ESeries;

/// A real inductor with inductance $L$, DC resistance $R_{\text{DC}}$, an optional
/// AC quality factor $Q_L$ and an optional parasitic parallel capacitance $C_p$.
///
/// Complex impedance:
/// $$Z_L(j\omega) = \left(\frac{1}{R_{\text{DC}} + \frac{|\omega| L}{Q_L} + j\omega L} + j\omega C_p\right)^{-1}$$
///
/// # Examples
/// ```
/// use filter_design_lsp::RealInductor;
///
/// let coil = RealInductor::ideal("L1", 1.0e-3)?.with_r_dc(0.2)?;
/// // Z(j·1000 rad/s) = R_DC + j·ω·L = 0.2 + j·1.0 Ω
/// let z = coil.impedance(1_000.0);
/// assert!((z.re - 0.2).abs() < 1e-12);
/// assert!((z.im - 1.0).abs() < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct RealInductor {
    /// Unique name of the component (e.g. `"Woofer_L1"`).
    pub label: String,
    /// Inductance $L$ in henry ($\text{H}$, $> 0$).
    pub henry: f64,
    /// DC winding resistance $R_{\text{DC}}$ in $\Omega$ ($\ge 0$).
    pub r_dc_ohm: f64,
    /// Optional constant coil quality factor $Q_L > 0$ modelling core and eddy-current losses.
    pub q_loss: Option<f64>,
    /// Parasitic parallel (self-)capacitance $C_p$ in farad ($\text{F}$, $\ge 0$).
    pub c_parallel_farad: f64,
}

impl RealInductor {
    /// Creates an ideal, lossless inductor.
    ///
    /// # Arguments
    /// * `label` – unique component name.
    /// * `henry` – inductance $L$ in henry; must be finite and $> 0$.
    ///
    /// # Returns
    /// An inductor with $R_{\text{DC}} = 0$, no quality-factor loss and $C_p = 0$.
    ///
    /// # Errors
    /// [`LspError::InvalidComponentValue`] if `henry`
    /// is not finite or not strictly positive.
    ///
    /// # Examples
    /// ```
    /// use filter_design_lsp::RealInductor;
    ///
    /// let l = RealInductor::ideal("L1", 2.2e-3)?;
    /// assert_eq!(l.label, "L1");
    /// assert_eq!(l.r_dc_ohm, 0.0);
    /// assert!(RealInductor::ideal("bad", 0.0).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn ideal(label: impl Into<String>, henry: f64) -> LspResult<Self> {
        validate_pos("henry", henry)?;
        Ok(Self {
            label: label.into(),
            henry,
            r_dc_ohm: 0.0,
            q_loss: None,
            c_parallel_farad: 0.0,
        })
    }

    /// Sets the DC winding resistance $R_{\text{DC}}$ in $\Omega$.
    ///
    /// # Arguments
    /// * `r_dc_ohm` – resistance in $\Omega$; must be finite and $\ge 0$.
    ///
    /// # Returns
    /// The inductor with the updated resistance (builder style).
    ///
    /// # Errors
    /// [`LspError::InvalidComponentValue`] for negative
    /// or non-finite values.
    ///
    /// # Examples
    /// ```
    /// use filter_design_lsp::RealInductor;
    ///
    /// let l = RealInductor::ideal("L1", 1.0e-3)?.with_r_dc(0.35)?;
    /// assert_eq!(l.r_dc_ohm, 0.35);
    /// assert!(RealInductor::ideal("L2", 1.0e-3)?.with_r_dc(-1.0).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn with_r_dc(mut self, r_dc_ohm: f64) -> LspResult<Self> {
        validate_non_neg("r_dc_ohm", r_dc_ohm)?;
        self.r_dc_ohm = r_dc_ohm;
        Ok(self)
    }

    /// Sets the quality factor $Q_L > 0$ for frequency-proportional AC losses
    /// ($R_{\text{AC}} = |\omega| L / Q_L$).
    ///
    /// # Arguments
    /// * `q` – quality factor; must be finite and $> 0$.
    ///
    /// # Returns
    /// The inductor with the quality factor set (builder style).
    ///
    /// # Errors
    /// [`LspError::Dsp`] wrapping
    /// [`FilterError::InvalidQualityFactor`]
    /// if `q` is not finite or not strictly positive.
    ///
    /// # Examples
    /// ```
    /// use filter_design_lsp::RealInductor;
    ///
    /// let l = RealInductor::ideal("L1", 1.0e-3)?.with_q(10.0)?;
    /// // R_AC = ω·L/Q = 1000 · 1e-3 / 10 = 0.1 Ω
    /// let z = l.impedance(1_000.0);
    /// assert!((z.re - 0.1).abs() < 1e-12);
    /// assert!(RealInductor::ideal("L2", 1.0e-3)?.with_q(0.0).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn with_q(mut self, q: f64) -> LspResult<Self> {
        if !q.is_finite() || q <= 0.0 {
            return Err(FilterError::InvalidQualityFactor(q).into());
        }
        self.q_loss = Some(q);
        Ok(self)
    }

    /// Sets the parasitic parallel capacitance $C_p$ in farad.
    ///
    /// # Arguments
    /// * `cp_farad` – capacitance in farad; must be finite and $\ge 0$.
    ///
    /// # Returns
    /// The inductor with the parasitic capacitance set (builder style).
    ///
    /// # Errors
    /// [`LspError::InvalidComponentValue`] for negative
    /// or non-finite values.
    ///
    /// # Examples
    /// ```
    /// use filter_design_lsp::RealInductor;
    ///
    /// let l = RealInductor::ideal("L1", 1.0e-3)?.with_parasitic_cap(1.0e-9)?;
    /// // Below the self-resonance the reactance is slightly larger than ω·L.
    /// assert!(l.impedance(1.0e4).im > 10.0);
    /// assert!(RealInductor::ideal("L2", 1.0e-3)?.with_parasitic_cap(-1.0).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn with_parasitic_cap(mut self, cp_farad: f64) -> LspResult<Self> {
        validate_non_neg("c_parallel_farad", cp_farad)?;
        self.c_parallel_farad = cp_farad;
        Ok(self)
    }

    /// Complex impedance $Z_L(j\omega)$ in $\Omega$ at angular frequency $\omega$ in $\text{rad/s}$.
    ///
    /// # Arguments
    /// * `omega` – angular frequency $\omega$ in $\text{rad/s}$ (may be zero or negative).
    ///
    /// # Returns
    /// The impedance including DC resistance, AC loss and (if $C_p > 0$ and $\omega \ne 0$)
    /// the parasitic parallel capacitance.
    ///
    /// # Examples
    /// ```
    /// use filter_design_lsp::RealInductor;
    ///
    /// let l = RealInductor::ideal("L1", 1.0e-3)?;
    /// let z = l.impedance(2_000.0);
    /// assert!(z.re.abs() < 1e-12);
    /// assert!((z.im - 2.0).abs() < 1e-12);
    /// // An ideal inductor is a short circuit at DC.
    /// assert_eq!(l.impedance(0.0).norm(), 0.0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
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

/// A real capacitor with capacitance $C$, equivalent series resistance $\text{ESR}$,
/// dielectric loss factor $\tan\delta$ and an optional series inductance $\text{ESL}$.
///
/// Complex impedance:
/// $$Z_C(j\omega) = \text{ESR} + \frac{\tan\delta}{|\omega| C} + \frac{1}{j\omega C} + j\omega\,\text{ESL}$$
///
/// # Examples
/// ```
/// use filter_design_lsp::RealCapacitor;
///
/// let c = RealCapacitor::ideal("C1", 10.0e-6)?.with_esr(0.5)?;
/// // Z(j·1000 rad/s) = ESR − j/(ω·C) = 0.5 − j·100 Ω
/// let z = c.impedance(1_000.0);
/// assert!((z.re - 0.5).abs() < 1e-9);
/// assert!((z.im + 100.0).abs() < 1e-9);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct RealCapacitor {
    /// Unique name of the component (e.g. `"Mid_C2"`).
    pub label: String,
    /// Capacitance $C$ in farad ($\text{F}$, $> 0$).
    pub farad: f64,
    /// Equivalent series resistance $\text{ESR}$ in $\Omega$ ($\ge 0$).
    pub esr_ohm: f64,
    /// Dielectric loss factor $\tan\delta \ge 0$ (film/MKP $\approx 0.0005$, electrolytic $\approx 0.05$).
    pub tan_delta: f64,
    /// Parasitic series inductance $\text{ESL}$ in henry ($\text{H}$, $\ge 0$).
    pub esl_henry: f64,
}

impl RealCapacitor {
    /// Creates an ideal, lossless capacitor.
    ///
    /// # Arguments
    /// * `label` – unique component name.
    /// * `farad` – capacitance $C$ in farad; must be finite and $> 0$.
    ///
    /// # Returns
    /// A capacitor with $\text{ESR} = 0$, $\tan\delta = 0$ and $\text{ESL} = 0$.
    ///
    /// # Errors
    /// [`LspError::InvalidComponentValue`] if `farad`
    /// is not finite or not strictly positive.
    ///
    /// # Examples
    /// ```
    /// use filter_design_lsp::RealCapacitor;
    ///
    /// let c = RealCapacitor::ideal("C1", 4.7e-6)?;
    /// assert_eq!(c.label, "C1");
    /// assert_eq!(c.esr_ohm, 0.0);
    /// assert!(RealCapacitor::ideal("bad", -1.0e-6).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn ideal(label: impl Into<String>, farad: f64) -> LspResult<Self> {
        validate_pos("farad", farad)?;
        Ok(Self {
            label: label.into(),
            farad,
            esr_ohm: 0.0,
            tan_delta: 0.0,
            esl_henry: 0.0,
        })
    }

    /// Sets the equivalent series resistance $\text{ESR}$ in $\Omega$.
    ///
    /// # Arguments
    /// * `esr_ohm` – resistance in $\Omega$; must be finite and $\ge 0$.
    ///
    /// # Returns
    /// The capacitor with the updated ESR (builder style).
    ///
    /// # Errors
    /// [`LspError::InvalidComponentValue`] for negative
    /// or non-finite values.
    ///
    /// # Examples
    /// ```
    /// use filter_design_lsp::RealCapacitor;
    ///
    /// let c = RealCapacitor::ideal("C1", 1.0e-6)?.with_esr(0.1)?;
    /// assert_eq!(c.esr_ohm, 0.1);
    /// assert!(RealCapacitor::ideal("C2", 1.0e-6)?.with_esr(-0.1).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn with_esr(mut self, esr_ohm: f64) -> LspResult<Self> {
        validate_non_neg("esr_ohm", esr_ohm)?;
        self.esr_ohm = esr_ohm;
        Ok(self)
    }

    /// Sets the dielectric loss factor $\tan\delta \ge 0$.
    ///
    /// # Arguments
    /// * `tan_delta` – dimensionless loss factor; must be finite and $\ge 0$.
    ///
    /// # Returns
    /// The capacitor with the updated loss factor (builder style).
    ///
    /// # Errors
    /// [`LspError::InvalidComponentValue`] for negative
    /// or non-finite values.
    ///
    /// # Examples
    /// ```
    /// use filter_design_lsp::RealCapacitor;
    ///
    /// let c = RealCapacitor::ideal("C1", 10.0e-6)?.with_tan_delta(0.01)?;
    /// // R_loss = tanδ / (ω·C) = 0.01 / (1000 · 10e-6) = 1 Ω
    /// let z = c.impedance(1_000.0);
    /// assert!((z.re - 1.0).abs() < 1e-9);
    /// assert!(RealCapacitor::ideal("C2", 1.0e-6)?.with_tan_delta(-1.0).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn with_tan_delta(mut self, tan_delta: f64) -> LspResult<Self> {
        validate_non_neg("tan_delta", tan_delta)?;
        self.tan_delta = tan_delta;
        Ok(self)
    }

    /// Sets the parasitic series inductance $\text{ESL}$ in henry.
    ///
    /// # Arguments
    /// * `esl_henry` – inductance in henry; must be finite and $\ge 0$.
    ///
    /// # Returns
    /// The capacitor with the updated ESL (builder style).
    ///
    /// # Errors
    /// [`LspError::InvalidComponentValue`] for negative
    /// or non-finite values.
    ///
    /// # Examples
    /// ```
    /// use filter_design_lsp::RealCapacitor;
    ///
    /// let c = RealCapacitor::ideal("C1", 1.0e-6)?.with_esl(10.0e-9)?;
    /// // Far above self-resonance the capacitor behaves inductively.
    /// assert!(c.impedance(2.0e8).im > 0.0);
    /// assert!(RealCapacitor::ideal("C2", 1.0e-6)?.with_esl(-1.0).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn with_esl(mut self, esl_henry: f64) -> LspResult<Self> {
        validate_non_neg("esl_henry", esl_henry)?;
        self.esl_henry = esl_henry;
        Ok(self)
    }

    /// Complex impedance $Z_C(j\omega)$ in $\Omega$ at angular frequency $\omega$ in $\text{rad/s}$.
    ///
    /// # Arguments
    /// * `omega` – angular frequency $\omega$ in $\text{rad/s}$.
    ///
    /// # Returns
    /// The impedance including ESR, dielectric loss and ESL. At $\omega \approx 0$ the capacitor
    /// is an open circuit and a very large real value (`1e30`) is returned instead of infinity.
    ///
    /// # Examples
    /// ```
    /// use filter_design_lsp::RealCapacitor;
    ///
    /// let c = RealCapacitor::ideal("C1", 1.0e-6)?;
    /// let z = c.impedance(1_000.0);
    /// assert!(z.re.abs() < 1e-9);
    /// assert!((z.im + 1_000.0).abs() < 1e-6);
    /// // Open circuit at DC:
    /// assert!(c.impedance(0.0).re > 1e20);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn impedance(&self, omega: f64) -> Complex64 {
        if omega.abs() <= 1e-30 {
            return Complex64::new(1e30, 0.0);
        }
        let r_eff = self.esr_ohm + self.tan_delta / (omega.abs() * self.farad);
        let x_eff = omega * self.esl_henry - 1.0 / (omega * self.farad);
        Complex64::new(r_eff, x_eff)
    }
}

/// A single named passive component.
///
/// # Examples
/// ```
/// use filter_design_lsp::{PassiveComponent, RealInductor};
///
/// let l = PassiveComponent::Inductor(RealInductor::ideal("L1", 1.0e-3)?);
/// let r = PassiveComponent::resistor("R1", 8.0)?;
/// assert_eq!(l.label(), "L1");
/// assert_eq!(r.label(), "R1");
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub enum PassiveComponent {
    /// A real or ideal inductor.
    Inductor(RealInductor),
    /// A real or ideal capacitor.
    Capacitor(RealCapacitor),
    /// A purely ohmic resistor in $\Omega$.
    Resistor {
        /// Unique name of the resistor.
        label: String,
        /// Resistance in $\Omega$ ($> 0$).
        ohm: f64,
    },
}

impl PassiveComponent {
    /// Creates a validated ohmic resistor.
    ///
    /// # Arguments
    /// * `label` – unique component name.
    /// * `ohm` – resistance in $\Omega$; must be finite and $> 0$.
    ///
    /// # Returns
    /// [`PassiveComponent::Resistor`] with the given label and value.
    ///
    /// # Errors
    /// [`LspError::InvalidComponentValue`] if `ohm`
    /// is not finite or not strictly positive.
    ///
    /// # Examples
    /// ```
    /// use filter_design_lsp::PassiveComponent;
    ///
    /// let r = PassiveComponent::resistor("R1", 4.7)?;
    /// assert_eq!(r.impedance(1_234.0).re, 4.7);
    /// assert!(PassiveComponent::resistor("R2", 0.0).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn resistor(label: impl Into<String>, ohm: f64) -> LspResult<Self> {
        validate_pos("ohm", ohm)?;
        Ok(Self::Resistor {
            label: label.into(),
            ohm,
        })
    }

    /// Returns the component label.
    ///
    /// # Returns
    /// The label of the inductor, capacitor or resistor.
    ///
    /// # Examples
    /// ```
    /// use filter_design_lsp::PassiveComponent;
    ///
    /// let r = PassiveComponent::resistor("R_zobel", 6.8)?;
    /// assert_eq!(r.label(), "R_zobel");
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn label(&self) -> &str {
        match self {
            Self::Inductor(l) => &l.label,
            Self::Capacitor(c) => &c.label,
            Self::Resistor { label, .. } => label,
        }
    }

    /// Sets the component label.
    ///
    /// # Arguments
    /// * `new_label` – the new label; uniqueness is not checked here.
    ///
    /// # Examples
    /// ```
    /// use filter_design_lsp::PassiveComponent;
    ///
    /// let mut r = PassiveComponent::resistor("R1", 6.8)?;
    /// r.set_label("R_renamed".to_owned());
    /// assert_eq!(r.label(), "R_renamed");
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn set_label(&mut self, new_label: String) {
        match self {
            Self::Inductor(l) => l.label = new_label,
            Self::Capacitor(c) => c.label = new_label,
            Self::Resistor { label, .. } => *label = new_label,
        }
    }

    /// Complex impedance in $\Omega$ at angular frequency $\omega$ in $\text{rad/s}$.
    ///
    /// # Arguments
    /// * `omega` – angular frequency $\omega$ in $\text{rad/s}$.
    ///
    /// # Returns
    /// The impedance of the wrapped component; resistors are frequency independent.
    ///
    /// # Examples
    /// ```
    /// use filter_design_lsp::{PassiveComponent, RealCapacitor};
    ///
    /// let c = PassiveComponent::Capacitor(RealCapacitor::ideal("C1", 1.0e-6)?);
    /// assert!((c.impedance(1_000.0).im + 1_000.0).abs() < 1e-6);
    /// let r = PassiveComponent::resistor("R1", 8.0)?;
    /// assert_eq!(r.impedance(0.0).re, 8.0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn impedance(&self, omega: f64) -> Complex64 {
        match self {
            Self::Inductor(l) => l.impedance(omega),
            Self::Capacitor(c) => c.impedance(omega),
            Self::Resistor { ohm, .. } => Complex64::new(*ohm, 0.0),
        }
    }

    /// Quantizes inductance or capacitance to the given [`ESeries`]. Resistors are left unchanged.
    ///
    /// # Arguments
    /// * `series` – the E-series to round to (nearest value in the logarithmic sense).
    ///
    /// # Errors
    /// Propagates the error of [`ESeries::quantize`] for invalid component values.
    ///
    /// # Examples
    /// ```
    /// use filter_design_lsp::{ESeries, PassiveComponent, RealInductor};
    ///
    /// let mut l = PassiveComponent::Inductor(RealInductor::ideal("L1", 4.6e-3)?);
    /// l.quantize_lc_in_place(ESeries::E12)?;
    /// if let PassiveComponent::Inductor(coil) = &l {
    ///     assert!((coil.henry - 4.7e-3).abs() < 1e-12);
    /// }
    ///
    /// // Resistors stay untouched.
    /// let mut r = PassiveComponent::resistor("R1", 8.1)?;
    /// r.quantize_lc_in_place(ESeries::E12)?;
    /// assert_eq!(r.impedance(0.0).re, 8.1);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn quantize_lc_in_place(&mut self, series: ESeries) -> LspResult<()> {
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

    /// Quantizes all component kinds (`L`, `C` and `R`) to the given [`ESeries`].
    ///
    /// # Arguments
    /// * `series` – the E-series to round to.
    ///
    /// # Errors
    /// Propagates the error of [`ESeries::quantize`] for invalid component values.
    ///
    /// # Examples
    /// ```
    /// use filter_design_lsp::{ESeries, PassiveComponent};
    ///
    /// let mut r = PassiveComponent::resistor("R1", 8.1)?;
    /// r.quantize_all_in_place(ESeries::E12)?;
    /// assert!((r.impedance(0.0).re - 8.2).abs() < 1e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn quantize_all_in_place(&mut self, series: ESeries) -> LspResult<()> {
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

/// General passive two-terminal network tree for series, parallel, band-pass and
/// Cauer notch branches.
///
/// # Examples
/// ```
/// use filter_design_lsp::{PassiveComponent, TwoTerminal};
///
/// let r = |name: &str| -> Result<TwoTerminal, Box<dyn std::error::Error>> {
///     Ok(TwoTerminal::Element(PassiveComponent::resistor(name, 8.0)?))
/// };
/// let net = TwoTerminal::Parallel(vec![r("Ra")?, r("Rb")?]);
/// assert!((net.impedance(100.0).re - 4.0).abs() < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub enum TwoTerminal {
    /// A single passive component.
    Element(PassiveComponent),
    /// Series connection of an arbitrary number of sub-networks.
    Series(Vec<TwoTerminal>),
    /// Parallel connection of an arbitrary number of sub-networks.
    Parallel(Vec<TwoTerminal>),
}

impl TwoTerminal {
    /// Computes the total complex impedance in $\Omega$ at angular frequency $\omega$ in $\text{rad/s}$.
    ///
    /// Short circuits (e.g. an ideal inductor at DC) and exact parallel resonances are handled
    /// without producing `NaN` divisions.
    ///
    /// # Arguments
    /// * `omega` – angular frequency $\omega$ in $\text{rad/s}$.
    ///
    /// # Returns
    /// The series sum, or the reciprocal of the summed admittances for parallel branches.
    /// A parallel network containing a short circuit yields `0`; a parallel network with zero
    /// total admittance yields a very large real value (`1e30`).
    ///
    /// # Examples
    /// ```
    /// use filter_design_lsp::{PassiveComponent, RealInductor, TwoTerminal};
    ///
    /// let r = TwoTerminal::Element(PassiveComponent::resistor("R1", 8.0)?);
    /// let l = TwoTerminal::Element(PassiveComponent::Inductor(RealInductor::ideal("L1", 1.0e-3)?));
    /// let series = TwoTerminal::Series(vec![r.clone(), l.clone()]);
    /// let z = series.impedance(1_000.0);
    /// assert!((z.re - 8.0).abs() < 1e-12 && (z.im - 1.0).abs() < 1e-12);
    ///
    /// // A parallel branch containing an ideal inductor is shorted at DC.
    /// let par = TwoTerminal::Parallel(vec![r, l]);
    /// assert_eq!(par.impedance(0.0).norm(), 0.0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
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

    /// Recursively visits every contained [`PassiveComponent`].
    ///
    /// # Arguments
    /// * `f` – callback invoked once per component, in depth-first order.
    ///
    /// # Examples
    /// ```
    /// use filter_design_lsp::{PassiveComponent, TwoTerminal};
    ///
    /// let leaf = |n: &str| -> Result<TwoTerminal, Box<dyn std::error::Error>> {
    ///     Ok(TwoTerminal::Element(PassiveComponent::resistor(n, 1.0)?))
    /// };
    /// let net = TwoTerminal::Series(vec![leaf("R1")?, TwoTerminal::Parallel(vec![leaf("R2")?, leaf("R3")?])]);
    /// let mut labels = Vec::new();
    /// net.for_each_component(&mut |c| labels.push(c.label().to_owned()));
    /// assert_eq!(labels, ["R1", "R2", "R3"]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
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

    /// Recursively visits every contained [`PassiveComponent`] mutably.
    ///
    /// # Arguments
    /// * `f` – fallible callback invoked once per component; the traversal stops at the first error.
    ///
    /// # Errors
    /// Returns the first error produced by `f`.
    ///
    /// # Examples
    /// ```
    /// use filter_design_lsp::{ESeries, PassiveComponent, TwoTerminal};
    ///
    /// let mut net = TwoTerminal::Series(vec![
    ///     TwoTerminal::Element(PassiveComponent::resistor("R1", 8.1)?),
    ///     TwoTerminal::Element(PassiveComponent::resistor("R2", 4.6)?),
    /// ]);
    /// net.try_for_each_component_mut(&mut |c| c.quantize_all_in_place(ESeries::E12))?;
    /// assert!((net.impedance(0.0).re - (8.2 + 4.7)).abs() < 1e-9);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn try_for_each_component_mut<F>(&mut self, f: &mut F) -> LspResult<()>
    where
        F: FnMut(&mut PassiveComponent) -> LspResult<()>,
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

/// Impedance-neutral L-pad voltage divider for attenuating a tweeter or midrange driver.
///
/// # Examples
/// ```
/// use filter_design_lsp::LPadAttenuator;
///
/// let pad = LPadAttenuator::design(6.0, 8.0)?;
/// assert!(pad.r_series_ohm > 0.0 && pad.r_parallel_ohm > 0.0);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LPadAttenuator {
    /// Series resistance $R_{\text{ser}}$ in $\Omega$.
    pub r_series_ohm: f64,
    /// Parallel (shunt) resistance $R_{\text{par}}$ in $\Omega$.
    pub r_parallel_ohm: f64,
}

impl LPadAttenuator {
    /// Computes an L-pad for an attenuation of `attenuation_db` ($> 0\,\text{dB}$) at a constant
    /// input impedance `nominal_ohm` ($> 0\,\Omega$).
    ///
    /// With $k = 10^{-A/20}$: $R_{\text{ser}} = R_0 (1-k)$ and $R_{\text{par}} = R_0 k / (1-k)$.
    ///
    /// # Arguments
    /// * `attenuation_db` – desired attenuation in dB; must be finite and $> 0$.
    /// * `nominal_ohm` – nominal driver impedance in $\Omega$; must be finite and $> 0$.
    ///
    /// # Returns
    /// The series and parallel resistor values.
    ///
    /// # Errors
    /// [`LspError::InvalidComponentValue`] if an argument
    /// is not finite or not strictly positive.
    ///
    /// # Examples
    /// ```
    /// use filter_design_lsp::LPadAttenuator;
    ///
    /// // ≈ 6.02 dB corresponds to a voltage ratio of 1/2.
    /// let pad = LPadAttenuator::design(20.0 * 2.0_f64.log10(), 8.0)?;
    /// assert!((pad.r_series_ohm - 4.0).abs() < 1e-9);
    /// assert!((pad.r_parallel_ohm - 8.0).abs() < 1e-9);
    /// assert!(LPadAttenuator::design(0.0, 8.0).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn design(attenuation_db: f64, nominal_ohm: f64) -> LspResult<Self> {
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

fn validate_pos(name: &'static str, value: f64) -> LspResult<()> {
    if !value.is_finite() || value <= 0.0 {
        return Err(LspError::InvalidComponentValue { name, value });
    }
    Ok(())
}

fn validate_non_neg(name: &'static str, value: f64) -> LspResult<()> {
    if !value.is_finite() || value < 0.0 {
        return Err(LspError::InvalidComponentValue { name, value });
    }
    Ok(())
}
