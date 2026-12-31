//! Termination impedances and the electromechanical loudspeaker voice-coil equivalent circuit.

use core::f64::consts::{FRAC_PI_2, TAU};
use num_complex::Complex64;

use crate::error::{LspError, LspResult};

/// High-frequency impedance model of the voice coil (pure inductance or eddy-current /
/// semi-inductance behaviour).
///
/// # Examples
/// ```
/// use filter_design_lsp::{SpeakerDriverLoad, VoiceCoilHfModel};
///
/// let drv = SpeakerDriverLoad::new(6.0, 0.5e-3, None)?;
/// assert_eq!(drv.hf_model, VoiceCoilHfModel::Simple);
/// let drv = drv.with_leach(0.02, 0.7)?;
/// assert!(matches!(drv.hf_model, VoiceCoilHfModel::Leach { .. }));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum VoiceCoilHfModel {
    /// Lossless series inductance $Z_{\text{ind}}(j\omega) = j\omega L_e$.
    Simple,
    /// Leach semi-inductance model (1992):
    /// $$Z_{\text{ind}}(j\omega) = j\omega L_e + K_e |\omega|^{n_e}\left[\cos\!\left(\frac{n_e\pi}{2}\right) + j\,\operatorname{sgn}(\omega)\sin\!\left(\frac{n_e\pi}{2}\right)\right].$$
    Leach {
        /// Semi-inductance factor $K_e \ge 0$ in $\Omega \cdot \text{s}^{n_e}$.
        k_e: f64,
        /// Frequency exponent $n_e \in (0, 1]$ (typically $0.55\text{..}0.8$).
        n_e: f64,
    },
    /// Causal eddy-current equivalent circuit ($L_e$ in series with $L_2 \parallel R_2$):
    /// $$Z_{\text{ind}}(j\omega) = j\omega L_e + \frac{(\omega L_2)^2 R_2 + j\omega L_2 R_2^2}{R_2^2 + (\omega L_2)^2}.$$
    EddyLr2 {
        /// Eddy-current parallel inductance $L_2 > 0$ in henry ($\text{H}$).
        l2_henry: f64,
        /// Eddy-current parallel resistance $R_2 > 0$ in $\Omega$.
        r2_ohm: f64,
    },
}

/// Electrical equivalent of a bass-reflex enclosure/port resonance
/// ($R_{\text{ep}}$–$L_{\text{ceb}}$–$C_{\text{mep}}$) in parallel with the motional resonance
/// circuit [`DriverResonance`].
///
/// # Examples
/// ```
/// use filter_design_lsp::BassReflexPort;
///
/// let port = BassReflexPort::new(0.5, 10.0e-3, 1.0e-3)?;
/// let fb = port.tuning_frequency_hz();
/// assert!(fb > 50.0 && fb < 51.0);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BassReflexPort {
    /// Port/enclosure loss resistance $R_{\text{ep}} \ge 0$ in $\Omega$.
    pub r_ep_ohm: f64,
    /// Electrical equivalent of the enclosure air compliance $L_{\text{ceb}} > 0$ in henry ($\text{H}$).
    pub l_ceb_henry: f64,
    /// Electrical equivalent of the vibrating port air mass $C_{\text{mep}} > 0$ in farad ($\text{F}$).
    pub c_mep_farad: f64,
}

impl BassReflexPort {
    /// Creates a validated bass-reflex equivalent circuit.
    ///
    /// # Arguments
    /// * `r_ep_ohm` – loss resistance in $\Omega$; finite and $\ge 0$.
    /// * `l_ceb_henry` – enclosure equivalent inductance in henry; finite and $> 0$.
    /// * `c_mep_farad` – port equivalent capacitance in farad; finite and $> 0$.
    ///
    /// # Errors
    /// [`LspError::InvalidComponentValue`] for any value
    /// outside its valid range.
    ///
    /// # Examples
    /// ```
    /// use filter_design_lsp::BassReflexPort;
    ///
    /// let port = BassReflexPort::new(0.5, 10.0e-3, 1.0e-3)?;
    /// assert_eq!(port.r_ep_ohm, 0.5);
    /// assert!(BassReflexPort::new(0.5, 0.0, 1.0e-3).is_err());
    /// assert!(BassReflexPort::new(-0.5, 10.0e-3, 1.0e-3).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn new(r_ep_ohm: f64, l_ceb_henry: f64, c_mep_farad: f64) -> LspResult<Self> {
        if !r_ep_ohm.is_finite() || r_ep_ohm < 0.0 {
            return Err(LspError::InvalidComponentValue {
                name: "r_ep_ohm",
                value: r_ep_ohm,
            });
        }
        validate_pos("l_ceb_henry", l_ceb_henry)?;
        validate_pos("c_mep_farad", c_mep_farad)?;
        Ok(Self {
            r_ep_ohm,
            l_ceb_henry,
            c_mep_farad,
        })
    }

    /// Computes the bass-reflex equivalent circuit from the driver resonance circuit and the
    /// tuning parameters:
    /// * $L_{\text{ceb}} = L_{\text{ces}} / \alpha$ with $\alpha = V_{as} / V_B$,
    /// * $C_{\text{mep}} = \frac{1}{\omega_B^2 L_{\text{ceb}}}$,
    /// * $R_{\text{ep}} = \frac{\omega_B L_{\text{ceb}}}{Q_p}$.
    ///
    /// # Arguments
    /// * `driver_res` – the driver's motional resonance circuit.
    /// * `fb_hz` – enclosure tuning frequency $f_B$ in $\text{Hz}$ ($> 0$).
    /// * `alpha_vas_over_vb` – compliance ratio $V_{as}/V_B$ ($> 0$).
    /// * `q_port` – port quality factor $Q_p$ ($> 0$).
    ///
    /// # Errors
    /// [`LspError::InvalidComponentValue`] for non-positive
    /// or non-finite inputs.
    ///
    /// # Examples
    /// ```
    /// use filter_design_lsp::{BassReflexPort, DriverResonance};
    ///
    /// let res = DriverResonance::from_thiele_small(6.0, 40.0, 3.0, 0.6)?;
    /// let port = BassReflexPort::from_thiele_small(&res, 35.0, 1.0, 7.0)?;
    /// assert!((port.tuning_frequency_hz() - 35.0).abs() < 1e-9);
    /// assert!(BassReflexPort::from_thiele_small(&res, 0.0, 1.0, 7.0).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn from_thiele_small(
        driver_res: &DriverResonance,
        fb_hz: f64,
        alpha_vas_over_vb: f64,
        q_port: f64,
    ) -> LspResult<Self> {
        validate_pos("l_ces_henry", driver_res.l_ces_henry)?;
        validate_pos("fb_hz", fb_hz)?;
        validate_pos("alpha_vas_over_vb", alpha_vas_over_vb)?;
        validate_pos("q_port", q_port)?;

        let l_ceb_henry = driver_res.l_ces_henry / alpha_vas_over_vb;
        let wb = TAU * fb_hz;
        let c_mep_farad = 1.0 / (wb * wb * l_ceb_henry);
        let r_ep_ohm = wb * l_ceb_henry / q_port;
        Self::new(r_ep_ohm, l_ceb_henry, c_mep_farad)
    }

    /// Tuning frequency $f_B = \frac{1}{2\pi\sqrt{L_{\text{ceb}} C_{\text{mep}}}}$ in $\text{Hz}$.
    ///
    /// # Examples
    /// ```
    /// use filter_design_lsp::BassReflexPort;
    ///
    /// let port = BassReflexPort::new(0.5, 10.0e-3, 1.0e-3)?;
    /// let expected = 1.0 / (2.0 * std::f64::consts::PI * (10.0e-3_f64 * 1.0e-3).sqrt());
    /// assert!((port.tuning_frequency_hz() - expected).abs() < 1e-9);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn tuning_frequency_hz(&self) -> f64 {
        1.0 / (TAU * (self.l_ceb_henry * self.c_mep_farad).sqrt())
    }

    /// Series impedance of the port branch, or `None` at $\omega \approx 0$.
    fn series_impedance(&self, omega: f64) -> Option<Complex64> {
        if omega.abs() <= 1e-30 {
            return None;
        }
        Some(Complex64::new(
            self.r_ep_ohm,
            omega * self.l_ceb_henry - 1.0 / (omega * self.c_mep_farad),
        ))
    }

    /// Complex parallel admittance
    /// $Y_{\text{port}}(j\omega) = \frac{1}{R_{\text{ep}} + j\omega L_{\text{ceb}} + \frac{1}{j\omega C_{\text{mep}}}}$ in $\text{S}$.
    ///
    /// # Arguments
    /// * `omega` – angular frequency $\omega$ in $\text{rad/s}$.
    ///
    /// # Returns
    /// The admittance; `0` at DC (the series capacitor blocks) and infinity for a lossless port
    /// exactly at its tuning frequency.
    ///
    /// # Examples
    /// ```
    /// use filter_design_lsp::BassReflexPort;
    ///
    /// let port = BassReflexPort::new(0.5, 10.0e-3, 1.0e-3)?;
    /// assert_eq!(port.admittance(0.0).norm(), 0.0);
    /// // At the tuning frequency the admittance is purely real: 1 / R_ep.
    /// let w_b = 2.0 * std::f64::consts::PI * port.tuning_frequency_hz();
    /// assert!((port.admittance(w_b).re - 2.0).abs() < 1e-6);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn admittance(&self, omega: f64) -> Complex64 {
        let Some(z_box) = self.series_impedance(omega) else {
            return Complex64::new(0.0, 0.0);
        };
        if z_box.norm_sqr() <= 1e-60 {
            Complex64::new(f64::INFINITY, 0.0)
        } else {
            Complex64::new(1.0, 0.0) / z_box
        }
    }
}

/// Fundamental mechanical resonance of a dynamic loudspeaker driver as a parallel resonant
/// circuit ($R_{\text{es}} \parallel L_{\text{ces}} \parallel C_{\text{mes}}$).
///
/// # Examples
/// ```
/// use filter_design_lsp::DriverResonance;
///
/// let res = DriverResonance::from_thiele_small(6.0, 40.0, 3.0, 0.6)?;
/// // At resonance the motional impedance equals R_es = Re · Qms / Qes = 30 Ω.
/// let w_s = 2.0 * std::f64::consts::PI * 40.0;
/// assert!((res.impedance(w_s).re - 30.0).abs() < 1e-6);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DriverResonance {
    /// Electrical equivalent of the mechanical damping $R_{\text{es}}$ in $\Omega$.
    pub r_es_ohm: f64,
    /// Electrical equivalent of the compliance $L_{\text{ces}}$ in henry ($\text{H}$).
    pub l_ces_henry: f64,
    /// Electrical equivalent of the moving mass $C_{\text{mes}}$ in farad ($\text{F}$).
    pub c_mes_farad: f64,
}

impl DriverResonance {
    /// Creates a validated resonance parallel circuit.
    ///
    /// # Arguments
    /// * `r_es_ohm` – damping resistance in $\Omega$ ($> 0$).
    /// * `l_ces_henry` – compliance inductance in henry ($> 0$).
    /// * `c_mes_farad` – mass capacitance in farad ($> 0$).
    ///
    /// # Errors
    /// [`LspError::InvalidComponentValue`] if any value
    /// is not finite or not strictly positive.
    ///
    /// # Examples
    /// ```
    /// use filter_design_lsp::DriverResonance;
    ///
    /// let res = DriverResonance::new(30.0, 1.0e-3, 1.0e-3)?;
    /// assert_eq!(res.r_es_ohm, 30.0);
    /// assert!(DriverResonance::new(0.0, 1.0e-3, 1.0e-3).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn new(r_es_ohm: f64, l_ces_henry: f64, c_mes_farad: f64) -> LspResult<Self> {
        validate_pos("r_es_ohm", r_es_ohm)?;
        validate_pos("l_ces_henry", l_ces_henry)?;
        validate_pos("c_mes_farad", c_mes_farad)?;
        Ok(Self {
            r_es_ohm,
            l_ces_henry,
            c_mes_farad,
        })
    }

    /// Computes the equivalent circuit from Thiele/Small parameters:
    /// * $R_{\text{es}} = R_e \cdot \frac{Q_{ms}}{Q_{es}}$
    /// * $C_{\text{mes}} = \frac{Q_{es}}{\omega_s R_e}$
    /// * $L_{\text{ces}} = \frac{1}{\omega_s^2 C_{\text{mes}}}$
    ///
    /// # Arguments
    /// * `re_ohm` – voice-coil DC resistance $R_e$ in $\Omega$ ($> 0$).
    /// * `fs_hz` – free-air resonance frequency $f_s$ in $\text{Hz}$ ($> 0$).
    /// * `q_ms` – mechanical quality factor $Q_{ms}$ ($> 0$).
    /// * `q_es` – electrical quality factor $Q_{es}$ ($> 0$).
    ///
    /// # Errors
    /// [`LspError::InvalidComponentValue`] for
    /// non-positive or non-finite inputs.
    ///
    /// # Examples
    /// ```
    /// use filter_design_lsp::DriverResonance;
    ///
    /// let res = DriverResonance::from_thiele_small(6.0, 40.0, 3.0, 0.6)?;
    /// assert!((res.r_es_ohm - 30.0).abs() < 1e-9);
    /// let fs = 1.0 / (2.0 * std::f64::consts::PI * (res.l_ces_henry * res.c_mes_farad).sqrt());
    /// assert!((fs - 40.0).abs() < 1e-9);
    /// assert!(DriverResonance::from_thiele_small(6.0, -1.0, 3.0, 0.6).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn from_thiele_small(
        re_ohm: f64,
        fs_hz: f64,
        q_ms: f64,
        q_es: f64,
    ) -> LspResult<Self> {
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

    /// Complex resonance impedance in $\Omega$ at angular frequency $\omega$ in $\text{rad/s}$.
    ///
    /// # Arguments
    /// * `omega` – angular frequency $\omega$ in $\text{rad/s}$.
    ///
    /// # Returns
    /// The parallel-circuit impedance; `0` at DC (the inductor shorts the circuit).
    ///
    /// # Examples
    /// ```
    /// use filter_design_lsp::DriverResonance;
    ///
    /// let res = DriverResonance::new(30.0, 1.0e-3, 1.0e-3)?;
    /// assert_eq!(res.impedance(0.0).norm(), 0.0);
    /// // Resonance at ω = 1/√(LC) = 1000 rad/s: purely real, equal to R_es.
    /// assert!((res.impedance(1_000.0).re - 30.0).abs() < 1e-6);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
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

/// Electrical equivalent circuit of a dynamic loudspeaker driver:
/// $$Z_{\text{driver}}(j\omega) = R_e + Z_{\text{ind}}(j\omega) + Z_{\text{mot}}(j\omega).$$
///
/// # Examples
/// ```
/// use filter_design_lsp::{DriverResonance, SpeakerDriverLoad};
///
/// let res = DriverResonance::from_thiele_small(6.0, 40.0, 3.0, 0.6)?;
/// let drv = SpeakerDriverLoad::new(6.0, 0.5e-3, Some(res))?;
/// // At DC only R_e remains.
/// assert!((drv.impedance(0.0).re - 6.0).abs() < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpeakerDriverLoad {
    /// Voice-coil DC resistance $R_e$ in $\Omega$.
    pub re_ohm: f64,
    /// Voice-coil inductance $L_e$ in henry ($\text{H}$).
    pub le_henry: f64,
    /// Optional mechanical fundamental resonance at $f_s$.
    pub resonance: Option<DriverResonance>,
    /// High-frequency voice-coil model (`Simple`, `Leach` or `EddyLr2`).
    pub hf_model: VoiceCoilHfModel,
    /// Optional bass-reflex enclosure/port resonance in parallel with `resonance`.
    pub bass_reflex: Option<BassReflexPort>,
}

impl SpeakerDriverLoad {
    /// Creates a validated loudspeaker driver model with the `Simple` high-frequency model.
    ///
    /// # Arguments
    /// * `re_ohm` – voice-coil DC resistance in $\Omega$ ($> 0$).
    /// * `le_henry` – voice-coil inductance in henry ($\ge 0$).
    /// * `resonance` – optional mechanical resonance circuit.
    ///
    /// # Errors
    /// [`LspError::InvalidComponentValue`] if `re_ohm`
    /// or `le_henry` is out of range.
    ///
    /// # Examples
    /// ```
    /// use filter_design_lsp::SpeakerDriverLoad;
    ///
    /// let drv = SpeakerDriverLoad::new(6.0, 0.5e-3, None)?;
    /// assert_eq!(drv.re_ohm, 6.0);
    /// assert!(drv.bass_reflex.is_none());
    /// assert!(SpeakerDriverLoad::new(0.0, 0.5e-3, None).is_err());
    /// assert!(SpeakerDriverLoad::new(6.0, -1.0, None).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn new(
        re_ohm: f64,
        le_henry: f64,
        resonance: Option<DriverResonance>,
    ) -> LspResult<Self> {
        validate_pos("re_ohm", re_ohm)?;
        if !le_henry.is_finite() || le_henry < 0.0 {
            return Err(LspError::InvalidComponentValue {
                name: "le_henry",
                value: le_henry,
            });
        }
        Ok(Self {
            re_ohm,
            le_henry,
            resonance,
            hf_model: VoiceCoilHfModel::Simple,
            bass_reflex: None,
        })
    }

    /// Enables the Leach semi-inductance model ($L_e = 0$, $Z_{\text{ind}} = K_e (j\omega)^{n_e}$).
    ///
    /// # Arguments
    /// * `k_e` – semi-inductance factor $K_e \ge 0$.
    /// * `n_e` – frequency exponent $n_e \in (0, 1]$.
    ///
    /// # Errors
    /// [`LspError::InvalidComponentValue`] if `k_e` or
    /// `n_e` is out of range.
    ///
    /// # Examples
    /// ```
    /// use filter_design_lsp::{SpeakerDriverLoad, VoiceCoilHfModel};
    ///
    /// let drv = SpeakerDriverLoad::new(6.0, 0.5e-3, None)?.with_leach(0.02, 0.7)?;
    /// assert_eq!(drv.le_henry, 0.0);
    /// assert_eq!(drv.hf_model, VoiceCoilHfModel::Leach { k_e: 0.02, n_e: 0.7 });
    /// assert!(SpeakerDriverLoad::new(6.0, 0.5e-3, None)?.with_leach(0.02, 1.5).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn with_leach(mut self, k_e: f64, n_e: f64) -> LspResult<Self> {
        if !k_e.is_finite() || k_e < 0.0 {
            return Err(LspError::InvalidComponentValue {
                name: "k_e",
                value: k_e,
            });
        }
        if !n_e.is_finite() || n_e <= 0.0 || n_e > 1.0 {
            return Err(LspError::InvalidComponentValue {
                name: "n_e",
                value: n_e,
            });
        }
        self.le_henry = 0.0;
        self.hf_model = VoiceCoilHfModel::Leach { k_e, n_e };
        Ok(self)
    }

    /// Enables the causal eddy-current model ($L_e$ in series with $L_2 \parallel R_2$).
    ///
    /// # Arguments
    /// * `l2_henry` – eddy-current inductance $L_2$ in henry ($> 0$).
    /// * `r2_ohm` – eddy-current resistance $R_2$ in $\Omega$ ($> 0$).
    ///
    /// # Errors
    /// [`LspError::InvalidComponentValue`] for
    /// non-positive or non-finite values.
    ///
    /// # Examples
    /// ```
    /// use filter_design_lsp::{SpeakerDriverLoad, VoiceCoilHfModel};
    ///
    /// let drv = SpeakerDriverLoad::new(6.0, 0.3e-3, None)?.with_eddy_lr2(0.2e-3, 5.0)?;
    /// assert_eq!(drv.hf_model, VoiceCoilHfModel::EddyLr2 { l2_henry: 0.2e-3, r2_ohm: 5.0 });
    /// assert!(SpeakerDriverLoad::new(6.0, 0.3e-3, None)?.with_eddy_lr2(0.0, 5.0).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn with_eddy_lr2(mut self, l2_henry: f64, r2_ohm: f64) -> LspResult<Self> {
        validate_pos("l2_henry", l2_henry)?;
        validate_pos("r2_ohm", r2_ohm)?;
        self.hf_model = VoiceCoilHfModel::EddyLr2 { l2_henry, r2_ohm };
        Ok(self)
    }

    /// Adds a bass-reflex enclosure/port resonance in parallel with `resonance`.
    ///
    /// # Arguments
    /// * `port` – the (re-validated) bass-reflex equivalent circuit.
    ///
    /// # Errors
    /// [`LspError::SynthesisFailed`] if the driver has no
    /// mechanical resonance, or
    /// [`LspError::InvalidComponentValue`] if `port` is
    /// invalid.
    ///
    /// # Examples
    /// ```
    /// use filter_design_lsp::{BassReflexPort, DriverResonance, SpeakerDriverLoad};
    ///
    /// let res = DriverResonance::from_thiele_small(6.0, 40.0, 3.0, 0.6)?;
    /// let port = BassReflexPort::from_thiele_small(&res, 35.0, 1.0, 7.0)?;
    /// let drv = SpeakerDriverLoad::new(6.0, 0.5e-3, Some(res))?.with_bass_reflex(port)?;
    /// assert!(drv.bass_reflex.is_some());
    ///
    /// // Without a mechanical resonance the port model is rejected.
    /// let bare = SpeakerDriverLoad::new(6.0, 0.5e-3, None)?;
    /// assert!(bare.with_bass_reflex(port).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn with_bass_reflex(mut self, port: BassReflexPort) -> LspResult<Self> {
        if self.resonance.is_none() {
            return Err(LspError::SynthesisFailed(
                "Bassreflex-Modell benötigt eine mechanische Treiberresonanz (resonance = Some(..))"
                    .to_owned(),
            ));
        }
        let validated = BassReflexPort::new(port.r_ep_ohm, port.l_ceb_henry, port.c_mep_farad)?;
        self.bass_reflex = Some(validated);
        Ok(self)
    }

    /// Adds a bass-reflex tuning directly from Thiele/Small parameters
    /// (`f_B`, `α = Vas/Vb`, `Q_p`).
    ///
    /// # Arguments
    /// * `fb_hz` – tuning frequency $f_B$ in $\text{Hz}$ ($> 0$).
    /// * `alpha_vas_over_vb` – compliance ratio $V_{as}/V_B$ ($> 0$).
    /// * `q_port` – port quality factor $Q_p$ ($> 0$).
    ///
    /// # Errors
    /// [`LspError::SynthesisFailed`] if the driver has no
    /// mechanical resonance, or
    /// [`LspError::InvalidComponentValue`] for invalid
    /// tuning parameters.
    ///
    /// # Examples
    /// ```
    /// use filter_design_lsp::{DriverResonance, SpeakerDriverLoad};
    ///
    /// let res = DriverResonance::from_thiele_small(6.0, 40.0, 3.0, 0.6)?;
    /// let drv = SpeakerDriverLoad::new(6.0, 0.5e-3, Some(res))?.with_bass_reflex_ts(35.0, 1.0, 7.0)?;
    /// let port = drv.bass_reflex.expect("port was set");
    /// assert!((port.tuning_frequency_hz() - 35.0).abs() < 1e-9);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn with_bass_reflex_ts(
        self,
        fb_hz: f64,
        alpha_vas_over_vb: f64,
        q_port: f64,
    ) -> LspResult<Self> {
        let Some(res) = self.resonance else {
            return Err(LspError::SynthesisFailed(
                "Bassreflex-Modell benötigt eine mechanische Treiberresonanz (resonance = Some(..))"
                    .to_owned(),
            ));
        };
        let port = BassReflexPort::from_thiele_small(&res, fb_hz, alpha_vas_over_vb, q_port)?;
        self.with_bass_reflex(port)
    }

    /// Inductive part $Z_{\text{ind}}(j\omega)$ of the voice coil for the active high-frequency model.
    fn inductive_impedance(&self, omega: f64) -> Complex64 {
        let z_le = Complex64::new(0.0, omega * self.le_henry);
        match self.hf_model {
            VoiceCoilHfModel::Simple => z_le,
            VoiceCoilHfModel::Leach { k_e, n_e } => {
                if omega == 0.0 || k_e == 0.0 {
                    z_le
                } else {
                    let mag = k_e * omega.abs().powf(n_e);
                    let angle = n_e * FRAC_PI_2;
                    let (sin_a, cos_a) = angle.sin_cos();
                    let sign = if omega >= 0.0 { 1.0 } else { -1.0 };
                    z_le + Complex64::new(mag * cos_a, sign * mag * sin_a)
                }
            }
            VoiceCoilHfModel::EddyLr2 { l2_henry, r2_ohm } => {
                let xl = omega * l2_henry;
                let r2_sq = r2_ohm * r2_ohm;
                let denom = r2_sq + xl * xl;
                if denom <= 1e-60 {
                    z_le
                } else {
                    z_le + Complex64::new(xl * xl * r2_ohm / denom, xl * r2_sq / denom)
                }
            }
        }
    }

    /// Computes a starting RC Zobel network that compensates the inductive impedance rise:
    /// * `Simple`: $R_z = R_e$, $C_z = L_e / R_e^2$,
    /// * `EddyLr2`: $L_{\text{eff}} = L_e + L_2$,
    /// * `Leach`: effective $(R_{\text{eff}}, L_{\text{eff}})$ at $f_{\text{ref}} = 2\,\text{kHz}$.
    ///
    /// # Returns
    /// `Some((r_zobel_ohm, c_zobel_farad))`, or `None` if the effective inductance is not positive.
    ///
    /// # Examples
    /// ```
    /// use filter_design_lsp::SpeakerDriverLoad;
    ///
    /// let drv = SpeakerDriverLoad::new(6.0, 0.6e-3, None)?;
    /// let (r, c) = drv.recommended_zobel().expect("inductive driver");
    /// assert_eq!(r, 6.0);
    /// assert!((c - 0.6e-3 / 36.0).abs() < 1e-15);
    ///
    /// let resistive = SpeakerDriverLoad::new(6.0, 0.0, None)?;
    /// assert!(resistive.recommended_zobel().is_none());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn recommended_zobel(&self) -> Option<(f64, f64)> {
        match self.hf_model {
            VoiceCoilHfModel::Simple => {
                if self.le_henry > 0.0 {
                    Some((self.re_ohm, self.le_henry / (self.re_ohm * self.re_ohm)))
                } else {
                    None
                }
            }
            VoiceCoilHfModel::EddyLr2 { l2_henry, .. } => {
                let l_eff = self.le_henry + l2_henry;
                if l_eff > 0.0 {
                    Some((self.re_ohm, l_eff / (self.re_ohm * self.re_ohm)))
                } else {
                    None
                }
            }
            VoiceCoilHfModel::Leach { k_e, .. } => {
                if k_e <= 0.0 && self.le_henry <= 0.0 {
                    return None;
                }
                let w_ref = TAU * 2_000.0;
                let z_ind = self.inductive_impedance(w_ref);
                let r_eff = self.re_ohm + z_ind.re;
                let l_eff = z_ind.im / w_ref;
                if r_eff > 0.0 && l_eff > 0.0 {
                    Some((r_eff, l_eff / (r_eff * r_eff)))
                } else {
                    None
                }
            }
        }
    }

    /// Complex driver impedance in $\Omega$ at angular frequency $\omega$ in $\text{rad/s}$.
    ///
    /// # Arguments
    /// * `omega` – angular frequency $\omega$ in $\text{rad/s}$.
    ///
    /// # Returns
    /// $R_e + Z_{\text{ind}} + Z_{\text{mot}}$, where the motional part includes the bass-reflex
    /// branch if configured.
    ///
    /// # Examples
    /// ```
    /// use filter_design_lsp::SpeakerDriverLoad;
    ///
    /// let drv = SpeakerDriverLoad::new(6.0, 1.0e-3, None)?;
    /// let z = drv.impedance(1_000.0);
    /// assert!((z.re - 6.0).abs() < 1e-12);
    /// assert!((z.im - 1.0).abs() < 1e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn impedance(&self, omega: f64) -> Complex64 {
        let z_vc = Complex64::new(self.re_ohm, 0.0) + self.inductive_impedance(omega);
        let Some(res) = self.resonance else {
            return z_vc;
        };
        let Some(port) = self.bass_reflex else {
            return z_vc + res.impedance(omega);
        };
        if omega.abs() <= 1e-30 {
            return z_vc;
        }
        let Some(z_box) = port.series_impedance(omega) else {
            return z_vc;
        };
        if z_box.norm_sqr() <= 1e-60 {
            // Lossless port exactly at the tuning frequency f_B -> Z_mot = 0.
            return z_vc;
        }
        let y_res = Complex64::new(
            1.0 / res.r_es_ohm,
            omega * res.c_mes_farad - 1.0 / (omega * res.l_ces_henry),
        );
        let y_tot = y_res + Complex64::new(1.0, 0.0) / z_box;
        if y_tot.norm_sqr() <= 1e-60 {
            z_vc + Complex64::new(res.r_es_ohm, 0.0)
        } else {
            z_vc + Complex64::new(1.0, 0.0) / y_tot
        }
    }
}

/// Termination load at the output of a passive LC filter.
///
/// # Examples
/// ```
/// use filter_design_lsp::LoadModel;
///
/// let load = LoadModel::resistive(8.0)?;
/// assert_eq!(load.nominal_dc_ohm(), 8.0);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LoadModel {
    /// Constant ohmic termination resistance in $\Omega$.
    Resistive {
        /// Resistance in $\Omega$ ($> 0$).
        ohm: f64,
    },
    /// Frequency-dependent loudspeaker driver model.
    SpeakerDriver(SpeakerDriverLoad),
}

impl LoadModel {
    /// Creates a validated ohmic termination load.
    ///
    /// # Arguments
    /// * `ohm` – resistance in $\Omega$; must be finite and $> 0$.
    ///
    /// # Errors
    /// [`LspError::InvalidComponentValue`] if `ohm` is
    /// not finite or not strictly positive.
    ///
    /// # Examples
    /// ```
    /// use filter_design_lsp::LoadModel;
    ///
    /// let load = LoadModel::resistive(4.0)?;
    /// assert_eq!(load.impedance(1_000.0).re, 4.0);
    /// assert!(LoadModel::resistive(-4.0).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn resistive(ohm: f64) -> LspResult<Self> {
        validate_pos("load_ohm", ohm)?;
        Ok(Self::Resistive { ohm })
    }

    /// Complex load impedance in $\Omega$ at angular frequency $\omega$ in $\text{rad/s}$.
    ///
    /// # Arguments
    /// * `omega` – angular frequency $\omega$ in $\text{rad/s}$.
    ///
    /// # Examples
    /// ```
    /// use filter_design_lsp::{LoadModel, SpeakerDriverLoad};
    ///
    /// let r = LoadModel::resistive(8.0)?;
    /// assert_eq!(r.impedance(0.0).re, 8.0);
    ///
    /// let drv = LoadModel::SpeakerDriver(SpeakerDriverLoad::new(6.0, 1.0e-3, None)?);
    /// assert!((drv.impedance(1_000.0).im - 1.0).abs() < 1e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn impedance(&self, omega: f64) -> Complex64 {
        match self {
            Self::Resistive { ohm } => Complex64::new(*ohm, 0.0),
            Self::SpeakerDriver(driver) => driver.impedance(omega),
        }
    }

    /// DC nominal resistance of the load in $\Omega$ ($R_L$ or $R_e$, respectively).
    ///
    /// # Examples
    /// ```
    /// use filter_design_lsp::{LoadModel, SpeakerDriverLoad};
    ///
    /// assert_eq!(LoadModel::resistive(8.0)?.nominal_dc_ohm(), 8.0);
    /// let drv = LoadModel::SpeakerDriver(SpeakerDriverLoad::new(5.5, 0.4e-3, None)?);
    /// assert_eq!(drv.nominal_dc_ohm(), 5.5);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn nominal_dc_ohm(&self) -> f64 {
        match self {
            Self::Resistive { ohm } => *ohm,
            Self::SpeakerDriver(driver) => driver.re_ohm,
        }
    }
}

fn validate_pos(name: &'static str, value: f64) -> LspResult<()> {
    if !value.is_finite() || value <= 0.0 {
        return Err(LspError::InvalidComponentValue { name, value });
    }
    Ok(())
}
