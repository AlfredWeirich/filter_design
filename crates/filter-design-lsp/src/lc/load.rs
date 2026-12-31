//! Abschlussimpedanzen und elektromechanisches Lautsprecher-Schwingspulen-Ersatzschaltbild.

use core::f64::consts::{FRAC_PI_2, TAU};
use num_complex::Complex64;

use crate::error::{LspError, LspResult};

/// Hochfrequenz-Impedanzmodell der Schwingspule (reine Induktivität oder Wirbelstrom-/Semi-Induktivität).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum VoiceCoilHfModel {
    /// Verlustfreie Serieninduktivität $Z_{\text{ind}}(j\omega) = j\omega L_e$.
    Simple,
    /// Leach-Semi-Induktivitätsmodell (1992):
    /// $$Z_{\text{ind}}(j\omega) = j\omega L_e + K_e |\omega|^{n_e}\left[\cos\!\left(\frac{n_e\pi}{2}\right) + j\,\operatorname{sgn}(\omega)\sin\!\left(\frac{n_e\pi}{2}\right)\right].$$
    Leach {
        /// Semi-Induktivitätsfaktor $K_e \ge 0$ in $\Omega \cdot \text{s}^{n_e}$.
        k_e: f64,
        /// Frequenzexponent $n_e \in (0, 1]$ (typ. $0{,}55\text{..}0{,}8$).
        n_e: f64,
    },
    /// Kausales Wirbelstrom-Ersatzschaltbild ($L_e$ in Serie mit $L_2 \parallel R_2$):
    /// $$Z_{\text{ind}}(j\omega) = j\omega L_e + \frac{(\omega L_2)^2 R_2 + j\omega L_2 R_2^2}{R_2^2 + (\omega L_2)^2}.$$
    EddyLr2 {
        /// Wirbelstrom-Parallelinduktivität $L_2 > 0$ in Henry ($\text{H}$).
        l2_henry: f64,
        /// Wirbelstrom-Parallelwiderstand $R_2 > 0$ in $\Omega$.
        r2_ohm: f64,
    },
}

/// Elektrisches Äquivalent einer Bassreflex-Gehäuse-/Portresonanz ($R_{\text{ep}}$–$L_{\text{ceb}}$–$C_{\text{mep}}$)
/// parallel zum Bewegungs-Schwingkreis [`DriverResonance`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BassReflexPort {
    /// Port-/Gehäuseverlustwiderstand $R_{\text{ep}} \ge 0$ in $\Omega$.
    pub r_ep_ohm: f64,
    /// Elektrisches Äquivalent der Luftnachgiebigkeit im Gehäuse $L_{\text{ceb}} > 0$ in Henry ($\text{H}$).
    pub l_ceb_henry: f64,
    /// Elektrisches Äquivalent der schwingenden Port-Luftmasse $C_{\text{mep}} > 0$ in Farad ($\text{F}$).
    pub c_mep_farad: f64,
}

impl BassReflexPort {
    /// Erzeugt ein validiertes Bassreflex-Ersatzschaltbild.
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

    /// Berechnet das Bassreflex-Ersatzschaltbild aus dem Treiber-Resonanzkreis und den
    /// Abstimmparametern:
    /// * $L_{\text{ceb}} = L_{\text{ces}} / \alpha$ mit $\alpha = V_{as} / V_B$,
    /// * $C_{\text{mep}} = \frac{1}{\omega_B^2 L_{\text{ceb}}}$,
    /// * $R_{\text{ep}} = \frac{\omega_B L_{\text{ceb}}}{Q_p}$.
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

    /// Abstimmfrequenz $f_B = \frac{1}{2\pi\sqrt{L_{\text{ceb}} C_{\text{mep}}}}$ in $\text{Hz}$.
    pub fn tuning_frequency_hz(&self) -> f64 {
        1.0 / (TAU * (self.l_ceb_henry * self.c_mep_farad).sqrt())
    }

    fn series_impedance(&self, omega: f64) -> Option<Complex64> {
        if omega.abs() <= 1e-30 {
            return None;
        }
        Some(Complex64::new(
            self.r_ep_ohm,
            omega * self.l_ceb_henry - 1.0 / (omega * self.c_mep_farad),
        ))
    }

    /// Komplexe Parallel-Admittanz $Y_{\text{port}}(j\omega) = \frac{1}{R_{\text{ep}} + j\omega L_{\text{ceb}} + \frac{1}{j\omega C_{\text{mep}}}}$ in $\text{S}$.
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

    /// Berechnet das Ersatzschaltbild aus den Thiele-Small-Parametern:
    /// * $R_{\text{es}} = R_e \cdot \frac{Q_{ms}}{Q_{es}}$
    /// * $C_{\text{mes}} = \frac{Q_{es}}{\omega_s R_e}$
    /// * $L_{\text{ces}} = \frac{1}{\omega_s^2 C_{\text{mes}}}$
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
/// $$Z_{\text{driver}}(j\omega) = R_e + Z_{\text{ind}}(j\omega) + Z_{\text{mot}}(j\omega).$$
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpeakerDriverLoad {
    /// Gleichstromwiderstand der Schwingspule $R_e$ in $\Omega$.
    pub re_ohm: f64,
    /// Schwingspulen-Induktivität $L_e$ in Henry ($\text{H}$).
    pub le_henry: f64,
    /// Optionale mechanische Fundamentalresonanz bei $f_s$.
    pub resonance: Option<DriverResonance>,
    /// Hochfrequenz-Schwingspulenmodell (`Simple`, `Leach` oder `EddyLr2`).
    pub hf_model: VoiceCoilHfModel,
    /// Optionale Bassreflex-Gehäuse-/Portresonanz parallel zu `resonance`.
    pub bass_reflex: Option<BassReflexPort>,
}

impl SpeakerDriverLoad {
    /// Erzeugt ein validiertes Lautsprecher-Treibermodell.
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

    /// Aktiviert das Leach-Semi-Induktivitätsmodell ($L_e = 0$, $Z_{\text{ind}} = K_e (j\omega)^{n_e}$).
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

    /// Aktiviert das kausale Wirbelstrommodell ($L_e$ in Serie mit $L_2 \parallel R_2$).
    pub fn with_eddy_lr2(mut self, l2_henry: f64, r2_ohm: f64) -> LspResult<Self> {
        validate_pos("l2_henry", l2_henry)?;
        validate_pos("r2_ohm", r2_ohm)?;
        self.hf_model = VoiceCoilHfModel::EddyLr2 { l2_henry, r2_ohm };
        Ok(self)
    }

    /// Ergänzt eine Bassreflex-Gehäuse-/Portresonanz parallel zu `resonance`.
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

    /// Ergänzt eine Bassreflex-Abstimmung direkt aus Thiele-Small-Parametern (`f_B`, `α = Vas/Vb`, `Q_p`).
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

    /// Berechnet ein Start-RC-Zobel-Glied zur Kompensation des induktiven Impedanzanstiegs:
    /// * `Simple`: $R_z = R_e$, $C_z = L_e / R_e^2$,
    /// * `EddyLr2`: $L_{\text{eff}} = L_e + L_2$,
    /// * `Leach`: effektives $(R_{\text{eff}}, L_{\text{eff}})$ bei $f_{\text{ref}} = 2\,\text{kHz}$.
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

    /// Komplexe Treiberimpedanz in $\Omega$ bei Kreisfrequenz $\omega$ in $\text{rad/s}$.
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
            // Verlustfreier Port genau auf Abstimmfrequenz f_B -> Z_mot = 0.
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

/// Abschlusslast am Ausgang eines passiven LC-Filters.
#[non_exhaustive]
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
    pub fn resistive(ohm: f64) -> LspResult<Self> {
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

fn validate_pos(name: &'static str, value: f64) -> LspResult<()> {
    if !value.is_finite() || value <= 0.0 {
        return Err(LspError::InvalidComponentValue { name, value });
    }
    Ok(())
}
