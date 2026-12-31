//! Einzelne biquadratische Filtersektion (Second-Order Section / Biquad).
//!
//! Übertragungsfunktion im $z$-Bereich:
//! $$H(z) = \frac{b_0 + b_1 z^{-1} + b_2 z^{-2}}{1 + a_1 z^{-1} + a_2 z^{-2}}$$

use core::f64::consts::{PI, TAU};
use num_complex::Complex64;

use crate::error::{FilterError, FilterResult};
#[allow(unused_imports)]
use crate::prelude::*;

/// Schwellwert für die Erkennung einer Nullstelle direkt auf dem Einheitskreis
/// bei der analytischen Gruppenlaufzeit-Berechnung.
const UNIT_CIRCLE_TOL_SQ: f64 = 1e-30;

#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
struct BiquadSerde {
    b: [f64; 3],
    a: [f64; 3],
}

#[cfg(feature = "serde")]
impl From<Biquad> for BiquadSerde {
    fn from(v: Biquad) -> Self {
        Self { b: v.b, a: v.a }
    }
}

#[cfg(feature = "serde")]
impl TryFrom<BiquadSerde> for Biquad {
    type Error = FilterError;

    fn try_from(v: BiquadSerde) -> FilterResult<Self> {
        Self::new(v.b, v.a)
    }
}

/// Eine einzelne biquadratische Sektion (Second-Order Section).
///
/// Durch Konstruktion via [`Biquad::new`] ist `a[0]` garantiert gleich `1.0` und
/// sämtliche Koeffizienten sind endlich.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(try_from = "BiquadSerde", into = "BiquadSerde"))]
pub struct Biquad {
    /// Zählerkoeffizienten `[b0, b1, b2]`.
    b: [f64; 3],
    /// Nennerkoeffizienten `[1.0, a1, a2]`.
    a: [f64; 3],
}

impl Biquad {
    /// Erzeugt eine normierte Biquad-Sektion (`a[0] = 1.0`) aus `[b0, b1, b2]` und `[a0, a1, a2]`.
    ///
    /// Gibt [`FilterError::InvalidCoefficients`] zurück, falls ein Koeffizient nicht
    /// endlich ist oder `a[0] == 0.0`.
    pub fn new(b: [f64; 3], a: [f64; 3]) -> FilterResult<Self> {
        if !b.iter().chain(a.iter()).all(|c| c.is_finite()) || a[0] == 0.0 {
            return Err(FilterError::InvalidCoefficients {
                context: "Biquad::new",
            });
        }
        let inv_a0 = 1.0 / a[0];
        Ok(Self {
            b: [b[0] * inv_a0, b[1] * inv_a0, b[2] * inv_a0],
            a: [1.0, a[1] * inv_a0, a[2] * inv_a0],
        })
    }

    /// Erzeugt einen RBJ-Peaking-EQ-Biquad (parametrisches Band mit Mittenfrequenz `f0_hz`,
    /// Güte `q` und Pegel `gain_db`).
    pub fn peaking(
        f0_hz: f64,
        q: f64,
        gain_db: f64,
        sample_rate_hz: f64,
    ) -> FilterResult<Self> {
        let w0 = validate_f0_q_fs(f0_hz, q, sample_rate_hz)?;
        validate_gain_db(gain_db)?;
        let a_lin = 10.0_f64.powf(gain_db / 40.0);
        let (sw, cw) = w0.sin_cos();
        let alpha = sw / (2.0 * q);
        Self::new(
            [1.0 + alpha * a_lin, -2.0 * cw, 1.0 - alpha * a_lin],
            [1.0 + alpha / a_lin, -2.0 * cw, 1.0 - alpha / a_lin],
        )
    }

    /// Erzeugt einen RBJ-Low-Shelf-Biquad (Kuhschwanzfilter für tiefe Frequenzen).
    pub fn low_shelf(
        f0_hz: f64,
        q: f64,
        gain_db: f64,
        sample_rate_hz: f64,
    ) -> FilterResult<Self> {
        let w0 = validate_f0_q_fs(f0_hz, q, sample_rate_hz)?;
        validate_gain_db(gain_db)?;
        let a_lin = 10.0_f64.powf(gain_db / 40.0);
        let (sw, cw) = w0.sin_cos();
        let alpha = sw / (2.0 * q);
        let two_sqrt_a_alpha = 2.0 * a_lin.sqrt() * alpha;
        let ap1 = a_lin + 1.0;
        let am1 = a_lin - 1.0;
        Self::new(
            [
                a_lin * (ap1 - am1 * cw + two_sqrt_a_alpha),
                2.0 * a_lin * (am1 - ap1 * cw),
                a_lin * (ap1 - am1 * cw - two_sqrt_a_alpha),
            ],
            [
                ap1 + am1 * cw + two_sqrt_a_alpha,
                -2.0 * (am1 + ap1 * cw),
                ap1 + am1 * cw - two_sqrt_a_alpha,
            ],
        )
    }

    /// Erzeugt einen RBJ-High-Shelf-Biquad (Kuhschwanzfilter für hohe Frequenzen).
    pub fn high_shelf(
        f0_hz: f64,
        q: f64,
        gain_db: f64,
        sample_rate_hz: f64,
    ) -> FilterResult<Self> {
        let w0 = validate_f0_q_fs(f0_hz, q, sample_rate_hz)?;
        validate_gain_db(gain_db)?;
        let a_lin = 10.0_f64.powf(gain_db / 40.0);
        let (sw, cw) = w0.sin_cos();
        let alpha = sw / (2.0 * q);
        let two_sqrt_a_alpha = 2.0 * a_lin.sqrt() * alpha;
        let ap1 = a_lin + 1.0;
        let am1 = a_lin - 1.0;
        Self::new(
            [
                a_lin * (ap1 + am1 * cw + two_sqrt_a_alpha),
                -2.0 * a_lin * (am1 + ap1 * cw),
                a_lin * (ap1 + am1 * cw - two_sqrt_a_alpha),
            ],
            [
                ap1 - am1 * cw + two_sqrt_a_alpha,
                2.0 * (am1 - ap1 * cw),
                ap1 - am1 * cw - two_sqrt_a_alpha,
            ],
        )
    }

    /// Erzeugt einen RBJ-Allpass-Biquad 2. Ordnung mit einstellbarer Mittenfrequenz und Güte.
    pub fn allpass(f0_hz: f64, q: f64, sample_rate_hz: f64) -> FilterResult<Self> {
        let w0 = validate_f0_q_fs(f0_hz, q, sample_rate_hz)?;
        let (sw, cw) = w0.sin_cos();
        let alpha = sw / (2.0 * q);
        Self::new(
            [1.0 - alpha, -2.0 * cw, 1.0 + alpha],
            [1.0 + alpha, -2.0 * cw, 1.0 - alpha],
        )
    }

    /// Erzeugt einen RBJ-Tiefpass-Biquad 2. Ordnung mit frei wählbarer Güte `q`.
    pub fn lowpass_q(f0_hz: f64, q: f64, sample_rate_hz: f64) -> FilterResult<Self> {
        let w0 = validate_f0_q_fs(f0_hz, q, sample_rate_hz)?;
        let (sw, cw) = w0.sin_cos();
        let alpha = sw / (2.0 * q);
        Self::new(
            [0.5 * (1.0 - cw), 1.0 - cw, 0.5 * (1.0 - cw)],
            [1.0 + alpha, -2.0 * cw, 1.0 - alpha],
        )
    }

    /// Erzeugt einen RBJ-Hochpass-Biquad 2. Ordnung mit frei wählbarer Güte `q`.
    pub fn highpass_q(f0_hz: f64, q: f64, sample_rate_hz: f64) -> FilterResult<Self> {
        let w0 = validate_f0_q_fs(f0_hz, q, sample_rate_hz)?;
        let (sw, cw) = w0.sin_cos();
        let alpha = sw / (2.0 * q);
        Self::new(
            [0.5 * (1.0 + cw), -(1.0 + cw), 0.5 * (1.0 + cw)],
            [1.0 + alpha, -2.0 * cw, 1.0 - alpha],
        )
    }

    /// Erzeugt einen RBJ-Bandpass-Biquad mit konstanter Flankenhöhe (Peak-Verstärkung = `q`).
    pub fn bandpass_skirt(f0_hz: f64, q: f64, sample_rate_hz: f64) -> FilterResult<Self> {
        let w0 = validate_f0_q_fs(f0_hz, q, sample_rate_hz)?;
        let (sw, cw) = w0.sin_cos();
        let alpha = sw / (2.0 * q);
        Self::new(
            [0.5 * sw, 0.0, -0.5 * sw],
            [1.0 + alpha, -2.0 * cw, 1.0 - alpha],
        )
    }

    /// Erzeugt einen RBJ-Bandpass-Biquad mit konstanter `0 dB`-Mittenverstärkung.
    pub fn bandpass_peak(f0_hz: f64, q: f64, sample_rate_hz: f64) -> FilterResult<Self> {
        let w0 = validate_f0_q_fs(f0_hz, q, sample_rate_hz)?;
        let (sw, cw) = w0.sin_cos();
        let alpha = sw / (2.0 * q);
        Self::new([alpha, 0.0, -alpha], [1.0 + alpha, -2.0 * cw, 1.0 - alpha])
    }

    /// Erzeugt ein digitales Notch-Filter 2. Ordnung nach Orfanidis (`scipy.signal.iirnotch`).
    pub fn notch(f0_hz: f64, q: f64, sample_rate_hz: f64) -> FilterResult<Self> {
        let (g, cw) = notch_peak_params(f0_hz, q, sample_rate_hz)?;
        Self::new([g, -2.0 * g * cw, g], [1.0, -2.0 * g * cw, 2.0 * g - 1.0])
    }

    /// Erzeugt ein digitales Resonator-/Peak-Filter 2. Ordnung nach Orfanidis (`scipy.signal.iirpeak`).
    pub fn peak(f0_hz: f64, q: f64, sample_rate_hz: f64) -> FilterResult<Self> {
        let (g, cw) = notch_peak_params(f0_hz, q, sample_rate_hz)?;
        Self::new(
            [1.0 - g, 0.0, -(1.0 - g)],
            [1.0, -2.0 * g * cw, 2.0 * g - 1.0],
        )
    }

    /// Zählerkoeffizienten `[b0, b1, b2]`.
    #[inline]
    pub fn b(&self) -> [f64; 3] {
        self.b
    }

    /// Normierte Nennerkoeffizienten `[1.0, a1, a2]`.
    #[inline]
    pub fn a(&self) -> [f64; 3] {
        self.a
    }

    /// Gibt beide Koeffizienten-Tripel `(b, a)` zurück.
    #[inline]
    pub fn coeffs(&self) -> ([f64; 3], [f64; 3]) {
        (self.b, self.a)
    }

    /// Skaliert alle Zählerkoeffizienten dieser Sektion mit `factor`.
    #[inline]
    pub(crate) fn scale_b(&mut self, factor: f64) {
        for coeff in &mut self.b {
            *coeff *= factor;
        }
    }

    /// Prüft die Stabilität über das Jury-/Schur-Cohn-Kriterium für $a_0 + a_1 z^{-1} + a_2 z^{-2}$:
    /// $$|a_2 / a_0| < 1 \quad \land \quad |a_1 / a_0| < 1 + a_2 / a_0.$$
    #[inline]
    pub fn is_stable(&self) -> bool {
        let a0 = self.a[0];
        if !a0.is_finite() || a0 == 0.0 || !self.a[1].is_finite() || !self.a[2].is_finite() {
            return false;
        }
        let a1 = self.a[1] / a0;
        let a2 = self.a[2] / a0;
        a2.abs() < 1.0 && a1.abs() < 1.0 + a2
    }

    /// Berechnet den komplexen Frequenzgang $H(e^{j\omega})$ bei normierter
    /// Kreisfrequenz $\omega = 2\pi f / f_s$ ($\text{rad/Sample}$).
    pub fn freq_response(&self, omega: f64) -> Complex64 {
        let (s1, c1) = omega.sin_cos();
        let (s2, c2) = (2.0 * omega).sin_cos();

        let num = Complex64::new(
            self.b[0] + self.b[1] * c1 + self.b[2] * c2,
            -(self.b[1] * s1 + self.b[2] * s2),
        );
        let den = Complex64::new(
            self.a[0] + self.a[1] * c1 + self.a[2] * c2,
            -(self.a[1] * s1 + self.a[2] * s2),
        );
        num / den
    }

    /// Berechnet die analytische Gruppenlaufzeit $\tau_g(\omega)$ in Samples.
    ///
    /// Bei einem exakten Treffer einer oder zweier Nullstellen auf dem Einheitskreis
    /// wird der exakte analytische Grenzwert mittels Vieta-Faktorisierung bestimmt
    /// (z. B. `0.5` für eine einzelne, `1.0` für eine doppelte Nullstelle, `1.5` für
    /// verzögerte Nullstelle $z^{-1}(1 \pm z^{-1})$ sowie $0{,}5 + \operatorname{Re}\{-q_2 / (z - q_2)\}$
    /// bei gemischter Nullstellenlage).
    pub fn group_delay_samples(&self, omega: f64) -> f64 {
        let (s1, c1) = omega.sin_cos();
        let (s2, c2) = (2.0 * omega).sin_cos();
        let z = Complex64::new(c1, s1);
        let z_conj = Complex64::new(c1, -s1);

        let poly_delay = |c: &[f64; 3]| -> f64 {
            let val = Complex64::new(c[0] + c[1] * c1 + c[2] * c2, -(c[1] * s1 + c[2] * s2));
            if val.norm_sqr() <= UNIT_CIRCLE_TOL_SQ {
                if c[0] == 0.0 && c[1] == 0.0 && c[2] == 0.0 {
                    0.0
                } else if c[0].abs() <= 1e-15 * c[1].abs().max(c[2].abs()) {
                    1.5
                } else if c[2].abs() <= 1e-15 * c[0].abs() {
                    0.5
                } else {
                    let q2 = z_conj * (c[2] / c[0]);
                    let diff = z - q2;
                    if diff.norm_sqr() <= UNIT_CIRCLE_TOL_SQ {
                        1.0
                    } else {
                        0.5 + (-q2 / diff).re
                    }
                }
            } else {
                let der =
                    Complex64::new(c[1] * c1 + 2.0 * c[2] * c2, -(c[1] * s1 + 2.0 * c[2] * s2));
                (der / val).re
            }
        };

        poly_delay(&self.b) - poly_delay(&self.a)
    }

    /// Berechnet die Gleichstromverstärkung $H(e^{j0}) = \frac{b_0 + b_1 + b_2}{a_0 + a_1 + a_2}$.
    ///
    /// Liefert `0.0`, falls der Nenner bei DC verschwindet ($z = 1$-Pol, z. B. Integrator)
    /// und der Zähler ebenfalls verschwindet, bzw. `±∞` bei echtem DC-Pol.
    #[inline]
    pub fn dc_gain(&self) -> f64 {
        let num = self.b[0] + self.b[1] + self.b[2];
        let den = self.a[0] + self.a[1] + self.a[2];
        if den.abs() <= 1e-15 * self.a[0].abs().max(1.0) {
            if num.abs() <= 1e-15 {
                0.0
            } else {
                num.signum() * f64::INFINITY
            }
        } else {
            num / den
        }
    }

    /// Berechnet die normierten Gleichgewichts-Anfangszustände `[z1, z2]` für
    /// *Direct Form II Transposed* bei konstantem Eingang $x \equiv 1{,}0$.
    ///
    /// $$z_1 = \frac{(b_1 + b_2) - (a_1 + a_2) b_0}{1 + a_1 + a_2}, \quad z_2 = b_2 - a_2 (b_0 + z_1)$$
    ///
    /// Besitzt die Sektion einen Pol auf oder extrem nahe bei $z = 1$ ($a_0 + a_1 + a_2 \approx 0$),
    /// existiert kein endlicher Gleichstrom-Ruhezustand und es wird `[0.0, 0.0]` zurückgegeben.
    pub fn steady_state_zi(&self) -> [f64; 2] {
        let a0 = self.a[0];
        if !a0.is_finite() || a0 == 0.0 {
            return [0.0, 0.0];
        }
        let b0 = self.b[0] / a0;
        let b1 = self.b[1] / a0;
        let b2 = self.b[2] / a0;
        let a1 = self.a[1] / a0;
        let a2 = self.a[2] / a0;

        let denom = 1.0 + a1 + a2;
        if !denom.is_finite() || denom.abs() <= 1e-15 {
            return [0.0, 0.0];
        }
        let z1 = ((b1 + b2) - (a1 + a2) * b0) / denom;
        let z2 = b2 - a2 * (b0 + z1);
        if z1.is_finite() && z2.is_finite() {
            [z1, z2]
        } else {
            [0.0, 0.0]
        }
    }
}

/// Erzeugt ein digitales Notch-Filter 2. Ordnung (`scipy.signal.iirnotch`).
pub fn iirnotch(f0_hz: f64, q: f64, sample_rate_hz: f64) -> FilterResult<Biquad> {
    Biquad::notch(f0_hz, q, sample_rate_hz)
}

/// Erzeugt ein digitales Peak-Resonatorfilter 2. Ordnung (`scipy.signal.iirpeak`).
pub fn iirpeak(f0_hz: f64, q: f64, sample_rate_hz: f64) -> FilterResult<Biquad> {
    Biquad::peak(f0_hz, q, sample_rate_hz)
}

fn validate_f0_q_fs(f0_hz: f64, q: f64, sample_rate_hz: f64) -> FilterResult<f64> {
    if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
        return Err(FilterError::InvalidSampleRate(sample_rate_hz));
    }
    let nyquist_hz = 0.5 * sample_rate_hz;
    if !f0_hz.is_finite() || f0_hz <= 0.0 || f0_hz >= nyquist_hz {
        return Err(FilterError::InvalidCutoff {
            cutoff_hz: f0_hz,
            nyquist_hz,
        });
    }
    if !q.is_finite() || q <= 0.0 {
        return Err(FilterError::InvalidQualityFactor(q));
    }
    Ok(TAU * f0_hz / sample_rate_hz)
}

fn validate_gain_db(gain_db: f64) -> FilterResult<()> {
    if !gain_db.is_finite() {
        return Err(FilterError::InvalidParameter {
            name: "gain_db",
            value: gain_db,
            reason: "muss endlich sein",
        });
    }
    Ok(())
}

fn notch_peak_params(f0_hz: f64, q: f64, sample_rate_hz: f64) -> FilterResult<(f64, f64)> {
    let w0 = validate_f0_q_fs(f0_hz, q, sample_rate_hz)?;
    let half_bw = 0.5 * w0 / q;
    if half_bw >= 0.5 * PI {
        return Err(FilterError::InvalidQualityFactor(q));
    }
    let beta = half_bw.tan();
    let g = 1.0 / (1.0 + beta);
    Ok((g, w0.cos()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    #[test]
    fn scipy_golden_iirnotch_and_iirpeak_complementarity_and_bandwidth() {
        let fs = 200.0;
        let f0 = 60.0;
        let q = 30.0;
        let notch = iirnotch(f0, q, fs).unwrap();
        let peak = iirpeak(f0, q, fs).unwrap();
        assert!(notch.is_stable() && peak.is_stable());

        let (nb, na) = notch.coeffs();
        let exp_b = [0.9695312529087462, 0.5992032674528749, 0.9695312529087462];
        let exp_a = [1.0, 0.5992032674528749, 0.9390625058174924];
        for i in 0..3 {
            assert_abs_diff_eq!(nb[i], exp_b[i], epsilon = 1e-14);
            assert_abs_diff_eq!(na[i], exp_a[i], epsilon = 1e-14);
        }

        // Komplementarität: H_notch(e^jw) + H_peak(e^jw) == 1.
        for k in 0..=40 {
            let w = PI * (k as f64) / 40.0;
            let sum = notch.freq_response(w) + peak.freq_response(w);
            assert!((sum - Complex64::new(1.0, 0.0)).norm() < 1e-13);
        }

        // Exakte -3.0103 dB Bandbreite: df = f0 / Q.
        let half_bw = 0.5 * f0 / q;
        let f_lo = f0 - half_bw;
        let f_hi = f0 + half_bw;
        let mag_lo = notch.freq_response(TAU * f_lo / fs).norm();
        let mag_hi = notch.freq_response(TAU * f_hi / fs).norm();
        assert_abs_diff_eq!(mag_lo, core::f64::consts::FRAC_1_SQRT_2, epsilon = 2.5e-3);
        assert_abs_diff_eq!(mag_hi, core::f64::consts::FRAC_1_SQRT_2, epsilon = 2.5e-3);
        assert_abs_diff_eq!(
            0.5 * (mag_lo + mag_hi),
            core::f64::consts::FRAC_1_SQRT_2,
            epsilon = 1e-4
        );
    }

    #[test]
    fn rbj_cookbook_constructors_satisfy_frequency_invariants() {
        let fs = 48_000.0;
        let f0 = 1_000.0;
        let q = 1.4;
        let gain_db = 6.0;
        let w0 = TAU * f0 / fs;

        let pk = Biquad::peaking(f0, q, gain_db, fs).unwrap();
        assert!(pk.is_stable());
        assert_abs_diff_eq!(pk.freq_response(0.0).norm(), 1.0, epsilon = 1e-12);
        assert_abs_diff_eq!(pk.freq_response(PI).norm(), 1.0, epsilon = 1e-12);
        assert_abs_diff_eq!(20.0 * pk.freq_response(w0).norm().log10(), gain_db, epsilon = 1e-10);

        let ls = Biquad::low_shelf(f0, 0.707, gain_db, fs).unwrap();
        assert!(ls.is_stable());
        assert_abs_diff_eq!(20.0 * ls.freq_response(0.0).norm().log10(), gain_db, epsilon = 1e-10);
        assert_abs_diff_eq!(ls.freq_response(PI).norm(), 1.0, epsilon = 1e-10);

        let hs = Biquad::high_shelf(f0, 0.707, -gain_db, fs).unwrap();
        assert!(hs.is_stable());
        assert_abs_diff_eq!(hs.freq_response(0.0).norm(), 1.0, epsilon = 1e-10);
        assert_abs_diff_eq!(20.0 * hs.freq_response(PI).norm().log10(), -gain_db, epsilon = 1e-10);

        let ap = Biquad::allpass(f0, q, fs).unwrap();
        assert!(ap.is_stable());
        for k in 0..=20 {
            let w = PI * (k as f64) / 20.0;
            assert_abs_diff_eq!(ap.freq_response(w).norm(), 1.0, epsilon = 1e-12);
        }

        let lp = Biquad::lowpass_q(f0, core::f64::consts::FRAC_1_SQRT_2, fs).unwrap();
        assert!(lp.is_stable());
        assert_abs_diff_eq!(lp.freq_response(0.0).norm(), 1.0, epsilon = 1e-12);
        assert_abs_diff_eq!(lp.freq_response(PI).norm(), 0.0, epsilon = 1e-12);
        assert_abs_diff_eq!(lp.freq_response(w0).norm(), core::f64::consts::FRAC_1_SQRT_2, epsilon = 1e-3);

        let hp = Biquad::highpass_q(f0, core::f64::consts::FRAC_1_SQRT_2, fs).unwrap();
        assert!(hp.is_stable());
        assert_abs_diff_eq!(hp.freq_response(0.0).norm(), 0.0, epsilon = 1e-12);
        assert_abs_diff_eq!(hp.freq_response(PI).norm(), 1.0, epsilon = 1e-12);

        let bp_skirt = Biquad::bandpass_skirt(f0, 2.5, fs).unwrap();
        assert!(bp_skirt.is_stable());
        assert_abs_diff_eq!(bp_skirt.freq_response(w0).norm(), 2.5, epsilon = 1e-12);
        assert_abs_diff_eq!(bp_skirt.freq_response(0.0).norm(), 0.0, epsilon = 1e-12);

        let bp_peak = Biquad::bandpass_peak(f0, 2.5, fs).unwrap();
        assert!(bp_peak.is_stable());
        assert_abs_diff_eq!(bp_peak.freq_response(w0).norm(), 1.0, epsilon = 1e-12);
        assert_abs_diff_eq!(bp_peak.freq_response(PI).norm(), 0.0, epsilon = 1e-12);

        assert!(Biquad::peaking(0.0, q, gain_db, fs).is_err());
        assert!(Biquad::peaking(f0, -1.0, gain_db, fs).is_err());
        assert!(Biquad::peaking(f0, q, f64::NAN, fs).is_err());
    }
}
