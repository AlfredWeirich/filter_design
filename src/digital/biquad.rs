//! Einzelne biquadratische Filtersektion (Second-Order Section / Biquad).
//!
//! Übertragungsfunktion im $z$-Bereich:
//! $$H(z) = \frac{b_0 + b_1 z^{-1} + b_2 z^{-2}}{1 + a_1 z^{-1} + a_2 z^{-2}}$$

use num_complex::Complex64;

use crate::error::{FilterError, FilterResult};

/// Schwellwert für die Erkennung einer Nullstelle direkt auf dem Einheitskreis
/// bei der analytischen Gruppenlaufzeit-Berechnung.
const UNIT_CIRCLE_TOL_SQ: f64 = 1e-30;

/// Eine einzelne biquadratische Sektion (Second-Order Section).
///
/// Per Konvention ist `a[0]` immer auf `1.0` normiert.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Biquad {
    /// Zählerkoeffizienten `[b0, b1, b2]`.
    pub b: [f64; 3],
    /// Nennerkoeffizienten `[1.0, a1, a2]`.
    pub a: [f64; 3],
}

impl Biquad {
    /// Erzeugt eine normierte Biquad-Sektion (`a[0] = 1.0`) aus `[b0, b1, b2]` und `[a0, a1, a2]`.
    ///
    /// Gibt [`FilterError::InvalidComponentValue`] zurück, falls ein Koeffizient nicht
    /// endlich ist oder `a[0] == 0.0`.
    pub fn new(b: [f64; 3], a: [f64; 3]) -> FilterResult<Self> {
        if !b.iter().chain(a.iter()).all(|c| c.is_finite()) || a[0] == 0.0 {
            return Err(FilterError::InvalidComponentValue {
                name: "Biquad-Koeffizienten",
                value: a[0],
            });
        }
        let inv_a0 = 1.0 / a[0];
        Ok(Self {
            b: [b[0] * inv_a0, b[1] * inv_a0, b[2] * inv_a0],
            a: [1.0, a[1] * inv_a0, a[2] * inv_a0],
        })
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
    /// Bei einem exakten Treffer einer Nullstelle auf dem Einheitskreis
    /// wird der analytische Grenzwert (`0.5` bei Ordnung 1, `1.0` bei Ordnung 2) zurückgegeben.
    pub fn group_delay_samples(&self, omega: f64) -> f64 {
        let (s1, c1) = omega.sin_cos();
        let (s2, c2) = (2.0 * omega).sin_cos();

        let poly_delay = |c: &[f64; 3]| -> f64 {
            let val = Complex64::new(c[0] + c[1] * c1 + c[2] * c2, -(c[1] * s1 + c[2] * s2));
            if val.norm_sqr() <= UNIT_CIRCLE_TOL_SQ {
                if c[2].abs() <= 1e-15 * c[0].abs().max(1.0) {
                    0.5
                } else {
                    1.0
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
