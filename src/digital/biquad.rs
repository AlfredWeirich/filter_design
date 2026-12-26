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

    /// Prüft die Stabilität über das Jury-/Schur-Cohn-Kriterium für $1 + a_1 z^{-1} + a_2 z^{-2}$:
    /// $$|a_2| < 1 \quad \land \quad |a_1| < 1 + a_2.$$
    #[inline]
    pub fn is_stable(&self) -> bool {
        self.a[2].abs() < 1.0 && self.a[1].abs() < 1.0 + self.a[2]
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
            1.0 + self.a[1] * c1 + self.a[2] * c2,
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
                if c[2].abs() <= 1e-15 { 0.5 } else { 1.0 }
            } else {
                let der =
                    Complex64::new(c[1] * c1 + 2.0 * c[2] * c2, -(c[1] * s1 + 2.0 * c[2] * s2));
                (der / val).re
            }
        };

        poly_delay(&self.b) - poly_delay(&self.a)
    }

    /// Berechnet die Gleichstromverstärkung $H(e^{j0}) = \frac{b_0 + b_1 + b_2}{1 + a_1 + a_2}$.
    #[inline]
    pub fn dc_gain(&self) -> f64 {
        (self.b[0] + self.b[1] + self.b[2]) / (1.0 + self.a[1] + self.a[2])
    }

    /// Berechnet die normierten Gleichgewichts-Anfangszustände `[z1, z2]` für
    /// *Direct Form II Transposed* bei konstantem Eingang $x \equiv 1{,}0$.
    ///
    /// $$z_1 = \frac{(b_1 + b_2) - (a_1 + a_2) b_0}{1 + a_1 + a_2}, \quad z_2 = b_2 - a_2 (b_0 + z_1)$$
    pub fn steady_state_zi(&self) -> [f64; 2] {
        let denom = 1.0 + self.a[1] + self.a[2];
        let z1 = ((self.b[1] + self.b[2]) - (self.a[1] + self.a[2]) * self.b[0]) / denom;
        let z2 = self.b[2] - self.a[2] * (self.b[0] + z1);
        [z1, z2]
    }
}
