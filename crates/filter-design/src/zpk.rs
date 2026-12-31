//! Nullstellen-Polstellen-Verstärkungs-Darstellungen (`ZPK`) im $s$- und $z$-Bereich
//! sowie Hilfsfunktionen zum Phasen-Unwrapping.
//!
//! Sowohl analoge Übertragungsfunktionen
//! $$H(s) = K \frac{\prod_i (s - z_i)}{\prod_k (s - p_k)}$$
//! als auch digitale Übertragungsfunktionen
//! $$H(z) = K \frac{\prod_i (z - z_i)}{\prod_k (z - p_k)}$$
//! werden numerisch robust mit verschachtelter Produkt-/Divisionsauswertung berechnet.

use core::f64::consts::{PI, TAU};
use num_complex::Complex64;

use crate::error::{FilterError, FilterResult};
#[allow(unused_imports)]
use crate::prelude::*;

/// Schwellwert für die Erkennung eines direkten Treffers einer Nullstelle auf dem Einheitskreis.
const UNIT_CIRCLE_ZERO_TOL_SQ: f64 = 1e-30;

#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
struct ZpkSerde {
    zeros: Vec<Complex64>,
    poles: Vec<Complex64>,
    gain: f64,
}

#[cfg(feature = "serde")]
impl From<AnalogZpk> for ZpkSerde {
    fn from(v: AnalogZpk) -> Self {
        Self {
            zeros: v.zeros,
            poles: v.poles,
            gain: v.gain,
        }
    }
}

#[cfg(feature = "serde")]
impl TryFrom<ZpkSerde> for AnalogZpk {
    type Error = FilterError;

    fn try_from(v: ZpkSerde) -> FilterResult<Self> {
        Self::new(v.zeros, v.poles, v.gain)
    }
}

#[cfg(feature = "serde")]
impl From<DigitalZpk> for ZpkSerde {
    fn from(v: DigitalZpk) -> Self {
        Self {
            zeros: v.zeros,
            poles: v.poles,
            gain: v.gain,
        }
    }
}

#[cfg(feature = "serde")]
impl TryFrom<ZpkSerde> for DigitalZpk {
    type Error = FilterError;

    fn try_from(v: ZpkSerde) -> FilterResult<Self> {
        Self::new(v.zeros, v.poles, v.gain)
    }
}

/// Analoge Übertragungsfunktion in ZPK-Form (Zeros, Poles, Gain) im $s$-Bereich.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(try_from = "ZpkSerde", into = "ZpkSerde"))]
pub struct AnalogZpk {
    /// Komplexe Nullstellen $z_i$ im $s$-Bereich (Einheit: $\text{rad/s}$).
    zeros: Vec<Complex64>,
    /// Komplexe Polstellen $p_k$ im $s$-Bereich (Einheit: $\text{rad/s}$).
    poles: Vec<Complex64>,
    /// Reeller Verstärkungsfaktor $K$.
    gain: f64,
}

impl AnalogZpk {
    /// Erzeugt eine validierte analoge ZPK-Übertragungsfunktion.
    ///
    /// Prüft Endlichkeit von `gain`, Nullstellen und Polen sowie Kausalität
    /// (`zeros.len() <= poles.len()`).
    pub fn new(zeros: Vec<Complex64>, poles: Vec<Complex64>, gain: f64) -> FilterResult<Self> {
        validate_zpk(&zeros, &poles, gain)?;
        Ok(Self { zeros, poles, gain })
    }

    /// Schreibgeschützte Sicht auf die Nullstellen $z_i$ im $s$-Bereich ($\text{rad/s}$).
    #[inline]
    pub fn zeros(&self) -> &[Complex64] {
        &self.zeros
    }

    /// Schreibgeschützte Sicht auf die Polstellen $p_k$ im $s$-Bereich ($\text{rad/s}$).
    #[inline]
    pub fn poles(&self) -> &[Complex64] {
        &self.poles
    }

    /// Reeller Verstärkungsfaktor $K$.
    #[inline]
    pub fn gain(&self) -> f64 {
        self.gain
    }

    /// Zerlegt die Übertragungsfunktion in `(zeros, poles, gain)`.
    #[inline]
    pub fn into_parts(self) -> (Vec<Complex64>, Vec<Complex64>, f64) {
        (self.zeros, self.poles, self.gain)
    }

    /// Gibt `true` zurück, wenn alle Pole strikt in der linken $s$-Halbebene ($\operatorname{Re}(p_k) < 0$) liegen.
    pub fn is_stable(&self) -> bool {
        self.poles.iter().all(|p| p.re < 0.0)
    }

    /// Wertet die Übertragungsfunktion $H(s)$ mit verschachtelter Produkt-/Divisionsreihenfolge aus.
    pub fn eval_s(&self, s: Complex64) -> Complex64 {
        eval_zpk_ratio(s, &self.zeros, &self.poles, self.gain)
    }

    /// Komplexer Frequenzgang $H(j\omega)$ bei Kreisfrequenz $\omega$ in $\text{rad/s}$.
    pub fn freq_response_omega(&self, omega: f64) -> Complex64 {
        self.eval_s(Complex64::new(0.0, omega))
    }

    /// Komplexer Frequenzgang $H(j 2\pi f)$ bei Frequenz $f$ in $\text{Hz}$.
    pub fn freq_response_hz(&self, freq_hz: f64) -> Complex64 {
        self.freq_response_omega(TAU * freq_hz)
    }

    /// Linearer Betragsfrequenzgang $|H(j\omega)|$.
    pub fn magnitude_omega(&self, omega: f64) -> f64 {
        self.freq_response_omega(omega).norm()
    }

    /// Linearer Betragsfrequenzgang $|H(j 2\pi f)|$.
    pub fn magnitude_hz(&self, freq_hz: f64) -> f64 {
        self.freq_response_hz(freq_hz).norm()
    }

    /// Logarithmischer Betragsfrequenzgang $20\log_{10}|H(j\omega)|$ in $\text{dB}$.
    pub fn magnitude_db_omega(&self, omega: f64) -> f64 {
        mag_to_db(self.magnitude_omega(omega))
    }

    /// Logarithmischer Betragsfrequenzgang $20\log_{10}|H(j 2\pi f)|$ in $\text{dB}$.
    pub fn magnitude_db_hz(&self, freq_hz: f64) -> f64 {
        mag_to_db(self.magnitude_hz(freq_hz))
    }

    /// Phasengang $\arg H(j\omega)$ in Radiant im Hauptwert $(-\pi, \pi]$.
    pub fn phase_rad_omega(&self, omega: f64) -> f64 {
        self.freq_response_omega(omega).arg()
    }

    /// Phasengang $\arg H(j 2\pi f)$ in Grad im Hauptwert $(-180^\circ, 180^\circ]$.
    pub fn phase_deg_hz(&self, freq_hz: f64) -> f64 {
        self.freq_response_hz(freq_hz).arg().to_degrees()
    }

    /// Analytische Gruppenlaufzeit $\tau_g(\omega) = -\frac{d\varphi}{d\omega}$ in Sekunden.
    ///
    /// $$\tau_g(\omega) = \sum_{p \in \text{Poles}} \frac{-\operatorname{Re}(p)}{(\operatorname{Re}(p))^2 + (\omega - \operatorname{Im}(p))^2} - \sum_{z \in \text{Zeros}} \frac{-\operatorname{Re}(z)}{(\operatorname{Re}(z))^2 + (\omega - \operatorname{Im}(z))^2}$$
    pub fn group_delay_omega(&self, omega: f64) -> f64 {
        let mut delay = 0.0;
        for p in &self.poles {
            let d_im = omega - p.im;
            let denom = p.re * p.re + d_im * d_im;
            if denom > 0.0 {
                delay += -p.re / denom;
            }
        }
        for z in &self.zeros {
            let d_im = omega - z.im;
            let denom = z.re * z.re + d_im * d_im;
            if denom > 0.0 {
                delay -= -z.re / denom;
            }
        }
        delay
    }

    /// Analytische Gruppenlaufzeit $\tau_g(2\pi f)$ in Sekunden bei Frequenz $f$ in $\text{Hz}$.
    pub fn group_delay_hz(&self, freq_hz: f64) -> f64 {
        self.group_delay_omega(TAU * freq_hz)
    }

    /// Wertet den komplexen Frequenzgang $H(j\omega)$ an einem Vektor von Kreisfrequenzen ($\text{rad/s}$) aus.
    pub fn freqs_omega(&self, omegas_rad_s: &[f64]) -> Vec<Complex64> {
        omegas_rad_s
            .iter()
            .map(|&w| self.freq_response_omega(w))
            .collect()
    }

    /// Wertet den komplexen Frequenzgang $H(j 2\pi f)$ an einem Vektor von Frequenzen ($\text{Hz}$) aus.
    pub fn freqs_hz(&self, freqs_hz: &[f64]) -> Vec<Complex64> {
        freqs_hz.iter().map(|&f| self.freq_response_hz(f)).collect()
    }

    /// Wandelt diese Übertragungsfunktion in die Polynomform [`crate::tf::AnalogTf`] um (`zpk2tf`).
    pub fn to_tf(&self) -> FilterResult<crate::tf::AnalogTf> {
        crate::tf::AnalogTf::from_zpk(self)
    }

    /// Kontinuierliche Impulsantwort $h(t)$ auf einem automatischen Zeitraster.
    pub fn impulse_response(&self, num_points: usize) -> FilterResult<(Vec<f64>, Vec<f64>)> {
        let times = crate::lti::default_time_grid(&self.poles, num_points);
        let values = crate::lti::analog_impulse_response_at(self, &times)?;
        Ok((times, values))
    }

    /// Kontinuierliche Impulsantwort $h(t)$ an den Zeitpunkten `times_s`.
    pub fn impulse_response_at(&self, times_s: &[f64]) -> FilterResult<Vec<f64>> {
        crate::lti::analog_impulse_response_at(self, times_s)
    }

    /// Kontinuierliche Einheitssprungantwort $s(t)$ auf einem automatischen Zeitraster.
    pub fn step_response(&self, num_points: usize) -> FilterResult<(Vec<f64>, Vec<f64>)> {
        let times = crate::lti::default_time_grid(&self.poles, num_points);
        let values = crate::lti::analog_step_response_at(self, &times)?;
        Ok((times, values))
    }

    /// Kontinuierliche Einheitssprungantwort $s(t)$ an den Zeitpunkten `times_s`.
    pub fn step_response_at(&self, times_s: &[f64]) -> FilterResult<Vec<f64>> {
        crate::lti::analog_step_response_at(self, times_s)
    }
}

/// Digitale Übertragungsfunktion in ZPK-Form (Zeros, Poles, Gain) im $z$-Bereich.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(try_from = "ZpkSerde", into = "ZpkSerde"))]
pub struct DigitalZpk {
    /// Komplexe Nullstellen $z_i$ in der $z$-Ebene.
    zeros: Vec<Complex64>,
    /// Komplexe Polstellen $p_k$ in der $z$-Ebene.
    poles: Vec<Complex64>,
    /// Reeller Verstärkungsfaktor $K$.
    gain: f64,
}

impl DigitalZpk {
    /// Erzeugt eine validierte digitale ZPK-Übertragungsfunktion.
    ///
    /// Prüft Endlichkeit von `gain`, Nullstellen und Polen sowie Kausalität
    /// (`zeros.len() <= poles.len()`).
    pub fn new(zeros: Vec<Complex64>, poles: Vec<Complex64>, gain: f64) -> FilterResult<Self> {
        validate_zpk(&zeros, &poles, gain)?;
        Ok(Self { zeros, poles, gain })
    }

    /// Schreibgeschützte Sicht auf die Nullstellen $z_i$ in der $z$-Ebene.
    #[inline]
    pub fn zeros(&self) -> &[Complex64] {
        &self.zeros
    }

    /// Schreibgeschützte Sicht auf die Polstellen $p_k$ in der $z$-Ebene.
    #[inline]
    pub fn poles(&self) -> &[Complex64] {
        &self.poles
    }

    /// Reeller Verstärkungsfaktor $K$.
    #[inline]
    pub fn gain(&self) -> f64 {
        self.gain
    }

    /// Zerlegt die Übertragungsfunktion in `(zeros, poles, gain)`.
    #[inline]
    pub fn into_parts(self) -> (Vec<Complex64>, Vec<Complex64>, f64) {
        (self.zeros, self.poles, self.gain)
    }

    /// Gibt `true` zurück, wenn alle Pole strikt innerhalb des Einheitskreises ($|p_k| < 1$) liegen.
    pub fn is_stable(&self) -> bool {
        self.poles.iter().all(|p| p.norm_sqr() < 1.0)
    }

    /// Wertet die Übertragungsfunktion $H(z)$ mit verschachtelter Produkt-/Divisionsreihenfolge aus.
    pub fn eval_z(&self, z: Complex64) -> Complex64 {
        eval_zpk_ratio(z, &self.zeros, &self.poles, self.gain)
    }

    /// Komplexer Frequenzgang $H(e^{j\omega})$ bei normierter Kreisfrequenz $\omega$ in $\text{rad/Sample}$.
    pub fn freq_response(&self, omega: f64) -> Complex64 {
        let (sin_w, cos_w) = omega.sin_cos();
        self.eval_z(Complex64::new(cos_w, sin_w))
    }

    /// Komplexer Frequenzgang $H(e^{j 2\pi f / f_s})$ bei Frequenz $f$ und Abtastrate $f_s$ in $\text{Hz}$.
    pub fn freq_response_hz(&self, freq_hz: f64, sample_rate_hz: f64) -> FilterResult<Complex64> {
        let omega = digital_freq_to_omega(freq_hz, sample_rate_hz)?;
        Ok(self.freq_response(omega))
    }

    /// Linearer Betragsfrequenzgang $|H(e^{j\omega})|$.
    pub fn magnitude(&self, omega: f64) -> f64 {
        self.freq_response(omega).norm()
    }

    /// Linearer Betragsfrequenzgang $|H(e^{j 2\pi f / f_s})|$.
    pub fn magnitude_hz(&self, freq_hz: f64, sample_rate_hz: f64) -> FilterResult<f64> {
        Ok(self.freq_response_hz(freq_hz, sample_rate_hz)?.norm())
    }

    /// Logarithmischer Betragsfrequenzgang $20\log_{10}|H(e^{j\omega})|$ in $\text{dB}$.
    pub fn magnitude_db(&self, omega: f64) -> f64 {
        mag_to_db(self.magnitude(omega))
    }

    /// Logarithmischer Betragsfrequenzgang $20\log_{10}|H(e^{j 2\pi f / f_s})|$ in $\text{dB}$.
    pub fn magnitude_db_hz(&self, freq_hz: f64, sample_rate_hz: f64) -> FilterResult<f64> {
        Ok(mag_to_db(self.magnitude_hz(freq_hz, sample_rate_hz)?))
    }

    /// Phasengang $\arg H(e^{j\omega})$ in Radiant im Hauptwert $(-\pi, \pi]$.
    pub fn phase_rad(&self, omega: f64) -> f64 {
        self.freq_response(omega).arg()
    }

    /// Phasengang $\arg H(e^{j\omega})$ in Grad im Hauptwert $(-180^\circ, 180^\circ]$.
    pub fn phase_deg(&self, omega: f64) -> f64 {
        self.phase_rad(omega).to_degrees()
    }

    /// Phasengang $\arg H(e^{j 2\pi f / f_s})$ in Radiant.
    pub fn phase_rad_hz(&self, freq_hz: f64, sample_rate_hz: f64) -> FilterResult<f64> {
        Ok(self.freq_response_hz(freq_hz, sample_rate_hz)?.arg())
    }

    /// Phasengang $\arg H(e^{j 2\pi f / f_s})$ in Grad.
    pub fn phase_deg_hz(&self, freq_hz: f64, sample_rate_hz: f64) -> FilterResult<f64> {
        Ok(self
            .freq_response_hz(freq_hz, sample_rate_hz)?
            .arg()
            .to_degrees())
    }

    /// Analytische Gruppenlaufzeit $\tau_g(\omega)$ in Samples.
    ///
    /// $$\tau_{g,\text{samples}}(\omega) = \sum_{p \in \text{Poles}} \operatorname{Re}\!\left\{\frac{z}{z - p}\right\} - \sum_{q \in \text{Zeros}} \operatorname{Re}\!\left\{\frac{z}{z - q}\right\}, \quad z = e^{j\omega}.$$
    ///
    /// Bei exaktem Treffen einer Nullstelle auf dem Einheitskreis (z. B. $z = -1$ bei Nyquist)
    /// wird der analytische Grenzwert `0.5` verwendet, um `NaN` zu vermeiden.
    pub fn group_delay_samples(&self, omega: f64) -> f64 {
        let (sin_w, cos_w) = omega.sin_cos();
        let z = Complex64::new(cos_w, sin_w);

        let mut delay = 0.0;
        for &p in &self.poles {
            let diff = z - p;
            if diff.norm_sqr() > UNIT_CIRCLE_ZERO_TOL_SQ {
                delay += (z / diff).re;
            }
        }
        for &q in &self.zeros {
            let diff = z - q;
            if diff.norm_sqr() <= UNIT_CIRCLE_ZERO_TOL_SQ {
                delay -= 0.5;
            } else {
                delay -= (z / diff).re;
            }
        }
        delay
    }

    /// Analytische Gruppenlaufzeit $\tau_g(f)$ in Sekunden bei Frequenz $f$ und Abtastrate $f_s$ in $\text{Hz}$.
    pub fn group_delay_seconds(&self, freq_hz: f64, sample_rate_hz: f64) -> FilterResult<f64> {
        let omega = digital_freq_to_omega(freq_hz, sample_rate_hz)?;
        Ok(self.group_delay_samples(omega) / sample_rate_hz)
    }

    /// Wertet den komplexen Frequenzgang $H(e^{j\omega})$ an einem Vektor normierter Kreisfrequenzen ($\text{rad/Sample}$) aus.
    pub fn freqz(&self, omegas: &[f64]) -> Vec<Complex64> {
        omegas.iter().map(|&w| self.freq_response(w)).collect()
    }

    /// Wertet den komplexen Frequenzgang $H(e^{j 2\pi f / f_s})$ an einem Vektor von Frequenzen ($\text{Hz}$) aus.
    pub fn freqz_hz(&self, freqs_hz: &[f64], sample_rate_hz: f64) -> FilterResult<Vec<Complex64>> {
        freqs_hz
            .iter()
            .map(|&f| self.freq_response_hz(f, sample_rate_hz))
            .collect()
    }

    /// Wandelt diese digitale Übertragungsfunktion in [`crate::tf::DigitalTf`] um (`zpk2tf`).
    pub fn to_tf(&self) -> FilterResult<crate::tf::DigitalTf> {
        crate::tf::DigitalTf::from_zpk(self)
    }
}

/// Entfernt $2\pi$-Sprünge in einer Phasenkurve (Radiant) durch kumulatives Unwrapping.
pub fn unwrap_phase_rad(phases: &mut [f64]) {
    unwrap_phase_period(phases, PI, TAU);
}

/// Entfernt $360^\circ$-Sprünge in einer Phasenkurve (Grad) durch kumulatives Unwrapping.
pub fn unwrap_phase_deg(phases: &mut [f64]) {
    unwrap_phase_period(phases, 180.0, 360.0);
}

/// Erzeugt ein logarithmisch äquidistantes Frequenzraster `[f_start_hz ..= f_end_hz]`
/// mit genau `num_points` ($\ge 2$) Stützstellen.
pub fn log_freq_grid(f_start_hz: f64, f_end_hz: f64, num_points: usize) -> FilterResult<Vec<f64>> {
    if !f_start_hz.is_finite()
        || !f_end_hz.is_finite()
        || f_start_hz <= 0.0
        || f_start_hz >= f_end_hz
    {
        return Err(FilterError::InvalidBandEdges {
            low_hz: f_start_hz,
            high_hz: f_end_hz,
        });
    }
    if num_points < 2 {
        return Err(FilterError::InvalidGridSize {
            count: num_points,
            min: 2,
        });
    }

    let ratio = f_end_hz / f_start_hz;
    let denom = (num_points - 1) as f64;
    let mut grid = Vec::with_capacity(num_points);
    for i in 0..num_points {
        if i == 0 {
            grid.push(f_start_hz);
        } else if i + 1 == num_points {
            grid.push(f_end_hz);
        } else {
            grid.push(f_start_hz * ratio.powf((i as f64) / denom));
        }
    }
    Ok(grid)
}

fn unwrap_phase_period(phases: &mut [f64], half_period: f64, period: f64) {
    if phases.len() < 2 {
        return;
    }
    let mut prev_raw = phases[0];
    let mut offset = 0.0;
    for phase in &mut phases[1..] {
        let raw = *phase;
        let delta = raw - prev_raw;
        if delta > half_period {
            offset -= ((delta + half_period) / period).floor() * period;
        } else if delta < -half_period {
            offset += ((-delta + half_period) / period).floor() * period;
        }
        *phase = raw + offset;
        prev_raw = raw;
    }
}

fn validate_zpk(zeros: &[Complex64], poles: &[Complex64], gain: f64) -> FilterResult<()> {
    if !gain.is_finite() {
        return Err(FilterError::InvalidTransferGain(gain));
    }
    if zeros.iter().any(|z| !z.re.is_finite() || !z.im.is_finite())
        || poles.iter().any(|p| !p.re.is_finite() || !p.im.is_finite())
    {
        return Err(FilterError::NonFinitePoleOrZero);
    }
    if zeros.len() > poles.len() {
        return Err(FilterError::ImproperTransferFunction {
            num_zeros: zeros.len(),
            num_poles: poles.len(),
        });
    }
    Ok(())
}

fn eval_zpk_ratio(
    point: Complex64,
    zeros: &[Complex64],
    poles: &[Complex64],
    gain: f64,
) -> Complex64 {
    let mut acc = Complex64::new(gain, 0.0);
    let pairs = zeros.len().min(poles.len());
    for i in 0..pairs {
        acc *= (point - zeros[i]) / (point - poles[i]);
    }
    for &z in &zeros[pairs..] {
        acc *= point - z;
    }
    for &p in &poles[pairs..] {
        acc /= point - p;
    }
    acc
}

/// Validiert Abtastrate $f_s > 0$ sowie die digitale Frequenz $f \in [0, f_s/2]$
/// und rechnet sie einheitlich für `DigitalZpk`, `SosFilter` und `FirFilter` in $\omega = 2\pi f / f_s$ um.
pub(crate) fn digital_freq_to_omega(freq_hz: f64, sample_rate_hz: f64) -> FilterResult<f64> {
    if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
        return Err(FilterError::InvalidSampleRate(sample_rate_hz));
    }
    let nyquist_hz = 0.5 * sample_rate_hz;
    if !freq_hz.is_finite() || freq_hz < 0.0 || freq_hz > nyquist_hz {
        return Err(FilterError::InvalidCutoff {
            cutoff_hz: freq_hz,
            nyquist_hz,
        });
    }
    Ok(TAU * freq_hz / sample_rate_hz)
}

/// Zerlegt eine reelle Wurzelmenge in konjugiert-komplexe Paare (nur positive
/// Imaginärteile) und reelle Wurzeln.
///
/// Gibt [`FilterError::InvalidCoefficients`] zurück, falls komplexe Wurzeln nicht
/// paarweise konjugiert vorliegen.
pub(crate) fn split_conjugate_pairs(
    roots: &[Complex64],
) -> FilterResult<(Vec<Complex64>, Vec<f64>)> {
    let mut reals = Vec::new();
    let mut pos = Vec::new();
    let mut neg = Vec::new();

    for &r in roots {
        let tol = 1e-12 * (1.0 + r.re.abs());
        if r.im.abs() <= tol {
            reals.push(r.re);
        } else if r.im > 0.0 {
            pos.push(r);
        } else {
            neg.push(r);
        }
    }

    if pos.len() != neg.len() {
        return Err(FilterError::InvalidCoefficients {
            context: "nicht-konjugierte komplexe Wurzeln",
        });
    }

    let cmp = |a: &Complex64, b: &Complex64| {
        a.re.total_cmp(&b.re)
            .then_with(|| a.im.abs().total_cmp(&b.im.abs()))
    };
    pos.sort_by(cmp);
    neg.sort_by(cmp);

    let mut pairs = Vec::with_capacity(pos.len());
    for (p, n) in pos.into_iter().zip(neg) {
        if (p - n.conj()).norm() > 1e-6 * (1.0 + p.norm()) {
            return Err(FilterError::InvalidCoefficients {
                context: "nicht-konjugierte komplexe Wurzeln",
            });
        }
        pairs.push(Complex64::new(0.5 * (p.re + n.re), 0.5 * (p.im - n.im)));
    }

    Ok((pairs, reals))
}

/// Rechnet einen linearen Betrag in Dezibel ($20 \log_{10}(\text{mag})$) um.
///
/// Nicht-positive Werte werden als `-inf` (`f64::NEG_INFINITY`) abgebildet.
#[inline]
pub fn mag_to_db(mag: f64) -> f64 {
    if mag <= 0.0 {
        f64::NEG_INFINITY
    } else {
        20.0 * mag.log10()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    #[test]
    fn zpk_validation_rejects_invalid_inputs() {
        assert!(matches!(
            AnalogZpk::new(vec![], vec![], f64::NAN),
            Err(FilterError::InvalidTransferGain(g)) if g.is_nan()
        ));
        assert_eq!(
            AnalogZpk::new(
                vec![Complex64::new(f64::INFINITY, 0.0)],
                vec![Complex64::new(-1.0, 0.0)],
                1.0
            ),
            Err(FilterError::NonFinitePoleOrZero)
        );
        assert_eq!(
            DigitalZpk::new(
                vec![Complex64::new(-1.0, 0.0), Complex64::new(1.0, 0.0)],
                vec![Complex64::new(0.5, 0.0)],
                1.0
            ),
            Err(FilterError::ImproperTransferFunction {
                num_zeros: 2,
                num_poles: 1
            })
        );
    }

    #[test]
    fn analog_group_delay_matches_central_difference() {
        // System mit konjugiertem Polpaar und imaginären Sperr-Nullstellen (ähnlich Cauer).
        let sys = AnalogZpk::new(
            vec![Complex64::new(0.0, 3.0), Complex64::new(0.0, -3.0)],
            vec![
                Complex64::new(-0.3, 1.1),
                Complex64::new(-0.3, -1.1),
                Complex64::new(-0.8, 0.0),
            ],
            0.25,
        )
        .unwrap();
        assert!(sys.is_stable());

        let h = 1e-6_f64;
        for &omega in &[0.0, 0.4, 1.0, 1.5, 2.5, 4.0] {
            let mut ph = [
                sys.phase_rad_omega(omega - h),
                sys.phase_rad_omega(omega + h),
            ];
            unwrap_phase_rad(&mut ph);
            let fd = -(ph[1] - ph[0]) / (2.0 * h);
            let exact = sys.group_delay_omega(omega);
            assert_abs_diff_eq!(exact, fd, epsilon = 1e-9);
        }

        // Exakter Treffer auf j*omega-Nullstelle darf kein NaN liefern.
        assert!(sys.group_delay_omega(3.0).is_finite());
        assert_eq!(sys.magnitude_db_omega(3.0), f64::NEG_INFINITY);
    }

    #[test]
    fn digital_group_delay_matches_central_difference_and_handles_unit_zeros() {
        let sys = DigitalZpk::new(
            vec![Complex64::new(-1.0, 0.0), Complex64::new(1.0, 0.0)],
            vec![Complex64::new(0.6, 0.35), Complex64::new(0.6, -0.35)],
            0.5,
        )
        .unwrap();
        assert!(sys.is_stable());

        let h = 1e-6_f64;
        for &omega in &[0.15, 0.5, 1.0, 1.8, 2.7] {
            let mut ph = [sys.phase_rad(omega - h), sys.phase_rad(omega + h)];
            unwrap_phase_rad(&mut ph);
            let fd = -(ph[1] - ph[0]) / (2.0 * h);
            let exact = sys.group_delay_samples(omega);
            assert_abs_diff_eq!(exact, fd, epsilon = 1e-9);
        }

        // Exakte Treffer auf z = +1 (omega = 0) und z = -1 (omega = pi) bleiben endlich.
        assert!(sys.group_delay_samples(0.0).is_finite());
        assert!(sys.group_delay_samples(PI).is_finite());
        assert_abs_diff_eq!(
            sys.group_delay_seconds(1_000.0, 48_000.0).unwrap(),
            sys.group_delay_samples(TAU * 1_000.0 / 48_000.0) / 48_000.0,
            epsilon = 1e-15
        );

        // Frequenzbereichsprüfung: [0, fs/2] gültig, negativ / > Nyquist / NaN abgewiesen.
        assert!(sys.freq_response_hz(0.0, 48_000.0).is_ok());
        assert!(sys.freq_response_hz(24_000.0, 48_000.0).is_ok());
        assert!(matches!(
            sys.freq_response_hz(-1.0, 48_000.0),
            Err(FilterError::InvalidCutoff { .. })
        ));
        assert!(matches!(
            sys.freq_response_hz(24_001.0, 48_000.0),
            Err(FilterError::InvalidCutoff { .. })
        ));
        assert!(matches!(
            sys.freq_response_hz(f64::NAN, 48_000.0),
            Err(FilterError::InvalidCutoff { .. })
        ));
    }

    #[test]
    fn phase_unwrapping_removes_discontinuities() {
        let mut rad = vec![2.8, 3.0, -3.0, -2.7, -2.5];
        unwrap_phase_rad(&mut rad);
        for pair in rad.windows(2) {
            assert!(pair[1] > pair[0]);
            assert!((pair[1] - pair[0]) < 1.0);
        }

        let mut deg = vec![-170.0, 175.0, 160.0, 150.0];
        unwrap_phase_deg(&mut deg);
        assert_abs_diff_eq!(deg[1], -185.0, epsilon = 1e-12);
        assert_abs_diff_eq!(deg[2], -200.0, epsilon = 1e-12);
        assert_abs_diff_eq!(deg[3], -210.0, epsilon = 1e-12);
    }

    #[test]
    fn log_freq_grid_preserves_endpoints_and_monotonicity() {
        let grid = log_freq_grid(20.0, 20_000.0, 101).unwrap();
        assert_eq!(grid.len(), 101);
        assert_abs_diff_eq!(grid[0], 20.0, epsilon = 1e-12);
        assert_abs_diff_eq!(grid[100], 20_000.0, epsilon = 1e-12);
        for w in grid.windows(2) {
            assert!(w[1] > w[0]);
        }
        assert_eq!(
            log_freq_grid(20.0, 20_000.0, 1),
            Err(FilterError::InvalidGridSize { count: 1, min: 2 })
        );
    }

    #[test]
    fn eval_zpk_ratio_multiplies_excess_zeros() {
        let z = [Complex64::new(1.0, 0.0), Complex64::new(-1.0, 0.0)];
        let p = [Complex64::new(0.5, 0.0)];
        let s = Complex64::new(2.0, 1.0);
        let got = eval_zpk_ratio(s, &z, &p, 3.0);
        let expected = 3.0 * (s - z[0]) * (s - z[1]) / (s - p[0]);
        assert_abs_diff_eq!((got - expected).norm(), 0.0, epsilon = 1e-14);
    }
}
