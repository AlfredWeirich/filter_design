//! Zero-pole-gain (`ZPK`) representations in the $s$- and $z$-domains
//! together with helper functions for phase unwrapping.
//!
//! Both analog transfer functions
//! $$H(s) = K \frac{\prod_i (s - z_i)}{\prod_k (s - p_k)}$$
//! and digital transfer functions
//! $$H(z) = K \frac{\prod_i (z - z_i)}{\prod_k (z - p_k)}$$
//! are evaluated in a numerically robust way using nested product/division evaluation.

use core::f64::consts::{PI, TAU};
use num_complex::Complex64;

use crate::error::{FilterError, FilterResult};
#[allow(unused_imports)]
use crate::prelude::*;

/// Threshold for detecting a direct hit of a zero on the unit circle.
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

/// Analog transfer function in ZPK form (zeros, poles, gain) in the $s$-domain.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(try_from = "ZpkSerde", into = "ZpkSerde"))]
pub struct AnalogZpk {
    /// Complex zeros $z_i$ in the $s$-domain (unit: $\text{rad/s}$).
    zeros: Vec<Complex64>,
    /// Complex poles $p_k$ in the $s$-domain (unit: $\text{rad/s}$).
    poles: Vec<Complex64>,
    /// Real gain factor $K$.
    gain: f64,
}

impl AnalogZpk {
    /// Creates a validated analog ZPK transfer function.
    ///
    /// Checks that `gain`, zeros and poles are finite and that the system is causal
    /// (`zeros.len() <= poles.len()`).
///
/// # Examples
///
/// ```
/// use filter_design::AnalogZpk;
/// use num_complex::Complex64;
///
/// // H(s) = 2 / (s + 1)
/// let h = AnalogZpk::new(vec![], vec![Complex64::new(-1.0, 0.0)], 2.0)?;
/// assert_eq!(h.gain(), 2.0);
/// // More zeros than poles would be non-causal and is rejected.
/// assert!(AnalogZpk::new(vec![Complex64::new(1.0, 0.0)], vec![], 1.0).is_err());
/// // A non-finite gain is rejected as well.
/// assert!(AnalogZpk::new(vec![], vec![], f64::NAN).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn new(zeros: Vec<Complex64>, poles: Vec<Complex64>, gain: f64) -> FilterResult<Self> {
        validate_zpk(&zeros, &poles, gain)?;
        Ok(Self { zeros, poles, gain })
    }

    /// Read-only view of the zeros $z_i$ in the $s$-domain ($\text{rad/s}$).
///
/// # Examples
///
/// ```
/// use filter_design::AnalogZpk;
/// use num_complex::Complex64;
/// let h = AnalogZpk::new(vec![Complex64::new(0.0, 0.0)], vec![Complex64::new(-1.0, 0.0)], 1.0)?;
/// assert_eq!(h.zeros(), &[Complex64::new(0.0, 0.0)]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    #[inline]
    pub fn zeros(&self) -> &[Complex64] {
        &self.zeros
    }

    /// Read-only view of the poles $p_k$ in the $s$-domain ($\text{rad/s}$).
///
/// # Examples
///
/// ```
/// use filter_design::buttap;
/// let lp = buttap(1)?; // H(s) = 1 / (s + 1)
/// assert_eq!(lp.poles().len(), 1);
/// assert!((lp.poles()[0].re + 1.0).abs() < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    #[inline]
    pub fn poles(&self) -> &[Complex64] {
        &self.poles
    }

    /// Real gain factor $K$.
///
/// # Examples
///
/// ```
/// use filter_design::buttap;
/// let lp = buttap(1)?; // H(s) = 1 / (s + 1)
/// assert!((lp.gain() - 1.0).abs() < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    #[inline]
    pub fn gain(&self) -> f64 {
        self.gain
    }

    /// Decomposes the transfer function into `(zeros, poles, gain)`.
///
/// # Examples
///
/// ```
/// use filter_design::buttap;
/// let lp = buttap(1)?; // H(s) = 1 / (s + 1)
/// let (z, p, k) = lp.into_parts();
/// assert!(z.is_empty());
/// assert_eq!(p.len(), 1);
/// assert!((k - 1.0).abs() < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    #[inline]
    pub fn into_parts(self) -> (Vec<Complex64>, Vec<Complex64>, f64) {
        (self.zeros, self.poles, self.gain)
    }

    /// Returns `true` if all poles lie strictly in the left $s$-half-plane ($\operatorname{Re}(p_k) < 0$).
///
/// # Examples
///
/// ```
/// use filter_design::{AnalogZpk, buttap};
/// use num_complex::Complex64;
/// assert!(buttap(3)?.is_stable());
/// let unstable = AnalogZpk::new(vec![], vec![Complex64::new(1.0, 0.0)], 1.0)?;
/// assert!(!unstable.is_stable());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn is_stable(&self) -> bool {
        self.poles.iter().all(|p| p.re < 0.0)
    }

    /// Evaluates the transfer function $H(s)$ using nested product/division ordering.
///
/// # Examples
///
/// ```
/// use filter_design::buttap;
/// let lp = buttap(1)?; // H(s) = 1 / (s + 1)
/// use num_complex::Complex64;
/// let h0 = lp.eval_s(Complex64::new(0.0, 0.0));
/// assert!((h0.re - 1.0).abs() < 1e-12 && h0.im.abs() < 1e-12);
/// // H(1) = 1 / 2
/// assert!((lp.eval_s(Complex64::new(1.0, 0.0)).re - 0.5).abs() < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn eval_s(&self, s: Complex64) -> Complex64 {
        eval_zpk_ratio(s, &self.zeros, &self.poles, self.gain)
    }

    /// Complex frequency response $H(j\omega)$ at angular frequency $\omega$ in $\text{rad/s}$.
///
/// # Examples
///
/// ```
/// use filter_design::buttap;
/// let lp = buttap(1)?; // H(s) = 1 / (s + 1)
/// let h = lp.freq_response_omega(1.0); // 1 / (1 + j)
/// assert!((h.re - 0.5).abs() < 1e-12);
/// assert!((h.im + 0.5).abs() < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn freq_response_omega(&self, omega: f64) -> Complex64 {
        self.eval_s(Complex64::new(0.0, omega))
    }

    /// Complex frequency response $H(j 2\pi f)$ at frequency $f$ in $\text{Hz}$.
///
/// # Examples
///
/// ```
/// use filter_design::buttap;
/// let lp = buttap(1)?; // H(s) = 1 / (s + 1)
/// let f = 1.0 / std::f64::consts::TAU; // 1 rad/s expressed in Hz
/// let h = lp.freq_response_hz(f);
/// assert!((h.norm() - 0.5_f64.sqrt()).abs() < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn freq_response_hz(&self, freq_hz: f64) -> Complex64 {
        self.freq_response_omega(TAU * freq_hz)
    }

    /// Linear magnitude response $|H(j\omega)|$.
///
/// # Examples
///
/// ```
/// use filter_design::buttap;
/// let lp = buttap(1)?; // H(s) = 1 / (s + 1)
/// assert!((lp.magnitude_omega(0.0) - 1.0).abs() < 1e-12);
/// assert!((lp.magnitude_omega(1.0) - 0.5_f64.sqrt()).abs() < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn magnitude_omega(&self, omega: f64) -> f64 {
        self.freq_response_omega(omega).norm()
    }

    /// Linear magnitude response $|H(j 2\pi f)|$.
///
/// # Examples
///
/// ```
/// use filter_design::buttap;
/// let lp = buttap(1)?; // H(s) = 1 / (s + 1)
/// let f = 1.0 / std::f64::consts::TAU; // 1 rad/s expressed in Hz
/// assert!((lp.magnitude_hz(f) - 0.5_f64.sqrt()).abs() < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn magnitude_hz(&self, freq_hz: f64) -> f64 {
        self.freq_response_hz(freq_hz).norm()
    }

    /// Logarithmic magnitude response $20\log_{10}|H(j\omega)|$ in $\text{dB}$.
///
/// # Examples
///
/// ```
/// use filter_design::buttap;
/// let lp = buttap(1)?; // H(s) = 1 / (s + 1)
/// assert!(lp.magnitude_db_omega(0.0).abs() < 1e-12);
/// // -3.01 dB at the corner frequency
/// assert!((lp.magnitude_db_omega(1.0) + 3.0103).abs() < 1e-3);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn magnitude_db_omega(&self, omega: f64) -> f64 {
        mag_to_db(self.magnitude_omega(omega))
    }

    /// Logarithmic magnitude response $20\log_{10}|H(j 2\pi f)|$ in $\text{dB}$.
///
/// # Examples
///
/// ```
/// use filter_design::buttap;
/// let lp = buttap(1)?; // H(s) = 1 / (s + 1)
/// let f = 1.0 / std::f64::consts::TAU; // 1 rad/s expressed in Hz
/// assert!((lp.magnitude_db_hz(f) + 3.0103).abs() < 1e-3);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn magnitude_db_hz(&self, freq_hz: f64) -> f64 {
        mag_to_db(self.magnitude_hz(freq_hz))
    }

    /// Phase response $\arg H(j\omega)$ in radians, as principal value in $(-\pi, \pi]$.
///
/// # Examples
///
/// ```
/// use filter_design::buttap;
/// let lp = buttap(1)?; // H(s) = 1 / (s + 1)
/// // arg(1 / (1 + j)) = -pi/4
/// assert!((lp.phase_rad_omega(1.0) + std::f64::consts::FRAC_PI_4).abs() < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn phase_rad_omega(&self, omega: f64) -> f64 {
        self.freq_response_omega(omega).arg()
    }

    /// Phase response $\arg H(j 2\pi f)$ in degrees, as principal value in $(-180^\circ, 180^\circ]$.
///
/// # Examples
///
/// ```
/// use filter_design::buttap;
/// let lp = buttap(1)?; // H(s) = 1 / (s + 1)
/// let f = 1.0 / std::f64::consts::TAU; // 1 rad/s expressed in Hz
/// assert!((lp.phase_deg_hz(f) + 45.0).abs() < 1e-9);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn phase_deg_hz(&self, freq_hz: f64) -> f64 {
        self.freq_response_hz(freq_hz).arg().to_degrees()
    }

    /// Analytic group delay $\tau_g(\omega) = -\frac{d\varphi}{d\omega}$ in seconds.
    ///
    /// $$\tau_g(\omega) = \sum_{p \in \text{Poles}} \frac{-\operatorname{Re}(p)}{(\operatorname{Re}(p))^2 + (\omega - \operatorname{Im}(p))^2} - \sum_{z \in \text{Zeros}} \frac{-\operatorname{Re}(z)}{(\operatorname{Re}(z))^2 + (\omega - \operatorname{Im}(z))^2}$$
///
/// # Examples
///
/// ```
/// use filter_design::buttap;
/// let lp = buttap(1)?; // H(s) = 1 / (s + 1)
/// // tau_g(w) = 1 / (1 + w^2)
/// assert!((lp.group_delay_omega(0.0) - 1.0).abs() < 1e-9);
/// assert!((lp.group_delay_omega(1.0) - 0.5).abs() < 1e-9);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn group_delay_omega(&self, omega: f64) -> f64 {
        let mut delay = 0.0;
        for p in &self.poles {
            let d_im = omega - p.im;
            let denom = p.re * p.re + d_im * d_im;
            if denom > 1e-30 * (1.0 + omega * omega) {
                delay += -p.re / denom;
            }
        }
        for z in &self.zeros {
            let d_im = omega - z.im;
            let denom = z.re * z.re + d_im * d_im;
            if denom > 1e-30 * (1.0 + omega * omega) {
                delay -= -z.re / denom;
            }
        }
        delay
    }

    /// Analytic group delay $\tau_g(2\pi f)$ in seconds at frequency $f$ in $\text{Hz}$.
///
/// # Examples
///
/// ```
/// use filter_design::buttap;
/// let lp = buttap(1)?; // H(s) = 1 / (s + 1)
/// let f = 1.0 / std::f64::consts::TAU; // 1 rad/s expressed in Hz
/// assert!((lp.group_delay_hz(f) - 0.5).abs() < 1e-9);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn group_delay_hz(&self, freq_hz: f64) -> f64 {
        self.group_delay_omega(TAU * freq_hz)
    }

    /// Evaluates the complex frequency response $H(j\omega)$ on a vector of angular frequencies ($\text{rad/s}$).
///
/// # Examples
///
/// ```
/// use filter_design::buttap;
/// let lp = buttap(1)?; // H(s) = 1 / (s + 1)
/// let h = lp.freqs_omega(&[0.0, 1.0, 100.0]);
/// assert_eq!(h.len(), 3);
/// assert!((h[0].norm() - 1.0).abs() < 1e-12);
/// assert!(h[2].norm() < 0.011);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn freqs_omega(&self, omegas_rad_s: &[f64]) -> Vec<Complex64> {
        omegas_rad_s
            .iter()
            .map(|&w| self.freq_response_omega(w))
            .collect()
    }

    /// Evaluates the complex frequency response $H(j 2\pi f)$ on a vector of frequencies ($\text{Hz}$).
///
/// # Examples
///
/// ```
/// use filter_design::buttap;
/// let lp = buttap(1)?; // H(s) = 1 / (s + 1)
/// let h = lp.freqs_hz(&[0.0, 1.0, 1000.0]);
/// assert_eq!(h.len(), 3);
/// assert!((h[0].norm() - 1.0).abs() < 1e-12);
/// assert!(h[2].norm() < h[1].norm());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn freqs_hz(&self, freqs_hz: &[f64]) -> Vec<Complex64> {
        freqs_hz.iter().map(|&f| self.freq_response_hz(f)).collect()
    }

    /// Converts this transfer function into the polynomial form [`crate::tf::AnalogTf`] (`zpk2tf`).
///
/// # Examples
///
/// ```
/// use filter_design::buttap;
/// let lp = buttap(1)?; // H(s) = 1 / (s + 1)
/// let tf = lp.to_tf()?;
/// assert_eq!(tf.order(), 1);
/// assert!((tf.b_asc()[0] - 1.0).abs() < 1e-12);
/// assert!((tf.a_asc()[0] - 1.0).abs() < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn to_tf(&self) -> FilterResult<crate::tf::AnalogTf> {
        crate::tf::AnalogTf::from_zpk(self)
    }

    /// Continuous impulse response $h(t)$ on an automatic time grid.
///
/// # Examples
///
/// ```
/// use filter_design::buttap;
/// let lp = buttap(1)?; // H(s) = 1 / (s + 1)
/// let (t, h) = lp.impulse_response(64)?;
/// assert_eq!(t.len(), 64);
/// assert_eq!(h.len(), 64);
/// // h(t) = exp(-t) decays monotonically
/// assert!(h.windows(2).all(|w| w[1] <= w[0] + 1e-12));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn impulse_response(&self, num_points: usize) -> FilterResult<(Vec<f64>, Vec<f64>)> {
        let times = crate::lti::default_time_grid(&self.poles, num_points);
        let values = crate::lti::analog_impulse_response_at(self, &times)?;
        Ok((times, values))
    }

    /// Continuous impulse response $h(t)$ at the time points `times_s`.
///
/// # Examples
///
/// ```
/// use filter_design::buttap;
/// let lp = buttap(1)?; // H(s) = 1 / (s + 1)
/// let h = lp.impulse_response_at(&[0.0, 1.0])?;
/// assert!((h[0] - 1.0).abs() < 1e-9);
/// assert!((h[1] - (-1.0_f64).exp()).abs() < 1e-9);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn impulse_response_at(&self, times_s: &[f64]) -> FilterResult<Vec<f64>> {
        crate::lti::analog_impulse_response_at(self, times_s)
    }

    /// Continuous unit step response $s(t)$ on an automatic time grid.
///
/// # Examples
///
/// ```
/// use filter_design::buttap;
/// let lp = buttap(1)?; // H(s) = 1 / (s + 1)
/// let (t, y) = lp.step_response(64)?;
/// assert_eq!(t.len(), y.len());
/// // y(t) = 1 - exp(-t) rises towards the DC gain
/// assert!(y.windows(2).all(|w| w[1] >= w[0] - 1e-12));
/// assert!(y[0].abs() < 1e-9);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn step_response(&self, num_points: usize) -> FilterResult<(Vec<f64>, Vec<f64>)> {
        let times = crate::lti::default_time_grid(&self.poles, num_points);
        let values = crate::lti::analog_step_response_at(self, &times)?;
        Ok((times, values))
    }

    /// Continuous unit step response $s(t)$ at the time points `times_s`.
///
/// # Examples
///
/// ```
/// use filter_design::buttap;
/// let lp = buttap(1)?; // H(s) = 1 / (s + 1)
/// let y = lp.step_response_at(&[0.0, 1.0])?;
/// assert!(y[0].abs() < 1e-9);
/// assert!((y[1] - (1.0 - (-1.0_f64).exp())).abs() < 1e-9);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn step_response_at(&self, times_s: &[f64]) -> FilterResult<Vec<f64>> {
        crate::lti::analog_step_response_at(self, times_s)
    }
}

/// Digital transfer function in ZPK form (zeros, poles, gain) in the $z$-domain.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(try_from = "ZpkSerde", into = "ZpkSerde"))]
pub struct DigitalZpk {
    /// Complex zeros $z_i$ in the $z$-plane.
    zeros: Vec<Complex64>,
    /// Complex poles $p_k$ in the $z$-plane.
    poles: Vec<Complex64>,
    /// Real gain factor $K$.
    gain: f64,
}

impl DigitalZpk {
    /// Creates a validated digital ZPK transfer function.
    ///
    /// Checks that `gain`, zeros and poles are finite and that the system is causal
    /// (`zeros.len() <= poles.len()`).
///
/// # Examples
///
/// ```
/// use filter_design::DigitalZpk;
/// use num_complex::Complex64;
///
/// let h = DigitalZpk::new(vec![Complex64::new(-1.0, 0.0)], vec![Complex64::new(0.5, 0.0)], 0.25)?;
/// assert_eq!(h.poles().len(), 1);
/// // More zeros than poles is rejected.
/// assert!(DigitalZpk::new(vec![Complex64::new(1.0, 0.0)], vec![], 1.0).is_err());
/// // A non-finite gain is rejected.
/// assert!(DigitalZpk::new(vec![], vec![], f64::INFINITY).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn new(zeros: Vec<Complex64>, poles: Vec<Complex64>, gain: f64) -> FilterResult<Self> {
        validate_zpk(&zeros, &poles, gain)?;
        Ok(Self { zeros, poles, gain })
    }

    /// Read-only view of the zeros $z_i$ in the $z$-plane.
///
/// # Examples
///
/// ```
/// use filter_design::DigitalZpk;
/// use num_complex::Complex64;
/// // H(z) = 0.25 (z + 1) / (z - 0.5), unity gain at DC
/// let h = DigitalZpk::new(vec![Complex64::new(-1.0, 0.0)], vec![Complex64::new(0.5, 0.0)], 0.25)?;
/// assert_eq!(h.zeros(), &[Complex64::new(-1.0, 0.0)]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    #[inline]
    pub fn zeros(&self) -> &[Complex64] {
        &self.zeros
    }

    /// Read-only view of the poles $p_k$ in the $z$-plane.
///
/// # Examples
///
/// ```
/// use filter_design::DigitalZpk;
/// use num_complex::Complex64;
/// // H(z) = 0.25 (z + 1) / (z - 0.5), unity gain at DC
/// let h = DigitalZpk::new(vec![Complex64::new(-1.0, 0.0)], vec![Complex64::new(0.5, 0.0)], 0.25)?;
/// assert_eq!(h.poles(), &[Complex64::new(0.5, 0.0)]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    #[inline]
    pub fn poles(&self) -> &[Complex64] {
        &self.poles
    }

    /// Real gain factor $K$.
///
/// # Examples
///
/// ```
/// use filter_design::DigitalZpk;
/// use num_complex::Complex64;
/// // H(z) = 0.25 (z + 1) / (z - 0.5), unity gain at DC
/// let h = DigitalZpk::new(vec![Complex64::new(-1.0, 0.0)], vec![Complex64::new(0.5, 0.0)], 0.25)?;
/// assert_eq!(h.gain(), 0.25);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    #[inline]
    pub fn gain(&self) -> f64 {
        self.gain
    }

    /// Decomposes the transfer function into `(zeros, poles, gain)`.
///
/// # Examples
///
/// ```
/// use filter_design::DigitalZpk;
/// use num_complex::Complex64;
/// // H(z) = 0.25 (z + 1) / (z - 0.5), unity gain at DC
/// let h = DigitalZpk::new(vec![Complex64::new(-1.0, 0.0)], vec![Complex64::new(0.5, 0.0)], 0.25)?;
/// let (z, p, k) = h.into_parts();
/// assert_eq!((z.len(), p.len()), (1, 1));
/// assert_eq!(k, 0.25);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    #[inline]
    pub fn into_parts(self) -> (Vec<Complex64>, Vec<Complex64>, f64) {
        (self.zeros, self.poles, self.gain)
    }

    /// Returns `true` if all poles lie strictly inside the unit circle ($|p_k| < 1$).
///
/// # Examples
///
/// ```
/// use filter_design::DigitalZpk;
/// use num_complex::Complex64;
/// // H(z) = 0.25 (z + 1) / (z - 0.5), unity gain at DC
/// let h = DigitalZpk::new(vec![Complex64::new(-1.0, 0.0)], vec![Complex64::new(0.5, 0.0)], 0.25)?;
/// assert!(h.is_stable()); // |0.5| < 1
/// let unstable = DigitalZpk::new(vec![], vec![Complex64::new(1.5, 0.0)], 1.0)?;
/// assert!(!unstable.is_stable());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn is_stable(&self) -> bool {
        self.poles.iter().all(|p| p.norm_sqr() < 1.0)
    }

    /// Evaluates the transfer function $H(z)$ using nested product/division ordering.
///
/// # Examples
///
/// ```
/// use filter_design::DigitalZpk;
/// use num_complex::Complex64;
/// // H(z) = 0.25 (z + 1) / (z - 0.5), unity gain at DC
/// let h = DigitalZpk::new(vec![Complex64::new(-1.0, 0.0)], vec![Complex64::new(0.5, 0.0)], 0.25)?;
/// let h1 = h.eval_z(Complex64::new(1.0, 0.0));
/// assert!((h1.re - 1.0).abs() < 1e-12);
/// // The zero at z = -1 nulls the response at Nyquist.
/// assert!(h.eval_z(Complex64::new(-1.0, 0.0)).norm() < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn eval_z(&self, z: Complex64) -> Complex64 {
        eval_zpk_ratio(z, &self.zeros, &self.poles, self.gain)
    }

    /// Complex frequency response $H(e^{j\omega})$ at normalised angular frequency $\omega$ in $\text{rad/sample}$.
///
/// # Examples
///
/// ```
/// use filter_design::DigitalZpk;
/// use num_complex::Complex64;
/// // H(z) = 0.25 (z + 1) / (z - 0.5), unity gain at DC
/// let h = DigitalZpk::new(vec![Complex64::new(-1.0, 0.0)], vec![Complex64::new(0.5, 0.0)], 0.25)?;
/// assert!((h.freq_response(0.0).re - 1.0).abs() < 1e-12);
/// assert!(h.freq_response(std::f64::consts::PI).norm() < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn freq_response(&self, omega: f64) -> Complex64 {
        let (sin_w, cos_w) = omega.sin_cos();
        self.eval_z(Complex64::new(cos_w, sin_w))
    }

    /// Complex frequency response $H(e^{j 2\pi f / f_s})$ at frequency $f$ and sampling rate $f_s$ in $\text{Hz}$.
///
/// # Examples
///
/// ```
/// use filter_design::DigitalZpk;
/// use num_complex::Complex64;
/// // H(z) = 0.25 (z + 1) / (z - 0.5), unity gain at DC
/// let h = DigitalZpk::new(vec![Complex64::new(-1.0, 0.0)], vec![Complex64::new(0.5, 0.0)], 0.25)?;
/// let h0 = h.freq_response_hz(0.0, 48_000.0)?;
/// assert!((h0.re - 1.0).abs() < 1e-12);
/// // Frequencies above Nyquist are rejected.
/// assert!(h.freq_response_hz(30_000.0, 48_000.0).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn freq_response_hz(&self, freq_hz: f64, sample_rate_hz: f64) -> FilterResult<Complex64> {
        let omega = digital_freq_to_omega(freq_hz, sample_rate_hz)?;
        Ok(self.freq_response(omega))
    }

    /// Linear magnitude response $|H(e^{j\omega})|$.
///
/// # Examples
///
/// ```
/// use filter_design::DigitalZpk;
/// use num_complex::Complex64;
/// // H(z) = 0.25 (z + 1) / (z - 0.5), unity gain at DC
/// let h = DigitalZpk::new(vec![Complex64::new(-1.0, 0.0)], vec![Complex64::new(0.5, 0.0)], 0.25)?;
/// assert!((h.magnitude(0.0) - 1.0).abs() < 1e-12);
/// assert!(h.magnitude(std::f64::consts::PI) < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn magnitude(&self, omega: f64) -> f64 {
        self.freq_response(omega).norm()
    }

    /// Linear magnitude response $|H(e^{j 2\pi f / f_s})|$.
///
/// # Examples
///
/// ```
/// use filter_design::DigitalZpk;
/// use num_complex::Complex64;
/// // H(z) = 0.25 (z + 1) / (z - 0.5), unity gain at DC
/// let h = DigitalZpk::new(vec![Complex64::new(-1.0, 0.0)], vec![Complex64::new(0.5, 0.0)], 0.25)?;
/// assert!((h.magnitude_hz(0.0, 48_000.0)? - 1.0).abs() < 1e-12);
/// assert!(h.magnitude_hz(24_000.0, 48_000.0)? < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn magnitude_hz(&self, freq_hz: f64, sample_rate_hz: f64) -> FilterResult<f64> {
        Ok(self.freq_response_hz(freq_hz, sample_rate_hz)?.norm())
    }

    /// Logarithmic magnitude response $20\log_{10}|H(e^{j\omega})|$ in $\text{dB}$.
///
/// # Examples
///
/// ```
/// use filter_design::DigitalZpk;
/// use num_complex::Complex64;
/// // H(z) = 0.25 (z + 1) / (z - 0.5), unity gain at DC
/// let h = DigitalZpk::new(vec![Complex64::new(-1.0, 0.0)], vec![Complex64::new(0.5, 0.0)], 0.25)?;
/// assert!(h.magnitude_db(0.0).abs() < 1e-12);
/// assert!(h.magnitude_db(std::f64::consts::PI) < -200.0);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn magnitude_db(&self, omega: f64) -> f64 {
        mag_to_db(self.magnitude(omega))
    }

    /// Logarithmic magnitude response $20\log_{10}|H(e^{j 2\pi f / f_s})|$ in $\text{dB}$.
///
/// # Examples
///
/// ```
/// use filter_design::DigitalZpk;
/// use num_complex::Complex64;
/// // H(z) = 0.25 (z + 1) / (z - 0.5), unity gain at DC
/// let h = DigitalZpk::new(vec![Complex64::new(-1.0, 0.0)], vec![Complex64::new(0.5, 0.0)], 0.25)?;
/// assert!(h.magnitude_db_hz(0.0, 48_000.0)?.abs() < 1e-12);
/// assert!(h.magnitude_db_hz(1_000.0, 48_000.0)? < 0.0);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn magnitude_db_hz(&self, freq_hz: f64, sample_rate_hz: f64) -> FilterResult<f64> {
        Ok(mag_to_db(self.magnitude_hz(freq_hz, sample_rate_hz)?))
    }

    /// Phase response $\arg H(e^{j\omega})$ in radians, as principal value in $(-\pi, \pi]$.
///
/// # Examples
///
/// ```
/// use filter_design::DigitalZpk;
/// use num_complex::Complex64;
/// // H(z) = 0.25 (z + 1) / (z - 0.5), unity gain at DC
/// let h = DigitalZpk::new(vec![Complex64::new(-1.0, 0.0)], vec![Complex64::new(0.5, 0.0)], 0.25)?;
/// assert!(h.phase_rad(0.0).abs() < 1e-12);
/// assert!(h.phase_rad(0.1).abs() < std::f64::consts::PI);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn phase_rad(&self, omega: f64) -> f64 {
        self.freq_response(omega).arg()
    }

    /// Phase response $\arg H(e^{j\omega})$ in degrees, as principal value in $(-180^\circ, 180^\circ]$.
///
/// # Examples
///
/// ```
/// use filter_design::DigitalZpk;
/// use num_complex::Complex64;
/// // H(z) = 0.25 (z + 1) / (z - 0.5), unity gain at DC
/// let h = DigitalZpk::new(vec![Complex64::new(-1.0, 0.0)], vec![Complex64::new(0.5, 0.0)], 0.25)?;
/// assert!(h.phase_deg(0.0).abs() < 1e-9);
/// assert!((h.phase_deg(0.1) - h.phase_rad(0.1).to_degrees()).abs() < 1e-9);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn phase_deg(&self, omega: f64) -> f64 {
        self.phase_rad(omega).to_degrees()
    }

    /// Phase response $\arg H(e^{j 2\pi f / f_s})$ in radians.
///
/// # Examples
///
/// ```
/// use filter_design::DigitalZpk;
/// use num_complex::Complex64;
/// // H(z) = 0.25 (z + 1) / (z - 0.5), unity gain at DC
/// let h = DigitalZpk::new(vec![Complex64::new(-1.0, 0.0)], vec![Complex64::new(0.5, 0.0)], 0.25)?;
/// assert!(h.phase_rad_hz(0.0, 48_000.0)?.abs() < 1e-12);
/// let w = std::f64::consts::TAU * 1_000.0 / 48_000.0;
/// assert!((h.phase_rad_hz(1_000.0, 48_000.0)? - h.phase_rad(w)).abs() < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn phase_rad_hz(&self, freq_hz: f64, sample_rate_hz: f64) -> FilterResult<f64> {
        Ok(self.freq_response_hz(freq_hz, sample_rate_hz)?.arg())
    }

    /// Phase response $\arg H(e^{j 2\pi f / f_s})$ in degrees.
///
/// # Examples
///
/// ```
/// use filter_design::DigitalZpk;
/// use num_complex::Complex64;
/// // H(z) = 0.25 (z + 1) / (z - 0.5), unity gain at DC
/// let h = DigitalZpk::new(vec![Complex64::new(-1.0, 0.0)], vec![Complex64::new(0.5, 0.0)], 0.25)?;
/// assert!(h.phase_deg_hz(0.0, 48_000.0)?.abs() < 1e-9);
/// let w = std::f64::consts::TAU * 1_000.0 / 48_000.0;
/// assert!((h.phase_deg_hz(1_000.0, 48_000.0)? - h.phase_deg(w)).abs() < 1e-9);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn phase_deg_hz(&self, freq_hz: f64, sample_rate_hz: f64) -> FilterResult<f64> {
        Ok(self
            .freq_response_hz(freq_hz, sample_rate_hz)?
            .arg()
            .to_degrees())
    }

    /// Analytic group delay $\tau_g(\omega)$ in samples.
    ///
    /// $$\tau_{g,\text{samples}}(\omega) = \sum_{p \in \text{Poles}} \operatorname{Re}\!\left\{\frac{z}{z - p}\right\} - \sum_{q \in \text{Zeros}} \operatorname{Re}\!\left\{\frac{z}{z - q}\right\}, \quad z = e^{j\omega}.$$
    ///
    /// When a zero is hit exactly on the unit circle (e.g. $z = -1$ at Nyquist),
    /// the analytic limit `0.5` is used to avoid `NaN`.
///
/// # Examples
///
/// ```
/// use filter_design::DigitalZpk;
/// use num_complex::Complex64;
/// // H(z) = 0.25 (z + 1) / (z - 0.5), unity gain at DC
/// let h = DigitalZpk::new(vec![Complex64::new(-1.0, 0.0)], vec![Complex64::new(0.5, 0.0)], 0.25)?;
/// // Pole contributes 2 samples, zero at z = -1 subtracts 0.5 at DC.
/// assert!((h.group_delay_samples(0.0) - 1.5).abs() < 1e-9);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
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

    /// Analytic group delay $\tau_g(f)$ in seconds at frequency $f$ and sampling rate $f_s$ in $\text{Hz}$.
///
/// # Examples
///
/// ```
/// use filter_design::DigitalZpk;
/// use num_complex::Complex64;
/// // H(z) = 0.25 (z + 1) / (z - 0.5), unity gain at DC
/// let h = DigitalZpk::new(vec![Complex64::new(-1.0, 0.0)], vec![Complex64::new(0.5, 0.0)], 0.25)?;
/// let tau = h.group_delay_seconds(0.0, 48_000.0)?;
/// assert!((tau - 1.5 / 48_000.0).abs() < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn group_delay_seconds(&self, freq_hz: f64, sample_rate_hz: f64) -> FilterResult<f64> {
        let omega = digital_freq_to_omega(freq_hz, sample_rate_hz)?;
        Ok(self.group_delay_samples(omega) / sample_rate_hz)
    }

    /// Evaluates the complex frequency response $H(e^{j\omega})$ on a vector of normalised angular frequencies ($\text{rad/sample}$).
///
/// # Examples
///
/// ```
/// use filter_design::DigitalZpk;
/// use num_complex::Complex64;
/// // H(z) = 0.25 (z + 1) / (z - 0.5), unity gain at DC
/// let h = DigitalZpk::new(vec![Complex64::new(-1.0, 0.0)], vec![Complex64::new(0.5, 0.0)], 0.25)?;
/// let r = h.freqz(&[0.0, std::f64::consts::PI]);
/// assert_eq!(r.len(), 2);
/// assert!((r[0].norm() - 1.0).abs() < 1e-12);
/// assert!(r[1].norm() < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn freqz(&self, omegas: &[f64]) -> Vec<Complex64> {
        omegas.iter().map(|&w| self.freq_response(w)).collect()
    }

    /// Evaluates the complex frequency response $H(e^{j 2\pi f / f_s})$ on a vector of frequencies ($\text{Hz}$).
///
/// # Examples
///
/// ```
/// use filter_design::DigitalZpk;
/// use num_complex::Complex64;
/// // H(z) = 0.25 (z + 1) / (z - 0.5), unity gain at DC
/// let h = DigitalZpk::new(vec![Complex64::new(-1.0, 0.0)], vec![Complex64::new(0.5, 0.0)], 0.25)?;
/// let r = h.freqz_hz(&[0.0, 24_000.0], 48_000.0)?;
/// assert_eq!(r.len(), 2);
/// assert!((r[0].norm() - 1.0).abs() < 1e-12);
/// assert!(r[1].norm() < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn freqz_hz(&self, freqs_hz: &[f64], sample_rate_hz: f64) -> FilterResult<Vec<Complex64>> {
        freqs_hz
            .iter()
            .map(|&f| self.freq_response_hz(f, sample_rate_hz))
            .collect()
    }

    /// Converts this digital transfer function into [`crate::tf::DigitalTf`] (`zpk2tf`).
///
/// # Examples
///
/// ```
/// use filter_design::DigitalZpk;
/// use num_complex::Complex64;
/// // H(z) = 0.25 (z + 1) / (z - 0.5), unity gain at DC
/// let h = DigitalZpk::new(vec![Complex64::new(-1.0, 0.0)], vec![Complex64::new(0.5, 0.0)], 0.25)?;
/// let tf = h.to_tf()?;
/// assert!((tf.b()[0] - 0.25).abs() < 1e-12);
/// assert!((tf.b()[1] - 0.25).abs() < 1e-12);
/// assert!((tf.a()[1] + 0.5).abs() < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn to_tf(&self) -> FilterResult<crate::tf::DigitalTf> {
        crate::tf::DigitalTf::from_zpk(self)
    }
}

/// Removes $2\pi$ jumps in a phase curve (radians) by cumulative unwrapping.
///
/// # Examples
///
/// ```
/// use filter_design::unwrap_phase_rad;
/// use std::f64::consts::PI;
///
/// // A phase ramp that wrapped from +pi to -pi + 0.2.
/// let mut p = [3.0, 3.1, -3.0, -2.9];
/// unwrap_phase_rad(&mut p);
/// assert!(p.windows(2).all(|w| (w[1] - w[0]).abs() < PI));
/// assert!(p[3] > p[2] && p[2] > p[1]);
/// ```
pub fn unwrap_phase_rad(phases: &mut [f64]) {
    unwrap_phase_period(phases, PI, TAU);
}

/// Removes $360^\circ$ jumps in a phase curve (degrees) by cumulative unwrapping.
///
/// # Examples
///
/// ```
/// use filter_design::unwrap_phase_deg;
///
/// let mut p = [170.0, 179.0, -178.0, -170.0];
/// unwrap_phase_deg(&mut p);
/// assert!((p[2] - 182.0).abs() < 1e-9);
/// assert!((p[3] - 190.0).abs() < 1e-9);
/// ```
pub fn unwrap_phase_deg(phases: &mut [f64]) {
    unwrap_phase_period(phases, 180.0, 360.0);
}

/// Creates a logarithmically equidistant frequency grid `[f_start_hz ..= f_end_hz]`
/// with exactly `num_points` ($\ge 2$) points.
///
/// # Examples
///
/// ```
/// use filter_design::log_freq_grid;
///
/// let g = log_freq_grid(20.0, 20_000.0, 4)?;
/// assert_eq!(g.len(), 4);
/// assert!((g[0] - 20.0).abs() < 1e-9);
/// assert!((g[1] - 200.0).abs() < 1e-6);
/// assert!((g[2] - 2_000.0).abs() < 1e-5);
/// assert!((g[3] - 20_000.0).abs() < 1e-9);
/// // Fewer than two points or reversed edges are rejected.
/// assert!(log_freq_grid(20.0, 20_000.0, 1).is_err());
/// assert!(log_freq_grid(100.0, 10.0, 8).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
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

/// Validates the sampling rate $f_s > 0$ and the digital frequency $f \in [0, f_s/2]$
/// and converts it uniformly for `DigitalZpk`, `SosFilter` and `FirFilter` to $\omega = 2\pi f / f_s$.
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

/// Splits a real-coefficient root set into complex-conjugate pairs (positive
/// imaginary parts only) and real roots.
///
/// Returns [`FilterError::InvalidCoefficients`] if complex roots do not
/// occur in conjugate pairs.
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
            context: "non-conjugate complex roots",
        });
    }

    // Match each upper-half-plane root greedily to its closest conjugate partner
    // in `neg` so pairs sharing an equal real part (e.g. j*omega stopband zeros
    // perturbed by ±1 ULP) never cross-pair under lexicographic sorting.
    pos.sort_by(|a, b| a.re.total_cmp(&b.re).then_with(|| a.im.total_cmp(&b.im)));
    let mut used = vec![false; neg.len()];

    let mut pairs = Vec::with_capacity(pos.len());
    for p in pos {
        let mut best_j = None;
        let mut best_dist = f64::INFINITY;
        for (j, &n) in neg.iter().enumerate() {
            if used[j] {
                continue;
            }
            let d = (p - n.conj()).norm();
            if d < best_dist {
                best_dist = d;
                best_j = Some(j);
            }
        }
        let Some(j) = best_j else {
            return Err(FilterError::InvalidCoefficients {
                context: "non-conjugate complex roots",
            });
        };
        let n = neg[j];
        if best_dist > 1e-6 * (1.0 + p.norm()) {
            return Err(FilterError::InvalidCoefficients {
                context: "non-conjugate complex roots",
            });
        }
        used[j] = true;
        pairs.push(Complex64::new(0.5 * (p.re + n.re), 0.5 * (p.im - n.im)));
    }

    Ok((pairs, reals))
}

/// Converts a linear magnitude to decibels ($20 \log_{10}(\text{mag})$).
///
/// Non-positive values are mapped to `-inf` (`f64::NEG_INFINITY`).
///
/// # Examples
///
/// ```
/// use filter_design::mag_to_db;
///
/// assert!((mag_to_db(1.0)).abs() < 1e-12);
/// assert!((mag_to_db(10.0) - 20.0).abs() < 1e-12);
/// assert_eq!(mag_to_db(0.0), f64::NEG_INFINITY);
/// ```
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
        // System with a conjugate pole pair and imaginary stopband zeros (similar to Cauer).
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

        // An exact hit on a j*omega zero must not yield NaN.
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

        // Exact hits on z = +1 (omega = 0) and z = -1 (omega = pi) stay finite.
        assert!(sys.group_delay_samples(0.0).is_finite());
        assert!(sys.group_delay_samples(PI).is_finite());
        assert_abs_diff_eq!(
            sys.group_delay_seconds(1_000.0, 48_000.0).unwrap(),
            sys.group_delay_samples(TAU * 1_000.0 / 48_000.0) / 48_000.0,
            epsilon = 1e-15
        );

        // Frequency range check: [0, fs/2] is valid; negative / > Nyquist / NaN is rejected.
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

    #[test]
    fn split_conjugate_pairs_handles_equal_real_parts_with_ulp_jitter() {
        let roots = [
            Complex64::new(-1e-16, 2.0),
            Complex64::new(1e-16, -2.0),
            Complex64::new(0.0, 5.0),
            Complex64::new(0.0, -5.0),
            Complex64::new(-3.0, 0.0),
        ];
        let (pairs, reals) = split_conjugate_pairs(&roots).unwrap();
        assert_eq!(reals, vec![-3.0]);
        assert_eq!(pairs.len(), 2);
        let mut ims: Vec<f64> = pairs.iter().map(|c| c.im).collect();
        ims.sort_by(|a, b| a.total_cmp(b));
        assert_abs_diff_eq!(ims[0], 2.0, epsilon = 1e-14);
        assert_abs_diff_eq!(ims[1], 5.0, epsilon = 1e-14);

        // Unpaired complex root must still fail.
        assert!(split_conjugate_pairs(&[Complex64::new(-1.0, 2.0)]).is_err());
    }
}
