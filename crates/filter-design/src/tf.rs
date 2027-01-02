//! Transfer-function (`TF`) representations in the $s$- and $z$-domains as well as
//! converters between `TF`, `ZPK` and `SOS` (analogous to `scipy.signal.zpk2tf`, `tf2zpk`,
//! `tf2sos`, `sos2zpk`, `sos2tf`, `freqs`, `freqz`).

use core::f64::consts::TAU;
use num_complex::Complex64;

use crate::digital::sos::SosFilter;
use crate::digital::zpk2sos::SosPairing;
use crate::error::{FilterError, FilterResult};
use crate::lti::{analog_impulse_response_at, analog_step_response_at, default_time_grid};
use crate::math::poly::Poly;
#[allow(unused_imports)]
use crate::prelude::*;
use crate::zpk::{
    AnalogZpk, DigitalZpk, digital_freq_to_omega, mag_to_db, split_conjugate_pairs,
};

/// Expands a real-coefficient root set into a real polynomial after validating
/// complex-conjugate symmetry via [`split_conjugate_pairs`].
fn real_poly_from_roots(roots: &[Complex64]) -> FilterResult<Poly> {
    let (pairs, reals) = split_conjugate_pairs(roots)?;
    let mut coeffs = vec![1.0_f64];
    for r in reals {
        let mut next = vec![0.0_f64; coeffs.len() + 1];
        for (i, &c) in coeffs.iter().enumerate() {
            next[i] -= r * c;
            next[i + 1] += c;
        }
        coeffs = next;
    }
    for c in pairs {
        let c0 = c.norm_sqr();
        let c1 = -2.0 * c.re;
        let mut next = vec![0.0_f64; coeffs.len() + 2];
        for (i, &v) in coeffs.iter().enumerate() {
            next[i] += c0 * v;
            next[i + 1] += c1 * v;
            next[i + 2] += v;
        }
        coeffs = next;
    }
    Ok(Poly::new(coeffs))
}

#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
struct TfSerde {
    b: Vec<f64>,
    a: Vec<f64>,
}

#[cfg(feature = "serde")]
impl From<AnalogTf> for TfSerde {
    fn from(v: AnalogTf) -> Self {
        Self {
            b: v.num.coeffs().to_vec(),
            a: v.den.coeffs().to_vec(),
        }
    }
}

#[cfg(feature = "serde")]
impl TryFrom<TfSerde> for AnalogTf {
    type Error = FilterError;

    fn try_from(v: TfSerde) -> FilterResult<Self> {
        Self::from_ascending(&v.b, &v.a)
    }
}

#[cfg(feature = "serde")]
impl From<DigitalTf> for TfSerde {
    fn from(v: DigitalTf) -> Self {
        Self {
            b: v.b_poly.coeffs().to_vec(),
            a: v.a_poly.coeffs().to_vec(),
        }
    }
}

#[cfg(feature = "serde")]
impl TryFrom<TfSerde> for DigitalTf {
    type Error = FilterError;

    fn try_from(v: TfSerde) -> FilterResult<Self> {
        Self::new(v.b, v.a)
    }
}

/// Analog rational transfer function $H(s) = B(s) / A(s)$ with a monic denominator polynomial.
///
/// Numerator and denominator are stored internally as [`Poly`] in **ascending** powers of $s$
/// (`[c_0, c_1, ..., c_n]`).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(try_from = "TfSerde", into = "TfSerde"))]
pub struct AnalogTf {
    num: Poly,
    den: Poly,
}

impl AnalogTf {
    /// Creates a validated analog transfer function from numerator and denominator polynomials
    /// in ascending powers of $s$ and normalises it to a monic denominator.
///
/// # Examples
///
/// ```
/// use filter_design::AnalogTf;
/// use filter_design::math::poly::Poly;
///
/// // 2 / (2 + 2 s) is normalised to a monic denominator: 1 / (1 + s)
/// let h = AnalogTf::new(Poly::new(vec![2.0]), Poly::new(vec![2.0, 2.0]))?;
/// assert!((h.a_asc()[0] - 1.0).abs() < 1e-12);
/// assert!((h.a_asc()[1] - 1.0).abs() < 1e-12);
/// // A zero denominator is rejected.
/// assert!(AnalogTf::new(Poly::new(vec![1.0]), Poly::new(vec![0.0])).is_err());
/// // An improper transfer function (numerator degree > denominator degree) is rejected.
/// assert!(AnalogTf::new(Poly::new(vec![0.0, 0.0, 1.0]), Poly::new(vec![1.0, 1.0])).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn new(num: Poly, den: Poly) -> FilterResult<Self> {
        if den.is_zero() {
            return Err(FilterError::DegeneratePolynomial {
                context: "AnalogTf::new: zero denominator polynomial",
            });
        }
        if !num.coeffs().iter().chain(den.coeffs()).all(|c| c.is_finite()) {
            return Err(FilterError::InvalidCoefficients {
                context: "AnalogTf::new",
            });
        }
        if !num.is_zero() && num.degree() > den.degree() {
            return Err(FilterError::ImproperTransferFunction {
                num_zeros: num.degree(),
                num_poles: den.degree(),
            });
        }
        let inv_lead = 1.0 / den.leading_coeff();
        Ok(Self {
            num: num.scale(inv_lead),
            den: den.scale(inv_lead),
        })
    }

    /// Creates an analog transfer function from ascending coefficients `[c_0, ..., c_n]`.
///
/// # Examples
///
/// ```
/// use filter_design::AnalogTf;
/// let h = AnalogTf::from_ascending(&[1.0], &[1.0, 1.0])?; // H(s) = 1 / (1 + s)
/// assert_eq!(h.order(), 1);
/// assert!((h.eval_s(num_complex::Complex64::new(0.0, 0.0)).re - 1.0).abs() < 1e-12);
/// assert!(AnalogTf::from_ascending(&[], &[1.0]).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn from_ascending(b_asc: &[f64], a_asc: &[f64]) -> FilterResult<Self> {
        if b_asc.is_empty() || a_asc.is_empty() {
            return Err(FilterError::InvalidCoefficients {
                context: "AnalogTf::from_ascending",
            });
        }
        Self::new(Poly::new(b_asc.to_vec()), Poly::new(a_asc.to_vec()))
    }

    /// Creates an analog transfer function from descending coefficients `[c_n, ..., c_0]`
    /// (convention of `scipy.signal.freqs` / MATLAB).
///
/// # Examples
///
/// ```
/// use filter_design::AnalogTf;
///
/// // H(s) = (s + 2) / (s^2 + 3 s + 2), highest power first.
/// let h = AnalogTf::from_descending(&[1.0, 2.0], &[1.0, 3.0, 2.0])?;
/// assert_eq!(h.order(), 2);
/// assert!((h.a_asc()[0] - 2.0).abs() < 1e-12);
/// assert!((h.b_asc()[0] - 2.0).abs() < 1e-12);
/// assert!(AnalogTf::from_descending(&[1.0], &[]).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn from_descending(b_desc: &[f64], a_desc: &[f64]) -> FilterResult<Self> {
        if b_desc.is_empty() || a_desc.is_empty() {
            return Err(FilterError::InvalidCoefficients {
                context: "AnalogTf::from_descending",
            });
        }
        let b_asc: Vec<f64> = b_desc.iter().copied().rev().collect();
        let a_asc: Vec<f64> = a_desc.iter().copied().rev().collect();
        Self::new(Poly::new(b_asc), Poly::new(a_asc))
    }

    /// Converts an [`AnalogZpk`] transfer function into an [`AnalogTf`] (`zpk2tf`).
///
/// # Examples
///
/// ```
/// use filter_design::{AnalogTf, buttap};
///
/// let tf = AnalogTf::from_zpk(&buttap(2)?)?;
/// // Butterworth N = 2: s^2 + sqrt(2) s + 1
/// assert!((tf.a_asc()[0] - 1.0).abs() < 1e-12);
/// assert!((tf.a_asc()[1] - 2.0_f64.sqrt()).abs() < 1e-12);
/// assert!((tf.a_asc()[2] - 1.0).abs() < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn from_zpk(zpk: &AnalogZpk) -> FilterResult<Self> {
        let num = real_poly_from_roots(zpk.zeros())?.scale(zpk.gain());
        let den = real_poly_from_roots(zpk.poles())?;
        Self::new(num, den)
    }

    /// Numerator polynomial $B(s)$ in ascending powers of $s$.
///
/// # Examples
///
/// ```
/// use filter_design::AnalogTf;
/// let h = AnalogTf::from_ascending(&[1.0], &[1.0, 1.0])?; // H(s) = 1 / (1 + s)
/// assert_eq!(h.num().coeffs(), &[1.0]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    #[inline]
    pub fn num(&self) -> &Poly {
        &self.num
    }

    /// Normalised denominator polynomial $A(s)$ in ascending powers of $s$.
///
/// # Examples
///
/// ```
/// use filter_design::AnalogTf;
/// let h = AnalogTf::from_ascending(&[1.0], &[1.0, 1.0])?; // H(s) = 1 / (1 + s)
/// assert_eq!(h.den().coeffs(), &[1.0, 1.0]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    #[inline]
    pub fn den(&self) -> &Poly {
        &self.den
    }

    /// Numerator coefficients in ascending power order.
///
/// # Examples
///
/// ```
/// use filter_design::AnalogTf;
/// let h = AnalogTf::from_ascending(&[1.0], &[1.0, 1.0])?; // H(s) = 1 / (1 + s)
/// assert_eq!(h.b_asc(), &[1.0]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    #[inline]
    pub fn b_asc(&self) -> &[f64] {
        self.num.coeffs()
    }

    /// Denominator coefficients in ascending power order.
///
/// # Examples
///
/// ```
/// use filter_design::AnalogTf;
/// let h = AnalogTf::from_ascending(&[1.0], &[1.0, 1.0])?; // H(s) = 1 / (1 + s)
/// assert_eq!(h.a_asc(), &[1.0, 1.0]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    #[inline]
    pub fn a_asc(&self) -> &[f64] {
        self.den.coeffs()
    }

    /// Returns `(b_desc, a_desc)` in descending power order (SciPy convention).
///
/// # Examples
///
/// ```
/// use filter_design::AnalogTf;
///
/// let h = AnalogTf::from_ascending(&[2.0], &[2.0, 3.0, 1.0])?; // 2 / (s^2 + 3 s + 2)
/// let (b, a) = h.to_descending();
/// assert!((a[0] - 1.0).abs() < 1e-12); // monic
/// assert!((a[1] - 3.0).abs() < 1e-12);
/// assert!((a[2] - 2.0).abs() < 1e-12);
/// assert!((b.last().copied().unwrap_or(0.0) - 2.0).abs() < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn to_descending(&self) -> (Vec<f64>, Vec<f64>) {
        (
            self.num.coeffs().iter().copied().rev().collect(),
            self.den.coeffs().iter().copied().rev().collect(),
        )
    }

    /// Filter order (degree of the denominator polynomial).
///
/// # Examples
///
/// ```
/// use filter_design::AnalogTf;
/// let h = AnalogTf::from_ascending(&[1.0], &[1.0, 1.0])?; // H(s) = 1 / (1 + s)
/// assert_eq!(h.order(), 1);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    #[inline]
    pub fn order(&self) -> usize {
        self.den.degree()
    }

    /// Converts this transfer function into an [`AnalogZpk`] via polynomial root finding (`tf2zpk`).
///
/// # Examples
///
/// ```
/// use filter_design::AnalogTf;
/// let h = AnalogTf::from_ascending(&[1.0], &[1.0, 1.0])?; // H(s) = 1 / (1 + s)
/// let z = h.to_zpk()?;
/// assert!(z.zeros().is_empty());
/// assert_eq!(z.poles().len(), 1);
/// assert!((z.poles()[0].re + 1.0).abs() < 1e-9);
/// assert!((z.gain() - 1.0).abs() < 1e-9);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn to_zpk(&self) -> FilterResult<AnalogZpk> {
        let poles = if self.den.degree() == 0 {
            Vec::new()
        } else {
            self.den.roots()?
        };
        if self.num.is_zero() {
            return AnalogZpk::new(Vec::new(), poles, 0.0);
        }
        let gain = self.num.leading_coeff();
        let zeros = if self.num.degree() == 0 {
            Vec::new()
        } else {
            self.num.roots()?
        };
        AnalogZpk::new(zeros, poles, gain)
    }

    /// Checks via the poles whether all poles lie strictly in the left $s$-half-plane.
///
/// # Examples
///
/// ```
/// use filter_design::AnalogTf;
/// let h = AnalogTf::from_ascending(&[1.0], &[1.0, 1.0])?; // H(s) = 1 / (1 + s)
/// assert!(h.is_stable()?);
/// let unstable = AnalogTf::from_ascending(&[1.0], &[-1.0, 1.0])?; // pole at s = +1
/// assert!(!unstable.is_stable()?);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn is_stable(&self) -> FilterResult<bool> {
        Ok(self.to_zpk()?.is_stable())
    }

    /// Evaluates $H(s)$ directly using Horner's scheme.
///
/// # Examples
///
/// ```
/// use filter_design::AnalogTf;
/// let h = AnalogTf::from_ascending(&[1.0], &[1.0, 1.0])?; // H(s) = 1 / (1 + s)
/// use num_complex::Complex64;
/// assert!((h.eval_s(Complex64::new(1.0, 0.0)).re - 0.5).abs() < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn eval_s(&self, s: Complex64) -> Complex64 {
        self.num.eval_complex(s) / self.den.eval_complex(s)
    }

    /// Complex frequency response $H(j\omega)$ at angular frequency $\omega$ ($\text{rad/s}$).
///
/// # Examples
///
/// ```
/// use filter_design::AnalogTf;
/// let h = AnalogTf::from_ascending(&[1.0], &[1.0, 1.0])?; // H(s) = 1 / (1 + s)
/// let r = h.freq_response_omega(1.0); // 1 / (1 + j)
/// assert!((r.re - 0.5).abs() < 1e-12 && (r.im + 0.5).abs() < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn freq_response_omega(&self, omega: f64) -> Complex64 {
        self.eval_s(Complex64::new(0.0, omega))
    }

    /// Complex frequency response $H(j 2\pi f)$ at frequency $f$ ($\text{Hz}$).
///
/// # Examples
///
/// ```
/// use filter_design::AnalogTf;
/// let h = AnalogTf::from_ascending(&[1.0], &[1.0, 1.0])?; // H(s) = 1 / (1 + s)
/// let f = 1.0 / std::f64::consts::TAU; // 1 rad/s in Hz
/// assert!((h.freq_response_hz(f).norm() - 0.5_f64.sqrt()).abs() < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn freq_response_hz(&self, freq_hz: f64) -> Complex64 {
        self.freq_response_omega(TAU * freq_hz)
    }

    /// Linear magnitude $|H(j\omega)|$.
///
/// # Examples
///
/// ```
/// use filter_design::AnalogTf;
/// let h = AnalogTf::from_ascending(&[1.0], &[1.0, 1.0])?; // H(s) = 1 / (1 + s)
/// assert!((h.magnitude_omega(1.0) - 0.5_f64.sqrt()).abs() < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn magnitude_omega(&self, omega: f64) -> f64 {
        self.freq_response_omega(omega).norm()
    }

    /// Linear magnitude $|H(j 2\pi f)|$.
///
/// # Examples
///
/// ```
/// use filter_design::AnalogTf;
/// let h = AnalogTf::from_ascending(&[1.0], &[1.0, 1.0])?; // H(s) = 1 / (1 + s)
/// let f = 1.0 / std::f64::consts::TAU; // 1 rad/s in Hz
/// assert!((h.magnitude_hz(f) - 0.5_f64.sqrt()).abs() < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn magnitude_hz(&self, freq_hz: f64) -> f64 {
        self.freq_response_hz(freq_hz).norm()
    }

    /// Magnitude response $20 \log_{10}|H(j\omega)|$ in dB.
///
/// # Examples
///
/// ```
/// use filter_design::AnalogTf;
/// let h = AnalogTf::from_ascending(&[1.0], &[1.0, 1.0])?; // H(s) = 1 / (1 + s)
/// assert!((h.magnitude_db_omega(1.0) + 3.0103).abs() < 1e-3);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn magnitude_db_omega(&self, omega: f64) -> f64 {
        mag_to_db(self.magnitude_omega(omega))
    }

    /// Magnitude response $20 \log_{10}|H(j 2\pi f)|$ in dB.
///
/// # Examples
///
/// ```
/// use filter_design::AnalogTf;
/// let h = AnalogTf::from_ascending(&[1.0], &[1.0, 1.0])?; // H(s) = 1 / (1 + s)
/// let f = 1.0 / std::f64::consts::TAU; // 1 rad/s in Hz
/// assert!((h.magnitude_db_hz(f) + 3.0103).abs() < 1e-3);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn magnitude_db_hz(&self, freq_hz: f64) -> f64 {
        mag_to_db(self.magnitude_hz(freq_hz))
    }

    /// Phase response $\arg H(j\omega)$ in radians.
///
/// # Examples
///
/// ```
/// use filter_design::AnalogTf;
/// let h = AnalogTf::from_ascending(&[1.0], &[1.0, 1.0])?; // H(s) = 1 / (1 + s)
/// assert!((h.phase_rad_omega(1.0) + std::f64::consts::FRAC_PI_4).abs() < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn phase_rad_omega(&self, omega: f64) -> f64 {
        self.freq_response_omega(omega).arg()
    }

    /// Phase response $\arg H(j 2\pi f)$ in degrees.
///
/// # Examples
///
/// ```
/// use filter_design::AnalogTf;
/// let h = AnalogTf::from_ascending(&[1.0], &[1.0, 1.0])?; // H(s) = 1 / (1 + s)
/// let f = 1.0 / std::f64::consts::TAU; // 1 rad/s in Hz
/// assert!((h.phase_deg_hz(f) + 45.0).abs() < 1e-9);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn phase_deg_hz(&self, freq_hz: f64) -> f64 {
        self.freq_response_hz(freq_hz).arg().to_degrees()
    }

    /// Batch evaluation of $H(j\omega)$ for a vector of angular frequencies ($\text{rad/s}$).
///
/// # Examples
///
/// ```
/// use filter_design::AnalogTf;
/// let h = AnalogTf::from_ascending(&[1.0], &[1.0, 1.0])?; // H(s) = 1 / (1 + s)
/// let r = h.freqs_omega(&[0.0, 1.0]);
/// assert_eq!(r.len(), 2);
/// assert!((r[0].re - 1.0).abs() < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn freqs_omega(&self, omegas_rad_s: &[f64]) -> Vec<Complex64> {
        omegas_rad_s
            .iter()
            .map(|&w| self.freq_response_omega(w))
            .collect()
    }

    /// Batch evaluation of $H(j 2\pi f)$ for a vector of frequencies ($\text{Hz}$).
///
/// # Examples
///
/// ```
/// use filter_design::AnalogTf;
/// let h = AnalogTf::from_ascending(&[1.0], &[1.0, 1.0])?; // H(s) = 1 / (1 + s)
/// let r = h.freqs_hz(&[0.0, 10.0, 100.0]);
/// assert_eq!(r.len(), 3);
/// assert!(r[2].norm() < r[1].norm());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn freqs_hz(&self, freqs_hz: &[f64]) -> Vec<Complex64> {
        freqs_hz.iter().map(|&f| self.freq_response_hz(f)).collect()
    }

    /// Continuous impulse response $h(t)$ on an automatic time grid.
///
/// # Examples
///
/// ```
/// use filter_design::AnalogTf;
/// let h = AnalogTf::from_ascending(&[1.0], &[1.0, 1.0])?; // H(s) = 1 / (1 + s)
/// let (t, y) = h.impulse_response(32)?;
/// assert_eq!((t.len(), y.len()), (32, 32));
/// assert!(y.windows(2).all(|w| w[1] <= w[0] + 1e-12));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn impulse_response(&self, num_points: usize) -> FilterResult<(Vec<f64>, Vec<f64>)> {
        let zpk = self.to_zpk()?;
        let times = default_time_grid(zpk.poles(), num_points);
        let values = analog_impulse_response_at(&zpk, &times)?;
        Ok((times, values))
    }

    /// Continuous impulse response $h(t)$ at the time points `times_s`.
///
/// # Examples
///
/// ```
/// use filter_design::AnalogTf;
/// let h = AnalogTf::from_ascending(&[1.0], &[1.0, 1.0])?; // H(s) = 1 / (1 + s)
/// let y = h.impulse_response_at(&[0.0, 1.0])?;
/// assert!((y[0] - 1.0).abs() < 1e-9);
/// assert!((y[1] - (-1.0_f64).exp()).abs() < 1e-9);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn impulse_response_at(&self, times_s: &[f64]) -> FilterResult<Vec<f64>> {
        let zpk = self.to_zpk()?;
        analog_impulse_response_at(&zpk, times_s)
    }

    /// Continuous step response $s(t)$ on an automatic time grid.
///
/// # Examples
///
/// ```
/// use filter_design::AnalogTf;
/// let h = AnalogTf::from_ascending(&[1.0], &[1.0, 1.0])?; // H(s) = 1 / (1 + s)
/// let (t, y) = h.step_response(32)?;
/// assert_eq!(t.len(), y.len());
/// assert!(y.windows(2).all(|w| w[1] >= w[0] - 1e-12));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn step_response(&self, num_points: usize) -> FilterResult<(Vec<f64>, Vec<f64>)> {
        let zpk = self.to_zpk()?;
        let times = default_time_grid(zpk.poles(), num_points);
        let values = analog_step_response_at(&zpk, &times)?;
        Ok((times, values))
    }

    /// Continuous step response $s(t)$ at the time points `times_s`.
///
/// # Examples
///
/// ```
/// use filter_design::AnalogTf;
/// let h = AnalogTf::from_ascending(&[1.0], &[1.0, 1.0])?; // H(s) = 1 / (1 + s)
/// let y = h.step_response_at(&[0.0, 1.0])?;
/// assert!(y[0].abs() < 1e-9);
/// assert!((y[1] - (1.0 - (-1.0_f64).exp())).abs() < 1e-9);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn step_response_at(&self, times_s: &[f64]) -> FilterResult<Vec<f64>> {
        let zpk = self.to_zpk()?;
        analog_step_response_at(&zpk, times_s)
    }
}

/// Digital rational transfer function in $z^{-1}$ representation (`a[0] == 1.0`):
/// $$H(z) = \frac{b_0 + b_1 z^{-1} + \dots + b_M z^{-M}}{1 + a_1 z^{-1} + \dots + a_N z^{-N}}.$$
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(try_from = "TfSerde", into = "TfSerde"))]
pub struct DigitalTf {
    b_poly: Poly,
    a_poly: Poly,
}

impl DigitalTf {
    /// Creates a validated digital transfer function normalised to `a[0] = 1.0`.
///
/// # Examples
///
/// ```
/// use filter_design::DigitalTf;
///
/// // a[0] = 2 is normalised to 1.
/// let h = DigitalTf::new(vec![1.0, 1.0], vec![2.0, -1.0])?;
/// assert_eq!(h.a(), &[1.0, -0.5]);
/// assert_eq!(h.b(), &[0.5, 0.5]);
/// // a[0] = 0 and empty coefficient lists are rejected.
/// assert!(DigitalTf::new(vec![1.0], vec![0.0, 1.0]).is_err());
/// assert!(DigitalTf::new(vec![], vec![1.0]).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn new(b: Vec<f64>, a: Vec<f64>) -> FilterResult<Self> {
        if b.is_empty() || a.is_empty() || !b.iter().chain(&a).all(|c| c.is_finite()) || a[0] == 0.0
        {
            return Err(FilterError::InvalidCoefficients {
                context: "DigitalTf::new",
            });
        }
        let inv_a0 = 1.0 / a[0];
        let b_norm: Vec<f64> = b.into_iter().map(|c| c * inv_a0).collect();
        let mut a_norm: Vec<f64> = a.into_iter().map(|c| c * inv_a0).collect();
        a_norm[0] = 1.0;
        Ok(Self {
            b_poly: Poly::new(b_norm),
            a_poly: Poly::new(a_norm),
        })
    }

    /// Creates a digital transfer function from two polynomials in $q = z^{-1}$.
///
/// # Examples
///
/// ```
/// use filter_design::DigitalTf;
/// use filter_design::math::poly::Poly;
///
/// let h = DigitalTf::from_polys(Poly::new(vec![0.25, 0.25]), Poly::new(vec![1.0, -0.5]))?;
/// assert_eq!(h.order(), 1);
/// assert_eq!(h.b(), &[0.25, 0.25]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn from_polys(b_poly: Poly, a_poly: Poly) -> FilterResult<Self> {
        Self::new(b_poly.coeffs().to_vec(), a_poly.coeffs().to_vec())
    }

    /// Converts a [`DigitalZpk`] transfer function into a [`DigitalTf`] (`zpk2tf`).
///
/// # Examples
///
/// ```
/// use filter_design::{DigitalTf, DigitalZpk};
/// use num_complex::Complex64;
///
/// let z = DigitalZpk::new(vec![Complex64::new(-1.0, 0.0)], vec![Complex64::new(0.5, 0.0)], 0.25)?;
/// let h = DigitalTf::from_zpk(&z)?;
/// assert!((h.b()[0] - 0.25).abs() < 1e-12);
/// assert!((h.b()[1] - 0.25).abs() < 1e-12);
/// assert!((h.a()[1] + 0.5).abs() < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn from_zpk(zpk: &DigitalZpk) -> FilterResult<Self> {
        let p_num_z = real_poly_from_roots(zpk.zeros())?.scale(zpk.gain());
        let p_den_z = real_poly_from_roots(zpk.poles())?;
        let n = p_num_z.degree().max(p_den_z.degree());

        let mut b = vec![0.0_f64; n + 1];
        for (i, &c) in p_num_z.coeffs().iter().enumerate() {
            b[n - i] = c;
        }
        let mut a = vec![0.0_f64; n + 1];
        for (i, &c) in p_den_z.coeffs().iter().enumerate() {
            a[n - i] = c;
        }
        Self::new(b, a)
    }

    /// Multiplies all sections of an [`SosFilter`] into a single [`DigitalTf`] (`sos2tf`).
///
/// # Examples
///
/// ```
/// use filter_design::DigitalTf;
/// // H(z) = 0.25 (1 + z^-1) / (1 - 0.5 z^-1)
/// let h = DigitalTf::new(vec![0.25, 0.25], vec![1.0, -0.5])?;
/// let sos = h.to_sos()?;
/// let back = DigitalTf::from_sos(&sos);
/// let w = 0.3;
/// assert!((back.magnitude(w) - h.magnitude(w)).abs() < 1e-9);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn from_sos(sos: &SosFilter) -> Self {
        sos2tf(sos)
    }

    /// Numerator coefficients `[b_0, b_1, ...]` in ascending $z^{-1}$ order.
///
/// # Examples
///
/// ```
/// use filter_design::DigitalTf;
/// // H(z) = 0.25 (1 + z^-1) / (1 - 0.5 z^-1)
/// let h = DigitalTf::new(vec![0.25, 0.25], vec![1.0, -0.5])?;
/// assert_eq!(h.b(), &[0.25, 0.25]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    #[inline]
    pub fn b(&self) -> &[f64] {
        self.b_poly.coeffs()
    }

    /// Normalised denominator coefficients `[1.0, a_1, ...]` in ascending $z^{-1}$ order.
///
/// # Examples
///
/// ```
/// use filter_design::DigitalTf;
/// // H(z) = 0.25 (1 + z^-1) / (1 - 0.5 z^-1)
/// let h = DigitalTf::new(vec![0.25, 0.25], vec![1.0, -0.5])?;
/// assert_eq!(h.a(), &[1.0, -0.5]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    #[inline]
    pub fn a(&self) -> &[f64] {
        self.a_poly.coeffs()
    }

    /// Numerator polynomial in $q = z^{-1}$.
///
/// # Examples
///
/// ```
/// use filter_design::DigitalTf;
/// // H(z) = 0.25 (1 + z^-1) / (1 - 0.5 z^-1)
/// let h = DigitalTf::new(vec![0.25, 0.25], vec![1.0, -0.5])?;
/// assert_eq!(h.num_poly().coeffs(), &[0.25, 0.25]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    #[inline]
    pub fn num_poly(&self) -> &Poly {
        &self.b_poly
    }

    /// Denominator polynomial in $q = z^{-1}$.
///
/// # Examples
///
/// ```
/// use filter_design::DigitalTf;
/// // H(z) = 0.25 (1 + z^-1) / (1 - 0.5 z^-1)
/// let h = DigitalTf::new(vec![0.25, 0.25], vec![1.0, -0.5])?;
/// assert_eq!(h.den_poly().coeffs(), &[1.0, -0.5]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    #[inline]
    pub fn den_poly(&self) -> &Poly {
        &self.a_poly
    }

    /// Filter order `max(deg(b), deg(a))`.
///
/// # Examples
///
/// ```
/// use filter_design::DigitalTf;
/// // H(z) = 0.25 (1 + z^-1) / (1 - 0.5 z^-1)
/// let h = DigitalTf::new(vec![0.25, 0.25], vec![1.0, -0.5])?;
/// assert_eq!(h.order(), 1);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    #[inline]
    pub fn order(&self) -> usize {
        self.b_poly.degree().max(self.a_poly.degree())
    }

    /// Converts this digital transfer function into a [`DigitalZpk`] via polynomial root finding (`tf2zpk`).
///
/// # Examples
///
/// ```
/// use filter_design::DigitalTf;
/// // H(z) = 0.25 (1 + z^-1) / (1 - 0.5 z^-1)
/// let h = DigitalTf::new(vec![0.25, 0.25], vec![1.0, -0.5])?;
/// let z = h.to_zpk()?;
/// assert_eq!(z.poles().len(), 1);
/// assert!((z.poles()[0].re - 0.5).abs() < 1e-9);
/// assert!((z.zeros()[0].re + 1.0).abs() < 1e-9);
/// assert!((z.gain() - 0.25).abs() < 1e-9);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn to_zpk(&self) -> FilterResult<DigitalZpk> {
        let n = self.order();
        let mut a_z = vec![0.0_f64; n + 1];
        for (k, &ak) in self.a_poly.coeffs().iter().enumerate() {
            a_z[n - k] = ak;
        }
        let p_den_z = Poly::new(a_z);
        let poles = if n == 0 {
            Vec::new()
        } else {
            p_den_z.roots()?
        };

        if self.b_poly.is_zero() {
            return DigitalZpk::new(Vec::new(), poles, 0.0);
        }

        let mut b_z = vec![0.0_f64; n + 1];
        for (k, &bk) in self.b_poly.coeffs().iter().enumerate() {
            b_z[n - k] = bk;
        }
        let p_num_z = Poly::new(b_z);
        let gain = p_num_z.leading_coeff();
        let zeros = if p_num_z.degree() == 0 {
            Vec::new()
        } else {
            p_num_z.roots()?
        };
        DigitalZpk::new(zeros, poles, gain)
    }

    /// Factors this transfer function into a stable [`SosFilter`] cascade (`tf2sos`).
///
/// # Examples
///
/// ```
/// use filter_design::DigitalTf;
/// // H(z) = 0.25 (1 + z^-1) / (1 - 0.5 z^-1)
/// let h = DigitalTf::new(vec![0.25, 0.25], vec![1.0, -0.5])?;
/// let sos = h.to_sos()?;
/// assert_eq!(sos.sections().len(), 1);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn to_sos(&self) -> FilterResult<SosFilter> {
        self.to_sos_with_pairing(SosPairing::Nearest)
    }

    /// Factors this transfer function into a stable [`SosFilter`] cascade according to `pairing`.
///
/// # Examples
///
/// ```
/// use filter_design::DigitalTf;
/// // H(z) = 0.25 (1 + z^-1) / (1 - 0.5 z^-1)
/// let h = DigitalTf::new(vec![0.25, 0.25], vec![1.0, -0.5])?;
/// use filter_design::SosPairing;
/// let sos = h.to_sos_with_pairing(SosPairing::KeepOdd)?;
/// assert_eq!(sos.sections().len(), 1);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn to_sos_with_pairing(&self, pairing: SosPairing) -> FilterResult<SosFilter> {
        SosFilter::from_digital_zpk_with_pairing(&self.to_zpk()?, pairing)
    }

    /// Checks via the poles whether all poles lie strictly inside the unit circle.
///
/// # Examples
///
/// ```
/// use filter_design::DigitalTf;
/// // H(z) = 0.25 (1 + z^-1) / (1 - 0.5 z^-1)
/// let h = DigitalTf::new(vec![0.25, 0.25], vec![1.0, -0.5])?;
/// assert!(h.is_stable()?);
/// let unstable = DigitalTf::new(vec![1.0], vec![1.0, -1.5])?;
/// assert!(!unstable.is_stable()?);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn is_stable(&self) -> FilterResult<bool> {
        Ok(self.to_zpk()?.is_stable())
    }

    /// Evaluates $H(z)$ for arbitrary $z \in \mathbb{C}$.
///
/// # Examples
///
/// ```
/// use filter_design::DigitalTf;
/// // H(z) = 0.25 (1 + z^-1) / (1 - 0.5 z^-1)
/// let h = DigitalTf::new(vec![0.25, 0.25], vec![1.0, -0.5])?;
/// use num_complex::Complex64;
/// assert!((h.eval_z(Complex64::new(1.0, 0.0)).re - 1.0).abs() < 1e-12);
/// assert!(h.eval_z(Complex64::new(-1.0, 0.0)).norm() < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn eval_z(&self, z: Complex64) -> Complex64 {
        if z.norm_sqr() == 0.0 {
            let n = self.order();
            let b_n = self.b_poly.coeffs().get(n).copied().unwrap_or(0.0);
            let a_n = self.a_poly.coeffs().get(n).copied().unwrap_or(0.0);
            return Complex64::new(b_n / a_n, 0.0);
        }
        let q = Complex64::new(1.0, 0.0) / z;
        self.b_poly.eval_complex(q) / self.a_poly.eval_complex(q)
    }

    /// Complex frequency response $H(e^{j\omega})$ at normalised angular frequency $\omega$ ($\text{rad/sample}$).
///
/// # Examples
///
/// ```
/// use filter_design::DigitalTf;
/// // H(z) = 0.25 (1 + z^-1) / (1 - 0.5 z^-1)
/// let h = DigitalTf::new(vec![0.25, 0.25], vec![1.0, -0.5])?;
/// assert!((h.freq_response(0.0).re - 1.0).abs() < 1e-12);
/// assert!(h.freq_response(std::f64::consts::PI).norm() < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn freq_response(&self, omega: f64) -> Complex64 {
        let (sin_w, cos_w) = omega.sin_cos();
        let q = Complex64::new(cos_w, -sin_w);
        self.b_poly.eval_complex(q) / self.a_poly.eval_complex(q)
    }

    /// Complex frequency response $H(e^{j 2\pi f / f_s})$ at frequency `freq_hz`.
///
/// # Examples
///
/// ```
/// use filter_design::DigitalTf;
/// // H(z) = 0.25 (1 + z^-1) / (1 - 0.5 z^-1)
/// let h = DigitalTf::new(vec![0.25, 0.25], vec![1.0, -0.5])?;
/// assert!((h.freq_response_hz(0.0, 48_000.0)?.re - 1.0).abs() < 1e-12);
/// assert!(h.freq_response_hz(30_000.0, 48_000.0).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn freq_response_hz(&self, freq_hz: f64, sample_rate_hz: f64) -> FilterResult<Complex64> {
        Ok(self.freq_response(digital_freq_to_omega(freq_hz, sample_rate_hz)?))
    }

    /// Linear magnitude $|H(e^{j\omega})|$.
///
/// # Examples
///
/// ```
/// use filter_design::DigitalTf;
/// // H(z) = 0.25 (1 + z^-1) / (1 - 0.5 z^-1)
/// let h = DigitalTf::new(vec![0.25, 0.25], vec![1.0, -0.5])?;
/// assert!((h.magnitude(0.0) - 1.0).abs() < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn magnitude(&self, omega: f64) -> f64 {
        self.freq_response(omega).norm()
    }

    /// Linear magnitude $|H(e^{j 2\pi f / f_s})|$.
///
/// # Examples
///
/// ```
/// use filter_design::DigitalTf;
/// // H(z) = 0.25 (1 + z^-1) / (1 - 0.5 z^-1)
/// let h = DigitalTf::new(vec![0.25, 0.25], vec![1.0, -0.5])?;
/// assert!((h.magnitude_hz(0.0, 48_000.0)? - 1.0).abs() < 1e-12);
/// assert!(h.magnitude_hz(24_000.0, 48_000.0)? < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn magnitude_hz(&self, freq_hz: f64, sample_rate_hz: f64) -> FilterResult<f64> {
        Ok(self.freq_response_hz(freq_hz, sample_rate_hz)?.norm())
    }

    /// Magnitude response $20\log_{10}|H(e^{j\omega})|$ in dB.
///
/// # Examples
///
/// ```
/// use filter_design::DigitalTf;
/// // H(z) = 0.25 (1 + z^-1) / (1 - 0.5 z^-1)
/// let h = DigitalTf::new(vec![0.25, 0.25], vec![1.0, -0.5])?;
/// assert!(h.magnitude_db(0.0).abs() < 1e-12);
/// assert!(h.magnitude_db(std::f64::consts::PI) < -200.0);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn magnitude_db(&self, omega: f64) -> f64 {
        mag_to_db(self.magnitude(omega))
    }

    /// Magnitude response $20\log_{10}|H(e^{j 2\pi f / f_s})|$ in dB.
///
/// # Examples
///
/// ```
/// use filter_design::DigitalTf;
/// // H(z) = 0.25 (1 + z^-1) / (1 - 0.5 z^-1)
/// let h = DigitalTf::new(vec![0.25, 0.25], vec![1.0, -0.5])?;
/// assert!(h.magnitude_db_hz(0.0, 48_000.0)?.abs() < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn magnitude_db_hz(&self, freq_hz: f64, sample_rate_hz: f64) -> FilterResult<f64> {
        Ok(mag_to_db(self.magnitude_hz(freq_hz, sample_rate_hz)?))
    }

    /// Phase in radians.
///
/// # Examples
///
/// ```
/// use filter_design::DigitalTf;
/// // H(z) = 0.25 (1 + z^-1) / (1 - 0.5 z^-1)
/// let h = DigitalTf::new(vec![0.25, 0.25], vec![1.0, -0.5])?;
/// assert!(h.phase_rad(0.0).abs() < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn phase_rad(&self, omega: f64) -> f64 {
        self.freq_response(omega).arg()
    }

    /// Phase in degrees.
///
/// # Examples
///
/// ```
/// use filter_design::DigitalTf;
/// // H(z) = 0.25 (1 + z^-1) / (1 - 0.5 z^-1)
/// let h = DigitalTf::new(vec![0.25, 0.25], vec![1.0, -0.5])?;
/// assert!(h.phase_deg(0.0).abs() < 1e-9);
/// assert!((h.phase_deg(0.2) - h.phase_rad(0.2).to_degrees()).abs() < 1e-9);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn phase_deg(&self, omega: f64) -> f64 {
        self.phase_rad(omega).to_degrees()
    }

    /// Phase in radians at `freq_hz`.
///
/// # Examples
///
/// ```
/// use filter_design::DigitalTf;
/// // H(z) = 0.25 (1 + z^-1) / (1 - 0.5 z^-1)
/// let h = DigitalTf::new(vec![0.25, 0.25], vec![1.0, -0.5])?;
/// assert!(h.phase_rad_hz(0.0, 48_000.0)?.abs() < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn phase_rad_hz(&self, freq_hz: f64, sample_rate_hz: f64) -> FilterResult<f64> {
        Ok(self.freq_response_hz(freq_hz, sample_rate_hz)?.arg())
    }

    /// Phase in degrees at `freq_hz`.
///
/// # Examples
///
/// ```
/// use filter_design::DigitalTf;
/// // H(z) = 0.25 (1 + z^-1) / (1 - 0.5 z^-1)
/// let h = DigitalTf::new(vec![0.25, 0.25], vec![1.0, -0.5])?;
/// assert!(h.phase_deg_hz(0.0, 48_000.0)?.abs() < 1e-9);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn phase_deg_hz(&self, freq_hz: f64, sample_rate_hz: f64) -> FilterResult<f64> {
        Ok(self
            .freq_response_hz(freq_hz, sample_rate_hz)?
            .arg()
            .to_degrees())
    }

    /// Batch evaluation of $H(e^{j\omega})$ for normalised angular frequencies ($\text{rad/sample}$).
///
/// # Examples
///
/// ```
/// use filter_design::DigitalTf;
/// // H(z) = 0.25 (1 + z^-1) / (1 - 0.5 z^-1)
/// let h = DigitalTf::new(vec![0.25, 0.25], vec![1.0, -0.5])?;
/// let r = h.freqz(&[0.0, std::f64::consts::PI]);
/// assert!((r[0].norm() - 1.0).abs() < 1e-12);
/// assert!(r[1].norm() < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn freqz(&self, omegas: &[f64]) -> Vec<Complex64> {
        omegas.iter().map(|&w| self.freq_response(w)).collect()
    }

    /// Batch evaluation of $H(e^{j 2\pi f / f_s})$ for frequencies in $\text{Hz}$.
///
/// # Examples
///
/// ```
/// use filter_design::DigitalTf;
/// // H(z) = 0.25 (1 + z^-1) / (1 - 0.5 z^-1)
/// let h = DigitalTf::new(vec![0.25, 0.25], vec![1.0, -0.5])?;
/// let r = h.freqz_hz(&[0.0, 24_000.0], 48_000.0)?;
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

    /// Discrete impulse response $h[0..num\_samples]$ via the direct difference equation.
///
/// # Examples
///
/// ```
/// use filter_design::DigitalTf;
/// // H(z) = 0.25 (1 + z^-1) / (1 - 0.5 z^-1)
/// let h = DigitalTf::new(vec![0.25, 0.25], vec![1.0, -0.5])?;
/// let y = h.impulse_response(4);
/// assert!((y[0] - 0.25).abs() < 1e-12);
/// assert!((y[1] - 0.375).abs() < 1e-12);
/// assert!((y[2] - 0.1875).abs() < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn impulse_response(&self, num_samples: usize) -> Vec<f64> {
        self.filter_sequence(num_samples, true)
    }

    /// Discrete step response $s[0..num\_samples]$ via the direct difference equation.
///
/// # Examples
///
/// ```
/// use filter_design::DigitalTf;
/// // H(z) = 0.25 (1 + z^-1) / (1 - 0.5 z^-1)
/// let h = DigitalTf::new(vec![0.25, 0.25], vec![1.0, -0.5])?;
/// let y = h.step_response(3);
/// assert!((y[0] - 0.25).abs() < 1e-12);
/// assert!((y[1] - 0.625).abs() < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
    pub fn step_response(&self, num_samples: usize) -> Vec<f64> {
        self.filter_sequence(num_samples, false)
    }

    fn filter_sequence(&self, num_samples: usize, is_impulse: bool) -> Vec<f64> {
        let b = self.b_poly.coeffs();
        let a = self.a_poly.coeffs();
        let mut out = vec![0.0_f64; num_samples];
        for n in 0..num_samples {
            let mut acc = 0.0_f64;
            if is_impulse {
                if n < b.len() {
                    acc += b[n];
                }
            } else {
                let lim = b.len().min(n + 1);
                for &bk in &b[..lim] {
                    acc += bk;
                }
            }
            let a_lim = a.len().min(n + 1);
            for (k, &ak) in a.iter().enumerate().take(a_lim).skip(1) {
                acc -= ak * out[n - k];
            }
            out[n] = acc;
        }
        out
    }
}

/// Converts a digital ZPK transfer function into a [`DigitalTf`] (`scipy.signal.zpk2tf`).
///
/// # Examples
///
/// ```
/// use filter_design::{DigitalZpk, zpk2tf};
/// use num_complex::Complex64;
///
/// let z = DigitalZpk::new(vec![Complex64::new(-1.0, 0.0)], vec![Complex64::new(0.5, 0.0)], 0.25)?;
/// let tf = zpk2tf(&z)?;
/// assert!((tf.b()[0] - 0.25).abs() < 1e-12);
/// assert!((tf.a()[1] + 0.5).abs() < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn zpk2tf(zpk: &DigitalZpk) -> FilterResult<DigitalTf> {
    DigitalTf::from_zpk(zpk)
}

/// Converts a digital transfer function into a [`DigitalZpk`] (`scipy.signal.tf2zpk`).
///
/// # Examples
///
/// ```
/// use filter_design::{DigitalTf, tf2zpk};
///
/// let tf = DigitalTf::new(vec![0.25, 0.25], vec![1.0, -0.5])?;
/// let z = tf2zpk(&tf)?;
/// assert!((z.poles()[0].re - 0.5).abs() < 1e-9);
/// assert!((z.gain() - 0.25).abs() < 1e-9);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn tf2zpk(tf: &DigitalTf) -> FilterResult<DigitalZpk> {
    tf.to_zpk()
}

/// Converts an analog ZPK transfer function into an [`AnalogTf`] (`scipy.signal.zpk2tf`).
///
/// # Examples
///
/// ```
/// use filter_design::{analog_zpk2tf, buttap};
///
/// let tf = analog_zpk2tf(&buttap(1)?)?;
/// assert_eq!(tf.order(), 1);
/// assert!((tf.a_asc()[1] - 1.0).abs() < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn analog_zpk2tf(zpk: &AnalogZpk) -> FilterResult<AnalogTf> {
    AnalogTf::from_zpk(zpk)
}

/// Converts an analog transfer function into an [`AnalogZpk`] (`scipy.signal.tf2zpk`).
///
/// # Examples
///
/// ```
/// use filter_design::{AnalogTf, analog_tf2zpk};
///
/// let tf = AnalogTf::from_ascending(&[1.0], &[1.0, 1.0])?;
/// let z = analog_tf2zpk(&tf)?;
/// assert!((z.poles()[0].re + 1.0).abs() < 1e-9);
/// assert!((z.gain() - 1.0).abs() < 1e-9);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn analog_tf2zpk(tf: &AnalogTf) -> FilterResult<AnalogZpk> {
    tf.to_zpk()
}

/// Converts a digital transfer function into an [`SosFilter`] (`scipy.signal.tf2sos`).
///
/// # Examples
///
/// ```
/// use filter_design::{DigitalTf, tf2sos};
///
/// let tf = DigitalTf::new(vec![0.25, 0.25], vec![1.0, -0.5])?;
/// let sos = tf2sos(&tf)?;
/// assert_eq!(sos.sections().len(), 1);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn tf2sos(tf: &DigitalTf) -> FilterResult<SosFilter> {
    tf.to_sos()
}

/// Converts a digital transfer function into an [`SosFilter`] according to `pairing`.
///
/// # Examples
///
/// ```
/// use filter_design::{DigitalTf, SosPairing, tf2sos_with_pairing};
///
/// let tf = DigitalTf::new(vec![0.25, 0.25], vec![1.0, -0.5])?;
/// let sos = tf2sos_with_pairing(&tf, SosPairing::Nearest)?;
/// assert_eq!(sos.sections().len(), 1);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn tf2sos_with_pairing(tf: &DigitalTf, pairing: SosPairing) -> FilterResult<SosFilter> {
    tf.to_sos_with_pairing(pairing)
}

/// Multiplies all biquad sections of an [`SosFilter`] into a [`DigitalTf`] (`scipy.signal.sos2tf`).
///
/// # Examples
///
/// ```
/// use filter_design::{DigitalTf, sos2tf, tf2sos};
///
/// let tf = DigitalTf::new(vec![0.25, 0.25], vec![1.0, -0.5])?;
/// let back = sos2tf(&tf2sos(&tf)?);
/// assert!((back.magnitude(0.4) - tf.magnitude(0.4)).abs() < 1e-9);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn sos2tf(sos: &SosFilter) -> DigitalTf {
    let mut b_poly = Poly::one();
    let mut a_poly = Poly::one();
    for sec in sos.sections() {
        let (b, a) = sec.coeffs();
        b_poly = &b_poly * &Poly::new(b.to_vec());
        a_poly = &a_poly * &Poly::new(a.to_vec());
    }
    DigitalTf { b_poly, a_poly }
}

/// Extracts zeros, poles and overall gain of an [`SosFilter`] exactly, section by section
/// in closed form (`scipy.signal.sos2zpk`).
///
/// # Examples
///
/// ```
/// use filter_design::{DigitalTf, sos2zpk, tf2sos};
///
/// let tf = DigitalTf::new(vec![0.25, 0.25], vec![1.0, -0.5])?;
/// let z = sos2zpk(&tf2sos(&tf)?)?;
/// assert_eq!(z.poles().len(), 1);
/// assert!((z.poles()[0].re - 0.5).abs() < 1e-9);
/// assert!((z.gain() - 0.25).abs() < 1e-9);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn sos2zpk(sos: &SosFilter) -> FilterResult<DigitalZpk> {
    let mut zeros = Vec::new();
    let mut poles = Vec::new();
    let mut gain = 1.0_f64;

    for sec in sos.sections() {
        let (b, a) = sec.coeffs();
        if b == [0.0, 0.0, 0.0] {
            gain = 0.0;
        }
        let d_b = if b[2] != 0.0 {
            2
        } else if b[1] != 0.0 {
            1
        } else {
            0
        };
        let d_a = if a[2] != 0.0 {
            2
        } else if a[1] != 0.0 {
            1
        } else {
            0
        };
        let n_sec = d_b.max(d_a);
        if n_sec > 0 {
            let mut a_z = vec![0.0_f64; n_sec + 1];
            for (k, &ak) in a.iter().enumerate().take(d_a + 1) {
                a_z[n_sec - k] = ak;
            }
            poles.extend(Poly::new(a_z).roots()?);

            if gain != 0.0 {
                let mut b_z = vec![0.0_f64; n_sec + 1];
                for (k, &bk) in b.iter().enumerate().take(d_b + 1) {
                    b_z[n_sec - k] = bk;
                }
                let p_num_z = Poly::new(b_z);
                gain *= p_num_z.leading_coeff();
                if p_num_z.degree() > 0 {
                    zeros.extend(p_num_z.roots()?);
                }
            }
        } else {
            gain *= b[0];
        }
    }

    if gain == 0.0 {
        zeros.clear();
    }
    DigitalZpk::new(zeros, poles, gain)
}

/// Computes the analog frequency response $H(j\omega)$ for an [`AnalogTf`] (`scipy.signal.freqs`).
///
/// # Examples
///
/// ```
/// use filter_design::{AnalogTf, freqs};
///
/// let tf = AnalogTf::from_ascending(&[1.0], &[1.0, 1.0])?;
/// let h = freqs(&tf, &[0.0, 1.0]);
/// assert!((h[0].re - 1.0).abs() < 1e-12);
/// assert!((h[1].norm() - 0.5_f64.sqrt()).abs() < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn freqs(tf: &AnalogTf, omegas_rad_s: &[f64]) -> Vec<Complex64> {
    tf.freqs_omega(omegas_rad_s)
}

/// Computes the digital frequency response $H(e^{j\omega})$ for a [`DigitalTf`] (`scipy.signal.freqz`).
///
/// # Examples
///
/// ```
/// use filter_design::{DigitalTf, freqz};
///
/// let tf = DigitalTf::new(vec![0.25, 0.25], vec![1.0, -0.5])?;
/// let h = freqz(&tf, &[0.0, std::f64::consts::PI]);
/// assert!((h[0].norm() - 1.0).abs() < 1e-12);
/// assert!(h[1].norm() < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn freqz(tf: &DigitalTf, omegas: &[f64]) -> Vec<Complex64> {
    tf.freqz(omegas)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::digital::design_digital_zpk;
    use crate::prototypes::{BesselNorm, FilterFamily};
    use crate::transform::{FilterBand, design_analog_zpk};
    use approx::assert_abs_diff_eq;
    use core::f64::consts::SQRT_2;

    #[test]
    fn scipy_golden_butter_2_and_3_tf_coefficients() {
        let fs = 2.0; // normalised Nyquist frequency = 1.0, Wn = 0.5 -> fc = 0.5 Hz

        let zpk2 = design_digital_zpk(
            FilterFamily::Butterworth,
            2,
            FilterBand::Lowpass { cutoff_hz: 0.5 },
            fs,
        )
        .unwrap();
        let tf2 = zpk2tf(&zpk2).unwrap();
        let sos2 = SosFilter::from_digital_zpk(&zpk2).unwrap();
        let tf2_sos = sos2tf(&sos2);

        let exp_b2 = [1.0 - 0.5 * SQRT_2, 2.0 - SQRT_2, 1.0 - 0.5 * SQRT_2];
        let exp_a2 = [1.0, 0.0, 3.0 - 2.0 * SQRT_2];
        for (&got, exp) in tf2.b().iter().zip(exp_b2) {
            assert_abs_diff_eq!(got, exp, epsilon = 1e-14);
        }
        assert_abs_diff_eq!(tf2.a()[0], exp_a2[0], epsilon = 1e-14);
        assert_abs_diff_eq!(tf2.a()[1], exp_a2[1], epsilon = 1e-14);
        assert_abs_diff_eq!(tf2.a()[2], exp_a2[2], epsilon = 1e-14);
        for (&got, exp) in tf2_sos.b().iter().zip(exp_b2) {
            assert_abs_diff_eq!(got, exp, epsilon = 1e-14);
        }

        let zpk3 = design_digital_zpk(
            FilterFamily::Butterworth,
            3,
            FilterBand::Lowpass { cutoff_hz: 0.5 },
            fs,
        )
        .unwrap();
        let tf3 = zpk2tf(&zpk3).unwrap();
        let exp_b3 = [1.0 / 6.0, 3.0 / 6.0, 3.0 / 6.0, 1.0 / 6.0];
        let exp_a3 = [1.0, 0.0, 1.0 / 3.0];
        for (&got, exp) in tf3.b().iter().zip(exp_b3) {
            assert_abs_diff_eq!(got, exp, epsilon = 1e-14);
        }
        for (&got, exp) in tf3.a().iter().zip(exp_a3) {
            assert_abs_diff_eq!(got, exp, epsilon = 1e-14);
        }
    }

    #[test]
    fn representation_triangle_roundtrips_and_edge_cases() {
        let fs = 48_000.0;
        let families = [
            FilterFamily::Butterworth,
            FilterFamily::Chebyshev1 { ripple_db: 0.8 },
            FilterFamily::Chebyshev2 {
                stopband_atten_db: 40.0,
            },
            FilterFamily::Elliptic {
                ripple_db: 0.8,
                stopband_atten_db: 45.0,
            },
            FilterFamily::Bessel {
                norm: BesselNorm::Cutoff3dB,
            },
            FilterFamily::LinkwitzRiley,
        ];
        let bands = [
            FilterBand::Lowpass { cutoff_hz: 2_000.0 },
            FilterBand::Highpass { cutoff_hz: 2_000.0 },
            FilterBand::Bandpass {
                low_hz: 900.0,
                high_hz: 4_500.0,
            },
            FilterBand::Bandstop {
                low_hz: 900.0,
                high_hz: 4_500.0,
            },
        ];

        for &fam in &families {
            for &band in &bands {
                // Digital: direct round trip ZPK -> SOS -> ZPK (without loss of conditioning)
                let dzpk = design_digital_zpk(fam, 4, band, fs).unwrap();
                let dsos_direct = SosFilter::from_digital_zpk(&dzpk).unwrap();
                let dzpk_direct = sos2zpk(&dsos_direct).unwrap();
                assert!(dzpk_direct.is_stable());

                // Digital: ZPK -> TF -> SOS -> ZPK
                let dtf = dzpk.to_tf().unwrap();
                let dsos = tf2sos(&dtf).unwrap();
                let dzpk_back = sos2zpk(&dsos).unwrap();
                assert!(dtf.is_stable().unwrap());
                assert!(dzpk_back.is_stable());

                let omegas = [0.05, 0.25, 0.6, 1.2, 2.4];
                let h_ref = dzpk.freqz(&omegas);
                let h_direct = dzpk_direct.freqz(&omegas);
                let h_tf = freqz(&dtf, &omegas);
                let h_sos = dsos.freqz(&omegas);
                let h_back = dzpk_back.freqz(&omegas);
                // Families without finite prototype zeros produce 4-fold roots
                // in the expanded TF representation (Wilkinson conditioning ~ eps^(1/4)).
                let has_multiple_roots = !matches!(
                    fam,
                    FilterFamily::Chebyshev2 { .. } | FilterFamily::Elliptic { .. }
                );
                let root_extract_tol = if has_multiple_roots { 5e-3 } else { 1e-6 };

                for k in 0..omegas.len() {
                    assert!(
                        (h_direct[k] - h_ref[k]).norm() < 1e-10,
                        "Direct SOS diff ({fam:?}, {band:?}, w={}): {:e}",
                        omegas[k],
                        (h_direct[k] - h_ref[k]).norm()
                    );
                    assert!(
                        (h_tf[k] - h_ref[k]).norm() < 1e-8,
                        "TF diff ({fam:?}, {band:?}, w={}): {:e}",
                        omegas[k],
                        (h_tf[k] - h_ref[k]).norm()
                    );
                    assert!(
                        (h_sos[k] - h_ref[k]).norm() < root_extract_tol,
                        "SOS diff ({fam:?}, {band:?}, w={}): {:e}",
                        omegas[k],
                        (h_sos[k] - h_ref[k]).norm()
                    );
                    assert!(
                        (h_back[k] - h_ref[k]).norm() < root_extract_tol,
                        "Back diff ({fam:?}, {band:?}, w={}): {:e}",
                        omegas[k],
                        (h_back[k] - h_ref[k]).norm()
                    );
                }

                // Analog: ZPK -> TF -> ZPK
                let azpk = design_analog_zpk(fam, 4, band).unwrap();
                let atf = azpk.to_tf().unwrap();
                let azpk_back = atf.to_zpk().unwrap();
                assert!(azpk_back.is_stable());
                let w_test = [TAU * 200.0, TAU * 2_000.0, TAU * 8_000.0];
                let a_ref = azpk.freqs_omega(&w_test);
                let a_tf = freqs(&atf, &w_test);
                let a_back = azpk_back.freqs_omega(&w_test);
                for k in 0..w_test.len() {
                    assert!((a_tf[k] - a_ref[k]).norm() < 1e-7 * a_ref[k].norm().max(1.0));
                    assert!(
                        (a_back[k] - a_ref[k]).norm()
                            < root_extract_tol * a_ref[k].norm().max(1.0)
                    );
                }
            }
        }

        // sos2zpk works exactly section by section, even for very high orders (N = 20).
        let hi_zpk = design_digital_zpk(
            FilterFamily::Elliptic {
                ripple_db: 0.5,
                stopband_atten_db: 70.0,
            },
            20,
            FilterBand::Lowpass { cutoff_hz: 3_000.0 },
            fs,
        )
        .unwrap();
        let hi_sos = SosFilter::from_digital_zpk(&hi_zpk).unwrap();
        let hi_back = sos2zpk(&hi_sos).unwrap();
        assert!(hi_back.is_stable());
        assert_eq!(hi_back.poles().len(), 20);
        for f in [100.0, 1_500.0, 2_900.0, 6_000.0] {
            let db_ref = hi_zpk.magnitude_db_hz(f, fs).unwrap();
            let db_got = hi_back.magnitude_db_hz(f, fs).unwrap();
            assert_abs_diff_eq!(db_got, db_ref, epsilon = 1e-8);
        }

        // Edge cases: FIR, pure delay, zero gain, non-causal analog TF.
        let fir_tf = DigitalTf::new(vec![0.25, 0.5, 0.25], vec![1.0]).unwrap();
        let fir_zpk = fir_tf.to_zpk().unwrap();
        assert_eq!(fir_zpk.poles().len(), 2);
        assert_eq!(fir_zpk.zeros().len(), 2);

        let delay_tf = DigitalTf::new(vec![0.0, 1.0], vec![1.0]).unwrap();
        let delay_zpk = delay_tf.to_zpk().unwrap();
        assert_eq!(delay_zpk.poles(), &[Complex64::new(0.0, 0.0)]);
        assert!(delay_zpk.zeros().is_empty());

        let zero_tf = DigitalTf::new(vec![0.0], vec![1.0, -0.5]).unwrap();
        assert_eq!(zero_tf.to_zpk().unwrap().gain(), 0.0);

        let improper = AnalogTf::from_descending(&[1.0, 0.0, 1.0], &[1.0, 1.0]);
        assert!(matches!(
            improper,
            Err(FilterError::ImproperTransferFunction { .. })
        ));
    }

    #[test]
    fn analog_impulse_and_step_match_closed_form_solutions() {
        let wc = TAU * 500.0;
        let times: Vec<f64> = (0..50).map(|i| (i as f64) * 0.000_1).collect();

        // 1. first-order RC lowpass: h(t) = wc * e^(-wc*t), s(t) = 1 - e^(-wc*t).
        let rc = design_analog_zpk(
            FilterFamily::Butterworth,
            1,
            FilterBand::Lowpass { cutoff_hz: 500.0 },
        )
        .unwrap();
        let h_rc = rc.impulse_response_at(&times).unwrap();
        let s_rc = rc.step_response_at(&times).unwrap();
        for (&t, (&h, &s)) in times.iter().zip(h_rc.iter().zip(&s_rc)) {
            assert_abs_diff_eq!(h, wc * (-wc * t).exp(), epsilon = 1e-10 * wc);
            assert_abs_diff_eq!(s, 1.0 - (-wc * t).exp(), epsilon = 1e-12);
        }

        // 2. Linkwitz-Riley LR2 (exact double pole at s = -wc):
        // h(t) = wc^2 * t * e^(-wc*t), s(t) = 1 - (1 + wc*t) * e^(-wc*t).
        let lr2 = design_analog_zpk(
            FilterFamily::LinkwitzRiley,
            2,
            FilterBand::Lowpass { cutoff_hz: 500.0 },
        )
        .unwrap();
        let h_lr = lr2.impulse_response_at(&times).unwrap();
        let s_lr = lr2.step_response_at(&times).unwrap();
        for (&t, (&h, &s)) in times.iter().zip(h_lr.iter().zip(&s_lr)) {
            let e = (-wc * t).exp();
            assert_abs_diff_eq!(h, wc * wc * t * e, epsilon = 1e-10 * wc);
            assert_abs_diff_eq!(s, 1.0 - (1.0 + wc * t) * e, epsilon = 1e-12);
        }

        // 3. first-order highpass (feedthrough D = 1.0): s(0) = 1.0, s(t) = e^(-wc*t).
        let hp = design_analog_zpk(
            FilterFamily::Butterworth,
            1,
            FilterBand::Highpass { cutoff_hz: 500.0 },
        )
        .unwrap();
        let s_hp = hp.step_response_at(&times).unwrap();
        for (&t, &s) in times.iter().zip(&s_hp) {
            assert_abs_diff_eq!(s, (-wc * t).exp(), epsilon = 1e-12);
        }

        // Automatic time grid & TF wrapper.
        let (auto_t, auto_s) = lr2.to_tf().unwrap().step_response(100).unwrap();
        assert_eq!(auto_t.len(), 100);
        assert_abs_diff_eq!(*auto_s.last().unwrap(), 1.0, epsilon = 1e-2);
        assert!(matches!(
            rc.step_response_at(&[-0.1]),
            Err(FilterError::InvalidParameter { name: "t_s", .. })
        ));

        // 4. Sub-picosecond non-uniform grid must not be misclassified as uniform.
        let p_fast = 1e12_f64;
        let fast = AnalogZpk::new(vec![], vec![Complex64::new(-p_fast, 0.0)], p_fast).unwrap();
        let fast_t = [0.0, 1e-14, 1e-13, 5e-13];
        let fast_h = fast.impulse_response_at(&fast_t).unwrap();
        for (&t, &h) in fast_t.iter().zip(&fast_h) {
            assert_abs_diff_eq!(h, p_fast * (-p_fast * t).exp(), epsilon = 1e-10 * p_fast);
        }
    }
}
