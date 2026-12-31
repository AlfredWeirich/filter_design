//! Numerical building blocks for filter design: polynomials, root finding and elliptic functions.
//!
//! * [`elliptic_fn`]: complete and incomplete elliptic integrals of the first kind and
//!   Jacobi elliptic functions (real and complex arguments).
//! * [`fft`]: fast Fourier transform helpers.
//! * [`poly`]: real univariate polynomials, Euclidean division and the Aberth–Ehrlich root finder.

pub mod elliptic_fn;
pub mod fft;
pub mod poly;
