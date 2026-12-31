//! Input / output of loudspeaker and impedance measurement data (`.frd`, `.zma`).
//!
//! * [`frd_zma`]: REW / ARTA / VituixCAD compatible parsers & writers for frequency response
//!   (`.frd`) and impedance curves (`.zma`), including logarithmic interpolation, phase
//!   unwrapping and minimum-phase reconstruction via the Bode-Hilbert integral.
//!
//! ```
//! use filter_design_lsp::io::{FrdCurve, ZmaCurve};
//!
//! let frd = FrdCurve::parse_str("100 80\n1000 90\n")?;
//! let zma = ZmaCurve::parse_str("100 6.0\n1000 8.0\n")?;
//! assert_eq!((frd.len(), zma.len()), (2, 2));
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

pub mod frd_zma;

pub use frd_zma::{
    FrdCurve, FrdPoint, ImpedanceMeasurement, ZmaCurve, ZmaPoint, reconstruct_minimum_phase_deg,
};
