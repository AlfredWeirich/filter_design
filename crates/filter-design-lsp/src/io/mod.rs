//! Ein-/Ausgabe von Lautsprecher- und Impedanz-Messdaten (`.frd`, `.zma`).
//!
//! * [`frd_zma`]: REW-/ARTA-/VituixCAD-kompatible Parser & Writer für Frequenzgang- (`.frd`)
//!   und Impedanzkurven (`.zma`) inklusive logarithmischer Interpolation, Phasen-Unwrapping
//!   und minimalphasiger Phasenrekonstruktion über das Bode-Hilbert-Integral.

pub mod frd_zma;

pub use frd_zma::{
    FrdCurve, FrdPoint, ImpedanceMeasurement, ZmaCurve, ZmaPoint, reconstruct_minimum_phase_deg,
};
