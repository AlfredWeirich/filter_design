//! Domain-specific error types for acoustic and electrical measurements
//! in `filter_design_measure`.
//!
//! ```
//! use filter_design_measure::{MeasureError, dbfs_to_amplitude};
//!
//! let err = dbfs_to_amplitude(6.0).unwrap_err();
//! assert!(matches!(err, MeasureError::InvalidParameter { name: "level_dbfs", .. }));
//! ```

use filter_design::FilterError;
use filter_design_lsp::LspError;
use thiserror::Error;

/// Unified result type for all operations in `filter_design_measure`.
pub type MeasureResult<T> = Result<T, MeasureError>;

/// Errors from signal generation, WAV / calibration file I/O, analysis or audio hardware access.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Error)]
pub enum MeasureError {
    /// DSP / math error passed through from [`filter_design`].
    #[error(transparent)]
    Dsp(#[from] FilterError),

    /// Error passed through from [`filter_design_lsp`].
    #[error(transparent)]
    Lsp(#[from] LspError),

    /// A measurement, stimulus or analysis parameter is invalid.
    #[error("Ungültiger Messparameter {name} = {value}: {reason}")]
    InvalidParameter {
        /// Name of the offending parameter.
        name: &'static str,
        /// The invalid value that was passed.
        value: f64,
        /// Short reason.
        reason: &'static str,
    },

    /// Error while reading or writing a file.
    #[error("Datei-Ein-/Ausgabefehler: {0}")]
    IoError(String),

    /// Error while decoding or encoding a RIFF/WAVE stream.
    #[error("WAV-Formatfehler: {0}")]
    WavFormatError(String),

    /// Format or value error in a microphone calibration file (`.cal`).
    #[error("Kalibrierdatei-Fehler (Zeile {line}): {message}")]
    CalibrationParseError {
        /// One-based line number in the input file.
        line: usize,
        /// Description of the format error.
        message: String,
    },

    /// Error during audio device selection or duplex playback/recording.
    #[error("Audio-Hardware-/Stream-Fehler: {0}")]
    AudioDeviceError(String),

    /// Clipping (overload) detected in the recorded signal.
    #[error(
        "Übersteuerung (Clipping) erkannt: Spitzenpegel {peak_dbfs:.2} dBFS überschreitet Schwelle {threshold_dbfs:.2} dBFS"
    )]
    ClippingDetected {
        /// Measured peak level in $\text{dBFS}$.
        peak_dbfs: f64,
        /// Permitted threshold in $\text{dBFS}$.
        threshold_dbfs: f64,
    },
}
