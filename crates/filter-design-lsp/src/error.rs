//! Domain-specific error types for passive LC synthesis, loudspeaker crossovers,
//! network simulation and optimization in `filter_design_lsp`.

use filter_design::FilterError;
use thiserror::Error;

/// Unified result type for all operations in `filter_design_lsp`.
///
/// # Examples
/// ```
/// use filter_design_lsp::{ESeries, LspResult};
///
/// fn round(value: f64) -> LspResult<f64> {
///     ESeries::E12.quantize(value)
/// }
/// assert!(round(4.6e-3).is_ok());
/// assert!(round(-1.0).is_err());
/// ```
pub type LspResult<T> = Result<T, LspError>;

/// Error during passive LC synthesis, component validation, simulation or optimization.
///
/// # Examples
/// ```
/// use filter_design_lsp::{ESeries, LspError};
///
/// let err = ESeries::E12.quantize(0.0).unwrap_err();
/// assert!(matches!(err, LspError::InvalidComponentValue { .. }));
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Error)]
pub enum LspError {
    /// DSP/math error passed through from the base crate [`filter_design`].
    #[error(transparent)]
    Dsp(FilterError),

    /// A physical component, termination or simulation parameter is invalid.
    #[error("Ungültiger Bauteil-/Parameterwert {name} = {value}")]
    InvalidComponentValue {
        /// Name of the affected parameter.
        name: &'static str,
        /// The invalid value that was supplied.
        value: f64,
    },

    /// Passive network synthesis or AC/transient evaluation failed.
    #[error("Passive Synthese / Simulation fehlgeschlagen: {0}")]
    SynthesisFailed(String),

    /// Error during a nonlinear parameter optimization.
    #[error("Optimierung fehlgeschlagen: {0}")]
    OptimizationFailed(String),

    /// The given crossover-way index is outside `0..num_ways`.
    #[error("Zweig-Index {index} liegt außerhalb von 0..{num_ways}")]
    WayIndexOutOfBounds {
        /// The index that was supplied.
        index: usize,
        /// Actual number of ways.
        num_ways: usize,
    },

    /// A requested component label does not exist in the given way.
    #[error("Bauteil mit Label '{0}' wurde nicht gefunden")]
    ComponentNotFound(String),

    /// At least one component label occurs twice after cascading two filters.
    #[error("Doppeltes Bauteil-Label '{0}' nach Filter-Kaskadierung")]
    DuplicateComponentLabel(String),

    /// Error while reading or writing a file.
    #[error("Datei-Ein-/Ausgabefehler: {0}")]
    IoError(String),

    /// Format or value error while parsing a `.frd` or `.zma` measurement file.
    #[error("Formatfehler in Messdatei (Zeile {line}): {message}")]
    MeasurementParseError {
        /// One-based line number in the input file.
        line: usize,
        /// Description of the format error.
        message: String,
    },
}

impl From<FilterError> for LspError {
    /// Converts a base-crate [`FilterError`], mapping `OptimizationFailed` to
    /// [`LspError::OptimizationFailed`] and wrapping every other error in [`LspError::Dsp`].
    ///
    /// # Examples
    /// ```
    /// use filter_design_lsp::{FilterError, LspError};
    ///
    /// let e: LspError = FilterError::OptimizationFailed("diverged".to_owned()).into();
    /// assert_eq!(e, LspError::OptimizationFailed("diverged".to_owned()));
    ///
    /// let e: LspError = FilterError::InvalidQualityFactor(-1.0).into();
    /// assert!(matches!(e, LspError::Dsp(_)));
    /// ```
    fn from(err: FilterError) -> Self {
        match err {
            FilterError::OptimizationFailed(msg) => Self::OptimizationFailed(msg),
            other => Self::Dsp(other),
        }
    }
}
