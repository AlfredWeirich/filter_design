//! Domänenspezifische Fehlertypen für passive LC-Synthese, Lautsprecherweichen,
//! Netzwerk-Simulation und Optimierung in `filter_design_lsp`.

use filter_design::FilterError;
use thiserror::Error;

/// Einheitlicher Ergebnistyp für sämtliche Operationen in `filter_design_lsp`.
pub type LspResult<T> = Result<T, LspError>;

/// Fehler bei der passiven LC-Synthese, Bauteil-Validierung, Simulation oder Optimierung.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Error)]
pub enum LspError {
    /// Durchgereichter DSP-/Mathematikfehler aus dem Basis-Crate [`filter_design`].
    #[error(transparent)]
    Dsp(FilterError),

    /// Ein physikalischer Bauteil-, Abschluss- oder Simulationsparameter ist ungültig.
    #[error("Ungültiger Bauteil-/Parameterwert {name} = {value}")]
    InvalidComponentValue {
        /// Name des betroffenen Parameters.
        name: &'static str,
        /// Übergebener ungültiger Wert.
        value: f64,
    },

    /// Die passive Netzwerksynthese oder AC-/Transient-Auswertung ist fehlgeschlagen.
    #[error("Passive Synthese / Simulation fehlgeschlagen: {0}")]
    SynthesisFailed(String),

    /// Fehler während einer nichtlinearen Parameter-Optimierung.
    #[error("Optimierung fehlgeschlagen: {0}")]
    OptimizationFailed(String),

    /// Der angegebene Weichenzweig-Index liegt außerhalb von `0..num_ways`.
    #[error("Zweig-Index {index} liegt außerhalb von 0..{num_ways}")]
    WayIndexOutOfBounds {
        /// Übergebener Index.
        index: usize,
        /// Tatsächliche Anzahl der Zweige.
        num_ways: usize,
    },

    /// Ein angefordertes Bauteil-Label existiert im angegebenen Zweig nicht.
    #[error("Bauteil mit Label '{0}' wurde nicht gefunden")]
    ComponentNotFound(String),

    /// Beim Kaskadieren zweier Filter ist mindestens ein Bauteil-Label doppelt vorhanden.
    #[error("Doppeltes Bauteil-Label '{0}' nach Filter-Kaskadierung")]
    DuplicateComponentLabel(String),

    /// Fehler beim Lesen oder Schreiben einer Datei.
    #[error("Datei-Ein-/Ausgabefehler: {0}")]
    IoError(String),

    /// Format- oder Wertefehler beim Einlesen einer `.frd`- oder `.zma`-Messdatei.
    #[error("Formatfehler in Messdatei (Zeile {line}): {message}")]
    MeasurementParseError {
        /// Einbasierte Zeilennummer in der Eingabedatei.
        line: usize,
        /// Beschreibung des Formatfehlers.
        message: String,
    },
}

impl From<FilterError> for LspError {
    fn from(err: FilterError) -> Self {
        match err {
            FilterError::OptimizationFailed(msg) => Self::OptimizationFailed(msg),
            other => Self::Dsp(other),
        }
    }
}
