//! Domänenspezifische Fehlertypen für akustische und elektrische Messungen
//! in `filter_design_measure`.

use filter_design::FilterError;
use filter_design_lsp::LspError;
use thiserror::Error;

/// Einheitlicher Ergebnistyp für sämtliche Operationen in `filter_design_measure`.
pub type MeasureResult<T> = Result<T, MeasureError>;

/// Fehler bei Signalerzeugung, WAV-/Kalibrierdatei-I/O, Auswertung oder Audio-Hardware-Zugriff.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Error)]
pub enum MeasureError {
    /// Durchgereichter DSP-/Mathematikfehler aus [`filter_design`].
    #[error(transparent)]
    Dsp(#[from] FilterError),

    /// Durchgereichter Fehler aus [`filter_design_lsp`].
    #[error(transparent)]
    Lsp(#[from] LspError),

    /// Ein Mess-, Stimulus- oder Analyseparameter ist ungültig.
    #[error("Ungültiger Messparameter {name} = {value}: {reason}")]
    InvalidParameter {
        /// Name des betroffenen Parameters.
        name: &'static str,
        /// Übergebener ungültiger Wert.
        value: f64,
        /// Kurze Begründung.
        reason: &'static str,
    },

    /// Fehler beim Lesen oder Schreiben einer Datei.
    #[error("Datei-Ein-/Ausgabefehler: {0}")]
    IoError(String),

    /// Fehler beim Dekodieren oder Kodieren eines RIFF/WAVE-Streams.
    #[error("WAV-Formatfehler: {0}")]
    WavFormatError(String),

    /// Format- oder Wertefehler in einer Mikrofon-Kalibrierdatei (`.cal`).
    #[error("Kalibrierdatei-Fehler (Zeile {line}): {message}")]
    CalibrationParseError {
        /// Einbasierte Zeilennummer in der Eingabedatei.
        line: usize,
        /// Beschreibung des Formatfehlers.
        message: String,
    },

    /// Fehler bei Audio-Gerätewahl oder Duplex-Wiedergabe/-Aufnahme.
    #[error("Audio-Hardware-/Stream-Fehler: {0}")]
    AudioDeviceError(String),

    /// Übersteuerung (Clipping) im aufgezeichneten Signal.
    #[error(
        "Übersteuerung (Clipping) erkannt: Spitzenpegel {peak_dbfs:.2} dBFS überschreitet Schwelle {threshold_dbfs:.2} dBFS"
    )]
    ClippingDetected {
        /// Gemessener Spitzenpegel in $\text{dBFS}$.
        peak_dbfs: f64,
        /// Zulässige Schwelle in $\text{dBFS}$.
        threshold_dbfs: f64,
    },
}
