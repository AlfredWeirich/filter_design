//! Domänenspezifische Fehlertypen für das analoge und digitale Filterdesign.

use thiserror::Error;

#[allow(unused_imports)]
use crate::prelude::*;

/// Einheitlicher Ergebnistyp für sämtliche Operationen in `filter_design`.
pub type FilterResult<T> = Result<T, FilterError>;

/// Fehler beim Entwurf, der Transformation, Filterung oder Optimierung von Filtern.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Error)]
pub enum FilterError {
    /// Die Filterordnung muss mindestens `1` sein.
    #[error("Filterordnung muss >= 1 sein, erhalten: {0}")]
    InvalidOrder(usize),

    /// Bestimmte Filterfamilien (z. B. Linkwitz-Riley) unterstützen nur gerade Ordnungen.
    #[error("Filterfamilie {family} erfordert eine gerade Ordnung, erhalten: {order}")]
    OddOrderNotSupported {
        /// Name der betroffenen Filterfamilie.
        family: &'static str,
        /// Übergebene ungerade Ordnung.
        order: usize,
    },

    /// Die angeforderte Filterordnung übersteigt das numerisch stabile Limit.
    #[error("Filterordnung {order} überschreitet das numerisch unterstützte Maximum ({max})")]
    OrderTooHigh {
        /// Übergebene Filterordnung.
        order: usize,
        /// Maximal unterstützte Ordnung.
        max: usize,
    },

    /// Für einen digitalen Maskenentwurf fehlt die Abtastrate `sample_rate_hz`.
    #[error("Fehlende Abtastrate: digitaler Entwurf erfordert sample_rate_hz = Some(fs)")]
    MissingSampleRate,

    /// Die Abtastrate muss endlich und strikt positiv sein.
    #[error("Ungültige Abtastrate: {0} Hz (muss endlich und > 0 sein)")]
    InvalidSampleRate(f64),

    /// Die digitale Grenzfrequenz muss strikt zwischen `0` und der Nyquist-Frequenz liegen.
    #[error(
        "Grenzfrequenz {cutoff_hz} Hz muss strikt zwischen 0 und Nyquist ({nyquist_hz} Hz) liegen"
    )]
    InvalidCutoff {
        /// Übergebene Grenzfrequenz in Hz.
        cutoff_hz: f64,
        /// Nyquist-Frequenz $f_s / 2$ in Hz.
        nyquist_hz: f64,
    },

    /// Die analoge Grenzfrequenz muss endlich und strikt positiv sein.
    #[error("Ungültige Analoggrenzfrequenz: {0} Hz (muss endlich und > 0 sein)")]
    InvalidAnalogFrequency(f64),

    /// Ungültiges Frequenzintervall für Bandpass- oder Bandsperrenfilter.
    #[error(
        "Ungültiger Frequenzbereich: low_hz ({low_hz} Hz) muss > 0 und strikt kleiner als high_hz ({high_hz} Hz) sein"
    )]
    InvalidBandEdges {
        /// Untere Eckfrequenz in Hz.
        low_hz: f64,
        /// Obere Eckfrequenz in Hz.
        high_hz: f64,
    },

    /// Ungültige Durchlass- und Sperrdämpfungs-Spezifikation.
    #[error(
        "Ungültige Welligkeit / Dämpfung: gpass_db = {gpass_db} dB, gstop_db = {gstop_db} dB (erfordert 0 < gpass_db < gstop_db)"
    )]
    InvalidRippleSpec {
        /// Maximal erlaubte Dämpfung im Durchlassbereich in dB.
        gpass_db: f64,
        /// Minimal geforderte Dämpfung im Sperrbereich in dB.
        gstop_db: f64,
    },

    /// Der Durchlass-Ripple muss endlich und strikt positiv sein.
    #[error("Ungültiger Durchlass-Ripple: {0} dB (muss endlich und > 0 sein)")]
    InvalidPassbandRipple(f64),

    /// Die Sperrdämpfung muss endlich und strikt positiv sein.
    #[error("Ungültige Sperrdämpfung: {0} dB (muss endlich und > 0 sein)")]
    InvalidStopbandAttenuation(f64),

    /// Der Gütefaktor muss endlich und strikt positiv sein.
    #[error("Ungültiger Gütefaktor Q: {0} (muss endlich und > 0 sein)")]
    InvalidQualityFactor(f64),

    /// Ungültige Filterkoeffizienten (nicht endlich, `a[0] == 0` oder nicht-konjugierte Wurzeln).
    #[error("Ungültige Filterkoeffizienten ({context}): Werte müssen endlich sein und a[0] != 0")]
    InvalidCoefficients {
        /// Kontext, in dem die Koeffizientenprüfung fehlgeschlagen ist.
        context: &'static str,
    },

    /// Ein allgemeiner numerischer Parameter liegt außerhalb seines zulässigen Bereichs.
    #[error("Ungültiger Parameter {name} = {value} ({reason})")]
    InvalidParameter {
        /// Name des Parameters.
        name: &'static str,
        /// Übergebener Parameterwert.
        value: f64,
        /// Kurze Beschreibung der verletzten Bedingung.
        reason: &'static str,
    },

    /// Hochpass- und Bandsperren-FIR-Filter benötigen eine ungerade Tap-Zahl (Typ I).
    #[error("{band} erfordert eine ungerade Tap-Zahl (Typ-I-Linearphase), erhalten: {num_taps}")]
    EvenTapsNotSupported {
        /// Name des betroffenen Filterbands.
        band: &'static str,
        /// Übergebene gerade Tap-Zahl.
        num_taps: usize,
    },

    /// Die angeforderte Anzahl von Stützstellen in einem Gitter oder Suchverfahren ist zu klein.
    #[error("Ungültige Stützstellenanzahl: {count} (benötigt mindestens {min})")]
    InvalidGridSize {
        /// Tatsächlich übergebene Anzahl.
        count: usize,
        /// Minimal benötigte Anzahl.
        min: usize,
    },

    /// Eine Operation setzt ein asymptotisch stabiles oder symmetrisches Filter voraus.
    #[error("Operation ({context}) erfordert ein asymptotisch stabiles bzw. symmetrisches Filter")]
    UnstableFilter {
        /// Name bzw. Kontext der Operation.
        context: &'static str,
    },

    /// Der Übertragungsfaktor `gain` muss endlich sein.
    #[error("Ungültiger Verstärkungsfaktor (Gain): {0} (muss endlich sein)")]
    InvalidTransferGain(f64),

    /// Mindestens eine Pol- oder Nullstelle enthält `NaN` oder `±Inf`.
    #[error("Pol- oder Nullstelle enthält nicht-endliche Werte (NaN / Inf)")]
    NonFinitePoleOrZero,

    /// Eine kausale Übertragungsfunktion darf nicht mehr Nullstellen als Pole besitzen.
    #[error("Nicht-kausale Übertragungsfunktion: {num_zeros} Nullstellen > {num_poles} Pole")]
    ImproperTransferFunction {
        /// Anzahl der endlichen Nullstellen.
        num_zeros: usize,
        /// Anzahl der Pole.
        num_poles: usize,
    },

    /// Das Eingangssignal ist für das erforderliche Edge-Padding in `filtfilt` zu kurz.
    #[error("Signal zu kurz für filtfilt: Länge {len}, benötigt mindestens {min_len}")]
    SignalTooShort {
        /// Tatsächliche Signallänge in Samples.
        len: usize,
        /// Minimal benötigte Signallänge in Samples.
        min_len: usize,
    },

    /// Ein- und Ausgabepuffer weisen unterschiedliche Längen auf.
    #[error("Pufferlängen stimmen nicht überein: erwartet {expected}, erhalten {actual}")]
    BufferLengthMismatch {
        /// Erwartete Länge.
        expected: usize,
        /// Tatsächliche Länge.
        actual: usize,
    },

    /// Ein iteratives numerisches Verfahren hat die Konvergenzschranke nicht erreicht.
    #[error("Numerisches Verfahren ({context}) ist nach {iterations} Iterationen nicht konvergiert")]
    ConvergenceFailure {
        /// Name bzw. Kontext des numerischen Verfahrens.
        context: &'static str,
        /// Anzahl durchgeführter Iterationen.
        iterations: usize,
    },

    /// Polynomoperation (z. B. Division oder Wurzelsuche) auf einem entarteten Polynom.
    #[error("Polynomdivision durch das Nullpolynom oder entarteten Grad ({context})")]
    DegeneratePolynomial {
        /// Kontext der fehlgeschlagenen Polynomoperation.
        context: &'static str,
    },

    /// Der elliptische Modul $k$ liegt außerhalb seines gültigen Definitionsbereichs.
    #[error("Ungültiger elliptischer Modul k = {0} (erfordert 0 <= k < 1)")]
    InvalidEllipticModulus(f64),

    /// Fehler während einer nichtlinearen Parameter-Optimierung.
    #[error("Optimierung fehlgeschlagen: {0}")]
    OptimizationFailed(String),
}
