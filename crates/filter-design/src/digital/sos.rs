//! Kaskadierter digitaler IIR-Filter ([`SosFilter`]) und zustandsbehaftete
//! Echtzeit-Ausführung ([`StreamingSos`]) in *Direct Form II Transposed*.

use core::f64::consts::PI;
use num_complex::Complex64;

use crate::digital::bilinear::{
    design_digital_allpass_1st_zpk, design_digital_allpass_2nd_zpk, design_digital_zpk,
};
use crate::digital::biquad::Biquad;
use crate::digital::zpk2sos::{SosPairing, zpk2sos, zpk2sos_with_pairing};
use crate::error::{FilterError, FilterResult};
use crate::order::{FilterMaskSpec, OrderEstimate, OrderFamily, estimate_filter_order};
#[allow(unused_imports)]
use crate::prelude::*;
use crate::prototypes::FilterFamily;
use crate::tf::{DigitalTf, sos2tf, sos2zpk};
use crate::transform::FilterBand;
use crate::zpk::{DigitalZpk, digital_freq_to_omega, mag_to_db};

/// Maximale unterstützte Kammfilter-Verzögerungsordnung $N = f_s / f_0$.
const MAX_COMB_ORDER: usize = 2048;

/// Art eines digitalen IIR-Kammfilters ([`iircomb`], [`SosFilter::comb`]).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum CombKind {
    /// Sperr-Kammfilter mit Nullstellen bei Vielfachen von `f0_hz` (bzw. `(k + 0.5) * f0_hz`).
    Notch,
    /// Resonanz-Kammfilter mit Maxima bei Vielfachen von `f0_hz` (bzw. `(k + 0.5) * f0_hz`).
    Peak,
}

#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
struct SosFilterSerde {
    sections: Vec<Biquad>,
}

#[cfg(feature = "serde")]
impl From<SosFilter> for SosFilterSerde {
    fn from(v: SosFilter) -> Self {
        Self {
            sections: v.sections,
        }
    }
}

#[cfg(feature = "serde")]
impl TryFrom<SosFilterSerde> for SosFilter {
    type Error = FilterError;

    fn try_from(v: SosFilterSerde) -> FilterResult<Self> {
        Self::from_sections(v.sections)
    }
}

/// Digitaler IIR-Filter als Kaskade von Second-Order Sections ([`Biquad`]).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(try_from = "SosFilterSerde", into = "SosFilterSerde"))]
pub struct SosFilter {
    sections: Vec<Biquad>,
}

impl SosFilter {
    /// Erzeugt ein `SosFilter` aus einer nicht-leeren Liste von Biquad-Sektionen.
    pub fn from_sections(sections: Vec<Biquad>) -> FilterResult<Self> {
        if sections.is_empty() {
            return Err(FilterError::InvalidOrder(0));
        }
        let mut normalized = Vec::with_capacity(sections.len());
        for sec in sections {
            normalized.push(Biquad::new(sec.b(), sec.a())?);
        }
        Ok(Self {
            sections: normalized,
        })
    }

    /// Faktorisiert eine digitale ZPK-Übertragungsfunktion in eine stabile SOS-Kaskade.
    pub fn from_digital_zpk(zpk: &DigitalZpk) -> FilterResult<Self> {
        Ok(Self {
            sections: zpk2sos(zpk)?,
        })
    }

    /// Faktorisiert eine digitale ZPK-Übertragungsfunktion gemäß `pairing` in eine stabile SOS-Kaskade.
    pub fn from_digital_zpk_with_pairing(
        zpk: &DigitalZpk,
        pairing: SosPairing,
    ) -> FilterResult<Self> {
        Ok(Self {
            sections: zpk2sos_with_pairing(zpk, pairing)?,
        })
    }

    /// Entwirft ein digitales IIR-Filter direkt als SOS-Kaskade für gegebene
    /// [`FilterFamily`], Ordnung `order`, [`FilterBand`] und Abtastrate `sample_rate_hz`.
    pub fn design(
        family: FilterFamily,
        order: usize,
        band: FilterBand,
        sample_rate_hz: f64,
    ) -> FilterResult<Self> {
        let zpk = design_digital_zpk(family, order, band, sample_rate_hz)?;
        Self::from_digital_zpk(&zpk)
    }

    /// Entwirft ein digitales SOS-Filter minimaler Ordnung aus einer digitalen Toleranzmaske
    /// (`spec.sample_rate_hz` muss `Some(fs)` sein).
    pub fn design_from_mask(
        order_family: OrderFamily,
        spec: &FilterMaskSpec,
    ) -> FilterResult<(OrderEstimate, Self)> {
        let Some(fs) = spec.sample_rate_hz else {
            return Err(FilterError::MissingSampleRate);
        };
        let estimate = estimate_filter_order(order_family, spec)?;
        let sos = Self::design(estimate.family, estimate.order, estimate.band, fs)?;
        Ok((estimate, sos))
    }

    /// Komfort-Konstruktor für einen digitalen Butterworth-Tiefpassfilter.
    pub fn butter_lowpass(
        order: usize,
        cutoff_hz: f64,
        sample_rate_hz: f64,
    ) -> FilterResult<Self> {
        Self::design(
            FilterFamily::Butterworth,
            order,
            FilterBand::Lowpass { cutoff_hz },
            sample_rate_hz,
        )
    }

    /// Komfort-Konstruktor für einen digitalen Butterworth-Hochpassfilter.
    pub fn butter_highpass(
        order: usize,
        cutoff_hz: f64,
        sample_rate_hz: f64,
    ) -> FilterResult<Self> {
        Self::design(
            FilterFamily::Butterworth,
            order,
            FilterBand::Highpass { cutoff_hz },
            sample_rate_hz,
        )
    }

    /// Komfort-Konstruktor für einen digitalen Butterworth-Bandpassfilter.
    pub fn butter_bandpass(
        order: usize,
        low_hz: f64,
        high_hz: f64,
        sample_rate_hz: f64,
    ) -> FilterResult<Self> {
        Self::design(
            FilterFamily::Butterworth,
            order,
            FilterBand::Bandpass { low_hz, high_hz },
            sample_rate_hz,
        )
    }

    /// Komfort-Konstruktor für einen digitalen Butterworth-Bandsperrenfilter (Notch).
    pub fn butter_bandstop(
        order: usize,
        low_hz: f64,
        high_hz: f64,
        sample_rate_hz: f64,
    ) -> FilterResult<Self> {
        Self::design(
            FilterFamily::Butterworth,
            order,
            FilterBand::Bandstop { low_hz, high_hz },
            sample_rate_hz,
        )
    }

    /// Entwirft ein digitales Allpass-Phasenkorrekturglied 1. Ordnung als SOS-Filter.
    pub fn allpass_1st(break_hz: f64, sample_rate_hz: f64) -> FilterResult<Self> {
        let zpk = design_digital_allpass_1st_zpk(break_hz, sample_rate_hz)?;
        Self::from_digital_zpk(&zpk)
    }

    /// Entwirft ein digitales Allpass-Phasenkorrekturglied 2. Ordnung als SOS-Filter.
    pub fn allpass_2nd(center_hz: f64, q: f64, sample_rate_hz: f64) -> FilterResult<Self> {
        let zpk = design_digital_allpass_2nd_zpk(center_hz, q, sample_rate_hz)?;
        Self::from_digital_zpk(&zpk)
    }

    /// Entwirft ein digitales IIR-Kammfilter (`Notch` oder `Peak`) als stabile SOS-Kaskade.
    pub fn comb(
        f0_hz: f64,
        q: f64,
        kind: CombKind,
        pass_zero: bool,
        sample_rate_hz: f64,
    ) -> FilterResult<Self> {
        iircomb(f0_hz, q, kind, pass_zero, sample_rate_hz)
    }

    /// Entwirft ein digitales Sperr-Kammfilter mit Nullstellen bei `k * f0_hz` (`pass_zero = false`).
    pub fn comb_notch(f0_hz: f64, q: f64, sample_rate_hz: f64) -> FilterResult<Self> {
        iircomb(f0_hz, q, CombKind::Notch, false, sample_rate_hz)
    }

    /// Entwirft ein digitales Resonanz-Kammfilter mit Maxima bei `k * f0_hz` (`pass_zero = false`).
    pub fn comb_peak(f0_hz: f64, q: f64, sample_rate_hz: f64) -> FilterResult<Self> {
        iircomb(f0_hz, q, CombKind::Peak, false, sample_rate_hz)
    }

    /// Faktorisiert eine digitale [`DigitalTf`] in eine stabile SOS-Kaskade (`tf2sos`).
    pub fn from_tf(tf: &DigitalTf) -> FilterResult<Self> {
        tf.to_sos()
    }

    /// Multipliziert alle Sektionen zu einer [`DigitalTf`] aus (`sos2tf`).
    pub fn to_tf(&self) -> DigitalTf {
        sos2tf(self)
    }

    /// Extrahiert Nullstellen, Pole und Gesamt-Gain exakt sektionsweise (`sos2zpk`).
    pub fn to_zpk(&self) -> FilterResult<DigitalZpk> {
        sos2zpk(self)
    }

    /// Schreibgeschützte Sicht auf alle kaskadierten Biquad-Sektionen.
    #[inline]
    pub fn sections(&self) -> &[Biquad] {
        &self.sections
    }

    /// Gibt `true` zurück, wenn jede Biquad-Sektion das Stabilitätskriterium erfüllt.
    pub fn is_stable(&self) -> bool {
        self.sections.iter().all(Biquad::is_stable)
    }

    /// Berechnet die kumulativ skalierten Gleichgewichts-Anfangszustände aller Sektionen
    /// für einen konstanten Eingangswert $x \equiv 1{,}0$ (analog `scipy.signal.sosfilt_zi`).
    pub fn steady_state_zi(&self) -> Vec<[f64; 2]> {
        let mut zi = Vec::with_capacity(self.sections.len());
        self.write_steady_state_zi(&mut zi);
        zi
    }

    /// Schreibt die normierten Gleichgewichts-Anfangszustände allokationsarm in `out`.
    pub(crate) fn write_steady_state_zi(&self, out: &mut Vec<[f64; 2]>) {
        out.clear();
        out.reserve(self.sections.len());
        let mut dc_scale = 1.0_f64;
        for sec in &self.sections {
            let s_zi = sec.steady_state_zi();
            out.push([s_zi[0] * dc_scale, s_zi[1] * dc_scale]);
            let g = sec.dc_gain();
            dc_scale = if g.is_finite() { dc_scale * g } else { 0.0 };
        }
    }

    /// Komplexer Frequenzgang $H(e^{j\omega})$ bei normierter Kreisfrequenz $\omega$ ($\text{rad/Sample}$).
    pub fn freq_response(&self, omega: f64) -> Complex64 {
        self.sections
            .iter()
            .fold(Complex64::new(1.0, 0.0), |acc, sec| {
                acc * sec.freq_response(omega)
            })
    }

    /// Komplexer Frequenzgang $H(e^{j 2\pi f / f_s})$ bei Frequenz `freq_hz` in $\text{Hz}$.
    pub fn freq_response_hz(&self, freq_hz: f64, sample_rate_hz: f64) -> FilterResult<Complex64> {
        let omega = digital_freq_to_omega(freq_hz, sample_rate_hz)?;
        Ok(self.freq_response(omega))
    }

    /// Linearer Betragsfrequenzgang $|H(f)|$ bei `freq_hz` in $\text{Hz}$.
    pub fn magnitude_hz(&self, freq_hz: f64, sample_rate_hz: f64) -> FilterResult<f64> {
        Ok(self.freq_response_hz(freq_hz, sample_rate_hz)?.norm())
    }

    /// Linearer Betragsfrequenzgang $|H(f)|$ bei `freq_hz` in $\text{Hz}$.
    #[deprecated(
        since = "0.4.0",
        note = "Bitte die konsistenten `*_hz`-Methoden verwenden"
    )]
    pub fn magnitude_at(&self, freq_hz: f64, sample_rate_hz: f64) -> FilterResult<f64> {
        self.magnitude_hz(freq_hz, sample_rate_hz)
    }

    /// Logarithmischer Betragsfrequenzgang $20\log_{10}|H(f)|$ in $\text{dB}$.
    pub fn magnitude_db_hz(&self, freq_hz: f64, sample_rate_hz: f64) -> FilterResult<f64> {
        Ok(mag_to_db(self.magnitude_hz(freq_hz, sample_rate_hz)?))
    }

    /// Logarithmischer Betragsfrequenzgang $20\log_{10}|H(f)|$ in $\text{dB}$.
    #[deprecated(
        since = "0.4.0",
        note = "Bitte die konsistenten `*_hz`-Methoden verwenden"
    )]
    pub fn magnitude_db_at(&self, freq_hz: f64, sample_rate_hz: f64) -> FilterResult<f64> {
        self.magnitude_db_hz(freq_hz, sample_rate_hz)
    }

    /// Phasengang $\arg H(f)$ in Radiant.
    pub fn phase_rad_hz(&self, freq_hz: f64, sample_rate_hz: f64) -> FilterResult<f64> {
        Ok(self.freq_response_hz(freq_hz, sample_rate_hz)?.arg())
    }

    /// Phasengang $\arg H(f)$ in Radiant.
    #[deprecated(
        since = "0.4.0",
        note = "Bitte die konsistenten `*_hz`-Methoden verwenden"
    )]
    pub fn phase_rad_at(&self, freq_hz: f64, sample_rate_hz: f64) -> FilterResult<f64> {
        self.phase_rad_hz(freq_hz, sample_rate_hz)
    }

    /// Phasengang $\arg H(f)$ in Grad.
    pub fn phase_deg_hz(&self, freq_hz: f64, sample_rate_hz: f64) -> FilterResult<f64> {
        Ok(self.phase_rad_hz(freq_hz, sample_rate_hz)?.to_degrees())
    }

    /// Phasengang $\arg H(f)$ in Grad.
    #[deprecated(
        since = "0.4.0",
        note = "Bitte die konsistenten `*_hz`-Methoden verwenden"
    )]
    pub fn phase_deg_at(&self, freq_hz: f64, sample_rate_hz: f64) -> FilterResult<f64> {
        self.phase_deg_hz(freq_hz, sample_rate_hz)
    }

    /// Analytische Gruppenlaufzeit $\tau_g(\omega)$ in Samples.
    pub fn group_delay_samples(&self, omega: f64) -> f64 {
        self.sections
            .iter()
            .map(|sec| sec.group_delay_samples(omega))
            .sum()
    }

    /// Analytische Gruppenlaufzeit $\tau_g(f)$ in Sekunden bei Frequenz `freq_hz` in $\text{Hz}$.
    pub fn group_delay_seconds(&self, freq_hz: f64, sample_rate_hz: f64) -> FilterResult<f64> {
        let omega = digital_freq_to_omega(freq_hz, sample_rate_hz)?;
        Ok(self.group_delay_samples(omega) / sample_rate_hz)
    }

    /// Batch-Auswertung $H(e^{j\omega})$ für normierte Kreisfrequenzen ($\text{rad/Sample}$).
    pub fn freqz(&self, omegas: &[f64]) -> Vec<Complex64> {
        omegas.iter().map(|&w| self.freq_response(w)).collect()
    }

    /// Batch-Auswertung $H(e^{j 2\pi f / f_s})$ für Frequenzen in $\text{Hz}$.
    pub fn freqz_hz(&self, freqs_hz: &[f64], sample_rate_hz: f64) -> FilterResult<Vec<Complex64>> {
        freqs_hz
            .iter()
            .map(|&f| self.freq_response_hz(f, sample_rate_hz))
            .collect()
    }

    /// Diskrete Impulsantwort $h[0..num\_samples]$ bei Einheitsimpuls $x = [1, 0, 0, \dots]$.
    pub fn impulse_response(&self, num_samples: usize) -> Vec<f64> {
        let mut s = self.streaming();
        let mut out = Vec::with_capacity(num_samples);
        for n in 0..num_samples {
            out.push(s.process_sample(if n == 0 { 1.0 } else { 0.0 }));
        }
        out
    }

    /// Diskrete Sprungantwort $s[0..num\_samples]$ bei Einheitssprung $x \equiv 1$.
    pub fn step_response(&self, num_samples: usize) -> Vec<f64> {
        let mut s = self.streaming();
        let mut out = Vec::with_capacity(num_samples);
        for _ in 0..num_samples {
            out.push(s.process_sample(1.0));
        }
        out
    }

    /// Überführt dieses Filter in eine zustandsbehaftete Streaming-Instanz.
    pub fn into_streaming(self) -> StreamingSos {
        let states = vec![[0.0; 2]; self.sections.len()];
        StreamingSos {
            filter: self,
            states,
        }
    }

    /// Erzeugt eine neue zustandsbehaftete Streaming-Instanz als Klon dieses Filters.
    pub fn streaming(&self) -> StreamingSos {
        self.clone().into_streaming()
    }
}

/// Zustandsbehaftete Streaming-Ausführung eines [`SosFilter`] in
/// *Direct Form II Transposed* (numerisch robust, 2 Verzögerungsspeicher pro Biquad).
#[derive(Debug, Clone)]
pub struct StreamingSos {
    filter: SosFilter,
    states: Vec<[f64; 2]>,
}

impl StreamingSos {
    /// Setzt alle internen Filterzustände auf `0.0` zurück.
    pub fn reset(&mut self) {
        self.states.fill([0.0, 0.0]);
    }

    /// Initialisiert die internen Filterzustände auf den eingeschwungenen Zustand
    /// für einen konstanten Eingangswert `x0`.
    pub fn set_steady_state(&mut self, x0: f64) {
        let unit_zi = self.filter.steady_state_zi();
        for (state, zi) in self.states.iter_mut().zip(unit_zi.iter()) {
            *state = [zi[0] * x0, zi[1] * x0];
        }
    }

    /// Verarbeitet ein einzelnes Sample und gibt das gefilterte Sample zurück.
    #[inline]
    pub fn process_sample(&mut self, mut x: f64) -> f64 {
        for (sec, state) in self.filter.sections.iter().zip(self.states.iter_mut()) {
            let (b, a) = sec.coeffs();
            let y = b[0] * x + state[0];
            state[0] = b[1] * x - a[1] * y + state[1];
            state[1] = b[2] * x - a[2] * y;
            x = y;
        }
        x
    }

    /// Filtert ein Slice *in-place*, ohne zusätzlichen Speicher zu allokieren.
    pub fn process_chunk_in_place(&mut self, samples: &mut [f64]) {
        for s in samples {
            *s = self.process_sample(*s);
        }
    }

    /// Filtert `input` in `out`, ohne zusätzlichen Speicher zu allokieren.
    pub fn process_into(&mut self, input: &[f64], out: &mut [f64]) -> FilterResult<()> {
        if input.len() != out.len() {
            return Err(FilterError::BufferLengthMismatch {
                expected: input.len(),
                actual: out.len(),
            });
        }
        for (&x, y) in input.iter().zip(out.iter_mut()) {
            *y = self.process_sample(x);
        }
        Ok(())
    }

    /// Initialisiert die internen `f64`-Filterzustände auf den stationären `f32`-Gleichanteil `x0`.
    #[inline]
    pub fn set_steady_state_f32(&mut self, x0: f32) {
        self.set_steady_state(f64::from(x0));
    }

    /// Verarbeitet ein einzelnes `f32`-Sample mit interner `f64`-Zustandsarithmetik.
    #[inline]
    pub fn process_sample_f32(&mut self, x: f32) -> f32 {
        self.process_sample(f64::from(x)) as f32
    }

    /// Filtert ein `f32`-Slice *in-place* (interne `f64`-Zustände, allokationsfrei).
    #[inline]
    pub fn process_chunk_f32(&mut self, samples: &mut [f32]) {
        for s in samples {
            *s = self.process_sample_f32(*s);
        }
    }

    /// Filtert ein `f32`-Slice *in-place* (Alias zu [`Self::process_chunk_f32`]).
    #[inline]
    pub fn process_chunk_in_place_f32(&mut self, samples: &mut [f32]) {
        self.process_chunk_f32(samples);
    }

    /// Filtert `input` (`f32`) allokationsfrei in `out` (`f32`) mit internen `f64`-Zuständen.
    pub fn process_into_f32(&mut self, input: &[f32], out: &mut [f32]) -> FilterResult<()> {
        if input.len() != out.len() {
            return Err(FilterError::BufferLengthMismatch {
                expected: input.len(),
                actual: out.len(),
            });
        }
        for (&x, y) in input.iter().zip(out.iter_mut()) {
            *y = self.process_sample_f32(x);
        }
        Ok(())
    }
}

/// Validiert Kammfilter-Parameter und gibt `(n, b0, b_n, a_n)` zurück.
fn comb_params(
    f0_hz: f64,
    q: f64,
    kind: CombKind,
    pass_zero: bool,
    sample_rate_hz: f64,
) -> FilterResult<(usize, f64, f64, f64)> {
    if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
        return Err(FilterError::InvalidSampleRate(sample_rate_hz));
    }
    if !f0_hz.is_finite() || f0_hz <= 0.0 || f0_hz >= sample_rate_hz {
        return Err(FilterError::InvalidCutoff {
            cutoff_hz: f0_hz,
            nyquist_hz: sample_rate_hz,
        });
    }
    let n_float = sample_rate_hz / f0_hz;
    let n_round = n_float.round();
    if n_round < 2.0 || (n_float - n_round).abs() > 1e-6 * n_round {
        return Err(FilterError::InvalidParameter {
            name: "f0_hz",
            value: f0_hz,
            reason: "sample_rate_hz / f0_hz muss ganzzahlig >= 2 sein",
        });
    }
    let n = n_round as usize;
    if n > MAX_COMB_ORDER {
        return Err(FilterError::OrderTooHigh {
            order: n,
            max: MAX_COMB_ORDER,
        });
    }
    if !q.is_finite() || q <= 1.0 {
        return Err(FilterError::InvalidQualityFactor(q));
    }
    let beta = (0.5 * PI / q).tan();
    let g = 1.0 / (1.0 + beta);
    let (b0, b_n) = match kind {
        CombKind::Notch => (g, if pass_zero { g } else { -g }),
        CombKind::Peak => (1.0 - g, if pass_zero { -(1.0 - g) } else { 1.0 - g }),
    };
    let a_n = if pass_zero {
        2.0 * g - 1.0
    } else {
        -(2.0 * g - 1.0)
    };
    Ok((n, b0, b_n, a_n))
}

/// Erzeugt ein digitales IIR-Kammfilter in Übertragungsfunktionsform (`scipy.signal.iircomb`).
pub fn iircomb_tf(
    f0_hz: f64,
    q: f64,
    kind: CombKind,
    pass_zero: bool,
    sample_rate_hz: f64,
) -> FilterResult<DigitalTf> {
    let (n, b0, b_n, a_n) = comb_params(f0_hz, q, kind, pass_zero, sample_rate_hz)?;
    let mut b = vec![0.0_f64; n + 1];
    let mut a = vec![0.0_f64; n + 1];
    b[0] = b0;
    b[n] = b_n;
    a[0] = 1.0;
    a[n] = a_n;
    DigitalTf::new(b, a)
}

/// Erzeugt die `n` exakten, exakt konjugiert-symmetrischen Wurzeln von $z^n = \text{rhs}$.
fn nth_roots_symmetric(n: usize, radius: f64, positive_rhs: bool) -> Vec<Complex64> {
    if radius == 0.0 {
        return vec![Complex64::new(0.0, 0.0); n];
    }
    let mut out = Vec::with_capacity(n);
    if positive_rhs {
        out.push(Complex64::new(radius, 0.0));
        let half = (n - 1) / 2;
        for k in 1..=half {
            let angle = 2.0 * PI * (k as f64) / (n as f64);
            let (s, c) = angle.sin_cos();
            out.push(Complex64::new(radius * c, radius * s));
            out.push(Complex64::new(radius * c, -radius * s));
        }
        if n.is_multiple_of(2) {
            out.push(Complex64::new(-radius, 0.0));
        }
    } else {
        let half = n / 2;
        for k in 0..half {
            let angle = PI * ((2 * k + 1) as f64) / (n as f64);
            let (s, c) = angle.sin_cos();
            out.push(Complex64::new(radius * c, radius * s));
            out.push(Complex64::new(radius * c, -radius * s));
        }
        if !n.is_multiple_of(2) {
            out.push(Complex64::new(-radius, 0.0));
        }
    }
    out
}

/// Erzeugt ein digitales IIR-Kammfilter als numerisch stabile [`SosFilter`]-Kaskade
/// über analytische Pol-/Nullstellenfaktorisierung (`scipy.signal.iircomb`).
pub fn iircomb(
    f0_hz: f64,
    q: f64,
    kind: CombKind,
    pass_zero: bool,
    sample_rate_hz: f64,
) -> FilterResult<SosFilter> {
    let (n, b0, b_n, a_n) = comb_params(f0_hz, q, kind, pass_zero, sample_rate_hz)?;
    let zeros = nth_roots_symmetric(n, 1.0, -b_n / b0 > 0.0);
    let rho_n = -a_n;
    let poles = if rho_n == 0.0 {
        vec![Complex64::new(0.0, 0.0); n]
    } else {
        nth_roots_symmetric(n, rho_n.abs().powf(1.0 / (n as f64)), rho_n > 0.0)
    };
    let zpk = DigitalZpk::new(zeros, poles, b0)?;
    SosFilter::from_digital_zpk(&zpk)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    #[test]
    fn iircomb_matches_tf_and_satisfies_notch_peak_invariants() {
        let fs = 200.0;
        let f0 = 50.0; // N = 4
        let q = 20.0;

        for pass_zero in [false, true] {
            let notch_sos = iircomb(f0, q, CombKind::Notch, pass_zero, fs).unwrap();
            let notch_tf = iircomb_tf(f0, q, CombKind::Notch, pass_zero, fs).unwrap();
            let peak_sos = iircomb(f0, q, CombKind::Peak, pass_zero, fs).unwrap();
            assert!(notch_sos.is_stable() && peak_sos.is_stable());

            for k in 0..=40 {
                let f = 100.0 * (k as f64) / 40.0;
                let h_sos = notch_sos.freq_response_hz(f, fs).unwrap();
                let h_tf = notch_tf.freq_response_hz(f, fs).unwrap();
                let h_peak = peak_sos.freq_response_hz(f, fs).unwrap();
                assert!((h_sos - h_tf).norm() < 1e-11);
                assert!((h_sos + h_peak - Complex64::new(1.0, 0.0)).norm() < 1e-11);
            }

            if !pass_zero {
                // Kerben bei k * 50 Hz (0, 50, 100), Maxima bei 25, 75.
                assert!(notch_sos.magnitude_hz(0.0, fs).unwrap() < 1e-12);
                assert!(notch_sos.magnitude_hz(50.0, fs).unwrap() < 1e-12);
                assert_abs_diff_eq!(notch_sos.magnitude_hz(25.0, fs).unwrap(), 1.0, epsilon = 1e-12);
                assert_abs_diff_eq!(peak_sos.magnitude_hz(50.0, fs).unwrap(), 1.0, epsilon = 1e-12);
            } else {
                // Durchlass bei k * 50 Hz (0, 50, 100), Kerben bei 25, 75.
                assert_abs_diff_eq!(notch_sos.magnitude_hz(0.0, fs).unwrap(), 1.0, epsilon = 1e-12);
                assert_abs_diff_eq!(notch_sos.magnitude_hz(50.0, fs).unwrap(), 1.0, epsilon = 1e-12);
                assert!(notch_sos.magnitude_hz(25.0, fs).unwrap() < 1e-12);
                assert_abs_diff_eq!(peak_sos.magnitude_hz(25.0, fs).unwrap(), 1.0, epsilon = 1e-12);
            }
        }

        // Komfort-Konstruktoren & Validierung.
        assert_eq!(
            SosFilter::comb_notch(f0, q, fs).unwrap(),
            iircomb(f0, q, CombKind::Notch, false, fs).unwrap()
        );
        assert_eq!(
            SosFilter::comb_peak(f0, q, fs).unwrap(),
            iircomb(f0, q, CombKind::Peak, false, fs).unwrap()
        );
        assert!(iircomb(37.0, q, CombKind::Notch, false, fs).is_err());
        assert!(iircomb(f0, 0.5, CombKind::Notch, false, fs).is_err());
    }

    #[test]
    fn sos_impulse_step_and_freqz_are_consistent() {
        let fs = 48_000.0;
        let sos = SosFilter::butter_lowpass(4, 2_000.0, fs).unwrap();
        let omegas = [0.0, 0.1, 0.5, 1.5, PI];
        let batch = sos.freqz(&omegas);
        for (w, h) in omegas.iter().zip(batch) {
            assert!((h - sos.freq_response(*w)).norm() < 1e-15);
        }

        let imp = sos.impulse_response(128);
        let step = sos.step_response(128);
        let mut cum = 0.0;
        for (&h, &s) in imp.iter().zip(&step) {
            cum += h;
            assert_abs_diff_eq!(s, cum, epsilon = 1e-14);
        }
        assert_abs_diff_eq!(*step.last().unwrap(), 1.0, epsilon = 1e-3);
    }

    #[test]
    fn streaming_sos_f32_matches_f64_and_stays_stable_at_low_cutoff() {
        let fs = 96_000.0;
        let bq = Biquad::peaking(20.0, 10.0, 6.0, fs).unwrap();
        let sos = SosFilter::from_sections(vec![bq]).unwrap();
        let mut s64 = sos.streaming();
        let mut s32 = sos.streaming();

        let input64: Vec<f64> = (0..10_000)
            .map(|n| (core::f64::consts::TAU * 20.0 * (n as f64) / fs).sin() * 0.5)
            .collect();
        let input32: Vec<f32> = input64.iter().map(|&v| v as f32).collect();
        let mut out64 = vec![0.0_f64; input64.len()];
        let mut out32 = vec![0.0_f32; input32.len()];

        s64.process_into(&input64, &mut out64).unwrap();
        s32.process_into_f32(&input32, &mut out32).unwrap();
        for (&a, &b) in out64.iter().zip(&out32) {
            assert!(b.is_finite());
            assert!((f64::from(b) - a).abs() < 1e-4, "f32/f64 diff: {}", (f64::from(b) - a).abs());
        }

        // In-place chunk & steady-state f32.
        let mut dc32 = [1.5_f32; 32];
        let mut dc_stream = sos.streaming();
        dc_stream.set_steady_state_f32(1.5);
        dc_stream.process_chunk_in_place_f32(&mut dc32);
        for &v in &dc32 {
            assert_abs_diff_eq!(v, 1.5_f32, epsilon = 1e-5);
        }
        assert!(dc_stream.process_into_f32(&[1.0; 2], &mut [0.0; 1]).is_err());
    }
}
