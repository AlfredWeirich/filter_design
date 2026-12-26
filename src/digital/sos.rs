//! Kaskadierter digitaler IIR-Filter ([`SosFilter`]) und zustandsbehaftete
//! Echtzeit-Ausführung ([`StreamingSos`]) in *Direct Form II Transposed*.

use core::f64::consts::TAU;
use num_complex::Complex64;

use crate::digital::bilinear::design_digital_zpk;
use crate::digital::biquad::Biquad;
use crate::digital::zpk2sos::zpk2sos;
use crate::error::{FilterError, FilterResult};
use crate::order::{FilterMaskSpec, OrderEstimate, OrderFamily, estimate_filter_order};
use crate::prototypes::FilterFamily;
use crate::transform::FilterBand;
use crate::zpk::DigitalZpk;

/// Digitaler IIR-Filter als Kaskade von Second-Order Sections ([`Biquad`]).
#[derive(Debug, Clone, PartialEq)]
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
            normalized.push(Biquad::new(sec.b, sec.a)?);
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
            return Err(FilterError::InvalidSampleRate(0.0));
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
            dc_scale *= sec.dc_gain();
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
        let omega = freq_to_omega(freq_hz, sample_rate_hz)?;
        Ok(self.freq_response(omega))
    }

    /// Linearer Betragsfrequenzgang $|H(f)|$ bei `freq_hz` in $\text{Hz}$.
    pub fn magnitude_at(&self, freq_hz: f64, sample_rate_hz: f64) -> FilterResult<f64> {
        Ok(self.freq_response_hz(freq_hz, sample_rate_hz)?.norm())
    }

    /// Logarithmischer Betragsfrequenzgang $20\log_{10}|H(f)|$ in $\text{dB}$.
    pub fn magnitude_db_at(&self, freq_hz: f64, sample_rate_hz: f64) -> FilterResult<f64> {
        let mag = self.magnitude_at(freq_hz, sample_rate_hz)?;
        Ok(if mag == 0.0 {
            f64::NEG_INFINITY
        } else {
            20.0 * mag.log10()
        })
    }

    /// Phasengang $\arg H(f)$ in Radiant.
    pub fn phase_rad_at(&self, freq_hz: f64, sample_rate_hz: f64) -> FilterResult<f64> {
        Ok(self.freq_response_hz(freq_hz, sample_rate_hz)?.arg())
    }

    /// Phasengang $\arg H(f)$ in Grad.
    pub fn phase_deg_at(&self, freq_hz: f64, sample_rate_hz: f64) -> FilterResult<f64> {
        Ok(self.phase_rad_at(freq_hz, sample_rate_hz)?.to_degrees())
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
        let omega = freq_to_omega(freq_hz, sample_rate_hz)?;
        Ok(self.group_delay_samples(omega) / sample_rate_hz)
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
            let y = sec.b[0] * x + state[0];
            state[0] = sec.b[1] * x - sec.a[1] * y + state[1];
            state[1] = sec.b[2] * x - sec.a[2] * y;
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
}

fn freq_to_omega(freq_hz: f64, sample_rate_hz: f64) -> FilterResult<f64> {
    if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
        return Err(FilterError::InvalidSampleRate(sample_rate_hz));
    }
    Ok(TAU * freq_hz / sample_rate_hz)
}
