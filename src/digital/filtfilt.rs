//! Nullphasige Vorwärts-/Rückwärtsfilterung (`filtfilt`) mit Odd-Extension Edge-Padding
//! und wiederverwendbarem Scratch-Speicher.

use crate::digital::biquad::Biquad;
use crate::digital::sos::SosFilter;
use crate::error::{FilterError, FilterResult};

/// Wiederverwendbarer Arbeitsspeicher für allokationsfreies [`SosFilter::filtfilt_with_scratch`].
#[derive(Debug, Clone, Default)]
pub struct FiltfiltScratch {
    padded: Vec<f64>,
    unit_zi: Vec<[f64; 2]>,
    states: Vec<[f64; 2]>,
}

impl FiltfiltScratch {
    /// Erzeugt einen leeren Scratch-Puffer.
    pub fn new() -> Self {
        Self::default()
    }

    /// Erzeugt einen Scratch-Puffer mit vorallokierter Kapazität für Signallänge `signal_len`
    /// und `num_sections` Biquad-Sektionen.
    pub fn with_capacity(signal_len: usize, num_sections: usize) -> Self {
        let padlen = 3 * (2 * num_sections + 1);
        Self {
            padded: Vec::with_capacity(signal_len + 2 * padlen),
            unit_zi: Vec::with_capacity(num_sections),
            states: Vec::with_capacity(num_sections),
        }
    }

    /// Aktuelle Kapazität des internen gepaddeten Signalpuffers (in Samples).
    #[inline]
    pub fn padded_capacity(&self) -> usize {
        self.padded.capacity()
    }
}

impl SosFilter {
    /// Standard-Padding-Länge analog zu `scipy.signal.sosfiltfilt`:
    /// `3 * (2 * num_sections + 1)`.
    #[inline]
    pub fn default_padlen(&self) -> usize {
        3 * (2 * self.sections().len() + 1)
    }

    /// Wendet den Filter nullphasig (vorwärts und rückwärts) unter Wiederverwendung
    /// von `scratch` an, um wiederholte Heap-Allokationen im Hot-Path zu vermeiden.
    ///
    /// # Eigenschaften
    /// * **Nullphase:** Keine Phasenverschiebung und keine Gruppenlaufzeit.
    /// * **Betragsgang:** $|H(e^{j\omega})|^2$ (doppelte Flankensteilheit, $-6\,\text{dB}$ bei $-3\,\text{dB}$-Eckfrequenz).
    /// * **Edge-Padding:** Punktgespiegelte Fortsetzung (*odd extension*) an beiden Rändern.
    pub fn filtfilt_with_scratch(
        &self,
        input: &[f64],
        out: &mut [f64],
        scratch: &mut FiltfiltScratch,
    ) -> FilterResult<()> {
        if !self.is_stable() {
            return Err(FilterError::SynthesisFailed(
                "filtfilt erfordert ein asymptotisch stabiles SosFilter (alle Pole innerhalb des Einheitskreises)"
                    .into(),
            ));
        }
        if input.len() != out.len() {
            return Err(FilterError::BufferLengthMismatch {
                expected: input.len(),
                actual: out.len(),
            });
        }

        let padlen = self.default_padlen();
        let min_len = padlen + 1;
        let n = input.len();
        if n < min_len {
            return Err(FilterError::SignalTooShort { len: n, min_len });
        }

        // 1. Odd-Extension an beiden Signalrändern in scratch.padded aufbauen.
        let total_len = n + 2 * padlen;
        scratch.padded.clear();
        scratch.padded.reserve(total_len);

        let first = input[0];
        for i in (1..=padlen).rev() {
            scratch.padded.push(2.0 * first - input[i]);
        }
        scratch.padded.extend_from_slice(input);
        let last = input[n - 1];
        for i in 1..=padlen {
            scratch.padded.push(2.0 * last - input[n - 1 - i]);
        }

        // 2. Kumulative Gleichgewichtszustände für x = 1.0 einmalig berechnen.
        let sections = self.sections();
        self.write_steady_state_zi(&mut scratch.unit_zi);
        scratch.states.resize(sections.len(), [0.0, 0.0]);

        // 3. Vorwärtsdurchlauf mit auf padded[0] skalierten Anfangszuständen.
        let x0 = scratch.padded[0];
        init_scaled_states(&mut scratch.states, &scratch.unit_zi, x0);
        filter_slice_forward(sections, &mut scratch.states, &mut scratch.padded);

        // 4. Rückwärtsdurchlauf direkt per rev()-Iterator ohne Slice-Umkopieren.
        let xr0 = scratch.padded[total_len - 1];
        init_scaled_states(&mut scratch.states, &scratch.unit_zi, xr0);
        filter_slice_backward(sections, &mut scratch.states, &mut scratch.padded);

        // 5. Gepaddeten Rand entfernen und Ergebnis in out kopieren.
        out.copy_from_slice(&scratch.padded[padlen..padlen + n]);
        Ok(())
    }

    /// Wendet den Filter nullphasig auf `input` an und schreibt das Ergebnis in `out`.
    pub fn filtfilt_into(&self, input: &[f64], out: &mut [f64]) -> FilterResult<()> {
        let mut scratch = FiltfiltScratch::with_capacity(input.len(), self.sections().len());
        self.filtfilt_with_scratch(input, out, &mut scratch)
    }

    /// Wendet den Filter nullphasig auf `input` an und gibt das Ergebnis als `Vec<f64>` zurück.
    pub fn filtfilt(&self, input: &[f64]) -> FilterResult<Vec<f64>> {
        let mut out = vec![0.0; input.len()];
        self.filtfilt_into(input, &mut out)?;
        Ok(out)
    }
}

#[inline]
fn init_scaled_states(states: &mut [[f64; 2]], unit_zi: &[[f64; 2]], scale: f64) {
    for (state, zi) in states.iter_mut().zip(unit_zi.iter()) {
        *state = [zi[0] * scale, zi[1] * scale];
    }
}

#[inline]
fn process_df2t(sections: &[Biquad], states: &mut [[f64; 2]], mut x: f64) -> f64 {
    for (sec, state) in sections.iter().zip(states.iter_mut()) {
        let y = sec.b[0] * x + state[0];
        state[0] = sec.b[1] * x - sec.a[1] * y + state[1];
        state[1] = sec.b[2] * x - sec.a[2] * y;
        x = y;
    }
    x
}

fn filter_slice_forward(sections: &[Biquad], states: &mut [[f64; 2]], buf: &mut [f64]) {
    for sample in buf.iter_mut() {
        *sample = process_df2t(sections, states, *sample);
    }
}

fn filter_slice_backward(sections: &[Biquad], states: &mut [[f64; 2]], buf: &mut [f64]) {
    for sample in buf.iter_mut().rev() {
        *sample = process_df2t(sections, states, *sample);
    }
}
