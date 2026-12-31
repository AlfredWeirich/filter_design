//! Pegelüberwachung (Clipping-Erkennung), Duplex-Audio-Abstraktion, Loopback-Latenzkalibrierung
//! und optionales `cpal`-Hardware-Backend (Feature `audio`).

use crate::analysis::estimate_delay_samples;
use crate::error::{MeasureError, MeasureResult};
use crate::stimulus::{LogSweepConfig, amplitude_to_dbfs, generate_log_sweep};

/// Pegel-Kennwerte eines aufgezeichneten Kanals.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LevelMetrics {
    /// Spitzenamplitude (`>= 0.0`).
    pub peak_linear: f64,
    /// Spitzenpegel in $\text{dBFS}$.
    pub peak_dbfs: f64,
    /// Effektivwert (RMS) linear.
    pub rms_linear: f64,
    /// Effektivwert in $\text{dBFS}$.
    pub rms_dbfs: f64,
    /// `true`, falls mindestens ein Sample die Clipping-Schwelle überschritten hat.
    pub clipped: bool,
}

/// Berechnet Spitzen-/RMS-Pegel und erkennt Übersteuerungen gegenüber `clip_threshold_dbfs`.
pub fn monitor_levels(samples: &[f64], clip_threshold_dbfs: f64) -> LevelMetrics {
    if samples.is_empty() {
        return LevelMetrics {
            peak_linear: 0.0,
            peak_dbfs: f64::NEG_INFINITY,
            rms_linear: 0.0,
            rms_dbfs: f64::NEG_INFINITY,
            clipped: false,
        };
    }
    let mut peak = 0.0_f64;
    let mut sq_sum = 0.0_f64;
    for &s in samples {
        let a = s.abs();
        if a > peak {
            peak = a;
        }
        sq_sum += s * s;
    }
    let rms = (sq_sum / (samples.len() as f64)).sqrt();
    let peak_dbfs = amplitude_to_dbfs(peak);
    let rms_dbfs = amplitude_to_dbfs(rms);
    LevelMetrics {
        peak_linear: peak,
        peak_dbfs,
        rms_linear: rms,
        rms_dbfs,
        clipped: peak_dbfs >= clip_threshold_dbfs,
    }
}

/// Prüft sämtliche Aufnahmekanäle auf Übersteuerung und liefert bei Bedarf [`MeasureError::ClippingDetected`].
pub fn ensure_no_clipping(channels: &[Vec<f64>], threshold_dbfs: f64) -> MeasureResult<()> {
    for ch in channels {
        let m = monitor_levels(ch, threshold_dbfs);
        if m.clipped {
            return Err(MeasureError::ClippingDetected {
                peak_dbfs: m.peak_dbfs,
                threshold_dbfs,
            });
        }
    }
    Ok(())
}

/// Konfiguration einer gleichzeitigen Wiedergabe- und Aufnahmemessung.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DuplexCaptureConfig {
    /// Ziel-Abtastrate in $\text{Hz}$.
    pub sample_rate_hz: u32,
    /// Anzahl aufzuzeichnender Eingangskanäle (`>= 1`).
    pub input_channels: usize,
    /// Zusätzliche Aufnahmezeit nach Stimulus-Ende in Samples (für Nachhall/Latenz).
    pub extra_tail_samples: usize,
    /// Clipping-Warnschwelle in $\text{dBFS}$ (z. B. `-0.1`).
    pub clip_threshold_dbfs: f64,
}

impl Default for DuplexCaptureConfig {
    fn default() -> Self {
        Self {
            sample_rate_hz: 48_000,
            input_channels: 1,
            extra_tail_samples: 4_800,
            clip_threshold_dbfs: -0.1,
        }
    }
}

/// Ergebnis einer Duplex-Audio-Messung.
#[derive(Debug, Clone, PartialEq)]
pub struct DuplexCaptureResult {
    /// Effektive Abtastrate in $\text{Hz}$.
    pub sample_rate_hz: u32,
    /// Aufgezeichnete Kanäle (`recorded[ch][sample]`).
    pub recorded: Vec<Vec<f64>>,
    /// Pegel-Metriken je Kanal.
    pub levels: Vec<LevelMetrics>,
}

/// Abstrakte Schnittstelle für gleichzeitiges Abspielen und Aufnehmen (real via `cpal` oder simuliert).
pub trait DuplexAudioBackend {
    /// Spielt `stimulus` (Mono) ab und zeichnet gleichzeitig `config.input_channels` Kanäle auf.
    fn play_and_record(
        &mut self,
        stimulus: &[f64],
        config: DuplexCaptureConfig,
    ) -> MeasureResult<DuplexCaptureResult>;
}

/// Ergebnis der Loopback-Latenzkalibrierung.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LoopbackCalibration {
    /// Gemessene ganzzahlige Roundtrip-Latenz in Samples.
    pub latency_samples: usize,
    /// Parabolisch verfeinerte Subsample-Latenz in Samples.
    pub subsample_latency_samples: f64,
    /// Roundtrip-Latenz in Sekunden.
    pub latency_seconds: f64,
    /// Normierte Korrelation des Kalibrierimpulses.
    pub peak_correlation: f64,
}

/// Bestimmt die Roundtrip-Latenz einer Soundkarte per kurzem Log-Sweep-Loopback auf Sample genau.
pub fn calibrate_loopback_latency<B: DuplexAudioBackend>(
    backend: &mut B,
    sample_rate_hz: u32,
    level_dbfs: f64,
) -> MeasureResult<LoopbackCalibration> {
    let sweep = generate_log_sweep(LogSweepConfig {
        sample_rate_hz: sample_rate_hz as f64,
        f_start_hz: 100.0,
        f_end_hz: (0.42 * (sample_rate_hz as f64)).min(18_000.0),
        duration_seconds: 0.15,
        level_dbfs,
        fade_in_seconds: 0.005,
        fade_out_seconds: 0.005,
    })?;
    let cfg = DuplexCaptureConfig {
        sample_rate_hz,
        input_channels: 1,
        extra_tail_samples: (0.15 * (sample_rate_hz as f64)).round() as usize,
        clip_threshold_dbfs: -0.1,
    };
    let cap = backend.play_and_record(&sweep.samples, cfg)?;
    ensure_no_clipping(&cap.recorded, cfg.clip_threshold_dbfs)?;
    let ch0 = cap.recorded.first().ok_or_else(|| {
        MeasureError::AudioDeviceError("Loopback-Aufnahme enthält keinen Eingangskanal".to_owned())
    })?;
    let delay = estimate_delay_samples(&sweep.samples, ch0, sample_rate_hz as f64, true)?;
    Ok(LoopbackCalibration {
        latency_samples: delay.delay_samples.max(0) as usize,
        subsample_latency_samples: delay.subsample_delay_samples.max(0.0),
        latency_seconds: delay.delay_seconds.max(0.0),
        peak_correlation: delay.peak_correlation,
    })
}

/// Deterministisches Offline-Loopback-Backend für Tests und Simulationen ohne Audio-Hardware.
#[derive(Debug, Clone)]
pub struct SimulatedLoopbackBackend {
    /// Konfigurierte Roundtrip-Verzögerung in Samples.
    pub delay_samples: usize,
    /// Lineare Kanalverstärkung.
    pub gain: f64,
    /// Optionale additive Rauschamplitude (linear).
    pub noise_amp: f64,
    seed: u64,
}

impl SimulatedLoopbackBackend {
    /// Erzeugt ein deterministisches Loopback-Backend.
    pub fn new(delay_samples: usize, gain: f64, noise_amp: f64, seed: u64) -> Self {
        Self {
            delay_samples,
            gain,
            noise_amp,
            seed,
        }
    }

    fn next_noise(&mut self) -> f64 {
        self.seed = self.seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.seed;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        let u = ((z >> 11) as f64) / ((1u64 << 53) as f64);
        self.noise_amp * (2.0 * u - 1.0)
    }
}

impl DuplexAudioBackend for SimulatedLoopbackBackend {
    fn play_and_record(
        &mut self,
        stimulus: &[f64],
        config: DuplexCaptureConfig,
    ) -> MeasureResult<DuplexCaptureResult> {
        if config.input_channels == 0 {
            return Err(MeasureError::InvalidParameter {
                name: "input_channels",
                value: 0.0,
                reason: "muss >= 1 sein",
            });
        }
        let total = stimulus.len() + config.extra_tail_samples;
        let mut recorded = Vec::with_capacity(config.input_channels);
        let mut levels = Vec::with_capacity(config.input_channels);
        for _ in 0..config.input_channels {
            let mut ch = Vec::with_capacity(total);
            for i in 0..total {
                let sig = if i >= self.delay_samples && i - self.delay_samples < stimulus.len() {
                    self.gain * stimulus[i - self.delay_samples]
                } else {
                    0.0
                };
                ch.push(sig + self.next_noise());
            }
            levels.push(monitor_levels(&ch, config.clip_threshold_dbfs));
            recorded.push(ch);
        }
        Ok(DuplexCaptureResult {
            sample_rate_hz: config.sample_rate_hz,
            recorded,
            levels,
        })
    }
}

// ============================================================================
// Optionales cpal-Hardware-Backend (Feature `audio`)
// ============================================================================

#[cfg(feature = "audio")]
mod cpal_backend {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
    use cpal::{Device, SampleFormat, SampleRate, StreamConfig};

    /// Beschreibung eines verfügbaren System-Audiogeräts.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct AudioDeviceInfo {
        /// Anzeigename des Geräts.
        pub name: String,
        /// `true`, falls Eingabekanäle vorhanden sind.
        pub supports_input: bool,
        /// `true`, falls Ausgabekanäle vorhanden sind.
        pub supports_output: bool,
    }

    /// Listet sämtliche verfügbaren Audio-Ein- und -Ausgabegeräte des Systems auf.
    pub fn list_audio_devices() -> MeasureResult<Vec<AudioDeviceInfo>> {
        let host = cpal::default_host();
        let devices = host
            .devices()
            .map_err(|e| MeasureError::AudioDeviceError(e.to_string()))?;
        let mut out = Vec::new();
        for dev in devices {
            let name = dev.name().unwrap_or_else(|_| "<unbekannt>".to_owned());
            let supports_input = dev.default_input_config().is_ok();
            let supports_output = dev.default_output_config().is_ok();
            out.push(AudioDeviceInfo {
                name,
                supports_input,
                supports_output,
            });
        }
        Ok(out)
    }

    /// Reales Duplex-Audio-Backend auf Basis von [`cpal`] mit vorab allokierten Puffern
    /// (keine Heap-Allokationen im Echtzeit-Audio-Callback).
    pub struct CpalDuplexBackend {
        input_device_name: Option<String>,
        output_device_name: Option<String>,
    }

    impl CpalDuplexBackend {
        /// Nutzt die System-Standardgeräte für Ein- und Ausgabe.
        pub fn default_devices() -> Self {
            Self {
                input_device_name: None,
                output_device_name: None,
            }
        }

        /// Wählt benannte Ein- und Ausgabegeräte (`None` = System-Standard).
        pub fn with_device_names(
            input_device_name: Option<String>,
            output_device_name: Option<String>,
        ) -> Self {
            Self {
                input_device_name,
                output_device_name,
            }
        }

        fn select_input(&self) -> MeasureResult<Device> {
            let host = cpal::default_host();
            match &self.input_device_name {
                None => host.default_input_device().ok_or_else(|| {
                    MeasureError::AudioDeviceError("Kein Standard-Eingabegerät gefunden".to_owned())
                }),
                Some(name) => host
                    .input_devices()
                    .map_err(|e| MeasureError::AudioDeviceError(e.to_string()))?
                    .find(|d| d.name().ok().as_deref() == Some(name.as_str()))
                    .ok_or_else(|| {
                        MeasureError::AudioDeviceError(format!(
                            "Eingabegerät '{name}' nicht gefunden"
                        ))
                    }),
            }
        }

        fn select_output(&self) -> MeasureResult<Device> {
            let host = cpal::default_host();
            match &self.output_device_name {
                None => host.default_output_device().ok_or_else(|| {
                    MeasureError::AudioDeviceError("Kein Standard-Ausgabegerät gefunden".to_owned())
                }),
                Some(name) => host
                    .output_devices()
                    .map_err(|e| MeasureError::AudioDeviceError(e.to_string()))?
                    .find(|d| d.name().ok().as_deref() == Some(name.as_str()))
                    .ok_or_else(|| {
                        MeasureError::AudioDeviceError(format!(
                            "Ausgabegerät '{name}' nicht gefunden"
                        ))
                    }),
            }
        }
    }

    impl DuplexAudioBackend for CpalDuplexBackend {
        fn play_and_record(
            &mut self,
            stimulus: &[f64],
            config: DuplexCaptureConfig,
        ) -> MeasureResult<DuplexCaptureResult> {
            if config.input_channels == 0 {
                return Err(MeasureError::InvalidParameter {
                    name: "input_channels",
                    value: 0.0,
                    reason: "muss >= 1 sein",
                });
            }
            let in_dev = self.select_input()?;
            let out_dev = self.select_output()?;
            let def_in = in_dev
                .default_input_config()
                .map_err(|e| MeasureError::AudioDeviceError(e.to_string()))?;
            let def_out = out_dev
                .default_output_config()
                .map_err(|e| MeasureError::AudioDeviceError(e.to_string()))?;

            let in_sample_format = def_in.sample_format();
            let out_sample_format = def_out.sample_format();
            let in_stream_cfg = StreamConfig {
                channels: def_in.channels(),
                sample_rate: SampleRate(config.sample_rate_hz),
                buffer_size: cpal::BufferSize::Default,
            };
            let out_stream_cfg = StreamConfig {
                channels: def_out.channels(),
                sample_rate: SampleRate(config.sample_rate_hz),
                buffer_size: cpal::BufferSize::Default,
            };

            let total_frames = stimulus.len() + config.extra_tail_samples;
            let rec_ch_count = config.input_channels.min(in_stream_cfg.channels as usize);
            let out_ch_count = out_stream_cfg.channels as usize;
            let in_hw_ch = in_stream_cfg.channels as usize;

            let stim_f32: Arc<[f32]> = stimulus.iter().map(|&v| v as f32).collect();
            let out_cursor = Arc::new(AtomicUsize::new(0));
            let in_cursor = Arc::new(AtomicUsize::new(0));
            let out_done = Arc::new(AtomicBool::new(false));
            let in_done = Arc::new(AtomicBool::new(false));
            let err_slot: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));

            // Vorab allokierter Aufnahmepuffer -> keine Heap-Allokation im Callback.
            let rec_buf = Arc::new(Mutex::new(vec![vec![0.0_f64; total_frames]; rec_ch_count]));

            let rec_buf_cb = Arc::clone(&rec_buf);
            let in_cursor_cb = Arc::clone(&in_cursor);
            let in_done_cb = Arc::clone(&in_done);
            let err_in = Arc::clone(&err_slot);
            let in_err_fn = move |err: cpal::StreamError| {
                if let Ok(mut guard) = err_in.try_lock() {
                    *guard = Some(err.to_string());
                }
                in_done_cb.store(true, Ordering::Release);
            };
            let in_done_flag = Arc::clone(&in_done);
            let in_stream = match in_sample_format {
                SampleFormat::F32 => in_dev.build_input_stream(
                    &in_stream_cfg,
                    move |data: &[f32], _| {
                        let Ok(mut bufs) = rec_buf_cb.try_lock() else {
                            return;
                        };
                        let mut pos = in_cursor_cb.load(Ordering::Relaxed);
                        for frame in data.chunks(in_hw_ch) {
                            if pos >= total_frames {
                                in_done_flag.store(true, Ordering::Release);
                                break;
                            }
                            for (ch, dst) in bufs.iter_mut().enumerate() {
                                dst[pos] = frame.get(ch).copied().unwrap_or(0.0) as f64;
                            }
                            pos += 1;
                        }
                        in_cursor_cb.store(pos, Ordering::Relaxed);
                        if pos >= total_frames {
                            in_done_flag.store(true, Ordering::Release);
                        }
                    },
                    in_err_fn,
                    None,
                ),
                SampleFormat::I16 => in_dev.build_input_stream(
                    &in_stream_cfg,
                    move |data: &[i16], _| {
                        let Ok(mut bufs) = rec_buf_cb.try_lock() else {
                            return;
                        };
                        let mut pos = in_cursor_cb.load(Ordering::Relaxed);
                        for frame in data.chunks(in_hw_ch) {
                            if pos >= total_frames {
                                in_done_flag.store(true, Ordering::Release);
                                break;
                            }
                            for (ch, dst) in bufs.iter_mut().enumerate() {
                                let raw = frame.get(ch).copied().unwrap_or(0);
                                dst[pos] = (raw as f64) / 32_768.0;
                            }
                            pos += 1;
                        }
                        in_cursor_cb.store(pos, Ordering::Relaxed);
                        if pos >= total_frames {
                            in_done_flag.store(true, Ordering::Release);
                        }
                    },
                    in_err_fn,
                    None,
                ),
                other => {
                    return Err(MeasureError::AudioDeviceError(format!(
                        "Nicht unterstütztes Eingabe-Sampleformat: {other:?}"
                    )));
                }
            }
            .map_err(|e| MeasureError::AudioDeviceError(e.to_string()))?;

            let stim_cb = Arc::clone(&stim_f32);
            let out_cursor_cb = Arc::clone(&out_cursor);
            let out_done_cb = Arc::clone(&out_done);
            let err_out = Arc::clone(&err_slot);
            let out_err_fn = move |err: cpal::StreamError| {
                if let Ok(mut guard) = err_out.try_lock() {
                    *guard = Some(err.to_string());
                }
                out_done_cb.store(true, Ordering::Release);
            };
            let out_done_flag = Arc::clone(&out_done);
            let out_stream = match out_sample_format {
                SampleFormat::F32 => out_dev.build_output_stream(
                    &out_stream_cfg,
                    move |data: &mut [f32], _| {
                        let mut pos = out_cursor_cb.load(Ordering::Relaxed);
                        for frame in data.chunks_mut(out_ch_count) {
                            let s = stim_cb.get(pos).copied().unwrap_or(0.0);
                            for slot in frame.iter_mut() {
                                *slot = s;
                            }
                            if pos < total_frames {
                                pos += 1;
                            } else {
                                out_done_flag.store(true, Ordering::Release);
                            }
                        }
                        out_cursor_cb.store(pos, Ordering::Relaxed);
                    },
                    out_err_fn,
                    None,
                ),
                SampleFormat::I16 => out_dev.build_output_stream(
                    &out_stream_cfg,
                    move |data: &mut [i16], _| {
                        let mut pos = out_cursor_cb.load(Ordering::Relaxed);
                        for frame in data.chunks_mut(out_ch_count) {
                            let s = stim_cb.get(pos).copied().unwrap_or(0.0).clamp(-1.0, 1.0);
                            let q = (s * 32_767.0).round() as i16;
                            for slot in frame.iter_mut() {
                                *slot = q;
                            }
                            if pos < total_frames {
                                pos += 1;
                            } else {
                                out_done_flag.store(true, Ordering::Release);
                            }
                        }
                        out_cursor_cb.store(pos, Ordering::Relaxed);
                    },
                    out_err_fn,
                    None,
                ),
                other => {
                    return Err(MeasureError::AudioDeviceError(format!(
                        "Nicht unterstütztes Ausgabe-Sampleformat: {other:?}"
                    )));
                }
            }
            .map_err(|e| MeasureError::AudioDeviceError(e.to_string()))?;

            in_stream
                .play()
                .map_err(|e| MeasureError::AudioDeviceError(e.to_string()))?;
            out_stream
                .play()
                .map_err(|e| MeasureError::AudioDeviceError(e.to_string()))?;

            let timeout_iters =
                ((total_frames as f64 / config.sample_rate_hz as f64 + 5.0) / 0.005).ceil() as usize;
            for _ in 0..timeout_iters {
                if in_done.load(Ordering::Acquire) {
                    break;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            drop(out_stream);
            drop(in_stream);

            if let Ok(guard) = err_slot.lock()
                && let Some(msg) = guard.as_ref()
            {
                return Err(MeasureError::AudioDeviceError(msg.clone()));
            }

            let recorded = rec_buf
                .lock()
                .map_err(|_| MeasureError::AudioDeviceError("Aufnahmepuffer-Lock vergiftet".to_owned()))?
                .clone();
            let levels: Vec<LevelMetrics> = recorded
                .iter()
                .map(|ch| monitor_levels(ch, config.clip_threshold_dbfs))
                .collect();

            Ok(DuplexCaptureResult {
                sample_rate_hz: config.sample_rate_hz,
                recorded,
                levels,
            })
        }
    }
}

#[cfg(feature = "audio")]
pub use cpal_backend::{AudioDeviceInfo, CpalDuplexBackend, list_audio_devices};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loopback_calibration_is_sample_exact_and_clipping_is_detected() {
        for expected in [0usize, 1, 37, 512, 2_049] {
            let mut backend = SimulatedLoopbackBackend::new(expected, 0.7, 1e-4, 99);
            let cal = calibrate_loopback_latency(&mut backend, 48_000, -12.0).unwrap();
            assert_eq!(
                cal.latency_samples, expected,
                "Erwartet {expected} Samples, gemessen {}",
                cal.latency_samples
            );
            assert!(cal.peak_correlation > 0.99);
        }

        let clipped = vec![vec![0.1, -0.5, 0.995, -0.2]];
        assert!(matches!(
            ensure_no_clipping(&clipped, -0.1),
            Err(MeasureError::ClippingDetected { .. })
        ));
    }
}
