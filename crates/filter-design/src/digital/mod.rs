//! Digitale IIR- und FIR-Filterpipeline:
//! * **IIR:** Bilineare Transformation, optimale Biquad-Faktorisierung (`zpk2sos`),
//!   Echtzeit-Streaming (*Direct Form II Transposed*) und nullphasiges `filtfilt`.
//! * **FIR:** Linearphasige Windowed-Sinc-Synthese ([`FirFilter`], [`FirWindow`], [`kaiserord`]),
//!   Echtzeit-[`StreamingFir`] und nullphasiges `filter_zero_phase`.

pub mod bilinear;
pub mod biquad;
pub mod filtfilt;
pub mod fir;
pub mod sos;
pub mod zpk2sos;

pub use bilinear::{bilinear_zpk, design_digital_allpass_1st_zpk, design_digital_zpk};
pub use biquad::Biquad;
pub use filtfilt::FiltfiltScratch;
pub use fir::{FirFilter, FirWindow, KaiserOrderEstimate, StreamingFir, kaiserord};
pub use sos::{SosFilter, StreamingSos};
pub use zpk2sos::zpk2sos;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::order::{BandEdgesSpec, FilterMaskSpec, OrderFamily};
    use crate::prototypes::{BesselNorm, FilterFamily};
    use crate::transform::FilterBand;
    use approx::assert_abs_diff_eq;
    use core::f64::consts::PI;

    #[test]
    fn zpk_and_sos_match_across_all_families_and_bands() {
        let fs = 48_000.0;
        let families = [
            FilterFamily::Butterworth,
            FilterFamily::Chebyshev1 { ripple_db: 1.0 },
            FilterFamily::Chebyshev2 {
                stopband_atten_db: 40.0,
            },
            FilterFamily::Elliptic {
                ripple_db: 1.0,
                stopband_atten_db: 45.0,
            },
            FilterFamily::Bessel {
                norm: BesselNorm::Cutoff3dB,
            },
            FilterFamily::LinkwitzRiley,
        ];
        let bands = [
            FilterBand::Lowpass { cutoff_hz: 2_000.0 },
            FilterBand::Highpass { cutoff_hz: 2_000.0 },
            FilterBand::Bandpass {
                low_hz: 800.0,
                high_hz: 4_000.0,
            },
            FilterBand::Bandstop {
                low_hz: 800.0,
                high_hz: 4_000.0,
            },
            FilterBand::Allpass {
                center_hz: 1_500.0,
                q: 1.2,
            },
        ];

        for &family in &families {
            for &band in &bands {
                let zpk = design_digital_zpk(family, 4, band, fs).unwrap();
                let sos = SosFilter::from_digital_zpk(&zpk).unwrap();
                assert!(zpk.is_stable());
                assert!(sos.is_stable());

                for i in 0..30 {
                    let f = 25.0 * 800.0_f64.powf(i as f64 / 29.0);
                    let db_zpk = zpk.magnitude_db_hz(f, fs).unwrap();
                    let db_sos = sos.magnitude_db_at(f, fs).unwrap();
                    if db_zpk.is_finite() && db_zpk > -100.0 {
                        assert_abs_diff_eq!(db_sos, db_zpk, epsilon = 1e-10);
                    } else if db_zpk.is_finite() && db_zpk > -200.0 {
                        assert_abs_diff_eq!(db_sos, db_zpk, epsilon = 1e-9);
                    }

                    let gd_zpk = zpk.group_delay_seconds(f, fs).unwrap();
                    let gd_sos = sos.group_delay_seconds(f, fs).unwrap();
                    assert_abs_diff_eq!(gd_sos, gd_zpk, epsilon = 1e-10);
                }
            }
        }

        // Allpass 1. Ordnung exakt bei fs / 4 -> reines Verzögerungsglied -z^-1.
        let ap1_zpk = design_digital_allpass_1st_zpk(fs * 0.25, fs).unwrap();
        let ap1_sos = SosFilter::from_digital_zpk(&ap1_zpk).unwrap();
        assert!(ap1_sos.is_stable());
        for i in 1..20 {
            let f = 500.0 * i as f64;
            assert_abs_diff_eq!(ap1_sos.magnitude_at(f, fs).unwrap(), 1.0, epsilon = 1e-12);
            assert_abs_diff_eq!(
                ap1_sos.group_delay_seconds(f, fs).unwrap(),
                1.0 / fs,
                epsilon = 1e-12
            );
        }
    }

    #[test]
    fn high_order_and_narrow_bandpass_sos_remain_stable() {
        let fs = 48_000.0;
        let families = [
            FilterFamily::Butterworth,
            FilterFamily::Chebyshev1 { ripple_db: 0.5 },
            FilterFamily::Chebyshev2 {
                stopband_atten_db: 60.0,
            },
            FilterFamily::Elliptic {
                ripple_db: 0.5,
                stopband_atten_db: 60.0,
            },
            FilterFamily::Bessel {
                norm: BesselNorm::Cutoff3dB,
            },
            FilterFamily::LinkwitzRiley,
        ];

        for &family in &families {
            let sos = SosFilter::design(family, 20, FilterBand::Lowpass { cutoff_hz: 3_000.0 }, fs)
                .unwrap();
            assert!(
                sos.is_stable(),
                "Instabil bei Ordnung 20 für Familie {family:?}"
            );
        }

        // Sehr schmaler Bandpass: 45..55 Hz bei fs = 48 kHz (f0 / fs ≈ 0.001)
        let narrow_bp = SosFilter::design(
            FilterFamily::Elliptic {
                ripple_db: 0.5,
                stopband_atten_db: 50.0,
            },
            4,
            FilterBand::Bandpass {
                low_hz: 45.0,
                high_hz: 55.0,
            },
            fs,
        )
        .unwrap();
        assert!(narrow_bp.is_stable());
        assert_abs_diff_eq!(
            narrow_bp.magnitude_db_at(50.0, fs).unwrap(),
            0.0,
            epsilon = 0.6
        );
        assert!(narrow_bp.magnitude_db_at(100.0, fs).unwrap() < -50.0);
    }

    #[test]
    fn digital_mask_design_meets_4x4_specs() {
        let fs = 48_000.0;
        let families = [
            OrderFamily::Butterworth,
            OrderFamily::Chebyshev1,
            OrderFamily::Chebyshev2,
            OrderFamily::Elliptic,
        ];
        let specs = [
            FilterMaskSpec {
                edges: BandEdgesSpec::Lowpass {
                    pass_hz: 2_000.0,
                    stop_hz: 5_000.0,
                },
                gpass_db: 1.0,
                gstop_db: 40.0,
                sample_rate_hz: Some(fs),
            },
            FilterMaskSpec {
                edges: BandEdgesSpec::Highpass {
                    stop_hz: 1_000.0,
                    pass_hz: 2_500.0,
                },
                gpass_db: 1.0,
                gstop_db: 40.0,
                sample_rate_hz: Some(fs),
            },
            FilterMaskSpec {
                edges: BandEdgesSpec::Bandpass {
                    stop_low_hz: 600.0,
                    pass_low_hz: 1_200.0,
                    pass_high_hz: 4_000.0,
                    stop_high_hz: 8_000.0,
                },
                gpass_db: 1.5,
                gstop_db: 45.0,
                sample_rate_hz: Some(fs),
            },
            FilterMaskSpec {
                edges: BandEdgesSpec::Bandstop {
                    pass_low_hz: 600.0,
                    stop_low_hz: 1_500.0,
                    stop_high_hz: 3_000.0,
                    pass_high_hz: 7_000.0,
                },
                gpass_db: 1.0,
                gstop_db: 40.0,
                sample_rate_hz: Some(fs),
            },
        ];

        for spec in &specs {
            let (pass_edges, stop_edges) = match spec.edges {
                BandEdgesSpec::Lowpass { pass_hz, stop_hz }
                | BandEdgesSpec::Highpass { stop_hz, pass_hz } => (vec![pass_hz], vec![stop_hz]),
                BandEdgesSpec::Bandpass {
                    pass_low_hz,
                    pass_high_hz,
                    stop_low_hz,
                    stop_high_hz,
                }
                | BandEdgesSpec::Bandstop {
                    pass_low_hz,
                    pass_high_hz,
                    stop_low_hz,
                    stop_high_hz,
                } => (
                    vec![pass_low_hz, pass_high_hz],
                    vec![stop_low_hz, stop_high_hz],
                ),
            };

            for &fam in &families {
                let (_est, sos) = SosFilter::design_from_mask(fam, spec).unwrap();
                assert!(sos.is_stable());
                for &fp in &pass_edges {
                    let atten = -sos.magnitude_db_at(fp, fs).unwrap();
                    assert!(
                        atten <= spec.gpass_db + 1e-9 && atten >= -1e-9,
                        "Digitaler Durchlassfehler ({fam:?}, fp={fp}): {atten} dB"
                    );
                }
                for &fstop in &stop_edges {
                    let atten = -sos.magnitude_db_at(fstop, fs).unwrap();
                    assert!(
                        atten >= spec.gstop_db - 1e-9,
                        "Digitaler Sperrfehler ({fam:?}, fstop={fstop}): {atten} dB"
                    );
                }
            }
        }
    }

    #[test]
    fn streaming_matches_steady_state_sine_magnitude_and_phase() {
        let fs = 4_000.0;
        let f_sig = 350.0;
        let sos = SosFilter::butter_lowpass(4, 500.0, fs).unwrap();
        let expected_h = sos.freq_response_hz(f_sig, fs).unwrap();
        let expected_mag = expected_h.norm();
        let expected_ph = expected_h.arg();

        let mut stream = sos.streaming();
        let n_total = 1_200;
        let start = 800;
        let mut s_sin = 0.0;
        let mut s_cos = 0.0;

        for n in 0..n_total {
            let arg = 2.0 * PI * f_sig * n as f64 / fs;
            let y = stream.process_sample(arg.sin());
            if n >= start {
                s_sin += y * arg.sin();
                s_cos += y * arg.cos();
            }
        }
        let count = (n_total - start) as f64;
        // Projektion auf sin/cos: Re = A * cos(phi), Im = A * sin(phi)
        let re = 2.0 * s_sin / count;
        let im = 2.0 * s_cos / count;
        let measured_mag = re.hypot(im);
        let measured_ph = im.atan2(re);

        assert_abs_diff_eq!(measured_mag, expected_mag, epsilon = 1e-3);
        assert_abs_diff_eq!(measured_ph, expected_ph, epsilon = 1e-3);
    }

    #[test]
    fn filtfilt_zero_phase_dc_behavior_and_scratch_reuse() {
        let fs = 1_000.0;
        let n = 601;
        let peak_idx = 300;

        let argmax = |slice: &[f64]| -> usize {
            slice
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i)
                .unwrap_or(0)
        };

        // 1. Tiefpass: Nullphase auf Gauß-Puls + DC erhalten + Scratch-Wiederverwendung
        let lp = SosFilter::butter_lowpass(4, 60.0, fs).unwrap();
        let pulse: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64 - peak_idx as f64) / 20.0;
                (-0.5 * t * t).exp() + 0.05 * (2.0 * PI * 350.0 * i as f64 / fs).sin()
            })
            .collect();
        let mut forward = pulse.clone();
        lp.streaming().process_chunk_in_place(&mut forward);
        assert!(argmax(&forward) > peak_idx + 2);

        let mut out1 = vec![0.0; n];
        let mut out2 = vec![0.0; n];
        let mut scratch = FiltfiltScratch::new();
        lp.filtfilt_with_scratch(&pulse, &mut out1, &mut scratch)
            .unwrap();
        let cap_after_first = scratch.padded_capacity();
        lp.filtfilt_with_scratch(&pulse, &mut out2, &mut scratch)
            .unwrap();
        assert_eq!(out1, out2);
        assert_eq!(scratch.padded_capacity(), cap_after_first);
        assert_eq!(argmax(&out1), peak_idx);

        // Konstanter DC-Wert durch LP unverändert
        let dc = vec![3.5; n];
        let dc_lp = lp.filtfilt(&dc).unwrap();
        for &v in &dc_lp {
            assert_abs_diff_eq!(v, 3.5, epsilon = 1e-10);
        }

        // Sinus exakt bei fc = 100 Hz: |H|^2 = 0.5 (-6 dB), 0° Phase
        let lp100 = SosFilter::butter_lowpass(4, 100.0, fs).unwrap();
        let sine: Vec<f64> = (0..n)
            .map(|i| (2.0 * PI * 100.0 * i as f64 / fs).sin())
            .collect();
        let sine_out = lp100.filtfilt(&sine).unwrap();
        for i in 200..400 {
            assert_abs_diff_eq!(sine_out[i], 0.5 * sine[i], epsilon = 1e-3);
        }

        // 2. Hochpass & Bandpass: konstanter DC-Wert wird überall (inkl. Ränder) auf 0 unterdrückt
        let hp = SosFilter::butter_highpass(4, 80.0, fs).unwrap();
        let dc_hp = hp.filtfilt(&dc).unwrap();
        for &v in &dc_hp {
            assert_abs_diff_eq!(v, 0.0, epsilon = 1e-10);
        }

        let bp = SosFilter::butter_bandpass(3, 80.0, 220.0, fs).unwrap();
        let dc_bp = bp.filtfilt(&dc).unwrap();
        for &v in &dc_bp {
            assert_abs_diff_eq!(v, 0.0, epsilon = 1e-10);
        }

        // 3. Bandpass & Bandsperre: Nullphase auf moduliertem / gepulstem Signal
        let bp_pulse: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64 - peak_idx as f64) / 25.0;
                (-0.5 * t * t).exp() * (2.0 * PI * 150.0 * (i as f64 - peak_idx as f64) / fs).cos()
            })
            .collect();
        let bp_zero = bp.filtfilt(&bp_pulse).unwrap();
        assert_eq!(argmax(&bp_zero), peak_idx);

        let bs = SosFilter::butter_bandstop(3, 280.0, 340.0, fs).unwrap();
        let bs_pulse: Vec<f64> = (0..n)
            .map(|i| {
                let d = i as f64 - peak_idx as f64;
                let t = d / 20.0;
                (-0.5 * t * t).exp() + 0.1 * (2.0 * PI * 310.0 * d / fs).cos()
            })
            .collect();
        let bs_zero = bs.filtfilt(&bs_pulse).unwrap();
        assert_eq!(argmax(&bs_zero), peak_idx);
    }

    #[test]
    fn bessel_step_response_has_minimal_overshoot() {
        let fs = 10_000.0;
        let fc = 500.0;
        let families = [
            FilterFamily::Bessel {
                norm: BesselNorm::Cutoff3dB,
            },
            FilterFamily::Butterworth,
            FilterFamily::Chebyshev1 { ripple_db: 1.0 },
            FilterFamily::Elliptic {
                ripple_db: 1.0,
                stopband_atten_db: 40.0,
            },
        ];

        let overshoots: Vec<f64> = families
            .iter()
            .map(|&fam| {
                let sos =
                    SosFilter::design(fam, 6, FilterBand::Lowpass { cutoff_hz: fc }, fs).unwrap();
                let y_ss = sos.magnitude_at(0.0, fs).unwrap();
                let mut stream = sos.into_streaming();
                let mut max_y = 0.0_f64;
                for _ in 0..800 {
                    max_y = max_y.max(stream.process_sample(1.0));
                }
                (max_y - y_ss) / y_ss
            })
            .collect();

        assert!(
            overshoots[0] < 0.015,
            "Bessel-Überschwinger zu groß: {:.4}",
            overshoots[0]
        );
        assert!(overshoots[0] < overshoots[1]);
        assert!(overshoots[1] < overshoots[2]);
    }

    #[test]
    fn extreme_sample_rates_and_degenerate_biquads_are_handled_safely() {
        // 1. Skalierungsinvarianz von design_digital_zpk / SosFilter::design über 18 Dekaden (Sub-µHz bis 100 GHz).
        for &fs in &[1e-6_f64, 48_000.0, 1e11] {
            let fc = 0.1 * fs;
            let sos =
                SosFilter::design(FilterFamily::Butterworth, 24, FilterBand::Lowpass { cutoff_hz: fc }, fs)
                    .unwrap();
            assert!(sos.is_stable(), "Instabil bei fs={fs:e}");
            assert_abs_diff_eq!(sos.magnitude_db_at(fc, fs).unwrap(), -3.010_299_956_6, epsilon = 1e-6);
        }

        // 2. Biquad mit Pol auf z = 1 (Integrator) liefert endliches steady_state_zi und wird von filtfilt abgelehnt.
        let integrator = Biquad::new([1.0, 0.0, 0.0], [1.0, -1.0, 0.0]).unwrap();
        assert!(!integrator.is_stable());
        assert_eq!(integrator.steady_state_zi(), [0.0, 0.0]);
        let sos_unstable = SosFilter::from_sections(vec![integrator]).unwrap();
        assert!(sos_unstable.filtfilt(&[1.0; 32]).is_err());

        // 3. Unnormiertes Biquad-Literal (a[0] = 2.0) verhält sich in allen Methoden konsistent.
        let raw = Biquad {
            b: [2.0, 0.0, 0.0],
            a: [2.0, -1.0, 0.0],
        };
        let norm = Biquad::new([2.0, 0.0, 0.0], [2.0, -1.0, 0.0]).unwrap();
        assert_eq!(raw.is_stable(), norm.is_stable());
        assert_abs_diff_eq!(raw.dc_gain(), norm.dc_gain(), epsilon = 1e-14);
        assert_abs_diff_eq!(
            (raw.freq_response(0.7) - norm.freq_response(0.7)).norm(),
            0.0,
            epsilon = 1e-14
        );
        assert_abs_diff_eq!(raw.steady_state_zi()[0], norm.steady_state_zi()[0], epsilon = 1e-14);

        // 4. Einheitliche Frequenz- und Maskenvalidierung über SosFilter & FirFilter.
        let fs = 48_000.0;
        let sos = SosFilter::butter_lowpass(4, 1_000.0, fs).unwrap();
        assert!(sos.freq_response_hz(0.0, fs).is_ok());
        assert!(sos.freq_response_hz(0.5 * fs, fs).is_ok());
        for bad_f in [-1.0, 0.5 * fs + 1.0, f64::NAN] {
            assert!(matches!(
                sos.freq_response_hz(bad_f, fs),
                Err(crate::error::FilterError::InvalidCutoff { .. })
            ));
            assert!(matches!(
                sos.group_delay_seconds(bad_f, fs),
                Err(crate::error::FilterError::InvalidCutoff { .. })
            ));
        }

        let no_fs_spec = FilterMaskSpec {
            edges: BandEdgesSpec::Lowpass {
                pass_hz: 1_000.0,
                stop_hz: 2_000.0,
            },
            gpass_db: 1.0,
            gstop_db: 40.0,
            sample_rate_hz: None,
        };
        assert_eq!(
            SosFilter::design_from_mask(OrderFamily::Butterworth, &no_fs_spec),
            Err(crate::error::FilterError::InvalidSampleRate(0.0))
        );
        assert_eq!(
            FirFilter::design_from_mask(&no_fs_spec),
            Err(crate::error::FilterError::InvalidSampleRate(0.0))
        );
    }
}
