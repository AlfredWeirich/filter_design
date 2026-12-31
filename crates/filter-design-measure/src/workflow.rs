//! Durchgängige Integrations-Workflows von der Messung direkt in `filter_design_lsp`
//! (`.frd` → `DriverAcoustics`, `.zma` → `ImpedanceMeasurement` / `fit_driver_zma`).

use filter_design_lsp::{DriverAcoustics, FrdCurve, ImpedanceMeasurement, ZmaCurve};

use crate::analysis::{
    GateConfig, ImpulseResponse, WelchConfig, ImpedanceRigConfig, estimate_impedance_zma,
    ir_to_frd, smooth_frd_fractional_octave,
};
use crate::calibration::MicCalibration;
use crate::error::MeasureResult;

/// Wandelt eine gemessene Impulsantwort per Gating, optionaler Mikrofon-Kalibrierung,
/// optionaler Bruchteil-Oktav-Glättung und optionaler Minimalphase direkt in ein
/// [`FrdCurve`] + [`DriverAcoustics`]-Paar für `filter_design_lsp` um.
#[allow(clippy::too_many_arguments)]
pub fn ir_to_driver_acoustics(
    ir: &ImpulseResponse,
    gate: GateConfig,
    f_min_hz: f64,
    f_max_hz: f64,
    mic_cal: Option<&MicCalibration>,
    smooth_octave_fraction: Option<f64>,
    use_minimum_phase: bool,
) -> MeasureResult<(FrdCurve, DriverAcoustics)> {
    let mut frd = ir_to_frd(ir, gate, f_min_hz, f_max_hz, use_minimum_phase)?;
    if let Some(cal) = mic_cal {
        frd = cal.compensate_frd(&frd)?;
    }
    if let Some(frac) = smooth_octave_fraction {
        frd = smooth_frd_fractional_octave(&frd, frac)?;
    }
    let acoustics = DriverAcoustics::measured_frd(frd.clone());
    Ok((frd, acoustics))
}

/// Berechnet aus zwei synchronen Shunt-Kanälen eine `.zma`-Impedanzkurve sowie die
/// zugehörigen [`ImpedanceMeasurement`]-Einträge für `filter_design_lsp`.
pub fn shunt_channels_to_measurements(
    ch1_voltage: &[f64],
    ch2_sense: &[f64],
    sample_rate_hz: f64,
    rig: ImpedanceRigConfig,
    welch: WelchConfig,
    f_min_hz: f64,
    f_max_hz: f64,
) -> MeasureResult<(ZmaCurve, Vec<ImpedanceMeasurement>)> {
    let (zma, _coh) = estimate_impedance_zma(
        ch1_voltage,
        ch2_sense,
        sample_rate_hz,
        rig,
        welch,
        f_min_hz,
        f_max_hz,
    )?;
    let meas = zma.to_measurements();
    Ok((zma, meas))
}

/// Durchgängiger Workflow: Zweikanal-Impedanzmessung → `.zma` → Treiber-Parameterfit
/// (benötigt das Feature `fitting`).
#[cfg(feature = "fitting")]
#[allow(clippy::too_many_arguments)]
pub fn fit_measured_driver_impedance(
    ch1_voltage: &[f64],
    ch2_sense: &[f64],
    sample_rate_hz: f64,
    rig: ImpedanceRigConfig,
    welch: WelchConfig,
    f_min_hz: f64,
    f_max_hz: f64,
    kind: filter_design_lsp::DriverHfFitKind,
    fit_config: filter_design_lsp::DriverFitConfig,
) -> MeasureResult<(ZmaCurve, filter_design_lsp::ExtendedDriverFitResult)> {
    let (zma, _coh) = estimate_impedance_zma(
        ch1_voltage,
        ch2_sense,
        sample_rate_hz,
        rig,
        welch,
        f_min_hz,
        f_max_hz,
    )?;
    let fit = filter_design_lsp::fit_driver_zma(&zma, kind, fit_config)?;
    Ok((zma, fit))
}

#[cfg(all(test, feature = "fitting"))]
mod tests {
    use super::*;
    use crate::analysis::ImpedanceWiring;
    use crate::stimulus::{NoiseConfig, generate_white_noise};
    use core::f64::consts::TAU;
    use filter_design::math::fft::fft_in_place;
    use filter_design_lsp::{
        CrossoverWay, DriverFitConfig, DriverHfFitKind, DriverResonance, FilterBand, FilterFamily,
        LcFilter, LcTopology, MultiWayCrossover, SPL_REF_VOLTAGE_RMS, SpeakerDriverLoad,
        TerminationSpec,
    };
    use num_complex::Complex64;

    #[test]
    fn end_to_end_shunt_impedance_measurement_to_driver_fit_and_crossover() {
        let fs = 48_000.0;
        let n = 65_536;
        let res = DriverResonance::from_thiele_small(6.2, 65.0, 3.8, 0.45).unwrap();
        let driver = SpeakerDriverLoad::new(6.2, 0.45e-3, Some(res))
            .unwrap()
            .with_eddy_lr2(0.95e-3, 14.0)
            .unwrap();
        let r_sense = 10.0;

        // Simuliertes Zweikanal-Rauschsignal über Spannungsteiler R_sense + Z_driver(f).
        let v_amp = generate_white_noise(NoiseConfig::new(fs, n, 777)).unwrap();
        let mut spec: Vec<Complex64> = v_amp.iter().map(|&v| Complex64::new(v, 0.0)).collect();
        fft_in_place(&mut spec, false);
        for (k, bin) in spec.iter_mut().enumerate().take(n) {
            let ks = if k <= n / 2 { k } else { n - k };
            let fk = (ks as f64) * fs / (n as f64);
            let z = driver.impedance(TAU * fk);
            let h = z / (z + Complex64::new(r_sense, 0.0));
            let h_sym = if k <= n / 2 { h } else { h.conj() };
            *bin *= h_sym;
        }
        fft_in_place(&mut spec, true);
        let v_dut: Vec<f64> = spec.iter().map(|c| c.re).collect();

        let rig = ImpedanceRigConfig {
            wiring: ImpedanceWiring::AmplifierAndLoadNode {
                r_sense_ohm: r_sense,
            },
            lead_resistance_ohm: 0.0,
            channel2_gain_trim: 1.0,
        };
        let welch = WelchConfig {
            segment_size: 4096,
            overlap_ratio: 0.5,
            auto_align_delay: false,
        };
        let (zma, fit) = fit_measured_driver_impedance(
            &v_amp,
            &v_dut,
            fs,
            rig,
            welch,
            25.0,
            18_000.0,
            DriverHfFitKind::EddyLr2,
            DriverFitConfig {
                rel_sigma: 0.02,
                patience: 300,
            },
        )
        .unwrap();
        assert!(zma.len() > 100);
        assert!((fit.driver.re_ohm - 6.2).abs() < 0.5, "Re={}", fit.driver.re_ohm);
        assert!(
            (fit.resonance_frequency_hz().unwrap() - 65.0).abs() < 3.0,
            "fs={:?}",
            fit.resonance_frequency_hz()
        );

        // Akustische Integration in eine 2-Wege-Weiche.
        let ir = ImpulseResponse {
            samples: {
                let mut v = vec![0.0; 1024];
                v[64] = 1.0;
                v
            },
            sample_rate_hz: fs,
            onset_samples: 64,
        };
        let (_frd, ac) = ir_to_driver_acoustics(
            &ir,
            GateConfig::quasi_anechoic(fs, 0.008),
            50.0,
            18_000.0,
            None,
            Some(6.0),
            false,
        )
        .unwrap();
        let term = TerminationSpec::VoltageSource { load_ohm: 8.0 };
        let xo = MultiWayCrossover::new(
            SPL_REF_VOLTAGE_RMS,
            0.0,
            vec![CrossoverWay::normal(
                "DUT",
                LcFilter::design(
                    FilterFamily::Butterworth,
                    2,
                    FilterBand::Lowpass { cutoff_hz: 2_000.0 },
                    term,
                    LcTopology::TSeriesFirst,
                )
                .unwrap(),
            )
            .with_acoustics(ac)],
        )
        .unwrap();
        let spl = xo.spl_sum_db_hz(500.0, 0.0, 1.0).unwrap();
        assert!(spl.is_finite());
    }
}
