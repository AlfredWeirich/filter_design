//! End-to-end integration workflows from measurement directly into `filter_design_lsp`
//! (`.frd` → `DriverAcoustics`, `.zma` → `ImpedanceMeasurement` / `fit_driver_zma`).
//!
//! ```
//! use filter_design_measure::{GateConfig, ImpulseResponse, ir_to_driver_acoustics};
//!
//! let mut samples = vec![0.0; 2048];
//! samples[64] = 1.0;
//! let ir = ImpulseResponse { samples, sample_rate_hz: 48_000.0, onset_samples: 64 };
//! let gate = GateConfig::quasi_anechoic(48_000.0, 0.008);
//! let (frd, _acoustics) = ir_to_driver_acoustics(&ir, gate, 100.0, 10_000.0, None, None, false)?;
//! assert!(frd.spl_db_at_hz(1000.0).abs() < 0.1);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use filter_design_lsp::{DriverAcoustics, FrdCurve, ImpedanceMeasurement, ZmaCurve};

use crate::analysis::{
    GateConfig, ImpulseResponse, WelchConfig, ImpedanceRigConfig, estimate_impedance_zma,
    ir_to_frd, smooth_frd_fractional_octave,
};
use crate::calibration::MicCalibration;
use crate::error::MeasureResult;

/// Converts a measured impulse response into an [`FrdCurve`] + [`DriverAcoustics`] pair for
/// `filter_design_lsp` via gating, optional microphone calibration, optional fractional-octave
/// smoothing and optional minimum phase.
///
/// # Arguments
/// * `ir` – measured impulse response.
/// * `gate` – time-gate configuration (see [`GateConfig::quasi_anechoic`]).
/// * `f_min_hz`, `f_max_hz` – exported frequency range in Hz.
/// * `mic_cal` – optional microphone calibration to compensate.
/// * `smooth_octave_fraction` – optional `N` of `1/N`-octave smoothing.
/// * `use_minimum_phase` – replace the phase by the minimum-phase reconstruction.
///
/// # Returns
/// The processed frequency response and the matching measured-FRD driver acoustics.
///
/// # Errors
/// Errors from [`ir_to_frd`], the calibration compensation or the smoothing.
///
/// # Examples
/// ```
/// use filter_design_measure::{
///     GateConfig, ImpulseResponse, MicCalibration, ir_to_driver_acoustics,
/// };
///
/// let mut samples = vec![0.0; 2048];
/// samples[64] = 1.0;
/// let ir = ImpulseResponse { samples, sample_rate_hz: 48_000.0, onset_samples: 64 };
/// let gate = GateConfig::quasi_anechoic(48_000.0, 0.008);
/// // A microphone that reads 2 dB too high is compensated by -2 dB.
/// let cal = MicCalibration::parse_str("20 2.0\n20000 2.0\n")?;
/// let (frd, _ac) =
///     ir_to_driver_acoustics(&ir, gate, 100.0, 10_000.0, Some(&cal), Some(6.0), false)?;
/// assert!((frd.spl_db_at_hz(1000.0) + 2.0).abs() < 0.1);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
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

/// Computes an `.zma` impedance curve from two synchronous shunt channels together with the
/// matching [`ImpedanceMeasurement`] entries for `filter_design_lsp`.
///
/// # Arguments
/// See [`estimate_impedance_zma`]; the parameters are identical.
///
/// # Returns
/// The impedance curve and its complex per-frequency measurements.
///
/// # Errors
/// Errors from [`estimate_impedance_zma`].
///
/// # Examples
/// ```
/// use filter_design_measure::{
///     ImpedanceRigConfig, ImpedanceWiring, NoiseConfig, WelchConfig,
///     generate_white_noise, shunt_channels_to_measurements,
/// };
///
/// let v = generate_white_noise(NoiseConfig::new(48_000.0, 32_768, 33))?;
/// let i_r: Vec<f64> = v.iter().map(|x| x * 0.5 / 4.0).collect(); // 4 Ohm load
/// let rig = ImpedanceRigConfig {
///     wiring: ImpedanceWiring::VoltageAndShuntCurrent { r_shunt_ohm: 0.5 },
///     lead_resistance_ohm: 0.0,
///     channel2_gain_trim: 1.0,
/// };
/// let welch = WelchConfig { auto_align_delay: false, ..Default::default() };
/// let (zma, meas) = shunt_channels_to_measurements(&v, &i_r, 48_000.0, rig, welch, 100.0, 10_000.0)?;
/// assert_eq!(zma.len(), meas.len());
/// assert!((meas[meas.len() / 2].z.re - 4.0).abs() < 0.05);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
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

/// End-to-end workflow: two-channel impedance measurement → `.zma` → driver parameter fit
/// (requires the `fitting` feature).
///
/// # Arguments
/// * `ch1_voltage`, `ch2_sense`, `sample_rate_hz`, `rig`, `welch`, `f_min_hz`, `f_max_hz` –
///   as in [`estimate_impedance_zma`].
/// * `kind` – high-frequency impedance model to fit.
/// * `fit_config` – optimiser settings.
///
/// # Returns
/// The measured impedance curve and the extended driver fit result.
///
/// # Errors
/// Errors from the impedance estimation or from the fit.
///
/// # Examples
/// ```
/// use core::f64::consts::TAU;
/// use filter_design::math::fft::fft_in_place;
/// use filter_design_lsp::{
///     DriverFitConfig, DriverHfFitKind, DriverResonance, SpeakerDriverLoad,
/// };
/// use filter_design_measure::{
///     ImpedanceRigConfig, ImpedanceWiring, NoiseConfig, WelchConfig,
///     fit_measured_driver_impedance, generate_white_noise,
/// };
/// use num_complex::Complex64;
///
/// let (fs, n, r_sense) = (48_000.0, 65_536, 10.0);
/// let res = DriverResonance::from_thiele_small(6.2, 65.0, 3.8, 0.45)?;
/// let driver = SpeakerDriverLoad::new(6.2, 0.45e-3, Some(res))?.with_eddy_lr2(0.95e-3, 14.0)?;
///
/// // Simulate V_dut = V_amp * Z / (Z + R_sense) in the frequency domain.
/// let v_amp = generate_white_noise(NoiseConfig::new(fs, n, 777))?;
/// let mut spec: Vec<Complex64> = v_amp.iter().map(|&v| Complex64::new(v, 0.0)).collect();
/// fft_in_place(&mut spec, false);
/// for (k, bin) in spec.iter_mut().enumerate() {
///     let ks = if k <= n / 2 { k } else { n - k };
///     let z = driver.impedance(TAU * (ks as f64) * fs / (n as f64));
///     let h = z / (z + Complex64::new(r_sense, 0.0));
///     *bin *= if k <= n / 2 { h } else { h.conj() };
/// }
/// fft_in_place(&mut spec, true);
/// let v_dut: Vec<f64> = spec.iter().map(|c| c.re).collect();
///
/// let rig = ImpedanceRigConfig {
///     wiring: ImpedanceWiring::AmplifierAndLoadNode { r_sense_ohm: r_sense },
///     lead_resistance_ohm: 0.0,
///     channel2_gain_trim: 1.0,
/// };
/// let welch = WelchConfig { auto_align_delay: false, ..Default::default() };
/// let (zma, fit) = fit_measured_driver_impedance(
///     &v_amp, &v_dut, fs, rig, welch, 25.0, 18_000.0,
///     DriverHfFitKind::EddyLr2,
///     DriverFitConfig { rel_sigma: 0.02, patience: 300 },
/// )?;
/// assert!(zma.len() > 100);
/// assert!((fit.driver.re_ohm - 6.2).abs() < 0.5);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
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

        // Simulated two-channel noise signal across voltage divider R_sense + Z_driver(f).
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

        // Acoustic integration into a 2-way crossover.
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
