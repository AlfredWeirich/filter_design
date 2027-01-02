//! Automatic minimum-order estimation (`*ord`), all four frequency-band transformations
//! (`Lowpass`, `Highpass`, `Bandpass`, `Bandstop`), and a time-domain comparison between causal
//! `StreamingSos` and zero-phase forward-backward [`SosFilter::filtfilt`].
//!
//! # Overview
//! 1. **Tolerance-Mask Design (`f_s = 48 kHz`):** Uses [`SosFilter::design_from_mask`] (which
//!    internally invokes `ellipord`, `cheb2ord`, `cheb1ord`, or `buttord` with bilinear
//!    frequency pre-warping) to determine the minimum order meeting passband ripple (`gpass_db`)
//!    and stopband attenuation (`gstop_db`) limits across all four band shapes.
//!    Note that for bandpass and bandstop designs, the reported prototype order `N_proto` is
//!    doubled to total biquad order `2 * N_proto` during the analog frequency transformation.
//! 2. **ECG Interference Rejection (`f_s = 2 kHz`):** Generates a synthetic QRS-like pulse train
//!    corrupted by `50 Hz` mains hum and `320 Hz` high-frequency noise, filters it through a
//!    cascaded `50 Hz` notch plus `110 Hz` 4th-order Butterworth lowpass, and contrasts:
//!    - causal real-time `StreamingSos` (introduces positive group-delay R-peak lag), vs.
//!    - offline zero-phase [`SosFilter::filtfilt`] (`0.00 ms` peak shift, squared magnitude
//!      `|H(e^{jω})|^2`, and boundary reflection padding to suppress edge transients).
//!
//! # Dashboard Layout (2x2 `cartesius` Grid)
//! 1. Mask-based Elliptic LP and Chebyshev II HP with stopband reference guides (`"bands_f"`).
//! 2. Speech-band Chebyshev I BP (`300..3400 Hz`) and Butterworth `50 Hz` notch (`"bands_f"`).
//! 3. Clean vs. noisy synthetic ECG waveform over `300 ms` (`"ecg_t"`).
//! 4. Causal `StreamingSos` vs. zero-phase `filtfilt` output aligned against the reference.
//!
//! # Usage
//! - Interactive window: `cargo run -p filter_design --example 02_band_transforms_and_filtfilt`
//! - Open in browser:    `cargo run -p filter_design --example 02_band_transforms_and_filtfilt -- --browser`
//! - Save static HTML:   `cargo run -p filter_design --example 02_band_transforms_and_filtfilt -- --save-html <path>`
//!
//! No extra Cargo features are required (the `cartesius` plotting crate is a dev-dependency).
//!
//! # Expected Console Output
//! ```text
//! === Automatically Estimated Minimum Orders (fs = 48000 Hz) ===
//! LP Elliptic     (1.2/1.8 kHz, 0.5/50 dB): N = 5
//! HP Chebyshev II (2.2/3.2 kHz, 0.5/45 dB): N = 8
//! BP Chebyshev I  (0.3..3.4 kHz, 1/45 dB):  N_proto = 7 (total order 14)
//! BS Butterworth  (50 Hz notch, 1/30 dB):   N_proto = 3 (total order 6)
//!
//! R-peak position (center): reference = 150.00 ms | StreamingSos = 153.50 ms (Δ = +3.50 ms) | filtfilt = 150.00 ms (Δ = +0.00 ms)
//! ```
//! Afterwards the 2x2 dashboard opens (or `Saved HTML: <path>` / `Opened in browser: <path>`
//! is printed when a flag is used).

use core::f64::consts::TAU;
use std::error::Error;

use cartesius::{
    ChartTheme, GridItem, LegendPosition, MultiChart, PointData, Series, SeriesStyle, SingleChart,
    TickFormat, run_static,
};
use filter_design::{
    BandEdgesSpec, FilterBand, FilterFamily, FilterMaskSpec, OrderFamily, SosFilter, log_freq_grid,
};

/// Window title and HTML document heading for the mask-design and `filtfilt` dashboard.
const TITLE: &str = "Filter Design - Mask Sizing (*ord), Band Transforms & filtfilt vs. StreamingSos";

/// Designs four tolerance-mask IIR filters, runs causal and zero-phase ECG denoising, logs
/// estimated orders and R-peak timing shifts, and renders the 2x2 `cartesius` dashboard.
///
/// # Returns
/// `Ok(())` after the interactive window closes or the requested HTML export succeeds.
///
/// # Errors
/// Returns an error if any filter specification is invalid, SOS synthesis or filtering fails,
/// chart ranges cannot be configured, or output dispatch fails.
fn main() -> Result<(), Box<dyn Error>> {
    let fs_audio = 48_000.0;
    let freqs = log_freq_grid(20.0, 20_000.0, 320)?;

    // ------------------------------------------------------------------------
    // Part 1: Automatic tolerance-mask sizing (*ord) across all 4 band types
    // ------------------------------------------------------------------------
    // 1a) Steep lowpass mask (transition ratio 1.5): Elliptic achieves the lowest possible order
    //     because it uses equiripple in both passband (<= 0.5 dB) and stopband (>= 50 dB).
    let lp_spec = FilterMaskSpec {
        edges: BandEdgesSpec::Lowpass {
            pass_hz: 1_200.0,
            stop_hz: 1_800.0,
        },
        gpass_db: 0.5,
        gstop_db: 50.0,
        // Setting `sample_rate_hz` enables digital bilinear pre-warping of the mask edges.
        sample_rate_hz: Some(fs_audio),
    };
    // 1b) Highpass mask: Chebyshev Type II keeps the passband completely monotonic while placing
    //     transmission zeros in the stopband below 2.2 kHz.
    let hp_spec = FilterMaskSpec {
        edges: BandEdgesSpec::Highpass {
            stop_hz: 2_200.0,
            pass_hz: 3_200.0,
        },
        gpass_db: 0.5,
        gstop_db: 45.0,
        sample_rate_hz: Some(fs_audio),
    };
    // 1c) Telephony/speech bandpass (300..3400 Hz): analog lp2bp doubles the prototype order N_proto
    //     to total digital order 2 * N_proto, creating two conjugate pole pairs per prototype pole.
    let bp_spec = FilterMaskSpec {
        edges: BandEdgesSpec::Bandpass {
            pass_low_hz: 300.0,
            pass_high_hz: 3_400.0,
            stop_low_hz: 180.0,
            stop_high_hz: 4_800.0,
        },
        gpass_db: 1.0,
        gstop_db: 45.0,
        sample_rate_hz: Some(fs_audio),
    };
    // 1d) Narrow 50 Hz mains-hum notch: analog lp2bs likewise doubles N_proto -> 2 * N_proto.
    let bs_spec = FilterMaskSpec {
        edges: BandEdgesSpec::Bandstop {
            pass_low_hz: 40.0,
            pass_high_hz: 62.0,
            stop_low_hz: 48.5,
            stop_high_hz: 51.5,
        },
        gpass_db: 1.0,
        gstop_db: 30.0,
        sample_rate_hz: Some(fs_audio),
    };

    // Estimate the lowest order for each family (`*ord`) and immediately synthesize its digital SOS chain.
    let (lp_est, lp_sos) = SosFilter::design_from_mask(OrderFamily::Elliptic, &lp_spec)?;
    let (hp_est, hp_sos) = SosFilter::design_from_mask(OrderFamily::Chebyshev2, &hp_spec)?;
    let (bp_est, bp_sos) = SosFilter::design_from_mask(OrderFamily::Chebyshev1, &bp_spec)?;
    let (bs_est, bs_sos) = SosFilter::design_from_mask(OrderFamily::Butterworth, &bs_spec)?;

    println!("=== Automatically Estimated Minimum Orders (fs = {fs_audio:.0} Hz) ===");
    println!("LP Elliptic     (1.2/1.8 kHz, 0.5/50 dB): N = {}", lp_est.order);
    println!("HP Chebyshev II (2.2/3.2 kHz, 0.5/45 dB): N = {}", hp_est.order);
    println!(
        "BP Chebyshev I  (0.3..3.4 kHz, 1/45 dB):  N_proto = {} (total order {})",
        bp_est.order,
        2 * bp_est.order
    );
    println!(
        "BS Butterworth  (50 Hz notch, 1/30 dB):   N_proto = {} (total order {})",
        bs_est.order,
        2 * bs_est.order
    );

    // Helper closure mapping an `SosFilter` magnitude response to a clamped dB chart series.
    let mag_series = |name: &str, sos: &SosFilter, color: [u8; 3]| -> Result<Series, Box<dyn Error>> {
        let mut pts = Vec::with_capacity(freqs.len());
        for &f in &freqs {
            let db = sos.magnitude_db_hz(f, fs_audio)?.clamp(-75.0, 4.0);
            pts.push(PointData::new(f as f32, db as f32));
        }
        Ok(Series::new(
            name,
            SeriesStyle::Line {
                width: 2,
                color: Some(color),
            },
        )
        .with_points(pts))
    };

    // Panel 1: Lowpass and highpass mask designs plus visual stopband boundary polylines.
    let c_lphp = SingleChart::new("1. Mask Design: LP (Elliptic) & HP (Cheby II)")
        .series(vec![
            mag_series("LP Elliptic", &lp_sos, [66, 165, 245])?,
            mag_series("HP Chebyshev II", &hp_sos, [255, 167, 38])?,
            Series::new(
                "LP stopband limit (-50 dB)",
                SeriesStyle::Line {
                    width: 1,
                    color: Some([120, 144, 156]),
                },
            )
            .with_points([
                PointData::new(1_800.0, -75.0),
                PointData::new(1_800.0, -50.0),
                PointData::new(20_000.0, -50.0),
            ]),
            Series::new(
                "HP stopband limit (-45 dB)",
                SeriesStyle::Line {
                    width: 1,
                    color: Some([161, 136, 127]),
                },
            )
            .with_points([
                PointData::new(20.0, -45.0),
                PointData::new(2_200.0, -45.0),
                PointData::new(2_200.0, -75.0),
            ]),
        ])
        .log_scale(true, false)
        .try_with_x_range(20.0, 20_000.0)?
        .try_with_y_range(-75.0, 4.0)?
        .x_label("Frequency")
        .y_label("Magnitude")
        .with_x_tick_format(TickFormat::si(0, "Hz"))
        .with_y_tick_format(TickFormat::unit_fixed(0, " dB"))
        .with_legend_position(LegendPosition::LowerLeft)
        .with_linked_x_group("bands_f");

    // Panel 2: Bandpass and bandstop (notch) designs linked to the same frequency axis.
    let c_bpbs = SingleChart::new("2. Speech Bandpass & 50 Hz Notch Bandstop")
        .series(vec![
            mag_series("BP Chebyshev I (300..3400 Hz)", &bp_sos, [102, 187, 106])?,
            mag_series("BS Butterworth (50 Hz notch)", &bs_sos, [239, 83, 80])?,
        ])
        .log_scale(true, false)
        .try_with_x_range(20.0, 20_000.0)?
        .try_with_y_range(-75.0, 4.0)?
        .x_label("Frequency")
        .y_label("Magnitude")
        .with_x_tick_format(TickFormat::si(0, "Hz"))
        .with_y_tick_format(TickFormat::unit_fixed(0, " dB"))
        .with_legend_position(LegendPosition::LowerRight)
        .with_linked_x_group("bands_f");

    // ------------------------------------------------------------------------
    // Part 2: Synthetic ECG pulse train + 50 Hz mains hum + 320 Hz HF tone
    // ------------------------------------------------------------------------
    let fs_ecg = 2_000.0;
    let n_ecg = 600usize; // 300 ms recording window
    let peak_centers_s = [0.060_f64, 0.150, 0.240];
    let mut clean = Vec::with_capacity(n_ecg);
    let mut noisy = Vec::with_capacity(n_ecg);
    let mut time_ms = Vec::with_capacity(n_ecg);

    for n in 0..n_ecg {
        let t = (n as f64) / fs_ecg;
        time_ms.push(1_000.0 * t);

        // Sum three narrow Gaussian lobes to mimic Q, R, and S deflections for each heartbeat.
        let mut r_wave = 0.0;
        for &tc in &peak_centers_s {
            let dt = t - tc;
            r_wave += (-(dt / 0.0045).powi(2)).exp();
            r_wave -= 0.25 * (-((dt + 0.009) / 0.003).powi(2)).exp();
            r_wave -= 0.20 * (-((dt - 0.010) / 0.0035).powi(2)).exp();
        }
        let hum_50 = 0.55 * (TAU * 50.0 * t).sin();
        let hf_320 = 0.25 * (TAU * 320.0 * t).sin();
        clean.push(r_wave);
        noisy.push(r_wave + hum_50 + hf_320);
    }

    // Build a composite filter by cascading the biquad sections of a 50 Hz notch (suppresses
    // power-line interference) and a 110 Hz 4th-order Butterworth lowpass (suppresses 320 Hz
    // muscle/EMI noise while retaining the QRS diagnostic bandwidth).
    let notch = SosFilter::design(
        FilterFamily::Butterworth,
        2,
        FilterBand::Bandstop {
            low_hz: 45.0,
            high_hz: 55.0,
        },
        fs_ecg,
    )?;
    let lp_ecg = SosFilter::design(
        FilterFamily::Butterworth,
        4,
        FilterBand::Lowpass { cutoff_hz: 110.0 },
        fs_ecg,
    )?;
    // Concatenating section lists yields an exact series cascade H_total(z) = H_notch(z) * H_lp(z).
    let mut combined_sections = notch.sections().to_vec();
    combined_sections.extend_from_slice(lp_ecg.sections());
    let ecg_filter = SosFilter::from_sections(combined_sections)?;

    // Run causal real-time filtering vs. offline forward-backward zero-phase filtering:
    // - `StreamingSos` processes strictly forward in time -> introduces nonlinear phase lag (~3.5 ms).
    // - `filtfilt` runs forward then time-reversed backward with odd-reflected boundary padding ->
    //   cancels all phase shift (`∠H_eff = 0`, 0.00 ms peak lag) at the cost of squaring `|H|^2`.
    let mut stream = ecg_filter.streaming();
    let mut causal = vec![0.0; n_ecg];
    stream.process_into(&noisy, &mut causal)?;
    let zero_phase = ecg_filter.filtfilt(&noisy)?;

    // Locate the middle R-peak (centered near 150 ms, well away from start/end boundaries)
    // to quantify the timing distortion introduced by causal IIR group delay.
    let win = (0.120 * fs_ecg) as usize..(0.200 * fs_ecg) as usize;
    let peak_time_ms = |sig: &[f64]| -> f64 {
        let (idx, _) = sig[win.clone()]
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap_or((0, &0.0));
        time_ms[win.start + idx]
    };
    let t_clean = peak_time_ms(&clean);
    let t_causal = peak_time_ms(&causal);
    let t_zp = peak_time_ms(&zero_phase);
    println!(
        "\nR-peak position (center): reference = {t_clean:.2} ms | StreamingSos = {t_causal:.2} ms (Δ = {:+.2} ms) | filtfilt = {t_zp:.2} ms (Δ = {:+.2} ms)",
        t_causal - t_clean,
        t_zp - t_clean
    );

    // Helper closure converting a time-domain buffer into a `cartesius` line series.
    let to_series = |name: &str, data: &[f64], color: [u8; 3], width: u32| {
        Series::new(
            name,
            SeriesStyle::Line {
                width,
                color: Some(color),
            },
        )
        .with_points(
            time_ms
                .iter()
                .zip(data)
                .map(|(&t, &y)| PointData::new(t as f32, y as f32)),
        )
    };

    // Panel 3: Raw noisy input vs. clean ECG reference (linked time axis "ecg_t").
    let c_noisy = SingleChart::new("3. ECG Test Signal (Reference vs. 50 Hz + 320 Hz Noise)")
        .series(vec![
            to_series("Noisy input", &noisy, [239, 83, 80], 1),
            to_series("Clean reference", &clean, [102, 187, 106], 2),
        ])
        .try_with_x_range(0.0, 300.0)?
        .x_label("Time")
        .y_label("Amplitude")
        .with_x_tick_format(TickFormat::unit_fixed(0, " ms"))
        .with_legend_position(LegendPosition::UpperRight)
        .with_linked_x_group("ecg_t");

    // Panel 4: Causal phase-shifted output vs. zero-phase `filtfilt` output.
    let c_filtered = SingleChart::new("4. StreamingSos (Causal) vs. filtfilt (Zero-Phase)")
        .series(vec![
            to_series("Reference", &clean, [144, 164, 174], 1),
            to_series("StreamingSos (delayed)", &causal, [255, 167, 38], 2),
            to_series("filtfilt (zero-phase)", &zero_phase, [66, 165, 245], 2),
        ])
        .try_with_x_range(0.0, 300.0)?
        .x_label("Time")
        .y_label("Amplitude")
        .with_x_tick_format(TickFormat::unit_fixed(0, " ms"))
        .with_legend_position(LegendPosition::UpperRight)
        .with_linked_x_group("ecg_t");

    let grid = MultiChart::new(vec![
        GridItem::from(c_lphp),
        GridItem::from(c_bpbs),
        GridItem::from(c_noisy),
        GridItem::from(c_filtered),
    ])
    .with_columns(2)
    .with_theme(ChartTheme::dark());

    dispatch_output(TITLE, grid)
}

/// Routes the constructed `MultiChart` to an HTML file, a browser window, or the interactive
/// native GUI based on command-line arguments.
///
/// # Arguments
/// * `title` - Window and HTML document title.
/// * `grid` - Configured multi-panel `cartesius` dashboard to display or export.
///
/// # Returns
/// `Ok(())` when the chosen output mode succeeds.
///
/// # Errors
/// Returns an error if `--save-html` is passed without a following output path, or if writing
/// HTML, launching the browser, or running the GUI fails.
fn dispatch_output(title: &'static str, grid: MultiChart) -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().collect();
    if let Some(pos) = args.iter().position(|a| a == "--save-html") {
        let path = args
            .get(pos + 1)
            .ok_or("Missing output file path after --save-html")?;
        grid.save_html(title, path)?;
        println!("Saved HTML: {path}");
        return Ok(());
    }
    if args.iter().any(|a| a == "--browser") {
        let path = grid.show_in_browser(title)?;
        println!("Opened in browser: {}", path.display());
        return Ok(());
    }
    run_static(title, grid)?;
    Ok(())
}
