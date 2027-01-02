//! Linear-phase digital **FIR filters** (*Finite Impulse Response*, windowed-sinc and Kaiser).
//!
//! # Dashboard Layout (2x2 `cartesius` Grid at `f_s = 48 kHz`)
//! 1. **Window comparison (`65` taps lowpass at `2 kHz`):** Contrasts main-lobe width vs. stopband
//!    sidelobe floor across `Rectangular`, `Hann`, `Hamming`, `Blackman`, `BlackmanHarris`, and
//!    `Kaiser { beta: 6.5 }`.
//! 2. **Automatic Kaiser mask design ([`FirFilter::design_from_mask`]):** Uses `kaiserord` with
//!    strict band-edge verification to size odd-length Type-I FIR filters for `LP`, `HP`, `BP`,
//!    and `BS` masks (`0.5 dB` passband tolerance, `60 dB` stopband attenuation).
//! 3. **Group delay comparison:** Shows the strictly constant group delay
//!    `(num_taps - 1) / (2 * FS)` of a linear-phase FIR filter against the frequency-dependent
//!    group-delay spike of an Elliptic IIR filter designed to meet the exact same lowpass mask.
//! 4. **Time-domain pulse test (Gaussian pulse + `10 kHz` tone):** Compares the raw input,
//!    delay-compensated [`FirFilter::filter_zero_phase`] (preserves single-pass `|H|` without
//!    squaring to `|H|^2`), causal FIR (`+40` sample shift, symmetric pre-/post-ringing), and
//!    causal Elliptic IIR (asymmetric dispersive ringing).
//!
//! # Usage
//! - Interactive window: `cargo run -p filter_design --example 03_fir_windowed_sinc`
//! - Open in browser:    `cargo run -p filter_design --example 03_fir_windowed_sinc -- --browser`
//! - Save static HTML:   `cargo run -p filter_design --example 03_fir_windowed_sinc -- --save-html <path>`
//!
//! No extra Cargo features are required (the `cartesius` plotting crate is a dev-dependency).
//!
//! # Expected Console Output
//! ```text
//! === Automatic Kaiser FIR Mask Design (fs = 48000 Hz, gstop = 60 dB) ===
//!   LP (1.5 / 3.0 kHz)   -> 119 taps, β = 5.65, delay = 59.0 samples (1.229 ms)
//!   HP (16 / 18 kHz)     -> 91 taps, β = 5.82, delay = 45.0 samples (0.938 ms)
//!   BP (5..10 kHz)       -> 121 taps, β = 5.82, delay = 60.0 samples (1.250 ms)
//!   BS (12..14 kHz)      -> 119 taps, β = 5.65, delay = 59.0 samples (1.229 ms)
//!
//! Same LP mask comparison: FIR 119 taps (linear-phase) vs. Elliptic IIR order N = 5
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
    BandEdgesSpec, FilterBand, FilterMaskSpec, FirFilter, FirWindow, OrderFamily, SosFilter,
};

/// Window title and HTML document heading for the linear-phase FIR dashboard.
const TITLE: &str = "Linear-Phase Digital FIR Filters (Windowed-Sinc, Kaiser & FIR vs. IIR)";

/// Common audio sample rate in Hz used across all four dashboard panels.
const FS: f64 = 48_000.0;

/// Designs windowed-sinc FIR filters, Kaiser mask-based filters, and a matching Elliptic IIR
/// reference, prints tap counts and group delays, and displays the 2x2 `cartesius` dashboard.
///
/// # Returns
/// `Ok(())` once the interactive window closes or the HTML export succeeds.
///
/// # Errors
/// Returns an error if any FIR/IIR specification is invalid, zero-phase filtering fails, chart
/// axes cannot be configured, or output dispatch fails.
fn main() -> Result<(), Box<dyn Error>> {
    // Linear frequency grid spanning DC-adjacent audio up to near Nyquist (20 Hz .. 23.5 kHz).
    let freqs: Vec<f64> = (0..400)
        .map(|i| 20.0 + (23_500.0 - 20.0) * (i as f64) / 399.0)
        .collect();

    // ------------------------------------------------------------------------
    // Panel 1: Window comparison (fixed 65-tap lowpass at 2 kHz)
    // ------------------------------------------------------------------------
    // Every window trades transition-band width (main-lobe width) against stopband attenuation
    // (peak sidelobe height): Rectangular gives the narrowest transition (~-21 dB stopband),
    // Blackman-Harris pushes sidelobes below -92 dB with a wider transition, and Kaiser lets
    // you dial the exact trade-off continuously via β.
    let win_defs: &[(&str, FirWindow, [u8; 3])] = &[
        ("Rectangular", FirWindow::Rectangular, [148, 163, 184]),
        ("Hann", FirWindow::Hann, [66, 165, 245]),
        ("Hamming", FirWindow::Hamming, [38, 198, 218]),
        ("Blackman", FirWindow::Blackman, [102, 187, 106]),
        ("Blackman-Harris", FirWindow::BlackmanHarris, [255, 167, 38]),
        ("Kaiser (β=6.5)", FirWindow::Kaiser { beta: 6.5 }, [239, 83, 80]),
    ];

    let mut win_series = Vec::new();
    for &(label, win, color) in win_defs {
        let fir = FirFilter::lowpass(65, 2_000.0, FS, win)?;
        // Clamp deep stopband nulls so every sidelobe floor remains legible on the same scale.
        let pts: Vec<PointData> = freqs
            .iter()
            .map(|&f| {
                let db = fir.magnitude_db_hz(f, FS).unwrap_or(-120.0).max(-115.0);
                PointData::new(f as f32, db as f32)
            })
            .collect();
        win_series.push(
            Series::new(
                label,
                SeriesStyle::Line {
                    width: 2,
                    color: Some(color),
                },
            )
            .with_points(pts),
        );
    }

    let c_windows = SingleChart::new("1. Window Comparison (65 Taps LP @ 2 kHz)")
        .series(win_series)
        .try_with_x_range(0.0, 24_000.0)?
        .try_with_y_range(-115.0, 5.0)?
        .x_label("Frequency")
        .y_label("Magnitude")
        .with_x_tick_format(TickFormat::si(0, "Hz"))
        .with_y_tick_format(TickFormat::unit_fixed(0, " dB"))
        .with_legend_position(LegendPosition::UpperRight)
        .with_linked_x_group("fir_freq");

    // ------------------------------------------------------------------------
    // Panel 2: Automatic Kaiser mask design across LP, HP, BP, and BS @ 60 dB
    // ------------------------------------------------------------------------
    // `FirFilter::design_from_mask` estimates `(num_taps, beta)` via `kaiserord`, forces odd
    // Type-I symmetry (so HP and BS have no forced Nyquist null), and refines the tap count
    // until both passband ripple and stopband attenuation are strictly met at the band edges.
    let mask_defs: &[(&str, BandEdgesSpec, [u8; 3])] = &[
        (
            "LP (1.5 / 3.0 kHz)",
            BandEdgesSpec::Lowpass {
                pass_hz: 1_500.0,
                stop_hz: 3_000.0,
            },
            [66, 165, 245],
        ),
        (
            "HP (16 / 18 kHz)",
            BandEdgesSpec::Highpass {
                stop_hz: 16_000.0,
                pass_hz: 18_000.0,
            },
            [102, 187, 106],
        ),
        (
            "BP (5..10 kHz)",
            BandEdgesSpec::Bandpass {
                stop_low_hz: 3_500.0,
                pass_low_hz: 5_000.0,
                pass_high_hz: 10_000.0,
                stop_high_hz: 11_500.0,
            },
            [255, 167, 38],
        ),
        (
            "BS (12..14 kHz)",
            BandEdgesSpec::Bandstop {
                pass_low_hz: 10_500.0,
                stop_low_hz: 12_000.0,
                stop_high_hz: 14_000.0,
                pass_high_hz: 15_500.0,
            },
            [171, 71, 188],
        ),
    ];

    println!("=== Automatic Kaiser FIR Mask Design (fs = {FS:.0} Hz, gstop = 60 dB) ===");
    let mut mask_series = Vec::new();
    for &(label, edges, color) in mask_defs {
        let spec = FilterMaskSpec {
            edges,
            gpass_db: 0.5,
            gstop_db: 60.0,
            sample_rate_hz: Some(FS),
        };
        let (est, fir) = FirFilter::design_from_mask(&spec)?;
        // A Type-I symmetric FIR filter of order `M = num_taps - 1` has exact group delay `M / 2`.
        println!(
            "  {label:<20} -> {} taps, β = {:.2}, delay = {:.1} samples ({:.3} ms)",
            est.num_taps,
            est.beta,
            0.5 * (fir.order() as f64),
            0.5 * (fir.order() as f64) * 1_000.0 / FS
        );
        let pts: Vec<PointData> = freqs
            .iter()
            .map(|&f| {
                let db = fir.magnitude_db_hz(f, FS).unwrap_or(-100.0).max(-90.0);
                PointData::new(f as f32, db as f32)
            })
            .collect();
        mask_series.push(
            Series::new(
                label,
                SeriesStyle::Line {
                    width: 2,
                    color: Some(color),
                },
            )
            .with_points(pts),
        );
    }

    let c_masks = SingleChart::new("2. Kaiser Mask Design (LP, HP, BP, BS @ 60 dB)")
        .series(mask_series)
        .try_with_x_range(0.0, 24_000.0)?
        .try_with_y_range(-90.0, 5.0)?
        .x_label("Frequency")
        .y_label("Magnitude")
        .with_x_tick_format(TickFormat::si(0, "Hz"))
        .with_y_tick_format(TickFormat::unit_fixed(0, " dB"))
        .with_legend_position(LegendPosition::LowerRight)
        .with_linked_x_group("fir_freq");

    // ------------------------------------------------------------------------
    // Panel 3: Constant FIR group delay vs. dispersive Elliptic IIR group delay
    // ------------------------------------------------------------------------
    // Compare a linear-phase Kaiser FIR against an Elliptic IIR sized to the exact same mask:
    // the IIR needs only order N = 5 (3 biquads) instead of 119 FIR taps, but its poles near
    // the unit circle create a pronounced group-delay peak right at the 1.5 kHz passband edge.
    let lp_spec = FilterMaskSpec {
        edges: BandEdgesSpec::Lowpass {
            pass_hz: 1_500.0,
            stop_hz: 3_000.0,
        },
        gpass_db: 0.5,
        gstop_db: 60.0,
        sample_rate_hz: Some(FS),
    };
    let (fir_est, fir_lp) = FirFilter::design_from_mask(&lp_spec)?;
    let (iir_est, iir_lp) = SosFilter::design_from_mask(OrderFamily::Elliptic, &lp_spec)?;
    println!(
        "\nSame LP mask comparison: FIR {} taps (linear-phase) vs. Elliptic IIR order N = {}",
        fir_est.num_taps, iir_est.order
    );

    // Zoom into the passband and transition region (50 Hz .. 6 kHz) where the IIR peak occurs.
    let gd_freqs: Vec<f64> = (0..300)
        .map(|i| 50.0 + (6_000.0 - 50.0) * (i as f64) / 299.0)
        .collect();
    let gd_fir: Vec<PointData> = gd_freqs
        .iter()
        .map(|&f| {
            let ms = fir_lp.group_delay_seconds(f, FS).unwrap_or(0.0) * 1_000.0;
            PointData::new(f as f32, ms as f32)
        })
        .collect();
    let gd_iir: Vec<PointData> = gd_freqs
        .iter()
        .map(|&f| {
            let ms = iir_lp.group_delay_seconds(f, FS).unwrap_or(0.0) * 1_000.0;
            PointData::new(f as f32, ms as f32)
        })
        .collect();

    let c_gd = SingleChart::new("3. Group Delay: FIR (Constant) vs. Elliptic IIR")
        .series(vec![
            Series::new(
                "FIR Kaiser (linear-phase)",
                SeriesStyle::Line {
                    width: 2,
                    color: Some([102, 187, 106]),
                },
            )
            .with_points(gd_fir),
            Series::new(
                "IIR Elliptic (causal)",
                SeriesStyle::Line {
                    width: 2,
                    color: Some([239, 83, 80]),
                },
            )
            .with_points(gd_iir),
        ])
        .try_with_x_range(0.0, 6_000.0)?
        .x_label("Frequency")
        .y_label("Group Delay")
        .with_x_tick_format(TickFormat::si(0, "Hz"))
        .with_y_tick_format(TickFormat::unit_fixed(2, " ms"))
        .with_legend_position(LegendPosition::UpperRight);

    // ------------------------------------------------------------------------
    // Panel 4: Time-domain Gaussian pulse + 10 kHz tone interference test
    // ------------------------------------------------------------------------
    // A smooth Gaussian pulse is broad-band up to ~1.5 kHz (inside the passband), while the
    // superimposed 10 kHz sine lies deep inside the stopband and should vanish cleanly.
    let n_sig = 360usize; // 7.5 ms at 48 kHz
    let center = 140.0;
    let input: Vec<f64> = (0..n_sig)
        .map(|n| {
            let d = (n as f64 - center) / 14.0;
            (-0.5 * d * d).exp() + 0.35 * (TAU * 10_000.0 * (n as f64) / FS).sin()
        })
        .collect();

    // An 81-tap symmetric FIR lowpass has an exact constant delay of (81 - 1) / 2 = 40 samples (~0.83 ms).
    let fir_demo = FirFilter::design(
        81,
        FilterBand::Lowpass { cutoff_hz: 2_500.0 },
        FS,
        FirWindow::Kaiser { beta: 6.5 },
    )?;
    // Causal FIR preserves pulse symmetry completely, shifting the whole pulse by +40 samples.
    let fir_causal = fir_demo.filter_causal(&input);
    // `filter_zero_phase` removes the exact 40-sample linear-phase delay with reflection padding
    // without running twice, so the effective magnitude stays |H| (unlike IIR `filtfilt` -> |H|^2).
    let fir_zp = fir_demo.filter_zero_phase(&input)?;
    // Causal Elliptic IIR suppresses the 10 kHz tone with far fewer ops, but its nonlinear phase
    // disperses the pulse into asymmetric post-ringing.
    let mut iir_causal = input.clone();
    iir_lp.streaming().process_chunk_in_place(&mut iir_causal);

    let to_time_series = |name: &str, data: &[f64], color: [u8; 3], width: u32| {
        Series::new(
            name,
            SeriesStyle::Line {
                width,
                color: Some(color),
            },
        )
        .with_points(
            data.iter()
                .enumerate()
                .map(|(n, &v)| PointData::new((n as f64 * 1_000.0 / FS) as f32, v as f32)),
        )
    };

    let c_time = SingleChart::new("4. Pulse + 10 kHz Tone: FIR vs. IIR Time Response")
        .series(vec![
            to_time_series("Input signal", &input, [148, 163, 184], 1),
            to_time_series("FIR zero-phase (|H|)", &fir_zp, [66, 165, 245], 2),
            to_time_series("FIR causal (+40 samples)", &fir_causal, [102, 187, 106], 2),
            to_time_series("IIR Elliptic (causal)", &iir_causal, [239, 83, 80], 2),
        ])
        .x_label("Time")
        .y_label("Amplitude")
        .with_x_tick_format(TickFormat::unit_fixed(1, " ms"))
        .with_legend_position(LegendPosition::UpperRight);

    let grid = MultiChart::new(vec![
        GridItem::from(c_windows),
        GridItem::from(c_masks),
        GridItem::from(c_gd),
        GridItem::from(c_time),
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
