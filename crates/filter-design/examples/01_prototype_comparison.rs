//! Side-by-side comparison of all six classical IIR filter families at equal order
//! (`N = 4`, `f_c = 1 kHz`, `f_s = 48 kHz`).
//!
//! # Filter Families Compared
//! - **Butterworth:** Maximally flat passband, monotonic stopband, moderate transition and ringing.
//! - **Chebyshev Type I (`1 dB` ripple):** Steeper roll-off than Butterworth at the cost of
//!   equiripple passband variation and higher group-delay peaking near `f_c`.
//! - **Chebyshev Type II (`40 dB` stopband):** Monotonic passband with equiripple stopband notches
//!   and lower phase distortion than Chebyshev Type I.
//! - **Elliptic / Cauer (`1 dB` ripple, `40 dB` stopband):** Steepest possible transition for a
//!   given order, introducing equiripple behavior in both passband and stopband.
//! - **Bessel-Thomson (`Cutoff3dB`):** Maximally flat group delay (linear phase in the passband)
//!   with virtually zero step-response overshoot, trading away transition steepness.
//! - **Linkwitz-Riley (`LR4`):** Two cascaded 2nd-order Butterworth sections yielding `-6.02 dB`
//!   at `f_c` and in-phase acoustic summation in crossover applications.
//!
//! # Dashboard Layout (2x2 `cartesius` Grid)
//! 1. **Magnitude response `|H(f)|`** in dB (log frequency axis, clamped at `-85..+5 dB`).
//! 2. **Unwrapped phase response `∠H(f)`** in degrees across `50 Hz .. 20 kHz`.
//! 3. **Analytical group delay `τ_g(f)`** in milliseconds (linked X-axis group `"proto_f"`).
//! 4. **DC-normalized unit step response `y(t)`** over the first `4.0 ms` (`192` samples).
//!
//! The console also prints a summary table reporting maximum group delay (`tau_g,max`),
//! percentage overshoot, and attenuation at `2 kHz` (one octave above `f_c`).
//!
//! # Usage
//! - Interactive window: `cargo run -p filter_design --example 01_prototype_comparison`
//! - Open in browser:    `cargo run -p filter_design --example 01_prototype_comparison -- --browser`
//! - Save static HTML:   `cargo run -p filter_design --example 01_prototype_comparison -- --save-html <path>`
//!
//! No extra Cargo features are required (the `cartesius` plotting crate is a dev-dependency).
//!
//! # Expected Console Output
//! ```text
//! === Prototype Comparison (N = 4, fc = 1000 Hz, fs = 48000 Hz) ===
//! Family                  tau_g,max    Overshoot    Gain@2kHz
//! Butterworth              0.623 ms      10.88 %    -24.25 dB
//! Chebyshev I (1 dB)       1.293 ms      21.90 %    -34.04 dB
//! Chebyshev II (40 dB)     1.324 ms      12.97 %    -46.17 dB
//! Elliptic (1/40 dB)       1.690 ms      24.06 %    -40.00 dB
//! Bessel (-3 dB)           0.336 ms       0.88 %    -13.51 dB
//! Linkwitz-Riley LR4       0.544 ms       6.28 %    -24.75 dB
//! ```
//! Afterwards the 2x2 dashboard opens (or `Saved HTML: <path>` / `Opened in browser: <path>`
//! is printed when a flag is used).

use std::error::Error;

use cartesius::{
    ChartTheme, GridItem, LegendPosition, MultiChart, PointData, Series, SeriesStyle, SingleChart,
    TickFormat, run_static,
};
use filter_design::{
    BesselNorm, FilterBand, FilterFamily, SosFilter, log_freq_grid, unwrap_phase_deg,
};

/// Window title and HTML document heading for the prototype comparison dashboard.
const TITLE: &str = "Filter Design - Comparison of 6 Filter Families (N = 4, fc = 1 kHz)";

/// Synthesizes all six 4th-order lowpass filters, prints time- and frequency-domain metrics,
/// builds the 2x2 `cartesius` comparison dashboard, and dispatches output per CLI flags.
///
/// # Returns
/// `Ok(())` once the dashboard window closes or the requested HTML export completes.
///
/// # Errors
/// Returns an error if frequency-grid generation, filter synthesis, frequency evaluation,
/// chart axis configuration, or output rendering fails.
fn main() -> Result<(), Box<dyn Error>> {
    // Common digital sampling rate (48 kHz), cutoff frequency (1 kHz), and evaluation grids.
    // A logarithmic frequency grid gives uniform visual resolution per decade across 50 Hz .. 20 kHz.
    let fs = 48_000.0;
    let fc = 1_000.0;
    let band = FilterBand::Lowpass { cutoff_hz: fc };
    let freqs = log_freq_grid(50.0, 20_000.0, 260)?;
    let n_step = 192usize; // 4.0 ms duration at 48 kHz (4 periods of a 1 kHz wave)

    // Display name, filter-family specification, and RGB line color for each of the 6 curves.
    // All filters share order N = 4 so the trade-off between roll-off steepness, passband
    // ripple, group-delay peaking, and step overshoot is directly comparable.
    let families: &[(&str, FilterFamily, [u8; 3])] = &[
        ("Butterworth", FilterFamily::Butterworth, [66, 165, 245]),
        (
            "Chebyshev I (1 dB)",
            FilterFamily::Chebyshev1 { ripple_db: 1.0 },
            [239, 83, 80],
        ),
        (
            "Chebyshev II (40 dB)",
            FilterFamily::Chebyshev2 {
                stopband_atten_db: 40.0,
            },
            [255, 167, 38],
        ),
        (
            "Elliptic (1/40 dB)",
            FilterFamily::Elliptic {
                ripple_db: 1.0,
                stopband_atten_db: 40.0,
            },
            [171, 71, 188],
        ),
        (
            "Bessel (-3 dB)",
            FilterFamily::Bessel {
                norm: BesselNorm::Cutoff3dB,
            },
            [102, 187, 106],
        ),
        ("Linkwitz-Riley LR4", FilterFamily::LinkwitzRiley, [38, 198, 218]),
    ];

    let mut mag_series = Vec::with_capacity(families.len());
    let mut phase_series = Vec::with_capacity(families.len());
    let mut gd_series = Vec::with_capacity(families.len());
    let mut step_series = Vec::with_capacity(families.len());

    println!("=== Prototype Comparison (N = 4, fc = {fc:.0} Hz, fs = {fs:.0} Hz) ===");
    println!(
        "{:<22} {:>10} {:>12} {:>12}",
        "Family", "tau_g,max", "Overshoot", "Gain@2kHz"
    );

    for &(name, family, color) in families {
        // Synthesize pre-warped bilinear digital second-order sections (SOS).
        // Bilinear pre-warping ensures the digital cutoff hits `fc` exactly despite tan(ω/2) warping,
        // and factoring into biquad SOS avoids the pole-sensitivity of high-order direct forms.
        let sos = SosFilter::design(family, 4, band, fs)?;

        let mut mag_pts = Vec::with_capacity(freqs.len());
        let mut raw_phase_deg = Vec::with_capacity(freqs.len());
        let mut gd_pts = Vec::with_capacity(freqs.len());
        let mut max_gd_ms = 0.0_f64;

        // Evaluate magnitude, wrapped phase, and analytical group delay on the log grid.
        for &f in &freqs {
            // Clamp deep Cauer and Chebyshev II transmission zeros (-∞ dB) so chart axes remain readable.
            let db = sos.magnitude_db_hz(f, fs)?.clamp(-85.0, 5.0);
            mag_pts.push(PointData::new(f as f32, db as f32));
            raw_phase_deg.push(sos.phase_deg_hz(f, fs)?);

            // Analytical group delay τ_g(ω) = -dφ/dω avoids finite-difference noise near steep edges;
            // clamp negative/extreme spikes at exact stopband transmission zeros and convert s -> ms.
            let gd_ms = (1_000.0 * sos.group_delay_seconds(f, fs)?).clamp(-0.5, 4.0);
            if gd_ms.is_finite() {
                max_gd_ms = max_gd_ms.max(gd_ms);
                gd_pts.push(PointData::new(f as f32, gd_ms as f32));
            }
        }

        // Remove ±180° branch-cut jumps so the cumulative phase lag renders as a smooth curve.
        unwrap_phase_deg(&mut raw_phase_deg);
        let phase_pts: Vec<PointData> = freqs
            .iter()
            .zip(raw_phase_deg)
            .map(|(&f, ph)| PointData::new(f as f32, ph as f32))
            .collect();

        // Simulate the unit step response via sample-by-sample causal streaming (Direct Form II Transposed).
        // Normalizing by |H(0)| aligns even-order Chebyshev I and Elliptic responses at 1.0,
        // because their equiripple passband starts `ripple_db` (here -1 dB) below unity at DC.
        let dc_gain = sos.magnitude_hz(0.0, fs)?.max(1e-12);
        let mut stream = sos.streaming();
        let mut step_pts = Vec::with_capacity(n_step);
        let mut y_max = 0.0_f64;
        for n in 0..n_step {
            let y = stream.process_sample(1.0) / dc_gain;
            y_max = y_max.max(y);
            let t_ms = 1_000.0 * (n as f64) / fs;
            step_pts.push(PointData::new(t_ms as f32, y as f32));
        }

        // Report peak overshoot (%) above steady state and stopband attenuation one octave above fc (2 kHz).
        // Notice how Bessel exhibits < 1% overshoot while Elliptic reaches ~24% for much steeper roll-off.
        let overshoot_pct = ((y_max - 1.0).max(0.0)) * 100.0;
        let att_2k = sos.magnitude_db_hz(2_000.0, fs)?;
        println!(
            "{name:<22} {:>7.3} ms {:>10.2} % {:>9.2} dB",
            max_gd_ms, overshoot_pct, att_2k
        );

        // Reuse the same line color across all four panels so each filter family is easy to track visually.
        let style = SeriesStyle::Line {
            width: 2,
            color: Some(color),
        };
        mag_series.push(Series::new(name, style).with_points(mag_pts));
        phase_series.push(Series::new(name, style).with_points(phase_pts));
        gd_series.push(Series::new(name, style).with_points(gd_pts));
        step_series.push(Series::new(name, style).with_points(step_pts));
    }

    // Panel 1: Magnitude response (linked to frequency zoom group "proto_f").
    let c_mag = SingleChart::new("1. Magnitude Response |H(f)|")
        .series(mag_series)
        .log_scale(true, false)
        .try_with_x_range(50.0, 20_000.0)?
        .try_with_y_range(-85.0, 4.0)?
        .x_label("Frequency")
        .y_label("Magnitude")
        .with_x_tick_format(TickFormat::si(0, "Hz"))
        .with_y_tick_format(TickFormat::unit_fixed(0, " dB"))
        .with_legend_position(LegendPosition::LowerLeft)
        .with_linked_x_group("proto_f");

    // Panel 2: Unwrapped phase response (linked to "proto_f").
    let c_phase = SingleChart::new("2. Unwrapped Phase Response ∠H(f)")
        .series(phase_series)
        .log_scale(true, false)
        .try_with_x_range(50.0, 20_000.0)?
        .x_label("Frequency")
        .y_label("Phase")
        .with_x_tick_format(TickFormat::si(0, "Hz"))
        .with_y_tick_format(TickFormat::unit_fixed(0, "°"))
        .with_legend_position(LegendPosition::LowerLeft)
        .with_linked_x_group("proto_f");

    // Panel 3: Analytical group delay (linked to "proto_f").
    let c_gd = SingleChart::new("3. Analytical Group Delay τ_g(f)")
        .series(gd_series)
        .log_scale(true, false)
        .try_with_x_range(50.0, 20_000.0)?
        .x_label("Frequency")
        .y_label("Group Delay")
        .with_x_tick_format(TickFormat::si(0, "Hz"))
        .with_y_tick_format(TickFormat::unit_fixed(2, " ms"))
        .with_legend_position(LegendPosition::UpperRight)
        .with_linked_x_group("proto_f");

    // Panel 4: Normalized unit step response in the time domain.
    let c_step = SingleChart::new("4. Normalized Unit Step Response y(t)")
        .series(step_series)
        .try_with_x_range(0.0, 4.0)?
        .x_label("Time")
        .y_label("Amplitude (norm.)")
        .with_x_tick_format(TickFormat::unit_fixed(1, " ms"))
        .with_y_tick_format(TickFormat::fixed(2))
        .with_legend_position(LegendPosition::LowerRight);

    // Arrange all four charts in a 2x2 dark-theme dashboard; panels 1–3 share the `"proto_f"`
    // linked X-axis group so zooming into a frequency band synchronizes magnitude, phase, and τ_g.
    let grid = MultiChart::new(vec![
        GridItem::from(c_mag),
        GridItem::from(c_phase),
        GridItem::from(c_gd),
        GridItem::from(c_step),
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
