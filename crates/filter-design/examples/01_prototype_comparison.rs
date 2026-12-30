//! Vergleich aller sechs klassischen Filterfamilien gleicher Ordnung (N = 4, f_c = 1 kHz).
//!
//! Aufruf:
//! - Interaktives Fenster: `cargo run -p filter-design --example 01_prototype_comparison`
//! - Browser-Export:       `cargo run -p filter-design --example 01_prototype_comparison -- --browser`
//! - HTML-Datei speichern: `cargo run -p filter-design --example 01_prototype_comparison -- --save-html out.html`

use std::error::Error;

use cartesius::{
    ChartTheme, GridItem, LegendPosition, MultiChart, PointData, Series, SeriesStyle, SingleChart,
    TickFormat, run_static,
};
use filter_design::{
    BesselNorm, FilterBand, FilterFamily, SosFilter, log_freq_grid, unwrap_phase_deg,
};

const TITLE: &str = "Filterdesign – Vergleich der 6 Filterfamilien (N = 4, fc = 1 kHz)";

fn main() -> Result<(), Box<dyn Error>> {
    let fs = 48_000.0;
    let fc = 1_000.0;
    let band = FilterBand::Lowpass { cutoff_hz: fc };
    let freqs = log_freq_grid(50.0, 20_000.0, 260)?;
    let n_step = 192usize; // 4.0 ms bei 48 kHz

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
            "Elliptisch (1/40 dB)",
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

    println!("=== Prototypen-Vergleich (N = 4, fc = {fc:.0} Hz, fs = {fs:.0} Hz) ===");
    println!(
        "{:<22} {:>10} {:>12} {:>12}",
        "Familie", "tau_g,max", "Überschw.", "Pegel@2kHz"
    );

    for &(name, family, color) in families {
        let sos = SosFilter::design(family, 4, band, fs)?;

        let mut mag_pts = Vec::with_capacity(freqs.len());
        let mut raw_phase_deg = Vec::with_capacity(freqs.len());
        let mut gd_pts = Vec::with_capacity(freqs.len());
        let mut max_gd_ms = 0.0_f64;

        for &f in &freqs {
            let db = sos.magnitude_db_at(f, fs)?.clamp(-85.0, 5.0);
            mag_pts.push(PointData::new(f as f32, db as f32));
            raw_phase_deg.push(sos.phase_deg_at(f, fs)?);
            let gd_ms = (1_000.0 * sos.group_delay_seconds(f, fs)?).clamp(-0.5, 4.0);
            if gd_ms.is_finite() {
                max_gd_ms = max_gd_ms.max(gd_ms);
                gd_pts.push(PointData::new(f as f32, gd_ms as f32));
            }
        }

        unwrap_phase_deg(&mut raw_phase_deg);
        let phase_pts: Vec<PointData> = freqs
            .iter()
            .zip(raw_phase_deg)
            .map(|(&f, ph)| PointData::new(f as f32, ph as f32))
            .collect();

        // Einheitssprungantwort normiert auf DC-Verstärkung.
        let dc_gain = sos.magnitude_at(0.0, fs)?.max(1e-12);
        let mut stream = sos.streaming();
        let mut step_pts = Vec::with_capacity(n_step);
        let mut y_max = 0.0_f64;
        for n in 0..n_step {
            let y = stream.process_sample(1.0) / dc_gain;
            y_max = y_max.max(y);
            let t_ms = 1_000.0 * (n as f64) / fs;
            step_pts.push(PointData::new(t_ms as f32, y as f32));
        }

        let overshoot_pct = ((y_max - 1.0).max(0.0)) * 100.0;
        let att_2k = sos.magnitude_db_at(2_000.0, fs)?;
        println!(
            "{name:<22} {:>7.3} ms {:>10.2} % {:>9.2} dB",
            max_gd_ms, overshoot_pct, att_2k
        );

        let style = SeriesStyle::Line {
            width: 2,
            color: Some(color),
        };
        mag_series.push(Series::new(name, style).with_points(mag_pts));
        phase_series.push(Series::new(name, style).with_points(phase_pts));
        gd_series.push(Series::new(name, style).with_points(gd_pts));
        step_series.push(Series::new(name, style).with_points(step_pts));
    }

    let c_mag = SingleChart::new("1. Betragsfrequenzgang |H(f)|")
        .series(mag_series)
        .log_scale(true, false)
        .try_with_x_range(50.0, 20_000.0)?
        .try_with_y_range(-85.0, 4.0)?
        .x_label("Frequenz")
        .y_label("Pegel")
        .with_x_tick_format(TickFormat::si(0, "Hz"))
        .with_y_tick_format(TickFormat::unit_fixed(0, " dB"))
        .with_legend_position(LegendPosition::LowerLeft)
        .with_linked_x_group("proto_f");

    let c_phase = SingleChart::new("2. Entfalteter Phasengang ∠H(f)")
        .series(phase_series)
        .log_scale(true, false)
        .try_with_x_range(50.0, 20_000.0)?
        .x_label("Frequenz")
        .y_label("Phase")
        .with_x_tick_format(TickFormat::si(0, "Hz"))
        .with_y_tick_format(TickFormat::unit_fixed(0, "°"))
        .with_legend_position(LegendPosition::LowerLeft)
        .with_linked_x_group("proto_f");

    let c_gd = SingleChart::new("3. Analytische Gruppenlaufzeit τ_g(f)")
        .series(gd_series)
        .log_scale(true, false)
        .try_with_x_range(50.0, 20_000.0)?
        .x_label("Frequenz")
        .y_label("Gruppenlaufzeit")
        .with_x_tick_format(TickFormat::si(0, "Hz"))
        .with_y_tick_format(TickFormat::unit_fixed(2, " ms"))
        .with_legend_position(LegendPosition::UpperRight)
        .with_linked_x_group("proto_f");

    let c_step = SingleChart::new("4. Normierte Einheitssprungantwort y(t)")
        .series(step_series)
        .try_with_x_range(0.0, 4.0)?
        .x_label("Zeit")
        .y_label("Amplitude (norm.)")
        .with_x_tick_format(TickFormat::unit_fixed(1, " ms"))
        .with_y_tick_format(TickFormat::fixed(2))
        .with_legend_position(LegendPosition::LowerRight);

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

fn dispatch_output(title: &'static str, grid: MultiChart) -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().collect();
    if let Some(pos) = args.iter().position(|a| a == "--save-html") {
        let path = args
            .get(pos + 1)
            .ok_or("Nach --save-html fehlt der Ausgabepfad")?;
        grid.save_html(title, path)?;
        println!("HTML gespeichert: {path}");
        return Ok(());
    }
    if args.iter().any(|a| a == "--browser") {
        let path = grid.show_in_browser(title)?;
        println!("Im Browser geöffnet: {}", path.display());
        return Ok(());
    }
    run_static(title, grid)?;
    Ok(())
}
