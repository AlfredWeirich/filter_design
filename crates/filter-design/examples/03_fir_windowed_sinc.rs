//! Linearphasige digitale **FIR-Filter** (*Finite Impulse Response*, Windowed-Sinc & Kaiser).
//!
//! Visualisiert in einem 2×2-`cartesius`-Dashboard (fs = 48 kHz):
//! 1. Fenstervergleich (65 Taps Tiefpass @ 2 kHz): Rectangular, Hann, Hamming, Blackman,
//!    Blackman-Harris und Kaiser (β = 6,5)
//! 2. Automatischer Kaiser-Maskenentwurf (`FirFilter::design_from_mask`) für LP, HP, BP und BS
//! 3. Gruppenlaufzeit-Vergleich: konstantes linearphasiges FIR vs. elliptisches IIR
//! 4. Zeitbereichs-Vergleich (Gauß-Puls + hochfrequenter Störer): Eingang vs. `StreamingFir`
//!    vs. `filter_zero_phase` vs. kausales elliptisches IIR
//!
//! Aufruf:
//! - Interaktives Fenster: `cargo run -p filter-design --example 03_fir_windowed_sinc`
//! - Browser-Export:       `cargo run -p filter-design --example 03_fir_windowed_sinc -- --browser`
//! - HTML-Datei speichern: `cargo run -p filter-design --example 03_fir_windowed_sinc -- --save-html out.html`

use core::f64::consts::TAU;
use std::error::Error;

use cartesius::{
    ChartTheme, GridItem, LegendPosition, MultiChart, PointData, Series, SeriesStyle, SingleChart,
    TickFormat, run_static,
};
use filter_design::{
    BandEdgesSpec, FilterBand, FilterMaskSpec, FirFilter, FirWindow, OrderFamily, SosFilter,
};

const TITLE: &str = "Linearphasige digitale FIR-Filter (Windowed-Sinc, Kaiser & FIR vs. IIR)";
const FS: f64 = 48_000.0;

fn main() -> Result<(), Box<dyn Error>> {
    // Lineares Frequenzraster für den FIR-/IIR-Vergleich (20 Hz .. 23,5 kHz).
    let freqs: Vec<f64> = (0..400)
        .map(|i| 20.0 + (23_500.0 - 20.0) * (i as f64) / 399.0)
        .collect();

    // --- Kachel 1: Fenstervergleich (65 Taps Tiefpass @ 2 kHz) ---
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
        let pts: Vec<PointData> = freqs
            .iter()
            .map(|&f| {
                let db = fir.magnitude_db_at(f, FS).unwrap_or(-120.0).max(-115.0);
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

    let c_windows = SingleChart::new("1. Fenstervergleich (65 Taps LP @ 2 kHz)")
        .series(win_series)
        .try_with_x_range(0.0, 24_000.0)?
        .try_with_y_range(-115.0, 5.0)?
        .x_label("Frequenz")
        .y_label("Pegel")
        .with_x_tick_format(TickFormat::si(0, "Hz"))
        .with_y_tick_format(TickFormat::unit_fixed(0, " dB"))
        .with_legend_position(LegendPosition::UpperRight)
        .with_linked_x_group("fir_freq");

    // --- Kachel 2: Automatischer Kaiser-Maskenentwurf (LP, HP, BP, BS @ 60 dB) ---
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

    println!("=== Automatischer Kaiser-FIR-Maskenentwurf (fs = {FS:.0} Hz, gstop = 60 dB) ===");
    let mut mask_series = Vec::new();
    for &(label, edges, color) in mask_defs {
        let spec = FilterMaskSpec {
            edges,
            gpass_db: 0.5,
            gstop_db: 60.0,
            sample_rate_hz: Some(FS),
        };
        let (est, fir) = FirFilter::design_from_mask(&spec)?;
        println!(
            "  {label:<20} -> {} Taps, β = {:.2}, Verzögerung = {:.1} Samples ({:.3} ms)",
            est.num_taps,
            est.beta,
            0.5 * (fir.order() as f64),
            0.5 * (fir.order() as f64) * 1_000.0 / FS
        );
        let pts: Vec<PointData> = freqs
            .iter()
            .map(|&f| {
                let db = fir.magnitude_db_at(f, FS).unwrap_or(-100.0).max(-90.0);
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

    let c_masks = SingleChart::new("2. Kaiser-Maskenentwurf (LP, HP, BP, BS @ 60 dB)")
        .series(mask_series)
        .try_with_x_range(0.0, 24_000.0)?
        .try_with_y_range(-90.0, 5.0)?
        .x_label("Frequenz")
        .y_label("Pegel")
        .with_x_tick_format(TickFormat::si(0, "Hz"))
        .with_y_tick_format(TickFormat::unit_fixed(0, " dB"))
        .with_legend_position(LegendPosition::LowerRight)
        .with_linked_x_group("fir_freq");

    // --- Kachel 3: Gruppenlaufzeit FIR (konstant) vs. Elliptisches IIR ---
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
        "\nVergleich gleiche LP-Maske: FIR {} Taps (linearphasig) vs. Elliptisch IIR Ordnung N = {}",
        fir_est.num_taps, iir_est.order
    );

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

    let c_gd = SingleChart::new("3. Gruppenlaufzeit: FIR (konstant) vs. Elliptisch IIR")
        .series(vec![
            Series::new(
                "FIR Kaiser (linearphasig)",
                SeriesStyle::Line {
                    width: 2,
                    color: Some([102, 187, 106]),
                },
            )
            .with_points(gd_fir),
            Series::new(
                "IIR Elliptisch (kausal)",
                SeriesStyle::Line {
                    width: 2,
                    color: Some([239, 83, 80]),
                },
            )
            .with_points(gd_iir),
        ])
        .try_with_x_range(0.0, 6_000.0)?
        .x_label("Frequenz")
        .y_label("Gruppenlaufzeit")
        .with_x_tick_format(TickFormat::si(0, "Hz"))
        .with_y_tick_format(TickFormat::unit_fixed(2, " ms"))
        .with_legend_position(LegendPosition::UpperRight);

    // --- Kachel 4: Zeitbereichs-Vergleich (Gauß-Puls + 10-kHz-Störer) ---
    let n_sig = 360usize;
    let center = 140.0;
    let input: Vec<f64> = (0..n_sig)
        .map(|n| {
            let d = (n as f64 - center) / 14.0;
            (-0.5 * d * d).exp() + 0.35 * (TAU * 10_000.0 * (n as f64) / FS).sin()
        })
        .collect();

    let fir_demo = FirFilter::design(
        81,
        FilterBand::Lowpass { cutoff_hz: 2_500.0 },
        FS,
        FirWindow::Kaiser { beta: 6.5 },
    )?;
    let fir_causal = fir_demo.filter_causal(&input);
    let fir_zp = fir_demo.filter_zero_phase(&input)?;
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

    let c_time = SingleChart::new("4. Puls + 10-kHz-Störer: FIR vs. IIR im Zeitbereich")
        .series(vec![
            to_time_series("Eingangssignal", &input, [148, 163, 184], 1),
            to_time_series("FIR nullphasig (|H|)", &fir_zp, [66, 165, 245], 2),
            to_time_series("FIR kausal (+40 Smp)", &fir_causal, [102, 187, 106], 2),
            to_time_series("IIR Elliptisch (kausal)", &iir_causal, [239, 83, 80], 2),
        ])
        .x_label("Zeit")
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
