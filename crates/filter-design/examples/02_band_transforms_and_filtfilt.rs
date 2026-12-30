//! Automatische Ordnungsbestimmung (`*ord`), alle Frequenzbänder (LP/HP/BP/BS) und Vergleich
//! zwischen kausalem `StreamingSos` und nullphasigem `SosFilter::filtfilt`.
//!
//! Aufruf:
//! - Interaktives Fenster: `cargo run -p filter-design --example 02_band_transforms_and_filtfilt`
//! - Browser-Export:       `cargo run -p filter-design --example 02_band_transforms_and_filtfilt -- --browser`
//! - HTML-Datei speichern: `cargo run -p filter-design --example 02_band_transforms_and_filtfilt -- --save-html out.html`

use core::f64::consts::TAU;
use std::error::Error;

use cartesius::{
    ChartTheme, GridItem, LegendPosition, MultiChart, PointData, Series, SeriesStyle, SingleChart,
    TickFormat, run_static,
};
use filter_design::{
    BandEdgesSpec, FilterBand, FilterFamily, FilterMaskSpec, OrderFamily, SosFilter, log_freq_grid,
};

const TITLE: &str = "Filterdesign – Maskenentwurf (*ord), Bänder & filtfilt vs. StreamingSos";

fn main() -> Result<(), Box<dyn Error>> {
    let fs_audio = 48_000.0;
    let freqs = log_freq_grid(20.0, 20_000.0, 320)?;

    // 1. Automatischer Maskenentwurf für alle 4 Bänder.
    let lp_spec = FilterMaskSpec {
        edges: BandEdgesSpec::Lowpass {
            pass_hz: 1_200.0,
            stop_hz: 1_800.0,
        },
        gpass_db: 0.5,
        gstop_db: 50.0,
        sample_rate_hz: Some(fs_audio),
    };
    let hp_spec = FilterMaskSpec {
        edges: BandEdgesSpec::Highpass {
            stop_hz: 2_200.0,
            pass_hz: 3_200.0,
        },
        gpass_db: 0.5,
        gstop_db: 45.0,
        sample_rate_hz: Some(fs_audio),
    };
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

    let (lp_est, lp_sos) = SosFilter::design_from_mask(OrderFamily::Elliptic, &lp_spec)?;
    let (hp_est, hp_sos) = SosFilter::design_from_mask(OrderFamily::Chebyshev2, &hp_spec)?;
    let (bp_est, bp_sos) = SosFilter::design_from_mask(OrderFamily::Chebyshev1, &bp_spec)?;
    let (bs_est, bs_sos) = SosFilter::design_from_mask(OrderFamily::Butterworth, &bs_spec)?;

    println!("=== Automatisch geschätzte Minimalordnungen (fs = {fs_audio:.0} Hz) ===");
    println!("LP Elliptisch   (1.2/1.8 kHz, 0.5/50 dB): N = {}", lp_est.order);
    println!("HP Chebyshev II (2.2/3.2 kHz, 0.5/45 dB): N = {}", hp_est.order);
    println!(
        "BP Chebyshev I  (0.3..3.4 kHz, 1/45 dB):  N_proto = {} (Gesamtordnung {})",
        bp_est.order,
        2 * bp_est.order
    );
    println!(
        "BS Butterworth  (50 Hz Notch, 1/30 dB):   N_proto = {} (Gesamtordnung {})",
        bs_est.order,
        2 * bs_est.order
    );

    let mag_series = |name: &str, sos: &SosFilter, color: [u8; 3]| -> Result<Series, Box<dyn Error>> {
        let mut pts = Vec::with_capacity(freqs.len());
        for &f in &freqs {
            let db = sos.magnitude_db_at(f, fs_audio)?.clamp(-75.0, 4.0);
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

    let c_lphp = SingleChart::new("1. Maskenentwurf: LP (Ellipt.) & HP (Cheby II)")
        .series(vec![
            mag_series("LP Elliptisch", &lp_sos, [66, 165, 245])?,
            mag_series("HP Chebyshev II", &hp_sos, [255, 167, 38])?,
            Series::new(
                "LP-Sperrgrenze (-50 dB)",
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
                "HP-Sperrgrenze (-45 dB)",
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
        .x_label("Frequenz")
        .y_label("Pegel")
        .with_x_tick_format(TickFormat::si(0, "Hz"))
        .with_y_tick_format(TickFormat::unit_fixed(0, " dB"))
        .with_legend_position(LegendPosition::LowerLeft)
        .with_linked_x_group("bands_f");

    let c_bpbs = SingleChart::new("2. Sprach-Bandpass & 50-Hz-Notch-Bandsperre")
        .series(vec![
            mag_series("BP Chebyshev I (300..3400 Hz)", &bp_sos, [102, 187, 106])?,
            mag_series("BS Butterworth (50 Hz Notch)", &bs_sos, [239, 83, 80])?,
        ])
        .log_scale(true, false)
        .try_with_x_range(20.0, 20_000.0)?
        .try_with_y_range(-75.0, 4.0)?
        .x_label("Frequenz")
        .y_label("Pegel")
        .with_x_tick_format(TickFormat::si(0, "Hz"))
        .with_y_tick_format(TickFormat::unit_fixed(0, " dB"))
        .with_legend_position(LegendPosition::LowerRight)
        .with_linked_x_group("bands_f");

    // 2. Synthetisches EKG-ähnliches Pulssignal bei fs = 2000 Hz + 50-Hz-Brummen + 320-Hz-Störung.
    let fs_ecg = 2_000.0;
    let n_ecg = 600usize; // 300 ms
    let peak_centers_s = [0.060_f64, 0.150, 0.240];
    let mut clean = Vec::with_capacity(n_ecg);
    let mut noisy = Vec::with_capacity(n_ecg);
    let mut time_ms = Vec::with_capacity(n_ecg);

    for n in 0..n_ecg {
        let t = (n as f64) / fs_ecg;
        time_ms.push(1_000.0 * t);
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

    // Kaskade aus 50-Hz-Notch und 110-Hz-Butterworth-Tiefpass.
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
    let mut combined_sections = notch.sections().to_vec();
    combined_sections.extend_from_slice(lp_ecg.sections());
    let ecg_filter = SosFilter::from_sections(combined_sections)?;

    let mut stream = ecg_filter.streaming();
    let mut causal = vec![0.0; n_ecg];
    stream.process_into(&noisy, &mut causal)?;
    let zero_phase = ecg_filter.filtfilt(&noisy)?;

    // Zeitversatz des mittleren R-Peaks (um 150 ms) messen.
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
        "\nR-Peak-Lage (Mitte): Referenz = {t_clean:.2} ms | StreamingSos = {t_causal:.2} ms (Δ = {:+.2} ms) | filtfilt = {t_zp:.2} ms (Δ = {:+.2} ms)",
        t_causal - t_clean,
        t_zp - t_clean
    );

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

    let c_noisy = SingleChart::new("3. EKG-Testsignal (Referenz vs. 50 Hz + 320 Hz Störung)")
        .series(vec![
            to_series("Verrauscht", &noisy, [239, 83, 80], 1),
            to_series("Saubere Referenz", &clean, [102, 187, 106], 2),
        ])
        .try_with_x_range(0.0, 300.0)?
        .x_label("Zeit")
        .y_label("Amplitude")
        .with_x_tick_format(TickFormat::unit_fixed(0, " ms"))
        .with_legend_position(LegendPosition::UpperRight)
        .with_linked_x_group("ecg_t");

    let c_filtered = SingleChart::new("4. StreamingSos (kausal) vs. filtfilt (Nullphase)")
        .series(vec![
            to_series("Referenz", &clean, [144, 164, 174], 1),
            to_series("StreamingSos (verzögert)", &causal, [255, 167, 38], 2),
            to_series("filtfilt (nullphasig)", &zero_phase, [66, 165, 245], 2),
        ])
        .try_with_x_range(0.0, 300.0)?
        .x_label("Zeit")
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
