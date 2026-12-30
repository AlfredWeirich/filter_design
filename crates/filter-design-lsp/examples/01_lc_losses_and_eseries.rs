//! Passives Chebyshev-I-LC-Bandpassfilter (50 Ω beidseitig abgeschlossen):
//! Vergleich zwischen idealen Bauteilen, E24-Normwerten und realen verlustbehafteten E24-Bauteilen
//! inklusive automatisch generiertem Schaltbild (ASCII, SVG & `cartesius::RawImage`).
//!
//! Aufruf:
//! - Interaktives Fenster: `cargo run -p filter-design-lsp --example 01_lc_losses_and_eseries`
//! - Browser-Export:       `cargo run -p filter-design-lsp --example 01_lc_losses_and_eseries -- --browser`
//! - HTML-Datei speichern: `cargo run -p filter-design-lsp --example 01_lc_losses_and_eseries -- --save-html out.html`
//! - SVG-Schaltplan:       `cargo run -p filter-design-lsp --example 01_lc_losses_and_eseries -- --save-svg out.svg`

use std::error::Error;

use cartesius::{
    ChartTheme, GridItem, LegendPosition, MultiChart, PointData, RawImage, Series, SeriesStyle,
    SingleChart, TickFormat, run_static,
};
use filter_design_lsp::{
    ESeries, FilterBand, FilterFamily, LcFilter, LcTopology, PassiveComponent, TerminationSpec,
    log_freq_grid,
};
use num_complex::Complex64;

const TITLE: &str = "Filterdesign – Passives LC-Filter: Ideal vs. E24 vs. Verluste";

fn main() -> Result<(), Box<dyn Error>> {
    let term = TerminationSpec::DoublyTerminated {
        source_ohm: 50.0,
        load_ohm: 50.0,
    };
    let band = FilterBand::Bandpass {
        low_hz: 450.0,
        high_hz: 3_500.0,
    };

    let ideal = LcFilter::design(
        FilterFamily::Chebyshev1 { ripple_db: 0.5 },
        5,
        band,
        term,
        LcTopology::TSeriesFirst,
    )?;
    let e24 = ideal.quantized(ESeries::E24)?;
    let e24_lossy = e24
        .clone()
        .with_inductor_losses(0.35, Some(45.0))?
        .with_capacitor_losses(0.03, 0.001)?;

    // Schaltplan + Stückliste (Ideal vs. E24) ausgeben.
    println!("{}", e24_lossy.to_ascii_schematic());
    println!("=== Vergleich Ideal vs. E24 (Chebyshev-I BP, N = 5, 450..3500 Hz, 50 Ω) ===");
    println!(
        "{:<14} {:>14} {:>14} {:>9}",
        "Bauteil", "Ideal", "E24", "Abw."
    );
    for (st_id, st_e24) in ideal.stages.iter().zip(&e24.stages) {
        let mut c_id = Vec::new();
        let mut c_e24 = Vec::new();
        st_id.branch.for_each_component(&mut |c| {
            c_id.push(component_value_and_unit(c));
        });
        st_e24.branch.for_each_component(&mut |c| {
            c_e24.push(component_value_and_unit(c));
        });
        for ((lbl, v_id, unit), (_, v_q, _)) in c_id.into_iter().zip(c_e24) {
            let pct = 100.0 * (v_q - v_id) / v_id;
            let scale = if unit == "H" { 1e3 } else { 1e6 };
            let prefix = if unit == "H" { "mH" } else { "µF" };
            println!(
                "{lbl:<14} {:>10.4} {prefix:<2} {:>10.4} {prefix:<2} {:>+7.2} %",
                v_id * scale,
                v_q * scale,
                pct
            );
        }
    }

    let freqs = log_freq_grid(100.0, 15_000.0, 320)?;
    let pass_freqs = log_freq_grid(350.0, 4_500.0, 260)?;

    let s21_series = |name: &str, f: &LcFilter, grid: &[f64], color: [u8; 3]| {
        Series::new(
            name,
            SeriesStyle::Line {
                width: 2,
                color: Some(color),
            },
        )
        .with_points(grid.iter().map(|&hz| {
            let db = f.s21_transducer_db_hz(hz).clamp(-75.0, 2.0);
            PointData::new(hz as f32, db as f32)
        }))
    };

    let c_schematic = RawImage::try_new(
        "1. Schaltbild: E24-LC-Bandpass (real)",
        1200,
        720,
        e24_lossy.render_schematic_rgb(1200, 720, true)?,
    )?;

    let c_wide = SingleChart::new("2. Transmission S₂₁(f) – Breitband")
        .series(vec![
            s21_series("Ideal (Q = ∞)", &ideal, &freqs, [102, 187, 106]),
            s21_series("E24 (verlustfrei)", &e24, &freqs, [66, 165, 245]),
            s21_series("E24 + Verluste (Q_L=45)", &e24_lossy, &freqs, [239, 83, 80]),
        ])
        .log_scale(true, false)
        .try_with_x_range(100.0, 15_000.0)?
        .try_with_y_range(-75.0, 2.0)?
        .x_label("Frequenz")
        .y_label("S₂₁")
        .with_x_tick_format(TickFormat::si(0, "Hz"))
        .with_y_tick_format(TickFormat::unit_fixed(0, " dB"))
        .with_legend_position(LegendPosition::LowerLeft)
        .with_linked_x_group("lc_f");

    let c_zoom = SingleChart::new("3. Durchlassbereich-Zoom (Ripple & Einfügedämpfung)")
        .series(vec![
            s21_series("Ideal", &ideal, &pass_freqs, [102, 187, 106]),
            s21_series("E24 (verlustfrei)", &e24, &pass_freqs, [66, 165, 245]),
            s21_series("E24 + Verluste", &e24_lossy, &pass_freqs, [239, 83, 80]),
        ])
        .log_scale(true, false)
        .try_with_x_range(350.0, 4_500.0)?
        .try_with_y_range(-3.5, 0.5)?
        .x_label("Frequenz")
        .y_label("S₂₁")
        .with_x_tick_format(TickFormat::si(0, "Hz"))
        .with_y_tick_format(TickFormat::unit_fixed(1, " dB"))
        .with_legend_position(LegendPosition::LowerLeft);

    let zin_series = |name: &str, f: &LcFilter, color: [u8; 3]| {
        Series::new(
            name,
            SeriesStyle::Line {
                width: 2,
                color: Some(color),
            },
        )
        .with_points(freqs.iter().map(|&hz| {
            let z = f.input_impedance_hz(hz).norm().clamp(0.0, 250.0);
            PointData::new(hz as f32, z as f32)
        }))
    };
    let s11_lossy = Series::new(
        "S₁₁ (E24 real, rechts)",
        SeriesStyle::Line {
            width: 2,
            color: Some([255, 167, 38]),
        },
    )
    .on_secondary_y_axis()
    .with_points(freqs.iter().map(|&hz| {
        let db = e24_lossy.s11_return_loss_db_hz(hz).clamp(-45.0, 0.0);
        PointData::new(hz as f32, db as f32)
    }));

    let c_imp = SingleChart::new("4. Eingangsimpedanz |Z_in(f)| & Reflexion S₁₁(f)")
        .series(vec![
            zin_series("|Z_in| Ideal", &ideal, [102, 187, 106]),
            zin_series("|Z_in| E24 real", &e24_lossy, [239, 83, 80]),
            s11_lossy,
        ])
        .log_scale(true, false)
        .try_with_x_range(100.0, 15_000.0)?
        .x_label("Frequenz")
        .y_label("|Z_in|")
        .y2_label("S₁₁")
        .with_x_tick_format(TickFormat::si(0, "Hz"))
        .with_y_tick_format(TickFormat::unit_fixed(0, " Ω"))
        .with_y2_tick_format(TickFormat::unit_fixed(0, " dB"))
        .with_legend_position(LegendPosition::UpperRight)
        .with_linked_x_group("lc_f");

    // 4. Thermische Verlustleistung ausgewählter Bauteile bei 10 V_rms Quellenspannung.
    let v_src = Complex64::new(10.0, 0.0);
    let labels = e24_lossy.component_labels();
    let palette = [
        [239, 83, 80],
        [255, 167, 38],
        [66, 165, 245],
        [171, 71, 188],
        [102, 187, 106],
    ];
    let tracked: Vec<String> = labels
        .iter()
        .filter(|l| l.ends_with("_L") || l.starts_with("S1_") || l.starts_with("S3_"))
        .take(palette.len())
        .cloned()
        .collect();

    let mut loss_buckets: Vec<Vec<PointData>> = vec![Vec::with_capacity(freqs.len()); tracked.len()];
    let mut total_loss_pts = Vec::with_capacity(freqs.len());
    for &hz in &freqs {
        let snap = e24_lossy.simulate_ac_hz(hz, v_src)?;
        total_loss_pts.push(PointData::new(
            hz as f32,
            (1_000.0 * snap.p_loss_components_watts) as f32,
        ));
        for (idx, lbl) in tracked.iter().enumerate() {
            let p_mw = snap
                .component(lbl)
                .map_or(0.0, |c| 1_000.0 * c.real_power_watts);
            loss_buckets[idx].push(PointData::new(hz as f32, p_mw as f32));
        }
    }

    let mut loss_series = vec![
        Series::new(
            "Gesamtverluste P_loss",
            SeriesStyle::Line {
                width: 2,
                color: Some([236, 239, 241]),
            },
        )
        .with_points(total_loss_pts),
    ];
    for ((lbl, pts), &color) in tracked.iter().zip(loss_buckets).zip(palette.iter()) {
        loss_series.push(
            Series::new(
                lbl,
                SeriesStyle::Line {
                    width: 2,
                    color: Some(color),
                },
            )
            .with_points(pts),
        );
    }

    let c_loss = SingleChart::new("5. Thermische Bauteilverluste bei 10 V_rms (E24 real)")
        .series(loss_series)
        .log_scale(true, false)
        .try_with_x_range(100.0, 15_000.0)?
        .x_label("Frequenz")
        .y_label("Verlustleistung")
        .with_x_tick_format(TickFormat::si(0, "Hz"))
        .with_y_tick_format(TickFormat::unit_fixed(0, " mW"))
        .with_legend_position(LegendPosition::UpperRight)
        .with_linked_x_group("lc_f");

    let phase_series = |name: &str, f: &LcFilter, color: [u8; 3]| {
        let mut raw: Vec<f64> = freqs
            .iter()
            .map(|&hz| f.transfer_function_hz(hz).arg().to_degrees())
            .collect();
        filter_design_lsp::unwrap_phase_deg(&mut raw);
        Series::new(
            name,
            SeriesStyle::Line {
                width: 2,
                color: Some(color),
            },
        )
        .with_points(
            freqs
                .iter()
                .zip(raw)
                .map(|(&hz, deg)| PointData::new(hz as f32, deg as f32)),
        )
    };
    let c_phase = SingleChart::new("6. Entfalteter Phasengang ∠H(f)")
        .series(vec![
            phase_series("Ideal", &ideal, [102, 187, 106]),
            phase_series("E24 real", &e24_lossy, [239, 83, 80]),
        ])
        .log_scale(true, false)
        .try_with_x_range(100.0, 15_000.0)?
        .x_label("Frequenz")
        .y_label("Phase")
        .with_x_tick_format(TickFormat::si(0, "Hz"))
        .with_y_tick_format(TickFormat::unit_fixed(0, "°"))
        .with_legend_position(LegendPosition::LowerLeft)
        .with_linked_x_group("lc_f");

    let grid = MultiChart::new(vec![
        GridItem::from(c_schematic),
        GridItem::from(c_wide),
        GridItem::from(c_zoom),
        GridItem::from(c_imp),
        GridItem::from(c_loss),
        GridItem::from(c_phase),
    ])
    .with_columns(3)
    .with_theme(ChartTheme::dark());

    let svg_opt = e24_lossy.to_svg_schematic(true);
    dispatch_output(TITLE, grid, Some(&svg_opt))
}

fn component_value_and_unit(c: &PassiveComponent) -> (String, f64, &'static str) {
    match c {
        PassiveComponent::Inductor(l) => (l.label.clone(), l.henry, "H"),
        PassiveComponent::Capacitor(cap) => (cap.label.clone(), cap.farad, "F"),
        PassiveComponent::Resistor { label, ohm } => (label.clone(), *ohm, "Ω"),
    }
}

fn dispatch_output(
    title: &'static str,
    grid: MultiChart,
    svg: Option<&str>,
) -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().collect();
    if let Some(pos) = args.iter().position(|a| a == "--save-svg") {
        let path = args
            .get(pos + 1)
            .ok_or("Nach --save-svg fehlt der Ausgabepfad")?;
        let content = svg.ok_or("Kein SVG-Schaltplan verfügbar")?;
        std::fs::write(path, content)?;
        println!("SVG-Schaltplan gespeichert: {path}");
        return Ok(());
    }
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
