//! Flaggschiff-Simulation einer realen, verlustbehafteten 3-Wege-Lautsprecher-Frequenzweiche
//! (Linkwitz-Riley LR4, fc1 = 450 Hz, fc2 = 3,5 kHz) an einer 20-V_rms-Endstufe (50 W @ 8 Ω).
//!
//! Visualisiert in einem synchronisierten 2×3-Dashboard:
//! 1. Automatisch generiertes Schaltbild der 3-Wege-Weiche (`cartesius::RawImage`)
//! 2. Zweig-Spannungspegel & komplexe Gesamtsumme (`dB`)
//! 3. Verstärker-Gesamtstrom & Zweigströme (`A`) + Stromphase (`°`) als Dual-Y-Diagramm
//! 4. Interne Bauteilströme im Filter (`A`) inkl. markierter Spitzenwerte
//! 5. Gesamtimpedanz `|Z_in,total|` (`Ω`) mit Minimum + thermische Verlustleistung (`W`)
//! 6. Transiente Zeitbereichs-Ströme (`450 Hz`-Sinus-Burst via FFT-Simulation)
//!
//! Aufruf:
//! - Interaktives Fenster: `cargo run -p filter-design-lsp --example 04_fourth_order_three_way_speaker_crossover`
//! - Browser-Export:       `cargo run -p filter-design-lsp --example 04_fourth_order_three_way_speaker_crossover -- --browser`
//! - HTML-Datei speichern: `cargo run -p filter-design-lsp --example 04_fourth_order_three_way_speaker_crossover -- --save-html out.html`
//! - SVG-Schaltplan:       `cargo run -p filter-design-lsp --example 04_fourth_order_three_way_speaker_crossover -- --save-svg out.svg`

use std::error::Error;

use cartesius::{
    ChartTheme, GridItem, LegendPosition, MultiChart, PointData, RawImage, Series, SeriesStyle,
    SingleChart, TickFormat, run_static,
};
use filter_design_lsp::{
    CrossoverWay, DriverResonance, FilterBand, FilterFamily, LcFilter, LcTopology, LoadModel,
    MidrangeBandpassKind, MultiWayCrossover, SpeakerDriverLoad, TerminationSpec, TransientConfig,
    design_midrange_bandpass_lc, log_freq_grid, sine_burst,
};

const TITLE: &str = "3-Wege-Lautsprecherweiche (LR4, 450 Hz / 3,5 kHz) @ 20 V_rms";

fn main() -> Result<(), Box<dyn Error>> {
    let xo = build_realistic_three_way()?;
    println!("{}", xo.to_ascii_schematic());
    let freqs = log_freq_grid(20.0, 20_000.0, 320)?;
    let sweep = xo.simulate_sweep(&freqs)?;

    let c_schematic = RawImage::try_new(
        "1. Schaltbild: 3-Wege-Lautsprecherweiche (LR4)",
        1360,
        880,
        xo.render_schematic_rgb(1360, 880, true)?,
    )?;

    // --- Kachel 1: Zweigpegel & komplexe Gesamtsumme (dB) ---
    let wf_db = sweep.way_gain_db(0)?;
    let mid_db = sweep.way_gain_db(1)?;
    let tw_db = sweep.way_gain_db(2)?;
    let sum_db = sweep.sum_gain_db();

    let to_db_series = |name: &str, data: &[f64], color: [u8; 3], width: u32| {
        Series::new(
            name,
            SeriesStyle::Line {
                width,
                color: Some(color),
            },
        )
        .with_points(
            freqs
                .iter()
                .zip(data)
                .map(|(&f, &db)| PointData::new(f as f32, db.clamp(-45.0, 6.0) as f32)),
        )
    };

    let c_levels = SingleChart::new("2. Zweig-Spannungspegel & Komplexe Summe")
        .series(vec![
            to_db_series("Tieftöner (LP)", &wf_db, [66, 165, 245], 2),
            to_db_series("Mitteltöner (BP, -3 dB)", &mid_db, [102, 187, 106], 2),
            to_db_series("Hochtöner (HP, -4,5 dB)", &tw_db, [255, 167, 38], 2),
            to_db_series("Komplexe Summe |H_sum|", &sum_db, [236, 239, 241], 2),
        ])
        .log_scale(true, false)
        .try_with_x_range(20.0, 20_000.0)?
        .try_with_y_range(-45.0, 6.0)?
        .x_label("Frequenz")
        .y_label("Pegel")
        .with_x_tick_format(TickFormat::si(0, "Hz"))
        .with_y_tick_format(TickFormat::unit_fixed(0, " dB"))
        .with_legend_position(LegendPosition::LowerLeft)
        .with_linked_x_group("audio");

    // --- Kachel 2: Verstärker- & Zweigströme (A) + Stromphase (°) ---
    let i_amp = sweep.amp_current_rms_amp();
    let i_amp_phase = sweep.amp_current_phase_deg();
    let i_wf = sweep.way_current_rms_amp(0)?;
    let i_mid = sweep.way_current_rms_amp(1)?;
    let i_tw = sweep.way_current_rms_amp(2)?;

    let to_amp_series = |name: &str, data: &[f64], color: [u8; 3], width: u32| {
        Series::new(
            name,
            SeriesStyle::Line {
                width,
                color: Some(color),
            },
        )
        .with_points(
            freqs
                .iter()
                .zip(data)
                .map(|(&f, &i)| PointData::new(f as f32, i as f32)),
        )
    };

    let c_currents = SingleChart::new("3. Verstärker- & Zweigströme (Dual-Y)")
        .series(vec![
            to_amp_series("|I_amp| gesamt", &i_amp, [236, 239, 241], 2),
            to_amp_series("|I_Woofer|", &i_wf, [66, 165, 245], 2),
            to_amp_series("|I_Midrange|", &i_mid, [102, 187, 106], 2),
            to_amp_series("|I_Tweeter|", &i_tw, [255, 167, 38], 2),
            Series::new(
                "∠I_amp (rechts)",
                SeriesStyle::Line {
                    width: 1,
                    color: Some([171, 71, 188]),
                },
            )
            .on_secondary_y_axis()
            .with_points(
                freqs
                    .iter()
                    .zip(&i_amp_phase)
                    .map(|(&f, &deg)| PointData::new(f as f32, deg as f32)),
            ),
        ])
        .log_scale(true, false)
        .try_with_x_range(20.0, 20_000.0)?
        .x_label("Frequenz")
        .y_label("Effektivstrom")
        .y2_label("Stromphase")
        .with_x_tick_format(TickFormat::si(0, "Hz"))
        .with_y_tick_format(TickFormat::si(2, "A"))
        .with_y2_tick_format(TickFormat::unit_fixed(0, "°"))
        .with_legend_position(LegendPosition::UpperRight)
        .with_linked_x_group("audio");

    // --- Kachel 3: Interne Bauteilströme inkl. markierter Maxima ---
    let wf_stages = &xo.ways[0].filter.stages;
    let mid_stages = &xo.ways[1].filter.stages;
    let tw_stages = &xo.ways[2].filter.stages;

    let tracked: Vec<(usize, String, String, [u8; 3])> = vec![
        (
            0,
            pick_component_label(wf_stages, |c| {
                matches!(c, filter_design_lsp::PassiveComponent::Inductor(_))
            })?,
            "Woofer Spule".to_owned(),
            [66, 165, 245],
        ),
        (
            0,
            pick_component_label(wf_stages, |c| {
                matches!(c, filter_design_lsp::PassiveComponent::Capacitor(cap) if !cap.label.starts_with("Zobel"))
            })?,
            "Woofer Shunt-C".to_owned(),
            [38, 198, 218],
        ),
        (
            0,
            pick_component_label(wf_stages, |c| c.label() == "Zobel_R")?,
            "Woofer Zobel".to_owned(),
            [239, 83, 80],
        ),
        (
            1,
            pick_component_label(mid_stages, |c| {
                matches!(c, filter_design_lsp::PassiveComponent::Inductor(_))
            })?,
            "Midrange Spule".to_owned(),
            [102, 187, 106],
        ),
        (
            2,
            pick_component_label(tw_stages, |c| {
                matches!(c, filter_design_lsp::PassiveComponent::Capacitor(_))
            })?,
            "Tweeter Serien-C".to_owned(),
            [255, 167, 38],
        ),
        (
            2,
            pick_component_label(tw_stages, |c| c.label() == "LPad_Rser")?,
            "Tweeter L-Pad".to_owned(),
            [171, 71, 188],
        ),
    ];

    println!("=== Dimensionierungstabelle 3-Wege-Weiche @ {:.1} V_rms ===", xo.amp_voltage_rms);
    println!(
        "{:<18} {:<12} {:>10} {:>12} {:>11}",
        "Bauteil", "Label", "I_max,rms", "bei f", "P_loss,max"
    );

    let mut comp_series = Vec::new();
    let mut peak_markers = Vec::new();
    for (way_idx, lbl, display, color) in &tracked {
        let curve = sweep.component_current_rms_amp(*way_idx, lbl)?;
        let loss_curve = sweep.component_power_loss_watts(*way_idx, lbl)?;
        let (f_i, i_max) = find_comp_i_max(&xo, *way_idx, lbl, &freqs, &curve)?;
        let p_max = find_comp_p_max(&xo, *way_idx, lbl, &loss_curve)?;
        println!(
            "{display:<18} {lbl:<12} {:>8.3} A {:>9.1} Hz {:>9.2} W",
            i_max, f_i, p_max
        );
        comp_series.push(to_amp_series(display, &curve, *color, 2));
        peak_markers.push(
            PointData::new(f_i as f32, i_max as f32)
                .with_color(color[0], color[1], color[2])
                .with_radius(5),
        );
    }
    comp_series.push(
        Series::new(
            "Stromspitzen (max)",
            SeriesStyle::Scatter {
                radius: 5,
                filled: true,
                color: Some([255, 255, 255]),
            },
        )
        .with_points(peak_markers),
    );

    let c_components = SingleChart::new("4. Interne Bauteilströme & Spitzenmarker")
        .series(comp_series)
        .log_scale(true, false)
        .try_with_x_range(20.0, 20_000.0)?
        .x_label("Frequenz")
        .y_label("Bauteilstrom")
        .with_x_tick_format(TickFormat::si(0, "Hz"))
        .with_y_tick_format(TickFormat::si(2, "A"))
        .with_legend_position(LegendPosition::UpperRight)
        .with_linked_x_group("audio");

    // --- Kachel 4: Gesamtimpedanz (Ω) & Thermische Verlustleistung (W) ---
    let z_mag = sweep.total_impedance_mag_ohm();
    let p_loss = sweep.crossover_loss_watts();
    let p_drivers = sweep.drivers_power_watts();
    let (f_zmin, z_min) = find_z_min(&xo, &sweep)?;
    let (f_imax, i_amp_max) = sweep.max_amp_current_point().unwrap_or((100.0, 0.0));
    println!(
        "\nGesamtimpedanz-Minimum: {z_min:.2} Ω @ {f_zmin:.1} Hz | Max. Verstärkerstrom: {i_amp_max:.2} A_rms @ {f_imax:.1} Hz"
    );

    let c_z_loss = SingleChart::new("5. Gesamtimpedanz |Z_in| & Thermische Verlustleistung")
        .series(vec![
            Series::new(
                "|Z_in,total| (Ω)",
                SeriesStyle::Line {
                    width: 2,
                    color: Some([66, 165, 245]),
                },
            )
            .with_points(
                freqs
                    .iter()
                    .zip(&z_mag)
                    .map(|(&f, &z)| PointData::new(f as f32, z as f32)),
            ),
            Series::new(
                "Z_min",
                SeriesStyle::Scatter {
                    radius: 5,
                    filled: true,
                    color: Some([239, 83, 80]),
                },
            )
            .with_points([PointData::new(f_zmin as f32, z_min as f32)]),
            Series::new(
                "Weichenverlust P_loss (rechts)",
                SeriesStyle::Line {
                    width: 2,
                    color: Some([255, 167, 38]),
                },
            )
            .on_secondary_y_axis()
            .with_points(
                freqs
                    .iter()
                    .zip(&p_loss)
                    .map(|(&f, &p)| PointData::new(f as f32, p as f32)),
            ),
            Series::new(
                "Treiberleistung P_drv (rechts)",
                SeriesStyle::Line {
                    width: 1,
                    color: Some([102, 187, 106]),
                },
            )
            .on_secondary_y_axis()
            .with_points(
                freqs
                    .iter()
                    .zip(&p_drivers)
                    .map(|(&f, &p)| PointData::new(f as f32, p as f32)),
            ),
        ])
        .log_scale(true, false)
        .try_with_x_range(20.0, 20_000.0)?
        .x_label("Frequenz")
        .y_label("Impedanz")
        .y2_label("Wirkleistung")
        .with_x_tick_format(TickFormat::si(0, "Hz"))
        .with_y_tick_format(TickFormat::unit_fixed(1, " Ω"))
        .with_y2_tick_format(TickFormat::si(2, "W"))
        .with_legend_position(LegendPosition::UpperRight)
        .with_linked_x_group("audio");

    // --- Kachel 6: Transiente Zeitbereichs-Ströme (450-Hz-Sinus-Burst @ 48 kHz) ---
    let fs_tr = 48_000.0;
    let n_tr = 1_200usize; // 25 ms
    let burst = sine_burst(450.0, core::f64::consts::SQRT_2 * 20.0, 6, n_tr, fs_tr)?;
    let tr = xo.simulate_transient(&burst, TransientConfig::new(fs_tr)?)?;
    let to_tr_series = |name: &str, data: &[f64], color: [u8; 3], width: u32| {
        Series::new(
            name,
            SeriesStyle::Line {
                width,
                color: Some(color),
            },
        )
        .with_points(
            tr.time_s
                .iter()
                .zip(data)
                .map(|(&t, &i)| PointData::new((1_000.0 * t) as f32, i as f32)),
        )
    };
    let c_transient = SingleChart::new("6. Transiente Ströme (450-Hz-Burst, 20 V_rms)")
        .series(vec![
            to_tr_series("i_amp(t)", &tr.i_amp, [236, 239, 241], 2),
            to_tr_series("i_Woofer(t)", &tr.ways[0].i_in, [66, 165, 245], 2),
            to_tr_series("i_Midrange(t)", &tr.ways[1].i_in, [102, 187, 106], 2),
            to_tr_series("i_Tweeter(t)", &tr.ways[2].i_in, [255, 167, 38], 1),
        ])
        .try_with_x_range(0.0, 25.0)?
        .x_label("Zeit")
        .y_label("Momentanstrom")
        .with_x_tick_format(TickFormat::unit_fixed(0, " ms"))
        .with_y_tick_format(TickFormat::unit_fixed(1, " A"))
        .with_legend_position(LegendPosition::UpperRight);

    let grid = MultiChart::new(vec![
        GridItem::from(c_schematic),
        GridItem::from(c_levels),
        GridItem::from(c_currents),
        GridItem::from(c_components),
        GridItem::from(c_z_loss),
        GridItem::from(c_transient),
    ])
    .with_columns(3)
    .with_theme(ChartTheme::dark());

    let svg = xo.to_svg_schematic(true);
    dispatch_output(TITLE, grid, Some(&svg))
}

fn build_realistic_three_way() -> Result<MultiWayCrossover, Box<dyn Error>> {
    let term = TerminationSpec::VoltageSource { load_ohm: 8.0 };

    let woofer_drv = SpeakerDriverLoad::new(
        6.2,
        1.2e-3,
        Some(DriverResonance::from_thiele_small(6.2, 38.0, 4.2, 0.38)?),
    )?;
    let (wz_r, wz_c) = woofer_drv
        .recommended_zobel()
        .ok_or("Tieftöner benötigt Induktivität Le > 0 für Zobel")?;
    let mut woofer = LcFilter::design(
        FilterFamily::LinkwitzRiley,
        4,
        FilterBand::Lowpass { cutoff_hz: 450.0 },
        term,
        LcTopology::TSeriesFirst,
    )?
    .with_inductor_losses(0.35, Some(40.0))?
    .with_capacitor_losses(0.03, 0.001)?
    .with_load(LoadModel::SpeakerDriver(woofer_drv));
    woofer.append_zobel(wz_r, wz_c)?;

    let mid_drv = SpeakerDriverLoad::new(
        6.8,
        0.35e-3,
        Some(DriverResonance::from_thiele_small(6.8, 110.0, 3.6, 0.48)?),
    )?;
    let (mz_r, mz_c) = mid_drv
        .recommended_zobel()
        .ok_or("Mitteltöner benötigt Induktivität Le > 0 für Zobel")?;
    let mut mid = design_midrange_bandpass_lc(
        FilterFamily::LinkwitzRiley,
        4,
        450.0,
        3_500.0,
        8.0,
        MidrangeBandpassKind::CascadedHighLow,
    )?
    .with_inductor_losses(0.22, Some(45.0))?
    .with_capacitor_losses(0.02, 0.0008)?
    .with_load(LoadModel::SpeakerDriver(mid_drv));
    mid.append_lpad(3.0, 8.0)?;
    mid.append_zobel(mz_r, mz_c)?;

    let tweeter_drv = SpeakerDriverLoad::new(
        6.4,
        0.05e-3,
        Some(DriverResonance::from_thiele_small(6.4, 900.0, 2.8, 0.72)?),
    )?;
    let mut tweeter = LcFilter::design(
        FilterFamily::LinkwitzRiley,
        4,
        FilterBand::Highpass { cutoff_hz: 3_500.0 },
        term,
        LcTopology::TSeriesFirst,
    )?
    .with_inductor_losses(0.15, Some(55.0))?
    .with_capacitor_losses(0.015, 0.0005)?
    .with_load(LoadModel::SpeakerDriver(tweeter_drv));
    tweeter.append_lpad(4.5, 8.0)?;

    Ok(MultiWayCrossover::three_way(
        20.0,
        0.08,
        CrossoverWay::normal("Woofer", woofer),
        CrossoverWay::normal("Midrange", mid),
        CrossoverWay::normal("Tweeter", tweeter),
    )?)
}

fn pick_component_label<F>(
    stages: &[filter_design_lsp::LadderStage],
    mut pred: F,
) -> Result<String, Box<dyn Error>>
where
    F: FnMut(&filter_design_lsp::PassiveComponent) -> bool,
{
    let mut found = None;
    for stage in stages {
        stage.branch.for_each_component(&mut |comp| {
            if found.is_none() && pred(comp) {
                found = Some(comp.label().to_owned());
            }
        });
    }
    found.ok_or_else(|| "Passendes Bauteil-Label im Zweig nicht gefunden".into())
}

#[cfg(feature = "fitting")]
fn find_z_min(
    xo: &MultiWayCrossover,
    _sweep: &filter_design_lsp::CrossoverSweepResult,
) -> Result<(f64, f64), Box<dyn Error>> {
    let ext = filter_design_lsp::min_total_impedance(xo, 20.0, 20_000.0, 240)?;
    Ok((ext.freq_hz, ext.value))
}

#[cfg(not(feature = "fitting"))]
fn find_z_min(
    _xo: &MultiWayCrossover,
    sweep: &filter_design_lsp::CrossoverSweepResult,
) -> Result<(f64, f64), Box<dyn Error>> {
    Ok(sweep.min_impedance_point().unwrap_or((20.0, 0.0)))
}

#[cfg(feature = "fitting")]
fn find_comp_i_max(
    xo: &MultiWayCrossover,
    way_idx: usize,
    label: &str,
    _freqs: &[f64],
    _curve: &[f64],
) -> Result<(f64, f64), Box<dyn Error>> {
    let ext = filter_design_lsp::max_component_current(xo, way_idx, label, 20.0, 20_000.0, 180)?;
    Ok((ext.freq_hz, ext.value))
}

#[cfg(not(feature = "fitting"))]
fn find_comp_i_max(
    _xo: &MultiWayCrossover,
    _way_idx: usize,
    _label: &str,
    freqs: &[f64],
    curve: &[f64],
) -> Result<(f64, f64), Box<dyn Error>> {
    Ok(freqs
        .iter()
        .copied()
        .zip(curve.iter().copied())
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap_or((20.0, 0.0)))
}

#[cfg(feature = "fitting")]
fn find_comp_p_max(
    xo: &MultiWayCrossover,
    way_idx: usize,
    label: &str,
    _loss_curve: &[f64],
) -> Result<f64, Box<dyn Error>> {
    let ext = filter_design_lsp::max_component_loss(xo, way_idx, label, 20.0, 20_000.0, 180)?;
    Ok(ext.value)
}

#[cfg(not(feature = "fitting"))]
fn find_comp_p_max(
    _xo: &MultiWayCrossover,
    _way_idx: usize,
    _label: &str,
    loss_curve: &[f64],
) -> Result<f64, Box<dyn Error>> {
    Ok(loss_curve.iter().copied().fold(0.0_f64, f64::max))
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
