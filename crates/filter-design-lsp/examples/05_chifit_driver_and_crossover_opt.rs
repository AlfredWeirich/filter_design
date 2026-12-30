//! End-to-End-Workflow mit `chifit`:
//! 1. 5-Parameter-Impedanzidentifikation (Re/Im) eines Lautsprecher-Treibers mit 1σ-Fehlern
//! 2. 2-Parameter-Zobel-Tuning (Nyquist-Ortskurve vorher vs. nachher)
//! 3. Nachoptimierung einer realen verlustbehafteten 3-Wege-Weiche (16 freie L/C-Bauteile ab
//!    E12-Startwerten mit `chifit` unter Einhaltung der Impedanz-Untergrenze nachgetunt)
//!
//! Aufruf (benötigt Standard-Feature `fitting`):
//! - Interaktives Fenster: `cargo run -p filter-design-lsp --example 05_chifit_driver_and_crossover_opt`
//! - Browser-Export:       `cargo run -p filter-design-lsp --example 05_chifit_driver_and_crossover_opt -- --browser`
//! - HTML-Datei speichern: `cargo run -p filter-design-lsp --example 05_chifit_driver_and_crossover_opt -- --save-html out.html`
//! - SVG-Schaltplan (opt): `cargo run -p filter-design-lsp --example 05_chifit_driver_and_crossover_opt -- --save-svg out.svg`

use core::f64::consts::TAU;
use std::error::Error;

use cartesius::{
    ChartTheme, GridItem, LegendPosition, MultiChart, PointData, RawImage, Series, SeriesStyle,
    SingleChart, TickFormat, run_static,
};
use filter_design_lsp::{
    CrossoverOptConfig, CrossoverWay, DriverFitConfig, DriverResonance, ESeries, FilterBand,
    FilterFamily, ImpedanceMeasurement, LcFilter, LcTopology, LoadModel, MidrangeBandpassKind,
    MultiWayCrossover, ParamSelector, SpeakerDriverLoad, TerminationSpec,
    design_midrange_bandpass_lc, fit_driver_impedance, free_params,
    guess_driver_from_measurement, log_freq_grid, min_total_impedance, optimize_crossover,
    sum_response_ripple, tune_zobel,
};
use num_complex::Complex64;

const TITLE: &str = "Filterdesign – chifit Treiber-Identifikation & 3-Wege-Weichen-Optimierung";

/// Deterministischer Zufallsgenerator (LCG + Box-Muller) für reproduzierbare Messdaten.
struct Lcg(u64);

impl Lcg {
    fn uniform(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        let u1 = self.uniform();
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (TAU * u2).cos()
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    // --- Teil A: Synthetische Treiber-Impedanzmessung & 5-Parameter-chifit ---
    let true_res = DriverResonance::from_thiele_small(6.2, 38.0, 4.2, 0.38)?;
    let true_driver = SpeakerDriverLoad::new(6.2, 1.2e-3, Some(true_res))?;
    let meas_freqs = log_freq_grid(10.0, 20_000.0, 80)?;
    let mut rng = Lcg(20_261_226);

    let measurements: Vec<ImpedanceMeasurement> = meas_freqs
        .iter()
        .map(|&f| {
            let z = true_driver.impedance(TAU * f);
            let sigma = 0.015 * z.norm();
            ImpedanceMeasurement {
                freq_hz: f,
                z: Complex64::new(z.re + rng.normal() * sigma, z.im + rng.normal() * sigma),
            }
        })
        .collect();

    let guess = guess_driver_from_measurement(&measurements)?;
    let fit = fit_driver_impedance(&measurements, &guess, DriverFitConfig::default())?;
    let p = fit.params();
    let truth = [
        true_driver.re_ohm,
        true_driver.le_henry,
        true_res.r_es_ohm,
        true_res.l_ces_henry,
        true_res.c_mes_farad,
    ];

    println!("=== Teil A: 5-Parameter-Treiberfit (1,5 % Messrauschen, χ²_ν = {:.3}, dof = {}) ===", fit.reduced_chi_squared, fit.dof);
    for (name, scale, unit, idx) in [
        ("R_e  ", 1.0, "Ω", 0usize),
        ("L_e  ", 1e3, "mH", 1),
        ("R_es ", 1.0, "Ω", 2),
        ("L_ces", 1e3, "mH", 3),
        ("C_mes", 1e6, "µF", 4),
    ] {
        println!(
            "  {name}: {:8.3} ± {:6.3} {unit:<2}  (Wahr: {:8.3} {unit})",
            p[idx] * scale,
            fit.std_errors[idx] * scale,
            truth[idx] * scale
        );
    }
    if let Some(fs_fit) = fit.resonance_frequency_hz() {
        println!("  f_s  : {fs_fit:8.2} Hz  (Wahr: 38.00 Hz)");
    }

    // 2-Parameter-Zobel-Tuning gegen Schwingspuleninduktivität (ohne Resonanzschleife bei HF).
    let drv_no_res = SpeakerDriverLoad::new(fit.driver.re_ohm, fit.driver.le_henry, None)?;
    let zobel = tune_zobel(&drv_no_res, 500.0, 20_000.0, 60, None)?;
    println!(
        "\nZobel-Tuning (HF): R_z = {:.3} Ω, C_z = {:.2} µF | max. Abw. {:.1} % -> {:.2} %",
        zobel.r_ohm,
        zobel.c_farad * 1e6,
        100.0 * zobel.max_rel_dev_before,
        100.0 * zobel.max_rel_dev_after
    );

    // Kachel 1: Bode |Z(f)| ± 1σ & Phase.
    let fit_freqs = log_freq_grid(10.0, 20_000.0, 240)?;
    let meas_mag_pts = measurements.iter().map(|m| {
        let z_mag = m.z.norm();
        PointData::new(m.freq_hz as f32, z_mag as f32).with_y_err((0.015 * z_mag) as f32)
    });
    let meas_phase_pts = measurements
        .iter()
        .map(|m| PointData::new(m.freq_hz as f32, m.z.arg().to_degrees() as f32));
    let fit_mag_pts = fit_freqs
        .iter()
        .map(|&f| PointData::new(f as f32, fit.driver.impedance(TAU * f).norm() as f32));
    let fit_phase_pts = fit_freqs.iter().map(|&f| {
        PointData::new(
            f as f32,
            fit.driver.impedance(TAU * f).arg().to_degrees() as f32,
        )
    });

    let c_bode = SingleChart::new("1. Treiber-Impedanzfit (Bode |Z| ± 1σ & Phase)")
        .series(vec![
            Series::new(
                "Messung |Z| (±1σ)",
                SeriesStyle::Scatter {
                    radius: 2,
                    filled: true,
                    color: Some([176, 190, 197]),
                },
            )
            .with_points(meas_mag_pts),
            Series::new(
                "chifit-Modell |Z|",
                SeriesStyle::Line {
                    width: 2,
                    color: Some([66, 165, 245]),
                },
            )
            .with_points(fit_mag_pts),
            Series::new(
                "Messung ∠Z (rechts)",
                SeriesStyle::Scatter {
                    radius: 2,
                    filled: true,
                    color: Some([255, 167, 38]),
                },
            )
            .on_secondary_y_axis()
            .with_points(meas_phase_pts),
            Series::new(
                "Modell ∠Z (rechts)",
                SeriesStyle::Line {
                    width: 1,
                    color: Some([239, 83, 80]),
                },
            )
            .on_secondary_y_axis()
            .with_points(fit_phase_pts),
        ])
        .log_scale(true, false)
        .try_with_x_range(10.0, 20_000.0)?
        .x_label("Frequenz")
        .y_label("|Z(f)|")
        .y2_label("Phase")
        .with_x_tick_format(TickFormat::si(0, "Hz"))
        .with_y_tick_format(TickFormat::unit_fixed(0, " Ω"))
        .with_y2_tick_format(TickFormat::unit_fixed(0, "°"))
        .with_legend_position(LegendPosition::UpperRight);

    // Kachel 2: Nyquist-Ortskurve (Re(Z) vs. -Im(Z)).
    let nyq_meas = measurements
        .iter()
        .map(|m| PointData::new(m.z.re as f32, (-m.z.im) as f32));
    let nyq_free = fit_freqs.iter().map(|&f| {
        let z = fit.driver.impedance(TAU * f);
        PointData::new(z.re as f32, (-z.im) as f32)
    });
    let nyq_zobel = fit_freqs.iter().map(|&f| {
        let w = TAU * f;
        let zd = fit.driver.impedance(w);
        let zz = Complex64::new(zobel.r_ohm, -1.0 / (w * zobel.c_farad));
        let zt = (zd * zz) / (zd + zz);
        PointData::new(zt.re as f32, (-zt.im) as f32)
    });

    let c_nyquist = SingleChart::new("2. Nyquist-Ortskurve (frei vs. Zobel-kompensiert)")
        .series(vec![
            Series::new(
                "Messung Z(ω)",
                SeriesStyle::Scatter {
                    radius: 2,
                    filled: true,
                    color: Some([176, 190, 197]),
                },
            )
            .with_points(nyq_meas),
            Series::new(
                "Freier Treiber (Fit)",
                SeriesStyle::Line {
                    width: 2,
                    color: Some([66, 165, 245]),
                },
            )
            .with_points(nyq_free),
            Series::new(
                "Mit Zobel-Glied (chifit)",
                SeriesStyle::Line {
                    width: 2,
                    color: Some([102, 187, 106]),
                },
            )
            .with_points(nyq_zobel),
        ])
        .x_label("Re(Z)")
        .y_label("-Im(Z)")
        .with_x_tick_format(TickFormat::unit_fixed(0, " Ω"))
        .with_y_tick_format(TickFormat::unit_fixed(0, " Ω"))
        .with_legend_position(LegendPosition::LowerRight);

    // --- Teil B: 3-Wege-Weiche aus E12-Startwerten per chifit nachoptimieren ---
    let xo_before = build_e12_three_way(&fit.driver)?;
    // Alle 16 Weichen-Spulen und -Kondensatoren freigeben (Zobel-Glieder bleiben fest an der Last).
    let params_lc: Vec<_> = free_params(&xo_before, ParamSelector::REACTIVE)
        .into_iter()
        .filter(|p| !p.label.starts_with("Zobel"))
        .collect();

    let mut cfg = CrossoverOptConfig::new(log_freq_grid(150.0, 8_000.0, 36)?);
    cfg.sum_sigma_db = 0.05;
    cfg.z_min_ohm = Some(3.0);
    cfg.z_sigma_ohm = 0.005;
    cfg.z_freqs_hz = log_freq_grid(20.0, 20_000.0, 80)?;
    cfg.patience = 100;

    let opt = optimize_crossover(&xo_before, &params_lc, &cfg)?;
    let xo_after = &opt.crossover;

    let rip_before = sum_response_ripple(&xo_before, 150.0, 8_000.0, 140)?;
    let rip_after = sum_response_ripple(xo_after, 150.0, 8_000.0, 140)?;
    let zmin_before = min_total_impedance(&xo_before, 20.0, 20_000.0, 200)?;
    let zmin_after = min_total_impedance(xo_after, 20.0, 20_000.0, 200)?;

    println!(
        "\n=== Teil B: 3-Wege-Optimierung ({} freie L/C-Bauteile ab E12-Startwerten; evals = {}) ===",
        params_lc.len(),
        opt.evaluations
    );
    println!(
        "  Summenwelligkeit (150 Hz..8 kHz): {:.3} dB -> {:.3} dB",
        rip_before.ripple_db, rip_after.ripple_db
    );
    println!(
        "  Impedanzminimum (20 Hz..20 kHz):  {:.2} Ω @ {:.0} Hz -> {:.2} Ω @ {:.0} Hz",
        zmin_before.value, zmin_before.freq_hz, zmin_after.value, zmin_after.freq_hz
    );
    for (i, prm) in opt.params.iter().enumerate() {
        let (scale, unit) = match prm.kind {
            filter_design_lsp::ComponentKind::Inductor => (1e3, "mH"),
            filter_design_lsp::ComponentKind::Capacitor => (1e6, "µF"),
            filter_design_lsp::ComponentKind::Resistor => (1.0, "Ω"),
        };
        let sens = opt
            .rel_std_errors
            .as_ref()
            .and_then(|v| v.get(i))
            .copied()
            .unwrap_or(f64::NAN);
        println!(
            "  Way {} {:<10}: {:7.2} {unit:<2} -> {:7.2} {unit:<2}  (rel. 1σ = {:.3})",
            prm.way,
            prm.label,
            opt.initial_values[i] * scale,
            opt.final_values[i] * scale,
            sens
        );
    }

    let opt_freqs = log_freq_grid(50.0, 16_000.0, 260)?;
    let sw_before = xo_before.simulate_sweep(&opt_freqs)?;
    let sw_after = xo_after.simulate_sweep(&opt_freqs)?;

    let c_sum = SingleChart::new("3. 3-Wege-Summe: E12-Lehrbuch vs. chifit-Optimiert")
        .series(vec![
            Series::new(
                "0 dB Ziel",
                SeriesStyle::Line {
                    width: 1,
                    color: Some([120, 144, 156]),
                },
            )
            .with_points([PointData::new(50.0, 0.0), PointData::new(16_000.0, 0.0)]),
            Series::new(
                "Vorher (E12-Startwerte)",
                SeriesStyle::Line {
                    width: 2,
                    color: Some([239, 83, 80]),
                },
            )
            .with_points(
                opt_freqs
                    .iter()
                    .zip(sw_before.sum_gain_db())
                    .map(|(&f, db)| PointData::new(f as f32, db.clamp(-25.0, 10.0) as f32)),
            ),
            Series::new(
                "Nachher (chifit-opt.)",
                SeriesStyle::Line {
                    width: 2,
                    color: Some([102, 187, 106]),
                },
            )
            .with_points(
                opt_freqs
                    .iter()
                    .zip(sw_after.sum_gain_db())
                    .map(|(&f, db)| PointData::new(f as f32, db.clamp(-25.0, 10.0) as f32)),
            ),
            Series::new(
                "Mitteltöner (opt.)",
                SeriesStyle::Line {
                    width: 1,
                    color: Some([66, 165, 245]),
                },
            )
            .with_points(
                opt_freqs
                    .iter()
                    .zip(sw_after.way_gain_db(1)?)
                    .map(|(&f, db)| PointData::new(f as f32, db.clamp(-25.0, 10.0) as f32)),
            ),
        ])
        .log_scale(true, false)
        .try_with_x_range(50.0, 16_000.0)?
        .try_with_y_range(-18.0, 6.0)?
        .x_label("Frequenz")
        .y_label("Pegel")
        .with_x_tick_format(TickFormat::si(0, "Hz"))
        .with_y_tick_format(TickFormat::unit_fixed(0, " dB"))
        .with_legend_position(LegendPosition::LowerRight)
        .with_linked_x_group("opt_f");

    let c_imp = SingleChart::new("4. Gesamtimpedanz Vorher vs. Nachher & 3,0-Ω-Grenze")
        .series(vec![
            Series::new(
                "Grenze 3,0 Ω",
                SeriesStyle::Line {
                    width: 1,
                    color: Some([255, 167, 38]),
                },
            )
            .with_points([PointData::new(50.0, 3.0), PointData::new(16_000.0, 3.0)]),
            Series::new(
                "Vorher |Z_in|",
                SeriesStyle::Line {
                    width: 2,
                    color: Some([239, 83, 80]),
                },
            )
            .with_points(
                opt_freqs
                    .iter()
                    .zip(sw_before.total_impedance_mag_ohm())
                    .map(|(&f, z)| PointData::new(f as f32, z as f32)),
            ),
            Series::new(
                "Nachher |Z_in|",
                SeriesStyle::Line {
                    width: 2,
                    color: Some([102, 187, 106]),
                },
            )
            .with_points(
                opt_freqs
                    .iter()
                    .zip(sw_after.total_impedance_mag_ohm())
                    .map(|(&f, z)| PointData::new(f as f32, z as f32)),
            ),
        ])
        .log_scale(true, false)
        .try_with_x_range(50.0, 16_000.0)?
        .x_label("Frequenz")
        .y_label("|Z_in,total|")
        .with_x_tick_format(TickFormat::si(0, "Hz"))
        .with_y_tick_format(TickFormat::unit_fixed(1, " Ω"))
        .with_legend_position(LegendPosition::UpperRight)
        .with_linked_x_group("opt_f");

    let c_schem_before = RawImage::try_new(
        "5. Schaltbild VORHER (E12-Startwerte)",
        1360,
        880,
        xo_before.render_schematic_rgb(1360, 880, true)?,
    )?;
    let c_schem_after = RawImage::try_new(
        "6. Schaltbild NACHHER (chifit-optimiert)",
        1360,
        880,
        xo_after.render_schematic_rgb(1360, 880, true)?,
    )?;

    let grid = MultiChart::new(vec![
        GridItem::from(c_bode),
        GridItem::from(c_nyquist),
        GridItem::from(c_sum),
        GridItem::from(c_imp),
        GridItem::from(c_schem_before),
        GridItem::from(c_schem_after),
    ])
    .with_columns(3)
    .with_theme(ChartTheme::dark());

    let svg = xo_after.to_svg_schematic(true);
    dispatch_output(TITLE, grid, Some(&svg))
}

fn build_e12_three_way(woofer_drv: &SpeakerDriverLoad) -> Result<MultiWayCrossover, Box<dyn Error>> {
    let term = TerminationSpec::VoltageSource { load_ohm: 8.0 };

    let (wz_r, wz_c) = woofer_drv
        .recommended_zobel()
        .ok_or("Tieftöner benötigt Le > 0")?;
    let mut woofer = LcFilter::design(
        FilterFamily::LinkwitzRiley,
        4,
        FilterBand::Lowpass { cutoff_hz: 450.0 },
        term,
        LcTopology::TSeriesFirst,
    )?
    .quantized(ESeries::E12)?
    .with_inductor_losses(0.35, Some(40.0))?
    .with_capacitor_losses(0.03, 0.001)?
    .with_load(LoadModel::SpeakerDriver(*woofer_drv));
    woofer.append_zobel(wz_r, wz_c)?;

    let mid_drv = SpeakerDriverLoad::new(
        6.8,
        0.35e-3,
        Some(DriverResonance::from_thiele_small(6.8, 110.0, 3.6, 0.48)?),
    )?;
    let (mz_r, mz_c) = mid_drv
        .recommended_zobel()
        .ok_or("Mitteltöner benötigt Le > 0")?;
    let mut mid = design_midrange_bandpass_lc(
        FilterFamily::LinkwitzRiley,
        4,
        450.0,
        3_500.0,
        8.0,
        MidrangeBandpassKind::CascadedHighLow,
    )?
    .quantized(ESeries::E12)?
    .with_inductor_losses(0.22, Some(45.0))?
    .with_capacitor_losses(0.02, 0.0008)?
    .with_load(LoadModel::SpeakerDriver(mid_drv));
    mid.append_zobel(mz_r, mz_c)?;

    let tweeter_drv = SpeakerDriverLoad::new(
        6.4,
        0.05e-3,
        Some(DriverResonance::from_thiele_small(6.4, 900.0, 2.8, 0.72)?),
    )?;
    let tweeter = LcFilter::design(
        FilterFamily::LinkwitzRiley,
        4,
        FilterBand::Highpass { cutoff_hz: 3_500.0 },
        term,
        LcTopology::TSeriesFirst,
    )?
    .quantized(ESeries::E12)?
    .with_inductor_losses(0.15, Some(55.0))?
    .with_capacitor_losses(0.015, 0.0005)?
    .with_load(LoadModel::SpeakerDriver(tweeter_drv));

    Ok(MultiWayCrossover::three_way(
        20.0,
        0.08,
        CrossoverWay::normal("Woofer", woofer),
        CrossoverWay::normal("Midrange", mid),
        CrossoverWay::normal("Tweeter", tweeter),
    )?)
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
