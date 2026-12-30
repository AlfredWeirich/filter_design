//! Reale 3-Wege-Butterworth-Lautsprecherweiche **3. Ordnung** (N = 3, 18 dB/Okt., T-Topologie)
//! bei fc1 = 500 Hz und fc2 = 3,2 kHz an einer 20-V_rms-Endstufe (50 W @ 8 Ω).
//!
//! Besondere Merkmale ungerader 3.-Ordnung-Weichen (Butterworth, 18 dB/Okt.):
//! - T-Struktur mit eingangs- **und** treiberseitigem Längsbauteil (`S1_L – S2_C – S3_L` bzw.
//!   `S1_C – S2_L – S3_C`).
//! - **Mitteltöner verpolt (`Polarity::Inverted`) als Standard:**
//!   - In einer 2-Wege-BW3-Weiche kürzt sich durch die Verpolung der quadratische Faktor
//!     $1 + s + s^2$ heraus: $H_{\text{LP3}} - H_{\text{HP3}} = (1 - s)/(1 + s)$ ergibt einen
//!     **Allpass 1. Ordnung** (180° Gesamtphasendrehung statt 360° beim Allpass 2. Ordnung
//!     $(s^2 - s + 1)/(s^2 + s + 1)$).
//!   - In der 3-Wege-Weiche verhindert die Verpolung des Bandpasses, dass die zusätzliche
//!     Phasendrehung der jeweils anderen Trennseite $|\Delta\varphi|$ über 90° in die destruktive
//!     Auslöschung schiebt.
//!
//! Aufruf:
//! - Interaktives Fenster: `cargo run -p filter-design-lsp --example 03_third_order_crossover`
//! - Browser-Export:       `cargo run -p filter-design-lsp --example 03_third_order_crossover -- --browser`
//! - HTML-Datei speichern: `cargo run -p filter-design-lsp --example 03_third_order_crossover -- --save-html out.html`
//! - SVG-Schaltplan:       `cargo run -p filter-design-lsp --example 03_third_order_crossover -- --save-svg out.svg`

use std::error::Error;

use cartesius::{
    ChartTheme, GridItem, LegendPosition, MultiChart, PointData, RawImage, Series, SeriesStyle,
    SingleChart, TickFormat, run_static,
};
use filter_design_lsp::{
    CrossoverSweepResult, CrossoverWay, DriverResonance, ESeries, FilterBand, FilterFamily,
    LcFilter, LcTopology, LoadModel, MidrangeBandpassKind, MultiWayCrossover, SpeakerDriverLoad,
    TerminationSpec, design_midrange_bandpass_lc, log_freq_grid, unwrap_phase_deg,
};

const TITLE: &str = "3-Wege-Butterworth-Weiche 3. Ordnung (18 dB/Okt., T-Topologie) @ 20 V_rms";

fn main() -> Result<(), Box<dyn Error>> {
    let (xo_normal, xo_inverted) = build_third_order_pair()?;
    println!("{}", xo_inverted.to_ascii_schematic());

    // Analytische 2-Wege-Butterworth-3-Referenz (rein ohmsch) zur 90°-Quadraturprüfung.
    print_ideal_bw3_quadrature_check()?;

    let freqs = log_freq_grid(20.0, 20_000.0, 320)?;
    let sweep_norm = xo_normal.simulate_sweep(&freqs)?;
    let sweep_inv = xo_inverted.simulate_sweep(&freqs)?;

    // Kachel 1: Automatisch generiertes Schaltbild (T-Glieder S1 - S2 - S3, Mitteltöner verpolt).
    let c_schematic = RawImage::try_new(
        "1. Schaltbild: 3-Wege-Weiche 3. Ordnung (18 dB/Okt., Mid verpolt)",
        1360,
        880,
        xo_inverted.render_schematic_rgb(1360, 880, true)?,
    )?;

    // Kachel 2: Zweigpegel & Summenvergleich (Mid verpolt [Standard] vs. unverpolt).
    let wf_db = sweep_inv.way_gain_db(0)?;
    let mid_db = sweep_inv.way_gain_db(1)?;
    let tw_db = sweep_inv.way_gain_db(2)?;
    let sum_norm_db = sweep_norm.sum_gain_db();
    let sum_inv_db = sweep_inv.sum_gain_db();

    let (norm_min, norm_max) = min_max_in_band(&freqs, &sum_norm_db, 100.0, 12_000.0);
    let (inv_min, inv_max) = min_max_in_band(&freqs, &sum_inv_db, 100.0, 12_000.0);
    println!("=== Summenvergleich (100 Hz .. 12 kHz) ===");
    println!(
        "  Midrange Verpolt (Standard) : min = {inv_min:+.2} dB, max = {inv_max:+.2} dB (Welligkeit {:.2} dB)",
        inv_max - inv_min
    );
    println!(
        "  Midrange Normal  (Referenz) : min = {norm_min:+.2} dB, max = {norm_max:+.2} dB (Welligkeit {:.2} dB)\n",
        norm_max - norm_min
    );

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

    let c_levels = SingleChart::new("2. Zweigpegel & Summe (Mid verpolt [Standard] vs. unverpolt)")
        .series(vec![
            to_db_series("Tieftöner (LP3)", &wf_db, [66, 165, 245], 2),
            to_db_series("Mitteltöner (BP3, -2,5 dB)", &mid_db, [102, 187, 106], 2),
            to_db_series("Hochtöner (HP3, -4,0 dB)", &tw_db, [255, 167, 38], 2),
            to_db_series("Summe (Mid verpolt)", &sum_inv_db, [236, 239, 241], 2),
            to_db_series("Summe (Mid unverpolt)", &sum_norm_db, [239, 83, 80], 2),
        ])
        .log_scale(true, false)
        .try_with_x_range(20.0, 20_000.0)?
        .try_with_y_range(-45.0, 6.0)?
        .x_label("Frequenz")
        .y_label("Pegel")
        .with_x_tick_format(TickFormat::si(0, "Hz"))
        .with_y_tick_format(TickFormat::unit_fixed(0, " dB"))
        .with_legend_position(LegendPosition::LowerLeft)
        .with_linked_x_group("xo3_audio");

    // Kachel 3: Entfaltete effektive Zweigphasen & Quadratur (Mid verpolt).
    let mut ph_wf = way_phase_deg(&xo_inverted, &sweep_inv, 0);
    let mut ph_mid = way_phase_deg(&xo_inverted, &sweep_inv, 1);
    let mut ph_tw = way_phase_deg(&xo_inverted, &sweep_inv, 2);
    unwrap_phase_deg(&mut ph_wf);
    unwrap_phase_deg(&mut ph_mid);
    unwrap_phase_deg(&mut ph_tw);

    let diff_wm: Vec<f64> = ph_wf
        .iter()
        .zip(&ph_mid)
        .map(|(a, b)| wrap_abs_deg(a - b))
        .collect();
    let diff_mt: Vec<f64> = ph_mid
        .iter()
        .zip(&ph_tw)
        .map(|(a, b)| wrap_abs_deg(a - b))
        .collect();

    let to_deg_series = |name: &str, data: &[f64], color: [u8; 3], width: u32| {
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
                .map(|(&f, &deg)| PointData::new(f as f32, deg as f32)),
        )
    };

    let c_phase = SingleChart::new("3. Effektiver Phasengang & Quadratur (Mid verpolt)")
        .series(vec![
            to_deg_series("∠Woofer", &ph_wf, [66, 165, 245], 2),
            to_deg_series("∠Midrange (INV)", &ph_mid, [102, 187, 106], 2),
            to_deg_series("∠Tweeter", &ph_tw, [255, 167, 38], 2),
            to_deg_series("|Δφ| Woofer–Mid", &diff_wm, [38, 198, 218], 1),
            to_deg_series("|Δφ| Mid–Tweeter", &diff_mt, [171, 71, 188], 1),
            Series::new(
                "90°-Referenz",
                SeriesStyle::Line {
                    width: 1,
                    color: Some([148, 163, 184]),
                },
            )
            .with_points([PointData::new(20.0, 90.0), PointData::new(20_000.0, 90.0)]),
        ])
        .log_scale(true, false)
        .try_with_x_range(20.0, 20_000.0)?
        .x_label("Frequenz")
        .y_label("Phase")
        .with_x_tick_format(TickFormat::si(0, "Hz"))
        .with_y_tick_format(TickFormat::unit_fixed(0, "°"))
        .with_legend_position(LegendPosition::LowerLeft)
        .with_linked_x_group("xo3_audio");

    // Kachel 4: Verstärker- & Zweigströme (Dual-Y).
    let i_amp = sweep_norm.amp_current_rms_amp();
    let i_amp_phase = sweep_norm.amp_current_phase_deg();
    let i_wf = sweep_norm.way_current_rms_amp(0)?;
    let i_mid = sweep_norm.way_current_rms_amp(1)?;
    let i_tw = sweep_norm.way_current_rms_amp(2)?;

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

    let c_currents = SingleChart::new("4. Verstärker- & Zweigströme @ 20 V_rms")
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
        .with_linked_x_group("xo3_audio");

    // Kachel 5: T-Glied-Bauteilströme (Eingang S1 vs. Shunt S2 vs. Ausgang S3).
    let tracked: &[(usize, &str, &str, [u8; 3])] = &[
        (0, "S1_L", "Woofer S1_L (Eing.)", [66, 165, 245]),
        (0, "S2_C", "Woofer S2_C (Shunt)", [38, 198, 218]),
        (0, "S3_L", "Woofer S3_L (Ausg.)", [102, 187, 106]),
        (2, "S1_C", "Tweeter S1_C (Eing.)", [255, 167, 38]),
        (2, "S2_L", "Tweeter S2_L (Shunt)", [239, 83, 80]),
        (2, "S3_C", "Tweeter S3_C (Ausg.)", [171, 71, 188]),
    ];

    println!("=== T-Glied-Dimensionierung (3. Ordnung @ {:.1} V_rms) ===", xo_normal.amp_voltage_rms);
    println!(
        "{:<22} {:<8} {:>10} {:>12} {:>11}",
        "Bauteil", "Label", "I_max,rms", "bei f", "P_loss,max"
    );

    let mut comp_series = Vec::new();
    let mut peak_markers = Vec::new();
    for &(way_idx, lbl, display, color) in tracked {
        let curve = sweep_norm.component_current_rms_amp(way_idx, lbl)?;
        let loss_curve = sweep_norm.component_power_loss_watts(way_idx, lbl)?;
        let (f_i, i_max) = find_comp_i_max(&xo_normal, way_idx, lbl, &freqs, &curve)?;
        let p_max = find_comp_p_max(&xo_normal, way_idx, lbl, &loss_curve)?;
        println!(
            "{display:<22} {lbl:<8} {:>8.3} A {:>9.1} Hz {:>9.2} W",
            i_max, f_i, p_max
        );
        comp_series.push(to_amp_series(display, &curve, color, 2));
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

    let c_components = SingleChart::new("5. T-Glied-Bauteilströme (Eingang S1 vs. Shunt S2 vs. Ausgang S3)")
        .series(comp_series)
        .log_scale(true, false)
        .try_with_x_range(20.0, 20_000.0)?
        .x_label("Frequenz")
        .y_label("Bauteilstrom")
        .with_x_tick_format(TickFormat::si(0, "Hz"))
        .with_y_tick_format(TickFormat::si(2, "A"))
        .with_legend_position(LegendPosition::UpperRight)
        .with_linked_x_group("xo3_audio");

    // Kachel 6: Gesamtimpedanz |Z_in| & Thermische Verlustleistung (Dual-Y).
    let z_mag = sweep_norm.total_impedance_mag_ohm();
    let p_loss = sweep_norm.crossover_loss_watts();
    let p_drivers = sweep_norm.drivers_power_watts();
    let (f_zmin, z_min) = find_z_min(&xo_normal, &sweep_norm)?;
    let (f_imax, i_amp_max) = sweep_norm.max_amp_current_point().unwrap_or((100.0, 0.0));
    println!(
        "\nGesamtimpedanz-Minimum: {z_min:.2} Ω @ {f_zmin:.1} Hz | Max. Verstärkerstrom: {i_amp_max:.2} A_rms @ {f_imax:.1} Hz"
    );

    let c_z_loss = SingleChart::new("6. Gesamtimpedanz |Z_in| & Thermische Verlustleistung")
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
        .with_linked_x_group("xo3_audio");

    let grid = MultiChart::new(vec![
        GridItem::from(c_schematic),
        GridItem::from(c_levels),
        GridItem::from(c_phase),
        GridItem::from(c_currents),
        GridItem::from(c_components),
        GridItem::from(c_z_loss),
    ])
    .with_columns(3)
    .with_theme(ChartTheme::dark());

    let svg = xo_inverted.to_svg_schematic(true);
    dispatch_output(TITLE, grid, Some(&svg))
}

fn build_third_order_pair() -> Result<(MultiWayCrossover, MultiWayCrossover), Box<dyn Error>> {
    let term = TerminationSpec::VoltageSource { load_ohm: 8.0 };

    let woofer_drv = SpeakerDriverLoad::new(
        6.4,
        1.0e-3,
        Some(DriverResonance::from_thiele_small(6.4, 36.0, 4.0, 0.36)?),
    )?;
    let (wz_r, wz_c) = woofer_drv
        .recommended_zobel()
        .ok_or("Tieftöner benötigt Le > 0 für Zobel")?;
    let mut woofer = LcFilter::design(
        FilterFamily::Butterworth,
        3,
        FilterBand::Lowpass { cutoff_hz: 500.0 },
        term,
        LcTopology::TSeriesFirst,
    )?
    .quantized(ESeries::E24)?
    .with_inductor_losses(0.30, Some(45.0))?
    .with_capacitor_losses(0.025, 0.001)?
    .with_load(LoadModel::SpeakerDriver(woofer_drv));
    woofer.append_zobel(wz_r, wz_c)?;

    let mid_drv = SpeakerDriverLoad::new(
        6.6,
        0.30e-3,
        Some(DriverResonance::from_thiele_small(6.6, 105.0, 3.5, 0.45)?),
    )?;
    let (mz_r, mz_c) = mid_drv
        .recommended_zobel()
        .ok_or("Mitteltöner benötigt Le > 0 für Zobel")?;
    let mut mid = design_midrange_bandpass_lc(
        FilterFamily::Butterworth,
        3,
        500.0,
        3_200.0,
        8.0,
        MidrangeBandpassKind::CascadedHighLow,
    )?
    .quantized(ESeries::E24)?
    .with_inductor_losses(0.20, Some(50.0))?
    .with_capacitor_losses(0.02, 0.0008)?
    .with_load(LoadModel::SpeakerDriver(mid_drv));
    mid.append_lpad(2.5, 8.0)?;
    mid.append_zobel(mz_r, mz_c)?;

    let tweeter_drv = SpeakerDriverLoad::new(
        6.2,
        0.04e-3,
        Some(DriverResonance::from_thiele_small(6.2, 850.0, 2.6, 0.68)?),
    )?;
    let mut tweeter = LcFilter::design(
        FilterFamily::Butterworth,
        3,
        FilterBand::Highpass { cutoff_hz: 3_200.0 },
        term,
        LcTopology::TSeriesFirst,
    )?
    .quantized(ESeries::E24)?
    .with_inductor_losses(0.12, Some(60.0))?
    .with_capacitor_losses(0.01, 0.0004)?
    .with_load(LoadModel::SpeakerDriver(tweeter_drv));
    tweeter.append_lpad(4.0, 8.0)?;

    let xo_normal = MultiWayCrossover::three_way(
        20.0,
        0.08,
        CrossoverWay::normal("Woofer", woofer.clone()),
        CrossoverWay::normal("Midrange", mid.clone()),
        CrossoverWay::normal("Tweeter", tweeter.clone()),
    )?;
    let xo_inverted = MultiWayCrossover::three_way(
        20.0,
        0.08,
        CrossoverWay::normal("Woofer", woofer),
        CrossoverWay::inverted("Midrange", mid),
        CrossoverWay::normal("Tweeter", tweeter),
    )?;
    Ok((xo_normal, xo_inverted))
}

fn print_ideal_bw3_quadrature_check() -> Result<(), Box<dyn Error>> {
    let term = TerminationSpec::VoltageSource { load_ohm: 8.0 };
    let lp = LcFilter::design(
        FilterFamily::Butterworth,
        3,
        FilterBand::Lowpass { cutoff_hz: 500.0 },
        term,
        LcTopology::TSeriesFirst,
    )?;
    let hp = LcFilter::design(
        FilterFamily::Butterworth,
        3,
        FilterBand::Highpass { cutoff_hz: 500.0 },
        term,
        LcTopology::TSeriesFirst,
    )?;
    let h_lp = lp.transfer_function_hz(500.0);
    let h_hp = hp.transfer_function_hz(500.0);
    let sum_normal = h_lp + h_hp;
    let sum_inverted = h_lp - h_hp;
    let dphi = wrap_abs_deg(h_lp.arg().to_degrees() - h_hp.arg().to_degrees());
    println!("=== Ideale 2-Wege-Butterworth-3-Referenz @ 500 Hz ===");
    println!(
        "  |H_LP| = {:.2} dB, |H_HP| = {:.2} dB, |Δφ| = {dphi:.2}° (theor. 90,00°)",
        20.0 * h_lp.norm().log10(),
        20.0 * h_hp.norm().log10()
    );
    println!(
        "  |H_LP + H_HP| = {:.2} dB (∠ = {:+.1}°, Allpass 2. Ordn. / 360°)",
        20.0 * sum_normal.norm().log10(),
        sum_normal.arg().to_degrees()
    );
    println!(
        "  |H_LP - H_HP| = {:.2} dB (∠ = {:+.1}°, Allpass 1. Ordn. / 180°, Standard)\n",
        20.0 * sum_inverted.norm().log10(),
        sum_inverted.arg().to_degrees()
    );
    Ok(())
}

fn way_phase_deg(xo: &MultiWayCrossover, sweep: &CrossoverSweepResult, way_idx: usize) -> Vec<f64> {
    let pol = xo.ways[way_idx].polarity.sign();
    sweep
        .snapshots
        .iter()
        .map(|s| (pol * s.branches[way_idx].v_load_rms / s.v_amp_rms).arg().to_degrees())
        .collect()
}

fn wrap_abs_deg(diff_deg: f64) -> f64 {
    let mut d = diff_deg % 360.0;
    if d > 180.0 {
        d -= 360.0;
    } else if d < -180.0 {
        d += 360.0;
    }
    d.abs()
}

fn min_max_in_band(freqs: &[f64], values: &[f64], f_lo: f64, f_hi: f64) -> (f64, f64) {
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    for (&f, &v) in freqs.iter().zip(values) {
        if f >= f_lo && f <= f_hi && v.is_finite() {
            min_v = min_v.min(v);
            max_v = max_v.max(v);
        }
    }
    (min_v, max_v)
}

#[cfg(feature = "fitting")]
fn find_z_min(
    xo: &MultiWayCrossover,
    _sweep: &CrossoverSweepResult,
) -> Result<(f64, f64), Box<dyn Error>> {
    let ext = filter_design_lsp::min_total_impedance(xo, 20.0, 20_000.0, 240)?;
    Ok((ext.freq_hz, ext.value))
}

#[cfg(not(feature = "fitting"))]
fn find_z_min(
    _xo: &MultiWayCrossover,
    sweep: &CrossoverSweepResult,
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
