//! Realistic 3-way **3rd-order** Butterworth passive loudspeaker crossover (`BW3`, `N = 3`,
//! `18 dB/oct`, symmetric T-topology) with crossover frequencies `f_c1 = 500 Hz` and
//! `f_c2 = 3.2 kHz` driven by a `20 V_rms` amplifier (`50 W @ 8 Ω`, `0.08 Ω` cable resistance).
//!
//! # Key Characteristics of Odd 3rd-Order Crossovers (`18 dB/oct`)
//! - Symmetric T-section ladder containing **both** input-side and driver-side series elements
//!   (`S1_L - S2_C - S3_L` in the lowpass, `S1_C - S2_L - S3_C` in the highpass).
//! - **Inverted midrange (`Polarity::Inverted`, `+ / - / +`) as standard:**
//!   - At the crossover frequency `f_c`, ideal `BW3` lowpass (`-135°`) and highpass (`+135°`)
//!     branches sit in exact **`90°` phase quadrature** (`|H_LP3| = |H_HP3| = -3.01 dB`).
//!   - Inverting one branch cancels the quadratic factor `1 + s + s^2`:
//!     `H_LP3(s) - H_HP3(s) = (1 - s) / (1 + s)` gives a **1st-order allpass** (`180°` total phase
//!     rotation), whereas normal polarity yields `(s^2 - s + 1) / (s^2 + s + 1)`, a **2nd-order
//!     allpass** (`360°` total rotation).
//!   - In a 3-way crossover, inverting the midrange bandpass prevents the extra phase shift from
//!     the opposite band edge from pushing `|Δφ|` past `90°` into destructive cancellation.
//!
//! # Dashboard Layout (2x3 `cartesius` Grid, Linked Group `"xo3_audio"`)
//! 1. Rendered schematic of the 3rd-order T-sections with inverted midrange (`cartesius::RawImage`).
//! 2. Branch levels and sum comparison (midrange inverted, standard, vs. normal, reference).
//! 3. Unwrapped effective branch phases and pairwise `|Δφ|` against the `90°` quadrature line.
//! 4. Total amplifier current, individual branch currents, and current phase (dual-Y plot).
//! 5. T-section component currents contrasting input (`S1`), shunt (`S2`), and output (`S3`) paths.
//! 6. Total input impedance `|Z_in(f)|` (with minimum marker) and thermal power loss (dual-Y).
//!
//! # Usage
//! - Interactive window: `cargo run --release -p filter_design_lsp --example 03_third_order_crossover --features schematic`
//! - Open in browser:    `cargo run --release -p filter_design_lsp --example 03_third_order_crossover --features schematic -- --browser`
//! - Save static HTML:   `cargo run --release -p filter_design_lsp --example 03_third_order_crossover --features schematic -- --save-html <path>`
//! - Save SVG schematic: `cargo run --release -p filter_design_lsp --example 03_third_order_crossover --features schematic -- --save-svg <path>`
//!
//! # Expected Output
//! The terminal shows an ASCII schematic and bill of materials plus numeric comparison tables
//! (see the `println!` calls below), then the 2x3 dashboard is opened or exported. `--save-html`
//! and `--save-svg` print a `Saved ...: <path>` confirmation line instead of opening a window.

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

/// Window title and HTML document heading for the 3rd-order Butterworth crossover dashboard.
const TITLE: &str = "3-Way Butterworth 3rd-Order Crossover (18 dB/oct, T-Topology) @ 20 V_rms";

/// Builds normal and midrange-inverted 3rd-order crossovers, prints the quadrature check and
/// T-section sizing table, and renders or exports the 2x3 `cartesius` dashboard.
///
/// # Returns
/// `Ok(())` once the interactive window closes or the requested file export finishes.
///
/// # Errors
/// Returns an error if crossover construction, AC simulation, component extrema lookup, schematic
/// rendering, chart configuration, or output dispatch fails.
fn main() -> Result<(), Box<dyn Error>> {
    // Build identical lossy E24 3rd-order Butterworth (18 dB/oct) crossovers differing only in
    // midrange polarity (`+ / + / +` vs. `+ / - / +`). Unlike LR2, an ideal 2-way BW3 sums flat
    // in BOTH polarities, but in a 3-way network the inverted midrange yields lower phase shift
    // (1st-order vs. 2nd-order allpass) and less ripple across the adjacent band edges.
    let (xo_normal, xo_inverted) = build_third_order_pair()?;
    println!("{}", xo_inverted.to_ascii_schematic());

    // Analytical purely resistive 2-way Butterworth-3 check verifying 90° phase quadrature and
    // 0.00 dB magnitude summation for both normal and inverted polarities at 500 Hz.
    print_ideal_bw3_quadrature_check()?;

    // Sweep 20 Hz .. 20 kHz on a 320-point logarithmic grid for both polarity configurations.
    let freqs = log_freq_grid(20.0, 20_000.0, 320)?;
    let sweep_norm = xo_normal.simulate_sweep(&freqs)?;
    let sweep_inv = xo_inverted.simulate_sweep(&freqs)?;

    // Panel 1: Automatically generated schematic showing symmetric 3rd-order T-sections
    // (`S1 - S2 - S3`), L-pads, Zobel networks, and the inverted midrange polarity symbol.
    let c_schematic = RawImage::try_new(
        "1. Schematic: 3-Way 3rd-Order Crossover (18 dB/oct, Mid Inverted)",
        1360,
        880,
        xo_inverted.render_schematic_rgb(1360, 880, true)?,
    )?;

    // Panel 2: Branch voltage levels and complex acoustic sum (inverted [standard] vs. normal).
    // Even though 2-way BW3 is flat either way, the 3-way midrange bandpass introduces extra
    // phase rotation from its opposite cutoff, making the inverted midrange noticeably smoother.
    let wf_db = sweep_inv.way_gain_db(0)?;
    let mid_db = sweep_inv.way_gain_db(1)?;
    let tw_db = sweep_inv.way_gain_db(2)?;
    let sum_norm_db = sweep_norm.sum_gain_db();
    let sum_inv_db = sweep_inv.sum_gain_db();

    // Measure peak-to-peak sum ripple across 100 Hz .. 12 kHz (covering both crossover bands).
    let (norm_min, norm_max) = min_max_in_band(&freqs, &sum_norm_db, 100.0, 12_000.0);
    let (inv_min, inv_max) = min_max_in_band(&freqs, &sum_inv_db, 100.0, 12_000.0);
    println!("=== Acoustic Sum Comparison (100 Hz .. 12 kHz) ===");
    println!(
        "  Midrange Inverted (Standard)  : min = {inv_min:+.2} dB, max = {inv_max:+.2} dB (ripple {:.2} dB)",
        inv_max - inv_min
    );
    println!(
        "  Midrange Normal   (Reference) : min = {norm_min:+.2} dB, max = {norm_max:+.2} dB (ripple {:.2} dB)\n",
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

    let c_levels = SingleChart::new("2. Branch Levels & Sum (Mid Inverted [Std] vs. Normal)")
        .series(vec![
            to_db_series("Woofer (LP3)", &wf_db, [66, 165, 245], 2),
            to_db_series("Midrange (BP3, -2.5 dB)", &mid_db, [102, 187, 106], 2),
            to_db_series("Tweeter (HP3, -4.0 dB)", &tw_db, [255, 167, 38], 2),
            to_db_series("Sum (Mid inverted)", &sum_inv_db, [236, 239, 241], 2),
            to_db_series("Sum (Mid normal)", &sum_norm_db, [239, 83, 80], 2),
        ])
        .log_scale(true, false)
        .try_with_x_range(20.0, 20_000.0)?
        .try_with_y_range(-45.0, 6.0)?
        .x_label("Frequency")
        .y_label("Level")
        .with_x_tick_format(TickFormat::si(0, "Hz"))
        .with_y_tick_format(TickFormat::unit_fixed(0, " dB"))
        .with_legend_position(LegendPosition::LowerLeft)
        .with_linked_x_group("xo3_audio");

    // Panel 3: Unwrapped effective branch phases and pairwise quadrature check (Mid inverted).
    // Ideal BW3 crosses over with |Δφ| = 90° (`-135°` LP vs. `+135°` HP) at -3.01 dB per branch,
    // so the orthogonal vectors sum to √(0.5 + 0.5) = 1.0 (0 dB). Plotting against the 90° line
    // shows how closely the real lossy 3-way holds quadrature across 500 Hz and 3.2 kHz.
    let mut ph_wf = way_phase_deg(&xo_inverted, &sweep_inv, 0);
    let mut ph_mid = way_phase_deg(&xo_inverted, &sweep_inv, 1);
    let mut ph_tw = way_phase_deg(&xo_inverted, &sweep_inv, 2);
    unwrap_phase_deg(&mut ph_wf);
    unwrap_phase_deg(&mut ph_mid);
    unwrap_phase_deg(&mut ph_tw);

    // Pairwise angular difference wrapped to [0°, 180°] to check proximity to 90° quadrature.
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

    let c_phase = SingleChart::new("3. Effective Phase & Quadrature (Mid Inverted)")
        .series(vec![
            to_deg_series("∠Woofer", &ph_wf, [66, 165, 245], 2),
            to_deg_series("∠Midrange (INV)", &ph_mid, [102, 187, 106], 2),
            to_deg_series("∠Tweeter", &ph_tw, [255, 167, 38], 2),
            to_deg_series("|Δφ| Woofer-Mid", &diff_wm, [38, 198, 218], 1),
            to_deg_series("|Δφ| Mid-Tweeter", &diff_mt, [171, 71, 188], 1),
            Series::new(
                "90° reference",
                SeriesStyle::Line {
                    width: 1,
                    color: Some([148, 163, 184]),
                },
            )
            .with_points([PointData::new(20.0, 90.0), PointData::new(20_000.0, 90.0)]),
        ])
        .log_scale(true, false)
        .try_with_x_range(20.0, 20_000.0)?
        .x_label("Frequency")
        .y_label("Phase")
        .with_x_tick_format(TickFormat::si(0, "Hz"))
        .with_y_tick_format(TickFormat::unit_fixed(0, "°"))
        .with_legend_position(LegendPosition::LowerLeft)
        .with_linked_x_group("xo3_audio");

    // Panel 4: Total amplifier current, branch currents, and current phase (dual-Y).
    // Electrical currents, input impedance, and thermal losses are identical between `sweep_norm`
    // and `sweep_inv` because reversing a driver's +/- leads only flips its acoustic polarity
    // without altering the electrical two-port seen by the amplifier.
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

    let c_currents = SingleChart::new("4. Amplifier & Branch Currents @ 20 V_rms")
        .series(vec![
            to_amp_series("|I_amp| total", &i_amp, [236, 239, 241], 2),
            to_amp_series("|I_Woofer|", &i_wf, [66, 165, 245], 2),
            to_amp_series("|I_Midrange|", &i_mid, [102, 187, 106], 2),
            to_amp_series("|I_Tweeter|", &i_tw, [255, 167, 38], 2),
            Series::new(
                "∠I_amp (right)",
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
        .x_label("Frequency")
        .y_label("RMS Current")
        .y2_label("Current Phase")
        .with_x_tick_format(TickFormat::si(0, "Hz"))
        .with_y_tick_format(TickFormat::si(2, "A"))
        .with_y2_tick_format(TickFormat::unit_fixed(0, "°"))
        .with_legend_position(LegendPosition::UpperRight)
        .with_linked_x_group("xo3_audio");

    // Panel 5: T-section internal currents (input S1 vs. shunt S2 vs. driver-side output S3).
    // In a 3rd-order T-ladder (`S1 - S2 - S3`), the input element `S1` carries the vector sum of
    // shunt current `S2` and load current `S3`; `S2` peaks sharply near crossover resonance, while
    // `S3` carries only the filtered driver/L-pad/Zobel current. Comparing all three guides part
    // sizing (inductor saturation current, ESR heating, and capacitor AC current rating).
    // Note: lookup strings ("S1_L", "S2_C", "S3_L", ...) are synthesized schematic labels.
    let tracked: &[(usize, &str, &str, [u8; 3])] = &[
        (0, "S1_L", "Woofer S1_L (In)", [66, 165, 245]),
        (0, "S2_C", "Woofer S2_C (Shunt)", [38, 198, 218]),
        (0, "S3_L", "Woofer S3_L (Out)", [102, 187, 106]),
        (2, "S1_C", "Tweeter S1_C (In)", [255, 167, 38]),
        (2, "S2_L", "Tweeter S2_L (Shunt)", [239, 83, 80]),
        (2, "S3_C", "Tweeter S3_C (Out)", [171, 71, 188]),
    ];

    println!(
        "=== T-Section Component Sizing (3rd Order @ {:.1} V_rms) ===",
        xo_normal.amp_voltage_rms
    );
    println!(
        "{:<22} {:<8} {:>10} {:>12} {:>11}",
        "Component", "Label", "I_max,rms", "at f", "P_loss,max"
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
            "Peak currents (max)",
            SeriesStyle::Scatter {
                radius: 5,
                filled: true,
                color: Some([255, 255, 255]),
            },
        )
        .with_points(peak_markers),
    );

    let c_components = SingleChart::new("5. T-Section Currents (Input S1 vs. Shunt S2 vs. Output S3)")
        .series(comp_series)
        .log_scale(true, false)
        .try_with_x_range(20.0, 20_000.0)?
        .x_label("Frequency")
        .y_label("Component Current")
        .with_x_tick_format(TickFormat::si(0, "Hz"))
        .with_y_tick_format(TickFormat::si(2, "A"))
        .with_legend_position(LegendPosition::UpperRight)
        .with_linked_x_group("xo3_audio");

    // Panel 6: Total input impedance magnitude |Z_in| and thermal power dissipation (dual-Y).
    // Highlights the global impedance minimum (`Z_min`) that determines amplifier current demand,
    // alongside real driver power (`P_drv`) and crossover heat dissipation (`P_loss`).
    let z_mag = sweep_norm.total_impedance_mag_ohm();
    let p_loss = sweep_norm.crossover_loss_watts();
    let p_drivers = sweep_norm.drivers_power_watts();
    let (f_zmin, z_min) = find_z_min(&xo_normal, &sweep_norm)?;
    let (f_imax, i_amp_max) = sweep_norm.max_amp_current_point().unwrap_or((100.0, 0.0));
    println!(
        "\nMinimum total impedance: {z_min:.2} Ω @ {f_zmin:.1} Hz | Max. amplifier current: {i_amp_max:.2} A_rms @ {f_imax:.1} Hz"
    );

    let c_z_loss = SingleChart::new("6. Total Impedance |Z_in| & Thermal Power Loss")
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
                "Crossover loss P_loss (right)",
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
                "Driver power P_drv (right)",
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
        .x_label("Frequency")
        .y_label("Impedance")
        .y2_label("Real Power")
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

/// Constructs a pair of realistic, lossy E24-quantized 3-way 3rd-order Butterworth (`BW3`)
/// crossovers loaded with Thiele-Small driver models, L-pads, and RC Zobel networks.
///
/// # Returns
/// A tuple `(xo_normal, xo_inverted)` where `xo_normal` connects all ways in phase (`+ / + / +`)
/// and `xo_inverted` flips midrange polarity (`+ / - / +`, standard for 3rd-order crossovers).
///
/// # Errors
/// Returns an error if driver parameters, LC synthesis, E24 quantization, loss injection, or
/// network assembly fails.
fn build_third_order_pair() -> Result<(MultiWayCrossover, MultiWayCrossover), Box<dyn Error>> {
    // Voltage-source drive (R_s = 0 Ω into 8 Ω nominal load) representing a solid-state amplifier
    // with high damping factor.
    let term = TerminationSpec::VoltageSource { load_ohm: 8.0 };

    // Woofer branch: 3rd-order BW3 T-section lowpass (`S1_L - S2_C - S3_L`) at 500 Hz.
    // `TSeriesFirst` places an inductor at the input so the woofer presents high impedance in the
    // midrange/tweeter passbands, and adds a steeper 18 dB/oct roll-off than 2nd order.
    let woofer_drv = SpeakerDriverLoad::new(
        6.4,
        1.0e-3,
        Some(DriverResonance::from_thiele_small(6.4, 36.0, 4.0, 0.36)?),
    )?;
    // RC Zobel compensates the 1.0 mH voice-coil inductance so the BW3 lowpass sees ~8 Ω near f_c.
    let (wz_r, wz_c) = woofer_drv
        .recommended_zobel()
        .ok_or("Woofer requires inductance Le > 0 for Zobel compensation")?;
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

    // Midrange branch: cascaded BW3 highpass (500 Hz) + lowpass (3.2 kHz), -2.5 dB L-pad, Zobel.
    // Cascading independent HP and LP ladders yields clean 18 dB/oct skirts at both transitions,
    // while the L-pad matches acoustic sensitivity without altering the filter's 8 Ω termination.
    let mid_drv = SpeakerDriverLoad::new(
        6.6,
        0.30e-3,
        Some(DriverResonance::from_thiele_small(6.6, 105.0, 3.5, 0.45)?),
    )?;
    let (mz_r, mz_c) = mid_drv
        .recommended_zobel()
        .ok_or("Midrange requires inductance Le > 0 for Zobel compensation")?;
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

    // Tweeter branch: 3rd-order BW3 T-section highpass (`S1_C - S2_L - S3_C`) at 3.2 kHz.
    // The 18 dB/oct highpass gives significantly stronger low-frequency excursion/thermal
    // protection for the tweeter than a 2nd-order section; tiny L_e (0.04 mH) needs no Zobel.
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

    // 20 V_rms amplifier EMF (50 W @ 8 Ω) with 0.08 Ω shared speaker-cable resistance.
    // Build both polarity wirings from identical components to compare acoustic summation directly.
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

/// Prints an analytical lossless, purely resistive 2-way `BW3` quadrature check at `500 Hz`,
/// comparing normal (`H_LP + H_HP`, 2nd-order `360°` allpass) vs. inverted (`H_LP - H_HP`,
/// 1st-order `180°` allpass) sums.
///
/// # Returns
/// `Ok(())` once the reference summary has been printed.
///
/// # Errors
/// Returns an error if ideal prototype synthesis fails.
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
    // Evaluate ideal complex gains at f_c = 500 Hz: both sit at -3.01 dB in 90° quadrature,
    // so both `H_LP + H_HP` (2nd-order 360° allpass) and `H_LP - H_HP` (1st-order 180° allpass)
    // yield exact 0.00 dB magnitude, differing only in total phase rotation and group delay.
    let h_lp = lp.transfer_function_hz(500.0);
    let h_hp = hp.transfer_function_hz(500.0);
    let sum_normal = h_lp + h_hp;
    let sum_inverted = h_lp - h_hp;
    let dphi = wrap_abs_deg(h_lp.arg().to_degrees() - h_hp.arg().to_degrees());
    println!("=== Ideal 2-Way Butterworth-3 Reference @ 500 Hz ===");
    println!(
        "  |H_LP| = {:.2} dB, |H_HP| = {:.2} dB, |Δφ| = {dphi:.2}° (theor. 90.00°)",
        20.0 * h_lp.norm().log10(),
        20.0 * h_hp.norm().log10()
    );
    println!(
        "  |H_LP + H_HP| = {:.2} dB (∠ = {:+.1}°, 2nd-order allpass / 360°)",
        20.0 * sum_normal.norm().log10(),
        sum_normal.arg().to_degrees()
    );
    println!(
        "  |H_LP - H_HP| = {:.2} dB (∠ = {:+.1}°, 1st-order allpass / 180°, standard)\n",
        20.0 * sum_inverted.norm().log10(),
        sum_inverted.arg().to_degrees()
    );
    Ok(())
}

/// Extracts the effective wrapped transfer phase (in degrees) of one crossover way across an AC
/// sweep, including the way's `Polarity` sign flip (`+1.0` or `-1.0`).
///
/// # Arguments
/// * `xo` - Crossover network supplying the driver polarity for `way_idx`.
/// * `sweep` - Precomputed frequency-sweep snapshot results.
/// * `way_idx` - Zero-based index of the crossover way (`0 = Woofer`, `1 = Midrange`, `2 = Tweeter`).
///
/// # Returns
/// Vector of wrapped phase angles in degrees matching `sweep.snapshots`.
fn way_phase_deg(xo: &MultiWayCrossover, sweep: &CrossoverSweepResult, way_idx: usize) -> Vec<f64> {
    let pol = xo.ways[way_idx].polarity.sign();
    sweep
        .snapshots
        .iter()
        .map(|s| (pol * s.branches[way_idx].v_load_rms / s.v_amp_rms).arg().to_degrees())
        .collect()
}

/// Wraps a phase difference into `[-180°, +180°]` and returns its absolute magnitude in `[0°, 180°]`.
///
/// # Arguments
/// * `diff_deg` - Raw unwrapped or wrapped phase difference in degrees.
///
/// # Returns
/// Shortest angular separation between the two phases in degrees.
fn wrap_abs_deg(diff_deg: f64) -> f64 {
    let mut d = diff_deg % 360.0;
    if d > 180.0 {
        d -= 360.0;
    } else if d < -180.0 {
        d += 360.0;
    }
    d.abs()
}

/// Computes the minimum and maximum finite values of `values` within `[f_lo, f_hi]`.
///
/// # Arguments
/// * `freqs` - Frequency grid in Hz aligned with `values`.
/// * `values` - Sampled curve values (e.g., sum gain in dB).
/// * `f_lo` - Inclusive lower band edge in Hz.
/// * `f_hi` - Inclusive upper band edge in Hz.
///
/// # Returns
/// Tuple `(min_value, max_value)` over matching finite samples.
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

/// Finds the global minimum total input impedance `|Z_in(f)|` across `20 Hz .. 20 kHz` using
/// Brent refinement (`fitting` feature).
///
/// # Arguments
/// * `xo` - Crossover network to evaluate continuously in `ln(f)`.
/// * `_sweep` - Unused when `fitting` is enabled; kept for signature parity with the non-`fitting` fallback.
///
/// # Returns
/// Tuple `(freq_hz, min_impedance_ohm)`.
///
/// # Errors
/// Returns an error if the Brent extrema search fails.
#[cfg(feature = "fitting")]
fn find_z_min(
    xo: &MultiWayCrossover,
    _sweep: &CrossoverSweepResult,
) -> Result<(f64, f64), Box<dyn Error>> {
    let ext = filter_design_lsp::min_total_impedance(xo, 20.0, 20_000.0, 240)?;
    Ok((ext.freq_hz, ext.value))
}

/// Finds the minimum total input impedance `|Z_in(f)|` from the discrete sweep grid (fallback
/// compiled when the `fitting` feature is disabled).
///
/// # Arguments
/// * `_xo` - Unused without `fitting`; kept for signature parity with the `fitting` implementation.
/// * `sweep` - Precomputed sweep results scanned for the lowest impedance point.
///
/// # Returns
/// Tuple `(freq_hz, min_impedance_ohm)`, defaulting to `(20.0, 0.0)` if the sweep is empty.
///
/// # Errors
/// Never returns an error in the fallback implementation; returns `Result` for signature parity.
#[cfg(not(feature = "fitting"))]
fn find_z_min(
    _xo: &MultiWayCrossover,
    sweep: &CrossoverSweepResult,
) -> Result<(f64, f64), Box<dyn Error>> {
    Ok(sweep.min_impedance_point().unwrap_or((20.0, 0.0)))
}

/// Finds the peak RMS current of a labeled component across `20 Hz .. 20 kHz` using Brent
/// refinement (`fitting` feature).
///
/// # Arguments
/// * `xo` - Crossover network containing the component.
/// * `way_idx` - Zero-based branch index.
/// * `label` - Synthesized schematic label of the component (e.g., `"S1_L"`).
/// * `_freqs` - Unused when `fitting` is enabled; kept for signature parity.
/// * `_curve` - Unused when `fitting` is enabled; kept for signature parity.
///
/// # Returns
/// Tuple `(freq_hz, peak_current_rms_amp)`.
///
/// # Errors
/// Returns an error if the component label is not found or the extrema search fails.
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

/// Finds the peak RMS current of a component from its discrete sweep samples (fallback compiled
/// when the `fitting` feature is disabled).
///
/// # Arguments
/// * `_xo` - Unused without `fitting`; kept for signature parity.
/// * `_way_idx` - Unused without `fitting`; kept for signature parity.
/// * `_label` - Unused without `fitting`; kept for signature parity.
/// * `freqs` - Discrete frequency grid in Hz.
/// * `curve` - Sampled RMS current values aligned with `freqs`.
///
/// # Returns
/// Tuple `(freq_hz, peak_current_rms_amp)`, defaulting to `(20.0, 0.0)` if `curve` is empty.
///
/// # Errors
/// Never returns an error in the fallback implementation; returns `Result` for signature parity.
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

/// Finds the peak real power dissipation (in watts) of a labeled component across
/// `20 Hz .. 20 kHz` using Brent refinement (`fitting` feature).
///
/// # Arguments
/// * `xo` - Crossover network containing the component.
/// * `way_idx` - Zero-based branch index.
/// * `label` - Synthesized schematic label of the component.
/// * `_loss_curve` - Unused when `fitting` is enabled; kept for signature parity.
///
/// # Returns
/// Peak dissipated real power in watts.
///
/// # Errors
/// Returns an error if the component label is not found or the extrema search fails.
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

/// Finds the peak real power dissipation (in watts) from discrete sweep samples (fallback
/// compiled when the `fitting` feature is disabled).
///
/// # Arguments
/// * `_xo` - Unused without `fitting`; kept for signature parity.
/// * `_way_idx` - Unused without `fitting`; kept for signature parity.
/// * `_label` - Unused without `fitting`; kept for signature parity.
/// * `loss_curve` - Sampled component real power losses in watts.
///
/// # Returns
/// Maximum sampled loss in watts, or `0.0` if `loss_curve` is empty.
///
/// # Errors
/// Never returns an error in the fallback implementation; returns `Result` for signature parity.
#[cfg(not(feature = "fitting"))]
fn find_comp_p_max(
    _xo: &MultiWayCrossover,
    _way_idx: usize,
    _label: &str,
    loss_curve: &[f64],
) -> Result<f64, Box<dyn Error>> {
    Ok(loss_curve.iter().copied().fold(0.0_f64, f64::max))
}

/// Routes the constructed dashboard or optional SVG schematic to a file, browser window, or
/// interactive native GUI depending on command-line flags.
///
/// # Arguments
/// * `title` - Window and HTML document title.
/// * `grid` - Configured multi-panel `cartesius` dashboard.
/// * `svg` - Optional pre-rendered SVG schematic string for `--save-svg`.
///
/// # Returns
/// `Ok(())` once the selected output action completes.
///
/// # Errors
/// Returns an error if `--save-svg` or `--save-html` lacks a following path, if `--save-svg` is
/// requested when `svg` is `None`, or if file I/O, browser launch, or GUI execution fails.
fn dispatch_output(
    title: &'static str,
    grid: MultiChart,
    svg: Option<&str>,
) -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().collect();
    if let Some(pos) = args.iter().position(|a| a == "--save-svg") {
        let path = args
            .get(pos + 1)
            .ok_or("Missing output file path after --save-svg")?;
        let content = svg.ok_or("No SVG schematic available")?;
        std::fs::write(path, content)?;
        println!("Saved SVG schematic: {path}");
        return Ok(());
    }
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
