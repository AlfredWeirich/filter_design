//! Realistic 3-way **2nd-order** Linkwitz-Riley passive loudspeaker crossover (`LR2`, `N = 2`,
//! `12 dB/oct`, classic L-section topology) with crossover frequencies `f_c1 = 500 Hz` and
//! `f_c2 = 3.2 kHz` driven by a `20 V_rms` amplifier (`50 W @ 8 Ω`, `0.08 Ω` cable resistance).
//!
//! # Key Characteristics of 2nd-Order Crossovers (`12 dB/oct`)
//! - Uses two-element L-sections (`S1_L - S2_C` for lowpass, `S1_C - S2_L` for highpass).
//! - **Mandatory midrange polarity inversion (`Polarity::Inverted`, `+ / - / +`):**
//!   - For `LR2` (`Q = 0.5`, `-6.02 dB` at `f_c`), lowpass (`-90°`) and highpass (`+90°`) sit in
//!     exact **`180°` phase opposition** at the crossover frequency.
//!   - **Normal polarity (`+`):** `H_LP2(s) + H_HP2(s) = (1 + s^2) / (s + 1)^2` vanishes at
//!     `s = j` (`-∞ dB` null / deep notch at both crossover transitions).
//!   - **Inverted polarity (`-`):** `H_LP2(s) - H_HP2(s) = (1 - s^2) / (s + 1)^2 = (1 - s) / (1 + s)`
//!     collapses to an exact **1st-order allpass** with flat `0.00 dB` magnitude across the entire
//!     audio band and `0°` effective phase offset at each transition.
//!   - For contrast, the terminal also evaluates ideal resistive `BW2` (Butterworth 2nd order,
//!     `Q = 0.707`): normal polarity yields the same `-∞ dB` null, while inverted polarity shows a
//!     `+3.01 dB` hump at `f_c`.
//!
//! # Dashboard Layout (2x3 `cartesius` Grid, Linked Group `"xo2_audio"`)
//! 1. Rendered schematic showing L-sections and inverted midrange driver (`cartesius::RawImage`).
//! 2. Branch voltage gains and complex sum: inverted midrange (standard) vs. normal (null notch).
//! 3. Unwrapped effective branch phases and pairwise `|Δφ|` demonstrating `0°` crossover alignment.
//! 4. Total amplifier current, branch currents, and current phase (dual-Y plot).
//! 5. Internal L-section component currents (series vs. shunt) with marked peak currents.
//! 6. Total input impedance `|Z_in(f)|` (with minimum marker) and thermal power dissipation (dual-Y).
//!
//! # Usage
//! - Interactive window: `cargo run --release -p filter_design_lsp --example 02_second_order_crossover --features schematic`
//! - Open in browser:    `cargo run --release -p filter_design_lsp --example 02_second_order_crossover --features schematic -- --browser`
//! - Save static HTML:   `cargo run --release -p filter_design_lsp --example 02_second_order_crossover --features schematic -- --save-html <path>`
//! - Save SVG schematic: `cargo run --release -p filter_design_lsp --example 02_second_order_crossover --features schematic -- --save-svg <path>`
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

/// Window title and HTML document heading for the 2nd-order LR2 crossover dashboard.
const TITLE: &str = "3-Way LR2 2nd-Order Crossover (12 dB/oct, Mid Inverted) @ 20 V_rms";

/// Builds the inverted and normal-polarity 2nd-order 3-way crossovers, runs AC sweeps and
/// analytical reference checks, prints sizing diagnostics, and displays or exports the 2x3 grid.
///
/// # Returns
/// `Ok(())` once the interactive window closes or the requested file export finishes.
///
/// # Errors
/// Returns an error if crossover construction, AC simulation, component extrema lookup, schematic
/// rendering, chart configuration, or output dispatch fails.
fn main() -> Result<(), Box<dyn Error>> {
    // Build identical lossy E24 crossovers differing only in midrange polarity (`+ / - / +` vs.
    // `+ / + / +`). Keeping every component value identical isolates the pure phase-summation
    // effect of inverting the midrange driver.
    let (xo_inverted, xo_normal) = build_second_order_pair()?;
    println!("{}", xo_inverted.to_ascii_schematic());

    // Print ideal lossless, purely resistive 2-way LR2 vs. BW2 summation reference at 500 Hz
    // so real-world deviations (driver impedance, losses, E24 rounding) have a clean baseline.
    print_ideal_2nd_order_reference()?;

    // Sweep the full 20 Hz .. 20 kHz audio band on a 320-point logarithmic grid for both wirings.
    let freqs = log_freq_grid(20.0, 20_000.0, 320)?;
    let sweep_inv = xo_inverted.simulate_sweep(&freqs)?;
    let sweep_norm = xo_normal.simulate_sweep(&freqs)?;

    // Panel 1: Automatically generated circuit schematic showing the 2-element L-sections,
    // impedance-neutral L-pads, Zobel networks, and the inverted midrange polarity marker.
    let c_schematic = RawImage::try_new(
        "1. Schematic: 3-Way LR2 2nd-Order Crossover (12 dB/oct, Mid Inverted)",
        1360,
        880,
        xo_inverted.render_schematic_rgb(1360, 880, true)?,
    )?;

    // Panel 2: Branch voltage levels and complex acoustic sum comparison (inverted vs. normal).
    // Note that midrange (-2.5 dB) and tweeter (-4.0 dB) sit below 0 dB due to their L-pads,
    // while `sum_gain_db()` computes the vector sum of polarity-weighted branch voltages.
    let wf_db = sweep_inv.way_gain_db(0)?;
    let mid_db = sweep_inv.way_gain_db(1)?;
    let tw_db = sweep_inv.way_gain_db(2)?;
    let sum_inv_db = sweep_inv.sum_gain_db();
    let sum_norm_db = sweep_norm.sum_gain_db();

    // Quantify passband flatness across 100 Hz .. 12 kHz (spanning both 500 Hz and 3.2 kHz
    // crossovers) to contrast the flat allpass sum against the deep normal-polarity notches.
    let (inv_min, inv_max) = min_max_in_band(&freqs, &sum_inv_db, 100.0, 12_000.0);
    let (norm_min, norm_max) = min_max_in_band(&freqs, &sum_norm_db, 100.0, 12_000.0);
    println!("=== Acoustic Sum Comparison (100 Hz .. 12 kHz) ===");
    println!(
        "  Midrange Inverted (Standard) : min = {inv_min:+.2} dB, max = {inv_max:+.2} dB (ripple {:.2} dB)",
        inv_max - inv_min
    );
    println!(
        "  Midrange Normal   (Null!)    : min = {norm_min:+.2} dB, max = {norm_max:+.2} dB (ripple {:.2} dB)\n",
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

    let c_levels = SingleChart::new("2. Branch Levels & LR2 Sum (Mid Inverted vs. Null)")
        .series(vec![
            to_db_series("Woofer (LP2)", &wf_db, [66, 165, 245], 2),
            to_db_series("Midrange (BP2, -2.5 dB)", &mid_db, [102, 187, 106], 2),
            to_db_series("Tweeter (HP2, -4.0 dB)", &tw_db, [255, 167, 38], 2),
            to_db_series("Sum LR2 (Mid inverted)", &sum_inv_db, [236, 239, 241], 2),
            to_db_series("Sum LR2 (Mid normal)", &sum_norm_db, [239, 83, 80], 2),
        ])
        .log_scale(true, false)
        .try_with_x_range(20.0, 20_000.0)?
        .try_with_y_range(-45.0, 6.0)?
        .x_label("Frequency")
        .y_label("Level")
        .with_x_tick_format(TickFormat::si(0, "Hz"))
        .with_y_tick_format(TickFormat::unit_fixed(0, " dB"))
        .with_legend_position(LegendPosition::LowerLeft)
        .with_linked_x_group("xo2_audio");

    // Panel 3: Unwrapped effective branch phases and pairwise differences (0° with Mid inverted).
    // `way_phase_deg` includes the driver's ±1 polarity sign so the midrange curve reflects its
    // 180° flip; unwrapping removes ±180° branch-cut jumps before computing adjacent |Δφ|.
    // Near 500 Hz and 3.2 kHz, |Δφ| approaches 0°, confirming constructive in-phase summation.
    let mut ph_wf = way_phase_deg(&xo_inverted, &sweep_inv, 0);
    let mut ph_mid = way_phase_deg(&xo_inverted, &sweep_inv, 1);
    let mut ph_tw = way_phase_deg(&xo_inverted, &sweep_inv, 2);
    unwrap_phase_deg(&mut ph_wf);
    unwrap_phase_deg(&mut ph_mid);
    unwrap_phase_deg(&mut ph_tw);

    // Shortest angular separation in [0°, 180°] between adjacent acoustic ways.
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

    let c_phase = SingleChart::new("3. Effective Phase & 0° Alignment (Mid Inverted)")
        .series(vec![
            to_deg_series("∠Woofer", &ph_wf, [66, 165, 245], 2),
            to_deg_series("∠Midrange (INV)", &ph_mid, [102, 187, 106], 2),
            to_deg_series("∠Tweeter", &ph_tw, [255, 167, 38], 2),
            to_deg_series("|Δφ| Woofer-Mid (inv.)", &diff_wm, [38, 198, 218], 1),
            to_deg_series("|Δφ| Mid-Tweeter (inv.)", &diff_mt, [171, 71, 188], 1),
            Series::new(
                "0° reference",
                SeriesStyle::Line {
                    width: 1,
                    color: Some([148, 163, 184]),
                },
            )
            .with_points([PointData::new(20.0, 0.0), PointData::new(20_000.0, 0.0)]),
        ])
        .log_scale(true, false)
        .try_with_x_range(20.0, 20_000.0)?
        .x_label("Frequency")
        .y_label("Phase")
        .with_x_tick_format(TickFormat::si(0, "Hz"))
        .with_y_tick_format(TickFormat::unit_fixed(0, "°"))
        .with_legend_position(LegendPosition::LowerLeft)
        .with_linked_x_group("xo2_audio");

    // Panel 4: Total amplifier current, individual branch currents, and current phase (dual-Y).
    // Reveals how the 20 V_rms amplifier's load current shifts from woofer -> midrange -> tweeter
    // across frequency, while ∠I_amp highlights reactive phase angles that stress amplifier output
    // stages (high current combined with large phase lag/lead increases transistor dissipation).
    let i_amp = sweep_inv.amp_current_rms_amp();
    let i_amp_phase = sweep_inv.amp_current_phase_deg();
    let i_wf = sweep_inv.way_current_rms_amp(0)?;
    let i_mid = sweep_inv.way_current_rms_amp(1)?;
    let i_tw = sweep_inv.way_current_rms_amp(2)?;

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
        .with_linked_x_group("xo2_audio");

    // Panel 5: Internal 2nd-order L-section component currents (series vs. shunt elements).
    // Series elements carry the full passband drive current (critical for inductor core saturation
    // and wire gauge), whereas shunt elements (`S2_C` in LP, `S2_L` in HP) carry circulating
    // reactive current that peaks sharply around each crossover frequency.
    // Note: lookup strings ("S1_L", "S2_C", ...) are synthesized schematic labels.
    let tracked: &[(usize, &str, &str, [u8; 3])] = &[
        (0, "S1_L", "Woofer S1_L (Series)", [66, 165, 245]),
        (0, "S2_C", "Woofer S2_C (Shunt)", [38, 198, 218]),
        (1, "HP_S1_C", "Mid HP_S1_C (Series)", [102, 187, 106]),
        (1, "LP_S1_L", "Mid LP_S1_L (Series)", [156, 204, 101]),
        (2, "S1_C", "Tweeter S1_C (Series)", [255, 167, 38]),
        (2, "S2_L", "Tweeter S2_L (Shunt)", [239, 83, 80]),
    ];

    println!(
        "=== L-Section Component Sizing (2nd Order @ {:.1} V_rms) ===",
        xo_inverted.amp_voltage_rms
    );
    println!(
        "{:<22} {:<8} {:>10} {:>12} {:>11}",
        "Component", "Label", "I_max,rms", "at f", "P_loss,max"
    );

    let mut comp_series = Vec::new();
    let mut peak_markers = Vec::new();
    for &(way_idx, lbl, display, color) in tracked {
        let curve = sweep_inv.component_current_rms_amp(way_idx, lbl)?;
        let loss_curve = sweep_inv.component_power_loss_watts(way_idx, lbl)?;
        let (f_i, i_max) = find_comp_i_max(&xo_inverted, way_idx, lbl, &freqs, &curve)?;
        let p_max = find_comp_p_max(&xo_inverted, way_idx, lbl, &loss_curve)?;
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

    let c_components = SingleChart::new("5. L-Section Component Currents (Series vs. Shunt)")
        .series(comp_series)
        .log_scale(true, false)
        .try_with_x_range(20.0, 20_000.0)?
        .x_label("Frequency")
        .y_label("Component Current")
        .with_x_tick_format(TickFormat::si(0, "Hz"))
        .with_y_tick_format(TickFormat::si(2, "A"))
        .with_legend_position(LegendPosition::UpperRight)
        .with_linked_x_group("xo2_audio");

    // Panel 6: Total input impedance magnitude |Z_in| and thermal power dissipation (dual-Y).
    // Tracks the worst-case impedance dip (`Z_min`, which dictates amplifier current stability)
    // alongside real power delivered to the drivers (`P_drv`) vs. heat wasted in inductor R_DC,
    // capacitor ESR, Zobel resistors, and L-pad attenuators (`P_loss`).
    let z_mag = sweep_inv.total_impedance_mag_ohm();
    let p_loss = sweep_inv.crossover_loss_watts();
    let p_drivers = sweep_inv.drivers_power_watts();
    let (f_zmin, z_min) = find_z_min(&xo_inverted, &sweep_inv)?;
    let (f_imax, i_amp_max) = sweep_inv.max_amp_current_point().unwrap_or((100.0, 0.0));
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
        .with_linked_x_group("xo2_audio");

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

/// Constructs a pair of realistic, lossy E24-quantized 3-way 2nd-order Linkwitz-Riley (`LR2`)
/// crossovers loaded with Thiele-Small driver models, L-pads, and RC Zobel networks.
///
/// Both returned networks are electrically identical except for midrange polarity so their
/// complex acoustic sums can be compared directly.
///
/// # Returns
/// A tuple `(xo_inverted, xo_normal)` where `xo_inverted` uses `Polarity::Inverted` for the
/// midrange driver (`+ / - / +`, standard for LR2) and `xo_normal` wires all ways in phase
/// (`+ / + / +`, exhibiting deep crossover nulls).
///
/// # Errors
/// Returns an error if driver parameters, LC synthesis, E24 quantization, loss injection, or
/// network assembly fails.
fn build_second_order_pair() -> Result<(MultiWayCrossover, MultiWayCrossover), Box<dyn Error>> {
    // Voltage-source drive (R_s = 0 Ω into 8 Ω nominal load) models a modern solid-state power
    // amplifier whose output impedance is negligible compared to the speaker (high damping factor).
    let term = TerminationSpec::VoltageSource { load_ohm: 8.0 };

    // Woofer branch: 2nd-order LR2 lowpass at 500 Hz (`TSeriesFirst` -> series L, shunt C).
    // Series-first topology ensures high input impedance above 500 Hz so the woofer branch does
    // not load down the midrange/tweeter branches connected in parallel across the amplifier.
    // Driver load models voice-coil R_e = 6.4 Ω, inductance L_e = 1.0 mH, and the parallel RLC
    // motional impedance peak at free-air resonance f_s = 36 Hz (Q_ms = 4.0, Q_es = 0.36).
    let woofer_drv = SpeakerDriverLoad::new(
        6.4,
        1.0e-3,
        Some(DriverResonance::from_thiele_small(6.4, 36.0, 4.0, 0.36)?),
    )?;
    // Voice-coil inductance L_e makes |Z_woofer| rise with frequency, which would detune the
    // 500 Hz lowpass. The parallel RC Zobel (R_z ≈ R_e, C_z ≈ L_e / R_e^2) cancels L_e so the
    // filter sees a nearly constant resistive termination through the crossover region.
    let (wz_r, wz_c) = woofer_drv
        .recommended_zobel()
        .ok_or("Woofer requires inductance Le > 0 for Zobel compensation")?;
    let mut woofer = LcFilter::design(
        FilterFamily::LinkwitzRiley,
        2,
        FilterBand::Lowpass { cutoff_hz: 500.0 },
        term,
        LcTopology::TSeriesFirst,
    )?
    .quantized(ESeries::E24)?
    // Realistic air-core woofer inductor (R_DC = 0.30 Ω, Q = 45) and polypropylene capacitor.
    .with_inductor_losses(0.30, Some(45.0))?
    .with_capacitor_losses(0.025, 0.001)?
    .with_load(LoadModel::SpeakerDriver(woofer_drv));
    woofer.append_zobel(wz_r, wz_c)?;

    // Midrange branch: cascaded LR2 highpass (500 Hz) + lowpass (3.2 kHz).
    // Cascading independent HP and LP sections is standard for wideband (~2.7-octave) speaker
    // midranges so each transition slope matches its neighboring woofer/tweeter filter cleanly.
    let mid_drv = SpeakerDriverLoad::new(
        6.6,
        0.30e-3,
        Some(DriverResonance::from_thiele_small(6.6, 105.0, 3.5, 0.45)?),
    )?;
    let (mz_r, mz_c) = mid_drv
        .recommended_zobel()
        .ok_or("Midrange requires inductance Le > 0 for Zobel compensation")?;
    let mut mid = design_midrange_bandpass_lc(
        FilterFamily::LinkwitzRiley,
        2,
        500.0,
        3_200.0,
        8.0,
        MidrangeBandpassKind::CascadedHighLow,
    )?
    .quantized(ESeries::E24)?
    .with_inductor_losses(0.20, Some(50.0))?
    .with_capacitor_losses(0.02, 0.0008)?
    .with_load(LoadModel::SpeakerDriver(mid_drv));
    // Append an impedance-neutral -2.5 dB L-pad (series + shunt resistors) to pad down higher
    // midrange sensitivity while preserving the 8 Ω load impedance seen by the crossover filter,
    // followed by a Zobel network directly across the driver to flatten its 0.30 mH inductance.
    mid.append_lpad(2.5, 8.0)?;
    mid.append_zobel(mz_r, mz_c)?;

    // Tweeter branch: 2nd-order LR2 highpass at 3.2 kHz (`TSeriesFirst` -> series C, shunt L).
    // Series capacitor blocks low-frequency energy and keeps low-band input impedance high.
    // Tweeter voice-coil inductance is tiny (0.04 mH), so no Zobel is needed; only a -4.0 dB
    // impedance-neutral L-pad is added to level-match its sensitivity to the woofer.
    let tweeter_drv = SpeakerDriverLoad::new(
        6.2,
        0.04e-3,
        Some(DriverResonance::from_thiele_small(6.2, 850.0, 2.6, 0.68)?),
    )?;
    let mut tweeter = LcFilter::design(
        FilterFamily::LinkwitzRiley,
        2,
        FilterBand::Highpass { cutoff_hz: 3_200.0 },
        term,
        LcTopology::TSeriesFirst,
    )?
    .quantized(ESeries::E24)?
    .with_inductor_losses(0.12, Some(60.0))?
    .with_capacitor_losses(0.01, 0.0004)?
    .with_load(LoadModel::SpeakerDriver(tweeter_drv));
    tweeter.append_lpad(4.0, 8.0)?;

    // Assemble parallel 3-way networks driven by a 20 V_rms amplifier (50 W into 8 Ω) through
    // 0.08 Ω of shared speaker-cable resistance. Only midrange polarity differs between the pair.
    let xo_inverted = MultiWayCrossover::three_way(
        20.0,
        0.08,
        CrossoverWay::normal("Woofer", woofer.clone()),
        CrossoverWay::inverted("Midrange", mid.clone()),
        CrossoverWay::normal("Tweeter", tweeter.clone()),
    )?;
    let xo_normal = MultiWayCrossover::three_way(
        20.0,
        0.08,
        CrossoverWay::normal("Woofer", woofer),
        CrossoverWay::normal("Midrange", mid),
        CrossoverWay::normal("Tweeter", tweeter),
    )?;
    Ok((xo_inverted, xo_normal))
}

/// Prints an analytical lossless, purely resistive 2-way reference at `500 Hz` comparing `LR2`
/// and `BW2` magnitude levels, phase separation `|Δφ|`, and normal vs. inverted sum levels.
///
/// # Returns
/// `Ok(())` once the reference summary has been printed.
///
/// # Errors
/// Returns an error if ideal prototype synthesis fails.
fn print_ideal_2nd_order_reference() -> Result<(), Box<dyn Error>> {
    let term = TerminationSpec::VoltageSource { load_ohm: 8.0 };
    println!("=== Ideal 2nd-Order 2-Way Reference @ 500 Hz (Purely Resistive) ===");
    for (name, family) in [
        ("LR2", FilterFamily::LinkwitzRiley),
        ("BW2", FilterFamily::Butterworth),
    ] {
        let lp = LcFilter::design(
            family,
            2,
            FilterBand::Lowpass { cutoff_hz: 500.0 },
            term,
            LcTopology::TSeriesFirst,
        )?;
        let hp = LcFilter::design(
            family,
            2,
            FilterBand::Highpass { cutoff_hz: 500.0 },
            term,
            LcTopology::TSeriesFirst,
        )?;
        // Evaluate complex voltage transfers at f_c = 500 Hz. For both LR2 and BW2, |Δφ| = 180°,
        // so normal addition cancels completely (`sum_norm -> 0`), whereas polarity inversion
        // sums in-phase: LR2 gives -6 dB + 6 dB = 0.00 dB, while BW2 gives -3 dB + 6 dB = +3.01 dB.
        let h_lp = lp.transfer_function_hz(500.0);
        let h_hp = hp.transfer_function_hz(500.0);
        let dphi = wrap_abs_deg(h_lp.arg().to_degrees() - h_hp.arg().to_degrees());
        let sum_norm = (h_lp + h_hp).norm();
        let sum_inv = (h_lp - h_hp).norm();
        // Guard log10(0) for the exact analytical cancellation null.
        let sum_norm_db = if sum_norm < 1e-12 {
            f64::NEG_INFINITY
        } else {
            20.0 * sum_norm.log10()
        };
        let sum_inv_db = 20.0 * sum_inv.log10();
        println!(
            "  {name}: |H_LP| = {:.2} dB, |H_HP| = {:.2} dB, |Δφ| = {dphi:.2}° | + (normal) = {sum_norm_db:+.2} dB | - (inverted) = {sum_inv_db:+.2} dB",
            20.0 * h_lp.norm().log10(),
            20.0 * h_hp.norm().log10(),
        );
    }
    println!();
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
    // Apply the branch's polarity sign (+1 or -1) to the complex voltage ratio V_load / V_amp
    // so inverted wiring shifts the acoustic phase by 180° before phase-alignment comparison.
    let pol = xo.ways[way_idx].polarity.sign();
    sweep
        .snapshots
        .iter()
        .map(|s| {
            (pol * s.branches[way_idx].v_load_rms / s.v_amp_rms)
                .arg()
                .to_degrees()
        })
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
    // Continuous Brent refinement in ln(f) catches narrow impedance dips between discrete grid points.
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
