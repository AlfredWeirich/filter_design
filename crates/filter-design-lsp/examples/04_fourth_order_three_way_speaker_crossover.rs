//! Flagship simulation of a realistic, lossy **4th-order** 3-way Linkwitz-Riley passive
//! loudspeaker crossover (`LR4`, `N = 4`, `24 dB/oct`, `f_c1 = 450 Hz`, `f_c2 = 3.5 kHz`) driven
//! by a `20 V_rms` amplifier (`50 W @ 8 Ω`, `0.08 Ω` cable resistance).
//!
//! # Why All Drivers Use Normal Polarity (`+ / + / +`)
//! Ideal `LR4` lowpass (`-180°`) and highpass (`+180°`) branches exhibit `-6.02 dB` magnitude and
//! `360° ≡ 0°` in-phase alignment at the crossover frequency. Consequently, all three drivers
//! sum constructively with normal polarity without flipping the midrange.
//!
//! # Dashboard Layout (2x3 `cartesius` Grid, Linked AC Group `"audio"`)
//! 1. Automatically generated 3-way crossover schematic (`cartesius::RawImage`).
//! 2. Branch voltage levels and complex acoustic sum (`dB`).
//! 3. Total amplifier current, branch currents (`A`), and current phase (`°`) as a dual-Y plot.
//! 4. Internal component currents (`A`) with highlighted peak markers.
//! 5. Total input impedance `|Z_in,total|` (`Ω`, with minimum marker) and thermal power loss (`W`).
//! 6. Transient time-domain currents excited by a `6`-cycle `450 Hz` sine burst (`20 V_rms` /
//!    `28.28 V_peak`, `48 kHz`, `25 ms`) computed via Hermitian FFT simulation, illustrating dynamic
//!    current sharing and post-burst reactive ringing right at the lower crossover frequency.
//!
//! # Usage
//! - Interactive window: `cargo run --release -p filter_design_lsp --example 04_fourth_order_three_way_speaker_crossover --features schematic`
//! - Open in browser:    `cargo run --release -p filter_design_lsp --example 04_fourth_order_three_way_speaker_crossover --features schematic -- --browser`
//! - Save static HTML:   `cargo run --release -p filter_design_lsp --example 04_fourth_order_three_way_speaker_crossover --features schematic -- --save-html <path>`
//! - Save SVG schematic: `cargo run --release -p filter_design_lsp --example 04_fourth_order_three_way_speaker_crossover --features schematic -- --save-svg <path>`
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
    CrossoverWay, DriverResonance, FilterBand, FilterFamily, LcFilter, LcTopology, LoadModel,
    MidrangeBandpassKind, MultiWayCrossover, SpeakerDriverLoad, TerminationSpec, TransientConfig,
    design_midrange_bandpass_lc, log_freq_grid, sine_burst,
};

/// Window title and HTML document heading for the 4th-order 3-way LR4 crossover dashboard.
const TITLE: &str = "3-Way Loudspeaker Crossover (LR4, 450 Hz / 3.5 kHz) @ 20 V_rms";

/// Builds the lossy 4th-order 3-way LR4 crossover, prints its ASCII schematic and component
/// sizing table, runs both AC sweep and FFT transient burst simulations, and renders or exports
/// the 2x3 `cartesius` dashboard.
///
/// # Returns
/// `Ok(())` once the interactive window closes or the requested file export finishes.
///
/// # Errors
/// Returns an error if crossover assembly, component label lookup, AC/transient simulation,
/// extrema search, schematic rendering, chart setup, or output dispatch fails.
fn main() -> Result<(), Box<dyn Error>> {
    // Construct the lossy 4th-order LR4 3-way network (all ways in normal `+ / + / +` polarity)
    // and run an audio-band AC sweep (20 Hz .. 20 kHz, 320 log-spaced points).
    let xo = build_realistic_three_way()?;
    println!("{}", xo.to_ascii_schematic());
    let freqs = log_freq_grid(20.0, 20_000.0, 320)?;
    let sweep = xo.simulate_sweep(&freqs)?;

    // Panel 1: Automatically generated schematic view embedded in the dashboard, showing the
    // 4-element woofer/tweeter ladders, 8-element cascaded midrange bandpass, L-pads, and Zobels.
    let c_schematic = RawImage::try_new(
        "1. Schematic: 3-Way Loudspeaker Crossover (LR4)",
        1360,
        880,
        xo.render_schematic_rgb(1360, 880, true)?,
    )?;

    // Panel 2: Branch voltage gains and complex acoustic sum (dB).
    // Steep 24 dB/oct LR4 slopes minimize band overlap and keep both crossover points in phase
    // (`360° ≡ 0°`) so normal polarity sums smoothly despite the -3 dB mid / -4.5 dB tweeter pads.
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

    let c_levels = SingleChart::new("2. Branch Voltage Levels & Complex Sum")
        .series(vec![
            to_db_series("Woofer (LP)", &wf_db, [66, 165, 245], 2),
            to_db_series("Midrange (BP, -3 dB)", &mid_db, [102, 187, 106], 2),
            to_db_series("Tweeter (HP, -4.5 dB)", &tw_db, [255, 167, 38], 2),
            to_db_series("Complex sum |H_sum|", &sum_db, [236, 239, 241], 2),
        ])
        .log_scale(true, false)
        .try_with_x_range(20.0, 20_000.0)?
        .try_with_y_range(-45.0, 6.0)?
        .x_label("Frequency")
        .y_label("Level")
        .with_x_tick_format(TickFormat::si(0, "Hz"))
        .with_y_tick_format(TickFormat::unit_fixed(0, " dB"))
        .with_legend_position(LegendPosition::LowerLeft)
        .with_linked_x_group("audio");

    // Panel 3: Amplifier and branch RMS currents (A) plus amplifier current phase (°).
    // Shows total amplifier current handoff across the three ways at 20 V_rms (50 W @ 8 Ω),
    // with the secondary Y-axis tracking reactive phase lag/lead seen by the amplifier output stage.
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

    let c_currents = SingleChart::new("3. Amplifier & Branch Currents (Dual-Y)")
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
        .with_linked_x_group("audio");

    // Panel 4: Internal component currents discovered dynamically by predicate lookup.
    // Querying `stages` by component kind/label pattern avoids brittle hardcoded stage names and
    // lets us compare filter passband inductors, shunt capacitors, Zobel dissipation paths, and
    // L-pad series resistors on a single current-rating chart.
    let wf_stages = &xo.ways[0].filter.stages;
    let mid_stages = &xo.ways[1].filter.stages;
    let tw_stages = &xo.ways[2].filter.stages;

    let tracked: Vec<(usize, String, String, [u8; 3])> = vec![
        (
            0,
            pick_component_label(wf_stages, |c| {
                matches!(c, filter_design_lsp::PassiveComponent::Inductor(_))
            })?,
            "Woofer Inductor".to_owned(),
            [66, 165, 245],
        ),
        (
            0,
            // Exclude the appended Zobel capacitor so we pick the ladder's main shunt capacitor.
            pick_component_label(wf_stages, |c| {
                matches!(c, filter_design_lsp::PassiveComponent::Capacitor(cap) if !cap.label.starts_with("Zobel"))
            })?,
            "Woofer Shunt-C".to_owned(),
            [38, 198, 218],
        ),
        (
            0,
            // Zobel current rises at high frequencies as it shunts voice-coil inductance L_e.
            pick_component_label(wf_stages, |c| c.label() == "Zobel_R")?,
            "Woofer Zobel".to_owned(),
            [239, 83, 80],
        ),
        (
            1,
            pick_component_label(mid_stages, |c| {
                matches!(c, filter_design_lsp::PassiveComponent::Inductor(_))
            })?,
            "Midrange Inductor".to_owned(),
            [102, 187, 106],
        ),
        (
            2,
            pick_component_label(tw_stages, |c| {
                matches!(c, filter_design_lsp::PassiveComponent::Capacitor(_))
            })?,
            "Tweeter Series-C".to_owned(),
            [255, 167, 38],
        ),
        (
            2,
            // L-pad series resistor carries full tweeter drive current and absorbs ~4.5 dB of power.
            pick_component_label(tw_stages, |c| c.label() == "LPad_Rser")?,
            "Tweeter L-Pad".to_owned(),
            [171, 71, 188],
        ),
    ];

    println!(
        "=== 3-Way Crossover Component Sizing @ {:.1} V_rms ===",
        xo.amp_voltage_rms
    );
    println!(
        "{:<18} {:<12} {:>10} {:>12} {:>11}",
        "Component", "Label", "I_max,rms", "at f", "P_loss,max"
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
            "Peak currents (max)",
            SeriesStyle::Scatter {
                radius: 5,
                filled: true,
                color: Some([255, 255, 255]),
            },
        )
        .with_points(peak_markers),
    );

    let c_components = SingleChart::new("4. Internal Component Currents & Peak Markers")
        .series(comp_series)
        .log_scale(true, false)
        .try_with_x_range(20.0, 20_000.0)?
        .x_label("Frequency")
        .y_label("Component Current")
        .with_x_tick_format(TickFormat::si(0, "Hz"))
        .with_y_tick_format(TickFormat::si(2, "A"))
        .with_legend_position(LegendPosition::UpperRight)
        .with_linked_x_group("audio");

    // Panel 5: Total input impedance (Ω) and thermal dissipation (W) on a secondary Y-axis.
    // Compares the worst-case impedance dip (`Z_min`) against real power reaching the voice coils
    // (`P_drv`) and thermal losses dissipated inside the passive crossover network (`P_loss`).
    let z_mag = sweep.total_impedance_mag_ohm();
    let p_loss = sweep.crossover_loss_watts();
    let p_drivers = sweep.drivers_power_watts();
    let (f_zmin, z_min) = find_z_min(&xo, &sweep)?;
    let (f_imax, i_amp_max) = sweep.max_amp_current_point().unwrap_or((100.0, 0.0));
    println!(
        "\nMinimum total impedance: {z_min:.2} Ω @ {f_zmin:.1} Hz | Max. amplifier current: {i_amp_max:.2} A_rms @ {f_imax:.1} Hz"
    );

    let c_z_loss = SingleChart::new("5. Total Impedance |Z_in| & Thermal Power Loss")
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
        .with_linked_x_group("audio");

    // Panel 6: Transient time-domain currents for a 6-cycle 450 Hz sine burst at 48 kHz.
    // Driving right at the lower crossover frequency (f_c1 = 450 Hz) splits input energy across
    // both woofer and midrange ladders. `simulate_transient` evaluates the exact frequency-domain
    // admittances (including frequency-dependent Q and Thiele-Small resonance) via Hermitian FFT
    // convolution, revealing initial turn-on overshoot, dynamic current sharing during the 13.3 ms
    // burst, and post-burst reactive ringing as energy stored in L/C resonators decays to zero.
    let fs_tr = 48_000.0;
    let n_tr = 1_200usize; // 25 ms simulation window (leaves ~11.7 ms tail to observe ringing)
    // Peak voltage = sqrt(2) * 20 V_rms = 28.28 V_peak.
    let burst = sine_burst(450.0, core::f64::consts::SQRT_2 * 20.0, 6, n_tr, fs_tr)?;
    let tr = xo.simulate_transient(&burst, TransientConfig::new(fs_tr)?)?;
    // Convert time axis from seconds to milliseconds for readable transient display.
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
    let c_transient = SingleChart::new("6. Transient Currents (450 Hz Burst, 20 V_rms)")
        .series(vec![
            to_tr_series("i_amp(t)", &tr.i_amp, [236, 239, 241], 2),
            to_tr_series("i_Woofer(t)", &tr.ways[0].i_in, [66, 165, 245], 2),
            to_tr_series("i_Midrange(t)", &tr.ways[1].i_in, [102, 187, 106], 2),
            to_tr_series("i_Tweeter(t)", &tr.ways[2].i_in, [255, 167, 38], 1),
        ])
        .try_with_x_range(0.0, 25.0)?
        .x_label("Time")
        .y_label("Instantaneous Current")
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

/// Builds a realistic, lossy 4th-order 3-way Linkwitz-Riley (`LR4`) crossover with Thiele-Small
/// driver impedance models, L-pad sensitivity matching, and RC Zobel compensation networks.
///
/// # Returns
/// Configured [`MultiWayCrossover`] ready for AC sweeps, transient simulation, and schematic export.
///
/// # Errors
/// Returns an error if driver parameters, LC synthesis, loss injection, or crossover assembly fails.
fn build_realistic_three_way() -> Result<MultiWayCrossover, Box<dyn Error>> {
    // Voltage-source drive (R_s = 0 Ω into 8 Ω nominal load) models a solid-state power amplifier.
    // Values are kept continuous (no E-series rounding) here to isolate pure 4th-order LR4 + loss
    // + reactive-driver dynamics before adding quantization tolerances.
    let term = TerminationSpec::VoltageSource { load_ohm: 8.0 };

    // Woofer branch: 4th-order LR4 lowpass (24 dB/oct) at 450 Hz (`TSeriesFirst` for high
    // stopband input impedance), realistic inductor/capacitor losses, and Zobel compensation
    // to cancel the woofer's 1.2 mH voice-coil inductance near and above 450 Hz.
    let woofer_drv = SpeakerDriverLoad::new(
        6.2,
        1.2e-3,
        Some(DriverResonance::from_thiele_small(6.2, 38.0, 4.2, 0.38)?),
    )?;
    let (wz_r, wz_c) = woofer_drv
        .recommended_zobel()
        .ok_or("Woofer requires inductance Le > 0 for Zobel compensation")?;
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

    // Midrange branch: cascaded LR4 highpass (450 Hz) + lowpass (3.5 kHz) yielding 8 reactive
    // elements, an impedance-neutral -3.0 dB L-pad for sensitivity alignment, and a Zobel network
    // neutralizing the midrange driver's 0.35 mH inductance.
    let mid_drv = SpeakerDriverLoad::new(
        6.8,
        0.35e-3,
        Some(DriverResonance::from_thiele_small(6.8, 110.0, 3.6, 0.48)?),
    )?;
    let (mz_r, mz_c) = mid_drv
        .recommended_zobel()
        .ok_or("Midrange requires inductance Le > 0 for Zobel compensation")?;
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

    // Tweeter branch: 4th-order LR4 highpass (24 dB/oct) at 3.5 kHz with a -4.5 dB L-pad.
    // The steep 4th-order slope provides strong thermal/excursion protection above the tweeter's
    // 900 Hz resonance, while its tiny 0.05 mH voice-coil inductance needs no Zobel network.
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

    // All three ways use normal polarity (`+ / + / +`) because ideal LR4 branches sit at -180°
    // and +180° (360° ≡ 0° in-phase) at both crossover frequencies, summing constructively with
    // zero vertical lobe tilt. Driven at 20 V_rms (50 W @ 8 Ω) via 0.08 Ω speaker cable.
    Ok(MultiWayCrossover::three_way(
        20.0,
        0.08,
        CrossoverWay::normal("Woofer", woofer),
        CrossoverWay::normal("Midrange", mid),
        CrossoverWay::normal("Tweeter", tweeter),
    )?)
}

/// Returns the synthesized schematic label of the first passive component inside `stages`
/// matching the supplied predicate `pred`.
///
/// # Arguments
/// * `stages` - Ordered ladder stages belonging to a single crossover branch.
/// * `pred` - Predicate selecting the desired component kind or label pattern.
///
/// # Returns
/// Owned schematic label string of the first matching component.
///
/// # Errors
/// Returns an error if no component in `stages` satisfies `pred`.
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
    found.ok_or_else(|| "Matching component label not found in branch".into())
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
    _sweep: &filter_design_lsp::CrossoverSweepResult,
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
    sweep: &filter_design_lsp::CrossoverSweepResult,
) -> Result<(f64, f64), Box<dyn Error>> {
    Ok(sweep.min_impedance_point().unwrap_or((20.0, 0.0)))
}

/// Finds the peak RMS current of a labeled component across `20 Hz .. 20 kHz` using Brent
/// refinement (`fitting` feature).
///
/// # Arguments
/// * `xo` - Crossover network containing the component.
/// * `way_idx` - Zero-based branch index.
/// * `label` - Synthesized schematic label of the component.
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
