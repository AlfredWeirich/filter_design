//! Doubly terminated `50 Ω` passive Chebyshev Type I LC bandpass filter (`0.5 dB` ripple,
//! `N = 5`, `450 Hz .. 3.5 kHz`, `TSeriesFirst` ladder topology).
//!
//! Compares three progressive realism tiers on the same 10-element resonator ladder (five
//! series/shunt LC resonator stages):
//! - **Ideal (`Q = ∞`):** Lossless continuous synthesized component values.
//! - **E24 (lossless):** Components rounded to standard IEC 60063 E24 (±5%) preferred values.
//! - **E24 + losses:** Adds realistic inductor DC resistance (`R_DC = 0.35 Ω`) and quality factor
//!   (`Q_L = 45`) plus capacitor `ESR = 0.03 Ω` and dissipation factor (`tan δ = 0.001`).
//!
//! # Dashboard Layout (2x3 `cartesius` Grid)
//! 1. Rendered circuit schematic of the lossy E24 bandpass (`cartesius::RawImage`).
//! 2. Wideband transducer gain `S_21(f)` from `100 Hz` to `15 kHz` (linked group `"lc_f"`).
//! 3. Passband zoom (`350 Hz .. 4.5 kHz`) highlighting ripple shift and insertion loss.
//! 4. Dual-Y input impedance magnitude `|Z_in(f)|` and return loss `S_11(f)` (`"lc_f"`).
//! 5. Component-level thermal power dissipation `P_loss` in mW at `10 V_rms` source EMF (`"lc_f"`).
//! 6. Unwrapped transfer phase `∠H(f)` comparing ideal vs. lossy E24 networks (`"lc_f"`).
//!
//! The terminal additionally prints the ASCII schematic with bill of materials (BOM) and an
//! Ideal-vs-E24 component deviation table.
//!
//! # Usage
//! - Interactive window: `cargo run --release -p filter_design_lsp --example 01_lc_losses_and_eseries --features schematic`
//! - Open in browser:    `cargo run --release -p filter_design_lsp --example 01_lc_losses_and_eseries --features schematic -- --browser`
//! - Save static HTML:   `cargo run --release -p filter_design_lsp --example 01_lc_losses_and_eseries --features schematic -- --save-html <path>`
//! - Save SVG schematic: `cargo run --release -p filter_design_lsp --example 01_lc_losses_and_eseries --features schematic -- --save-svg <path>`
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
    ESeries, FilterBand, FilterFamily, LcFilter, LcTopology, PassiveComponent, TerminationSpec,
    log_freq_grid,
};
use num_complex::Complex64;

/// Window title and HTML document heading for the passive LC loss comparison dashboard.
const TITLE: &str = "Filter Design - Passive LC Filter: Ideal vs. E24 vs. Losses";

/// Synthesizes ideal, E24-quantized, and lossy E24 bandpass filters, prints the ASCII schematic
/// and BOM deviation table, evaluates S-parameters and thermal dissipation, and dispatches the
/// 2x3 `cartesius` dashboard or requested SVG/HTML export.
///
/// # Returns
/// `Ok(())` once the interactive window closes or the requested file export finishes.
///
/// # Errors
/// Returns an error if ladder synthesis, E-series quantization, loss injection, AC simulation,
/// schematic rendering, chart setup, or output dispatch fails.
fn main() -> Result<(), Box<dyn Error>> {
    // Classic doubly terminated 50 Ω RF/measurement system impedance (R_s = R_L = 50 Ω).
    // Equal terminations allow maximum power transfer at passband peaks (S_21 = 0 dB) and,
    // by Orchard's theorem, give zero first-order passband sensitivity to element tolerances.
    let term = TerminationSpec::DoublyTerminated {
        source_ohm: 50.0,
        load_ohm: 50.0,
    };
    // Bandpass target covering roughly three octaves (geometric center f_0 ≈ 1.255 kHz).
    let band = FilterBand::Bandpass {
        low_hz: 450.0,
        high_hz: 3_500.0,
    };

    // Synthesize three progressive realism tiers from the same 5th-order Chebyshev Type I
    // prototype (0.5 dB passband ripple). The lowpass-to-bandpass transformation doubles the
    // element count from 5 prototype reactances to 10 elements (5 coupled LC resonator branches).
    // `TSeriesFirst` starts the ladder with a series LC resonator so out-of-band input impedance
    // rises toward open circuit rather than shorting the source.
    let ideal = LcFilter::design(
        FilterFamily::Chebyshev1 { ripple_db: 0.5 },
        5,
        band,
        term,
        LcTopology::TSeriesFirst,
    )?;
    // Tier 2: Snap continuous values to IEC 60063 E24 (±5% spacing, ~±2.5% worst-case rounding).
    // Rounding slightly detunes individual LC resonators and breaks ideal equiripple symmetry.
    let e24 = ideal.quantized(ESeries::E24)?;
    // Tier 3: Inject parasitic losses into the quantized network:
    // - Inductors: R_DC = 0.35 Ω (copper winding resistance, dominant at low frequency) plus
    //   finite Q_L = 45 (frequency-dependent core/AC proximity loss).
    // - Capacitors: ESR = 0.03 Ω plus dielectric dissipation factor tan(δ) = 0.001.
    // Finite Q adds broadband insertion loss and rounds the sharp passband corners where
    // group delay and stored reactive energy peak.
    let e24_lossy = e24
        .clone()
        .with_inductor_losses(0.35, Some(45.0))?
        .with_capacitor_losses(0.03, 0.001)?;

    // Print ASCII circuit diagram and bill-of-materials quantization deviations to stdout.
    println!("{}", e24_lossy.to_ascii_schematic());
    println!("=== Ideal vs. E24 Comparison (Chebyshev I BP, N = 5, 450..3500 Hz, 50 Ω) ===");
    println!(
        "{:<14} {:>14} {:>14} {:>9}",
        "Component", "Ideal", "E24", "Dev."
    );
    // Walk both ladders stage-by-stage in lockstep to pair each ideal element with its E24 twin.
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
            // Signed percentage error shows which resonators shifted most under E24 snapping.
            let pct = 100.0 * (v_q - v_id) / v_id;
            // Scale SI Henries -> mH and Farads -> µF for human-readable audio-band values.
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

    // Use logarithmically spaced frequency grids so Bode plots have uniform density per decade:
    // a wideband grid for full stopband skirts and a dense passband grid for ripple/corner detail.
    let freqs = log_freq_grid(100.0, 15_000.0, 320)?;
    let pass_freqs = log_freq_grid(350.0, 4_500.0, 260)?;

    // Helper closure evaluating transducer gain S_21(f) in dB (normalized to available source
    // power, so 0 dB represents lossless conjugate match at equal 50 Ω terminations), clamped
    // to keep deep stopband notches from compressing the Y-axis.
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

    // Panel 1: Rasterized schematic view embedded directly inside the `cartesius` dashboard,
    // making the alternating series/shunt LC resonator ladder and loss annotations immediately visible.
    let c_schematic = RawImage::try_new(
        "1. Schematic: E24 LC Bandpass (Lossy)",
        1200,
        720,
        e24_lossy.render_schematic_rgb(1200, 720, true)?,
    )?;

    // Panel 2: Wideband transmission S_21(f) across stopbands and passband.
    // Compares skirt steepness and passband drop across all three realism tiers; linked to
    // group `"lc_f"` so zooming/panning in frequency stays synchronized across panels 2, 4, 5, 6.
    let c_wide = SingleChart::new("2. Transmission S₂₁(f) - Wideband")
        .series(vec![
            s21_series("Ideal (Q = ∞)", &ideal, &freqs, [102, 187, 106]),
            s21_series("E24 (lossless)", &e24, &freqs, [66, 165, 245]),
            s21_series("E24 + losses (Q_L=45)", &e24_lossy, &freqs, [239, 83, 80]),
        ])
        .log_scale(true, false)
        .try_with_x_range(100.0, 15_000.0)?
        .try_with_y_range(-75.0, 2.0)?
        .x_label("Frequency")
        .y_label("S₂₁")
        .with_x_tick_format(TickFormat::si(0, "Hz"))
        .with_y_tick_format(TickFormat::unit_fixed(0, " dB"))
        .with_legend_position(LegendPosition::LowerLeft)
        .with_linked_x_group("lc_f");

    // Panel 3: Passband zoom exposing finite-Q corner rounding and E24 ripple perturbation.
    // Separates two real-world degradations: E24 quantization tilts/shifts the 0.5 dB ripple
    // peaks (blue vs. green), while finite inductor Q pulls the entire curve down and rounds
    // off the 450 Hz and 3.5 kHz band edges (red).
    let c_zoom = SingleChart::new("3. Passband Zoom (Ripple & Insertion Loss)")
        .series(vec![
            s21_series("Ideal", &ideal, &pass_freqs, [102, 187, 106]),
            s21_series("E24 (lossless)", &e24, &pass_freqs, [66, 165, 245]),
            s21_series("E24 + losses", &e24_lossy, &pass_freqs, [239, 83, 80]),
        ])
        .log_scale(true, false)
        .try_with_x_range(350.0, 4_500.0)?
        .try_with_y_range(-3.5, 0.5)?
        .x_label("Frequency")
        .y_label("S₂₁")
        .with_x_tick_format(TickFormat::si(0, "Hz"))
        .with_y_tick_format(TickFormat::unit_fixed(1, " dB"))
        .with_legend_position(LegendPosition::LowerLeft);

    // Panel 4: Input impedance magnitude |Z_in(f)| and reflection S_11(f) on a secondary Y-axis.
    // Inside the passband, a well-matched filter hovers near 50 Ω with deep return-loss notches
    // (S_11 << -10 dB). Outside the passband, the series-first input becomes highly reactive
    // (|Z_in| climbs steeply, clamped at 250 Ω for readability) and reflects most incident power
    // (S_11 -> 0 dB); finite losses prevent S_11 from reaching 0 dB and damp sharp impedance peaks.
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
        "S₁₁ (E24 lossy, right)",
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

    let c_imp = SingleChart::new("4. Input Impedance |Z_in(f)| & Reflection S₁₁(f)")
        .series(vec![
            zin_series("|Z_in| Ideal", &ideal, [102, 187, 106]),
            zin_series("|Z_in| E24 lossy", &e24_lossy, [239, 83, 80]),
            s11_lossy,
        ])
        .log_scale(true, false)
        .try_with_x_range(100.0, 15_000.0)?
        .x_label("Frequency")
        .y_label("|Z_in|")
        .y2_label("S₁₁")
        .with_x_tick_format(TickFormat::si(0, "Hz"))
        .with_y_tick_format(TickFormat::unit_fixed(0, " Ω"))
        .with_y2_tick_format(TickFormat::unit_fixed(0, " dB"))
        .with_legend_position(LegendPosition::UpperRight)
        .with_linked_x_group("lc_f");

    // Panel 5: Thermal power dissipation per component at 10 V_rms source EMF.
    // Each AC snapshot solves the ladder's exact nodal voltages and branch currents so real
    // power loss P = Re(V * I*) = |I|^2 * R_eff(f) is tracked per element. Circulating resonator
    // currents (and thus I^2 * R dissipation) peak sharply near the passband edges where group
    // delay is highest; inductors typically dominate total heating over low-tan(δ) capacitors.
    let v_src = Complex64::new(10.0, 0.0);
    let labels = e24_lossy.component_labels();
    let palette = [
        [239, 83, 80],
        [255, 167, 38],
        [66, 165, 245],
        [171, 71, 188],
        [102, 187, 106],
    ];
    // Focus on the lossiest elements: inductors (`*_L`) plus the first and center resonators.
    let tracked: Vec<String> = labels
        .iter()
        .filter(|l| l.ends_with("_L") || l.starts_with("S1_") || l.starts_with("S3_"))
        .take(palette.len())
        .cloned()
        .collect();

    let mut loss_buckets: Vec<Vec<PointData>> = vec![Vec::with_capacity(freqs.len()); tracked.len()];
    let mut total_loss_pts = Vec::with_capacity(freqs.len());
    for &hz in &freqs {
        // Full AC nodal simulation at this frequency yields total and per-component dissipation.
        let snap = e24_lossy.simulate_ac_hz(hz, v_src)?;
        // Convert watts -> milliwatts for readable scaling at 10 V_rms into 50 Ω (0.5 W max avail.).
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
            "Total losses P_loss",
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

    let c_loss = SingleChart::new("5. Thermal Component Losses @ 10 V_rms (E24 Lossy)")
        .series(loss_series)
        .log_scale(true, false)
        .try_with_x_range(100.0, 15_000.0)?
        .x_label("Frequency")
        .y_label("Power Loss")
        .with_x_tick_format(TickFormat::si(0, "Hz"))
        .with_y_tick_format(TickFormat::unit_fixed(0, " mW"))
        .with_legend_position(LegendPosition::UpperRight)
        .with_linked_x_group("lc_f");

    // Panel 6: Unwrapped transfer-function phase comparing ideal vs. lossy E24 realizations.
    // Raw `arg(H)` wraps modulo 360°; unwrapping exposes continuous phase progression whose
    // negative slope is group delay (τ_g = -dφ/dω). Notice how finite-Q damping slightly
    // softens the steep phase transitions right at the 450 Hz and 3.5 kHz passband edges.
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
    let c_phase = SingleChart::new("6. Unwrapped Phase Response ∠H(f)")
        .series(vec![
            phase_series("Ideal", &ideal, [102, 187, 106]),
            phase_series("E24 lossy", &e24_lossy, [239, 83, 80]),
        ])
        .log_scale(true, false)
        .try_with_x_range(100.0, 15_000.0)?
        .x_label("Frequency")
        .y_label("Phase")
        .with_x_tick_format(TickFormat::si(0, "Hz"))
        .with_y_tick_format(TickFormat::unit_fixed(0, "°"))
        .with_legend_position(LegendPosition::LowerLeft)
        .with_linked_x_group("lc_f");

    // Arrange all six panels into a 2x3 dark-theme dashboard and export/display per CLI flags.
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

    // Pre-generate the vector SVG schematic (dark theme = true) in case `--save-svg` is passed.
    let svg_opt = e24_lossy.to_svg_schematic(true);
    dispatch_output(TITLE, grid, Some(&svg_opt))
}

/// Extracts the schematic label, raw SI value, and base unit string (`"H"`, `"F"`, or `"Ω"`)
/// from a [`PassiveComponent`].
///
/// # Arguments
/// * `c` - Reference to the synthesized passive component.
///
/// # Returns
/// A tuple `(label, value_si, unit)` suitable for BOM comparison formatting.
fn component_value_and_unit(c: &PassiveComponent) -> (String, f64, &'static str) {
    match c {
        PassiveComponent::Inductor(l) => (l.label.clone(), l.henry, "H"),
        PassiveComponent::Capacitor(cap) => (cap.label.clone(), cap.farad, "F"),
        PassiveComponent::Resistor { label, ohm } => (label.clone(), *ohm, "Ω"),
    }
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
    // CLI flag precedence: `--save-svg` > `--save-html` > `--browser` > native interactive GUI.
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
