//! End-to-end non-linear least-squares system identification and constrained crossover
//! optimization powered by `chifit` (requires the default `fitting` feature).
//!
//! # Workflow
//! - **Part A — Driver Identification & Zobel Compensation:**
//!   1. Generates a synthetic noisy complex impedance sweep (`1.5%` Gaussian noise on Re and Im)
//!      for an electro-mechanical woofer model.
//!   2. Computes a parameter-free initial guess via `guess_driver_from_measurement` and runs a
//!      5-parameter complex Levenberg-Marquardt fit (`fit_driver_impedance`) returning `1σ`
//!      uncertainties and reduced chi-squared (`χ²_ν`).
//!   3. Tunes a 2-parameter high-frequency RC Zobel network (`tune_zobel`) to flatten the
//!      voice-coil inductance rise, plotted on both Bode and Nyquist (`Re(Z)` vs. `-Im(Z)`) charts.
//! - **Part B — Constrained 3-Way Crossover Optimization:**
//!   Starts from a lossy E12-quantized 3-way `LR4` crossover loaded by real reactive drivers and
//!   frees all 16 reactive L/C crossover elements (`ParamSelector::REACTIVE`, keeping Zobel loads
//!   fixed) using `optimize_crossover` to flatten the complex acoustic sum (`150 Hz .. 8 kHz`)
//!   while enforcing a soft minimum input-impedance floor (`|Z_in(f)| >= 3.0 Ω` across
//!   `20 Hz .. 20 kHz`).
//!
//! # Dashboard Layout (2x3 `cartesius` Grid)
//! 1. Driver impedance Bode plot (`|Z(f)| ± 1σ` and phase `∠Z(f)`).
//! 2. Nyquist impedance locus (`Re(Z)` vs. `-Im(Z)`): measured, free driver fit, and Zobel-loaded.
//! 3. 3-way complex acoustic sum: E12 starting values vs. `chifit`-optimized (`"opt_f"`).
//! 4. Total input impedance before vs. after optimization against the `3.0 Ω` floor (`"opt_f"`).
//! 5. Rendered schematic BEFORE optimization (E12 starting values).
//! 6. Rendered schematic AFTER optimization (`chifit`-tuned values).
//!
//! # Usage
//! - Interactive window: `cargo run --release -p filter_design_lsp --example 05_chifit_driver_and_crossover_opt --features "fitting schematic"`
//! - Open in browser:    `cargo run --release -p filter_design_lsp --example 05_chifit_driver_and_crossover_opt --features "fitting schematic" -- --browser`
//! - Save static HTML:   `cargo run --release -p filter_design_lsp --example 05_chifit_driver_and_crossover_opt --features "fitting schematic" -- --save-html <path>`
//! - Save SVG schematic: `cargo run --release -p filter_design_lsp --example 05_chifit_driver_and_crossover_opt --features "fitting schematic" -- --save-svg <path>`
//!
//! # Expected Output
//! The terminal shows an ASCII schematic and bill of materials plus numeric comparison tables
//! (see the `println!` calls below), then the 2x3 dashboard is opened or exported. `--save-html`
//! and `--save-svg` print a `Saved ...: <path>` confirmation line instead of opening a window.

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

/// Window title and HTML document heading for the `chifit` identification and optimization dashboard.
const TITLE: &str = "Filter Design - chifit Driver Identification & 3-Way Crossover Optimization";

/// Deterministic 64-bit linear congruential generator (LCG) with Box-Muller Gaussian sampling
/// used to produce reproducible synthetic impedance measurement noise without extra crates.
struct Lcg(u64);

impl Lcg {
    /// Advances the internal LCG state and returns a uniformly distributed sample in `(0, 1)`.
    ///
    /// # Returns
    /// Pseudo-random `f64` strictly inside `(0.0, 1.0)` (safe for `.ln()` in Box-Muller).
    fn uniform(&mut self) -> f64 {
        // Knuth/MMIX 64-bit LCG constants; use upper 53 bits for full IEEE-754 mantissa precision
        // and add +0.5 so the output stays strictly inside (0, 1) (never 0.0 -> safe for ln()).
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    /// Draws a standard normal sample `N(0, 1)` using the Box-Muller transform.
    ///
    /// # Returns
    /// Pseudo-random Gaussian deviate with zero mean and unit variance.
    fn normal(&mut self) -> f64 {
        // Polar Box-Muller transform converts two independent uniform draws into an exact N(0, 1).
        let u1 = self.uniform();
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (TAU * u2).cos()
    }
}

/// Runs Part A (driver impedance identification and Zobel tuning) and Part B (16-parameter E12
/// 3-way crossover optimization), prints parameter and ripple tables, and displays or exports the
/// 2x3 `cartesius` dashboard.
///
/// # Returns
/// `Ok(())` once the interactive window closes or the requested file export finishes.
///
/// # Errors
/// Returns an error if driver fitting, Zobel tuning, crossover construction or optimization,
/// extrema evaluation, schematic rendering, chart setup, or output dispatch fails.
fn main() -> Result<(), Box<dyn Error>> {
    // ------------------------------------------------------------------------
    // Part A: Synthetic driver impedance measurement & 5-parameter chifit
    // ------------------------------------------------------------------------
    // Ground-truth electro-mechanical woofer model: DC resistance R_e = 6.2 Ω, voice-coil
    // inductance L_e = 1.2 mH, plus parallel RLC motional resonance at f_s = 38 Hz
    // (derived from Thiele-Small Q_ms = 4.2, Q_es = 0.38 -> R_es, L_ces, C_mes).
    let true_res = DriverResonance::from_thiele_small(6.2, 38.0, 4.2, 0.38)?;
    let true_driver = SpeakerDriverLoad::new(6.2, 1.2e-3, Some(true_res))?;
    let meas_freqs = log_freq_grid(10.0, 20_000.0, 80)?;
    let mut rng = Lcg(20_261_226);

    // Simulate a noisy impedance-analyzer sweep by adding 1.5% relative complex Gaussian noise
    // (scaled by |Z(ω)|) independently to the real and imaginary impedance channels.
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

    // Step 1: Extract a heuristic initial guess directly from the noisy sweep (DC floor -> R_e,
    // resonance peak/bandwidth -> motional RLC, high-frequency slope -> L_e) so the non-linear
    // solver starts inside the global basin of attraction.
    // Step 2: Run 5-parameter complex Levenberg-Marquardt (`chifit`) to recover parameters,
    // covariance-derived 1σ uncertainties, and reduced chi-squared (χ²_ν ≈ 1 indicates a good fit).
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

    println!(
        "=== Part A: 5-Parameter Driver Fit (1.5% measurement noise, χ²_ν = {:.3}, dof = {}) ===",
        fit.reduced_chi_squared, fit.dof
    );
    for (name, scale, unit, idx) in [
        ("R_e  ", 1.0, "Ω", 0usize),
        ("L_e  ", 1e3, "mH", 1),
        ("R_es ", 1.0, "Ω", 2),
        ("L_ces", 1e3, "mH", 3),
        ("C_mes", 1e6, "µF", 4),
    ] {
        println!(
            "  {name}: {:8.3} ± {:6.3} {unit:<2}  (true: {:8.3} {unit})",
            p[idx] * scale,
            fit.std_errors[idx] * scale,
            truth[idx] * scale
        );
    }
    if let Some(fs_fit) = fit.resonance_frequency_hz() {
        println!("  f_s  : {fs_fit:8.2} Hz  (true: 38.00 Hz)");
    }

    // Optimize a 2-parameter RC Zobel network against the high-frequency voice-coil inductance
    // only (passing `None` for resonance excludes the 38 Hz mechanical peak, which a simple RC
    // Zobel cannot cancel; an RLC notch would be needed to flatten f_s).
    let drv_no_res = SpeakerDriverLoad::new(fit.driver.re_ohm, fit.driver.le_henry, None)?;
    let zobel = tune_zobel(&drv_no_res, 500.0, 20_000.0, 60, None)?;
    println!(
        "\nZobel tuning (HF): R_z = {:.3} Ω, C_z = {:.2} µF | max. dev. {:.1}% -> {:.2}%",
        zobel.r_ohm,
        zobel.c_farad * 1e6,
        100.0 * zobel.max_rel_dev_before,
        100.0 * zobel.max_rel_dev_after
    );

    // Panel 1: Bode plot of |Z(f)| ± 1σ error bars and impedance phase ∠Z(f).
    // Visually verifies that the 5-parameter model tracks both the sharp 38 Hz motional peak
    // (phase zero-crossing) and the high-frequency inductive climb within measurement noise.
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

    let c_bode = SingleChart::new("1. Driver Impedance Fit (Bode |Z| ± 1σ & Phase)")
        .series(vec![
            Series::new(
                "Measured |Z| (±1σ)",
                SeriesStyle::Scatter {
                    radius: 2,
                    filled: true,
                    color: Some([176, 190, 197]),
                },
            )
            .with_points(meas_mag_pts),
            Series::new(
                "chifit model |Z|",
                SeriesStyle::Line {
                    width: 2,
                    color: Some([66, 165, 245]),
                },
            )
            .with_points(fit_mag_pts),
            Series::new(
                "Measured ∠Z (right)",
                SeriesStyle::Scatter {
                    radius: 2,
                    filled: true,
                    color: Some([255, 167, 38]),
                },
            )
            .on_secondary_y_axis()
            .with_points(meas_phase_pts),
            Series::new(
                "Model ∠Z (right)",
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
        .x_label("Frequency")
        .y_label("|Z(f)|")
        .y2_label("Phase")
        .with_x_tick_format(TickFormat::si(0, "Hz"))
        .with_y_tick_format(TickFormat::unit_fixed(0, " Ω"))
        .with_y2_tick_format(TickFormat::unit_fixed(0, "°"))
        .with_legend_position(LegendPosition::UpperRight);

    // Panel 2: Nyquist locus (Re(Z) vs. -Im(Z)), plotting the classic electro-mechanical
    // impedance circle of the f_s resonance together with the downward inductive tail (-Im(Z) < 0
    // for +jωL_e). Connecting the tuned RC Zobel in parallel — Z_total = (Z_d * Z_z) / (Z_d + Z_z)
    // — collapses that inductive tail back to a nearly pure resistance near Re(Z) ≈ R_e.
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

    let c_nyquist = SingleChart::new("2. Nyquist Locus (Free vs. Zobel-Compensated)")
        .series(vec![
            Series::new(
                "Measured Z(ω)",
                SeriesStyle::Scatter {
                    radius: 2,
                    filled: true,
                    color: Some([176, 190, 197]),
                },
            )
            .with_points(nyq_meas),
            Series::new(
                "Free driver (fit)",
                SeriesStyle::Line {
                    width: 2,
                    color: Some([66, 165, 245]),
                },
            )
            .with_points(nyq_free),
            Series::new(
                "With Zobel (chifit)",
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

    // ------------------------------------------------------------------------
    // Part B: Re-optimize 16 reactive L/C parts of a lossy E12 3-way crossover
    // ------------------------------------------------------------------------
    // Build a coarse E12-quantized (±10% preferred values), lossy 3-way LR4 seed using the fitted
    // woofer from Part A. Coarse quantization, inductor R_DC, and real reactive drivers introduce
    // noticeable passband ripple and impedance dips relative to ideal textbook LR4.
    let xo_before = build_e12_three_way(&fit.driver)?;
    // Expose all 16 filter inductors and capacitors as free optimization variables while keeping
    // the driver-mounted Zobel compensation networks fixed (`!label.starts_with("Zobel")`).
    let params_lc: Vec<_> = free_params(&xo_before, ParamSelector::REACTIVE)
        .into_iter()
        .filter(|p| !p.label.starts_with("Zobel"))
        .collect();

    // Configure the constrained non-linear least-squares objective (`chifit`):
    // - Flatten complex acoustic sum to 0 dB across 150 Hz .. 8 kHz (tight σ = 0.05 dB).
    // - Enforce a soft one-sided minimum input impedance floor |Z_in(f)| >= 3.0 Ω across the full
    //   audio band (20 Hz .. 20 kHz) with a stiff weight (σ = 0.005 Ω) so the optimizer cannot
    //   pull impedance dangerously low to chase flatness.
    // - `patience = 100` lets Levenberg-Marquardt traverse flat 16-D valleys without stopping early.
    let mut cfg = CrossoverOptConfig::new(log_freq_grid(150.0, 8_000.0, 36)?);
    cfg.sum_sigma_db = 0.05;
    cfg.z_min_ohm = Some(3.0);
    cfg.z_sigma_ohm = 0.005;
    cfg.z_freqs_hz = log_freq_grid(20.0, 20_000.0, 80)?;
    cfg.patience = 100;

    let opt = optimize_crossover(&xo_before, &params_lc, &cfg)?;
    let xo_after = &opt.crossover;

    // Evaluate continuous passband ripple and global impedance minimum (Brent-refined in ln(f))
    // before and after optimization to verify improvements between discrete optimization nodes.
    let rip_before = sum_response_ripple(&xo_before, 150.0, 8_000.0, 140)?;
    let rip_after = sum_response_ripple(xo_after, 150.0, 8_000.0, 140)?;
    let zmin_before = min_total_impedance(&xo_before, 20.0, 20_000.0, 200)?;
    let zmin_after = min_total_impedance(xo_after, 20.0, 20_000.0, 200)?;

    println!(
        "\n=== Part B: 3-Way Optimization ({} free L/C elements from E12 seed; evals = {}) ===",
        params_lc.len(),
        opt.evaluations
    );
    println!(
        "  Sum ripple (150 Hz..8 kHz):    {:.3} dB -> {:.3} dB",
        rip_before.ripple_db, rip_after.ripple_db
    );
    println!(
        "  Impedance min (20 Hz..20 kHz): {:.2} Ω @ {:.0} Hz -> {:.2} Ω @ {:.0} Hz",
        zmin_before.value, zmin_before.freq_hz, zmin_after.value, zmin_after.freq_hz
    );
    // Print initial -> tuned values along with relative 1σ sensitivity from the Jacobian covariance:
    // small `rel. 1σ` means the response is highly sensitive to that part (needs tight tolerance).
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

    // Panel 3: Acoustic sum before vs. after optimization (linked frequency group "opt_f").
    // Demonstrates how re-tuning the 16 reactive L/C elements absorbs E12 quantization errors,
    // inductor resistance losses, and real driver impedance variations back toward a flat 0 dB sum.
    let c_sum = SingleChart::new("3. 3-Way Sum: E12 Textbook vs. chifit-Optimized")
        .series(vec![
            Series::new(
                "0 dB target",
                SeriesStyle::Line {
                    width: 1,
                    color: Some([120, 144, 156]),
                },
            )
            .with_points([PointData::new(50.0, 0.0), PointData::new(16_000.0, 0.0)]),
            Series::new(
                "Before (E12 seed)",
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
                "After (chifit-opt.)",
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
                "Midrange (opt.)",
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
        .x_label("Frequency")
        .y_label("Level")
        .with_x_tick_format(TickFormat::si(0, "Hz"))
        .with_y_tick_format(TickFormat::unit_fixed(0, " dB"))
        .with_legend_position(LegendPosition::LowerRight)
        .with_linked_x_group("opt_f");

    // Panel 4: Total input impedance before vs. after optimization against the 3.0 Ω floor.
    // Confirms that flattening the acoustic sum respected the amplifier-safety impedance constraint
    // across the entire band rather than creating an unacceptably low impedance trough.
    let c_imp = SingleChart::new("4. Total Impedance Before vs. After & 3.0 Ω Floor")
        .series(vec![
            Series::new(
                "3.0 Ω floor",
                SeriesStyle::Line {
                    width: 1,
                    color: Some([255, 167, 38]),
                },
            )
            .with_points([PointData::new(50.0, 3.0), PointData::new(16_000.0, 3.0)]),
            Series::new(
                "Before |Z_in|",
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
                "After |Z_in|",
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
        .x_label("Frequency")
        .y_label("|Z_in,total|")
        .with_x_tick_format(TickFormat::si(0, "Hz"))
        .with_y_tick_format(TickFormat::unit_fixed(1, " Ω"))
        .with_legend_position(LegendPosition::UpperRight)
        .with_linked_x_group("opt_f");

    // Panels 5 & 6: Before-and-after rasterized circuit schematics for side-by-side inspection
    // of how each inductor and capacitor value shifted from its E12 starting seed.
    let c_schem_before = RawImage::try_new(
        "5. Schematic BEFORE (E12 Seed Values)",
        1360,
        880,
        xo_before.render_schematic_rgb(1360, 880, true)?,
    )?;
    let c_schem_after = RawImage::try_new(
        "6. Schematic AFTER (chifit-Optimized)",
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

/// Builds the E12-quantized, lossy 3-way `LR4` crossover used as the optimization seed, using
/// the fitted woofer load model from Part A together with realistic midrange and tweeter drivers.
///
/// # Arguments
/// * `woofer_drv` - Fitted [`SpeakerDriverLoad`] for the woofer branch (must have `Le > 0`).
///
/// # Returns
/// Configured [`MultiWayCrossover`] ready for `optimize_crossover`.
///
/// # Errors
/// Returns an error if a driver lacks voice-coil inductance for Zobel synthesis or if LC design,
/// quantization, loss injection, or crossover assembly fails.
fn build_e12_three_way(woofer_drv: &SpeakerDriverLoad) -> Result<MultiWayCrossover, Box<dyn Error>> {
    // Voltage-source drive (R_s = 0 Ω into 8 Ω nominal load) representing a solid-state amplifier.
    let term = TerminationSpec::VoltageSource { load_ohm: 8.0 };

    // Woofer branch: uses the Part-A fitted driver model with a coarse E12-quantized LR4 lowpass,
    // realistic inductor/capacitor losses, and Zobel compensation for its 1.2 mH inductance.
    let (wz_r, wz_c) = woofer_drv
        .recommended_zobel()
        .ok_or("Woofer requires inductance Le > 0")?;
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

    // Midrange branch: cascaded E12 LR4 bandpass (450 Hz .. 3.5 kHz) + losses + Zobel network.
    // No L-pad is inserted here so all three branches target a nominal 0 dB acoustic sum.
    let mid_drv = SpeakerDriverLoad::new(
        6.8,
        0.35e-3,
        Some(DriverResonance::from_thiele_small(6.8, 110.0, 3.6, 0.48)?),
    )?;
    let (mz_r, mz_c) = mid_drv
        .recommended_zobel()
        .ok_or("Midrange requires inductance Le > 0")?;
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

    // Tweeter branch: E12 LR4 highpass (3.5 kHz) + losses; tiny L_e = 0.05 mH needs no Zobel.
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

    // Normal polarity (`+ / + / +`) across all three ways for 4th-order LR4 in-phase summation,
    // driven at 20 V_rms through 0.08 Ω speaker-cable resistance.
    Ok(MultiWayCrossover::three_way(
        20.0,
        0.08,
        CrossoverWay::normal("Woofer", woofer),
        CrossoverWay::normal("Midrange", mid),
        CrossoverWay::normal("Tweeter", tweeter),
    )?)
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
