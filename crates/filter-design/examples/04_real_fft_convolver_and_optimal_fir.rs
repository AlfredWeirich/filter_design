//! Demonstration of the v0.4.2 **real-valued FFT (`RealFftPlan`)**, **real-FFT overlap-save
//! convolver (`FirConvolver`)**, and **optimal FIR filter synthesis** (`remez`, `firls`, and
//! homomorphic `to_minimum_phase`).
//!
//! # What This Example Covers
//! 1. **Optimal FIR Design Comparison (`f_s = 48 kHz`):** Designs three lowpass filters for the
//!    same steep tolerance mask (`f_pass = 2.0 kHz`, `f_stop = 2.6 kHz`, `0.2 dB` passband
//!    ripple, `70 dB` stopband attenuation):
//!    - **Kaiser Windowed-Sinc** ([`FirFilter::design_from_mask`]): simple closed-form baseline,
//!      needs the highest tap count.
//!    - **Parks-McClellan / Remez Equiripple** ([`FirFilter::design_remez_from_mask`]): optimal
//!      minimax (`L_∞`) design that meets the identical mask with roughly 35–40% fewer taps.
//!    - **Weighted Least Squares (`firls`)** ([`FirFilter::design_ls`]): minimizes integrated
//!      `L_2` stopband energy at the same tap count as Remez (slightly higher band-edge ripple,
//!      faster sidelobe decay away from the transition band).
//! 2. **Linear-Phase vs. Minimum-Phase Transformation ([`FirFilter::to_minimum_phase`]):**
//!    Converts the symmetric linear-phase Remez filter into a minimum-phase filter with the exact
//!    same magnitude response `|H(e^{jω})|` while concentrating impulse energy near `n = 0` to
//!    minimize group delay for real-time audio / control loops.
//! 3. **Real-FFT Overlap-Save Convolution ([`FirConvolver`]):** Streams a multi-tone test signal
//!    (`600 Hz` + `1.6 kHz` passband tones, `4.5 kHz` + `11 kHz` stopband tones) in irregular
//!    prime-sized chunks through the `N/2`-packed real-FFT [`FirConvolver`], verifies bit-exact
//!    equivalence (`< 1e-12`) against direct time-domain [`filter_design::StreamingFir`], and
//!    benchmarks `FirConvolver` vs. direct convolution on a `513`-tap filter over `65 536` samples.
//! 4. **Direct Allocation-Free Real-FFT Pattern ([`RealFftPlan`]):** Demonstrates the low-level
//!    `rfft` + `1 / N`-pre-scaled kernel spectrum + `irfft_unscaled` fast-convolution pattern
//!    (avoiding a per-block scaling loop in the hot path) and uses [`RealFftPlan::rfft`] to
//!    compute the Hann-windowed input/output power spectra plotted in Panel 3.
//!
//! # Dashboard Layout (2x2 `cartesius` Grid)
//! 1. **Optimal FIR Magnitude Comparison:** Kaiser vs. Remez vs. `firls` vs. Minimum-Phase Remez
//!    with the `70 dB` stopband mask guide (`"opt_f"`).
//! 2. **Impulse Response Comparison:** Linear-phase Remez (symmetric peak at `(M - 1) / 2`) vs.
//!    minimum-phase Remez (energy front-loaded near `n = 0`).
//! 3. **Real-FFT Input vs. Filtered Spectrum (`RealFftPlan::rfft`):** Shows the two passband
//!    tones preserved at `0 dB` loss and the two stopband tones attenuated by `> 70 dB` (`"opt_f"`).
//! 4. **Time-Domain Zoom (Linear-Phase vs. Minimum-Phase `FirConvolver`):** Highlights both the
//!    suppression of the high-frequency tones and the dramatically lower latency of minimum-phase.
//!
//! # Usage
//! - Interactive window: `cargo run --release -p filter_design --example 04_real_fft_convolver_and_optimal_fir`
//! - Open in browser:    `cargo run --release -p filter_design --example 04_real_fft_convolver_and_optimal_fir -- --browser`
//! - Save static HTML:   `cargo run --release -p filter_design --example 04_real_fft_convolver_and_optimal_fir -- --save-html <path>`
//!
//! No extra Cargo features are required (`cartesius` is a dev-dependency).
//!
//! # Expected Console Output
//! ```text
//! === 1. Optimal FIR Mask Design (LP 2.0 / 2.6 kHz, 0.2 dB / 70 dB @ 48000 Hz) ===
//!   Kaiser windowed-sinc:  357 taps (β = 6.92, linear-phase delay = 178.0 samples)
//!   Parks-McClellan Remez: 225 taps (est. 225, 37.0% fewer taps than Kaiser, delay = 112.0 samples)
//!   Weighted LS (firls):   225 taps (same length as Remez, L2-optimal stopband energy)
//!   Minimum-phase Remez:   225 taps (passband |H| diff vs. linear-phase <= 0.0000 dB)
//!
//! === 2. Standalone RealFftPlan (N = 16, 9 Hermitian bins) ===
//!   rfft + pre-scaled 1/N kernel + irfft_unscaled max error vs. direct: 1.110e-16
//!
//! === 3. Streaming Real-FFT FirConvolver Verification ===
//!   Remez (225 taps, fft_size = 1024, block_step = 800): max error vs. StreamingFir = 9.992e-16
//!   Benchmark (513 taps, 65536 samples): StreamingFir = 9.48 ms | FirConvolver (RealFFT) = 0.52 ms (18.1x faster)
//! ```
//! *(Benchmark timings vary by CPU and build profile; run with `--release` for realistic speedups.)*
//! Afterwards the 2x2 dashboard opens (or `Saved HTML: <path>` / `Opened in browser: <path>`
//! is printed when a flag is used).

use core::f64::consts::TAU;
use std::error::Error;
use std::time::Instant;

use cartesius::{
    ChartTheme, GridItem, LegendPosition, MultiChart, PointData, Series, SeriesStyle, SingleChart,
    TickFormat, run_static,
};
use filter_design::math::fft::RealFftPlan;
use filter_design::{
    BandEdgesSpec, FilterMaskSpec, FirBandSpec, FirConvolver, FirFilter, FirWindow,
};
use num_complex::Complex64;

/// Window title and HTML document heading for the real-FFT and optimal FIR dashboard.
const TITLE: &str = "Filter Design - RealFftPlan, Overlap-Save FirConvolver & Optimal FIR (Remez / firls)";

/// Audio sample rate in Hz used across all filter designs and spectral plots.
const FS: f64 = 48_000.0;

/// Runs the optimal FIR synthesis comparison, minimum-phase conversion, standalone `RealFftPlan`
/// fast-convolution verification, streaming `FirConvolver` benchmark, and 2x2 `cartesius` output.
///
/// # Returns
/// `Ok(())` once the dashboard closes or the requested HTML export succeeds.
///
/// # Errors
/// Returns an error if filter design, FFT planning, convolution, chart setup, or output fails.
fn main() -> Result<(), Box<dyn Error>> {
    // ------------------------------------------------------------------------
    // Step 1: Steep lowpass mask — compare Kaiser, Parks-McClellan (Remez), and firls
    // ------------------------------------------------------------------------
    // Narrow transition width (600 Hz at fs = 48 kHz -> Δf / fs = 0.0125) and deep 70 dB stopband
    // clearly expose the tap-count advantage of equiripple Remez over windowed-sinc designs.
    let mask = FilterMaskSpec {
        edges: BandEdgesSpec::Lowpass {
            pass_hz: 2_000.0,
            stop_hz: 2_600.0,
        },
        gpass_db: 0.2,
        gstop_db: 70.0,
        sample_rate_hz: Some(FS),
    };

    // Baseline 1: Closed-form Kaiser windowed-sinc (verified against exact band edges).
    let (kaiser_est, fir_kaiser) = FirFilter::design_from_mask(&mask)?;

    // Optimal minimax (L_∞): Parks-McClellan / Remez exchange distributes error uniformly across
    // both passband and stopband, typically saving 30–40% taps compared to Kaiser.
    let (remez_est, fir_remez) = FirFilter::design_remez_from_mask(&mask)?;

    // Weighted least squares (L_2) at the exact same tap count as Remez:
    // Give the stopband a higher weight (10.0 vs. 1.0) to match the tight 70 dB stopband spec.
    let ls_bands = [
        FirBandSpec::passband(0.0, 2_000.0, 1.0),
        FirBandSpec::stopband(2_600.0, 0.5 * FS, 10.0),
    ];
    let fir_ls = FirFilter::design_ls(fir_remez.num_taps(), &ls_bands, FS)?;

    // Homomorphic cepstrum minimum-phase conversion:
    // Keeps |H(e^{jω})| identical while shifting zeros from outside the unit circle inside,
    // front-loading the impulse response to achieve the lowest physically possible latency.
    let fir_min_phase = fir_remez.to_minimum_phase()?;

    // Verify that `to_minimum_phase` preserves the passband/stopband magnitude response.
    let mut max_mag_diff_db = 0.0_f64;
    for k in 1..400 {
        let f = 20.0 + (2_000.0 - 20.0) * (k as f64) / 399.0;
        let db_lin = fir_remez.magnitude_db_hz(f, FS)?;
        let db_min = fir_min_phase.magnitude_db_hz(f, FS)?;
        max_mag_diff_db = max_mag_diff_db.max((db_lin - db_min).abs());
    }

    let tap_savings_pct =
        100.0 * (1.0 - (fir_remez.num_taps() as f64) / (fir_kaiser.num_taps() as f64));
    println!("=== 1. Optimal FIR Mask Design (LP 2.0 / 2.6 kHz, 0.2 dB / 70 dB @ {FS:.0} Hz) ===");
    println!(
        "  Kaiser windowed-sinc:  {:>3} taps (β = {:.2}, linear-phase delay = {:.1} samples)",
        fir_kaiser.num_taps(),
        kaiser_est.beta,
        0.5 * (fir_kaiser.order() as f64)
    );
    println!(
        "  Parks-McClellan Remez: {:>3} taps (est. {}, {:.1}% fewer taps than Kaiser, delay = {:.1} samples)",
        fir_remez.num_taps(),
        remez_est.num_taps,
        tap_savings_pct,
        0.5 * (fir_remez.order() as f64)
    );
    println!(
        "  Weighted LS (firls):   {:>3} taps (same length as Remez, L2-optimal stopband energy)",
        fir_ls.num_taps()
    );
    println!(
        "  Minimum-phase Remez:   {:>3} taps (passband |H| diff vs. linear-phase <= {:.4} dB)",
        fir_min_phase.num_taps(),
        max_mag_diff_db
    );

    // ------------------------------------------------------------------------
    // Step 2: Standalone `RealFftPlan` fast-convolution pattern (rfft + pre-scaled 1/N + irfft_unscaled)
    // ------------------------------------------------------------------------
    // Demonstrates how to build a custom zero-allocation block convolver directly on top of
    // `RealFftPlan` without external FFT crates:
    //   1. Choose power-of-two `N >= block_len + kernel_len - 1` to prevent circular wrap-around.
    //   2. Precompute `H[0..=N/2] = rfft(zero_padded_kernel)` and fold `1 / N` into `H` once.
    //   3. In the hot path: `rfft(padded_block)` -> `N/2 + 1` complex multiplies -> `irfft_unscaled`.
    let kernel = [0.25, -0.5, 0.75, 0.125, -0.25];
    let block = [1.0, -0.5, 0.25, 2.0, -1.5, 0.75, 0.5, -0.25];
    let linear_len = block.len() + kernel.len() - 1;
    let fft_n = linear_len.next_power_of_two(); // 16 >= 12 -> zero circular aliasing
    let rfft_plan = RealFftPlan::new(fft_n)?;

    let mut padded_h = vec![0.0_f64; fft_n];
    padded_h[..kernel.len()].copy_from_slice(&kernel);
    let mut h_spec = vec![Complex64::new(0.0, 0.0); rfft_plan.spectrum_len()];
    rfft_plan.rfft(&padded_h, &mut h_spec)?;

    // Fold the `1 / N` inverse-FFT normalization into `h_spec` once during setup.
    let inv_n = 1.0 / (fft_n as f64);
    for bin in &mut h_spec {
        *bin *= inv_n;
    }

    // Hot path: forward R2C, Hermitian spectral product, unscaled C2R (zero allocations).
    let mut padded_x = vec![0.0_f64; fft_n];
    padded_x[..block.len()].copy_from_slice(&block);
    let mut x_spec = vec![Complex64::new(0.0, 0.0); rfft_plan.spectrum_len()];
    rfft_plan.rfft(&padded_x, &mut x_spec)?;
    for (x_bin, &h_bin) in x_spec.iter_mut().zip(&h_spec) {
        *x_bin *= h_bin;
    }
    let mut fft_conv_out = vec![0.0_f64; fft_n];
    rfft_plan.irfft_unscaled(&mut x_spec, &mut fft_conv_out)?;

    // Verify exact agreement against direct linear convolution in the time domain.
    let mut max_rfft_err = 0.0_f64;
    for n in 0..linear_len {
        let mut direct = 0.0;
        for (k, &hk) in kernel.iter().enumerate() {
            if k <= n && n - k < block.len() {
                direct += hk * block[n - k];
            }
        }
        max_rfft_err = max_rfft_err.max((fft_conv_out[n] - direct).abs());
    }
    println!("\n=== 2. Standalone RealFftPlan (N = {fft_n}, {} Hermitian bins) ===", rfft_plan.spectrum_len());
    println!("  rfft + pre-scaled 1/N kernel + irfft_unscaled max error vs. direct: {max_rfft_err:.3e}");

    // ------------------------------------------------------------------------
    // Step 3: Streaming `FirConvolver` on a multi-tone signal + direct vs. FFT benchmark
    // ------------------------------------------------------------------------
    // Synthesize a 4-tone test signal:
    //   - Passband tones: 600 Hz (0.60) and 1 600 Hz (0.40) -> should pass untouched (~0 dB)
    //   - Stopband tones: 4 500 Hz (0.50) and 11 000 Hz (0.45) -> should drop by > 70 dB
    let n_sig = 8_192usize;
    let input: Vec<f64> = (0..n_sig)
        .map(|n| {
            let t = (n as f64) / FS;
            0.60 * (TAU * 600.0 * t).sin()
                + 0.40 * (TAU * 1_600.0 * t).sin()
                + 0.50 * (TAU * 4_500.0 * t).sin()
                + 0.45 * (TAU * 11_000.0 * t).sin()
        })
        .collect();

    // Stream through `FirConvolver` in irregular prime-sized chunks to exercise overlap-save state.
    let mut conv_lin = FirConvolver::new(&fir_remez);
    let mut out_lin = vec![0.0_f64; n_sig];
    let chunk_sizes = [17, 61, 131, 509, 1021];
    let mut pos = 0usize;
    let mut step = 0usize;
    while pos < n_sig {
        let len = chunk_sizes[step % chunk_sizes.len()].min(n_sig - pos);
        conv_lin.process_into(&input[pos..pos + len], &mut out_lin[pos..pos + len])?;
        pos += len;
        step += 1;
    }

    // Also filter with the minimum-phase Remez filter for the Panel 4 latency comparison.
    let mut conv_min = FirConvolver::new(&fir_min_phase);
    let out_min = conv_min.convolve_causal(&input);

    // Cross-check the real-FFT overlap-save output against direct time-domain `StreamingFir`.
    let mut direct_ref = vec![0.0_f64; n_sig];
    fir_remez.streaming().process_into(&input, &mut direct_ref)?;
    let max_conv_err = out_lin
        .iter()
        .zip(&direct_ref)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);

    println!("\n=== 3. Streaming Real-FFT FirConvolver Verification ===");
    println!(
        "  Remez ({} taps, fft_size = {}, block_step = {}): max error vs. StreamingFir = {max_conv_err:.3e}",
        conv_lin.num_taps(),
        conv_lin.fft_size(),
        conv_lin.block_step()
    );

    // Quick throughput benchmark on a 513-tap filter over 65 536 samples (run with `--release`!).
    let long_fir = FirFilter::lowpass(513, 2_000.0, FS, FirWindow::BlackmanHarris)?;
    let bench_in: Vec<f64> = (0..65_536)
        .map(|n| (0.07 * (n as f64)).sin() + 0.3 * (0.31 * (n as f64)).cos())
        .collect();
    let mut bench_direct = vec![0.0_f64; bench_in.len()];
    let mut bench_fft = vec![0.0_f64; bench_in.len()];

    let mut direct_stream = long_fir.streaming();
    let t0 = Instant::now();
    direct_stream.process_into(&bench_in, &mut bench_direct)?;
    let dt_direct = t0.elapsed();

    let mut fft_conv = long_fir.convolver();
    let t1 = Instant::now();
    fft_conv.process_into(&bench_in, &mut bench_fft)?;
    let dt_fft = t1.elapsed();

    let speedup = dt_direct.as_secs_f64() / dt_fft.as_secs_f64().max(1e-12);
    println!(
        "  Benchmark (513 taps, {} samples): StreamingFir = {:.2} ms | FirConvolver (RealFFT) = {:.2} ms ({:.1}x faster)",
        bench_in.len(),
        dt_direct.as_secs_f64() * 1e3,
        dt_fft.as_secs_f64() * 1e3,
        speedup
    );

    // ------------------------------------------------------------------------
    // Panel 1: Magnitude response comparison (Kaiser vs. Remez vs. firls vs. Min-Phase)
    // ------------------------------------------------------------------------
    // Use `freqz_fft` (O(K log K)) to evaluate all four filters on 1 024 linear frequency points.
    let n_pts = 1_024usize;
    let mag_series = |label: &str, fir: &FirFilter, color: [u8; 3], width: u32| -> Result<Series, Box<dyn Error>> {
        let (freqs_hz, resp) = fir.freqz_fft_hz(n_pts, FS)?;
        let pts: Vec<PointData> = freqs_hz
            .iter()
            .zip(&resp)
            .map(|(&f, c)| {
                let db = (20.0 * c.norm().max(1e-6).log10()).max(-110.0);
                PointData::new(f as f32, db as f32)
            })
            .collect();
        Ok(Series::new(label, SeriesStyle::Line { width, color: Some(color) }).with_points(pts))
    };

    let c_mag = SingleChart::new("1. Optimal FIR Comparison (LP 2.0 / 2.6 kHz, 70 dB)")
        .series(vec![
            mag_series(
                &format!("Kaiser ({} taps)", fir_kaiser.num_taps()),
                &fir_kaiser,
                [148, 163, 184],
                2,
            )?,
            mag_series(
                &format!("Remez ({} taps)", fir_remez.num_taps()),
                &fir_remez,
                [66, 165, 245],
                2,
            )?,
            mag_series(
                &format!("firls ({} taps)", fir_ls.num_taps()),
                &fir_ls,
                [255, 167, 38],
                2,
            )?,
            // Stopband mask guide line at -70 dB from 2.6 kHz to Nyquist.
            Series::new(
                "Stopband limit (-70 dB)",
                SeriesStyle::Line {
                    width: 1,
                    color: Some([239, 83, 80]),
                },
            )
            .with_points([
                PointData::new(2_600.0, -110.0),
                PointData::new(2_600.0, -70.0),
                PointData::new(24_000.0, -70.0),
            ]),
        ])
        .try_with_x_range(0.0, 15_000.0)?
        .try_with_y_range(-110.0, 5.0)?
        .x_label("Frequency")
        .y_label("Magnitude")
        .with_x_tick_format(TickFormat::si(0, "Hz"))
        .with_y_tick_format(TickFormat::unit_fixed(0, " dB"))
        .with_legend_position(LegendPosition::UpperRight)
        .with_linked_x_group("opt_f");

    // ------------------------------------------------------------------------
    // Panel 2: Impulse response — Linear-Phase (centered peak) vs. Minimum-Phase (front-loaded)
    // ------------------------------------------------------------------------
    let ir_pts = |taps: &[f64]| -> Vec<PointData> {
        taps.iter()
            .enumerate()
            .map(|(n, &h)| PointData::new(n as f32, h as f32))
            .collect()
    };
    let c_ir = SingleChart::new("2. Impulse Response: Linear-Phase vs. Minimum-Phase Remez")
        .series(vec![
            Series::new(
                "Linear-phase Remez (symmetric)",
                SeriesStyle::Line {
                    width: 2,
                    color: Some([66, 165, 245]),
                },
            )
            .with_points(ir_pts(fir_remez.taps())),
            Series::new(
                "Minimum-phase Remez (low latency)",
                SeriesStyle::Line {
                    width: 2,
                    color: Some([102, 187, 106]),
                },
            )
            .with_points(ir_pts(fir_min_phase.taps())),
        ])
        .x_label("Tap Index n")
        .y_label("h[n]")
        .with_legend_position(LegendPosition::UpperRight);

    // ------------------------------------------------------------------------
    // Panel 3: Hann-windowed `RealFftPlan::rfft` spectrum of input vs. `FirConvolver` output
    // ------------------------------------------------------------------------
    // Skip the initial filter transient by analyzing a 4 096-sample steady-state window from
    // the second half of the recording.
    let spec_n = 4_096usize;
    let spec_offset = 2_048usize;
    let spec_plan = RealFftPlan::new(spec_n)?;

    let compute_hann_spectrum_db = |sig: &[f64]| -> Result<Vec<PointData>, Box<dyn Error>> {
        let mut windowed = vec![0.0_f64; spec_n];
        let mut win_sum = 0.0_f64;
        for (i, dst) in windowed.iter_mut().enumerate() {
            // Periodic Hann window reduces spectral leakage between adjacent tones.
            let w = 0.5 * (1.0 - (TAU * (i as f64) / (spec_n as f64)).cos());
            *dst = sig[spec_offset + i] * w;
            win_sum += w;
        }
        let mut spec = vec![Complex64::new(0.0, 0.0); spec_plan.spectrum_len()];
        spec_plan.rfft(&windowed, &mut spec)?;

        // Normalize single-sided amplitude spectrum (factor 2 / sum(w) for interior bins).
        let scale = 2.0 / win_sum;
        let df = FS / (spec_n as f64);
        Ok(spec
            .iter()
            .enumerate()
            .map(|(k, c)| {
                let f = (k as f64) * df;
                let db = (20.0 * (c.norm() * scale).max(1e-6).log10()).max(-115.0);
                PointData::new(f as f32, db as f32)
            })
            .collect())
    };

    let c_spec = SingleChart::new("3. RealFftPlan Spectrum: Multi-Tone Input vs. FirConvolver")
        .series(vec![
            Series::new(
                "Input (600, 1.6k, 4.5k, 11k Hz)",
                SeriesStyle::Line {
                    width: 1,
                    color: Some([148, 163, 184]),
                },
            )
            .with_points(compute_hann_spectrum_db(&input)?),
            Series::new(
                "FirConvolver output (Remez LP)",
                SeriesStyle::Line {
                    width: 2,
                    color: Some([102, 187, 106]),
                },
            )
            .with_points(compute_hann_spectrum_db(&out_lin)?),
        ])
        .try_with_x_range(0.0, 15_000.0)?
        .try_with_y_range(-115.0, 5.0)?
        .x_label("Frequency")
        .y_label("Amplitude")
        .with_x_tick_format(TickFormat::si(0, "Hz"))
        .with_y_tick_format(TickFormat::unit_fixed(0, " dB"))
        .with_legend_position(LegendPosition::UpperRight)
        .with_linked_x_group("opt_f");

    // ------------------------------------------------------------------------
    // Panel 4: Time-domain zoom showing startup transient and linear vs. minimum-phase delay
    // ------------------------------------------------------------------------
    let n_zoom = 300usize; // First 6.25 ms at 48 kHz
    let time_series = |label: &str, data: &[f64], color: [u8; 3], width: u32| {
        Series::new(label, SeriesStyle::Line { width, color: Some(color) }).with_points(
            data[..n_zoom]
                .iter()
                .enumerate()
                .map(|(n, &v)| PointData::new((n as f64 * 1_000.0 / FS) as f32, v as f32)),
        )
    };
    let c_time = SingleChart::new("4. Startup Transient: Linear-Phase vs. Minimum-Phase Delay")
        .series(vec![
            time_series("Input (4 tones)", &input, [148, 163, 184], 1),
            time_series("FirConvolver (linear-phase)", &out_lin, [66, 165, 245], 2),
            time_series("FirConvolver (minimum-phase)", &out_min, [102, 187, 106], 2),
        ])
        .try_with_x_range(0.0, (n_zoom as f32) * 1_000.0 / (FS as f32))?
        .x_label("Time")
        .y_label("Amplitude")
        .with_x_tick_format(TickFormat::unit_fixed(1, " ms"))
        .with_legend_position(LegendPosition::UpperRight);

    let grid = MultiChart::new(vec![
        GridItem::from(c_mag),
        GridItem::from(c_ir),
        GridItem::from(c_spec),
        GridItem::from(c_time),
    ])
    .with_columns(2)
    .with_theme(ChartTheme::dark());

    dispatch_output(TITLE, grid)
}

/// Routes the constructed `MultiChart` to an HTML file, a browser window, or the interactive
/// native GUI based on command-line arguments.
///
/// # Arguments
/// * `title` - Window and HTML document title.
/// * `grid` - Configured multi-panel `cartesius` dashboard to display or export.
///
/// # Returns
/// `Ok(())` when the chosen output mode succeeds.
///
/// # Errors
/// Returns an error if `--save-html` is passed without a following output path, or if writing
/// HTML, launching the browser, or running the GUI fails.
fn dispatch_output(title: &'static str, grid: MultiChart) -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().collect();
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
