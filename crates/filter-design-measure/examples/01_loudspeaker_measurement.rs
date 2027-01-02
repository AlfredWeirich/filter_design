//! Complete acoustic and electrical **loudspeaker & room measurement** CLI tool built on
//! [`filter_design_measure`].
//!
//! Supports both **live soundcard measurements** (with `--features audio`, using `cpal`) and
//! **offline WAV / realistic simulated measurements** (with default features — no audio hardware
//! required), plus **automatic parametric driver impedance fitting** (with `--features fitting`).
//!
//! # Measurement Modes (Subcommands)
//! - `sweep` *(default)*: Farina exponential sine sweep (`20 Hz .. 20 kHz`) with Kirkeby
//!   deconvolution, quasi-anechoic time gating, optional `.cal` microphone calibration,
//!   fractional-octave smoothing, harmonic distortion ($k_2$, $k_3$, THD), `.frd`/`.wav` export,
//!   and a 2x2 `cartesius` dashboard.
//! - `noise`: Dual-channel pink (or `--white`) noise Welch $H_1(f)$ transfer function and
//!   magnitude-squared coherence $\gamma^2(f)$, with `.frd` export and 2x2 dashboard.
//! - `mls`: Maximum-Length Sequence (MLS) impulse response via Fast Walsh-Hadamard Transform
//!   (FHT) with coherent multi-period averaging, quasi-anechoic gating, and `.frd` export.
//! - `impedance`: Two-channel sense/shunt-resistor loudspeaker impedance measurement (`.zma`),
//!   coherence $\gamma^2(f)$, optional automatic Thiele-Small + eddy-current / Leach model fit
//!   (`--features fitting`), and a 2x2 dashboard.
//! - `loopback`: Soundcard round-trip latency calibration (`calibrate_loopback_latency`).
//! - `devices`: Lists available audio input and output devices (requires `--features audio`).
//!
//! # Usage
//! - Quick simulated Farina log-sweep demo (no audio hardware needed):
//!   `cargo run --release -p filter_design_measure --example 01_loudspeaker_measurement -- --no-plot`
//! - Save an interactive HTML report of a simulated sweep:
//!   `cargo run --release -p filter_design_measure --example 01_loudspeaker_measurement -- sweep --save-html sweep.html --out-frd woofer.frd`
//! - Simulated impedance measurement + automatic driver fit (requires `fitting`):
//!   `cargo run --release -p filter_design_measure --example 01_loudspeaker_measurement --features fitting -- impedance --save-html imp.html --out-zma woofer.zma`
//! - List audio devices (requires `audio`):
//!   `cargo run --release -p filter_design_measure --example 01_loudspeaker_measurement --features audio -- devices`
//! - Live soundcard loopback latency calibration:
//!   `cargo run --release -p filter_design_measure --example 01_loudspeaker_measurement --features audio -- loopback --live`
//! - Live 2-channel Farina sweep (Ch 1 = mic, Ch 2 = hardware timing ref) with `.cal` file:
//!   `cargo run --release -p filter_design_measure --example 01_loudspeaker_measurement --features audio -- sweep --live --ref-ch --mic-cal umik1.cal --gate-ms 6.0 --smooth 6 --out-frd driver.frd`
//! - Offline analysis of an externally recorded sweep WAV:
//!   `cargo run --release -p filter_design_measure --example 01_loudspeaker_measurement -- sweep --wav-in recorded.wav --gate-ms 6.0 --out-frd driver.frd`
//!
//! # Expected Output
//! Prints measurement configuration, input peak/RMS levels (checking for clipping), impulse peak
//! timing, SPL / THD / coherence / impedance summary metrics (plus fitted driver parameters in
//! `impedance` mode with `--features fitting`), exports any requested `.frd`/`.zma`/`.wav` files,
//! and opens the interactive 2x2 `cartesius` dashboard (or writes HTML with `--save-html`, opens
//! in browser with `--browser`, or skips plotting with `--no-plot`).

use std::error::Error;
use std::f64::consts::TAU;
use std::path::PathBuf;

use cartesius::{
    ChartTheme, GridItem, LegendPosition, MultiChart, PointData, Series, SeriesStyle, SingleChart,
    TickFormat, run_static,
};
use filter_design::{FilterBand, FilterFamily, SosFilter};
use filter_design::math::fft::fft_in_place;
use filter_design_lsp::{
    DriverResonance, FrdCurve, SpeakerDriverLoad, ZmaCurve, log_freq_grid,
};
#[cfg(feature = "audio")]
use filter_design_measure::{
    CpalDuplexBackend, DuplexAudioBackend, DuplexCaptureConfig, list_audio_devices,
};
#[cfg(feature = "fitting")]
use filter_design_measure::fit_measured_driver_impedance;
use filter_design_measure::{
    GateConfig, ImpedanceRigConfig, ImpedanceWiring, LogSweepConfig, MicCalibration, NoiseConfig, SimulatedLoopbackBackend, SweepDeconvConfig,
    WavData, WavSampleFormat, WelchConfig, calibrate_loopback_latency, deconvolve_mls,
    deconvolve_sweep, deconvolve_sweep_with_ref, ensure_no_clipping, estimate_h1_welch,
    estimate_impedance_zma, generate_log_sweep, generate_mls, generate_pink_noise,
    generate_white_noise, ir_to_driver_acoustics, ir_to_frd, monitor_levels, read_wav_file,
    smooth_frd_fractional_octave, write_wav_file,
};
use num_complex::Complex64;

/// Selected measurement mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Sweep,
    Noise,
    Mls,
    Impedance,
    Loopback,
    Devices,
}

/// Signal acquisition source.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Source {
    Simulate,
    Live,
    WavFile(PathBuf),
}

/// Output routing for the `cartesius` dashboard.
#[derive(Debug, Clone, PartialEq, Eq)]
enum PlotOutput {
    Window,
    Browser,
    SaveHtml(PathBuf),
    NoPlot,
}

/// Parsed command-line options for the measurement tool.
#[derive(Debug, Clone)]
struct CliOptions {
    mode: Mode,
    source: Source,
    sample_rate_hz: u32,
    f_start_hz: f64,
    f_end_hz: f64,
    duration_s: f64,
    silence_s: f64,
    level_dbfs: f64,
    gate_ms: f64,
    smooth_oct: Option<f64>,
    min_phase: bool,
    white_noise: bool,
    mls_order: u8,
    mls_reps: usize,
    ref_channel: bool,
    r_sense_ohm: Option<f64>,
    r_shunt_ohm: Option<f64>,
    r_lead_ohm: f64,
    ch2_gain_trim: f64,
    mic_cal_path: Option<PathBuf>,
    input_device: Option<String>,
    output_device: Option<String>,
    out_frd: Option<PathBuf>,
    out_zma: Option<PathBuf>,
    out_wav: Option<PathBuf>,
    out_ir_wav: Option<PathBuf>,
    plot: PlotOutput,
}

impl Default for CliOptions {
    fn default() -> Self {
        Self {
            mode: Mode::Sweep,
            source: Source::Simulate,
            // 48 kHz gives a 24 kHz Nyquist limit, keeping ADC/DAC anti-aliasing
            // filter roll-off comfortably above the 20 kHz audible upper bound.
            sample_rate_hz: 48_000,
            f_start_hz: 20.0,
            f_end_hz: 20_000.0,
            // 1.5 s sweep balances SNR and measurement speed; 0.4 s trailing silence
            // allows room reverberation at the sweep end to decay without truncation.
            duration_s: 1.5,
            silence_s: 0.4,
            // -12 dBFS leaves 12 dB of digital headroom to avoid DAC inter-sample
            // clipping, preamp overload, and excessive loudspeaker cone excursion.
            level_dbfs: -12.0,
            // 6.0 ms reflection-free window truncates the first simulated room bounce
            // (+6.8 ms). Trade-off: frequency resolution is limited to ~1 / 6 ms ≈ 167 Hz.
            gate_ms: 6.0,
            // 1/6-octave smoothing suppresses narrowband comb-filter ripple while
            // preserving driver resonances and crossover roll-off slopes.
            smooth_oct: Some(6.0),
            min_phase: false,
            white_noise: false,
            // Order 15 => L = 2^15 - 1 = 32,767 samples (~683 ms at 48 kHz), longer
            // than typical living-room RT60 to prevent circular time-aliasing.
            mls_order: 15,
            // 3 periods = 1 warm-up period (discarded to establish circular steady
            // state) + 2 measurement periods coherently averaged for +3 dB SNR.
            mls_reps: 3,
            ref_channel: false,
            // Default 100 Ω series sense resistor acts as a quasi-constant-current
            // source for 4–16 Ω drivers while keeping adequate ADC voltage swing.
            r_sense_ohm: Some(100.0),
            r_shunt_ohm: None,
            r_lead_ohm: 0.0,
            ch2_gain_trim: 1.0,
            mic_cal_path: None,
            input_device: None,
            output_device: None,
            out_frd: None,
            out_zma: None,
            out_wav: None,
            out_ir_wav: None,
            plot: PlotOutput::Window,
        }
    }
}

/// Prints the command-line usage help to stdout.
fn print_help() {
    println!(
        "\
Loudspeaker & Room Measurement CLI (filter_design_measure)

USAGE:
  01_loudspeaker_measurement [MODE] [OPTIONS]

MODES:
  sweep        Farina log-sweep frequency/phase response, IR & THD (default)
  noise        Dual-channel pink/white noise Welch H1 & coherence
  mls          MLS impulse response (Fast Walsh-Hadamard) & gated FRD
  impedance    Two-channel sense/shunt resistor driver impedance (.zma + optional fit)
  loopback     Measure soundcard round-trip loopback latency
  devices      List available audio input/output devices (requires --features audio)

SOURCE OPTIONS:
  --simulate           Use built-in realistic driver + room simulator (default)
  --live               Play & record via real soundcard (requires --features audio)
  --wav-in <PATH>      Analyze an existing WAV recording instead of capturing
  --input <NAME>       Input device name substring for --live
  --output <NAME>      Output device name substring for --live
  --ref-ch             Use stereo capture (Ch 1 = mic, Ch 2 = hardware loopback ref)

MEASUREMENT OPTIONS:
  --fs <HZ>            Sample rate in Hz (default: 48000)
  --f-start <HZ>       Sweep start frequency in Hz (default: 20)
  --f-end <HZ>         Sweep end frequency in Hz (default: 20000)
  --duration <SEC>     Sweep / noise duration in seconds (default: 1.5)
  --silence <SEC>      Post-sweep silence for room decay in seconds (default: 0.4)
  --level <DBFS>       Stimulus peak level in dBFS (default: -12.0)
  --gate-ms <MS>       Quasi-anechoic time gate after direct sound in ms (default: 6.0)
  --smooth <N>         Fractional-octave smoothing 1/N (default: 6; 0 disables)
  --min-phase          Export minimum-phase FRD instead of measured excess phase
  --white              Use white noise instead of pink noise in `noise` mode
  --mls-order <M>      MLS order 4..=20 (default: 15 -> 32767 samples)
  --mls-reps <K>       MLS period repetitions >= 2 (default: 3)
  --mic-cal <PATH>     Microphone calibration .cal file (REW/ARTA/UMIK-1)

IMPEDANCE RIG OPTIONS:
  --r-sense <OHM>      Series sense resistor (AmplifierAndLoadNode, default: 100.0)
  --r-shunt <OHM>      Shunt current resistor (VoltageAndShuntCurrent)
  --r-lead <OHM>       Known test-lead resistance in Ohm (default: 0.0)
  --ch2-trim <GAIN>    Relative channel-2 gain trim (default: 1.0)

EXPORT & DISPLAY OPTIONS:
  --out-frd <PATH>     Export acoustic curve to .frd file
  --out-zma <PATH>     Export impedance curve to .zma file
  --out-wav <PATH>     Save raw captured/simulated audio to 32-bit float WAV
  --out-ir-wav <PATH>  Save deconvolved impulse response to 32-bit float WAV
  --save-html <PATH>   Save interactive 2x2 HTML dashboard instead of opening GUI
  --browser            Open 2x2 dashboard in the system web browser
  --no-plot            Headless CLI mode (do not render charts)
  -h, --help           Show this help message"
    );
}

/// Parses command-line arguments into [`CliOptions`].
///
/// # Returns
/// `Ok(Some(options))` on success, or `Ok(None)` when `-h` / `--help` was requested.
fn parse_args() -> Result<Option<CliOptions>, Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut opts = CliOptions::default();
    let mut i = 0;

    // Optional leading subcommand selects the measurement mode; if omitted,
    // `CliOptions::default()` keeps `Mode::Sweep` and parsing starts at index 0.
    if let Some(first) = args.first() {
        match first.as_str() {
            "-h" | "--help" => {
                print_help();
                return Ok(None);
            }
            "sweep" => {
                opts.mode = Mode::Sweep;
                i = 1;
            }
            "noise" => {
                opts.mode = Mode::Noise;
                i = 1;
            }
            "mls" => {
                opts.mode = Mode::Mls;
                i = 1;
            }
            "impedance" => {
                opts.mode = Mode::Impedance;
                i = 1;
            }
            "loopback" => {
                opts.mode = Mode::Loopback;
                i = 1;
            }
            "devices" => {
                opts.mode = Mode::Devices;
                i = 1;
            }
            _ => {}
        }
    }

    // Consume the value token following a flag, failing cleanly on truncated input.
    let next_val = |args: &[String], idx: &mut usize, flag: &str| -> Result<String, Box<dyn Error>> {
        *idx += 1;
        args.get(*idx)
            .cloned()
            .ok_or_else(|| format!("Missing value after {flag}").into())
    };

    while i < args.len() {
        let flag = args[i].as_str();
        match flag {
            "-h" | "--help" => {
                print_help();
                return Ok(None);
            }
            "--simulate" => opts.source = Source::Simulate,
            "--live" => opts.source = Source::Live,
            "--wav-in" => opts.source = Source::WavFile(PathBuf::from(next_val(&args, &mut i, flag)?)),
            "--input" => opts.input_device = Some(next_val(&args, &mut i, flag)?),
            "--output" => opts.output_device = Some(next_val(&args, &mut i, flag)?),
            "--ref-ch" => opts.ref_channel = true,
            "--fs" => opts.sample_rate_hz = next_val(&args, &mut i, flag)?.parse()?,
            "--f-start" => opts.f_start_hz = next_val(&args, &mut i, flag)?.parse()?,
            "--f-end" => opts.f_end_hz = next_val(&args, &mut i, flag)?.parse()?,
            "--duration" => opts.duration_s = next_val(&args, &mut i, flag)?.parse()?,
            "--silence" => opts.silence_s = next_val(&args, &mut i, flag)?.parse()?,
            "--level" => opts.level_dbfs = next_val(&args, &mut i, flag)?.parse()?,
            "--gate-ms" => opts.gate_ms = next_val(&args, &mut i, flag)?.parse()?,
            "--smooth" => {
                // Passing 0 (or negative) explicitly disables fractional-octave smoothing.
                let v: f64 = next_val(&args, &mut i, flag)?.parse()?;
                opts.smooth_oct = if v <= 0.0 { None } else { Some(v) };
            }
            "--min-phase" => opts.min_phase = true,
            "--white" => opts.white_noise = true,
            "--mls-order" => opts.mls_order = next_val(&args, &mut i, flag)?.parse()?,
            "--mls-reps" => opts.mls_reps = next_val(&args, &mut i, flag)?.parse()?,
            // Series sense-resistor and low-side shunt-resistor jigs are mutually
            // exclusive topologies, so selecting one clears the other.
            "--r-sense" => {
                opts.r_sense_ohm = Some(next_val(&args, &mut i, flag)?.parse()?);
                opts.r_shunt_ohm = None;
            }
            "--r-shunt" => {
                opts.r_shunt_ohm = Some(next_val(&args, &mut i, flag)?.parse()?);
                opts.r_sense_ohm = None;
            }
            "--r-lead" => opts.r_lead_ohm = next_val(&args, &mut i, flag)?.parse()?,
            "--ch2-trim" => opts.ch2_gain_trim = next_val(&args, &mut i, flag)?.parse()?,
            "--mic-cal" => opts.mic_cal_path = Some(PathBuf::from(next_val(&args, &mut i, flag)?)),
            "--out-frd" => opts.out_frd = Some(PathBuf::from(next_val(&args, &mut i, flag)?)),
            "--out-zma" => opts.out_zma = Some(PathBuf::from(next_val(&args, &mut i, flag)?)),
            "--out-wav" => opts.out_wav = Some(PathBuf::from(next_val(&args, &mut i, flag)?)),
            "--out-ir-wav" => opts.out_ir_wav = Some(PathBuf::from(next_val(&args, &mut i, flag)?)),
            "--save-html" => {
                opts.plot = PlotOutput::SaveHtml(PathBuf::from(next_val(&args, &mut i, flag)?));
            }
            "--browser" => opts.plot = PlotOutput::Browser,
            "--no-plot" => opts.plot = PlotOutput::NoPlot,
            other => return Err(format!("Unknown argument: {other} (run with --help)").into()),
        }
        i += 1;
    }

    Ok(Some(opts))
}

/// Entry point: dispatches to the requested measurement mode.
fn main() -> Result<(), Box<dyn Error>> {
    let Some(opts) = parse_args()? else {
        return Ok(());
    };

    match opts.mode {
        Mode::Devices => run_devices(),
        Mode::Loopback => run_loopback(&opts),
        Mode::Sweep => run_sweep(&opts),
        Mode::Noise => run_noise(&opts),
        Mode::Mls => run_mls(&opts),
        Mode::Impedance => run_impedance(&opts),
    }
}

/// Lists available host audio input and output devices (requires `--features audio`).
fn run_devices() -> Result<(), Box<dyn Error>> {
    #[cfg(feature = "audio")]
    {
        let devices = list_audio_devices()?;
        println!("Available audio devices ({}):", devices.len());
        for (idx, dev) in devices.iter().enumerate() {
            println!(
                "  [{idx:2}] {:<40} in={:<5} out={:<5}",
                dev.name, dev.supports_input, dev.supports_output
            );
        }
        Ok(())
    }
    #[cfg(not(feature = "audio"))]
    {
        println!(
            "Live audio device listing requires the `audio` feature.\n\
             Run with: cargo run -p filter_design_measure --example 01_loudspeaker_measurement --features audio -- devices"
        );
        Ok(())
    }
}

/// Runs soundcard round-trip loopback latency calibration (`--live` or `--simulate`).
fn run_loopback(opts: &CliOptions) -> Result<(), Box<dyn Error>> {
    println!(
        "=== Loopback Latency Calibration ({} Hz, {:.1} dBFS) ===",
        opts.sample_rate_hz, opts.level_dbfs
    );
    // Measures the fixed electrical round-trip latency (DAC + cable + ADC + OS audio
    // driver buffers) via cross-correlation so single-channel acoustic measurements
    // can separate true acoustic time-of-flight from soundcard buffering delay.
    let cal = match opts.source {
        Source::Simulate => {
            // Synthetic loopback: 256-sample delay (~5.33 ms @ 48 kHz), 0.8 linear gain,
            // -80 dBFS white noise floor, deterministic RNG seed 42.
            let mut backend = SimulatedLoopbackBackend::new(256, 0.8, 1e-4, 42);
            calibrate_loopback_latency(&mut backend, opts.sample_rate_hz, opts.level_dbfs)?
        }
        Source::Live => {
            #[cfg(feature = "audio")]
            {
                let mut backend = CpalDuplexBackend::with_device_names(
                    opts.input_device.clone(),
                    opts.output_device.clone(),
                );
                calibrate_loopback_latency(&mut backend, opts.sample_rate_hz, opts.level_dbfs)?
            }
            #[cfg(not(feature = "audio"))]
            {
                return Err(
                    "Live capture requires `--features audio` (or omit `--live` to simulate)."
                        .into(),
                );
            }
        }
        Source::WavFile(_) => {
            return Err("`loopback` mode does not accept `--wav-in`; use `--live` or `--simulate`.".into());
        }
    };

    // Sub-sample delay uses parabolic peak interpolation around the integer lag;
    // peak correlation close to 1.0 confirms clean loopback lock without clipping/dropouts.
    println!("  Latency:          {} samples ({:.3} ms)", cal.latency_samples, cal.latency_seconds * 1e3);
    println!("  Sub-sample delay: {:.3} samples", cal.subsample_latency_samples);
    println!("  Peak correlation: {:.4}", cal.peak_correlation);
    Ok(())
}

/// Executes a live duplex capture via `cpal` (when `--features audio` is enabled).
#[cfg(feature = "audio")]
fn capture_live(
    opts: &CliOptions,
    stimulus: &[f64],
    input_channels: usize,
    extra_tail_samples: usize,
) -> Result<Vec<Vec<f64>>, Box<dyn Error>> {
    let mut backend = CpalDuplexBackend::with_device_names(
        opts.input_device.clone(),
        opts.output_device.clone(),
    );
    // Record `extra_tail_samples` past the stimulus end so soundcard buffering latency
    // and room decay tail are captured completely before closing the duplex stream.
    let cap = backend.play_and_record(
        stimulus,
        DuplexCaptureConfig {
            sample_rate_hz: opts.sample_rate_hz,
            input_channels,
            extra_tail_samples,
            clip_threshold_dbfs: -0.1,
        },
    )?;
    for (ch, lvl) in cap.levels.iter().enumerate() {
        println!(
            "  Ch {}: peak {:.2} dBFS, RMS {:.2} dBFS, clipped={}",
            ch + 1,
            lvl.peak_dbfs,
            lvl.rms_dbfs,
            lvl.clipped
        );
    }
    // Hard-fail on ADC clipping: even brief digital clipping injects broadband
    // distortion that corrupts deconvolution, THD separation, and Welch coherence.
    ensure_no_clipping(&cap.recorded, -0.1)?;
    Ok(cap.recorded)
}

/// Simulates a realistic 2-way loudspeaker acoustic response in a listening room:
/// - 4th-order Butterworth high-pass at `55 Hz` (sealed-box low-frequency roll-off)
/// - 2nd-order Butterworth low-pass at `14 kHz` (tweeter upper roll-off)
/// - `2.5 ms` direct-sound propagation delay (approx. `0.85 m` measurement distance)
/// - First floor/wall reflection at `+6.8 ms` (`-9 dB`) and second reflection at `+12.5 ms` (`-14 dB`)
/// - Mild nonlinear cone distortion (`0.8%` 2nd harmonic + `0.35%` 3rd harmonic)
/// - Gentle room noise floor (`-78 dBFS`)
fn simulate_loudspeaker_room(stimulus: &[f64], fs: f64, include_distortion: bool) -> Result<Vec<f64>, Box<dyn Error>> {
    // Band-limit the stimulus with cascaded IIR biquads to mimic a physical 2-way
    // speaker: 24 dB/oct low-frequency roll-off at 55 Hz + 12 dB/oct tweeter roll-off at 14 kHz.
    let hp = SosFilter::design(
        FilterFamily::Butterworth,
        4,
        FilterBand::Highpass { cutoff_hz: 55.0 },
        fs,
    )?;
    let lp = SosFilter::design(
        FilterFamily::Butterworth,
        2,
        FilterBand::Lowpass { cutoff_hz: 14_000.0 },
        fs,
    )?;
    let mut shaped = stimulus.to_vec();
    hp.streaming().process_chunk_in_place(&mut shaped);
    lp.streaming().process_chunk_in_place(&mut shaped);

    // Acoustic arrival times (speed of sound c ≈ 343 m/s):
    // - Direct wave arrives at 2.5 ms (~0.85 m mic distance).
    // - First room boundary reflection arrives 6.8 ms later (~2.33 m extra path),
    //   deliberately sitting just outside the default 6.0 ms quasi-anechoic gate.
    // - Second reflection arrives 12.5 ms after direct sound (~4.29 m extra path).
    let direct_delay = (0.0025 * fs).round() as usize; // 2.5 ms (~0.85 m)
    let refl1_delay = direct_delay + (0.0068 * fs).round() as usize; // +6.8 ms first reflection
    let refl2_delay = direct_delay + (0.0125 * fs).round() as usize; // +12.5 ms second reflection

    let mut out = vec![0.0_f64; shaped.len()];
    // Additive white noise (-80 dBFS peak) models room ambient + microphone self-noise.
    let noise = generate_white_noise(NoiseConfig::new(fs, shaped.len(), 2026))?;
    let noise_gain = 1e-4;

    for i in 0..shaped.len() {
        let mut y = 0.0;
        if i >= direct_delay {
            let s = shaped[i - direct_delay];
            // Memoryless Taylor nonlinearity on the direct acoustic path:
            // `0.018 * s^2` creates asymmetric 2nd-order harmonic distortion (k2),
            // `0.012 * s^3` creates symmetric 3rd-order harmonic distortion (k3)
            // analogous to motor Bl(x) and suspension Kms(x) saturation.
            let nl = if include_distortion {
                s + 0.018 * s * s + 0.012 * s * s * s
            } else {
                s
            };
            y += 0.75 * nl;
        }
        // Superimpose delayed room reflections (-9 dB inverted polarity, then -14 dB)
        // which create realistic comb-filtering notches in ungated spectra.
        if i >= refl1_delay {
            y += -0.26 * shaped[i - refl1_delay];
        }
        if i >= refl2_delay {
            y += 0.14 * shaped[i - refl2_delay];
        }
        out[i] = y + noise_gain * noise[i];
    }
    Ok(out)
}

/// Prints input channel level metrics and rejects clipped captures.
fn report_levels(channels: &[Vec<f64>]) -> Result<(), Box<dyn Error>> {
    for (idx, ch) in channels.iter().enumerate() {
        let lvl = monitor_levels(ch, -0.1);
        println!(
            "  Channel {}: {} samples | peak {:+.2} dBFS | RMS {:+.2} dBFS | clipped={}",
            idx + 1,
            ch.len(),
            lvl.peak_dbfs,
            lvl.rms_dbfs,
            lvl.clipped
        );
    }
    // Reject captures hitting full scale (-0.1 dBFS) before analysis begins.
    ensure_no_clipping(channels, -0.1)?;
    Ok(())
}

/// Optionally saves channels to a 32-bit float WAV file.
fn maybe_save_wav(path: &Option<PathBuf>, fs: u32, channels: Vec<Vec<f64>>) -> Result<(), Box<dyn Error>> {
    if let Some(p) = path {
        // IEEE Float32 preserves full dynamic range and unnormalized IR amplitudes
        // without fixed-point quantization noise or headroom clipping.
        let wav = WavData::new(fs, channels)?;
        write_wav_file(p, &wav, WavSampleFormat::Float32)?;
        println!("  Saved WAV: {}", p.display());
    }
    Ok(())
}

/// Optionally loads a microphone `.cal` file if `--mic-cal` was provided.
fn maybe_load_mic_cal(path: &Option<PathBuf>) -> Result<Option<MicCalibration>, Box<dyn Error>> {
    if let Some(p) = path {
        let cal = MicCalibration::read_file(p)?;
        println!(
            "  Loaded mic calibration: {} ({} points, {:.1} .. {:.1} Hz)",
            p.display(),
            cal.len(),
            cal.freq_range_hz().0,
            cal.freq_range_hz().1
        );
        Ok(Some(cal))
    } else {
        Ok(None)
    }
}

/// Runs Mode 1: Farina exponential log-sweep acoustic measurement, quasi-anechoic gating, and THD.
fn run_sweep(opts: &CliOptions) -> Result<(), Box<dyn Error>> {
    let fs = f64::from(opts.sample_rate_hz);
    println!(
        "=== Farina Log-Sweep Acoustic Measurement ({} Hz, {:.0}..{:.0} Hz, {:.2} s, {:.1} dBFS) ===",
        opts.sample_rate_hz, opts.f_start_hz, opts.f_end_hz, opts.duration_s, opts.level_dbfs
    );

    // Build an exponential (log) sine sweep. Clamping f_end to 0.45 * fs stays safely
    // below Nyquist so the Kirkeby inverse filter avoids edge instability near fs/2.
    let mut cfg = LogSweepConfig::new(fs, opts.duration_s);
    cfg.f_start_hz = opts.f_start_hz;
    cfg.f_end_hz = opts.f_end_hz.min(0.45 * fs);
    cfg.level_dbfs = opts.level_dbfs;
    let sweep = generate_log_sweep(cfg)?;
    // Append post-sweep silence so room decay after the highest sweep frequencies
    // settles inside the capture window instead of being truncated.
    let stimulus = sweep.with_post_silence(opts.silence_s)?;

    let (mic_signal, ref_signal) = match &opts.source {
        Source::Simulate => {
            println!("  Source: built-in loudspeaker + room reflection + distortion simulator");
            // Enable nonlinear distortion here because Farina log-sweep uniquely
            // separates harmonic impulse responses in time from the linear IR.
            let mic = simulate_loudspeaker_room(&stimulus, fs, true)?;
            report_levels(std::slice::from_ref(&mic))?;
            maybe_save_wav(&opts.out_wav, opts.sample_rate_hz, vec![mic.clone()])?;
            (mic, None)
        }
        Source::WavFile(path) => {
            println!("  Source: WAV file {}", path.display());
            let wav = read_wav_file(path)?;
            // The inverse sweep is synthesized for `opts.sample_rate_hz`; any rate
            // mismatch would warp the instantaneous frequency trajectory and ruin deconvolution.
            if wav.sample_rate_hz != opts.sample_rate_hz {
                return Err(format!(
                    "WAV sample rate ({} Hz) differs from --fs ({} Hz); pass --fs {}",
                    wav.sample_rate_hz, opts.sample_rate_hz, wav.sample_rate_hz
                )
                .into());
            }
            report_levels(&wav.channels)?;
            let mic = wav.channels[0].clone();
            let reference = if opts.ref_channel && wav.channels.len() >= 2 {
                Some(wav.channels[1].clone())
            } else {
                None
            };
            (mic, reference)
        }
        Source::Live => {
            #[cfg(feature = "audio")]
            {
                println!(
                    "  Source: live cpal capture ({})",
                    if opts.ref_channel { "2-ch mic + loopback ref" } else { "1-ch mic" }
                );
                let n_ch = if opts.ref_channel { 2 } else { 1 };
                // Add 150 ms extra capture tail to absorb OS/interface round-trip latency.
                let tail = (0.15 * fs).round() as usize;
                let rec = capture_live(opts, &stimulus, n_ch, tail)?;
                maybe_save_wav(&opts.out_wav, opts.sample_rate_hz, rec.clone())?;
                let mic = rec[0].clone();
                let reference = if opts.ref_channel && rec.len() >= 2 {
                    Some(rec[1].clone())
                } else {
                    None
                };
                (mic, reference)
            }
            #[cfg(not(feature = "audio"))]
            {
                return Err(
                    "Live capture requires `--features audio` (or omit `--live` to simulate)."
                        .into(),
                );
            }
        }
    };

    // Farina/Kirkeby deconvolution:
    // - 2-channel (`--ref-ch`): divides out the recorded hardware loopback reference,
    //   canceling soundcard buffer jitter and preserving repeatable absolute acoustic phase.
    // - 1-channel: deconvolves directly against the digital sweep, so `onset_samples`
    //   equals soundcard latency + acoustic propagation time.
    let analysis = if let Some(ref reference) = ref_signal {
        deconvolve_sweep_with_ref(&sweep, &mic_signal, Some(reference), SweepDeconvConfig::default())?
    } else {
        deconvolve_sweep(&sweep, &mic_signal, SweepDeconvConfig::default())?
    };
    let ir = &analysis.impulse_response;
    println!(
        "  Direct-sound peak: sample {} ({:.3} ms)",
        ir.onset_samples,
        (ir.onset_samples as f64) * 1e3 / ir.sample_rate_hz
    );
    maybe_save_wav(&opts.out_ir_wav, opts.sample_rate_hz, vec![ir.samples.clone()])?;

    let mic_cal = maybe_load_mic_cal(&opts.mic_cal_path)?;

    // 1) Long 40 ms "in-room" window intentionally admits both early reflections
    //    (+6.8 ms and +12.5 ms) so the magnitude plot highlights room comb filtering.
    let room_gate = GateConfig::quasi_anechoic(fs, 0.040);
    let mut frd_room = ir_to_frd(ir, room_gate, opts.f_start_hz.max(20.0), cfg.f_end_hz, false)?;
    if let Some(cal) = &mic_cal {
        frd_room = cal.compensate_frd(&frd_room)?;
    }

    // 2) Short quasi-anechoic gate truncates the IR before the first room reflection.
    //    By the time-frequency uncertainty relation, a gate of length T yields
    //    independent spectral resolution only down to f_res ≈ 1 / T (~167 Hz at 6 ms).
    let gate_s = (opts.gate_ms * 1e-3).max(0.001);
    let gate = GateConfig::quasi_anechoic(fs, gate_s);
    let f_res_hz = 1.0 / gate_s;
    let frd_gated_raw = ir_to_frd(ir, gate, opts.f_start_hz.max(20.0), cfg.f_end_hz, opts.min_phase)?;
    let frd_gated_cal = if let Some(cal) = &mic_cal {
        cal.compensate_frd(&frd_gated_raw)?
    } else {
        frd_gated_raw
    };
    // Run the full production pipeline (gate -> mic cal -> fractional-octave smoothing
    // -> optional Hilbert minimum-phase conversion) to obtain the exportable FRD.
    let (frd_final, _acoustics) = ir_to_driver_acoustics(
        ir,
        gate,
        opts.f_start_hz.max(20.0),
        cfg.f_end_hz,
        mic_cal.as_ref(),
        opts.smooth_oct,
        opts.min_phase,
    )?;

    println!(
        "  Quasi-anechoic gate: {:.2} ms (valid resolution >= {:.0} Hz), smoothing={:?}",
        opts.gate_ms, f_res_hz, opts.smooth_oct
    );
    println!(
        "  Gated SPL @ 100 Hz / 1 kHz / 10 kHz: {:+.2} / {:+.2} / {:+.2} dB",
        frd_final.spl_db_at_hz(100.0),
        frd_final.spl_db_at_hz(1_000.0),
        frd_final.spl_db_at_hz(10_000.0),
    );
    // In a log sweep, the n-th harmonic arrives earlier in the deconvolved IR by
    // Δt_n = T * ln(n) / ln(f_end / f_start), allowing clean k2/k3/THD extraction.
    // Report harmonic distortion at the bin nearest 1 kHz as a quick health check.
    if let Some(harm) = &analysis.harmonics
        && let Some((idx, _)) = harm
            .freqs_hz
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| (*a - 1_000.0).abs().total_cmp(&(*b - 1_000.0).abs()))
    {
        println!(
            "  Harmonics near {:.0} Hz: k2 = {:.3}%, k3 = {:.3}%, THD = {:.3}%",
            harm.freqs_hz[idx], harm.k2_percent[idx], harm.k3_percent[idx], harm.thd_percent[idx]
        );
    }

    if let Some(p) = &opts.out_frd {
        frd_final.write_file(p)?;
        println!("  Saved FRD: {}", p.display());
    }

    if opts.plot == PlotOutput::NoPlot {
        return Ok(());
    }

    // Build 2x2 cartesius dashboard:
    //   [1] Time-domain IR + gate marker    [2] Room vs. gated/smoothed magnitude
    //   [3] Acoustic phase                  [4] Harmonic distortion (k2, k3, THD)
    // Slice [-2 ms, +20 ms] relative to the direct-sound peak so pre-ringing, direct
    // arrival (t = 0), gate boundary, and early room reflections are all clearly visible.
    let pre_samples = (0.002 * fs).round() as usize;
    let post_samples = (0.020 * fs).round() as usize;
    let start = ir.onset_samples.saturating_sub(pre_samples);
    let end = (ir.onset_samples + post_samples).min(ir.samples.len());
    let peak_abs = ir.samples[start..end]
        .iter()
        .map(|v| v.abs())
        .fold(1e-12_f64, f64::max);

    let ir_pts: Vec<PointData> = (start..end)
        .map(|idx| {
            let t_ms = ((idx as isize - ir.onset_samples as isize) as f64) * 1e3 / fs;
            PointData::new(t_ms as f32, (ir.samples[idx] / peak_abs) as f32)
        })
        .collect();
    // Vertical cursor at `gate_ms` lets the user verify the gate sits ahead of the first reflection.
    let gate_marker = vec![
        PointData::new(opts.gate_ms as f32, -1.0),
        PointData::new(opts.gate_ms as f32, 1.0),
    ];
    let c_ir = SingleChart::new("1. Impulse Response h₁(t) & Time Gate")
        .series(vec![
            Series::new("Normalized IR", SeriesStyle::Line { width: 2, color: Some([66, 165, 245]) })
                .with_points(ir_pts),
            Series::new(
                format!("Gate ({:.1} ms)", opts.gate_ms),
                SeriesStyle::Line { width: 2, color: Some([239, 83, 80]) },
            )
            .with_points(gate_marker),
        ])
        .x_label("Time relative to direct sound")
        .y_label("Amplitude (norm.)")
        .with_x_tick_format(TickFormat::unit_fixed(1, " ms"))
        .with_legend_position(LegendPosition::UpperRight);

    // Resample FRD curves onto a 400-point logarithmic frequency grid so point density
    // is visually uniform across octaves without overloading the plotter with FFT bins.
    let plot_freqs = log_freq_grid(opts.f_start_hz.max(20.0), cfg.f_end_hz, 400)?;
    let frd_line = |name: &str, curve: &FrdCurve, color: [u8; 3], width: u32| {
        Series::new(name, SeriesStyle::Line { width, color: Some(color) }).with_points(
            plot_freqs
                .iter()
                .map(|&f| PointData::new(f as f32, curve.spl_db_at_hz(f) as f32)),
        )
    };
    let c_mag = SingleChart::new("2. Frequency Response: Room vs. Quasi-Anechoic Gate")
        .series(vec![
            frd_line("Ungated (40 ms room)", &frd_room, [120, 144, 156], 1),
            frd_line("Gated (raw)", &frd_gated_cal, [255, 167, 38], 2),
            frd_line("Gated + smoothed", &frd_final, [102, 187, 106], 2),
        ])
        .log_scale(true, false)
        .try_with_x_range(opts.f_start_hz.max(20.0) as f32, cfg.f_end_hz as f32)?
        .x_label("Frequency")
        .y_label("Magnitude")
        .with_x_tick_format(TickFormat::si(0, "Hz"))
        .with_y_tick_format(TickFormat::unit_fixed(1, " dB"))
        .with_legend_position(LegendPosition::LowerLeft)
        // Linking `"meas_f"` synchronizes zoom/pan across magnitude, phase, and THD panels.
        .with_linked_x_group("meas_f");

    let phase_series = Series::new(
        if opts.min_phase { "Minimum phase" } else { "Measured phase" },
        SeriesStyle::Line { width: 2, color: Some([171, 71, 188]) },
    )
    .with_points(
        plot_freqs
            .iter()
            .map(|&f| PointData::new(f as f32, frd_final.phase_deg_at_hz(f) as f32)),
    );
    let c_phase = SingleChart::new("3. Acoustic Phase Response")
        .series(vec![phase_series])
        .log_scale(true, false)
        .try_with_x_range(opts.f_start_hz.max(20.0) as f32, cfg.f_end_hz as f32)?
        // ±190° gives slight breathing room around wrapped ±180° phase transitions.
        .try_with_y_range(-190.0, 190.0)?
        .x_label("Frequency")
        .y_label("Phase")
        .with_x_tick_format(TickFormat::si(0, "Hz"))
        .with_y_tick_format(TickFormat::unit_fixed(0, "°"))
        .with_legend_position(LegendPosition::UpperRight)
        .with_linked_x_group("meas_f");

    let mut thd_series = Vec::new();
    if let Some(harm) = &analysis.harmonics {
        let mk = |name: &str, vals: &[f64], color: [u8; 3]| {
            Series::new(name, SeriesStyle::Line { width: 2, color: Some(color) }).with_points(
                harm.freqs_hz
                    .iter()
                    .zip(vals)
                    // Clamp extreme low-SNR edge spikes to 20% so in-band distortion stays readable.
                    .map(|(&f, &p)| PointData::new(f as f32, p.clamp(0.0, 20.0) as f32)),
            )
        };
        thd_series.push(mk("THD", &harm.thd_percent, [239, 83, 80]));
        thd_series.push(mk("k₂ (2nd)", &harm.k2_percent, [255, 167, 38]));
        thd_series.push(mk("k₃ (3rd)", &harm.k3_percent, [66, 165, 245]));
    }
    let c_thd = SingleChart::new("4. Harmonic Distortion (k₂, k₃, THD)")
        .series(thd_series)
        .log_scale(true, false)
        // Upper x-limit is f_end / 3: the highest fundamental whose 3rd harmonic still
        // falls inside the sweep's recorded frequency band.
        .try_with_x_range(opts.f_start_hz.max(20.0) as f32, (cfg.f_end_hz / 3.0).max(1_000.0) as f32)?
        .x_label("Fundamental Frequency")
        .y_label("Distortion")
        .with_x_tick_format(TickFormat::si(0, "Hz"))
        .with_y_tick_format(TickFormat::unit_fixed(2, " %"))
        .with_legend_position(LegendPosition::UpperRight)
        .with_linked_x_group("meas_f");

    let grid = MultiChart::new(vec![
        GridItem::from(c_ir),
        GridItem::from(c_mag),
        GridItem::from(c_phase),
        GridItem::from(c_thd),
    ])
    .with_columns(2)
    .with_theme(ChartTheme::dark());

    dispatch_plot("Filter Design Measure — Farina Log-Sweep Analysis", grid, &opts.plot)
}

/// Runs Mode 2: Dual-channel pink/white noise Welch $H_1(f)$ & coherence $\gamma^2(f)$.
fn run_noise(opts: &CliOptions) -> Result<(), Box<dyn Error>> {
    let fs = f64::from(opts.sample_rate_hz);
    // Require at least 16,384 samples so Welch's overlapped FFT segments average
    // enough frames to keep spectral variance and coherence bias low.
    let n_samples = ((opts.duration_s * fs).round() as usize).max(16_384);
    println!(
        "=== Dual-Channel {} Noise Welch H1 & Coherence ({} Hz, {} samples) ===",
        if opts.white_noise { "White" } else { "Pink" },
        opts.sample_rate_hz,
        n_samples
    );

    // Pink noise (-3 dB/oct, equal energy per octave) delivers uniform SNR across
    // log-spaced audio bands and protects tweeters from excessive HF thermal power;
    // white noise (flat PSD) is available via `--white` for uniform linear-bin SNR.
    let mut ncfg = NoiseConfig::new(fs, n_samples, 101);
    ncfg.level_dbfs = opts.level_dbfs;
    let stimulus = if opts.white_noise {
        generate_white_noise(ncfg)?
    } else {
        generate_pink_noise(ncfg)?
    };

    let (reference, recorded) = match &opts.source {
        Source::Simulate => {
            println!("  Source: built-in loudspeaker + room simulator");
            // Disable nonlinear distortion so the linear H1 transfer function and
            // room-reflection coherence behavior are shown cleanly.
            let rec = simulate_loudspeaker_room(&stimulus, fs, false)?;
            report_levels(std::slice::from_ref(&rec))?;
            maybe_save_wav(&opts.out_wav, opts.sample_rate_hz, vec![stimulus.clone(), rec.clone()])?;
            (stimulus, rec)
        }
        Source::WavFile(path) => {
            println!("  Source: stereo WAV file {}", path.display());
            let wav = read_wav_file(path)?;
            if wav.channels.len() < 2 {
                return Err("`noise --wav-in` expects a 2-channel WAV (Ch 1 = ref, Ch 2 = mic).".into());
            }
            report_levels(&wav.channels)?;
            (wav.channels[0].clone(), wav.channels[1].clone())
        }
        Source::Live => {
            #[cfg(feature = "audio")]
            {
                let n_ch = if opts.ref_channel { 2 } else { 1 };
                let rec = capture_live(opts, &stimulus, n_ch, 4_800)?;
                maybe_save_wav(&opts.out_wav, opts.sample_rate_hz, rec.clone())?;
                if opts.ref_channel && rec.len() >= 2 {
                    // Live 2-ch convention: Ch 1 = mic (output), Ch 2 = hardware loopback (ref).
                    (rec[1].clone(), rec[0].clone())
                } else {
                    // Single-channel fallback uses the digital stimulus as reference;
                    // Welch auto-delay alignment compensates the hardware loopback lag.
                    let n = stimulus.len().min(rec[0].len());
                    (stimulus[..n].to_vec(), rec[0][..n].to_vec())
                }
            }
            #[cfg(not(feature = "audio"))]
            {
                return Err("Live capture requires `--features audio`.".into());
            }
        }
    };

    // Welch H1 estimator: H1(f) = S_xy(f) / S_xx(f), which is unbiased in the presence
    // of uncorrelated output (room/microphone) noise. Default `WelchConfig` aligns the
    // bulk acoustic + interface delay before windowing to prevent delay-induced coherence loss.
    let n = reference.len().min(recorded.len());
    let h1 = estimate_h1_welch(&reference[..n], &recorded[..n], fs, WelchConfig::default())?;
    println!("  Aligned bulk delay: {} samples", h1.aligned_delay_samples);

    let f_min = opts.f_start_hz.max(20.0);
    let f_max = opts.f_end_hz.min(0.45 * fs);
    let mut frd_raw = h1.to_frd(f_min, f_max, false)?;
    if let Some(cal) = maybe_load_mic_cal(&opts.mic_cal_path)? {
        frd_raw = cal.compensate_frd(&frd_raw)?;
    }
    let frd_smooth = if let Some(frac) = opts.smooth_oct {
        smooth_frd_fractional_octave(&frd_raw, frac)?
    } else {
        frd_raw.clone()
    };

    // Magnitude-squared coherence γ²(f) = |S_xy|² / (S_xx * S_yy) lies in [0, 1]:
    // values near 1.0 verify a linear, high-SNR causal transfer path; drops reveal
    // ambient noise, nonlinear distortion, or uncompensated reverberant delay.
    let in_band: Vec<f64> = h1
        .freqs_hz
        .iter()
        .zip(&h1.coherence)
        .filter(|&(&f, _)| (200.0..=10_000.0).contains(&f))
        .map(|(_, &c)| c)
        .collect();
    let mean_coh = in_band.iter().sum::<f64>() / (in_band.len().max(1) as f64);
    println!(
        "  Mean coherence (200 Hz..10 kHz): {:.4} | SPL @ 1 kHz: {:+.2} dB",
        mean_coh,
        frd_smooth.spl_db_at_hz(1_000.0)
    );

    if let Some(p) = &opts.out_frd {
        frd_smooth.write_file(p)?;
        println!("  Saved FRD: {}", p.display());
    }

    if opts.plot == PlotOutput::NoPlot {
        return Ok(());
    }

    // Build 3-panel (2-column) noise dashboard linked on `"noise_f"`:
    //   [1] Raw vs. smoothed H1 magnitude   [2] Delay-aligned phase
    //   [3] Magnitude-squared coherence γ²(f)
    let plot_freqs = log_freq_grid(f_min, f_max, 400)?;
    let c_mag = SingleChart::new("1. Welch H₁(f) Magnitude Response")
        .series(vec![
            Series::new("Raw H₁", SeriesStyle::Line { width: 1, color: Some([120, 144, 156]) })
                .with_points(plot_freqs.iter().map(|&f| PointData::new(f as f32, frd_raw.spl_db_at_hz(f) as f32))),
            Series::new("Smoothed H₁", SeriesStyle::Line { width: 2, color: Some([102, 187, 106]) })
                .with_points(plot_freqs.iter().map(|&f| PointData::new(f as f32, frd_smooth.spl_db_at_hz(f) as f32))),
        ])
        .log_scale(true, false)
        .try_with_x_range(f_min as f32, f_max as f32)?
        .x_label("Frequency")
        .y_label("Magnitude")
        .with_x_tick_format(TickFormat::si(0, "Hz"))
        .with_y_tick_format(TickFormat::unit_fixed(1, " dB"))
        .with_legend_position(LegendPosition::LowerLeft)
        .with_linked_x_group("noise_f");

    let c_phase = SingleChart::new("2. Delay-Aligned Phase ∠H₁(f)")
        .series(vec![
            Series::new("Phase", SeriesStyle::Line { width: 2, color: Some([171, 71, 188]) })
                .with_points(plot_freqs.iter().map(|&f| PointData::new(f as f32, frd_smooth.phase_deg_at_hz(f) as f32))),
        ])
        .log_scale(true, false)
        .try_with_x_range(f_min as f32, f_max as f32)?
        .try_with_y_range(-190.0, 190.0)?
        .x_label("Frequency")
        .y_label("Phase")
        .with_x_tick_format(TickFormat::si(0, "Hz"))
        .with_y_tick_format(TickFormat::unit_fixed(0, "°"))
        .with_linked_x_group("noise_f");

    let coh_pts: Vec<PointData> = h1
        .freqs_hz
        .iter()
        .zip(&h1.coherence)
        .filter(|&(&f, _)| f >= f_min && f <= f_max)
        .map(|(&f, &c)| PointData::new(f as f32, c as f32))
        .collect();
    let c_coh = SingleChart::new("3. Magnitude-Squared Coherence γ²(f)")
        .series(vec![
            Series::new("γ²(f)", SeriesStyle::Line { width: 2, color: Some([66, 165, 245]) })
                .with_points(coh_pts),
        ])
        .log_scale(true, false)
        .try_with_x_range(f_min as f32, f_max as f32)?
        .try_with_y_range(0.0, 1.05)?
        .x_label("Frequency")
        .y_label("Coherence γ²")
        .with_x_tick_format(TickFormat::si(0, "Hz"))
        .with_linked_x_group("noise_f");

    let grid = MultiChart::new(vec![
        GridItem::from(c_mag),
        GridItem::from(c_phase),
        GridItem::from(c_coh),
    ])
    .with_columns(2)
    .with_theme(ChartTheme::dark());

    dispatch_plot("Filter Design Measure — Dual-Channel Noise H1", grid, &opts.plot)
}

/// Runs Mode 3: MLS Fast Walsh-Hadamard Transform impulse response & quasi-anechoic FRD.
fn run_mls(opts: &CliOptions) -> Result<(), Box<dyn Error>> {
    let fs = f64::from(opts.sample_rate_hz);
    // Generate a binary Maximum-Length Sequence of length L = 2^m - 1. Because its
    // periodic autocorrelation is a sharp Kronecker delta (up to a -1/L DC pedestal),
    // circular cross-correlation recovers the room impulse response directly.
    let mls = generate_mls(opts.mls_order, opts.level_dbfs)?;
    // At least 2 periods are required: period 1 acts as a warm-up to drive the speaker
    // and room into periodic steady state (and is discarded by `deconvolve_mls`), while
    // periods 2..=reps are coherently averaged to boost SNR before deconvolution.
    let reps = opts.mls_reps.max(2);
    let stimulus = mls.repeated_samples(reps)?;
    println!(
        "=== MLS Measurement (order={}, L={}, {} periods, {} Hz) ===",
        opts.mls_order,
        mls.len(),
        reps,
        opts.sample_rate_hz
    );

    let recorded = match &opts.source {
        Source::Simulate => {
            println!("  Source: built-in loudspeaker + room reflection simulator");
            // Keep distortion disabled: unlike Farina sweeps, MLS spreads nonlinear
            // distortion products across the entire impulse response as pseudo-noise spikes.
            let rec = simulate_loudspeaker_room(&stimulus, fs, false)?;
            report_levels(std::slice::from_ref(&rec))?;
            maybe_save_wav(&opts.out_wav, opts.sample_rate_hz, vec![rec.clone()])?;
            rec
        }
        Source::WavFile(path) => {
            println!("  Source: WAV file {}", path.display());
            let wav = read_wav_file(path)?;
            report_levels(&wav.channels)?;
            wav.channels[0].clone()
        }
        Source::Live => {
            #[cfg(feature = "audio")]
            {
                let rec = capture_live(opts, &stimulus, 1, 2_048)?;
                maybe_save_wav(&opts.out_wav, opts.sample_rate_hz, rec.clone())?;
                rec[0].clone()
            }
            #[cfg(not(feature = "audio"))]
            {
                return Err("Live capture requires `--features audio`.".into());
            }
        }
    };

    // Discards the warm-up period, coherently averages the remaining periods, and runs
    // the O(L log L) Fast Walsh-Hadamard Transform (FHT) to recover h(t).
    let ir = deconvolve_mls(&mls, &recorded, fs)?;
    println!(
        "  MLS FHT peak: sample {} ({:.3} ms)",
        ir.onset_samples,
        (ir.onset_samples as f64) * 1e3 / fs
    );
    maybe_save_wav(&opts.out_ir_wav, opts.sample_rate_hz, vec![ir.samples.clone()])?;

    // Apply the same quasi-anechoic time gate, optional mic calibration, and smoothing
    // pipeline used in sweep mode to produce a clean driver FRD.
    let mic_cal = maybe_load_mic_cal(&opts.mic_cal_path)?;
    let gate = GateConfig::quasi_anechoic(fs, (opts.gate_ms * 1e-3).max(0.001));
    let f_min = opts.f_start_hz.max(20.0);
    let f_max = opts.f_end_hz.min(0.45 * fs);
    let (frd, _) = ir_to_driver_acoustics(
        &ir,
        gate,
        f_min,
        f_max,
        mic_cal.as_ref(),
        opts.smooth_oct,
        opts.min_phase,
    )?;
    println!("  Gated SPL @ 1 kHz: {:+.2} dB ({} points)", frd.spl_db_at_hz(1_000.0), frd.len());

    if let Some(p) = &opts.out_frd {
        frd.write_file(p)?;
        println!("  Saved FRD: {}", p.display());
    }

    if opts.plot == PlotOutput::NoPlot {
        return Ok(());
    }

    // Build side-by-side Magnitude & Phase dashboard with linked frequency axes `"mls_f"`.
    let plot_freqs = log_freq_grid(f_min, f_max, 400)?;
    let c_mag = SingleChart::new("1. MLS Gated Frequency Response")
        .series(vec![
            Series::new("Gated FRD", SeriesStyle::Line { width: 2, color: Some([102, 187, 106]) })
                .with_points(plot_freqs.iter().map(|&f| PointData::new(f as f32, frd.spl_db_at_hz(f) as f32))),
        ])
        .log_scale(true, false)
        .try_with_x_range(f_min as f32, f_max as f32)?
        .x_label("Frequency")
        .y_label("Magnitude")
        .with_x_tick_format(TickFormat::si(0, "Hz"))
        .with_y_tick_format(TickFormat::unit_fixed(1, " dB"))
        .with_linked_x_group("mls_f");

    let c_phase = SingleChart::new("2. MLS Gated Phase Response")
        .series(vec![
            Series::new("Phase", SeriesStyle::Line { width: 2, color: Some([171, 71, 188]) })
                .with_points(plot_freqs.iter().map(|&f| PointData::new(f as f32, frd.phase_deg_at_hz(f) as f32))),
        ])
        .log_scale(true, false)
        .try_with_x_range(f_min as f32, f_max as f32)?
        .try_with_y_range(-190.0, 190.0)?
        .x_label("Frequency")
        .y_label("Phase")
        .with_x_tick_format(TickFormat::si(0, "Hz"))
        .with_y_tick_format(TickFormat::unit_fixed(0, "°"))
        .with_linked_x_group("mls_f");

    let grid = MultiChart::new(vec![GridItem::from(c_mag), GridItem::from(c_phase)])
        .with_columns(2)
        .with_theme(ChartTheme::dark());
    dispatch_plot("Filter Design Measure — MLS Analysis", grid, &opts.plot)
}

/// Runs Mode 4: Two-channel loudspeaker impedance measurement (`.zma`) and optional driver fit.
fn run_impedance(opts: &CliOptions) -> Result<(), Box<dyn Error>> {
    let fs = f64::from(opts.sample_rate_hz);
    // Select the electrical measurement bridge topology:
    // - `AmplifierAndLoadNode` (voltage divider): Ch 1 = V_amp, Ch 2 = V_load across
    //   the driver below series `R_sense`; Z = R_sense * H / (1 - H).
    // - `VoltageAndShuntCurrent` (current shunt): Ch 1 = V_load, Ch 2 = I * R_shunt
    //   across a low-side sense resistor; Z = R_shunt / H.
    let wiring = if let Some(r_shunt) = opts.r_shunt_ohm {
        ImpedanceWiring::VoltageAndShuntCurrent {
            r_shunt_ohm: r_shunt,
        }
    } else {
        ImpedanceWiring::AmplifierAndLoadNode {
            r_sense_ohm: opts.r_sense_ohm.unwrap_or(100.0),
        }
    };
    // Subtract known test-lead/alligator-clip resistance and correct any Ch 2 preamp gain mismatch.
    let rig = ImpedanceRigConfig {
        wiring,
        lead_resistance_ohm: opts.r_lead_ohm,
        channel2_gain_trim: opts.ch2_gain_trim,
    };
    println!("=== Two-Channel Loudspeaker Impedance Measurement ({} Hz) ===", opts.sample_rate_hz);
    println!("  Wiring: {wiring:?}, R_lead={:.3} Ω, ch2_trim={:.4}", rig.lead_resistance_ohm, rig.channel2_gain_trim);

    let (ch1, ch2) = match &opts.source {
        Source::Simulate => {
            println!("  Source: simulated 8 Ω woofer (Re=6.2 Ω, fs=45 Hz, Qms=4.0, Qes=0.42, eddy LR2)");
            // Synthesize a realistic 8 Ω woofer equivalent circuit:
            // - Thiele-Small parallel RLC motional resonance at fs = 45 Hz (Qms = 4.0, Qes = 0.42)
            // - Voice-coil DC resistance Re = 6.2 Ω and primary inductance Le = 0.45 mH
            // - Parallel eddy-current branch (L2 = 0.85 mH || R2 = 12 Ω) modeling pole-piece
            //   eddy-current losses that give the characteristic semi-inductive HF slope.
            let n = 65_536;
            let res = DriverResonance::from_thiele_small(6.2, 45.0, 4.0, 0.42)?;
            let driver = SpeakerDriverLoad::new(6.2, 0.45e-3, Some(res))?
                .with_eddy_lr2(0.85e-3, 12.0)?;
            let mut ncfg = NoiseConfig::new(fs, n, 777);
            ncfg.level_dbfs = opts.level_dbfs;
            // Broadband white noise excites every FFT bin equally for fast impedance estimation.
            let v_amp = generate_white_noise(ncfg)?;
            let mut spec: Vec<Complex64> = v_amp.iter().map(|&v| Complex64::new(v, 0.0)).collect();
            fft_in_place(&mut spec, false);
            // Apply the exact complex voltage-divider or shunt transfer ratio H(jω) in the
            // frequency domain; negative-frequency bins (k > n/2) use `h.conj()` to preserve
            // Hermitian symmetry so the inverse FFT yields a strictly real-valued Ch 2 waveform.
            for (k, bin) in spec.iter_mut().enumerate().take(n) {
                let ks = if k <= n / 2 { k } else { n - k };
                let fk = (ks as f64) * fs / (n as f64);
                let z = driver.impedance(TAU * fk);
                let h = match wiring {
                    ImpedanceWiring::AmplifierAndLoadNode { r_sense_ohm } => {
                        z / (z + Complex64::new(r_sense_ohm, 0.0))
                    }
                    ImpedanceWiring::VoltageAndShuntCurrent { r_shunt_ohm } => {
                        Complex64::new(r_shunt_ohm, 0.0) / z
                    }
                    _ => Complex64::new(1.0, 0.0),
                };
                *bin *= if k <= n / 2 { h } else { h.conj() };
            }
            fft_in_place(&mut spec, true);
            let ch2_sim: Vec<f64> = spec.iter().map(|c| c.re).collect();
            let pair = vec![v_amp.clone(), ch2_sim.clone()];
            report_levels(&pair)?;
            maybe_save_wav(&opts.out_wav, opts.sample_rate_hz, pair)?;
            (v_amp, ch2_sim)
        }
        Source::WavFile(path) => {
            println!("  Source: stereo WAV file {}", path.display());
            let wav = read_wav_file(path)?;
            if wav.channels.len() < 2 {
                return Err("`impedance --wav-in` requires a 2-channel stereo WAV (Ch 1, Ch 2).".into());
            }
            report_levels(&wav.channels)?;
            (wav.channels[0].clone(), wav.channels[1].clone())
        }
        Source::Live => {
            #[cfg(feature = "audio")]
            {
                let n = ((opts.duration_s * fs).round() as usize).max(65_536);
                let mut ncfg = NoiseConfig::new(fs, n, 777);
                ncfg.level_dbfs = opts.level_dbfs;
                let stimulus = generate_white_noise(ncfg)?;
                let rec = capture_live(opts, &stimulus, 2, 4_800)?;
                maybe_save_wav(&opts.out_wav, opts.sample_rate_hz, rec.clone())?;
                (rec[0].clone(), rec[1].clone())
            }
            #[cfg(not(feature = "audio"))]
            {
                return Err("Live capture requires `--features audio`.".into());
            }
        }
    };

    // 4096-point Welch frames give 11.7 Hz bin spacing at 48 kHz — fine enough to resolve
    // narrow low-frequency woofer resonance peaks. `auto_align_delay: false` is essential:
    // both electrical probe channels are sampled simultaneously with zero acoustic flight time,
    // so shifting lag would corrupt the reactive impedance phase ∠Z(f).
    let welch = WelchConfig {
        segment_size: 4096,
        overlap_ratio: 0.5,
        auto_align_delay: false,
    };
    let f_min = opts.f_start_hz.max(20.0);
    let f_max = opts.f_end_hz.min(0.45 * fs);
    let (zma, coherence) = estimate_impedance_zma(&ch1, &ch2, fs, rig, welch, f_min, f_max)?;

    // Locate the primary mechanical resonance peak (max |Z|) and print 1 kHz / 10 kHz
    // spot values to show the voice-coil inductive impedance rise.
    let (f_peak, z_peak) = zma
        .freqs_hz()
        .iter()
        .zip(zma.z_mag_ohm())
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map_or((0.0, 0.0), |(&f, &z)| (f, z));
    println!(
        "  ZMA ready ({} bins): |Z| peak {:.2} Ω @ {:.1} Hz | |Z(1 kHz)| = {:.2} Ω, |Z(10 kHz)| = {:.2} Ω",
        zma.len(),
        z_peak,
        f_peak,
        zma.impedance_at_hz(1_000.0).norm(),
        zma.impedance_at_hz(10_000.0).norm(),
    );

    if let Some(p) = &opts.out_zma {
        zma.write_file(p)?;
        println!("  Saved ZMA: {}", p.display());
    }

    // Optional nonlinear least-squares fit of the measured complex Z(f) to the `EddyLr2`
    // equivalent circuit (Re, Le, L2||R2 eddy-current network + motional RLC resonance),
    // yielding ready-to-simulate crossover load parameters and 1σ uncertainties.
    #[cfg(feature = "fitting")]
    let fitted_driver: Option<SpeakerDriverLoad> = {
        let (_zma_fit, fit) = fit_measured_driver_impedance(
            &ch1,
            &ch2,
            fs,
            rig,
            welch,
            f_min,
            f_max,
            filter_design_lsp::DriverHfFitKind::EddyLr2,
            filter_design_lsp::DriverFitConfig::default(),
        )?;
        println!(
            "  Fitted Driver Model (EddyLr2, converged={}, chi2_red={:.3}):",
            fit.converged, fit.reduced_chi_squared
        );
        if let Some(fs_fit) = fit.resonance_frequency_hz() {
            println!("    Resonance f_s = {:.2} Hz", fs_fit);
        }
        for ((name, val), err) in fit
            .param_names
            .iter()
            .zip(&fit.param_values)
            .zip(&fit.std_errors)
        {
            println!("    {name:<10} = {val:.6e} ± {err:.2e}");
        }
        Some(fit.driver)
    };
    #[cfg(not(feature = "fitting"))]
    let fitted_driver: Option<SpeakerDriverLoad> = {
        println!("  Tip: re-run with `--features fitting` to automatically fit Thiele-Small + voice-coil parameters.");
        None
    };

    if opts.plot == PlotOutput::NoPlot {
        return Ok(());
    }

    let grid = build_impedance_dashboard(&zma, &coherence, fitted_driver.as_ref(), f_min, f_max)?;
    dispatch_plot("Filter Design Measure — Driver Impedance Analysis", grid, &opts.plot)
}

/// Builds the 2x2 `cartesius` dashboard for impedance magnitude, phase, coherence, and Re/Im parts.
fn build_impedance_dashboard(
    zma: &ZmaCurve,
    coherence: &[f64],
    fitted: Option<&SpeakerDriverLoad>,
    f_min: f64,
    f_max: f64,
) -> Result<MultiChart, Box<dyn Error>> {
    // 2x2 layout linked on `"imp_f"`:
    //   [1] |Z(f)| measured (+ fitted overlay)    [2] ∠Z(f) measured (+ fitted overlay)
    //   [3] Electrical coherence γ²(f)            [4] Re{Z} resistance & Im{Z} reactance
    let freqs = log_freq_grid(f_min, f_max, 400)?;

    let mut mag_series = vec![
        Series::new("Measured |Z(f)|", SeriesStyle::Line { width: 2, color: Some([66, 165, 245]) })
            .with_points(freqs.iter().map(|&f| PointData::new(f as f32, zma.impedance_at_hz(f).norm() as f32))),
    ];
    let mut phase_series = vec![
        Series::new("Measured ∠Z(f)", SeriesStyle::Line { width: 2, color: Some([171, 71, 188]) })
            .with_points(freqs.iter().map(|&f| PointData::new(f as f32, zma.phase_deg_at_hz(f) as f32))),
    ];
    // Overlay the parametric EddyLr2 fit when `--features fitting` produced a model.
    if let Some(drv) = fitted {
        mag_series.push(
            Series::new("Fitted |Z(f)|", SeriesStyle::Line { width: 2, color: Some([239, 83, 80]) })
                .with_points(freqs.iter().map(|&f| PointData::new(f as f32, drv.impedance(TAU * f).norm() as f32))),
        );
        phase_series.push(
            Series::new("Fitted ∠Z(f)", SeriesStyle::Line { width: 2, color: Some([255, 167, 38]) })
                .with_points(
                    freqs
                        .iter()
                        .map(|&f| PointData::new(f as f32, drv.impedance(TAU * f).arg().to_degrees() as f32)),
                ),
        );
    }

    let c_mag = SingleChart::new("1. Impedance Magnitude |Z(f)|")
        .series(mag_series)
        .log_scale(true, false)
        .try_with_x_range(f_min as f32, f_max as f32)?
        .x_label("Frequency")
        .y_label("|Z|")
        .with_x_tick_format(TickFormat::si(0, "Hz"))
        .with_y_tick_format(TickFormat::unit_fixed(1, " Ω"))
        .with_legend_position(LegendPosition::UpperRight)
        .with_linked_x_group("imp_f");

    let c_phase = SingleChart::new("2. Impedance Phase ∠Z(f)")
        .series(phase_series)
        .log_scale(true, false)
        .try_with_x_range(f_min as f32, f_max as f32)?
        // Passive RLC loads remain within [-90°, +90°]; ±95° adds slight margin.
        .try_with_y_range(-95.0, 95.0)?
        .x_label("Frequency")
        .y_label("Phase")
        .with_x_tick_format(TickFormat::si(0, "Hz"))
        .with_y_tick_format(TickFormat::unit_fixed(0, "°"))
        .with_legend_position(LegendPosition::UpperRight)
        .with_linked_x_group("imp_f");

    // Coherence near 1.0 confirms solid probe contact and freedom from mains hum/clipping.
    let c_coh = SingleChart::new("3. Measurement Coherence γ²(f)")
        .series(vec![
            Series::new("γ²(f)", SeriesStyle::Line { width: 2, color: Some([102, 187, 106]) })
                .with_points(
                    zma.freqs_hz()
                        .iter()
                        .zip(coherence)
                        .map(|(&f, &c)| PointData::new(f as f32, c as f32)),
                ),
        ])
        .log_scale(true, false)
        .try_with_x_range(f_min as f32, f_max as f32)?
        .try_with_y_range(0.0, 1.05)?
        .x_label("Frequency")
        .y_label("Coherence γ²")
        .with_x_tick_format(TickFormat::si(0, "Hz"))
        .with_linked_x_group("imp_f");

    // Rectangular form highlights physics directly: Im{Z} = 0 marks exact resonance f_s,
    // while Re{Z} tracks DC + motional + eddy-current losses and rising Im{Z} shows inductance.
    let c_re_im = SingleChart::new("4. Complex Impedance: Re{Z} & Im{Z}")
        .series(vec![
            Series::new("Re{Z}", SeriesStyle::Line { width: 2, color: Some([255, 167, 38]) })
                .with_points(freqs.iter().map(|&f| PointData::new(f as f32, zma.impedance_at_hz(f).re as f32))),
            Series::new("Im{Z}", SeriesStyle::Line { width: 2, color: Some([66, 165, 245]) })
                .with_points(freqs.iter().map(|&f| PointData::new(f as f32, zma.impedance_at_hz(f).im as f32))),
        ])
        .log_scale(true, false)
        .try_with_x_range(f_min as f32, f_max as f32)?
        .x_label("Frequency")
        .y_label("Resistance / Reactance")
        .with_x_tick_format(TickFormat::si(0, "Hz"))
        .with_y_tick_format(TickFormat::unit_fixed(1, " Ω"))
        .with_legend_position(LegendPosition::UpperRight)
        .with_linked_x_group("imp_f");

    Ok(MultiChart::new(vec![
        GridItem::from(c_mag),
        GridItem::from(c_phase),
        GridItem::from(c_coh),
        GridItem::from(c_re_im),
    ])
    .with_columns(2)
    .with_theme(ChartTheme::dark()))
}

/// Dispatches the finished `cartesius` dashboard to GUI, browser, or static HTML file.
fn dispatch_plot(title: &'static str, grid: MultiChart, output: &PlotOutput) -> Result<(), Box<dyn Error>> {
    // Route rendering according to the selected output sink: headless no-op, portable
    // self-contained HTML artifact, system browser preview, or native interactive window.
    match output {
        PlotOutput::NoPlot => Ok(()),
        PlotOutput::SaveHtml(path) => {
            grid.save_html(title, path)?;
            println!("  Saved HTML dashboard: {}", path.display());
            Ok(())
        }
        PlotOutput::Browser => {
            let path = grid.show_in_browser(title)?;
            println!("  Opened in browser: {}", path.display());
            Ok(())
        }
        PlotOutput::Window => {
            run_static(title, grid)?;
            Ok(())
        }
    }
}
