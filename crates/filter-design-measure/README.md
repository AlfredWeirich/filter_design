# filter_design_measure

Acoustic and electrical **loudspeaker & room measurement** in pure, safe Rust — with no audio driver dependencies in [`filter_design`](../filter-design) or [`filter_design_lsp`](../filter-design-lsp).

## Features

- **Stimuli (`stimulus`):** Farina exponential sine sweep (`generate_log_sweep`, including the inverse `-6 dB/oct` filter), maximum-length sequences (`generate_mls`, orders `4..=20`), deterministic white and pink noise (`generate_white_noise`, `generate_pink_noise`).
- **Analysis (`analysis`):**
  - Kirkeby-regularised sweep deconvolution (`deconvolve_sweep`, `deconvolve_sweep_with_ref`), including harmonic distortion analysis (THD, $k_2$, $k_3$).
  - Fast Walsh-Hadamard deconvolution (FHT) for MLS (`deconvolve_mls`).
  - Welch $H_1(f)$ & coherence $\gamma^2(f)$ (`estimate_h1_welch`) with automatic delay alignment.
  - Cross-correlation delay estimation (`estimate_delay_samples`), quasi-anechoic time windowing/gating (`GateConfig`, `apply_time_gate`, `ir_to_frd`), fractional-octave smoothing (`smooth_fractional_octave_db`, `smooth_frd_fractional_octave`).
  - Two-channel shunt impedance measurement → `.zma` (`estimate_impedance_zma`).
- **File I/O & Calibration (`wav`, `calibration`):** Dependency-free RIFF/WAVE reader/writer (PCM 16/24/32, IEEE float 32/64, `WAVE_FORMAT_EXTENSIBLE`) as well as REW/ARTA/UMIK-1 `.cal` parser (`MicCalibration::compensate_frd`).
- **Audio & Loopback (`audio`):** Level monitoring / clipping detection (`monitor_levels`, `ensure_no_clipping`), `SimulatedLoopbackBackend`, loopback latency calibration (`calibrate_loopback_latency`), and optional **`cpal` hardware backend** (`features = ["audio"]`).
- **Direct Integration (`workflow`):** `ir_to_driver_acoustics`, `shunt_channels_to_measurements`, and (feature `fitting`) `fit_measured_driver_impedance`.

---

## Feature Flags

| Feature | Default | Description |
| :--- | :---: | :--- |
| *(default)* | yes | Pure offline analysis, WAV, `.cal`, `.frd`/`.zma`, `SimulatedLoopbackBackend`. |
| `audio` | no | Enables the optional [`cpal`](https://crates.io/crates/cpal) hardware backend (`CpalDuplexBackend`, `list_audio_devices`). |
| `fitting` | no | Enables `fit_measured_driver_impedance` (`filter_design_lsp/fitting`). |
| `schematic` | no | Enables `filter_design_lsp/schematic`. |
| `serde` | no | Enables optional `serde` support. |

---

## How to Use It

### 1. Installation

Add `filter_design_measure` to your `Cargo.toml` with the features you need:

```toml
# Offline analysis only (WAV files, .cal, .frd/.zma, simulated loopback):
[dependencies]
filter_design_measure = "0.1"
filter_design_lsp = "0.3"

# Live soundcard playback/recording + automatic driver impedance fitting:
[dependencies]
filter_design_measure = { version = "0.1", features = ["audio", "fitting"] }
filter_design_lsp = { version = "0.3", features = ["fitting"] }
```

### 2. Choosing the Right Measurement Method

| Method | Stimulus | Analysis Function | Best For |
| :--- | :--- | :--- | :--- |
| **Farina Log Sweep** *(recommended)* | `generate_log_sweep` | `deconvolve_sweep` / `deconvolve_sweep_with_ref` | Loudspeaker frequency & phase response, impulse response, **and** harmonic distortion ($k_2$, $k_3$, THD) in a single pass. |
| **Dual-Channel Noise ($H_1$)** | `generate_pink_noise` or `generate_white_noise` | `estimate_h1_welch` | Live/noisy environments, transfer function with **coherence $\gamma^2(f)$** quality metric, and **2-channel impedance measurements**. |
| **MLS (Maximum-Length Sequence)** | `generate_mls` | `deconvolve_mls` | Fast Walsh-Hadamard impulse response in steady-state linear systems with high background noise immunity. |

---

### 3. Hardware Setup, Device Selection & Loopback Calibration

Before measuring a loudspeaker, verify your audio interface, check levels, and measure your soundcard's round-trip latency with a direct cable loopback (`Line Out` → `Line In`).

#### 3a. List and Open Audio Devices (`features = ["audio"]`)

```rust,no_run
use filter_design_measure::{
    CpalDuplexBackend, DuplexAudioBackend, DuplexCaptureConfig,
    calibrate_loopback_latency, list_audio_devices,
};

fn main() -> filter_design_measure::MeasureResult<()> {
    // 1. Inspect available input/output audio devices
    for dev in list_audio_devices()? {
        println!(
            "{} (in={}, out={})",
            dev.name, dev.supports_input, dev.supports_output
        );
    }

    // 2. Open default devices, or select by name substring:
    //    CpalDuplexBackend::with_device_names(Some("UMIK-1".into()), Some("Scarlett".into()))
    let mut backend = CpalDuplexBackend::default_devices();

    // 3. With a loopback cable connected (Line Out -> Line In), measure round-trip latency
    let cal = calibrate_loopback_latency(&mut backend, 48_000, -12.0)?;
    println!(
        "Loopback latency: {} samples ({:.3} ms), peak corr: {:.3}",
        cal.latency_samples,
        cal.latency_seconds * 1e3,
        cal.peak_correlation,
    );
    Ok(())
}
```

#### 3b. Offline Testing Without Hardware (`SimulatedLoopbackBackend`)

For automated tests or developing measurement pipelines without a soundcard, drop in `SimulatedLoopbackBackend` (which implements the same `DuplexAudioBackend` trait):

```rust
use filter_design_measure::{
    SimulatedLoopbackBackend, calibrate_loopback_latency,
};

fn main() -> filter_design_measure::MeasureResult<()> {
    // 256-sample delay, gain 0.8, noise amplitude 0.0, RNG seed 42
    let mut backend = SimulatedLoopbackBackend::new(256, 0.8, 0.0, 42);
    let cal = calibrate_loopback_latency(&mut backend, 48_000, -12.0)?;
    assert_eq!(cal.latency_samples, 256);
    Ok(())
}
```

#### 3c. Loading a Microphone Calibration File (`.cal`)

REW, ARTA, and UMIK-1 `.cal` files (2-column `freq dB` or 3-column `freq dB phase_deg`, including `Sens Factor` headers) are parsed by `MicCalibration`:

```rust,no_run
use filter_design_measure::MicCalibration;

fn main() -> filter_design_measure::MeasureResult<()> {
    let mic_cal = MicCalibration::read_file("umik1_90deg.cal")?;
    println!(
        "Loaded {} cal points ({:.1} Hz .. {:.1} Hz), sensitivity offset: {:?} dB",
        mic_cal.len(),
        mic_cal.freq_range_hz().0,
        mic_cal.freq_range_hz().1,
        mic_cal.sensitivity_factor_db(),
    );
    Ok(())
}
```

---

### 4. Workflow 1: Acoustic Frequency Response & THD (Farina Log Sweep)

This is the standard end-to-end loudspeaker measurement workflow:
1. Generate a 20 Hz–20 kHz logarithmic sine sweep at `-12 dBFS` with post-silence for room decay.
2. Play and record simultaneously (checking for clipping with `ensure_no_clipping`).
3. Deconvolve to obtain the linear impulse response $h_1[n]$ and harmonic distortion ($k_2$, $k_3$, THD).
4. Apply a **quasi-anechoic time gate** (`GateConfig::quasi_anechoic`) to cut out the first room reflection.
5. Apply microphone calibration + fractional-octave smoothing, export `.frd`, and convert directly into `filter_design_lsp::DriverAcoustics`.

```rust
use filter_design_measure::{
    DuplexAudioBackend, DuplexCaptureConfig, GateConfig, LogSweepConfig,
    MicCalibration, SimulatedLoopbackBackend, SweepDeconvConfig,
    deconvolve_sweep, ensure_no_clipping, generate_log_sweep,
    ir_to_driver_acoustics,
};

fn main() -> filter_design_measure::MeasureResult<()> {
    let fs = 48_000.0;

    // 1. Generate a 2 s exponential sweep (20 Hz .. 20 kHz at -12 dBFS)
    let sweep = generate_log_sweep(LogSweepConfig::new(fs, 2.0))?;
    // Append 0.5 s of silence so the room reverberation tail is captured
    let stimulus = sweep.with_post_silence(0.5)?;

    // 2. Play & record (replace SimulatedLoopbackBackend with CpalDuplexBackend for hardware)
    let mut backend = SimulatedLoopbackBackend::new(128, 0.7, 1e-4, 7);
    let capture = backend.play_and_record(
        &stimulus,
        DuplexCaptureConfig {
            sample_rate_hz: fs as u32,
            input_channels: 1,
            extra_tail_samples: 4_800,
            clip_threshold_dbfs: -0.1,
        },
    )?;

    // Verify no input channel clipped
    ensure_no_clipping(&capture.recorded, -0.1)?;
    let mic_signal = &capture.recorded[0];

    // 3. Deconvolve: linear impulse response + harmonic distortion (k2, k3, THD)
    let analysis = deconvolve_sweep(&sweep, mic_signal, SweepDeconvConfig::default())?;
    let ir = &analysis.impulse_response;
    println!(
        "Direct-sound peak at sample {} ({:.2} ms)",
        ir.onset_samples,
        (ir.onset_samples as f64) * 1e3 / ir.sample_rate_hz,
    );

    if let Some(harm) = &analysis.harmonics {
        if let Some((f, thd)) = harm.freqs_hz.iter().zip(&harm.thd_percent).nth(harm.freqs_hz.len() / 2) {
            println!("Mid-band THD at {f:.0} Hz: {thd:.3}%");
        }
    }

    // 4. Quasi-anechoic time gate: keep 6 ms after direct sound before the first reflection
    //    Rule of thumb: reflection path difference d [m] -> margin = d / 343 s
    //    (e.g., 2.0 m extra path length -> ~5.8 ms; valid down to ~1 / 0.006 ≈ 167 Hz).
    let gate = GateConfig::quasi_anechoic(fs, 0.006);

    // Optional: load microphone calibration file
    let mic_cal: Option<MicCalibration> = None;

    // 5. Window IR -> FFT -> mic compensation -> 1/6-octave smoothing -> DriverAcoustics
    let (frd, acoustics) = ir_to_driver_acoustics(
        ir,
        gate,
        200.0,            // f_min_hz (respect gate resolution ~ 1 / T_gate)
        20_000.0,         // f_max_hz
        mic_cal.as_ref(), // optional MicCalibration
        Some(6.0),        // 1/6-octave smoothing (None for raw unsmoothed)
        false,            // false = keep measured excess phase, true = minimum phase
    )?;

    println!(
        "FRD ready ({} points), SPL at 1 kHz: {:.2} dB",
        frd.len(),
        frd.spl_db_at_hz(1_000.0),
    );

    // Export as standard .frd file (compatible with REW, VituixCAD, Xsim):
    // frd.write_file("woofer_on_axis.frd")?;
    let _ = acoustics; // Ready to pass directly into filter_design_lsp::CrossoverWay
    Ok(())
}
```

> **Tip (Dual-Channel Timing Reference):** If your audio interface has 2 inputs, loop the amplifier/DAC output back into channel 2 as a hardware reference and call `deconvolve_sweep_with_ref(&sweep, mic_ch, Some(reference_ch), cfg)` instead of `deconvolve_sweep`. This cancels DAC/ADC frequency response and clock jitter and gives reproducible acoustic arrival times across woofer/midrange/tweeter measurements for crossover time alignment.

---

### 5. Workflow 2: Dual-Channel Noise Measurement ($H_1$ & Coherence)

When measuring in a room with steady background noise, or when comparing a reference channel against a microphone channel using pink or white noise, use Welch's $H_1(f) = S_{xy} / S_{xx}$ estimator. The coherence $\gamma^2(f) \in [0, 1]$ immediately tells you which frequency bins are trustworthy ($\gamma^2 \ge 0.9$ indicates clean, linear, high-SNR data).

```rust
use filter_design_measure::{
    NoiseConfig, WelchConfig, estimate_h1_welch, generate_pink_noise,
    smooth_frd_fractional_octave,
};

fn main() -> filter_design_measure::MeasureResult<()> {
    let fs = 48_000.0;
    // Generate ~3.4 s of deterministic pink noise at -12 dBFS
    let x = generate_pink_noise(NoiseConfig::new(fs, 163_840, 1))?;

    // Replace with your recorded microphone signal (here: simulated 10-sample delay, -3 dB)
    let mut y = vec![0.0; x.len()];
    for i in 10..x.len() {
        y[i] = 0.7079 * x[i - 10];
    }

    let h1 = estimate_h1_welch(&x, &y, fs, WelchConfig::default())?;
    println!("Aligned bulk delay: {} samples", h1.aligned_delay_samples);

    // Check average coherence in 200 Hz .. 10 kHz
    let mean_coh: f64 = h1
        .freqs_hz
        .iter()
        .zip(&h1.coherence)
        .filter(|&(&f, _)| (200.0..=10_000.0).contains(&f))
        .map(|(_, &c)| c)
        .sum::<f64>()
        / h1.freqs_hz
            .iter()
            .filter(|&&f| (200.0..=10_000.0).contains(&f))
            .count() as f64;
    println!("Mean coherence (200 Hz .. 10 kHz): {mean_coh:.4}");

    // Export delay-aligned transfer function as .frd and apply 1/12-octave smoothing
    let frd = h1.to_frd(50.0, 20_000.0, false)?;
    let smoothed = smooth_frd_fractional_octave(&frd, 12.0)?;
    assert!((smoothed.spl_db_at_hz(1_000.0) - (-3.0)).abs() < 0.1);
    Ok(())
}
```

---

### 6. Workflow 3: MLS Impulse Response Measurement

Maximum-Length Sequences (MLS) provide high crest-factor efficiency and strong immunity to stationary noise via the Fast Walsh-Hadamard Transform (FHT). Always play at least **2 periods**: `deconvolve_mls` automatically discards period 0 (the transient warm-up period) and coherently averages all subsequent complete periods.

```rust
use filter_design_measure::{GateConfig, deconvolve_mls, generate_mls, ir_to_frd};

fn main() -> filter_design_measure::MeasureResult<()> {
    let fs = 48_000.0;
    // Order 15 -> period length L = 2^15 - 1 = 32 767 samples (~0.68 s per period)
    let mls = generate_mls(15, -6.0)?;
    // Play 3 periods (1 warm-up + 2 averaged)
    let stimulus = mls.repeated_samples(3)?;

    // Replace with recorded signal from your backend
    let recording = stimulus.clone();

    let ir = deconvolve_mls(&mls, &recording, fs)?;
    let gate = GateConfig::quasi_anechoic(fs, 0.008);
    let frd = ir_to_frd(&ir, gate, 200.0, 20_000.0, false)?;
    println!("MLS impulse peak at {} samples, FRD points: {}", ir.onset_samples, frd.len());
    Ok(())
}
```

---

### 7. Workflow 4: Loudspeaker Impedance Measurement (`.zma`) & Driver Fitting

To measure a driver's complex electrical impedance $Z(f) = |Z(f)| e^{j\varphi(f)}$ with a standard stereo audio interface, wire a known precision sense resistor $R_s$ (typically $10\,\Omega\text{–}100\,\Omega$, 1% tolerance) in series with the driver:

```text
  Amp Out (+) ──┬──────────[ R_sense ]──────────┬──────────(+) Driver
                │                               │
                ▼                               ▼
           Line In Ch 1                    Line In Ch 2
            (V_amp)                          (V_dut)
                                                            (-) Driver ── GND
```

With `ImpedanceWiring::AmplifierAndLoadNode { r_sense_ohm }`, the transfer function $H_{21}(f) = V_{\text{dut}} / V_{\text{amp}}$ yields:

$$Z(f) = R_s \cdot \frac{H_{21}(f)}{1 - H_{21}(f)} - R_{\text{lead}}$$

*(Alternatively, `ImpedanceWiring::VoltageAndShuntCurrent { r_shunt_ohm }` supports measuring $V_{\text{dut}}$ on Ch 1 and the shunt drop $I \cdot R_{\text{shunt}}$ on Ch 2 directly via $Z = R_{\text{shunt}} / H_{21}$.)*

#### Computing `.zma` and Fitting a Parametric Driver Model (`features = ["fitting"]`)

```rust
use filter_design_measure::{
    ImpedanceRigConfig, ImpedanceWiring, NoiseConfig, WelchConfig,
    estimate_impedance_zma, generate_white_noise, shunt_channels_to_measurements,
};

fn main() -> filter_design_measure::MeasureResult<()> {
    let fs = 48_000.0;
    let r_sense = 100.0; // 100 Ohm precision series resistor

    // Drive the rig with white/pink noise and record Ch1 (V_amp) and Ch2 (V_dut)
    let ch1_v_amp = generate_white_noise(NoiseConfig::new(fs, 32_768, 42))?;
    // Simulated 8 Ohm resistive load: V_dut = V_amp * 8 / (100 + 8)
    let ratio = 8.0 / (r_sense + 8.0);
    let ch2_v_dut: Vec<f64> = ch1_v_amp.iter().map(|&v| v * ratio).collect();

    let rig = ImpedanceRigConfig {
        wiring: ImpedanceWiring::AmplifierAndLoadNode { r_sense_ohm: r_sense },
        lead_resistance_ohm: 0.0, // measure with shorted leads and enter here
        channel2_gain_trim: 1.0,  // calibrate with open leads (V_dut == V_amp)
    };

    // Option A: Get ZmaCurve + coherence per bin
    let (zma, _coherence) = estimate_impedance_zma(
        &ch1_v_amp,
        &ch2_v_dut,
        fs,
        rig,
        WelchConfig::default(),
        20.0,
        20_000.0,
    )?;
    assert!((zma.impedance_at_hz(1_000.0).norm() - 8.0).abs() < 0.05);
    // zma.write_file("woofer_impedance.zma")?;

    // Option B: Convert directly into filter_design_lsp::ImpedanceMeasurement points
    let (_zma, _points) = shunt_channels_to_measurements(
        &ch1_v_amp,
        &ch2_v_dut,
        fs,
        rig,
        WelchConfig::default(),
        20.0,
        20_000.0,
    )?;

    // Option C (requires `features = ["fitting"]`):
    // Fit R_e, L_e, R_m, C_m, L_m (plus Leach / R2-L2 HF model) in one call:
    // let (zma, fit) = fit_measured_driver_impedance(
    //     &ch1_v_amp, &ch2_v_dut, fs, rig, WelchConfig::default(),
    //     20.0, 20_000.0, DriverHfFitKind::Leach, DriverFitConfig::default(),
    // )?;
    Ok(())
}
```

---

### 8. Offline WAV Workflow (Record Externally, Analyze in Rust)

If you prefer to record stimuli in a DAW, Audacity, or REW and process the WAV files offline in Rust, use the built-in dependency-free WAV reader/writer (supports PCM 16/24/32-bit, IEEE float 32/64-bit, and `WAVE_FORMAT_EXTENSIBLE`):

```rust,no_run
use filter_design_measure::{
    LogSweepConfig, SweepDeconvConfig, WavData, WavSampleFormat,
    deconvolve_sweep, generate_log_sweep, read_wav_file, write_wav_file,
};

fn main() -> filter_design_measure::MeasureResult<()> {
    // 1. Export a sweep WAV to play from any external player / DAW
    let sweep = generate_log_sweep(LogSweepConfig::new(48_000.0, 3.0))?;
    let stimulus = sweep.with_post_silence(0.5)?;
    let wav_out = WavData::new(48_000, vec![stimulus])?;
    write_wav_file("sweep_48k.wav", &wav_out, WavSampleFormat::Float32)?;

    // 2. Load the recorded response WAV back in and deconvolve
    let wav_in = read_wav_file("recorded_mic.wav")?;
    let res = deconvolve_sweep(&sweep, &wav_in.channels[0], SweepDeconvConfig::default())?;
    println!("IR length: {} samples", res.impulse_response.samples.len());
    Ok(())
}
```

---

### 9. Practical Measurement Tips

- **Headroom & Clipping:** Drive sweeps and noise at **`-12 dBFS` to `-6 dBFS`** and always call `ensure_no_clipping(&capture.recorded, -0.1)` (or inspect `monitor_levels`). Even a single clipped sample corrupts impulse-response deconvolution and THD readings.
- **Impedance Rig Calibration:**
  1. Connect Ch 1 and Ch 2 together with no driver (open circuit) and measure $H_{21}(1\text{ kHz})$ to determine `channel2_gain_trim` so both preamp channels match to `< 0.01 dB`.
  2. Short the driver test clips together to measure `lead_resistance_ohm` (typically `0.05–0.2 Ω`).
- **Time Gate vs. Low-Frequency Resolution:** A quasi-anechoic gate of length $T_{\text{gate}}$ (e.g. `6 ms`) removes room reflections cleanly above $f_{\min} \approx 1 / T_{\text{gate}}$ (`~167 Hz`), while frequencies below $f_{\min}$ lose resolution. Measure low frequencies in the near field (~1 cm from the cone) and splice with the gated far-field curve for full-range crossover design.
- **Check Coherence:** For Welch $H_1$ and impedance measurements, inspect `coherence` — dips below `0.9` reveal room noise, hum, or loose test leads.

---

## Complete CLI Example

A full-featured measurement program covering all modes (`sweep`, `noise`, `mls`, `impedance`, `loopback`, `devices`) with live `cpal` capture, offline WAV analysis, built-in loudspeaker + room simulation, `.frd`/`.zma`/`.wav` export, and interactive `cartesius` dashboards is included in [`examples/01_loudspeaker_measurement.rs`](examples/01_loudspeaker_measurement.rs):

```bash
# Simulated Farina log-sweep with 2x2 interactive dashboard:
cargo run --release -p filter_design_measure --example 01_loudspeaker_measurement

# Simulated 2-channel impedance measurement + automatic driver fit:
cargo run --release -p filter_design_measure --example 01_loudspeaker_measurement --features fitting -- impedance

# Live soundcard sweep (Ch 1 = mic, Ch 2 = timing ref) + .frd export:
cargo run --release -p filter_design_measure --example 01_loudspeaker_measurement --features audio -- sweep --live --ref-ch --gate-ms 6.0 --out-frd driver.frd
```

## License

Dual-licensed under **MIT** or **Apache-2.0**.
