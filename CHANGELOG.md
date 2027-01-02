# Changelog

Alle wesentlichen Änderungen an `filter_design` und `filter_design_lsp` werden in dieser Datei dokumentiert.

## [filter_design 0.4.3] - 2027-01-02

### Behoben & Numerisch gehärtet
- **`Poly` & `serde` (`src/math/poly.rs`, `src/serde_tests.rs`):** Validierender Konstruktor `Poly::try_new` und invariantensichere `serde`-Deserialisierung (`TryFrom<PolySerde>` lehnt `NaN`/`±Inf` ab); `Poly::div_rem` entfernt vorzeitige globale Nullschwelle in der euklidischen Schleife und führt einen koeffizientenweisen Fehlerschranken-Track; `Poly::roots` berechnet den Skalierungsradius über `ln` (geklemmt auf `[-300, 300]`).
- **Konjugierten-Paarung & Log-Gain-Design-Pipeline (`src/zpk.rs`, `src/tf.rs`, `src/transform.rs`, `src/digital/bilinear.rs`, `src/digital/zpk2sos.rs`, `src/digital/sos.rs`):**
  - `split_conjugate_pairs` paart per nächstgelegenem euklidischem Nachbarn `|p - n.conj()|` (verhindert Kreuzpaarung von $j\omega$-Nullstellen bei ±1 ULP Jitter); `real_poly_from_roots` in `AnalogTf::from_zpk` / `DigitalTf::from_zpk` weist ungepaarte komplexe Wurzeln ab.
  - Relativer Schutz in `AnalogZpk::group_delay_omega` (`denom > 1e-30 * (1 + omega^2)`).
  - Über-/Unterlauf-Schutz in `lp2lp_zpk`, `lp2hp_zpk`, `lp2bp_zpk`, `lp2bs_zpk`.
  - Log-Gain-Pipeline (`design_digital_zpk_log_gain`, `zpk_parts_to_sos_log_gain`) vermeidet `f64`-Gain-Underflow bei hohen Ordnungen und tiefen Grenzfrequenzen (z. B. LR128 @ 20 Hz / 96 kHz).
- **Multirate (`src/digital/multirate.rs`):** `design_resample_prototype` nutzt konsistente `sample_rate_hz = 1.0`, `transition_hz = 0.20 * f_nyq`, `cutoff = 0.90 * f_nyq` und berücksichtigt `est.num_taps` (gerundet auf ungerade, geprüft gegen `MAX_FIR_TAPS`); `checked_mul` / `u128`-Zwischenwerte für 32-Bit-Sicherheit; In-Place-Wiederverwendung in `resample_poly_with_fir`; `decimate_zero_phase_iir` auf ungerade Ordnung 9 umgestellt (exakte DC-Verstärkung 1).
- **FIR & Remez (`src/digital/fir_opt.rs`, `src/digital/fir.rs`):**
  - `remez_with_config` erkennt diskrete Gitter-Fixpunkte; `remezord` und `FirFilter::design_remez_from_mask` erzwingen ungerade Tap-Zahl (`force_odd = true`) für alle vier Bandtypen.
  - `minimum_phase_with_config` nutzt `RealFftPlan`, entfernt das `65_536`-FFT-Limit, behandelt `n == 1` und nutzt für `half_magnitude: true` auf Typ-I-FIRs angehobene nichtnegative Spektralfaktorisierung sowie einen adaptiven `-300 dB`-Floor.
  - 4-fach ausgerollte FMA-Skalarprodukte (`dot_symmetric_unrolled`, `dot_antisymmetric_unrolled`, `dot_general_rev_unrolled`), reduzierte Ringpuffer-Speicherbelegung in `into_streaming` und neues `FirFilter::filtfilt` für gerade/antisymmetrische/allgemeine/Minimalphasen-FIRs.
- **LTI, Ordnungsschätzung, Biquad, SOS & Bessel (`src/lti.rs`, `src/order.rs`, `src/digital/biquad.rs`, `src/digital/sos.rs`, `src/prototypes/bessel.rs`):**
  - Skaleninvariantes `is_uniform_grid` (`tol = 1e-9 * dt`); auslöschungsfreies `WarpedEdges::Bandpass`/`Bandstop` und `nyquist_hz`-Clamping in `order.rs`; `exp()`-Skalierung und Overflow-Schutz in `estimate_bessel_order_and_gamma`.
  - Halbwinkelformeln in `Biquad::lowpass_q` / `highpass_q` und exakter DC-Null-Pfad in `steady_state_zi`.
  - Allokationsfreies `StreamingSos::set_steady_state` und Subnormal-Flush (`< 1e-300` / `< f32::MIN_POSITIVE`).
  - Statische 80-stellige `const`-Tabellen für Bessel-Pole (`1..=24`) statt Laufzeit-Double-Double-Wurzelsuche (im Test gegen den Solver verifiziert).
- **Englische Fehlermeldungen & Doku (`src/error.rs`, `src/zpk.rs`, `src/tf.rs`):** Alle 26 `FilterError`-Display-Meldungen sowie verbleibende deutsche `///`-Kommentare und Kontextstrings ins Englische übersetzt.

## [filter_design 0.4.2] - 2027-01-02

### Hinzugefügt & Optimiert
- **Reelle FFT (`RealFftPlan` in `src/math/fft.rs`):** Vorberechneter, allokations- und trigonometriefreier Real-to-Complex- / Complex-to-Real-Radix-2-Plan per $N/2$-Packing (`rfft`, `irfft`, `irfft_unscaled`, `fft_size`, `spectrum_len`), vollständig `no_std` + `alloc`-kompatibel ohne externe FFT-Abhängigkeit.
- **`FirConvolver`-Beschleunigung (`src/digital/fir.rs`):** Umstellung der Overlap-Save-Faltung auf `RealFftPlan` (nur $N/2 + 1$ hermitesche Frequenzbins statt komplexer $N$-Punkt-FFT, Slice-`memcpy`/`memset` statt `Complex64`-Kopierschleifen) sowie einmaliges Einmultiplizieren der `1 / N`-IFFT-Normierung in das Kernelspektrum `h_spec` (`irfft_unscaled` im Hot-Path ohne Skalierungsschleife).

## [filter_design 0.4.1 / filter_design_lsp 0.3.1] - 2026-12-31

### Behoben
- **`filter_design` (`upfirdn`, `src/digital/multirate.rs`):** Fehler `BufferLengthMismatch` bei `taps.len() < up` behoben (überstehende Null-Phasen des letzten Eingangs-Samples werden sauber auf `n_out` gekürzt).
- **`filter_design_lsp` (`LcFilter::from_pi_sections`, `src/lc/mod.rs` & `src/lc/spice.rs`):** Englische Fehlermeldung und SPICE-Netzlisten-Kommentare vereinheitlicht.

### Dokumentation
- Vollständige englische Rustdoc-Dokumentation inkl. lauffähiger Doctests für alle öffentlichen Funktionen, Methoden, Typen und Beispiele (`filter_design`: 443 Doctests, `filter_design_lsp`: 280 Doctests).

## [filter_design 0.4.0 / filter_design_lsp 0.3.0] - 2026-12-31

Phase 1–7 aus `review.md`:

### Hinzugefügt (Phase 7 – rein additiv in `filter_design_lsp`)
- **Unbegrenzter & akustischer Weichen-Optimierer + diskretes E-Reihen-Polishing (`src/fit/crossover_opt.rs`, `src/lc/eseries.rs`):**
  - 16-Parameter-Limit in `optimize_crossover` über `DynamicFitModel` / `run_dynamic_weighted_lm` aufgehoben.
  - Akustische Weichenoptimierung (`CrossoverAcousticOptConfig`, `optimize_crossover_acoustic`): Achsensumme, optionale Zweigziele, energetischer Off-Axis-Energiegang, $Z_{\min}$-Boden und thermische Verlustgrenze (`max_crossover_loss_watts`).
  - `ESeries::{neighbors, parallel_pair_candidates, best_parallel_pair}`, `ParallelCapPair` sowie diskretes E-Reihen-Polishing (`ESeriesPolishConfig`, `ESeriesPolishResult`, `polish_on_eseries`, `polish_on_eseries_with_config`, `polish_acoustic_on_eseries`, `OptimizedCrossover::polish_on_eseries*`) mit Peak-Ripple-Gewichtung, benachbarten 2-Parameter-Schritten, zweistufigem Spulen-Einfrieren + C/R-Retuning und optionalem simultanem $C_1 \parallel C_2$-Matching (3-Wege-LR4 20p auf E12: `0,907 dB` naiv $\to$ `0,620 dB` single-E12 / `0,195 dB` mit $C_1 \parallel C_2$ vs. `0,190 dB` kontinuierlich).
- **Deterministische Monte-Carlo-Toleranzanalyse (`src/sim/monte_carlo.rs`):** `ToleranceDistribution::{Uniform, TruncatedGaussian3Sigma}`, `ToleranceSpec`, `MonteCarloConfig`, `BandEnvelope`, `ScalarStats`, `ComponentSensitivity`, `MonteCarloResult`, `run_monte_carlo` und `MultiWayCrossover::monte_carlo` inkl. One-At-a-Time-Sensitivitätsranking.
- **Praxis-Schaltungsglieder, Pi-Ketten, Cauer Typ B/C & SPICE-Export (`src/lc/mod.rs`, `src/lc/synthesis.rs`, `src/lc/spice.rs`, `src/lc/topology.rs`, `src/sim/ac_branch.rs`, `src/lc/schematic.rs`):**
  - `PiSection`, `LcFilter::{from_pi_sections, pi_chain, cascade_coupled}`, `append_series_notch`, `append_driver_resonance_notch`, `append_parallel_notch`, `append_parallel_notch_from_spec`, `append_baffle_step`, `append_baffle_step_for_width` sowie passiver konstant-resistiver Brücken-T-Allpass (`StagePlacement::BridgedT`, `BridgedTRef`, `LadderStage::{bridged_t, as_bridged_t}`, `append_bridged_t_allpass`, singulärfreier 2×2-Knotensolver inkl. ASCII-/SVG-/RGB8-Schaltbild-Support).
  - Übertragerlose geradzahlige Chebyshev-II- und Cauer-(Elliptic-)Synthese (`EvenOrderPrototypeMode::{ExactTypeA, AutoTransformerless, TypeB, TypeC}`, `transformed_prototype_zpk`, `synthesize_normalized_lowpass_with_mode`, `LcFilter::design_with_even_mode`).
  - LTspice-/ngspice-kompatibler `.cir`-Netzlisten-Export (`LcFilter::to_spice_netlist`, `MultiWayCrossover::to_spice_netlist`) verifiziert per unabhängigem MNA-Solver (`< 1e-10`).

### Hinzugefügt (Phase 6 – neues Crate `filter_design_measure 0.1.0`)
- **Stimuli (`src/stimulus.rs`):** Farina-Log-Sweep inkl. `-6 dB/Okt.`-Inversfilter (`generate_log_sweep`, `LogSweep`, `LogSweepConfig`), Maximalfolgen (`generate_mls`, `MlsSequence`, Ordnungen `4..=20`, primitive Polynome über $\text{GF}(2)$), deterministisches weißes und rosa Rauschen (`generate_white_noise`, `generate_pink_noise`, `NoiseConfig`), `FadeWindow`, `apply_fade_in_out`, `dbfs_to_amplitude`, `amplitude_to_dbfs`.
- **Auswertung (`src/analysis.rs`):** `estimate_delay_samples` (FFT-Kreuzkorrelation + parabolische Subsample-Interpolation), `deconvolve_sweep` / `deconvolve_sweep_with_ref` (Kirkeby-Regularisierung + THD/$k_2$/$k_3$), `deconvolve_mls` (Sylvester-FHT inkl. Periodenmittelung), `GateConfig` / `apply_time_gate` / `ir_to_frd`, `smooth_fractional_octave_db` / `smooth_frd_fractional_octave`, `estimate_h1_welch` / `H1Spectrum` (inkl. Kohärenz $\gamma^2(f)$ & Laufzeitausrichtung) sowie `estimate_impedance_zma` (`ImpedanceWiring`, `ImpedanceRigConfig`).
- **WAV, `.cal`, Audio & Workflows (`src/wav.rs`, `src/calibration.rs`, `src/audio.rs`, `src/workflow.rs`, `src/error.rs`):** Abhängigkeitsfreier RIFF/WAVE-Reader/-Writer (PCM 16/24/32, IEEE Float 32/64, `WAVE_FORMAT_EXTENSIBLE`), `MicCalibration` (`.cal`, REW/ARTA/UMIK-1, `compensate_frd`), `monitor_levels`, `ensure_no_clipping`, `DuplexAudioBackend`, `SimulatedLoopbackBackend`, `calibrate_loopback_latency`, optionales `cpal`-Backend (`features = ["audio"]`), `ir_to_driver_acoustics`, `shunt_channels_to_measurements` sowie (Feature `fitting`) `fit_measured_driver_impedance`.

### Hinzugefügt (Phase 5 – rein additiv in `filter_design_lsp`)
- **Messdaten-I/O & Minimalphasen-Rekonstruktion (`src/io/frd_zma.rs`, `src/error.rs`):** REW-/ARTA-/VituixCAD-kompatible 2-/3-Spalten-Parser und Writer (`FrdCurve`, `FrdPoint`, `ZmaCurve`, `ZmaPoint`, `ImpedanceMeasurement`), stetige logarithmische Interpolation über gewrappte `±180°`-Phasengrenzen, Datei-I/O (`LspError::IoError`, `LspError::MeasurementParseError`) sowie `reconstruct_minimum_phase_deg` (Bode-Hilbert-Integral).
- **Akustische Übertragungs- & Abstrahlsimulation (`src/sim/crossover.rs`, `src/fit/extrema.rs`):** `DriverAcoustics`, `DriverResponse::{IdealFlat, MeasuredFrd}`, `SPL_REF_VOLTAGE_RMS`, `SPEED_OF_SOUND_MPS`, akustische Summen-/Winkel-/Abstandsberechnung (`way_acoustic_pressure_hz`, `way_spl_db_hz`, `acoustic_sum_hz`, `spl_sum_db_hz`, `spl_sum_db`, `CrossoverSweepResult::{spl_sum_db, way_spl_db, way_acoustic_phase_deg}`), Phasen-Tracking & Reverse-Null-Analyse (`CrossoverPairAlignment`, `analyze_crossover_pair`) sowie `acoustic_spl_ripple`.
- **Semi-Induktivitäts-, Bassreflex- & skalierte Verlustmodelle (`src/lc/load.rs`, `src/lc/mod.rs`, `src/lc/schematic.rs`, `src/fit/driver_id.rs`):** `VoiceCoilHfModel::{Simple, Leach, EddyLr2}`, `BassReflexPort` (inkl. `from_thiele_small`, Doppelhöcker-Impedanz), `LcFilter::with_inductor_losses_scaled`, erweitertes `recommended_zobel` sowie 5-/6-/7-Parameter-Treiberfit (`DriverHfFitKind`, `ExtendedDriverFitResult`, `guess_driver_model_from_measurement`, `fit_driver_impedance_model`, `fit_driver_zma`).

### Hinzugefügt (Phase 4 – rein additiv in `filter_design`)
- **Multirate-DSP (`src/digital/multirate.rs`):** Doppelt gespiegelte, allokationsfreie Polyphasen-Engine `PolyphaseFir` (`from_raw_taps`, `from_fir`, `decimator*`, `interpolator*`, `resampler*`, `process_into`, `process_into_f32`) sowie `upfirdn`, `resample_poly`, `resample_poly_with_fir`, `decimate_fir` und `decimate_zero_phase_iir`.
- **`f32`-Echtzeit-Audio-Streaming (`src/digital/sos.rs`, `src/digital/fir.rs`):** `set_steady_state_f32`, `process_sample_f32`, `process_chunk_f32`, `process_chunk_in_place_f32` und `process_into_f32` auf `StreamingSos` und `StreamingFir` mit interner `f64`-Zustandsarithmetik.
- **`#![no_std]` + `alloc` & optionales `serde` (`Cargo.toml`, `src/lib.rs`, `src/serde_tests.rs`):** `default = ["std"]`, vollständiger `no_std`+`alloc`+`libm`-Build bei `--no-default-features` sowie invariantensichere `serde`-Unterstützung (DTOs mit Validierung für `AnalogZpk`, `DigitalZpk`, `AnalogTf`, `DigitalTf`, `Biquad`, `SosFilter`, `FirFilter` und kanonisches `Poly`).
- **Parametrisches EQ-Fitting v2 (`src/fit/mod.rs`, `src/fit/eq_fit.rs`):** Dynamischer `DVector`/`DMatrix`-Levenberg-Marquardt-Löser (`DynamicFitModel`, `run_dynamic_weighted_lm`), unbegrenzte Bandanzahl, gemischte Topologien (`EqSectionKind`, `EqBand`, `EqTopology`, `GlobalGain` + `LowShelf` + `Peaking` + `HighShelf`), glatte Logit-/Tanh-Box-Constraints, separable schnelle Jacobi-Matrix, `fit_eq_topology`, `fit_eq_auto` (Greedy-Seeding) und direkte Rückgabe als stabiles `SosFilter`.

### Hinzugefügt (Phase 3 – rein additiv in `filter_design`)
- **FFT-Grundbaustein (`src/math/fft.rs`):** `fft_in_place` (Radix-2 Cooley-Tukey mit periodischer Twiddle-Nachführung + Bluestein-Chirp-Z für beliebige Längen) sowie vorberechneter, allokations- und trigonometriefreier `Radix2FftPlan`.
- **FIR-Performance & Overlap-Save (`src/digital/fir.rs`):**
  - Gecachte Symmetrieklasse `FirSymmetry::{Symmetric, Antisymmetric, General}` (`O(1)` für `symmetry()`, `is_linear_phase()`, `linear_phase_delay_samples()`).
  - Schnelle `freq_response`-Auswertung (Tschebyschow-Kosinus-/Sinusrekurrenz für Typ I–IV, 1× `sin_cos` + Phasenrekursion für `General`) sowie FFT-Batch-Auswertung `freqz_fft` / `freqz_fft_hz` in `O(K log K)`.
  - Branchloses `StreamingFir` mit doppelt gespiegeltem Ringpuffer und Symmetriefaltung für SIMD-Auto-Vektorisierung.
  - Allokationsfreie `filter_causal_into`, `filter_zero_phase_into`, `filter_zero_phase_with_scratch` (`FirZeroPhaseScratch`) sowie zustandsbehafteter Overlap-Save-FFT-Falter `FirConvolver` (`num_taps >= 128` automatisch in `filter_causal` / `filter_zero_phase`).
- **Erweiterte Fenster & optimale FIR-Synthese (`src/digital/fir_opt.rs`):**
  - Neue Fenster in `FirWindow`: `Tukey { alpha }`, `FlatTop`, `Gaussian { std }`, `DolphChebyshev { atten_db }`.
  - Gewichtetes Least-Squares-Design (`firls`, `firls_with_symmetry`, `FirFilter::design_ls*`, Typ I–IV) mit auslöschungsfreien analytischen Integralen.
  - Parks-McClellan / baryzentrischer Remez-Austausch (`remez`, `remez_with_config`, `remezord`, `remezord_bands`, `RemezType::{Bandpass, Differentiator, Hilbert}`, `RemezConfig`, `RemezOrderEstimate`, `FirFilter::{design_remez*, design_remez_from_mask, hilbert, differentiator}`).
  - Homomorphe Cepstrum-Minimalphasen-Faktorisierung (`minimum_phase`, `minimum_phase_with_config`, `MinimumPhaseConfig`, `FirFilter::to_minimum_phase*`).

### Hinzugefügt (Phase 2 – rein additiv in `filter_design`)
- **Repräsentations-Dreieck (`src/tf.rs`, `src/lti.rs`):**
  - `AnalogTf`, `DigitalTf`, `zpk2tf`, `tf2zpk`, `analog_zpk2tf`, `analog_tf2zpk`, `tf2sos`, `tf2sos_with_pairing`, `sos2tf`, `sos2zpk` (exakte geschlossene sektionsweise Extraktion), `freqs`, `freqz`.
  - Kontinuierliche Impuls- und Sprungantworten (`impulse_response`, `impulse_response_at`, `step_response`, `step_response_at`) für `AnalogZpk` und `AnalogTf` über balancierte kaskadierte Zustandsraum-Realisierung und `[10/10]`-Padé-Matrixexponential (Van Loan).
  - Diskrete `freqz`/`freqz_hz`, `impulse_response` und `step_response` auf `DigitalZpk`, `DigitalTf`, `SosFilter` und `FirFilter`.
- **Ordnungsschätzung (`src/order.rs`):** `OrderFamily::Bessel` und `besselord` (`1..=MAX_BESSEL_ORDER`).
- **Audio-EQ-Cookbook & SciPy-Punktfilter (`src/digital/biquad.rs`, `src/digital/sos.rs`):**
  - `Biquad::{peaking, low_shelf, high_shelf, allpass, lowpass_q, highpass_q, bandpass_skirt, bandpass_peak, notch, peak}`, freie Funktionen `iirnotch`, `iirpeak`.
  - `CombKind::{Notch, Peak}`, `iircomb_tf`, `iircomb`, `SosFilter::{comb, comb_notch, comb_peak}`.
- **`zpk2sos` & `filtfilt` auf SciPy-Niveau (`src/digital/zpk2sos.rs`, `src/digital/filtfilt.rs`):**
  - `SosPairing::{Nearest, KeepOdd, Minimal}`, `zpk2sos_with_pairing`, `SosFilter::from_digital_zpk_with_pairing`, gemeinsame Pol-Sortierung, logarithmisch verdichtetes Skalierungsgitter und kumulative $L_\infty$-Knotenskalierung.
  - `PadType::{Odd, Even, Constant, None}`, `FiltfiltMethod::{Pad, Gust}` (Gustafsson 1996 via Householder-QR + einseitiger Jacobi-SVD inkl. `irlen`), `FiltfiltConfig`, `SosFilter::{filtfilt_with_config, filtfilt_into_with_config, filtfilt_with_config_and_scratch}` sowie SciPy-exakte `default_padlen`.

### Geändert (Breaking, Phase 1)
- **`filter_design` (`0.4.0`):**
  - `FilterError`, `FilterFamily`, `FilterBand` und `FirWindow` sind nun `#[non_exhaustive]`.
  - Weichen-/LC-spezifische Varianten (`InvalidComponentValue`, `SynthesisFailed`, `WayIndexOutOfBounds`, `ComponentNotFound`) wurden aus `FilterError` entfernt; neue präzise DSP-Varianten: `MissingSampleRate`, `InvalidCoefficients`, `InvalidParameter`, `EvenTapsNotSupported`, `InvalidGridSize`, `UnstableFilter`.
  - `AnalogZpk`, `DigitalZpk` und `Biquad` kapseln ihre Felder privat über Getter (`zeros()`, `poles()`, `gain()`, `into_parts()`, `b()`, `a()`, `coeffs()`), um Invarianten (`a[0] == 1.0`, Endlichkeit) zu garantieren.
  - `FilterBand::Allpass` wurde entfernt; Allpass-Filter entstehen explizit über `SosFilter::allpass_1st`, `SosFilter::allpass_2nd`, `design_digital_allpass_1st_zpk` und `design_digital_allpass_2nd_zpk`.
  - Frequenzgang-Methoden auf `SosFilter` und `FirFilter` wurden auf `*_hz` vereinheitlicht (`*_at` als `#[deprecated(since = "0.4.0")]`-Wrapper erhalten).
  - `MAX_BESSEL_ORDER` und `mag_to_db` sind öffentlich re-exportiert; gemeinsame `chifit`-Helfer (`FitOutcome`, `fit_err`, `run_weighted_lm`, `dispatch_weighted_lm!`) liegen zentral in `filter_design::fit`.
- **`filter_design_lsp` (`0.3.0`):**
  - Eigenes `#[non_exhaustive]`-Fehlertyp-Paar `LspError` / `LspResult<T>` in `crate::error` mit `LspError::Dsp(FilterError)` sowie `InvalidComponentValue`, `SynthesisFailed`, `OptimizationFailed`, `WayIndexOutOfBounds`, `ComponentNotFound` und `DuplicateComponentLabel`.
  - `ESeries` und `LoadModel` sind `#[non_exhaustive]`; `MAX_LC_ORDER` wird öffentlich re-exportiert.
  - Neues Default-Feature `schematic` (`default = ["fitting", "schematic"]`); `format_si` wurde nach `lc::mod.rs` verschoben und die `[[example]]`-Targets deklarieren ihre `required-features`.
  - `LcFilter::cascade` prüft auf eindeutige Bauteil-Labels und gibt bei Kollision `Err(LspError::DuplicateComponentLabel(..))` zurück.
  - Duplizierte `chifit`-Helfer, `parallel_z` und `mag_to_db` wurden über `filter_design` bzw. `lc::mod.rs` dedupliziert.

### Behoben
- `eval_zpk_ratio` (`filter_design::zpk`): Multipliziert nun auch überschüssige Nullstellen (`&zeros[pairs..]`).
- `Biquad::group_delay_samples` (`filter_design::digital::biquad`): Exakte Vieta-Grenzwertbehandlung bei einfachen und doppelten Nullstellen auf dem Einheitskreis (z. B. `(-1.0, 0.5) -> 5/6`).
- `FirFilter::design_from_mask` (`filter_design::digital::fir`): Dichte Typ-I-Maskenprüfung über Tschebyschow-Kosinusrekurrenz inkl. 32-Punkte-Cluster um die Übergangskanten sowie explizites `Err(FilterError::ConvergenceFailure)` nach 48 Iterationen.
- `TransientConfig::periodic` (`filter_design_lsp::sim::transient`): Exakte Bluestein-Chirp-Z-FFT für beliebige Signallängen `N` (inkl. ungerader Längen ohne Nyquist-Bin), sodass `periodic` ohne implizites Zero-Padding exakt periodisch rechnet.
- `lc::schematic`: Scanline-Polygon-Fill mit 4×4-Subpixel-Abdeckung in `scene_to_rgb`, fraktionale Textskalierung (`scale.max(0.2)`) mit `fill_rect_aa` sowie physikalisch korrektes lineares sRGB-Alpha-Blending.

## [0.2.0] - 2026-12-26

### Hinzugefügt
- **Linearphasige digitale FIR-Filter (`src/digital/fir.rs`):**
  - `FirWindow` (`Rectangular`, `Hann`, `Hamming`, `Blackman`, `BlackmanHarris`, `Kaiser { beta }`) inkl. präziser `I_0`-Besselfunktion.
  - `KaiserOrderEstimate`, `kaiserord`, `FirFilter` (Windowed-Sinc für `LP`, `HP`, `BP`, `BS` mit Typ-I-Prüfung, `design_kaiser`, `design_from_mask`, `filter_causal`, `filter_zero_phase` ohne Betragsquadrierung `|H|²`, konstante Gruppenlaufzeit) sowie Ringpuffer-basiertes `StreamingFir`.
  - Beispiel `examples/08_fir_windowed_sinc.rs`: 2×2-`cartesius`-Dashboard (Fenstervergleich, Kaiser-Maskenentwurf LP/HP/BP/BS @ 60 dB, Gruppenlaufzeit FIR vs. elliptisches IIR, Zeitbereichs-Pulsvergleich).
- **Automatische Schaltbild-Generierung (`src/lc/schematic.rs`):**
  - `to_ascii_schematic()`, `to_svg_schematic(dark_theme)` und `render_schematic_rgb(width, height, dark_theme)` direkt auf `LcFilter` und `MultiWayCrossover` (L-Glied-Gruppierung, Spulen-/Kondensator-/Widerstands-/Masse-/Lautsprechersymbole inkl. Polaritätsanzeige, Stückliste mit Verlustparametern, Anti-Aliased RGB8-Software-Rasterizer inkl. 5×7-Bitmap-Schrift mit `Ω`, `µ`, `°`, `±`, `−` und Umlauten).
  - `format_si(val, unit)` auf Crate-Root re-exportiert.
- **Phase 8 – Visualisierung mit `cartesius` (`0.3.10`) & Dokumentation:**
  - 8 interaktive Beispielprogramme in `examples/` (jeweils mit GUI via `cartesius::run_static`, `--browser`-Export und `--save-html <pfad>`, sowie `--save-svg <pfad>` in `03`..`07`):
    - `01_prototype_comparison.rs`: Vergleich aller 6 Filterfamilien (Betrag, Phase, Gruppenlaufzeit, normierte Sprungantwort).
    - `02_band_transforms_and_filtfilt.rs`: Automatischer Maskenentwurf (`*ord`) für LP/HP/BP/BS sowie EKG-Testsignal (`StreamingSos` vs. nullphasiges `filtfilt`).
    - `03_lc_losses_and_eseries.rs`: 2×3-Dashboard eines 50-Ω-Chebyshev-I-LC-Bandpasses (Schaltbild als `RawImage`, Ideal vs. E24 vs. reale Verluste, entfaltete Phase, Dual-Y |Z<sub>in</sub>|/S<sub>11</sub>, thermische Bauteilverluste).
    - `04_fourth_order_three_way_speaker_crossover.rs`: Synchronisiertes 2×3-Dashboard einer realen 3-Wege-LR4-Weiche (20 V<sub>rms</sub>) inkl. Schaltbild (`RawImage`), Zweig-/Gesamtströmen, internen Bauteilströmen, Spitzenmarkern, |Z<sub>in,total</sub>|/Verlustleistung und transienten 450-Hz-Burst-Strömen (`simulate_transient`).
    - `05_chifit_driver_and_crossover_opt.rs` (`required-features = ["fitting"]`): 2×3-Dashboard mit Schaltbild (`RawImage`), 5-Parameter-Treiber-Impedanzfit (±1σ), Nyquist-Zobel-Tuning und 3-Wege-L/C-Nachoptimierung ab E12-Startwerten.
    - `06_third_order_crossover.rs`: Reale 3-Wege-Butterworth-Lautsprecherweiche **3. Ordnung** (N = 3, 18 dB/Okt., E24 T-Topologie `S1–S2–S3`, 500 Hz / 3,2 kHz, 20 V<sub>rms</sub>) als 2×3-Dashboard inkl. Schaltbild mit verpoltem Mitteltöner als Standard, Summenvergleich (verpolt vs. unverpolt), effektivem Phasengang & Quadratur, T-Glied-Bauteilströmen sowie |Z<sub>in</sub>|/Verlustleistung.
    - `07_second_order_crossover.rs`: Reale 3-Wege-LR2-Lautsprecherweiche **2. Ordnung** (N = 2, 12 dB/Okt., E24 L-Topologie `S1–S2`, 500 Hz / 3,2 kHz, 20 V<sub>rms</sub>) als 2×3-Dashboard inkl. Schaltbild mit zwingend verpoltem Mitteltöner, LR2- vs. BW2-Referenz (180°-Gegenphase), Summenvergleich (Allpass vs. Auslöschung), effektivem Phasengang (0°-Abgleich), L-Glied-Bauteilströmen sowie |Z<sub>in</sub>|/Verlustleistung.
  - Ausführbare Doc-Tests in `src/lib.rs` (IIR-Maskenentwurf + `filtfilt`, passives E24-LC-Filter + Tellegen-Leistungsbilanz) sowie in `src/fit/mod.rs` (`find_min_over_freq`).
  - Umfassende `README.md` (inkl. Dashboard-Vorschau und Crates.io-/Docs.rs-Badges) sowie `CHANGELOG.md`.
- **Phase 7 – `chifit`-Optimierung (`0.3.4`), Treiber-Identifikation & Extremwertsuche (Feature `fitting`):**
  - `src/fit/mod.rs`: Log-Reparametrisierung (θ = ln(x), x > 0), `dispatch_const_n!`-Makro (`N = 1..=16`) und gemeinsamer gewichteter Levenberg-Marquardt-Runner (`run_weighted_lm`).
  - `src/fit/extrema.rs`: 1D-Extremwertsuche in `ln(f)` über Gitter + Brent-Verfeinerung (`find_min_over_freq`, `find_max_over_freq`, `min_input_impedance`, `min_total_impedance`, `max_amp_current`, `max_component_current`, `max_component_loss`, `passband_ripple_db`, `sum_response_ripple`).
  - `src/fit/driver_id.rs`: Robuste Startwertschätzung (`guess_driver_from_measurement`), 5-Parameter-WLS-Impedanzfit (`fit_driver_impedance`) mit 1σ-Fehlern & χ<sup>2</sup><sub>ν</sub> sowie 2-Parameter-Zobel-Tuning (`tune_zobel`).
  - `src/fit/crossover_opt.rs`: Multi-Channel-Weichen-Nachoptimierung (`optimize_crossover`, `free_params`, `ParamSelector`) inkl. E-Reihen-Retuning bei eingefrorenen Spulen, weichem Impedanz-Boden (`z_freqs_hz`) und relativen 1σ-Sensitivitäten.
  - `src/fit/eq_fit.rs`: Parametrisches digitales Peaking-EQ-Fitting (`fit_parametric_eq`, `EqSection`, 1..=5 RBJ-Biquads).
- `Cargo.toml` (Crates.io-Release-Metadaten): `rust-version = "1.88"`, `chifit = "0.3.4"` (optional, Default-Feature `fitting`), `cartesius = "0.3.10"` (`dev-dependencies`), Keywords/Categories/Exclude-Regeln, `[package.metadata.docs.rs]`, `[profile.test] opt-level = 2` und `[[example]]` mit `required-features = ["fitting"]` für Beispiel 05.

### Geändert
- **Aufteilung in Cargo-Workspace mit zwei Crates (`crates/filter-design` & `crates/filter-design-lsp`):**
  - `filter-design` (v0.2.0, `default = []`, optionales Feature `fitting`): Analoge ZPK-Prototypen, Frequenztransformationen, `*ord`, `log_freq_grid`, digitale IIR- (`SosFilter`, `StreamingSos`, `filtfilt`) und linearphasige FIR-Filter (`FirFilter`, `FirWindow`, `kaiserord`, `StreamingFir`) sowie optional generische Brent-Extremwertsuche (`find_ripple_over_freq` ergänzt) und digitales EQ-Fitting.
  - `filter-design-lsp` (v0.2.0, `default = ["fitting"]`): Passive LC-Synthese, Verluste, E-Reihen, Lautsprecher-Treibermodelle, Schaltbilder, AC-/FFT-Transienten-Simulation sowie Treiber-/Zobel-/Weichen-Optimierung (re-exportiert Basis-Typen aus `filter-design`).
  - Beispiele neu zugeordnet und nach Ordnung nummeriert (`filter-design`: `01`..`03`; `filter-design-lsp`: `01_lc_losses_and_eseries`, `02_second_order_crossover`, `03_third_order_crossover`, `04_fourth_order_three_way_speaker_crossover`, `05_chifit_driver_and_crossover_opt`).
  - Eigene, LaTeX-freie `README.md`, `katex-header.html` und `LICENSE-*` in beiden Subcrates; Wurzel-`README.md` auf Workspace-Übersicht umgestellt.
- `src/fit/crossover_opt.rs`: `CrossoverFitModel::eval` nutzt nun einen allokationsfreien In-Place-Arbeitspuffer mit Parameter-Cache und schneller Bus-Port-Auswertung statt wiederholter `MultiWayCrossover`-Klonvorgänge pro Residuenpunkt.
- `src/sim/transient.rs` & `src/sim/ac_branch.rs`: Transiente FFT-Simulation wertet den DC-Bin exakt bei `0 Hz` aus, verzichtet auf `String`-/Heap-Allokationen in der inneren Frequenzschleife und halbiert den Spektrumspeicher über hermitesche Halbspektren.
- `src/lc/mod.rs`: `LcFilter::quantize_all_in_place` und `LcFilter::quantized_all` (Quantisierung von `L`, `C` und `R`) ergänzt; mehrfaches `append_zobel` / `append_lpad` vergibt automatisch eindeutige Bauteil-Labels (`Zobel2_R`, `LPad2_Rser`, …).
- `Cargo.toml` & `katex-header.html`: Automatische KaTeX-Formeldarstellung für sämtliche Rustdoc-Kommentare auf `docs.rs` aktiviert; alle Codeblöcke in `README.md` als reguläre `cargo test --doc`-Tests eingebunden.
- `src/sim/crossover.rs`: Test-Fixture `sample_lossy_three_way` für interne Tests in `src/fit/crossover_opt.rs` als `pub(crate)` freigegeben.
- Manifest-Warnung `unused dependency chifit` durch Einbindung von `src/fit` vollständig behoben.

### Behoben
- **Darlington-LC-Synthese bei ungleichen Abschlusswiderständen (`R_S != R_L`, `src/lc/synthesis.rs`):** Unabhängige Vorzeichenwahl für `ρ(∞)` (Topologie) und `ρ(0)` (Lastverhältnis `R_L / R_S`) verhindert das Invertieren des Lastverhältnisses bei `PiShuntFirst` bzw. `R_L < R_S` und weist physikalisch ohne Übertrager nicht realisierbare geradzahlige Kombinationen sauber mit `FilterError::SynthesisFailed` ab.
- **Ordnungsobergrenzen & numerische Stabilität hoher Ordnungen (`src/order.rs`, `src/prototypes/`, `src/math/elliptic_fn.rs`):** Schutz gegen OOM/Capacity-Panics bei extrem schmalen Übergangsbändern (`MAX_PROTOTYPE_ORDER = 64`, `MAX_LINKWITZ_RILEY_ORDER = 128`, `MAX_ELLIPTIC_ORDER = 32`), logarithmische/paarweise Verstärkungsberechnung in `cheb1ap`/`cheb2ap`/`ellipap` sowie auslöschungsfreie komplexe Jacobi-`cd`-Auswertung für kleine komplementäre Module `k'`.
- **Skalierungsinvariantes digitales Pre-Warping (`src/digital/bilinear.rs`):** Normiertes Pre-Warping vermeidet `(2·f_s)^N`-Zwischenüberläufe bzw. -unterläufe bei extrem hohen (GHz) oder niedrigen (µHz) Abtastraten.
- **Strikte FIR-Maskeneinhaltung (`src/digital/fir.rs`):** `FirFilter::design_from_mask` berücksichtigt symmetrische Durchlass-Welligkeit (±`gpass_db`) und verifiziert/justiert die Tap-Zahl bzw. Kaiser-Dämpfung an den Bandkanten und Nebenkeulen strikt nach.
- **Biquad- & `filtfilt`-Randfälle (`src/digital/biquad.rs`, `src/digital/filtfilt.rs`):** Schutz vor Division durch Null (`NaN`/`Inf`) in `steady_state_zi` und `dc_gain` bei Polen auf `z = 1`, explizite `a[0]`-Normierung in allen `Biquad`-Methoden und Stabilitätsprüfung vor `filtfilt`.
- **Mehrwege-Schaltbild-Layout & Label-Formatierung (`src/lc/schematic.rs`):** Kollisionsfreie Positionierung von `V_amp` und `R_amp` bei 2-Wege-Weichen ohne Kreuzung der `GND`-Sammelschiene sowie UTF-8-sichere, Suffix-erhaltende Label-Kürzung für kaskadierte Cauer-Filter.
- **Einheitliche digitale Frequenz- und Maskenvalidierung (`src/zpk.rs`, `src/digital/sos.rs`, `src/digital/fir.rs`):** `DigitalZpk`, `SosFilter` und `FirFilter` prüfen `freq_hz` nun konsistent gegen `[0, f_s/2]` inkl. `NaN`-Abweisung (`FilterError::InvalidCutoff`) und liefern bei fehlender `sample_rate_hz` in `design_from_mask` einheitlich `FilterError::InvalidSampleRate(0.0)`.
- **Reales Transducer-Gain `S₂₁` (`src/lc/mod.rs`):** `LcFilter::s21_transducer_db_hz` berücksichtigt nun auch ein per `.with_load(...)` ausgetauschtes `LoadModel`.
- **Physikalisch konsistente Bauteil-Labels nach Frequenztransformation (`src/lc/scaling.rs`):** Bei `Highpass`, `Bandpass` und `Bandstop` tragen Induktivitäten nun stets das Suffix `L` und Kapazitäten stets `C` (z. B. `S1_C`, `S2_L` beim Hochpass statt `S1_L`, `S2_C`); Cauer-Sperr-/Parallelsperrkreise nutzen `S{n}_Trap1_/Trap2_` bzw. `S{n}_Tank1_/Tank2_`.

## [0.1.0] - 2026-12-26

### Hinzugefügt
- **Phase 1 – Mathematisches Fundament & ZPK-Kern:**
  - Domänenspezifischer Fehlertyp `FilterError` (`thiserror`) & `FilterResult<T>` in `src/error.rs`.
  - Vollständige und unvollständige elliptische Integrale (AGM, Carlson-RF) sowie reelle/komplexe Jacobi-elliptische Funktionen in `src/math/elliptic_fn.rs`.
  - Polynomarithmetik (`Poly`) mit Horner-Auswertung, Division mit Rest, Gerad-/Ungerad-Zerlegung und Aberth-Ehrlich-Wurzelsuche in `src/math/poly.rs`.
  - `AnalogZpk`, `DigitalZpk`, analytische Gruppenlaufzeit und Phasen-Unwrapping (`unwrap_phase_rad`, `unwrap_phase_deg`) in `src/zpk.rs`.
- **Phase 2 – Analoge Tiefpass-Prototypen (`src/prototypes/`):**
  - `FilterFamily`, `BesselNorm` und `prototype_zpk` für Butterworth (`buttap`), Chebyshev I (`cheb1ap`), Chebyshev II (`cheb2ap`), Elliptisch/Cauer (`ellipap`, `elliptic_selectivity_k`), Bessel-Thomson (`besselap`) und Linkwitz-Riley (`linkwitz_riley_ap`).
- **Phase 3 – Frequenztransformationen & Automatische Ordnungsbestimmung:**
  - `FilterBand`, `lp2lp_zpk`, `lp2hp_zpk`, `lp2bp_zpk`, `lp2bs_zpk`, `allpass_1st_order_zpk`, `allpass_2nd_order_zpk`, `transform_analog_zpk`, `design_analog_zpk` in `src/transform.rs`.
  - `BandEdgesSpec`, `FilterMaskSpec`, `OrderFamily`, `OrderEstimate`, `estimate_filter_order`, `buttord`, `cheb1ord`, `cheb2ord`, `ellipord` und `design_analog_from_mask` in `src/order.rs`.
- **Phase 4 – Digitale IIR-Filter (`src/digital/`):**
  - `Biquad` (Jury-Stabilitätstest, Frequenzgang, Gruppenlaufzeit, `steady_state_zi`), `bilinear_zpk`, `design_digital_zpk`, `design_digital_allpass_1st_zpk`, `zpk2sos` (Pol-Nullstellen-Paarung & Gain-Verteilung).
  - `SosFilter`, kausales Echtzeit-`StreamingSos` (*Direct Form II Transposed*) und allokationsarmes nullphasiges `filtfilt` (`FiltfiltScratch`).
- **Phase 5 – Reale passive LC-Filter (`src/lc/`):**
  - `LcTopology`, `StagePlacement`, `TerminationSpec` (`VoltageSource`, `DoublyTerminated`, `chebyshev1_even_matched`).
  - `synthesize_normalized_lowpass` (geschlossene g<sub>k</sub>-Formeln + Darlington-/Fujisawa-Synthese) und `scale_normalized_ladder` für `LP`, `HP`, `BP`, `BS` (korrigierte Bandstop-g<sub>k</sub>-Skalierung).
  - `RealInductor` (R<sub>DC</sub>, Q<sub>L</sub>, C<sub>p</sub>), `RealCapacitor` (ESR, tan δ, ESL), `PassiveComponent`, `TwoTerminal`, `LPadAttenuator`, `ESeries` (`E6`..`E96`), `DriverResonance`, `SpeakerDriverLoad` und `LoadModel`.
  - `LcFilter` mit `design`, `design_from_mask`, `quantized`, `with_inductor_losses`, `with_capacitor_losses`, `with_load`, `append_lpad`, `append_zobel`, `eval_port_hz`, `s21_transducer_db_hz` und `s11_return_loss_db_hz`.
- **Phase 6 – AC- & Transiente Strom-/Leistungssimulation (`src/sim/`):**
  - Zweistufiger AC-Zweig-Solver (`ac_branch.rs`) mit auslöschungsfreier Vorwärtspropagation und rekursiver `TwoTerminal`-Zerlegung bis auf Bauteilebene.
  - Paralleler Mehrwege- und 3-Wege-Weichen-Simulator (`crossover.rs`: `Polarity`, `MidrangeBandpassKind`, `design_midrange_bandpass_lc`, `CrossoverWay`, `MultiWayCrossover`, `CrossoverAcSnapshot`, `CrossoverSweepResult`).
  - FFT-basierte Zeitbereichs-Stromsimulation (`transient.rs`: Radix-2 Cooley-Tukey, `TransientConfig`, `simulate_branch_transient`, `MultiWayCrossover::simulate_transient`, `sine_wave`, `sine_burst`, `log_chirp`).
  - Erweiterung von `FilterError` (`WayIndexOutOfBounds`, `ComponentNotFound`) sowie `LcFilter`-Hilfsmethoden (`prefix_labels_in_place`, `with_label_prefix`, `component_labels`, `cascade`, `simulate_ac_hz`) und `log_freq_grid`.
