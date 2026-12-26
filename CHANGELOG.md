# Changelog

Alle wesentlichen Änderungen an `filter_design` werden in dieser Datei dokumentiert.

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
- `src/sim/crossover.rs`: Test-Fixture `sample_lossy_three_way` für interne Tests in `src/fit/crossover_opt.rs` als `pub(crate)` freigegeben.
- Manifest-Warnung `unused dependency chifit` durch Einbindung von `src/fit` vollständig behoben.

### Behoben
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
