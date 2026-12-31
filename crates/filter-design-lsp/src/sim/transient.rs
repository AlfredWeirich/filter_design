//! Time-domain current simulation via Hermitian FFT convolution (radix-2 & Bluestein chirp-z).
//!
//! Transforms arbitrary sampled input voltages $v_{\text{amp}}(t)$ into the
//! frequency domain, multiplies them exactly with the complex transfer functions and
//! transfer admittances from the AC network solver (including frequency-dependent
//! coil quality factor $Q_L(\omega)$ and driver impedance $Z_{\text{driver}}(j\omega)$) and
//! transforms all requested channel and component currents back into the time domain.

use core::f64::consts::{PI, TAU};
use filter_design::FilterError;
use num_complex::Complex64;

use crate::error::{LspError, LspResult};
use crate::lc::LcFilter;
use crate::sim::ac_branch::{
    FastBranchPort, FastBranchScratch, finish_branch_at_bus_fast, prepare_branch_at_bus_fast,
    solve_branch_from_source_fast,
};
use crate::sim::crossover::MultiWayCrossover;

/// Configuration of the FFT-based time-domain simulation (sample rate and zero padding).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TransientConfig {
    /// Sample rate `f_s` in hertz (`> 0`).
    pub sample_rate_hz: f64,
    /// Number of zero samples appended to avoid cyclic wrap-around of the filter ring-down.
    pub ringdown_pad_samples: usize,
}

impl TransientConfig {
    /// Default configuration with `100 ms` of ring-down zero padding.
    ///
    /// # Arguments
    /// * `sample_rate_hz` - Sample rate in hertz (finite, `> 0`).
    ///
    /// # Errors
    /// Returns an error if the sample rate is not finite or not positive.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design_lsp::TransientConfig;
    /// let cfg = TransientConfig::new(48_000.0)?;
    /// assert_eq!(cfg.sample_rate_hz, 48_000.0);
    /// assert_eq!(cfg.ringdown_pad_samples, 4_800);
    /// assert!(TransientConfig::new(0.0).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn new(sample_rate_hz: f64) -> LspResult<Self> {
        validate_sample_rate(sample_rate_hz)?;
        Ok(Self {
            sample_rate_hz,
            ringdown_pad_samples: (0.10 * sample_rate_hz).round() as usize,
        })
    }

    /// Periodic configuration without zero padding (exact for steady-state signals that contain
    /// a whole number of periods).
    ///
    /// # Arguments
    /// * `sample_rate_hz` - Sample rate in hertz (finite, `> 0`).
    ///
    /// # Errors
    /// Returns an error if the sample rate is not finite or not positive.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design_lsp::TransientConfig;
    /// let cfg = TransientConfig::periodic(48_000.0)?;
    /// assert_eq!(cfg.ringdown_pad_samples, 0);
    /// assert!(TransientConfig::periodic(f64::NAN).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn periodic(sample_rate_hz: f64) -> LspResult<Self> {
        validate_sample_rate(sample_rate_hz)?;
        Ok(Self {
            sample_rate_hz,
            ringdown_pad_samples: 0,
        })
    }

    /// Overrides the number of ring-down padding samples (builder style).
    ///
    /// # Arguments
    /// * `pad_samples` - Number of zero samples appended to the input signal.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design_lsp::TransientConfig;
    /// let cfg = TransientConfig::new(48_000.0)?.with_ringdown_pad(256);
    /// assert_eq!(cfg.ringdown_pad_samples, 256);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn with_ringdown_pad(mut self, pad_samples: usize) -> Self {
        self.ringdown_pad_samples = pad_samples;
        self
    }
}

/// Time-domain result of a single filter branch.
#[derive(Debug, Clone, PartialEq)]
pub struct BranchTransientResult {
    /// Name of the branch.
    pub name: String,
    /// Time axis in seconds.
    pub time_s: Vec<f64>,
    /// Branch input voltage in volts.
    pub v_in: Vec<f64>,
    /// Current into the branch in amperes.
    pub i_in: Vec<f64>,
    /// Load voltage in volts.
    pub v_load: Vec<f64>,
    /// Load current in amperes.
    pub i_load: Vec<f64>,
    /// Waveforms of all internal component currents as `(label, samples_in_amperes)`.
    pub component_currents: Vec<(String, Vec<f64>)>,
}

impl BranchTransientResult {
    /// Returns the current waveform of a component by label.
    ///
    /// # Arguments
    /// * `label` - Component label (see `LcFilter::component_labels`).
    ///
    /// # Returns
    /// `Some(samples)` in amperes, or `None` for an unknown label.
    ///
    /// # Examples
    ///
    /// ```
    /// use filter_design_lsp::{
    ///     FilterBand, FilterFamily, LcFilter, LcTopology, TerminationSpec, TransientConfig,
    ///     simulate_branch_transient, sine_wave,
    /// };
    /// let filter = LcFilter::design(
    ///     FilterFamily::Butterworth, 2, FilterBand::Lowpass { cutoff_hz: 1_000.0 },
    ///     TerminationSpec::VoltageSource { load_ohm: 8.0 }, LcTopology::TSeriesFirst,
    /// )?;
    /// let v = sine_wave(100.0, 1.0, 480, 48_000.0)?;
    /// let res = simulate_branch_transient(&filter, &v, TransientConfig::periodic(48_000.0)?)?;
    /// let label = res.component_currents[0].0.clone();
    /// assert_eq!(res.component_current(&label).unwrap().len(), 480);
    /// assert!(res.component_current("nope").is_none());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn component_current(&self, label: &str) -> Option<&[f64]> {
        self.component_currents
            .iter()
            .find(|(l, _)| l == label)
            .map(|(_, data)| data.as_slice())
    }
}

/// System-wide time-domain result of a parallel [`MultiWayCrossover`].
#[derive(Debug, Clone, PartialEq)]
pub struct CrossoverTransientResult {
    /// Time axis in seconds.
    pub time_s: Vec<f64>,
    /// Amplifier open-circuit voltage (EMF) in volts.
    pub v_amp: Vec<f64>,
    /// Terminal voltage on the common crossover bus in volts.
    pub v_bus: Vec<f64>,
    /// Total amplifier current in amperes.
    pub i_amp: Vec<f64>,
    /// Time-domain results of the individual parallel branches.
    pub ways: Vec<BranchTransientResult>,
}

/// Simulates the time-domain currents and voltages of a single [`LcFilter`] via FFT convolution
/// with the exact complex transfer functions (including frequency-dependent losses).
///
/// # Arguments
/// * `filter` - The filter branch to simulate.
/// * `v_source` - Sampled source voltage in volts.
/// * `config` - Sample rate and zero padding, see [`TransientConfig`].
///
/// # Returns
/// A [`BranchTransientResult`] whose vectors have the same length as `v_source`.
///
/// # Errors
/// Returns an error for an empty signal, an invalid sample rate or a failing AC solve.
///
/// # Examples
///
/// ```
/// use filter_design_lsp::{
///     FilterBand, FilterFamily, LcFilter, LcTopology, TerminationSpec, TransientConfig,
///     simulate_branch_transient, sine_wave,
/// };
/// let filter = LcFilter::design(
///     FilterFamily::Butterworth, 2, FilterBand::Lowpass { cutoff_hz: 1_000.0 },
///     TerminationSpec::VoltageSource { load_ohm: 8.0 }, LcTopology::TSeriesFirst,
/// )?;
/// // 10 full periods of a 100 Hz, 1 V sine: periodic (unpadded) steady state.
/// let v = sine_wave(100.0, 1.0, 4_800, 48_000.0)?;
/// let res = simulate_branch_transient(&filter, &v, TransientConfig::periodic(48_000.0)?)?;
/// assert_eq!(res.i_load.len(), v.len());
/// let peak = res.i_load.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
/// // ~ 1 V / 8 ohm in the passband.
/// assert!((peak - 0.125).abs() < 0.01);
/// assert!(simulate_branch_transient(&filter, &[], TransientConfig::periodic(48_000.0)?).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn simulate_branch_transient(
    filter: &LcFilter,
    v_source: &[f64],
    config: TransientConfig,
) -> LspResult<BranchTransientResult> {
    validate_signal(v_source, config.sample_rate_hz)?;

    let len = v_source.len();
    let n_fft = if config.ringdown_pad_samples == 0 {
        len
    } else {
        (len + config.ringdown_pad_samples)
            .max(2)
            .next_power_of_two()
    };
    let half = n_fft / 2;
    let has_nyquist = n_fft >= 2 && n_fft.is_multiple_of(2);
    let pos_end = if has_nyquist { half } else { half + 1 };
    let fs = config.sample_rate_hz;

    let mut x_spec = vec![Complex64::new(0.0, 0.0); n_fft];
    for (dst, &src) in x_spec.iter_mut().zip(v_source.iter()) {
        *dst = Complex64::new(src, 0.0);
    }
    fft_in_place(&mut x_spec, false);

    let comp_labels = filter.component_labels();
    let n_comp = comp_labels.len();
    let mut scratch = FastBranchScratch::default();
    let dc_port = solve_branch_from_source_fast(
        filter,
        0.0,
        Complex64::new(1.0, 0.0),
        &mut scratch,
    )?;

    let mut s_v_in = vec![Complex64::new(0.0, 0.0); n_fft];
    let mut s_i_in = vec![Complex64::new(0.0, 0.0); n_fft];
    let mut s_v_load = vec![Complex64::new(0.0, 0.0); n_fft];
    let mut s_i_load = vec![Complex64::new(0.0, 0.0); n_fft];
    // Stores only the (half + 1) non-redundant Hermitian frequency bins per component
    // and then transforms back through a single reused n_fft buffer.
    let n_bins = half + 1;
    let mut s_comp_half: Vec<Vec<Complex64>> = (0..n_comp)
        .map(|_| vec![Complex64::new(0.0, 0.0); n_bins])
        .collect();

    // Exact DC bin (f = 0 Hz, purely real).
    let x0 = x_spec[0].re;
    s_v_in[0] = Complex64::new(dc_port.v_in.re * x0, 0.0);
    s_i_in[0] = Complex64::new(dc_port.i_in.re * x0, 0.0);
    s_v_load[0] = Complex64::new(dc_port.v_load.re * x0, 0.0);
    s_i_load[0] = Complex64::new(dc_port.i_load.re * x0, 0.0);
    for (k, &ic) in scratch.comp_currents().iter().enumerate() {
        s_comp_half[k][0] = Complex64::new(ic.re * x0, 0.0);
    }

    // Positive frequencies without String/Vec allocations per bin.
    for (m, &xm) in x_spec.iter().enumerate().take(pos_end).skip(1) {
        let f = (m as f64) * fs / (n_fft as f64);
        let port = solve_branch_from_source_fast(filter, f, Complex64::new(1.0, 0.0), &mut scratch)?;
        let mir = n_fft - m;

        assign_hermitian(&mut s_v_in, m, mir, port.v_in * xm);
        assign_hermitian(&mut s_i_in, m, mir, port.i_in * xm);
        assign_hermitian(&mut s_v_load, m, mir, port.v_load * xm);
        assign_hermitian(&mut s_i_load, m, mir, port.i_load * xm);
        for (k, &ic) in scratch.comp_currents().iter().enumerate() {
            s_comp_half[k][m] = ic * xm;
        }
    }

    // Nyquist bin (purely real, only for even FFT length).
    if has_nyquist {
        let nyq_port = solve_branch_from_source_fast(
            filter,
            0.5 * fs,
            Complex64::new(1.0, 0.0),
            &mut scratch,
        )?;
        let xh = x_spec[half].re;
        s_v_in[half] = Complex64::new(nyq_port.v_in.re * xh, 0.0);
        s_i_in[half] = Complex64::new(nyq_port.i_in.re * xh, 0.0);
        s_v_load[half] = Complex64::new(nyq_port.v_load.re * xh, 0.0);
        s_i_load[half] = Complex64::new(nyq_port.i_load.re * xh, 0.0);
        for (k, &ic) in scratch.comp_currents().iter().enumerate() {
            s_comp_half[k][half] = Complex64::new(ic.re * xh, 0.0);
        }
    }

    let time_s: Vec<f64> = (0..len).map(|n| (n as f64) / fs).collect();
    let v_in = ifft_real_truncated(&mut s_v_in, len);
    let i_in = ifft_real_truncated(&mut s_i_in, len);
    let v_load = ifft_real_truncated(&mut s_v_load, len);
    let i_load = ifft_real_truncated(&mut s_i_load, len);

    // s_v_in serves as a reusable n_fft IFFT buffer for all component currents.
    let mut component_currents = Vec::with_capacity(n_comp);
    for (label, half_bins) in comp_labels.into_iter().zip(s_comp_half) {
        component_currents.push((
            label,
            ifft_from_half_spectrum(&half_bins, &mut s_v_in, len),
        ));
    }

    Ok(BranchTransientResult {
        name: "Branch".to_owned(),
        time_s,
        v_in,
        i_in,
        v_load,
        i_load,
        component_currents,
    })
}

impl MultiWayCrossover {
    /// Simulates the time-dependent currents and voltages of all parallel crossover branches and
    /// components for an arbitrary sampled amplifier voltage `v_amp`.
    ///
    /// # Arguments
    /// * `v_amp` - Sampled amplifier EMF in volts.
    /// * `config` - Sample rate and zero padding, see [`TransientConfig`].
    ///
    /// # Returns
    /// A [`CrossoverTransientResult`] with bus, amplifier and per-way waveforms.
    ///
    /// # Errors
    /// Returns an error for an empty signal, an invalid sample rate or a failing AC solve.
    ///
    /// # Examples
    ///
    /// ```
    /// # use filter_design_lsp::{CrossoverWay, FilterBand, FilterFamily, LcFilter, LcTopology, MultiWayCrossover, Polarity, TerminationSpec};
    /// # let way = |band| LcFilter::design(FilterFamily::Butterworth, 2, band, TerminationSpec::VoltageSource { load_ohm: 8.0 }, LcTopology::TSeriesFirst);
    /// # let xo = MultiWayCrossover::new(
    /// #     2.83,
    /// #     0.0,
    /// #     vec![
    /// #         CrossoverWay::new("woofer", way(FilterBand::Lowpass { cutoff_hz: 1_000.0 })?, Polarity::Normal),
    /// #         CrossoverWay::new("tweeter", way(FilterBand::Highpass { cutoff_hz: 1_000.0 })?, Polarity::Normal),
    /// #     ],
    /// # )?;
    /// # use filter_design_lsp::{TransientConfig, sine_wave};
    /// let v = sine_wave(100.0, 2.0, 4_800, 48_000.0)?;
    /// let res = xo.simulate_transient(&v, TransientConfig::periodic(48_000.0)?)?;
    /// assert_eq!(res.ways.len(), 2);
    /// assert_eq!(res.i_amp.len(), v.len());
    /// // Ideal amplifier (0 ohm): the bus follows the amplifier voltage.
    /// assert!(res.v_bus.iter().zip(&v).all(|(b, a)| (b - a).abs() < 1e-6));
    /// assert!(xo.simulate_transient(&[], TransientConfig::periodic(48_000.0)?).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn simulate_transient(
        &self,
        v_amp: &[f64],
        config: TransientConfig,
    ) -> LspResult<CrossoverTransientResult> {
        validate_signal(v_amp, config.sample_rate_hz)?;

        let len = v_amp.len();
        let n_fft = if config.ringdown_pad_samples == 0 {
            len
        } else {
            (len + config.ringdown_pad_samples)
                .max(2)
                .next_power_of_two()
        };
        let half = n_fft / 2;
        let has_nyquist = n_fft >= 2 && n_fft.is_multiple_of(2);
        let pos_end = if has_nyquist { half } else { half + 1 };
        let n_bins = half + 1;
        let fs = config.sample_rate_hz;

        let mut x_spec = vec![Complex64::new(0.0, 0.0); n_fft];
        for (dst, &src) in x_spec.iter_mut().zip(v_amp.iter()) {
            *dst = Complex64::new(src, 0.0);
        }
        fft_in_place(&mut x_spec, false);

        let n_ways = self.ways.len();
        let mut s_v_bus = vec![Complex64::new(0.0, 0.0); n_fft];
        let mut s_i_amp = vec![Complex64::new(0.0, 0.0); n_fft];

        let mut s_way_v_in: Vec<Vec<Complex64>> = (0..n_ways)
            .map(|_| vec![Complex64::new(0.0, 0.0); n_bins])
            .collect();
        let mut s_way_i_in: Vec<Vec<Complex64>> = (0..n_ways)
            .map(|_| vec![Complex64::new(0.0, 0.0); n_bins])
            .collect();
        let mut s_way_v_load: Vec<Vec<Complex64>> = (0..n_ways)
            .map(|_| vec![Complex64::new(0.0, 0.0); n_bins])
            .collect();
        let mut s_way_i_load: Vec<Vec<Complex64>> = (0..n_ways)
            .map(|_| vec![Complex64::new(0.0, 0.0); n_bins])
            .collect();

        let mut way_comp_labels: Vec<Vec<String>> = Vec::with_capacity(n_ways);
        let mut s_way_comp: Vec<Vec<Vec<Complex64>>> = Vec::with_capacity(n_ways);
        let mut way_scratches: Vec<FastBranchScratch> =
            (0..n_ways).map(|_| FastBranchScratch::default()).collect();
        let mut way_z_pair = vec![(Complex64::new(0.0, 0.0), Complex64::new(0.0, 0.0)); n_ways];
        let mut way_ports = vec![
            FastBranchPort {
                v_in: Complex64::new(0.0, 0.0),
                i_in: Complex64::new(0.0, 0.0),
                v_load: Complex64::new(0.0, 0.0),
                i_load: Complex64::new(0.0, 0.0),
            };
            n_ways
        ];

        for way in &self.ways {
            let labels = way.filter.component_labels();
            let comps = (0..labels.len())
                .map(|_| vec![Complex64::new(0.0, 0.0); n_bins])
                .collect();
            way_comp_labels.push(labels);
            s_way_comp.push(comps);
        }

        // Shared allocation-free unit-EMF solver (V_amp = 1 V) for any frequency f >= 0.
        let solve_unit_crossover_bin = |f: f64,
                                        scratches: &mut [FastBranchScratch],
                                        z_pairs: &mut [(Complex64, Complex64)],
                                        ports: &mut [FastBranchPort]|
         -> LspResult<(Complex64, Complex64)> {
            let mut y_total = Complex64::new(0.0, 0.0);
            let mut short_count = 0usize;
            for (w, way) in self.ways.iter().enumerate() {
                let (z_load, z_in) = prepare_branch_at_bus_fast(&way.filter, f, &mut scratches[w]);
                if z_in.norm_sqr() <= 1e-60 {
                    short_count += 1;
                } else {
                    y_total += Complex64::new(1.0, 0.0) / z_in;
                }
                z_pairs[w] = (z_load, z_in);
            }

            if short_count > 0 {
                if self.amp_output_ohm <= 0.0 {
                    return Err(LspError::SynthesisFailed(
                        "Kurzschluss (Z_in = 0 Ω) in einem Zweig an idealer Verstärkerquelle (R_amp = 0)"
                            .into(),
                    ));
                }
                let i_amp = Complex64::new(1.0 / self.amp_output_ohm, 0.0);
                let i_each = i_amp / (short_count as f64);
                for (w, way) in self.ways.iter().enumerate() {
                    let i_w = if z_pairs[w].1.norm_sqr() <= 1e-60 {
                        i_each
                    } else {
                        Complex64::new(0.0, 0.0)
                    };
                    ports[w] = finish_branch_at_bus_fast(
                        &way.filter,
                        f,
                        Complex64::new(0.0, 0.0),
                        i_w,
                        z_pairs[w].0,
                        &mut scratches[w],
                    );
                }
                return Ok((Complex64::new(0.0, 0.0), i_amp));
            }

            let v_bus = Complex64::new(1.0, 0.0)
                / (Complex64::new(1.0, 0.0) + y_total * self.amp_output_ohm);
            let mut i_amp = Complex64::new(0.0, 0.0);
            for (w, way) in self.ways.iter().enumerate() {
                let (z_load, z_in) = z_pairs[w];
                let i_w = if z_in.norm_sqr() <= 1e-60 {
                    Complex64::new(0.0, 0.0)
                } else {
                    v_bus / z_in
                };
                ports[w] = finish_branch_at_bus_fast(
                    &way.filter,
                    f,
                    v_bus,
                    i_w,
                    z_load,
                    &mut scratches[w],
                );
                i_amp += ports[w].i_in;
            }
            Ok((v_bus, i_amp))
        };

        // Exact DC bin (f = 0 Hz, purely real).
        let (dc_v_bus, dc_i_amp) = solve_unit_crossover_bin(
            0.0,
            &mut way_scratches,
            &mut way_z_pair,
            &mut way_ports,
        )?;
        let x0 = x_spec[0].re;
        s_v_bus[0] = Complex64::new(dc_v_bus.re * x0, 0.0);
        s_i_amp[0] = Complex64::new(dc_i_amp.re * x0, 0.0);
        for w in 0..n_ways {
            s_way_v_in[w][0] = Complex64::new(way_ports[w].v_in.re * x0, 0.0);
            s_way_i_in[w][0] = Complex64::new(way_ports[w].i_in.re * x0, 0.0);
            s_way_v_load[w][0] = Complex64::new(way_ports[w].v_load.re * x0, 0.0);
            s_way_i_load[w][0] = Complex64::new(way_ports[w].i_load.re * x0, 0.0);
            for (k, &ic) in way_scratches[w].comp_currents().iter().enumerate() {
                s_way_comp[w][k][0] = Complex64::new(ic.re * x0, 0.0);
            }
        }

        // Positive frequencies (allocation-free per bin).
        for (m, &xm) in x_spec.iter().enumerate().take(pos_end).skip(1) {
            let f = (m as f64) * fs / (n_fft as f64);
            let (v_bus_u, i_amp_u) = solve_unit_crossover_bin(
                f,
                &mut way_scratches,
                &mut way_z_pair,
                &mut way_ports,
            )?;
            let mir = n_fft - m;

            assign_hermitian(&mut s_v_bus, m, mir, v_bus_u * xm);
            assign_hermitian(&mut s_i_amp, m, mir, i_amp_u * xm);
            for w in 0..n_ways {
                s_way_v_in[w][m] = way_ports[w].v_in * xm;
                s_way_i_in[w][m] = way_ports[w].i_in * xm;
                s_way_v_load[w][m] = way_ports[w].v_load * xm;
                s_way_i_load[w][m] = way_ports[w].i_load * xm;
                for (k, &ic) in way_scratches[w].comp_currents().iter().enumerate() {
                    s_way_comp[w][k][m] = ic * xm;
                }
            }
        }

        // Nyquist bin (purely real, only for even FFT length).
        if has_nyquist {
            let (nyq_v_bus, nyq_i_amp) = solve_unit_crossover_bin(
                0.5 * fs,
                &mut way_scratches,
                &mut way_z_pair,
                &mut way_ports,
            )?;
            let xh = x_spec[half].re;
            s_v_bus[half] = Complex64::new(nyq_v_bus.re * xh, 0.0);
            s_i_amp[half] = Complex64::new(nyq_i_amp.re * xh, 0.0);
            for w in 0..n_ways {
                s_way_v_in[w][half] = Complex64::new(way_ports[w].v_in.re * xh, 0.0);
                s_way_i_in[w][half] = Complex64::new(way_ports[w].i_in.re * xh, 0.0);
                s_way_v_load[w][half] = Complex64::new(way_ports[w].v_load.re * xh, 0.0);
                s_way_i_load[w][half] = Complex64::new(way_ports[w].i_load.re * xh, 0.0);
                for (k, &ic) in way_scratches[w].comp_currents().iter().enumerate() {
                    s_way_comp[w][k][half] = Complex64::new(ic.re * xh, 0.0);
                }
            }
        }

        let time_s: Vec<f64> = (0..len).map(|n| (n as f64) / fs).collect();
        let v_bus = ifft_real_truncated(&mut s_v_bus, len);
        let i_amp = ifft_real_truncated(&mut s_i_amp, len);

        // s_v_bus serves as the single reusable n_fft IFFT work buffer for all branch and component channels.
        let mut ways = Vec::with_capacity(n_ways);
        for (w, (labels, comp_bins)) in way_comp_labels.into_iter().zip(s_way_comp).enumerate() {
            let v_in = ifft_from_half_spectrum(&s_way_v_in[w], &mut s_v_bus, len);
            let i_in = ifft_from_half_spectrum(&s_way_i_in[w], &mut s_v_bus, len);
            let v_load = ifft_from_half_spectrum(&s_way_v_load[w], &mut s_v_bus, len);
            let i_load = ifft_from_half_spectrum(&s_way_i_load[w], &mut s_v_bus, len);
            let mut component_currents = Vec::with_capacity(labels.len());
            for (label, half_bins) in labels.into_iter().zip(comp_bins) {
                component_currents.push((
                    label,
                    ifft_from_half_spectrum(&half_bins, &mut s_v_bus, len),
                ));
            }
            ways.push(BranchTransientResult {
                name: self.ways[w].name.clone(),
                time_s: time_s.clone(),
                v_in,
                i_in,
                v_load,
                i_load,
                component_currents,
            });
        }

        Ok(CrossoverTransientResult {
            time_s,
            v_amp: v_amp.to_vec(),
            v_bus,
            i_amp,
            ways,
        })
    }
}

/// Generates a stationary sine `v(t) = peak_volt * sin(2 pi f0 t)`.
///
/// # Arguments
/// * `freq_hz` - Frequency in hertz (`0 < f < fs/2`).
/// * `peak_volt` - Peak amplitude in volts (`>= 0`).
/// * `num_samples` - Number of samples (`>= 1`).
/// * `sample_rate_hz` - Sample rate in hertz (`> 0`).
///
/// # Errors
/// Returns an error for an invalid sample rate, a frequency outside `(0, fs/2)`, a negative
/// or non-finite amplitude, or zero samples.
///
/// # Examples
///
/// ```
/// use filter_design_lsp::sine_wave;
/// let v = sine_wave(1_000.0, 2.0, 48, 48_000.0)?;
/// assert_eq!(v.len(), 48);
/// assert_eq!(v[0], 0.0);
/// // 48 samples = exactly one period; quarter period is the peak.
/// assert!((v[12] - 2.0).abs() < 1e-12);
/// assert!(sine_wave(30_000.0, 1.0, 48, 48_000.0).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn sine_wave(
    freq_hz: f64,
    peak_volt: f64,
    num_samples: usize,
    sample_rate_hz: f64,
) -> LspResult<Vec<f64>> {
    validate_sample_rate(sample_rate_hz)?;
    if !freq_hz.is_finite() || freq_hz <= 0.0 || freq_hz >= 0.5 * sample_rate_hz {
        return Err(FilterError::InvalidCutoff {
            cutoff_hz: freq_hz,
            nyquist_hz: 0.5 * sample_rate_hz,
        }
        .into());
    }
    if !peak_volt.is_finite() || peak_volt < 0.0 {
        return Err(LspError::InvalidComponentValue {
            name: "peak_volt",
            value: peak_volt,
        });
    }
    if num_samples == 0 {
        return Err(FilterError::SignalTooShort { len: 0, min_len: 1 }.into());
    }

    let omega = TAU * freq_hz / sample_rate_hz;
    Ok((0..num_samples)
        .map(|n| peak_volt * (omega * (n as f64)).sin())
        .collect())
}

/// Generates a sine burst with a smooth Hann fade-in/out (up to one period each) followed by silence.
///
/// # Arguments
/// * `freq_hz` - Frequency in hertz (`0 < f < fs/2`).
/// * `peak_volt` - Peak amplitude in volts (`>= 0`).
/// * `burst_cycles` - Number of sine periods in the burst.
/// * `total_samples` - Total output length (`>= 1`); the tail is zero-filled.
/// * `sample_rate_hz` - Sample rate in hertz (`> 0`).
///
/// # Errors
/// Returns an error for an invalid sample rate, a frequency outside `(0, fs/2)`, a negative
/// or non-finite amplitude, or zero samples.
///
/// # Examples
///
/// ```
/// use filter_design_lsp::sine_burst;
/// let v = sine_burst(1_000.0, 1.0, 5, 480, 48_000.0)?;
/// assert_eq!(v.len(), 480);
/// // 5 cycles at 1 kHz / 48 kHz = 240 samples; the rest is silence.
/// assert!(v[240..].iter().all(|&x| x == 0.0));
/// assert!(v.iter().all(|x| x.abs() <= 1.0 + 1e-12));
/// assert!(sine_burst(1_000.0, 1.0, 5, 0, 48_000.0).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn sine_burst(
    freq_hz: f64,
    peak_volt: f64,
    burst_cycles: usize,
    total_samples: usize,
    sample_rate_hz: f64,
) -> LspResult<Vec<f64>> {
    validate_sample_rate(sample_rate_hz)?;
    if !freq_hz.is_finite() || freq_hz <= 0.0 || freq_hz >= 0.5 * sample_rate_hz {
        return Err(FilterError::InvalidCutoff {
            cutoff_hz: freq_hz,
            nyquist_hz: 0.5 * sample_rate_hz,
        }
        .into());
    }
    if !peak_volt.is_finite() || peak_volt < 0.0 {
        return Err(LspError::InvalidComponentValue {
            name: "peak_volt",
            value: peak_volt,
        });
    }
    if total_samples == 0 {
        return Err(FilterError::SignalTooShort { len: 0, min_len: 1 }.into());
    }

    let burst_len = (((burst_cycles as f64) * sample_rate_hz / freq_hz).round() as usize)
        .min(total_samples);
    let fade_len = ((sample_rate_hz / freq_hz).round() as usize).min(burst_len / 2);
    let omega = TAU * freq_hz / sample_rate_hz;

    let mut out = vec![0.0; total_samples];
    for (n, sample) in out.iter_mut().take(burst_len).enumerate() {
        let env = if burst_len == total_samples && n == 0 {
            1.0
        } else if fade_len > 0 && n < fade_len {
            0.5 * (1.0 - (PI * (n as f64) / (fade_len as f64)).cos())
        } else if fade_len > 0 && n >= burst_len - fade_len {
            let rem = burst_len - 1 - n;
            0.5 * (1.0 - (PI * (rem as f64) / (fade_len as f64)).cos())
        } else {
            1.0
        };
        *sample = peak_volt * env * (omega * (n as f64)).sin();
    }
    Ok(out)
}

/// Generates a logarithmic sine sweep (chirp) from `f_start_hz` to `f_end_hz`.
///
/// # Arguments
/// * `f_start_hz` - Start frequency in hertz (`> 0`, `< f_end_hz`).
/// * `f_end_hz` - End frequency in hertz (`< fs/2`).
/// * `peak_volt` - Peak amplitude in volts (`>= 0`).
/// * `num_samples` - Number of samples (`>= 2`).
/// * `sample_rate_hz` - Sample rate in hertz (`> 0`).
///
/// # Errors
/// Returns an error for an invalid sample rate, invalid band edges, a negative or non-finite
/// amplitude, or fewer than two samples.
///
/// # Examples
///
/// ```
/// use filter_design_lsp::log_chirp;
/// let v = log_chirp(20.0, 20_000.0, 1.5, 4_800, 48_000.0)?;
/// assert_eq!(v.len(), 4_800);
/// assert!(v.iter().all(|x| x.abs() <= 1.5 + 1e-12));
/// // Start must be below end.
/// assert!(log_chirp(2_000.0, 20.0, 1.0, 4_800, 48_000.0).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn log_chirp(
    f_start_hz: f64,
    f_end_hz: f64,
    peak_volt: f64,
    num_samples: usize,
    sample_rate_hz: f64,
) -> LspResult<Vec<f64>> {
    validate_sample_rate(sample_rate_hz)?;
    if !f_start_hz.is_finite()
        || !f_end_hz.is_finite()
        || f_start_hz <= 0.0
        || f_start_hz >= f_end_hz
        || f_end_hz >= 0.5 * sample_rate_hz
    {
        return Err(FilterError::InvalidBandEdges {
            low_hz: f_start_hz,
            high_hz: f_end_hz,
        }
        .into());
    }
    if !peak_volt.is_finite() || peak_volt < 0.0 {
        return Err(LspError::InvalidComponentValue {
            name: "peak_volt",
            value: peak_volt,
        });
    }
    if num_samples < 2 {
        return Err(FilterError::SignalTooShort {
            len: num_samples,
            min_len: 2,
        }
        .into());
    }

    let duration = ((num_samples - 1) as f64) / sample_rate_hz;
    let ratio = f_end_hz / f_start_hz;
    let ln_ratio = ratio.ln();
    let k = TAU * f_start_hz * duration / ln_ratio;

    Ok((0..num_samples)
        .map(|n| {
            let t = (n as f64) / sample_rate_hz;
            let phase = k * (ratio.powf(t / duration) - 1.0);
            peak_volt * phase.sin()
        })
        .collect())
}

#[inline]
fn assign_hermitian(spec: &mut [Complex64], m: usize, mir: usize, val: Complex64) {
    spec[m] = val;
    spec[mir] = val.conj();
}

fn ifft_real_truncated(spec: &mut [Complex64], len: usize) -> Vec<f64> {
    fft_in_place(spec, true);
    spec.iter().take(len).map(|c| c.re).collect()
}

/// Reconstructs the full Hermitian spectrum in `work` (`len == n_fft`) from `half_bins`
/// (`len == n_fft / 2 + 1`) and runs the IFFT without a new spectrum buffer.
fn ifft_from_half_spectrum(
    half_bins: &[Complex64],
    work: &mut [Complex64],
    len: usize,
) -> Vec<f64> {
    let n_fft = work.len();
    let half = n_fft / 2;
    let has_nyquist = n_fft >= 2 && n_fft.is_multiple_of(2);
    let pos_end = if has_nyquist { half } else { half + 1 };
    work[0] = Complex64::new(half_bins[0].re, 0.0);
    for (m, &v) in half_bins.iter().enumerate().take(pos_end).skip(1) {
        work[m] = v;
        work[n_fft - m] = v.conj();
    }
    if has_nyquist {
        work[half] = Complex64::new(half_bins[half].re, 0.0);
    }
    ifft_real_truncated(work, len)
}

/// Exact FFT/IFFT of arbitrary length `n`: radix-2 for powers of two, Bluestein chirp-z otherwise.
fn fft_in_place(buf: &mut [Complex64], inverse: bool) {
    let n = buf.len();
    if n <= 1 {
        return;
    }
    if n.is_power_of_two() {
        fft_radix2_in_place(buf, inverse);
    } else {
        fft_bluestein_in_place(buf, inverse);
    }
}

/// Exact Bluestein chirp-z transform for arbitrary non-power-of-two lengths `n`.
fn fft_bluestein_in_place(buf: &mut [Complex64], inverse: bool) {
    let n = buf.len();
    let m = (2 * n - 1).next_power_of_two();
    let sign = if inverse { 1.0 } else { -1.0 };
    let two_n = 2 * (n as u128);

    let mut chirp = Vec::with_capacity(n);
    for k in 0..n {
        let phase_idx = ((k as u128) * (k as u128)) % two_n;
        let angle = sign * PI * (phase_idx as f64) / (n as f64);
        chirp.push(Complex64::new(angle.cos(), angle.sin()));
    }

    let mut a = vec![Complex64::new(0.0, 0.0); m];
    let mut b = vec![Complex64::new(0.0, 0.0); m];
    for k in 0..n {
        a[k] = buf[k] * chirp[k];
        let wc = chirp[k].conj();
        b[k] = wc;
        if k > 0 {
            b[m - k] = wc;
        }
    }

    fft_radix2_in_place(&mut a, false);
    fft_radix2_in_place(&mut b, false);
    for (ai, &bi) in a.iter_mut().zip(b.iter()) {
        *ai *= bi;
    }
    fft_radix2_in_place(&mut a, true);

    let scale = if inverse { 1.0 / (n as f64) } else { 1.0 };
    for k in 0..n {
        buf[k] = a[k] * chirp[k] * scale;
    }
}

/// Iterative radix-2 Cooley–Tukey FFT/IFFT kernel for power-of-two lengths `n >= 2`.
fn fft_radix2_in_place(buf: &mut [Complex64], inverse: bool) {
    let n = buf.len();
    debug_assert!(n >= 2 && n.is_power_of_two());

    // Bit-reversal permutation.
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            buf.swap(i, j);
        }
    }

    let sign = if inverse { 1.0 } else { -1.0 };
    let mut len = 2usize;
    while len <= n {
        let half = len / 2;
        let angle = sign * TAU / (len as f64);
        let w_len = Complex64::new(angle.cos(), angle.sin());
        let mut start = 0usize;
        while start < n {
            let mut w = Complex64::new(1.0, 0.0);
            for k in 0..half {
                let u = buf[start + k];
                let v = buf[start + k + half] * w;
                buf[start + k] = u + v;
                buf[start + k + half] = u - v;
                w *= w_len;
            }
            start += len;
        }
        len <<= 1;
    }

    if inverse {
        let inv_n = 1.0 / (n as f64);
        for x in buf.iter_mut() {
            *x *= inv_n;
        }
    }
}

fn validate_sample_rate(sample_rate_hz: f64) -> LspResult<()> {
    if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
        return Err(FilterError::InvalidSampleRate(sample_rate_hz).into());
    }
    Ok(())
}

fn validate_signal(signal: &[f64], sample_rate_hz: f64) -> LspResult<()> {
    validate_sample_rate(sample_rate_hz)?;
    if signal.is_empty() {
        return Err(FilterError::SignalTooShort { len: 0, min_len: 1 }.into());
    }
    for &x in signal {
        if !x.is_finite() {
            return Err(LspError::InvalidComponentValue {
                name: "v_sample",
                value: x,
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lc::{LcTopology, LoadModel, SpeakerDriverLoad, TerminationSpec};
    use crate::prototypes::FilterFamily;
    use crate::sim::crossover::{CrossoverWay, MidrangeBandpassKind, design_midrange_bandpass_lc};
    use crate::transform::FilterBand;
    use core::f64::consts::SQRT_2;

    #[test]
    fn fft_roundtrip_is_exact_to_machine_precision() {
        for n in [128usize, 97, 480, 500] {
            let orig: Vec<Complex64> = (0..n)
                .map(|i| Complex64::new((0.17 * i as f64).sin(), (0.29 * i as f64).cos()))
                .collect();
            let mut buf = orig.clone();
            fft_in_place(&mut buf, false);
            fft_in_place(&mut buf, true);
            for (a, b) in orig.iter().zip(buf.iter()) {
                assert!(
                    (a - b).norm() < 1e-13,
                    "FFT-Roundtrip-Fehler bei N={n}: {:e}",
                    (a - b).norm()
                );
            }
        }
    }

    #[test]
    fn periodic_non_power_of_two_matches_ac_solver_over_full_buffer() {
        let term = TerminationSpec::VoltageSource { load_ohm: 8.0 };
        let woofer = LcFilter::design(
            FilterFamily::LinkwitzRiley,
            2,
            FilterBand::Lowpass { cutoff_hz: 1_000.0 },
            term,
            LcTopology::TSeriesFirst,
        )
        .unwrap();
        let tweeter = LcFilter::design(
            FilterFamily::LinkwitzRiley,
            2,
            FilterBand::Highpass { cutoff_hz: 1_000.0 },
            term,
            LcTopology::TSeriesFirst,
        )
        .unwrap();
        let xo = MultiWayCrossover::new(
            10.0,
            0.05,
            vec![
                CrossoverWay::normal("Woofer", woofer),
                CrossoverWay::inverted("Tweeter", tweeter),
            ],
        )
        .unwrap();

        let v_peak = SQRT_2 * 10.0;
        let ac = xo.solve_ac_hz(1_000.0).unwrap();
        for (len, fs) in [(480usize, 48_000.0), (483usize, 48_300.0)] {
            let v_in = sine_wave(1_000.0, v_peak, len, fs).unwrap();
            let tr = xo
                .simulate_transient(&v_in, TransientConfig::periodic(fs).unwrap())
                .unwrap();
            let i_amp_ref = Complex64::new(0.0, -v_peak) * (ac.i_amp_rms / ac.v_amp_rms);
            for (n, &got) in tr.i_amp.iter().enumerate().take(len) {
                let phase = TAU * 1_000.0 * (n as f64) / fs;
                let expected = (i_amp_ref * Complex64::from_polar(1.0, phase)).re;
                assert!(
                    (got - expected).abs() < 1e-11,
                    "Abweichung bei N={len}, fs={fs}, n={n}: got={got}, exp={expected}"
                );
            }
        }
    }

    #[test]
    fn transient_steady_state_sine_matches_ac_solver_and_kcl() {
        let term = TerminationSpec::VoltageSource { load_ohm: 8.0 };
        let woofer = LcFilter::design(
            FilterFamily::LinkwitzRiley,
            4,
            FilterBand::Lowpass { cutoff_hz: 450.0 },
            term,
            LcTopology::TSeriesFirst,
        )
        .unwrap()
        .with_inductor_losses(0.3, Some(40.0))
        .unwrap()
        .with_load(LoadModel::SpeakerDriver(
            SpeakerDriverLoad::new(6.5, 0.8e-3, None).unwrap(),
        ));
        let mid = design_midrange_bandpass_lc(
            FilterFamily::LinkwitzRiley,
            4,
            450.0,
            3_500.0,
            8.0,
            MidrangeBandpassKind::CascadedHighLow,
        )
        .unwrap()
        .with_inductor_losses(0.2, Some(45.0))
        .unwrap();
        let tweeter = LcFilter::design(
            FilterFamily::LinkwitzRiley,
            4,
            FilterBand::Highpass { cutoff_hz: 3_500.0 },
            term,
            LcTopology::TSeriesFirst,
        )
        .unwrap()
        .with_capacitor_losses(0.02, 0.001)
        .unwrap();

        let xo = MultiWayCrossover::three_way(
            20.0,
            0.08,
            CrossoverWay::normal("Woofer", woofer),
            CrossoverWay::normal("Midrange", mid),
            CrossoverWay::normal("Tweeter", tweeter),
        )
        .unwrap();

        let fs = 48_000.0;
        let num_samples = 12_000; // 0.25 s
        let v_peak = SQRT_2 * 20.0;
        let cfg = TransientConfig::new(fs).unwrap();

        for f0 in [250.0, 2_000.0] {
            let v_in = sine_wave(f0, v_peak, num_samples, fs).unwrap();
            let tr = xo.simulate_transient(&v_in, cfg).unwrap();
            let ac = xo.solve_ac_hz(f0).unwrap();

            // Sample-accurate KCL over the entire time range.
            for n in 0..num_samples {
                let i_sum: f64 = tr.ways.iter().map(|w| w.i_in[n]).sum();
                assert!((tr.i_amp[n] - i_sum).abs() < 1e-11);
            }

            // Settled middle window [0.06 s, 0.18 s] (exactly 30 resp. 240 full periods).
            // Measuring via RMS * sqrt(2) avoids discrete-sampling picket-fence errors.
            let i0 = (0.06 * fs) as usize;
            let i1 = (0.18 * fs) as usize;
            let rms_to_peak = |slice: &[f64]| -> f64 {
                let mean_sq = slice.iter().map(|&x| x * x).sum::<f64>() / (slice.len() as f64);
                SQRT_2 * mean_sq.sqrt()
            };
            let amp_peak_tr = rms_to_peak(&tr.i_amp[i0..i1]);
            let amp_peak_ac = ac.amp_current_peak_amp();
            let rel_amp = (amp_peak_tr - amp_peak_ac).abs() / amp_peak_ac;
            assert!(
                rel_amp < 1e-3,
                "Transiente Verstärker-Spitzenamplitude weicht bei {f0} Hz ab: tr={amp_peak_tr:.6}, ac={amp_peak_ac:.6}"
            );

            for (w_idx, way) in tr.ways.iter().enumerate() {
                let way_peak_tr = rms_to_peak(&way.i_in[i0..i1]);
                let way_peak_ac = SQRT_2 * ac.branches[w_idx].i_in_rms.norm();
                if way_peak_ac > 0.05 {
                    let rel_w = (way_peak_tr - way_peak_ac).abs() / way_peak_ac;
                    assert!(
                        rel_w < 1e-3,
                        "Zweig '{}' weicht bei {f0} Hz ab: tr={way_peak_tr:.6}, ac={way_peak_ac:.6}",
                        way.name
                    );
                }
            }
        }
    }

    #[test]
    fn signal_generators_produce_expected_lengths_and_finite_values() {
        let b = sine_burst(1_000.0, 10.0, 5, 2_000, 48_000.0).unwrap();
        assert_eq!(b.len(), 2_000);
        assert!(b.iter().all(|x| x.is_finite()));
        let c = log_chirp(20.0, 20_000.0, 10.0, 4_096, 48_000.0).unwrap();
        assert_eq!(c.len(), 4_096);
        assert!(c.iter().all(|x| x.is_finite()));
    }
}
