//! Paralleler Mehrwege- und 3-Wege-Lautsprecher-Frequenzweichen-Simulator.
//!
//! Verbindet eine reale Verstärkerquelle ($V_{\text{amp,rms}}$, Innenwiderstand $R_{\text{amp}}$)
//! mit beliebig vielen parallelen [`CrossoverWay`]-Zweigen (z. B. Tieftöner, Mitteltöner,
//! Hochtöner) und berechnet Gesamt-Admittanz, Busspannung, Verstärkerstrom, phasenrichtige
//! Gesamtsumme sowie vollständige Leistungs- und Verlustbilanzen.

use core::f64::consts::{SQRT_2, TAU};
use num_complex::Complex64;

use filter_design::{FilterError, log_freq_grid, mag_to_db};

use crate::error::{LspError, LspResult};
use crate::io::FrdCurve;
use crate::lc::{LcFilter, LcTopology, TerminationSpec};
use crate::prototypes::FilterFamily;
use crate::sim::ac_branch::{BranchAcSnapshot, solve_branch_at_bus_hz};
use crate::transform::FilterBand;

/// Standard-Messspannung für die Lautsprecher-Kennschalldruckangabe ($\text{dB SPL} @ 2{,}83\,\text{V}_{\text{rms}} / 1\,\text{m}$).
pub const SPL_REF_VOLTAGE_RMS: f64 = 2.83;

/// Angenommene Schallgeschwindigkeit in Luft ($20\,^\circ\text{C}$) in $\text{m/s}$.
pub const SPEED_OF_SOUND_MPS: f64 = 343.0;

/// Intrinsischer komplexer Schalldruck-Frequenzgang eines Treibers bei $2{,}83\,\text{V}_{\text{rms}} / 1\,\text{m}$.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub enum DriverResponse {
    /// Idealer, phasengerader Treiber mit konstantem Kennschalldruck in $\text{dB SPL}$.
    IdealFlat {
        /// Kennschalldruck in $\text{dB SPL} @ 2{,}83\,\text{V}_{\text{rms}} / 1\,\text{m}$.
        sensitivity_db: f64,
    },
    /// Gemessener komplexer Frequenzgang aus einer `.frd`-Datei.
    MeasuredFrd(FrdCurve),
}

/// Akustische Beschreibung eines einzelnen Weichenzweigs (Eigenfrequenzgang & Einbaugeometrie).
#[derive(Debug, Clone, PartialEq)]
pub struct DriverAcoustics {
    /// Komplexer Treiber-Frequenzgang bei $2{,}83\,\text{V}_{\text{rms}} / 1\,\text{m}$.
    pub response: DriverResponse,
    /// Akustischer Tiefenversatz in $\text{mm}$ (`> 0` = akustisches Zentrum weiter hinten hinter der Schallwand).
    pub acoustic_offset_mm: f64,
    /// Vertikale Position des akustischen Zentrums relativ zur Bezugsachse in $\text{mm}$ (`> 0` = darüber).
    pub vertical_pos_mm: f64,
}

impl DriverAcoustics {
    /// Erzeugt ein ideales, flaches Treibermodell mit gegebenem Kennschalldruck und Tiefenversatz.
    pub fn ideal_flat(sensitivity_db: f64, acoustic_offset_mm: f64) -> LspResult<Self> {
        if !sensitivity_db.is_finite() {
            return Err(LspError::InvalidComponentValue {
                name: "sensitivity_db",
                value: sensitivity_db,
            });
        }
        if !acoustic_offset_mm.is_finite() {
            return Err(LspError::InvalidComponentValue {
                name: "acoustic_offset_mm",
                value: acoustic_offset_mm,
            });
        }
        Ok(Self {
            response: DriverResponse::IdealFlat { sensitivity_db },
            acoustic_offset_mm,
            vertical_pos_mm: 0.0,
        })
    }

    /// Erzeugt ein akustisches Treibermodell aus einer gemessenen `.frd`-Kurve.
    pub fn measured_frd(curve: FrdCurve) -> Self {
        Self {
            response: DriverResponse::MeasuredFrd(curve),
            acoustic_offset_mm: 0.0,
            vertical_pos_mm: 0.0,
        }
    }

    /// Setzt die vertikale Treiberposition in $\text{mm}$ auf der Schallwand.
    pub fn with_vertical_pos_mm(mut self, vertical_pos_mm: f64) -> LspResult<Self> {
        if !vertical_pos_mm.is_finite() {
            return Err(LspError::InvalidComponentValue {
                name: "vertical_pos_mm",
                value: vertical_pos_mm,
            });
        }
        self.vertical_pos_mm = vertical_pos_mm;
        Ok(self)
    }

    /// Setzt den akustischen Tiefenversatz in $\text{mm}$ (`> 0` = zurückversetzt).
    pub fn with_acoustic_offset_mm(mut self, acoustic_offset_mm: f64) -> LspResult<Self> {
        if !acoustic_offset_mm.is_finite() {
            return Err(LspError::InvalidComponentValue {
                name: "acoustic_offset_mm",
                value: acoustic_offset_mm,
            });
        }
        self.acoustic_offset_mm = acoustic_offset_mm;
        Ok(self)
    }
}

/// Auswertung der akustischen Phasenkopplung und Reverse-Null-Tiefe zweier benachbarter Wege.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CrossoverPairAlignment {
    /// Nominelle Trennfrequenz in $\text{Hz}$.
    pub crossover_hz: f64,
    /// Frequenz im Untersuchungsband, bei der beide Wege denselben SPL liefern (falls vorhanden).
    pub equal_spl_freq_hz: Option<f64>,
    /// Schalldruckpegel des tieferen Wegs bei `crossover_hz` in $\text{dB SPL}$.
    pub low_spl_db_at_xo: f64,
    /// Schalldruckpegel des höheren Wegs bei `crossover_hz` in $\text{dB SPL}$.
    pub high_spl_db_at_xo: f64,
    /// Summenpegel beider Wege bei `crossover_hz` in $\text{dB SPL}$.
    pub sum_spl_db_at_xo: f64,
    /// Phasendifferenz $(\phi_{\text{high}} - \phi_{\text{low}})$ bei `crossover_hz`, gewrappt auf $(-180^\circ, 180^\circ]$.
    pub phase_diff_deg_at_xo: f64,
    /// Effektivwert der Phasendifferenz über das untersuchte Band in Grad ($^\circ$).
    pub rms_phase_error_deg: f64,
    /// Maximale absolute Phasendifferenz im untersuchten Band in Grad ($^\circ$).
    pub max_phase_error_deg: f64,
    /// Summenpegel bei verpoltem höherem Weg (Reverse Null) bei `crossover_hz` in $\text{dB SPL}$.
    pub reverse_null_spl_db_at_xo: f64,
    /// Tiefe der Reverse Null bei `crossover_hz` in $\text{dB}$ (auf `[0, 140]` begrenzt).
    pub reverse_null_depth_db_at_xo: f64,
    /// Frequenz der tiefsten Reverse Null im untersuchten Band in $\text{Hz}$.
    pub deepest_reverse_null_freq_hz: f64,
    /// Maximale Tiefe der Reverse Null im untersuchten Band in $\text{dB}$.
    pub max_reverse_null_depth_db: f64,
}

pub(crate) fn validate_radiation_params(angle_deg: f64, distance_m: f64) -> LspResult<()> {
    if !angle_deg.is_finite() {
        return Err(LspError::InvalidComponentValue {
            name: "angle_deg",
            value: angle_deg,
        });
    }
    if !distance_m.is_finite() || distance_m <= 0.05 {
        return Err(LspError::InvalidComponentValue {
            name: "distance_m",
            value: distance_m,
        });
    }
    Ok(())
}

fn wrap_deg_180(deg: f64) -> f64 {
    let mut w = (deg + 180.0).rem_euclid(360.0) - 180.0;
    if w <= -180.0 {
        w += 360.0;
    }
    w
}

pub(crate) fn eval_way_acoustic_pressure(
    polarity: Polarity,
    acoustics: &DriverAcoustics,
    v_load_rms: Complex64,
    freq_hz: f64,
    angle_deg: f64,
    distance_m: f64,
) -> LspResult<Complex64> {
    if !freq_hz.is_finite() || freq_hz <= 0.0 {
        return Err(FilterError::InvalidAnalogFrequency(freq_hz).into());
    }
    validate_radiation_params(angle_deg, distance_m)?;

    let theta = angle_deg.to_radians();
    let y_mic = distance_m * theta.sin();
    let z_mic = distance_m * theta.cos();
    let y_drv = acoustics.vertical_pos_mm * 1e-3;
    let z_drv = -acoustics.acoustic_offset_mm * 1e-3;
    let r_drv = ((y_mic - y_drv).powi(2) + (z_mic - z_drv).powi(2))
        .sqrt()
        .max(1e-6);

    // Relative Laufzeit-/Abstandskopplung bezogen auf (distance_m, 1 m Referenzpegel).
    let delta_t = (r_drv - distance_m) / SPEED_OF_SOUND_MPS;
    let g_prop = (1.0 / r_drv) * Complex64::from_polar(1.0, -TAU * freq_hz * delta_t);

    let a_drv = match &acoustics.response {
        DriverResponse::IdealFlat { sensitivity_db } => {
            Complex64::new(10.0_f64.powf(*sensitivity_db / 20.0), 0.0)
        }
        DriverResponse::MeasuredFrd(frd) => frd.response_at_hz(freq_hz, 0.0),
    };

    let u_drive = polarity.sign() * (v_load_rms / SPL_REF_VOLTAGE_RMS);
    Ok(u_drive * a_drv * g_prop)
}

/// Elektrische Anschlusspolarität eines Lautsprecherzweigs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Polarity {
    /// Gleichphasiger Anschluss (`+1`).
    Normal,
    /// Verpolter Anschluss (`-1`, z. B. Mitteltöner bei LR2-Weichen 12 dB/Okt.).
    Inverted,
}

impl Polarity {
    /// Vorzeichenfaktor `+1.0` bzw. `-1.0`.
    #[inline]
    pub fn sign(self) -> f64 {
        match self {
            Self::Normal => 1.0,
            Self::Inverted => -1.0,
        }
    }
}

/// Bauart eines passiven Mitteltöner-Bandpasses in einer 3-Wege-Frequenzweiche.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MidrangeBandpassKind {
    /// Direkt über `lp2bp` transformiertes LC-Bandpass-Netzwerk.
    DirectBandpass,
    /// Praxisübliche Kaskade aus passivem Hochpass (`low_hz`) und Tiefpass (`high_hz`).
    CascadedHighLow,
}

/// Entwirft ein passives Mitteltöner-Bandpass-Filter für eine Spannungsquelle (`VoltageSource`).
pub fn design_midrange_bandpass_lc(
    family: FilterFamily,
    order: usize,
    low_hz: f64,
    high_hz: f64,
    load_ohm: f64,
    kind: MidrangeBandpassKind,
) -> LspResult<LcFilter> {
    if !low_hz.is_finite() || !high_hz.is_finite() || low_hz <= 0.0 || low_hz >= high_hz {
        return Err(FilterError::InvalidBandEdges { low_hz, high_hz }.into());
    }
    let term = TerminationSpec::VoltageSource { load_ohm };
    term.validate()?;

    match kind {
        MidrangeBandpassKind::DirectBandpass => LcFilter::design(
            family,
            order,
            FilterBand::Bandpass { low_hz, high_hz },
            term,
            LcTopology::TSeriesFirst,
        ),
        MidrangeBandpassKind::CascadedHighLow => {
            let hp = LcFilter::design(
                family,
                order,
                FilterBand::Highpass { cutoff_hz: low_hz },
                term,
                LcTopology::TSeriesFirst,
            )?;
            let lp = LcFilter::design(
                family,
                order,
                FilterBand::Lowpass { cutoff_hz: high_hz },
                term,
                LcTopology::TSeriesFirst,
            )?;
            hp.cascade(&lp, "HP", "LP")
        }
    }
}

/// Einzelner paralleler Zweig einer Mehrwege-Frequenzweiche.
#[derive(Debug, Clone, PartialEq)]
pub struct CrossoverWay {
    /// Name des Zweigs (z. B. `"Woofer"`, `"Midrange"`, `"Tweeter"`).
    pub name: String,
    /// Passives LC-Filter inklusive Verlusten, L-Pad, Zobel und Abschlusslast.
    pub filter: LcFilter,
    /// Elektrische Polarität des angeschlossenen Treibers.
    pub polarity: Polarity,
    /// Optionales akustisches Treibermodell (SPL, `.frd`, Tiefenversatz, vertikale Position).
    pub acoustics: Option<DriverAcoustics>,
}

impl CrossoverWay {
    /// Erzeugt einen Zweig mit expliziter Polarität.
    pub fn new(name: impl Into<String>, filter: LcFilter, polarity: Polarity) -> Self {
        Self {
            name: name.into(),
            filter,
            polarity,
            acoustics: None,
        }
    }

    /// Ergänzt das akustische Treiber- und Einbaumodell dieses Zweigs.
    pub fn with_acoustics(mut self, acoustics: DriverAcoustics) -> Self {
        self.acoustics = Some(acoustics);
        self
    }

    /// Erzeugt einen gleichphasig angeschlossenen Zweig ([`Polarity::Normal`]).
    pub fn normal(name: impl Into<String>, filter: LcFilter) -> Self {
        Self::new(name, filter, Polarity::Normal)
    }

    /// Erzeugt einen verpolt angeschlossenen Zweig ([`Polarity::Inverted`]).
    pub fn inverted(name: impl Into<String>, filter: LcFilter) -> Self {
        Self::new(name, filter, Polarity::Inverted)
    }
}

/// Parallele Mehrwege-Lautsprecher-Frequenzweiche mit realer Verstärkerquelle.
#[derive(Debug, Clone, PartialEq)]
pub struct MultiWayCrossover {
    /// Leerlauf-Effektivspannung der Verstärkerquelle in $\text{V}_{\text{rms}}$ ($> 0$).
    pub amp_voltage_rms: f64,
    /// Ausgangsimpedanz des Verstärkers inkl. Kabelwiderstand in $\Omega$ ($\ge 0$).
    pub amp_output_ohm: f64,
    /// Parallel am Verstärker-Bus angeschlossene Weichenzweige.
    pub ways: Vec<CrossoverWay>,
}

impl MultiWayCrossover {
    /// Erzeugt eine validierte Mehrwege-Frequenzweiche.
    pub fn new(
        amp_voltage_rms: f64,
        amp_output_ohm: f64,
        ways: Vec<CrossoverWay>,
    ) -> LspResult<Self> {
        if !amp_voltage_rms.is_finite() || amp_voltage_rms <= 0.0 {
            return Err(LspError::InvalidComponentValue {
                name: "amp_voltage_rms",
                value: amp_voltage_rms,
            });
        }
        if !amp_output_ohm.is_finite() || amp_output_ohm < 0.0 {
            return Err(LspError::InvalidComponentValue {
                name: "amp_output_ohm",
                value: amp_output_ohm,
            });
        }
        if ways.is_empty() {
            return Err(LspError::SynthesisFailed(
                "Eine Mehrwege-Weiche benötigt mindestens einen Zweig".into(),
            ));
        }
        Ok(Self {
            amp_voltage_rms,
            amp_output_ohm,
            ways,
        })
    }

    /// Bequemer Konstruktor für eine klassische **3-Wege-Lautsprecher-Frequenzweiche**
    /// (Tieftöner, Mitteltöner, Hochtöner).
    pub fn three_way(
        amp_voltage_rms: f64,
        amp_output_ohm: f64,
        woofer: CrossoverWay,
        midrange: CrossoverWay,
        tweeter: CrossoverWay,
    ) -> LspResult<Self> {
        Self::new(amp_voltage_rms, amp_output_ohm, vec![woofer, midrange, tweeter])
    }

    /// Berechnet sämtliche Spannungen, Ströme, Impedanzen und Verluste der Weiche bei `freq_hz`.
    pub fn solve_ac_hz(&self, freq_hz: f64) -> LspResult<CrossoverAcSnapshot> {
        if !freq_hz.is_finite() || freq_hz <= 0.0 {
            return Err(FilterError::InvalidAnalogFrequency(freq_hz).into());
        }

        let mut y_total = Complex64::new(0.0, 0.0);
        let mut short_way_count = 0usize;
        let mut way_z_in = Vec::with_capacity(self.ways.len());

        for way in &self.ways {
            let z_in = way.filter.input_impedance_hz(freq_hz);
            if z_in.norm_sqr() <= 1e-60 {
                short_way_count += 1;
            } else {
                y_total += Complex64::new(1.0, 0.0) / z_in;
            }
            way_z_in.push(z_in);
        }

        let v_amp = Complex64::new(self.amp_voltage_rms, 0.0);
        if short_way_count > 0 {
            if self.amp_output_ohm <= 0.0 {
                return Err(LspError::SynthesisFailed(
                    "Kurzschluss (Z_in = 0 Ω) in einem Zweig an idealer Verstärkerquelle (R_amp = 0)"
                        .into(),
                ));
            }
            let z_total = Complex64::new(0.0, 0.0);
            let v_bus = Complex64::new(0.0, 0.0);
            let i_amp = v_amp / self.amp_output_ohm;
            let mut branches = Vec::with_capacity(self.ways.len());
            for (way, z_in) in self.ways.iter().zip(way_z_in) {
                let mut snap = solve_branch_at_bus_hz(&way.filter, freq_hz, v_bus)?;
                if z_in.norm_sqr() <= 1e-60 {
                    snap.i_in_rms = i_amp / (short_way_count as f64);
                }
                branches.push(snap);
            }
            let p_amp_internal_loss_watts = i_amp.norm_sqr() * self.amp_output_ohm;
            let p_amp_total_watts = (v_amp * i_amp.conj()).re;
            return Ok(CrossoverAcSnapshot {
                freq_hz,
                v_amp_rms: v_amp,
                v_bus_rms: v_bus,
                i_amp_rms: i_amp,
                z_total,
                h_sum: Complex64::new(0.0, 0.0),
                h_sum_db: f64::NEG_INFINITY,
                p_amp_total_watts,
                p_amp_internal_loss_watts,
                p_bus_in_watts: 0.0,
                q_bus_in_var: 0.0,
                p_drivers_total_watts: 0.0,
                p_crossover_loss_watts: 0.0,
                efficiency: 0.0,
                branches,
            });
        }

        let z_total = if y_total.norm_sqr() <= 1e-60 {
            Complex64::new(1e30, 0.0)
        } else {
            Complex64::new(1.0, 0.0) / y_total
        };

        // Auslöschungsfreie Busspannung: V_bus = V_amp / (1 + R_amp * Y_total).
        let v_bus = v_amp / (Complex64::new(1.0, 0.0) + y_total * self.amp_output_ohm);

        let mut branches = Vec::with_capacity(self.ways.len());
        let mut i_amp = Complex64::new(0.0, 0.0);
        let mut h_sum = Complex64::new(0.0, 0.0);
        let mut p_drivers_total_watts = 0.0_f64;
        let mut p_crossover_loss_watts = 0.0_f64;

        for way in &self.ways {
            let snap = solve_branch_at_bus_hz(&way.filter, freq_hz, v_bus)?;
            i_amp += snap.i_in_rms;
            h_sum += way.polarity.sign() * (snap.v_load_rms / v_amp);
            p_drivers_total_watts += snap.p_load_watts;
            p_crossover_loss_watts += snap.p_loss_components_watts;
            branches.push(snap);
        }

        let s_bus = v_bus * i_amp.conj();
        let p_bus_in_watts = s_bus.re;
        let q_bus_in_var = s_bus.im;
        let p_amp_internal_loss_watts = i_amp.norm_sqr() * self.amp_output_ohm;
        let p_amp_total_watts = (v_amp * i_amp.conj()).re;
        let efficiency = if p_bus_in_watts > 0.0 {
            (p_drivers_total_watts / p_bus_in_watts).clamp(0.0, 1.0)
        } else {
            0.0
        };

        Ok(CrossoverAcSnapshot {
            freq_hz,
            v_amp_rms: v_amp,
            v_bus_rms: v_bus,
            i_amp_rms: i_amp,
            z_total,
            h_sum,
            h_sum_db: mag_to_db(h_sum.norm()),
            p_amp_total_watts,
            p_amp_internal_loss_watts,
            p_bus_in_watts,
            q_bus_in_var,
            p_drivers_total_watts,
            p_crossover_loss_watts,
            efficiency,
            branches,
        })
    }

    /// Simuliert einen kompletten Frequenz-Sweep über `freqs_hz`.
    pub fn simulate_sweep(&self, freqs_hz: &[f64]) -> LspResult<CrossoverSweepResult> {
        let mut snapshots = Vec::with_capacity(freqs_hz.len());
        for &f in freqs_hz {
            snapshots.push(self.solve_ac_hz(f)?);
        }
        Ok(CrossoverSweepResult {
            way_names: self.ways.iter().map(|w| w.name.clone()).collect(),
            freqs_hz: freqs_hz.to_vec(),
            snapshots,
            way_polarities: self.ways.iter().map(|w| w.polarity).collect(),
            way_acoustics: self.ways.iter().map(|w| w.acoustics.clone()).collect(),
        })
    }

    /// Komplexe akustische Schalldruckamplitude eines einzelnen Zweigs (relativ zu $1\,\text{m} / 2{,}83\,\text{V}_{\text{rms}}$).
    pub fn way_acoustic_pressure_hz(
        &self,
        way_idx: usize,
        freq_hz: f64,
        angle_deg: f64,
        distance_m: f64,
    ) -> LspResult<Complex64> {
        let way = self.ways.get(way_idx).ok_or(LspError::WayIndexOutOfBounds {
            index: way_idx,
            num_ways: self.ways.len(),
        })?;
        let acoustics = way.acoustics.as_ref().ok_or_else(|| {
            LspError::SynthesisFailed(format!(
                "Zweig '{}' besitzt kein akustisches Treibermodell (acoustics = None)",
                way.name
            ))
        })?;
        let snap = self.solve_ac_hz(freq_hz)?;
        eval_way_acoustic_pressure(
            way.polarity,
            acoustics,
            snap.branches[way_idx].v_load_rms,
            freq_hz,
            angle_deg,
            distance_m,
        )
    }

    /// Akustischer Schalldruckpegel eines einzelnen Zweigs in $\text{dB SPL}$.
    pub fn way_spl_db_hz(
        &self,
        way_idx: usize,
        freq_hz: f64,
        angle_deg: f64,
        distance_m: f64,
    ) -> LspResult<f64> {
        let p = self.way_acoustic_pressure_hz(way_idx, freq_hz, angle_deg, distance_m)?;
        Ok(mag_to_db(p.norm()))
    }

    /// Komplexe akustische Gesamtsumme aller Zweige unter Berücksichtigung von
    /// Kennschalldruck, `.frd`-Frequenzgang, Polarität, Tiefenversatz und vertikalem Abstrahlwinkel.
    pub fn acoustic_sum_hz(
        &self,
        freq_hz: f64,
        angle_deg: f64,
        distance_m: f64,
    ) -> LspResult<Complex64> {
        validate_radiation_params(angle_deg, distance_m)?;
        let snap = self.solve_ac_hz(freq_hz)?;
        let mut p_sum = Complex64::new(0.0, 0.0);
        for (way, branch) in self.ways.iter().zip(&snap.branches) {
            let acoustics = way.acoustics.as_ref().ok_or_else(|| {
                LspError::SynthesisFailed(format!(
                    "Zweig '{}' besitzt kein akustisches Treibermodell (acoustics = None)",
                    way.name
                ))
            })?;
            p_sum += eval_way_acoustic_pressure(
                way.polarity,
                acoustics,
                branch.v_load_rms,
                freq_hz,
                angle_deg,
                distance_m,
            )?;
        }
        Ok(p_sum)
    }

    /// Akustischer Summen-Schalldruckpegel in $\text{dB SPL}$ bei `freq_hz`.
    pub fn spl_sum_db_hz(
        &self,
        freq_hz: f64,
        angle_deg: f64,
        distance_m: f64,
    ) -> LspResult<f64> {
        let p = self.acoustic_sum_hz(freq_hz, angle_deg, distance_m)?;
        Ok(mag_to_db(p.norm()))
    }

    /// Akustischer Summen-Schalldruckpegel in $\text{dB SPL}$ über ein Frequenzraster `freqs_hz`.
    pub fn spl_sum_db(
        &self,
        freqs_hz: &[f64],
        angle_deg: f64,
        distance_m: f64,
    ) -> LspResult<Vec<f64>> {
        let mut out = Vec::with_capacity(freqs_hz.len());
        for &f in freqs_hz {
            out.push(self.spl_sum_db_hz(f, angle_deg, distance_m)?);
        }
        Ok(out)
    }

    /// Analysiert Pegelgleichheit, Phasen-Tracking und Reverse-Null-Tiefe zweier benachbarter Wege
    /// in einem Band der Breite `bandwidth_octaves` zentriert um `crossover_hz`.
    pub fn analyze_crossover_pair(
        &self,
        low_way_idx: usize,
        high_way_idx: usize,
        crossover_hz: f64,
        bandwidth_octaves: f64,
        angle_deg: f64,
        distance_m: f64,
    ) -> LspResult<CrossoverPairAlignment> {
        let num_ways = self.ways.len();
        let low_way = self
            .ways
            .get(low_way_idx)
            .ok_or(LspError::WayIndexOutOfBounds {
                index: low_way_idx,
                num_ways,
            })?;
        let high_way = self
            .ways
            .get(high_way_idx)
            .ok_or(LspError::WayIndexOutOfBounds {
                index: high_way_idx,
                num_ways,
            })?;
        let low_ac = low_way.acoustics.as_ref().ok_or_else(|| {
            LspError::SynthesisFailed(format!(
                "Zweig '{}' besitzt kein akustisches Treibermodell (acoustics = None)",
                low_way.name
            ))
        })?;
        let high_ac = high_way.acoustics.as_ref().ok_or_else(|| {
            LspError::SynthesisFailed(format!(
                "Zweig '{}' besitzt kein akustisches Treibermodell (acoustics = None)",
                high_way.name
            ))
        })?;
        if !crossover_hz.is_finite() || crossover_hz <= 0.0 {
            return Err(FilterError::InvalidAnalogFrequency(crossover_hz).into());
        }
        if !bandwidth_octaves.is_finite() || bandwidth_octaves <= 0.0 {
            return Err(LspError::InvalidComponentValue {
                name: "bandwidth_octaves",
                value: bandwidth_octaves,
            });
        }
        validate_radiation_params(angle_deg, distance_m)?;

        let eval_pair = |f: f64| -> LspResult<(Complex64, Complex64)> {
            let snap = self.solve_ac_hz(f)?;
            let pl = eval_way_acoustic_pressure(
                low_way.polarity,
                low_ac,
                snap.branches[low_way_idx].v_load_rms,
                f,
                angle_deg,
                distance_m,
            )?;
            let ph = eval_way_acoustic_pressure(
                high_way.polarity,
                high_ac,
                snap.branches[high_way_idx].v_load_rms,
                f,
                angle_deg,
                distance_m,
            )?;
            Ok((pl, ph))
        };

        let (pl_xo, ph_xo) = eval_pair(crossover_hz)?;
        let low_spl_db_at_xo = mag_to_db(pl_xo.norm());
        let high_spl_db_at_xo = mag_to_db(ph_xo.norm());
        let sum_spl_db_at_xo = mag_to_db((pl_xo + ph_xo).norm());
        let reverse_null_spl_db_at_xo = mag_to_db((pl_xo - ph_xo).norm());
        let reverse_null_depth_db_at_xo =
            (sum_spl_db_at_xo - reverse_null_spl_db_at_xo).clamp(0.0, 140.0);
        let phase_diff_deg_at_xo = wrap_deg_180((ph_xo.arg() - pl_xo.arg()).to_degrees());

        let half_factor = 2.0_f64.powf(0.5 * bandwidth_octaves);
        let grid = log_freq_grid(crossover_hz / half_factor, crossover_hz * half_factor, 129)?;

        let mut phase_sq_sum = 0.0_f64;
        let mut max_phase_error_deg = 0.0_f64;
        let mut deepest_reverse_null_freq_hz = crossover_hz;
        let mut max_reverse_null_depth_db = reverse_null_depth_db_at_xo;
        let mut prev_f = grid[0];
        let mut prev_diff_db = 0.0_f64;
        let mut equal_spl_freq_hz: Option<f64> = None;
        let mut best_eq_dist = f64::INFINITY;

        for (idx, &f) in grid.iter().enumerate() {
            let (pl, ph) = eval_pair(f)?;
            let pd = wrap_deg_180((ph.arg() - pl.arg()).to_degrees());
            phase_sq_sum += pd * pd;
            max_phase_error_deg = max_phase_error_deg.max(pd.abs());

            let s_db = mag_to_db((pl + ph).norm());
            let rn_db = mag_to_db((pl - ph).norm());
            let depth = (s_db - rn_db).clamp(0.0, 140.0);
            if depth > max_reverse_null_depth_db {
                max_reverse_null_depth_db = depth;
                deepest_reverse_null_freq_hz = f;
            }

            let diff_db = mag_to_db(pl.norm()) - mag_to_db(ph.norm());
            if idx > 0 && (prev_diff_db == 0.0 || prev_diff_db.signum() != diff_db.signum()) {
                let denom = diff_db - prev_diff_db;
                let f_cross = if denom.abs() > 1e-18 {
                    let frac = (-prev_diff_db / denom).clamp(0.0, 1.0);
                    (prev_f.ln() + frac * (f.ln() - prev_f.ln())).exp()
                } else {
                    prev_f
                };
                let dist = (f_cross / crossover_hz).ln().abs();
                if dist < best_eq_dist {
                    best_eq_dist = dist;
                    equal_spl_freq_hz = Some(f_cross);
                }
            }
            prev_f = f;
            prev_diff_db = diff_db;
        }

        let rms_phase_error_deg = (phase_sq_sum / (grid.len() as f64)).sqrt();

        Ok(CrossoverPairAlignment {
            crossover_hz,
            equal_spl_freq_hz,
            low_spl_db_at_xo,
            high_spl_db_at_xo,
            sum_spl_db_at_xo,
            phase_diff_deg_at_xo,
            rms_phase_error_deg,
            max_phase_error_deg,
            reverse_null_spl_db_at_xo,
            reverse_null_depth_db_at_xo,
            deepest_reverse_null_freq_hz,
            max_reverse_null_depth_db,
        })
    }

    /// Exportiert diese parallele Mehrwege-Weiche als LTspice-/ngspice-kompatible `.cir`-Netzliste.
    pub fn to_spice_netlist(&self) -> String {
        crate::lc::spice::crossover_to_spice_netlist(self)
    }

    /// Führt eine deterministische Monte-Carlo-Toleranzanalyse gemäß `config` aus.
    pub fn monte_carlo(&self, config: &crate::sim::MonteCarloConfig) -> LspResult<crate::sim::MonteCarloResult> {
        crate::sim::run_monte_carlo(self, config)
    }

    /// Erzeugt einen mehrzeiligen Unicode-/ASCII-Schaltplan aller parallelen Weichenzweige inkl. Stückliste.
    #[cfg(feature = "schematic")]
    pub fn to_ascii_schematic(&self) -> String {
        crate::lc::schematic::crossover_to_ascii_schematic(self)
    }

    /// Rendert die komplette parallele Mehrwege-Weiche als eigenständigen Vektor-SVG-Schaltplan.
    #[cfg(feature = "schematic")]
    pub fn to_svg_schematic(&self, dark_theme: bool) -> String {
        crate::lc::schematic::crossover_to_svg_schematic(self, dark_theme)
    }

    /// Rendert die komplette parallele Mehrwege-Weiche als anti-aliased RGB8-Bild
    /// (`width * height * 3` Bytes) zur direkten Anzeige als `cartesius::RawImage`-Kachel.
    #[cfg(feature = "schematic")]
    pub fn render_schematic_rgb(
        &self,
        width: u32,
        height: u32,
        dark_theme: bool,
    ) -> LspResult<Vec<u8>> {
        crate::lc::schematic::crossover_render_schematic_rgb(self, width, height, dark_theme)
    }
}

/// Systemweiter AC-Zustand einer Mehrwege-Weiche bei einer einzelnen Frequenz.
#[derive(Debug, Clone, PartialEq)]
pub struct CrossoverAcSnapshot {
    /// Ausgewertete Frequenz in $\text{Hz}$.
    pub freq_hz: f64,
    /// Leerlauf-Verstärkerspannung (EMK) in $\text{V}_{\text{rms}}$.
    pub v_amp_rms: Complex64,
    /// Gemeinsame Klemmenspannung am Weicheneingang in $\text{V}_{\text{rms}}$.
    pub v_bus_rms: Complex64,
    /// Vom Verstärker gelieferter Gesamtstrom in $\text{A}_{\text{rms}}$.
    pub i_amp_rms: Complex64,
    /// Gesamte Eingangs-Impedanz der parallelgeschalteten Weiche in $\Omega$.
    pub z_total: Complex64,
    /// Polaritätsrichtig summierte komplexe Spannungsübertragungsfunktion $\sum_b s_b V_{\text{load},b} / V_{\text{amp}}$.
    pub h_sum: Complex64,
    /// Pegel der Gesamtsumme in $\text{dB}$.
    pub h_sum_db: f64,
    /// Gesamte vom idealen Verstärkerkern abgegebene Wirkleistung in $\text{W}$.
    pub p_amp_total_watts: f64,
    /// Interne Verlustleistung im Verstärker-/Kabelwiderstand $R_{\text{amp}}$ in $\text{W}$.
    pub p_amp_internal_loss_watts: f64,
    /// An den Weichenklemmen aufgenommene Wirkleistung $\operatorname{Re}\{V_{\text{bus}} I_{\text{amp}}^*\}$ in $\text{W}$.
    pub p_bus_in_watts: f64,
    /// An den Weichenklemmen ausgetauschte Blindleistung in $\text{var}$.
    pub q_bus_in_var: f64,
    /// Summe der in allen Lautsprechertreibern umgesetzten Wirkleistungen in $\text{W}$.
    pub p_drivers_total_watts: f64,
    /// Summe aller thermischen Wirkverluste in den Weichenbauteilen in $\text{W}$.
    pub p_crossover_loss_watts: f64,
    /// Elektrischer Wirkungsgrad der Weiche $\eta = P_{\text{drivers}} / P_{\text{bus,in}}$.
    pub efficiency: f64,
    /// Detaillierte Zweig-Snapshots in derselben Reihenfolge wie `MultiWayCrossover::ways`.
    pub branches: Vec<BranchAcSnapshot>,
}

impl CrossoverAcSnapshot {
    /// Spitzenwert des Verstärker-Gesamtstroms $\hat{I}_{\text{amp}} = \sqrt{2}|I_{\text{amp,rms}}|$ in $\text{A}$.
    #[inline]
    pub fn amp_current_peak_amp(&self) -> f64 {
        SQRT_2 * self.i_amp_rms.norm()
    }
}

/// Ergebnisse eines Frequenz-Sweeps einer [`MultiWayCrossover`] mit bequemen Extraktoren.
#[derive(Debug, Clone, PartialEq)]
pub struct CrossoverSweepResult {
    /// Namen der Zweige in derselben Reihenfolge wie `MultiWayCrossover::ways`.
    pub way_names: Vec<String>,
    /// Ausgewertete Frequenzen in $\text{Hz}$.
    pub freqs_hz: Vec<f64>,
    /// Zugehörige System-Snapshots pro Frequenz.
    pub snapshots: Vec<CrossoverAcSnapshot>,
    way_polarities: Vec<Polarity>,
    way_acoustics: Vec<Option<DriverAcoustics>>,
}

impl CrossoverSweepResult {
    /// Akustischer Summen-Schalldruckpegel in $\text{dB SPL}$ ohne erneutes Lösen der Netzwerkgleichungen.
    pub fn spl_sum_db(&self, angle_deg: f64, distance_m: f64) -> LspResult<Vec<f64>> {
        validate_radiation_params(angle_deg, distance_m)?;
        let mut acoustics_refs = Vec::with_capacity(self.way_acoustics.len());
        for (idx, opt) in self.way_acoustics.iter().enumerate() {
            let ac = opt.as_ref().ok_or_else(|| {
                LspError::SynthesisFailed(format!(
                    "Zweig '{}' besitzt kein akustisches Treibermodell (acoustics = None)",
                    self.way_names[idx]
                ))
            })?;
            acoustics_refs.push(ac);
        }
        let mut out = Vec::with_capacity(self.snapshots.len());
        for snap in &self.snapshots {
            let mut p_sum = Complex64::new(0.0, 0.0);
            for ((&pol, &ac), branch) in self
                .way_polarities
                .iter()
                .zip(&acoustics_refs)
                .zip(&snap.branches)
            {
                p_sum += eval_way_acoustic_pressure(
                    pol,
                    ac,
                    branch.v_load_rms,
                    snap.freq_hz,
                    angle_deg,
                    distance_m,
                )?;
            }
            out.push(mag_to_db(p_sum.norm()));
        }
        Ok(out)
    }

    /// Akustischer Schalldruckpegel eines einzelnen Zweigs in $\text{dB SPL}$ über dem Sweep-Raster.
    pub fn way_spl_db(
        &self,
        way_idx: usize,
        angle_deg: f64,
        distance_m: f64,
    ) -> LspResult<Vec<f64>> {
        self.validate_way_idx(way_idx)?;
        validate_radiation_params(angle_deg, distance_m)?;
        let ac = self.way_acoustics[way_idx].as_ref().ok_or_else(|| {
            LspError::SynthesisFailed(format!(
                "Zweig '{}' besitzt kein akustisches Treibermodell (acoustics = None)",
                self.way_names[way_idx]
            ))
        })?;
        let pol = self.way_polarities[way_idx];
        let mut out = Vec::with_capacity(self.snapshots.len());
        for snap in &self.snapshots {
            let p = eval_way_acoustic_pressure(
                pol,
                ac,
                snap.branches[way_idx].v_load_rms,
                snap.freq_hz,
                angle_deg,
                distance_m,
            )?;
            out.push(mag_to_db(p.norm()));
        }
        Ok(out)
    }

    /// Akustische Phase eines einzelnen Zweigs in Grad ($^\circ$) über dem Sweep-Raster.
    pub fn way_acoustic_phase_deg(
        &self,
        way_idx: usize,
        angle_deg: f64,
        distance_m: f64,
    ) -> LspResult<Vec<f64>> {
        self.validate_way_idx(way_idx)?;
        validate_radiation_params(angle_deg, distance_m)?;
        let ac = self.way_acoustics[way_idx].as_ref().ok_or_else(|| {
            LspError::SynthesisFailed(format!(
                "Zweig '{}' besitzt kein akustisches Treibermodell (acoustics = None)",
                self.way_names[way_idx]
            ))
        })?;
        let pol = self.way_polarities[way_idx];
        let mut out = Vec::with_capacity(self.snapshots.len());
        for snap in &self.snapshots {
            let p = eval_way_acoustic_pressure(
                pol,
                ac,
                snap.branches[way_idx].v_load_rms,
                snap.freq_hz,
                angle_deg,
                distance_m,
            )?;
            out.push(p.arg().to_degrees());
        }
        Ok(out)
    }

    /// Pegelverlauf der phasenrichtigen Gesamtsumme in $\text{dB}$.
    pub fn sum_gain_db(&self) -> Vec<f64> {
        self.snapshots.iter().map(|s| s.h_sum_db).collect()
    }

    /// Spannungsübertragungsmaß $20\log_{10}|V_{\text{load},b} / V_{\text{amp}}|$ eines Zweigs in $\text{dB}$.
    pub fn way_gain_db(&self, way_idx: usize) -> LspResult<Vec<f64>> {
        self.validate_way_idx(way_idx)?;
        Ok(self
            .snapshots
            .iter()
            .map(|s| {
                let b = &s.branches[way_idx];
                let gain = if s.v_amp_rms.norm_sqr() <= 1e-60 {
                    0.0
                } else {
                    (b.v_load_rms / s.v_amp_rms).norm()
                };
                mag_to_db(gain)
            })
            .collect())
    }

    /// Betrag der Gesamtimpedanz $|Z_{\text{in,total}}(f)|$ in $\Omega$.
    pub fn total_impedance_mag_ohm(&self) -> Vec<f64> {
        self.snapshots.iter().map(|s| s.z_total.norm()).collect()
    }

    /// Phase der Gesamtimpedanz $\angle Z_{\text{in,total}}(f)$ in Grad ($^\circ$).
    pub fn total_impedance_phase_deg(&self) -> Vec<f64> {
        self.snapshots
            .iter()
            .map(|s| s.z_total.arg().to_degrees())
            .collect()
    }

    /// Effektivwert des Verstärker-Gesamtstroms $|I_{\text{amp,rms}}(f)|$ in $\text{A}$.
    pub fn amp_current_rms_amp(&self) -> Vec<f64> {
        self.snapshots.iter().map(|s| s.i_amp_rms.norm()).collect()
    }

    /// Phase des Verstärker-Gesamtstroms $\angle I_{\text{amp}}(f)$ in Grad ($^\circ$).
    pub fn amp_current_phase_deg(&self) -> Vec<f64> {
        self.snapshots
            .iter()
            .map(|s| s.i_amp_rms.arg().to_degrees())
            .collect()
    }

    /// Zweig-Eingangsstrom $|I_{\text{in},b}(f)|$ in $\text{A}_{\text{rms}}$.
    pub fn way_current_rms_amp(&self, way_idx: usize) -> LspResult<Vec<f64>> {
        self.validate_way_idx(way_idx)?;
        Ok(self
            .snapshots
            .iter()
            .map(|s| s.branches[way_idx].i_in_rms.norm())
            .collect())
    }

    /// Treiber-Laststrom $|I_{\text{load},b}(f)|$ in $\text{A}_{\text{rms}}$.
    pub fn way_driver_current_rms_amp(&self, way_idx: usize) -> LspResult<Vec<f64>> {
        self.validate_way_idx(way_idx)?;
        Ok(self
            .snapshots
            .iter()
            .map(|s| s.branches[way_idx].i_load_rms.norm())
            .collect())
    }

    /// Effektivstrom $|I_{k,\text{rms}}(f)|$ eines einzelnen Bauteils in $\text{A}$.
    pub fn component_current_rms_amp(
        &self,
        way_idx: usize,
        label: &str,
    ) -> LspResult<Vec<f64>> {
        self.validate_way_idx(way_idx)?;
        let mut out = Vec::with_capacity(self.snapshots.len());
        for s in &self.snapshots {
            let comp = s.branches[way_idx]
                .component(label)
                .ok_or_else(|| LspError::ComponentNotFound(label.to_owned()))?;
            out.push(comp.current_rms_amp());
        }
        Ok(out)
    }

    /// Verlustleistung $P_{\text{loss},k}(f)$ eines einzelnen Bauteils in $\text{W}$.
    pub fn component_power_loss_watts(
        &self,
        way_idx: usize,
        label: &str,
    ) -> LspResult<Vec<f64>> {
        self.validate_way_idx(way_idx)?;
        let mut out = Vec::with_capacity(self.snapshots.len());
        for s in &self.snapshots {
            let comp = s.branches[way_idx]
                .component(label)
                .ok_or_else(|| LspError::ComponentNotFound(label.to_owned()))?;
            out.push(comp.real_power_watts);
        }
        Ok(out)
    }

    /// Gesamte thermische Verlustleistung aller Weichenbauteile über der Frequenz in $\text{W}$.
    pub fn crossover_loss_watts(&self) -> Vec<f64> {
        self.snapshots
            .iter()
            .map(|s| s.p_crossover_loss_watts)
            .collect()
    }

    /// Gesamte in allen Treibern umgesetzte Wirkleistung über der Frequenz in $\text{W}$.
    pub fn drivers_power_watts(&self) -> Vec<f64> {
        self.snapshots
            .iter()
            .map(|s| s.p_drivers_total_watts)
            .collect()
    }

    /// Sucht im Raster das Impedanzminimum `(freq_hz, z_min_ohm)`.
    pub fn min_impedance_point(&self) -> Option<(f64, f64)> {
        self.snapshots
            .iter()
            .map(|s| (s.freq_hz, s.z_total.norm()))
            .filter(|(_, z)| z.is_finite())
            .min_by(|a, b| a.1.total_cmp(&b.1))
    }

    /// Sucht im Raster den maximalen Verstärkerstrom `(freq_hz, i_max_rms_amp)`.
    pub fn max_amp_current_point(&self) -> Option<(f64, f64)> {
        self.snapshots
            .iter()
            .map(|s| (s.freq_hz, s.i_amp_rms.norm()))
            .filter(|(_, i)| i.is_finite())
            .max_by(|a, b| a.1.total_cmp(&b.1))
    }

    fn validate_way_idx(&self, way_idx: usize) -> LspResult<()> {
        if way_idx >= self.way_names.len() {
            return Err(LspError::WayIndexOutOfBounds {
                index: way_idx,
                num_ways: self.way_names.len(),
            });
        }
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::lc::{DriverResonance, LoadModel, SpeakerDriverLoad};
    use crate::sim::log_freq_grid;
    use approx::assert_abs_diff_eq;

    pub(crate) fn sample_lossy_three_way() -> MultiWayCrossover {
        let term = TerminationSpec::VoltageSource { load_ohm: 8.0 };

        let woofer_driver = SpeakerDriverLoad::new(
            6.2,
            1.2e-3,
            Some(DriverResonance::from_thiele_small(6.2, 38.0, 4.2, 0.38).unwrap()),
        )
        .unwrap();
        let (wz_r, wz_c) = woofer_driver.recommended_zobel().unwrap();
        let mut woofer = LcFilter::design(
            FilterFamily::LinkwitzRiley,
            4,
            FilterBand::Lowpass { cutoff_hz: 450.0 },
            term,
            LcTopology::TSeriesFirst,
        )
        .unwrap()
        .with_inductor_losses(0.35, Some(40.0))
        .unwrap()
        .with_capacitor_losses(0.03, 0.001)
        .unwrap()
        .with_load(LoadModel::SpeakerDriver(woofer_driver));
        woofer.append_zobel(wz_r, wz_c).unwrap();

        let mid_driver = SpeakerDriverLoad::new(
            6.8,
            0.35e-3,
            Some(DriverResonance::from_thiele_small(6.8, 110.0, 3.6, 0.48).unwrap()),
        )
        .unwrap();
        let (mz_r, mz_c) = mid_driver.recommended_zobel().unwrap();
        let mut mid = design_midrange_bandpass_lc(
            FilterFamily::LinkwitzRiley,
            4,
            450.0,
            3_500.0,
            8.0,
            MidrangeBandpassKind::CascadedHighLow,
        )
        .unwrap()
        .with_inductor_losses(0.22, Some(45.0))
        .unwrap()
        .with_capacitor_losses(0.02, 0.0008)
        .unwrap()
        .with_load(LoadModel::SpeakerDriver(mid_driver));
        mid.append_lpad(3.0, 8.0).unwrap();
        mid.append_zobel(mz_r, mz_c).unwrap();

        let tweeter_driver = SpeakerDriverLoad::new(
            6.4,
            0.05e-3,
            Some(DriverResonance::from_thiele_small(6.4, 900.0, 2.8, 0.72).unwrap()),
        )
        .unwrap();
        let mut tweeter = LcFilter::design(
            FilterFamily::LinkwitzRiley,
            4,
            FilterBand::Highpass { cutoff_hz: 3_500.0 },
            term,
            LcTopology::TSeriesFirst,
        )
        .unwrap()
        .with_inductor_losses(0.15, Some(50.0))
        .unwrap()
        .with_capacitor_losses(0.015, 0.0005)
        .unwrap()
        .with_load(LoadModel::SpeakerDriver(tweeter_driver));
        tweeter.append_lpad(4.5, 8.0).unwrap();

        MultiWayCrossover::three_way(
            20.0,
            0.08,
            CrossoverWay::normal("Woofer", woofer),
            CrossoverWay::normal("Midrange", mid),
            CrossoverWay::normal("Tweeter", tweeter),
        )
        .unwrap()
    }

    #[test]
    fn three_way_kcl_kvl_and_tellegen_energy_conservation() {
        let xo = sample_lossy_three_way();
        let freqs = log_freq_grid(20.0, 20_000.0, 200).unwrap();
        let sweep = xo.simulate_sweep(&freqs).unwrap();

        for snap in &sweep.snapshots {
            let i_sum: Complex64 = snap.branches.iter().map(|b| b.i_in_rms).sum();
            assert!((snap.i_amp_rms - i_sum).norm() < 1e-12);
            let v_check = snap.v_bus_rms + snap.i_amp_rms * xo.amp_output_ohm;
            assert!((snap.v_amp_rms - v_check).norm() < 1e-12);

            let p_rhs = snap.p_crossover_loss_watts + snap.p_drivers_total_watts;
            let rel_err = (snap.p_bus_in_watts - p_rhs).abs() / snap.p_bus_in_watts.max(1e-12);
            assert!(
                rel_err < 1e-11,
                "Tellegen-Verletzung bei f={:.1} Hz: rel_err={rel_err:e}",
                snap.freq_hz
            );

            let p_amp_rhs = snap.p_amp_internal_loss_watts + snap.p_bus_in_watts;
            let rel_amp = (snap.p_amp_total_watts - p_amp_rhs).abs() / snap.p_amp_total_watts.max(1e-12);
            assert!(rel_amp < 1e-11);
        }

        assert!(sweep.min_impedance_point().is_some());
        assert!(sweep.max_amp_current_point().is_some());
    }

    #[test]
    fn three_way_current_routing_and_dc_rdc_divider_are_physical() {
        let xo = sample_lossy_three_way();

        let s_bass = xo.solve_ac_hz(50.0).unwrap();
        let i_w_bass = s_bass.branches[0].i_in_rms.norm();
        let i_m_bass = s_bass.branches[1].i_in_rms.norm();
        let i_t_bass = s_bass.branches[2].i_in_rms.norm();
        assert!(i_w_bass > 0.90 * s_bass.i_amp_rms.norm());
        // Kapazitiver Eingangsstrom in den ersten Hochtöner-Serienkondensator bleibt klein;
        // der eigentliche Hochtöner-Treiberstrom ist praktisch Null.
        assert!(i_t_bass < 0.05 * i_w_bass);
        assert!(s_bass.branches[2].i_load_rms.norm() < 0.001 * s_bass.branches[0].i_load_rms.norm());
        assert!(i_m_bass < 0.1 * i_w_bass);

        let s_mid = xo.solve_ac_hz(1_200.0).unwrap();
        let i_w_mid = s_mid.branches[0].i_in_rms.norm();
        let i_m_mid = s_mid.branches[1].i_in_rms.norm();
        let i_t_mid = s_mid.branches[2].i_in_rms.norm();
        assert!(i_m_mid > i_w_mid && i_m_mid > i_t_mid);

        let s_high = xo.solve_ac_hz(12_000.0).unwrap();
        let i_w_high = s_high.branches[0].i_in_rms.norm();
        let i_m_high = s_high.branches[1].i_in_rms.norm();
        let i_t_high = s_high.branches[2].i_in_rms.norm();
        assert!(i_t_high > i_m_high && i_t_high > 10.0 * i_w_high);

        // Reiner DC-Spannungsteiler bei 1 Hz auf ohmscher Last 8 Ohm mit zwei Serienspulen à 0.35 Ohm.
        let lp_rdc = LcFilter::design(
            FilterFamily::LinkwitzRiley,
            4,
            FilterBand::Lowpass { cutoff_hz: 450.0 },
            TerminationSpec::VoltageSource { load_ohm: 8.0 },
            LcTopology::TSeriesFirst,
        )
        .unwrap()
        .with_inductor_losses(0.35, None)
        .unwrap();
        let s_dc = lp_rdc.simulate_ac_hz(1.0, Complex64::new(10.0, 0.0)).unwrap();
        let r_dc_total = 0.70;
        let expected_v = 10.0 * 8.0 / (8.0 + r_dc_total);
        assert_abs_diff_eq!(s_dc.v_load_rms.norm(), expected_v, epsilon = 1e-3);
    }

    #[test]
    fn ideal_lr2_inverted_and_lr4_normal_sum_flat() {
        let term = TerminationSpec::VoltageSource { load_ohm: 8.0 };
        let freqs = log_freq_grid(40.0, 16_000.0, 80).unwrap();

        // Exakte 2-Wege-Linkwitz-Riley-Summation (ohne Kaskaden-Rückwirkung).
        for (order, tw_pol) in [(2usize, Polarity::Inverted), (4usize, Polarity::Normal)] {
            let wf = LcFilter::design(
                FilterFamily::LinkwitzRiley,
                order,
                FilterBand::Lowpass { cutoff_hz: 2_000.0 },
                term,
                LcTopology::TSeriesFirst,
            )
            .unwrap();
            let tw = LcFilter::design(
                FilterFamily::LinkwitzRiley,
                order,
                FilterBand::Highpass { cutoff_hz: 2_000.0 },
                term,
                LcTopology::TSeriesFirst,
            )
            .unwrap();
            let xo2 = MultiWayCrossover::new(
                10.0,
                0.0,
                vec![
                    CrossoverWay::normal("Woofer", wf),
                    CrossoverWay::new("Tweeter", tw, tw_pol),
                ],
            )
            .unwrap();
            let sweep = xo2.simulate_sweep(&freqs).unwrap();
            for (f, db) in freqs.iter().zip(sweep.sum_gain_db()) {
                assert!(
                    db.abs() < 1e-8,
                    "2-Wege LR{order} Abweichung bei {f:.1} Hz: {db:.2e} dB"
                );
            }
        }

        // 3-Wege-Linkwitz-Riley mit ungepuffertem passivem HP+LP-Mitteltöner-Bandpass:
        // Durch die reale Rückwirkung am unentkoppelten HP/LP-Kopplungsknoten entsteht eine
        // typische Überhöhung von ca. 2..3 dB (die in Phase 7 mit chifit glattgezogen wird),
        // aber bei korrekter Polarität kein Auslöschungseinbruch.
        for (order, mid_pol, max_spread_db) in [
            (2usize, Polarity::Inverted, 2.5_f64),
            (4usize, Polarity::Normal, 3.5_f64),
        ] {
            let wf = LcFilter::design(
                FilterFamily::LinkwitzRiley,
                order,
                FilterBand::Lowpass { cutoff_hz: 400.0 },
                term,
                LcTopology::TSeriesFirst,
            )
            .unwrap();
            let mid = design_midrange_bandpass_lc(
                FilterFamily::LinkwitzRiley,
                order,
                400.0,
                4_000.0,
                8.0,
                MidrangeBandpassKind::CascadedHighLow,
            )
            .unwrap();
            let tw = LcFilter::design(
                FilterFamily::LinkwitzRiley,
                order,
                FilterBand::Highpass { cutoff_hz: 4_000.0 },
                term,
                LcTopology::TSeriesFirst,
            )
            .unwrap();

            let xo = MultiWayCrossover::three_way(
                10.0,
                0.0,
                CrossoverWay::normal("Woofer", wf.clone()),
                CrossoverWay::new("Midrange", mid.clone(), mid_pol),
                CrossoverWay::normal("Tweeter", tw.clone()),
            )
            .unwrap();

            let sweep = xo.simulate_sweep(&freqs).unwrap();
            let sum_db = sweep.sum_gain_db();
            let max_db = sum_db.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let min_db = sum_db.iter().copied().fold(f64::INFINITY, f64::min);
            assert!(
                (max_db - min_db) < max_spread_db,
                "3-Wege LR{order}-Summe zu ungleichmäßig: min={min_db:.2} dB, max={max_db:.2} dB"
            );

            // Verifizierung der Polaritätsregel bei LR2: normaler Anschluss erzeugt Auslöschung.
            if order == 2 {
                let xo_wrong = MultiWayCrossover::three_way(
                    10.0,
                    0.0,
                    CrossoverWay::normal("Woofer", wf),
                    CrossoverWay::normal("Midrange", mid),
                    CrossoverWay::normal("Tweeter", tw),
                )
                .unwrap();
                let wrong_min = xo_wrong
                    .simulate_sweep(&freqs)
                    .unwrap()
                    .sum_gain_db()
                    .into_iter()
                    .fold(f64::INFINITY, f64::min);
                assert!(wrong_min < -20.0);
            }
        }
    }

    #[test]
    fn acoustic_spl_sum_stays_flat_with_lpad_and_reverse_null_tracks_offset() {
        let term = TerminationSpec::VoltageSource { load_ohm: 8.0 };
        let wf = LcFilter::design(
            FilterFamily::LinkwitzRiley,
            4,
            FilterBand::Lowpass { cutoff_hz: 2_000.0 },
            term,
            LcTopology::TSeriesFirst,
        )
        .unwrap();
        let mut tw = LcFilter::design(
            FilterFamily::LinkwitzRiley,
            4,
            FilterBand::Highpass { cutoff_hz: 2_000.0 },
            term,
            LcTopology::TSeriesFirst,
        )
        .unwrap();
        // Hochtöner ist +6 dB lauter und wird mit einem -6-dB-L-Pad angeglichen.
        tw.append_lpad(6.0, 8.0).unwrap();

        let xo = MultiWayCrossover::new(
            SPL_REF_VOLTAGE_RMS,
            0.0,
            vec![
                CrossoverWay::normal("Woofer", wf.clone())
                    .with_acoustics(DriverAcoustics::ideal_flat(88.0, 0.0).unwrap()),
                CrossoverWay::normal("Tweeter", tw.clone())
                    .with_acoustics(DriverAcoustics::ideal_flat(94.0, 0.0).unwrap()),
            ],
        )
        .unwrap();

        let freqs = log_freq_grid(20.0, 20_000.0, 200).unwrap();
        let sweep = xo.simulate_sweep(&freqs).unwrap();
        let elec_sum = sweep.sum_gain_db();
        assert!(
            ((elec_sum[0] - elec_sum[elec_sum.len() - 1]) - 6.0).abs() < 1e-3,
            "Elektrische Summe sollte wegen -6-dB-L-Pad abfallen"
        );

        let spl_sum = sweep.spl_sum_db(0.0, 1.0).unwrap();
        let min_spl = spl_sum.iter().copied().fold(f64::INFINITY, f64::min);
        let max_spl = spl_sum.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        assert!(
            (max_spl - min_spl) < 1e-9 && (min_spl - 88.0).abs() < 1e-9,
            "Akustische Summe nicht flach bei 88 dB: min={min_spl}, max={max_spl}"
        );

        let align = xo
            .analyze_crossover_pair(0, 1, 2_000.0, 1.0, 0.0, 1.0)
            .unwrap();
        assert!(align.phase_diff_deg_at_xo.abs() < 1e-9);
        assert!(align.rms_phase_error_deg < 1e-9);
        assert!(
            align.reverse_null_depth_db_at_xo > 100.0,
            "Reverse-Null-Tiefe = {} dB",
            align.reverse_null_depth_db_at_xo
        );

        // Vertikale Abstrahlkeule & akustischer Tiefenversatz.
        let xo_geom = MultiWayCrossover::new(
            SPL_REF_VOLTAGE_RMS,
            0.0,
            vec![
                CrossoverWay::normal("Woofer", wf).with_acoustics(
                    DriverAcoustics::ideal_flat(88.0, 25.0)
                        .unwrap()
                        .with_vertical_pos_mm(-70.0)
                        .unwrap(),
                ),
                CrossoverWay::normal("Tweeter", tw).with_acoustics(
                    DriverAcoustics::ideal_flat(94.0, 0.0)
                        .unwrap()
                        .with_vertical_pos_mm(70.0)
                        .unwrap(),
                ),
            ],
        )
        .unwrap();
        let on_axis = xo_geom.spl_sum_db_hz(2_000.0, 0.0, 2.0).unwrap();
        let off_axis = xo_geom.spl_sum_db_hz(2_000.0, 30.0, 2.0).unwrap();
        assert!((on_axis - off_axis).abs() > 1.0);
        let align_offset = xo_geom
            .analyze_crossover_pair(0, 1, 2_000.0, 1.0, 0.0, 2.0)
            .unwrap();
        assert!(align_offset.reverse_null_depth_db_at_xo < 20.0);

        // MeasuredFrd-Zweigintegration (flaches 90-dB-FRD auf 88-dB-Pegel mit -2 dB Offset).
        let frd_flat = FrdCurve::new(
            vec![20.0, 1_000.0, 20_000.0],
            vec![90.0, 90.0, 90.0],
            Some(vec![0.0, 0.0, 0.0]),
        )
        .unwrap()
        .with_spl_offset_db(-2.0)
        .unwrap();
        let xo_frd = MultiWayCrossover::new(
            SPL_REF_VOLTAGE_RMS,
            0.0,
            vec![
                CrossoverWay::normal("Full", LcFilter::design(
                    FilterFamily::Butterworth,
                    1,
                    FilterBand::Lowpass { cutoff_hz: 100_000.0 },
                    term,
                    LcTopology::TSeriesFirst,
                ).unwrap())
                .with_acoustics(DriverAcoustics::measured_frd(frd_flat)),
            ],
        )
        .unwrap();
        let spl_frd = xo_frd.spl_sum_db_hz(1_000.0, 0.0, 1.0).unwrap();
        assert!((spl_frd - 88.0).abs() < 1e-2, "spl_frd={spl_frd}");
    }
}
