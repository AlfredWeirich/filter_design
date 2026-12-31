//! LC- und Lautsprecher-spezifische Extremwertsuche über der Frequenz (Gitter + Brent-Verfeinerung).
//!
//! Re-exportiert die generischen Suchfunktionen aus [`filter_design::fit::extrema`] und ergänzt
//! Komfortfunktionen direkt auf [`LcFilter`] und [`MultiWayCrossover`].

pub use filter_design::fit::extrema::{
    Extremum, ResponseRipple, find_max_over_freq, find_min_over_freq, find_ripple_over_freq,
};

use crate::error::{LspError, LspResult};
use crate::lc::LcFilter;
use crate::sim::MultiWayCrossover;

/// Exaktes Minimum von $|Z_{\text{in}}(f)|$ eines einzelnen [`LcFilter`] in $\Omega$.
pub fn min_input_impedance(
    filter: &LcFilter,
    f_lo_hz: f64,
    f_hi_hz: f64,
    steps: usize,
) -> LspResult<Extremum> {
    Ok(find_min_over_freq(
        |f| filter.input_impedance_hz(f).norm(),
        f_lo_hz,
        f_hi_hz,
        steps,
    )?)
}

/// Tatsächlicher Durchlass-Ripple des Spannungsübertragungsmaßes eines [`LcFilter`] (z. B. nach E-Reihen-Quantisierung).
pub fn passband_ripple_db(
    filter: &LcFilter,
    f_lo_hz: f64,
    f_hi_hz: f64,
    steps: usize,
) -> LspResult<ResponseRipple> {
    Ok(find_ripple_over_freq(
        |f| filter.voltage_gain_db_hz(f),
        f_lo_hz,
        f_hi_hz,
        steps,
    )?)
}

/// Ripple der phasenrichtigen Gesamtsumme einer Mehrwege-Weiche in $\text{dB}$.
pub fn sum_response_ripple(
    xo: &MultiWayCrossover,
    f_lo_hz: f64,
    f_hi_hz: f64,
    steps: usize,
) -> LspResult<ResponseRipple> {
    Ok(find_ripple_over_freq(
        |f| xo.solve_ac_hz(f).map_or(f64::NAN, |s| s.h_sum_db),
        f_lo_hz,
        f_hi_hz,
        steps,
    )?)
}

/// Ripple des akustischen Summen-Schalldruckpegels in $\text{dB SPL}$ unter Winkel `angle_deg`
/// und Abstand `distance_m`.
pub fn acoustic_spl_ripple(
    xo: &MultiWayCrossover,
    angle_deg: f64,
    distance_m: f64,
    f_lo_hz: f64,
    f_hi_hz: f64,
    steps: usize,
) -> LspResult<ResponseRipple> {
    // Vorabvalidierung: jeder Zweig benötigt ein akustisches Treibermodell.
    let _ = xo.spl_sum_db_hz(f_lo_hz, angle_deg, distance_m)?;
    Ok(find_ripple_over_freq(
        |f| xo.spl_sum_db_hz(f, angle_deg, distance_m).unwrap_or(f64::NAN),
        f_lo_hz,
        f_hi_hz,
        steps,
    )?)
}

/// Exaktes Minimum von $|Z_{\text{in,total}}(f)|$ der Gesamtweiche in $\Omega$.
pub fn min_total_impedance(
    xo: &MultiWayCrossover,
    f_lo_hz: f64,
    f_hi_hz: f64,
    steps: usize,
) -> LspResult<Extremum> {
    Ok(find_min_over_freq(
        |f| xo.solve_ac_hz(f).map_or(f64::NAN, |s| s.z_total.norm()),
        f_lo_hz,
        f_hi_hz,
        steps,
    )?)
}

/// Exaktes Maximum des Verstärker-Gesamtstroms $|I_{\text{amp,rms}}(f)|$ in $\text{A}$.
pub fn max_amp_current(
    xo: &MultiWayCrossover,
    f_lo_hz: f64,
    f_hi_hz: f64,
    steps: usize,
) -> LspResult<Extremum> {
    Ok(find_max_over_freq(
        |f| xo.solve_ac_hz(f).map_or(f64::NAN, |s| s.i_amp_rms.norm()),
        f_lo_hz,
        f_hi_hz,
        steps,
    )?)
}

fn validate_component(xo: &MultiWayCrossover, way_idx: usize, label: &str) -> LspResult<()> {
    let way = xo
        .ways
        .get(way_idx)
        .ok_or(LspError::WayIndexOutOfBounds {
            index: way_idx,
            num_ways: xo.ways.len(),
        })?;
    if way.filter.component_labels().iter().any(|l| l == label) {
        Ok(())
    } else {
        Err(LspError::ComponentNotFound(label.to_owned()))
    }
}

/// Exaktes Strommaximum $\max_f |I_{k,\text{rms}}(f)|$ eines benannten Bauteils in $\text{A}$.
pub fn max_component_current(
    xo: &MultiWayCrossover,
    way_idx: usize,
    label: &str,
    f_lo_hz: f64,
    f_hi_hz: f64,
    steps: usize,
) -> LspResult<Extremum> {
    validate_component(xo, way_idx, label)?;
    Ok(find_max_over_freq(
        |f| {
            xo.solve_ac_hz(f).map_or(f64::NAN, |s| {
                s.branches[way_idx]
                    .component(label)
                    .map_or(f64::NAN, |c| c.current_rms_amp())
            })
        },
        f_lo_hz,
        f_hi_hz,
        steps,
    )?)
}

/// Exaktes Verlustleistungsmaximum $\max_f P_{\text{loss},k}(f)$ eines benannten Bauteils in $\text{W}$.
pub fn max_component_loss(
    xo: &MultiWayCrossover,
    way_idx: usize,
    label: &str,
    f_lo_hz: f64,
    f_hi_hz: f64,
    steps: usize,
) -> LspResult<Extremum> {
    validate_component(xo, way_idx, label)?;
    Ok(find_max_over_freq(
        |f| {
            xo.solve_ac_hz(f).map_or(f64::NAN, |s| {
                s.branches[way_idx]
                    .component(label)
                    .map_or(f64::NAN, |c| c.real_power_watts)
            })
        },
        f_lo_hz,
        f_hi_hz,
        steps,
    )?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lc::{LcTopology, TerminationSpec};
    use crate::prototypes::FilterFamily;
    use crate::transform::FilterBand;

    #[test]
    fn min_input_impedance_and_ripple_work_on_lc_filter() {
        let lp = LcFilter::design(
            FilterFamily::Chebyshev1 { ripple_db: 0.5 },
            3,
            FilterBand::Lowpass { cutoff_hz: 1_000.0 },
            TerminationSpec::DoublyTerminated {
                source_ohm: 50.0,
                load_ohm: 50.0,
            },
            LcTopology::TSeriesFirst,
        )
        .unwrap();
        let z_min = min_input_impedance(&lp, 50.0, 2_000.0, 80).unwrap();
        assert!(z_min.value > 0.0 && z_min.value <= 50.01);
        let rip = passband_ripple_db(&lp, 50.0, 1_000.0, 80).unwrap();
        assert!(rip.ripple_db > 0.45 && rip.ripple_db < 0.6);
    }
}
