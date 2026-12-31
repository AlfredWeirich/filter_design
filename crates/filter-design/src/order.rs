//! Automatische Filterordnungsbestimmung (`buttord`, `cheb1ord`, `cheb2ord`, `ellipord`)
//! für analoge und digitale (vorgewarpte) Frequenzspezifikationen.

use core::f64::consts::{LN_10, PI, TAU};

use crate::error::{FilterError, FilterResult};
use crate::math::elliptic_fn::{ellipk, ellipk_comp};
#[allow(unused_imports)]
use crate::prelude::*;
use crate::prototypes::{
    BesselNorm, FilterFamily, MAX_BESSEL_ORDER, MAX_ELLIPTIC_ORDER, MAX_PROTOTYPE_ORDER, besselap,
};
use crate::transform::{FilterBand, design_analog_zpk};
use crate::zpk::AnalogZpk;

/// Eckfrequenzen einer Durchlass-/Sperrbereichs-Toleranzmaske in $\text{Hz}$.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum BandEdgesSpec {
    /// Tiefpass: `0 < pass_hz < stop_hz`.
    Lowpass {
        /// Durchlassbereichs-Eckfrequenz in $\text{Hz}$.
        pass_hz: f64,
        /// Sperrbereichs-Eckfrequenz in $\text{Hz}$.
        stop_hz: f64,
    },
    /// Hochpass: `0 < stop_hz < pass_hz`.
    Highpass {
        /// Sperrbereichs-Eckfrequenz in $\text{Hz}$.
        stop_hz: f64,
        /// Durchlassbereichs-Eckfrequenz in $\text{Hz}$.
        pass_hz: f64,
    },
    /// Bandpass: `0 < stop_low_hz < pass_low_hz < pass_high_hz < stop_high_hz`.
    Bandpass {
        /// Untere Durchlass-Eckfrequenz in $\text{Hz}$.
        pass_low_hz: f64,
        /// Obere Durchlass-Eckfrequenz in $\text{Hz}$.
        pass_high_hz: f64,
        /// Untere Sperr-Eckfrequenz in $\text{Hz}$.
        stop_low_hz: f64,
        /// Obere Sperr-Eckfrequenz in $\text{Hz}$.
        stop_high_hz: f64,
    },
    /// Bandsperre: `0 < pass_low_hz < stop_low_hz < stop_high_hz < pass_high_hz`.
    Bandstop {
        /// Untere Durchlass-Eckfrequenz in $\text{Hz}$.
        pass_low_hz: f64,
        /// Obere Durchlass-Eckfrequenz in $\text{Hz}$.
        pass_high_hz: f64,
        /// Untere Sperr-Eckfrequenz in $\text{Hz}$.
        stop_low_hz: f64,
        /// Obere Sperr-Eckfrequenz in $\text{Hz}$.
        stop_high_hz: f64,
    },
}

/// Vollständige Spezifikation einer Filter-Toleranzmaske.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FilterMaskSpec {
    /// Eckfrequenzen von Durchlass- und Sperrbereich in $\text{Hz}$.
    pub edges: BandEdgesSpec,
    /// Maximal erlaubte Dämpfung im Durchlassbereich in $\text{dB}$ ($> 0$).
    pub gpass_db: f64,
    /// Minimal geforderte Dämpfung im Sperrbereich in $\text{dB}$ ($> g_{\text{pass}}$).
    pub gstop_db: f64,
    /// Optionale Abtastrate $f_s$ in $\text{Hz}$ (`Some(fs)` für digitales Pre-Warping,
    /// `None` für rein analogen Entwurf).
    pub sample_rate_hz: Option<f64>,
}

/// Filterfamilien mit geschlossener analytischer Ordnungsabschätzung.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum OrderFamily {
    /// Butterworth (`buttord`).
    Butterworth,
    /// Chebyshev Typ I (`cheb1ord`).
    Chebyshev1,
    /// Chebyshev Typ II (`cheb2ord`).
    Chebyshev2,
    /// Elliptisch / Cauer (`ellipord`).
    Elliptic,
    /// Bessel-Thomson (`besselord`, Suche über `1..=MAX_BESSEL_ORDER`).
    Bessel,
}

/// Ergebnis der automatischen Ordnungsbestimmung.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct OrderEstimate {
    /// Minimale Prototyp-Ordnung $N \ge 1$, um die Toleranzmaske zu erfüllen.
    ///
    /// Hinweis: Bei Bandpass und Bandsperre beträgt die tatsächliche Gesamtordnung $2N$.
    pub order: usize,
    /// Vollständig parametrisierte [`FilterFamily`] (inkl. `ripple_db` / `stopband_atten_db`).
    pub family: FilterFamily,
    /// Berechnete natürliche Eckfrequenz(en) in $\text{Hz}$ für die Prototyp-Transformation.
    pub band: FilterBand,
}

/// Berechnet die minimale Prototyp-Ordnung und die natürlichen Eckfrequenzen für eine
/// beliebige [`OrderFamily`] und [`FilterMaskSpec`].
pub fn estimate_filter_order(
    order_family: OrderFamily,
    spec: &FilterMaskSpec,
) -> FilterResult<OrderEstimate> {
    if !spec.gpass_db.is_finite()
        || !spec.gstop_db.is_finite()
        || spec.gpass_db <= 0.0
        || spec.gstop_db <= spec.gpass_db
    {
        return Err(FilterError::InvalidRippleSpec {
            gpass_db: spec.gpass_db,
            gstop_db: spec.gstop_db,
        });
    }

    let fs_opt = spec.sample_rate_hz;
    if let Some(fs) = fs_opt
        && (!fs.is_finite() || fs <= 0.0)
    {
        return Err(FilterError::InvalidSampleRate(fs));
    }

    let to_warped = |f: f64| -> FilterResult<f64> {
        match fs_opt {
            Some(fs) => {
                let nyquist = 0.5 * fs;
                if !f.is_finite() || f <= 0.0 || f >= nyquist {
                    return Err(FilterError::InvalidCutoff {
                        cutoff_hz: f,
                        nyquist_hz: nyquist,
                    });
                }
                Ok((PI * f / fs).tan())
            }
            None => {
                if !f.is_finite() || f <= 0.0 {
                    return Err(FilterError::InvalidAnalogFrequency(f));
                }
                Ok(TAU * f)
            }
        }
    };

    let from_warped = |w: f64| -> f64 {
        match fs_opt {
            Some(fs) => (w.atan() * fs) / PI,
            None => w / TAU,
        }
    };

    let eps_p = (0.1 * spec.gpass_db * LN_10).exp_m1().sqrt();
    let eps_s = (0.1 * spec.gstop_db * LN_10).exp_m1().sqrt();

    let (nat, warped_edges) = match spec.edges {
        BandEdgesSpec::Lowpass { pass_hz, stop_hz } => {
            let wp = to_warped(pass_hz)?;
            let ws = to_warped(stop_hz)?;
            if pass_hz >= stop_hz {
                return Err(FilterError::InvalidBandEdges {
                    low_hz: pass_hz,
                    high_hz: stop_hz,
                });
            }
            (ws / wp, WarpedEdges::Lowpass { wp })
        }
        BandEdgesSpec::Highpass { stop_hz, pass_hz } => {
            let ws = to_warped(stop_hz)?;
            let wp = to_warped(pass_hz)?;
            if stop_hz >= pass_hz {
                return Err(FilterError::InvalidBandEdges {
                    low_hz: stop_hz,
                    high_hz: pass_hz,
                });
            }
            (wp / ws, WarpedEdges::Highpass { wp })
        }
        BandEdgesSpec::Bandpass {
            pass_low_hz,
            pass_high_hz,
            stop_low_hz,
            stop_high_hz,
        } => {
            let ws1 = to_warped(stop_low_hz)?;
            let wp1 = to_warped(pass_low_hz)?;
            let wp2 = to_warped(pass_high_hz)?;
            let ws2 = to_warped(stop_high_hz)?;
            if !(stop_low_hz < pass_low_hz
                && pass_low_hz < pass_high_hz
                && pass_high_hz < stop_high_hz)
            {
                return Err(FilterError::InvalidBandEdges {
                    low_hz: stop_low_hz,
                    high_hz: stop_high_hz,
                });
            }
            let w0_sq = wp1 * wp2;
            let bp = wp2 - wp1;
            let nat1 = (w0_sq - ws1 * ws1) / (ws1 * bp);
            let nat2 = (ws2 * ws2 - w0_sq) / (ws2 * bp);
            (nat1.min(nat2), WarpedEdges::Bandpass { wp1, wp2 })
        }
        BandEdgesSpec::Bandstop {
            pass_low_hz,
            pass_high_hz,
            stop_low_hz,
            stop_high_hz,
        } => {
            let mut wp1 = to_warped(pass_low_hz)?;
            let ws1 = to_warped(stop_low_hz)?;
            let ws2 = to_warped(stop_high_hz)?;
            let mut wp2 = to_warped(pass_high_hz)?;
            if !(pass_low_hz < stop_low_hz
                && stop_low_hz < stop_high_hz
                && stop_high_hz < pass_high_hz)
            {
                return Err(FilterError::InvalidBandEdges {
                    low_hz: pass_low_hz,
                    high_hz: pass_high_hz,
                });
            }
            // Optimalitätsbedingung (analog scipy.signal.*ord): losere äußere Durchlasskante
            // nach innen ziehen, sodass die Sperre geometrisch um w0 = sqrt(ws1 * ws2) zentriert ist.
            let w0_sq = ws1 * ws2;
            if wp1 * wp2 > w0_sq {
                wp2 = w0_sq / wp1;
            } else if wp1 * wp2 < w0_sq {
                wp1 = w0_sq / wp2;
            }
            let nat = (wp2 - wp1) / (ws2 - ws1);
            (
                nat,
                WarpedEdges::Bandstop {
                    w0_sq,
                    bw_pass: wp2 - wp1,
                },
            )
        }
    };

    let max_order = match order_family {
        OrderFamily::Elliptic => MAX_ELLIPTIC_ORDER,
        OrderFamily::Bessel => MAX_BESSEL_ORDER,
        OrderFamily::Butterworth | OrderFamily::Chebyshev1 | OrderFamily::Chebyshev2 => {
            MAX_PROTOTYPE_ORDER
        }
    };

    if !nat.is_finite() || nat <= 1.0 {
        return Err(FilterError::OrderTooHigh {
            order: usize::MAX,
            max: max_order,
        });
    }

    let (order, family, gamma) = if order_family == OrderFamily::Bessel {
        let (ord, gam) = estimate_bessel_order_and_gamma(nat, spec.gpass_db, spec.gstop_db)?;
        (
            ord,
            FilterFamily::Bessel {
                norm: BesselNorm::Cutoff3dB,
            },
            gam,
        )
    } else {
        let order_f = match order_family {
            OrderFamily::Butterworth => (eps_s / eps_p).ln() / nat.ln(),
            OrderFamily::Chebyshev1 | OrderFamily::Chebyshev2 => {
                (eps_s / eps_p).acosh() / nat.acosh()
            }
            OrderFamily::Elliptic => {
                let k = 1.0 / nat;
                let k1 = eps_p / eps_s;
                if k >= 1.0 || k <= 0.0 || k1 <= 0.0 || k1 >= 1.0 {
                    return Err(FilterError::OrderTooHigh {
                        order: usize::MAX,
                        max: max_order,
                    });
                }
                (ellipk(k)? * ellipk_comp(k1)?) / (ellipk_comp(k)? * ellipk(k1)?)
            }
            OrderFamily::Bessel => unreachable!(),
        };

        if !order_f.is_finite() || order_f <= 0.0 {
            return Err(FilterError::OrderTooHigh {
                order: usize::MAX,
                max: max_order,
            });
        }
        let adjusted = (order_f - 1e-12).ceil().max(1.0);
        if adjusted > max_order as f64 {
            let reported = if adjusted >= usize::MAX as f64 {
                usize::MAX
            } else {
                adjusted as usize
            };
            return Err(FilterError::OrderTooHigh {
                order: reported,
                max: max_order,
            });
        }
        let order = adjusted as usize;

        let (family, gamma) = match order_family {
            OrderFamily::Butterworth => (FilterFamily::Butterworth, eps_p.powf(-1.0 / order as f64)),
            OrderFamily::Chebyshev1 => (
                FilterFamily::Chebyshev1 {
                    ripple_db: spec.gpass_db,
                },
                1.0,
            ),
            OrderFamily::Chebyshev2 => (
                FilterFamily::Chebyshev2 {
                    stopband_atten_db: spec.gstop_db,
                },
                ((eps_s / eps_p).acosh() / order as f64).cosh(),
            ),
            OrderFamily::Elliptic => (
                FilterFamily::Elliptic {
                    ripple_db: spec.gpass_db,
                    stopband_atten_db: spec.gstop_db,
                },
                1.0,
            ),
            OrderFamily::Bessel => unreachable!(),
        };
        (order, family, gamma)
    };

    let band = match warped_edges {
        WarpedEdges::Lowpass { wp } => FilterBand::Lowpass {
            cutoff_hz: from_warped(wp * gamma),
        },
        WarpedEdges::Highpass { wp } => FilterBand::Highpass {
            cutoff_hz: from_warped(wp / gamma),
        },
        WarpedEdges::Bandpass { wp1, wp2 } => {
            let w0_sq = wp1 * wp2;
            let half_bc = 0.5 * (wp2 - wp1) * gamma;
            let rad = (half_bc * half_bc + w0_sq).sqrt();
            FilterBand::Bandpass {
                low_hz: from_warped(rad - half_bc),
                high_hz: from_warped(rad + half_bc),
            }
        }
        WarpedEdges::Bandstop { w0_sq, bw_pass } => {
            let half_bc = 0.5 * (bw_pass / gamma);
            let rad = (half_bc * half_bc + w0_sq).sqrt();
            FilterBand::Bandstop {
                low_hz: from_warped(rad - half_bc),
                high_hz: from_warped(rad + half_bc),
            }
        }
    };

    Ok(OrderEstimate {
        order,
        family,
        band,
    })
}

/// Berechnet die minimale Butterworth-Ordnung und -3-dB-Eckfrequenz(en).
pub fn buttord(spec: &FilterMaskSpec) -> FilterResult<OrderEstimate> {
    estimate_filter_order(OrderFamily::Butterworth, spec)
}

/// Berechnet die minimale Chebyshev-Typ-I-Ordnung und Durchlass-Eckfrequenz(en).
pub fn cheb1ord(spec: &FilterMaskSpec) -> FilterResult<OrderEstimate> {
    estimate_filter_order(OrderFamily::Chebyshev1, spec)
}

/// Berechnet die minimale Chebyshev-Typ-II-Ordnung und Sperrbereichs-Eckfrequenz(en).
pub fn cheb2ord(spec: &FilterMaskSpec) -> FilterResult<OrderEstimate> {
    estimate_filter_order(OrderFamily::Chebyshev2, spec)
}

/// Sucht die kleinste Bessel-Thomson-Ordnung `1..=MAX_BESSEL_ORDER`, deren `-3 dB`-normierter
/// Prototyp die Toleranzmaske `(nat, gpass_db, gstop_db)` erfüllt, und gibt `(order, 1 / omega_p)` zurück.
fn estimate_bessel_order_and_gamma(
    nat: f64,
    gpass_db: f64,
    gstop_db: f64,
) -> FilterResult<(usize, f64)> {
    let target_pass = 10.0_f64.powf(-gpass_db / 20.0);
    for order in 1..=MAX_BESSEL_ORDER {
        let proto = besselap(order, BesselNorm::Cutoff3dB)?;
        let mut lo = 0.0_f64;
        let mut hi = 1.0_f64;
        while proto.magnitude_omega(hi) > target_pass {
            hi *= 2.0;
            if hi > 1e6 {
                return Err(FilterError::ConvergenceFailure {
                    context: "besselord Klammersuche",
                    iterations: 64,
                });
            }
        }
        for _ in 0..64 {
            let mid = 0.5 * (lo + hi);
            if proto.magnitude_omega(mid) > target_pass {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let omega_p = 0.5 * (lo + hi);
        let omega_s = nat * omega_p;
        if proto.magnitude_db_omega(omega_s) <= -gstop_db {
            return Ok((order, 1.0 / omega_p));
        }
    }
    Err(FilterError::OrderTooHigh {
        order: MAX_BESSEL_ORDER + 1,
        max: MAX_BESSEL_ORDER,
    })
}

/// Berechnet die minimale elliptische (Cauer-)Ordnung und Durchlass-Eckfrequenz(en).
pub fn ellipord(spec: &FilterMaskSpec) -> FilterResult<OrderEstimate> {
    estimate_filter_order(OrderFamily::Elliptic, spec)
}

/// Berechnet die minimale Bessel-Thomson-Ordnung (`1..=24`) und -3-dB-Eckfrequenz(en).
pub fn besselord(spec: &FilterMaskSpec) -> FilterResult<OrderEstimate> {
    estimate_filter_order(OrderFamily::Bessel, spec)
}

/// Entwirft ein rein analoges Filter direkt aus einer Toleranzmaske (`sample_rate_hz == None`).
///
/// Für digitale Masken mit `sample_rate_hz == Some(fs)` verwende in Phase 4 die digitale
/// SOS-Entwurfsfunktion.
pub fn design_analog_from_mask(
    order_family: OrderFamily,
    spec: &FilterMaskSpec,
) -> FilterResult<(OrderEstimate, AnalogZpk)> {
    if let Some(fs) = spec.sample_rate_hz {
        return Err(FilterError::InvalidSampleRate(fs));
    }
    let estimate = estimate_filter_order(order_family, spec)?;
    let zpk = design_analog_zpk(estimate.family, estimate.order, estimate.band)?;
    Ok((estimate, zpk))
}

#[derive(Debug, Clone, Copy)]
enum WarpedEdges {
    Lowpass { wp: f64 },
    Highpass { wp: f64 },
    Bandpass { wp1: f64, wp2: f64 },
    Bandstop { w0_sq: f64, bw_pass: f64 },
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_specs(sample_rate_hz: Option<f64>) -> Vec<FilterMaskSpec> {
        vec![
            FilterMaskSpec {
                edges: BandEdgesSpec::Lowpass {
                    pass_hz: 1_000.0,
                    stop_hz: 2_500.0,
                },
                gpass_db: 1.0,
                gstop_db: 40.0,
                sample_rate_hz,
            },
            FilterMaskSpec {
                edges: BandEdgesSpec::Highpass {
                    stop_hz: 500.0,
                    pass_hz: 1_200.0,
                },
                gpass_db: 1.0,
                gstop_db: 40.0,
                sample_rate_hz,
            },
            // Asymmetrischer Bandpass
            FilterMaskSpec {
                edges: BandEdgesSpec::Bandpass {
                    stop_low_hz: 300.0,
                    pass_low_hz: 700.0,
                    pass_high_hz: 2_200.0,
                    stop_high_hz: 4_800.0,
                },
                gpass_db: 1.5,
                gstop_db: 45.0,
                sample_rate_hz,
            },
            // Asymmetrische Bandsperre
            FilterMaskSpec {
                edges: BandEdgesSpec::Bandstop {
                    pass_low_hz: 250.0,
                    stop_low_hz: 800.0,
                    stop_high_hz: 1_600.0,
                    pass_high_hz: 4_500.0,
                },
                gpass_db: 1.0,
                gstop_db: 40.0,
                sample_rate_hz,
            },
        ]
    }

    fn edge_lists(edges: BandEdgesSpec) -> (Vec<f64>, Vec<f64>) {
        match edges {
            BandEdgesSpec::Lowpass { pass_hz, stop_hz }
            | BandEdgesSpec::Highpass { stop_hz, pass_hz } => (vec![pass_hz], vec![stop_hz]),
            BandEdgesSpec::Bandpass {
                pass_low_hz,
                pass_high_hz,
                stop_low_hz,
                stop_high_hz,
            }
            | BandEdgesSpec::Bandstop {
                pass_low_hz,
                pass_high_hz,
                stop_low_hz,
                stop_high_hz,
            } => (
                vec![pass_low_hz, pass_high_hz],
                vec![stop_low_hz, stop_high_hz],
            ),
        }
    }

    fn band_for_order(order_family: OrderFamily, spec: &FilterMaskSpec, order: usize) -> FilterBand {
        let eps_p = (0.1 * spec.gpass_db * LN_10).exp_m1().sqrt();
        let eps_s = (0.1 * spec.gstop_db * LN_10).exp_m1().sqrt();
        let gamma = match order_family {
            OrderFamily::Butterworth => eps_p.powf(-1.0 / order as f64),
            OrderFamily::Chebyshev1 | OrderFamily::Elliptic => 1.0,
            OrderFamily::Chebyshev2 => ((eps_s / eps_p).acosh() / order as f64).cosh(),
            OrderFamily::Bessel => unreachable!(),
        };

        match spec.edges {
            BandEdgesSpec::Lowpass { pass_hz, .. } => FilterBand::Lowpass {
                cutoff_hz: pass_hz * gamma,
            },
            BandEdgesSpec::Highpass { pass_hz, .. } => FilterBand::Highpass {
                cutoff_hz: pass_hz / gamma,
            },
            BandEdgesSpec::Bandpass {
                pass_low_hz,
                pass_high_hz,
                ..
            } => {
                let w0_sq = (TAU * pass_low_hz) * (TAU * pass_high_hz);
                let half_bc = 0.5 * TAU * (pass_high_hz - pass_low_hz) * gamma;
                let rad = (half_bc * half_bc + w0_sq).sqrt();
                FilterBand::Bandpass {
                    low_hz: (rad - half_bc) / TAU,
                    high_hz: (rad + half_bc) / TAU,
                }
            }
            BandEdgesSpec::Bandstop {
                pass_low_hz,
                pass_high_hz,
                stop_low_hz,
                stop_high_hz,
            } => {
                let mut wp1 = TAU * pass_low_hz;
                let mut wp2 = TAU * pass_high_hz;
                let w0_sq = (TAU * stop_low_hz) * (TAU * stop_high_hz);
                if wp1 * wp2 > w0_sq {
                    wp2 = w0_sq / wp1;
                } else if wp1 * wp2 < w0_sq {
                    wp1 = w0_sq / wp2;
                }
                let half_bc = 0.5 * (wp2 - wp1) / gamma;
                let rad = (half_bc * half_bc + w0_sq).sqrt();
                FilterBand::Bandstop {
                    low_hz: (rad - half_bc) / TAU,
                    high_hz: (rad + half_bc) / TAU,
                }
            }
        }
    }

    #[test]
    fn analog_mask_design_meets_specs_and_proves_order_minimality() {
        let families = [
            OrderFamily::Butterworth,
            OrderFamily::Chebyshev1,
            OrderFamily::Chebyshev2,
            OrderFamily::Elliptic,
        ];

        for spec in sample_specs(None) {
            let (pass_edges, stop_edges) = edge_lists(spec.edges);
            let mut orders = [0usize; 4];

            for (idx, &family) in families.iter().enumerate() {
                let (est, zpk) = design_analog_from_mask(family, &spec).unwrap();
                orders[idx] = est.order;
                assert!(zpk.is_stable());

                for &fp in &pass_edges {
                    let atten = -zpk.magnitude_db_hz(fp);
                    assert!(
                        atten <= spec.gpass_db + 1e-9 && atten >= -1e-9,
                        "Durchlassfehler ({family:?}, {:?}, fp={fp}): {atten} dB",
                        spec.edges
                    );
                }
                for &fs in &stop_edges {
                    let atten = -zpk.magnitude_db_hz(fs);
                    assert!(
                        atten >= spec.gstop_db - 1e-9,
                        "Sperrbereichfehler ({family:?}, {:?}, fs={fs}): {atten} dB",
                        spec.edges
                    );
                }

                // Minimalitätsbeweis: Ordnung N - 1 verletzt mindestens eine Sperrkante.
                if est.order >= 2 {
                    let sub_band = band_for_order(family, &spec, est.order - 1);
                    let sub_zpk = design_analog_zpk(est.family, est.order - 1, sub_band).unwrap();
                    let min_stop_atten = stop_edges
                        .iter()
                        .map(|&fs| -sub_zpk.magnitude_db_hz(fs))
                        .fold(f64::INFINITY, f64::min);
                    assert!(
                        min_stop_atten < spec.gstop_db - 1e-6,
                        "Ordnung {} hätte Maske nicht erfüllen dürfen ({family:?}, min_stop={min_stop_atten})",
                        est.order - 1
                    );
                }
            }

            // Ordnungshierarchie: Elliptisch <= Cheb1 == Cheb2 <= Butterworth
            assert!(orders[3] <= orders[1]);
            assert_eq!(orders[1], orders[2]);
            assert!(orders[1] <= orders[0]);
        }
    }

    #[test]
    fn digital_prewarped_ord_returns_valid_cutoffs_and_rejects_nyquist() {
        let fs = 48_000.0;
        for spec in sample_specs(Some(fs)) {
            let est_b = buttord(&spec).unwrap();
            let est_c1 = cheb1ord(&spec).unwrap();
            let est_c2 = cheb2ord(&spec).unwrap();
            let est_e = ellipord(&spec).unwrap();

            for est in [est_b, est_c1, est_c2, est_e] {
                assert!(est.order >= 1);
                match est.band {
                    FilterBand::Lowpass { cutoff_hz } | FilterBand::Highpass { cutoff_hz } => {
                        assert!(cutoff_hz > 0.0 && cutoff_hz < fs * 0.5);
                    }
                    FilterBand::Bandpass { low_hz, high_hz }
                    | FilterBand::Bandstop { low_hz, high_hz } => {
                        assert!(low_hz > 0.0 && low_hz < high_hz && high_hz < fs * 0.5);
                    }
                }
            }
            assert!(est_e.order <= est_c1.order);
            assert_eq!(est_c1.order, est_c2.order);
            assert!(est_c1.order <= est_b.order);
        }

        let bad_nyquist = FilterMaskSpec {
            edges: BandEdgesSpec::Lowpass {
                pass_hz: 1_000.0,
                stop_hz: 24_000.0,
            },
            gpass_db: 1.0,
            gstop_db: 40.0,
            sample_rate_hz: Some(fs),
        };
        assert!(matches!(
            buttord(&bad_nyquist),
            Err(FilterError::InvalidCutoff { .. })
        ));
    }

    #[test]
    fn ultra_narrow_transition_band_returns_order_too_high_without_oom() {
        let razor_thin = FilterMaskSpec {
            edges: BandEdgesSpec::Lowpass {
                pass_hz: 1_000.0,
                stop_hz: 1_000.0 * (1.0 + 1e-12),
            },
            gpass_db: 0.1,
            gstop_db: 80.0,
            sample_rate_hz: Some(48_000.0),
        };
        for family in [
            OrderFamily::Butterworth,
            OrderFamily::Chebyshev1,
            OrderFamily::Chebyshev2,
            OrderFamily::Elliptic,
            OrderFamily::Bessel,
        ] {
            let res = estimate_filter_order(family, &razor_thin);
            assert!(
                matches!(res, Err(FilterError::OrderTooHigh { .. })),
                "Erwartete OrderTooHigh für {family:?}, erhalten: {res:?}"
            );
        }
    }

    #[test]
    fn besselord_meets_all_four_bands_analog_and_digital_and_is_minimal() {
        let specs = [
            FilterMaskSpec {
                edges: BandEdgesSpec::Lowpass {
                    pass_hz: 1_000.0,
                    stop_hz: 4_000.0,
                },
                gpass_db: 3.0,
                gstop_db: 35.0,
                sample_rate_hz: None,
            },
            FilterMaskSpec {
                edges: BandEdgesSpec::Highpass {
                    stop_hz: 500.0,
                    pass_hz: 2_000.0,
                },
                gpass_db: 3.0,
                gstop_db: 35.0,
                sample_rate_hz: None,
            },
            FilterMaskSpec {
                edges: BandEdgesSpec::Bandpass {
                    stop_low_hz: 200.0,
                    pass_low_hz: 800.0,
                    pass_high_hz: 2_000.0,
                    stop_high_hz: 8_000.0,
                },
                gpass_db: 3.0,
                gstop_db: 30.0,
                sample_rate_hz: None,
            },
            FilterMaskSpec {
                edges: BandEdgesSpec::Bandstop {
                    pass_low_hz: 250.0,
                    stop_low_hz: 1_000.0,
                    stop_high_hz: 1_500.0,
                    pass_high_hz: 6_000.0,
                },
                gpass_db: 3.0,
                gstop_db: 25.0,
                sample_rate_hz: None,
            },
        ];

        for spec in &specs {
            let (est, zpk) = design_analog_from_mask(OrderFamily::Bessel, spec).unwrap();
            assert!(zpk.is_stable());
            let (pass_edges, stop_edges) = match spec.edges {
                BandEdgesSpec::Lowpass { pass_hz, stop_hz }
                | BandEdgesSpec::Highpass { stop_hz, pass_hz } => (vec![pass_hz], vec![stop_hz]),
                BandEdgesSpec::Bandpass {
                    pass_low_hz,
                    pass_high_hz,
                    stop_low_hz,
                    stop_high_hz,
                }
                | BandEdgesSpec::Bandstop {
                    pass_low_hz,
                    pass_high_hz,
                    stop_low_hz,
                    stop_high_hz,
                } => (
                    vec![pass_low_hz, pass_high_hz],
                    vec![stop_low_hz, stop_high_hz],
                ),
            };
            for fp in pass_edges {
                assert!(-zpk.magnitude_db_hz(fp) <= spec.gpass_db + 1e-8);
            }
            for fs in stop_edges {
                assert!(-zpk.magnitude_db_hz(fs) >= spec.gstop_db - 1e-8);
            }
            assert!(est.order >= 2);
        }

        // Digital vorgewarpte Bessel-Ordnung + Minimalitätsnachweis.
        let fs = 48_000.0;
        let dig = FilterMaskSpec {
            edges: BandEdgesSpec::Lowpass {
                pass_hz: 1_500.0,
                stop_hz: 5_000.0,
            },
            gpass_db: 3.0,
            gstop_db: 40.0,
            sample_rate_hz: Some(fs),
        };
        let (est, sos) = crate::SosFilter::design_from_mask(OrderFamily::Bessel, &dig).unwrap();
        assert_eq!(est, besselord(&dig).unwrap());
        assert!(sos.is_stable());
        assert!(-sos.magnitude_db_hz(1_500.0, fs).unwrap() <= 3.0 + 1e-8);
        assert!(-sos.magnitude_db_hz(5_000.0, fs).unwrap() >= 40.0 - 1e-8);

        let sub = crate::SosFilter::design(est.family, est.order - 1, est.band, fs).unwrap();
        assert!(-sub.magnitude_db_hz(5_000.0, fs).unwrap() < 40.0);
    }
}
