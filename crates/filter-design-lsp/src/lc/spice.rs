//! LTspice- and ngspice-compatible `.cir` netlist export for [`LcFilter`] and parallel
//! [`MultiWayCrossover`] loudspeaker crossovers.
//!
//! The generated netlists contain an AC voltage source, the ladder network including parasitic
//! elements (inductor DC resistance and parallel capacitance, capacitor ESR/ESL), the load
//! model, and a default `.ac dec 100 10 20000` analysis card. Loss models that cannot be
//! represented by static SPICE elements (constant-Q inductors, capacitor loss tangent, Leach
//! semi-inductance) are emitted as `* NOTE:` comment lines.

use std::fmt::Write as _;

use crate::lc::{
    LcFilter, LoadModel, PassiveComponent, StagePlacement, TwoTerminal, VoiceCoilHfModel,
};
use crate::sim::MultiWayCrossover;

struct SpiceEmitter {
    out: String,
    next_node: usize,
    next_aux: usize,
}

impl SpiceEmitter {
    fn new(title: &str) -> Self {
        let mut out = String::new();
        let _ = writeln!(out, "* {title}");
        Self {
            out,
            next_node: 1,
            next_aux: 1,
        }
    }

    fn alloc_node(&mut self, hint: &str) -> String {
        let id = self.next_node;
        self.next_node += 1;
        format!("n_{}_{id}", sanitize_ident(hint))
    }

    fn unique_name(&mut self, kind: char, raw_label: &str) -> String {
        let clean = sanitize_ident(raw_label);
        if clean.is_empty() {
            let id = self.next_aux;
            self.next_aux += 1;
            format!("{kind}_el_{id}")
        } else {
            format!("{kind}_{clean}")
        }
    }

    fn emit_resistor(&mut self, name: &str, n1: &str, n2: &str, ohm: f64) {
        let _ = writeln!(self.out, "{name} {n1} {n2} {ohm:.15e}");
    }

    fn emit_inductor(&mut self, name: &str, n1: &str, n2: &str, henry: f64) {
        let _ = writeln!(self.out, "{name} {n1} {n2} {henry:.15e}");
    }

    fn emit_capacitor(&mut self, name: &str, n1: &str, n2: &str, farad: f64) {
        let _ = writeln!(self.out, "{name} {n1} {n2} {farad:.15e}");
    }

    fn emit_component(&mut self, prefix: &str, comp: &PassiveComponent, n1: &str, n2: &str) {
        let full_label = if prefix.is_empty() {
            comp.label().to_owned()
        } else {
            format!("{prefix}_{}", comp.label())
        };
        match comp {
            PassiveComponent::Resistor { ohm, .. } => {
                let name = self.unique_name('R', &full_label);
                self.emit_resistor(&name, n1, n2, *ohm);
            }
            PassiveComponent::Inductor(ind) => {
                if let Some(q) = ind.q_loss {
                    let _ = writeln!(
                        self.out,
                        "* NOTE: {full_label} has constant AC quality factor Q_L={q:.3} (cannot be exported as a static SPICE resistor)"
                    );
                }
                let l_node_a = if ind.r_dc_ohm > 0.0 {
                    let mid = self.alloc_node(&format!("{full_label}_rdc"));
                    let r_name = self.unique_name('R', &format!("dc_{full_label}"));
                    self.emit_resistor(&r_name, n1, &mid, ind.r_dc_ohm);
                    mid
                } else {
                    n1.to_owned()
                };
                let l_name = self.unique_name('L', &full_label);
                self.emit_inductor(&l_name, &l_node_a, n2, ind.henry);
                if ind.c_parallel_farad > 0.0 {
                    let cp_name = self.unique_name('C', &format!("p_{full_label}"));
                    self.emit_capacitor(&cp_name, n1, n2, ind.c_parallel_farad);
                }
            }
            PassiveComponent::Capacitor(cap) => {
                if cap.tan_delta > 0.0 {
                    let _ = writeln!(
                        self.out,
                        "* NOTE: {full_label} has loss tangent tan_delta={:.6} (cannot be exported as a static SPICE resistor)",
                        cap.tan_delta
                    );
                }
                let mut cur = n1.to_owned();
                if cap.esr_ohm > 0.0 {
                    let mid = self.alloc_node(&format!("{full_label}_esr"));
                    let r_name = self.unique_name('R', &format!("esr_{full_label}"));
                    self.emit_resistor(&r_name, &cur, &mid, cap.esr_ohm);
                    cur = mid;
                }
                if cap.esl_henry > 0.0 {
                    let mid = self.alloc_node(&format!("{full_label}_esl"));
                    let l_name = self.unique_name('L', &format!("esl_{full_label}"));
                    self.emit_inductor(&l_name, &cur, &mid, cap.esl_henry);
                    cur = mid;
                }
                let c_name = self.unique_name('C', &full_label);
                self.emit_capacitor(&c_name, &cur, n2, cap.farad);
            }
        }
    }

    fn emit_two_terminal(&mut self, prefix: &str, branch: &TwoTerminal, n1: &str, n2: &str) {
        match branch {
            TwoTerminal::Element(comp) => self.emit_component(prefix, comp, n1, n2),
            TwoTerminal::Series(children) => {
                if children.is_empty() {
                    return;
                }
                if children.len() == 1 {
                    self.emit_two_terminal(prefix, &children[0], n1, n2);
                    return;
                }
                let mut cur = n1.to_owned();
                for (idx, ch) in children.iter().enumerate() {
                    let next = if idx + 1 == children.len() {
                        n2.to_owned()
                    } else {
                        self.alloc_node("ser")
                    };
                    self.emit_two_terminal(prefix, ch, &cur, &next);
                    cur = next;
                }
            }
            TwoTerminal::Parallel(children) => {
                for ch in children {
                    self.emit_two_terminal(prefix, ch, n1, n2);
                }
            }
        }
    }

    fn emit_load(&mut self, prefix: &str, load: &LoadModel, n_in: &str) {
        let pfx = if prefix.is_empty() {
            "load".to_owned()
        } else {
            format!("{prefix}_load")
        };
        match load {
            LoadModel::Resistive { ohm } => {
                let name = self.unique_name('R', &pfx);
                self.emit_resistor(&name, n_in, "0", *ohm);
            }
            LoadModel::SpeakerDriver(drv) => {
                let mut cur = n_in.to_owned();
                let has_ind = drv.le_henry > 0.0
                    || matches!(drv.hf_model, VoiceCoilHfModel::EddyLr2 { .. });
                let has_mot = drv.resonance.is_some();

                let re_end = if has_ind || has_mot {
                    self.alloc_node(&format!("{pfx}_re"))
                } else {
                    "0".to_owned()
                };
                let r_re = self.unique_name('R', &format!("{pfx}_Re"));
                self.emit_resistor(&r_re, &cur, &re_end, drv.re_ohm);
                cur = re_end;

                if drv.le_henry > 0.0 {
                    let le_end = if matches!(drv.hf_model, VoiceCoilHfModel::EddyLr2 { .. })
                        || has_mot
                    {
                        self.alloc_node(&format!("{pfx}_le"))
                    } else {
                        "0".to_owned()
                    };
                    let l_le = self.unique_name('L', &format!("{pfx}_Le"));
                    self.emit_inductor(&l_le, &cur, &le_end, drv.le_henry);
                    cur = le_end;
                }

                match drv.hf_model {
                    VoiceCoilHfModel::Simple => {}
                    VoiceCoilHfModel::Leach { k_e, n_e } => {
                        let _ = writeln!(
                            self.out,
                            "* NOTE: {pfx} uses Leach semi-inductance (K_e={k_e:.6e}, n_e={n_e:.4}); not representable as a static RLC network"
                        );
                    }
                    VoiceCoilHfModel::EddyLr2 { l2_henry, r2_ohm } => {
                        let eddy_end = if has_mot {
                            self.alloc_node(&format!("{pfx}_eddy"))
                        } else {
                            "0".to_owned()
                        };
                        let l2 = self.unique_name('L', &format!("{pfx}_L2"));
                        let r2 = self.unique_name('R', &format!("{pfx}_R2"));
                        self.emit_inductor(&l2, &cur, &eddy_end, l2_henry);
                        self.emit_resistor(&r2, &cur, &eddy_end, r2_ohm);
                        cur = eddy_end;
                    }
                }

                if let Some(res) = drv.resonance {
                    let r_es = self.unique_name('R', &format!("{pfx}_Res"));
                    let l_ces = self.unique_name('L', &format!("{pfx}_Lces"));
                    let c_mes = self.unique_name('C', &format!("{pfx}_Cmes"));
                    self.emit_resistor(&r_es, &cur, "0", res.r_es_ohm);
                    self.emit_inductor(&l_ces, &cur, "0", res.l_ces_henry);
                    self.emit_capacitor(&c_mes, &cur, "0", res.c_mes_farad);

                    if let Some(port) = drv.bass_reflex {
                        let mut p_cur = cur;
                        if port.r_ep_ohm > 0.0 {
                            let mid = self.alloc_node(&format!("{pfx}_rep"));
                            let r_ep = self.unique_name('R', &format!("{pfx}_Rep"));
                            self.emit_resistor(&r_ep, &p_cur, &mid, port.r_ep_ohm);
                            p_cur = mid;
                        }
                        let mid = self.alloc_node(&format!("{pfx}_lceb"));
                        let l_ceb = self.unique_name('L', &format!("{pfx}_Lceb"));
                        let c_mep = self.unique_name('C', &format!("{pfx}_Cmep"));
                        self.emit_inductor(&l_ceb, &p_cur, &mid, port.l_ceb_henry);
                        self.emit_capacitor(&c_mep, &mid, "0", port.c_mep_farad);
                    }
                }
            }
        }
    }

    fn emit_filter_chain(&mut self, prefix: &str, filter: &LcFilter, n_in: &str, n_out: &str) {
        let mut cur = n_in.to_owned();
        let has_series_like: Vec<usize> = filter
            .stages
            .iter()
            .enumerate()
            .filter_map(|(i, s)| match s.placement {
                StagePlacement::Series | StagePlacement::BridgedT => Some(i),
                StagePlacement::Shunt => None,
            })
            .collect();
        let last_series_like = has_series_like.last().copied();

        for (idx, stage) in filter.stages.iter().enumerate() {
            match stage.placement {
                StagePlacement::Shunt => {
                    self.emit_two_terminal(prefix, &stage.branch, &cur, "0");
                }
                StagePlacement::Series => {
                    let next = if Some(idx) == last_series_like {
                        n_out.to_owned()
                    } else {
                        self.alloc_node(&format!("{prefix}_s{idx}"))
                    };
                    self.emit_two_terminal(prefix, &stage.branch, &cur, &next);
                    cur = next;
                }
                StagePlacement::BridgedT => {
                    let next = if Some(idx) == last_series_like {
                        n_out.to_owned()
                    } else {
                        self.alloc_node(&format!("{prefix}_bt{idx}"))
                    };
                    if let Some(bt) = stage.as_bridged_t() {
                        let mid = self.alloc_node(&format!("{prefix}_btm{idx}"));
                        self.emit_two_terminal(prefix, bt.left_series, &cur, &mid);
                        self.emit_two_terminal(prefix, bt.right_series, &mid, &next);
                        self.emit_two_terminal(prefix, bt.center_shunt, &mid, "0");
                        self.emit_two_terminal(prefix, bt.bridge, &cur, &next);
                    }
                    cur = next;
                }
            }
        }

        // If there was no series/bridged-T stage, n_in is connected directly to n_out
        // (i.e. the load attaches directly to cur == n_in).
        let load_node = if cur != n_out && has_series_like.is_empty() {
            &cur
        } else {
            n_out
        };
        self.emit_load(prefix, &filter.load, load_node);
    }

    fn finish(mut self) -> String {
        let _ = writeln!(self.out, ".ac dec 100 10 20000");
        let _ = writeln!(self.out, ".end");
        self.out
    }
}

fn sanitize_ident(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    out
}

/// Exports a single [`LcFilter`] as an LTspice/ngspice-compatible `.cir` netlist.
///
/// The netlist starts with a title comment line and drives node `in` with an AC source
/// (`Vsrc`, 1 V). If the filter has a non-zero source resistance, the source is placed behind a
/// resistor `R_src`. The output node is `out` (or `in` if the filter has no series stage). The
/// netlist ends with `.ac dec 100 10 20000` and `.end`.
///
/// # Arguments
///
/// * `filter` - The filter to export, including losses and load model.
///
/// # Returns
///
/// The complete netlist text.
///
/// # Examples
///
/// ```
/// use filter_design_lsp::lc::spice::lc_to_spice_netlist;
/// use filter_design_lsp::lc::{LcFilter, LcTopology, TerminationSpec};
/// use filter_design_lsp::prototypes::FilterFamily;
/// use filter_design_lsp::transform::FilterBand;
///
/// let filter = LcFilter::design(
///     FilterFamily::Butterworth,
///     3,
///     FilterBand::Lowpass { cutoff_hz: 2000.0 },
///     TerminationSpec::VoltageSource { load_ohm: 8.0 },
///     LcTopology::TSeriesFirst,
/// )?;
/// let netlist = lc_to_spice_netlist(&filter);
/// assert!(netlist.contains("Vsrc in 0 AC 1 0"));
/// assert!(netlist.contains(".ac dec 100 10 20000"));
/// assert!(netlist.trim_end().ends_with(".end"));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn lc_to_spice_netlist(filter: &LcFilter) -> String {
    let mut em = SpiceEmitter::new("filter_design_lsp LcFilter AC netlist");
    let r_s = filter.termination.source_ohm();
    if r_s > 0.0 {
        let _ = writeln!(em.out, "Vsrc src 0 AC 1 0");
        em.emit_resistor("R_src", "src", "in", r_s);
    } else {
        let _ = writeln!(em.out, "Vsrc in 0 AC 1 0");
    }

    let has_series = filter
        .stages
        .iter()
        .any(|s| matches!(s.placement, StagePlacement::Series | StagePlacement::BridgedT));
    let n_out = if has_series { "out" } else { "in" };
    em.emit_filter_chain("", filter, "in", n_out);
    em.finish()
}

/// Exports a parallel [`MultiWayCrossover`] as an LTspice/ngspice-compatible `.cir` netlist.
///
/// All ways are connected to a common `bus` node driven by the amplifier source `Vamp`
/// (optionally behind `R_amp` if the amplifier output resistance is non-zero). Component names
/// of way `w` are prefixed with `w{w}`, and each way's output node is `out_w{w}`.
///
/// # Arguments
///
/// * `xo` - The crossover to export.
///
/// # Returns
///
/// The complete netlist text.
///
/// # Examples
///
/// ```
/// use filter_design_lsp::lc::{LcFilter, LcTopology, TerminationSpec};
/// use filter_design_lsp::prototypes::FilterFamily;
/// use filter_design_lsp::lc::spice::crossover_to_spice_netlist;
/// use filter_design_lsp::sim::{CrossoverWay, MultiWayCrossover, Polarity};
/// use filter_design_lsp::transform::FilterBand;
///
/// let low = LcFilter::design(
///     FilterFamily::Butterworth,
///     2,
///     FilterBand::Lowpass { cutoff_hz: 2000.0 },
///     TerminationSpec::VoltageSource { load_ohm: 8.0 },
///     LcTopology::TSeriesFirst,
/// )?;
/// let high = LcFilter::design(
///     FilterFamily::Butterworth,
///     2,
///     FilterBand::Highpass { cutoff_hz: 2000.0 },
///     TerminationSpec::VoltageSource { load_ohm: 8.0 },
///     LcTopology::TSeriesFirst,
/// )?;
/// let xo = MultiWayCrossover::new(
///     2.83,
///     0.0,
///     vec![
///         CrossoverWay::new("Woofer", low, Polarity::Normal),
///         CrossoverWay::new("Tweeter", high, Polarity::Normal),
///     ],
/// )?;
/// let netlist = crossover_to_spice_netlist(&xo);
/// assert!(netlist.contains("* Way 0: Woofer"));
/// assert!(netlist.contains("* Way 1: Tweeter"));
/// assert!(netlist.contains("Vamp bus 0 AC"));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn crossover_to_spice_netlist(xo: &MultiWayCrossover) -> String {
    let mut em = SpiceEmitter::new(&format!(
        "filter_design_lsp {}-way MultiWayCrossover AC netlist",
        xo.ways.len()
    ));
    if xo.amp_output_ohm > 0.0 {
        let _ = writeln!(em.out, "Vamp amp_src 0 AC {:.15e} 0", xo.amp_voltage_rms);
        em.emit_resistor("R_amp", "amp_src", "bus", xo.amp_output_ohm);
    } else {
        let _ = writeln!(em.out, "Vamp bus 0 AC {:.15e} 0", xo.amp_voltage_rms);
    }

    for (w, way) in xo.ways.iter().enumerate() {
        let pfx = format!("w{w}");
        let _ = writeln!(em.out, "* Way {w}: {}", way.name);
        let has_series = way
            .filter
            .stages
            .iter()
            .any(|s| matches!(s.placement, StagePlacement::Series | StagePlacement::BridgedT));
        let n_out = if has_series {
            format!("out_w{w}")
        } else {
            "bus".to_owned()
        };
        em.emit_filter_chain(&pfx, &way.filter, "bus", &n_out);
    }

    em.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lc::{
        DriverResonance, LcTopology, RealCapacitor, RealInductor, SpeakerDriverLoad,
        TerminationSpec,
    };
    use crate::prototypes::FilterFamily;
    use crate::sim::CrossoverWay;
    use crate::transform::FilterBand;
    use core::f64::consts::TAU;
    use num_complex::Complex64;
    use std::collections::HashMap;

    enum SpiceElem {
        V { n1: String, n2: String, ac_mag: f64 },
        R { n1: String, n2: String, val: f64 },
        L { n1: String, n2: String, val: f64 },
        C { n1: String, n2: String, val: f64 },
    }

    struct ParsedCircuit {
        elems: Vec<SpiceElem>,
        node_idx: HashMap<String, usize>,
        v_count: usize,
    }

    fn parse_cir(netlist: &str) -> ParsedCircuit {
        let mut elems = Vec::new();
        let mut node_idx = HashMap::new();
        let mut v_count = 0usize;

        let mut register = |n: &str| {
            if n == "0" {
                return;
            }
            let next = node_idx.len();
            node_idx.entry(n.to_owned()).or_insert(next);
        };

        for raw_line in netlist.lines().skip(1) {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('*') || line.starts_with('.') {
                continue;
            }
            let toks: Vec<&str> = line.split_whitespace().collect();
            let first = toks[0].chars().next().unwrap();
            let n1 = toks[1];
            let n2 = toks[2];
            register(n1);
            register(n2);
            match first {
                'V' | 'v' => {
                    assert_eq!(toks[3], "AC");
                    let ac_mag: f64 = toks[4].parse().unwrap();
                    elems.push(SpiceElem::V {
                        n1: n1.to_owned(),
                        n2: n2.to_owned(),
                        ac_mag,
                    });
                    v_count += 1;
                }
                'R' | 'r' => {
                    let val: f64 = toks[3].parse().unwrap();
                    elems.push(SpiceElem::R {
                        n1: n1.to_owned(),
                        n2: n2.to_owned(),
                        val,
                    });
                }
                'L' | 'l' => {
                    let val: f64 = toks[3].parse().unwrap();
                    elems.push(SpiceElem::L {
                        n1: n1.to_owned(),
                        n2: n2.to_owned(),
                        val,
                    });
                }
                'C' | 'c' => {
                    let val: f64 = toks[3].parse().unwrap();
                    elems.push(SpiceElem::C {
                        n1: n1.to_owned(),
                        n2: n2.to_owned(),
                        val,
                    });
                }
                other => panic!("Unerwartetes SPICE-Element '{other}' in Zeile: {line}"),
            }
        }

        ParsedCircuit {
            elems,
            node_idx,
            v_count,
        }
    }

    fn solve_mna(cir: &ParsedCircuit, freq_hz: f64) -> (HashMap<String, Complex64>, Vec<Complex64>) {
        let n_nodes = cir.node_idx.len();
        let dim = n_nodes + cir.v_count;
        let omega = TAU * freq_hz;
        let mut a = vec![vec![Complex64::new(0.0, 0.0); dim]; dim];
        let mut b = vec![Complex64::new(0.0, 0.0); dim];

        let stamp_y = |mat: &mut [Vec<Complex64>], i: Option<usize>, j: Option<usize>, y: Complex64| {
            if let Some(ii) = i {
                mat[ii][ii] += y;
            }
            if let Some(jj) = j {
                mat[jj][jj] += y;
            }
            if let (Some(ii), Some(jj)) = (i, j) {
                mat[ii][jj] -= y;
                mat[jj][ii] -= y;
            }
        };

        let mut v_idx = 0usize;
        for el in &cir.elems {
            match el {
                SpiceElem::R { n1, n2, val } => {
                    stamp_y(
                        &mut a,
                        cir.node_idx.get(n1).copied(),
                        cir.node_idx.get(n2).copied(),
                        Complex64::new(1.0 / *val, 0.0),
                    );
                }
                SpiceElem::L { n1, n2, val } => {
                    stamp_y(
                        &mut a,
                        cir.node_idx.get(n1).copied(),
                        cir.node_idx.get(n2).copied(),
                        Complex64::new(1.0, 0.0) / Complex64::new(0.0, omega * *val),
                    );
                }
                SpiceElem::C { n1, n2, val } => {
                    stamp_y(
                        &mut a,
                        cir.node_idx.get(n1).copied(),
                        cir.node_idx.get(n2).copied(),
                        Complex64::new(0.0, omega * *val),
                    );
                }
                SpiceElem::V { n1, n2, ac_mag } => {
                    let row = n_nodes + v_idx;
                    v_idx += 1;
                    if let Some(&ii) = cir.node_idx.get(n1) {
                        a[ii][row] += Complex64::new(1.0, 0.0);
                        a[row][ii] += Complex64::new(1.0, 0.0);
                    }
                    if let Some(&jj) = cir.node_idx.get(n2) {
                        a[jj][row] -= Complex64::new(1.0, 0.0);
                        a[row][jj] -= Complex64::new(1.0, 0.0);
                    }
                    b[row] = Complex64::new(*ac_mag, 0.0);
                }
            }
        }

        // Gaussian elimination with column pivoting.
        for k in 0..dim {
            let mut piv = k;
            let mut max_norm = a[k][k].norm();
            for (r, row) in a.iter().enumerate().take(dim).skip(k + 1) {
                let norm = row[k].norm();
                if norm > max_norm {
                    max_norm = norm;
                    piv = r;
                }
            }
            assert!(max_norm > 1e-18, "Singuläre MNA-Matrix bei f={freq_hz} Hz");
            if piv != k {
                a.swap(k, piv);
                b.swap(k, piv);
            }
            let diag = a[k][k];
            for r in (k + 1)..dim {
                let factor = a[r][k] / diag;
                if factor.norm_sqr() == 0.0 {
                    continue;
                }
                a[r][k] = Complex64::new(0.0, 0.0);
                for c in (k + 1)..dim {
                    let sub = factor * a[k][c];
                    a[r][c] -= sub;
                }
                let sub_b = factor * b[k];
                b[r] -= sub_b;
            }
        }

        let mut x = vec![Complex64::new(0.0, 0.0); dim];
        for r in (0..dim).rev() {
            let mut acc = b[r];
            for c in (r + 1)..dim {
                acc -= a[r][c] * x[c];
            }
            x[r] = acc / a[r][r];
        }

        let mut v_map = HashMap::new();
        for (name, &idx) in &cir.node_idx {
            v_map.insert(name.clone(), x[idx]);
        }
        let i_src: Vec<Complex64> = x[n_nodes..dim].to_vec();
        (v_map, i_src)
    }

    #[test]
    fn spice_netlist_matches_lc_filter_mna_across_all_blocks_and_driver_load() {
        let mut flt = LcFilter::design(
            FilterFamily::Elliptic {
                ripple_db: 0.5,
                stopband_atten_db: 40.0,
            },
            4,
            FilterBand::Lowpass { cutoff_hz: 1_800.0 },
            TerminationSpec::DoublyTerminated {
                source_ohm: 4.0,
                load_ohm: 8.0,
            },
            LcTopology::TSeriesFirst,
        )
        .unwrap()
        .with_inductor_losses(0.25, None)
        .unwrap()
        .with_capacitor_losses(0.03, 0.0)
        .unwrap();

        // Add parasitic C_p / ESL as well as baffle step, rejector circuit, acceptor circuit, bridged-T, L-pad, Zobel.
        if let Some(st) = flt.stages.first_mut() {
            let _ = st.branch.try_for_each_component_mut(&mut |c| {
                match c {
                    PassiveComponent::Inductor(l) => {
                        *l = RealInductor {
                            c_parallel_farad: 4.7e-9,
                            ..l.clone()
                        };
                    }
                    PassiveComponent::Capacitor(cap) => {
                        *cap = RealCapacitor {
                            esl_henry: 2.0e-7,
                            ..cap.clone()
                        };
                    }
                    PassiveComponent::Resistor { .. } => {}
                }
                Ok(())
            });
        }
        flt.append_baffle_step_for_width(0.24, 3.5, 8.0).unwrap();
        flt.append_parallel_notch_from_spec(4_200.0, 12.0, 3.5, 8.0)
            .unwrap();
        flt.append_bridged_t_allpass(900.0, 1.4, 8.0).unwrap();
        let res = DriverResonance::from_thiele_small(6.5, 45.0, 3.8, 0.42).unwrap();
        flt.append_driver_resonance_notch(6.5, &res).unwrap();
        flt.append_lpad(2.5, 8.0).unwrap();
        let drv = SpeakerDriverLoad::new(6.5, 0.55e-3, Some(res))
            .unwrap()
            .with_eddy_lr2(0.8e-3, 15.0)
            .unwrap()
            .with_bass_reflex_ts(38.0, 1.1, 7.0)
            .unwrap();
        flt.append_zobel(7.5, 12e-6).unwrap();
        flt = flt.with_load(LoadModel::SpeakerDriver(drv));

        let netlist = flt.to_spice_netlist();
        assert!(netlist.starts_with('*'));
        assert!(netlist.contains(".ac dec"));
        assert!(netlist.contains(".end"));

        let parsed = parse_cir(&netlist);
        for i in 0..30 {
            let f = 15.0 * (20_000.0 / 15.0_f64).powf(i as f64 / 29.0);
            let (v_map, i_src) = solve_mna(&parsed, f);
            let snap = flt.simulate_ac_hz(f, Complex64::new(1.0, 0.0)).unwrap();

            let v_in_err = (v_map["in"] - snap.v_in_rms).norm();
            let v_out_err = (v_map["out"] - snap.v_load_rms).norm();
            // SPICE convention: current through a voltage source flows from + to - (i.e. -i_in).
            let i_err = (-i_src[0] - snap.i_in_rms).norm();
            assert!(
                v_in_err < 1e-10 && v_out_err < 1e-10 && i_err < 1e-10,
                "SPICE/MNA Abweichung bei f={f:.1} Hz: dv_in={v_in_err:e}, dv_out={v_out_err:e}, di={i_err:e}"
            );
        }
    }

    #[test]
    fn spice_netlist_matches_three_way_crossover_mna() {
        let r_load = 8.0;
        let mut woofer = LcFilter::design(
            FilterFamily::LinkwitzRiley,
            4,
            FilterBand::Lowpass { cutoff_hz: 400.0 },
            TerminationSpec::VoltageSource { load_ohm: r_load },
            LcTopology::TSeriesFirst,
        )
        .unwrap()
        .with_inductor_losses(0.2, None)
        .unwrap();
        let w_drv = SpeakerDriverLoad::new(6.8, 1.1e-3, None).unwrap();
        let (rz, cz) = w_drv.recommended_zobel().unwrap();
        woofer.append_zobel(rz, cz).unwrap();
        woofer = woofer.with_load(LoadModel::SpeakerDriver(w_drv));

        let mid_hp = LcFilter::design(
            FilterFamily::Butterworth,
            2,
            FilterBand::Highpass { cutoff_hz: 400.0 },
            TerminationSpec::VoltageSource { load_ohm: r_load },
            LcTopology::TSeriesFirst,
        )
        .unwrap();
        let mid_lp = LcFilter::design(
            FilterFamily::Butterworth,
            2,
            FilterBand::Lowpass { cutoff_hz: 3_200.0 },
            TerminationSpec::VoltageSource { load_ohm: r_load },
            LcTopology::TSeriesFirst,
        )
        .unwrap();
        let mut mid = mid_hp.cascade(&mid_lp, "HP", "LP").unwrap();
        mid.append_bridged_t_allpass(1_200.0, 1.2, r_load).unwrap();

        let mut tweeter = LcFilter::design(
            FilterFamily::LinkwitzRiley,
            4,
            FilterBand::Highpass { cutoff_hz: 3_200.0 },
            TerminationSpec::VoltageSource { load_ohm: r_load },
            LcTopology::TSeriesFirst,
        )
        .unwrap();
        tweeter.append_lpad(3.0, r_load).unwrap();

        let xo = MultiWayCrossover::new(
            12.0,
            0.25,
            vec![
                CrossoverWay::normal("Woofer", woofer),
                CrossoverWay::inverted("Mid", mid),
                CrossoverWay::normal("Tweeter", tweeter),
            ],
        )
        .unwrap();

        let netlist = xo.to_spice_netlist();
        let parsed = parse_cir(&netlist);

        for i in 0..30 {
            let f = 20.0 * 1_000.0_f64.powf(i as f64 / 29.0);
            let (v_map, i_src) = solve_mna(&parsed, f);
            let snap = xo.solve_ac_hz(f).unwrap();

            assert!((v_map["bus"] - snap.v_bus_rms).norm() < 1e-10);
            assert!((-i_src[0] - snap.i_amp_rms).norm() < 1e-10);
            for (w, branch) in snap.branches.iter().enumerate().take(3) {
                let key = format!("out_w{w}");
                let err = (v_map[&key] - branch.v_load_rms).norm();
                assert!(
                    err < 1e-10,
                    "SPICE/MNA Abweichung Zweig {w} bei f={f:.1} Hz: {err:e}"
                );
            }
        }
    }
}
