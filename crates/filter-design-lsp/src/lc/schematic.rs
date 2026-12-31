//! Automatic schematic generation for passive [`LcFilter`]s and parallel
//! [`MultiWayCrossover`]s.
//!
//! This module is only available with the `schematic` Cargo feature (enabled by default).
//! Three output back-ends share one topology analysis:
//!
//! * **ASCII / Unicode schematic** ([`lc_to_ascii_schematic`],
//!   [`crossover_to_ascii_schematic`]) including a bill of materials (BOM) for the terminal.
//! * **Vector SVG** ([`lc_to_svg_schematic`], [`crossover_to_svg_schematic`]) with
//!   standards-style inductor, capacitor, resistor, ground and loudspeaker symbols.
//! * **Anti-aliased RGB8 raster image** ([`lc_render_schematic_rgb`],
//!   [`crossover_render_schematic_rgb`]) for direct display, e.g. as a
//!   `cartesius::RawImage` tile next to frequency-response and current plots.
//!
//! All back-ends are implemented in safe Rust without additional external crates. The same
//! functionality is also exposed as the methods `LcFilter::to_ascii_schematic`,
//! `LcFilter::to_svg_schematic` and `LcFilter::render_schematic_rgb`.
//!
//! # Examples
//!
//! ```
//! use filter_design_lsp::lc::schematic::lc_to_ascii_schematic;
//! use filter_design_lsp::{FilterBand, FilterFamily, LcFilter, LcTopology, TerminationSpec};
//!
//! let lp = LcFilter::design(
//!     FilterFamily::Butterworth,
//!     3,
//!     FilterBand::Lowpass { cutoff_hz: 2_000.0 },
//!     TerminationSpec::VoltageSource { load_ohm: 8.0 },
//!     LcTopology::TSeriesFirst,
//! )?;
//! let text = lc_to_ascii_schematic(&lp);
//! assert!(text.contains("BOM"));
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use core::f64::consts::{PI, TAU};
use std::fmt::Write as _;

use crate::error::{LspError, LspResult};
use crate::lc::{
    BridgedTRef, LadderStage, LcFilter, LoadModel, PassiveComponent, SpeakerDriverLoad,
    StagePlacement, TwoTerminal, VoiceCoilHfModel, format_si,
};
use crate::sim::{MultiWayCrossover, Polarity};

// ============================================================================
// 1. Topology preparation (L-section grouping) & SI formatting
// ============================================================================

/// An L-section or bridged-T section within a ladder network.
#[derive(Debug, Clone, Copy)]
struct LadderCell<'a> {
    series: Option<&'a TwoTerminal>,
    shunt: Option<&'a TwoTerminal>,
    bridged_t: Option<BridgedTRef<'a>>,
}

/// Groups consecutive [`LadderStage`]s into L-sections, as in classical schematics
/// (or standalone bridged-T cells).
fn group_into_cells(stages: &[LadderStage]) -> Vec<LadderCell<'_>> {
    let mut cells = Vec::new();
    let mut i = 0usize;
    while i < stages.len() {
        match stages[i].placement {
            StagePlacement::Series => {
                if i + 1 < stages.len() && stages[i + 1].placement == StagePlacement::Shunt {
                    cells.push(LadderCell {
                        series: Some(&stages[i].branch),
                        shunt: Some(&stages[i + 1].branch),
                        bridged_t: None,
                    });
                    i += 2;
                } else {
                    cells.push(LadderCell {
                        series: Some(&stages[i].branch),
                        shunt: None,
                        bridged_t: None,
                    });
                    i += 1;
                }
            }
            StagePlacement::Shunt => {
                cells.push(LadderCell {
                    series: None,
                    shunt: Some(&stages[i].branch),
                    bridged_t: None,
                });
                i += 1;
            }
            StagePlacement::BridgedT => {
                cells.push(LadderCell {
                    series: None,
                    shunt: None,
                    bridged_t: stages[i].as_bridged_t(),
                });
                i += 1;
            }
        }
    }
    cells
}

fn component_short_value(comp: &PassiveComponent) -> String {
    match comp {
        PassiveComponent::Inductor(l) => format_si(l.henry, "H"),
        PassiveComponent::Capacitor(c) => format_si(c.farad, "F"),
        PassiveComponent::Resistor { ohm, .. } => format_si(*ohm, "Ω"),
    }
}

fn component_losses_note(comp: &PassiveComponent) -> String {
    let mut parts = Vec::new();
    match comp {
        PassiveComponent::Inductor(l) => {
            if l.r_dc_ohm > 0.0 {
                parts.push(format!("R_DC={}", format_si(l.r_dc_ohm, "Ω")));
            }
            if let Some(q) = l.q_loss {
                parts.push(format!("Q_L={q:.0}"));
            }
            if l.c_parallel_farad > 0.0 {
                parts.push(format!("C_p={}", format_si(l.c_parallel_farad, "F")));
            }
        }
        PassiveComponent::Capacitor(c) => {
            if c.esr_ohm > 0.0 {
                parts.push(format!("ESR={}", format_si(c.esr_ohm, "Ω")));
            }
            if c.tan_delta > 0.0 {
                parts.push(format!("tanδ={:.4}", c.tan_delta));
            }
            if c.esl_henry > 0.0 {
                parts.push(format!("ESL={}", format_si(c.esl_henry, "H")));
            }
        }
        PassiveComponent::Resistor { .. } => {}
    }
    parts.join(", ")
}

fn load_summary(load: &LoadModel) -> String {
    match load {
        LoadModel::Resistive { ohm } => format!("R_L = {}", format_si(*ohm, "Ω")),
        LoadModel::SpeakerDriver(drv) => driver_summary(drv),
    }
}

fn driver_summary(drv: &SpeakerDriverLoad) -> String {
    let mut s = format!("Re={}", format_si(drv.re_ohm, "Ω"));
    if drv.le_henry > 0.0 {
        let _ = write!(s, ", Le={}", format_si(drv.le_henry, "H"));
    }
    match drv.hf_model {
        VoiceCoilHfModel::Simple => {}
        VoiceCoilHfModel::Leach { k_e, n_e } => {
            let _ = write!(s, ", Ke={k_e:.2e}, ne={n_e:.2}");
        }
        VoiceCoilHfModel::EddyLr2 { l2_henry, r2_ohm } => {
            let _ = write!(
                s,
                ", L2={}, R2={}",
                format_si(l2_henry, "H"),
                format_si(r2_ohm, "Ω")
            );
        }
    }
    if let Some(res) = drv.resonance {
        let fs = 1.0 / (TAU * (res.l_ces_henry * res.c_mes_farad).sqrt());
        let _ = write!(s, ", fs={fs:.1} Hz");
    }
    if let Some(port) = drv.bass_reflex {
        let _ = write!(s, ", fB={:.1} Hz", port.tuning_frequency_hz());
    }
    s
}

// ============================================================================
// 2. ASCII/Unicode schematic + bill of materials (BOM)
// ============================================================================

fn format_branch_inline(branch: &TwoTerminal) -> String {
    match branch {
        TwoTerminal::Element(comp) => match comp {
            PassiveComponent::Inductor(l) => {
                format!("[{} {}]", l.label, format_si(l.henry, "H"))
            }
            PassiveComponent::Capacitor(c) => {
                format!("|| {} {} ||", c.label, format_si(c.farad, "F"))
            }
            PassiveComponent::Resistor { label, ohm } => {
                format!("[{} {}]", label, format_si(*ohm, "Ω"))
            }
        },
        TwoTerminal::Series(children) => {
            let parts: Vec<String> = children.iter().map(format_branch_compact).collect();
            format!("({})", parts.join(" + "))
        }
        TwoTerminal::Parallel(children) => {
            let parts: Vec<String> = children.iter().map(format_branch_compact).collect();
            format!("({})", parts.join(" || "))
        }
    }
}

fn format_branch_compact(branch: &TwoTerminal) -> String {
    match branch {
        TwoTerminal::Element(comp) => format!("{} {}", comp.label(), component_short_value(comp)),
        TwoTerminal::Series(children) => {
            let parts: Vec<String> = children.iter().map(format_branch_compact).collect();
            format!("({})", parts.join("+"))
        }
        TwoTerminal::Parallel(children) => {
            let parts: Vec<String> = children.iter().map(format_branch_compact).collect();
            format!("({})", parts.join("||"))
        }
    }
}

fn shunt_display_lines(branch: &TwoTerminal) -> Vec<String> {
    match branch {
        TwoTerminal::Element(comp) => vec![format!("{} {}", comp.label(), component_short_value(comp))],
        TwoTerminal::Series(children) => {
            let mut out = Vec::new();
            for ch in children {
                out.extend(shunt_display_lines(ch));
            }
            out
        }
        TwoTerminal::Parallel(children) => {
            let parts: Vec<String> = children.iter().map(format_branch_compact).collect();
            vec![parts.join(" || ")]
        }
    }
}

fn write_ascii_filter_body(
    out: &mut String,
    source_label: &str,
    filter: &LcFilter,
    polarity: Option<Polarity>,
    load_title: &str,
) {
    let cells = group_into_cells(&filter.stages);
    let mut top = String::from(source_label);
    let mut mid_cols: Vec<(usize, Vec<String>)> = Vec::new();
    let mut max_shunt_rows = 0usize;

    let mut prev_shunt_width = 0usize;
    for cell in &cells {
        let min_gap = if prev_shunt_width > 0 {
            prev_shunt_width + 2
        } else {
            4
        };
        let seg = if let Some(bt) = cell.bridged_t {
            let mut s = format!(
                "──BT({}─┬─{} || {})──",
                format_branch_compact(bt.left_series),
                format_branch_compact(bt.right_series),
                format_branch_compact(bt.bridge)
            );
            while s.chars().count() < min_gap {
                s.push('─');
            }
            s
        } else if let Some(ser) = cell.series {
            let mut s = format!("──{}──", format_branch_inline(ser));
            while s.chars().count() < min_gap {
                s.push('─');
            }
            s
        } else {
            "─".repeat(min_gap)
        };
        top.push_str(&seg);
        if let Some(bt) = cell.bridged_t {
            let col = top.chars().count();
            top.push('┬');
            let lines = shunt_display_lines(bt.center_shunt);
            prev_shunt_width = lines
                .iter()
                .map(|l| l.chars().count())
                .max()
                .unwrap_or(0);
            max_shunt_rows = max_shunt_rows.max(lines.len());
            mid_cols.push((col, lines));
        } else if let Some(sh) = cell.shunt {
            let col = top.chars().count();
            top.push('┬');
            let lines = shunt_display_lines(sh);
            prev_shunt_width = lines
                .iter()
                .map(|l| l.chars().count())
                .max()
                .unwrap_or(0);
            max_shunt_rows = max_shunt_rows.max(lines.len());
            mid_cols.push((col, lines));
        } else {
            prev_shunt_width = 0;
        }
    }

    let load_plus = match polarity {
        Some(Polarity::Inverted) => "(−)",
        _ => "(+)",
    };
    let load_minus = match polarity {
        Some(Polarity::Inverted) => "(+) [VERPOLT]",
        _ => "(−)",
    };
    let end_gap = if prev_shunt_width > 0 {
        prev_shunt_width + 2
    } else {
        4
    };
    let end_wire = "─".repeat(end_gap);
    let load_str = format!("{end_wire}► {load_plus} {load_title} [{}]", load_summary(&filter.load));
    let src_len = source_label.chars().count();
    let total_top_before_load = top.chars().count();
    top.push_str(&load_str);

    let _ = writeln!(out, "{top}");

    // Draw the vertical shunt branches.
    let rows = max_shunt_rows.max(1);
    let line_width = total_top_before_load + 2;
    for r in 0..rows {
        let mut chars = vec![' '; line_width];
        if r == 0 || r + 1 == rows {
            for c in chars.iter_mut().take(1) {
                *c = '│';
            }
        } else if let Some(first) = chars.first_mut() {
            *first = '│';
        }
        for (col, lines) in &mid_cols {
            if *col < chars.len() {
                chars[*col] = '│';
            }
            if let Some(text) = lines.get(r) {
                let start = col + 1;
                for (k, ch) in text.chars().enumerate() {
                    if start + k >= chars.len() {
                        chars.push(ch);
                    } else if chars[start + k] == ' ' {
                        chars[start + k] = ch;
                    }
                }
            }
        }
        let line: String = chars.into_iter().collect();
        let _ = writeln!(out, "{}", line.trim_end());
    }

    // Ground rail.
    let mut gnd: Vec<char> = vec!['─'; total_top_before_load.max(src_len) + 4];
    let gnd_prefix: Vec<char> = "GND(−)".chars().collect();
    for (i, ch) in gnd_prefix.into_iter().enumerate() {
        if i < gnd.len() {
            gnd[i] = ch;
        }
    }
    for (col, _) in &mid_cols {
        if *col < gnd.len() {
            gnd[*col] = '┴';
        }
    }
    let gnd_line: String = gnd.into_iter().collect();
    let _ = writeln!(out, "{gnd_line}► {load_minus}");
}

fn write_bom_table(out: &mut String, prefix: &str, filter: &LcFilter) {
    for stage in &filter.stages {
        let placement = match stage.placement {
            StagePlacement::Series => "Serie",
            StagePlacement::Shunt => "Shunt",
            StagePlacement::BridgedT => "BrdT",
        };
        stage.branch.for_each_component(&mut |comp| {
            let loss = component_losses_note(comp);
            let full_label = if prefix.is_empty() {
                comp.label().to_owned()
            } else {
                format!("{prefix}::{}", comp.label())
            };
            if loss.is_empty() {
                let _ = writeln!(
                    out,
                    "  {full_label:<22} {placement:<6} {:>10}",
                    component_short_value(comp)
                );
            } else {
                let _ = writeln!(
                    out,
                    "  {full_label:<22} {placement:<6} {:>10}  ({loss})",
                    component_short_value(comp)
                );
            }
        });
    }
}

/// Renders a multi-line Unicode/ASCII schematic of an [`LcFilter`], followed by its bill of
/// materials (BOM).
///
/// # Arguments
///
/// * `filter` – the filter whose topology, terminations and component values are drawn.
///
/// # Returns
///
/// The schematic and BOM as a single `String` with `\n` line breaks.
///
/// # Examples
///
/// ```
/// # use filter_design_lsp::*;
/// # use filter_design_lsp::lc::schematic::*;
/// # let lp = LcFilter::design(
/// #     FilterFamily::Butterworth, 3, FilterBand::Lowpass { cutoff_hz: 2_000.0 },
/// #     TerminationSpec::VoltageSource { load_ohm: 8.0 }, LcTopology::TSeriesFirst)?;
/// let text = lc_to_ascii_schematic(&lp);
/// assert!(text.contains("LC-Filter"));
/// assert!(text.contains("BOM"));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn lc_to_ascii_schematic(filter: &LcFilter) -> String {
    let mut out = String::new();
    let r_s = filter.termination.source_ohm();
    let src = if r_s > 0.0 {
        format!("( ~ )──[R_S={}]", format_si(r_s, "Ω"))
    } else {
        "( ~ )+".to_owned()
    };
    let _ = writeln!(out, "=== LC-Filter Schaltbild ===");
    write_ascii_filter_body(&mut out, &src, filter, None, "Last");
    let _ = writeln!(out, "\nStückliste (BOM):");
    write_bom_table(&mut out, "", filter);
    out
}

/// Renders a multi-line Unicode/ASCII schematic of a [`MultiWayCrossover`], with one section per
/// way followed by the bill of materials (BOM).
///
/// # Arguments
///
/// * `xo` – the crossover whose ways (filters, polarities) and amplifier source are drawn.
///
/// # Returns
///
/// The schematic and BOM as a single `String` with `\n` line breaks.
///
/// # Examples
///
/// ```
/// # use filter_design_lsp::*;
/// # use filter_design_lsp::lc::schematic::*;
/// # let mk = |band| LcFilter::design(FilterFamily::Butterworth, 2, band,
/// #     TerminationSpec::DoublyTerminated { source_ohm: 8.0, load_ohm: 8.0 }, LcTopology::TSeriesFirst);
/// # let lp = mk(FilterBand::Lowpass { cutoff_hz: 2_000.0 })?;
/// # let hp = mk(FilterBand::Highpass { cutoff_hz: 2_000.0 })?;
/// # let xo = MultiWayCrossover::new(2.83, 0.05, vec![CrossoverWay::normal("Woofer", lp), CrossoverWay::normal("Tweeter", hp)])?;
/// let text = crossover_to_ascii_schematic(&xo);
/// assert!(text.contains("Woofer") && text.contains("Tweeter"));
/// assert!(text.contains("BOM"));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn crossover_to_ascii_schematic(xo: &MultiWayCrossover) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "=== {}-Wege-Frequenzweiche (V_amp = {:.2} V_rms, R_amp = {}) ===",
        xo.ways.len(),
        xo.amp_voltage_rms,
        format_si(xo.amp_output_ohm, "Ω")
    );
    let _ = writeln!(out, "Alle Zweige liegen eingangsseitig parallel an BUS (+) / GND (−).\n");
    for (idx, way) in xo.ways.iter().enumerate() {
        let _ = writeln!(out, "[{}] Zweig: {}", idx + 1, way.name);
        write_ascii_filter_body(&mut out, "BUS(+)", &way.filter, Some(way.polarity), &way.name);
        let _ = writeln!(out);
    }
    let _ = writeln!(out, "Stückliste (BOM):");
    for way in &xo.ways {
        write_bom_table(&mut out, &way.name, &way.filter);
    }
    out
}

// ============================================================================
// 3. Shared 2D vector scene (basis for SVG and the anti-aliased RGB8 rasterizer)
// ============================================================================

#[derive(Debug, Clone, Copy)]
struct Palette {
    bg: [u8; 3],
    wire: [u8; 3],
    text: [u8; 3],
    muted: [u8; 3],
    inductor: [u8; 3],
    capacitor: [u8; 3],
    resistor: [u8; 3],
    accent: [u8; 3],
    card_border: [u8; 3],
}

impl Palette {
    fn from_dark(dark: bool) -> Self {
        if dark {
            Self {
                bg: [22, 26, 33],
                wire: [214, 222, 232],
                text: [236, 240, 245],
                muted: [148, 163, 184],
                inductor: [79, 195, 247],
                capacitor: [255, 183, 77],
                resistor: [129, 199, 132],
                accent: [244, 114, 182],
                card_border: [52, 62, 78],
            }
        } else {
            Self {
                bg: [250, 251, 253],
                wire: [35, 43, 55],
                text: [20, 25, 34],
                muted: [94, 108, 128],
                inductor: [21, 101, 192],
                capacitor: [230, 81, 0],
                resistor: [46, 125, 50],
                accent: [194, 24, 91],
                card_border: [203, 213, 225],
            }
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum TextAlign {
    Left,
    Center,
    Right,
}

enum Prim {
    Line {
        x1: f32,
        y1: f32,
        x2: f32,
        y2: f32,
        width: f32,
        color: [u8; 3],
    },
    Rect {
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        fill: Option<[u8; 3]>,
        stroke: Option<(f32, [u8; 3])>,
    },
    Circle {
        cx: f32,
        cy: f32,
        r: f32,
        fill: Option<[u8; 3]>,
        stroke: Option<(f32, [u8; 3])>,
    },
    Arc {
        cx: f32,
        cy: f32,
        r: f32,
        start_rad: f32,
        end_rad: f32,
        width: f32,
        color: [u8; 3],
    },
    Polygon {
        pts: Vec<(f32, f32)>,
        fill: Option<[u8; 3]>,
        stroke: Option<(f32, [u8; 3])>,
    },
    Text {
        x: f32,
        y: f32,
        text: String,
        scale: f32,
        align: TextAlign,
        color: [u8; 3],
    },
}

struct Scene {
    width: f32,
    height: f32,
    bg: [u8; 3],
    prims: Vec<Prim>,
}

impl Scene {
    fn new(width: f32, height: f32, bg: [u8; 3]) -> Self {
        Self {
            width,
            height,
            bg,
            prims: Vec::new(),
        }
    }

    fn line(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, width: f32, color: [u8; 3]) {
        self.prims.push(Prim::Line {
            x1,
            y1,
            x2,
            y2,
            width,
            color,
        });
    }

    fn rect(
        &mut self,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        fill: Option<[u8; 3]>,
        stroke: Option<(f32, [u8; 3])>,
    ) {
        self.prims.push(Prim::Rect {
            x,
            y,
            w,
            h,
            fill,
            stroke,
        });
    }

    fn circle(
        &mut self,
        cx: f32,
        cy: f32,
        r: f32,
        fill: Option<[u8; 3]>,
        stroke: Option<(f32, [u8; 3])>,
    ) {
        self.prims.push(Prim::Circle {
            cx,
            cy,
            r,
            fill,
            stroke,
        });
    }

    fn arc(
        &mut self,
        center: (f32, f32),
        r: f32,
        angles: (f32, f32),
        width: f32,
        color: [u8; 3],
    ) {
        self.prims.push(Prim::Arc {
            cx: center.0,
            cy: center.1,
            r,
            start_rad: angles.0,
            end_rad: angles.1,
            width,
            color,
        });
    }

    fn polygon(
        &mut self,
        pts: Vec<(f32, f32)>,
        fill: Option<[u8; 3]>,
        stroke: Option<(f32, [u8; 3])>,
    ) {
        self.prims.push(Prim::Polygon { pts, fill, stroke });
    }

    fn text(&mut self, x: f32, y: f32, text: impl Into<String>, scale: f32, align: TextAlign, color: [u8; 3]) {
        self.prims.push(Prim::Text {
            x,
            y,
            text: text.into(),
            scale,
            align,
            color,
        });
    }

    fn dot(&mut self, x: f32, y: f32, color: [u8; 3]) {
        self.circle(x, y, 4.0, Some(color), None);
    }
}

/// Dimensions for drawing a two-terminal component horizontally.
fn branch_h_width(branch: &TwoTerminal) -> f32 {
    match branch {
        TwoTerminal::Element(_) => 104.0,
        TwoTerminal::Series(children) => {
            let sum: f32 = children.iter().map(branch_h_width).sum();
            sum + 18.0 * children.len().saturating_sub(1) as f32
        }
        TwoTerminal::Parallel(children) => {
            let max_w = children
                .iter()
                .map(branch_h_width)
                .fold(104.0_f32, f32::max);
            max_w + 36.0
        }
    }
}

fn branch_parallel_span(branch: &TwoTerminal) -> f32 {
    match branch {
        TwoTerminal::Element(_) => 1.0,
        TwoTerminal::Series(children) => children
            .iter()
            .map(branch_parallel_span)
            .fold(1.0_f32, f32::max),
        TwoTerminal::Parallel(children) => children.iter().map(branch_parallel_span).sum::<f32>().max(1.0),
    }
}

fn branch_series_count(branch: &TwoTerminal) -> usize {
    match branch {
        TwoTerminal::Element(_) => 1,
        TwoTerminal::Series(children) => children.iter().map(branch_series_count).sum::<usize>().max(1),
        TwoTerminal::Parallel(children) => children
            .iter()
            .map(branch_series_count)
            .max()
            .unwrap_or(1),
    }
}

fn shunt_cell_width(branch: &TwoTerminal) -> f32 {
    let lanes = branch_parallel_span(branch);
    (lanes * 124.0).max(124.0)
}

fn way_required_height(filter: &LcFilter) -> f32 {
    let max_ser = filter
        .stages
        .iter()
        .filter_map(|s| match s.placement {
            StagePlacement::Shunt => Some(branch_series_count(&s.branch)),
            StagePlacement::BridgedT => s
                .as_bridged_t()
                .map(|bt| branch_series_count(bt.center_shunt)),
            StagePlacement::Series => None,
        })
        .max()
        .unwrap_or(1);
    let bridge_pad = if filter
        .stages
        .iter()
        .any(|s| s.placement == StagePlacement::BridgedT)
    {
        64.0
    } else {
        0.0
    };
    (110.0 + bridge_pad + (max_ser as f32) * 90.0).max(200.0 + bridge_pad)
}

fn draw_element_h(scene: &mut Scene, comp: &PassiveComponent, x1: f32, x2: f32, y: f32, pal: Palette) {
    let mid = 0.5 * (x1 + x2);
    let sym_w = 56.0_f32.min((x2 - x1 - 18.0).max(28.0));
    let sx = mid - 0.5 * sym_w;
    let ex = mid + 0.5 * sym_w;

    scene.line(x1, y, sx, y, 2.4, pal.wire);
    scene.line(ex, y, x2, y, 2.4, pal.wire);

    match comp {
        PassiveComponent::Inductor(_) => {
            let r = sym_w / 8.0;
            for k in 0..4 {
                let cx = sx + r * (2 * k + 1) as f32;
                scene.arc((cx, y), r, (PI as f32, (2.0 * PI) as f32), 2.6, pal.inductor);
            }
        }
        PassiveComponent::Capacitor(_) => {
            let gap = 5.0;
            scene.line(sx, y, mid - gap, y, 2.4, pal.wire);
            scene.line(mid + gap, y, ex, y, 2.4, pal.wire);
            scene.line(mid - gap, y - 15.0, mid - gap, y + 15.0, 3.2, pal.capacitor);
            scene.line(mid + gap, y - 15.0, mid + gap, y + 15.0, 3.2, pal.capacitor);
        }
        PassiveComponent::Resistor { .. } => {
            scene.rect(
                sx,
                y - 10.0,
                sym_w,
                20.0,
                Some(pal.bg),
                Some((2.4, pal.resistor)),
            );
        }
    }

    let lbl = short_label(comp.label());
    let val = component_short_value(comp);
    scene.text(mid, y - 34.0, lbl, 1.8, TextAlign::Center, pal.text);
    scene.text(mid, y + 20.0, val, 1.7, TextAlign::Center, pal.muted);
}

fn draw_element_v(scene: &mut Scene, comp: &PassiveComponent, x: f32, y1: f32, y2: f32, pal: Palette) {
    let mid = 0.5 * (y1 + y2);
    let sym_h = 54.0_f32.min((y2 - y1 - 14.0).max(28.0));
    let sy = mid - 0.5 * sym_h;
    let ey = mid + 0.5 * sym_h;

    scene.line(x, y1, x, sy, 2.4, pal.wire);
    scene.line(x, ey, x, y2, 2.4, pal.wire);

    let label_x = x + 18.0;
    match comp {
        PassiveComponent::Inductor(_) => {
            let r = sym_h / 8.0;
            for k in 0..4 {
                let cy = sy + r * (2 * k + 1) as f32;
                scene.arc((x, cy), r, ((-0.5 * PI) as f32, (0.5 * PI) as f32), 2.6, pal.inductor);
            }
        }
        PassiveComponent::Capacitor(_) => {
            let gap = 5.0;
            scene.line(x, sy, x, mid - gap, 2.4, pal.wire);
            scene.line(x, mid + gap, x, ey, 2.4, pal.wire);
            scene.line(x - 15.0, mid - gap, x + 15.0, mid - gap, 3.2, pal.capacitor);
            scene.line(x - 15.0, mid + gap, x + 15.0, mid + gap, 3.2, pal.capacitor);
        }
        PassiveComponent::Resistor { .. } => {
            scene.rect(
                x - 10.0,
                sy,
                20.0,
                sym_h,
                Some(pal.bg),
                Some((2.4, pal.resistor)),
            );
        }
    }

    let lbl = short_label(comp.label());
    let val = component_short_value(comp);
    scene.text(label_x, mid - 12.0, lbl, 1.7, TextAlign::Left, pal.text);
    scene.text(label_x, mid + 3.0, val, 1.6, TextAlign::Left, pal.muted);
}

fn short_label(label: &str) -> String {
    const MAX_CHARS: usize = 14;
    let count = label.chars().count();
    if count <= MAX_CHARS {
        label.to_owned()
    } else {
        // The middle ellipsis keeps both the branch prefix and the component suffix (e.g. "_Trap2_C").
        let head: String = label.chars().take(6).collect();
        let tail: String = label.chars().skip(count - 6).collect();
        format!("{head}..{tail}")
    }
}

fn draw_two_terminal_h(
    scene: &mut Scene,
    branch: &TwoTerminal,
    x1: f32,
    x2: f32,
    y: f32,
    pal: Palette,
) {
    match branch {
        TwoTerminal::Element(comp) => draw_element_h(scene, comp, x1, x2, y, pal),
        TwoTerminal::Series(children) => {
            if children.is_empty() {
                scene.line(x1, y, x2, y, 2.4, pal.wire);
                return;
            }
            let avail = x2 - x1;
            let weights: Vec<f32> = children.iter().map(branch_h_width).collect();
            let total_w: f32 = weights.iter().sum::<f32>().max(1.0);
            let mut cur = x1;
            for (ch, w) in children.iter().zip(weights) {
                let next = cur + avail * (w / total_w);
                draw_two_terminal_h(scene, ch, cur, next, y, pal);
                cur = next;
            }
        }
        TwoTerminal::Parallel(children) => {
            if children.is_empty() {
                scene.line(x1, y, x2, y, 2.4, pal.wire);
                return;
            }
            if children.len() == 1 {
                draw_two_terminal_h(scene, &children[0], x1, x2, y, pal);
                return;
            }
            let lx = x1 + 14.0;
            let rx = x2 - 14.0;
            scene.line(x1, y, lx, y, 2.4, pal.wire);
            scene.line(rx, y, x2, y, 2.4, pal.wire);
            let step = 62.0_f32;
            let top_y = y - 0.5 * step * (children.len() - 1) as f32;
            let bot_y = top_y + step * (children.len() - 1) as f32;
            scene.line(lx, top_y, lx, bot_y, 2.4, pal.wire);
            scene.line(rx, top_y, rx, bot_y, 2.4, pal.wire);
            scene.dot(lx, y, pal.wire);
            scene.dot(rx, y, pal.wire);
            for (k, ch) in children.iter().enumerate() {
                let cy = top_y + step * k as f32;
                draw_two_terminal_h(scene, ch, lx, rx, cy, pal);
            }
        }
    }
}

fn draw_two_terminal_v(
    scene: &mut Scene,
    branch: &TwoTerminal,
    x: f32,
    y1: f32,
    y2: f32,
    pal: Palette,
) {
    match branch {
        TwoTerminal::Element(comp) => draw_element_v(scene, comp, x, y1, y2, pal),
        TwoTerminal::Series(children) => {
            if children.is_empty() {
                scene.line(x, y1, x, y2, 2.4, pal.wire);
                return;
            }
            let weights: Vec<usize> = children.iter().map(branch_series_count).collect();
            let total: f32 = weights.iter().sum::<usize>().max(1) as f32;
            let mut cur = y1;
            for (ch, w) in children.iter().zip(weights) {
                let next = cur + (y2 - y1) * (w as f32 / total);
                draw_two_terminal_v(scene, ch, x, cur, next, pal);
                cur = next;
            }
        }
        TwoTerminal::Parallel(children) => {
            if children.is_empty() {
                scene.line(x, y1, x, y2, 2.4, pal.wire);
                return;
            }
            if children.len() == 1 {
                draw_two_terminal_v(scene, &children[0], x, y1, y2, pal);
                return;
            }
            let ty = y1 + 14.0;
            let by = y2 - 14.0;
            scene.line(x, y1, x, ty, 2.4, pal.wire);
            scene.line(x, by, x, y2, 2.4, pal.wire);
            let span = 96.0_f32;
            let left_x = x - 0.5 * span * (children.len() - 1) as f32;
            let right_x = left_x + span * (children.len() - 1) as f32;
            scene.line(left_x, ty, right_x, ty, 2.4, pal.wire);
            scene.line(left_x, by, right_x, by, 2.4, pal.wire);
            scene.dot(x, ty, pal.wire);
            scene.dot(x, by, pal.wire);
            for (k, ch) in children.iter().enumerate() {
                let cx = left_x + span * k as f32;
                draw_two_terminal_v(scene, ch, cx, ty, by, pal);
            }
        }
    }
}

fn draw_voltage_source(
    scene: &mut Scene,
    cx: f32,
    y_top: f32,
    y_bot: f32,
    label: &str,
    sublabel: Option<&str>,
    pal: Palette,
) {
    let cy = 0.5 * (y_top + y_bot);
    let r = 22.0;
    scene.line(cx, y_top, cx, cy - r, 2.4, pal.wire);
    scene.line(cx, cy + r, cx, y_bot, 2.4, pal.wire);
    scene.circle(cx, cy, r, Some(pal.bg), Some((2.4, pal.accent)));
    // Sine wave in the source circle.
    scene.arc((cx - 6.0, cy), 6.0, (PI as f32, (2.0 * PI) as f32), 2.0, pal.accent);
    scene.arc((cx + 6.0, cy), 6.0, (0.0, PI as f32), 2.0, pal.accent);
    scene.text(cx, cy - r - 18.0, label, 1.8, TextAlign::Center, pal.text);
    if let Some(sub) = sublabel {
        scene.text(cx, cy + r + 8.0, sub, 1.6, TextAlign::Center, pal.muted);
    }
}

fn draw_ground_symbol(scene: &mut Scene, cx: f32, y: f32, pal: Palette) {
    scene.line(cx, y, cx, y + 10.0, 2.2, pal.wire);
    scene.line(cx - 12.0, y + 10.0, cx + 12.0, y + 10.0, 2.4, pal.wire);
    scene.line(cx - 8.0, y + 15.0, cx + 8.0, y + 15.0, 2.2, pal.wire);
    scene.line(cx - 4.0, y + 20.0, cx + 4.0, y + 20.0, 2.0, pal.wire);
}

fn draw_load_symbol(
    scene: &mut Scene,
    load: &LoadModel,
    x: f32,
    y_span: (f32, f32),
    polarity: Option<Polarity>,
    title: &str,
    pal: Palette,
) {
    let (y_top, y_bot) = y_span;
    let cy = 0.5 * (y_top + y_bot);
    match load {
        LoadModel::Resistive { ohm } => {
            let sy = cy - 28.0;
            let ey = cy + 28.0;
            scene.line(x, y_top, x, sy, 2.4, pal.wire);
            scene.line(x, ey, x, y_bot, 2.4, pal.wire);
            scene.rect(
                x - 11.0,
                sy,
                22.0,
                56.0,
                Some(pal.bg),
                Some((2.6, pal.accent)),
            );
            scene.text(x + 20.0, cy - 12.0, title, 1.8, TextAlign::Left, pal.text);
            scene.text(
                x + 20.0,
                cy + 4.0,
                format_si(*ohm, "Ω"),
                1.7,
                TextAlign::Left,
                pal.muted,
            );
        }
        LoadModel::SpeakerDriver(drv) => {
            // Classic loudspeaker symbol: rectangular voice coil + trapezoidal cone.
            let body_h = 44.0;
            let sy = cy - 0.5 * body_h;
            let ey = cy + 0.5 * body_h;
            scene.line(x, y_top, x, sy, 2.4, pal.wire);
            scene.line(x, ey, x, y_bot, 2.4, pal.wire);
            scene.rect(
                x - 10.0,
                sy,
                20.0,
                body_h,
                Some(pal.bg),
                Some((2.6, pal.accent)),
            );
            let cone = vec![
                (x + 10.0, sy + 2.0),
                (x + 34.0, sy - 18.0),
                (x + 34.0, ey + 18.0),
                (x + 10.0, ey - 2.0),
            ];
            scene.polygon(cone, None, Some((2.6, pal.accent)));

            let (p_top, p_bot) = match polarity {
                Some(Polarity::Inverted) => ("-", "+"),
                _ => ("+", "-"),
            };
            scene.text(x - 14.0, sy - 4.0, p_top, 1.8, TextAlign::Right, pal.accent);
            scene.text(x - 14.0, ey - 8.0, p_bot, 1.8, TextAlign::Right, pal.muted);

            let tx = x + 44.0;
            let mut label = title.to_owned();
            if polarity == Some(Polarity::Inverted) {
                label.push_str(" (INV)");
            }
            scene.text(tx, cy - 22.0, label, 1.8, TextAlign::Left, pal.text);
            let vc_line = match drv.hf_model {
                VoiceCoilHfModel::Simple => {
                    format!(
                        "Re={} Le={}",
                        format_si(drv.re_ohm, "Ω"),
                        format_si(drv.le_henry, "H")
                    )
                }
                VoiceCoilHfModel::Leach { k_e, n_e } => {
                    format!("Re={} Ke={k_e:.1e} ne={n_e:.2}", format_si(drv.re_ohm, "Ω"))
                }
                VoiceCoilHfModel::EddyLr2 { l2_henry, .. } => {
                    format!(
                        "Re={} Le={} L2={}",
                        format_si(drv.re_ohm, "Ω"),
                        format_si(drv.le_henry, "H"),
                        format_si(l2_henry, "H")
                    )
                }
            };
            scene.text(tx, cy - 4.0, vc_line, 1.5, TextAlign::Left, pal.muted);
            if let Some(res) = drv.resonance {
                let fs = 1.0 / (TAU * (res.l_ces_henry * res.c_mes_farad).sqrt());
                let res_line = if let Some(port) = drv.bass_reflex {
                    format!("fs={fs:.1} Hz fB={:.1} Hz", port.tuning_frequency_hz())
                } else {
                    format!("fs={fs:.1} Hz")
                };
                scene.text(tx, cy + 12.0, res_line, 1.5, TextAlign::Left, pal.muted);
            }
        }
    }
}

fn filter_cells_width(cells: &[LadderCell<'_>]) -> f32 {
    let mut w = 0.0_f32;
    for cell in cells {
        if let Some(bt) = cell.bridged_t {
            let lw = branch_h_width(bt.left_series);
            let rw = branch_h_width(bt.right_series);
            let bw = branch_h_width(bt.bridge);
            w += (lw + rw + 28.0).max(bw + 40.0);
        } else {
            let sw = cell.series.map_or(36.0, branch_h_width);
            let shw = cell.shunt.map_or(0.0, shunt_cell_width);
            w += sw + 0.5 * shw;
        }
    }
    w.max(220.0)
}

fn draw_ladder_strip(
    scene: &mut Scene,
    filter: &LcFilter,
    x_span: (f32, f32),
    y_span: (f32, f32),
    polarity: Option<Polarity>,
    load_title: &str,
    pal: Palette,
) {
    let (x_start, load_x) = x_span;
    let (y_top, y_bot) = y_span;
    let cells = group_into_cells(&filter.stages);
    let mut cur_x = x_start;

    for cell in &cells {
        if let Some(bt) = cell.bridged_t {
            let lw = branch_h_width(bt.left_series);
            let rw = branch_h_width(bt.right_series);
            let bw = branch_h_width(bt.bridge);
            let span_w = (lw + rw + 28.0).max(bw + 40.0);
            let left_x = cur_x + 14.0;
            let right_x = cur_x + span_w - 14.0;
            let mid_x = 0.5 * (left_x + right_x);
            let bridge_y = y_top - 64.0;

            scene.line(cur_x, y_top, left_x, y_top, 2.4, pal.wire);
            scene.dot(left_x, y_top, pal.wire);
            scene.dot(mid_x, y_top, pal.wire);
            scene.dot(mid_x, y_bot, pal.wire);
            scene.dot(right_x, y_top, pal.wire);

            draw_two_terminal_h(scene, bt.left_series, left_x, mid_x, y_top, pal);
            draw_two_terminal_h(scene, bt.right_series, mid_x, right_x, y_top, pal);
            draw_two_terminal_v(scene, bt.center_shunt, mid_x, y_top, y_bot, pal);

            // Bridging branch above the main line.
            scene.line(left_x, y_top, left_x, bridge_y, 2.4, pal.wire);
            scene.line(right_x, y_top, right_x, bridge_y, 2.4, pal.wire);
            draw_two_terminal_h(scene, bt.bridge, left_x, right_x, bridge_y, pal);

            cur_x = right_x;
            continue;
        }

        let sw = cell.series.map_or(36.0, branch_h_width);
        let shw = cell.shunt.map_or(0.0, shunt_cell_width);
        let next_x = cur_x + sw;
        if let Some(ser) = cell.series {
            draw_two_terminal_h(scene, ser, cur_x, next_x, y_top, pal);
        } else {
            scene.line(cur_x, y_top, next_x, y_top, 2.4, pal.wire);
        }
        cur_x = next_x;
        if let Some(sh) = cell.shunt {
            let lead = 0.25 * shw;
            let node_x = cur_x + lead;
            scene.line(cur_x, y_top, node_x, y_top, 2.4, pal.wire);
            scene.dot(node_x, y_top, pal.wire);
            scene.dot(node_x, y_bot, pal.wire);
            draw_two_terminal_v(scene, sh, node_x, y_top, y_bot, pal);
            cur_x = node_x;
        }
    }

    scene.line(cur_x, y_top, load_x, y_top, 2.4, pal.wire);
    scene.line(x_start, y_bot, load_x, y_bot, 2.4, pal.wire);
    draw_load_symbol(scene, &filter.load, load_x, (y_top, y_bot), polarity, load_title, pal);
}

fn build_lc_scene(filter: &LcFilter, dark_theme: bool) -> Scene {
    let pal = Palette::from_dark(dark_theme);
    let cells = group_into_cells(&filter.stages);
    let r_s = filter.termination.source_ohm();
    let rs_w = if r_s > 0.0 { 110.0 } else { 0.0 };
    let body_w = filter_cells_width(&cells);
    let load_space = 210.0;
    let margin_x = 56.0;
    let total_w = (margin_x + 48.0 + rs_w + body_w + load_space + margin_x).max(760.0);

    let strip_h = way_required_height(filter);
    let has_bt = filter
        .stages
        .iter()
        .any(|s| s.placement == StagePlacement::BridgedT);
    let y_top = if has_bt { 150.0 } else { 86.0 };
    let y_bot = y_top + strip_h - if has_bt { 110.0 } else { 46.0 };
    let total_h = y_bot + 56.0;

    let mut scene = Scene::new(total_w, total_h, pal.bg);
    scene.text(
        24.0,
        18.0,
        "LC-Filter Schaltbild (T/Pi-Abzweig)",
        2.2,
        TextAlign::Left,
        pal.text,
    );

    let src_x = margin_x + 24.0;
    draw_voltage_source(&mut scene, src_x, y_top, y_bot, "V_src", None, pal);
    draw_ground_symbol(&mut scene, src_x, y_bot, pal);

    let mut filter_x = src_x;
    if r_s > 0.0 {
        let rs_comp = PassiveComponent::Resistor {
            label: "R_S".to_owned(),
            ohm: r_s,
        };
        let rx2 = src_x + rs_w;
        draw_element_h(&mut scene, &rs_comp, src_x, rx2, y_top, pal);
        scene.line(src_x, y_bot, rx2, y_bot, 2.4, pal.wire);
        filter_x = rx2;
    }

    let load_x = total_w - margin_x - load_space + 36.0;
    draw_ladder_strip(
        &mut scene,
        filter,
        (filter_x, load_x),
        (y_top, y_bot),
        None,
        "Last",
        pal,
    );

    scene
}

fn build_crossover_scene(xo: &MultiWayCrossover, dark_theme: bool) -> Scene {
    let pal = Palette::from_dark(dark_theme);
    let margin_x = 46.0;
    let bus_x = margin_x + 176.0;
    let load_space = 215.0;

    let max_body_w = xo
        .ways
        .iter()
        .map(|w| filter_cells_width(&group_into_cells(&w.filter.stages)))
        .fold(420.0_f32, f32::max);
    let load_x = bus_x + 42.0 + max_body_w;
    let total_w = (load_x + load_space + margin_x).max(980.0);

    let mut way_heights: Vec<f32> = xo.ways.iter().map(|w| way_required_height(&w.filter)).collect();
    for h in &mut way_heights {
        *h = h.max(210.0);
    }
    let gap_y = 26.0;
    let header_h = 54.0;
    let total_h = header_h + way_heights.iter().sum::<f32>() + gap_y * xo.ways.len() as f32 + 24.0;

    let mut scene = Scene::new(total_w, total_h, pal.bg);
    scene.text(
        24.0,
        18.0,
        format!(
            "{}-Wege-Frequenzweiche (V_amp = {:.1} V_rms, R_amp = {})",
            xo.ways.len(),
            xo.amp_voltage_rms,
            format_si(xo.amp_output_ohm, "Ω")
        ),
        2.2,
        TextAlign::Left,
        pal.text,
    );

    // Shared amplifier bus (BUS+ / GND-) to the left of the branch cards.
    let card_x = bus_x + 12.0;
    let card_w = total_w - margin_x - card_x + 16.0;
    let mut cur_y = header_h;
    let mut bus_top_points = Vec::with_capacity(xo.ways.len());
    let mut bus_bot_points = Vec::with_capacity(xo.ways.len());

    for (way, &h) in xo.ways.iter().zip(&way_heights) {
        let has_bt = way
            .filter
            .stages
            .iter()
            .any(|s| s.placement == StagePlacement::BridgedT);
        let y_top = cur_y + if has_bt { 120.0 } else { 56.0 };
        let y_bot = cur_y + h - 32.0;

        scene.rect(
            card_x,
            cur_y,
            card_w,
            h,
            None,
            Some((1.2, pal.card_border)),
        );
        let badge = if way.polarity == Polarity::Inverted {
            format!("{} [VERPOLT]", way.name)
        } else {
            way.name.clone()
        };
        scene.text(card_x + 12.0, cur_y + 10.0, badge, 1.9, TextAlign::Left, pal.inductor);

        scene.line(bus_x, y_top, bus_x + 36.0, y_top, 2.4, pal.wire);
        scene.line(bus_x, y_bot, bus_x + 36.0, y_bot, 2.4, pal.wire);
        scene.dot(bus_x, y_top, pal.accent);
        bus_top_points.push(y_top);
        bus_bot_points.push(y_bot);

        draw_ladder_strip(
            &mut scene,
            &way.filter,
            (bus_x + 36.0, load_x),
            (y_top, y_bot),
            Some(way.polarity),
            &way.name,
            pal,
        );

        cur_y += h + gap_y;
    }

    if let (Some(&t0), Some(&t_last), Some(&b0), Some(&b_last)) = (
        bus_top_points.first(),
        bus_top_points.last(),
        bus_bot_points.first(),
        bus_bot_points.last(),
    ) {
        let bus_gnd_x = bus_x - 24.0;
        scene.line(bus_x, t0, bus_x, t_last, 2.8, pal.accent);
        scene.line(bus_gnd_x, b0, bus_gnd_x, b_last, 2.8, pal.wire);
        for &by in &bus_bot_points {
            scene.line(bus_gnd_x, by, bus_x, by, 2.4, pal.wire);
            scene.dot(bus_gnd_x, by, pal.wire);
        }

        // Feed-in at the height of the topmost branch (t0..b0): avoids collisions for
        // an even number of branches (2-way crossover) and does not cross the GND rail, which only starts at b0.
        let src_x = margin_x + 28.0;
        draw_voltage_source(
            &mut scene,
            src_x,
            t0,
            b0,
            "V_amp",
            Some(&format!("{:.1}V", xo.amp_voltage_rms)),
            pal,
        );
        draw_ground_symbol(&mut scene, src_x, b0, pal);
        scene.line(src_x, b0, bus_gnd_x, b0, 2.4, pal.wire);
        if xo.amp_output_ohm > 0.0 {
            let r_amp = PassiveComponent::Resistor {
                label: "R_amp".to_owned(),
                ohm: xo.amp_output_ohm,
            };
            draw_element_h(&mut scene, &r_amp, src_x, bus_x, t0, pal);
        } else {
            scene.line(src_x, t0, bus_x, t0, 2.4, pal.wire);
        }
        scene.text(bus_x, t0 - 20.0, "BUS+", 1.6, TextAlign::Center, pal.accent);
        scene.text(bus_gnd_x - 4.0, b0 - 18.0, "GND", 1.6, TextAlign::Right, pal.muted);
    }

    scene
}

// ============================================================================
// 4. SVG serialization
// ============================================================================

fn escape_xml(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
    out
}

fn hex_color(c: [u8; 3]) -> String {
    format!("#{:02x}{:02x}{:02x}", c[0], c[1], c[2])
}

fn scene_to_svg(scene: &Scene) -> String {
    let mut svg = String::new();
    let _ = writeln!(
        svg,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {:.0} {:.0}\" width=\"{:.0}\" height=\"{:.0}\">",
        scene.width, scene.height, scene.width, scene.height
    );
    let _ = writeln!(
        svg,
        "  <rect x=\"0\" y=\"0\" width=\"100%\" height=\"100%\" fill=\"{}\"/>",
        hex_color(scene.bg)
    );
    for p in &scene.prims {
        match p {
            Prim::Line {
                x1,
                y1,
                x2,
                y2,
                width,
                color,
            } => {
                let _ = writeln!(
                    svg,
                    "  <line x1=\"{x1:.1}\" y1=\"{y1:.1}\" x2=\"{x2:.1}\" y2=\"{y2:.1}\" stroke=\"{}\" stroke-width=\"{width:.2}\" stroke-linecap=\"round\"/>",
                    hex_color(*color)
                );
            }
            Prim::Rect {
                x,
                y,
                w,
                h,
                fill,
                stroke,
            } => {
                let f = fill.map_or_else(|| "none".to_owned(), hex_color);
                let (sw, sc) = stroke.map_or((0.0, "none".to_owned()), |(w, c)| (w, hex_color(c)));
                let _ = writeln!(
                    svg,
                    "  <rect x=\"{x:.1}\" y=\"{y:.1}\" width=\"{w:.1}\" height=\"{h:.1}\" fill=\"{f}\" stroke=\"{sc}\" stroke-width=\"{sw:.2}\"/>"
                );
            }
            Prim::Circle {
                cx,
                cy,
                r,
                fill,
                stroke,
            } => {
                let f = fill.map_or_else(|| "none".to_owned(), hex_color);
                let (sw, sc) = stroke.map_or((0.0, "none".to_owned()), |(w, c)| (w, hex_color(c)));
                let _ = writeln!(
                    svg,
                    "  <circle cx=\"{cx:.1}\" cy=\"{cy:.1}\" r=\"{r:.1}\" fill=\"{f}\" stroke=\"{sc}\" stroke-width=\"{sw:.2}\"/>"
                );
            }
            Prim::Arc {
                cx,
                cy,
                r,
                start_rad,
                end_rad,
                width,
                color,
            } => {
                let sx = cx + r * start_rad.cos();
                let sy = cy + r * start_rad.sin();
                let ex = cx + r * end_rad.cos();
                let ey = cy + r * end_rad.sin();
                let large = i32::from((end_rad - start_rad).abs() > PI as f32);
                let sweep = i32::from(*end_rad > *start_rad);
                let _ = writeln!(
                    svg,
                    "  <path d=\"M {sx:.2} {sy:.2} A {r:.2} {r:.2} 0 {large} {sweep} {ex:.2} {ey:.2}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{width:.2}\" stroke-linecap=\"round\"/>",
                    hex_color(*color)
                );
            }
            Prim::Polygon { pts, fill, stroke } => {
                let f = fill.map_or_else(|| "none".to_owned(), hex_color);
                let (sw, sc) = stroke.map_or((0.0, "none".to_owned()), |(w, c)| (w, hex_color(c)));
                let p_str: String = pts
                    .iter()
                    .map(|(px, py)| format!("{px:.1},{py:.1}"))
                    .collect::<Vec<_>>()
                    .join(" ");
                let _ = writeln!(
                    svg,
                    "  <polygon points=\"{p_str}\" fill=\"{f}\" stroke=\"{sc}\" stroke-width=\"{sw:.2}\" stroke-linejoin=\"round\"/>"
                );
            }
            Prim::Text {
                x,
                y,
                text,
                scale,
                align,
                color,
            } => {
                let anchor = match align {
                    TextAlign::Left => "start",
                    TextAlign::Center => "middle",
                    TextAlign::Right => "end",
                };
                let font_px = 7.0 * scale;
                let baseline_y = y + 6.0 * scale;
                let _ = writeln!(
                    svg,
                    "  <text x=\"{x:.1}\" y=\"{baseline_y:.1}\" fill=\"{}\" font-family=\"monospace\" font-size=\"{font_px:.1}\" text-anchor=\"{anchor}\">{}</text>",
                    hex_color(*color),
                    escape_xml(text)
                );
            }
        }
    }
    svg.push_str("</svg>\n");
    svg
}

// ============================================================================
// 5. Anti-aliased RGB8 software rasterizer + 5×7 bitmap font
// ============================================================================

struct Canvas {
    w: usize,
    h: usize,
    buf: Vec<u8>,
}

impl Canvas {
    fn try_new(width: u32, height: u32, bg: [u8; 3]) -> LspResult<Self> {
        if width == 0 || height == 0 {
            return Err(LspError::InvalidComponentValue {
                name: "schematic_dimension",
                value: 0.0,
            });
        }
        let w = width as usize;
        let h = height as usize;
        let len = w
            .checked_mul(h)
            .and_then(|n| n.checked_mul(3))
            .ok_or(LspError::InvalidComponentValue {
                name: "schematic_buffer_len",
                value: (w as f64) * (h as f64) * 3.0,
            })?;
        let mut buf = vec![0u8; len];
        for px in buf.as_chunks_mut::<3>().0 {
            px[0] = bg[0];
            px[1] = bg[1];
            px[2] = bg[2];
        }
        Ok(Self { w, h, buf })
    }

    #[inline]
    fn blend(&mut self, x: i32, y: i32, color: [u8; 3], alpha: f32) {
        if x < 0 || y < 0 || alpha <= 0.0 {
            return;
        }
        let (xu, yu) = (x as usize, y as usize);
        if xu >= self.w || yu >= self.h {
            return;
        }
        let a = alpha.clamp(0.0, 1.0);
        let idx = (yu * self.w + xu) * 3;
        if idx + 2 >= self.buf.len() {
            return;
        }
        if a >= 1.0 {
            self.buf[idx] = color[0];
            self.buf[idx + 1] = color[1];
            self.buf[idx + 2] = color[2];
            return;
        }
        let inv = 1.0 - a;
        for c in 0..3 {
            let dst_lin = srgb_to_linear(self.buf[idx + c]);
            let src_lin = srgb_to_linear(color[c]);
            self.buf[idx + c] = linear_to_srgb(dst_lin * inv + src_lin * a);
        }
    }

    fn draw_line(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, width: f32, color: [u8; 3]) {
        let half = 0.5 * width.max(0.8);
        let pad = half + 1.5;
        let min_x = (x1.min(x2) - pad).floor() as i32;
        let max_x = (x1.max(x2) + pad).ceil() as i32;
        let min_y = (y1.min(y2) - pad).floor() as i32;
        let max_y = (y1.max(y2) + pad).ceil() as i32;
        let dx = x2 - x1;
        let dy = y2 - y1;
        let len_sq = dx * dx + dy * dy;

        for y in min_y.max(0)..=max_y.min(self.h as i32 - 1) {
            for x in min_x.max(0)..=max_x.min(self.w as i32 - 1) {
                let px = x as f32 + 0.5;
                let py = y as f32 + 0.5;
                let d = if len_sq <= 1e-6 {
                    (px - x1).hypot(py - y1)
                } else {
                    let t = (((px - x1) * dx + (py - y1) * dy) / len_sq).clamp(0.0, 1.0);
                    (px - (x1 + t * dx)).hypot(py - (y1 + t * dy))
                };
                if d <= half + 1.0 {
                    let cov = (half + 0.5 - d).clamp(0.0, 1.0);
                    self.blend(x, y, color, cov);
                }
            }
        }
    }

    fn fill_rect(&mut self, x: f32, y: f32, w: f32, h: f32, color: [u8; 3]) {
        let x0 = x.floor().max(0.0) as i32;
        let y0 = y.floor().max(0.0) as i32;
        let x1 = (x + w).ceil().min(self.w as f32) as i32;
        let y1 = (y + h).ceil().min(self.h as f32) as i32;
        for py in y0..y1 {
            for px in x0..x1 {
                self.blend(px, py, color, 1.0);
            }
        }
    }

    fn fill_rect_aa(&mut self, x: f32, y: f32, w: f32, h: f32, color: [u8; 3]) {
        if w <= 0.0 || h <= 0.0 {
            return;
        }
        let x_end = x + w;
        let y_end = y + h;
        let x0 = x.floor().max(0.0) as i32;
        let y0 = y.floor().max(0.0) as i32;
        let x1 = x_end.ceil().min(self.w as f32) as i32;
        let y1 = y_end.ceil().min(self.h as f32) as i32;
        for py in y0..y1 {
            let py_f = py as f32;
            let cov_y = (y_end.min(py_f + 1.0) - y.max(py_f)).max(0.0);
            if cov_y <= 0.0 {
                continue;
            }
            for px in x0..x1 {
                let px_f = px as f32;
                let cov_x = (x_end.min(px_f + 1.0) - x.max(px_f)).max(0.0);
                let cov = cov_x * cov_y;
                if cov > 0.0 {
                    self.blend(px, py, color, cov);
                }
            }
        }
    }

    fn fill_polygon(&mut self, pts: &[(f32, f32)], color: [u8; 3]) {
        if pts.len() < 3 {
            return;
        }
        let mut min_x = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for &(px, py) in pts {
            min_x = min_x.min(px);
            max_x = max_x.max(px);
            min_y = min_y.min(py);
            max_y = max_y.max(py);
        }
        let x0 = min_x.floor().max(0.0) as i32;
        let x1 = max_x.ceil().min(self.w as f32) as i32;
        let y0 = min_y.floor().max(0.0) as i32;
        let y1 = max_y.ceil().min(self.h as f32) as i32;
        if x0 >= x1 || y0 >= y1 {
            return;
        }

        // Even-odd scanline fill with 4×4 sub-pixel coverage for smooth edges.
        const SUB: usize = 4;
        let inv_sub = 1.0 / (SUB as f32);
        let weight = 1.0 / ((SUB * SUB) as f32);
        let width_px = (x1 - x0) as usize;
        let mut cov_row = vec![0.0_f32; width_px];
        let mut xs = Vec::with_capacity(pts.len());

        for py in y0..y1 {
            cov_row.fill(0.0);
            for sy in 0..SUB {
                let scan_y = py as f32 + (sy as f32 + 0.5) * inv_sub;
                xs.clear();
                for i in 0..pts.len() {
                    let (ax, ay) = pts[i];
                    let (bx, by) = pts[(i + 1) % pts.len()];
                    if (ay <= scan_y && by > scan_y) || (by <= scan_y && ay > scan_y) {
                        let t = (scan_y - ay) / (by - ay);
                        xs.push(ax + t * (bx - ax));
                    }
                }
                xs.sort_by(f32::total_cmp);
                for &[lx, rx] in xs.as_chunks::<2>().0 {
                    if rx <= lx {
                        continue;
                    }
                    let px_start = lx.floor().max(x0 as f32) as i32;
                    let px_end = rx.ceil().min(x1 as f32) as i32;
                    for px in px_start..px_end {
                        let sx_hits = (0..SUB)
                            .filter(|&sx| {
                                let cx = px as f32 + (sx as f32 + 0.5) * inv_sub;
                                cx >= lx && cx < rx
                            })
                            .count();
                        if sx_hits > 0 {
                            cov_row[(px - x0) as usize] += sx_hits as f32 * weight;
                        }
                    }
                }
            }
            for (dx, &cov) in cov_row.iter().enumerate() {
                if cov > 0.0 {
                    self.blend(x0 + dx as i32, py, color, cov);
                }
            }
        }
    }

    fn draw_circle(
        &mut self,
        cx: f32,
        cy: f32,
        r: f32,
        fill: Option<[u8; 3]>,
        stroke: Option<(f32, [u8; 3])>,
    ) {
        let sw = stroke.map_or(0.0, |(w, _)| 0.5 * w.max(0.8));
        let pad = r + sw + 1.5;
        let min_x = (cx - pad).floor().max(0.0) as i32;
        let max_x = (cx + pad).ceil().min(self.w as f32 - 1.0) as i32;
        let min_y = (cy - pad).floor().max(0.0) as i32;
        let max_y = (cy + pad).ceil().min(self.h as f32 - 1.0) as i32;

        for y in min_y..=max_y {
            for x in min_x..=max_x {
                let d = (x as f32 + 0.5 - cx).hypot(y as f32 + 0.5 - cy);
                if let Some(fc) = fill
                    && d <= r + 0.5
                {
                    let cov = (r + 0.5 - d).clamp(0.0, 1.0);
                    self.blend(x, y, fc, cov);
                }
                if let Some((_, sc)) = stroke {
                    let ring_d = (d - r).abs();
                    if ring_d <= sw + 0.5 {
                        let cov = (sw + 0.5 - ring_d).clamp(0.0, 1.0);
                        self.blend(x, y, sc, cov);
                    }
                }
            }
        }
    }

    fn draw_arc(
        &mut self,
        center: (f32, f32),
        r: f32,
        angles: (f32, f32),
        width: f32,
        color: [u8; 3],
    ) {
        let (cx, cy) = center;
        let (start_rad, end_rad) = angles;
        let segs = 20usize;
        let step = (end_rad - start_rad) / segs as f32;
        for i in 0..segs {
            let a0 = start_rad + step * i as f32;
            let a1 = a0 + step;
            self.draw_line(
                cx + r * a0.cos(),
                cy + r * a0.sin(),
                cx + r * a1.cos(),
                cy + r * a1.sin(),
                width,
                color,
            );
        }
    }

    fn draw_text(
        &mut self,
        x: f32,
        y: f32,
        text: &str,
        scale: f32,
        align: TextAlign,
        color: [u8; 3],
    ) {
        let s = scale.max(0.2);
        let char_w = 6.0 * s;
        let total_w = text.chars().count() as f32 * char_w;
        let mut cur_x = match align {
            TextAlign::Left => x,
            TextAlign::Center => x - 0.5 * total_w,
            TextAlign::Right => x - total_w,
        };
        for ch in text.chars() {
            let rows = glyph_5x7(ch);
            for (r, &bits) in rows.iter().enumerate() {
                for c in 0..5 {
                    if (bits & (1 << (4 - c))) != 0 {
                        self.fill_rect_aa(
                            cur_x + c as f32 * s,
                            y + r as f32 * s,
                            s,
                            s,
                            color,
                        );
                    }
                }
            }
            cur_x += char_w;
        }
    }
}

#[inline]
fn srgb_to_linear(v: u8) -> f32 {
    let s = (v as f32) / 255.0;
    if s <= 0.04045 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn linear_to_srgb(lin: f32) -> u8 {
    let c = lin.clamp(0.0, 1.0);
    let s = if c <= 0.003_130_8 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0).round().clamp(0.0, 255.0) as u8
}

fn scene_to_rgb(scene: &Scene, width: u32, height: u32) -> LspResult<Vec<u8>> {
    let mut canvas = Canvas::try_new(width, height, scene.bg)?;
    let sx = (width as f32 - 8.0) / scene.width.max(1.0);
    let sy = (height as f32 - 8.0) / scene.height.max(1.0);
    let s = sx.min(sy).max(0.05);
    let ox = 0.5 * (width as f32 - scene.width * s);
    let oy = 0.5 * (height as f32 - scene.height * s);

    for p in &scene.prims {
        match p {
            Prim::Line {
                x1,
                y1,
                x2,
                y2,
                width,
                color,
            } => canvas.draw_line(
                ox + x1 * s,
                oy + y1 * s,
                ox + x2 * s,
                oy + y2 * s,
                width * s,
                *color,
            ),
            Prim::Rect {
                x,
                y,
                w,
                h,
                fill,
                stroke,
            } => {
                let rx = ox + x * s;
                let ry = oy + y * s;
                let rw = w * s;
                let rh = h * s;
                if let Some(fc) = fill {
                    canvas.fill_rect(rx, ry, rw, rh, *fc);
                }
                if let Some((sw, sc)) = stroke {
                    let lw = sw * s;
                    canvas.draw_line(rx, ry, rx + rw, ry, lw, *sc);
                    canvas.draw_line(rx + rw, ry, rx + rw, ry + rh, lw, *sc);
                    canvas.draw_line(rx + rw, ry + rh, rx, ry + rh, lw, *sc);
                    canvas.draw_line(rx, ry + rh, rx, ry, lw, *sc);
                }
            }
            Prim::Circle {
                cx,
                cy,
                r,
                fill,
                stroke,
            } => canvas.draw_circle(
                ox + cx * s,
                oy + cy * s,
                r * s,
                *fill,
                stroke.map(|(w, c)| (w * s, c)),
            ),
            Prim::Arc {
                cx,
                cy,
                r,
                start_rad,
                end_rad,
                width,
                color,
            } => canvas.draw_arc(
                (ox + cx * s, oy + cy * s),
                r * s,
                (*start_rad, *end_rad),
                width * s,
                *color,
            ),
            Prim::Polygon { pts, fill, stroke } => {
                if let Some(fc) = fill
                    && pts.len() >= 3
                {
                    let mapped: Vec<(f32, f32)> =
                        pts.iter().map(|&(px, py)| (ox + px * s, oy + py * s)).collect();
                    canvas.fill_polygon(&mapped, *fc);
                }
                if let Some((sw, sc)) = stroke
                    && pts.len() >= 2
                {
                    let lw = sw * s;
                    for i in 0..pts.len() {
                        let (x1, y1) = pts[i];
                        let (x2, y2) = pts[(i + 1) % pts.len()];
                        canvas.draw_line(
                            ox + x1 * s,
                            oy + y1 * s,
                            ox + x2 * s,
                            oy + y2 * s,
                            lw,
                            *sc,
                        );
                    }
                }
            }
            Prim::Text {
                x,
                y,
                text,
                scale,
                align,
                color,
            } => canvas.draw_text(ox + x * s, oy + y * s, text, scale * s, *align, *color),
        }
    }

    Ok(canvas.buf)
}

/// Compact 5×7 bitmap font for ASCII as well as `Ω`, `µ`, `°`, `±`, `−` and German umlauts.
fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch {
        ' ' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
        '!' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04],
        '%' => [0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03],
        '&' => [0x0C, 0x12, 0x14, 0x08, 0x15, 0x12, 0x0D],
        '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        '*' => [0x00, 0x04, 0x15, 0x0E, 0x15, 0x04, 0x00],
        '+' => [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00],
        ',' => [0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x08],
        '-' | '−' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        '/' => [0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10],
        ':' => [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00],
        ';' => [0x00, 0x04, 0x04, 0x00, 0x04, 0x04, 0x08],
        '<' => [0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02],
        '=' => [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00],
        '>' => [0x08, 0x04, 0x02, 0x01, 0x02, 0x04, 0x08],
        '[' => [0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E],
        ']' => [0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E],
        '_' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F],
        '|' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        '~' => [0x00, 0x00, 0x08, 0x15, 0x02, 0x00, 0x00],
        '°' => [0x0C, 0x12, 0x12, 0x0C, 0x00, 0x00, 0x00],
        '±' => [0x04, 0x04, 0x1F, 0x04, 0x04, 0x00, 0x1F],
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F],
        '3' => [0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        'a' => [0x00, 0x00, 0x0E, 0x01, 0x0F, 0x11, 0x0F],
        'b' => [0x10, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x1E],
        'c' => [0x00, 0x00, 0x0E, 0x10, 0x10, 0x11, 0x0E],
        'd' => [0x01, 0x01, 0x0F, 0x11, 0x11, 0x11, 0x0F],
        'e' => [0x00, 0x00, 0x0E, 0x11, 0x1F, 0x10, 0x0E],
        'f' => [0x06, 0x09, 0x08, 0x1C, 0x08, 0x08, 0x08],
        'g' => [0x00, 0x0F, 0x11, 0x0F, 0x01, 0x11, 0x0E],
        'h' => [0x10, 0x10, 0x16, 0x19, 0x11, 0x11, 0x11],
        'i' => [0x04, 0x00, 0x0C, 0x04, 0x04, 0x04, 0x0E],
        'j' => [0x02, 0x00, 0x06, 0x02, 0x02, 0x12, 0x0C],
        'k' => [0x10, 0x10, 0x12, 0x14, 0x18, 0x14, 0x12],
        'l' => [0x0C, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'm' => [0x00, 0x00, 0x1A, 0x15, 0x15, 0x15, 0x15],
        'n' => [0x00, 0x00, 0x16, 0x19, 0x11, 0x11, 0x11],
        'o' => [0x00, 0x00, 0x0E, 0x11, 0x11, 0x11, 0x0E],
        'p' => [0x00, 0x00, 0x1E, 0x11, 0x1E, 0x10, 0x10],
        'q' => [0x00, 0x00, 0x0F, 0x11, 0x0F, 0x01, 0x01],
        'r' => [0x00, 0x00, 0x16, 0x19, 0x10, 0x10, 0x10],
        's' => [0x00, 0x00, 0x0F, 0x10, 0x0E, 0x01, 0x1E],
        't' => [0x08, 0x08, 0x1C, 0x08, 0x08, 0x09, 0x06],
        'u' => [0x00, 0x00, 0x11, 0x11, 0x11, 0x13, 0x0D],
        'v' => [0x00, 0x00, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'w' => [0x00, 0x00, 0x11, 0x11, 0x15, 0x15, 0x0A],
        'x' => [0x00, 0x00, 0x11, 0x0A, 0x04, 0x0A, 0x11],
        'y' => [0x00, 0x00, 0x11, 0x11, 0x0F, 0x01, 0x0E],
        'z' => [0x00, 0x00, 0x1F, 0x02, 0x04, 0x08, 0x1F],
        'Ω' | '\u{2126}' => [0x0E, 0x11, 0x11, 0x11, 0x0A, 0x0A, 0x1B],
        'µ' | 'μ' => [0x00, 0x00, 0x11, 0x11, 0x11, 0x1E, 0x10],
        'ä' => [0x0A, 0x00, 0x0E, 0x01, 0x0F, 0x11, 0x0F],
        'ö' => [0x0A, 0x00, 0x0E, 0x11, 0x11, 0x11, 0x0E],
        'ü' => [0x0A, 0x00, 0x11, 0x11, 0x11, 0x13, 0x0D],
        'Ä' => [0x0A, 0x0E, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'Ö' => [0x0A, 0x0E, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'Ü' => [0x0A, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'ß' => [0x0C, 0x12, 0x14, 0x12, 0x11, 0x12, 0x1C],
        _ => [0x0E, 0x11, 0x02, 0x04, 0x04, 0x00, 0x04],
    }
}

// ============================================================================
// 6. Public entry points for LcFilter & MultiWayCrossover
// ============================================================================

/// Renders an [`LcFilter`] as a standalone vector SVG schematic.
///
/// # Arguments
///
/// * `filter` – the filter whose topology, terminations and component values are drawn.
/// * `dark_theme` – `true` for light strokes on a dark background, `false` for the light theme.
///
/// # Returns
///
/// A complete SVG document (starting with `<svg`) as a `String`.
///
/// # Examples
///
/// ```
/// # use filter_design_lsp::*;
/// # use filter_design_lsp::lc::schematic::*;
/// # let lp = LcFilter::design(
/// #     FilterFamily::Butterworth, 3, FilterBand::Lowpass { cutoff_hz: 2_000.0 },
/// #     TerminationSpec::VoltageSource { load_ohm: 8.0 }, LcTopology::TSeriesFirst)?;
/// let svg = lc_to_svg_schematic(&lp, true);
/// assert!(svg.starts_with("<svg"));
/// assert!(svg.trim_end().ends_with("</svg>"));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn lc_to_svg_schematic(filter: &LcFilter, dark_theme: bool) -> String {
    scene_to_svg(&build_lc_scene(filter, dark_theme))
}

/// Renders an [`LcFilter`] as an anti-aliased RGB8 image (`width * height * 3` bytes), suitable
/// for `cartesius`.
///
/// # Arguments
///
/// * `filter` – the filter whose topology, terminations and component values are drawn.
/// * `width`, `height` – image size in pixels.
/// * `dark_theme` – `true` for light strokes on a dark background, `false` for the light theme.
///
/// # Returns
///
/// Tightly packed row-major RGB8 pixel data of length `width * height * 3`.
///
/// # Errors
///
/// Returns an [`LspError`] if `width` or `height` is zero or the pixel buffer size would overflow.
///
/// # Examples
///
/// ```
/// # use filter_design_lsp::*;
/// # use filter_design_lsp::lc::schematic::*;
/// # let lp = LcFilter::design(
/// #     FilterFamily::Butterworth, 3, FilterBand::Lowpass { cutoff_hz: 2_000.0 },
/// #     TerminationSpec::VoltageSource { load_ohm: 8.0 }, LcTopology::TSeriesFirst)?;
/// let rgb = lc_render_schematic_rgb(&lp, 320, 120, false)?;
/// assert_eq!(rgb.len(), 320 * 120 * 3);
/// assert!(lc_render_schematic_rgb(&lp, 0, 120, false).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn lc_render_schematic_rgb(
    filter: &LcFilter,
    width: u32,
    height: u32,
    dark_theme: bool,
) -> LspResult<Vec<u8>> {
    scene_to_rgb(&build_lc_scene(filter, dark_theme), width, height)
}

/// Renders a [`MultiWayCrossover`] as a standalone vector SVG schematic.
///
/// # Arguments
///
/// * `xo` – the crossover whose ways (filters, polarities) and amplifier source are drawn.
/// * `dark_theme` – `true` for light strokes on a dark background, `false` for the light theme.
///
/// # Returns
///
/// A complete SVG document (starting with `<svg`) as a `String`.
///
/// # Examples
///
/// ```
/// # use filter_design_lsp::*;
/// # use filter_design_lsp::lc::schematic::*;
/// # let mk = |band| LcFilter::design(FilterFamily::Butterworth, 2, band,
/// #     TerminationSpec::DoublyTerminated { source_ohm: 8.0, load_ohm: 8.0 }, LcTopology::TSeriesFirst);
/// # let lp = mk(FilterBand::Lowpass { cutoff_hz: 2_000.0 })?;
/// # let hp = mk(FilterBand::Highpass { cutoff_hz: 2_000.0 })?;
/// # let xo = MultiWayCrossover::new(2.83, 0.05, vec![CrossoverWay::normal("Woofer", lp), CrossoverWay::normal("Tweeter", hp)])?;
/// let svg = crossover_to_svg_schematic(&xo, false);
/// assert!(svg.starts_with("<svg"));
/// assert!(svg.trim_end().ends_with("</svg>"));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn crossover_to_svg_schematic(xo: &MultiWayCrossover, dark_theme: bool) -> String {
    scene_to_svg(&build_crossover_scene(xo, dark_theme))
}

/// Renders a [`MultiWayCrossover`] as an anti-aliased RGB8 image (`width * height * 3` bytes),
/// suitable for `cartesius`.
///
/// # Arguments
///
/// * `xo` – the crossover whose ways (filters, polarities) and amplifier source are drawn.
/// * `width`, `height` – image size in pixels.
/// * `dark_theme` – `true` for light strokes on a dark background, `false` for the light theme.
///
/// # Returns
///
/// Tightly packed row-major RGB8 pixel data of length `width * height * 3`.
///
/// # Errors
///
/// Returns an [`LspError`] if `width` or `height` is zero or the pixel buffer size would overflow.
///
/// # Examples
///
/// ```
/// # use filter_design_lsp::*;
/// # use filter_design_lsp::lc::schematic::*;
/// # let mk = |band| LcFilter::design(FilterFamily::Butterworth, 2, band,
/// #     TerminationSpec::DoublyTerminated { source_ohm: 8.0, load_ohm: 8.0 }, LcTopology::TSeriesFirst);
/// # let lp = mk(FilterBand::Lowpass { cutoff_hz: 2_000.0 })?;
/// # let hp = mk(FilterBand::Highpass { cutoff_hz: 2_000.0 })?;
/// # let xo = MultiWayCrossover::new(2.83, 0.05, vec![CrossoverWay::normal("Woofer", lp), CrossoverWay::normal("Tweeter", hp)])?;
/// let rgb = crossover_render_schematic_rgb(&xo, 400, 240, true)?;
/// assert_eq!(rgb.len(), 400 * 240 * 3);
/// assert!(crossover_render_schematic_rgb(&xo, 400, 0, true).is_err());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn crossover_render_schematic_rgb(
    xo: &MultiWayCrossover,
    width: u32,
    height: u32,
    dark_theme: bool,
) -> LspResult<Vec<u8>> {
    scene_to_rgb(&build_crossover_scene(xo, dark_theme), width, height)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lc::{DriverResonance, LcTopology, TerminationSpec};
    use crate::prototypes::FilterFamily;
    use crate::sim::{CrossoverWay, MidrangeBandpassKind, Polarity, design_midrange_bandpass_lc};
    use crate::transform::FilterBand;

    #[test]
    fn post_transform_labels_match_physical_component_types() {
        let term = TerminationSpec::VoltageSource { load_ohm: 8.0 };

        let lp = LcFilter::design(
            FilterFamily::Butterworth,
            3,
            FilterBand::Lowpass { cutoff_hz: 1_000.0 },
            term,
            LcTopology::TSeriesFirst,
        )
        .unwrap();
        assert_eq!(lp.component_labels(), vec!["S1_L", "S2_C", "S3_L"]);

        let hp = LcFilter::design(
            FilterFamily::Butterworth,
            3,
            FilterBand::Highpass { cutoff_hz: 1_000.0 },
            term,
            LcTopology::TSeriesFirst,
        )
        .unwrap();
        assert_eq!(hp.component_labels(), vec!["S1_C", "S2_L", "S3_C"]);

        let bp = LcFilter::design(
            FilterFamily::Butterworth,
            2,
            FilterBand::Bandpass {
                low_hz: 400.0,
                high_hz: 2_000.0,
            },
            term,
            LcTopology::TSeriesFirst,
        )
        .unwrap();
        let bp_labels = bp.component_labels();
        assert_eq!(bp_labels, vec!["S1_L", "S1_C", "S2_C", "S2_L"]);

        // Every label matches its actual component type.
        for filter in [&lp, &hp, &bp] {
            for st in &filter.stages {
                st.branch.for_each_component(&mut |c| match c {
                    PassiveComponent::Inductor(l) => assert!(l.label.ends_with('L')),
                    PassiveComponent::Capacitor(cap) => assert!(cap.label.ends_with('C')),
                    PassiveComponent::Resistor { .. } => {}
                });
            }
        }
    }

    #[test]
    fn lc_and_crossover_schematics_contain_all_labels_and_valid_outputs() {
        let mut cauer = LcFilter::design(
            FilterFamily::Elliptic {
                ripple_db: 1.0,
                stopband_atten_db: 40.0,
            },
            3,
            FilterBand::Lowpass { cutoff_hz: 1_000.0 },
            TerminationSpec::DoublyTerminated {
                source_ohm: 50.0,
                load_ohm: 50.0,
            },
            LcTopology::PiShuntFirst,
        )
        .unwrap()
        .with_inductor_losses(0.25, Some(45.0))
        .unwrap();
        cauer.append_lpad(3.0, 50.0).unwrap();
        cauer.append_zobel(50.0, 1e-6).unwrap();

        let ascii = cauer.to_ascii_schematic();
        let svg = cauer.to_svg_schematic(true);
        for lbl in cauer.component_labels() {
            assert!(ascii.contains(&lbl), "ASCII fehlt Label {lbl}");
            assert!(svg.contains(&lbl[..lbl.len().min(10)]), "SVG fehlt Label {lbl}");
        }
        assert!(svg.starts_with("<svg ") && svg.trim_end().ends_with("</svg>"));
        assert!(ascii.contains("R_DC="));
        assert!(ascii.contains("Q_L=45"));

        // RGB8 rendering + error check for zero dimensions.
        let rgb = cauer.render_schematic_rgb(640, 400, true).unwrap();
        assert_eq!(rgb.len(), 640 * 400 * 3);
        let bg = Palette::from_dark(true).bg;
        let fg_pixels = rgb
            .as_chunks::<3>()
            .0
            .iter()
            .filter(|px| px[0] != bg[0] || px[1] != bg[1] || px[2] != bg[2])
            .count();
        assert!(fg_pixels > 1_000, "zu wenige gezeichnete Pixel: {fg_pixels}");
        assert!(matches!(
            cauer.render_schematic_rgb(0, 400, true),
            Err(LspError::InvalidComponentValue { .. })
        ));

        // A smaller thumbnail render exercises fractional text scaling (< 1.0).
        let thumb = cauer.render_schematic_rgb(320, 180, true).unwrap();
        assert_eq!(thumb.len(), 320 * 180 * 3);
        let thumb_fg = thumb
            .as_chunks::<3>()
            .0
            .iter()
            .filter(|px| px[0] != bg[0] || px[1] != bg[1] || px[2] != bg[2])
            .count();
        assert!(thumb_fg > 100);

        // 3-way crossover including a reverse-polarity midrange (LR2).
        let term = TerminationSpec::VoltageSource { load_ohm: 8.0 };
        let drv = SpeakerDriverLoad::new(
            6.2,
            1.2e-3,
            Some(DriverResonance::from_thiele_small(6.2, 38.0, 4.2, 0.38).unwrap()),
        )
        .unwrap();
        let wf = LcFilter::design(
            FilterFamily::LinkwitzRiley,
            2,
            FilterBand::Lowpass { cutoff_hz: 450.0 },
            term,
            LcTopology::TSeriesFirst,
        )
        .unwrap()
        .with_load(LoadModel::SpeakerDriver(drv));
        let mid = design_midrange_bandpass_lc(
            FilterFamily::LinkwitzRiley,
            2,
            450.0,
            3_500.0,
            8.0,
            MidrangeBandpassKind::CascadedHighLow,
        )
        .unwrap();
        let tw = LcFilter::design(
            FilterFamily::LinkwitzRiley,
            2,
            FilterBand::Highpass { cutoff_hz: 3_500.0 },
            term,
            LcTopology::TSeriesFirst,
        )
        .unwrap();

        let xo = MultiWayCrossover::three_way(
            20.0,
            0.08,
            CrossoverWay::normal("Woofer", wf),
            CrossoverWay::new("Midrange", mid, Polarity::Inverted),
            CrossoverWay::normal("Tweeter", tw),
        )
        .unwrap();
        let xo_ascii = xo.to_ascii_schematic();
        assert!(xo_ascii.contains("VERPOLT"));
        assert!(xo_ascii.contains("38.0 Hz"));
        let xo_svg = xo.to_svg_schematic(false);
        assert!(xo_svg.contains("VERPOLT") && xo_svg.contains("<polygon "));
        let xo_rgb = xo.render_schematic_rgb(960, 600, false).unwrap();
        assert_eq!(xo_rgb.len(), 960 * 600 * 3);

        // 2-way crossover & UTF-8/Cauer label uniqueness in short_label.
        let xo_2way = MultiWayCrossover::new(
            15.0,
            0.05,
            vec![
                CrossoverWay::normal("Woofer", xo.ways[0].filter.clone()),
                CrossoverWay::inverted("Tweeter", xo.ways[2].filter.clone()),
            ],
        )
        .unwrap();
        let svg_2way = xo_2way.to_svg_schematic(true);
        assert!(svg_2way.contains("2-Wege-Frequenzweiche"));
        assert!(svg_2way.contains("R_amp"));
        assert_eq!(short_label("HP_S2_Trap1_L"), "HP_S2_Trap1_L");
        assert_ne!(
            short_label("Mitteltöner_Stufe2_Trap1_L"),
            short_label("Mitteltöner_Stufe2_Trap2_C")
        );
    }

    #[test]
    fn polygon_fill_renders_interior_pixels_and_blends_in_linear_light() {
        let mut scene = Scene::new(100.0, 100.0, [0, 0, 0]);
        scene.polygon(
            vec![(20.0, 50.0), (50.0, 20.0), (80.0, 50.0), (50.0, 80.0)],
            Some([255, 0, 0]),
            None,
        );
        let rgb = scene_to_rgb(&scene, 100, 100).unwrap();
        let center_idx = (50 * 100 + 50) * 3;
        assert_eq!(&rgb[center_idx..center_idx + 3], &[255, 0, 0]);
        assert_eq!(&rgb[0..3], &[0, 0, 0]);

        let mut canvas = Canvas::try_new(4, 4, [0, 0, 0]).unwrap();
        canvas.blend(1, 1, [255, 255, 255], 0.5);
        // Linear 0.5 -> sRGB ~ 188 (clearly brighter than the sRGB midpoint 128).
        let blended = canvas.buf[(4 + 1) * 3];
        assert!((185..=190).contains(&blended), "unexpected sRGB blend: {blended}");
    }
}
