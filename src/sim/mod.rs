//! AC- und transiente Netzwerk-Simulation realer passiver LC-Filter und paralleler
//! Mehrwege-/3-Wege-Lautsprecher-Frequenzweichen.

pub mod ac_branch;
pub mod crossover;
pub mod transient;

pub use ac_branch::{
    BranchAcSnapshot, ComponentAcState, ComponentKind, StageAcState, simulate_branch_sweep,
    solve_branch_at_bus_hz, solve_branch_from_source_hz,
};
pub use crossover::{
    CrossoverAcSnapshot, CrossoverSweepResult, CrossoverWay, MidrangeBandpassKind,
    MultiWayCrossover, Polarity, design_midrange_bandpass_lc,
};
pub use transient::{
    BranchTransientResult, CrossoverTransientResult, TransientConfig, log_chirp,
    simulate_branch_transient, sine_burst, sine_wave,
};

use crate::error::{FilterError, FilterResult};

/// Erzeugt ein logarithmisch äquidistantes Frequenzraster `[f_start_hz ..= f_end_hz]`
/// mit genau `num_points` ($\ge 2$) Stützstellen.
pub fn log_freq_grid(f_start_hz: f64, f_end_hz: f64, num_points: usize) -> FilterResult<Vec<f64>> {
    if !f_start_hz.is_finite() || !f_end_hz.is_finite() || f_start_hz <= 0.0 || f_start_hz >= f_end_hz
    {
        return Err(FilterError::InvalidBandEdges {
            low_hz: f_start_hz,
            high_hz: f_end_hz,
        });
    }
    if num_points < 2 {
        return Err(FilterError::SignalTooShort {
            len: num_points,
            min_len: 2,
        });
    }

    let ratio = f_end_hz / f_start_hz;
    let denom = (num_points - 1) as f64;
    let mut grid = Vec::with_capacity(num_points);
    for i in 0..num_points {
        if i == 0 {
            grid.push(f_start_hz);
        } else if i + 1 == num_points {
            grid.push(f_end_hz);
        } else {
            grid.push(f_start_hz * ratio.powf((i as f64) / denom));
        }
    }
    Ok(grid)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    #[test]
    fn log_freq_grid_preserves_endpoints_and_monotonicity() {
        let grid = log_freq_grid(20.0, 20_000.0, 101).unwrap();
        assert_eq!(grid.len(), 101);
        assert_abs_diff_eq!(grid[0], 20.0, epsilon = 1e-12);
        assert_abs_diff_eq!(grid[100], 20_000.0, epsilon = 1e-12);
        for w in grid.windows(2) {
            assert!(w[1] > w[0]);
        }
    }
}
