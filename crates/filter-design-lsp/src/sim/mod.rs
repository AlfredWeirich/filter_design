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
pub use filter_design::log_freq_grid;
pub use transient::{
    BranchTransientResult, CrossoverTransientResult, TransientConfig, log_chirp,
    simulate_branch_transient, sine_burst, sine_wave,
};
