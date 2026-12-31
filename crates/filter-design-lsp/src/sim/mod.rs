//! AC- und transiente Netzwerk-Simulation realer passiver LC-Filter und paralleler
//! Mehrwege-/3-Wege-Lautsprecher-Frequenzweichen.

pub mod ac_branch;
pub mod crossover;
pub mod monte_carlo;
pub mod transient;

pub use ac_branch::{
    BranchAcSnapshot, ComponentAcState, ComponentKind, StageAcState, simulate_branch_sweep,
    solve_branch_at_bus_hz, solve_branch_from_source_hz,
};
pub use crossover::{
    CrossoverAcSnapshot, CrossoverPairAlignment, CrossoverSweepResult, CrossoverWay,
    DriverAcoustics, DriverResponse, MidrangeBandpassKind, MultiWayCrossover, Polarity,
    SPEED_OF_SOUND_MPS, SPL_REF_VOLTAGE_RMS, design_midrange_bandpass_lc,
};
pub use filter_design::log_freq_grid;
pub use monte_carlo::{
    BandEnvelope, ComponentSensitivity, MonteCarloConfig, MonteCarloResult, ScalarStats,
    ToleranceDistribution, ToleranceSpec, run_monte_carlo,
};
pub use transient::{
    BranchTransientResult, CrossoverTransientResult, TransientConfig, log_chirp,
    simulate_branch_transient, sine_burst, sine_wave,
};
