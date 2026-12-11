//! What a machine run costs.

use crate::reduction::BetaSteps;

/// Costs of a reduction performed by the machine.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct MachineMetrics {
    /// The number of beta-steps: times an abstraction received an argument.
    /// Because arguments are shared, each counts once however often the
    /// argument is used.
    pub beta_steps: u64,
    /// The number of instructions executed while evaluating: the machine's
    /// own unit of work, useful for comparing workloads on equal terms.
    pub instructions: u64,
    /// The number of suspended computations created for arguments.
    pub thunks_created: u64,
    /// The number of suspended computations that were actually needed and
    /// evaluated.
    pub thunks_forced: u64,
    /// The number of garbage collections.
    pub collections: u64,
    /// The largest number of heap objects that survived a collection.
    pub peak_live_objects: usize,
    /// The largest number of heap objects allocated at any one time.
    pub peak_heap_objects: usize,
}

impl BetaSteps for MachineMetrics {
    fn beta_steps(&self) -> u64 {
        self.beta_steps
    }
}
