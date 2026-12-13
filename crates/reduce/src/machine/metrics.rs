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
    /// The number of steps of reading back: every binder entered, neutral
    /// term taken apart, node of the normal form built and argument's
    /// normal form started, stored or reused, and every node built to move
    /// a normal form read before to a depth it had not been moved to. Each
    /// adds at most one node to the store, so a run adds no more nodes
    /// than it counts steps of reading back.
    pub read_back_steps: u64,
    /// The number of suspended computations created for arguments.
    pub thunks_created: u64,
    /// The number of suspended computations that were actually needed and
    /// evaluated.
    pub thunks_forced: u64,
    /// The number of garbage collections.
    pub collections: u64,
    /// The largest number of heap objects that survived one collection of
    /// the whole heap: the most that was found reachable, at the moments
    /// the machine looked, which means live data whether or not the policy
    /// collects the young objects alone. A collection of those does not
    /// count, since it leaves the old objects as they are, reachable or
    /// not; the first collection is of the whole heap. Zero if no
    /// collection ran, whatever the run allocated.
    pub peak_survivors: usize,
    /// The largest number of heap objects allocated at any one time,
    /// reachable or not.
    pub peak_heap_objects: usize,
}

impl BetaSteps for MachineMetrics {
    fn beta_steps(&self) -> u64 {
        self.beta_steps
    }
}
