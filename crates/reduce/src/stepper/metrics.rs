//! What a stepper run costs.

use crate::reduction::BetaSteps;

/// Costs of a reduction performed step by step.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct StepperMetrics {
    /// The number of redexes contracted.
    pub beta_steps: u64,
    /// The number of variable occurrences replaced by an argument, summed
    /// over all steps: beta-steps weighted by how often each one copied its
    /// argument. Saturates at `u64::MAX`.
    pub substitutions: u64,
    /// The number of new nodes the run added to the store: the amount of
    /// term structure that had to be built.
    pub nodes_created: u64,
}

impl BetaSteps for StepperMetrics {
    fn beta_steps(&self) -> u64 {
        self.beta_steps
    }
}
