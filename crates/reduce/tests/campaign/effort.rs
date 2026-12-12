//! What a case of a campaign costs, counted in operations, and the budget
//! it must stay within.
//!
//! Every engine is given fuel, and a stepper stops when the store has grown
//! by [`GROWTH`](super::judge::GROWTH) nodes, so the beta-steps of a case
//! are bounded by construction. Two things are not: the machine reads its
//! normal form back, and decodes a snapshot, without fuel and without a
//! limit on the nodes it builds. A case therefore counts what it spent and
//! fails when that is more than its budget: a round of so many cases has a
//! size that can be stated in advance, and a term that costs more than its
//! budget is reported rather than waited for.

use lambda_reduce::MachineMetrics;

/// What a case spent.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct Effort {
    /// Beta-steps of every engine, the specification's included.
    pub beta_steps: u64,
    /// Instructions of every machine run.
    pub instructions: u64,
    /// Nodes added to the store: by steps, by reading normal forms back
    /// and by snapshots.
    pub nodes: u64,
    /// Decoding tasks of snapshots, as each snapshot counts its effort.
    pub decoding: u64,
}

impl Effort {
    /// Counts a run of the machine.
    pub fn machine(&mut self, metrics: &MachineMetrics) {
        self.beta_steps += metrics.beta_steps;
        self.instructions += metrics.instructions;
    }

    /// Whether every count is within `budget`.
    pub const fn is_within(self, budget: Self) -> bool {
        self.beta_steps <= budget.beta_steps
            && self.instructions <= budget.instructions
            && self.nodes <= budget.nodes
            && self.decoding <= budget.decoding
    }

    /// Fails if `self` is beyond `budget`.
    pub fn check(self, budget: Self) -> Result<Self, String> {
        if self.is_within(budget) {
            Ok(self)
        } else {
            Err(format!("the case costs {self:?}, beyond its budget of {budget:?}"))
        }
    }
}
