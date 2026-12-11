//! What every engine reports about a run.

use std::fmt::Debug;

use lambda_term::{TermId, TermStore};

use crate::fuel::Fuel;

/// How a run ended.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Outcome {
    /// No step of the engine's strategy applies any more. For a strategy that
    /// reduces everywhere, the term is in beta-normal form.
    Finished,
    /// The fuel ran out first.
    OutOfFuel,
}

/// The result of a run.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Reduction<Metrics> {
    /// The term the run arrived at. When the run finished this is its result;
    /// otherwise it is the term as it stood when the fuel ran out.
    pub term: TermId,
    /// How the run ended.
    pub outcome: Outcome,
    /// What the run cost.
    pub metrics: Metrics,
}

impl<Metrics> Reduction<Metrics> {
    /// The result, if the run finished.
    #[must_use]
    pub fn finished(&self) -> Option<TermId> {
        match self.outcome {
            Outcome::Finished => Some(self.term),
            Outcome::OutOfFuel => None,
        }
    }
}

/// Metrics that count beta-steps, the one cost every engine can report.
pub trait BetaSteps {
    /// The number of beta-steps performed.
    fn beta_steps(&self) -> u64;
}

/// An engine that reduces terms held in a store.
pub trait Reducer {
    /// What a run of this engine measures.
    type Metrics: BetaSteps + Clone + Debug;

    /// Reduces `term` until the engine's strategy has nothing left to do or
    /// the fuel runs out.
    fn reduce(
        &mut self,
        store: &mut TermStore,
        term: TermId,
        fuel: Fuel,
    ) -> Reduction<Self::Metrics>;
}
