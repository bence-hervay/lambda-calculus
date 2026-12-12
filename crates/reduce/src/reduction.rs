//! What every engine reports about a run.

use std::fmt::{self, Debug};

use lambda_term::{TermId, TermStore};

use crate::error::Error;
use crate::fuel::Fuel;

/// How a run ended.
///
/// `Paused` is what a run that stopped at a limit leaves behind, to be
/// looked at or continued from: the term it reached for the
/// [`Stepper`](crate::Stepper), the [`Machine`](crate::Machine) itself for
/// the machine's [`Normalizer`](crate::Normalizer), and nothing for
/// [`Machine::run`](crate::Machine::run), which is the machine already.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Outcome<Paused = ()> {
    /// No step of the engine's strategy applies any more, and this is the
    /// term it stopped at. For a strategy that reduces everywhere, it is in
    /// beta-normal form.
    Finished(TermId),
    /// The fuel ran out first.
    OutOfFuel(Paused),
    /// The machine took all the steps of reading back it was allowed (see
    /// [`ReadBackLimit`](crate::ReadBackLimit)) before it finished. Only
    /// the machine stops so.
    OutOfReadBack(Paused),
}

impl<Paused> Outcome<Paused> {
    /// The [name](Self::name) of [`Finished`](Self::Finished), for those
    /// who report a run's ending in words of their own.
    pub const FINISHED_NAME: &'static str = "finished";

    /// The [name](Self::name) of [`OutOfFuel`](Self::OutOfFuel).
    pub const OUT_OF_FUEL_NAME: &'static str = "out-of-fuel";

    /// The [name](Self::name) of [`OutOfReadBack`](Self::OutOfReadBack).
    pub const OUT_OF_READ_BACK_NAME: &'static str = "out-of-read-back";

    /// The result, if the run finished.
    #[must_use]
    pub const fn finished(&self) -> Option<TermId> {
        match *self {
            Self::Finished(term) => Some(term),
            Self::OutOfFuel(_) | Self::OutOfReadBack(_) => None,
        }
    }

    /// What the run left behind, if it stopped at a limit.
    #[must_use]
    pub fn paused(self) -> Option<Paused> {
        match self {
            Self::Finished(_) => None,
            Self::OutOfFuel(paused) | Self::OutOfReadBack(paused) => Some(paused),
        }
    }

    /// Whether the run finished.
    #[must_use]
    pub const fn is_finished(&self) -> bool {
        matches!(self, Self::Finished(_))
    }

    /// The stable, machine-readable name of the outcome: `finished`,
    /// `out-of-fuel`, `out-of-read-back`. It is what `Display` writes.
    #[must_use]
    pub const fn name(&self) -> &'static str {
        match self {
            Self::Finished(_) => Self::FINISHED_NAME,
            Self::OutOfFuel(_) => Self::OUT_OF_FUEL_NAME,
            Self::OutOfReadBack(_) => Self::OUT_OF_READ_BACK_NAME,
        }
    }
}

/// Writes the [name](Self::name).
impl<Paused> fmt::Display for Outcome<Paused> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.pad(self.name())
    }
}

/// The result of a run: how it ended and what it cost.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Reduction<Metrics, Paused> {
    /// How the run ended.
    pub outcome: Outcome<Paused>,
    /// What the run cost.
    pub metrics: Metrics,
}

impl<Metrics, Paused> Reduction<Metrics, Paused> {
    /// The result, if the run finished.
    #[must_use]
    pub const fn finished(&self) -> Option<TermId> {
        self.outcome.finished()
    }

    /// Whether the run finished.
    #[must_use]
    pub const fn is_finished(&self) -> bool {
        self.outcome.is_finished()
    }
}

impl<Metrics> Reduction<Metrics, TermId> {
    /// The term the run stopped at, finished or not.
    #[must_use]
    pub const fn term(&self) -> TermId {
        match self.outcome {
            Outcome::Finished(term) | Outcome::OutOfFuel(term) | Outcome::OutOfReadBack(term) => {
                term
            }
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
    /// What a run that runs out of fuel leaves behind.
    type Paused;

    /// Reduces `term` until the engine's strategy has nothing left to do or
    /// the fuel runs out.
    ///
    /// # Errors
    ///
    /// Returns an [`Error`] if the term, or a term on the way, does not fit
    /// a limit of the engine: an index past [`Index::MAX`](lambda_term::Index::MAX)
    /// for the stepper, more binders or instructions than the machine numbers.
    fn reduce(
        &mut self,
        store: &mut TermStore,
        term: TermId,
        fuel: Fuel,
    ) -> Result<Reduction<Self::Metrics, Self::Paused>, Error>;
}

#[cfg(test)]
mod tests {
    use lambda_term::Index;

    use super::*;

    #[test]
    fn every_outcome_has_a_name_of_its_own() {
        let mut store = TermStore::new();
        let term = store.var(Index::ZERO);
        let finished: Outcome = Outcome::Finished(term);
        let out_of_fuel: Outcome = Outcome::OutOfFuel(());
        let out_of_read_back: Outcome = Outcome::OutOfReadBack(());
        assert_eq!(finished.name(), "finished");
        assert_eq!(out_of_fuel.name(), "out-of-fuel");
        assert_eq!(out_of_fuel.to_string(), "out-of-fuel");
        assert_eq!(out_of_read_back.name(), "out-of-read-back");
        assert_eq!(out_of_read_back.to_string(), "out-of-read-back");
        assert_eq!(format!("[{finished:<10}]"), "[finished  ]");
    }

    #[test]
    fn a_reduction_says_whether_it_finished_and_where_it_stopped() {
        let mut store = TermStore::new();
        let finished_at = store.var(Index::ZERO);
        let paused_at = store.var(Index::new(1));
        let finished = Reduction { outcome: Outcome::Finished(finished_at), metrics: () };
        let paused = Reduction { outcome: Outcome::OutOfFuel(paused_at), metrics: () };
        let stopped = Reduction { outcome: Outcome::OutOfReadBack(paused_at), metrics: () };
        assert_eq!((finished.finished(), finished.is_finished()), (Some(finished_at), true));
        assert_eq!((paused.finished(), paused.is_finished()), (None, false));
        assert_eq!((stopped.finished(), stopped.is_finished()), (None, false));
        assert_eq!(
            (finished.term(), paused.term(), stopped.term()),
            (finished_at, paused_at, paused_at)
        );
    }

    #[test]
    fn what_a_run_leaves_behind_is_there_whichever_limit_stopped_it() {
        let mut store = TermStore::new();
        let term = store.var(Index::ZERO);
        assert_eq!(Outcome::<&str>::Finished(term).paused(), None);
        assert_eq!(Outcome::OutOfFuel("fuel").paused(), Some("fuel"));
        assert_eq!(Outcome::OutOfReadBack("read-back").paused(), Some("read-back"));
    }
}
