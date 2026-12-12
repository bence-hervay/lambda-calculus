//! The steppers with a budget: normal order is the judge every other
//! engine is held to, and the other strategies run the same way.

use lambda_reduce::{Stepper, Strategy};
use lambda_term::{TermId, TermStore};

/// The most nodes a stepper may add to the store in one run. A term that
/// grows with every step grows fast, and nothing is learnt from it.
pub const GROWTH: usize = 200_000;

/// How a run of a stepper ended.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Run {
    /// The strategy has nothing left to do: for normal and applicative
    /// order the term is normal, for the weak strategies it is a value of
    /// their kind.
    Stopped {
        /// The term it stopped at.
        term: TermId,
        /// The beta-steps that led there.
        beta_steps: u64,
    },
    /// The fuel ran out with a redex left.
    OutOfFuel,
    /// The store grew by more than [`GROWTH`] nodes first.
    TooLarge,
}

impl Run {
    /// The term the run stopped at, if it did.
    pub const fn stopped(self) -> Option<TermId> {
        match self {
            Self::Stopped { term, .. } => Some(term),
            Self::OutOfFuel | Self::TooLarge => None,
        }
    }
}

/// Runs `strategy` from `term` for at most `fuel` steps.
///
/// # Panics
///
/// Panics if a step fails: the terms of the campaign are far from the
/// stepper's limits.
pub fn run(strategy: Strategy, store: &mut TermStore, term: TermId, fuel: u64) -> Run {
    run_along(strategy, store, term, fuel, |_| {})
}

/// Runs normal order from `term` for at most `fuel` steps.
pub fn normal_order(store: &mut TermStore, term: TermId, fuel: u64) -> Run {
    run(Strategy::NormalOrder, store, term, fuel)
}

/// Runs normal order from `term` for at most `fuel` steps, and returns
/// every term on the way too, `term` first.
pub fn normal_order_path(store: &mut TermStore, term: TermId, fuel: u64) -> (Run, Vec<TermId>) {
    let mut path = vec![term];
    let run = run_along(Strategy::NormalOrder, store, term, fuel, |next| path.push(next));
    (run, path)
}

/// [`run`], handing every term reached by a step to `reached`.
fn run_along(
    strategy: Strategy,
    store: &mut TermStore,
    term: TermId,
    fuel: u64,
    mut reached: impl FnMut(TermId),
) -> Run {
    let start = store.len();
    let mut stepper = Stepper::new(strategy);
    let mut current = term;
    for beta_steps in 0..=fuel {
        let step = stepper.step(store, current).unwrap_or_else(|error| panic!("{error}"));
        let Some(step) = step else {
            return Run::Stopped { term: current, beta_steps };
        };
        if beta_steps == fuel {
            return Run::OutOfFuel;
        }
        current = step.term;
        reached(current);
        if store.len() - start > GROWTH {
            return Run::TooLarge;
        }
    }
    unreachable!("the loop returns at the last step")
}
