//! One pass over the terms of a workload.

use std::time::{Duration, Instant};

use lambda_reduce::machine::Normalizer;
use lambda_reduce::{MachineOptions, Reducer, Reduction, Stepper, Strategy};
use lambda_term::{TermId, TermStore};

use super::{Counts, Failure, memory};
use crate::workload::{Engine, Problem};

/// What one pass over the terms of a workload took.
pub(super) struct Pass {
    /// The time the engine ran for, summed over the terms.
    pub(super) time: Duration,
    /// What the engine counted, combined over the terms.
    pub(super) counts: Counts,
    /// The page faults of the engine's runs, summed over the terms, if the
    /// pass [watched](Watch::PageFaults) them and the system says.
    pub(super) page_faults: Option<u64>,
}

/// What a pass observes besides the time and the engine's own counts.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Watch {
    /// Nothing: the pass is one of those whose time is reported, and
    /// nothing else happens around the engine's runs.
    Nothing,
    /// The page faults of each run, which takes two readings from the
    /// system around it. For passes whose time is not reported.
    PageFaults,
}

/// Reduces every problem once on `engine`, each in a fresh copy of its
/// store, and checks every result.
pub(super) fn pass(
    engine: Engine,
    problems: &[Problem],
    machine: MachineOptions,
    watch: Watch,
) -> Result<Pass, Failure> {
    let mut total = Pass {
        time: Duration::ZERO,
        counts: Counts::default(),
        page_faults: match watch {
            Watch::Nothing => None,
            Watch::PageFaults => Some(0),
        },
    };
    for problem in problems {
        let mut store = problem.store.clone();
        let faults_before = total.page_faults.and_then(|_| memory::page_faults());
        let (time, finished, counts) = match engine {
            Engine::Machine => timed(&mut Normalizer::new(machine), &mut store, problem),
            Engine::NormalOrder => {
                timed(&mut Stepper::new(Strategy::NormalOrder), &mut store, problem)
            }
        }
        .map_err(|error| Failure::Refused { problem: problem.name.clone(), error })?;
        let faults = faults_before.zip(memory::page_faults());
        total.page_faults = total
            .page_faults
            .zip(faults)
            .map(|(total, (before, after))| total + after.saturating_sub(before));
        let Some(term) = finished else {
            return Err(Failure::OutOfFuel { problem: problem.name.clone(), fuel: problem.fuel });
        };
        problem
            .expectation
            .check(&mut store, term)
            .map_err(|mismatch| Failure::WrongResult { problem: problem.name.clone(), mismatch })?;
        total.time += time;
        total.counts.absorb(&counts);
    }
    Ok(total)
}

/// Runs `reducer` on the problem's term in `store`, and returns the time,
/// the result if the run finished, and the counts. Only the reduction is
/// inside the timed part: what a run that ran out of fuel leaves behind is
/// dropped after the clock has stopped.
fn timed<R>(
    reducer: &mut R,
    store: &mut TermStore,
    problem: &Problem,
) -> Result<(Duration, Option<TermId>, Counts), lambda_reduce::Error>
where
    R: Reducer,
    Counts: From<R::Metrics>,
{
    let started = Instant::now();
    let reduction = reducer.reduce(store, problem.term, problem.fuel)?;
    let time = started.elapsed();
    let Reduction { outcome, metrics } = reduction;
    Ok((time, outcome.finished(), Counts::from(metrics)))
}
