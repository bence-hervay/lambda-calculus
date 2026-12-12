//! One pass over the terms of a workload.

use std::time::{Duration, Instant};

use lambda_reduce::machine::{Machine, Normalizer, normalize_with};
use lambda_reduce::{
    Fuel, MachineMetrics, MachineOptions, ReadBackLimit, Reducer, Reduction, Stepper, Strategy,
};
use lambda_term::{TermId, TermStore};

use super::{Counts, Failure, MachineMemory, memory};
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

/// The machine a workload's runs are made on.
pub(super) struct Machines {
    options: MachineOptions,
    /// The normalizer of every run, if the machine's memory is kept.
    kept: Option<Normalizer>,
}

impl Machines {
    pub(super) fn new(options: MachineOptions, memory: MachineMemory) -> Self {
        let kept = match memory {
            MachineMemory::Fresh => None,
            MachineMemory::Kept => Some(Normalizer::new(options)),
        };
        Self { options, kept }
    }
}

/// A machine made for one run and dropped at its end, inside the time.
struct FreshMachine(MachineOptions);

impl Reducer for FreshMachine {
    type Metrics = MachineMetrics;
    type Paused = Machine;

    fn reduce(
        &mut self,
        store: &mut TermStore,
        term: TermId,
        fuel: Fuel,
    ) -> Result<Reduction<MachineMetrics, Machine>, lambda_reduce::Error> {
        Ok(normalize_with(store, term, fuel, ReadBackLimit::DEFAULT, self.0)?)
    }
}

/// Reduces every problem once on `engine`, each in a fresh copy of its
/// store, and checks every result.
pub(super) fn pass(
    engine: Engine,
    problems: &[Problem],
    machines: &mut Machines,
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
            Engine::Machine => match &mut machines.kept {
                Some(normalizer) => timed(normalizer, &mut store, problem),
                None => timed(&mut FreshMachine(machines.options), &mut store, problem),
            },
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_kept_memory_has_a_machine_of_its_own_between_runs() {
        let options = MachineOptions::default();
        assert!(Machines::new(options, MachineMemory::Fresh).kept.is_none());
        let kept = Machines::new(options, MachineMemory::Kept).kept;
        assert_eq!(kept.map(|normalizer| normalizer.options()), Some(options));
    }
}
