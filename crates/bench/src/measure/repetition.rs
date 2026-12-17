//! One pass over the terms of a workload.

use std::time::{Duration, Instant};

use lambda_reduce::machine::{Machine, Normalizer, normalize_with};
use lambda_reduce::{
    Fuel, MachineMetrics, MachineOptions, Outcome, ReadBackLimit, Reducer, Reduction, Stepper,
    Strategy,
};
use lambda_term::{TermId, TermStore};

use super::{Counts, Failure, MachineMemory, memory};
use crate::workload::diagram::run_frames::FramesDrawn;
use crate::workload::store::spine::SpineBuilt;
use crate::workload::{Engine, Expectation, Mismatch, Problem};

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
        let (time, ended, counts) = match engine {
            Engine::Machine => match &mut machines.kept {
                Some(normalizer) => timed(normalizer, &mut store, problem),
                None => timed(&mut FreshMachine(machines.options), &mut store, problem),
            },
            Engine::NormalOrder => {
                timed(&mut Stepper::new(Strategy::NormalOrder), &mut store, problem)
            }
            Engine::Frames => {
                let frames = drawn(problem)?;
                total.time += frames.time;
                total.counts.absorb(&frames.counts);
                continue;
            }
            Engine::Store => {
                let built = built(problem)?;
                total.time += built.time;
                total.counts.absorb(&built.counts);
                continue;
            }
        }
        .map_err(|error| Failure::Refused { problem: problem.name.clone(), error })?;
        let faults = faults_before.zip(memory::page_faults());
        total.page_faults = total
            .page_faults
            .zip(faults)
            .map(|(total, (before, after))| total + after.saturating_sub(before));
        let term = finished(problem, ended)?;
        problem
            .expectation
            .check(&mut store, term)
            .map_err(|mismatch| Failure::WrongResult { problem: problem.name.clone(), mismatch })?;
        total.time += time;
        total.counts.absorb(&counts);
    }
    Ok(total)
}

/// The frames of a problem of the frames engine, drawn once, or why they
/// could not be.
fn drawn(problem: &Problem) -> Result<FramesDrawn, Failure> {
    let Expectation::Frames(frames) = &problem.expectation else {
        return Err(Failure::Frames {
            problem: problem.name.clone(),
            message: "the problem has no frames to draw".to_owned(),
        });
    };
    frames
        .draw()
        .map_err(|failed| Failure::Frames { problem: problem.name.clone(), message: failed.0 })
}

/// The spine of a problem of the store engine, built once, or why it
/// could not be.
fn built(problem: &Problem) -> Result<SpineBuilt, Failure> {
    let wrong = |mismatch| Failure::WrongResult { problem: problem.name.clone(), mismatch };
    let Expectation::Spine(spine) = &problem.expectation else {
        return Err(wrong(Mismatch {
            expected: "a spine to build".to_owned(),
            found: problem.expectation.to_string(),
        }));
    };
    spine.build().map_err(wrong)
}

/// The result of a run of `problem` that ended so, or why there is none.
fn finished(problem: &Problem, ended: Outcome) -> Result<TermId, Failure> {
    match ended {
        Outcome::Finished(term) => Ok(term),
        Outcome::OutOfFuel(()) => {
            Err(Failure::OutOfFuel { problem: problem.name.clone(), fuel: problem.fuel })
        }
        Outcome::OutOfReadBack(()) => Err(Failure::OutOfReadBack {
            problem: problem.name.clone(),
            limit: ReadBackLimit::DEFAULT,
        }),
    }
}

/// Runs `reducer` on the problem's term in `store`, and returns the time,
/// how the run ended and the counts. Only the reduction is inside the
/// timed part: what a run that stopped leaves behind is dropped after the
/// clock has stopped.
fn timed<R>(
    reducer: &mut R,
    store: &mut TermStore,
    problem: &Problem,
) -> Result<(Duration, Outcome, Counts), lambda_reduce::Error>
where
    R: Reducer,
    Counts: From<R::Metrics>,
{
    let started = Instant::now();
    let reduction = reducer.reduce(store, problem.term, problem.fuel)?;
    let time = started.elapsed();
    let Reduction { outcome, metrics } = reduction;
    let ended = match outcome {
        Outcome::Finished(term) => Outcome::Finished(term),
        Outcome::OutOfFuel(_) => Outcome::OutOfFuel(()),
        Outcome::OutOfReadBack(_) => Outcome::OutOfReadBack(()),
    };
    Ok((time, ended, Counts::from(metrics)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_run_that_stopped_is_a_failure_that_says_at_which_limit() {
        let mut store = TermStore::new();
        let term = store.var(lambda_term::Index::ZERO);
        // The problem itself is never run.
        let problem = Problem {
            name: "a variable".to_owned(),
            store,
            term,
            fuel: Fuel::steps(3),
            expectation: crate::workload::Expectation::ChurchNumeral(0),
        };
        assert_eq!(finished(&problem, Outcome::Finished(term)), Ok(term));
        let out_of_fuel = finished(&problem, Outcome::OutOfFuel(())).unwrap_err();
        assert_eq!(
            out_of_fuel,
            Failure::OutOfFuel { problem: "a variable".to_owned(), fuel: Fuel::steps(3) }
        );
        let out_of_read_back = finished(&problem, Outcome::OutOfReadBack(())).unwrap_err();
        assert_eq!(
            out_of_read_back,
            Failure::OutOfReadBack {
                problem: "a variable".to_owned(),
                limit: ReadBackLimit::DEFAULT
            }
        );
        assert_eq!(
            out_of_read_back.to_string(),
            "`a variable` has a normal form too large to read back in 50000000 steps"
        );
    }

    #[test]
    fn only_a_kept_memory_has_a_machine_of_its_own_between_runs() {
        let options = MachineOptions::default();
        assert!(Machines::new(options, MachineMemory::Fresh).kept.is_none());
        let kept = Machines::new(options, MachineMemory::Kept).kept;
        assert_eq!(kept.map(|normalizer| normalizer.options()), Some(options));
    }
}
