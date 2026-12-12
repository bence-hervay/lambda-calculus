//! Tromp's `nf` beside the machine: the same terms, the same processor,
//! and the same normal forms.
//!
//! John Tromp's `nf` is a normal-form reducer written in C: it translates
//! a term of binary lambda calculus to combinators and reduces those on a
//! graph. It is not part of this repository; [`measure_beside`] is given
//! the path of a compiled one. Every term of a selected workload on the
//! machine goes to it as BLC text, once per repetition, while the machine
//! is measured as the harness always does. The normal forms are checked to
//! be the same, so a time is never set beside a different answer.
//!
//! | module     | what it does                                         |
//! |------------|------------------------------------------------------|
//! | `process`  | runs `nf` on one term and reads what it reports      |
//! | `notation` | reads the normal form `nf` prints into a store       |
//! | `eta`      | eta-reduces, since `nf` prints its normal forms so   |

mod eta;
mod notation;
mod process;

use std::fmt;
use std::path::Path;
use std::time::Duration;

use lambda_reduce::Reducer;
use lambda_reduce::machine::Normalizer;
use lambda_term::{Index, TermId, TermStore};

pub use self::notation::{FIRST_UNREADABLE_INDEX, NotationError};
pub use self::process::{ReferenceFailure, ReferenceRun};
use crate::measure::{Conditions, Failure, MeasureOptions, Repetitions, Times, measure_with};
use crate::workload::{Engine, Problem, Size, Workload};

/// The selected workloads, each measured on the machine and run on `nf`.
#[derive(Clone, PartialEq, Debug)]
pub struct ReferenceReport {
    /// The conditions of the measurement.
    pub conditions: Conditions,
    /// The path `nf` was run from, as it was given.
    pub reference: String,
    /// One per selected workload, in the order they were selected.
    pub entries: Vec<ReferenceEntry>,
}

impl ReferenceReport {
    /// The entries whose workload failed on the machine, or whose normal
    /// form `nf` disagrees with.
    pub fn failures(&self) -> impl Iterator<Item = &ReferenceEntry> {
        self.entries.iter().filter(|entry| match &entry.outcome {
            Err(Unmeasured::Failed(_)) => true,
            Ok(beside) => matches!(beside.reference, Ok(ref times) if !times.agreement.is_same()),
            Err(Unmeasured::NotOnTheMachine | Unmeasured::Open { .. }) => false,
        })
    }
}

/// One workload on both.
#[derive(Clone, PartialEq, Debug)]
pub struct ReferenceEntry {
    /// The workload's name.
    pub name: String,
    /// The size it was run at.
    pub size: Size,
    /// The times of both, or why there are none.
    pub outcome: Result<Beside, Unmeasured>,
}

/// Why a workload was not set beside `nf`.
#[derive(Clone, PartialEq, Debug)]
pub enum Unmeasured {
    /// It runs on another engine than the machine.
    NotOnTheMachine,
    /// One of its terms has free variables, which BLC can write but `nf`
    /// does not take.
    Open {
        /// The open term.
        problem: String,
    },
    /// It failed on the machine.
    Failed(Failure),
}

impl fmt::Display for Unmeasured {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotOnTheMachine => formatter.write_str("not on the machine"),
            Self::Open { problem } => write!(formatter, "`{problem}` is open"),
            Self::Failed(failure) => write!(formatter, "failed on the machine: {failure}"),
        }
    }
}

/// The times of one workload on the machine and on `nf`.
#[derive(Clone, PartialEq, Debug)]
pub struct Beside {
    /// How many terms the workload has.
    pub terms: usize,
    /// The machine's times as the harness judges them: those of the quiet
    /// repetitions where there were any, else all of them.
    pub machine: Times,
    /// Whether [`machine`](Self::machine) are times of quiet repetitions.
    pub machine_quiet: bool,
    /// How many repetitions the machine was timed in.
    pub repetitions: usize,
    /// What `nf` did, or why it gave no normal form.
    pub reference: Result<ReferenceTimes, ReferenceProblem>,
}

/// The times of `nf` on the terms of a workload, summed over them run by
/// run, and whether its normal forms are the machine's.
#[derive(Clone, PartialEq, Debug)]
pub struct ReferenceTimes {
    /// The wall times of the runs.
    pub wall: Times,
    /// The times `nf` reported for itself, where it reported them all.
    pub own: Option<Times>,
    /// Its steps, summed over the terms, where it reported them all.
    pub steps: Option<u64>,
    /// Whether it arrived at the machine's normal forms.
    pub agreement: Agreement,
}

/// A run of `nf` on one of the terms of a workload that gave nothing to
/// time.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ReferenceProblem {
    /// The term.
    pub problem: String,
    /// What went wrong.
    pub failure: ReferenceFailure,
}

impl fmt::Display for ReferenceProblem {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "nf on `{}`: {}", self.problem, self.failure)
    }
}

/// Whether `nf` arrived at the normal forms the machine did.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Agreement {
    /// The same normal form for every term, once both are eta-reduced.
    Same,
    /// A different one for this term.
    Different {
        /// The term.
        problem: String,
    },
    /// What `nf` printed for this term is not a term.
    Unreadable {
        /// The term.
        problem: String,
        /// Why its output is not a term.
        error: NotationError,
    },
    /// The normal form of this term has an index that `nf` cannot print
    /// so that it can be read back.
    NotComparable {
        /// The term.
        problem: String,
        /// The index.
        index: Index,
    },
}

impl Agreement {
    /// The agreement's name in a table: `same`, `different`, `unreadable`
    /// or `not comparable`.
    #[must_use]
    pub const fn name(&self) -> &'static str {
        match self {
            Self::Same => "same",
            Self::Different { .. } => "different",
            Self::Unreadable { .. } => "unreadable",
            Self::NotComparable { .. } => "not comparable",
        }
    }

    /// Whether the normal forms are the same.
    #[must_use]
    pub const fn is_same(&self) -> bool {
        matches!(self, Self::Same)
    }
}

impl fmt::Display for Agreement {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Same => formatter.write_str("the same normal forms"),
            Self::Different { problem } => {
                write!(formatter, "`{problem}`: nf arrived at a different normal form")
            }
            Self::Unreadable { problem, error } => {
                write!(formatter, "`{problem}`: what nf printed is not a term: {error}")
            }
            Self::NotComparable { problem, index } => write!(
                formatter,
                "`{problem}`: the normal form has index {index}, which nf cannot print \
                 readably"
            ),
        }
    }
}

/// `nf` cannot be used at all.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum ReferenceError {
    /// It does not run.
    Failed {
        /// Its path, as it was given.
        path: String,
        /// What went wrong.
        failure: ReferenceFailure,
    },
    /// It runs, but does not reduce the identity to itself: it is not
    /// `nf`, or not a version that speaks the notation this module reads.
    NotNf {
        /// Its path, as it was given.
        path: String,
        /// What it printed for the identity.
        printed: String,
    },
}

impl fmt::Display for ReferenceError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Failed { path, failure } => write!(formatter, "`{path}` does not run: {failure}"),
            Self::NotNf { path, printed } => write!(
                formatter,
                "`{path}` printed `{printed}` for the identity, not `\\0`: it is not Tromp's nf"
            ),
        }
    }
}

impl std::error::Error for ReferenceError {}

/// The identity, `λ 0`, in BLC, and what `nf` prints for it.
const IDENTITY: (&[u8], &[u8]) = (b"0010", b"\\0");

/// Measures every workload of `workloads` on the machine with `options`,
/// and runs `nf` at `reference` on the same terms as many times as the
/// machine was timed with [`Repetitions::Count`], or as many as the quiet
/// repetitions it waited for with [`Repetitions::UntilQuiet`]. `announce`
/// is told of each workload as it begins.
///
/// # Errors
///
/// Fails if `nf` does not run, or does not reduce the identity to itself.
pub fn measure_beside<'workloads>(
    workloads: impl IntoIterator<Item = &'workloads Workload>,
    reference: &Path,
    options: MeasureOptions,
    mut announce: impl FnMut(&Workload),
) -> Result<ReferenceReport, ReferenceError> {
    let path = reference.display().to_string();
    let probe = process::run(reference, IDENTITY.0)
        .map_err(|failure| ReferenceError::Failed { path: path.clone(), failure })?;
    if probe.normal_form != IDENTITY.1 {
        let printed = String::from_utf8_lossy(&probe.normal_form).into_owned();
        return Err(ReferenceError::NotNf { path, printed });
    }
    let runs = match options.repetitions {
        Repetitions::Count(count) => count,
        Repetitions::UntilQuiet { quiet, .. } => quiet,
    }
    .max(1);
    let before = Conditions::observe(options);
    let entries = workloads
        .into_iter()
        .map(|workload| {
            announce(workload);
            measure_one(workload, reference, options, runs)
        })
        .collect();
    Ok(ReferenceReport { conditions: before.finished(), reference: path, entries })
}

fn measure_one(
    workload: &Workload,
    reference: &Path,
    options: MeasureOptions,
    runs: u32,
) -> ReferenceEntry {
    let entry = measure_with(workload, options);
    let outcome = if workload.engine == Engine::Machine {
        match entry.outcome {
            Err(failure) => Err(Unmeasured::Failed(failure)),
            Ok(measurement) => {
                // The workload built once already, so it builds again.
                let problems = (workload.build)(entry.size).map_err(Failure::Build);
                problems.map_err(Unmeasured::Failed).and_then(|problems| {
                    if let Some(open) =
                        problems.iter().find(|problem| !problem.store.is_closed(problem.term))
                    {
                        return Err(Unmeasured::Open { problem: open.name.clone() });
                    }
                    let quiet = measurement.quiet_times();
                    Ok(Beside {
                        terms: problems.len(),
                        machine_quiet: quiet.is_some(),
                        machine: quiet.unwrap_or_else(|| measurement.times.clone()),
                        repetitions: measurement.times.samples().len(),
                        reference: run_reference(&problems, reference, options, runs),
                    })
                })
            }
        }
    } else {
        Err(Unmeasured::NotOnTheMachine)
    };
    ReferenceEntry { name: entry.name, size: entry.size, outcome }
}

/// Runs `nf` on every problem `runs` times over, and checks its normal
/// forms after the first run.
fn run_reference(
    problems: &[Problem],
    reference: &Path,
    options: MeasureOptions,
    runs: u32,
) -> Result<ReferenceTimes, ReferenceProblem> {
    let inputs: Vec<Vec<u8>> = problems
        .iter()
        .map(|problem| {
            let mut bits = Vec::new();
            lambda_syntax::blc::write_text(&problem.store, problem.term, &mut bits)
                .expect("writing to memory does not fail");
            bits
        })
        .collect();
    let mut wall = Vec::new();
    let mut own = Some(Vec::new());
    let mut steps = None;
    let mut agreement = Agreement::Same;
    for run in 0..runs {
        let mut run_wall = Duration::ZERO;
        let mut run_own = Some(Duration::ZERO);
        let mut run_steps = Some(0_u64);
        for (problem, bits) in problems.iter().zip(&inputs) {
            let ran = process::run(reference, bits)
                .map_err(|failure| ReferenceProblem { problem: problem.name.clone(), failure })?;
            run_wall += ran.wall;
            run_own = run_own.zip(ran.own).map(|(sum, time)| sum + time);
            run_steps = run_steps.zip(ran.steps).map(|(sum, count)| sum.saturating_add(count));
            if run == 0 && agreement.is_same() {
                agreement = agree(problem, &ran.normal_form, options);
            }
        }
        wall.push(run_wall);
        own = own.zip(run_own).map(|(mut times, time)| {
            times.push(time);
            times
        });
        steps = run_steps;
    }
    Ok(ReferenceTimes {
        wall: Times::new(wall).expect("there is at least one run"),
        own: own.and_then(Times::new),
        steps,
        agreement,
    })
}

/// Whether `printed`, the normal form `nf` printed for `problem`, is the
/// one the machine arrives at, once both are eta-reduced.
fn agree(problem: &Problem, printed: &[u8], options: MeasureOptions) -> Agreement {
    let mut store = problem.store.clone();
    let reduction = Normalizer::new(options.machine).reduce(&mut store, problem.term, problem.fuel);
    // The harness measured this problem and checked its result: it
    // finishes.
    let normal_form = reduction
        .ok()
        .and_then(|reduction| reduction.finished())
        .unwrap_or_else(|| panic!("{} finished when it was measured", problem.name));
    let mut compared = TermStore::new();
    let ours = eta::eta_reduced(&store, normal_form, &mut compared);
    if let Some(index) = eta::largest_index(&compared, ours)
        && index >= FIRST_UNREADABLE_INDEX
    {
        return Agreement::NotComparable { problem: problem.name.clone(), index };
    }
    let mut printed_store = TermStore::new();
    let theirs: TermId = match notation::read(printed, &mut printed_store) {
        Ok(term) => term,
        Err(error) => return Agreement::Unreadable { problem: problem.name.clone(), error },
    };
    let theirs = eta::eta_reduced(&printed_store, theirs, &mut compared);
    if theirs == ours {
        Agreement::Same
    } else {
        Agreement::Different { problem: problem.name.clone() }
    }
}
