//! Running workloads and recording what they took.
//!
//! [`measure_with`] runs one workload: it builds the problems once, then
//! reduces every one of them in each of a number of repetitions, each time
//! in a fresh copy of the problem's store, and checks every result. What is
//! timed is the engine's run alone (for the machine: compiling the term,
//! evaluating, reading the normal form back and, unless the machine's
//! memory is [kept](MachineMemory::Kept) from one run to the next, freeing
//! its heap). Building the term, copying the store and checking the result
//! are not.
//!
//! A run shorter than the clock can resolve well is repeated in *rounds*
//! until a repetition has taken [`MeasureOptions::minimum_time`], and the
//! time of a repetition is then the mean over its rounds.
//!
//! How many repetitions are timed is a rule, [`Repetitions`]: a fixed
//! number, or as many as it takes for a number of them to run
//! [undisturbed](Disturbance::is_quiet), within a bound on the time.
//!
//! [`measure_all`] does this for a list of workloads and records the
//! [`Conditions`] under which it happened. The result is a [`Report`],
//! which [`crate::report`] writes out.

mod conditions;
mod counts;
mod disturbance;
mod machine_memory;
mod memory;
mod options;
mod repetition;
mod repetitions;
mod scheduler;
mod times;

use std::fmt;
use std::time::{Duration, Instant};

use lambda_reduce::{Fuel, ReadBackLimit};

pub use self::conditions::{Conditions, LoadAverage, Profile};
pub use self::counts::{Counter, CounterKind, Counts};
pub use self::disturbance::Disturbance;
use self::disturbance::Observer;
pub use self::machine_memory::{MachineMemory, UnknownMachineMemory};
pub use self::options::{MeasureOptions, SizeChoice};
use self::repetition::{Machines, Watch};
pub use self::repetitions::Repetitions;
pub use self::times::Times;
use crate::workload::{Engine, Family, Mismatch, Size, Workload, WorkloadError};

/// Why a workload has no measurement.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Failure {
    /// The workload could not build its terms.
    Build(WorkloadError),
    /// The engine did not finish a term within the fuel the workload gives
    /// it.
    OutOfFuel {
        /// The problem that did not finish.
        problem: String,
        /// The beta-steps the engine was allowed.
        fuel: Fuel,
    },
    /// The machine did not finish reading a term's normal form back within
    /// the steps it is allowed by default.
    OutOfReadBack {
        /// The problem that did not finish.
        problem: String,
        /// The steps of reading back the machine was allowed.
        limit: ReadBackLimit,
    },
    /// The term, or one on the way, does not fit the engine.
    Refused {
        /// The problem that was refused.
        problem: String,
        /// The limit of the engine that it reached.
        error: lambda_reduce::Error,
    },
    /// The engine finished with the wrong result.
    WrongResult {
        /// The problem with the wrong result.
        problem: String,
        /// What was expected and what was found.
        mismatch: Mismatch,
    },
    /// Two runs of the same terms did not do the same work. The engines are
    /// deterministic, so this is a fault in an engine or in this crate.
    Unsteady {
        /// The counters that differ; at least one.
        differences: Vec<Difference>,
    },
    /// The frames of a run could not be drawn, or a pass drew other frames
    /// than the first.
    Frames {
        /// The problem whose frames they are.
        problem: String,
        /// What went wrong.
        message: String,
    },
}

/// A counter that two runs of the same terms disagree on.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Difference {
    /// The counter.
    pub counter: Counter,
    /// What the first run counted, if the engine gave a count.
    pub first: Option<u64>,
    /// What a later run counted.
    pub later: Option<u64>,
}

impl Failure {
    /// Checks that a later run counted what the first one did.
    fn unless_steady(first: &Counts, later: &Counts) -> Result<(), Self> {
        let differences: Vec<Difference> = Counter::ALL
            .into_iter()
            .map(|counter| Difference {
                counter,
                first: first.get(counter),
                later: later.get(counter),
            })
            .filter(|difference| difference.first != difference.later)
            .collect();
        if differences.is_empty() { Ok(()) } else { Err(Self::Unsteady { differences }) }
    }
}

impl fmt::Display for Failure {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Build(error) => write!(formatter, "the workload cannot be built: {error}"),
            Self::OutOfFuel { problem, fuel } => {
                write!(formatter, "`{problem}` has no normal form within {} beta-steps", fuel.get())
            }
            Self::OutOfReadBack { problem, limit } => write!(
                formatter,
                "`{problem}` has a normal form too large to read back in {limit} steps"
            ),
            Self::Refused { problem, error } => {
                write!(formatter, "`{problem}` is refused: {error}")
            }
            Self::WrongResult { problem, mismatch } => {
                write!(formatter, "`{problem}` has the wrong result: {mismatch}")
            }
            Self::Frames { problem, message } => {
                write!(formatter, "the frames of `{problem}` are wrong: {message}")
            }
            Self::Unsteady { differences } => {
                let show = |count: Option<u64>| {
                    count.map_or_else(|| "nothing".to_owned(), |count| count.to_string())
                };
                let differences: Vec<String> = differences
                    .iter()
                    .map(|Difference { counter, first, later }| {
                        format!("{counter} {} then {}", show(*first), show(*later))
                    })
                    .collect();
                write!(
                    formatter,
                    "two runs of the same terms counted differently: {}",
                    differences.join(", ")
                )
            }
        }
    }
}

impl std::error::Error for Failure {}

/// What the repetitions of one workload took.
#[derive(Clone, PartialEq, Debug)]
pub struct Measurement {
    /// The time of each timed repetition: the time of one pass over all
    /// terms of the workload, averaged over the rounds of the repetition.
    pub times: Times,
    /// How many passes each repetition made over the terms: the fewest
    /// passes as long as the first that last the
    /// [minimum time](MeasureOptions::minimum_time).
    pub rounds: u32,
    /// How long the first pass took, which is not timed for the report and
    /// chooses the rounds.
    pub first_pass: Duration,
    /// How many terms the workload reduces in one pass.
    pub terms: usize,
    /// What one pass did, in the engine's own units. The same for every
    /// pass, or the workload would have [failed](Failure::Unsteady).
    pub counts: Counts,
    /// What else went on while each timed repetition ran, in the order of
    /// [`Times::samples`]: one for every repetition.
    pub disturbances: Vec<Disturbance>,
    /// How many pages of memory the engine touched in one pass that the
    /// process did not have yet (its minor page faults), where the system
    /// says. Counted in the last pass before the timed ones, so that the
    /// counting does not disturb them.
    ///
    /// The system clears every such page before handing it over, which
    /// costs as much as many beta-steps. A count that is large next to the
    /// number of objects the engine keeps means that the engine, or the
    /// allocator under it, takes new memory where it could use again what
    /// it had.
    ///
    /// From the second pass on, the count also depends on whether glibc
    /// gave the heap back to the system when the previous pass's store was
    /// dropped, which turns on where small allocations happened to land.
    /// One allocation of 32 KB more in the machine has been seen to flip
    /// it, doubling the count on read-back with no more memory in use.
    /// The first pass in a fresh process is the figure that does not
    /// depend on this: on it, 067efe4 touched 3% more pages than d3e1912.
    pub page_faults: Option<u64>,
}

impl Measurement {
    /// How many units of `counter` the engine got through per second, in
    /// the fastest repetition. `None` if the engine does not keep the
    /// counter, if the counter is not [work](CounterKind::Work), or if the
    /// repetition took no measurable time.
    #[must_use]
    pub fn per_second(&self, counter: Counter) -> Option<f64> {
        let count = self.counts.get(counter)?;
        let seconds = self.times.minimum().as_secs_f64();
        match counter.kind() {
            CounterKind::Work if seconds > 0.0 => Some(count as f64 / seconds),
            CounterKind::Work | CounterKind::Event | CounterKind::Peak => None,
        }
    }

    /// How long the timed repetitions took from start to end, with the work
    /// between the timed parts.
    #[must_use]
    pub fn elapsed(&self) -> Duration {
        self.disturbances.iter().map(|disturbance| disturbance.elapsed).sum()
    }

    /// How long the thread spent ready to run but waiting for a processor,
    /// over all timed repetitions, where the system says.
    #[must_use]
    pub fn waited(&self) -> Option<Duration> {
        self.disturbances.iter().map(|disturbance| disturbance.waited).sum()
    }

    /// How much processor time everything else on the machine used during
    /// the timed repetitions, where the system says.
    #[must_use]
    pub fn others(&self) -> Option<Duration> {
        self.disturbances.iter().map(|disturbance| disturbance.others).sum()
    }

    /// How many of the timed repetitions ran [undisturbed](Disturbance),
    /// where the system says. If none did, even the shortest time is longer
    /// than the work takes.
    #[must_use]
    pub fn quiet_repetitions(&self) -> Option<usize> {
        let quiet: Option<Vec<bool>> =
            self.disturbances.iter().map(Disturbance::is_quiet).collect();
        Some(quiet?.into_iter().filter(|&quiet| quiet).count())
    }

    /// The times of the repetitions that ran [undisturbed](Disturbance), in
    /// the order they were run: the ones to judge a change by. `None` if
    /// none did, or if the system does not say.
    #[must_use]
    pub fn quiet_times(&self) -> Option<Times> {
        let samples = self.times.samples().iter().zip(&self.disturbances);
        let quiet = samples.filter(|(_, disturbance)| disturbance.is_quiet() == Some(true));
        Times::new(quiet.map(|(&time, _)| time).collect())
    }
}

/// One workload and how its measurement went.
#[derive(Clone, PartialEq, Debug)]
pub struct Entry {
    /// The name of the workload.
    pub name: String,
    /// Its family.
    pub family: Family,
    /// The engine it ran on.
    pub engine: Engine,
    /// The size it ran at.
    pub size: Size,
    /// What the size counts.
    pub size_unit: &'static str,
    /// The measurement, or why there is none.
    pub outcome: Result<Measurement, Failure>,
}

/// The measurements of a list of workloads, and the conditions they were
/// taken under.
#[derive(Clone, PartialEq, Debug)]
pub struct Report {
    /// What else was true while the workloads ran.
    pub conditions: Conditions,
    /// One entry per workload, in the order they ran.
    pub entries: Vec<Entry>,
}

impl Report {
    /// The entries whose workloads failed.
    pub fn failures(&self) -> impl Iterator<Item = &Entry> {
        self.entries.iter().filter(|entry| entry.outcome.is_err())
    }
}

/// Measures `workload` with the default options.
#[must_use]
pub fn measure(workload: &Workload) -> Entry {
    measure_with(workload, MeasureOptions::default())
}

/// Measures `workload`.
///
/// A workload that cannot be built, does not finish or arrives at the wrong
/// result has no times: its entry says what went wrong instead.
#[must_use]
pub fn measure_with(workload: &Workload, options: MeasureOptions) -> Entry {
    let size = match options.size {
        SizeChoice::Full => workload.size,
        SizeChoice::Quick => workload.quick_size,
        SizeChoice::Fixed(size) => size,
    };
    Entry {
        name: workload.name.clone(),
        family: workload.family,
        engine: workload.engine,
        size,
        size_unit: workload.size_unit,
        outcome: run(workload, size, options),
    }
}

fn run(workload: &Workload, size: Size, options: MeasureOptions) -> Result<Measurement, Failure> {
    let problems = (workload.build)(size).map_err(Failure::Build)?;
    let mut machines = Machines::new(options.machine, options.machine_memory);
    let mut pass = |watch| repetition::pass(workload.engine, &problems, &mut machines, watch);

    // The first pass says what the work is and how long one pass takes.
    // It and the passes to warm up are not timed for the report, so they
    // can afford to watch the page faults; the last of them is the one
    // most like the timed passes that follow.
    let first = pass(Watch::PageFaults)?;
    let steady = |later: &Counts| Failure::unless_steady(&first.counts, later);
    let rounds = rounds_for(first.time, options.minimum_time);
    let mut page_faults = first.page_faults;
    for _ in 0..options.warm_up {
        for _ in 0..rounds {
            let pass = pass(Watch::PageFaults)?;
            steady(&pass.counts)?;
            page_faults = pass.page_faults;
        }
    }

    let mut samples = Vec::new();
    let mut disturbances: Vec<Disturbance> = Vec::new();
    let mut quiet = 0_u32;
    let started = Instant::now();
    loop {
        let timed = u32::try_from(samples.len()).unwrap_or(u32::MAX);
        if options.repetitions.are_done(timed, quiet, started.elapsed()) {
            break;
        }
        let observer = Observer::start();
        let mut total = Duration::ZERO;
        for _ in 0..rounds {
            let pass = pass(Watch::Nothing)?;
            steady(&pass.counts)?;
            total += pass.time;
        }
        let disturbance = observer.finish();
        quiet += u32::from(disturbance.is_quiet() == Some(true));
        disturbances.push(disturbance);
        samples.push(total / rounds);
    }
    let times = Times::new(samples).expect("at least one repetition was timed");
    let (terms, counts) = (problems.len(), first.counts);
    let first_pass = first.time;
    Ok(Measurement { times, rounds, first_pass, terms, counts, disturbances, page_faults })
}

/// The most rounds a repetition is given, however short a pass is.
const MAXIMUM_ROUNDS: u32 = 100_000;

/// How many passes of the given length a repetition needs to last at least
/// `minimum_time`.
fn rounds_for(pass: Duration, minimum_time: Duration) -> u32 {
    if pass >= minimum_time {
        return 1;
    }
    let nanoseconds = pass.as_nanos().max(1);
    let rounds = minimum_time.as_nanos().div_ceil(nanoseconds);
    u32::try_from(rounds).unwrap_or(MAXIMUM_ROUNDS).clamp(1, MAXIMUM_ROUNDS)
}

/// Measures every workload of `workloads` in turn with the default options.
pub fn measure_all<'workloads>(
    workloads: impl IntoIterator<Item = &'workloads Workload>,
) -> Report {
    measure_all_with(workloads, MeasureOptions::default(), |_| {})
}

/// Measures every workload of `workloads` in turn, calling `announce` with
/// each before it starts, and notes the conditions before and after.
pub fn measure_all_with<'workloads>(
    workloads: impl IntoIterator<Item = &'workloads Workload>,
    options: MeasureOptions,
    mut announce: impl FnMut(&Workload),
) -> Report {
    let before = Conditions::observe(options);
    let entries = workloads
        .into_iter()
        .map(|workload| {
            announce(workload);
            measure_with(workload, options)
        })
        .collect();
    Report { conditions: before.finished(), entries }
}

#[cfg(test)]
mod tests;
