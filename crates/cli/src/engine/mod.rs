//! Choosing an engine and running it.
//!
//! `lambda-reduce` has three engines with three interfaces. This module
//! gives the commands one: a [`Task`] names an engine by its [`Selection`]
//! (for the machine, with a [`ReadBackLimit`]) and a [`Fuel`], and
//! [reducing](Task::reduce) with it returns a [`Run`];
//! a [`Watch`] is shown the term the reduction has reached at the looks
//! its [`Schedule`] asks for, which is what traces and frames are made of. All calls into
//! `lambda-reduce` are made here, so a change to its signatures is a
//! change to this module alone.
//!
//! | file               | what it does                                          |
//! |--------------------|-------------------------------------------------------|
//! | `ending.rs`        | how a run ended, whichever engine ran it              |
//! | `observe.rs`       | looking at a reduction while it runs                  |
//! | `schedule.rs`      | when a reduction is looked at                         |
//! | `metrics.rs`       | what a run cost, whichever engine ran it              |
//! | `machine.rs`       | the machine, run in slices and decoded in between     |
//! | `stepper.rs`       | the stepper, one strategy at a time                   |
//! | `specification.rs` | the specification, on small terms, on a stack of its own |

mod ending;
mod machine;
mod metrics;
mod observe;
mod schedule;
mod specification;
mod stepper;

use clap::Args;
use lambda_reduce::Strategy;
pub use lambda_reduce::{Fuel, ReadBackLimit};
use lambda_term::option::named_option;
use lambda_term::{TermId, TermStore};

pub use self::ending::Ending;
pub use self::metrics::{Metrics, SpecificationMetrics};
pub use self::observe::{Form, Interval, Observation, Observer, SHARED_FORM_NODE_LIMIT, Watch};
pub use self::schedule::{LookCount, Schedule, Steps};
use self::schedule::{Looks, Plan, check_total};
use crate::choice::choice;
use crate::error::Error;
use crate::help::{with_default, with_default_among};
use crate::limit::Limit;
use crate::report::{Record, Value};

/// An engine of `lambda-reduce`, as the command line names it.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Engine {
    /// The fast engine: call by need, with sharing, to full normal form.
    Machine,
    /// One beta-step at a time in the order of a strategy; every
    /// intermediate term is a term of its own.
    Stepper,
    /// The textbook definition on trees, in normal order; for small terms.
    Specification,
}

named_option! {
    Engine: "engine" {
        Machine => "machine",
        Stepper => "stepper",
        Specification => "specification",
    }
}

impl Engine {
    /// The fuel a run gets when the user names none: finite, so that a
    /// term without a normal form comes back, and in proportion to what a
    /// beta-step of the engine costs.
    ///
    /// The numbers are set by the worst case that is easy to type, a term
    /// that grows at every step, `(λx. x x x) (λx. x x x)`: on it the
    /// machine takes about a second and 70 MB for a million steps, and the
    /// stepper, whose every step walks the term down to the redex, three
    /// seconds for ten thousand. The specification copies the whole tree
    /// at every step and is kept to small terms anyway.
    #[must_use]
    pub const fn default_fuel(self) -> Fuel {
        match self {
            Self::Machine => Fuel::steps(1_000_000),
            Self::Stepper | Self::Specification => Fuel::steps(10_000),
        }
    }

    /// The default fuel of every engine, as a help text states it:
    /// `1000000 for the machine, 10000 for the stepper, …`.
    #[must_use]
    pub fn default_fuels() -> String {
        let defaults: Vec<String> = Self::ALL
            .iter()
            .map(|engine| format!("{} for the {engine}", engine.default_fuel().get()))
            .collect();
        defaults.join(", ")
    }
}

/// The strategy of the stepper when none is asked for: the one that
/// arrives at the normal form whenever there is one.
const DEFAULT_STRATEGY: Strategy = Strategy::NormalOrder;

/// Which engine reduces: the same options on every subcommand that runs a
/// reduction.
#[derive(Args, Clone, Debug)]
#[command(next_help_heading = "Reduction")]
pub struct EngineArguments {
    /// The engine that reduces the term
    #[arg(
        short,
        long,
        value_name = "ENGINE",
        default_value_t = Engine::Machine,
        value_parser = choice::<Engine>(Engine::NAMES)
    )]
    pub engine: Engine,

    /// The order in which the stepper contracts redexes.
    #[arg(
        short,
        long,
        value_name = "STRATEGY",
        help = with_default_among(
            "The order in which the stepper contracts redexes",
            DEFAULT_STRATEGY,
            Strategy::NAMES
        ),
        hide_possible_values = true,
        value_parser = choice::<Strategy>(Strategy::NAMES)
    )]
    pub strategy: Option<Strategy>,

    /// The most steps the machine may take reading its normal form back.
    #[arg(long, value_name = "STEPS", help = read_back_help())]
    pub read_back: Option<Limit>,
}

impl EngineArguments {
    /// The engine these arguments choose.
    ///
    /// # Errors
    ///
    /// Fails if a strategy is given for an engine that has only one, or a
    /// limit on reading back for an engine that does not read back.
    pub fn selection(&self) -> Result<Selection, Error> {
        match (self.engine, self.strategy, self.read_back) {
            (Engine::Machine, None, read_back) => {
                Ok(Selection::Machine(read_back.map_or(ReadBackLimit::DEFAULT, read_back_limit)))
            }
            (Engine::Specification, None, None) => Ok(Selection::Specification),
            (Engine::Stepper, strategy, None) => {
                Ok(Selection::Stepper(strategy.unwrap_or(DEFAULT_STRATEGY)))
            }
            (engine @ (Engine::Machine | Engine::Specification), Some(strategy), _) => {
                Err(Error::usage(format!(
                    "--strategy {strategy} is for the stepper, and the engine is the {engine}, \
                     which has one order of its own; add `--engine {}`",
                    Engine::Stepper
                )))
            }
            (engine @ (Engine::Stepper | Engine::Specification), _, Some(read_back)) => {
                Err(Error::usage(format!(
                    "--read-back {read_back} is for the machine, and the engine is the {engine}, \
                     whose every step builds its term; add `--engine {}`",
                    Engine::Machine
                )))
            }
        }
    }
}

/// The help of `--read-back`, with the default of `lambda-reduce`.
#[must_use]
pub fn read_back_help() -> String {
    with_default(
        "The most steps the machine may take reading its normal form back, or `unlimited`",
        ReadBackLimit::DEFAULT.get(),
    )
}

/// An engine with everything that decides how it reduces.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Selection {
    /// The machine, with its default configuration and this limit on
    /// reading back.
    Machine(ReadBackLimit),
    /// The stepper, following this strategy.
    Stepper(Strategy),
    /// The specification.
    Specification,
}

impl Selection {
    /// Every way to reduce a term there is: the machine, reading back no
    /// more than `read_back` steps, the stepper with each strategy, and the
    /// specification.
    #[must_use]
    pub fn all(read_back: ReadBackLimit) -> Vec<Self> {
        let steppers = Strategy::ALL.into_iter().map(Self::Stepper);
        let machine = Self::Machine(read_back);
        [machine].into_iter().chain(steppers).chain([Self::Specification]).collect()
    }

    /// The engine.
    #[must_use]
    pub const fn engine(self) -> Engine {
        match self {
            Self::Machine(_) => Engine::Machine,
            Self::Stepper(_) => Engine::Stepper,
            Self::Specification => Engine::Specification,
        }
    }

    /// The strategy, if the engine is the stepper.
    #[must_use]
    pub const fn strategy(self) -> Option<Strategy> {
        match self {
            Self::Stepper(strategy) => Some(strategy),
            Self::Machine(_) | Self::Specification => None,
        }
    }

    /// The limit on reading back, if the engine is the machine.
    #[must_use]
    pub const fn read_back(self) -> Option<ReadBackLimit> {
        match self {
            Self::Machine(read_back) => Some(read_back),
            Self::Stepper(_) | Self::Specification => None,
        }
    }

    /// Whether a run that finishes has arrived at the beta-normal form.
    /// The stepper's weak strategies stop earlier.
    #[must_use]
    pub const fn reaches_normal_forms(self) -> bool {
        match self {
            Self::Machine(_) | Self::Specification => true,
            Self::Stepper(strategy) => strategy.reduces_everywhere(),
        }
    }

    /// The fuel a run gets when the user names none: that of the
    /// [engine](Engine::default_fuel).
    #[must_use]
    pub const fn default_fuel(self) -> Fuel {
        self.engine().default_fuel()
    }
}

/// The engine and, for the stepper, its strategy: `machine`,
/// `stepper normal-order`.
impl std::fmt::Display for Selection {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.strategy() {
            Some(strategy) => write!(formatter, "{} {strategy}", self.engine()),
            None => self.engine().fmt(formatter),
        }
    }
}

/// The fuel a limit of the command line stands for.
#[must_use]
pub const fn fuel(limit: Limit) -> Fuel {
    Fuel::steps(limit.get())
}

/// The limit of the command line a fuel stands for.
#[must_use]
pub const fn fuel_limit(fuel: Fuel) -> Limit {
    Limit::of(fuel.get())
}

/// The limit on reading back a limit of the command line stands for.
#[must_use]
pub const fn read_back_limit(limit: Limit) -> ReadBackLimit {
    ReadBackLimit::steps(limit.get())
}

/// What a run arrived at and what it cost.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Run {
    /// The term the run arrived at: its result if it finished, and
    /// otherwise the term as it stood when the run stopped.
    pub term: TermId,
    /// How the run ended.
    pub ending: Ending,
    /// What the run cost.
    pub metrics: Metrics,
}

impl Run {
    /// What the user is told about a run that did not finish, or `None`
    /// for one that did. `reached` says where the term the run had
    /// reached is to be found: `the last frame is the term it had reached`.
    #[must_use]
    pub fn note(&self, reached: &str) -> Option<String> {
        self.ending.note(self.metrics.beta_steps(), reached)
    }
}

/// What a run is asked to do: which engine reduces, and for how long.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Task {
    /// The engine, and its strategy if it has one.
    pub selection: Selection,
    /// The most beta-steps the run may take.
    pub fuel: Fuel,
}

impl Task {
    /// The task of reducing with `selection`, with the fuel that was asked
    /// for or else the [default](Engine::default_fuel) of the engine.
    #[must_use]
    pub fn new(selection: Selection, asked: Option<Limit>) -> Self {
        Self { selection, fuel: asked.map_or(selection.default_fuel(), fuel) }
    }

    /// Reduces `term` until the engine has nothing left to do or the fuel
    /// is used up, showing `watch` the terms on the way.
    ///
    /// A run watched in the machine's [shared form](Form::SharedForm)
    /// that does not finish ends on the shared form of the state it
    /// reached, which reduces to the term the others would end on: the
    /// whole term is never read back.
    ///
    /// Looks [spread evenly](Schedule::Evenly) over a run whose length is
    /// not stated cost a run of its own, unwatched but for its end, to
    /// count its beta-steps.
    ///
    /// # Errors
    ///
    /// Fails if the observer does, if the term is outside what the
    /// specification is run on, if a shared form is asked of an engine
    /// other than the machine or takes more nodes than its limit, and if
    /// the run takes another number of beta-steps than was stated. A term
    /// that grows out of what the specification is run on is no error but
    /// an [ending](Ending::Outgrown).
    pub fn reduce(
        &self,
        store: &mut TermStore,
        term: TermId,
        watch: Option<Watch<'_>>,
    ) -> Result<Run, Error> {
        let Some(Watch { schedule, form, observer }) = watch else {
            return self.run(store, term, None);
        };
        form.check(self.selection)?;
        let (looks, stated) = match schedule {
            Schedule::Every(every) => (Looks::Every(every), None),
            Schedule::At(steps) => (Looks::At(steps), None),
            Schedule::Evenly { looks, total: Some(total) } => {
                (Looks::Spread { looks, total }, Some(total))
            }
            Schedule::Evenly { looks, total: None } => {
                // Seen in the form asked for, the end of the count costs
                // what the end of the run will.
                let mut ignore = |_: &TermStore, _: &Observation| Ok(());
                let count =
                    Plan { looks: Looks::At(Steps::default()), form, observer: &mut ignore };
                let total = self.run(store, term, Some(count))?.metrics.beta_steps();
                (Looks::Spread { looks, total }, None)
            }
        };
        let run = self.run(store, term, Some(Plan { looks, form, observer }))?;
        if let Some(stated) = stated {
            check_total(stated, &run)?;
        }
        Ok(run)
    }

    /// Runs the engine, looking at the run as `plan` says.
    fn run(
        &self,
        store: &mut TermStore,
        term: TermId,
        plan: Option<Plan<'_>>,
    ) -> Result<Run, Error> {
        match self.selection {
            Selection::Machine(read_back) => machine::run(store, term, self.fuel, read_back, plan),
            Selection::Stepper(strategy) => stepper::run(store, term, strategy, self.fuel, plan),
            Selection::Specification => specification::run(store, term, self.fuel, plan),
        }
    }

    /// The task as a report: the engine, its strategy if it has one, the
    /// fuel, and the machine's limit on reading back. An unlimited limit is
    /// reported as `unlimited`, which is the word text has for it and
    /// nothing at all in JSON.
    #[must_use]
    pub fn record(&self, unlimited: &Value) -> Record {
        let limit = |limit: Limit| match limit {
            Limit::AtMost(steps) => Value::Count(steps),
            Limit::Unlimited => unlimited.clone(),
        };
        let mut record = Record::new().with("engine", Value::text(self.selection.engine().name()));
        if let Some(strategy) = self.selection.strategy() {
            record.push("strategy", Value::text(strategy.name()));
        }
        record.push("fuel", limit(fuel_limit(self.fuel)));
        if let Some(read_back) = self.selection.read_back() {
            record.push("read_back_limit", limit(Limit::of(read_back.get())));
        }
        record
    }
}

/// The fuel that is left after `taken` beta-steps. Unlimited fuel stays
/// unlimited.
fn remaining_after(remaining: Fuel, taken: u64) -> Fuel {
    if remaining == Fuel::UNLIMITED {
        remaining
    } else {
        Fuel::steps(remaining.get().saturating_sub(taken))
    }
}

#[cfg(test)]
mod tests;
