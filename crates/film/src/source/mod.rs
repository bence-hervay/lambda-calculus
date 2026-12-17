//! Where the terms of a film come from: reductions that go as far as a
//! frame asks, and the parts of each state that marks colour.

pub mod exhibit;
mod machine;
mod ribbon;
mod run;
mod stepped;

use std::fmt;
use std::path::PathBuf;

use lambda_syntax::named::Definitions;
use lambda_term::{TermId, TermStore};

use crate::storyboard::BeatPosition;

pub use self::machine::{MachineSourceOptions, MachineStepLimit, MachineTerm};
pub use self::ribbon::Ribbon;
pub use self::run::{
    BlockLevel, BlockPlace, Blocks, PageNumber, RecordOptions, RecordedRun, RunFile, RunPage,
    RunStage, RunTerm, RunTermOptions, SavedRunUse, run_file_path,
};
pub use self::stepped::{StepLimit, SteppedTerm, read_term};

/// Why a reduction could not give a state.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum SourceError {
    /// The text of a term could not be read.
    Syntax {
        /// The text.
        text: String,
        /// What is wrong, with the place in the text.
        message: String,
    },
    /// The reduction took more steps than its limit allows.
    TooManySteps {
        /// The limit.
        limit: StepLimit,
    },
    /// The machine took more beta-steps than its limit allows.
    TooManyBetaSteps {
        /// The limit.
        limit: MachineStepLimit,
    },
    /// A step could not be taken.
    Step(String),
    /// A run of a model could not be made or shown.
    Run {
        /// What it was doing.
        stage: RunStage,
        /// What went wrong.
        message: String,
    },
    /// A file a run reads is not where it was looked for.
    MissingFile {
        /// The run.
        run: String,
        /// Which of its files.
        file: RunFile,
        /// The file as the storyboard names it.
        written: PathBuf,
        /// Where it was looked for.
        looked_at: PathBuf,
    },
    /// A run's term or page is marked by what the run tracks, never by
    /// a term read for it.
    NoText,
    /// A place named by an application of a run that the reduction does
    /// not have.
    NoApplication {
        /// The component.
        component: String,
        /// Which of its applications, from 1.
        nth: u32,
    },
}

impl fmt::Display for SourceError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Syntax { text, message } => write!(formatter, "the term \"{text}\": {message}"),
            Self::TooManySteps { limit } => {
                write!(
                    formatter,
                    "the reduction takes more than the {} beta-steps allowed",
                    limit.get()
                )
            }
            Self::TooManyBetaSteps { limit } => write!(
                formatter,
                "the machine takes more than the {} beta-steps allowed",
                limit.get()
            ),
            Self::Step(message) => write!(formatter, "a beta-step: {message}"),
            Self::Run { stage, message } => write!(formatter, "a run, {stage}: {message}"),
            Self::MissingFile { run, file, written, looked_at } => write!(
                formatter,
                "the run \"{run}\" reads its {file}, {}, which is not at {}: download it \
                 there, or name the directory of models that holds it",
                written.display(),
                looked_at.display()
            ),
            Self::NoText => {
                formatter.write_str("a run is marked by what it tracks, not by terms read for it")
            }
            Self::NoApplication { component, nth } => {
                write!(formatter, "no application {nth} of {component} in a run shown here")
            }
        }
    }
}

impl std::error::Error for SourceError {}

/// A reduction a layer shows: one beta-step at a time, or by the machine.
#[derive(Debug)]
pub enum Reduction {
    /// One beta-step at a time, every state kept.
    Stepped(Box<SteppedTerm>),
    /// By the machine, forward only, its shared forms shown.
    Machine(Box<MachineTerm>),
    /// The term of a run of a model, at its beta-steps.
    Run(Box<RunTerm>),
    /// The page a run of a model shows, at its beta-steps.
    Page(Box<RunPage>),
}

impl Reduction {
    /// The store its terms are in.
    #[must_use]
    pub fn store(&self) -> &TermStore {
        match self {
            Self::Stepped(stepped) => stepped.store(),
            Self::Machine(machine) => machine.store(),
            Self::Run(run) => run.store(),
            Self::Page(page) => page.store(),
        }
    }

    /// Reads `text` into its store, the names of `definitions` standing
    /// for their terms.
    ///
    /// # Errors
    ///
    /// Fails if the text is no term.
    pub fn read(
        &mut self,
        text: &str,
        definitions: &dyn Definitions,
    ) -> Result<TermId, SourceError> {
        match self {
            Self::Stepped(stepped) => stepped.read(text, definitions),
            Self::Machine(machine) => machine.read(text, definitions),
            Self::Run(_) | Self::Page(_) => Err(SourceError::NoText),
        }
    }

    /// Takes the reduction as far as `state` beta-steps.
    ///
    /// # Errors
    ///
    /// Fails past its limit, or if a step fails.
    pub fn reach(&mut self, state: u64) -> Result<(), SourceError> {
        match self {
            Self::Stepped(stepped) => stepped.reach(state),
            Self::Machine(machine) => machine.reach(state),
            Self::Run(run) => run.reach(state),
            Self::Page(page) => page.reach(state),
        }
    }

    /// The beta-steps to the normal form.
    ///
    /// # Errors
    ///
    /// Fails if there are more than its limit allows.
    pub fn total(&mut self) -> Result<u64, SourceError> {
        match self {
            Self::Stepped(stepped) => stepped.total(),
            Self::Machine(machine) => machine.total(),
            Self::Run(run) => Ok(run.total()),
            Self::Page(page) => Ok(page.total()),
        }
    }

    /// The term after `state` beta-steps, [reached](Self::reach) first. The
    /// machine keeps no state but its last, which it gives for any.
    #[must_use]
    pub fn state(&self, state: u64) -> TermId {
        match self {
            Self::Stepped(stepped) => stepped.state(state),
            Self::Machine(machine) => machine.current(),
            Self::Run(run) => run.current(),
            Self::Page(page) => page.current().0,
        }
    }

    /// The run it shows, if it shows one.
    #[must_use]
    pub fn run(&self) -> Option<&RecordedRun> {
        match self {
            Self::Stepped(_) | Self::Machine(_) => None,
            Self::Run(run) => Some(run.run()),
            Self::Page(page) => Some(page.run()),
        }
    }

    /// The beta-steps at which `position` is.
    ///
    /// # Errors
    ///
    /// Fails on an application the reduction does not have, or on a
    /// reduction longer than its limit for the normal form.
    pub fn position(&mut self, position: &BeatPosition) -> Result<u64, SourceError> {
        let application = |component: &String, nth: u32| {
            let found = self.run().and_then(|run| run.application(component, nth));
            found.ok_or_else(|| SourceError::NoApplication { component: component.clone(), nth })
        };
        match position {
            BeatPosition::Steps(steps) => Ok(*steps),
            BeatPosition::Start { component, nth } => Ok(application(component, *nth)?.0),
            BeatPosition::End { component, nth } => Ok(application(component, *nth)?.1),
            BeatPosition::All => self.total(),
        }
    }

    /// Whether it can give two states at once, to mix or to move between.
    #[must_use]
    pub const fn keeps_states(&self) -> bool {
        matches!(self, Self::Stepped(_))
    }
}
