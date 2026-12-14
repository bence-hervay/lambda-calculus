//! Where the terms of a film come from: reductions that go as far as a
//! frame asks, and the parts of each state that marks colour.

pub mod exhibit;
mod machine;
mod stepped;

use std::fmt;

use lambda_syntax::named::Definitions;
use lambda_term::{TermId, TermStore};

pub use self::machine::{MachineSourceOptions, MachineStepLimit, MachineTerm};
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
}

impl Reduction {
    /// The store its terms are in.
    #[must_use]
    pub fn store(&self) -> &TermStore {
        match self {
            Self::Stepped(stepped) => stepped.store(),
            Self::Machine(machine) => machine.store(),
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
        }
    }

    /// The term after `state` beta-steps, [reached](Self::reach) first. The
    /// machine keeps no state but its last, which it gives for any.
    #[must_use]
    pub fn state(&self, state: u64) -> TermId {
        match self {
            Self::Stepped(stepped) => stepped.state(state),
            Self::Machine(machine) => machine.current(),
        }
    }

    /// Whether it can give two states at once, to mix or to move between.
    #[must_use]
    pub const fn keeps_states(&self) -> bool {
        matches!(self, Self::Stepped(_))
    }
}
