//! The inputs of a run: every call it was made with, in order, and what
//! each gave, kept with its journal, so that the run can be made again
//! with another policy and checked to be the same run.

use std::fmt;

use lambda_library::evaluation::HeldName;
use lambda_library::number::Natural;

use super::runner::RunError;
use crate::model::TokenId;

/// How a token was chosen.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Chosen {
    /// The token of the first greatest score.
    Greatest,
    /// Drawn with the table held by the name, the generator in the state
    /// before the draw.
    Drawn {
        /// The table's name.
        table: HeldName,
        /// The generator's state before the draw.
        state: Natural,
    },
}

/// One call a run was made with, and what it gave.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum RunInput {
    /// A text encoded.
    Encode {
        /// The text.
        bytes: Vec<u8>,
        /// Its tokens.
        tokens: Vec<TokenId>,
    },
    /// A position computed with the token at it.
    Step {
        /// The token.
        token: TokenId,
    },
    /// A token chosen.
    Choose {
        /// How.
        chosen: Chosen,
        /// Whether from the scores of the step before, the only ones a
        /// replay has.
        from_last_step: bool,
        /// The token.
        token: TokenId,
    },
    /// Tokens decoded.
    Decode {
        /// The tokens.
        tokens: Vec<TokenId>,
        /// Their text.
        bytes: Vec<u8>,
    },
    /// Every position forgotten, to start a new sequence.
    Reset,
}

/// Why a call made again did not give what it gave in the run.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum ReplayProblem {
    /// The call failed.
    Run(RunError),
    /// It gave something else.
    Differs,
    /// A token was chosen from scores other than those of the step before
    /// it, which the inputs do not keep.
    ScoresNotKept,
    /// A token was drawn with a table the replay was not given.
    NoTable {
        /// The table's name.
        name: HeldName,
    },
}

/// A replay that stopped, and the input it stopped at, from 0.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ReplayError {
    /// The input.
    pub input: usize,
    /// What went wrong.
    pub problem: ReplayProblem,
}

impl fmt::Display for ReplayError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "input {} of the run made again: ", self.input)?;
        match &self.problem {
            ReplayProblem::Run(error) => error.fmt(formatter),
            ReplayProblem::Differs => formatter.write_str("it gave something else than in the run"),
            ReplayProblem::ScoresNotKept => formatter.write_str(
                "a token chosen from scores other than the step's before it, which are not kept",
            ),
            ReplayProblem::NoTable { name } => {
                write!(formatter, "a token drawn with the table `{name}`, which was not given")
            }
        }
    }
}

impl std::error::Error for ReplayError {}
