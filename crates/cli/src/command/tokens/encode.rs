//! `lambda tokens encode`: bytes made into tokens natively and as a term,
//! and the two lists compared.

use std::path::PathBuf;

use clap::Args;
use lambda_library::components::text::token::specification;

use super::runs::{Operation, Terms, agreed, describe_token, status_of};
use super::{FuelArguments, VocabularyArguments, ids};
use crate::choice::choice;
use crate::command::program::Only;
use crate::error::Error;
use crate::help::wrap;
use crate::status::ExitStatus;
use crate::stream::Streams;

/// What `lambda tokens encode --help` says the command is for.
#[must_use]
pub fn description() -> String {
    wrap(
        "Encode bytes as the tokens of a vocabulary, natively and as a lambda term, and write \
         the tokens: their numbers in decimal on one line, separated by spaces, as `lambda \
         tokens decode` reads them.\n\n\
         The input is read as bytes, whatever they are. Natively, the library's specification \
         encodes them; as a term, token_encode is applied to the term of the vocabulary and \
         the list of the bytes, and reduced on the machine. If the two lists differ, nothing \
         is written and the exit status is 5. If the run as a term reaches its limit on \
         beta-steps, the native tokens are written and the exit status is 3.",
    )
}

/// The command line of `lambda tokens encode`.
#[derive(Args, Debug)]
#[command(after_help = "Example:\n\
                  \x20\x20$ lambda tokens encode hello.vocabulary hello.text\n\
                  \x20\x20258 111")]
pub struct Arguments {
    /// The vocabulary and the limit on its term.
    #[command(flatten)]
    pub vocabulary: VocabularyArguments,

    /// The file of the bytes to encode, or `-` for standard input
    #[arg(value_name = "INPUT", default_value = "-")]
    pub input: PathBuf,

    /// Carry out only one of the two runs, and compare nothing
    #[arg(long, value_name = "RUN", value_parser = choice::<Only>(Only::NAMES), help_heading = "Tokens")]
    pub only: Option<Only>,

    /// The limit on the run as a term.
    #[command(flatten)]
    pub fuel: FuelArguments,
}

/// Carries out `lambda tokens encode`.
///
/// # Errors
///
/// Fails if the vocabulary or the input cannot be read, if the term of the
/// vocabulary is over its limit, if the two runs end with different tokens,
/// or if the tokens cannot be written. A run as a term that reaches its
/// limit is no error: it is the status [`ExitStatus::Unfinished`].
pub fn run(arguments: &Arguments, streams: &mut Streams<'_>) -> Result<ExitStatus, Error> {
    let (vocabulary, input) = arguments.vocabulary.read(&arguments.input, streams.input)?;
    let bytes = input.bytes;
    let natively =
        (arguments.only != Some(Only::Term)).then(|| specification::encode(&vocabulary, &bytes));
    let as_term = match arguments.only {
        Some(Only::Native) => None,
        Some(Only::Term) | None => {
            let mut terms = Terms::new(&vocabulary, arguments.vocabulary.nodes)?;
            let term = terms.encoding(&bytes);
            Some(terms.run(Operation::Encode, term, arguments.fuel.fuel())?)
        }
    };
    let tokens = agreed(Operation::Encode, natively, as_term.as_ref(), describe_token)?;
    if let Some(tokens) = tokens {
        ids::write(&tokens, streams.output)?;
    }
    status_of(Operation::Encode, as_term.as_ref(), streams)
}
