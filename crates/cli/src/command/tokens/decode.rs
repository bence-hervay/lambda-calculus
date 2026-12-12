//! `lambda tokens decode`: tokens made into bytes natively and as a term,
//! and the two strings compared.

use std::path::PathBuf;

use clap::Args;
use lambda_library::components::text::token::specification;

use super::runs::{Operation, Terms, agreed, describe_byte, status_of};
use super::{FuelArguments, VocabularyArguments, read_tokens};
use crate::choice::choice;
use crate::command::program::Only;
use crate::error::Error;
use crate::help::wrap;
use crate::status::ExitStatus;
use crate::stream::Streams;

/// What `lambda tokens decode --help` says the command is for.
#[must_use]
pub fn description() -> String {
    wrap(
        "Decode tokens of a vocabulary to bytes, natively and as a lambda term, and write the \
         bytes as they are.\n\n\
         The input is the numbers of the tokens in decimal, separated by white space, as \
         `lambda tokens encode` writes them; a number that is no token of the vocabulary is \
         refused. Natively, the library's specification decodes them; as a term, token_decode \
         is applied to the term of the vocabulary and the list of the tokens, and reduced on \
         the machine. If the two differ, nothing is written and the exit status is 5. If the \
         run as a term reaches its limit on beta-steps, the native bytes are written and the \
         exit status is 3.",
    )
}

/// The command line of `lambda tokens decode`.
#[derive(Args, Debug)]
#[command(after_help = "Example:\n\
                  \x20\x20$ lambda tokens decode hello.vocabulary hello.tokens\n\
                  \x20\x20hello")]
pub struct Arguments {
    /// The vocabulary and the limit on its term.
    #[command(flatten)]
    pub vocabulary: VocabularyArguments,

    /// The file of the tokens to decode, or `-` for standard input
    #[arg(value_name = "INPUT", default_value = "-")]
    pub input: PathBuf,

    /// Carry out only one of the two runs, and compare nothing
    #[arg(long, value_name = "RUN", value_parser = choice::<Only>(Only::NAMES), help_heading = "Tokens")]
    pub only: Option<Only>,

    /// The limit on the run as a term.
    #[command(flatten)]
    pub fuel: FuelArguments,
}

/// Carries out `lambda tokens decode`.
///
/// # Errors
///
/// Fails if the vocabulary or the tokens cannot be read, if the term of
/// the vocabulary is over its limit, if the two runs end with different
/// bytes, or if the bytes cannot be written. A run as a term that reaches
/// its limit is no error: it is the status [`ExitStatus::Unfinished`].
pub fn run(arguments: &Arguments, streams: &mut Streams<'_>) -> Result<ExitStatus, Error> {
    let (vocabulary, input) = arguments.vocabulary.read(&arguments.input, streams.input)?;
    let tokens = read_tokens(input, &vocabulary)?;
    // Every token was found in the vocabulary as it was read, so the
    // total decoding is the checking one.
    let natively = (arguments.only != Some(Only::Term))
        .then(|| specification::decode_total(&vocabulary, &tokens));
    let as_term = match arguments.only {
        Some(Only::Native) => None,
        Some(Only::Term) | None => {
            let mut terms = Terms::new(&vocabulary, arguments.vocabulary.nodes)?;
            let term = terms.decoding(&tokens);
            Some(terms.run(Operation::Decode, term, arguments.fuel.fuel())?)
        }
    };
    let bytes = agreed(Operation::Decode, natively, as_term.as_ref(), describe_byte)?;
    if let Some(bytes) = bytes {
        streams.output.write_all(&bytes)?;
    }
    status_of(Operation::Decode, as_term.as_ref(), streams)
}
