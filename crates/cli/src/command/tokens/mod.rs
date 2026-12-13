//! `lambda tokens`: byte strings made into the tokens of a vocabulary and
//! back, natively and as lambda terms.
//!
//! | file        | command                | what it does                                         |
//! |-------------|------------------------|------------------------------------------------------|
//! | `encode.rs` | `lambda tokens encode` | bytes to tokens, natively and as a term, compared    |
//! | `decode.rs` | `lambda tokens decode` | tokens to bytes, natively and as a term, compared    |
//! | `check.rs`  | `lambda tokens check`  | both ways and back, and what the terms took          |
//! | `term.rs`   | `lambda tokens term`   | the vocabulary as a term, or applied to an input     |
//! | `runs.rs`   | —                      | the two runs of an operation, and what they agree on |
//! | `ids.rs`    | —                      | numbers of tokens, read and written as text          |
//! | `error.rs`  | —                      | what can be wrong with a vocabulary, input or run    |

mod check;
mod decode;
mod encode;
mod error;
mod ids;
mod runs;
mod term;

use std::io::Read;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use clap::{Args, Subcommand};
use lambda_library::components::text::token::file;
use lambda_library::cost::NodeLimit;
use lambda_library::{TokenId, Vocabulary};
use lambda_reduce::Fuel;

pub use self::error::{InFile, InIds, TokensError};
pub use self::ids::{IdError, IdErrorKind};
use crate::error::Error;
use crate::help::{with_default, wrap};
use crate::limit::Limit;
use crate::status::ExitStatus;
use crate::stream::{STANDARD_STREAM, Source, Streams, read_source};

/// What `lambda tokens --help` says the command is for.
#[must_use]
pub fn description() -> String {
    wrap(
        "Encode bytes as the tokens of a vocabulary and decode tokens back to bytes, natively \
         and as lambda terms.\n\n\
         A vocabulary is a file of the library's: a line `vocabulary START SHORTCUT PAIRS`, \
         and then a line for every token, numbered in order from 0, with `--` comments:\n\n\
         \x20 vocabulary characters never   -- the start, and the shortcut\n\
         \x20 special 0 \"<unk>\"\n\
         \x20 byte 3 0x00                    -- a byte to fall back on\n\
         \x20 text 259 12 \" t\"               -- the number, the rank, the bytes\n\n\
         PAIRS may be left out. Where it is `listed`, lines `merge LEFT RIGHT` name the pairs \
         that merge, the first to merge first.\n\n\
         Encoding starts from the bytes, from the bytes that are tokens (known-bytes, which \
         leaves the others out), or from the characters with bytes to fall back on, and \
         merges the adjacent pair whose text has the least rank until no pair merges: any two \
         tokens whose bytes together are a token, as llama2.c and tiktoken merge, or only the \
         listed pairs, as Hugging Face's BPE does. The shortcut whole-piece takes a text that \
         is a token at once. Decoding writes the bytes of every token.\n\n\
         Natively, the library's specification encodes and decodes. As a term, the vocabulary \
         is made into a term of tries, the components token_encode and token_decode are \
         applied to it and to the input, and the machine reduces them to the list of tokens or \
         bytes.\n\n\
         The examples in the help use hello.vocabulary, whose tokens 0 to 255 are the bytes and \
         256 to 258 the texts he, ll and hell, and the inputs beside it, in \
         crates/library/src/components/text/token/examples.",
    )
}

/// The command line of `lambda tokens`.
#[derive(Args, Debug)]
#[command(subcommand_required = true, arg_required_else_help = true)]
pub struct Arguments {
    /// What to do.
    #[command(subcommand)]
    pub command: Command,
}

/// A subcommand of `lambda tokens`.
#[derive(Subcommand, Debug)]
pub enum Command {
    /// Encode bytes natively and as a term, decode the tokens back, and report what it took
    #[command(long_about = check::description())]
    Check(check::Arguments),
    /// Encode bytes as tokens natively and as a term, compare, and write the tokens
    #[command(long_about = encode::description())]
    Encode(encode::Arguments),
    /// Decode tokens to bytes natively and as a term, compare, and write the bytes
    #[command(long_about = decode::description())]
    Decode(decode::Arguments),
    /// Write the vocabulary as a lambda term, or `token_encode` or `token_decode` applied to it
    #[command(long_about = term::description())]
    Term(term::Arguments),
}

/// Carries out `lambda tokens`.
///
/// # Errors
///
/// Fails with the first thing that stops the subcommand.
pub fn run(arguments: &Arguments, streams: &mut Streams<'_>) -> Result<ExitStatus, Error> {
    match &arguments.command {
        Command::Check(arguments) => check::run(arguments, streams),
        Command::Encode(arguments) => encode::run(arguments, streams),
        Command::Decode(arguments) => decode::run(arguments, streams),
        Command::Term(arguments) => term::run(arguments, streams),
    }
}

/// Where the vocabulary comes from, and how large its term may be: the
/// same on every subcommand.
#[derive(Args, Clone, Debug)]
pub struct VocabularyArguments {
    /// The file of the vocabulary, or `-` for standard input
    #[arg(value_name = "VOCABULARY")]
    pub vocabulary: PathBuf,

    /// The most nodes the term of the vocabulary may take, or `unlimited`
    #[arg(
        long,
        value_name = "NODES",
        default_value_t = Limit::of(u64::try_from(NodeLimit::DEFAULT.get()).unwrap_or(u64::MAX)),
        help_heading = "Limits"
    )]
    pub nodes: Limit,
}

impl VocabularyArguments {
    /// Reads the vocabulary, and the input from `input`, at most one of
    /// them from `standard`.
    ///
    /// # Errors
    ///
    /// Fails if both are to come from standard input, if either cannot be
    /// read, or if the vocabulary is no vocabulary.
    fn read(
        &self,
        input: &Path,
        standard: &mut dyn Read,
    ) -> Result<(Rc<Vocabulary>, Source), Error> {
        if self.vocabulary.as_os_str() == STANDARD_STREAM && input.as_os_str() == STANDARD_STREAM {
            return Err(Error::usage(
                "the vocabulary and the input cannot both come from standard input: give one \
                 of them as a file",
            ));
        }
        let vocabulary = self.read_vocabulary(standard)?;
        let input = read_source(input, standard)?;
        Ok((vocabulary, input))
    }

    /// Reads the vocabulary.
    ///
    /// # Errors
    ///
    /// Fails if it cannot be read, is not UTF-8 text, or is no vocabulary.
    fn read_vocabulary(&self, standard: &mut dyn Read) -> Result<Rc<Vocabulary>, Error> {
        let Source { origin, bytes } = read_source(&self.vocabulary, standard)?;
        let text = into_text("the vocabulary", &origin, bytes)?;
        match file::read(&text) {
            Ok(vocabulary) => Ok(Rc::new(vocabulary)),
            Err(error) => Err(TokensError::File(Box::new(InFile { origin, text, error })).into()),
        }
    }
}

/// The bytes of `what`, read from `origin`, as text.
///
/// # Errors
///
/// Fails if they are not UTF-8.
fn into_text(what: &'static str, origin: &str, bytes: Vec<u8>) -> Result<String, TokensError> {
    String::from_utf8(bytes).map_err(|error| TokensError::NotText {
        what,
        origin: origin.to_owned(),
        offset: error.utf8_error().valid_up_to(),
    })
}

/// The tokens written in `input`, each a token of `vocabulary`.
///
/// # Errors
///
/// Fails if the input is not UTF-8 text or not a list of tokens of the
/// vocabulary.
fn read_tokens(input: Source, vocabulary: &Vocabulary) -> Result<Vec<TokenId>, TokensError> {
    let Source { origin, bytes } = input;
    let text = into_text("the list of tokens", &origin, bytes)?;
    ids::read(&text, vocabulary)
        .map_err(|error| TokensError::Ids(Box::new(InIds { origin, text, error })))
}

/// The limit on the beta-steps of a run as a term.
#[derive(Args, Clone, Copy, Debug)]
pub struct FuelArguments {
    /// The most beta-steps a run as a term may take, or `unlimited`
    #[arg(
        long,
        value_name = "STEPS",
        help = with_default(
            "The most beta-steps a run as a term may take, or `unlimited`",
            Limit::of(Fuel::DEFAULT.get())
        ),
        help_heading = "Limits"
    )]
    pub fuel: Option<Limit>,
}

impl FuelArguments {
    /// The limit, as it was given or by default.
    #[must_use]
    pub fn limit(self) -> Limit {
        self.fuel.unwrap_or(Limit::of(Fuel::DEFAULT.get()))
    }

    /// The fuel of a run.
    #[must_use]
    pub fn fuel(self) -> Fuel {
        Fuel::steps(self.limit().get())
    }
}
