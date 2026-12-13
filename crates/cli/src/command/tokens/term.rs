//! `lambda tokens term`: the vocabulary as a lambda term, or `token_encode`
//! or `token_decode` applied to it and an input.

use std::path::PathBuf;

use clap::Args;
use lambda_term::TermId;

use super::runs::Terms;
use super::{VocabularyArguments, read_tokens};
use crate::error::Error;
use crate::help::wrap;
use crate::status::ExitStatus;
use crate::stream::{Destination, Streams};
use crate::term::{FreeVariables, OutputArguments};

/// What `lambda tokens term --help` says the command is for.
#[must_use]
pub fn description() -> String {
    wrap(
        "Write the vocabulary as one closed lambda term, in any format, or token_encode or \
         token_decode applied to it and an input.\n\n\
         The term of the vocabulary holds its texts, its pairs and what an encoding starts \
         with, in tries keyed by the library's binary numerals. Below the keys of the \
         vocabulary a trie goes on for ever, unfolded a node at a time as a key reaches it, so \
         the term has no normal form of its own. With --encode, the term is token_encode applied to it and the bytes of a file, and its normal form is the list \
         of their tokens; with --decode, token_decode applied to it and the tokens in a file, \
         and its normal form is the list of their bytes: `lambda reduce` arrives at it. The \
         components of the library are spliced in where the term uses them; with --linked, a \
         definition is written once instead, bound by a lambda around the term wherever \
         that makes the term shorter, as `lambda library show --linked` does.",
    )
}

/// The command line of `lambda tokens term`.
#[derive(Args, Debug)]
#[command(after_help = "Example:\n\
                  \x20\x20$ lambda tokens term hello.vocabulary --lambda backslash | head -c 40\n\
                  \x20\x20\\a. a (\\b. b (\\c d. d (\\e f g. e) (\\e f.")]
pub struct Arguments {
    /// The vocabulary and the limit on its term.
    #[command(flatten)]
    pub vocabulary: VocabularyArguments,

    /// The file of bytes to apply `token_encode` to, or `-` for standard input
    #[arg(long, value_name = "INPUT", conflicts_with = "decode", help_heading = "Tokens")]
    pub encode: Option<PathBuf>,

    /// The file of tokens to apply `token_decode` to, or `-` for standard input
    #[arg(long, value_name = "INPUT", help_heading = "Tokens")]
    pub decode: Option<PathBuf>,

    /// Bind the definitions it uses by lambdas around it, where that is shorter
    #[arg(long, help_heading = "Tokens")]
    pub linked: bool,

    /// How and where the term is written.
    #[command(flatten)]
    pub output: OutputArguments,
}

/// Carries out `lambda tokens term`.
///
/// # Errors
///
/// Fails if the vocabulary or the input cannot be read, if the term of the
/// vocabulary is over its limit, if the term is longer than a limit of its
/// format allows, or if it cannot be written.
pub fn run(arguments: &Arguments, streams: &mut Streams<'_>) -> Result<ExitStatus, Error> {
    // The term is closed.
    let notation = arguments.output.notation(&FreeVariables::default())?;
    let (vocabulary, source) = match arguments.encode.as_ref().or(arguments.decode.as_ref()) {
        Some(input) => {
            let (vocabulary, source) = arguments.vocabulary.read(input, streams.input)?;
            (vocabulary, Some(source))
        }
        None => (arguments.vocabulary.read_vocabulary(streams.input)?, None),
    };
    let mut terms = Terms::new(&vocabulary, arguments.vocabulary.nodes)?;
    let term: TermId = match (source, &arguments.encode) {
        (Some(source), Some(_)) => terms.encoding(&source.bytes).term(),
        (Some(source), None) => {
            let tokens = read_tokens(source, &vocabulary)?;
            terms.decoding(&tokens).term()
        }
        (None, _) => terms.vocabulary().term(),
    };
    let library = terms.library_mut();
    let term =
        if arguments.linked { library.link_with(term, notation.link_options()).term } else { term };
    let store = library.store();
    // A term over its limit is refused before the file is touched.
    notation.check(store, term)?;
    let mut destination = Destination::open(arguments.output.output.as_deref(), streams.output)?;
    notation.write_line(store, term, &mut destination)?;
    destination.finish()?;
    Ok(ExitStatus::Success)
}
