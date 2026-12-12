//! `lambda convert`: read a term in one format and write it in another.

use clap::Args;

use crate::error::Error;
use crate::help::wrap;
use crate::status::ExitStatus;
use crate::stream::{Destination, Streams};
use crate::term::{InputArguments, OutputArguments};

/// What `lambda convert --help` says the command is for.
#[must_use]
pub fn description() -> String {
    wrap(
        "Read a term in one format and write it in another.\n\n\
         The term is read into a store, where equal subterms exist once, and written \
         from there: every format converts to every other. Bound variables are named \
         afresh, by how deeply their binders are nested, so two terms that differ only \
         in their names are written alike.",
    )
}

/// The command line of `lambda convert`.
#[derive(Args, Debug)]
#[command(after_help = "Example:\n\
                  \x20\x20$ lambda convert --to blc 'λf x. f (f x)'\n\
                  \x20\x200000011100111010")]
pub struct Arguments {
    /// Where the term comes from.
    #[command(flatten)]
    pub input: InputArguments,

    /// How and where it is written.
    #[command(flatten)]
    pub output: OutputArguments,
}

/// Carries out `lambda convert`.
///
/// # Errors
///
/// Fails if the term cannot be read, is longer than a limit allows, or
/// cannot be written.
pub fn run(arguments: &Arguments, streams: &mut Streams<'_>) -> Result<ExitStatus, Error> {
    // What is wrong with the options is said before anything is read.
    let notation = arguments.output.notation(&arguments.input.free_variables()?)?;
    let loaded = arguments.input.load(streams.input)?;
    let store = &loaded.workspace.store;
    // A term over its limit is refused before the file is touched.
    notation.check(store, loaded.term)?;
    let mut destination = Destination::open(arguments.output.output.as_deref(), streams.output)?;
    notation.write_line(store, loaded.term, &mut destination)?;
    destination.finish()?;
    Ok(ExitStatus::Success)
}
