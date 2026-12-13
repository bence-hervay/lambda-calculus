//! `lambda library show`: one component as a term.

use clap::Args;

use super::component;
use crate::error::Error;
use crate::help::wrap;
use crate::status::ExitStatus;
use crate::stream::{Destination, Streams};
use crate::term::{FreeVariables, OutputArguments};

/// What `lambda library show --help` says the command is for.
#[must_use]
pub fn description() -> String {
    wrap(
        "Write one component of the standard library as a term, in any format.\n\n\
         A component that uses others has their terms spliced in wherever it mentions \
         them: it is what its name stands for in named text with --library. With \
         --linked, a definition is written once instead, bound by a lambda around the \
         term, (λd. term) definition, wherever that makes the term shorter: in nodes when \
         it is written as text, and in bits in binary lambda calculus, whose linked \
         encoding is never longer than the spliced one. The linked term has the same \
         normal form.",
    )
}

/// The command line of `lambda library show`.
#[derive(Args, Debug)]
#[command(after_help = "Example:\n\
                  \x20\x20$ lambda library show church_add\n\
                  \x20\x20λa b c d. a c (b c d)")]
pub struct Arguments {
    /// The name of the component, as `lambda library list` shows it
    #[arg(value_name = "NAME")]
    pub name: String,

    /// Bind the definitions it uses by lambdas around it, where that is shorter
    #[arg(long)]
    pub linked: bool,

    /// How and where the term is written.
    #[command(flatten)]
    pub output: OutputArguments,
}

/// Carries out `lambda library show`.
///
/// # Errors
///
/// Fails if there is no such component, if its term is longer than a
/// limit allows, or if it cannot be written.
pub fn run(arguments: &Arguments, streams: &mut Streams<'_>) -> Result<ExitStatus, Error> {
    // The components are closed terms.
    let notation = arguments.output.notation(&FreeVariables::default())?;
    let (mut library, term) = component(&arguments.name)?;
    let term = match arguments.linked {
        true => library.link_with(term, notation.link_options()).term,
        false => term,
    };
    let store = library.store();
    // A term over its limit is refused before the file is touched.
    notation.check(store, term)?;
    let mut destination = Destination::open(arguments.output.output.as_deref(), streams.output)?;
    notation.write_line(store, term, &mut destination)?;
    destination.finish()?;
    Ok(ExitStatus::Success)
}
