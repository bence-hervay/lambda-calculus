//! `lambda library`: the standard library of typed components.
//!
//! | file       | command                | what it does                               |
//! |------------|------------------------|--------------------------------------------|
//! | `list.rs`  | `lambda library list`  | every component with its type and its size |
//! | `show.rs`  | `lambda library show`  | one component as a term, spliced or linked |
//! | `draw.rs`  | `lambda library draw`  | one component as a diagram                 |
//! | `costs.rs` | `lambda library costs` | measured costs of arithmetic               |
//! | `laws.rs`  | `lambda library laws`  | the laws the costs are held to             |

mod costs;
mod draw;
mod laws;
mod list;
mod show;

use clap::{Args, Subcommand};
use lambda_library::StandardLibrary;
use lambda_library::{Catalogue, Library};
use lambda_term::TermId;

use crate::error::Error;
use crate::help::wrap;
use crate::status::ExitStatus;
use crate::stream::Streams;

/// What `lambda library --help` says the command is for.
#[must_use]
pub fn description() -> String {
    wrap(
        "List, show and draw the components of the standard library.\n\n\
         The library is a collection of closed lambda terms with types: booleans, \
         pairs, lists, Church and binary numerals and what computes with them. Every \
         component has a name; with --library the other commands accept those names \
         in named text.",
    )
}

/// The command line of `lambda library`.
#[derive(Args, Debug)]
#[command(subcommand_required = true, arg_required_else_help = true)]
pub struct Arguments {
    /// What to do with the library.
    #[command(subcommand)]
    pub command: Command,
}

/// A subcommand of `lambda library`.
#[derive(Subcommand, Debug)]
pub enum Command {
    /// List every component with its type and its size
    #[command(long_about = list::description())]
    List(list::Arguments),
    /// Write one component as a term
    #[command(long_about = show::description())]
    Show(show::Arguments),
    /// Draw one component as a Tromp diagram
    #[command(long_about = draw::description())]
    Draw(draw::Arguments),
    /// Measure what arithmetic costs on Church and on binary numerals
    #[command(long_about = costs::description())]
    Costs(costs::Arguments),
    /// List the laws that the costs of the components are held to
    #[command(long_about = laws::description())]
    Laws(laws::Arguments),
}

/// Carries out `lambda library`.
///
/// # Errors
///
/// Fails with the first thing that stops the subcommand.
pub fn run(arguments: &Arguments, streams: &mut Streams<'_>) -> Result<ExitStatus, Error> {
    match &arguments.command {
        Command::List(arguments) => list::run(arguments, streams),
        Command::Show(arguments) => show::run(arguments, streams),
        Command::Draw(arguments) => draw::run(arguments, streams),
        Command::Costs(arguments) => costs::run(arguments, streams),
        Command::Laws(arguments) => laws::run(arguments, streams),
    }
}

/// The standard library, and the term of the component called `name`.
///
/// # Errors
///
/// Fails if the library has no component of that name.
fn component(name: &str) -> Result<(Library, TermId), Error> {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let catalogue = Catalogue::new(&mut library, &components.listing());
    let term = catalogue.entry(name).map(|entry| entry.term);
    match term {
        Some(term) => Ok((library, term)),
        None => Err(Error::UnknownComponent(name.to_owned())),
    }
}
