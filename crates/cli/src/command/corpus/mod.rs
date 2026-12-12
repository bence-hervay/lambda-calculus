//! `lambda corpus`: terms with known normal forms, as a self-test.
//!
//! | file       | command              | what it does                                    |
//! |------------|----------------------|-------------------------------------------------|
//! | `suite.rs` |                      | the suites of `lambda-corpus` under one roof    |
//! | `list.rs`  | `lambda corpus list` | the suites and how many cases each has          |
//! | `run.rs`   | `lambda corpus run`  | an engine checked against the cases of suites   |

mod list;
mod run;
mod suite;

use clap::{Args, Subcommand};

pub use self::suite::Suite;
use crate::error::Error;
use crate::help::wrap;
use crate::status::ExitStatus;
use crate::stream::Streams;

/// What `lambda corpus --help` says the command is for.
#[must_use]
pub fn description() -> String {
    wrap(
        "List the corpus of terms with known normal forms, and check an engine \
         against it.\n\n\
         The corpus is built into the command. A suite is a collection of cases on \
         one subject; a case is a term together with its normal form, or with the \
         statement that it has none.",
    )
}

/// The command line of `lambda corpus`.
#[derive(Args, Debug)]
#[command(subcommand_required = true, arg_required_else_help = true)]
pub struct Arguments {
    /// What to do with the corpus.
    #[command(subcommand)]
    pub command: Command,
}

/// A subcommand of `lambda corpus`.
#[derive(Subcommand, Debug)]
pub enum Command {
    /// List the suites and how many cases each has
    #[command(long_about = list::description())]
    List(list::Arguments),
    /// Reduce the cases of suites with an engine and report which pass
    #[command(long_about = run::description())]
    Run(run::Arguments),
}

/// Carries out `lambda corpus`.
///
/// # Errors
///
/// Fails with the first thing that stops the subcommand.
pub fn run(arguments: &Arguments, streams: &mut Streams<'_>) -> Result<ExitStatus, Error> {
    match &arguments.command {
        Command::List(arguments) => list::run(arguments, streams),
        Command::Run(arguments) => run::run(arguments, streams),
    }
}
