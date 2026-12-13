//! The command line: the subcommands and their help.

use clap::{ArgAction, Parser, Subcommand};

use crate::command::{
    convert, corpus, diagram, frames, library, measure, program, reduce, run, tokens,
};
use crate::error::Error;
use crate::help::wrap;
use crate::status::ExitStatus;
use crate::stream::Streams;

/// The `lambda` command.
#[derive(Parser, Debug)]
#[command(
    name = "lambda",
    version,
    about = "Parse, convert, reduce, measure and draw terms of the pure untyped lambda calculus",
    long_about = wrap("Parse, convert, reduce, measure and draw terms of the pure untyped lambda \
                  calculus.\n\n\
                  A term is given as an argument, in a file (--file) or on standard input, in \
                  the named notation (λf x. f (f x), or with \\ for λ), with de Bruijn indices \
                  (λ λ 1 (1 0)) or in binary lambda calculus (0000011100111010). Results go to \
                  standard output, problems to standard error."),
    after_help = ExitStatus::help(),
    subcommand_required = true,
    arg_required_else_help = true,
    disable_help_flag = true
)]
pub struct CommandLine {
    /// What to do.
    #[command(subcommand)]
    pub command: Command,

    /// Print help
    //
    // Clap's own flag prints a summary for `-h` in which every option is
    // one long line. This one prints the whole help for both spellings,
    // on every subcommand.
    #[arg(short, long, global = true, action = ArgAction::HelpLong)]
    pub help: Option<bool>,
}

/// A subcommand of `lambda`.
#[derive(Subcommand, Debug)]
pub enum Command {
    /// Read a term in one format and write it in another
    #[command(long_about = convert::description())]
    Convert(convert::Arguments),
    /// Reduce a term and write the term the reduction arrives at
    #[command(long_about = reduce::description())]
    Reduce(reduce::Arguments),
    /// Draw a term as a Tromp diagram
    #[command(long_about = diagram::description())]
    Diagram(diagram::Arguments),
    /// Draw the terms of a reduction, one picture per step
    #[command(long_about = frames::description())]
    Frames(frames::Arguments),
    /// Report the sizes of a term and, on request, what reducing it costs
    #[command(long_about = measure::description())]
    Measure(measure::Arguments),
    /// List, show and draw the components of the standard library
    #[command(long_about = library::description())]
    Library(library::Arguments),
    /// List the corpus of terms with known normal forms, and check an engine against it
    #[command(long_about = corpus::description())]
    Corpus(corpus::Arguments),
    /// Run, print and compile programs of the small imperative language of the library
    #[command(long_about = program::description())]
    Program(program::Arguments),
    /// Encode bytes as the tokens of a vocabulary and decode them, natively and as terms
    #[command(long_about = tokens::description())]
    Tokens(tokens::Arguments),
    /// Apply a program to bytes and write the bytes it reduces to
    #[command(long_about = run::description())]
    Run(run::Arguments),
}

impl Command {
    /// Carries out the subcommand on the given streams.
    ///
    /// # Errors
    ///
    /// Fails with the first thing that stops the command.
    pub fn run(&self, streams: &mut Streams<'_>) -> Result<ExitStatus, Error> {
        match self {
            Self::Convert(arguments) => convert::run(arguments, streams),
            Self::Reduce(arguments) => reduce::run(arguments, streams),
            Self::Diagram(arguments) => diagram::run(arguments, streams),
            Self::Frames(arguments) => frames::run(arguments, streams),
            Self::Measure(arguments) => measure::run(arguments, streams),
            Self::Library(arguments) => library::run(arguments, streams),
            Self::Corpus(arguments) => corpus::run(arguments, streams),
            Self::Program(arguments) => program::run(arguments, streams),
            Self::Tokens(arguments) => tokens::run(arguments, streams),
            Self::Run(arguments) => run::run(arguments, streams),
        }
    }
}

#[cfg(test)]
mod tests {
    use clap::CommandFactory;

    use super::*;

    #[test]
    fn the_command_line_is_consistent() {
        // Clap checks, among much else, that no two options share a name
        // and that every option a conflict refers to exists.
        CommandLine::command().debug_assert();
    }
}
