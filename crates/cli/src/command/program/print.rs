//! `lambda program print`: a program as the library writes programs.

use std::io::Write;
use std::path::PathBuf;

use clap::Args;
use lambda_library::components::control::imperative::text::{self, NamedProgram};
use lambda_library::components::control::imperative::{Arithmetic, Numbers};
use lambda_library::typed::number::{Binary, Signed};

use super::ProgramArguments;
use crate::error::Error;
use crate::help::wrap;
use crate::status::ExitStatus;
use crate::stream::{Destination, Streams};

/// What `lambda program print --help` says the command is for.
#[must_use]
pub fn description() -> String {
    wrap(
        "Read a program and write it back as the library writes programs.\n\n\
         The program is written with its comments left out, a command a line, the \
         bodies indented by four spaces, and the operators spelled in ASCII: what is \
         written reads back as the same program. A program that does not read is refused \
         with the line and the place of the first problem.",
    )
}

/// The command line of `lambda program print`.
#[derive(Args, Debug)]
#[command(after_help = "Example:\n\
                  \x20\x20$ lambda program print greatest_common_divisor.imp\n\
                  \x20\x20variables a, b, t\n\
                  \n\
                  \x20\x20while b != 0 {\n\
                  \x20\x20\x20\x20\x20\x20t := a % b\n\
                  \x20\x20\x20\x20\x20\x20a := b\n\
                  \x20\x20\x20\x20\x20\x20b := t\n\
                  \x20\x20}")]
pub struct Arguments {
    /// The program and its numbers.
    #[command(flatten)]
    pub program: ProgramArguments,

    /// Write the program to this file instead of standard output
    #[arg(short, long, value_name = "PATH", help_heading = "Output")]
    pub output: Option<PathBuf>,
}

/// Carries out `lambda program print`.
///
/// # Errors
///
/// Fails if the program cannot be read, or cannot be written.
pub fn run(arguments: &Arguments, streams: &mut Streams<'_>) -> Result<ExitStatus, Error> {
    match arguments.program.numbers {
        Numbers::Natural => print::<Binary>(arguments, streams),
        Numbers::Integer => print::<Signed>(arguments, streams),
    }
}

/// Reads the program with the numbers of `N` and writes it.
fn print<N: Arithmetic>(
    arguments: &Arguments,
    streams: &mut Streams<'_>,
) -> Result<ExitStatus, Error> {
    let program: NamedProgram<N> = arguments.program.read(streams.input)?;
    // The file is created only once the program has been read.
    let mut destination = Destination::open(arguments.output.as_deref(), streams.output)?;
    destination.write_all(text::print(&program).as_bytes())?;
    destination.finish()?;
    Ok(ExitStatus::Success)
}
