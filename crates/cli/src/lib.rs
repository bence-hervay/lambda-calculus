//! The `lambda` command: a pipeline for lambda terms that is driven from
//! the shell.
//!
//! ```text
//! lambda convert   read a term in one format and write it in another
//! lambda reduce    reduce a term, with a choice of engine, a limit and a trace
//! lambda diagram   draw a term as a Tromp diagram
//! lambda frames    draw the terms of a reduction, one picture per step
//! lambda measure   the sizes of a term, and what reducing it costs
//! lambda library   the standard library of typed components
//! lambda corpus    terms with known normal forms, as a self-test
//! lambda program   programs of a small imperative language, natively and as terms
//! lambda tokens    bytes to the tokens of a vocabulary and back, natively and as terms
//! lambda run       a program applied to bytes, writing the bytes it reduces to
//! ```
//!
//! The crate is a library with a thin `main`. Everything goes through
//! [`run`], which takes the arguments and the three streams and returns the
//! [`ExitStatus`], so every command can be driven in-process:
//!
//! ```
//! let mut output = Vec::new();
//! let mut error = Vec::new();
//! let status = lambda_cli::run(
//!     ["lambda", "reduce", "(λx. x x) (λy. y)"],
//!     &mut std::io::empty(),
//!     &mut output,
//!     &mut error,
//! );
//! assert_eq!(status, lambda_cli::ExitStatus::Success);
//! assert_eq!(String::from_utf8(output).unwrap(), "λa. a\n");
//! assert!(error.is_empty());
//! ```
//!
//! # Layout
//!
//! | module           | what it holds                                                     |
//! |------------------|-------------------------------------------------------------------|
//! | [`command_line`] | the command line: the subcommands and their help                  |
//! | [`command`]      | one directory per subcommand                                      |
//! | [`term`]         | reading and writing terms: every call into `lambda-syntax`        |
//! | [`engine`]       | choosing and running an engine: every call into `lambda-reduce`   |
//! | [`picture`]      | drawing terms: every call into `lambda-diagram`                   |
//! | [`report`]       | aligned text and JSON for what a command has found out            |
//! | [`error`]        | the one error of the crate and how it is told                     |
//! | [`status`]       | the exit statuses                                                 |
//! | [`stream`]       | the streams of a run, and files that stand in for standard output |
//! | [`limit`]        | limits as they are typed: a number, or `unlimited`                |
//! | [`help`]         | help texts wrapped to fit a terminal                              |
//! | [`choice`]       | named options as values of arguments                              |
//!
//! # Conventions of the command line
//!
//! * A term comes from an argument, from `--file`, or from standard input,
//!   in the format `--from` names.
//! * Results go to standard output, or to `--output`. Problems and notes go
//!   to standard error and never mix with results.
//! * Whatever a script might read comes as aligned text and, with
//!   `--json`, as one JSON document with the same facts under the same
//!   names.
//! * Every limit has a finite default and accepts `unlimited`.
//! * The exit status says what kind of end the run came to: see
//!   [`ExitStatus`].

pub mod choice;
pub mod command;
pub mod command_line;
pub mod engine;
pub mod error;
pub mod help;
pub mod limit;
pub mod picture;
pub mod report;
pub mod status;
pub mod stream;
pub mod term;

use std::ffi::OsString;
use std::io::{Read, Write};

use clap::Parser;

pub use crate::error::Error;
pub use crate::status::ExitStatus;
use crate::stream::Streams;

/// Runs the command: `arguments` as the process received them, the name
/// of the program first, on the given streams.
///
/// Nothing here touches the streams of the process, so a test hands over
/// buffers and reads what a user would have seen. The output is flushed
/// before the function returns.
pub fn run<Arguments, Argument>(
    arguments: Arguments,
    input: &mut dyn Read,
    output: &mut dyn Write,
    error: &mut dyn Write,
) -> ExitStatus
where
    Arguments: IntoIterator<Item = Argument>,
    Argument: Into<OsString> + Clone,
{
    let command_line = match command_line::CommandLine::try_parse_from(arguments) {
        Ok(command_line) => command_line,
        Err(problem) => return report_parse(&problem, output, error),
    };
    let mut streams = Streams { input, output, error };
    let outcome = command_line.command.run(&mut streams);
    // Whatever was written is delivered before anything is said about it:
    // on a terminal a trace is followed by the problem that ended it.
    let delivered = streams.output.flush();
    let outcome = outcome.and_then(|status| {
        delivered?;
        Ok(status)
    });
    match outcome {
        Ok(status) => status,
        Err(problem) => {
            if !problem.is_closed_pipe() {
                // If standard error is gone too there is nobody left to tell.
                let _ = writeln!(streams.error, "error: {problem}");
            }
            problem.status()
        }
    }
}

/// Tells what clap made of the command line: the help or the version the
/// user asked for, on the output, or what is wrong with the arguments, on
/// the error stream.
fn report_parse(
    problem: &clap::Error,
    output: &mut dyn Write,
    error: &mut dyn Write,
) -> ExitStatus {
    // Rendered without styling: the streams here need not be terminals.
    let message = problem.render().to_string();
    if problem.use_stderr() {
        let _ = error.write_all(message.as_bytes());
        ExitStatus::Usage
    } else {
        match output.write_all(message.as_bytes()).and_then(|()| output.flush()) {
            Ok(()) => ExitStatus::Success,
            Err(_) => ExitStatus::InputOutput,
        }
    }
}

/// The README's examples, compiled and run as doctests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
