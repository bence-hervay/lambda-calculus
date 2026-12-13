//! `lambda run`: a program applied to bytes in the convention of binary
//! lambda calculus, and the bytes its normal form stands for.
//!
//! | file       | what it does                                      |
//! |------------|---------------------------------------------------|
//! | `error.rs` | what can be wrong with the bytes a program writes |

mod error;

use std::path::{Path, PathBuf};

use clap::Args;
use lambda_syntax::blc::stream;

pub use self::error::RunError;
use crate::choice::choice;
use crate::engine::{EngineArguments, Run, Task};
use crate::error::Error;
use crate::help::wrap;
use crate::limit::Limit;
use crate::report::Value;
use crate::status::ExitStatus;
use crate::stream::{STANDARD_STREAM, Streams, read_source};
use crate::term::{InputArguments, TermFormat};

/// What `lambda run --help` says the command is for.
#[must_use]
pub fn description() -> String {
    wrap(
        "Apply a program to bytes and write the bytes it reduces to.\n\n\
         The program is a closed term, given as an argument or in a file, in binary lambda \
         calculus as the characters 0 and 1 unless --from says otherwise. Its input is the bytes of --input, or of standard \
         input, as John Tromp writes them for the byte-oriented form of binary lambda \
         calculus: every byte a list of its eight bits, the most significant first, the \
         bit 0 the term λx y. x and the bit 1 λx y. y, a list made of pairs λz. z head \
         tail and ending in λx y. y, and the bytes a list of such lists. The program \
         applied to that list is reduced to its normal form, which must be a list of \
         bytes of the same kind, and those bytes are written to standard output.\n\n\
         The whole output is reduced before any of it is written. A program runs until \
         it ends, as under any interpreter, unless --fuel bounds its beta-steps; --read-back \
         bounds the steps, and so the nodes, the machine may take reading the output \
         back. A run that stops at either writes nothing, says so on standard error and \
         exits with status 3; an output that is no list of bytes is refused, with the \
         byte and the bit at which it stops being one.",
    )
}

/// The command line of `lambda run`.
#[derive(Args, Debug)]
#[command(after_help = "Example:\n\
                  \x20\x20$ lambda run --from named 'λinput. input' --input hello.text\n\
                  \x20\x20hello")]
pub struct Arguments {
    /// The program; without it, --file says where it is
    #[arg(value_name = "PROGRAM", conflicts_with = "file", help_heading = "The program")]
    pub program: Option<String>,

    /// Read the program from this file; `-` is standard input
    #[arg(short, long, value_name = "PATH", help_heading = "The program")]
    pub file: Option<PathBuf>,

    /// The format the program is given in
    #[arg(
        long,
        value_name = "FORMAT",
        default_value_t = TermFormat::Blc,
        value_parser = choice::<TermFormat>(TermFormat::NAMES),
        help_heading = "The program"
    )]
    pub from: TermFormat,

    /// Let a program in named text use the names of the standard library
    #[arg(long, help_heading = "The program")]
    pub library: bool,

    /// Read the bytes the program is applied to from this file, not standard input
    #[arg(short, long, value_name = "PATH", help_heading = "The input")]
    pub input: Option<PathBuf>,

    /// Which engine reduces it.
    #[command(flatten)]
    pub engine: EngineArguments,

    /// The most beta-steps the run may take, or `unlimited`, the default
    #[arg(long, value_name = "STEPS", help_heading = "Reduction")]
    pub fuel: Option<Limit>,

    /// Write what the run cost on standard error
    #[arg(long, help_heading = "Output")]
    pub metrics: bool,
}

/// Carries out `lambda run`.
///
/// # Errors
///
/// Fails if the options do not fit together, if the program or the input
/// cannot be read, if the program is no closed term, and if the term the
/// program reduces to is no list of bytes. Running out of fuel or of
/// reading back is no error: it is the status [`ExitStatus::Unfinished`].
pub fn run(arguments: &Arguments, streams: &mut Streams<'_>) -> Result<ExitStatus, Error> {
    let selection = arguments.engine.selection()?;
    if !selection.reaches_normal_forms() {
        return Err(Error::usage(format!(
            "the {selection} stops before the normal form, and the output of a program is its \
             normal form; choose a strategy that reduces everywhere"
        )));
    }
    let standard = Path::new(STANDARD_STREAM);
    let input_path = arguments.input.as_deref().unwrap_or(standard);
    if arguments.program.is_none() && arguments.file.is_none() {
        return Err(Error::usage(
            "the program is given as an argument or with --file: standard input is its input",
        ));
    }
    if arguments.file.as_deref() == Some(standard) && input_path == standard {
        return Err(Error::usage(
            "the program and its input cannot both come from standard input: give the input \
             with --input",
        ));
    }
    let task = Task::new(selection, Some(arguments.fuel.unwrap_or(Limit::Unlimited)));
    let program = InputArguments {
        term: arguments.program.clone(),
        file: arguments.file.clone(),
        from: arguments.from,
        free: Vec::new(),
        free_depth: None,
        library: arguments.library,
    };
    let mut loaded = program.load(streams.input)?;
    let input = read_source(input_path, streams.input)?;
    let store = &mut loaded.workspace.store;
    let bytes = stream::encode(&input.bytes, store);
    let applied = store.app(loaded.term, bytes);
    let run = task.reduce(store, applied, None)?;
    if arguments.metrics {
        let mut report = task.record(&Value::text(Limit::UNLIMITED));
        report.push("outcome", Value::text(run.ending.name()));
        for (key, value) in run.metrics.record().fields() {
            report.push(key.clone(), value.clone());
        }
        report.write_text(streams.aside()?, "")?;
    }
    if let Some(note) = run.note("nothing is written") {
        streams.note(format_args!("{note}"))?;
        return Ok(ExitStatus::Unfinished);
    }
    let output = written(&loaded.workspace.store, &run)?;
    streams.output.write_all(&output)?;
    streams.output.flush()?;
    Ok(ExitStatus::Success)
}

/// The bytes the finished run's term stands for.
fn written(store: &lambda_term::TermStore, run: &Run) -> Result<Vec<u8>, RunError> {
    stream::decode(store, run.term).map_err(RunError::NotBytes)
}
