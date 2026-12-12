//! `lambda reduce`: reduce a term and write the term the reduction arrives
//! at.
//!
//! | file       | what it does                                             |
//! |------------|----------------------------------------------------------|
//! | `text.rs`  | the result, the trace and the metrics as lines of text   |
//! | `json.rs`  | the same as one JSON document                            |

mod json;
mod text;

use std::io::Write;

use clap::Args;

use crate::engine::{Engine, EngineArguments, Interval, Outcome, Run, Task, outcome_name};
use crate::error::Error;
use crate::help::{with_default, wrap};
use crate::limit::Limit;
use crate::report::Value;
use crate::status::ExitStatus;
use crate::stream::{Streams, write_note};
use crate::term::{InputArguments, Loaded, Notation, OutputArguments};

/// What `lambda reduce --help` says the command is for.
#[must_use]
pub fn description() -> String {
    wrap(
        "Reduce a term and write the term the reduction arrives at.\n\n\
         The machine is the fast engine: it shares the work on every argument and \
         arrives at the normal form whenever there is one. The stepper contracts one \
         redex at a time in the order of a strategy, and the specification is the \
         textbook definition, for small terms. Reduction need not end, so every run \
         has fuel, a number of beta-steps. A run that uses it up writes the term it \
         has reached, says so on standard error and exits with status 3.\n\n\
         With --trace every term on the way is written on a line of its own, after the \
         number of beta-steps that led to it. The stepper also says which redex it \
         contracts next; a redex that uses variables bound outside it is written as a \
         term of its own, with names of its own for those variables.",
    )
}

/// The command line of `lambda reduce`.
#[derive(Args, Debug)]
#[command(after_help = "Example:\n\
                  \x20\x20$ lambda reduce --engine stepper --trace '(λx. x x) ((λy. y) (λy. y))'\n\
                  \x20\x200: (λa. a a) ((λa. a) (λa. a))\n\
                  \x20\x20\x20\x20\x20redex (λa. a a) ((λa. a) (λa. a))\n\
                  \x20\x201: (λa. a) (λa. a) ((λa. a) (λa. a))\n\
                  \x20\x20\x20\x20\x20redex (λa. a) (λa. a)\n\
                  \x20\x202: (λa. a) ((λa. a) (λa. a))\n\
                  \x20\x20\x20\x20\x20redex (λa. a) ((λa. a) (λa. a))\n\
                  \x20\x203: (λa. a) (λa. a)\n\
                  \x20\x20\x20\x20\x20redex (λa. a) (λa. a)\n\
                  \x20\x204: λa. a")]
pub struct Arguments {
    /// Where the term comes from.
    #[command(flatten)]
    pub input: InputArguments,

    /// Which engine reduces it.
    #[command(flatten)]
    pub engine: EngineArguments,

    /// How many beta-steps the run may take.
    #[arg(long, value_name = "STEPS", help = fuel_help(), help_heading = "Reduction")]
    pub fuel: Option<Limit>,

    /// Write every term the reduction passes through, not only the last
    #[arg(long, help_heading = "Reduction")]
    pub trace: bool,

    /// With --trace, write a term only after every so many beta-steps.
    #[arg(
        long,
        value_name = "STEPS",
        requires = "trace",
        help = with_default(
            "With --trace, write a term only after every so many beta-steps",
            Interval::EVERY_STEP
        ),
        help_heading = "Reduction"
    )]
    pub every: Option<Interval>,

    /// Write what the run cost after its result
    #[arg(long, help_heading = "Output")]
    pub metrics: bool,

    /// Write one JSON document: the result, the metrics, and the trace if asked for
    #[arg(long, conflicts_with = "output", help_heading = "Output")]
    pub json: bool,

    /// How and where the term is written.
    #[command(flatten)]
    pub output: OutputArguments,
}

/// The help of `--fuel`, with the defaults the engines really have.
fn fuel_help() -> String {
    with_default("The most beta-steps the run may take, or `unlimited`", Engine::default_fuels())
}

/// Carries out `lambda reduce`.
///
/// # Errors
///
/// Fails if the term cannot be read, if a term to be written is longer
/// than a limit allows, or if the output cannot be written. Running out of
/// fuel is no error: it is the status [`ExitStatus::Unfinished`].
pub fn run(arguments: &Arguments, streams: &mut Streams<'_>) -> Result<ExitStatus, Error> {
    // What is wrong with the options is said before anything is read.
    let task = Task::new(arguments.engine.selection()?, arguments.fuel);
    let notation = arguments.output.notation(&arguments.input.free_variables()?)?;
    let among_text = arguments.trace || arguments.metrics || arguments.json;
    if among_text && !notation.format().is_text() {
        return Err(Error::usage(format!(
            "a term in {} is bytes and cannot be written among lines of text; \
             leave out --trace, --metrics and --json, or choose another format",
            notation.format()
        )));
    }
    let every = arguments.trace.then(|| arguments.every.unwrap_or(Interval::EVERY_STEP));
    let mut loaded = arguments.input.load(streams.input)?;

    let run = if arguments.json {
        json::reduce(&task, every, &notation, &mut loaded, streams)?
    } else {
        let path = arguments.output.output.as_deref();
        text::reduce(&task, every, arguments.metrics, &notation, &mut loaded, path, streams)?
    };
    Ok(match run.outcome {
        Outcome::Finished => ExitStatus::Success,
        Outcome::OutOfFuel => {
            streams.note(format_args!(
                "out of fuel after {} beta-steps: the reduction is not finished, and the term \
                 written is the one it had reached; --fuel sets the limit",
                run.metrics.beta_steps()
            ))?;
            ExitStatus::Unfinished
        }
    })
}

/// The outcome of a run.
fn outcome(run: &Run) -> Value {
    Value::text(outcome_name(run.outcome))
}

/// Whether the term a run arrived at can be written within the limits of
/// `notation`. The term a run was stopped at need not be the size of
/// anything the user asked for: if it is over a limit that is told on
/// `error`, and the run is still reported.
///
/// # Errors
///
/// Fails if a run that finished arrived at a term over a limit.
fn fits(
    notation: &Notation,
    loaded: &Loaded,
    run: &Run,
    error: &mut dyn Write,
) -> Result<bool, Error> {
    match (notation.check(&loaded.workspace.store, run.term), run.outcome) {
        (Ok(()), Outcome::Finished | Outcome::OutOfFuel) => Ok(true),
        (Err(problem), Outcome::Finished) => Err(problem),
        (Err(problem), Outcome::OutOfFuel) => {
            let note = format_args!("the term the reduction had reached is not written: {problem}");
            write_note(error, note);
            Ok(false)
        }
    }
}
