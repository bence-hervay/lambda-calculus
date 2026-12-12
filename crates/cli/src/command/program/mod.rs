//! `lambda program`: programs of the small imperative language of the
//! library, run natively and as lambda terms.
//!
//! | file       | command                | what it does                                    |
//! |------------|------------------------|-------------------------------------------------|
//! | `run.rs`   | `lambda program run`   | a program run natively and as a term, compared  |
//! | `print.rs` | `lambda program print` | a program as the printer writes it              |
//! | `term.rs`  | `lambda program term`  | a program compiled to a closed term             |
//! | `error.rs` | —                      | what can be wrong with a program or its inputs  |

mod error;
mod print;
mod run;
mod term;

use std::fmt;
use std::io::Read;
use std::path::PathBuf;
use std::str::FromStr;

use clap::{Args, Subcommand};
use lambda_library::components::control::imperative::text::{self, NamedProgram};
use lambda_library::components::control::imperative::{Arithmetic, Kind, Numbers, SlotValue};
use lambda_library::components::control::state::store::{StoreValue, TupleTree};

pub use self::error::{InProgram, ProgramError};
pub use self::run::Only;
use crate::choice::choice;
use crate::error::Error;
use crate::help::wrap;
use crate::status::ExitStatus;
use crate::stream::{Source, Streams, read_source};

/// What `lambda program --help` says the command is for.
#[must_use]
pub fn description() -> String {
    wrap(
        "Run, print and compile programs of the small imperative language of the library.\n\n\
         A program names its variables, which hold numbers, and then assigns to them, \
         tests them with if and while, and leaves blocks early:\n\n\
         \x20 variables n, r\n\
         \x20 r := 1\n\
         \x20 while n != 0 { r := r * n; n := n - 1 }\n\n\
         Variables named after `arrays` hold arrays of numbers, read and written an \
         element at a time, a[i] and a[i] := e; an element never written is zero.\n\n\
         The library runs a program natively, and compiles it to one closed lambda term \
         on a store of all its variables, which the machine reduces to the store the \
         program ends with. The numbers are natural numbers or integers, as --numbers \
         says; the examples in the help are the programs of the library, in \
         crates/library/src/components/control/imperative/programs.",
    )
}

/// The command line of `lambda program`.
#[derive(Args, Debug)]
#[command(subcommand_required = true, arg_required_else_help = true)]
pub struct Arguments {
    /// What to do with the program.
    #[command(subcommand)]
    pub command: Command,
}

/// A subcommand of `lambda program`.
#[derive(Subcommand, Debug)]
pub enum Command {
    /// Run a program natively and as a term, and compare the stores they end with
    #[command(long_about = run::description())]
    Run(run::Arguments),
    /// Read a program and write it back as the library writes programs
    #[command(long_about = print::description())]
    Print(print::Arguments),
    /// Compile a program to a closed lambda term and write the term
    #[command(long_about = term::description())]
    Term(term::Arguments),
}

/// Carries out `lambda program`.
///
/// # Errors
///
/// Fails with the first thing that stops the subcommand.
pub fn run(arguments: &Arguments, streams: &mut Streams<'_>) -> Result<ExitStatus, Error> {
    match &arguments.command {
        Command::Run(arguments) => run::run(arguments, streams),
        Command::Print(arguments) => print::run(arguments, streams),
        Command::Term(arguments) => term::run(arguments, streams),
    }
}

/// Where a program comes from and what its numbers are: the same on every
/// subcommand.
#[derive(Args, Clone, Debug)]
pub struct ProgramArguments {
    /// The file the program is in, or `-` for standard input
    #[arg(value_name = "FILE")]
    pub file: PathBuf,

    /// What the variables hold: natural numbers, where subtraction stops at zero, or integers
    #[arg(
        long,
        value_name = "NUMBERS",
        default_value_t = Numbers::Natural,
        value_parser = choice::<Numbers>(Numbers::NAMES),
        help_heading = "Program"
    )]
    pub numbers: Numbers,
}

impl ProgramArguments {
    /// Reads the program, with the numbers of `N`.
    ///
    /// # Errors
    ///
    /// Fails if it cannot be read, is not UTF-8 text, or is no program.
    fn read<N: Arithmetic>(&self, input: &mut dyn Read) -> Result<NamedProgram<N>, Error> {
        let Source { origin, bytes } = read_source(&self.file, input)?;
        let text = match String::from_utf8(bytes) {
            Ok(text) => text,
            Err(error) => {
                let offset = error.utf8_error().valid_up_to();
                return Err(ProgramError::NotText { origin, offset }.into());
            }
        };
        match text::parse::<N>(&text) {
            Ok(program) => Ok(program),
            Err(error) => {
                let numbers = self.numbers;
                Err(ProgramError::Parse(Box::new(InProgram { origin, text, error, numbers }))
                    .into())
            }
        }
    }
}

/// A value given to a variable on the command line: `NAME=VALUE`, where
/// the value of an array is its elements in brackets, `a=[3,1,2]`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Input {
    /// The name of the variable.
    pub name: String,
    /// The value, as it was written: it is read once the numbers are known.
    pub value: String,
}

impl FromStr for Input {
    type Err = String;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        match text.split_once('=') {
            Some((name, value)) => Ok(Self { name: name.to_owned(), value: value.to_owned() }),
            None => Err(format!("expected NAME=VALUE, such as n=20, and found {text:?}")),
        }
    }
}

impl fmt::Display for Input {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}={}", self.name, self.value)
    }
}

/// The store `program` starts on: every variable named in `inputs` holds
/// the value given, and every other zero or the array of no elements.
///
/// # Errors
///
/// Fails at the first value that is no number of `N`, or no array of them
/// where the variable holds an array, and then at the first name that is
/// no variable of the program or is given twice.
fn start<N: Arithmetic>(
    program: &NamedProgram<N>,
    inputs: &[Input],
) -> Result<StoreValue<SlotValue<N::Value>, TupleTree>, Error> {
    let mut values = Vec::with_capacity(inputs.len());
    for input in inputs {
        // A name of no variable is read as a number, and refused below.
        let variable = program.names().variable(&input.name);
        let kind = variable
            .map_or(Kind::Number, |variable| program.program().kinds()[variable.position()]);
        let name = input.name.clone();
        let value = match kind {
            Kind::Number => text::parse_value::<N>(&input.value)
                .map(SlotValue::Number)
                .map_err(|error| ProgramError::Value { name, error }),
            Kind::Array => text::parse_array::<N>(&input.value)
                .map(SlotValue::Array)
                .map_err(|error| ProgramError::Array { name, error }),
        };
        values.push((input.name.as_str(), value?));
    }
    program.start(values).map_err(|error| ProgramError::Input(error).into())
}
