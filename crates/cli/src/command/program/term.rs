//! `lambda program term`: a program compiled to a closed lambda term.

use clap::Args;
use lambda_library::StandardLibrary;
use lambda_library::components::control::imperative::{
    Arithmetic, Assignment, CompileOptions, ExecuteError, Numbers, applied_with, compile_with,
};
use lambda_library::typed::Typed;
use lambda_library::typed::number::{Binary, Signed};

use super::{Input, ProgramArguments, ProgramError, start};
use crate::choice::choice;
use crate::error::Error;
use crate::help::wrap;
use crate::status::ExitStatus;
use crate::stream::{Destination, Streams};
use crate::term::{FreeVariables, OutputArguments};

/// What `lambda program term --help` says the command is for.
#[must_use]
pub fn description() -> String {
    wrap(
        "Compile a program to one closed lambda term and write it, in any format.\n\n\
         The term takes the store of the program's variables, a tuple of them or, for more \
         than four, a tree of tuples of four, and reduces to the store the program ends with; the numbers in it are the \
         library's binary numerals, or integers built of them. With --applied it is applied \
         to the store the program starts on, every variable zero except those given a value \
         as NAME=VALUE, so that its normal form is the end store: `lambda reduce` arrives \
         at it, and `lambda program run` reads it back.\n\n\
         The components of the library the program is built of are spliced in wherever it \
         uses them. With --linked, a definition is written once instead, bound by a lambda \
         around the term wherever that makes the term shorter, as `lambda library show \
         --linked` does.",
    )
}

/// The command line of `lambda program term`.
#[derive(Args, Debug)]
#[command(after_help = "Example:\n\
                  \x20\x20$ lambda program term factorial.imp --lambda backslash | head -c 80\n\
                  \x20\x20(\\a b c. b (a c)) ((\\a b c d. (\\e. a e (b e d)) (c d)) (\\a b. (\\c. (\\d. d d) (\\d")]
pub struct Arguments {
    /// The program and its numbers.
    #[command(flatten)]
    pub program: ProgramArguments,

    /// With --applied, the value a variable starts with, as NAME=VALUE
    #[arg(value_name = "NAME=VALUE", requires = "applied")]
    pub inputs: Vec<Input>,

    /// Apply the term to the store the program starts on
    #[arg(long, help_heading = "Program")]
    pub applied: bool,

    /// How the compiled program assigns: forcing every value it stores, or not
    #[arg(
        long,
        value_name = "ASSIGNMENT",
        default_value_t = Assignment::Strict,
        value_parser = choice::<Assignment>(Assignment::NAMES),
        help_heading = "Program"
    )]
    pub assignment: Assignment,

    /// Bind the definitions it uses by lambdas around it, where that is shorter
    #[arg(long, help_heading = "Program")]
    pub linked: bool,

    /// How and where the term is written.
    #[command(flatten)]
    pub output: OutputArguments,
}

/// Carries out `lambda program term`.
///
/// # Errors
///
/// Fails if the program or a value cannot be read, if the term is longer
/// than a limit allows, or if it cannot be written.
pub fn run(arguments: &Arguments, streams: &mut Streams<'_>) -> Result<ExitStatus, Error> {
    match arguments.program.numbers {
        Numbers::Natural => write::<Binary>(arguments, streams),
        Numbers::Integer => write::<Signed>(arguments, streams),
    }
}

/// Compiles the program, read with the numbers of `N`, and writes it.
fn write<N: Arithmetic>(
    arguments: &Arguments,
    streams: &mut Streams<'_>,
) -> Result<ExitStatus, Error> {
    // The term is closed.
    let notation = arguments.output.notation(&FreeVariables::default())?;
    let program = arguments.program.read::<N>(streams.input)?;
    let options = CompileOptions { assignment: arguments.assignment };
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let compiled = if arguments.applied {
        let start = start(&program, &arguments.inputs)?;
        applied_with(program.program(), &mut library, &start, options)
    } else {
        compile_with(program.program(), &mut library, options).map(Typed::term)
    };
    let term = compiled.map_err(|error| ProgramError::Execute(ExecuteError::Load(error)))?;
    let term =
        if arguments.linked { library.link_with(term, notation.link_options()).term } else { term };
    let store = library.store();
    // A term over its limit is refused before the file is touched.
    notation.check(store, term)?;
    let mut destination = Destination::open(arguments.output.output.as_deref(), streams.output)?;
    notation.write_line(store, term, &mut destination)?;
    destination.finish()?;
    Ok(ExitStatus::Success)
}
