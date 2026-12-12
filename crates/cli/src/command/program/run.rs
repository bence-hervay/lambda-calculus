//! `lambda program run`: a program run natively and as a term, and the two
//! ends compared.

use std::fmt;
use std::io::{self, Write};

use clap::Args;
use lambda_library::StandardLibrary;
use lambda_library::components::control::imperative::text::{self, NamedProgram, Names};
use lambda_library::components::control::imperative::{
    Arithmetic, Assignment, CompileOptions, ExecuteError, ExecuteOptions, Execution,
    Interpretation, Numbers, SlotValue, StepLimit, execute_with, interpret,
};
use lambda_library::components::control::state::store::{StoreValue, TupleTree};
use lambda_library::typed::number::{Binary, Signed};
use lambda_library::{NormalizeError, OutOfFuel};
use lambda_reduce::{Fuel, MachineOptions, Outcome};
use lambda_term::option::named_option;

use super::{Input, ProgramArguments, ProgramError, start};
use crate::choice::choice;
use crate::engine::Metrics;
use crate::error::Error;
use crate::help::{with_default, wrap};
use crate::limit::Limit;
use crate::report::{JsonWriter, Record, Value};
use crate::status::ExitStatus;
use crate::stream::Streams;

/// What `lambda program run --help` says the command is for.
#[must_use]
pub fn description() -> String {
    wrap(
        "Run a program natively and as a lambda term, and compare the stores they end with.\n\n\
         The program starts on a store in which every variable is zero and every array \
         has no elements, except those given a value as NAME=VALUE, an array as \
         NAME=[3,1,2]. Natively, the library's interpreter carries it out a step \
         at a time: an assignment, a test or a leave. As a term, the program is compiled \
         to one closed lambda term, applied to the start store as a term, and reduced on \
         the machine; the store it reduces to is read back.\n\n\
         The output is the end store, a variable a line and an array as its elements, and \
         then what each run took: the \
         steps of the native run, and the beta-steps and the rest of the machine's metrics \
         of the run as a term. If the two runs end with different stores, nothing is \
         written and the exit status is 5. A program need not end, so the native run has \
         a limit on steps and the run as a term a limit on beta-steps; a run that reaches \
         its limit is reported as unfinished, the store of the other run is written if it \
         finished, and the exit status is 3.",
    )
}

/// The command line of `lambda program run`.
#[derive(Args, Debug)]
#[command(after_help = "Example:\n\
                  \x20\x20$ lambda program run factorial.imp n=20 | head -2\n\
                  \x20\x20n  0\n\
                  \x20\x20r  2432902008176640000")]
pub struct Arguments {
    /// The program and its numbers.
    #[command(flatten)]
    pub program: ProgramArguments,

    /// The value a variable starts with, as NAME=VALUE; every other starts at zero
    #[arg(value_name = "NAME=VALUE")]
    pub inputs: Vec<Input>,

    /// How the compiled program assigns: forcing every value it stores, or not
    #[arg(
        long,
        value_name = "ASSIGNMENT",
        default_value_t = Assignment::Strict,
        value_parser = choice::<Assignment>(Assignment::NAMES),
        help_heading = "Program"
    )]
    pub assignment: Assignment,

    /// Carry out only one of the two runs, and compare nothing
    #[arg(long, value_name = "RUN", value_parser = choice::<Only>(Only::NAMES), help_heading = "Program")]
    pub only: Option<Only>,

    /// The most steps the native run may take, or `unlimited`
    #[arg(
        long,
        value_name = "STEPS",
        default_value_t = Limit::of(StepLimit::DEFAULT.get()),
        help_heading = "Limits"
    )]
    pub steps: Limit,

    /// The most beta-steps the run as a term may take, or `unlimited`
    #[arg(
        long,
        value_name = "STEPS",
        help = with_default(
            "The most beta-steps the run as a term may take, or `unlimited`",
            Limit::of(Fuel::DEFAULT.get())
        ),
        help_heading = "Limits"
    )]
    pub fuel: Option<Limit>,

    /// Write one JSON document: the end store, and each run with its metrics
    #[arg(long, help_heading = "Output")]
    pub json: bool,
}

/// One of the two runs of a program.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Only {
    /// The run of the library's interpreter.
    Native,
    /// The run of the compiled program on the machine.
    Term,
}

named_option! {
    Only: "run" {
        Native => "native",
        Term => "term",
    }
}

/// The name of the outcome of a native run that reached its limit.
const OUT_OF_STEPS: &str = "out-of-steps";

/// The most elements of an array that the end store is written with.
const MAXIMUM_ELEMENTS: u64 = 1 << 20;

/// What a variable of the end store holds, as text.
enum Held {
    /// A number in decimal.
    Number(String),
    /// The elements of an array, each in decimal.
    Array(Vec<String>),
}

impl Held {
    /// What `value` is, as text.
    ///
    /// # Errors
    ///
    /// Fails if it is an array of more than [`MAXIMUM_ELEMENTS`] elements.
    fn of<N: Arithmetic>(name: &str, value: &SlotValue<N::Value>) -> Result<Self, ProgramError> {
        match value {
            SlotValue::Number(number) => Ok(Self::Number(text::print_value::<N>(number))),
            SlotValue::Array(array) => {
                let length = array.length();
                if u64::try_from(length).map_or(true, |length| length > MAXIMUM_ELEMENTS) {
                    return Err(ProgramError::ArrayTooLong {
                        name: name.to_owned(),
                        length: length.to_string(),
                        maximum: MAXIMUM_ELEMENTS,
                    });
                }
                Ok(Self::Array(
                    array.elements().map(|element| text::print_value::<N>(&element)).collect(),
                ))
            }
        }
    }

    /// `value` as a message names it: as text, or as the length of an
    /// array too long to write.
    fn described<N: Arithmetic>(value: &SlotValue<N::Value>) -> String {
        match (Self::of::<N>("", value), value) {
            (Ok(held), _) => held.to_string(),
            (Err(_), SlotValue::Array(array)) => format!("an array of {} elements", array.length()),
            (Err(_), SlotValue::Number(number)) => text::print_value::<N>(number),
        }
    }
}

/// A number in decimal, and an array as its elements in brackets.
impl fmt::Display for Held {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Number(number) => formatter.write_str(number),
            Self::Array(elements) => write!(formatter, "[{}]", elements.join(", ")),
        }
    }
}

/// Carries out `lambda program run`.
///
/// # Errors
///
/// Fails if the program or a value cannot be read, if the two runs end
/// with different stores, or if the report cannot be written. A run that
/// reaches its limit is no error: it is the status
/// [`ExitStatus::Unfinished`].
pub fn run(arguments: &Arguments, streams: &mut Streams<'_>) -> Result<ExitStatus, Error> {
    match arguments.program.numbers {
        Numbers::Natural => run_with::<Binary>(arguments, streams),
        Numbers::Integer => run_with::<Signed>(arguments, streams),
    }
}

/// The two runs and their report, on the numbers of `N`.
fn run_with<N: Arithmetic>(
    arguments: &Arguments,
    streams: &mut Streams<'_>,
) -> Result<ExitStatus, Error> {
    let program = arguments.program.read::<N>(streams.input)?;
    let start = start(&program, &arguments.inputs)?;
    let runs = Runs::<N> {
        native: (arguments.only != Some(Only::Term))
            .then(|| natively(&program, &start, arguments.steps)),
        term: match arguments.only {
            Some(Only::Native) => None,
            Some(Only::Term) | None => Some(as_term(&program, &start, arguments)?),
        },
    };
    let end = runs.end(program.names())?;
    let report = Report { names: program.names(), end, runs: &runs, arguments };
    if arguments.json {
        report.write_json(streams.output)?;
    } else {
        report.write_text(streams.output)?;
    }
    let mut status = ExitStatus::Success;
    if let Some(Err(_)) = &runs.native {
        let limit = arguments.steps;
        streams.note(format_args!(
            "natively, the program did not end within {limit} steps; --steps sets the limit"
        ))?;
        status = ExitStatus::Unfinished;
    }
    if let Some(Err(OutOfFuel { fuel })) = &runs.term {
        let fuel = Limit::of(fuel.get());
        streams.note(format_args!(
            "as a term, the program did not end within {fuel} beta-steps; --fuel sets the limit"
        ))?;
        status = ExitStatus::Unfinished;
    }
    Ok(status)
}

/// The native run: its end, or the limit it reached.
fn natively<N: Arithmetic>(
    program: &NamedProgram<N>,
    start: &StoreValue<SlotValue<N::Value>, TupleTree>,
    steps: Limit,
) -> Result<Interpretation<N::Value, TupleTree>, StepLimit> {
    let limit = StepLimit::steps(steps.get());
    interpret(program.program(), start, limit).map_err(|out_of_steps| out_of_steps.limit)
}

/// The run as a term: the end, or the fuel it ran out of.
///
/// # Errors
///
/// Fails if the term does not fit the machine, or its end is not a store.
fn as_term<N: Arithmetic>(
    program: &NamedProgram<N>,
    start: &StoreValue<SlotValue<N::Value>, TupleTree>,
    arguments: &Arguments,
) -> Result<Result<Execution<N::Value, TupleTree>, OutOfFuel>, Error> {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let fuel = Fuel::steps(arguments.fuel.map_or(Fuel::DEFAULT.get(), Limit::get));
    let options = ExecuteOptions {
        compile: CompileOptions { assignment: arguments.assignment },
        machine: MachineOptions::DEFAULT,
    };
    match execute_with(program.program(), &mut library, start, fuel, options) {
        Ok(execution) => Ok(Ok(execution)),
        Err(ExecuteError::Run(NormalizeError::OutOfFuel(out_of_fuel))) => Ok(Err(out_of_fuel)),
        Err(error) => Err(ProgramError::Execute(error).into()),
    }
}

/// The runs that were asked for, each with its end or the limit it
/// reached.
struct Runs<N: Arithmetic> {
    native: Option<Result<Interpretation<N::Value, TupleTree>, StepLimit>>,
    term: Option<Result<Execution<N::Value, TupleTree>, OutOfFuel>>,
}

impl<N: Arithmetic> Runs<N> {
    /// The store the program ended with, as text, in the order of its
    /// variables: that of the native run, or of the run as a term if only
    /// it ended; `None` if neither did.
    ///
    /// # Errors
    ///
    /// Fails if both ended, with different stores, or an array of the store
    /// is longer than the command writes.
    fn end(&self, names: &Names) -> Result<Option<Vec<Held>>, Error> {
        let native = match &self.native {
            Some(Ok(interpretation)) => Some(interpretation.store.values()),
            Some(Err(_)) | None => None,
        };
        let term = match &self.term {
            Some(Ok(execution)) => Some(execution.store.values()),
            Some(Err(_)) | None => None,
        };
        if let (Some(native), Some(term)) = (native, term) {
            let differing = native.iter().zip(term).zip(names.iter()).find(|((a, b), _)| a != b);
            if let Some(((natively, as_term), name)) = differing {
                return Err(ProgramError::Disagreement {
                    name: name.to_owned(),
                    natively: Held::described::<N>(natively),
                    as_term: Held::described::<N>(as_term),
                }
                .into());
            }
        }
        let Some(values) = native.or(term) else { return Ok(None) };
        let held: Result<Vec<Held>, ProgramError> = values
            .iter()
            .zip(names.iter())
            .map(|(value, name)| Held::of::<N>(name, value))
            .collect();
        Ok(Some(held?))
    }
}

/// What `lambda program run` reports.
struct Report<'run, N: Arithmetic> {
    names: &'run Names,
    end: Option<Vec<Held>>,
    runs: &'run Runs<N>,
    arguments: &'run Arguments,
}

impl<N: Arithmetic> Report<'_, N> {
    /// The facts of the native run, if it was carried out: its limit and
    /// outcome, and what it took if it ended. `unlimited` is how no limit
    /// is written.
    fn native(&self, unlimited: &Value) -> Option<(Record, Option<Record>)> {
        let run = self.runs.native.as_ref()?;
        let limit = match self.arguments.steps {
            Limit::AtMost(steps) => Value::Count(steps),
            Limit::Unlimited => unlimited.clone(),
        };
        let mut facts = Record::new().with("step_limit", limit);
        let metrics = match run {
            Ok(interpretation) => {
                facts.push("outcome", Value::text(Outcome::<()>::FINISHED_NAME));
                let metrics = interpretation.metrics;
                Some(
                    Record::new()
                        .with("steps", Value::Count(metrics.steps()))
                        .with("assignments", Value::Count(metrics.assignments))
                        .with("tests", Value::Count(metrics.tests))
                        .with("leaves", Value::Count(metrics.leaves)),
                )
            }
            Err(_) => {
                facts.push("outcome", Value::text(OUT_OF_STEPS));
                None
            }
        };
        Some((facts, metrics))
    }

    /// The facts of the run as a term, if it was carried out: how it was
    /// compiled, its fuel and outcome, and the machine's metrics if it
    /// ended. `unlimited` is how no limit is written.
    fn term(&self, unlimited: &Value) -> Option<(Record, Option<Record>)> {
        let run = self.runs.term.as_ref()?;
        let fuel = match self.arguments.fuel.unwrap_or(Limit::of(Fuel::DEFAULT.get())) {
            Limit::AtMost(steps) => Value::Count(steps),
            Limit::Unlimited => unlimited.clone(),
        };
        let mut facts = Record::new()
            .with("assignment", Value::text(self.arguments.assignment.name()))
            .with("fuel", fuel);
        let metrics = match run {
            Ok(execution) => {
                facts.push("outcome", Value::text(Outcome::<()>::FINISHED_NAME));
                Some(Metrics::Machine(execution.metrics).record())
            }
            Err(_) => {
                facts.push("outcome", Value::text(Outcome::<()>::OUT_OF_FUEL_NAME));
                None
            }
        };
        Some((facts, metrics))
    }

    /// Writes the report as text: the end store, a variable a line, and
    /// each run under a heading of its own, after a blank line.
    fn write_text(&self, writer: &mut dyn Write) -> io::Result<()> {
        if let Some(values) = &self.end {
            let width = self.names.iter().map(|name| name.chars().count()).max().unwrap_or(0);
            for (name, value) in self.names.iter().zip(values) {
                writeln!(writer, "{name:<width$}  {value}")?;
            }
        }
        let unlimited = Value::text(Limit::UNLIMITED);
        let runs =
            [("run natively", self.native(&unlimited)), ("run as a term", self.term(&unlimited))];
        for (heading, run) in runs {
            let Some((mut facts, metrics)) = run else { continue };
            for (key, value) in metrics.iter().flat_map(Record::fields) {
                facts.push(key.clone(), value.clone());
            }
            writeln!(writer, "\n{heading}")?;
            facts.write_text(writer, "  ")?;
        }
        Ok(())
    }

    /// Writes the report as one JSON document: the numbers, the end store
    /// as an object of decimal strings and arrays of them, or `null`, and
    /// each run that was asked for as an object with its metrics, `null` if
    /// it did not end.
    fn write_json(&self, writer: &mut dyn Write) -> io::Result<()> {
        let mut json = JsonWriter::new(writer);
        json.begin_object()?;
        json.key("numbers")?;
        json.string(self.arguments.program.numbers.name())?;
        json.key("store")?;
        match &self.end {
            Some(values) => {
                json.begin_object()?;
                for (name, value) in self.names.iter().zip(values) {
                    json.key(name)?;
                    match value {
                        Held::Number(number) => json.string(number)?,
                        Held::Array(elements) => {
                            json.begin_array()?;
                            for element in elements {
                                json.string(element)?;
                            }
                            json.end_array()?;
                        }
                    }
                }
                json.end_object()?;
            }
            None => json.null()?,
        }
        let runs = [("native", self.native(&Value::Absent)), ("term", self.term(&Value::Absent))];
        for (key, run) in runs {
            let Some((facts, metrics)) = run else { continue };
            json.key(key)?;
            json.begin_object()?;
            facts.write_members(&mut json)?;
            json.key("metrics")?;
            match metrics {
                Some(metrics) => metrics.write_json(&mut json)?,
                None => json.null()?,
            }
            json.end_object()?;
        }
        json.end_object()
    }
}
