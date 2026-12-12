//! Reading the command line.

use std::fmt;
use std::path::PathBuf;
use std::str::FromStr;
use std::time::Duration;

use crate::measure::{MeasureOptions, SizeChoice};
use crate::report::Format;
use crate::workload::Size;

/// What the command line asks for.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Command {
    /// Print how the command is used.
    Help,
    /// List the workloads the filters select.
    List {
        /// The filters; see [`RunCommand::filters`].
        filters: Vec<String>,
    },
    /// Measure workloads and report.
    Run(RunCommand),
}

/// A request to measure workloads.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct RunCommand {
    /// A workload is measured if its name contains one of these. With no
    /// filter every workload is measured.
    pub filters: Vec<String>,
    /// How to measure.
    pub options: MeasureOptions,
    /// The format of the report on the standard output.
    pub format: Format,
    /// Files the report is also written to, each in its format.
    pub files: Vec<(Format, PathBuf)>,
}

/// A command line that cannot be understood.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum ArgumentError {
    /// An argument that is not an option of the command.
    UnknownOption(String),
    /// An option that takes a value came last.
    MissingValue {
        /// The option.
        option: &'static str,
    },
    /// The value of an option is not what the option takes.
    InvalidValue {
        /// The option.
        option: &'static str,
        /// The value it was given.
        value: String,
        /// What it takes.
        expected: String,
    },
    /// Two options that cannot be combined.
    Conflict {
        /// One of the options.
        first: &'static str,
        /// The other.
        second: &'static str,
    },
}

impl fmt::Display for ArgumentError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownOption(argument) => write!(formatter, "unknown option `{argument}`"),
            Self::MissingValue { option } => write!(formatter, "`{option}` needs a value"),
            Self::InvalidValue { option, value, expected } => {
                write!(formatter, "`{option}` takes {expected}, not `{value}`")
            }
            Self::Conflict { first, second } => {
                write!(formatter, "`{first}` and `{second}` cannot be combined")
            }
        }
    }
}

impl std::error::Error for ArgumentError {}

/// The options of the command, with what each takes and does. The usage
/// text is printed from this list, so it cannot fall behind the parser.
pub(super) const OPTIONS: [(&str, &str, &str); 13] = [
    ("--list", "", "list the selected workloads instead of measuring them"),
    ("--filter", "<text>", "select the workloads whose name contains <text>; may be repeated"),
    ("--quick", "", "run each workload once at its quick size: a check, not a measurement"),
    ("--size", "<n>", "run the selected workloads at size <n> instead of their own"),
    ("--repetitions", "<n>", "timed repetitions per workload (default 7)"),
    ("--warm-up", "<n>", "repetitions thrown away before the timed ones (default 1)"),
    ("--minimum-time", "<ms>", "shortest repetition, in milliseconds (default 10)"),
    ("--format", "<name>", "how the report is printed: see below (default table)"),
    ("--json", "<path>", "also write the report as JSON to <path>"),
    ("--markdown", "<path>", "also write the report as Markdown to <path>"),
    ("--collection-minimum", "<n>", "machine: no collection below <n> heap objects"),
    ("--collection-growth", "<n>", "machine: collect at <n> times the survivors, at least 2"),
    ("--help", "", "print this text"),
];

/// Reads the arguments of the command, without the program's name.
///
/// # Errors
///
/// Fails on an argument that is not an option, on an option without its
/// value or with a value it cannot take, and on options that contradict
/// each other.
pub fn parse(arguments: impl IntoIterator<Item = String>) -> Result<Command, ArgumentError> {
    let mut arguments = arguments.into_iter();
    let mut help = false;
    let mut list = false;
    let mut quick = false;
    let mut filters = Vec::new();
    let mut size = None;
    let mut repetitions = None;
    let mut warm_up = None;
    let mut minimum_time = None;
    let mut format = Format::default();
    let mut files = Vec::new();
    let mut collection_minimum = None;
    let mut collection_growth = None;

    while let Some(argument) = arguments.next() {
        let mut value =
            |option: &'static str| arguments.next().ok_or(ArgumentError::MissingValue { option });
        match argument.as_str() {
            "--help" | "-h" => help = true,
            "--list" => list = true,
            "--quick" => quick = true,
            "--filter" => filters.push(value("--filter")?),
            "--size" => size = Some(Size::new(number("--size", &value("--size")?, 0)?)),
            "--repetitions" => {
                repetitions = Some(number("--repetitions", &value("--repetitions")?, 1)?);
            }
            "--warm-up" => warm_up = Some(number("--warm-up", &value("--warm-up")?, 0)?),
            "--minimum-time" => {
                let milliseconds: u64 = number("--minimum-time", &value("--minimum-time")?, 0)?;
                minimum_time = Some(Duration::from_millis(milliseconds));
            }
            "--format" => {
                let name = value("--format")?;
                format = name.parse().map_err(|_| ArgumentError::InvalidValue {
                    option: "--format",
                    value: name,
                    expected: format!("one of {}", format_names()),
                })?;
            }
            "--json" => files.push((Format::Json, PathBuf::from(value("--json")?))),
            "--markdown" => files.push((Format::Markdown, PathBuf::from(value("--markdown")?))),
            "--collection-minimum" => {
                let option = "--collection-minimum";
                collection_minimum = Some(number(option, &value(option)?, 0)?);
            }
            "--collection-growth" => {
                let option = "--collection-growth";
                collection_growth = Some(number(option, &value(option)?, 2)?);
            }
            _ => return Err(ArgumentError::UnknownOption(argument)),
        }
    }

    if help {
        return Ok(Command::Help);
    }
    if quick && size.is_some() {
        return Err(ArgumentError::Conflict { first: "--quick", second: "--size" });
    }
    if list {
        return Ok(Command::List { filters });
    }
    let mut options = if quick { MeasureOptions::quick() } else { MeasureOptions::default() };
    if let Some(size) = size {
        options.size = SizeChoice::Fixed(size);
    }
    options.repetitions = repetitions.unwrap_or(options.repetitions);
    options.warm_up = warm_up.unwrap_or(options.warm_up);
    options.minimum_time = minimum_time.unwrap_or(options.minimum_time);
    let collection = &mut options.machine.collection;
    collection.minimum_objects = collection_minimum.unwrap_or(collection.minimum_objects);
    collection.growth_factor = collection_growth.unwrap_or(collection.growth_factor);
    Ok(Command::Run(RunCommand { filters, options, format, files }))
}

/// The names of the formats, for messages.
pub(super) fn format_names() -> String {
    let names: Vec<&str> = Format::ALL.iter().map(|format| format.name()).collect();
    names.join(", ")
}

/// Reads a whole number that is at least `minimum`.
fn number<T>(option: &'static str, value: &str, minimum: T) -> Result<T, ArgumentError>
where
    T: FromStr + PartialOrd + fmt::Display,
{
    value.parse().ok().filter(|number| *number >= minimum).ok_or_else(|| {
        ArgumentError::InvalidValue {
            option,
            value: value.to_owned(),
            expected: format!("a whole number of at least {minimum}"),
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parsed(arguments: &[&str]) -> Result<Command, ArgumentError> {
        parse(arguments.iter().map(|&argument| argument.to_owned()))
    }

    fn run(arguments: &[&str]) -> RunCommand {
        match parsed(arguments) {
            Ok(Command::Run(command)) => command,
            other => panic!("expected a run, found {other:?}"),
        }
    }

    #[test]
    fn no_arguments_measure_everything_with_the_defaults() {
        let command = run(&[]);
        assert_eq!(
            command,
            RunCommand {
                filters: Vec::new(),
                options: MeasureOptions::default(),
                format: Format::Table,
                files: Vec::new(),
            }
        );
    }

    #[test]
    fn every_option_is_read() {
        let command = run(&[
            "--filter",
            "church",
            "--filter",
            "scott/",
            "--size",
            "12",
            "--repetitions",
            "3",
            "--warm-up",
            "0",
            "--minimum-time",
            "250",
            "--format",
            "markdown",
            "--json",
            "report.json",
            "--markdown",
            "report.md",
            "--collection-minimum",
            "4096",
            "--collection-growth",
            "2",
        ]);
        assert_eq!(command.filters, ["church", "scott/"]);
        assert_eq!(command.options.size, SizeChoice::Fixed(Size::new(12)));
        assert_eq!(command.options.repetitions, 3);
        assert_eq!(command.options.warm_up, 0);
        assert_eq!(command.options.minimum_time, Duration::from_millis(250));
        assert_eq!(command.format, Format::Markdown);
        assert_eq!(
            command.files,
            [
                (Format::Json, PathBuf::from("report.json")),
                (Format::Markdown, PathBuf::from("report.md")),
            ]
        );
        assert_eq!(command.options.machine.collection.minimum_objects, 4096);
        assert_eq!(command.options.machine.collection.growth_factor, 2);
    }

    #[test]
    fn quick_is_a_preset_that_explicit_options_refine() {
        assert_eq!(run(&["--quick"]).options, MeasureOptions::quick());
        let refined = run(&["--repetitions", "3", "--quick"]).options;
        assert_eq!(refined, MeasureOptions { repetitions: 3, ..MeasureOptions::quick() });
    }

    #[test]
    fn help_and_list_are_commands_of_their_own() {
        assert_eq!(parsed(&["--help"]), Ok(Command::Help));
        assert_eq!(parsed(&["-h"]), Ok(Command::Help));
        assert_eq!(parsed(&["--list", "--help"]), Ok(Command::Help));
        assert_eq!(parsed(&["--list"]), Ok(Command::List { filters: Vec::new() }));
        assert_eq!(
            parsed(&["--filter", "loop", "--list"]),
            Ok(Command::List { filters: vec!["loop".to_owned()] })
        );
    }

    #[test]
    fn an_argument_that_is_not_an_option_is_refused() {
        for argument in ["church", "--fliter", "-q", "--filter=church", ""] {
            assert_eq!(
                parsed(&[argument]),
                Err(ArgumentError::UnknownOption(argument.to_owned())),
                "{argument:?}"
            );
        }
        let error = parsed(&["--frobnicate"]).unwrap_err();
        assert_eq!(error.to_string(), "unknown option `--frobnicate`");
    }

    #[test]
    fn an_option_without_its_value_is_refused() {
        for (_, takes, _) in OPTIONS.iter().filter(|(_, takes, _)| !takes.is_empty()) {
            assert!(takes.starts_with('<'), "{takes}");
        }
        for (option, _, _) in OPTIONS.iter().filter(|(_, takes, _)| !takes.is_empty()) {
            assert_eq!(parsed(&[option]), Err(ArgumentError::MissingValue { option }), "{option}");
        }
        let error = parsed(&["--filter", "loop", "--size"]).unwrap_err();
        assert_eq!(error.to_string(), "`--size` needs a value");
    }

    #[test]
    fn every_listed_option_is_one_the_parser_knows() {
        for (option, takes, _) in OPTIONS {
            let arguments: &[&str] = if takes.is_empty() { &[option] } else { &[option, "3"] };
            let known = match parsed(arguments) {
                Ok(_) => true,
                Err(error) => !matches!(error, ArgumentError::UnknownOption(_)),
            };
            assert!(known, "{option}");
        }
    }

    #[test]
    fn a_value_an_option_cannot_take_is_refused() {
        let invalid = |arguments: &[&str]| match parsed(arguments) {
            Err(ArgumentError::InvalidValue { option, value, .. }) => (option, value),
            other => panic!("expected an invalid value, found {other:?}"),
        };
        assert_eq!(invalid(&["--size", "large"]), ("--size", "large".to_owned()));
        assert_eq!(invalid(&["--size", "-1"]), ("--size", "-1".to_owned()));
        assert_eq!(invalid(&["--repetitions", "0"]), ("--repetitions", "0".to_owned()));
        assert_eq!(invalid(&["--repetitions", "1.5"]), ("--repetitions", "1.5".to_owned()));
        assert_eq!(invalid(&["--warm-up", "many"]), ("--warm-up", "many".to_owned()));
        assert_eq!(invalid(&["--minimum-time", "1s"]), ("--minimum-time", "1s".to_owned()));
        assert_eq!(invalid(&["--collection-growth", "1"]), ("--collection-growth", "1".to_owned()));
        assert_eq!(
            invalid(&["--collection-minimum", "99999999999999999999999"]),
            ("--collection-minimum", "99999999999999999999999".to_owned())
        );
        assert_eq!(invalid(&["--format", "yaml"]), ("--format", "yaml".to_owned()));

        let error = parsed(&["--repetitions", "0"]).unwrap_err();
        assert_eq!(
            error.to_string(),
            "`--repetitions` takes a whole number of at least 1, not `0`"
        );
        let error = parsed(&["--format", "yaml"]).unwrap_err();
        assert_eq!(error.to_string(), "`--format` takes one of table, json, markdown, not `yaml`");
    }

    #[test]
    fn a_quick_run_at_a_chosen_size_is_a_contradiction() {
        let conflict = ArgumentError::Conflict { first: "--quick", second: "--size" };
        assert_eq!(parsed(&["--quick", "--size", "3"]), Err(conflict.clone()));
        assert_eq!(parsed(&["--size", "3", "--list", "--quick"]), Err(conflict.clone()));
        assert_eq!(conflict.to_string(), "`--quick` and `--size` cannot be combined");
    }
}
