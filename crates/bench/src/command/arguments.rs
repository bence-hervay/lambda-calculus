//! Reading the command line.

use std::fmt;
use std::path::PathBuf;
use std::str::FromStr;
use std::time::Duration;

use crate::measure::{MachineMemory, MeasureOptions, Repetitions, SizeChoice};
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
    /// Set reports that were written as JSON against each other.
    Compare(CompareCommand),
    /// Measure workloads on the machine beside Tromp's `nf`.
    Reference(ReferenceCommand),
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

/// A request to measure workloads on the machine and on Tromp's `nf`, and
/// to set the two beside each other.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ReferenceCommand {
    /// The path of a compiled `nf`.
    pub reference: PathBuf,
    /// The workloads to measure, as for a [run](RunCommand::filters).
    pub filters: Vec<String>,
    /// How to measure the machine; `nf` runs as many times as the machine
    /// is timed.
    pub options: MeasureOptions,
    /// The format of the comparison on the standard output.
    pub format: Format,
    /// Files the comparison is also written to, each in its format.
    pub files: Vec<(Format, PathBuf)>,
}

/// A request to compare the reports of the state before a change with
/// those of the state after it.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct CompareCommand {
    /// The JSON reports of the state before; at least one.
    pub before: Vec<PathBuf>,
    /// The JSON reports of the state after; at least one.
    pub after: Vec<PathBuf>,
    /// A workload is compared if its name contains one of these. With no
    /// filter every workload of the reports is.
    pub filters: Vec<String>,
    /// The format of the comparison on the standard output.
    pub format: Format,
    /// Files the comparison is also written to, each in its format.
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
    /// An option that means something only together with another, which
    /// was not given.
    Requires {
        /// The option that was given.
        option: &'static str,
        /// The one it needs.
        other: &'static str,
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
            Self::Requires { option, other } => {
                write!(formatter, "`{option}` needs `{other}` as well")
            }
        }
    }
}

impl std::error::Error for ArgumentError {}

/// The options of the command, with what each takes and does. The usage
/// text is printed from this list, so it cannot fall behind the parser.
pub(super) const OPTIONS: [(&str, &str, &str); 20] = [
    ("--list", "", "list the selected workloads instead of measuring them"),
    ("--filter", "<text>", "select the workloads whose name contains <text>; may be repeated"),
    ("--quick", "", "run each workload once at its quick size: a check, not a measurement"),
    ("--size", "<n>", "run the selected workloads at size <n> instead of their own"),
    ("--repetitions", "<n>", "timed repetitions per workload (default 7)"),
    ("--quiet", "<n>", "instead: repeat each workload until <n> repetitions ran undisturbed"),
    ("--maximum-time", "<s>", "with --quiet: give up on a workload after <s> seconds (default 60)"),
    ("--warm-up", "<n>", "repetitions thrown away before the timed ones (default 1)"),
    ("--minimum-time", "<ms>", "shortest repetition, in milliseconds (default 10)"),
    ("--format", "<name>", "how the report is printed: see below (default table)"),
    ("--json", "<path>", "also write the report as JSON to <path>"),
    ("--markdown", "<path>", "also write the report as Markdown to <path>"),
    ("--collection-minimum", "<n>", "machine: no collection below <n> heap objects"),
    ("--collection-growth", "<n>", "machine: collect at <n> times the survivors, at least 2"),
    (
        "--collection-young",
        "<n>|whole",
        "machine: collect the young objects alone when <n> have been made, or never",
    ),
    (
        "--machine-memory",
        "<name>",
        "machine: `fresh` for every run (default) or `kept` for all of a workload's runs",
    ),
    ("--before", "<path>", "measure nothing: compare the JSON report <path> with those of --after"),
    (
        "--after",
        "<path>",
        "the JSON report of the state after the change; like --before, repeatable",
    ),
    (
        "--reference",
        "<path>",
        "measure the machine beside Tromp's nf at <path> and check their normal forms",
    ),
    ("--help", "", "print this text"),
];

/// Reads the arguments of the command, without the program's name.
///
/// # Errors
///
/// Fails on an argument that is not an option, on an option without its
/// value or with a value it cannot take, and on options that contradict
/// each other or lack the one that gives them their meaning.
pub fn parse(arguments: impl IntoIterator<Item = String>) -> Result<Command, ArgumentError> {
    let mut arguments = arguments.into_iter();
    let mut help = false;
    let mut list = false;
    let mut quick = false;
    let mut filters = Vec::new();
    let mut size = None;
    let mut repetitions = None;
    let mut quiet = None;
    let mut maximum_time = None;
    let mut warm_up = None;
    let mut minimum_time = None;
    let mut format = Format::default();
    let mut files = Vec::new();
    let mut collection_minimum = None;
    let mut collection_growth = None;
    let mut collection_young = None;
    let mut machine_memory = None;
    let mut before = Vec::new();
    let mut after = Vec::new();
    let mut reference = None;
    // The first option that says how to measure, which a comparison of
    // reports cannot be combined with.
    let mut measuring: Option<&'static str> = None;

    while let Some(argument) = arguments.next() {
        let mut value =
            |option: &'static str| arguments.next().ok_or(ArgumentError::MissingValue { option });
        let option =
            OPTIONS.iter().map(|(option, _, _)| *option).find(|option| *option == argument);
        match argument.as_str() {
            "--help" | "-h" => help = true,
            "--list" => list = true,
            "--quick" => quick = true,
            "--filter" => filters.push(value("--filter")?),
            "--size" => size = Some(Size::new(number("--size", &value("--size")?, 0)?)),
            "--repetitions" => {
                repetitions = Some(number("--repetitions", &value("--repetitions")?, 1)?);
            }
            "--quiet" => quiet = Some(number("--quiet", &value("--quiet")?, 1)?),
            "--maximum-time" => {
                let seconds: u64 = number("--maximum-time", &value("--maximum-time")?, 0)?;
                maximum_time = Some(Duration::from_secs(seconds));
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
            "--collection-young" => {
                let option = "--collection-young";
                let value = value(option)?;
                collection_young =
                    Some(if value == "whole" { usize::MAX } else { number(option, &value, 0)? });
            }
            "--machine-memory" => {
                let name = value("--machine-memory")?;
                machine_memory = Some(name.parse().map_err(|_| ArgumentError::InvalidValue {
                    option: "--machine-memory",
                    value: name,
                    expected: format!("one of {}", machine_memory_names()),
                })?);
            }
            "--before" => before.push(PathBuf::from(value("--before")?)),
            "--after" => after.push(PathBuf::from(value("--after")?)),
            "--reference" => reference = Some(PathBuf::from(value("--reference")?)),
            _ => return Err(ArgumentError::UnknownOption(argument)),
        }
        let applies_to_reports = ["--help", "--filter", "--format", "--json", "--markdown"];
        let compares = ["--before", "--after"];
        measuring = measuring.or(option
            .filter(|option| !applies_to_reports.contains(option) && !compares.contains(option)));
    }

    if help {
        return Ok(Command::Help);
    }
    if quick && size.is_some() {
        return Err(ArgumentError::Conflict { first: "--quick", second: "--size" });
    }
    if repetitions.is_some() && quiet.is_some() {
        return Err(ArgumentError::Conflict { first: "--repetitions", second: "--quiet" });
    }
    if maximum_time.is_some() && quiet.is_none() {
        return Err(ArgumentError::Requires { option: "--maximum-time", other: "--quiet" });
    }
    match (before.is_empty(), after.is_empty()) {
        (true, true) => {}
        (false, true) => {
            return Err(ArgumentError::Requires { option: "--before", other: "--after" });
        }
        (true, false) => {
            return Err(ArgumentError::Requires { option: "--after", other: "--before" });
        }
        (false, false) => {
            return match measuring {
                Some(second) => Err(ArgumentError::Conflict { first: "--before", second }),
                None => {
                    Ok(Command::Compare(CompareCommand { before, after, filters, format, files }))
                }
            };
        }
    }
    if list {
        return match reference {
            Some(_) => Err(ArgumentError::Conflict { first: "--list", second: "--reference" }),
            None => Ok(Command::List { filters }),
        };
    }
    let mut options = if quick { MeasureOptions::quick() } else { MeasureOptions::default() };
    if let Some(size) = size {
        options.size = SizeChoice::Fixed(size);
    }
    if let Some(repetitions) = repetitions {
        options.repetitions = Repetitions::Count(repetitions);
    }
    if let Some(quiet) = quiet {
        let maximum_time = maximum_time.unwrap_or(Repetitions::DEFAULT_MAXIMUM_TIME);
        options.repetitions = Repetitions::UntilQuiet { quiet, maximum_time };
    }
    options.warm_up = warm_up.unwrap_or(options.warm_up);
    options.minimum_time = minimum_time.unwrap_or(options.minimum_time);
    let collection = &mut options.machine.collection;
    collection.minimum_objects = collection_minimum.unwrap_or(collection.minimum_objects);
    collection.growth_factor = collection_growth.unwrap_or(collection.growth_factor);
    collection.young_objects = collection_young.unwrap_or(collection.young_objects);
    options.machine_memory = machine_memory.unwrap_or(options.machine_memory);
    Ok(match reference {
        Some(reference) => {
            Command::Reference(ReferenceCommand { reference, filters, options, format, files })
        }
        None => Command::Run(RunCommand { filters, options, format, files }),
    })
}

/// The names of the formats, for messages.
pub(super) fn format_names() -> String {
    let names: Vec<&str> = Format::ALL.iter().map(|format| format.name()).collect();
    names.join(", ")
}

/// The names of the choices of the machine's memory, for messages.
fn machine_memory_names() -> String {
    let names: Vec<&str> = MachineMemory::ALL.iter().map(|memory| memory.name()).collect();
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
            "--collection-young",
            "1024",
            "--machine-memory",
            "kept",
        ]);
        assert_eq!(command.filters, ["church", "scott/"]);
        assert_eq!(command.options.size, SizeChoice::Fixed(Size::new(12)));
        assert_eq!(command.options.repetitions, Repetitions::Count(3));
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
        assert_eq!(command.options.machine.collection.young_objects, 1024);
        assert_eq!(command.options.machine_memory, MachineMemory::Kept);
        let whole = run(&["--collection-young", "whole"]).options.machine.collection;
        assert_eq!(whole.young_objects, usize::MAX);
    }

    #[test]
    fn a_fresh_machine_for_every_run_is_the_default() {
        assert_eq!(run(&[]).options.machine_memory, MachineMemory::Fresh);
        assert_eq!(run(&["--quick"]).options.machine_memory, MachineMemory::Fresh);
        assert_eq!(
            run(&["--machine-memory", "fresh"]).options.machine_memory,
            MachineMemory::Fresh
        );
    }

    #[test]
    fn quick_is_a_preset_that_explicit_options_refine() {
        assert_eq!(run(&["--quick"]).options, MeasureOptions::quick());
        let refined = run(&["--repetitions", "3", "--quick"]).options;
        let three = Repetitions::Count(3);
        assert_eq!(refined, MeasureOptions { repetitions: three, ..MeasureOptions::quick() });
    }

    #[test]
    fn repetitions_can_go_on_until_enough_of_them_ran_quiet() {
        let minute = Repetitions::UntilQuiet { quiet: 5, maximum_time: Duration::from_secs(60) };
        assert_eq!(run(&["--quiet", "5"]).options.repetitions, minute);
        let patient = Repetitions::UntilQuiet { quiet: 2, maximum_time: Duration::from_secs(600) };
        assert_eq!(run(&["--maximum-time", "600", "--quiet", "2"]).options.repetitions, patient);
        let refined = run(&["--quick", "--quiet", "5"]).options;
        assert_eq!(refined, MeasureOptions { repetitions: minute, ..MeasureOptions::quick() });

        let conflict = ArgumentError::Conflict { first: "--repetitions", second: "--quiet" };
        assert_eq!(parsed(&["--quiet", "5", "--repetitions", "7"]), Err(conflict));
        let alone = ArgumentError::Requires { option: "--maximum-time", other: "--quiet" };
        assert_eq!(parsed(&["--maximum-time", "5"]), Err(alone.clone()));
        assert_eq!(parsed(&["--maximum-time", "5", "--repetitions", "3"]), Err(alone.clone()));
        assert_eq!(alone.to_string(), "`--maximum-time` needs `--quiet` as well");
    }

    #[test]
    fn reports_are_compared_when_both_sides_are_given() {
        let compare = |arguments: &[&str]| match parsed(arguments) {
            Ok(Command::Compare(command)) => command,
            other => panic!("expected a comparison, found {other:?}"),
        };
        let path = PathBuf::from;
        assert_eq!(
            compare(&["--before", "a.json", "--after", "b.json"]),
            CompareCommand {
                before: vec![path("a.json")],
                after: vec![path("b.json")],
                filters: Vec::new(),
                format: Format::Table,
                files: Vec::new(),
            }
        );
        // Several reports a side, and the options that say what is written.
        assert_eq!(
            compare(&[
                "--after", "b.json", "--before", "a.json", "--filter", "church/", "--after",
                "d.json", "--before", "c.json", "--format", "markdown", "--json", "out.json",
            ]),
            CompareCommand {
                before: vec![path("a.json"), path("c.json")],
                after: vec![path("b.json"), path("d.json")],
                filters: vec!["church/".to_owned()],
                format: Format::Markdown,
                files: vec![(Format::Json, path("out.json"))],
            }
        );
    }

    #[test]
    fn one_side_alone_is_no_comparison() {
        let requires = |option, other| Err(ArgumentError::Requires { option, other });
        assert_eq!(parsed(&["--before", "a.json"]), requires("--before", "--after"));
        assert_eq!(parsed(&["--after", "b.json", "--quick"]), requires("--after", "--before"));
        let error = parsed(&["--after", "b.json"]).unwrap_err();
        assert_eq!(error.to_string(), "`--after` needs `--before` as well");
    }

    #[test]
    fn a_comparison_measures_nothing_and_takes_no_option_that_says_how_to() {
        let measuring = [
            vec!["--list"],
            vec!["--quick"],
            vec!["--size", "3"],
            vec!["--repetitions", "3"],
            vec!["--quiet", "3"],
            vec!["--quiet", "3", "--maximum-time", "3"],
            vec!["--warm-up", "3"],
            vec!["--minimum-time", "3"],
            vec!["--collection-minimum", "3"],
            vec!["--collection-growth", "3"],
            vec!["--collection-young", "3"],
            vec!["--machine-memory", "kept"],
        ];
        for options in measuring {
            let mut arguments = vec!["--before", "a.json"];
            arguments.extend(&options);
            arguments.extend(["--after", "b.json"]);
            assert_eq!(
                parsed(&arguments),
                Err(ArgumentError::Conflict { first: "--before", second: options[0] }),
                "{options:?}"
            );
        }
        // Every option is one or the other: it says how to measure, or it
        // applies to a comparison too; the reference is a measurement of
        // its own.
        let shared =
            ["--filter", "--format", "--json", "--markdown", "--help", "--before", "--after"];
        assert_eq!(OPTIONS.len(), 12 + shared.len() + 1);
        assert_eq!(
            parsed(&["--before", "a.json", "--after", "b.json", "--reference", "nf"]),
            Err(ArgumentError::Conflict { first: "--before", second: "--reference" })
        );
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
    fn a_reference_is_a_measurement_with_the_options_of_a_run() {
        let Ok(Command::Reference(command)) = parsed(&[
            "--reference",
            "/opt/nf",
            "--filter",
            "church/",
            "--quiet",
            "5",
            "--format",
            "markdown",
            "--json",
            "nf.json",
        ]) else {
            panic!("expected a reference");
        };
        assert_eq!(command.reference, PathBuf::from("/opt/nf"));
        assert_eq!(command.filters, ["church/"]);
        assert_eq!(
            command.options.repetitions,
            Repetitions::UntilQuiet { quiet: 5, maximum_time: Repetitions::DEFAULT_MAXIMUM_TIME }
        );
        assert_eq!(command.format, Format::Markdown);
        assert_eq!(command.files, [(Format::Json, PathBuf::from("nf.json"))]);
        assert_eq!(
            parsed(&["--reference", "/opt/nf", "--list"]),
            Err(ArgumentError::Conflict { first: "--list", second: "--reference" })
        );
        assert_eq!(
            parsed(&["--reference"]),
            Err(ArgumentError::MissingValue { option: "--reference" })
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
            let value = if option == "--format" { "json" } else { "3" };
            let arguments: &[&str] = if takes.is_empty() { &[option] } else { &[option, value] };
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
        assert_eq!(invalid(&["--machine-memory", "warm"]), ("--machine-memory", "warm".to_owned()));

        let error = parsed(&["--repetitions", "0"]).unwrap_err();
        assert_eq!(
            error.to_string(),
            "`--repetitions` takes a whole number of at least 1, not `0`"
        );
        let error = parsed(&["--format", "yaml"]).unwrap_err();
        assert_eq!(error.to_string(), "`--format` takes one of table, json, markdown, not `yaml`");
        let error = parsed(&["--machine-memory", "warm"]).unwrap_err();
        assert_eq!(error.to_string(), "`--machine-memory` takes one of fresh, kept, not `warm`");
    }

    #[test]
    fn a_quick_run_at_a_chosen_size_is_a_contradiction() {
        let conflict = ArgumentError::Conflict { first: "--quick", second: "--size" };
        assert_eq!(parsed(&["--quick", "--size", "3"]), Err(conflict.clone()));
        assert_eq!(parsed(&["--size", "3", "--list", "--quick"]), Err(conflict.clone()));
        assert_eq!(conflict.to_string(), "`--quick` and `--size` cannot be combined");
    }
}
