//! Reading the command line, with clap.

use std::ffi::OsString;
use std::fmt;
use std::path::PathBuf;
use std::str::FromStr;
use std::time::Duration;

use clap::builder::{PossibleValuesParser, TypedValueParser};
use clap::error::ErrorKind;
use clap::{ColorChoice, CommandFactory, FromArgMatches, Parser};

use super::usage;
use crate::measure::{MachineMemory, MeasureOptions, Repetitions, SizeChoice};
use crate::report::Format;
use crate::workload::Size;

/// What the command line asks for.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Command {
    /// Print how the command is used: this text.
    Help(String),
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

/// A command line that cannot be understood, as clap found it: an
/// argument that is not an option, an option without its value or with a
/// value it cannot take, or options that contradict each other or lack
/// the one that gives them their meaning.
#[derive(Debug)]
pub struct ArgumentError(clap::Error);

impl ArgumentError {
    /// What kind of mistake it is.
    #[must_use]
    pub fn kind(&self) -> ErrorKind {
        self.0.kind()
    }
}

impl fmt::Display for ArgumentError {
    /// clap's message, without styling: it begins `error:`, quotes the
    /// usage, and ends in a line break.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}", self.0.render())
    }
}

impl std::error::Error for ArgumentError {}

/// The options a comparison of reports cannot be combined with: those that
/// say how to measure, and the reference, which is a measurement of its
/// own.
const MEASURING: [&str; 13] = [
    "list",
    "quick",
    "size",
    "repetitions",
    "quiet",
    "maximum_time",
    "warm_up",
    "minimum_time",
    "collection_minimum",
    "collection_growth",
    "collection_young",
    "machine_memory",
    "reference",
];

/// The command line as clap reads it.
#[derive(Parser, Debug)]
#[command(name = "lambda-bench", disable_version_flag = true)]
struct Arguments {
    /// List the selected workloads instead of measuring them
    #[arg(long, help_heading = "Workloads")]
    list: bool,
    /// Select the workloads whose name contains TEXT; may be repeated
    #[arg(long, value_name = "TEXT", help_heading = "Workloads")]
    filter: Vec<String>,
    /// Run each workload once at its quick size: a check, not a measurement
    #[arg(long, conflicts_with = "size", help_heading = "Workloads")]
    quick: bool,
    /// Run the selected workloads at size N instead of their own
    #[arg(long, value_name = "N", help_heading = "Workloads")]
    size: Option<u64>,
    /// Timed repetitions per workload [default: 7]
    #[arg(
        long,
        value_name = "N",
        value_parser = clap::value_parser!(u32).range(1..),
        conflicts_with = "quiet",
        help_heading = "Repetitions"
    )]
    repetitions: Option<u32>,
    /// Instead: repeat each workload until N repetitions ran undisturbed
    #[arg(
        long,
        value_name = "N",
        value_parser = clap::value_parser!(u32).range(1..),
        help_heading = "Repetitions"
    )]
    quiet: Option<u32>,
    /// With --quiet: give up on a workload after SECONDS [default: 60]
    #[arg(long, value_name = "SECONDS", requires = "quiet", help_heading = "Repetitions")]
    maximum_time: Option<u64>,
    /// Repetitions thrown away before the timed ones [default: 1]
    #[arg(long, value_name = "N", help_heading = "Repetitions")]
    warm_up: Option<u32>,
    /// The shortest a repetition may be, in milliseconds [default: 10]
    #[arg(long, value_name = "MILLISECONDS", help_heading = "Repetitions")]
    minimum_time: Option<u64>,
    /// How the report is printed
    #[arg(
        long,
        value_name = "NAME",
        default_value_t = Format::Table,
        value_parser = choice::<Format>(Format::ALL.map(Format::name)),
        help_heading = "Reports"
    )]
    format: Format,
    /// Also write the report as JSON to PATH
    #[arg(long, value_name = "PATH", help_heading = "Reports")]
    json: Vec<PathBuf>,
    /// Also write the report as Markdown to PATH
    #[arg(long, value_name = "PATH", help_heading = "Reports")]
    markdown: Vec<PathBuf>,
    /// The machine collects no heap below N objects
    #[arg(long, value_name = "N", help_heading = "Machine")]
    collection_minimum: Option<usize>,
    /// The machine collects at N times the survivors, at least 2
    #[arg(long, value_name = "N", value_parser = at_least_two, help_heading = "Machine")]
    collection_growth: Option<usize>,
    /// The machine collects the young objects alone when N have been made, or never: `whole`
    #[arg(long, value_name = "N|whole", value_parser = young, help_heading = "Machine")]
    collection_young: Option<usize>,
    /// A new machine for every run, or one kept for all of a workload's runs [default: fresh]
    #[arg(
        long,
        value_name = "NAME",
        value_parser = choice::<MachineMemory>(MachineMemory::ALL.map(MachineMemory::name)),
        help_heading = "Machine"
    )]
    machine_memory: Option<MachineMemory>,
    /// Measure nothing: compare the JSON report PATH with those of --after; may be repeated
    #[arg(
        long,
        value_name = "PATH",
        requires = "after",
        conflicts_with_all = MEASURING,
        help_heading = "Comparing"
    )]
    before: Vec<PathBuf>,
    /// The JSON report of the state after the change; may be repeated
    #[arg(long, value_name = "PATH", requires = "before", help_heading = "Comparing")]
    after: Vec<PathBuf>,
    /// Measure the machine beside Tromp's nf at PATH and check their normal forms
    #[arg(long, value_name = "PATH", conflicts_with = "list", help_heading = "Comparing")]
    reference: Option<PathBuf>,
}

/// A parser for a value that is one of the `names` of `Choice`, so that
/// the help lists them and a wrong one is answered with them.
fn choice<Choice>(
    names: impl IntoIterator<Item = &'static str>,
) -> impl TypedValueParser<Value = Choice>
where
    Choice: FromStr + Clone + Send + Sync + 'static,
    Choice::Err: std::error::Error + Send + Sync + 'static,
{
    PossibleValuesParser::new(names.into_iter().collect::<Vec<_>>())
        .try_map(|name| name.parse::<Choice>())
}

/// Reads a growth factor of the collection: a whole number of at least 2.
fn at_least_two(value: &str) -> Result<usize, String> {
    match value.parse() {
        Ok(factor) if factor >= 2 => Ok(factor),
        _ => Err("a whole number of at least 2".to_owned()),
    }
}

/// Reads when the young objects are collected alone: after a number of
/// them, or, as `whole`, never.
fn young(value: &str) -> Result<usize, String> {
    match value {
        "whole" => Ok(usize::MAX),
        _ => value.parse().map_err(|_| "a whole number, or `whole`".to_owned()),
    }
}

/// Reads the arguments of the command, without the program's name.
///
/// # Errors
///
/// Fails on an argument that is not an option, on an option without its
/// value or with a value it cannot take, and on options that contradict
/// each other or lack the one that gives them their meaning.
pub fn parse(arguments: impl IntoIterator<Item = String>) -> Result<Command, ArgumentError> {
    let mut command = Arguments::command()
        .about(usage::ABOUT)
        .after_help(usage::after_help())
        .color(ColorChoice::Never);
    let arguments = std::iter::once(OsString::from("lambda-bench"))
        .chain(arguments.into_iter().map(OsString::from));
    let matches = match command.try_get_matches_from_mut(arguments) {
        Ok(matches) => matches,
        Err(error) if error.kind() == ErrorKind::DisplayHelp => {
            return Ok(Command::Help(error.render().to_string()));
        }
        Err(error) => return Err(ArgumentError(error)),
    };
    let arguments = Arguments::from_arg_matches(&matches).map_err(ArgumentError)?;
    // clap lets an argument go without one it requires if that one
    // conflicts with another that was given (`--maximum-time` with
    // `--repetitions`, `--after` with `--quick`), so these are checked here.
    let lacking = match (
        &arguments.maximum_time,
        &arguments.quiet,
        &arguments.after[..],
        &arguments.before[..],
    ) {
        (Some(_), None, _, _) => Some(("--maximum-time <SECONDS>", "--quiet <N>")),
        (_, _, [_, ..], []) => Some(("--after <PATH>", "--before <PATH>")),
        _ => None,
    };
    if let Some((option, other)) = lacking {
        let message = format!("{option} needs {other} as well");
        return Err(ArgumentError(command.error(ErrorKind::MissingRequiredArgument, message)));
    }
    Ok(arguments.into_command())
}

impl Arguments {
    /// What the arguments, which clap has found consistent, ask for.
    fn into_command(self) -> Command {
        let mut files: Vec<(Format, PathBuf)> =
            self.json.into_iter().map(|path| (Format::Json, path)).collect();
        files.extend(self.markdown.into_iter().map(|path| (Format::Markdown, path)));
        let (filters, format) = (self.filter, self.format);
        if !self.before.is_empty() {
            let (before, after) = (self.before, self.after);
            return Command::Compare(CompareCommand { before, after, filters, format, files });
        }
        if self.list {
            return Command::List { filters };
        }
        let mut options =
            if self.quick { MeasureOptions::quick() } else { MeasureOptions::default() };
        if let Some(size) = self.size {
            options.size = SizeChoice::Fixed(Size::new(size));
        }
        if let Some(repetitions) = self.repetitions {
            options.repetitions = Repetitions::Count(repetitions);
        }
        if let Some(quiet) = self.quiet {
            let maximum_time =
                self.maximum_time.map_or(Repetitions::DEFAULT_MAXIMUM_TIME, Duration::from_secs);
            options.repetitions = Repetitions::UntilQuiet { quiet, maximum_time };
        }
        options.warm_up = self.warm_up.unwrap_or(options.warm_up);
        options.minimum_time =
            self.minimum_time.map_or(options.minimum_time, Duration::from_millis);
        let collection = &mut options.machine.collection;
        collection.minimum_objects = self.collection_minimum.unwrap_or(collection.minimum_objects);
        collection.growth_factor = self.collection_growth.unwrap_or(collection.growth_factor);
        collection.young_objects = self.collection_young.unwrap_or(collection.young_objects);
        options.machine_memory = self.machine_memory.unwrap_or(options.machine_memory);
        match self.reference {
            Some(reference) => {
                Command::Reference(ReferenceCommand { reference, filters, options, format, files })
            }
            None => Command::Run(RunCommand { filters, options, format, files }),
        }
    }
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

    /// The kind of the error `arguments` are refused with.
    fn refused(arguments: &[&str]) -> ErrorKind {
        match parsed(arguments) {
            Err(error) => error.kind(),
            Ok(command) => panic!("{arguments:?} were taken: {command:?}"),
        }
    }

    #[test]
    fn the_command_line_is_one_clap_accepts() {
        Arguments::command().debug_assert();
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
            "--markdown",
            "report.md",
            "--json",
            "report.json",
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

        assert_eq!(refused(&["--quiet", "5", "--repetitions", "7"]), ErrorKind::ArgumentConflict);
        assert_eq!(refused(&["--maximum-time", "5"]), ErrorKind::MissingRequiredArgument);
        assert_eq!(
            refused(&["--maximum-time", "5", "--repetitions", "3"]),
            ErrorKind::MissingRequiredArgument
        );
        let error = parsed(&["--maximum-time", "5"]).unwrap_err().to_string();
        assert!(error.contains("--quiet <N>"), "{error}");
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
        assert_eq!(refused(&["--before", "a.json"]), ErrorKind::MissingRequiredArgument);
        assert_eq!(refused(&["--after", "b.json", "--quick"]), ErrorKind::MissingRequiredArgument);
        let error = parsed(&["--after", "b.json"]).unwrap_err().to_string();
        assert!(error.contains("--before <PATH>"), "{error}");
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
            vec!["--reference", "nf"],
        ];
        assert_eq!(measuring.len(), MEASURING.len());
        for options in measuring {
            let mut arguments = vec!["--before", "a.json"];
            arguments.extend(&options);
            arguments.extend(["--after", "b.json"]);
            assert_eq!(refused(&arguments), ErrorKind::ArgumentConflict, "{options:?}");
        }
    }

    #[test]
    fn help_and_list_are_commands_of_their_own() {
        for arguments in [&["--help"][..], &["-h"], &["--list", "--help"]] {
            let Ok(Command::Help(text)) = parsed(arguments) else {
                panic!("{arguments:?} asks for help");
            };
            assert!(text.starts_with(usage::ABOUT), "{text}");
        }
        assert_eq!(parsed(&["--list"]).unwrap(), Command::List { filters: Vec::new() });
        assert_eq!(
            parsed(&["--filter", "loop", "--list"]).unwrap(),
            Command::List { filters: vec!["loop".to_owned()] }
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
        assert_eq!(refused(&["--reference", "/opt/nf", "--list"]), ErrorKind::ArgumentConflict);
        assert_eq!(refused(&["--reference"]), ErrorKind::InvalidValue);
    }

    #[test]
    fn an_argument_that_is_not_an_option_is_refused() {
        for argument in ["church", "--fliter", "-q", ""] {
            let kind = refused(&[argument]);
            assert!(
                matches!(kind, ErrorKind::UnknownArgument | ErrorKind::InvalidSubcommand),
                "{argument:?}: {kind:?}"
            );
        }
        let error = parsed(&["--frobnicate"]).unwrap_err().to_string();
        assert!(error.starts_with("error: unexpected argument '--frobnicate'"), "{error}");
    }

    #[test]
    fn an_option_without_its_value_is_refused() {
        for option in ["--filter", "--size", "--repetitions", "--format", "--json", "--before"] {
            assert_eq!(refused(&[option]), ErrorKind::InvalidValue, "{option}");
        }
        let error = parsed(&["--filter", "loop", "--size"]).unwrap_err().to_string();
        assert!(error.contains("a value is required for '--size <N>'"), "{error}");
    }

    #[test]
    fn a_value_an_option_cannot_take_is_refused() {
        for arguments in [
            ["--size", "large"],
            ["--repetitions", "0"],
            ["--repetitions", "1.5"],
            ["--warm-up", "many"],
            ["--minimum-time", "1s"],
            ["--collection-growth", "1"],
            ["--collection-minimum", "99999999999999999999999"],
            ["--collection-young", "never"],
            ["--format", "yaml"],
            ["--machine-memory", "warm"],
        ] {
            let kind = refused(&arguments);
            assert!(
                matches!(kind, ErrorKind::InvalidValue | ErrorKind::ValueValidation),
                "{arguments:?}: {kind:?}"
            );
        }
        // A negative number reads as an option, which there is none of.
        assert_eq!(refused(&["--size", "-1"]), ErrorKind::UnknownArgument);
        let error = parsed(&["--format", "yaml"]).unwrap_err().to_string();
        assert!(error.contains("[possible values: table, json, markdown]"), "{error}");
        let error = parsed(&["--machine-memory", "warm"]).unwrap_err().to_string();
        assert!(error.contains("[possible values: fresh, kept]"), "{error}");
    }

    #[test]
    fn a_quick_run_at_a_chosen_size_is_a_contradiction() {
        assert_eq!(refused(&["--quick", "--size", "3"]), ErrorKind::ArgumentConflict);
        assert_eq!(refused(&["--size", "3", "--list", "--quick"]), ErrorKind::ArgumentConflict);
    }
}
