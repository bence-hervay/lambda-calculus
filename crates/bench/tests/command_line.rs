//! The command as its users meet it: what it prints, and what it does with
//! arguments it cannot use, names it does not know and workloads that fail.

use std::path::PathBuf;

use lambda_bench::Error;
use lambda_bench::command::{ArgumentError, Status, execute_on};
use lambda_bench::report::Format;
use lambda_bench::workload::terms::Builder;
use lambda_bench::workload::{self, Engine, Expectation, Family, Size, Workload};
use lambda_reduce::Fuel;

/// What a run of the command wrote and how it ended.
struct Ran {
    status: Result<Status, Error>,
    output: String,
    progress: String,
}

fn run_on(workloads: Vec<Workload>, arguments: &[&str]) -> Ran {
    let arguments = arguments.iter().map(|&argument| argument.to_owned());
    let mut output = Vec::new();
    let mut progress = Vec::new();
    let status = execute_on(workloads, arguments, &mut output, &mut progress);
    Ran {
        status,
        output: String::from_utf8(output).unwrap(),
        progress: String::from_utf8(progress).unwrap(),
    }
}

fn run(arguments: &[&str]) -> Ran {
    run_on(workload::all(), arguments)
}

/// A workload that squares two and expects `expected`.
fn square(name: &str, expected: u64) -> Workload {
    Workload {
        name: name.to_owned(),
        family: Family::Church,
        engine: Engine::Machine,
        summary: "two times two".to_owned(),
        size_unit: "nothing",
        size: Size::new(1),
        quick_size: Size::new(1),
        build: Box::new(move |_| {
            let expectation = Expectation::ChurchNumeral(expected);
            Ok(vec![Builder::new()?.problem("mul two two", Fuel::UNLIMITED, expectation)?])
        }),
    }
}

/// A file in the directory Cargo gives integration tests to write to.
fn scratch_file(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name)
}

#[test]
fn help_names_every_option_and_format() {
    let ran = run(&["--help"]);
    assert_eq!(ran.status.ok(), Some(Status::Succeeded));
    assert!(ran.output.contains("Usage: lambda-bench [options]"), "{}", ran.output);
    for option in [
        "--list",
        "--filter <text>",
        "--quick",
        "--size <n>",
        "--repetitions <n>",
        "--warm-up <n>",
        "--minimum-time <ms>",
        "--format <name>",
        "--json <path>",
        "--markdown <path>",
        "--collection-minimum <n>",
        "--collection-growth <n>",
        "--help",
    ] {
        assert!(ran.output.contains(&format!("\n  {option} ")), "{option} in {}", ran.output);
    }
    for format in Format::ALL {
        assert!(ran.output.contains(format.name()), "{format}");
    }
    for family in Family::ALL {
        assert!(ran.output.contains(family.name()), "{family}");
    }
    assert!(ran.progress.is_empty());
}

#[test]
fn list_shows_every_workload_or_those_the_filters_select() {
    let ran = run(&["--list"]);
    assert_eq!(ran.status.ok(), Some(Status::Succeeded));
    let workloads = workload::all();
    assert_eq!(ran.output.lines().count(), workloads.len() + 1, "a heading and a line each");
    for (line, workload) in ran.output.lines().skip(1).zip(&workloads) {
        assert!(line.starts_with(&workload.name), "{line}");
        assert!(line.contains(workload.engine.name()), "{line}");
        assert!(line.ends_with(&workload.summary), "{line}");
    }

    let ran = run(&["--list", "--filter", "scott/"]);
    let names: Vec<&str> =
        ran.output.lines().skip(1).filter_map(|line| line.split_whitespace().next()).collect();
    assert_eq!(names, ["scott/fibonacci", "scott/list-sum"]);
}

#[test]
fn an_argument_the_command_does_not_know_is_an_error_and_nothing_is_measured() {
    let ran = run(&["--quick", "--fast"]);
    let error = ran.status.unwrap_err();
    assert!(
        matches!(&error, Error::Arguments(ArgumentError::UnknownOption(option)) if option == "--fast"),
        "{error:?}"
    );
    assert_eq!(error.to_string(), "unknown option `--fast`");
    assert!(ran.output.is_empty() && ran.progress.is_empty());

    let error = run(&["--repetitions"]).status.unwrap_err();
    assert_eq!(error.to_string(), "`--repetitions` needs a value");
    let error = run(&["--repetitions", "none"]).status.unwrap_err();
    assert_eq!(error.to_string(), "`--repetitions` takes a whole number of at least 1, not `none`");
    let error = run(&["--quick", "--size", "4"]).status.unwrap_err();
    assert_eq!(error.to_string(), "`--quick` and `--size` cannot be combined");
}

#[test]
fn a_name_no_workload_has_is_an_error_that_lists_the_names() {
    for arguments in [["--quick", "--filter", "chruch/"], ["--list", "--filter", "chruch/"]] {
        let ran = run(&arguments);
        let error = ran.status.unwrap_err();
        let Error::Selection(no_match) = &error else {
            panic!("expected a selection error, found {error:?}");
        };
        assert_eq!(no_match.filter, "chruch/");
        let message = error.to_string();
        assert!(message.starts_with("no workload has `chruch/` in its name"), "{message}");
        for workload in workload::all() {
            assert!(message.contains(&format!("\n  {}", workload.name)), "{message}");
        }
        assert!(ran.output.is_empty() && ran.progress.is_empty(), "nothing was measured");
    }
}

#[test]
fn a_workload_whose_check_fails_is_reported_as_a_failure() {
    let workloads = || vec![square("test/right", 4), square("test/wrong", 5)];
    let ran = run_on(workloads(), &["--quick"]);
    assert_eq!(ran.status.ok(), Some(Status::WorkloadsFailed));
    assert_eq!(ran.progress, "[1/2] test/right\n[2/2] test/wrong\n");
    let reason = "test/wrong (size 1): `mul two two` has the wrong result: expected the Church \
                  numeral 5, found the Church numeral 4";
    assert!(ran.output.contains("\nFailed: 1 of 2 workloads.\n"), "{}", ran.output);
    assert!(ran.output.contains(reason), "{}", ran.output);
    // The failed workload has no time and no rate anywhere in the report.
    for line in ran.output.lines().filter(|line| line.starts_with("test/wrong")) {
        assert_eq!(line.split_whitespace().collect::<Vec<_>>(), ["test/wrong", "1", "FAILED"]);
    }
    assert_eq!(ran.output.lines().filter(|line| line.starts_with("test/right ")).count(), 2);

    let json = run_on(workloads(), &["--quick", "--format", "json"]);
    assert_eq!(json.status.ok(), Some(Status::WorkloadsFailed));
    assert!(json.output.contains("\"status\": \"measured\""), "{}", json.output);
    assert!(json.output.contains("\"status\": \"failed\""), "{}", json.output);

    // Selecting the good one alone succeeds.
    let ran = run_on(workloads(), &["--quick", "--filter", "right"]);
    assert_eq!(ran.status.ok(), Some(Status::Succeeded));
}

#[test]
fn a_size_a_workload_cannot_check_fails_that_workload_only() {
    let ran = run(&[
        "--filter",
        "library/add/binary",
        "--filter",
        "library/factorial/binary",
        "--size",
        "21",
        "--repetitions",
        "1",
        "--warm-up",
        "0",
    ]);
    assert_eq!(ran.status.ok(), Some(Status::WorkloadsFailed));
    let reason = "library/factorial/binary (size 21): the workload cannot be built: size 21 is \
                  past the largest this workload accepts, 20";
    assert!(ran.output.contains(reason), "{}", ran.output);
    assert!(ran.output.contains("\nFailed: 1 of 2 workloads.\n"), "{}", ran.output);
    assert!(ran.output.contains("\nSizes: 21 for every workload.\n"), "{}", ran.output);
}

#[test]
fn the_report_is_printed_in_the_chosen_format_and_written_to_the_named_files() {
    let json_path = scratch_file("command_line_report.json");
    let markdown_path = scratch_file("command_line_report.md");
    let ran = run(&[
        "--quick",
        "--filter",
        "loop/",
        "--format",
        "markdown",
        "--json",
        json_path.to_str().unwrap(),
        "--markdown",
        markdown_path.to_str().unwrap(),
    ]);
    assert_eq!(ran.status.ok(), Some(Status::Succeeded));
    assert!(ran.output.starts_with("- Build: "), "{}", ran.output);
    assert!(ran.output.contains("\n| loop/flip | 100 | 1 | "), "{}", ran.output);

    let json = std::fs::read_to_string(&json_path).unwrap();
    assert!(json.starts_with("{\n  \"conditions\": {"), "{json}");
    assert!(json.contains("\"name\": \"loop/flip\""), "{json}");
    assert!(json.ends_with("}\n"), "{json}");
    // The same measurement in both: the file is the report, not a second run.
    let markdown = std::fs::read_to_string(&markdown_path).unwrap();
    assert_eq!(markdown, ran.output);
    std::fs::remove_file(json_path).unwrap();
    std::fs::remove_file(markdown_path).unwrap();
}

#[test]
fn a_file_that_cannot_be_written_is_an_error_that_names_it() {
    let path = scratch_file("no-such-directory").join("report.json");
    let ran = run(&["--quick", "--filter", "loop/", "--json", path.to_str().unwrap()]);
    let error = ran.status.unwrap_err();
    assert!(matches!(error, Error::Write { .. }), "{error:?}");
    let message = error.to_string();
    assert!(message.starts_with(&format!("cannot write to `{}`: ", path.display())), "{message}");
}
