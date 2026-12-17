//! The command as its users meet it: what it prints, and what it does with
//! arguments it cannot use, names it does not know and workloads that fail.

use std::path::PathBuf;

use lambda_bench::Error;
use lambda_bench::command::{Status, execute_on};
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
    assert!(ran.output.contains("Usage: lambda-bench [OPTIONS]"), "{}", ran.output);
    for option in [
        "--list",
        "--filter <TEXT>",
        "--quick",
        "--size <N>",
        "--repetitions <N>",
        "--quiet <N>",
        "--maximum-time <SECONDS>",
        "--warm-up <N>",
        "--minimum-time <MILLISECONDS>",
        "--format <NAME>",
        "--json <PATH>",
        "--markdown <PATH>",
        "--collection-minimum <N>",
        "--collection-growth <N>",
        "--collection-young <N|whole>",
        "--machine-memory <NAME>",
        "--before <PATH>",
        "--after <PATH>",
        "--reference <PATH>",
        "--help",
    ] {
        assert!(ran.output.contains(&format!("{option} ")), "{option} in {}", ran.output);
    }
    for format in Format::ALL {
        assert!(ran.output.contains(format.name()), "{format}");
    }
    for family in Family::ALL {
        assert!(ran.output.contains(family.name()), "{family}");
    }
    assert!(ran.output.contains("Example:"), "{}", ran.output);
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
    assert!(matches!(&error, Error::Arguments(_)), "{error:?}");
    assert!(error.to_string().starts_with("error: unexpected argument '--fast'"), "{error}");
    assert_eq!(error.code(), 2);
    assert!(ran.output.is_empty() && ran.progress.is_empty());

    let error = run(&["--repetitions"]).status.unwrap_err();
    assert!(error.to_string().contains("a value is required for '--repetitions <N>'"), "{error}");
    let error = run(&["--repetitions", "none"]).status.unwrap_err();
    assert!(error.to_string().contains("invalid value 'none' for '--repetitions <N>'"), "{error}");
    let error = run(&["--quick", "--size", "4"]).status.unwrap_err();
    assert!(error.to_string().contains("cannot be used with"), "{error}");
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

#[test]
fn a_run_that_waits_for_quiet_repetitions_says_so_in_its_report() {
    let ran = run(&["--quick", "--filter", "loop/flip", "--quiet", "1", "--maximum-time", "0"]);
    assert_eq!(ran.status.ok(), Some(Status::Succeeded));
    let rule = "\nRepetitions: timed until 1 ran quiet, for at most 0 s a workload, after 0 to \
                warm up, each at least 0 ms long, on one thread.\n";
    assert!(ran.output.contains(rule), "{}", ran.output);

    let json = run(&[
        "--quick",
        "--filter",
        "loop/flip",
        "--quiet",
        "2",
        "--maximum-time",
        "0",
        "--format",
        "json",
    ]);
    assert!(json.output.contains("\"repetitions\": null,"), "{}", json.output);
    assert!(json.output.contains("\"quiet_repetitions\": 2,"), "{}", json.output);
    assert!(json.output.contains("\"maximum_seconds\": 0.000000000,"), "{}", json.output);

    let error = run(&["--quiet", "0"]).status.unwrap_err();
    assert!(error.to_string().contains("invalid value '0' for '--quiet <N>'"), "{error}");
    let error = run(&["--maximum-time", "5"]).status.unwrap_err();
    assert!(error.to_string().contains("--quiet <N>"), "{error}");
}

/// Measures the workloads the filter selects, quickly, into a JSON file of
/// this name, and gives back its path.
fn report_file(name: &str, filter: &str) -> String {
    let path = scratch_file(name);
    let path = path.to_str().unwrap().to_owned();
    let ran = run(&["--quick", "--filter", filter, "--repetitions", "2", "--json", &path]);
    assert_eq!(ran.status.ok(), Some(Status::Succeeded));
    path
}

#[test]
fn two_reports_are_compared_workload_by_workload() {
    let before = report_file("compare_before.json", "scott/");
    let again = report_file("compare_before_again.json", "scott/list-sum");
    let after = report_file("compare_after.json", "scott/list-sum");
    let ran =
        run(&["--before", &before, "--before", &again, "--after", &after, "--filter", "scott/"]);
    assert_eq!(ran.status.ok(), Some(Status::Succeeded));
    assert!(ran.progress.is_empty(), "nothing is measured: {}", ran.progress);
    assert!(ran.output.starts_with(&format!("Before: {before}, {again}.\nAfter: {after}.\n")));
    let row = |name: &str| -> Vec<&str> {
        let line = ran.output.lines().find(|line| line.starts_with(&format!("{name} ")));
        line.unwrap_or_else(|| panic!("{name} in {}", ran.output)).split_whitespace().collect()
    };
    // A workload on both sides has a time on each, and the repetitions of
    // the two reports before are pooled.
    let both = row("scott/list-sum");
    assert!(both[2].parse::<f64>().is_ok() && both[3].parse::<f64>().is_ok(), "{both:?}");
    assert!(both.iter().any(|cell| cell.ends_with("/4")), "four repetitions before: {both:?}");
    assert!(both.iter().any(|cell| cell.ends_with("/2")), "two after: {both:?}");
    // One that only the side before has is listed without a ratio.
    let alone = row("scott/fibonacci");
    assert_eq!(alone[3..7], ["-", "-", "no", "comparison"], "{alone:?}");
    assert!(
        ran.output.contains("\n  scott/fibonacci: not in the reports after\n"),
        "{}",
        ran.output
    );

    // In the other formats, and into files.
    let markdown_path = scratch_file("compare.md");
    let json = run(&[
        "--before",
        &before,
        "--after",
        &after,
        "--format",
        "json",
        "--markdown",
        markdown_path.to_str().unwrap(),
    ]);
    assert_eq!(json.status.ok(), Some(Status::Succeeded));
    assert!(json.output.starts_with("{\n  \"before\": ["), "{}", json.output);
    assert!(json.output.contains("\"name\": \"scott/list-sum\""), "{}", json.output);
    let markdown = std::fs::read_to_string(&markdown_path).unwrap();
    assert!(markdown.starts_with("- Before: "), "{markdown}");
    assert!(markdown.contains("\n| scott/list-sum | "), "{markdown}");

    // A filter that selects no row is the mistake it is for a run.
    let error = run(&["--before", &before, "--after", &after, "--filter", "chruch/"]);
    let error = error.status.unwrap_err();
    assert!(matches!(&error, Error::Selection(no_match) if no_match.filter == "chruch/"));
    assert!(error.to_string().contains("\n  scott/list-sum"), "{error}");

    for path in [before, again, after, markdown_path.to_str().unwrap().to_owned()] {
        std::fs::remove_file(path).unwrap();
    }
}

#[test]
fn a_file_that_is_no_report_is_an_error_that_names_it_and_says_where() {
    let good = report_file("compare_good.json", "loop/flip");
    let missing = scratch_file("compare_missing.json");
    let missing = missing.to_str().unwrap();
    let error = run(&["--before", &good, "--after", missing]).status.unwrap_err();
    assert!(matches!(error, Error::Read { .. }), "{error:?}");
    assert!(error.to_string().starts_with(&format!("cannot read `{missing}`: ")), "{error}");
    assert_eq!(error.code(), 4);

    let truncated = scratch_file("compare_truncated.json");
    let text = std::fs::read_to_string(&good).unwrap();
    std::fs::write(&truncated, &text[..text.len() / 2]).unwrap();
    let truncated = truncated.to_str().unwrap();
    let error = run(&["--before", truncated, "--after", &good]).status.unwrap_err();
    assert!(matches!(error, Error::Record { .. }), "{error:?}");
    assert_eq!(error.code(), 1);
    let message = error.to_string();
    assert!(message.starts_with(&format!("cannot compare `{truncated}`: it is not JSON: line ")));
    assert!(message.contains("the text ends where"), "{message}");

    let other = scratch_file("compare_other.json");
    std::fs::write(&other, "{\"conditions\": {}, \"workloads\": [{\"name\": 3}]}").unwrap();
    let other = other.to_str().unwrap();
    let error = run(&["--before", &good, "--after", other]).status.unwrap_err();
    assert_eq!(
        error.to_string(),
        format!(
            "cannot compare `{other}`: it is not a report: `workloads[0].name` is a number, not \
             a string"
        )
    );

    let error = run(&["--before", &good, "--after", &good, "--quick"]).status.unwrap_err();
    assert!(error.to_string().contains("cannot be used with"), "{error}");
    let error = run(&["--before", &good]).status.unwrap_err();
    assert!(error.to_string().contains("--after <PATH>"), "{error}");

    for path in [good.as_str(), truncated, other] {
        std::fs::remove_file(path).unwrap();
    }
}

/// A stand-in for Tromp's `nf` at a file named `name`: it reduces the
/// identity to itself, as `nf` does, and prints `answer` for any other
/// term, with a summary on its standard error. `then` is the shell's last
/// line.
#[cfg(unix)]
fn stand_in(name: &str, answer: &str, then: &str) -> String {
    let path = scratch_file(name);
    let script = format!(
        "#!/bin/sh\n\
         input=$(cat)\n\
         if [ \"$input\" = 0010 ]; then\n\
         cat <<'END'\n\\0\nEND\n\
         exit 0\n\
         fi\n\
         cat <<'END'\n{answer}\nEND\n\
         echo 'steps 42 time 3ms steps/s 14M #GC 0 HP 0' >&2\n\
         {then}\n"
    );
    write_executable(&path, &script);
    path.to_str().unwrap().to_owned()
}

/// Writes `script` to `path` and makes it executable, through a shell of
/// its own rather than from this process.
///
/// A file this process held open for writing can be held still by a child
/// that another test thread forked meanwhile, until that child runs its
/// own program, and running the file before then fails with "Text file
/// busy". A file that only another process ever had open cannot be in
/// that state once the process has ended.
#[cfg(unix)]
fn write_executable(path: &std::path::Path, script: &str) {
    use std::io::Write;
    use std::process::{Command, Stdio};

    let mut writer = Command::new("sh")
        .arg("-c")
        .arg(r#"cat > "$0" && chmod 755 "$0""#)
        .arg(path)
        .stdin(Stdio::piped())
        .spawn()
        .unwrap();
    writer.stdin.take().unwrap().write_all(script.as_bytes()).unwrap();
    assert!(writer.wait().unwrap().success(), "{} was not written", path.display());
}

/// Two times two in the notation of `nf`, eta-reduced: λ λ 1 (1 (1 (1 0))).
const FOUR: &str = "\\\\`1`1`1`10";

#[cfg(unix)]
#[test]
fn a_reference_that_agrees_is_set_beside_the_machine() {
    let reference = stand_in("nf_agrees", FOUR, "exit 0");
    let ran = run_on(vec![square("church/square", 4)], &["--reference", &reference, "--quick"]);
    assert_eq!(ran.status.ok(), Some(Status::Succeeded), "{}", ran.output);
    assert!(ran.output.starts_with(&format!("Reference: {reference}.\n")), "{}", ran.output);
    let row = ran.output.lines().find(|line| line.starts_with("church/square ")).unwrap();
    let cells: Vec<&str> = row.split_whitespace().collect();
    assert_eq!(cells[2], "1", "terms");
    assert_eq!(&cells[7..], ["3.0000", "42", cells[9], "same"], "{row}");
    assert_eq!(ran.progress, "[1/1] church/square\n");
    std::fs::remove_file(reference).unwrap();
}

#[cfg(unix)]
#[test]
fn a_reference_that_arrives_elsewhere_fails_the_workload() {
    let three = "\\\\`1`1`10";
    let reference = stand_in("nf_disagrees", three, "exit 0");
    let ran = run_on(vec![square("church/square", 4)], &["--reference", &reference, "--quick"]);
    assert_eq!(ran.status.ok(), Some(Status::WorkloadsFailed), "{}", ran.output);
    assert!(
        ran.output
            .contains("  church/square: `mul two two`: nf arrived at a different normal form\n"),
        "{}",
        ran.output
    );
    let garbled = stand_in("nf_garbles", "\\\\`1 0", "exit 0");
    let ran = run_on(vec![square("church/square", 4)], &["--reference", &garbled, "--quick"]);
    assert_eq!(ran.status.ok(), Some(Status::WorkloadsFailed), "{}", ran.output);
    assert!(ran.output.contains("what nf printed is not a term: byte 4 is 0x20"), "{}", ran.output);
    for path in [reference, garbled] {
        std::fs::remove_file(path).unwrap();
    }
}

#[cfg(unix)]
#[test]
fn a_reference_that_fails_on_a_term_is_reported_and_the_rest_goes_on() {
    let reference = stand_in("nf_fails", "", "echo 'error: out of memory' >&2; exit 3");
    let workloads = vec![square("church/square", 4), square("church/again", 4)];
    let ran = run_on(workloads, &["--reference", &reference, "--quick"]);
    assert_eq!(ran.status.ok(), Some(Status::Succeeded), "{}", ran.output);
    for name in ["church/square", "church/again"] {
        let row = ran.output.lines().find(|line| line.starts_with(&format!("{name} "))).unwrap();
        assert!(row.ends_with("nf failed"), "{row}");
        assert!(ran.output.contains(&format!(
            "  {name}: nf on `mul two two`: it ended with exit status: 3: error: out of memory\n"
        )));
    }
    std::fs::remove_file(reference).unwrap();
}

#[cfg(unix)]
#[test]
fn a_reference_that_is_not_nf_is_an_error_and_nothing_is_measured() {
    let impostor = scratch_file("nf_impostor");
    write_executable(&impostor, "#!/bin/sh\ncat >/dev/null\necho hello\n");
    let impostor = impostor.to_str().unwrap().to_owned();
    let ran = run_on(vec![square("church/square", 4)], &["--reference", &impostor, "--quick"]);
    let error = ran.status.unwrap_err();
    assert!(matches!(error, Error::Reference(_)), "{error:?}");
    assert_eq!(error.code(), 1);
    assert_eq!(
        error.to_string(),
        format!("`{impostor}` printed `hello` for the identity, not `\\0`: it is not Tromp's nf")
    );
    assert!(ran.output.is_empty() && ran.progress.is_empty());
    std::fs::remove_file(&impostor).unwrap();

    let missing = scratch_file("nf_missing");
    let missing = missing.to_str().unwrap();
    let error = run(&["--reference", missing, "--quick"]).status.unwrap_err();
    let message = error.to_string();
    assert!(
        message.starts_with(&format!("`{missing}` does not run: it ended with exit status: 127")),
        "{message}"
    );
    assert_eq!(error.code(), 4);
}
