//! `lambda program`: a program run natively and as a term, printed back,
//! and compiled; and the refusals of what it reads.

use lambda_cli::ExitStatus;
use lambda_library::StandardLibrary;
use lambda_library::components::control::imperative::{
    Assignment, CompileOptions, ExecuteOptions, execute_with, text,
};
use lambda_library::number::Natural;
use lambda_library::typed::number::Binary;
use lambda_reduce::{Fuel, MachineMetrics, MachineOptions};
use proptest::prelude::*;
use proptest::sample::select;

use crate::support::{
    Scratch, lambda, lambda_reading, output, refusal, usage_error, without_peak_heap,
};

/// The path of a program of the library.
fn program(name: &str) -> String {
    format!(
        "{}/../library/src/components/control/imperative/programs/{name}",
        env!("CARGO_MANIFEST_DIR")
    )
}

/// What the machine spends on `source` started with `inputs`, compiled
/// with `assignment`, as the library itself runs it.
fn machine_metrics(source: &str, inputs: &[(&str, u64)], assignment: Assignment) -> MachineMetrics {
    let program = text::parse::<Binary>(source).unwrap();
    let start =
        program.start(inputs.iter().map(|&(name, value)| (name, Natural::from(value)))).unwrap();
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let options =
        ExecuteOptions { compile: CompileOptions { assignment }, machine: MachineOptions::DEFAULT };
    execute_with(program.program(), &mut library, &start, Fuel::DEFAULT, options).unwrap().metrics
}

/// The lines of the run as a term after its outcome, as the command
/// writes them.
fn machine_lines(metrics: MachineMetrics) -> String {
    format!(
        "  beta steps         {}\n  instructions       {}\n  thunks created     {}\n  \
         thunks forced      {}\n  collections        {}\n  peak survivors     {}\n  \
         peak heap objects  …\n",
        metrics.beta_steps,
        metrics.instructions,
        metrics.thunks_created,
        metrics.thunks_forced,
        metrics.collections,
        metrics.peak_survivors,
    )
}

const FACTORIAL: &str = "variables n, r\nr := 1\nwhile n != 0 { r := r * n; n := n - 1 }\n";

#[test]
fn a_program_ends_alike_natively_and_as_a_term() {
    let report = output(&["program", "run", &program("factorial.imp"), "n=5"]);
    let metrics = machine_metrics(FACTORIAL, &[("n", 5)], Assignment::Strict);
    // Five rounds of two assignments and a test, the last test, and the
    // first assignment.
    let expected = format!(
        "\
n  0
r  120

run natively
  step limit   10000000
  outcome      finished
  steps        17
  assignments  11
  tests        6
  leaves       0

run as a term
  assignment         strict
  fuel               10000000
  outcome            finished
{}",
        machine_lines(metrics)
    );
    assert_eq!(without_peak_heap(&report), expected);
}

#[test]
fn a_lazy_program_ends_with_the_same_store_for_fewer_beta_steps() {
    let path = program("factorial.imp");
    let lazy = output(&["program", "run", &path, "n=8", "--assignment", "lazy", "--only", "term"]);
    let metrics = machine_metrics(FACTORIAL, &[("n", 8)], Assignment::Lazy);
    let expected = format!(
        "n  0\nr  40320\n\nrun as a term\n  assignment         lazy\n  fuel               10000000\n  \
         outcome            finished\n{}",
        machine_lines(metrics)
    );
    assert_eq!(without_peak_heap(&lazy), expected);
    assert!(
        metrics.beta_steps < machine_metrics(FACTORIAL, &[("n", 8)], Assignment::Strict).beta_steps
    );
}

#[test]
fn only_the_native_run_is_carried_out_when_asked() {
    let path = program("greatest_common_divisor.imp");
    let report = output(&["program", "run", &path, "a=1071", "b=462", "--only", "native"]);
    assert_eq!(
        report,
        "\
a  21
b  0
t  0

run natively
  step limit   10000000
  outcome      finished
  steps        13
  assignments  9
  tests        4
  leaves       0
"
    );
}

#[test]
fn the_report_is_one_json_document_with_the_store_as_strings() {
    let path = program("factorial.imp");
    let report = output(&["program", "run", &path, "n=21", "--json", "--only", "native"]);
    assert_eq!(
        report,
        "\
{
  \"numbers\": \"natural\",
  \"store\": {
    \"n\": \"0\",
    \"r\": \"51090942171709440000\"
  },
  \"native\": {
    \"step_limit\": 10000000,
    \"outcome\": \"finished\",
    \"metrics\": {
      \"steps\": 65,
      \"assignments\": 43,
      \"tests\": 22,
      \"leaves\": 0
    }
  }
}
"
    );
    let both = output(&["program", "run", &path, "n=3", "--json", "--steps", "unlimited"]);
    assert!(both.contains("\"step_limit\": null,"), "{both}");
    assert!(both.contains("\"term\": {\n    \"assignment\": \"strict\",\n"), "{both}");
    assert!(both.contains("    \"metrics\": {\n      \"beta_steps\": "), "{both}");
}

#[test]
fn integers_take_negative_values_and_natural_numbers_stop_at_zero() {
    let source = "variables a, b\nb := a - 5\n";
    let natural = lambda_reading(&["program", "run", "-", "a=3"], source.as_bytes()).succeeded();
    assert!(natural.starts_with("a  3\nb  0\n\n"), "{natural}");
    let arguments = ["program", "run", "-", "a=-3", "--numbers", "integer"];
    let integer = lambda_reading(&arguments, source.as_bytes()).succeeded();
    assert!(integer.starts_with("a  -3\nb  -8\n\n"), "{integer}");
}

#[test]
fn a_run_that_reaches_its_limit_is_unfinished_and_the_other_run_is_reported() {
    let path = program("factorial.imp");
    let native = lambda(&["program", "run", &path, "n=5", "--steps", "4"]);
    assert_eq!(native.status, ExitStatus::Unfinished);
    let text = without_peak_heap(native.text());
    assert!(text.starts_with("n  0\nr  120\n\nrun natively\n  step limit  4\n  outcome     out-of-steps\n\nrun as a term\n"), "{text}");
    assert_eq!(
        native.error,
        "note: natively, the program did not end within 4 steps; --steps sets the limit\n"
    );
    let term = lambda(&["program", "run", &path, "n=5", "--fuel", "100"]);
    assert_eq!(term.status, ExitStatus::Unfinished);
    assert!(term.text().starts_with("n  0\nr  120\n\nrun natively\n"), "{}", term.text());
    assert!(
        term.text().ends_with(
            "run as a term\n  assignment  strict\n  fuel        100\n  outcome     out-of-fuel\n"
        ),
        "{}",
        term.text()
    );
    assert_eq!(
        term.error,
        "note: as a term, the program did not end within 100 beta-steps; --fuel sets the limit\n"
    );
    // Neither run ends: there is no store to write.
    let source = "variables a\nwhile 0 = 0 { a := a + 1 }\n";
    let arguments = ["program", "run", "-", "--steps", "50", "--fuel", "1000", "--json"];
    let neither = lambda_reading(&arguments, source.as_bytes());
    assert_eq!(neither.status, ExitStatus::Unfinished);
    assert!(neither.text().starts_with("{\n  \"numbers\": \"natural\",\n  \"store\": null,\n"));
    assert_eq!(neither.error.lines().count(), 2, "{}", neither.error);
}

#[test]
fn a_program_that_does_not_read_is_shown_at_its_place() {
    let source = "variables n\nn := m + 1\n";
    let message =
        lambda_reading(&["program", "run", "-"], source.as_bytes()).failed(ExitStatus::Refused);
    assert_eq!(
        message,
        "error: <standard input>:2:6: no variable is called `m`\nn := m + 1\n     ^\n"
    );
    let negative = "variables n\nn := -1\n";
    let message =
        lambda_reading(&["program", "print", "-"], negative.as_bytes()).failed(ExitStatus::Refused);
    assert!(message.starts_with("error: <standard input>:2:6: "), "{message}");
    assert!(message.contains("; --numbers integer reads negative numbers\nn := -1\n"), "{message}");
    let arguments = ["program", "print", "-", "--numbers", "integer"];
    assert_eq!(
        lambda_reading(&arguments, negative.as_bytes()).succeeded(),
        "variables n\n\nn := -1\n"
    );
    let bytes = lambda_reading(&["program", "print", "-"], b"variables n\n\xff")
        .failed(ExitStatus::Refused);
    assert_eq!(bytes, "error: <standard input>: the program is not UTF-8 text at byte 12\n");
}

#[test]
fn a_value_that_is_no_number_or_names_no_variable_is_refused() {
    let path = program("factorial.imp");
    assert_eq!(
        refusal(&["program", "run", &path, "n=-1"]),
        "error: the value given to `n`: \"-1\" is not a natural number in decimal notation; \
         --numbers integer reads negative numbers\n"
    );
    assert_eq!(
        refusal(&["program", "run", &path, "n=1e3", "--numbers", "integer"]),
        "error: the value given to `n`: \"1e3\" is not a whole number in decimal notation\n"
    );
    assert_eq!(
        refusal(&["program", "run", &path, "m=1"]),
        "error: the program has no variable `m`\n"
    );
    assert_eq!(
        refusal(&["program", "run", &path, "n=1", "n=2"]),
        "error: `n` is given a value twice\n"
    );
    let message = usage_error(&["program", "run", &path, "n"]);
    assert!(message.contains("expected NAME=VALUE, such as n=20, and found \"n\""), "{message}");
    let message = usage_error(&["program", "run", &path, "--only", "both"]);
    assert!(message.contains("[possible values: native, term]"), "{message}");
    let message = usage_error(&["program", "term", &path, "n=1"]);
    assert!(message.contains("--applied"), "{message}");
}

#[test]
fn an_array_ends_as_its_elements_and_starts_as_given() {
    let report = output(&["program", "run", &program("sieve.imp"), "n=12"]);
    assert!(
        report.starts_with(
            "n          12\nc          5\np          12\nm          121\n\
             composite  [0, 0, 0, 0, 1, 0, 1, 0, 1, 1, 1]\n\nrun natively\n"
        ),
        "{report}"
    );
    let arguments = ["program", "run", &program("sieve.imp"), "n=6", "--json", "--only", "native"];
    let json = output(&arguments);
    assert!(
        json.contains("    \"composite\": [\n      \"0\",\n      \"0\",\n      \"0\",\n      \"0\",\n      \"1\"\n    ]\n  },"),
        "{json}"
    );
    // An array given on the command line, read past its end and written
    // past it.
    let source = "variables s\narrays a\ns := a[0] + a[2] + a[9]\na[4] := s\n";
    let arguments = ["program", "run", "-", "a=[3, 1, 2]", "--numbers", "integer"];
    let report = lambda_reading(&arguments, source.as_bytes()).succeeded();
    assert!(report.starts_with("s  5\na  [3, 1, 2, 0, 5]\n\n"), "{report}");
    let arguments = ["program", "term", "-", "--applied", "a=[]"];
    assert!(!lambda_reading(&arguments, source.as_bytes()).succeeded().is_empty());
}

#[test]
fn an_array_that_is_not_one_or_too_long_to_write_is_refused() {
    let source = "variables s\narrays a\ns := a[0]\n";
    let refused = |input: &str, numbers: &str| {
        let arguments = ["program", "run", "-", input, "--numbers", numbers];
        lambda_reading(&arguments, source.as_bytes()).failed(ExitStatus::Refused)
    };
    assert_eq!(
        refused("a=[1,x]", "natural"),
        "error: the value given to `a`: \"[1,x]\" is not an array of natural numbers: they \
         stand in brackets, separated by commas, as in [3, 1, 2]\n"
    );
    assert_eq!(
        refused("a=[-1]", "natural"),
        "error: the value given to `a`: \"[-1]\" is not an array of natural numbers: they \
         stand in brackets, separated by commas, as in [3, 1, 2]; --numbers integer reads \
         negative numbers\n"
    );
    assert_eq!(
        refused("a=7", "integer"),
        "error: the value given to `a`: \"7\" is not an array of whole numbers: they stand in \
         brackets, separated by commas, as in [3, 1, 2]\n"
    );
    assert_eq!(
        refused("s=[7]", "integer"),
        "error: the value given to `s`: \"[7]\" is not a whole number in decimal notation\n"
    );
    let far = "arrays a\na[2000000] := 1\n";
    let arguments = ["program", "run", "-", "--only", "native"];
    assert_eq!(
        lambda_reading(&arguments, far.as_bytes()).failed(ExitStatus::Refused),
        "error: `a` ends as an array of 2000001 elements, and the command writes arrays of at \
         most 1048576\n"
    );
}

#[test]
fn a_file_that_cannot_be_read_is_named() {
    let scratch = Scratch::new("program-missing");
    let missing = scratch.path("missing.imp");
    let message = lambda(&["program", "print", &missing]).failed(ExitStatus::InputOutput);
    assert!(message.starts_with(&format!("error: cannot read {missing}: ")), "{message}");
    let message = lambda(&["program", "print", &scratch.path("")]).failed(ExitStatus::InputOutput);
    assert!(message.starts_with("error: cannot read "), "{message}");
}

#[test]
fn a_printed_program_reads_back_as_itself_and_goes_to_a_file_when_asked() {
    let path = program("primes_below.imp");
    let printed = output(&["program", "print", &path]);
    let again = lambda_reading(&["program", "print", "-"], printed.as_bytes()).succeeded();
    assert_eq!(again, printed);
    assert!(printed.starts_with("variables n, c, p, d\n\nc := 0\np := 2\nwhile p < n {\n"));
    let scratch = Scratch::new("program-print");
    let file = scratch.path("primes.imp");
    assert_eq!(output(&["program", "print", &path, "--output", &file]), "");
    assert_eq!(scratch.read("primes.imp"), printed.as_bytes());
}

#[test]
fn the_compiled_term_reduces_to_the_store_the_program_ends_with() {
    let path = program("factorial.imp");
    let applied = output(&["program", "term", &path, "--applied", "n=3", "--to", "blc"]);
    let reduced =
        lambda_reading(&["reduce", "--from", "blc", "--to", "blc"], applied.as_bytes()).succeeded();
    // The program that starts where the factorial ends and does nothing.
    let ended = lambda_reading(
        &["program", "term", "-", "--applied", "n=0", "r=6", "--to", "blc"],
        b"variables n, r\nskip\n",
    )
    .succeeded();
    let expected =
        lambda_reading(&["reduce", "--from", "blc", "--to", "blc"], ended.as_bytes()).succeeded();
    assert_eq!(reduced, expected);
    // Linked, the term is shorter and has the same normal form.
    let linked = output(&["program", "term", &path, "--applied", "n=3", "--to", "blc", "--linked"]);
    assert!(linked.len() < applied.len(), "{} against {}", linked.len(), applied.len());
    let arguments = ["reduce", "--from", "blc", "--to", "blc"];
    assert_eq!(lambda_reading(&arguments, linked.as_bytes()).succeeded(), expected);
    // Integers compile to another term.
    let integer = output(&["program", "term", &path, "--numbers", "integer", "--to", "blc"]);
    let natural = output(&["program", "term", &path, "--to", "blc"]);
    assert_ne!(integer, natural);
    let lazy = output(&["program", "term", &path, "--assignment", "lazy", "--to", "blc"]);
    assert_ne!(lazy, natural);
}

#[test]
fn a_term_over_its_limit_is_refused_before_anything_is_written() {
    let path = program("factorial.imp");
    let message = refusal(&["program", "term", &path, "--text-limit", "100"]);
    assert!(message.ends_with("; --text-limit sets the limit\n"), "{message}");
}

/// Pieces of the text of programs, and some that belong to none.
static PIECES: [&str; 40] = [
    "variables",
    "n",
    "r",
    "_x1",
    ",",
    ";",
    ":=",
    "=",
    "!=",
    "<",
    "<=",
    ">",
    ">=",
    "≠",
    "+",
    "-",
    "−",
    "*",
    "×",
    "/",
    "%",
    "(",
    ")",
    "{",
    "}",
    "if",
    "else",
    "while",
    "block",
    "leave",
    "skip",
    "odd",
    "halve",
    "not",
    "and",
    "0",
    "12",
    "99999999999999999999",
    " ",
    "\n",
];

proptest! {
    #[test]
    fn arbitrary_text_is_printed_or_refused_in_place(
        pieces in proptest::collection::vec(select(&PIECES[..]), 0..40),
        bytes in proptest::collection::vec(any::<u8>(), 0..16),
    ) {
        for input in [pieces.concat().into_bytes(), bytes] {
            for numbers in ["natural", "integer"] {
                let arguments = ["program", "print", "-", "--numbers", numbers];
                let finished = lambda_reading(&arguments, &input);
                match finished.status {
                    ExitStatus::Success => {
                        let printed = finished.text().to_owned();
                        let again = lambda_reading(&arguments, printed.as_bytes()).succeeded();
                        prop_assert_eq!(again, printed);
                    }
                    ExitStatus::Refused => {
                        prop_assert!(finished.output.is_empty());
                        let rest = finished.error.strip_prefix("error: <standard input>:");
                        prop_assert!(rest.is_some(), "{}", finished.error);
                        check_place(&input, rest.unwrap_or_default());
                    }
                    other => prop_assert!(false, "{other:?}: {}", finished.error),
                }
            }
        }
    }
}

/// Checks that a refusal that gives a line and a column gives ones that
/// are in `input`, and shows that line.
fn check_place(input: &[u8], rest: &str) {
    if rest.starts_with(' ') {
        return; // Not text: no line to show.
    }
    let mut parts = rest.splitn(3, ':');
    let line: usize = parts.next().unwrap().parse().expect(rest);
    let column: usize = parts.next().unwrap().parse().expect(rest);
    let text = std::str::from_utf8(input).expect("a place is given in text only");
    let lines: Vec<&str> = text.split('\n').collect();
    assert!(line >= 1 && line <= lines.len(), "{rest}");
    assert!(column >= 1 && column <= lines[line - 1].chars().count() + 1, "{rest}");
    assert_eq!(rest.lines().count(), 3, "the message, the line and the marker: {rest}");
}
