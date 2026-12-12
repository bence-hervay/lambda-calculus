//! The built `lambda` program, run as a process: its real streams, its
//! real exit status, its real files.
//!
//! Everything a command does is tested in-process in `tests/commands`.
//! These few tests are about what only a process has.

use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Output, Stdio};

/// The program Cargo built for this test run.
fn lambda() -> Command {
    Command::new(env!("CARGO_BIN_EXE_lambda"))
}

/// Runs the program with `input` on its standard input.
fn run_reading(arguments: &[&str], input: &[u8]) -> Output {
    let mut child = lambda()
        .args(arguments)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("the program starts");
    child.stdin.take().expect("standard input is piped").write_all(input).expect("it reads");
    child.wait_with_output().expect("the program ends")
}

/// Runs the program with nothing on its standard input.
fn run(arguments: &[&str]) -> Output {
    lambda().args(arguments).stdin(Stdio::null()).output().expect("the program runs")
}

fn text(bytes: &[u8]) -> &str {
    std::str::from_utf8(bytes).expect("UTF-8")
}

/// A directory of its own for one test, empty when the test starts.
fn scratch(name: &str) -> PathBuf {
    let directory = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("binary").join(name);
    if directory.exists() {
        std::fs::remove_dir_all(&directory).expect("an old scratch directory can be removed");
    }
    std::fs::create_dir_all(&directory).expect("a scratch directory can be created");
    directory
}

#[test]
fn a_term_on_standard_input_is_reduced_to_standard_output() {
    let output = run_reading(&["reduce"], "(λx. x x) (λy. y)\n".as_bytes());
    assert_eq!(output.status.code(), Some(0));
    assert_eq!(text(&output.stdout), "λa. a\n");
    assert_eq!(text(&output.stderr), "");
}

#[test]
fn commands_join_into_a_pipeline() {
    let bits = run(&["convert", "--to", "blc-bytes", "(λf x. f (f x)) (λf x. f (f x))"]);
    assert_eq!(bits.status.code(), Some(0));
    let reduced =
        run_reading(&["reduce", "--from", "blc-bytes", "--to", "de-bruijn-1"], &bits.stdout);
    assert_eq!(reduced.status.code(), Some(0));
    assert_eq!(text(&reduced.stdout), "λ λ 2 (2 (2 (2 1)))\n");
}

#[test]
fn running_out_of_fuel_is_exit_status_three() {
    let output = run(&["reduce", "--fuel", "100", "(λx. x x) (λx. x x)"]);
    assert_eq!(output.status.code(), Some(3));
    assert_eq!(text(&output.stdout), "(λa. a a) (λa. a a)\n");
    assert!(text(&output.stderr).starts_with("note: out of fuel after 100 beta-steps"));
}

#[test]
fn every_kind_of_failure_has_its_exit_status() {
    let refused = run(&["convert", "λx. y"]);
    assert_eq!(refused.status.code(), Some(1));
    assert_eq!(text(&refused.stdout), "");
    assert_eq!(
        text(&refused.stderr),
        "error: <argument>:1:5: unbound variable `y`\nλx. y\n    ^\n"
    );

    let usage = run(&["convert", "--to", "morse", "λx. x"]);
    assert_eq!(usage.status.code(), Some(2));
    assert!(text(&usage.stderr).contains("[possible values: named, de-bruijn-0"));

    let directory = scratch("statuses");
    let missing = directory.join("missing.txt");
    let unreadable = run(&["convert", "--file", missing.to_str().expect("Unicode")]);
    assert_eq!(unreadable.status.code(), Some(4));
    assert!(text(&unreadable.stderr).starts_with("error: cannot read "));

    assert_eq!(run(&["--help"]).status.code(), Some(0));
    assert_eq!(run(&[]).status.code(), Some(2));
}

#[test]
fn a_picture_is_written_to_the_file_that_is_named() {
    let directory = scratch("picture");
    let path = directory.join("two.png");
    let output = run(&[
        "diagram",
        "--output",
        path.to_str().expect("Unicode"),
        "--scale",
        "4",
        "λf x. f (f x)",
    ]);
    assert_eq!(output.status.code(), Some(0));
    assert_eq!(text(&output.stdout), "");
    let picture = std::fs::read(&path).expect("the picture was written");
    assert!(picture.starts_with(b"\x89PNG\r\n\x1a\n"));
    // The header declares 11 by 9 pixels, four times enlarged.
    assert_eq!(picture[16..24], [0, 0, 0, 44, 0, 0, 0, 36]);
}

#[test]
fn a_reader_that_stops_early_ends_the_command_quietly() {
    // The trace of a diverging term is far longer than a pipe holds; the
    // reader takes one line and closes its end.
    let mut child = lambda()
        .args([
            "reduce",
            "--engine",
            "stepper",
            "--trace",
            "--fuel",
            "100000",
            "(λx. x x) (λx. x x)",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("the program starts");
    let mut reader =
        std::io::BufReader::new(child.stdout.take().expect("standard output is piped"));
    let mut first = String::new();
    std::io::BufRead::read_line(&mut reader, &mut first).expect("a line arrives");
    drop(reader);
    let output = child.wait_with_output().expect("the program ends");
    assert_eq!(first, "0: (λa. a a) (λa. a a)\n");
    assert_eq!(output.status.code(), Some(4), "the output could not be written");
    assert_eq!(text(&output.stderr), "", "and nobody is told what they already know");
}
