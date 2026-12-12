//! Where a term comes from: the options every subcommand that takes a
//! term shares.

use lambda_cli::ExitStatus;

use crate::support::{Scratch, lambda, lambda_reading, output};

#[test]
fn a_term_comes_from_an_argument_a_file_or_standard_input() {
    let scratch = Scratch::new("input-sources");
    let file = scratch.write("identity.txt", "λx. x\n".as_bytes());
    assert_eq!(output(&["convert", "λx. x"]), "λa. a\n");
    assert_eq!(output(&["convert", "--file", &file]), "λa. a\n");
    assert_eq!(output(&["convert", "-f", &file]), "λa. a\n");
    assert_eq!(lambda_reading(&["convert"], "λx. x\n".as_bytes()).succeeded(), "λa. a\n");
    assert_eq!(lambda_reading(&["convert", "-f", "-"], "λx. x".as_bytes()).succeeded(), "λa. a\n");
}

#[test]
fn standard_input_is_left_alone_when_the_term_comes_from_elsewhere() {
    let scratch = Scratch::new("input-not-read");
    let file = scratch.write("identity.txt", "λx. x".as_bytes());
    let garbage = b"((((";
    assert_eq!(lambda_reading(&["convert", "λy. y"], garbage).succeeded(), "λa. a\n");
    assert_eq!(lambda_reading(&["convert", "-f", &file], garbage).succeeded(), "λa. a\n");
}

#[test]
fn an_argument_and_a_file_together_are_a_usage_error() {
    let both = lambda(&["convert", "-f", "term.txt", "λx. x"]).failed(ExitStatus::Usage);
    assert!(both.contains("'--file <PATH>' cannot be used with '[TERM]'"), "{both}");
}

#[test]
fn a_file_that_is_not_there_is_an_input_failure() {
    let scratch = Scratch::new("input-missing");
    let path = scratch.path("missing.txt");
    for command in ["convert", "reduce", "diagram", "measure"] {
        let message = lambda(&[command, "--file", &path]).failed(ExitStatus::InputOutput);
        assert!(message.starts_with(&format!("error: cannot read {path}: ")), "{message}");
    }
}

#[test]
fn a_problem_in_a_file_is_reported_with_the_name_and_the_line() {
    let scratch = Scratch::new("input-file-error");
    let file = scratch.write("broken.txt", "λf x.\n  f (g x)\n".as_bytes());
    let message = lambda(&["convert", "-f", &file]).failed(ExitStatus::Refused);
    assert_eq!(message, format!("error: {file}:2:6: unbound variable `g`\n  f (g x)\n     ^\n"));
    let bits = scratch.write("broken.blc", b"0010\n00 2\n");
    let message = lambda(&["convert", "--from", "blc", "-f", &bits]).failed(ExitStatus::Refused);
    assert_eq!(message, format!("error: {bits}:2:4: expected `0` or `1`, found '2'\n00 2\n   ^\n"));
}

#[test]
fn text_that_is_not_utf8_is_refused_with_the_offset() {
    let broken = lambda_reading(&["convert"], b"\xcebx. x\xff");
    assert_eq!(
        broken.failed(ExitStatus::Refused),
        "error: <standard input>: the term is not UTF-8 text at byte 0\n"
    );
    let later = lambda_reading(&["convert", "--from", "blc"], b"0010\xff");
    assert_eq!(
        later.failed(ExitStatus::Refused),
        "error: <standard input>: the term is not UTF-8 text at byte 4\n"
    );
}

#[test]
fn bits_may_be_grouped_and_wrapped() {
    let wrapped = "0000 0111\n0011 1010\n";
    assert_eq!(
        lambda_reading(&["convert", "--from", "blc"], wrapped.as_bytes()).succeeded(),
        "λa b. a (a b)\n"
    );
}

#[test]
fn every_subcommand_that_takes_a_term_takes_it_the_same_way() {
    let scratch = Scratch::new("input-everywhere");
    let frames = scratch.path("frames");
    let commands: [&[&str]; 5] = [
        &["convert"],
        &["reduce"],
        &["diagram", "--extent"],
        &["measure"],
        &["frames", "--directory", &frames],
    ];
    for command in commands {
        let open: Vec<&str> = command
            .iter()
            .copied()
            .chain(["--from", "de-bruijn-1", "--free-depth", "1", "λ 2 1"])
            .collect();
        assert_eq!(lambda(&open).status, ExitStatus::Success, "{open:?}");
        let closed: Vec<&str> =
            command.iter().copied().chain(["--from", "de-bruijn-1", "λ 2 1"]).collect();
        let refused = lambda(&closed).failed(ExitStatus::Refused);
        assert!(
            refused.starts_with("error: <argument>:1:3: index 1 (zero-based) reaches past"),
            "{refused}"
        );
        let named: Vec<&str> =
            command.iter().copied().chain(["--library", "--free", "y", "pair y"]).collect();
        assert_eq!(lambda(&named).status, ExitStatus::Success, "{named:?}");
    }
}
