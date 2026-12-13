//! `lambda run`: a program applied to bytes in the convention of binary
//! lambda calculus, the bytes it writes, and the refusals of what it
//! reads and reduces to.

use lambda_cli::ExitStatus;
use lambda_syntax::blc::{self, stream};
use lambda_syntax::named;
use lambda_term::TermStore;

use crate::support::{Scratch, lambda_reading};

/// Writes `program`, given in the named notation, into `name` in the
/// scratch directory as binary lambda calculus: the characters 0 and 1,
/// or packed into bytes if `packed`.
fn program_file(scratch: &Scratch, name: &str, program: &str, packed: bool) -> String {
    let mut store = TermStore::new();
    let term = named::parse(program, &mut store).unwrap();
    let bits = blc::encode(&store, term);
    let path = scratch.path(name);
    let contents = if packed { bits.as_bytes().to_vec() } else { bits.to_text().into_bytes() };
    std::fs::write(&path, contents).unwrap();
    path
}

/// A program that writes `bytes` whatever it reads, in the named notation.
fn constant(bytes: &[u8]) -> String {
    let mut store = TermStore::new();
    let output = stream::encode(bytes, &mut store);
    let program = store.abs(output);
    named::print(&store, program)
}

#[test]
fn the_identity_writes_what_it_reads() {
    let scratch = Scratch::new("run-identity");
    let path = program_file(&scratch, "cat.blc", "λinput. input", false);
    let run = lambda_reading(&["run", "--file", &path], b"hello, \xFF\0 world");
    assert_eq!(run.status, ExitStatus::Success, "{}", run.error);
    assert_eq!(run.output, b"hello, \xFF\0 world");
    assert_eq!(run.error, "");
    let run = lambda_reading(&["run", "--file", &path], b"");
    assert_eq!((run.status, run.output.as_slice()), (ExitStatus::Success, &b""[..]));
}

#[test]
fn a_program_is_read_in_any_format_and_its_input_from_a_file() {
    let scratch = Scratch::new("run-formats");
    let packed = program_file(&scratch, "hi.Blc", &constant(b"hi\n"), true);
    let input = scratch.path("input");
    std::fs::write(&input, b"ignored").unwrap();
    for arguments in [
        vec!["run", "--from", "blc-bytes", "--file", &packed],
        vec!["run", "--from", "blc-bytes", "--file", &packed, "--input", &input],
    ] {
        let run = lambda_reading(&arguments, b"");
        assert_eq!(run.status, ExitStatus::Success, "{}", run.error);
        assert_eq!(run.output, b"hi\n");
    }
    // The program on standard input, and the input from a file.
    let named = constant(b"!");
    let run = lambda_reading(
        &["run", "--from", "named", "--file", "-", "--input", &input],
        named.as_bytes(),
    );
    assert_eq!((run.status, run.output.as_slice()), (ExitStatus::Success, &b"!"[..]));
}

#[test]
fn every_byte_goes_through_most_significant_bit_first() {
    let scratch = Scratch::new("run-bytes");
    // The first byte of the input, its bits in the order they come:
    // λs. s (λb r. b) nil applied to the stream gives the first byte's
    // list, and the stream of it alone is what the program writes.
    let path = program_file(&scratch, "first.lambda", "λs. λz. z (s (λb r. b)) (λx y. y)", false);
    let every_byte: Vec<u8> = (0..=u8::MAX).collect();
    for byte in every_byte {
        let run = lambda_reading(&["run", "--file", &path], &[byte, b'x']);
        assert_eq!(run.output, [byte], "{}", run.error);
    }
}

#[test]
fn an_output_that_is_no_list_of_bytes_is_refused_where_it_stops_being_one() {
    let scratch = Scratch::new("run-not-bytes");
    let path = program_file(&scratch, "bad.blc", "λinput. λx. x", false);
    let run = lambda_reading(&["run", "--file", &path], b"abc");
    assert_eq!(run.status, ExitStatus::Refused);
    assert!(run.output.is_empty());
    assert_eq!(
        run.error,
        "error: the program's output is no list of bytes: the stream after 0 bytes is λa. a, \
         which is neither a pair λz. z byte rest nor the end λx y. y\n"
    );
    // A byte of seven bits.
    let mut byte = "(λx y. y)".to_owned();
    for _ in 0..7 {
        byte = format!("(λz. z (λx y. x) {byte})");
    }
    let program = format!("λinput. λz. z {byte} (λx y. y)");
    let short = program_file(&scratch, "short.blc", &program, false);
    let run = lambda_reading(&["run", "--file", &short], b"abc");
    assert_eq!(run.status, ExitStatus::Refused);
    assert!(
        run.error.contains("byte 0 of the stream ends after 7 bits, short of eight"),
        "{}",
        run.error
    );
}

#[test]
fn a_run_out_of_fuel_writes_nothing_and_says_so() {
    let scratch = Scratch::new("run-fuel");
    let path = program_file(&scratch, "loop.blc", "λinput. (λx. x x) (λx. x x)", false);
    let run = lambda_reading(&["run", "--file", &path, "--fuel", "100"], b"");
    assert_eq!(run.status, ExitStatus::Unfinished);
    assert!(run.output.is_empty());
    assert!(run.error.starts_with("note: "), "{}", run.error);
    assert!(run.error.contains("100"), "{}", run.error);
    // The output read back past its limit is no output either.
    let path = program_file(&scratch, "cat.blc", "λinput. input", false);
    let run = lambda_reading(&["run", "--file", &path, "--read-back", "10"], b"abc");
    assert_eq!(run.status, ExitStatus::Unfinished, "{}", run.error);
    assert!(run.output.is_empty());
}

#[test]
fn the_metrics_go_to_the_error_stream() {
    let scratch = Scratch::new("run-metrics");
    let path = program_file(&scratch, "cat.blc", "λinput. (λx. x) input", false);
    let run = lambda_reading(&["run", "--file", &path, "--metrics"], b"ok");
    assert_eq!((run.status, run.output.as_slice()), (ExitStatus::Success, &b"ok"[..]));
    assert!(run.error.contains("beta steps         2\n"), "{}", run.error);
    assert!(run.error.contains("fuel"), "{}", run.error);
}

#[test]
fn what_cannot_be_run_is_refused_before_anything_runs() {
    let run = lambda_reading(&["run", "--file", "-"], b"0010");
    assert_eq!(run.status, ExitStatus::Usage);
    assert!(run.error.contains("cannot both come from standard input"), "{}", run.error);
    let scratch = Scratch::new("run-refused");
    let path = program_file(&scratch, "cat.blc", "λinput. input", false);
    let run = lambda_reading(
        &["run", "--file", &path, "--engine", "stepper", "--strategy", "call-by-name"],
        b"",
    );
    assert_eq!(run.status, ExitStatus::Usage, "{}", run.error);
    assert!(run.error.contains("stops before the normal form"), "{}", run.error);
    let run = lambda_reading(&["run", "--file", &scratch.path("missing.blc")], b"");
    assert_eq!(run.status, ExitStatus::InputOutput, "{}", run.error);
    // Bits that are no closed term.
    let open = scratch.path("open.blc");
    std::fs::write(&open, "0010 10").unwrap();
    let run = lambda_reading(&["run", "--file", &open], b"");
    assert_eq!(run.status, ExitStatus::Refused, "{}", run.error);
}

#[test]
fn a_program_is_given_as_an_argument_or_in_a_file() {
    let run = lambda_reading(&["run", "--from", "named", "λinput. input"], b"abc");
    assert_eq!((run.status, run.output.as_slice()), (ExitStatus::Success, &b"abc"[..]));
    let run = lambda_reading(&["run"], b"abc");
    assert_eq!(run.status, ExitStatus::Usage);
    assert!(run.error.contains("given as an argument or with --file"), "{}", run.error);
}
