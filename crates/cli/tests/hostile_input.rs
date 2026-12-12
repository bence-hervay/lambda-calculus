//! The command's reading of a term under hostile input: arbitrary bytes, a
//! soup of the notations' tokens, and valid terms with random edits, on
//! standard input in every format the command reads, closed and with free
//! variables.
//!
//! Whatever comes in, the command answers in time and without a panic,
//! either with the term or with a refusal that says where in the input the
//! problem is; and a term it accepts converts to every format and back to
//! itself. A plain test run tries a few hundred inputs of each kind, which
//! takes about a second; a campaign on the build machine runs a few hundred
//! thousand with
//! `PROPTEST_CASES=200000 cargo test -p lambda-cli --test hostile_input`.

use std::panic;
use std::sync::mpsc::{self, RecvTimeoutError};
use std::thread;
use std::time::Duration;

use lambda_cli::ExitStatus;
use lambda_syntax::de_bruijn::{self, IndexBase};
use lambda_syntax::{blc, named};
use lambda_term::TermStore;
use lambda_term::testing::trees;
use proptest::prelude::*;
use proptest::sample::{Index, select};

/// How long one input may take, every format together. Each run takes a
/// small fraction of a second: this bound only tells a hang from slowness.
const DEADLINE: Duration = Duration::from_secs(60);

/// The formats the command reads and writes.
const FORMATS: [&str; 5] = ["named", "de-bruijn-0", "de-bruijn-1", "blc", "blc-bytes"];

/// The format a term is compared in after its round trips.
const PIVOT: &str = "de-bruijn-0";

/// Pieces of the formats the command reads.
static PIECES: [&str; 40] = [
    "λ",
    "\\",
    ".",
    "(",
    ")",
    " ",
    "\t",
    "\n",
    "\r\n",
    "--",
    "-- a note\n",
    "a",
    "b",
    "x",
    "y'",
    "_",
    "id",
    "0",
    "1",
    "2",
    "9",
    "10",
    "12ab",
    "2147483647",
    "4294967296",
    "λx.",
    "λa b.",
    "λ 1",
    "(λx. x x)",
    "0010",
    "0100100010",
    "00",
    "01",
    "é",
    "Λ",
    "\u{a0}",
    "\u{feff}",
    "\u{0}",
    "🦀",
    "\u{fffd}",
];

/// The options of `convert` that take a value, the file options aside.
static OPTIONS: [&str; 7] =
    ["--from", "--to", "--free", "--free-depth", "--lambda", "--text-limit", "--bit-limit"];

/// Values for them: right, wrong, at the limits and past them.
static VALUES: [&str; 24] = [
    "0",
    "1",
    "2",
    "-1",
    "4294967295",
    "4294967296",
    "18446744073709551616",
    "unlimited",
    "a",
    "a,b",
    "a,a",
    "a,,b",
    "x y",
    "",
    "λ",
    "named",
    "blc",
    "blc-bytes",
    "de-bruijn-0",
    "greek",
    "backslash",
    "-",
    " ",
    "1e3",
];

/// Runs `lambda` with `arguments` and `input` on standard input.
fn lambda(arguments: &[&str], input: &[u8]) -> (ExitStatus, Vec<u8>, String) {
    let mut input = input;
    let mut output = Vec::new();
    let mut error = Vec::new();
    let status = lambda_cli::run(
        ["lambda"].into_iter().chain(arguments.iter().copied()),
        &mut input,
        &mut output,
        &mut error,
    );
    (status, output, String::from_utf8(error).expect("messages are UTF-8"))
}

/// Runs `check` on `input` on a thread of its own, and fails if it panics
/// or does not finish within [`DEADLINE`].
fn in_time(input: Vec<u8>, check: fn(&[u8])) {
    let shown = String::from_utf8_lossy(&input[..input.len().min(200)]).into_owned();
    let (finished, waiting) = mpsc::channel();
    let worker = thread::spawn(move || {
        check(&input);
        let _ = finished.send(());
    });
    match waiting.recv_timeout(DEADLINE) {
        Ok(()) => worker.join().expect("the check finished"),
        Err(RecvTimeoutError::Disconnected) => {
            panic::resume_unwind(worker.join().expect_err("the check panicked"));
        }
        Err(RecvTimeoutError::Timeout) => panic!("no answer within {DEADLINE:?} for {shown:?}"),
    }
}

/// Converts `input` from every format, closed and with two free variables,
/// and every term that is read through every format and back.
fn check_every_format(input: &[u8]) {
    for from in FORMATS {
        for free in [&[][..], &["--free", "a,b"][..]] {
            let arguments = [&["convert", "--from", from][..], free, &["--to", PIVOT][..]].concat();
            let (status, output, error) = lambda(&arguments, input);
            match status {
                ExitStatus::Success => {
                    assert_eq!(error, "", "{arguments:?}");
                    check_round_trips(&output, free);
                }
                ExitStatus::Refused => {
                    assert!(output.is_empty(), "{arguments:?} refused and wrote {output:?}");
                    check_refusal(input, &error, &arguments);
                }
                other => panic!("{arguments:?} ended with {other:?}: {error}"),
            }
        }
    }
}

/// Checks that `term`, written in the pivot format with the given free
/// variables, is written alike after it went through every format.
fn check_round_trips(term: &[u8], free: &[&str]) {
    for to in FORMATS {
        let there = [&["convert", "--from", PIVOT][..], free, &["--to", to][..]].concat();
        let (status, written, error) = lambda(&there, term);
        assert_eq!(status, ExitStatus::Success, "{there:?} on {term:?}: {error}");
        let back = [&["convert", "--from", to][..], free, &["--to", PIVOT][..]].concat();
        let (status, read, error) = lambda(&back, &written);
        assert_eq!(status, ExitStatus::Success, "{back:?} on {written:?}: {error}");
        assert_eq!(
            String::from_utf8_lossy(&read),
            String::from_utf8_lossy(term),
            "through {to} as {written:?}"
        );
    }
}

/// Checks that a refusal of `input` names standard input and, where it
/// gives a line and a column, that they are in the input.
fn check_refusal(input: &[u8], error: &str, arguments: &[&str]) {
    let Some(rest) = error.strip_prefix("error: <standard input>:") else {
        panic!("{arguments:?}: {error:?} does not name standard input");
    };
    assert!(error.ends_with('\n'), "{error:?}");
    if rest.starts_with(' ') {
        return;
    }
    let mut parts = rest.splitn(3, ':');
    let (Some(line), Some(column)) = (parts.next(), parts.next()) else {
        panic!("{arguments:?}: {error:?} has no location");
    };
    let line: usize = line.parse().unwrap_or_else(|_| panic!("{arguments:?}: {error:?}"));
    let column: usize = column.parse().unwrap_or_else(|_| panic!("{arguments:?}: {error:?}"));
    let text = std::str::from_utf8(input).expect("a location is given in text only");
    let lines: Vec<&str> = text.split('\n').collect();
    assert!(line >= 1 && line <= lines.len(), "{arguments:?}: {error:?}");
    assert!(
        column >= 1 && column <= lines[line - 1].chars().count() + 1,
        "{arguments:?}: {error:?}"
    );
}

/// Arbitrary bytes.
fn arbitrary_bytes() -> impl Strategy<Value = Vec<u8>> {
    proptest::collection::vec(any::<u8>(), 0..128)
}

/// Pieces of the formats in any order.
fn soup() -> impl Strategy<Value = Vec<u8>> {
    proptest::collection::vec(select(&PIECES[..]), 0..48)
        .prop_map(|pieces| pieces.concat().into_bytes())
}

/// The bytes of a random term in one of the formats, with a few random
/// bytes put in or taken out.
fn edited_term() -> impl Strategy<Value = Vec<u8>> {
    let edit = (any::<bool>(), any::<Index>(), any::<u8>());
    (trees(32, 2), 0..5_u8, proptest::collection::vec(edit, 0..4)).prop_map(
        |(tree, format, edits)| {
            let mut store = TermStore::new();
            let term = store.insert_tree(&tree);
            let mut bytes = match format {
                0 => named::print_with(
                    &store,
                    term,
                    named::PrintOptions { free_variables: &["a", "b"], ..Default::default() },
                )
                .into_bytes(),
                1 => de_bruijn::print(&store, term, IndexBase::Zero).into_bytes(),
                2 => de_bruijn::print(&store, term, IndexBase::One).into_bytes(),
                3 => blc::encode(&store, term).to_text().into_bytes(),
                _ => blc::encode(&store, term).as_bytes().to_vec(),
            };
            for (insert, at, byte) in edits {
                if insert {
                    bytes.insert(at.index(bytes.len() + 1), byte);
                } else if !bytes.is_empty() {
                    bytes.remove(at.index(bytes.len()));
                }
            }
            bytes
        },
    )
}

/// Runs `convert` with `options` on `term`, and checks that it converts the
/// term, refuses it, or refuses the options, and says so on the right
/// stream.
fn check_options(options: &[(&str, &str)], term: &str) {
    let mut arguments = vec!["convert"];
    for (option, value) in options {
        arguments.extend([*option, *value]);
    }
    arguments.extend(["--", term]);
    let (status, output, error) = lambda(&arguments, b"");
    match status {
        ExitStatus::Success => assert_eq!(error, "", "{arguments:?}"),
        ExitStatus::Refused | ExitStatus::Usage => {
            assert!(output.is_empty(), "{arguments:?} failed and wrote {output:?}");
            assert!(error.starts_with("error: "), "{arguments:?}: {error:?}");
        }
        other => panic!("{arguments:?} ended with {other:?}: {error}"),
    }
}

proptest! {
    #[test]
    fn arbitrary_bytes_are_read_or_refused_in_place(input in arbitrary_bytes()) {
        in_time(input, check_every_format);
    }

    #[test]
    fn a_soup_of_tokens_is_read_or_refused_in_place(input in soup()) {
        in_time(input, check_every_format);
    }

    #[test]
    fn an_edited_term_is_read_or_refused_in_place(input in edited_term()) {
        in_time(input, check_every_format);
    }

    #[test]
    fn arbitrary_options_are_taken_or_refused_with_a_message(
        options in proptest::collection::vec((select(&OPTIONS[..]), select(&VALUES[..])), 0..5),
        term in soup(),
    ) {
        let term = String::from_utf8(term).expect("the pieces are text");
        check_options(&options, &term);
    }
}
