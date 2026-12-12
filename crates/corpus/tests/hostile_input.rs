//! The readers of the corpus under hostile input: arbitrary bytes, soups of
//! the format's own words, the collections of the repository with random
//! edits, and compressed streams that are not what they claim.
//!
//! Whatever comes in, a reader answers in time and without a panic; an
//! error points inside the input and renders; and what reads decodes. A
//! plain test run tries a few hundred inputs of each kind, which takes well
//! under a second; a campaign on the build machine runs a million with
//! `PROPTEST_CASES=1000000 cargo test -p lambda-corpus --test hostile_input`.

use std::collections::HashSet;
use std::io::Write;
use std::panic;
use std::sync::mpsc::{self, RecvTimeoutError};
use std::thread;
use std::time::Duration;

use flate2::Compression;
use flate2::write::GzEncoder;
use lambda_corpus::external::pairs::{BlcPairs, PairsErrorKind};
use lambda_corpus::reductions::COLLECTIONS;
use lambda_corpus::{Expectation, text};
use lambda_syntax::Span;
use lambda_term::TermStore;
use lambda_term::testing::SMALL_STACK;
use proptest::prelude::*;
use proptest::sample::{Index, select};

/// How long one input may take. Reading takes a small fraction of a second:
/// this bound only tells a hang from slowness.
const DEADLINE: Duration = Duration::from_secs(30);

/// Pieces of the hand-written format and of the pairs of bits.
static PIECES: [&str; 48] = [
    "case ",
    "let ",
    "free ",
    "term ",
    "normal ",
    "diverges",
    "beyond ",
    "normal-order",
    "applicative-order",
    "case",
    "let",
    "K",
    "S",
    "I",
    "id",
    " = ",
    "=",
    "λx. x",
    "λx y. x",
    "(λx. x x) (λx. x x)",
    "a",
    "b",
    " a b",
    "x",
    "λ",
    "(",
    ")",
    ".",
    "-- a note",
    "--",
    "\n",
    "\n\n",
    "\r\n",
    "  ",
    "\t",
    "0010",
    "0100100010",
    "0",
    "1",
    " ",
    "é",
    "🦀",
    "\u{0}",
    "\u{feff}",
    "\u{2028}",
    "4294967296",
    "case one\nterm λx. x\nnormal λx. x\n",
    "let K = λx y. x\n",
];

/// Runs `check` on a thread with a small stack, and fails if it panics or
/// does not finish within [`DEADLINE`].
fn in_time<Input: AsRef<[u8]> + Send + 'static>(input: Input, check: fn(&[u8])) {
    let shown =
        String::from_utf8_lossy(&input.as_ref()[..input.as_ref().len().min(200)]).into_owned();
    let length = input.as_ref().len();
    let (finished, waiting) = mpsc::channel();
    let worker = thread::Builder::new()
        .stack_size(SMALL_STACK)
        .spawn(move || {
            check(input.as_ref());
            let _ = finished.send(());
        })
        .expect("the thread starts");
    match waiting.recv_timeout(DEADLINE) {
        Ok(()) => worker.join().expect("the check finished"),
        Err(RecvTimeoutError::Disconnected) => {
            panic::resume_unwind(worker.join().expect_err("the check panicked"));
        }
        Err(RecvTimeoutError::Timeout) => {
            panic!("no answer within {DEADLINE:?} for {length} bytes: {shown:?}");
        }
    }
}

/// Reads `input`, as text where that is what a reader takes, with every
/// reader of the crate.
fn check_every_reader(input: &[u8]) {
    check_text(&String::from_utf8_lossy(input));
    let lines = input.split(|&byte| byte == b'\n').count();
    check_pairs(BlcPairs::new("hostile", input), lines);
    // Whatever the bytes decompress to, if anything.
    check_pairs(BlcPairs::from_gzip("hostile", input), usize::MAX);
    let mut compressed = GzEncoder::new(Vec::new(), Compression::fast());
    compressed.write_all(input).unwrap();
    let compressed = compressed.finish().unwrap();
    check_pairs(BlcPairs::from_gzip("hostile", &compressed), lines);
}

/// Checks that `span`, reported for `source`, covers whole characters
/// inside it, and that `rendered` starts with its location.
fn check_span(source: &str, span: Span, rendered: &str) {
    let (start, end) = (span.start as usize, span.end as usize);
    assert!(start <= end && end <= source.len(), "{span:?} is outside {source:?}");
    assert!(
        source.is_char_boundary(start) && source.is_char_boundary(end),
        "{span:?} splits a character of {source:?}"
    );
    let location = span.location(source);
    assert!(rendered.starts_with(&format!("{location}: ")), "{rendered:?}");
    assert!(location.line.get() as usize <= source.split('\n').count());
}

fn check_text(source: &str) {
    let cases = match text::read(source, "hostile") {
        Ok(cases) => cases,
        Err(error) => {
            check_span(source, error.span, &error.render(source));
            return;
        }
    };
    assert!(!cases.is_empty(), "a file without cases is refused");
    let lines = source.split('\n').count();
    let mut names = HashSet::new();
    let mut store = TermStore::new();
    for case in &cases {
        assert_eq!(case.suite(), "hostile");
        assert!(names.insert(case.name()), "case {:?} twice in {source:?}", case.name());
        assert!(case.line().get() as usize <= lines);
        // What the reader accepts, it has parsed.
        let decoded = case.decode(&mut store).unwrap_or_else(|error| panic!("{error}"));
        match decoded.expectation {
            Expectation::NormalForm(normal_form) => assert!(store.is_normal(normal_form)),
            Expectation::Diverges => assert!(!store.is_normal(decoded.term)),
        }
    }
}

/// Reads every pair of `pairs`, which come from at most `most` lines.
fn check_pairs<Input: std::io::BufRead>(pairs: BlcPairs<Input>, most: usize) {
    let mut store = TermStore::new();
    let mut read = 0;
    for pair in pairs {
        read += 1;
        match pair {
            Ok(case) => {
                assert!(case.line().get() as usize <= most);
                assert_eq!(case.name(), case.line().to_string());
                if let Err(error) = case.decode(&mut store) {
                    assert_eq!(error.line, case.line());
                    assert!(!error.to_string().is_empty());
                }
            }
            Err(error) => {
                assert!(error.line.get() as usize <= most, "{error}");
                if let PairsErrorKind::InvalidBit { column, .. } = error.kind {
                    assert!(column.get() >= 1);
                }
                assert!(!error.to_string().is_empty());
            }
        }
    }
    assert!(read <= most, "{read} items from {most} lines");
}

/// Arbitrary bytes.
fn arbitrary_bytes() -> impl Strategy<Value = Vec<u8>> {
    proptest::collection::vec(any::<u8>(), 0..512)
}

/// Pieces of the formats in any order.
fn soup() -> impl Strategy<Value = Vec<u8>> {
    proptest::collection::vec(select(&PIECES[..]), 0..64)
        .prop_map(|pieces| pieces.concat().into_bytes())
}

/// A change to a file: a piece put into a line, a line taken out, or a
/// line written twice.
#[derive(Clone, Debug)]
enum Edit {
    Insert(Index, Index, &'static str),
    Delete(Index),
    Repeat(Index, Index),
}

fn edit() -> impl Strategy<Value = Edit> {
    prop_oneof![
        (any::<Index>(), any::<Index>(), select(&PIECES[..]))
            .prop_map(|(line, at, piece)| Edit::Insert(line, at, piece)),
        any::<Index>().prop_map(Edit::Delete),
        (any::<Index>(), any::<Index>()).prop_map(|(line, to)| Edit::Repeat(line, to)),
    ]
}

/// A collection of the repository with a few random edits: input that is
/// nearly right, which reaches deeper into the reader than noise does.
fn edited_collection() -> impl Strategy<Value = Vec<u8>> {
    (select(COLLECTIONS.to_vec()), proptest::collection::vec(edit(), 1..6)).prop_map(
        |(collection, edits)| {
            let mut lines: Vec<String> = collection.source().lines().map(str::to_owned).collect();
            for edit in edits {
                if lines.is_empty() {
                    break;
                }
                match edit {
                    Edit::Insert(line, at, piece) => {
                        let count = lines.len();
                        let line = &mut lines[line.index(count)];
                        let characters: Vec<char> = line.chars().collect();
                        let at = at.index(characters.len() + 1);
                        *line = characters[..at]
                            .iter()
                            .chain(piece.chars().collect::<Vec<_>>().iter())
                            .chain(&characters[at..])
                            .collect();
                    }
                    Edit::Delete(line) => {
                        lines.remove(line.index(lines.len()));
                    }
                    Edit::Repeat(line, to) => {
                        let copy = lines[line.index(lines.len())].clone();
                        lines.insert(to.index(lines.len() + 1), copy);
                    }
                }
            }
            lines.join("\n").into_bytes()
        },
    )
}

#[test]
fn every_collection_of_the_repository_passes_the_checks_unedited() {
    for collection in COLLECTIONS {
        in_time(collection.source(), check_every_reader);
    }
}

proptest! {
    #[test]
    fn arbitrary_bytes_are_read_or_refused_in_place(input in arbitrary_bytes()) {
        in_time(input, check_every_reader);
    }

    #[test]
    fn a_soup_of_words_is_read_or_refused_in_place(input in soup()) {
        in_time(input, check_every_reader);
    }

    #[test]
    fn an_edited_collection_is_read_or_refused_in_place(input in edited_collection()) {
        in_time(input, check_every_reader);
    }
}
