//! Every parser and decoder of the crate under hostile input: arbitrary
//! bytes, arbitrary characters, soups of the notations' own tokens, valid
//! texts with random edits, and single pieces repeated until the input is
//! large.
//!
//! Whatever comes in, a parser answers in time, without a panic and on a
//! small stack; an error points at what it is about, in whole characters
//! inside the input, and renders; and whatever parses reads back as the
//! same term after printing, in its own notation and in the others, also
//! when its free variables are given other names.
//!
//! A plain test run tries a few hundred inputs of each kind, which takes
//! about a second. A campaign on the build machine runs millions:
//!
//! ```text
//! PROPTEST_CASES=2000000 cargo test -p lambda-syntax --test hostile_input -- --skip long_repetition
//! PROPTEST_CASES=100000 cargo test -p lambda-syntax --test hostile_input long_repetition
//! ```
//!
//! The second line runs a thirty-second of its count, as each of those
//! inputs is up to some megabytes. An input that ever taught the campaign
//! something is kept in [`FOUND`] and checked on every run.

use std::collections::HashMap;
use std::fmt::Display;
use std::panic;
use std::sync::mpsc::{self, RecvTimeoutError};
use std::thread;
use std::time::Duration;

use lambda_syntax::blc::{self, Bits, DecodeErrorKind, DecodeOptions};
use lambda_syntax::de_bruijn::{self, IndexBase};
use lambda_syntax::entries::{EntriesErrorKind, Fragment, entries};
use lambda_syntax::{LambdaSymbol, Location, Span, SyntaxError, SyntaxErrorKind, named};
use lambda_term::testing::{SMALL_STACK, trees};
use lambda_term::{Depth, TermId, TermStore};
use proptest::prelude::*;
use proptest::sample::{Index, select};

/// How long one input may take, all parsers together. Each takes a small
/// fraction of a second even on the largest inputs below: this bound only
/// tells a hang from slowness.
const DEADLINE: Duration = Duration::from_secs(30);

/// The free variables the named notation is given.
const FREE_NAMES: [&str; 2] = ["a", "b"];

/// Other names for two free variables, among them the names the printer
/// gives binders.
const OTHER_FREE_NAMES: [[&str; 2]; 5] =
    [["b", "a"], ["aa", "a"], ["c", "b"], ["a'", "a_1"], ["_", "z"]];

/// Inputs that taught the campaign something, each with what it showed.
/// None has found a fault in a parser so far.
const FOUND: [(&str, &str); 1] =
    [("0１", "a malformed number may end in characters that continue a name but cannot start one")];

/// Pieces of the notations and of their neighbours: tokens, numbers at the
/// limits, comments, line endings, and characters that look like tokens or
/// change length when their case changes.
static PIECES: [&str; 62] = [
    "λ",
    "\\",
    ".",
    "(",
    ")",
    " ",
    "  ",
    "\t",
    "\n",
    "\r\n",
    "\r",
    "--",
    "-- a note\n",
    "{-",
    "-",
    "a",
    "b",
    "x",
    "y'",
    "_",
    "a_1",
    "id",
    "K",
    "S",
    "free",
    "0",
    "1",
    "2",
    "9",
    "01",
    "10",
    "12ab",
    "2147483646",
    "2147483647",
    "4294967295",
    "4294967296",
    "18446744073709551616",
    "λx.",
    "λa b.",
    "λ.",
    "λ0",
    "λ 1",
    "(λx. x x)",
    "=",
    "id = ",
    "é",
    "e\u{301}",
    "Λ",
    "ı",
    "ß",
    "ﬃ",
    "１",
    "\u{a0}",
    "\u{2028}",
    "\u{feff}",
    "\u{200b}",
    "\u{0}",
    "\u{7f}",
    "🦀",
    "\u{10ffff}",
    "\u{fffd}",
    "\"",
];

/// Runs `check` on a thread with a small stack, and fails if it panics or
/// does not finish within [`DEADLINE`].
fn in_time(input: &str, check: impl FnOnce(&str) + Send + 'static) {
    let owned = input.to_owned();
    let (finished, waiting) = mpsc::channel();
    let worker = thread::Builder::new()
        .stack_size(SMALL_STACK)
        .spawn(move || {
            check(&owned);
            let _ = finished.send(());
        })
        .expect("the thread starts");
    match waiting.recv_timeout(DEADLINE) {
        Ok(()) => worker.join().expect("the check finished"),
        Err(RecvTimeoutError::Disconnected) => {
            panic::resume_unwind(worker.join().expect_err("the check panicked"));
        }
        Err(RecvTimeoutError::Timeout) => {
            let shown: String = input.chars().take(200).collect();
            panic!("no answer within {DEADLINE:?} for {} bytes: {shown:?}", input.len());
        }
    }
}

/// Checks that `span`, reported by `what` for `source`, covers whole
/// characters inside `source`, and that `rendered` starts with its
/// location.
fn check_span(source: &str, span: Span, what: &dyn Display, rendered: &str) {
    let (start, end) = (span.start as usize, span.end as usize);
    assert!(start <= end && end <= source.len(), "{what}: {span:?} is outside {source:?}");
    assert!(
        source.is_char_boundary(start) && source.is_char_boundary(end),
        "{what}: {span:?} splits a character of {source:?}"
    );
    check_location(source, span.location(source), what);
    assert!(
        rendered.starts_with(&format!("{}: ", span.location(source))),
        "{what}: {rendered:?} does not start with its location"
    );
}

/// Checks that a syntax error points at what it is about.
fn check_syntax_error(source: &str, error: &SyntaxError) {
    check_span(source, error.span, error, &error.render(source));
    let text = error.span.text(source);
    let is_number = !text.is_empty() && text.bytes().all(|byte| byte.is_ascii_digit());
    let wrong = || format!("{error:?} points at {text:?} in {source:?}");
    match &error.kind {
        SyntaxErrorKind::UnexpectedCharacter(character) => {
            assert_eq!(text, character.to_string(), "{}", wrong());
        }
        SyntaxErrorKind::UnboundVariable(name) | SyntaxErrorKind::DefinitionNotClosed(name) => {
            assert_eq!(text, name, "{}", wrong());
        }
        SyntaxErrorKind::UnclosedParenthesis => assert_eq!(text, "(", "{}", wrong()),
        SyntaxErrorKind::UnmatchedParenthesis => assert_eq!(text, ")", "{}", wrong()),
        SyntaxErrorKind::UnexpectedDot => assert_eq!(text, ".", "{}", wrong()),
        SyntaxErrorKind::UnexpectedNumber
        | SyntaxErrorKind::IndexBelowBase
        | SyntaxErrorKind::IndexTooLarge
        | SyntaxErrorKind::UnboundIndex(_) => assert!(is_number, "{}", wrong()),
        SyntaxErrorKind::MalformedNumber => {
            let digits = text.bytes().take_while(u8::is_ascii_digit).count();
            // Digits, then characters that may continue a name.
            let rest = format!("a{}", &text[digits..]);
            assert!(digits > 0 && digits < text.len() && named::is_name(&rest), "{}", wrong());
        }
        SyntaxErrorKind::UnexpectedIdentifier => assert!(named::is_name(text), "{}", wrong()),
        // Something is missing here: the span is where it should be.
        SyntaxErrorKind::ExpectedTerm
        | SyntaxErrorKind::ExpectedBinder
        | SyntaxErrorKind::ExpectedDot => {}
        SyntaxErrorKind::SourceTooLarge => panic!("{} for {} bytes", wrong(), source.len()),
    }
}

/// Checks that `location` names a line and a column that exist in `source`.
fn check_location(source: &str, location: Location, what: &dyn Display) {
    let lines = source.split('\n').collect::<Vec<_>>();
    let line = location.line.get() as usize;
    assert!(line >= 1 && line <= lines.len(), "{what}: line {line} of {source:?}");
    let column = location.column.get() as usize;
    let characters = lines[line - 1].chars().count();
    assert!(column >= 1 && column <= characters + 1, "{what}: column {column} of {source:?}");
}

/// Every parser and decoder, run on `source` with every option that changes
/// how it reads.
fn check_every_parser(source: &str) {
    check_named(source);
    check_de_bruijn(source);
    check_bits(source);
    check_entries(source);
}

fn check_named(source: &str) {
    let mut store = TermStore::new();
    match named::parse(source, &mut store) {
        Ok(term) => check_round_trips(&mut store, term, &[]),
        Err(error) => check_syntax_error(source, &error),
    }
    let identity = named::parse("λx. x", &mut store).unwrap();
    let constant = named::parse("λx y. x", &mut store).unwrap();
    let definitions: HashMap<&str, TermId> = HashMap::from([("id", identity), ("K", constant)]);
    let options = named::ParseOptions { free_variables: &FREE_NAMES, definitions: &definitions };
    match named::parse_with(source, &mut store, options) {
        Ok(term) => check_round_trips(&mut store, term, &FREE_NAMES),
        Err(error) => check_syntax_error(source, &error),
    }
}

fn check_de_bruijn(source: &str) {
    let mut store = TermStore::new();
    for base in [IndexBase::Zero, IndexBase::One] {
        for free_depth in [Depth::ZERO, Depth::new(2)] {
            let options = de_bruijn::ParseOptions { base, free_depth };
            match de_bruijn::parse_with(source, &mut store, options) {
                Ok(term) => {
                    for lambda in LambdaSymbol::ALL {
                        let print_options = de_bruijn::PrintOptions { base, lambda };
                        let text = de_bruijn::print_with(&store, term, print_options);
                        assert_eq!(
                            de_bruijn::parse_with(&text, &mut store, options),
                            Ok(term),
                            "{source:?} printed as {text:?}"
                        );
                    }
                    let free_names = ["c", "d"];
                    check_round_trips(&mut store, term, &free_names[..free_depth.get() as usize]);
                }
                Err(error) => check_syntax_error(source, &error),
            }
        }
    }
}

fn check_bits(source: &str) {
    let bits = match Bits::from_text(source) {
        Ok(bits) => bits,
        Err(error) => {
            check_span(source, error.span, &error, &error.render(source));
            assert_eq!(error.span.text(source).chars().next(), Some(error.character));
            return;
        }
    };
    check_decoders(&bits, Some(source));
}

/// Decodes `bits`, read from `source` if they were, in every way there is.
fn check_decoders(bits: &Bits, source: Option<&str>) {
    let mut store = TermStore::new();
    for free_depth in [Depth::ZERO, Depth::new(3)] {
        let options = DecodeOptions { free_depth };
        let whole = blc::decode_with(bits, &mut store, options);
        let prefix = blc::decode_prefix_with(bits, &mut store, options);
        match (&whole, &prefix) {
            (Ok(term), Ok((first, end))) => {
                assert_eq!((term, *end), (first, bits.end()));
                assert_eq!(&blc::encode(&store, *term), bits, "the encoding is unique");
            }
            (Err(_), Ok((term, end))) => {
                let read: Bits = bits.iter().take(end.get() as usize).collect();
                assert_eq!(blc::encode(&store, *term), read, "the encoding is unique");
                assert_eq!(bits.after(*end).len(), bits.len() - read.len());
            }
            (Ok(_), Err(error)) => panic!("{bits:?} decodes whole but not as a prefix: {error}"),
            (Err(_), Err(_)) => {}
        }
        let prefix_end = prefix.as_ref().ok().map(|&(_, end)| end);
        for error in [whole.err(), prefix.err()].into_iter().flatten() {
            assert!(error.position <= bits.end(), "{error} in {} bits", bits.len());
            let bit = usize::try_from(error.position.get()).ok().and_then(|at| bits.get(at));
            match error.kind {
                DecodeErrorKind::UnexpectedEnd => assert_eq!(error.position, bits.end()),
                // Where the term ends and the bits do not.
                DecodeErrorKind::TrailingBits => assert_eq!(Some(error.position), prefix_end),
                // At the first bit of the variable, which is a one.
                DecodeErrorKind::UnboundIndex(_) | DecodeErrorKind::IndexTooLarge => {
                    assert_eq!(bit, Some(true), "{error} in {bits:?}");
                }
            }
            if let Some(source) = source {
                let span = error.position.span_in(source);
                check_span(source, span, &error, &error.render(source));
            }
        }
    }
}

fn check_entries(source: &str) {
    let found = match entries(source) {
        Ok(found) => found,
        Err(error) => {
            check_span(source, error.span, &error, &error.render(source));
            match error.kind {
                // The text of an indented line, without its indentation.
                EntriesErrorKind::NothingToContinue => {
                    let text = error.span.text(source);
                    assert!(!text.is_empty() && text.trim() == text, "{error} in {source:?}");
                    let before = source[..error.span.start as usize].chars().next_back();
                    assert!(before.is_some_and(char::is_whitespace), "{error} in {source:?}");
                }
                EntriesErrorKind::SourceTooLarge => panic!("{error} for {} bytes", source.len()),
            }
            return;
        }
    };
    // Where each line starts, to find lines without walking the text again
    // for every entry.
    let line_starts: Vec<usize> = std::iter::once(0)
        .chain(source.match_indices('\n').map(|(offset, _)| offset + 1))
        .collect();
    let mut previous_end = 0;
    for entry in &found {
        let whole = entry.whole();
        assert!(whole.span().start >= previous_end, "entries overlap in {source:?}");
        previous_end = whole.span().end;
        let line = line_starts.partition_point(|&start| start <= whole.span().start as usize);
        assert_eq!(entry.line().get() as usize, line, "{entry:?} in {source:?}");
        for fragment in [entry.head(), entry.body(), whole] {
            check_fragment(source, fragment);
            for derived in [
                fragment.trimmed(),
                fragment.trimmed_start(),
                fragment.trimmed_end(),
                fragment.without_comment(),
                fragment.first_line(),
            ] {
                check_fragment(source, derived);
            }
            for word in fragment.words() {
                check_fragment(source, word);
            }
            if let Some((name, rest)) = fragment.split_name() {
                check_fragment(source, name);
                check_fragment(source, rest);
            }
        }
    }
}

/// Checks that `fragment` stands where it says in `source`.
fn check_fragment(source: &str, fragment: Fragment<'_>) {
    let span = fragment.span();
    let (start, end) = (span.start as usize, span.end as usize);
    assert!(start <= end && end <= source.len(), "{fragment:?} is outside {source:?}");
    assert_eq!(source.get(start..end), Some(fragment.text), "{fragment:?} in {source:?}");
}

/// Checks that `term`, whose innermost free variables are named `free`,
/// reads back from its text in the named notation, the de Bruijn notation
/// and binary lambda calculus.
fn check_round_trips(store: &mut TermStore, term: TermId, free: &[&str]) {
    let free_depth = store.free_depth(term);
    assert!(free_depth.get() as usize <= free.len());
    // The same free variables under other names: names the printer would
    // choose for binders, and the given names the other way round.
    let renamed = OTHER_FREE_NAMES.iter().map(|names| &names[..free.len().min(names.len())]);
    for names in std::iter::once(free).chain(renamed) {
        if names.len() < free_depth.get() as usize {
            continue;
        }
        for lambda in LambdaSymbol::ALL {
            let print_options = named::PrintOptions { free_variables: names, lambda };
            let text = named::print_with(store, term, print_options);
            let parse_options = named::ParseOptions { free_variables: names, ..Default::default() };
            let read = named::parse_with(&text, store, parse_options);
            assert_eq!(read, Ok(term), "printed with {names:?} as {text:?}");
        }
    }
    let nameless = de_bruijn::print(store, term, IndexBase::One);
    let nameless_options = de_bruijn::ParseOptions { base: IndexBase::One, free_depth };
    assert_eq!(de_bruijn::parse_with(&nameless, store, nameless_options), Ok(term));
    let bits = blc::encode(store, term);
    let decoded = blc::decode_with(&bits, store, DecodeOptions { free_depth });
    assert_eq!(decoded, Ok(term), "encoded as {bits:?}");
}

/// Arbitrary bytes, read as text with every invalid sequence replaced.
fn arbitrary_bytes() -> impl Strategy<Value = String> {
    proptest::collection::vec(any::<u8>(), 0..256)
        .prop_map(|bytes| String::from_utf8_lossy(&bytes).into_owned())
}

/// Arbitrary characters, control characters and unassigned ones included.
fn arbitrary_characters() -> impl Strategy<Value = String> {
    proptest::collection::vec(any::<char>(), 0..96).prop_map(String::from_iter)
}

/// Pieces of the notations in any order.
fn soup() -> impl Strategy<Value = String> {
    proptest::collection::vec(select(&PIECES[..]), 0..64).prop_map(|pieces| pieces.concat())
}

/// A change to a text: a piece put in, characters taken out, or characters
/// written twice.
#[derive(Clone, Debug)]
enum Edit {
    Insert(Index, &'static str),
    Delete(Index, usize),
    Repeat(Index, usize),
}

fn edit() -> impl Strategy<Value = Edit> {
    prop_oneof![
        (any::<Index>(), select(&PIECES[..])).prop_map(|(at, piece)| Edit::Insert(at, piece)),
        (any::<Index>(), 1..4_usize).prop_map(|(at, length)| Edit::Delete(at, length)),
        (any::<Index>(), 1..8_usize).prop_map(|(at, length)| Edit::Repeat(at, length)),
    ]
}

fn apply(text: &str, edits: &[Edit]) -> String {
    let mut characters: Vec<char> = text.chars().collect();
    for edit in edits {
        let length = characters.len();
        match edit {
            Edit::Insert(at, piece) => {
                let at = at.index(length + 1);
                characters.splice(at..at, piece.chars());
            }
            Edit::Delete(at, count) if length > 0 => {
                let at = at.index(length);
                characters.drain(at..(at + count).min(length));
            }
            Edit::Repeat(at, count) if length > 0 => {
                let at = at.index(length);
                let repeated: Vec<char> = characters[at..(at + count).min(length)].to_vec();
                characters.splice(at..at, repeated);
            }
            Edit::Delete(..) | Edit::Repeat(..) => {}
        }
    }
    characters.into_iter().collect()
}

/// The text of a random term in one of the three notations, with a few
/// random edits: input that is nearly right, which reaches deeper into a
/// parser than noise does.
fn edited_term() -> impl Strategy<Value = String> {
    (trees(48, 2), 0..4_u8, proptest::collection::vec(edit(), 0..5)).prop_map(
        |(tree, notation, edits)| {
            let mut store = TermStore::new();
            let term = store.insert_tree(&tree);
            let text = match notation {
                0 => named::print_with(
                    &store,
                    term,
                    named::PrintOptions { free_variables: &FREE_NAMES, ..Default::default() },
                ),
                1 => de_bruijn::print(&store, term, IndexBase::One),
                2 => de_bruijn::print(&store, term, IndexBase::Zero),
                _ => blc::encode(&store, term).to_text(),
            };
            apply(&text, &edits)
        },
    )
}

/// A few pieces repeated until the input is up to some megabytes long.
fn repeated() -> impl Strategy<Value = String> {
    (
        proptest::collection::vec(select(&PIECES[..]), 0..3),
        proptest::collection::vec(select(&PIECES[..]), 1..4),
        1..100_000_usize,
        proptest::collection::vec(select(&PIECES[..]), 0..3),
    )
        .prop_map(|(before, unit, times, after)| {
            [before.concat(), unit.concat().repeat(times), after.concat()].concat()
        })
}

#[test]
fn every_input_that_taught_the_campaign_something_passes_its_checks() {
    for (input, lesson) in FOUND {
        let result = panic::catch_unwind(|| in_time(input, check_every_parser));
        assert!(result.is_ok(), "{input:?}, which showed that {lesson}");
    }
}

proptest! {
    #[test]
    fn arbitrary_bytes_are_read_or_refused_in_place(source in arbitrary_bytes()) {
        in_time(&source, check_every_parser);
    }

    #[test]
    fn arbitrary_characters_are_read_or_refused_in_place(source in arbitrary_characters()) {
        in_time(&source, check_every_parser);
    }

    #[test]
    fn a_soup_of_tokens_is_read_or_refused_in_place(source in soup()) {
        in_time(&source, check_every_parser);
    }

    #[test]
    fn an_edited_term_is_read_or_refused_in_place(source in edited_term()) {
        in_time(&source, check_every_parser);
    }

    #[test]
    fn arbitrary_bytes_decode_or_are_refused_in_place(
        bytes in proptest::collection::vec(any::<u8>(), 0..64),
    ) {
        let bits = Bits::from_bytes(&bytes);
        in_time("", move |_| check_decoders(&bits, None));
    }
}

proptest! {
    // Each input is up to some megabytes: a thirty-second of the usual number.
    #![proptest_config(ProptestConfig {
        cases: ProptestConfig::default().cases.div_ceil(32),
        ..ProptestConfig::default()
    })]

    #[test]
    fn a_long_repetition_is_read_or_refused_in_place(source in repeated()) {
        in_time(&source, check_every_parser);
    }
}
