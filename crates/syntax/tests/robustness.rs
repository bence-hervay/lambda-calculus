//! Parsers and decoders must cope with anything: hostile input is an error
//! value, never a panic, and size is limited by memory, never by the stack.

use lambda_syntax::de_bruijn::{self, IndexBase};
use lambda_syntax::{blc, named};
use lambda_term::analysis::measure;
use lambda_term::{Depth, TermStore};
use proptest::prelude::*;

/// Runs `test` on a thread with a deliberately small stack, so that any
/// recursion proportional to the input fails loudly.
fn with_small_stack(test: impl FnOnce() + Send + 'static) {
    std::thread::Builder::new()
        .stack_size(256 * 1024)
        .spawn(test)
        .expect("thread spawns")
        .join()
        .expect("test passes on a small stack");
}

const NESTING: usize = 200_000;

#[test]
fn deeply_nested_parentheses_parse_and_print() {
    with_small_stack(|| {
        let source = format!("λx. {}x{}", "(".repeat(NESTING), ")".repeat(NESTING));
        let mut store = TermStore::new();
        let term = named::parse(&source, &mut store).unwrap();
        assert_eq!(named::print(&store, term), "λa. a");
    });
}

#[test]
fn deeply_nested_abstractions_survive_every_format() {
    with_small_stack(|| {
        let source = format!("{}0", "λ ".repeat(NESTING));
        let mut store = TermStore::new();
        let term = de_bruijn::parse(&source, &mut store, IndexBase::Zero).unwrap();
        assert_eq!(measure(&store, term).height as usize, NESTING);

        assert_eq!(de_bruijn::print(&store, term, IndexBase::Zero), source);
        let named_text = named::print(&store, term);
        assert_eq!(named::parse(&named_text, &mut store), Ok(term));
        let bits = blc::encode(&store, term);
        assert_eq!(bits.len(), 2 * NESTING + 2);
        assert_eq!(blc::decode(&bits, &mut store), Ok(term));
    });
}

#[test]
fn deeply_right_nested_applications_survive_every_format() {
    with_small_stack(|| {
        // A Church numeral: λf x. f (f (f … x)).
        let source = format!("λf x. {}x{}", "f (".repeat(NESTING), ")".repeat(NESTING));
        let mut store = TermStore::new();
        let term = named::parse(&source, &mut store).unwrap();
        assert_eq!(measure(&store, term).height as usize, NESTING + 2);

        let named_text = named::print(&store, term);
        assert_eq!(named::parse(&named_text, &mut store), Ok(term));
        let nameless = de_bruijn::print(&store, term, IndexBase::One);
        assert_eq!(de_bruijn::parse(&nameless, &mut store, IndexBase::One), Ok(term));
        let bits = blc::encode(&store, term);
        assert_eq!(blc::decode(&bits, &mut store), Ok(term));
    });
}

#[test]
fn long_application_chains_survive_every_format() {
    with_small_stack(|| {
        let source = format!("λx. x{}", " x".repeat(NESTING));
        let mut store = TermStore::new();
        let term = named::parse(&source, &mut store).unwrap();
        assert_eq!(named::print(&store, term), source.replace('x', "a"));
        let bits = blc::encode(&store, term);
        assert_eq!(blc::decode(&bits, &mut store), Ok(term));
    });
}

#[test]
fn an_unclosed_parenthesis_is_found_however_deep() {
    with_small_stack(|| {
        let source = format!("λx. {}x", "(".repeat(NESTING));
        let error = named::parse(&source, &mut TermStore::new()).unwrap_err();
        assert_eq!(error.kind, lambda_syntax::SyntaxErrorKind::UnclosedParenthesis);
        let innermost = u32::try_from("λx. ".len() + NESTING - 1).unwrap();
        assert_eq!(error.span.start, innermost);
    });
}

proptest! {
    #[test]
    fn arbitrary_text_never_panics_a_parser(source in r"[λ\\.()a-c0-2 \n'_-]{0,48}") {
        let mut store = TermStore::new();
        let named_options = named::ParseOptions { free_variables: &["a"], ..Default::default() };
        let named_result = named::parse_with(&source, &mut store, &named_options);
        let nameless_options =
            de_bruijn::ParseOptions { base: IndexBase::Zero, free_variables: Depth::new(1) };
        let nameless_result = de_bruijn::parse_with(&source, &mut store, &nameless_options);
        for error in [named_result.err(), nameless_result.err()].into_iter().flatten() {
            prop_assert!(error.span.start <= error.span.end);
            prop_assert!(error.span.end as usize <= source.len());
            prop_assert!(!error.render(&source).is_empty());
        }
    }

    #[test]
    fn arbitrary_unicode_never_panics_a_parser(source in r"\PC{0,24}") {
        let mut store = TermStore::new();
        if let Err(error) = named::parse(&source, &mut store) {
            prop_assert!(!error.render(&source).is_empty());
        }
        let _ = de_bruijn::parse(&source, &mut store, IndexBase::One);
        let _ = blc::Bits::from_text(&source);
    }

    #[test]
    fn arbitrary_bytes_never_panic_the_decoder(bytes in proptest::collection::vec(any::<u8>(), 0..64)) {
        let bits = blc::Bits::from_bytes(&bytes);
        let mut store = TermStore::new();
        let _ = blc::decode(&bits, &mut store);
        let options = blc::DecodeOptions { free_variables: Depth::new(3) };
        if let Err(error) = blc::decode_prefix(&bits, &mut store, &options) {
            prop_assert!(error.position <= bits.len());
        }
    }
}
