//! Size is limited by memory, never by the stack: every format reads and
//! writes terms nested far deeper than the host stack could recurse. What
//! the parsers make of hostile input is in `hostile_input.rs`.

use lambda_syntax::de_bruijn::{self, IndexBase};
use lambda_syntax::{blc, graph, named};
use lambda_term::TermStore;
use lambda_term::analysis::measure;
use lambda_term::testing::with_small_stack;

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
        assert_eq!(graph::decode(&graph::encode(&store, term), &mut store), Ok(term));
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
        assert_eq!(graph::decode(&graph::encode(&store, term), &mut store), Ok(term));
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
        assert_eq!(graph::decode(&graph::encode(&store, term), &mut store), Ok(term));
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
