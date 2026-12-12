use lambda_term::{Depth, TermStore, TermTree};

use super::{IndexBase, ParseOptions, PrintOptions, parse, parse_with, print, print_with};
use crate::{LambdaSymbol, Span, SyntaxError, SyntaxErrorKind};

fn var(index: u32) -> TermTree {
    TermTree::var(index)
}

fn abs(body: TermTree) -> TermTree {
    TermTree::abs(body)
}

fn app(function: TermTree, argument: TermTree) -> TermTree {
    TermTree::app(function, argument)
}

fn parse_tree(source: &str, base: IndexBase) -> Result<TermTree, SyntaxError> {
    let mut store = TermStore::new();
    parse(source, &mut store, base).map(|term| store.extract_tree(term))
}

fn print_tree(tree: &TermTree, base: IndexBase) -> String {
    let mut store = TermStore::new();
    let term = store.insert_tree(tree);
    print(&store, term, base)
}

fn error(kind: SyntaxErrorKind, start: u32, end: u32) -> SyntaxError {
    SyntaxError { kind, span: Span::new(start, end) }
}

fn s_combinator() -> TermTree {
    abs(abs(abs(app(app(var(2), var(0)), app(var(1), var(0))))))
}

#[test]
fn the_index_base_decides_what_the_innermost_binder_is_called() {
    assert_eq!(parse_tree("λ λ 1", IndexBase::Zero), Ok(abs(abs(var(1)))));
    assert_eq!(parse_tree("λ λ 2", IndexBase::One), Ok(abs(abs(var(1)))));
    assert_eq!(parse_tree("λ λ λ 2 0 (1 0)", IndexBase::Zero), Ok(s_combinator()));
    assert_eq!(parse_tree("λ λ λ 3 1 (2 1)", IndexBase::One), Ok(s_combinator()));
}

#[test]
fn dots_backslashes_and_layout_are_optional_decoration() {
    let expected = parse_tree("λ λ 1 (1 0)", IndexBase::Zero);
    assert_eq!(parse_tree("λ.λ.1 (1 0)", IndexBase::Zero), expected);
    assert_eq!(parse_tree("\\\\1(1 0)", IndexBase::Zero), expected);
    assert_eq!(parse_tree("λλ 1 (1 0) -- two", IndexBase::Zero), expected);
    assert_eq!(parse_tree("(λ (λ ((1) (1 0))))", IndexBase::Zero), expected);
}

#[test]
fn an_abstraction_extends_as_far_right_as_possible() {
    assert_eq!(
        parse_tree("λ 0 λ 0 1", IndexBase::Zero),
        Ok(abs(app(var(0), abs(app(var(0), var(1))))))
    );
    assert_eq!(parse_tree("λ (λ 0) 0", IndexBase::Zero), Ok(abs(app(abs(var(0)), var(0)))));
}

#[test]
fn free_variables_are_accepted_up_to_the_allowance() {
    let mut store = TermStore::new();
    let options = ParseOptions { base: IndexBase::Zero, free_variables: Depth::new(2) };
    let term = parse_with("λ 0 1 2", &mut store, &options).unwrap();
    assert_eq!(store.extract_tree(term), abs(app(app(var(0), var(1)), var(2))));
    assert_eq!(
        parse_with("λ 3", &mut store, &options),
        Err(error(SyntaxErrorKind::UnboundIndex { index: 3, binders: 3 }, 3, 4))
    );
}

#[test]
fn malformed_input_is_reported_with_its_position() {
    use SyntaxErrorKind::{
        ExpectedTerm, IndexBelowBase, IndexTooLarge, UnboundIndex, UnclosedParenthesis,
        UnexpectedDot, UnexpectedIdentifier, UnmatchedParenthesis,
    };
    let zero_based: &[(&str, SyntaxError)] = &[
        ("", error(ExpectedTerm, 0, 0)),
        ("λ", error(ExpectedTerm, 2, 2)),
        ("λ.", error(ExpectedTerm, 3, 3)),
        ("λ ()", error(ExpectedTerm, 4, 5)),
        ("0", error(UnboundIndex { index: 0, binders: 0 }, 0, 1)),
        ("λ 1", error(UnboundIndex { index: 1, binders: 1 }, 3, 4)),
        ("(λ 0) 0", error(UnboundIndex { index: 0, binders: 0 }, 7, 8)),
        ("λ x", error(UnexpectedIdentifier, 3, 4)),
        ("λx. x", error(UnexpectedIdentifier, 2, 3)),
        ("λ 99999999999", error(IndexTooLarge, 3, 14)),
        ("λ 0 . 0", error(UnexpectedDot, 5, 6)),
        ("λ (0", error(UnclosedParenthesis, 3, 4)),
        ("λ 0)", error(UnmatchedParenthesis, 4, 5)),
    ];
    for (source, expected) in zero_based {
        assert_eq!(
            parse_tree(source, IndexBase::Zero).as_ref(),
            Err(expected),
            "source: {source:?}"
        );
    }
    assert_eq!(parse_tree("λ 0", IndexBase::One), Err(error(IndexBelowBase, 3, 4)));
    assert_eq!(
        parse_tree("λ 2", IndexBase::One),
        Err(error(UnboundIndex { index: 1, binders: 1 }, 3, 4))
    );
}

#[test]
fn printing_uses_the_requested_base_and_minimal_parentheses() {
    assert_eq!(print_tree(&s_combinator(), IndexBase::Zero), "λ λ λ 2 0 (1 0)");
    assert_eq!(print_tree(&s_combinator(), IndexBase::One), "λ λ λ 3 1 (2 1)");
    let identity = abs(var(0));
    assert_eq!(print_tree(&app(identity.clone(), identity), IndexBase::Zero), "(λ 0) (λ 0)");
    assert_eq!(print_tree(&abs(app(var(0), abs(var(1)))), IndexBase::Zero), "λ 0 (λ 1)");
}

#[test]
fn free_variables_and_the_lambda_symbol_print_as_asked() {
    let mut store = TermStore::new();
    let term = store.insert_tree(&abs(app(var(0), var(2))));
    let options = PrintOptions { base: IndexBase::One, lambda: LambdaSymbol::Backslash };
    assert_eq!(print_with(&store, term, &options), "\\ 1 3");
}

#[test]
fn the_index_bases_are_named_by_the_number_they_write() {
    assert_eq!(IndexBase::ALL, [IndexBase::Zero, IndexBase::One]);
    assert_eq!(IndexBase::NAMES, ["0", "1"]);
    assert_eq!(IndexBase::ALL[0], IndexBase::default());
    for base in IndexBase::ALL {
        assert_eq!(base.name(), base.offset().to_string());
        assert_eq!(base.to_string(), base.name());
        assert_eq!(base.name().parse(), Ok(base));
        // The name is the number that the innermost variable is written as.
        let mut store = TermStore::new();
        let term = parse(&format!("λ {base}"), &mut store, base).unwrap();
        assert_eq!(store.extract_tree(term), TermTree::abs(TermTree::var(0)));
    }
}

#[test]
fn a_number_that_is_no_index_base_is_rejected_by_name() {
    for given in ["2", "zero", "one", "01", " 1", ""] {
        let error = given.parse::<IndexBase>().unwrap_err();
        assert_eq!((error.kind, error.given.as_str()), ("index base", given));
        assert_eq!(error.expected, IndexBase::NAMES);
    }
    assert_eq!(
        "2".parse::<IndexBase>().unwrap_err().to_string(),
        "unknown index base \"2\": expected 0 or 1"
    );
}
