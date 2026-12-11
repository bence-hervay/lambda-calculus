//! The common form of the Scott encodings.
//!
//! A data type with `k` constructors is encoded with `k` leading
//! abstractions, one handler per constructor. A value built by constructor
//! `i` with fields `a`, `b`, … is `λh₀ … hₖ₋₁. hᵢ a b …`: it hands its fields
//! to its own handler. Booleans and comparisons (no fields), optionals,
//! lists, binary numerals, and pairs (a single constructor) all have this
//! form, so they share how they are built and how they are taken apart.

use lambda_term::{Index, Node, TermId, TermStore};

use super::error::Found;

/// The most fields any constructor of this crate has.
const MOST_FIELDS: u32 = 2;

/// The fields of a constructor.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Fields {
    /// A constant such as the empty list.
    None,
    /// One field, such as the rest of a binary numeral.
    One(TermId),
    /// Two fields, such as the head and the tail of a list.
    Two(TermId, TermId),
}

/// The value built by constructor `alternative` of `alternatives` from
/// `fields`, which must be closed.
pub(crate) fn construct(
    alternatives: u32,
    alternative: u32,
    fields: Fields,
    store: &mut TermStore,
) -> TermId {
    debug_assert!(alternative < alternatives, "there is no such constructor");
    let handler = store.var(Index::new(alternatives - 1 - alternative));
    let body = match fields {
        Fields::None => handler,
        Fields::One(field) => store.app(handler, field),
        Fields::Two(first, second) => store.app_many(handler, [first, second]),
    };
    let term = store.abs_many(alternatives, body);
    debug_assert!(store.is_closed(term), "the fields of a value must be closed");
    term
}

/// A value taken apart: which constructor built it, and from what.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Constructed {
    /// The constructor, counted from zero in the order of the binders.
    pub(crate) alternative: u32,
    /// Its fields. They are subterms of a normal form, hence normal, but
    /// not necessarily closed: decoding them finds out.
    pub(crate) fields: Fields,
}

/// Checks the properties every encoded value has: normal and closed.
pub(crate) fn check_is_value(store: &TermStore, term: TermId) -> Result<(), Found> {
    if store.has_redex(term) {
        return Err(Found::Redex);
    }
    if !store.is_closed(term) {
        return Err(Found::FreeVariables { free_depth: store.free_depth(term) });
    }
    Ok(())
}

/// Strips every leading abstraction of `term` and returns how many there
/// were and what is under them.
pub(crate) fn strip_binders(store: &TermStore, term: TermId) -> (u32, TermId) {
    let mut binders = 0;
    let mut body = term;
    while let Node::Abs(inner) = store.node(body) {
        binders += 1;
        body = inner;
    }
    (binders, body)
}

/// Takes apart a value of a data type whose constructors take
/// `field_counts[0]`, `field_counts[1]`, … fields.
pub(crate) fn inspect(
    store: &TermStore,
    term: TermId,
    field_counts: &[u32],
) -> Result<Constructed, Found> {
    check_is_value(store, term)?;
    let (binders, body) = strip_binders(store, term);
    let expected = u32::try_from(field_counts.len()).expect("a data type has few constructors");
    if binders != expected {
        return Err(Found::Binders { expected, found: binders });
    }
    // The body is a variable applied to arguments: it is not an abstraction,
    // because all of those were stripped, and its head is not one, because
    // the term is normal. Walk in from the last argument to the head.
    let mut found = 0_u32;
    let mut innermost: Option<TermId> = None;
    let mut next_innermost: Option<TermId> = None;
    let mut head = body;
    let handler = loop {
        match store.node(head) {
            Node::Var(index) => break index,
            Node::App(function, argument) => {
                found = found.saturating_add(1);
                next_innermost = innermost;
                innermost = Some(argument);
                head = function;
            }
            Node::Abs(_) => unreachable!("a normal form has no abstraction in head position"),
        }
    };
    // The term is closed, so the head is one of the handlers.
    let alternative = binders - 1 - handler.get();
    let takes = field_counts[alternative as usize];
    debug_assert!(takes <= MOST_FIELDS, "no constructor has that many fields");
    if found != takes {
        return Err(Found::Fields { alternative, expected: takes, found });
    }
    let fields = match (innermost, next_innermost) {
        (None, _) => Fields::None,
        (Some(only), None) => Fields::One(only),
        (Some(first), Some(second)) => Fields::Two(first, second),
    };
    Ok(Constructed { alternative, fields })
}

#[cfg(test)]
mod tests {
    use lambda_syntax::named;
    use lambda_term::Depth;

    use super::*;

    fn parse(store: &mut TermStore, source: &str) -> TermId {
        let options = named::ParseOptions { free_variables: &["free"], ..Default::default() };
        named::parse_with(source, store, &options).unwrap_or_else(|error| {
            panic!("test term does not parse:\n{}", error.render(source));
        })
    }

    #[test]
    fn construction_writes_the_textbook_terms() {
        let mut store = TermStore::new();
        let empty = construct(2, 0, Fields::None, &mut store);
        assert_eq!(empty, parse(&mut store, "λn c. n"));
        let item = parse(&mut store, "λx. x");
        let cell = construct(2, 1, Fields::Two(item, empty), &mut store);
        assert_eq!(cell, parse(&mut store, "λn c. c (λx. x) (λn c. n)"));
        let bit = construct(3, 1, Fields::One(item), &mut store);
        assert_eq!(bit, parse(&mut store, "λe z o. z (λx. x)"));
        let pair = construct(1, 0, Fields::Two(empty, item), &mut store);
        assert_eq!(pair, parse(&mut store, "λs. s (λn c. n) (λx. x)"));
    }

    #[test]
    fn inspection_undoes_construction() {
        let mut store = TermStore::new();
        let field = parse(&mut store, "λx. x");
        let other = parse(&mut store, "λx y. y");
        for (alternatives, field_counts) in [(1, &[2][..]), (2, &[0, 2]), (3, &[0, 1, 1])] {
            for (alternative, &count) in (0..alternatives).zip(field_counts) {
                let fields = match count {
                    0 => Fields::None,
                    1 => Fields::One(field),
                    _ => Fields::Two(field, other),
                };
                let term = construct(alternatives, alternative, fields, &mut store);
                assert_eq!(
                    inspect(&store, term, field_counts),
                    Ok(Constructed { alternative, fields })
                );
            }
        }
    }

    #[test]
    fn every_way_of_not_being_a_value_is_told_apart() {
        let mut store = TermStore::new();
        let list = &[0, 2];
        let mut found = |source: &str| {
            let term = parse(&mut store, source);
            inspect(&store, term, list).expect_err(source)
        };
        assert_eq!(found("(λx. x) (λn c. n)"), Found::Redex);
        assert_eq!(found("λn c. free"), Found::FreeVariables { free_depth: Depth::new(1) });
        assert_eq!(found("λn. n"), Found::Binders { expected: 2, found: 1 });
        assert_eq!(found("λn c x. n"), Found::Binders { expected: 2, found: 3 });
        assert_eq!(found("λn c. c n"), Found::Fields { alternative: 1, expected: 2, found: 1 });
        assert_eq!(found("λn c. n c"), Found::Fields { alternative: 0, expected: 0, found: 1 });
        assert_eq!(
            found("λn c. c n n n n"),
            Found::Fields { alternative: 1, expected: 2, found: 4 }
        );
    }
}
