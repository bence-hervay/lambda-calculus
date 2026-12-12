//! The common form of the Scott encodings.
//!
//! A data type with `k` constructors is encoded with `k` leading
//! abstractions, one handler per constructor. A value built by constructor
//! `i` with fields `a`, `b`, … is `λh₀ … hₖ₋₁. hᵢ a b …`: it hands its fields
//! to its own handler. Booleans and comparisons (no fields), optionals,
//! lists, binary numerals, and pairs (a single constructor) all have this
//! form, so they share how they are built and how they are taken apart.
//!
//! [`Constructors`] describes such a data type and does both. An
//! [`Encoding`](super::Encoding) for a data type of another crate is written
//! with it exactly as the encodings of this crate are: see the
//! implementations for [`List`](crate::typed::List) or
//! [`Optional`](crate::typed::Optional) for the pattern.

use lambda_term::{Index, Node, TermId, TermStore};

use super::error::Found;

/// The constructors of a Scott-encoded data type: how many there are, and
/// how many fields each one takes.
///
/// ```
/// use lambda_library::encoding::scott::Constructors;
/// use lambda_term::TermStore;
///
/// // A list is empty, or a head and a tail.
/// const LIST: Constructors<'static> = Constructors::new(&[0, 2]);
///
/// let mut store = TermStore::new();
/// let empty = LIST.construct(0, &[], &mut store);
/// let cell = LIST.construct(1, &[empty, empty], &mut store);
/// // `λn c. c (λn c. n) (λn c. n)`: the list whose one element is the
/// // empty list.
/// let mut fields = Vec::new();
/// assert_eq!(LIST.inspect(&store, cell, &mut fields), Ok(1));
/// assert_eq!(fields, [empty, empty]);
/// ```
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Constructors<'counts> {
    field_counts: &'counts [u32],
}

impl<'counts> Constructors<'counts> {
    /// The constructors that take `field_counts[0]`, `field_counts[1]`, …
    /// fields, in the order of their handlers' binders.
    ///
    /// # Panics
    ///
    /// Panics if there are none, or more than `u32::MAX`: a data type has at
    /// least one constructor, and a term cannot bind more handlers.
    #[must_use]
    pub const fn new(field_counts: &'counts [u32]) -> Self {
        assert!(!field_counts.is_empty(), "a data type has at least one constructor");
        assert!(field_counts.len() <= u32::MAX as usize, "a data type has few constructors");
        Self { field_counts }
    }

    /// The number of constructors, which is the number of leading
    /// abstractions of every value.
    #[must_use]
    pub const fn count(&self) -> u32 {
        // Checked by `new`.
        self.field_counts.len() as u32
    }

    /// The number of fields that constructor `alternative` takes.
    ///
    /// # Panics
    ///
    /// Panics if there is no such constructor.
    #[must_use]
    pub const fn field_count(&self, alternative: u32) -> u32 {
        self.field_counts[alternative as usize]
    }

    /// The value built by constructor `alternative` from `fields`:
    /// `λh₀ … hₖ₋₁. hᵢ field₀ field₁ …`.
    ///
    /// # Panics
    ///
    /// Panics if there is no such constructor, if it takes a different
    /// number of fields, or if a field is not closed: a field that mentions
    /// the handlers' binders would not be a value inside a value.
    pub fn construct(&self, alternative: u32, fields: &[TermId], store: &mut TermStore) -> TermId {
        assert!(alternative < self.count(), "there is no constructor {alternative}");
        assert!(
            fields.len() == self.field_count(alternative) as usize,
            "constructor {alternative} takes {} field(s), not {}",
            self.field_count(alternative),
            fields.len(),
        );
        assert!(
            fields.iter().all(|&field| store.is_closed(field)),
            "the fields of a value must be closed"
        );
        let handler = store.var(Index::new(self.count() - 1 - alternative));
        let body = store.app_many(handler, fields.iter().copied());
        store.abs_many(self.count(), body)
    }

    /// Takes a value apart: returns the constructor that built it and
    /// leaves its fields in `fields`, in order. Whatever `fields` held
    /// before is discarded; passing the same vector to every inspection of
    /// a long list saves an allocation per element.
    ///
    /// The fields are subterms of a normal form, hence normal, but not
    /// necessarily closed: decoding them finds out.
    ///
    /// # Errors
    ///
    /// Fails with what was found instead if `term` is not a closed normal
    /// form with one abstraction per constructor whose body is one of the
    /// handlers applied to as many arguments as its constructor has fields.
    pub fn inspect(
        &self,
        store: &TermStore,
        term: TermId,
        fields: &mut Vec<TermId>,
    ) -> Result<u32, Found> {
        fields.clear();
        check_is_value(store, term)?;
        let (binders, body) = strip_binders(store, term);
        if binders != self.count() {
            return Err(Found::Binders { expected: self.count(), found: binders });
        }
        // The body is a variable applied to arguments: it is not an
        // abstraction, because all of those were stripped, and its head is
        // not one, because the term is normal. Walk in from the last
        // argument to the head.
        let mut head = body;
        let handler = loop {
            match store.node(head) {
                Node::Var(index) => break index,
                Node::App(function, argument) => {
                    fields.push(argument);
                    head = function;
                }
                Node::Abs(_) => unreachable!("a normal form has no abstraction in head position"),
            }
        };
        fields.reverse();
        // The term is closed, so the head is one of the handlers.
        let alternative = binders - 1 - handler.get();
        let expected = self.field_count(alternative);
        if fields.len() != expected as usize {
            let found = u32::try_from(fields.len()).unwrap_or(u32::MAX);
            fields.clear();
            return Err(Found::Fields { alternative, expected, found });
        }
        Ok(alternative)
    }
}

/// Checks the properties every encoded value has: normal and closed.
///
/// # Errors
///
/// Fails with [`Found::Redex`] or [`Found::FreeVariables`].
pub fn check_is_value(store: &TermStore, term: TermId) -> Result<(), Found> {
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
#[must_use]
pub fn strip_binders(store: &TermStore, term: TermId) -> (u32, TermId) {
    let mut binders = 0;
    let mut body = term;
    while let Node::Abs(inner) = store.node(body) {
        binders += 1;
        body = inner;
    }
    (binders, body)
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

    const LIST: Constructors<'static> = Constructors::new(&[0, 2]);
    const BITS: Constructors<'static> = Constructors::new(&[0, 1, 1]);
    const PAIR: Constructors<'static> = Constructors::new(&[2]);
    const RECORD: Constructors<'static> = Constructors::new(&[5, 0, 3]);

    #[test]
    fn construction_writes_the_textbook_terms() {
        let mut store = TermStore::new();
        let empty = LIST.construct(0, &[], &mut store);
        assert_eq!(empty, parse(&mut store, "λn c. n"));
        let item = parse(&mut store, "λx. x");
        let cell = LIST.construct(1, &[item, empty], &mut store);
        assert_eq!(cell, parse(&mut store, "λn c. c (λx. x) (λn c. n)"));
        let bit = BITS.construct(1, &[item], &mut store);
        assert_eq!(bit, parse(&mut store, "λe z o. z (λx. x)"));
        let pair = PAIR.construct(0, &[empty, item], &mut store);
        assert_eq!(pair, parse(&mut store, "λs. s (λn c. n) (λx. x)"));
        let record = RECORD.construct(0, &[item, empty, item, item, empty], &mut store);
        assert_eq!(
            record,
            parse(&mut store, "λa b c. a (λx. x) (λn c. n) (λx. x) (λx. x) (λn c. n)")
        );
        let triple = RECORD.construct(2, &[empty, item, empty], &mut store);
        assert_eq!(triple, parse(&mut store, "λa b c. c (λn c. n) (λx. x) (λn c. n)"));
    }

    #[test]
    fn the_constructors_know_their_number_and_their_fields() {
        assert_eq!(RECORD.count(), 3);
        assert_eq!((0..3).map(|alternative| RECORD.field_count(alternative)).sum::<u32>(), 8);
        assert_eq!(PAIR.count(), 1);
        assert_eq!(LIST, Constructors::new(&[0, 2]));
        assert_ne!(LIST, BITS);
    }

    #[test]
    fn inspection_undoes_construction() {
        let mut store = TermStore::new();
        let available: Vec<TermId> = ["λx. x", "λx y. y", "λx y. x", "λx. x x", "λx y z. y"]
            .map(|source| parse(&mut store, source))
            .into();
        // The buffer is reused, and whatever it holds is discarded.
        let mut fields = vec![available[0]; 9];
        for constructors in [LIST, BITS, PAIR, RECORD] {
            for alternative in 0..constructors.count() {
                let given = &available[..constructors.field_count(alternative) as usize];
                let term = constructors.construct(alternative, given, &mut store);
                assert_eq!(constructors.inspect(&store, term, &mut fields), Ok(alternative));
                assert_eq!(fields, given);
            }
        }
    }

    #[test]
    fn every_way_of_not_being_a_value_is_told_apart() {
        let mut store = TermStore::new();
        let mut fields = Vec::new();
        let mut found = |source: &str| {
            let term = parse(&mut store, source);
            let found = LIST.inspect(&store, term, &mut fields).expect_err(source);
            assert!(fields.is_empty(), "a failed inspection leaves no fields: {source}");
            found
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

    #[test]
    fn a_value_with_many_fields_is_taken_apart_without_recursion() {
        const WIDE: u32 = 200_000;
        let counts = [WIDE];
        let wide = Constructors::new(&counts);
        let mut store = TermStore::new();
        let field = parse(&mut store, "λx. x");
        let term = wide.construct(0, &vec![field; WIDE as usize], &mut store);
        let mut fields = Vec::new();
        assert_eq!(wide.inspect(&store, term, &mut fields), Ok(0));
        assert_eq!(fields.len(), WIDE as usize);
        assert!(fields.iter().all(|&found| found == field));
    }

    #[test]
    #[should_panic(expected = "there is no constructor 2")]
    fn constructing_with_a_constructor_that_does_not_exist_is_a_mistake() {
        let mut store = TermStore::new();
        let _ = LIST.construct(2, &[], &mut store);
    }

    #[test]
    #[should_panic(expected = "constructor 1 takes 2 field(s), not 1")]
    fn constructing_with_the_wrong_number_of_fields_is_a_mistake() {
        let mut store = TermStore::new();
        let field = parse(&mut store, "λx. x");
        let _ = LIST.construct(1, &[field], &mut store);
    }

    #[test]
    #[should_panic(expected = "the fields of a value must be closed")]
    fn constructing_from_an_open_field_is_a_mistake() {
        let mut store = TermStore::new();
        let open = parse(&mut store, "free");
        let _ = BITS.construct(1, &[open], &mut store);
    }

    #[test]
    #[should_panic(expected = "at least one constructor")]
    fn a_data_type_without_constructors_is_a_mistake() {
        let _ = Constructors::new(&[]);
    }
}
