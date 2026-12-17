//! What the result of a workload must be, and checking that it is.
//!
//! A benchmark that computes the wrong thing has measured nothing, so every
//! workload states its result and every run is checked against it. Results
//! are recognised by decoding the normal form (a Church numeral by counting
//! its applications, and so on) rather than by building the expected term
//! beforehand: a normal form that is already in the store would turn the
//! engine's work of building it into lookups.
//!
//! The decoders are those of the component library, [`lambda_library`],
//! which accept exactly the canonical term of a value. Scott numerals, which
//! the library does not have, are decoded here.

use std::cmp::Ordering;
use std::fmt;
use std::rc::Rc;

use lambda_library::Encoding;
use lambda_library::typed::{Binary, Boolean, Church, Comparison, List};
use lambda_term::{Index, Node, TermId, TermStore};

use super::diagram::run_frames::RunFrames;
use super::store::spine::Spine;
use super::terms::transplant;

/// The result a workload must arrive at.
#[derive(Clone, Debug)]
pub enum Expectation {
    /// A Church boolean: `λa b. a` for true, `λa b. b` for false.
    Boolean(bool),
    /// The Church numeral of this number: `λf x. f (… (f x))`.
    ChurchNumeral(u64),
    /// The Scott numeral of this number: `λz s. z` for zero and `λz s. s n`
    /// for the successor of `n`.
    ScottNumeral(u64),
    /// The binary numeral of this number, lowest bit first and without a
    /// zero bit at the top: `λe z o. e` ends it, `λe z o. z n` puts a zero
    /// bit below `n` and `λe z o. o n` a one.
    BinaryNumeral(u64),
    /// A three-way comparison: `λl e g. l` for less, `λl e g. e` for equal
    /// and `λl e g. g` for greater.
    Comparison(Ordering),
    /// A list of binary numerals, such as the tokens a model chooses, in
    /// the encoding of the component library's lists.
    BinaryNumerals(Vec<u64>),
    /// This term, kept in a store of its own.
    NormalForm(Reference),
    /// The frames of a run, which the [frames](super::Engine::Frames)
    /// engine draws and checks itself: every pass must draw what the first
    /// drew. No term is one.
    Frames(Rc<RunFrames>),
    /// The spine the [store](super::Engine::Store) engine builds, and
    /// checks itself by counting its nodes. No term is one.
    Spine(Rc<Spine>),
}

/// A term in a store of its own, to compare a result in another store with.
#[derive(Clone, Debug)]
pub struct Reference {
    /// The store the term lives in.
    pub store: TermStore,
    /// The term.
    pub term: TermId,
}

/// A result that is not the expected one.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Mismatch {
    /// What the result should have been.
    pub expected: String,
    /// What it was.
    pub found: String,
}

impl fmt::Display for Mismatch {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "expected {}, found {}", self.expected, self.found)
    }
}

impl Expectation {
    /// Checks that `result`, a term of `store`, is the expected one.
    ///
    /// `store` is only added to: comparing with a
    /// [`NormalForm`](Self::NormalForm) copies the reference into it.
    ///
    /// # Errors
    ///
    /// Fails with a description of both sides if the result is anything
    /// else.
    pub fn check(&self, store: &mut TermStore, result: TermId) -> Result<(), Mismatch> {
        let matches = match self {
            Self::Boolean(expected) => Boolean::decode(store, result) == Ok(*expected),
            Self::ChurchNumeral(expected) => Church::decode(store, result) == Ok(*expected),
            Self::ScottNumeral(expected) => scott_numeral(store, result) == Some(*expected),
            Self::BinaryNumeral(expected) => {
                Binary::decode(store, result).is_ok_and(|number| number == *expected)
            }
            Self::Comparison(expected) => Comparison::decode(store, result) == Ok(*expected),
            Self::BinaryNumerals(expected) => {
                binary_numerals(store, result).as_ref() == Some(expected)
            }
            Self::NormalForm(reference) => {
                transplant(&reference.store, reference.term, store) == result
            }
            Self::Frames(_) | Self::Spine(_) => false,
        };
        if matches {
            Ok(())
        } else {
            Err(Mismatch { expected: self.to_string(), found: self.describe(store, result) })
        }
    }
}

impl fmt::Display for Expectation {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Boolean(value) => write!(formatter, "the Church boolean {value}"),
            Self::ChurchNumeral(number) => write!(formatter, "the Church numeral {number}"),
            Self::ScottNumeral(number) => write!(formatter, "the Scott numeral {number}"),
            Self::BinaryNumeral(number) => write!(formatter, "the binary numeral {number}"),
            Self::Comparison(ordering) => {
                write!(formatter, "the comparison {}", comparison_name(*ordering))
            }
            Self::BinaryNumerals(numbers) => {
                write!(formatter, "the list of binary numerals {numbers:?}")
            }
            Self::NormalForm(reference) => {
                write!(formatter, "the reference normal form ({} nodes)", reference.store.len())
            }
            Self::Frames(frames) => write!(formatter, "the frames of {frames:?}"),
            Self::Spine(spine) => write!(formatter, "a spine of {} nodes", spine.nodes()),
        }
    }
}

fn comparison_name(ordering: Ordering) -> &'static str {
    match ordering {
        Ordering::Less => "less",
        Ordering::Equal => "equal",
        Ordering::Greater => "greater",
    }
}

impl Expectation {
    /// Says what `term` is, as far as the decoders can tell.
    ///
    /// A term can be the canonical term of several values: `λa b. b` is
    /// false and the Church numeral zero. The reading of the kind that was
    /// expected is preferred, so that a wrong number is reported as a
    /// number.
    fn describe(&self, store: &TermStore, term: TermId) -> String {
        let boolean = || Boolean::decode(store, term).ok().map(Self::Boolean);
        let church = || Church::decode(store, term).ok().map(Self::ChurchNumeral);
        let scott = || scott_numeral(store, term).map(Self::ScottNumeral);
        let binary = || {
            let number = Binary::decode(store, term).ok()?;
            u64::try_from(number).ok().map(Self::BinaryNumeral)
        };
        let comparison = || Comparison::decode(store, term).ok().map(Self::Comparison);
        let binary_numerals = || binary_numerals(store, term).map(Self::BinaryNumerals);
        let of_the_expected_kind = match self {
            Self::Boolean(_) => boolean(),
            Self::ChurchNumeral(_) => church(),
            Self::ScottNumeral(_) => scott(),
            Self::BinaryNumeral(_) => binary(),
            Self::Comparison(_) => comparison(),
            Self::BinaryNumerals(_) => binary_numerals(),
            Self::NormalForm(_) | Self::Frames(_) | Self::Spine(_) => None,
        };
        let reading = of_the_expected_kind
            .or_else(church)
            .or_else(boolean)
            .or_else(scott)
            .or_else(binary)
            .or_else(comparison)
            .or_else(binary_numerals);
        match reading {
            Some(value) => value.to_string(),
            None if store.is_normal(term) => "a normal form that is none of these".to_owned(),
            None => "a term with a redex".to_owned(),
        }
    }
}

/// The numbers `term` encodes, if it is a list of binary numerals each
/// smaller than 2^64.
fn binary_numerals(store: &TermStore, term: TermId) -> Option<Vec<u64>> {
    let numbers = <List<Binary>>::decode(store, term).ok()?;
    numbers.into_iter().map(|number| u64::try_from(number).ok()).collect()
}

/// The body of two nested abstractions, if `term` starts with two.
fn under_two_binders(store: &TermStore, term: TermId) -> Option<TermId> {
    let Node::Abs(inner) = store.node(term) else {
        return None;
    };
    let Node::Abs(body) = store.node(inner) else {
        return None;
    };
    Some(body)
}

/// The number `term` encodes, if it is a Scott numeral smaller than 2^64:
/// `λz s. z` for zero, `λz s. s n` for the successor of `n`.
#[must_use]
pub fn scott_numeral(store: &TermStore, term: TermId) -> Option<u64> {
    let zero = Node::Var(Index::new(1));
    let successor = Node::Var(Index::ZERO);
    let mut rest = term;
    let mut number = 0_u64;
    loop {
        let body = under_two_binders(store, rest)?;
        match store.node(body) {
            node if node == zero => return Some(number),
            Node::App(function, predecessor) if store.node(function) == successor => {
                number = number.checked_add(1)?;
                rest = predecessor;
            }
            Node::Var(_) | Node::Abs(_) | Node::App(..) => return None,
        }
    }
}

#[cfg(test)]
mod tests {
    use lambda_library::Natural;
    use lambda_syntax::named;

    use super::*;

    fn parse(store: &mut TermStore, source: &str) -> TermId {
        named::parse(source, store).unwrap_or_else(|error| panic!("{}", error.render(source)))
    }

    fn scott(source: &str) -> Option<u64> {
        let mut store = TermStore::new();
        let term = parse(&mut store, source);
        scott_numeral(&store, term)
    }

    fn check(expectation: &Expectation, source: &str) -> Result<(), Mismatch> {
        let mut store = TermStore::new();
        let term = parse(&mut store, source);
        expectation.check(&mut store, term)
    }

    #[test]
    fn scott_numerals_decode() {
        assert_eq!(scott("λz s. z"), Some(0));
        assert_eq!(scott("λz s. s (λz s. z)"), Some(1));
        assert_eq!(scott("λz s. s (λz s. s (λz s. z))"), Some(2));
        assert_eq!(scott("λz s. s"), None);
        assert_eq!(scott("λz. z"), None);
        assert_eq!(scott("λz s. s (λz. z)"), None);
        assert_eq!(scott("λz s. z (λz s. z)"), None);
        assert_eq!(scott("λz s. s s (λz s. z)"), None);
    }

    #[test]
    fn a_long_scott_numeral_decodes_without_host_recursion() {
        let mut store = TermStore::new();
        let mut numeral = parse(&mut store, "λz s. z");
        let successor = store.var(Index::ZERO);
        for _ in 0..300_000 {
            let body = store.app(successor, numeral);
            numeral = store.abs_many(2, body);
        }
        assert_eq!(scott_numeral(&store, numeral), Some(300_000));
    }

    #[test]
    fn a_large_church_numeral_is_checked_without_host_recursion() {
        let mut store = TermStore::new();
        let function = store.var(Index::new(1));
        let mut body = store.var(Index::ZERO);
        for _ in 0..1_000_000 {
            body = store.app(function, body);
        }
        let numeral = store.abs_many(2, body);
        assert_eq!(Expectation::ChurchNumeral(1_000_000).check(&mut store, numeral), Ok(()));
        let mismatch = Expectation::ChurchNumeral(7).check(&mut store, numeral).unwrap_err();
        assert_eq!(mismatch.found, "the Church numeral 1000000");
    }

    #[test]
    fn every_kind_of_value_is_recognised_in_its_canonical_form_only() {
        assert_eq!(check(&Expectation::Boolean(true), "λa b. a"), Ok(()));
        assert_eq!(check(&Expectation::Boolean(false), "λa b. b"), Ok(()));
        assert!(check(&Expectation::Boolean(true), "λa b. b").is_err());
        assert!(check(&Expectation::Boolean(true), "λa b c. a").is_err());

        assert_eq!(check(&Expectation::ChurchNumeral(0), "λf x. x"), Ok(()));
        assert_eq!(check(&Expectation::ChurchNumeral(3), "λf x. f (f (f x))"), Ok(()));
        assert!(check(&Expectation::ChurchNumeral(1), "λf. f").is_err(), "eta-short");
        assert!(check(&Expectation::ChurchNumeral(1), "λf x. x (f x)").is_err());

        assert_eq!(check(&Expectation::ScottNumeral(1), "λz s. s (λz s. z)"), Ok(()));
        assert!(check(&Expectation::ScottNumeral(2), "λz s. s (λz s. z)").is_err());

        // Zero, one, one from the bottom: six.
        let six = "λe z o. z (λe z o. o (λe z o. o (λe z o. e)))";
        assert_eq!(check(&Expectation::BinaryNumeral(6), six), Ok(()));
        assert_eq!(check(&Expectation::BinaryNumeral(0), "λe z o. e"), Ok(()));
        assert!(check(&Expectation::BinaryNumeral(3), six).is_err());
        let one_with_a_zero_on_top = "λe z o. o (λe z o. z (λe z o. e))";
        assert!(check(&Expectation::BinaryNumeral(1), one_with_a_zero_on_top).is_err());

        assert_eq!(check(&Expectation::Comparison(Ordering::Less), "λl e g. l"), Ok(()));
        assert_eq!(check(&Expectation::Comparison(Ordering::Equal), "λl e g. e"), Ok(()));
        assert_eq!(check(&Expectation::Comparison(Ordering::Greater), "λl e g. g"), Ok(()));
    }

    #[test]
    fn a_list_of_binary_numerals_is_recognised_in_order() {
        let mut store = TermStore::new();
        let numbers = [6, 0, 1].map(Natural::from).to_vec();
        let list = <List<Binary>>::encode(&numbers, &mut store).term();
        let expectation = Expectation::BinaryNumerals(vec![6, 0, 1]);
        assert_eq!(expectation.check(&mut store, list), Ok(()));
        let mismatch = Expectation::BinaryNumerals(vec![6, 1, 0]).check(&mut store, list);
        assert_eq!(
            mismatch.unwrap_err().to_string(),
            "expected the list of binary numerals [6, 1, 0], \
             found the list of binary numerals [6, 0, 1]"
        );
        let shorter = <List<Binary>>::encode(&numbers[..2].to_vec(), &mut store).term();
        assert!(expectation.check(&mut store, shorter).is_err());
        // A numeral is not a list of one.
        let six = <Binary>::encode(&Natural::from(6_u64), &mut store).term();
        assert!(Expectation::BinaryNumerals(vec![6]).check(&mut store, six).is_err());
        let empty = <List<Binary>>::encode(&Vec::new(), &mut store).term();
        assert_eq!(Expectation::BinaryNumerals(Vec::new()).check(&mut store, empty), Ok(()));
    }

    #[test]
    fn a_mismatch_says_what_was_expected_and_what_was_found() {
        let mismatch = check(&Expectation::ChurchNumeral(4), "λf x. f (f (f x))").unwrap_err();
        assert_eq!(
            mismatch,
            Mismatch {
                expected: "the Church numeral 4".to_owned(),
                found: "the Church numeral 3".to_owned(),
            }
        );
        // Not a Scott numeral at all: the first other reading is given.
        let mismatch = check(&Expectation::ScottNumeral(1), "λf x. f (f x)").unwrap_err();
        assert_eq!(
            mismatch.to_string(),
            "expected the Scott numeral 1, found the Church numeral 2"
        );
        let mismatch = check(&Expectation::ScottNumeral(2), "λz s. s (λz s. z)").unwrap_err();
        assert_eq!(mismatch.found, "the Scott numeral 1");
        let six = "λe z o. z (λe z o. o (λe z o. o (λe z o. e)))";
        let mismatch = check(&Expectation::BinaryNumeral(7), six).unwrap_err();
        assert_eq!(
            mismatch.to_string(),
            "expected the binary numeral 7, found the binary numeral 6"
        );
        let mismatch = check(&Expectation::Comparison(Ordering::Less), "λl e g. g").unwrap_err();
        assert_eq!(
            mismatch.to_string(),
            "expected the comparison less, found the comparison greater"
        );
        // The reading of the expected kind comes first: `λa b. b` is a
        // numeral and a boolean, `λa b. a` a boolean and a Scott numeral.
        let mismatch = check(&Expectation::ChurchNumeral(5), "λa b. b").unwrap_err();
        assert_eq!(mismatch.found, "the Church numeral 0");
        let mismatch = check(&Expectation::Boolean(true), "λa b. b").unwrap_err();
        assert_eq!(mismatch.found, "the Church boolean false");
        let mismatch = check(&Expectation::ScottNumeral(1), "λa b. a").unwrap_err();
        assert_eq!(mismatch.found, "the Scott numeral 0");
        let mismatch = check(&Expectation::Boolean(true), "(λa. a) (λa. a a a)").unwrap_err();
        assert_eq!(mismatch.found, "a term with a redex");
        let mismatch = check(&Expectation::Boolean(true), "λa. a a a").unwrap_err();
        assert_eq!(mismatch.found, "a normal form that is none of these");
    }

    #[test]
    fn a_reference_in_another_store_is_compared_by_structure() {
        let mut other = TermStore::new();
        // Other terms first, so that equal terms get different handles.
        parse(&mut other, "λa b c. c b a");
        let term = parse(&mut other, "λf x. f (f x)");
        let expectation = Expectation::NormalForm(Reference { store: other, term });

        let mut store = TermStore::new();
        let two = parse(&mut store, "λf x. f (f x)");
        let three = parse(&mut store, "λf x. f (f (f x))");
        assert_eq!(expectation.check(&mut store, two), Ok(()));
        let mismatch = expectation.check(&mut store, three).unwrap_err();
        assert_eq!(mismatch.found, "the Church numeral 3");
        assert!(mismatch.expected.starts_with("the reference normal form"), "{mismatch}");
    }
}
