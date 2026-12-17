use std::cmp::Ordering;

use lambda_syntax::named;
use lambda_term::testing::closed_trees;
use lambda_term::{Depth, TermId, TermStore, TermTree};
use proptest::prelude::*;

use super::binary::{CONSTRUCTORS, ONE_BIT};
use super::scott::{self, Constructors};
use super::specification;
use super::{DecodeError, DecodeStep, Encoding, Found};
use crate::number::Natural;
use crate::typed::number::Binary;
use crate::typed::{
    Bits, Boolean, Church, Comparison, List, Matrix, Optional, Pair, Represented, Signature,
    TermType, Tuple, Typed, Vector, Word,
};

mod bit_strings;
mod canonical_terms;
mod constructors;
mod decimals;
mod lookup_rows;
mod rejected;
mod signed_integers;
mod sizes;
mod specified;
mod ternary_rows;
mod tuples;
mod unary_numerals;
mod vectors;
mod words;

/// A machine number as a number of any size.
fn natural(number: u64) -> Natural {
    Natural::from(number)
}

fn parse(store: &mut TermStore, source: &str) -> TermId {
    let options = named::ParseOptions { free_variables: &["free"], ..Default::default() };
    named::parse_with(source, store, options).unwrap_or_else(|error| {
        panic!("test term does not parse:\n{}", error.render(source));
    })
}

/// Checks that `value` is written as `source` and read back from it.
#[track_caller]
fn assert_encodes_as<T: Encoding>(value: T::Value, source: &str) {
    let mut store = TermStore::new();
    let expected = parse(&mut store, source);
    let encoded = T::encode(&value, &mut store);
    assert_eq!(
        named::print(&store, encoded.term()),
        named::print(&store, expected),
        "encoding {value:?}"
    );
    assert!(store.is_closed(encoded.term()) && store.is_normal(encoded.term()));
    assert_eq!(T::decode(&store, expected), Ok(value));
}

/// The error of decoding `source` as a `T`.
#[track_caller]
fn decode_error<T: Encoding>(source: &str) -> (TermStore, DecodeError) {
    let mut store = TermStore::new();
    let term = parse(&mut store, source);
    let error = T::decode(&store, term).expect_err(source);
    (store, error)
}

/// Checks that decoding `source` as a `T` fails as described, at the subterm
/// written as `at`.
#[track_caller]
fn assert_rejects<T: Encoding>(
    source: &str,
    expected: Signature,
    found: Found,
    path: &[DecodeStep],
    at: &str,
) {
    let (mut store, error) = decode_error::<T>(source);
    let at = parse(&mut store, at);
    assert_eq!(error, DecodeError { expected, found, term: at, path: path.to_vec() }, "{source}");
}

/// A value of the most nested type the properties use.
type Nested = List<Pair<Binary, Optional<List<Boolean>>>>;

/// Numbers of every length up to 200 bits.
fn naturals() -> impl Strategy<Value = Natural> {
    proptest::collection::vec(any::<bool>(), 0..200).prop_map(Natural::from_bits)
}

fn nested_values() -> impl Strategy<Value = <Nested as TermType>::Value> {
    let flags = proptest::collection::vec(any::<bool>(), 0..4);
    let element = (naturals(), proptest::option::of(flags));
    proptest::collection::vec(element, 0..6)
}

proptest! {
    #[test]
    fn numbers_survive_both_numeral_systems(
        number in naturals(),
        small in 0_u64..2_000,
    ) {
        let mut store = TermStore::new();
        let binary = Binary::encode(&number, &mut store);
        prop_assert_eq!(binary.decode(&store), Ok(number));
        let church = Church::encode(&small, &mut store);
        prop_assert_eq!(church.decode(&store), Ok(small));
    }

    #[test]
    fn nested_values_survive_the_round_trip(value in nested_values()) {
        let mut store = TermStore::new();
        let term = Nested::encode(&value, &mut store);
        prop_assert!(store.is_closed(term.term()));
        prop_assert!(store.is_normal(term.term()));
        prop_assert_eq!(term.decode(&store), Ok(value));
    }

    #[test]
    fn equal_values_are_one_term_and_different_values_are_different_terms(
        left in nested_values(),
        right in nested_values(),
    ) {
        let mut store = TermStore::new();
        let left_term = Nested::encode(&left, &mut store);
        let right_term = Nested::encode(&right, &mut store);
        prop_assert_eq!(left == right, left_term == right_term);
    }

    #[test]
    fn the_encoders_build_the_terms_of_the_specification(
        value in nested_values(),
        number in 0_u64..300,
        ordering in prop_oneof![Just(Ordering::Less), Just(Ordering::Equal), Just(Ordering::Greater)],
    ) {
        let mut store = TermStore::new();
        let elements: Vec<TermTree> = value
            .iter()
            .map(|(number, flags)| {
                let flags = flags.as_ref().map(|flags| {
                    let flags: Vec<TermTree> =
                        flags.iter().map(|&flag| specification::boolean(flag)).collect();
                    specification::list(&flags)
                });
                specification::pair(specification::binary(number), specification::optional(flags))
            })
            .collect();
        let specified = store.insert_tree(&specification::list(&elements));
        prop_assert_eq!(Nested::encode(&value, &mut store).term(), specified);

        let specified = store.insert_tree(&specification::church(number));
        prop_assert_eq!(Church::encode(&number, &mut store).term(), specified);
        let specified = store.insert_tree(&specification::comparison(ordering));
        prop_assert_eq!(Comparison::encode(&ordering, &mut store).term(), specified);

        let first = value.first().map_or_else(Natural::zero, |(number, _)| number.clone());
        let negative = value.len() % 2 == 1;
        let integer = crate::number::Integer::from_sign_and_magnitude(negative, first.clone());
        let specified = store.insert_tree(&specification::signed(&integer));
        prop_assert_eq!(crate::typed::Signed::encode(&integer, &mut store).term(), specified);
        let specified = store.insert_tree(&specification::word(&first, 200));
        prop_assert_eq!(<Word<200>>::encode(&first, &mut store).term(), specified);
    }

    /// Decoding is strict: whatever term a decoder accepts is exactly the
    /// term its encoder writes for the decoded value. And no term makes a
    /// decoder panic.
    #[test]
    fn a_decoder_accepts_only_what_its_encoder_writes(tree in closed_trees(40)) {
        fn check<T: Encoding>(store: &mut TermStore, term: TermId) -> Result<(), TestCaseError> {
            if let Ok(value) = T::decode(store, term) {
                prop_assert_eq!(T::encode(&value, store).term(), term);
            }
            Ok(())
        }
        let mut store = TermStore::new();
        let term = store.insert_tree(&tree);
        check::<Boolean>(&mut store, term)?;
        check::<Comparison>(&mut store, term)?;
        check::<Church>(&mut store, term)?;
        check::<Binary>(&mut store, term)?;
        check::<Pair<Boolean, Church>>(&mut store, term)?;
        check::<Optional<Binary>>(&mut store, term)?;
        check::<List<Boolean>>(&mut store, term)?;
        check::<Vector<Boolean, 2>>(&mut store, term)?;
        check::<Tuple<Boolean, 2>>(&mut store, term)?;
        check::<Tuple<Church, 0>>(&mut store, term)?;
        check::<Word<0>>(&mut store, term)?;
        check::<Word<2>>(&mut store, term)?;
        check::<crate::typed::Signed>(&mut store, term)?;
        check::<crate::typed::Fixed<3>>(&mut store, term)?;
        check::<Nested>(&mut store, term)?;
    }
}
