use std::cmp::Ordering;

use lambda_syntax::named;
use lambda_term::testing::closed_trees;
use lambda_term::{Depth, TermId, TermStore, TermTree};
use proptest::prelude::*;

use super::scott::{self, Fields};
use super::specification;
use super::{BINARY_BITS, DecodeError, Encoding, Found, Shape, Step};
use crate::typed::{Binary, Boolean, Church, Comparison, List, Optional, Pair, Typed};

fn parse(store: &mut TermStore, source: &str) -> TermId {
    let options = named::ParseOptions { free_variables: &["free"], ..Default::default() };
    named::parse_with(source, store, &options).unwrap_or_else(|error| {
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
    expected: Shape,
    found: Found,
    path: &[Step],
    at: &str,
) {
    let (mut store, error) = decode_error::<T>(source);
    let at = parse(&mut store, at);
    assert_eq!(error, DecodeError { expected, found, term: at, path: path.to_vec() }, "{source}");
}

mod canonical_terms {
    use super::*;

    #[test]
    fn booleans() {
        assert_encodes_as::<Boolean>(true, "λa b. a");
        assert_encodes_as::<Boolean>(false, "λa b. b");
    }

    #[test]
    fn comparisons() {
        assert_encodes_as::<Comparison>(Ordering::Less, "λl e g. l");
        assert_encodes_as::<Comparison>(Ordering::Equal, "λl e g. e");
        assert_encodes_as::<Comparison>(Ordering::Greater, "λl e g. g");
    }

    #[test]
    fn church_numerals() {
        assert_encodes_as::<Church>(0, "λf x. x");
        assert_encodes_as::<Church>(1, "λf x. f x");
        assert_encodes_as::<Church>(4, "λf x. f (f (f (f x)))");
    }

    #[test]
    fn binary_numerals_list_their_bits_from_the_least_significant() {
        assert_encodes_as::<Binary>(0, "λe z o. e");
        assert_encodes_as::<Binary>(1, "λe z o. o (λe z o. e)");
        assert_encodes_as::<Binary>(2, "λe z o. z (λe z o. o (λe z o. e))");
        assert_encodes_as::<Binary>(6, "λe z o. z (λe z o. o (λe z o. o (λe z o. e)))");
        assert_encodes_as::<Binary>(
            13,
            "λe z o. o (λe z o. z (λe z o. o (λe z o. o (λe z o. e))))",
        );
    }

    #[test]
    fn pairs_optionals_and_lists_nest() {
        assert_encodes_as::<Pair<Boolean, Church>>((true, 2), "λs. s (λa b. a) (λf x. f (f x))");
        assert_encodes_as::<Optional<Church>>(None, "λn s. n");
        assert_encodes_as::<Optional<Church>>(Some(1), "λn s. s (λf x. f x)");
        assert_encodes_as::<List<Boolean>>(vec![], "λn c. n");
        assert_encodes_as::<List<Boolean>>(
            vec![true, false],
            "λn c. c (λa b. a) (λn c. c (λa b. b) (λn c. n))",
        );
        assert_encodes_as::<List<Pair<Binary, Optional<Boolean>>>>(
            vec![(1, Some(false)), (0, None)],
            "λn c. c (λs. s (λe z o. o (λe z o. e)) (λn s. s (λa b. b)))
                  (λn c. c (λs. s (λe z o. e) (λn s. n)) (λn c. n))",
        );
    }

    #[test]
    fn one_term_can_be_the_value_of_several_types() {
        // The calculus is untyped: only the handle says which value is meant.
        let mut store = TermStore::new();
        let falsity = Boolean::encode(&false, &mut store).term();
        assert_eq!(Church::encode(&0, &mut store).term(), falsity);
        let truth = Boolean::encode(&true, &mut store).term();
        assert_eq!(<List<Church>>::encode(&vec![], &mut store).term(), truth);
        assert_eq!(<Optional<Binary>>::encode(&None, &mut store).term(), truth);
        assert_eq!(Church::decode(&store, falsity), Ok(0));
        assert_eq!(<List<Binary>>::decode(&store, truth), Ok(vec![]));
    }

    #[test]
    fn handles_encode_and_decode_through_their_type() {
        let mut store = TermStore::new();
        let six: Typed<Binary> = Typed::encode(&6, &mut store);
        assert_eq!(six.decode(&store), Ok(6));
        let list: Typed<List<Church>> = Typed::encode(&vec![3, 0], &mut store);
        assert_eq!(list.decode(&store), Ok(vec![3, 0]));
    }
}

mod specified {
    use super::*;

    #[test]
    fn the_specification_writes_the_textbook_terms() {
        let mut store = TermStore::new();
        for (tree, source) in [
            (specification::boolean(true), "λa b. a"),
            (specification::boolean(false), "λa b. b"),
            (specification::comparison(Ordering::Equal), "λl e g. e"),
            (specification::church(0), "λf x. x"),
            (specification::church(3), "λf x. f (f (f x))"),
            (specification::binary(0), "λe z o. e"),
            (specification::binary(6), "λe z o. z (λe z o. o (λe z o. o (λe z o. e)))"),
            (
                specification::pair(specification::boolean(true), specification::church(1)),
                "λs. s (λa b. a) (λf x. f x)",
            ),
            (specification::optional(None), "λn s. n"),
            (specification::optional(Some(specification::church(0))), "λn s. s (λf x. x)"),
            (specification::list(&[]), "λn c. n"),
            (
                specification::list(&[specification::boolean(true), specification::boolean(false)]),
                "λn c. c (λa b. a) (λn c. c (λa b. b) (λn c. n))",
            ),
        ] {
            let expected = parse(&mut store, source);
            assert_eq!(store.insert_tree(&tree), expected, "{source}");
        }
    }
}

mod sizes {
    use lambda_term::analysis::measure;

    use super::*;

    #[test]
    fn a_church_numeral_is_as_large_as_its_number_and_a_binary_one_as_its_logarithm() {
        let mut store = TermStore::new();
        for (number, bits) in [(0_u64, 0), (1, 1), (255, 8), (256, 9), (u64::MAX, 64)] {
            let binary = Binary::encode(&number, &mut store).term();
            // Four nodes for the end, and five for every bit.
            assert_eq!(measure(&store, binary).tree_nodes, 4 + 5 * bits, "{number}");
        }
        for number in [0_u64, 1, 255, 256] {
            let church = Church::encode(&number, &mut store).term();
            // Two abstractions, the final x, and an application of f per unit.
            assert_eq!(measure(&store, church).tree_nodes, 3 + 2 * number, "{number}");
        }
    }

    #[test]
    fn a_church_numeral_for_a_million_is_built_and_read_without_recursion() {
        let mut store = TermStore::new();
        let million = Church::encode(&1_000_000, &mut store);
        assert!(store.len() <= 1_000_010);
        assert_eq!(million.decode(&store), Ok(1_000_000));
    }

    #[test]
    fn a_long_list_is_built_and_read_without_recursion() {
        let mut store = TermStore::new();
        let numbers: Vec<u64> = (0..200_000).collect();
        let list = <List<Binary>>::encode(&numbers, &mut store);
        assert_eq!(list.decode(&store), Ok(numbers));
    }

    #[test]
    fn the_largest_binary_numeral_has_every_bit() {
        let mut store = TermStore::new();
        let largest = Binary::encode(&u64::MAX, &mut store);
        assert_eq!(largest.decode(&store), Ok(u64::MAX));
        let top_bit = Binary::encode(&(1 << 63), &mut store);
        assert_eq!(top_bit.decode(&store), Ok(1 << 63));
    }
}

mod rejected {
    use super::*;

    #[test]
    fn a_term_that_is_not_normal_is_not_decoded() {
        let source = "(λx. x) (λa b. a)";
        assert_rejects::<Boolean>(source, Shape::Boolean, Found::Redex, &[], source);
        assert_rejects::<Church>(source, Shape::ChurchNumeral, Found::Redex, &[], source);
        assert_rejects::<Binary>(source, Shape::BinaryNumeral, Found::Redex, &[], source);
        assert_rejects::<List<Church>>(source, Shape::List, Found::Redex, &[], source);
    }

    #[test]
    fn a_term_with_free_variables_is_not_a_value() {
        let open = Found::FreeVariables { free_depth: Depth::new(1) };
        assert_rejects::<Boolean>("free", Shape::Boolean, open, &[], "free");
        assert_rejects::<Church>("λf x. free", Shape::ChurchNumeral, open, &[], "λf x. free");
        assert_rejects::<Comparison>("λl e. free", Shape::Comparison, open, &[], "λl e. free");
    }

    #[test]
    fn booleans_and_comparisons_have_a_fixed_number_of_alternatives() {
        let one = Found::Binders { expected: 2, found: 1 };
        assert_rejects::<Boolean>("λa. a", Shape::Boolean, one, &[], "λa. a");
        let three = Found::Binders { expected: 2, found: 3 };
        assert_rejects::<Boolean>("λa b c. a", Shape::Boolean, three, &[], "λa b c. a");
        let two = Found::Binders { expected: 3, found: 2 };
        assert_rejects::<Comparison>("λa b. a", Shape::Comparison, two, &[], "λa b. a");
        let applied = Found::Fields { alternative: 0, expected: 0, found: 1 };
        assert_rejects::<Boolean>("λa b. a b", Shape::Boolean, applied, &[], "λa b. a b");
    }

    #[test]
    fn the_eta_short_numeral_one_is_not_a_church_numeral() {
        let found = Found::Binders { expected: 2, found: 1 };
        assert_rejects::<Church>("λf. f", Shape::ChurchNumeral, found, &[], "λf. f");
        // … although it behaves like one: applied to f and x it gives f x.
    }

    #[test]
    fn a_church_numeral_applies_its_first_argument_and_nothing_else() {
        let body = Found::Body;
        let numeral = Shape::ChurchNumeral;
        // The path says after how many applications the body went wrong; the
        // term is what was found there, in the scope of f and x.
        let (store, error) = decode_error::<Church>("λf x. f (f (x f))");
        assert_eq!((error.expected, error.found), (numeral, body));
        assert_eq!(error.path, [Step::Successors(2)]);
        assert_eq!(named::print(&store, error.term), "b a", "x f, with generated names");

        let (_, error) = decode_error::<Church>("λf x. f");
        assert_eq!((error.found, error.path), (body, vec![Step::Successors(0)]));
        let (_, error) = decode_error::<Church>("λf x. x x");
        assert_eq!((error.found, error.path), (body, vec![Step::Successors(0)]));
        let (_, error) = decode_error::<Church>("λf x. f x x");
        assert_eq!((error.found, error.path), (body, vec![Step::Successors(0)]));
        let (_, error) = decode_error::<Church>("λf x. f (λy. y)");
        assert_eq!((error.found, error.path), (body, vec![Step::Successors(1)]));
        let three = Found::Binders { expected: 2, found: 3 };
        assert_rejects::<Church>("λf x y. f x", numeral, three, &[], "λf x y. f x");
    }

    #[test]
    fn a_binary_numeral_with_a_leading_zero_bit_is_not_canonical() {
        let numeral = Shape::BinaryNumeral;
        let end = "λe z o. e";
        // 0: a single zero bit.
        let source = "λe z o. z (λe z o. e)";
        assert_rejects::<Binary>(source, numeral, Found::LeadingZeroBit, &[Step::Bits(1)], end);
        // 010 read from the most significant bit: 2 with a zero in front.
        let source = "λe z o. z (λe z o. o (λe z o. z (λe z o. e)))";
        assert_rejects::<Binary>(source, numeral, Found::LeadingZeroBit, &[Step::Bits(3)], end);
    }

    #[test]
    fn a_binary_numeral_must_be_bits_all_the_way() {
        let numeral = Shape::BinaryNumeral;
        let two = Found::Binders { expected: 3, found: 2 };
        assert_rejects::<Binary>("λa b. a", numeral, two, &[], "λa b. a");
        let source = "λe z o. o (λe z o. z (λa b. a))";
        assert_rejects::<Binary>(source, numeral, two, &[Step::Bits(2)], "λa b. a");
        let no_rest = Found::Fields { alternative: 2, expected: 1, found: 0 };
        assert_rejects::<Binary>("λe z o. o", numeral, no_rest, &[], "λe z o. o");
        let end_with_rest = Found::Fields { alternative: 0, expected: 0, found: 1 };
        assert_rejects::<Binary>("λe z o. e e", numeral, end_with_rest, &[], "λe z o. e e");
        // The rest of a numeral is a numeral of its own and cannot mention
        // the binders of the bit in front of it.
        let (_, error) = decode_error::<Binary>("λe z o. o e");
        assert_eq!(error.found, Found::FreeVariables { free_depth: Depth::new(3) });
        assert_eq!(error.path, [Step::Bits(1)]);
    }

    #[test]
    fn a_binary_numeral_with_more_bits_than_the_value_type_is_too_large() {
        let mut store = TermStore::new();
        let largest = Binary::encode(&u64::MAX, &mut store).term();
        // One more one bit in front: 2⁶⁵ - 1.
        let too_large = scott::construct(3, 2, Fields::One(largest), &mut store);
        let error = Binary::decode(&store, too_large).unwrap_err();
        assert_eq!(error.expected, Shape::BinaryNumeral);
        assert_eq!(error.found, Found::TooManyBits { limit: BINARY_BITS });
        assert_eq!(error.path, [Step::Bits(64)]);
        assert_eq!(BINARY_BITS, 64);
    }

    #[test]
    fn errors_inside_pairs_and_optionals_say_where() {
        let one = Found::Binders { expected: 2, found: 1 };
        assert_rejects::<Pair<Boolean, Church>>(
            "λs. s (λa b. a) (λf. f)",
            Shape::ChurchNumeral,
            one,
            &[Step::Second],
            "λf. f",
        );
        assert_rejects::<Pair<Boolean, Church>>(
            "λs. s (λa. a) (λf x. x)",
            Shape::Boolean,
            one,
            &[Step::First],
            "λa. a",
        );
        assert_rejects::<Optional<Boolean>>(
            "λn s. s (λa. a)",
            Shape::Boolean,
            one,
            &[Step::Content],
            "λa. a",
        );
        let lone = Found::Fields { alternative: 0, expected: 2, found: 1 };
        assert_rejects::<Pair<Boolean, Boolean>>("λs. s s", Shape::Pair, lone, &[], "λs. s s");
        let empty = Found::Fields { alternative: 1, expected: 1, found: 0 };
        assert_rejects::<Optional<Boolean>>("λn s. s", Shape::Optional, empty, &[], "λn s. s");
        // A component that mentions the pair's own binder is not a value.
        let (_, error) = decode_error::<Pair<Boolean, Boolean>>("λs. s s (λa b. a)");
        assert_eq!(error.expected, Shape::Boolean);
        assert_eq!(error.found, Found::FreeVariables { free_depth: Depth::new(1) });
        assert_eq!(error.path, [Step::First]);
    }

    #[test]
    fn errors_inside_lists_say_at_which_element_or_after_how_many() {
        let one = Found::Binders { expected: 2, found: 1 };
        let nil = "(λn c. n)";
        let truth = "(λa b. a)";
        assert_rejects::<List<Boolean>>(
            &format!("λn c. c {truth} (λn c. c (λa. a) {nil})"),
            Shape::Boolean,
            one,
            &[Step::Element(1)],
            "λa. a",
        );
        assert_rejects::<List<Boolean>>(
            &format!("λn c. c {truth} (λn c. c {truth} (λx. x))"),
            Shape::List,
            one,
            &[Step::Tail(2)],
            "λx. x",
        );
        assert_rejects::<List<Pair<Church, Optional<Binary>>>>(
            &format!("λn c. c (λs. s (λf x. x) (λn s. s (λe z o. z (λe z o. e)))) {nil}"),
            Shape::BinaryNumeral,
            Found::LeadingZeroBit,
            &[Step::Element(0), Step::Second, Step::Content, Step::Bits(1)],
            "λe z o. e",
        );
        let no_tail = Found::Fields { alternative: 1, expected: 2, found: 1 };
        let source = format!("λn c. c {truth}");
        assert_rejects::<List<Boolean>>(&source, Shape::List, no_tail, &[], &source);
    }

    #[test]
    fn errors_read_as_sentences() {
        let (store, error) = decode_error::<List<Pair<Boolean, Church>>>(
            "λn c. c (λs. s (λa b. a) (λf x. x)) (λn c. c (λs. s (λa b. b) (λf. f)) (λn c. n))",
        );
        assert_eq!(
            error.to_string(),
            "expected a Church numeral (`λf x. f (f (… x))`), found a term with 1 leading \
             abstraction(s) where the encoding has 2, in element 1 › the second component"
        );
        assert_eq!(
            error.render(&store),
            format!("{error}\n  decoding λa. a"),
            "the offending subterm is shown"
        );

        let (_, error) = decode_error::<Binary>("λe z o. z (λe z o. e)");
        assert_eq!(
            error.to_string(),
            "expected a binary numeral (`λe z o. e`, `λe z o. z rest` or `λe z o. o rest`), \
             found a numeral whose most significant bit is zero (not canonical), in the rest \
             after 1 bit(s)"
        );
        let (_, error) = decode_error::<Boolean>("(λx. x) (λa b. a)");
        assert_eq!(
            error.to_string(),
            "expected a Church boolean (`λa b. a` or `λa b. b`), found a term that is not in \
             normal form"
        );
    }

    #[test]
    fn every_shape_and_step_has_a_description() {
        let shapes = [
            Shape::Boolean,
            Shape::Comparison,
            Shape::ChurchNumeral,
            Shape::BinaryNumeral,
            Shape::Pair,
            Shape::List,
            Shape::Optional,
        ];
        for shape in shapes {
            assert!(shape.to_string().contains('`'), "{shape:?} shows its form");
        }
        let steps = [
            (Step::First, "the first component"),
            (Step::Second, "the second component"),
            (Step::Content, "the content of the optional"),
            (Step::Element(3), "element 3"),
            (Step::Tail(2), "the tail after 2 element(s)"),
            (Step::Bits(5), "the rest after 5 bit(s)"),
            (Step::Successors(7), "the rest after 7 application(s)"),
        ];
        for (step, description) in steps {
            assert_eq!(step.to_string(), description);
        }
        let found = [
            Found::Redex,
            Found::FreeVariables { free_depth: Depth::new(2) },
            Found::Binders { expected: 2, found: 0 },
            Found::Fields { alternative: 1, expected: 2, found: 3 },
            Found::Body,
            Found::LeadingZeroBit,
            Found::TooManyBits { limit: 64 },
        ];
        let descriptions: std::collections::HashSet<String> =
            found.iter().map(ToString::to_string).collect();
        assert_eq!(descriptions.len(), found.len());
    }

    #[test]
    fn a_large_offending_term_is_described_by_its_size() {
        let mut store = TermStore::new();
        let numeral = Church::encode(&500, &mut store).term();
        let error = Boolean::decode(&store, numeral).unwrap_err();
        assert_eq!(error.found, Found::Fields { alternative: 0, expected: 0, found: 1 });
        assert!(error.render(&store).ends_with("\n  decoding a term of 1003 nodes"));
    }
}

/// A value of the most nested type the properties use.
type Nested = List<Pair<Binary, Optional<List<Boolean>>>>;

fn nested_values() -> impl Strategy<Value = <Nested as crate::typed::TermType>::Value> {
    let flags = proptest::collection::vec(any::<bool>(), 0..4);
    let element = (any::<u64>(), proptest::option::of(flags));
    proptest::collection::vec(element, 0..6)
}

proptest! {
    #[test]
    fn numbers_survive_both_numeral_systems(number in any::<u64>(), small in 0_u64..2_000) {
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
                specification::pair(specification::binary(*number), specification::optional(flags))
            })
            .collect();
        let specified = store.insert_tree(&specification::list(&elements));
        prop_assert_eq!(Nested::encode(&value, &mut store).term(), specified);

        let specified = store.insert_tree(&specification::church(number));
        prop_assert_eq!(Church::encode(&number, &mut store).term(), specified);
        let specified = store.insert_tree(&specification::comparison(ordering));
        prop_assert_eq!(Comparison::encode(&ordering, &mut store).term(), specified);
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
        check::<Nested>(&mut store, term)?;
    }
}
