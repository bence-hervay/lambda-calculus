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
        assert_encodes_as::<Binary>(natural(0), "λe z o. e");
        assert_encodes_as::<Binary>(natural(1), "λe z o. o (λe z o. e)");
        assert_encodes_as::<Binary>(natural(2), "λe z o. z (λe z o. o (λe z o. e))");
        assert_encodes_as::<Binary>(natural(6), "λe z o. z (λe z o. o (λe z o. o (λe z o. e)))");
        assert_encodes_as::<Binary>(
            natural(13),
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
            vec![(natural(1), Some(false)), (natural(0), None)],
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
        let six: Typed<Binary> = Typed::encode(&natural(6), &mut store);
        assert_eq!(six.decode(&store), Ok(natural(6)));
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
            (specification::binary(&natural(0)), "λe z o. e"),
            (specification::binary(&natural(6)), "λe z o. z (λe z o. o (λe z o. o (λe z o. e)))"),
            (specification::word(&natural(1), 2), "λe z o. o (λe z o. z (λe z o. e))"),
            (specification::signed(&crate::number::Integer::from(0)), "λz p n. z"),
            (
                specification::signed(&crate::number::Integer::from(-1)),
                "λz p n. n (λe z o. o (λe z o. e))",
            ),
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
            let binary = Binary::encode(&natural(number), &mut store).term();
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
        let numbers: Vec<Natural> = (0..200_000).map(natural).collect();
        let list = <List<Binary>>::encode(&numbers, &mut store);
        assert_eq!(list.decode(&store), Ok(numbers));
    }

    #[test]
    fn a_binary_numeral_has_as_many_bits_as_its_number_needs() {
        let mut store = TermStore::new();
        for number in [natural(u64::MAX), natural(1 << 63), Natural::one() << 64] {
            let numeral = Binary::encode(&number, &mut store);
            assert_eq!(numeral.decode(&store), Ok(number));
        }
        // A number of ten thousand bits, a hundred and fifty machine words.
        let huge = (Natural::one() << 10_000).predecessor();
        let numeral = Binary::encode(&huge, &mut store);
        assert_eq!(measure(&store, numeral.term()).tree_nodes, 4 + 5 * 10_000);
        assert_eq!(numeral.decode(&store), Ok(huge));
    }

    #[test]
    fn a_numeral_of_a_million_bits_is_built_and_read_without_recursion() {
        let mut store = TermStore::new();
        let number = Natural::one() << 1_000_000;
        let numeral = Binary::encode(&number, &mut store);
        assert_eq!(numeral.decode(&store).map(|decoded| decoded.bit_length()), Ok(1_000_001));
    }
}

mod rejected {
    use super::*;

    #[test]
    fn a_term_that_is_not_normal_is_not_decoded() {
        let source = "(λx. x) (λa b. a)";
        assert_rejects::<Boolean>(source, Boolean::signature(), Found::Redex, &[], source);
        assert_rejects::<Church>(source, Church::signature(), Found::Redex, &[], source);
        assert_rejects::<Binary>(source, Binary::signature(), Found::Redex, &[], source);
        let list = <List<Church>>::signature();
        assert_rejects::<List<Church>>(source, list, Found::Redex, &[], source);
        let tuple = <Tuple<Church, 2>>::signature();
        assert_rejects::<Tuple<Church, 2>>(source, tuple, Found::Redex, &[], source);
    }

    #[test]
    fn a_term_with_free_variables_is_not_a_value() {
        let open = Found::FreeVariables { free_depth: Depth::new(1) };
        assert_rejects::<Boolean>("free", Boolean::signature(), open, &[], "free");
        assert_rejects::<Church>("λf x. free", Church::signature(), open, &[], "λf x. free");
        assert_rejects::<Comparison>(
            "λl e. free",
            Comparison::signature(),
            open,
            &[],
            "λl e. free",
        );
    }

    #[test]
    fn booleans_and_comparisons_have_a_fixed_number_of_alternatives() {
        let one = Found::Binders { expected: 2, found: 1 };
        assert_rejects::<Boolean>("λa. a", Boolean::signature(), one, &[], "λa. a");
        let three = Found::Binders { expected: 2, found: 3 };
        assert_rejects::<Boolean>("λa b c. a", Boolean::signature(), three, &[], "λa b c. a");
        let two = Found::Binders { expected: 3, found: 2 };
        assert_rejects::<Comparison>("λa b. a", Comparison::signature(), two, &[], "λa b. a");
        let applied = Found::Fields { alternative: 0, expected: 0, found: 1 };
        assert_rejects::<Boolean>("λa b. a b", Boolean::signature(), applied, &[], "λa b. a b");
    }

    #[test]
    fn the_eta_short_numeral_one_is_not_a_church_numeral() {
        let found = Found::Binders { expected: 2, found: 1 };
        assert_rejects::<Church>("λf. f", Church::signature(), found, &[], "λf. f");
        // … although it behaves like one: applied to f and x it gives f x.
    }

    #[test]
    fn a_church_numeral_applies_its_first_argument_and_nothing_else() {
        let body = Found::Body;
        let numeral = Church::signature;
        // The path says after how many applications the body went wrong; the
        // term is what was found there, in the scope of f and x.
        let (store, error) = decode_error::<Church>("λf x. f (f (x f))");
        assert_eq!((error.expected, error.found), (numeral(), body));
        assert_eq!(error.path, [DecodeStep::Successors(2)]);
        assert_eq!(named::print(&store, error.term), "b a", "x f, with generated names");

        let (_, error) = decode_error::<Church>("λf x. f");
        assert_eq!((error.found, error.path), (body, vec![DecodeStep::Successors(0)]));
        let (_, error) = decode_error::<Church>("λf x. x x");
        assert_eq!((error.found, error.path), (body, vec![DecodeStep::Successors(0)]));
        let (_, error) = decode_error::<Church>("λf x. f x x");
        assert_eq!((error.found, error.path), (body, vec![DecodeStep::Successors(0)]));
        let (_, error) = decode_error::<Church>("λf x. f (λy. y)");
        assert_eq!((error.found, error.path), (body, vec![DecodeStep::Successors(1)]));
        let three = Found::Binders { expected: 2, found: 3 };
        assert_rejects::<Church>("λf x y. f x", numeral(), three, &[], "λf x y. f x");
    }

    #[test]
    fn a_binary_numeral_with_a_leading_zero_bit_is_not_canonical() {
        let numeral = Binary::signature;
        let end = "λe z o. e";
        // 0: a single zero bit.
        let source = "λe z o. z (λe z o. e)";
        assert_rejects::<Binary>(
            source,
            numeral(),
            Found::LeadingZeroBit,
            &[DecodeStep::Bits(1)],
            end,
        );
        // 010 read from the most significant bit: 2 with a zero in front.
        let source = "λe z o. z (λe z o. o (λe z o. z (λe z o. e)))";
        assert_rejects::<Binary>(
            source,
            numeral(),
            Found::LeadingZeroBit,
            &[DecodeStep::Bits(3)],
            end,
        );
    }

    #[test]
    fn a_binary_numeral_must_be_bits_all_the_way() {
        let numeral = Binary::signature;
        let two = Found::Binders { expected: 3, found: 2 };
        assert_rejects::<Binary>("λa b. a", numeral(), two, &[], "λa b. a");
        let source = "λe z o. o (λe z o. z (λa b. a))";
        assert_rejects::<Binary>(source, numeral(), two, &[DecodeStep::Bits(2)], "λa b. a");
        let no_rest = Found::Fields { alternative: 2, expected: 1, found: 0 };
        assert_rejects::<Binary>("λe z o. o", numeral(), no_rest, &[], "λe z o. o");
        let end_with_rest = Found::Fields { alternative: 0, expected: 0, found: 1 };
        assert_rejects::<Binary>("λe z o. e e", numeral(), end_with_rest, &[], "λe z o. e e");
        // The rest of a numeral is a numeral of its own and cannot mention
        // the binders of the bit in front of it.
        let (_, error) = decode_error::<Binary>("λe z o. o e");
        assert_eq!(error.found, Found::FreeVariables { free_depth: Depth::new(3) });
        assert_eq!(error.path, [DecodeStep::Bits(1)]);
    }

    #[test]
    fn errors_inside_pairs_and_optionals_say_where() {
        let one = Found::Binders { expected: 2, found: 1 };
        assert_rejects::<Pair<Boolean, Church>>(
            "λs. s (λa b. a) (λf. f)",
            Church::signature(),
            one,
            &[DecodeStep::Second],
            "λf. f",
        );
        assert_rejects::<Pair<Boolean, Church>>(
            "λs. s (λa. a) (λf x. x)",
            Boolean::signature(),
            one,
            &[DecodeStep::First],
            "λa. a",
        );
        assert_rejects::<Optional<Boolean>>(
            "λn s. s (λa. a)",
            Boolean::signature(),
            one,
            &[DecodeStep::Content],
            "λa. a",
        );
        let lone = Found::Fields { alternative: 0, expected: 2, found: 1 };
        let pair = <Pair<Boolean, Boolean>>::signature();
        assert_rejects::<Pair<Boolean, Boolean>>("λs. s s", pair, lone, &[], "λs. s s");
        let empty = Found::Fields { alternative: 1, expected: 1, found: 0 };
        let optional = <Optional<Boolean>>::signature();
        assert_rejects::<Optional<Boolean>>("λn s. s", optional, empty, &[], "λn s. s");
        // A component that mentions the pair's own binder is not a value.
        let (_, error) = decode_error::<Pair<Boolean, Boolean>>("λs. s s (λa b. a)");
        assert_eq!(error.expected, Boolean::signature());
        assert_eq!(error.found, Found::FreeVariables { free_depth: Depth::new(1) });
        assert_eq!(error.path, [DecodeStep::First]);
    }

    #[test]
    fn errors_inside_lists_say_at_which_element_or_after_how_many() {
        let one = Found::Binders { expected: 2, found: 1 };
        let nil = "(λn c. n)";
        let truth = "(λa b. a)";
        assert_rejects::<List<Boolean>>(
            &format!("λn c. c {truth} (λn c. c (λa. a) {nil})"),
            Boolean::signature(),
            one,
            &[DecodeStep::Element(1)],
            "λa. a",
        );
        assert_rejects::<List<Boolean>>(
            &format!("λn c. c {truth} (λn c. c {truth} (λx. x))"),
            <List<Boolean>>::signature(),
            one,
            &[DecodeStep::Tail(2)],
            "λx. x",
        );
        assert_rejects::<List<Pair<Church, Optional<Binary>>>>(
            &format!("λn c. c (λs. s (λf x. x) (λn s. s (λe z o. z (λe z o. e)))) {nil}"),
            Binary::signature(),
            Found::LeadingZeroBit,
            &[DecodeStep::Element(0), DecodeStep::Second, DecodeStep::Content, DecodeStep::Bits(1)],
            "λe z o. e",
        );
        let no_tail = Found::Fields { alternative: 1, expected: 2, found: 1 };
        let source = format!("λn c. c {truth}");
        assert_rejects::<List<Boolean>>(
            &source,
            <List<Boolean>>::signature(),
            no_tail,
            &[],
            &source,
        );
    }

    #[test]
    fn errors_read_as_sentences() {
        let (store, error) = decode_error::<List<Pair<Boolean, Church>>>(
            "λn c. c (λs. s (λa b. a) (λf x. x)) (λn c. c (λs. s (λa b. b) (λf. f)) (λn c. n))",
        );
        assert_eq!(
            error.to_string(),
            "expected a value of type `Church`, found a term with 1 leading abstraction(s) where \
             the encoding has 2, in element 1 › the second component"
        );
        assert_eq!(
            error.render(&store),
            format!("{error}\n  decoding λa. a"),
            "the offending subterm is shown"
        );

        let (_, error) = decode_error::<Binary>("λe z o. z (λe z o. e)");
        assert_eq!(
            error.to_string(),
            "expected a value of type `Binary`, found a numeral whose most significant bit is \
             zero (not canonical), in the rest after 1 bit(s)"
        );
        let (_, error) = decode_error::<Boolean>("(λx. x) (λa b. a)");
        assert_eq!(
            error.to_string(),
            "expected a value of type `Boolean`, found a term that is not in normal form"
        );
    }

    #[test]
    fn every_step_and_finding_has_a_description() {
        let steps = [
            (DecodeStep::First, "the first component"),
            (DecodeStep::Second, "the second component"),
            (DecodeStep::Content, "the content of the optional"),
            (DecodeStep::Element(3), "element 3"),
            (DecodeStep::Tail(2), "the tail after 2 element(s)"),
            (DecodeStep::Bits(5), "the rest after 5 bit(s)"),
            (DecodeStep::Successors(7), "the rest after 7 application(s)"),
            (DecodeStep::Units(4), "the rest after 4 successor(s)"),
            (DecodeStep::Magnitude, "the magnitude"),
            (DecodeStep::Field { constructor: "node", position: 1 }, "field 1 of the node"),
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
            Found::Length { expected: 3, found: 2 },
            Found::Width { expected: 3, found: 2 },
            Found::ZeroMagnitude,
            Found::NoDigits,
            Found::LeadingZeroDigit,
            Found::Float(crate::number::FloatDefect::SignificandZero),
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

mod bit_strings {
    use super::*;

    #[test]
    fn a_string_of_bits_is_a_numeral_that_may_end_in_zero_bits() {
        assert_encodes_as::<Bits>(vec![], "λe z o. e");
        assert_encodes_as::<Bits>(vec![false], "λe z o. z (λe z o. e)");
        assert_encodes_as::<Bits>(
            vec![true, false, false],
            "λe z o. o (λe z o. z (λe z o. z (λe z o. e)))",
        );
    }

    #[test]
    fn a_canonical_numeral_is_the_string_of_its_bits() {
        let mut store = TermStore::new();
        for number in [0, 1, 2, 6, 13, u64::MAX] {
            let numeral = Binary::encode(&natural(number), &mut store);
            let bits = Binary::represent(natural(number));
            assert_eq!(Bits::encode(&bits, &mut store).term(), numeral.term(), "{number}");
            // The handle of the numeral is a handle of its bits …
            let seen_as_bits: Typed<Bits> = numeral.representation();
            assert_eq!(seen_as_bits.decode(&store), Ok(bits));
        }
        // … but not every string of bits is a numeral.
        let padded = Bits::encode(&vec![true, false], &mut store);
        let error = Binary::decode(&store, padded.term()).unwrap_err();
        assert_eq!(error.found, Found::LeadingZeroBit);
        assert_eq!(error.path, [DecodeStep::Bits(2)]);
    }

    #[test]
    fn a_string_of_bits_must_be_bits_all_the_way() {
        let two = Found::Binders { expected: 3, found: 2 };
        let source = "λe z o. z (λe z o. z (λa b. a))";
        assert_rejects::<Bits>(source, Bits::signature(), two, &[DecodeStep::Bits(2)], "λa b. a");
        let (_, error) = decode_error::<Bits>("λe z o. z");
        assert_eq!(error.found, Found::Fields { alternative: 1, expected: 1, found: 0 });
    }
}

mod vectors {
    use super::*;

    #[test]
    fn a_vector_is_the_list_of_its_elements() {
        assert_encodes_as::<Vector<Boolean, 0>>([], "λn c. n");
        assert_encodes_as::<Vector<Boolean, 2>>(
            [true, false],
            "λn c. c (λa b. a) (λn c. c (λa b. b) (λn c. n))",
        );
        let mut store = TermStore::new();
        let vector = <Vector<Church, 3>>::encode(&[4, 0, 2], &mut store);
        let list = <List<Church>>::encode(&vec![4, 0, 2], &mut store);
        assert_eq!(vector.term(), list.term());
        assert_eq!(vector.representation(), list);
        assert_eq!(<Vector<Church, 3>>::represent([4, 0, 2]), vec![4, 0, 2]);
    }

    #[test]
    fn a_matrix_is_the_list_of_its_rows() {
        let mut store = TermStore::new();
        let matrix = <Matrix<Church, 2, 3>>::encode(&[[1, 2, 3], [4, 5, 6]], &mut store);
        let rows = <List<List<Church>>>::encode(&vec![vec![1, 2, 3], vec![4, 5, 6]], &mut store);
        assert_eq!(matrix.term(), rows.term());
        assert_eq!(matrix.decode(&store), Ok([[1, 2, 3], [4, 5, 6]]));
        assert_eq!(<Matrix<Church, 2, 3>>::signature().to_string(), "Vector (Vector Church 3) 2");
        // The same term is no matrix of three rows, nor one of two columns.
        let error = <Matrix<Church, 3, 3>>::decode(&store, rows.term()).unwrap_err();
        assert_eq!(error.found, Found::Length { expected: 3, found: 2 });
        assert_eq!(error.path, []);
        let error = <Matrix<Church, 2, 2>>::decode(&store, rows.term()).unwrap_err();
        assert_eq!(error.found, Found::Length { expected: 2, found: 3 });
        assert_eq!(error.path, [DecodeStep::Element(0)]);
    }

    #[test]
    fn a_list_of_another_length_is_not_the_vector() {
        let two = "λn c. c (λa b. a) (λn c. c (λa b. b) (λn c. n))";
        for (expected, found) in [(1, 2), (3, 2)] {
            let length = Found::Length { expected, found };
            if expected == 1 {
                let vector = <Vector<Boolean, 1>>::signature();
                assert_rejects::<Vector<Boolean, 1>>(two, vector, length, &[], two);
            } else {
                let vector = <Vector<Boolean, 3>>::signature();
                assert_rejects::<Vector<Boolean, 3>>(two, vector, length, &[], two);
            }
        }
        let (_, error) = decode_error::<Vector<Boolean, 3>>(two);
        assert_eq!(
            error.to_string(),
            "expected a value of type `Vector Boolean 3`, found 2 element(s) where the type has 3"
        );
        // What is wrong inside is reported as for the list.
        let (_, error) = decode_error::<Vector<Boolean, 1>>("λn c. c (λa. a) (λn c. n)");
        assert_eq!(error.expected, Boolean::signature());
        assert_eq!(error.path, [DecodeStep::Element(0)]);
        let (_, error) = decode_error::<Vector<Boolean, 1>>("λn c. c (λa b. a) (λx. x)");
        assert_eq!(error.expected, <Vector<Boolean, 1>>::signature());
        assert_eq!(error.path, [DecodeStep::Tail(1)]);
    }
}

mod words {
    use super::*;

    #[test]
    fn a_word_has_all_its_bits_the_zeros_on_top_included() {
        assert_encodes_as::<Word<0>>(natural(0), "λe z o. e");
        assert_encodes_as::<Word<3>>(natural(0), "λe z o. z (λe z o. z (λe z o. z (λe z o. e)))");
        assert_encodes_as::<Word<4>>(
            natural(2),
            "λe z o. z (λe z o. o (λe z o. z (λe z o. z (λe z o. e))))",
        );
        assert_encodes_as::<Word<2>>(natural(3), "λe z o. o (λe z o. o (λe z o. e))");
        let mut store = TermStore::new();
        let wide = Natural::from(u64::MAX).successor();
        let word = <Word<65>>::encode(&wide, &mut store);
        assert_eq!(word.decode(&store), Ok(wide));
    }

    #[test]
    fn a_word_is_the_string_of_its_bits_and_a_numeral_only_if_its_top_bit_is_one() {
        let mut store = TermStore::new();
        let word = <Word<4>>::encode(&natural(5), &mut store);
        let bits: Typed<Bits> = word.representation();
        assert_eq!(bits.decode(&store), Ok(vec![true, false, true, false]));
        assert_eq!(<Word<4>>::represent(natural(5)), vec![true, false, true, false]);
        assert_eq!(Binary::decode(&store, word.term()).unwrap_err().found, Found::LeadingZeroBit);
        let full = <Word<3>>::encode(&natural(5), &mut store);
        assert_eq!(full.term(), Binary::encode(&natural(5), &mut store).term());
    }

    #[test]
    fn a_string_of_another_length_is_not_the_word() {
        let two_bits = "λe z o. z (λe z o. o (λe z o. e))";
        let width = |expected, found| Found::Width { expected, found };
        assert_rejects::<Word<3>>(two_bits, <Word<3>>::signature(), width(3, 2), &[], two_bits);
        assert_rejects::<Word<1>>(two_bits, <Word<1>>::signature(), width(1, 2), &[], two_bits);
        let (_, error) = decode_error::<Word<3>>(two_bits);
        assert_eq!(
            error.to_string(),
            "expected a value of type `Word 3`, found 2 bit(s) where the word has 3"
        );
        // What is wrong inside is reported as for any string of bits.
        let (_, error) = decode_error::<Word<2>>("λe z o. z (λe z o. o (λa b. a))");
        assert_eq!(error.found, Found::Binders { expected: 3, found: 2 });
        assert_eq!(error.path, [DecodeStep::Bits(2)]);
    }

    #[test]
    #[should_panic(expected = "a word of 3 bit(s) holds the numbers below 2^3, and 8 is not one")]
    fn a_number_too_large_for_the_word_is_a_programming_error() {
        let mut store = TermStore::new();
        let _ = <Word<3>>::encode(&natural(8), &mut store);
    }
}

mod unary_numerals {
    use super::*;
    use crate::typed::Unary;

    #[test]
    fn a_unary_numeral_is_zero_or_a_successor() {
        assert_encodes_as::<Unary>(0, "λz s. z");
        assert_encodes_as::<Unary>(2, "λz s. s (λz s. s (λz s. z))");
        let mut store = TermStore::new();
        let large = Unary::encode(&100_000, &mut store);
        assert_eq!(large.decode(&store), Ok(100_000));
    }

    #[test]
    fn a_unary_numeral_says_where_it_goes_wrong() {
        let (_, error) = decode_error::<Unary>("λz s. s (λz s. s (λz s. s))");
        assert_eq!(error.found, Found::Fields { alternative: 1, expected: 1, found: 0 });
        assert_eq!(error.path, [DecodeStep::Units(2)]);
        let (_, error) = decode_error::<Unary>("λf x. f x");
        assert_eq!(error.expected, Unary::signature());
        assert!(error.path.is_empty());
    }
}

mod decimals {
    use super::*;
    use crate::typed::{Decimal, Digit, Represented};

    #[test]
    fn a_digit_is_one_of_ten_constructors() {
        assert_encodes_as::<Digit>(0, "λa b c d e f g h i j. a");
        assert_encodes_as::<Digit>(7, "λa b c d e f g h i j. h");
        assert_encodes_as::<Digit>(9, "λa b c d e f g h i j. j");
        let (_, error) = decode_error::<Digit>("λa b c. a");
        assert_eq!(error.found, Found::Binders { expected: 10, found: 3 });
    }

    #[test]
    #[should_panic(expected = "a decimal digit is below ten, and 10 is not")]
    fn a_digit_of_ten_is_a_programming_error() {
        let _ = Digit::encode(&10, &mut TermStore::new());
    }

    #[test]
    fn a_decimal_number_is_its_digits_most_significant_first() {
        let two = "λa b c d e f g h i j. c";
        let zero = "λa b c d e f g h i j. a";
        let five = "λa b c d e f g h i j. f";
        assert_encodes_as::<Decimal>(
            natural(205),
            &format!("λn c. c ({two}) (λn c. c ({zero}) (λn c. c ({five}) (λn c. n)))"),
        );
        assert_encodes_as::<Decimal>(natural(0), &format!("λn c. c ({zero}) (λn c. n)"));
        assert_eq!(Decimal::represent(natural(1_000)), [1, 0, 0, 0]);
        let mut store = TermStore::new();
        let large = Natural::from(u64::MAX).power(3);
        let term = Decimal::encode(&large, &mut store);
        assert_eq!(term.decode(&store), Ok(large.clone()));
        assert_eq!(term.representation().decode(&store).unwrap().len(), large.to_string().len());
    }

    #[test]
    fn a_decimal_number_has_a_digit_and_no_zero_in_front() {
        let zero = "λa b c d e f g h i j. a";
        let one = "λa b c d e f g h i j. b";
        let (_, error) = decode_error::<Decimal>("λn c. n");
        assert_eq!((error.expected, error.found), (Decimal::signature(), Found::NoDigits));
        let (_, error) =
            decode_error::<Decimal>(&format!("λn c. c ({zero}) (λn c. c ({one}) (λn c. n))"));
        assert_eq!(error.found, Found::LeadingZeroDigit);
        assert_eq!(
            error.to_string(),
            "expected a value of type `Decimal`, found a number whose first digit is a zero \
             before others (not canonical)"
        );
        let (_, error) = decode_error::<Decimal>("λn c. c (λa b. a) (λn c. n)");
        assert_eq!(error.expected, Digit::signature());
        assert_eq!(error.path, [DecodeStep::Element(0)]);
    }

    proptest! {
        #[test]
        fn decimal_numbers_survive_the_round_trip(number in naturals()) {
            let mut store = TermStore::new();
            let term = Decimal::encode(&number, &mut store);
            prop_assert_eq!(term.decode(&store), Ok(number));
        }
    }
}

mod signed_integers {
    use super::*;
    use crate::number::Integer;
    use crate::typed::{Fixed, Signed};

    fn integer(number: i64) -> Integer {
        Integer::from(number)
    }

    #[test]
    fn an_integer_is_zero_or_a_sign_and_a_magnitude() {
        assert_encodes_as::<Signed>(integer(0), "λz p n. z");
        assert_encodes_as::<Signed>(integer(1), "λz p n. p (λe z o. o (λe z o. e))");
        assert_encodes_as::<Signed>(
            integer(-6),
            "λz p n. n (λe z o. z (λe z o. o (λe z o. o (λe z o. e))))",
        );
        let mut store = TermStore::new();
        let large = -Integer::from(Natural::from(u64::MAX).power(3));
        let term = Signed::encode(&large, &mut store);
        assert_eq!(term.decode(&store), Ok(large));
    }

    #[test]
    fn a_fixed_point_number_is_the_integer_that_counts_its_units() {
        // 1.5 with eight digits after the point is 384 units of 2⁻⁸.
        let mut store = TermStore::new();
        let one_and_a_half = <Fixed<8>>::encode(&integer(384), &mut store);
        let integer_term = Signed::encode(&integer(384), &mut store);
        assert_eq!(one_and_a_half.term(), integer_term.term());
        assert_eq!(one_and_a_half.representation(), integer_term);
        assert_eq!(<Fixed<8>>::represent(integer(-3)), integer(-3));
        assert_eq!(<Fixed<8>>::signature().to_string(), "Fixed 8");
        let (_, error) = decode_error::<Fixed<4>>("λz p n. p (λe z o. e)");
        assert_eq!(error.expected, <Fixed<4>>::signature());
        assert_eq!(error.found, Found::ZeroMagnitude);
    }

    #[test]
    fn zero_has_no_sign() {
        let signed_zero = "λz p n. n (λe z o. e)";
        let signature = Signed::signature();
        assert_rejects::<Signed>(signed_zero, signature, Found::ZeroMagnitude, &[], signed_zero);
        let (_, error) = decode_error::<Signed>("λz p n. p (λe z o. e)");
        assert_eq!(
            error.to_string(),
            "expected a value of type `Signed`, found a sign on the magnitude zero (zero has no \
             sign)"
        );
    }

    #[test]
    fn the_magnitude_is_a_canonical_numeral() {
        let padded = "λz p n. p (λe z o. o (λe z o. z (λe z o. e)))";
        let (_, error) = decode_error::<Signed>(padded);
        assert_eq!(error.expected, Binary::signature());
        assert_eq!(error.found, Found::LeadingZeroBit);
        assert_eq!(error.path, [DecodeStep::Magnitude, DecodeStep::Bits(2)]);
        let fields = Found::Fields { alternative: 1, expected: 1, found: 2 };
        let (_, error) = decode_error::<Signed>("λz p n. p (λe z o. e) (λe z o. e)");
        assert_eq!((error.found, error.path), (fields, vec![]));
        let (_, error) = decode_error::<Signed>("λz p. z");
        assert_eq!(error.found, Found::Binders { expected: 3, found: 2 });
    }
}

mod tuples {
    use super::*;

    #[test]
    fn a_tuple_hands_all_its_fields_to_one_handler() {
        assert_encodes_as::<Tuple<Church, 0>>([], "λs. s");
        assert_encodes_as::<Tuple<Church, 1>>([2], "λs. s (λf x. f (f x))");
        assert_encodes_as::<Tuple<Boolean, 3>>(
            [true, false, true],
            "λs. s (λa b. a) (λa b. b) (λa b. a)",
        );
        // A tuple of two is the pair of the same fields.
        let mut store = TermStore::new();
        let tuple = <Tuple<Church, 2>>::encode(&[1, 2], &mut store);
        let pair = <Pair<Church, Church>>::encode(&(1, 2), &mut store);
        assert_eq!(tuple.term(), pair.term());
    }

    #[test]
    fn a_tuple_has_exactly_its_number_of_fields() {
        let source = "λs. s (λa b. a) (λa b. b)";
        let fields = Found::Fields { alternative: 0, expected: 3, found: 2 };
        let tuple = <Tuple<Boolean, 3>>::signature();
        assert_rejects::<Tuple<Boolean, 3>>(source, tuple, fields, &[], source);
        let fields = Found::Fields { alternative: 0, expected: 1, found: 2 };
        let tuple = <Tuple<Boolean, 1>>::signature();
        assert_rejects::<Tuple<Boolean, 1>>(source, tuple, fields, &[], source);
        let binders = Found::Binders { expected: 1, found: 2 };
        let tuple = <Tuple<Boolean, 0>>::signature();
        assert_rejects::<Tuple<Boolean, 0>>("λa b. a", tuple, binders, &[], "λa b. a");
    }

    #[test]
    fn an_error_inside_a_tuple_names_the_field() {
        let (store, error) =
            decode_error::<Tuple<Church, 3>>("λs. s (λf x. x) (λf x. f x) (λf. f)");
        assert_eq!(error.expected, Church::signature());
        assert_eq!(error.path, [DecodeStep::Field { constructor: "tuple", position: 2 }]);
        assert_eq!(
            error.render(&store),
            "expected a value of type `Church`, found a term with 1 leading abstraction(s) where \
             the encoding has 2, in field 2 of the tuple\n  decoding λa. a"
        );
        // A field cannot mention the binder of its tuple.
        let (_, error) = decode_error::<Tuple<Church, 1>>("λs. s s");
        assert_eq!(error.found, Found::FreeVariables { free_depth: Depth::new(1) });
    }
}

mod constructors {
    use super::*;

    const LIST: Constructors<'static> = Constructors::new(&[0, 2]);

    #[test]
    fn constructors_know_their_number_and_their_fields() {
        assert_eq!(LIST.count(), 2);
        assert_eq!((LIST.field_count(0), LIST.field_count(1)), (0, 2));
        assert_eq!((CONSTRUCTORS.count(), CONSTRUCTORS.field_count(ONE_BIT)), (3, 1));
    }

    #[test]
    fn a_value_is_built_and_taken_apart_by_the_same_constructors() {
        let mut store = TermStore::new();
        let empty = LIST.construct(0, &[], &mut store);
        let cell = LIST.construct(1, &[empty, empty], &mut store);
        assert_eq!(named::print(&store, cell), "λa b. b (λc d. c) (λc d. c)");
        // The buffer is reused: what it held before is gone.
        let mut fields = vec![cell; 5];
        assert_eq!(LIST.inspect(&store, cell, &mut fields), Ok(1));
        assert_eq!(fields, [empty, empty]);
        assert_eq!(LIST.inspect(&store, empty, &mut fields), Ok(0));
        assert!(fields.is_empty());
    }

    #[test]
    fn inspection_says_what_it_found_instead_of_a_value() {
        let mut store = TermStore::new();
        let mut fields = Vec::new();
        let mut inspect = |source: &str| {
            let term = parse(&mut store, source);
            let result = LIST.inspect(&store, term, &mut fields);
            assert!(result.is_ok() || fields.is_empty(), "{source}: no fields with an error");
            result
        };
        assert_eq!(inspect("(λx. x) (λn c. n)"), Err(Found::Redex));
        assert_eq!(inspect("λn c. free"), Err(Found::FreeVariables { free_depth: Depth::new(1) }));
        assert_eq!(inspect("λn. n"), Err(Found::Binders { expected: 2, found: 1 }));
        assert_eq!(inspect("λn c d. n"), Err(Found::Binders { expected: 2, found: 3 }));
        assert_eq!(
            inspect("λn c. c n"),
            Err(Found::Fields { alternative: 1, expected: 2, found: 1 })
        );
        assert_eq!(
            inspect("λn c. n c c"),
            Err(Found::Fields { alternative: 0, expected: 0, found: 2 })
        );
        // The fields of a value are not checked: decoding them finds out.
        assert_eq!(inspect("λn c. c n (λx. c)"), Ok(1));
    }

    #[test]
    #[should_panic(expected = "a data type has at least one constructor")]
    fn a_data_type_without_constructors_is_a_programming_error() {
        let _ = Constructors::new(&[]);
    }

    #[test]
    #[should_panic(expected = "there is no constructor 2")]
    fn a_constructor_that_does_not_exist_is_a_programming_error() {
        let _ = LIST.construct(2, &[], &mut TermStore::new());
    }

    #[test]
    #[should_panic(expected = "constructor 1 takes 2 field(s), not 1")]
    fn the_wrong_number_of_fields_is_a_programming_error() {
        let mut store = TermStore::new();
        let empty = LIST.construct(0, &[], &mut store);
        let _ = LIST.construct(1, &[empty], &mut store);
    }

    #[test]
    #[should_panic(expected = "the fields of a value must be closed")]
    fn a_field_that_is_not_closed_is_a_programming_error() {
        let mut store = TermStore::new();
        let open = parse(&mut store, "free");
        let _ = LIST.construct(1, &[open, open], &mut store);
    }

    #[test]
    fn the_helpers_of_a_decoder_are_there_for_encodings_that_are_not_sums() {
        let mut store = TermStore::new();
        let numeral = parse(&mut store, "λf x. f (f x)");
        assert_eq!(scott::check_is_value(&store, numeral), Ok(()));
        let (binders, body) = scott::strip_binders(&store, numeral);
        assert_eq!(binders, 2);
        // The free variables are named from the outermost binder inwards.
        assert_eq!(named::print(&store, body), "a (a b)", "f (f x), with generated names");
        let redex = parse(&mut store, "(λx. x) (λx. x)");
        assert_eq!(scott::check_is_value(&store, redex), Err(Found::Redex));
    }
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

mod lookup_rows {
    use super::*;
    use crate::number::Integer;
    use crate::typed::LookupRow;

    fn integers(weights: &[i64]) -> Vec<Integer> {
        weights.iter().map(|&weight| Integer::from(weight)).collect()
    }

    /// The end of a row of two digits.
    const END: &str = "(λt a b k f. f a b)";

    #[test]
    fn a_weight_is_the_paths_of_its_signed_digits_into_its_table() {
        // Tables one choice deep: 6 is −2 + 4·2, the entry of two taken away
        // from the units and the entry of two added to the fours; −1 is the
        // entry of one taken away; zero leaves both accumulators as they are.
        let two = "(λc d e f. e)";
        let one = "(λc d e f. d)";
        let (add, subtract) = ("(λx y. x)", "(λx y. y)");
        let six = format!("(λt a b k. k (t {two} {subtract} a) (t {two} {add} b))");
        let minus_one = format!("(λt a b k. k (t {one} {subtract} a) b)");
        let zero = "(λt a b k. k a b)";
        assert_encodes_as::<LookupRow<1, 2>>(
            integers(&[6, -1, 0, 6]),
            &format!("λs. s {six} {minus_one} {zero} {six} {END}"),
        );
        assert_encodes_as::<LookupRow<1, 2>>(Vec::new(), &format!("λs. s {END}"));
    }

    #[test]
    fn every_weight_of_twelve_bits_is_read_back_from_its_row() {
        let mut store = TermStore::new();
        let weights: Vec<Integer> = (-4095_i64..=4095).map(Integer::from).collect();
        let row = <LookupRow<3, 2>>::encode(&weights, &mut store);
        assert_eq!(row.decode(&store), Ok(weights));
        let single = <LookupRow<6, 1>>::encode(&integers(&[4095, -4095, 0, 64]), &mut store);
        assert_eq!(single.decode(&store), Ok(integers(&[4095, -4095, 0, 64])));
    }

    #[test]
    fn every_weight_of_fourteen_bits_and_the_widest_of_three_digits_are_read_back() {
        let mut store = TermStore::new();
        let mut weights: Vec<Integer> = (-8191_i64..=8191).map(Integer::from).collect();
        weights.extend(integers(&[262_143, -262_143, 133_120, -131_072]));
        let row = <LookupRow<3, 3>>::encode(&weights, &mut store);
        assert_eq!(row.decode(&store), Ok(weights));
    }

    #[test]
    fn a_weight_split_into_other_digits_that_fit_reads_the_same() {
        // 6 as 2 + 4·1, which the encoder does not write.
        let source = format!(
            "λs. s (λt a b k. k (t (λc d e f. e) (λx y. x) a) (t (λc d e f. d) (λx y. x) b)) {END}"
        );
        let mut store = TermStore::new();
        let term = parse(&mut store, &source);
        assert_eq!(<LookupRow<1, 2>>::decode(&store, term), Ok(integers(&[6])));
    }

    #[test]
    fn a_term_that_is_not_a_row_of_lookups_is_told_where() {
        let row = <LookupRow<1, 2>>::signature;
        let element = |position| [DecodeStep::Element(position)];
        let two = Found::Binders { expected: 1, found: 2 };
        assert_rejects::<LookupRow<1, 2>>("λf x. f x", row(), two, &[], "λf x. f x");
        assert_rejects::<LookupRow<1, 2>>("λs. s", row(), Found::Body, &[], "λs. s");
        let three = Found::Binders { expected: 4, found: 3 };
        let short = format!("λs. s (λt a b. a) {END}");
        assert_rejects::<LookupRow<1, 2>>(&short, row(), three, &element(0), "λt a b. a");
        let choice = "λt a b k. k (t (λx y. x) (λx y. x) a) b";
        let wrong_choice = format!("λs. s ({choice}) {END}");
        assert_rejects::<LookupRow<1, 2>>(&wrong_choice, row(), Found::Body, &element(0), choice);
        let swapped = "λt a b k f. f b a";
        let wrong_end = format!("λs. s (λt a b k. k a b) ({swapped})");
        assert_rejects::<LookupRow<1, 2>>(&wrong_end, row(), Found::Body, &element(1), swapped);
        let deep = "λt a b k. k (t (λc d e f. e) (λc d e f. e) (λx y. x) a) b";
        let too_deep = format!("λs. s ({deep}) {END}");
        assert_rejects::<LookupRow<1, 2>>(&too_deep, row(), Found::Body, &element(0), deep);
    }

    #[test]
    #[should_panic(expected = "a weight of 16 is more than the 15 a row of")]
    fn a_weight_too_wide_for_the_row_is_a_programming_error() {
        let mut store = TermStore::new();
        let _ = <LookupRow<1, 2>>::encode(&integers(&[3, 16]), &mut store);
    }
}

mod ternary_rows {
    use super::*;
    use crate::number::Integer;
    use crate::typed::TernaryRow;

    fn integers(weights: &[i64]) -> Vec<Integer> {
        weights.iter().map(|&weight| Integer::from(weight)).collect()
    }

    const MINUS: &str = "(λa b c. a)";
    const ZERO: &str = "(λa b c. b)";
    const PLUS: &str = "(λa b c. c)";
    const ADD: &str = "(λx y. x)";
    const SUBTRACT: &str = "(λx y. y)";
    /// The end of a row whose last block is full.
    const FULL: &str = "(λT acc k f. f acc (λf x. x))";

    #[test]
    fn a_block_is_the_path_of_its_canonical_pattern_and_the_field_of_its_sign() {
        // Blocks of two: 1 −1 is its own pattern, added; 0 0 is a block of
        // zeros; −1 alone, padded with a zero, is the pattern 1 0 taken
        // away, and the end says that one zero was padding.
        let first = format!("(λT acc k. k (T {PLUS} {MINUS} {ADD} acc))");
        let zeros = "(λT acc k. k acc)";
        let last = format!("(λT acc k. k (T {PLUS} {ZERO} {SUBTRACT} acc))");
        let end = "(λT acc k f. f acc (λf x. f x))";
        assert_encodes_as::<TernaryRow<2>>(
            integers(&[1, -1, 0, 0, -1]),
            &format!("λs. s {first} {zeros} {last} {end}"),
        );
        assert_encodes_as::<TernaryRow<2>>(Vec::new(), &format!("λs. s {FULL}"));
    }

    #[test]
    fn every_pattern_of_a_block_is_read_back_from_its_row() {
        let mut store = TermStore::new();
        for length in [0_i64, 1, 3, 4, 5, 243 * 5, 243 * 5 - 2] {
            let weights: Vec<Integer> = (0..length)
                .map(|place| {
                    Integer::from(place / 3_i64.pow(u32::try_from(place % 5).unwrap()) % 3 - 1)
                })
                .collect();
            let four = <TernaryRow<4>>::encode(&weights, &mut store);
            assert_eq!(four.decode(&store), Ok(weights.clone()), "{length} weights in fours");
            let five = <TernaryRow<5>>::encode(&weights, &mut store);
            assert_eq!(five.decode(&store), Ok(weights), "{length} weights in fives");
        }
    }

    #[test]
    fn a_block_that_is_not_canonical_reads_as_the_weights_it_adds() {
        // −1 1 taken away is 1 −1; and zeros through the table are zeros.
        let source = format!(
            "λs. s (λT acc k. k (T {MINUS} {PLUS} {SUBTRACT} acc)) \
             (λT acc k. k (T {ZERO} {ZERO} {ADD} acc)) {FULL}"
        );
        let mut store = TermStore::new();
        let term = parse(&mut store, &source);
        assert_eq!(<TernaryRow<2>>::decode(&store, term), Ok(integers(&[1, -1, 0, 0])));
    }

    #[test]
    fn a_term_that_is_not_a_row_of_ternary_blocks_is_told_where() {
        let row = <TernaryRow<2>>::signature;
        let element = |position| [DecodeStep::Element(position)];
        let two = Found::Binders { expected: 1, found: 2 };
        assert_rejects::<TernaryRow<2>>("λf x. f x", row(), two, &[], "λf x. f x");
        assert_rejects::<TernaryRow<2>>("λs. s", row(), Found::Body, &[], "λs. s");
        let short = format!("λs. s (λT acc. acc) {FULL}");
        let three = Found::Binders { expected: 3, found: 2 };
        assert_rejects::<TernaryRow<2>>(&short, row(), three, &element(0), "λT acc. acc");
        let four_ways = format!("λT acc k. k (T (λa b c d. a) {ZERO} {ADD} acc)");
        let wrong_choice = format!("λs. s ({four_ways}) {FULL}");
        assert_rejects::<TernaryRow<2>>(&wrong_choice, row(), Found::Body, &element(0), &four_ways);
        let one_choice = format!("λT acc k. k (T {PLUS} {ADD} acc)");
        let too_short = format!("λs. s ({one_choice}) {FULL}");
        assert_rejects::<TernaryRow<2>>(&too_short, row(), Found::Body, &element(0), &one_choice);
        let swapped = "λT acc k f. f k (λf x. x)";
        let wrong_end = format!("λs. s (λT acc k. k acc) ({swapped})");
        assert_rejects::<TernaryRow<2>>(&wrong_end, row(), Found::Body, &element(1), swapped);
        // Padding of a whole block, and padding over a weight that is not
        // zero.
        let whole = "λT acc k f. f acc (λf x. f (f x))";
        let padded_block = format!("λs. s (λT acc k. k acc) ({whole})");
        assert_rejects::<TernaryRow<2>>(&padded_block, row(), Found::Body, &element(1), whole);
        let one = "λT acc k f. f acc (λf x. f x)";
        let over = format!("λs. s (λT acc k. k (T {PLUS} {PLUS} {ADD} acc)) ({one})");
        assert_rejects::<TernaryRow<2>>(&over, row(), Found::Body, &element(1), one);
    }

    #[test]
    #[should_panic(expected = "a weight of 2 is more than the 1 a row of")]
    fn a_weight_past_one_is_a_programming_error() {
        let mut store = TermStore::new();
        let _ = <TernaryRow<4>>::encode(&integers(&[1, 0, 2]), &mut store);
    }
}
