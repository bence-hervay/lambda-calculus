use std::cmp::Ordering;

use lambda_reduce::Fuel;
use lambda_term::Node;

use super::native::{binary, ternary, unary};
use super::{
    CheckOptions, Checkable, Disagreement, DisagreementKind, IntoReference, NativeArgument,
    ReferenceOverflow, Sampled, Specified, TermForm,
};
use crate::StandardLibrary;
use crate::encoding::Encoding;
use crate::library::{EvaluateError, Library, LinkError, LoadErrorKind, NormalizeError, OutOfFuel};
use crate::number::{Integer, Natural};
use crate::testing::{FUEL, assert_agrees, naturals};
use crate::typed::number::Binary;
use crate::typed::{
    Bits, Boolean, Church, Comparison, Fixed, Function, Function2, Function3, List, NativeFunction,
    Optional, Pair, Signed, TermType, Tuple, Typed, Vector, Word,
};

/// What a `u64` reference says when it cannot hold a result.
const OVERFLOW: ReferenceOverflow = ReferenceOverflow { native_type: "u64" };

/// A library with a few Church definitions, and a specified term for one.
fn successor(library: &mut Library) -> Specified<Function<Church, Church>> {
    let term = library.define("successor", "λn f x. f (n f x)").unwrap();
    Specified::new(Typed::assume(term), unary(|number: u64| number.checked_add(1)))
}

mod specified {
    use super::*;

    #[test]
    fn a_value_is_specified_by_itself() {
        let mut library = Library::new();
        let seven = Specified::<Binary>::value(Natural::from(7), library.store_mut());
        assert_eq!(*seven.reference().unwrap(), 7);
        assert_eq!(seven.term(), library.encode::<Binary>(&Natural::from(7)));
        assert_agrees(&mut library, &seven);
        let copy = seven.clone();
        assert_eq!((copy.term(), copy.reference()), (seven.term(), seven.reference()));
    }

    #[test]
    fn application_applies_the_term_and_the_reference_together() {
        let mut library = Library::new();
        let successor = successor(&mut library);
        let two = Specified::<Church>::value(2, library.store_mut());
        let three = successor.apply(&two, library.store_mut());
        assert_eq!(*three.reference().unwrap(), 3);
        assert_eq!(
            library.store().node(three.term().term()),
            Node::App(successor.term().term(), two.term().term())
        );
        assert_agrees(&mut library, &three);
        let four = successor.apply(&three, library.store_mut());
        assert_eq!(*four.reference().unwrap(), 4);
        assert_agrees(&mut library, &four);
        // The shorthand encodes the argument on the way.
        let ten = successor.apply_to(9, library.store_mut());
        assert_eq!(*ten.reference().unwrap(), 10);
        assert_agrees(&mut library, &ten);
    }

    #[test]
    fn a_function_can_be_an_argument() {
        let mut library = Library::new();
        let successor = successor(&mut library);
        let term = library.define("twice", "λf x. f (f x)").unwrap();
        let twice: Specified<Function2<Function<Church, Church>, Church, Church>> = Specified::new(
            Typed::assume(term),
            binary(|function: NativeFunction<Church, Church>, number: u64| {
                function(function(number)?)
            }),
        );
        let result = twice.apply(&successor, library.store_mut()).apply_to(5, library.store_mut());
        assert_eq!(*result.reference().unwrap(), 7);
        assert_agrees(&mut library, &result);
    }

    #[test]
    fn a_term_that_computes_something_else_is_found_out() {
        let mut library = Library::new();
        // Claimed to add one; really adds two.
        let term = library.define("wrong", "λn f x. f (f (n f x))").unwrap();
        let wrong: Specified<Function<Church, Church>> =
            Specified::new(Typed::assume(term), unary(|number: u64| number + 1));
        let applied = wrong.apply_to(3, library.store_mut());
        let disagreement = applied.check(&mut library, FUEL).unwrap_err();
        assert_eq!(
            disagreement,
            Disagreement {
                component: None,
                term: applied.term().term(),
                kind: DisagreementKind::Different { computed: "5".into(), reference: "4".into() },
            }
        );
        assert_eq!(disagreement.to_string(), "the term reduces to 5, the reference says 4");
        assert_eq!(
            disagreement.in_component("wrong").render(&library),
            "`wrong`: the term reduces to 5, the reference says 4\n  \
             evaluating (λa b c. b (b (a b c))) (λa b. a (a (a b)))"
        );
    }

    #[test]
    fn a_term_without_a_value_is_found_out() {
        let mut library = Library::new();
        let omega = library.parse("(λx. x x) (λx. x x)").unwrap();
        let looping = Specified::<Boolean>::new(Typed::assume(omega), true);
        let fuel = Fuel::steps(500);
        let disagreement = looping.check(&mut library, fuel).unwrap_err();
        assert_eq!(
            disagreement.kind,
            DisagreementKind::NoValue(Box::new(EvaluateError::Normalize(
                NormalizeError::OutOfFuel(OutOfFuel { fuel })
            )))
        );
        assert_eq!(disagreement.to_string(), "no normal form within 500 beta-steps");

        let identity = library.parse("λx. x").unwrap();
        let shapeless = Specified::<Boolean>::new(Typed::assume(identity), true);
        let disagreement = shapeless.check(&mut library, FUEL).unwrap_err();
        let DisagreementKind::NoValue(error) = &disagreement.kind else {
            panic!("expected no value, got {disagreement}");
        };
        let EvaluateError::WrongShape { normal_form, .. } = **error else {
            panic!("expected a wrong shape, got {disagreement}");
        };
        assert_eq!(normal_form, identity);
        assert!(disagreement.render(&library).contains("\n  decoding λa. a\n  evaluating "));
        assert!(disagreement.render(&library).ends_with("evaluating λa. a"));
    }

    #[test]
    fn a_large_term_is_described_by_its_size() {
        let mut library = Library::new();
        let numeral = library.encode::<Church>(&5_000);
        let claimed = Specified::<Church>::new(numeral, 1);
        let disagreement = claimed.check(&mut library, FUEL).unwrap_err();
        assert_eq!(
            disagreement.render(&library),
            "the term reduces to 5000, the reference says 1\n  evaluating a term of 10003 nodes"
        );
    }
}

mod checkable {
    use super::*;

    #[test]
    fn data_is_checked_by_one_evaluation() {
        let mut library = Library::new();
        let value = Specified::<List<Binary>>::value(naturals([1, 2, 3]), library.store_mut());
        assert_eq!(<List<Binary>>::check(&value, &mut library, FUEL), Ok(1));
    }

    #[test]
    fn a_function_is_checked_on_every_combination_of_samples() {
        let mut library = Library::new();
        let successor = successor(&mut library);
        let church_samples = Church::samples(library.store_mut()).len();
        assert_eq!(
            <Function<Church, Church>>::check(&successor, &mut library, FUEL),
            Ok(church_samples)
        );

        let term = library.define("and", "λp q. p q (λa b. b)").unwrap();
        let and: Specified<Function2<Boolean, Boolean, Boolean>> =
            Specified::new(Typed::assume(term), binary(|p: bool, q: bool| p && q));
        assert_eq!(<Function2<Boolean, Boolean, Boolean>>::check(&and, &mut library, FUEL), Ok(4));
    }

    #[test]
    fn a_function_that_is_wrong_for_one_argument_only_is_caught() {
        let mut library = Library::new();
        // Right for every number but zero, where it gives one.
        let term = library.define("almost_identity", "λn. n (λx. n) (λf x. f x)").unwrap();
        let almost: Specified<Function<Church, Church>> =
            Specified::new(Typed::assume(term), unary(|number: u64| number));
        let disagreement =
            <Function<Church, Church>>::check(&almost, &mut library, FUEL).unwrap_err();
        assert_eq!(
            disagreement.kind,
            DisagreementKind::Different { computed: "1".into(), reference: "0".into() }
        );
    }
}

mod sampled {
    use super::*;

    /// Checks that every sample of a data type is the encoding of its value
    /// and that the samples are distinct.
    fn assert_samples_are_values<T: Sampled + Encoding>(expected_at_least: usize) {
        let mut library = Library::new();
        let samples = T::samples(library.store_mut());
        assert!(samples.len() >= expected_at_least, "{}", T::signature());
        let mut terms = std::collections::HashSet::new();
        for sample in &samples {
            assert_eq!(
                sample.term(),
                library.encode::<T>(sample.reference().unwrap()),
                "{}",
                T::signature()
            );
            assert!(terms.insert(sample.term()), "the samples of {} repeat", T::signature());
        }
    }

    #[test]
    fn the_samples_of_data_types_are_distinct_encoded_values() {
        assert_samples_are_values::<Boolean>(2);
        assert_samples_are_values::<Comparison>(3);
        assert_samples_are_values::<Church>(4);
        assert_samples_are_values::<Binary>(6);
        assert_samples_are_values::<Pair<Church, Boolean>>(2);
        assert_samples_are_values::<Optional<Binary>>(3);
        assert_samples_are_values::<List<Church>>(4);
        assert_samples_are_values::<List<Pair<Binary, Optional<Comparison>>>>(4);
        assert_samples_are_values::<Bits>(5);
        assert_samples_are_values::<Vector<Church, 3>>(3);
        assert_samples_are_values::<Vector<Boolean, 0>>(1);
        assert_samples_are_values::<Tuple<Binary, 4>>(3);
        assert_samples_are_values::<Tuple<Boolean, 0>>(1);
        assert_samples_are_values::<Word<0>>(1);
        assert_samples_are_values::<Word<1>>(2);
        assert_samples_are_values::<Word<2>>(4);
        assert_samples_are_values::<Word<16>>(6);
        assert_samples_are_values::<Signed>(8);
        assert_samples_are_values::<Fixed<0>>(4);
        assert_samples_are_values::<Fixed<8>>(7);
    }

    #[test]
    fn the_samples_of_words_and_signed_numbers_cover_their_edges() {
        let mut library = Library::new();
        let words: Vec<Natural> = <Word<8>>::samples(library.store_mut())
            .iter()
            .map(|sample| sample.reference().unwrap().clone())
            .collect();
        let expected = [0, 1, 255, 127, 128, 0b0101_0101].map(Natural::from);
        assert_eq!(words, expected);
        let integers: Vec<Integer> = Signed::samples(library.store_mut())
            .iter()
            .map(|sample| sample.reference().unwrap().clone())
            .collect();
        assert!(integers.contains(&Integer::zero()));
        assert!(integers.iter().any(Integer::is_negative));
        assert!(integers.iter().any(|integer| integer.sign() == Ordering::Greater));
        let fixed: Vec<Integer> = <Fixed<4>>::samples(library.store_mut())
            .iter()
            .map(|sample| sample.reference().unwrap().clone())
            .collect();
        // 0, ±1/16, ±1, 1.5 and −2.25 in units of 1/16.
        assert_eq!(fixed, [0, 1, -1, 16, -16, 24, -36].map(Integer::from));
    }

    #[test]
    fn the_samples_of_bit_strings_include_those_that_are_no_numerals() {
        let mut library = Library::new();
        let strings: Vec<Vec<bool>> = Bits::samples(library.store_mut())
            .iter()
            .map(|sample| sample.reference().unwrap().clone())
            .collect();
        assert!(strings.contains(&vec![]));
        assert!(strings.iter().any(|bits| bits.last() == Some(&false)), "a zero bit at the top");
        assert!(strings.iter().any(|bits| bits.last() == Some(&true)));
    }

    #[test]
    fn the_samples_cover_the_edge_cases() {
        let mut library = Library::new();
        let values = |samples: Vec<Specified<Binary>>| -> Vec<u64> {
            samples
                .iter()
                .map(|sample| u64::try_from(sample.reference().unwrap()).expect("a small sample"))
                .collect()
        };
        let binary = values(Binary::samples(library.store_mut()));
        assert!(binary.contains(&0) && binary.contains(&1));
        assert!(binary.iter().any(|number| number.is_power_of_two() && *number > 2));
        assert!(binary.iter().any(|number| (number + 1).is_power_of_two() && *number > 1));
        let church: Vec<u64> = Church::samples(library.store_mut())
            .iter()
            .map(|sample| *sample.reference().unwrap())
            .collect();
        assert!(church.contains(&0) && church.contains(&1));
        let comparisons: Vec<Ordering> = Comparison::samples(library.store_mut())
            .iter()
            .map(|sample| *sample.reference().unwrap())
            .collect();
        assert_eq!(comparisons, [Ordering::Less, Ordering::Equal, Ordering::Greater]);
        let lists: Vec<Vec<u64>> = <List<Church>>::samples(library.store_mut())
            .iter()
            .map(|sample| sample.reference().unwrap().clone())
            .collect();
        assert!(lists.contains(&vec![]));
        assert!(lists.iter().any(|list| list.len() == 1));
        assert!(lists.iter().any(|list| list.len() > 5));
    }

    #[test]
    fn the_components_of_a_sample_pair_differ_where_the_types_agree() {
        let mut library = Library::new();
        let pairs = <Pair<Church, Church>>::samples(library.store_mut());
        assert!(pairs.iter().any(|pair| {
            let (first, second) = pair.reference().unwrap();
            first != second
        }));
    }

    #[test]
    fn the_samples_of_a_function_type_are_constant_functions() {
        let mut library = Library::new();
        let functions = <Function<Boolean, Church>>::samples(library.store_mut());
        assert_eq!(functions.len(), 2);
        let results = Church::samples(library.store_mut());
        for (function, result) in functions.iter().zip(&results) {
            for argument in [false, true] {
                assert_eq!(
                    (function.reference().unwrap())(argument),
                    Ok(*result.reference().unwrap())
                );
                let applied = function.apply_to(argument, library.store_mut());
                assert_agrees(&mut library, &applied);
            }
        }
        // Functions of several arguments and functions of functions work too.
        type Combine = Function2<Church, Binary, Boolean>;
        let combine = Combine::samples(library.store_mut());
        assert_eq!(combine.len(), 2);
        assert_eq!(<Combine as Checkable>::check(&combine[1], &mut library, FUEL), Ok(5 * 8));
        type HigherOrder = Function<Function<Church, Church>, Optional<Boolean>>;
        let higher = HigherOrder::samples(library.store_mut());
        assert_eq!(<HigherOrder as Checkable>::check(&higher[0], &mut library, FUEL), Ok(2));
        assert_eq!(HigherOrder::signature().to_string(), "(Church → Church) → Optional Boolean");
    }
}

mod overflow {
    use super::*;

    #[test]
    fn a_native_function_may_return_its_result_in_three_ways() {
        let plain: Result<u64, ReferenceOverflow> = 7_u64.into_reference();
        let checked: Result<u64, ReferenceOverflow> = 7_u64.checked_add(1).into_reference();
        let failed: Result<u64, ReferenceOverflow> = u64::MAX.checked_add(1).into_reference();
        let passed_on: Result<u64, ReferenceOverflow> = Err(OVERFLOW).into_reference();
        assert_eq!(
            (plain, checked, failed, passed_on),
            (Ok(7), Ok(8), Err(OVERFLOW), Err(OVERFLOW))
        );
        assert_eq!(
            OVERFLOW.to_string(),
            "the reference cannot hold the result in its native type (u64)"
        );
    }

    #[test]
    fn the_helpers_take_functions_of_every_such_kind() {
        let total: NativeFunction<Church, Church> = unary(|number: u64| number / 2);
        let checked: NativeFunction<Church, Function<Church, Church>> =
            binary(|left: u64, right: u64| left.checked_mul(right));
        let explicit: <Function3<Church, Church, Boolean, Church> as TermType>::Value =
            ternary(|left: u64, right: u64, strict: bool| {
                left.checked_sub(right)
                    .or((!strict).then_some(0))
                    .ok_or(ReferenceOverflow { native_type: "u64" })
            });
        assert_eq!(total(9), Ok(4));
        assert_eq!(checked(1 << 40).unwrap()(1 << 20), Ok(1 << 60));
        assert_eq!(checked(1 << 40).unwrap()(1 << 30), Err(OVERFLOW));
        assert_eq!(explicit(3).unwrap()(4).unwrap()(false), Ok(0));
        assert_eq!(explicit(3).unwrap()(4).unwrap()(true), Err(OVERFLOW));
    }

    /// `λb e. e b`: a power of Church numerals, whose reference leaves 64
    /// bits at numbers that are a few nodes to write down.
    fn power(library: &mut Library) -> Specified<Function2<Church, Church, Church>> {
        let term = library.define("power", "λb e. e b").unwrap();
        Specified::new(
            Typed::assume(term),
            binary(|base: u64, exponent: u64| base.checked_pow(u32::try_from(exponent).ok()?)),
        )
    }

    #[test]
    fn applying_past_the_native_type_gives_a_term_without_a_reference_and_never_panics() {
        let mut library = Library::new();
        let successor = successor(&mut library);
        let power = power(&mut library);
        let store = library.store_mut();
        let half = power.apply_to(2, store).apply_to(63, store);
        let beyond = power.apply_to(2, store).apply_to(64, store);
        assert_eq!((half.reference(), beyond.reference()), (Ok(&(1 << 63)), Err(OVERFLOW)));
        // The term is there all the same: an application like any other.
        let exponent = Specified::<Church>::value(64, store).term().term();
        let Node::App(function, argument) = store.node(beyond.term().term()) else {
            panic!("an application");
        };
        assert_eq!(argument, exponent);
        assert_eq!(store.node(function), Node::App(power.term().term(), store_two(store)));
        // Whatever is built on it has no reference either.
        let further = successor.apply(&beyond, store);
        assert_eq!(further.reference(), Err(OVERFLOW));
        assert_eq!(further.clone().reference(), Err(OVERFLOW));
        assert_eq!(successor.apply(&half, store).reference(), Ok(&((1 << 63) + 1)));
    }

    /// The numeral two, which the test above passed as a native number.
    fn store_two(store: &mut lambda_term::TermStore) -> lambda_term::TermId {
        Specified::<Church>::value(2, store).term().term()
    }

    #[test]
    fn an_overflow_inside_a_function_argument_comes_out_of_the_function_that_calls_it() {
        let mut library = Library::new();
        let successor = successor(&mut library);
        let term = library.define("twice", "λf x. f (f x)").unwrap();
        let twice: Specified<Function2<Function<Church, Church>, Church, Church>> = Specified::new(
            Typed::assume(term),
            binary(|function: NativeFunction<Church, Church>, number: u64| {
                function(function(number)?)
            }),
        );
        // Twice the function `2 to the power of`: 2^(2^5) fits, 2^(2^6)
        // does not, and it is the second call of the argument that fails.
        let power = power(&mut library);
        let store = library.store_mut();
        let two_to_the = power.apply_to(2, store);
        let fine = twice.apply(&two_to_the, store).apply_to(5, store);
        let beyond = twice.apply(&two_to_the, store).apply_to(6, store);
        assert_eq!((fine.reference(), beyond.reference()), (Ok(&(1 << 32)), Err(OVERFLOW)));
        assert_eq!(twice.apply(&successor, store).apply_to(5, store).reference(), Ok(&7));
        // What fits is also what the term computes.
        let small = twice.apply(&two_to_the, store).apply_to(2, store);
        assert_eq!(small.reference(), Ok(&16));
        assert_agrees(&mut library, &small);
    }

    #[test]
    fn checking_a_term_without_a_reference_says_so_and_reduces_nothing() {
        let mut library = Library::new();
        let power = power(&mut library);
        let store = library.store_mut();
        let beyond = power.apply_to(2, store).apply_to(64, store);
        // A numeral of 2⁶⁴ applications is never built: no fuel at all is
        // enough to get the answer.
        let disagreement = beyond.check(&mut library, Fuel::steps(0)).unwrap_err();
        assert_eq!(disagreement.kind, DisagreementKind::ReferenceOverflow(OVERFLOW));
        assert_eq!(disagreement.term, beyond.term().term());
        assert_eq!(
            disagreement.to_string(),
            "the reference cannot hold the result in its native type (u64)"
        );
        assert!(disagreement.render(&library).starts_with(&disagreement.to_string()));
    }
}

mod forms {
    use super::*;

    #[test]
    fn a_term_agrees_with_its_reference_in_both_forms() {
        let mut library = Library::new();
        let successor = successor(&mut library);
        library.define("three", "successor (successor (successor (λf x. x)))").unwrap();
        let term = library.parse("successor (successor three)").unwrap();
        let five = Specified::<Church>::new(Typed::assume(term), 5);
        for form in TermForm::ALL {
            assert_eq!(five.check_with(&mut library, FUEL, CheckOptions { form }), Ok(()));
        }
        // The linked form is another term, which is evaluated in its place.
        let linked = library.link(term).unwrap();
        assert!(linked.bindings > 0);
        assert_ne!(linked.term, term);
        let wrong = Specified::<Church>::new(Typed::assume(term), 6);
        let options = CheckOptions { form: TermForm::Linked };
        let disagreement = wrong.check_with(&mut library, FUEL, options).unwrap_err();
        assert_eq!(disagreement.term, term, "the term as it was given, not its linked form");
        assert_eq!(
            disagreement.kind,
            DisagreementKind::Different { computed: "5".into(), reference: "6".into() }
        );
        let _ = successor;
    }

    #[test]
    fn a_term_that_cannot_be_linked_is_not_checked_in_its_linked_form() {
        let mut library = Library::new();
        let open = library.store_mut().var(lambda_term::Index::ZERO);
        let claimed = Specified::<Boolean>::new(Typed::assume(open), true);
        let options = CheckOptions { form: TermForm::Linked };
        let disagreement = claimed.check_with(&mut library, FUEL, options).unwrap_err();
        assert_eq!(
            disagreement.kind,
            DisagreementKind::NotLinked(LinkError::NotClosed {
                free_depth: lambda_term::Depth::new(1)
            })
        );
        assert_eq!(
            disagreement.to_string(),
            "the term is not closed (it needs 1 more binder(s)), so it cannot be linked"
        );
        // Spliced, the same term fails on its shape.
        let disagreement = claimed.check(&mut library, FUEL).unwrap_err();
        assert!(matches!(disagreement.kind, DisagreementKind::NoValue(_)));
    }

    #[test]
    fn the_forms_are_named() {
        assert_eq!(TermForm::ALL.map(TermForm::name), ["spliced", "linked"]);
        assert_eq!("linked".parse(), Ok(TermForm::Linked));
        assert_eq!(CheckOptions::default().form, TermForm::Spliced);
        assert_eq!(
            "inlined".parse::<TermForm>().unwrap_err().to_string(),
            "unknown form of term \"inlined\": expected spliced or linked"
        );
    }
}

mod arguments {
    use super::*;

    fn native<V>(argument: impl NativeArgument<V>) -> V {
        argument.into_native()
    }

    #[test]
    fn a_machine_number_stands_for_a_number_of_any_size() {
        assert_eq!(native::<Natural>(7), Natural::from(7));
        assert_eq!(native::<Natural>(Natural::from(7)), Natural::from(7));
        assert_eq!(native::<Integer>(-7), Integer::from(-7));
        assert_eq!(native::<u64>(7), 7);
        assert_eq!(native::<Vec<Natural>>(vec![1, 2]), naturals([1, 2]));
        assert_eq!(native::<[Natural; 2]>([1, 2]), [Natural::from(1), Natural::from(2)]);
        assert_eq!(native::<Option<Natural>>(Some(3)), Some(Natural::from(3)));
        assert_eq!(native::<Option<Natural>>(None::<u64>), None);
        assert_eq!(native::<Vec<bool>>(vec![true]), vec![true]);
    }

    #[test]
    fn a_term_of_a_represented_type_is_specified_as_its_representation_too() {
        let mut library = Library::new();
        let vector = Specified::<Vector<Church, 2>>::value([3, 4], library.store_mut());
        let list: Specified<List<Church>> = vector.representation();
        assert_eq!(list.term().term(), vector.term().term());
        assert_eq!(list.reference(), Ok(&vec![3, 4]));
        assert_agrees(&mut library, &list);
        let six = Specified::<Binary>::value(Natural::from(6), library.store_mut());
        assert_eq!(six.representation().reference(), Ok(&vec![false, true, true]));
    }
}

mod supplied {
    use super::*;
    use crate::components::{BinaryNumerals, ComponentGroup};
    use crate::reference::native::curried;
    use crate::reference::{MAXIMUM_SUPPLIED, Supplied, Supply, check_supplied, projections};
    use crate::typed::{Function3, Function5};

    type Operation<A> = Function2<A, A, A>;

    /// `combine f a b`, which claims to be `f a b`: right if `body` is
    /// `f a b`, wrong in its order if it is `f b a`.
    fn combine(
        library: &mut Library,
        body: &str,
    ) -> Specified<Function3<Operation<Binary>, Binary, Binary, Binary>> {
        let term = library.parse(&format!("λf a b. {body}")).unwrap();
        Specified::new(
            Typed::assume(term),
            curried(|f: NativeFunction<Binary, Function<Binary, Binary>>, a, b| f(a)?(b)),
        )
    }

    /// The projections, each as the only supplied argument.
    fn projected<A: TermType>(library: &mut Library) -> Supply<(Specified<Operation<A>>,)> {
        Ok(projections::<A>(library.store_mut())
            .into_iter()
            .map(|projection| (projection,))
            .collect())
    }

    #[test]
    fn the_projections_mean_the_argument_they_keep_at_every_type() {
        let mut library = Library::new();
        let [first, second] = projections::<Binary>(library.store_mut());
        let store = library.store_mut();
        let kept = [
            first.apply_to(3, store).apply_to(5, store),
            second.apply_to(3, store).apply_to(5, store),
        ];
        assert_eq!(kept[0].reference(), Ok(&Natural::from(3)));
        assert_eq!(kept[1].reference(), Ok(&Natural::from(5)));
        for kept in &kept {
            assert_agrees(&mut library, kept);
        }
        let [first, _] = projections::<List<Boolean>>(library.store_mut());
        let store = library.store_mut();
        let list = first.apply_to(vec![true], store).apply_to(vec![], store);
        assert_agrees(&mut library, &list);
        // The projections are the booleans, which the library has already.
        let StandardLibrary { library, components } = StandardLibrary::new();
        let mut library = library;
        let [first, second] = projections::<Church>(library.store_mut());
        assert_eq!(first.term().term(), components.logic.boolean.truth().term().term());
        assert_eq!(second.term().term(), components.logic.boolean.falsity().term().term());
    }

    #[test]
    fn supplied_arguments_are_applied_in_order_as_terms_and_natively() {
        let StandardLibrary { mut library, components } = StandardLibrary::new();
        let binary = components.natural.binary;
        let store = library.store_mut();
        let three = Specified::<Binary>::value(Natural::from(3), store);
        let four = Specified::<Binary>::value(Natural::from(4), store);
        let product = (binary.multiply(), three.clone(), four.clone())
            .apply_to(&combine(&mut library, "f a b"), library.store_mut());
        assert_eq!(product.reference(), Ok(&Natural::from(12)));
        assert_agrees(&mut library, &product);
        let partial =
            (binary.add(), three).apply_to(&combine(&mut library, "f a b"), library.store_mut());
        let seven = partial.apply(&four, library.store_mut());
        assert_eq!(seven.reference(), Ok(&Natural::from(7)));
        assert_agrees(&mut library, &seven);
        assert_eq!(MAXIMUM_SUPPLIED, 4);
    }

    #[test]
    fn an_operation_applied_the_wrong_way_round_passes_on_samples_and_fails_on_projections() {
        let mut library = Library::new();
        let swapped = combine(&mut library, "f b a");
        // Every sample of a function type is constant, and a constant does
        // not care about the order of its arguments …
        let samples = <Function3<Operation<Binary>, Binary, Binary, Binary>>::check(
            &swapped,
            &mut library,
            FUEL,
        );
        assert_eq!(samples, Ok(2 * 8 * 8));
        // … while a projection does.
        let disagreement = check_supplied(
            &swapped,
            projected::<Binary>,
            &mut library,
            FUEL,
            CheckOptions::default(),
        )
        .unwrap_err();
        assert_eq!(
            disagreement.kind,
            DisagreementKind::Different { computed: "1".into(), reference: "0".into() }
        );
        let right = combine(&mut library, "f a b");
        let evaluations = check_supplied(
            &right,
            projected::<Binary>,
            &mut library,
            FUEL,
            CheckOptions::default(),
        );
        assert_eq!(evaluations, Ok(2 * 8 * 8));
    }

    #[test]
    fn a_component_of_five_arguments_is_checked_with_the_arithmetic_of_the_library() {
        let mut library = StandardLibrary::new().library;
        // The dot product of two vectors of two numbers, with the
        // arithmetic it is handed.
        let term = library
            .parse("λadd multiply zero a b. a zero (λx r. r zero (λx' r'. b zero (λy s. s zero (λy' s'. add (multiply x y) (add (multiply x' y') zero)))))")
            .unwrap();
        type Dot = Function5<
            Operation<Binary>,
            Operation<Binary>,
            Binary,
            Vector<Binary, 2>,
            Vector<Binary, 2>,
            Binary,
        >;
        let dot: Specified<Dot> = Specified::new(
            Typed::assume(term),
            curried(
                |add: NativeFunction<Binary, Function<Binary, Binary>>,
                 multiply: NativeFunction<Binary, Function<Binary, Binary>>,
                 zero: Natural,
                 a: [Natural; 2],
                 b: [Natural; 2]| {
                    let mut sum = zero;
                    for (x, y) in a.into_iter().zip(b).rev() {
                        sum = add(multiply(x)?(y)?)?(sum)?;
                    }
                    Ok(sum)
                },
            ),
        );
        let supply = |library: &mut Library| {
            let binary = BinaryNumerals::bind(library)?;
            let [first, second] = projections(library.store_mut());
            let five = Specified::value(Natural::from(5), library.store_mut());
            Ok(vec![
                (binary.add(), binary.multiply(), binary.zero()),
                (first.clone(), binary.multiply(), five.clone()),
                (second.clone(), binary.multiply(), five),
                (binary.add(), first, binary.zero()),
                (binary.add(), second, binary.zero()),
            ])
        };
        let vectors = <Vector<Binary, 2>>::samples(library.store_mut()).len();
        let evaluations = check_supplied(&dot, supply, &mut library, FUEL, CheckOptions::default());
        assert_eq!(evaluations, Ok(5 * vectors * vectors));
        // The same check in the linked form.
        let options = CheckOptions { form: TermForm::Linked };
        assert!(check_supplied(&dot, supply, &mut library, FUEL, options).is_ok());
    }

    #[test]
    fn arguments_that_the_library_lacks_are_reported_and_nothing_is_evaluated() {
        let mut library = Library::new();
        let right = combine(&mut library, "f a b");
        let supply = |library: &mut Library| Ok(vec![(BinaryNumerals::bind(library)?.add(),)]);
        let disagreement =
            check_supplied(&right, supply, &mut library, FUEL, CheckOptions::default())
                .unwrap_err();
        assert_eq!(disagreement.term, right.term().term());
        let DisagreementKind::Unsupplied(error) = &disagreement.kind else {
            panic!("{disagreement}");
        };
        assert_eq!(error.file, "natural/binary/definitions.lam");
        assert_eq!(error.kind, LoadErrorKind::NotDefined { name: "binary_zero".into() });
        assert!(disagreement.to_string().starts_with(
            "the arguments it is checked with are not in the library: natural/binary/definitions.lam: \
             the file does not define `binary_zero`, which its group declares"
        ));
    }
}
