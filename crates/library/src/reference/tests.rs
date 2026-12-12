use std::cmp::Ordering;

use lambda_reduce::Fuel;
use lambda_term::Node;

use super::native::{binary, unary};
use super::{Checkable, Disagreement, DisagreementKind, Sampled, Specified};
use crate::encoding::Encoding;
use crate::library::{EvaluateError, Library, OutOfFuel};
use crate::testing::{FUEL, assert_agrees};
use crate::typed::{
    Binary, Boolean, Church, Comparison, Function, Function2, List, Optional, Pair, TermType, Typed,
};

/// A library with a few Church definitions, and a specified term for one.
fn successor(library: &mut Library) -> Specified<Function<Church, Church>> {
    let term = library.define("successor", "λn f x. f (n f x)").unwrap();
    Specified::new(Typed::assume(term), unary(|number: u64| number + 1))
}

mod specified {
    use super::*;

    #[test]
    fn a_value_is_specified_by_itself() {
        let mut library = Library::new();
        let seven = Specified::<Binary>::value(7, library.store_mut());
        assert_eq!(*seven.reference(), 7);
        assert_eq!(seven.term(), library.encode::<Binary>(&7));
        assert_agrees(&mut library, &seven);
        let copy = seven.clone();
        assert_eq!((copy.term(), *copy.reference()), (seven.term(), 7));
    }

    #[test]
    fn application_applies_the_term_and_the_reference_together() {
        let mut library = Library::new();
        let successor = successor(&mut library);
        let two = Specified::<Church>::value(2, library.store_mut());
        let three = successor.apply(&two, library.store_mut());
        assert_eq!(*three.reference(), 3);
        assert_eq!(
            library.store().node(three.term().term()),
            Node::App(successor.term().term(), two.term().term())
        );
        assert_agrees(&mut library, &three);
        let four = successor.apply(&three, library.store_mut());
        assert_eq!(*four.reference(), 4);
        assert_agrees(&mut library, &four);
        // The shorthand encodes the argument on the way.
        let ten = successor.apply_to(9, library.store_mut());
        assert_eq!(*ten.reference(), 10);
        assert_agrees(&mut library, &ten);
    }

    #[test]
    fn a_function_can_be_an_argument() {
        let mut library = Library::new();
        let successor = successor(&mut library);
        let term = library.define("twice", "λf x. f (f x)").unwrap();
        let twice: Specified<Function2<Function<Church, Church>, Church, Church>> = Specified::new(
            Typed::assume(term),
            binary(|function: crate::typed::NativeFunction<Church, Church>, number: u64| {
                function(function(number))
            }),
        );
        let result = twice.apply(&successor, library.store_mut()).apply_to(5, library.store_mut());
        assert_eq!(*result.reference(), 7);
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
            DisagreementKind::NoValue(EvaluateError::OutOfFuel(OutOfFuel { fuel }))
        );
        assert_eq!(disagreement.to_string(), "no normal form within 500 beta-steps");

        let identity = library.parse("λx. x").unwrap();
        let shapeless = Specified::<Boolean>::new(Typed::assume(identity), true);
        let disagreement = shapeless.check(&mut library, FUEL).unwrap_err();
        let DisagreementKind::NoValue(EvaluateError::WrongShape { normal_form, .. }) =
            &disagreement.kind
        else {
            panic!("expected a wrong shape, got {disagreement}");
        };
        assert_eq!(*normal_form, identity);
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
        let value = Specified::<List<Binary>>::value(vec![1, 2, 3], library.store_mut());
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
                library.encode::<T>(sample.reference()),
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
    }

    #[test]
    fn the_samples_cover_the_edge_cases() {
        let mut library = Library::new();
        let values = |samples: Vec<Specified<Binary>>| -> Vec<u64> {
            samples.iter().map(|sample| *sample.reference()).collect()
        };
        let binary = values(Binary::samples(library.store_mut()));
        assert!(binary.contains(&0) && binary.contains(&1));
        assert!(binary.iter().any(|number| number.is_power_of_two() && *number > 2));
        assert!(binary.iter().any(|number| (number + 1).is_power_of_two() && *number > 1));
        let church: Vec<u64> =
            Church::samples(library.store_mut()).iter().map(|sample| *sample.reference()).collect();
        assert!(church.contains(&0) && church.contains(&1));
        let comparisons: Vec<Ordering> = Comparison::samples(library.store_mut())
            .iter()
            .map(|sample| *sample.reference())
            .collect();
        assert_eq!(comparisons, [Ordering::Less, Ordering::Equal, Ordering::Greater]);
        let lists: Vec<Vec<u64>> = <List<Church>>::samples(library.store_mut())
            .iter()
            .map(|sample| sample.reference().clone())
            .collect();
        assert!(lists.contains(&vec![]));
        assert!(lists.iter().any(|list| list.len() == 1));
        assert!(lists.iter().any(|list| list.len() > 5));
    }

    #[test]
    fn the_components_of_a_sample_pair_differ_where_the_types_agree() {
        let mut library = Library::new();
        let pairs = <Pair<Church, Church>>::samples(library.store_mut());
        assert!(pairs.iter().any(|pair| pair.reference().0 != pair.reference().1));
    }

    #[test]
    fn the_samples_of_a_function_type_are_constant_functions() {
        let mut library = Library::new();
        let functions = <Function<Boolean, Church>>::samples(library.store_mut());
        assert_eq!(functions.len(), 2);
        let results = Church::samples(library.store_mut());
        for (function, result) in functions.iter().zip(&results) {
            for argument in [false, true] {
                assert_eq!((function.reference())(argument), *result.reference());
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
