//! The workloads: what they compute and what they are called.

use std::cmp::Ordering;

use lambda_term::option::UnknownName;

use super::*;
use crate::StandardLibrary;
use crate::encoding::Encoding;
use crate::number::Natural;
use crate::typed::number::Binary;
use crate::typed::{Boolean, Church, Comparison};

/// Reduces a workload and decodes its result as a `T`.
fn result<T: Encoding>(
    bench: &mut Bench,
    operation: Operation,
    numerals: Numerals,
    number: u64,
) -> T::Value {
    let term = operation.term(numerals, number, &mut bench.library, &bench.components);
    assert!(bench.library.store().is_closed(term));
    let normalized = bench.library.normalize(term, Fuel::steps(1_000_000)).unwrap();
    T::decode(bench.library.store(), normalized.term)
        .unwrap_or_else(|error| panic!("{operation} on {numerals} {number}: {error}"))
}

#[test]
fn every_workload_computes_what_its_formula_says() {
    let mut bench = Bench::new();
    for number in [0_u64, 1, 2, 5] {
        let factorial: u64 = (1..=number).product();
        for (operation, expected) in [
            (Operation::Successor, number + 1),
            (Operation::Predecessor, number.saturating_sub(1)),
            (Operation::Add, number + number),
            (Operation::Multiply, number * number),
            (Operation::Factorial, factorial),
            (Operation::DotProduct, 4 * number * number),
        ] {
            let church = result::<Church>(&mut bench, operation, Numerals::Church, number);
            let binary = result::<Binary>(&mut bench, operation, Numerals::Binary, number);
            assert_eq!(church, expected, "{operation} at {number}");
            assert_eq!(binary, Natural::from(expected), "{operation} at {number}");
        }
        for numerals in Numerals::ALL {
            let comparison = result::<Comparison>(&mut bench, Operation::Compare, numerals, number);
            assert_eq!(comparison, Ordering::Equal);
            assert!(result::<Boolean>(&mut bench, Operation::Equal, numerals, number));
        }
    }
}

#[test]
fn a_binary_workload_may_leave_64_bits() {
    let mut bench = Bench::new();
    let square = result::<Binary>(&mut bench, Operation::Multiply, Numerals::Binary, u64::MAX);
    assert_eq!(square, Natural::from_u128(u128::from(u64::MAX) * u128::from(u64::MAX)));
    let factorial = result::<Binary>(&mut bench, Operation::Factorial, Numerals::Binary, 25);
    assert_eq!(factorial.to_string(), "15511210043330985984000000");
}

#[test]
#[should_panic(expected = "the components were loaded into another library")]
fn a_workload_is_not_built_with_the_components_of_another_library() {
    let bench = Bench::new();
    let StandardLibrary { library: mut other, .. } = StandardLibrary::new();
    let _ = Operation::Add.term(Numerals::Binary, 1, &mut other, &bench.components);
}

#[test]
fn every_operation_has_its_own_formula() {
    let formulas: std::collections::HashSet<&str> =
        Operation::ALL.iter().map(|operation| operation.formula()).collect();
    assert_eq!(formulas.len(), Operation::ALL.len());
    assert_eq!(Operation::Multiply.formula(), "n × n");
    assert_eq!(Operation::DotProduct.formula().matches('n').count(), 2 * Operation::VECTOR_LENGTH);
    assert_eq!(Numerals::ALL.map(Numerals::name), ["church", "binary"]);
    assert_eq!(Numerals::Binary.to_string(), "binary");
}

#[test]
fn operations_and_numerals_are_read_back_from_their_names() {
    for operation in Operation::ALL {
        assert_eq!(operation.to_string(), operation.name());
        assert_eq!(operation.name().parse(), Ok(operation));
    }
    for numerals in Numerals::ALL {
        assert_eq!(numerals.to_string().parse(), Ok(numerals));
    }
    assert_eq!("dot-product".parse(), Ok(Operation::DotProduct));
}

#[test]
fn an_unknown_name_is_reported_with_the_names_that_exist() {
    let error = "ternary".parse::<Numerals>().unwrap_err();
    assert_eq!(
        error,
        UnknownName {
            kind: "kind of numeral",
            given: "ternary".into(),
            expected: &["church", "binary"],
        }
    );
    assert_eq!(error.to_string(), "unknown kind of numeral \"ternary\": expected church or binary");
    let error = "Add".parse::<Operation>().unwrap_err();
    assert_eq!((error.kind, error.given.as_str(), error.expected.len()), ("operation", "Add", 8));
    // The formula is for reading, not for parsing.
    assert!("n + 1".parse::<Operation>().is_err());
}
