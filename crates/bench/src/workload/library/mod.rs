//! Arithmetic assembled from the component library, on Church and on
//! binary numerals.
//!
//! The terms are those of [`lambda_library::cost`]: one [`Operation`] of the
//! standard components applied to a number `n` written in one kind of
//! [`Numerals`]. That module counts what each costs in beta-steps and
//! instructions, and has the table; here the same terms are timed, the two
//! kinds of numeral next to each other at the same `n`.
//!
//! Most of these runs are short, a few hundred beta-steps, so their times
//! include a visible share of what every run pays once: compiling the term
//! and reading the result back.

use std::cmp::Ordering;

use lambda_library::StandardLibrary;
use lambda_library::cost::{DEFAULT_FUEL, Numerals, Operation};
use lambda_term::TermStore;

use super::church::factorial::factorial;
use super::terms::transplant;
use super::{Engine, Expectation, Family, Problem, Size, Workload, WorkloadError};

/// The numbers an operation is measured at.
struct Sizes {
    size: u64,
    quick_size: u64,
}

/// The sizes an operation is measured at, or `None` for an operation that
/// would only repeat another: the predecessor mirrors the successor, and
/// equality costs what comparison costs.
///
/// The sizes are numbers the library's cost table also has, large enough
/// for the Church numerals to show what they cost and small enough for
/// them to finish.
const fn sizes(operation: Operation) -> Option<Sizes> {
    match operation {
        Operation::Successor | Operation::Add => Some(Sizes { size: 4_095, quick_size: 15 }),
        Operation::Multiply | Operation::Compare | Operation::DotProduct => {
            Some(Sizes { size: 255, quick_size: 15 })
        }
        Operation::Factorial => Some(Sizes { size: 7, quick_size: 3 }),
        Operation::Predecessor | Operation::Equal => None,
    }
}

/// What `operation` gives on `number`, if the result fits 64 bits.
fn result(operation: Operation, numerals: Numerals, number: u64) -> Option<Expectation> {
    let numeral = |value: u64| match numerals {
        Numerals::Church => Expectation::ChurchNumeral(value),
        Numerals::Binary => Expectation::BinaryNumeral(value),
    };
    Some(match operation {
        Operation::Successor => numeral(number.checked_add(1)?),
        Operation::Predecessor => numeral(number.saturating_sub(1)),
        Operation::Add => numeral(number.checked_add(number)?),
        Operation::Multiply => numeral(number.checked_mul(number)?),
        Operation::Compare => Expectation::Comparison(Ordering::Equal),
        Operation::Equal => Expectation::Boolean(true),
        Operation::Factorial => numeral(factorial(number)?),
        Operation::DotProduct => {
            let length = Operation::VECTOR_LENGTH as u64;
            numeral(number.checked_mul(number)?.checked_mul(length)?)
        }
    })
}

/// The largest number whose result fits 64 bits.
fn maximum(operation: Operation, numerals: Numerals) -> Size {
    // The results grow with the number, so the last one that fits is found
    // by bisection.
    let (mut fits, mut too_large) = (0_u64, u64::MAX);
    if result(operation, numerals, too_large).is_some() {
        return Size::new(too_large);
    }
    while too_large - fits > 1 {
        let middle = fits + (too_large - fits) / 2;
        if result(operation, numerals, middle).is_some() {
            fits = middle;
        } else {
            too_large = middle;
        }
    }
    Size::new(fits)
}

/// The term of `operation` on the number `size` in the given numerals, as
/// [`Operation::term`] builds it from the standard library.
///
/// # Errors
///
/// Fails if the result does not fit 64 bits, which is as far as the
/// library's decoders read a number.
///
/// # Panics
///
/// Panics where [`StandardLibrary::new`] does: if a definition file built into
/// the library is broken.
pub fn problems(
    operation: Operation,
    numerals: Numerals,
    size: Size,
) -> Result<Vec<Problem>, WorkloadError> {
    let expectation = result(operation, numerals, size.get()).ok_or_else(|| {
        WorkloadError::SizeTooLarge { size, maximum: maximum(operation, numerals) }
    })?;
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let term = operation.term(numerals, size.get(), &mut library, &components);
    // The library's store holds every component; the run gets the term only.
    let mut store = TermStore::new();
    let term = transplant(library.store(), term, &mut store);
    let name = format!("{operation} of {size} on {numerals} numerals");
    Ok(vec![Problem { name, store, term, fuel: DEFAULT_FUEL, expectation }])
}

/// The workloads of the family: each measured operation on Church numerals
/// and, next to it, on binary numerals.
#[must_use]
pub fn workloads() -> Vec<Workload> {
    let mut workloads = Vec::new();
    for operation in Operation::ALL {
        let Some(Sizes { size, quick_size }) = sizes(operation) else {
            continue;
        };
        for numerals in Numerals::ALL {
            workloads.push(Workload {
                name: format!("library/{operation}/{numerals}"),
                family: Family::Library,
                engine: Engine::Machine,
                summary: format!(
                    "{} on {} numerals, from the component library",
                    operation.formula(),
                    match numerals {
                        Numerals::Church => "Church",
                        Numerals::Binary => "binary",
                    }
                ),
                size_unit: "the number n",
                size: Size::new(size),
                quick_size: Size::new(quick_size),
                build: Box::new(move |size| problems(operation, numerals, size)),
            });
        }
    }
    workloads
}

#[cfg(test)]
mod tests {
    use lambda_reduce::ReadBackLimit;
    use lambda_reduce::machine::normalize;

    use super::*;

    #[test]
    fn every_operation_gives_the_stated_result_in_both_numerals() {
        // Including the two that are not measured.
        for operation in Operation::ALL {
            for numerals in Numerals::ALL {
                for number in [0, 1, 2, 5] {
                    let problems = problems(operation, numerals, Size::new(number)).unwrap();
                    let [problem] = problems.as_slice() else {
                        panic!("one term per operation");
                    };
                    let mut store = problem.store.clone();
                    let reduction =
                        normalize(&mut store, problem.term, problem.fuel, ReadBackLimit::DEFAULT)
                            .unwrap();
                    let result = reduction.finished();
                    assert!(result.is_some(), "{}", problem.name);
                    let checked = problem.expectation.check(&mut store, result.unwrap());
                    assert_eq!(checked, Ok(()), "{}", problem.name);
                }
            }
        }
    }

    #[test]
    fn the_two_numerals_of_an_operation_are_measured_at_the_same_number() {
        let workloads = workloads();
        assert_eq!(workloads.len(), 12);
        for pair in workloads.chunks(2) {
            let [church, binary] = pair else {
                panic!("the workloads come in pairs");
            };
            assert_eq!(
                church.name.strip_suffix("/church"),
                binary.name.strip_suffix("/binary"),
                "{} and {}",
                church.name,
                binary.name
            );
            assert!(church.name.ends_with("/church"), "{}", church.name);
            assert_eq!(church.size, binary.size);
            assert_eq!(church.quick_size, binary.quick_size);
        }
    }

    #[test]
    fn a_number_whose_result_does_not_fit_is_refused_with_the_largest_that_does() {
        let cases = [
            (Operation::Successor, u64::MAX - 1),
            (Operation::Add, u64::MAX / 2),
            (Operation::Multiply, u64::from(u32::MAX)),
            (Operation::Factorial, 20),
            (Operation::DotProduct, (1 << 31) - 1),
        ];
        for (operation, last) in cases {
            for numerals in Numerals::ALL {
                assert_eq!(maximum(operation, numerals), Size::new(last), "{operation}");
                assert!(result(operation, numerals, last).is_some(), "{operation}");
                let size = Size::new(last + 1);
                let refused = result(operation, numerals, size.get()).is_none();
                assert!(refused, "{operation} of {size}");
            }
        }
        let size = Size::new(21);
        assert_eq!(
            problems(Operation::Factorial, Numerals::Binary, size).unwrap_err(),
            WorkloadError::SizeTooLarge { size, maximum: Size::new(20) }
        );
        // These always fit.
        for operation in [Operation::Predecessor, Operation::Compare, Operation::Equal] {
            assert_eq!(maximum(operation, Numerals::Binary), Size::new(u64::MAX), "{operation}");
        }
    }
}
