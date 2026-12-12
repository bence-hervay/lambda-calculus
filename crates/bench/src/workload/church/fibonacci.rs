//! The Fibonacci function on Church numerals, by naive double recursion.

use lambda_reduce::Fuel;

use crate::workload::terms::{Builder, Definition, church_numeral};
use crate::workload::{Engine, Expectation, Family, Problem, Size, Workload, WorkloadError};

/// `fib n` is the `n`-th Fibonacci number, counting from `fib zero = zero`.
pub const DEFINITIONS: &[Definition] = &[(
    "fib",
    "Y (λr n. iszero n zero (iszero (pred n) one (add (r (pred n)) (r (pred (pred n))))))",
)];

/// The largest argument whose Fibonacci number fits 64 bits.
pub const MAXIMUM: Size = Size::new(93);

/// The `number`-th Fibonacci number, if it fits 64 bits.
#[must_use]
pub fn fibonacci(number: u64) -> Option<u64> {
    let (mut current, mut next) = (0_u64, Some(1_u64));
    for _ in 0..number {
        let following = next?;
        next = following.checked_add(current);
        current = following;
    }
    Some(current)
}

/// `fib n` for the Church numeral of `size`.
///
/// # Errors
///
/// Fails if `size` is past [`MAXIMUM`].
pub fn problems(size: Size) -> Result<Vec<Problem>, WorkloadError> {
    let expected =
        fibonacci(size.get()).ok_or(WorkloadError::SizeTooLarge { size, maximum: MAXIMUM })?;
    let mut builder = Builder::new()?;
    builder.define(DEFINITIONS)?;
    let source = format!("fib ({})", church_numeral(size.get()));
    Ok(vec![builder.problem(&source, Fuel::UNLIMITED, Expectation::ChurchNumeral(expected))?])
}

/// The function on the machine.
#[must_use]
pub fn workload() -> Workload {
    Workload {
        name: "church/fibonacci".to_owned(),
        family: Family::Church,
        engine: Engine::Machine,
        summary: "fib n on Church numerals by double recursion through a fixed-point combinator"
            .to_owned(),
        size_unit: "the argument",
        size: Size::new(18),
        quick_size: Size::new(6),
        build: Box::new(problems),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_reference_function_counts_from_zero() {
        let first: Vec<u64> = (0..10).map(|number| fibonacci(number).unwrap()).collect();
        assert_eq!(first, [0, 1, 1, 2, 3, 5, 8, 13, 21, 34]);
        assert_eq!(fibonacci(18), Some(2_584));
        assert_eq!(fibonacci(MAXIMUM.get()), Some(12_200_160_415_121_876_738));
        assert_eq!(fibonacci(MAXIMUM.get() + 1), None);
        assert_eq!(fibonacci(u64::MAX), None);
    }

    #[test]
    fn a_size_whose_result_does_not_fit_is_refused() {
        assert!(problems(MAXIMUM).is_ok());
        let size = Size::new(MAXIMUM.get() + 1);
        assert_eq!(
            problems(size).unwrap_err(),
            WorkloadError::SizeTooLarge { size, maximum: MAXIMUM }
        );
    }
}
