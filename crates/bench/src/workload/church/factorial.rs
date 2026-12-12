//! The factorial function on Church numerals.

use lambda_reduce::Fuel;

use crate::workload::terms::{Builder, Definition, church_numeral};
use crate::workload::{Engine, Expectation, Family, Problem, Size, Workload, WorkloadError};

/// `fact n` is the product of the numbers from one to `n`.
pub const DEFINITIONS: &[Definition] = &[("fact", "Y (λr n. iszero n one (mul n (r (pred n))))")];

/// The largest argument whose factorial fits 64 bits.
pub const MAXIMUM: Size = Size::new(20);

/// The factorial of `number`, if it fits 64 bits.
#[must_use]
pub fn factorial(number: u64) -> Option<u64> {
    (1..=number).try_fold(1_u64, u64::checked_mul)
}

/// `fact n` for the Church numeral of `size`.
///
/// # Errors
///
/// Fails if `size` is past [`MAXIMUM`].
pub fn problems(size: Size) -> Result<Vec<Problem>, WorkloadError> {
    let expected =
        factorial(size.get()).ok_or(WorkloadError::SizeTooLarge { size, maximum: MAXIMUM })?;
    let mut builder = Builder::new()?;
    builder.define(DEFINITIONS)?;
    let source = format!("fact ({})", church_numeral(size.get()));
    Ok(vec![builder.problem(&source, Fuel::UNLIMITED, Expectation::ChurchNumeral(expected))?])
}

/// The function on the machine.
#[must_use]
pub fn workload() -> Workload {
    Workload {
        name: "church/factorial".to_owned(),
        family: Family::Church,
        engine: Engine::Machine,
        summary: "fact n on Church numerals: products of numerals, read back as one long numeral"
            .to_owned(),
        size_unit: "the argument",
        size: Size::new(8),
        quick_size: Size::new(4),
        build: Box::new(problems),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_reference_function_multiplies_up_to_its_argument() {
        assert_eq!(factorial(0), Some(1));
        assert_eq!(factorial(1), Some(1));
        assert_eq!(factorial(8), Some(40_320));
        assert_eq!(factorial(MAXIMUM.get()), Some(2_432_902_008_176_640_000));
        assert_eq!(factorial(MAXIMUM.get() + 1), None);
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
