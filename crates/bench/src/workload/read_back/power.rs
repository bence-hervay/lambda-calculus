//! A power of two as a Church numeral, by exponentiation.

use lambda_reduce::Fuel;

use crate::workload::terms::{Builder, church_numeral};
use crate::workload::{Engine, Expectation, Family, Problem, Size, Workload, WorkloadError};

/// The largest exponent whose power of two fits 64 bits.
pub const MAXIMUM: Size = Size::new(63);

/// `pow two e` for the Church numeral of `size`: a few dozen beta-steps
/// that share everything, and then a normal form of 2^`size` applications.
///
/// # Errors
///
/// Fails if `size` is past [`MAXIMUM`].
pub fn problems(size: Size) -> Result<Vec<Problem>, WorkloadError> {
    let expected = u32::try_from(size.get())
        .ok()
        .and_then(|exponent| 1_u64.checked_shl(exponent))
        .ok_or(WorkloadError::SizeTooLarge { size, maximum: MAXIMUM })?;
    let builder = Builder::new()?;
    let source = format!("pow two ({})", church_numeral(size.get()));
    Ok(vec![builder.problem(&source, Fuel::UNLIMITED, Expectation::ChurchNumeral(expected))?])
}

/// The power on the machine.
#[must_use]
pub fn workload() -> Workload {
    Workload {
        name: "read-back/power-of-two".to_owned(),
        family: Family::ReadBack,
        engine: Engine::Machine,
        summary: "2^n as a Church numeral: a short computation and a normal form of 2^n nodes"
            .to_owned(),
        size_unit: "the exponent",
        size: Size::new(20),
        quick_size: Size::new(6),
        build: Box::new(problems),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_size_whose_result_does_not_fit_is_refused() {
        assert!(problems(MAXIMUM).is_ok());
        let size = Size::new(MAXIMUM.get() + 1);
        assert_eq!(
            problems(size).unwrap_err(),
            WorkloadError::SizeTooLarge { size, maximum: MAXIMUM }
        );
        let size = Size::new(u64::MAX);
        assert_eq!(
            problems(size).unwrap_err(),
            WorkloadError::SizeTooLarge { size, maximum: MAXIMUM }
        );
    }
}
