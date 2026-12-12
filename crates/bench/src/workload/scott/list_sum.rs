//! Building, mapping over and folding a Scott-encoded list.

use lambda_reduce::Fuel;

use super::NUMERALS;
use crate::workload::terms::{Builder, Definition, church_numeral};
use crate::workload::{Engine, Expectation, Family, Problem, Size, Workload, WorkloadError};

/// Scott lists: the constructors, the list counting down from a numeral to
/// one, a map and a left fold.
pub const DEFINITIONS: &[Definition] = &[
    ("nil", "λn c. n"),
    ("cons", "λh t n c. c h t"),
    ("srange", "Y (λr n. n nil (λp. cons n (r p)))"),
    ("smap", "Y (λr f l. l nil (λh t. cons (f h) (r f t)))"),
    ("sfold", "Y (λr f a l. l a (λh t. r f (f a h) t))"),
];

/// The largest length whose sum is computed here without overflow.
pub const MAXIMUM: Size = Size::new(1 << 31);

/// The sum of the numbers from two to `length + 1`: what is left of the
/// list `length, …, 1` after adding one to each element.
#[must_use]
pub fn sum_of_successors(length: u64) -> Option<u64> {
    let last = length.checked_add(1)?;
    let up_to_last = last.checked_mul(last.checked_add(1)?)? / 2;
    Some(up_to_last - 1)
}

/// The sum, by a left fold, of the successors of the numbers from `size`
/// down to one.
///
/// # Errors
///
/// Fails if `size` is past [`MAXIMUM`].
pub fn problems(size: Size) -> Result<Vec<Problem>, WorkloadError> {
    let expected = (size <= MAXIMUM)
        .then(|| sum_of_successors(size.get()))
        .flatten()
        .ok_or(WorkloadError::SizeTooLarge { size, maximum: MAXIMUM })?;
    let mut builder = Builder::new()?;
    builder.define(NUMERALS)?;
    builder.define(DEFINITIONS)?;
    let length = church_numeral(size.get());
    let source = format!("sfold sadd szero (smap ssucc (srange (tos ({length}))))");
    Ok(vec![builder.problem(&source, Fuel::UNLIMITED, Expectation::ScottNumeral(expected))?])
}

/// The fold on the machine.
#[must_use]
pub fn workload() -> Workload {
    Workload {
        name: "scott/list-sum".to_owned(),
        family: Family::Scott,
        engine: Engine::Machine,
        summary: "sum a mapped Scott list of n numerals with a left fold and unary addition"
            .to_owned(),
        size_unit: "elements",
        size: Size::new(400),
        quick_size: Size::new(10),
        build: Box::new(problems),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_reference_sum_adds_the_successors() {
        assert_eq!(sum_of_successors(0), Some(0));
        assert_eq!(sum_of_successors(1), Some(2));
        assert_eq!(sum_of_successors(3), Some(2 + 3 + 4));
        assert_eq!(sum_of_successors(400), Some(80_600));
        assert_eq!(sum_of_successors(u64::MAX), None);
    }

    #[test]
    fn a_size_past_the_maximum_is_refused() {
        let size = Size::new(MAXIMUM.get() + 1);
        assert_eq!(
            problems(size).unwrap_err(),
            WorkloadError::SizeTooLarge { size, maximum: MAXIMUM }
        );
    }
}
