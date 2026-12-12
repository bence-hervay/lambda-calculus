//! The Fibonacci function on Scott numerals, by naive double recursion.

use lambda_reduce::Fuel;

use super::NUMERALS;
use crate::workload::church::fibonacci::{MAXIMUM, fibonacci};
use crate::workload::terms::{Builder, Definition, church_numeral};
use crate::workload::{Engine, Expectation, Family, Problem, Size, Workload, WorkloadError};

/// `sfib n` is the `n`-th Fibonacci number, counting from `sfib szero =
/// szero`.
pub const DEFINITIONS: &[Definition] =
    &[("sfib", "Y (λr n. n szero (λp. p (ssucc szero) (λq. sadd (r p) (r q))))")];

/// `sfib n` for the Scott numeral of `size`, which is converted from a
/// Church numeral first.
///
/// # Errors
///
/// Fails if the Fibonacci number of `size` does not fit 64 bits.
pub fn problems(size: Size) -> Result<Vec<Problem>, WorkloadError> {
    let expected =
        fibonacci(size.get()).ok_or(WorkloadError::SizeTooLarge { size, maximum: MAXIMUM })?;
    let mut builder = Builder::new()?;
    builder.define(NUMERALS)?;
    builder.define(DEFINITIONS)?;
    let source = format!("sfib (tos ({}))", church_numeral(size.get()));
    Ok(vec![builder.problem(&source, Fuel::UNLIMITED, Expectation::ScottNumeral(expected))?])
}

/// The function on the machine.
#[must_use]
pub fn workload() -> Workload {
    Workload {
        name: "scott/fibonacci".to_owned(),
        family: Family::Scott,
        engine: Engine::Machine,
        summary: "fib n on Scott numerals: case distinctions and unary addition, call by call"
            .to_owned(),
        size_unit: "the argument",
        size: Size::new(23),
        quick_size: Size::new(8),
        build: Box::new(problems),
    }
}
