//! A binary counter incremented from zero.

use lambda_reduce::Fuel;

use crate::workload::terms::{Builder, Definition, church_numeral};
use crate::workload::{Engine, Expectation, Family, Problem, Size, Workload, WorkloadError};

/// Binary numerals, lowest bit first: the end of the numeral, a zero bit
/// and a one bit below a numeral, and the successor function.
pub const DEFINITIONS: &[Definition] = &[
    ("bend", "λe z o. e"),
    ("b0", "λn e z o. z n"),
    ("b1", "λn e z o. o n"),
    ("binc", "Y (λr n. n (b1 bend) (λm. b1 m) (λm. b0 (r m)))"),
];

/// `n binc bend`: zero incremented `n` times, which is the binary numeral
/// of `n`.
///
/// # Errors
///
/// Fails only if the terms of this module are malformed.
pub fn problems(size: Size) -> Result<Vec<Problem>, WorkloadError> {
    let mut builder = Builder::new()?;
    builder.define(DEFINITIONS)?;
    let source = format!("({}) binc bend", church_numeral(size.get()));
    let expectation = Expectation::BinaryNumeral(size.get());
    Ok(vec![builder.problem(&source, Fuel::UNLIMITED, expectation)?])
}

/// The counter on the machine.
#[must_use]
pub fn workload() -> Workload {
    Workload {
        name: "binary/counter".to_owned(),
        family: Family::Binary,
        engine: Engine::Machine,
        summary: "increment a binary numeral n times from zero: carries of varying length"
            .to_owned(),
        size_unit: "increments",
        size: Size::new(1 << 17),
        quick_size: Size::new(64),
        build: Box::new(problems),
    }
}
