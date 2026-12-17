//! A boolean negated once per iteration, in continuation-passing style.

use lambda_reduce::Fuel;

use crate::workload::terms::{Builder, Definition, church_numeral};
use crate::workload::{Engine, Expectation, Family, Problem, Size, Workload, WorkloadError};

/// `flip k s` passes the negation of the boolean `s` on to `k`.
pub const DEFINITIONS: &[Definition] = &[("flip", "λk s. s (k false) (k true)")];

/// `n flip (λs. s) true`: `true` negated `n` times, so `true` again exactly
/// when `n` is even.
///
/// # Errors
///
/// Fails only if the terms of this module are malformed.
pub fn problems(size: Size) -> Result<Vec<Problem>, WorkloadError> {
    let mut builder = Builder::new()?;
    builder.define(DEFINITIONS)?;
    let source = format!("({}) flip (λs. s) true", church_numeral(size.get()));
    let expectation = Expectation::Boolean(size.get().is_multiple_of(2));
    Ok(vec![builder.problem(&source, Fuel::UNLIMITED, expectation)?])
}

/// The loop on the machine.
#[must_use]
pub fn workload() -> Workload {
    Workload {
        name: "loop/flip".to_owned(),
        family: Family::Loop,
        engine: Engine::Machine,
        summary: "negate a boolean once per iteration: beta-steps with almost no live memory"
            .to_owned(),
        size_unit: "iterations",
        size: Size::new(1_000_000),
        quick_size: Size::new(100),
        build: Box::new(problems),
    }
}
