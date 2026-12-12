//! The loop of [`loops::flip`](crate::workload::loops::flip) beside a table
//! of constants it does not touch until it is done.

use lambda_library::Natural;
use lambda_library::typed::{Binary, List, Typed};
use lambda_reduce::Fuel;

use crate::workload::loops::flip;
use crate::workload::terms::{Builder, church_numeral};
use crate::workload::{Engine, Expectation, Family, Problem, Size, Workload, WorkloadError};

/// How often the boolean is negated, whatever the size of the table: an
/// even number, so that the loop ends on `true`.
pub const ITERATIONS: u64 = 1_000_000;

/// The largest table that is built. An entry adds up to twelve nodes to
/// the store, so a table of this size is a term of up to fifty million
/// nodes: the limit keeps a mistyped size from exhausting the memory.
pub const MAXIMUM: Size = Size::new(1 << 22);

/// `(λtable. loop (head table) zero) table`, where `loop` negates `true`
/// [`ITERATIONS`] times and `table` is the list of the binary numerals from
/// one to `n`: the loop runs with the table in scope, and its result then
/// picks the first entry, the numeral one.
///
/// Every entry and every tail of the list is a closed normal form, so the
/// program has about two closed constants and nine instructions per entry,
/// none of which the loop has any use for.
///
/// # Errors
///
/// Fails if the table would have more than [`MAXIMUM`] entries.
pub fn problems(size: Size) -> Result<Vec<Problem>, WorkloadError> {
    if size > MAXIMUM {
        return Err(WorkloadError::SizeTooLarge { size, maximum: MAXIMUM });
    }
    let mut builder = Builder::new()?;
    builder.define(flip::DEFINITIONS)?;
    let entries: Vec<Natural> = (1..=size.get()).map(Natural::from).collect();
    builder.define_term("table", |store| Typed::<List<Binary>>::encode(&entries, store).term());
    builder
        .define_term("zero_bits", |store| Typed::<Binary>::encode(&Natural::zero(), store).term());
    let source = format!(
        "(λt. ({}) flip (λs. s) true (t zero_bits (λhead tail. head)) zero_bits) table",
        church_numeral(ITERATIONS)
    );
    // The head of an empty table is the default, zero.
    let expectation = Expectation::BinaryNumeral(size.get().min(1));
    Ok(vec![builder.problem(&source, Fuel::UNLIMITED, expectation)?])
}

/// The loop beside the table, on the machine.
#[must_use]
pub fn workload() -> Workload {
    Workload {
        name: "program/loop-beside-a-table".to_owned(),
        family: Family::Program,
        engine: Engine::Machine,
        summary: "the million negations of loop/flip in a program that also holds a list of n \
                  distinct constants"
            .to_owned(),
        size_unit: "table entries",
        size: Size::new(200_000),
        quick_size: Size::new(8),
        build: Box::new(problems),
    }
}

#[cfg(test)]
mod tests {
    use lambda_term::analysis::measure;

    use super::*;

    #[test]
    fn the_program_grows_with_the_table_and_the_reduction_does_not() {
        let nodes = |entries: u64| {
            let problems = problems(Size::new(entries)).unwrap();
            let [problem] = problems.as_slice() else {
                panic!("one problem");
            };
            measure(&problem.store, problem.term).distinct_nodes
        };
        let (small, large) = (nodes(100), nodes(1_100));
        let per_entry = (large - small) / 1_000;
        assert!((6..=12).contains(&per_entry), "{per_entry} nodes per entry");
    }

    #[test]
    fn the_result_is_the_first_entry_or_zero_without_one() {
        for (entries, first) in [(0, 0), (1, 1), (5, 1)] {
            let problems = problems(Size::new(entries)).unwrap();
            assert!(matches!(problems[0].expectation, Expectation::BinaryNumeral(n) if n == first));
        }
    }

    #[test]
    fn a_table_past_the_maximum_is_refused() {
        let size = Size::new(MAXIMUM.get() + 1);
        assert_eq!(
            problems(size).map(|problems| problems.len()),
            Err(WorkloadError::SizeTooLarge { size, maximum: MAXIMUM })
        );
    }
}
