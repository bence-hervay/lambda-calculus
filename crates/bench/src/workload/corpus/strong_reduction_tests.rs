//! Marvin Borner's *strong-reduction-tests*, read through
//! [`lambda_corpus::external::strong_reduction_tests`].

use lambda_corpus::Expectation as CaseExpectation;
use lambda_corpus::external::strong_reduction_tests::{CASE_COUNT, cases};
use lambda_reduce::Fuel;
use lambda_term::TermStore;

use crate::workload::terms::transplant;
use crate::workload::{
    Engine, Expectation, Family, Problem, Reference, Size, Workload, WorkloadError,
};

/// More fuel than the machine needs for any case of the suite: the longest
/// takes about 120,000 beta-steps.
pub const FUEL: Fuel = Fuel::steps(1_000_000);

/// The first `size` cases of the suite, one problem each, in the order of
/// its file.
///
/// Each term gets a store of its own and each expected normal form another,
/// so no run finds its result waiting for it.
///
/// # Errors
///
/// Fails if `size` is more than the number of cases, or if the suite as
/// vendored cannot be read, which the tests of `lambda-corpus` rule out.
pub fn problems(size: Size) -> Result<Vec<Problem>, WorkloadError> {
    let maximum = Size::new(CASE_COUNT as u64);
    let count = usize::try_from(size.get())
        .ok()
        .filter(|&count| count <= CASE_COUNT)
        .ok_or(WorkloadError::SizeTooLarge { size, maximum })?;
    let mut problems = Vec::with_capacity(count);
    for case in cases().take(count) {
        let case = case?;
        let mut both = TermStore::new();
        let decoded = case.decode(&mut both)?;
        let mut store = TermStore::new();
        let term = transplant(&both, decoded.term, &mut store);
        let expectation = match decoded.expectation {
            CaseExpectation::NormalForm(normal_form) => {
                let mut reference = TermStore::new();
                let term = transplant(&both, normal_form, &mut reference);
                Expectation::NormalForm(Reference { store: reference, term })
            }
            CaseExpectation::Diverges => {
                unreachable!("every case of the suite is a pair of terms")
            }
        };
        problems.push(Problem {
            name: case.name().to_owned(),
            store,
            term,
            fuel: FUEL,
            expectation,
        });
    }
    Ok(problems)
}

/// The suite on the machine.
#[must_use]
pub fn workload() -> Workload {
    Workload {
        name: "corpus/strong-reduction-tests".to_owned(),
        family: Family::Corpus,
        engine: Engine::Machine,
        summary: "the first n of 1,197 third-party terms, each checked against its normal form"
            .to_owned(),
        size_unit: "cases",
        size: Size::new(CASE_COUNT as u64),
        quick_size: Size::new(40),
        build: Box::new(problems),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_size_past_the_suite_is_refused() {
        let maximum = Size::new(CASE_COUNT as u64);
        let size = Size::new(CASE_COUNT as u64 + 1);
        assert_eq!(problems(size).unwrap_err(), WorkloadError::SizeTooLarge { size, maximum });
    }

    #[test]
    fn each_case_is_a_problem_of_its_own_named_after_its_line() {
        let problems = problems(Size::new(3)).unwrap();
        let names: Vec<&str> = problems.iter().map(|problem| problem.name.as_str()).collect();
        assert_eq!(
            names,
            ["strong-reduction-tests:1", "strong-reduction-tests:2", "strong-reduction-tests:3"]
        );
        for problem in &problems {
            let Expectation::NormalForm(reference) = &problem.expectation else {
                panic!("a case is checked against its normal form");
            };
            assert!(reference.store.is_normal(reference.term));
            assert_eq!(problem.fuel, FUEL);
        }
    }
}
