//! Transformers from the component library, each run as one term.
//!
//! The models are those of the library's model family,
//! [`lambda_library::components::model`]: the demonstrations whose weights
//! are written by hand, the period model generating one token after
//! another, and a model with dense random weights. Every term is a forward
//! pass, or a run of generation, applied to its weights and its tokens, and
//! the library computes the same natively beside it: what the native pass
//! gives is the result a run must arrive at.
//!
//! What a pass costs belongs to the library's definitions and moves when
//! they change. The library pins it in its laws and its tables; nothing
//! here does.

mod demonstration;
mod dense;
mod generation;

use lambda_library::components::model::transformer::Demonstration;
use lambda_library::{Natural, ReferenceOverflow};
use lambda_reduce::Fuel;
use lambda_term::{TermId, TermStore};

use super::terms::transplant;
use super::{Expectation, Problem, Workload};

/// The workloads of the family.
#[must_use]
pub fn workloads() -> Vec<Workload> {
    vec![
        demonstration::workload(Demonstration::Reversal),
        demonstration::workload(Demonstration::Indirection),
        generation::workload(),
        dense::workload(),
    ]
}

/// The problem of reducing `term`, built in `source`, to the tokens of
/// `reference`: the term alone, in a store of its own.
///
/// # Panics
///
/// Panics if the native pass could not hold its result, which the models
/// here are built never to reach.
fn problem(
    name: String,
    source: &TermStore,
    term: TermId,
    reference: Result<&[Natural], ReferenceOverflow>,
) -> Problem {
    let tokens = reference.expect("the native pass holds the tokens it chooses");
    let tokens = tokens
        .iter()
        .map(|token| u64::try_from(token).expect("a token is below the number of tokens"))
        .collect();
    let mut store = TermStore::new();
    let term = transplant(source, term, &mut store);
    Problem {
        name,
        store,
        term,
        fuel: Fuel::UNLIMITED,
        expectation: Expectation::BinaryNumerals(tokens),
    }
}

/// The tokens written out, for the name of a problem.
fn spelled(tokens: &[Natural]) -> String {
    tokens.iter().map(ToString::to_string).collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    use lambda_reduce::ReadBackLimit;
    use lambda_reduce::machine::normalize;

    use super::*;

    #[test]
    fn every_model_runs_to_what_its_native_pass_gives_at_its_quick_size() {
        for workload in workloads() {
            let problems = (workload.build)(workload.quick_size).unwrap();
            for problem in problems {
                let mut store = problem.store.clone();
                let reduction =
                    normalize(&mut store, problem.term, problem.fuel, ReadBackLimit::DEFAULT)
                        .unwrap();
                let result = reduction.finished().expect("unlimited fuel");
                assert_eq!(
                    problem.expectation.check(&mut store, result),
                    Ok(()),
                    "{}",
                    problem.name
                );
            }
        }
    }

    #[test]
    fn a_wrong_token_is_a_mismatch() {
        let workload = dense::workload();
        let [problem] = <[Problem; 1]>::try_from((workload.build)(workload.quick_size).unwrap())
            .unwrap_or_else(|_| panic!("one problem"));
        let Expectation::BinaryNumerals(mut tokens) = problem.expectation.clone() else {
            panic!("a model chooses tokens");
        };
        tokens[0] += 1;
        let mut store = problem.store.clone();
        let result = normalize(&mut store, problem.term, problem.fuel, ReadBackLimit::DEFAULT)
            .unwrap()
            .finished()
            .unwrap();
        assert!(Expectation::BinaryNumerals(tokens).check(&mut store, result).is_err());
    }
}
