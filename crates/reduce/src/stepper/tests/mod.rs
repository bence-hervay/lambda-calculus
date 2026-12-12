//! Tests of the stepper as a whole, one file for each thing asked of it.
//!
//! | module         | what it checks                                            |
//! |----------------|-----------------------------------------------------------|
//! | [`steps`]      | what a single step reports                                |
//! | [`strategies`] | which redex each strategy takes and where it stops        |
//! | [`runs`]       | fuel, observers, and one stepper for many terms           |
//! | [`cost`]       | that a run pays for the way between redexes, counted      |

mod cost;
mod runs;
mod steps;
mod strategies;

use lambda_syntax::named;
use lambda_term::{TermId, TermStore};

use super::{Step, Stepper, StepperMetrics, Strategy};
use crate::fuel::Fuel;
use crate::reduction::{Reducer, Reduction};

const IDENTITY: &str = "(λi. i)";
const OMEGA: &str = "((λw. w w) (λw. w w))";

/// Parses a term that may use the free variables `a` and `b`, and after them
/// the names in `binders`: the context of a subterm under binders of those
/// names.
fn parse_under(store: &mut TermStore, source: &str, binders: &[&str]) -> TermId {
    let free_variables: Vec<&str> = ["a", "b"].into_iter().chain(binders.iter().copied()).collect();
    let options = named::ParseOptions { free_variables: &free_variables, ..Default::default() };
    named::parse_with(source, store, &options).unwrap_or_else(|error| {
        panic!("test term does not parse:\n{}", error.render(source));
    })
}

fn parse(store: &mut TermStore, source: &str) -> TermId {
    parse_under(store, source, &[])
}

fn print(store: &TermStore, term: TermId) -> String {
    let options = named::PrintOptions { free_variables: &["a", "b"], ..Default::default() };
    named::print_with(store, term, &options)
}

/// Reduces `source` and returns the run together with its result as text.
fn reduce(
    source: &str,
    strategy: Strategy,
    fuel: u64,
) -> (Reduction<StepperMetrics, TermId>, String) {
    let mut store = TermStore::new();
    let term = parse(&mut store, source);
    let reduction = Stepper::new(strategy).reduce(&mut store, term, Fuel::steps(fuel)).unwrap();
    (reduction, print(&store, reduction.term()))
}

/// Checks that `strategy` takes `source` to `expected` in exactly `steps`
/// steps and then has nothing left to do.
#[track_caller]
fn assert_reduces(strategy: Strategy, source: &str, steps: u64, expected: &str) {
    let (reduction, result) = reduce(source, strategy, 1_000);
    assert!(reduction.is_finished(), "{strategy:?} on {source}");
    assert_eq!(result, expected, "{strategy:?} on {source}");
    assert_eq!(reduction.metrics.beta_steps, steps, "{strategy:?} on {source}");
}
