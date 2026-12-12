//! The machine at edges its own tests leave open, found by mutation
//! testing: a term whose free variables take every level the machine
//! numbers, and the count of beta-steps read through the trait every
//! engine shares.

use lambda_reduce::{BetaSteps, Fuel, Machine, MachineError, MachineOptions, ReadBackLimit};
use lambda_syntax::named;
use lambda_term::{Depth, Index, TermId, TermStore};

/// The number of binders the machine numbers, outside the term and inside.
const LEVELS: u32 = 1 << 29;

#[test]
fn free_variables_that_take_every_level_leave_none_for_a_binder() {
    let mut store = TermStore::new();
    // As if under exactly as many binders as the machine numbers.
    let far = store.var(Index::new(LEVELS));
    let term = store.abs(far);
    let mut machine = Machine::new(&store, term, MachineOptions::default())
        .expect("the free variables stay within the levels");
    let error = machine
        .run(&mut store, Fuel::steps(10), ReadBackLimit::DEFAULT)
        .expect_err("reading back the binder takes a level past the last");
    let levels = Depth::new(LEVELS);
    assert_eq!(
        error,
        MachineError::TooManyBinders { free: levels, entered: Depth::ZERO, limit: levels }
    );
    assert_eq!(
        error.to_string(),
        "the normal form is more than 0 binders deep under the 536870912 that the free \
         variables of the term refer to, and the machine numbers 536870912 binders in all"
    );
}

#[test]
fn the_machine_counts_its_beta_steps_through_the_shared_trait() {
    let mut store = TermStore::new();
    let term = parse(&mut store, "(λf x. f (f x)) (λy. y) (λz. z)");
    let mut machine =
        Machine::new(&store, term, MachineOptions::default()).expect("the machine takes it");
    machine.run(&mut store, Fuel::steps(100), ReadBackLimit::DEFAULT).expect("the run succeeds");
    let metrics = machine.metrics();
    assert_eq!(metrics.beta_steps, 4);
    assert_eq!(BetaSteps::beta_steps(metrics), metrics.beta_steps);
}

fn parse(store: &mut TermStore, source: &str) -> TermId {
    named::parse(source, store).unwrap_or_else(|error| {
        panic!("test term does not parse:\n{}", error.render(source));
    })
}
