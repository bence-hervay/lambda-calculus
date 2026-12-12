//! What the machine's read-back costs, and that it counts it.
//!
//! The machine counts an instruction for every step of evaluation, and its
//! fuel counts beta-steps. Reading a normal form back is neither, and it
//! once went uncounted: the faithfulness campaign's pieces of the corpus
//! found a term on which a run of a thousand beta-steps counts under six
//! thousand instructions and adds over a quarter of a million nodes to the
//! store, in twenty seconds to over a minute on the build machine, and as
//! long again for every rerun with the nodes already in the store. Twice
//! swapping the halves of a pair built from four small terms is enough
//! ([`SWAPPED_TWICE`]); swapping once finishes in microseconds.
//!
//! Almost all of that time went into moving normal forms the machine had
//! read back to the depths they were wanted at again, each time over the
//! whole of the normal form. The machine now remembers, for the length of a
//! run, what every subterm became under every number of binders and by
//! every amount, so that a move it has made costs nothing the next time;
//! and it counts every step of reading back, each node it moves included,
//! in [`read_back_steps`](lambda_reduce::MachineMetrics::read_back_steps),
//! which a [`ReadBackLimit`] bounds.

use lambda_reduce::{Fuel, Machine, MachineMetrics, MachineOptions, Outcome, ReadBackLimit};
use lambda_syntax::named;
use lambda_term::{TermId, TermStore};

/// The pair-swapping piece of the corpus applied twice to four terms of
/// one shape, which it treats as pairs.
const SWAPPED_TWICE: &str = "(λb. (λc d e. e c d) ((λc. c (λd e. e)) b) ((λc. c (λd e. d)) b)) \
     ((λb. (λc d e. e c d) ((λc. c (λd e. e)) b) ((λc. c (λd e. d)) b)) \
     (λa b c. b (c (c (c (c (b (b (c a))))))))) \
     (λa b c. c (b (c (c (c (b (b (c a)))))))) \
     (λa b c. b (b (c (c (c (b (b (c a)))))))) \
     (λa b c. c (c (b (c (c (b (b (c a))))))))";

/// The fuel of a run of [`SWAPPED_TWICE`]: enough for the read-back to
/// dwarf the evaluation.
const FUEL: u64 = 800;

/// The most steps of reading back a run of [`SWAPPED_TWICE`] may take for
/// every node it adds to the store. A step builds a node or finds one the
/// store has, so every run takes at least one for each node it adds; this
/// run takes about thirteen. Moving each normal form afresh every time it
/// was reused visited over a hundred million nodes in this run, hundreds
/// for each node added.
const STEPS_PER_NODE_ADDED: u64 = 16;

/// What a run of a fresh machine on `term` in `store` counted, and how
/// many nodes it added to the store.
fn run(
    store: &mut TermStore,
    term: TermId,
    read_back: ReadBackLimit,
) -> (Outcome, MachineMetrics, u64) {
    let mut machine =
        Machine::new(store, term, MachineOptions::default()).expect("the machine takes the term");
    let before = store.len();
    let outcome = machine.run(store, Fuel::steps(FUEL), read_back).expect("the run succeeds");
    (outcome, *machine.metrics(), (store.len() - before) as u64)
}

#[test]
fn a_run_counts_every_step_of_its_reading_back_and_a_rerun_counts_the_same() {
    let mut store = TermStore::new();
    let term = named::parse(SWAPPED_TWICE, &mut store).expect("the term parses");
    let (outcome, metrics, added) = run(&mut store, term, ReadBackLimit::UNLIMITED);
    assert_eq!(outcome, Outcome::OutOfFuel(()));
    assert!(added <= metrics.read_back_steps, "{metrics:?} added {added} nodes");
    assert!(
        metrics.read_back_steps <= STEPS_PER_NODE_ADDED * added,
        "a run of {} beta-steps takes {} steps of reading back and adds {added} nodes",
        metrics.beta_steps,
        metrics.read_back_steps
    );
    // A rerun does the same work, finds every node it builds in the store
    // and counts what it did.
    let (again, rerun, nothing) = run(&mut store, term, ReadBackLimit::UNLIMITED);
    assert_eq!((again, rerun, nothing), (outcome, metrics, 0));
}

#[test]
fn a_limit_on_reading_back_stops_the_run_and_bounds_what_it_adds() {
    let mut store = TermStore::new();
    let term = named::parse(SWAPPED_TWICE, &mut store).expect("the term parses");
    let limit = 100_000;
    let (outcome, metrics, added) = run(&mut store, term, ReadBackLimit::steps(limit));
    assert_eq!(outcome, Outcome::OutOfReadBack(()));
    assert!(metrics.read_back_steps <= limit, "{metrics:?}");
    assert!(added <= metrics.read_back_steps, "{metrics:?} added {added} nodes");
}
