//! What the machine's read-back does beyond what it counts.
//!
//! The machine counts an instruction for every step of evaluation, and its
//! fuel counts beta-steps. Reading a normal form back is neither: a
//! neutral term, an abstraction entered and every node rebuilt are
//! uncounted, and a normal form the machine has read before is moved to
//! the depth it is wanted at by a shift over the whole of it, as a graph,
//! for every time it is wanted there. Each node the read-back adds to the
//! store is work it has done, so the nodes a run adds bound from below what
//! it does without counting it.
//!
//! The faithfulness campaign's pieces of the corpus found a term on which
//! a run of a thousand beta-steps counts under six thousand instructions
//! and adds over a quarter of a million nodes to the store, in twenty
//! seconds to over a minute of read-back on the build machine, and as long
//! again for every rerun with the nodes already in the store. Twice
//! swapping the halves of a pair built from four small terms is enough
//! ([`SWAPPED_TWICE`]); swapping once finishes in microseconds. The test
//! below fails until the read-back counts what it does, or takes a limit.

use lambda_reduce::{Fuel, Machine, MachineOptions};
use lambda_syntax::named;
use lambda_term::TermStore;

/// The pair-swapping piece of the corpus applied twice to four terms of
/// one shape, which it treats as pairs.
const SWAPPED_TWICE: &str = "(λb. (λc d e. e c d) ((λc. c (λd e. e)) b) ((λc. c (λd e. d)) b)) \
     ((λb. (λc d e. e c d) ((λc. c (λd e. e)) b) ((λc. c (λd e. d)) b)) \
     (λa b c. b (c (c (c (c (b (b (c a))))))))) \
     (λa b c. c (b (c (c (c (b (b (c a)))))))) \
     (λa b c. b (b (c (c (c (b (b (c a)))))))) \
     (λa b c. c (c (b (c (c (b (b (c a))))))))";

/// The most nodes a run may add to the store for each instruction it
/// counts, which reading back what evaluation produced stays well within.
const NODES_PER_INSTRUCTION: u64 = 8;

#[test]
#[ignore = "the machine's read-back is not counted: a run of 1,000 beta-steps and 5,677 \
            instructions adds 263,516 nodes to the store"]
fn a_run_adds_to_the_store_in_proportion_to_the_instructions_it_counts() {
    let mut store = TermStore::new();
    let term = named::parse(SWAPPED_TWICE, &mut store).expect("the term parses");
    let mut machine =
        Machine::new(&store, term, MachineOptions::default()).expect("the machine takes the term");
    let before = store.len();
    machine.run(&mut store, Fuel::steps(1_000)).expect("the run succeeds");
    let added = (store.len() - before) as u64;
    let metrics = machine.metrics();
    assert!(
        added <= NODES_PER_INSTRUCTION * metrics.instructions,
        "a run of {} beta-steps and {} instructions adds {added} nodes to the store",
        metrics.beta_steps,
        metrics.instructions
    );
}
