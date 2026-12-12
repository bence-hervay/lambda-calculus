//! Findings of the faithfulness campaign for the owner of the machine: a
//! snapshot is faithful, but neither what it builds nor what it costs to
//! run on is bounded by the machine's state.
//!
//! # What a snapshot builds
//!
//! The term below is a program of the campaign's library family,
//! `loop_each_strict (force_optional (λx. x)) (λx. x) (λx. x) (λx. x)`
//! (ill-typed, and closed), written out and reduced by hand to what still
//! shows the growth. Paused every ten beta-steps under the default options,
//! the machine's heap stays at a few hundred objects and a snapshot counts
//! a few hundred decoding tasks, while the term it adds to the store
//! roughly triples with every ten steps:
//!
//! | beta-steps | heap objects | decoding effort | nodes added |
//! |-----------:|-------------:|----------------:|------------:|
//! |         50 |          109 |             342 |         196 |
//! |         80 |          204 |             427 |       5,359 |
//! |        100 |          274 |             499 |      42,945 |
//! |        120 |          334 |             531 |     507,781 |
//! |        140 |          394 |             597 |   5,504,844 |
//!
//! A program of the same family paused after 200 steps exhausted 3 GiB in
//! one allocation, and two campaign runs held 9 and 13 GB for two hours on
//! such snapshots. Nothing bounds this from outside: neither `snapshot` nor
//! `run`, whose reading back of a normal form is not counted in fuel either,
//! takes a limit on the nodes it builds, so a caller cannot stop it.
//!
//! The time a snapshot takes is not bounded by what it builds or by its
//! effort either. On the small term `λa. (λb. b b) (λb c. b b ((λd e. d)
//! (λd e f. c) (λd. (λe f. d) ((λe f g. c ((λh i j. j j) ((λh. h) (λh. h)
//! c g) g)) d d)) c)) a a a`, paused after every beta-step under the
//! default options, a snapshot counts an effort that grows by about fifty
//! for each step and adds a few thousand nodes, while the time it takes
//! grows with something like the fourth power of the steps behind it, to
//! seconds after 250 steps. A test cannot pin that without counting what
//! the machine does not count, so it is stated here and not asserted.
//!
//! The first test asserts what the documentation implies: that the term
//! "stays shared" in the store, in proportion to the state, and that the
//! effort counts the work. It fails after 90 beta-steps.
//!
//! # What a snapshot costs to run on
//!
//! The term a snapshot shows has lost the machine's sharing: what the
//! machine shared as a thunk appears once for every place that uses it,
//! and lives on only as the store's hash-consing of identical subterms.
//! The term `DEEP` below, run 74 beta-steps under the options that collect
//! most often, takes 276 instructions to get there; its snapshot is a term
//! of some 700 distinct nodes and a tree of about 2.5 × 10¹³. Resumed from
//! that term, the machine performs nearly four million instructions and
//! creates well over a million thunks before its first beta-step, and in
//! the campaign a run of it with 2,560 beta-steps of fuel exhausted the
//! memory of the build machine. Fuel counts beta-steps only, so no limit
//! a caller can pass stops it. Normal order, which works on the graph,
//! steps through the same term at microseconds a step.
//!
//! The second test asserts that resuming from a snapshot costs about what
//! the run to it cost. Both tests are ignored so that the suite stays green
//! until the owner decides what a snapshot should promise.

use lambda_reduce::{Fuel, Machine, MachineOptions, ReadBackLimit};
use lambda_syntax::named;
use lambda_term::TermStore;

/// A term of the campaign's deep family, whose snapshot after 74 steps is
/// costly to resume from.
const DEEP: &str = "(λa. a (a a)) (λa b. (λc. c (c c)) ((λc. (λd. d (d a)) ((λd. d (d b)) a)) \
                    (λc. (λd. d (d a)) ((λd. d (d c)) a ((λd e f g h i j k l m n o p q r s t u v \
                    w x y z a1 b1 c1 d1 e1 f1 g1 h1 i1 j1 k1 l1 m1 n1 o1 p1 q1 r1 s1 t1 u1 v1 w1 \
                    x1 y1 z1 a2 b2 c2 d2 e2 f2 g2 h2 i2 j2 k2 l2 m2. h1) c b c b a b a c a a a b b \
                    a b a a b b b a a a b a a a a b a a a a b c a c a c c a a a b a a b c c c c c c \
                    c c c c c c c c c)) c)))";

/// The program, written out.
const TERM: &str = "(λa b c. (λd e. (λf. f f) (λf g h. d h (g h (λi j. f f j (e i h))))) a c b) \
                    ((λa b c. b c (λd. a d c)) (λa. a)) (λa. a) (λa. a) (λa. a)";

#[test]
#[ignore = "a finding for the owner of the machine: see the module's documentation"]
fn a_snapshot_adds_to_the_store_in_proportion_to_the_state_it_decodes() {
    let mut store = TermStore::new();
    let term = named::parse(TERM, &mut store).expect("the term parses");
    let mut machine =
        Machine::new(&store, term, MachineOptions::DEFAULT).expect("the term fits the machine");
    for _ in 0..12 {
        let outcome = machine
            .run(&mut store, Fuel::steps(10), ReadBackLimit::DEFAULT)
            .expect("the run stays in range");
        assert!(!outcome.is_finished(), "the term has no normal form within the fuel");
        let before = store.len();
        let snapshot = machine.snapshot(&mut store).expect("the snapshot is in range");
        let added = (store.len() - before) as u64;
        let state = machine.metrics().peak_heap_objects.max(16) as u64;
        assert!(
            added <= 64 * state && added <= 16 * snapshot.effort,
            "after {} beta-steps a snapshot of {state} heap objects and {} decoding tasks adds \
             {added} nodes",
            machine.metrics().beta_steps,
            snapshot.effort
        );
    }
}

#[test]
#[ignore = "a finding for the owner of the machine: see the module's documentation"]
fn resuming_from_a_snapshot_costs_about_what_the_run_to_it_cost() {
    let mut store = TermStore::new();
    let term = named::parse(DEEP, &mut store).expect("the term parses");
    let options = MachineOptions {
        share_closed_subterms: true,
        collection: lambda_reduce::CollectionPolicy::STRESS,
    };
    let mut machine = Machine::new(&store, term, options).expect("the term fits the machine");
    let outcome = machine
        .run(&mut store, Fuel::steps(74), ReadBackLimit::DEFAULT)
        .expect("the run stays in range");
    assert!(!outcome.is_finished(), "the term has no normal form within the fuel");
    let before = machine.metrics().instructions;
    let snapshot = machine.snapshot(&mut store).expect("the snapshot is in range");
    let distinct = lambda_term::analysis::measure(&store, snapshot.term).distinct_nodes as u64;
    let mut resumed =
        Machine::new(&store, snapshot.term, options).expect("the snapshot fits the machine");
    resumed
        .run(&mut store, Fuel::steps(1), ReadBackLimit::DEFAULT)
        .expect("the run stays in range");
    let after = resumed.metrics().instructions;
    assert!(
        after <= 64 * (before + distinct),
        "the run to the pause took {before} instructions and its snapshot has {distinct} \
         distinct nodes, and the machine resumed from it takes {after} instructions to its \
         first beta-step"
    );
}
