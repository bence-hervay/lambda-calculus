//! Findings of the faithfulness campaign for the owner of the machine, and
//! what answers them: the reduct of a paused machine can be far larger than
//! its state and costly to run on, and the shared form is neither.
//!
//! # What decoding builds
//!
//! The term `TERM` below is a program of the campaign's library family,
//! `loop_each_strict (force_optional (λx. x)) (λx. x) (λx. x) (λx. x)`
//! (ill-typed, and closed), written out and reduced by hand to what still
//! shows the growth. Paused every ten beta-steps under the default options,
//! the machine's heap stays at a few hundred objects, while its reduct, the
//! state written out by substitution, roughly triples with every ten steps:
//! the campaign measured some 200 nodes after 50 steps and 5.5 million
//! after 140, and a program of the same family paused after 200 steps
//! exhausted 3 GiB in one allocation.
//!
//! That growth belongs to the reduct: a thunk the state uses in many places
//! is written once for each, and a normal form wanted under many numbers of
//! binders is a different term under each. What is bounded is the shared
//! form, which writes every thunk once and keeps the sharing as redexes:
//! what it adds to the store is in proportion to the state, and counted
//! before it is built, under a limit the caller passes. The reduct is still
//! there, as the contraction of the shared form's bindings, whose nodes
//! [`Contractor::nodes`] counts first, up to a limit; the first test
//! asserts both.
//!
//! # What a run resumed from it costs
//!
//! The reduct has lost the machine's sharing, and a machine resumed from it
//! does again what the shared parts saved. The term `DEEP` below, run 74
//! beta-steps under the options that collect most often, takes 276
//! instructions to get there; its reduct is a term of some 700 distinct
//! nodes and a tree of about 2.5 × 10¹³, and the machine resumed from it
//! performed nearly four million instructions before its first beta-step.
//!
//! Resumed from the shared form instead, the machine makes its first
//! beta-step within a few instructions, at every pause, and takes as many
//! beta-steps as the paused machine had left and one for each binding, or
//! fewer when it shares closed subterms and can share what the paused
//! machine computes twice. The second test asserts this.
//!
//! The law holds while the form writes no abstraction as what the machine
//! has read back of it, and on `DEEP` no other law does. A thunk whose
//! value is an abstraction is applied by the machine as a closure, but
//! once the machine has read it back the form writes what was read back:
//! the normal form, or, while the reading back is in progress and
//! something else uses the thunk too, the reading back so far. The machine
//! resumed from the form applies that instead, and pays for it otherwise:
//! without shared closed subterms, after 61 and 62 beta-steps, where a
//! reading back is in progress, it takes seven beta-steps more than the
//! law, and from 65 on, with normal forms, up to some twenty fewer. The
//! second test pins that both happen.
//!
//! What the resumed run takes in all is not bounded by the run it resumes.
//! A thunk whose value is an abstraction and that the paused machine has
//! read back is written as the normal form the machine built, a graph whose
//! tree can be far larger, and a machine reads back a term it is given as
//! the tree, since it shares only what a term binds. On `DEEP`, from the
//! 100th beta-step on, the shared form holds such normal forms: about 600
//! distinct nodes and a tree of about 10⁸, from which the machine resumed
//! takes about 14 million instructions where the original took 536 in all.
//! At the end of the run the shared form is the normal form itself, so no
//! law can bound a run resumed from it by the work of the run to it: the
//! normal form of `DEEP` is a tree of some 10¹³ nodes, which the machine
//! that built it never walked.

use lambda_reduce::{
    CollectionPolicy, Contractor, DEFAULT_NODE_LIMIT, Fuel, Machine, MachineOptions, ReadBackLimit,
    TooManyNodes,
};
use lambda_syntax::named;
use lambda_term::analysis::measure;
use lambda_term::{NodeLimit, TermStore};

/// A term of the campaign's deep family, whose reduct after 74 steps is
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
fn a_shared_form_adds_to_the_store_in_proportion_to_the_state_it_decodes() {
    let mut store = TermStore::new();
    let term = named::parse(TERM, &mut store).expect("the term parses");
    let program = measure(&store, term).distinct_nodes as u64;
    let mut machine =
        Machine::new(&store, term, MachineOptions::DEFAULT).expect("the term fits the machine");
    for _ in 0..40 {
        let outcome = machine
            .run(&mut store, Fuel::steps(10), ReadBackLimit::DEFAULT)
            .expect("the run stays in range");
        assert!(!outcome.is_finished(), "the term has no normal form within the fuel");
        let before = store.len();
        let form = machine.shared_form(&mut store, DEFAULT_NODE_LIMIT).expect("the form fits");
        let added = (store.len() - before) as u64;
        let state = machine.metrics().peak_heap_objects as u64 + program;
        assert!(
            added <= form.nodes() && form.nodes() <= 2 * state && form.effort() <= 16 * state,
            "after {} beta-steps a shared form of a state of {state} objects counts {} nodes \
             and {} decoding tasks and adds {added} nodes",
            machine.metrics().beta_steps,
            form.nodes(),
            form.effort()
        );
    }
    // The reduct of the same state, counted first, up to the limit, and
    // refused.
    let form = machine.shared_form(&mut store, DEFAULT_NODE_LIMIT).expect("the form fits");
    let before = store.len();
    let limit = NodeLimit::nodes(1_000_000);
    let refused = Err(TooManyNodes { nodes: 1_000_001, limit });
    assert_eq!(Contractor::new().nodes(&store, &form, limit), refused);
    assert_eq!(form.contract(&mut store, limit), refused.map(|_| form.term()));
    assert_eq!(store.len(), before, "a refused contraction builds nothing");
}

#[test]
fn resuming_from_a_shared_form_takes_the_steps_left_and_one_for_each_binding() {
    let sharing =
        MachineOptions { share_closed_subterms: true, collection: CollectionPolicy::STRESS };
    let plain = MachineOptions { share_closed_subterms: false, ..MachineOptions::DEFAULT };
    for options in [sharing, plain] {
        let mut store = TermStore::new();
        let term = named::parse(DEEP, &mut store).expect("the term parses");
        let mut whole = Machine::new(&store, term, options).expect("the term fits the machine");
        let ended =
            whole.run(&mut store, Fuel::UNLIMITED, ReadBackLimit::DEFAULT).expect("in range");
        let normal_form = ended.finished().expect("the run ends");
        let total = whole.metrics().beta_steps;
        let mut machine = Machine::new(&store, term, options).expect("the term fits the machine");
        let (mut lawful, mut more, mut fewer) = (0, 0, 0);
        for pause in 1..total {
            let outcome = machine
                .run(&mut store, Fuel::steps(1), ReadBackLimit::DEFAULT)
                .expect("the run stays in range");
            assert!(!outcome.is_finished());
            let before = machine.metrics().instructions;
            let form = machine.shared_form(&mut store, DEFAULT_NODE_LIMIT).expect("the form fits");
            let sizes = measure(&store, form.term());
            let mut resumed =
                Machine::new(&store, form.term(), options).expect("the form fits the machine");
            resumed.run(&mut store, Fuel::steps(1), ReadBackLimit::DEFAULT).expect("in range");
            let first = resumed.metrics().instructions;
            let distinct = sizes.distinct_nodes as u64;
            assert!(
                first <= 64 * (before + distinct),
                "the run to the pause after {pause} steps took {before} instructions and its \
                 shared form has {distinct} distinct nodes, and the machine resumed from it \
                 takes {first} instructions to its first beta-step"
            );
            // A machine reads back a term it is given as a tree.
            if sizes.tree_nodes > 100_000 {
                continue;
            }
            let ended = resumed.run(&mut store, Fuel::UNLIMITED, ReadBackLimit::DEFAULT);
            assert_eq!(ended.expect("in range").finished(), Some(normal_form), "after {pause}");
            let law = total - pause + form.bindings().len() as u64;
            let took = resumed.metrics().beta_steps;
            if form.abstractions_read_back() > 0 {
                more += u32::from(took > law);
                fewer += u32::from(took < law);
                continue;
            }
            lawful += 1;
            assert!(
                took == law || (took < law && options.share_closed_subterms),
                "after {pause} steps under {options:?}, the law allows {law} steps and the \
                 machine resumed takes {took}"
            );
        }
        assert!(lawful > 50, "{lawful}");
        if !options.share_closed_subterms {
            // An abstraction written as what was read back of it can make
            // the resumed run longer or shorter: no law holds either way.
            assert!(more > 0 && fewer > 0, "{more} longer, {fewer} shorter");
        }
    }
}
