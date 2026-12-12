//! What a run costs, counted in moves of the cursor and in nodes built.
//!
//! Before the stepper kept its place from one step to the next, every step
//! searched from the root and rebuilt the term up to it, and each of the
//! runs below cost the square of what it costs now.

use lambda_term::Index;

use super::*;
use crate::stepper::Search;

/// Reduces `term` to the end without an observer and returns the run and
/// what its search for redexes cost.
fn run(
    strategy: Strategy,
    store: &mut TermStore,
    term: TermId,
) -> (Reduction<StepperMetrics, TermId>, Search) {
    let (reduction, search) =
        Stepper::new(strategy).run(store, term, Fuel::UNLIMITED, None).unwrap();
    assert!(reduction.is_finished(), "{strategy}");
    (reduction, search)
}

fn identity(store: &mut TermStore) -> TermId {
    let variable = store.var(Index::ZERO);
    store.abs(variable)
}

/// `I (I (… (I a)))` with `count` identities: redexes nested in argument
/// position, the innermost `count - 1` nodes below the root.
fn nested_identities(store: &mut TermStore, count: u32) -> TermId {
    let identity = identity(store);
    let free = store.var(Index::new(1));
    (0..count).fold(free, |term, _| store.app(identity, term))
}

/// `F (F (… (F b)))` with `count` copies of `F = λx. x a`. Each contraction
/// gives a term that was not there before, `b a`, then `b a a`, and so on,
/// so that every term on the way is new all the way up to the root.
fn nested_appliers(store: &mut TermStore, count: u32) -> TermId {
    let applier = parse(store, "λx. x a");
    let free = store.var(Index::ZERO);
    (0..count).fold(free, |term, _| store.app(applier, term))
}

#[test]
fn applicative_order_does_not_go_back_to_the_bottom_for_every_step() {
    let moves = |count: u32| {
        let mut store = TermStore::new();
        let term = nested_identities(&mut store, count);
        let free = store.var(Index::new(1));
        let (reduction, search) = run(Strategy::ApplicativeOrder, &mut store, term);
        assert_eq!(reduction.term(), free);
        assert_eq!(reduction.metrics.beta_steps, u64::from(count));
        search.moves
    };
    // Down to the innermost redex once, then one move up for every step.
    // Going down again each time would be 2,000,000 moves for the second.
    assert_eq!(moves(1_000), 2 * 999);
    assert_eq!(moves(2_000), 2 * 1_999);
}

#[test]
fn a_run_builds_the_term_it_ends_with_and_an_observed_run_every_term_on_the_way() {
    const COUNT: u32 = 1_000;
    let count = u64::from(COUNT);
    let mut store = TermStore::new();
    let term = nested_appliers(&mut store, COUNT);

    // Unobserved, a step adds its contractum and the redex that the
    // contractum completes: two nodes, wherever the step is.
    let mut unobserved_store = store.clone();
    let (unobserved, search) = run(Strategy::ApplicativeOrder, &mut unobserved_store, term);
    assert_eq!(unobserved.metrics.beta_steps, count);
    assert!(unobserved.metrics.nodes_created <= 2 * count, "{:?}", unobserved.metrics);
    assert!(search.moves <= 2 * count, "{search:?}");

    // An observer is shown the whole term after every step, and a term
    // with a changed subterm is a new term at every node above it: a node
    // for each ancestor, each step. That is what seeing every term costs.
    let mut shown = 0;
    let observed = Stepper::new(Strategy::ApplicativeOrder)
        .reduce_observed(&mut store, term, Fuel::UNLIMITED, |store, step| {
            shown += 1;
            assert_eq!(store.free_depth(step.term), store.free_depth(term));
        })
        .unwrap();
    assert_eq!(shown, count);
    assert!(observed.metrics.nodes_created >= count * count / 2, "{:?}", observed.metrics);

    // The two runs differ in nothing else.
    assert_eq!(print(&store, observed.term()), print(&unobserved_store, unobserved.term()));
    assert_eq!(observed.is_finished(), unobserved.is_finished(), "the terms are in two stores");
    assert_eq!(observed.metrics.beta_steps, unobserved.metrics.beta_steps);
    assert_eq!(observed.metrics.substitutions, unobserved.metrics.substitutions);
}

#[test]
fn normal_order_stays_under_the_binders_it_is_working_under() {
    const BINDERS: u32 = 5_000;
    const COUNT: u32 = 1_000;
    let mut store = TermStore::new();
    let redexes = nested_appliers(&mut store, COUNT);
    let term = store.abs_many(BINDERS, redexes);
    let (reduction, search) = run(Strategy::NormalOrder, &mut store, term);
    assert_eq!(reduction.metrics.beta_steps, u64::from(COUNT));
    // Down through the binders once and up again at the end; in between,
    // normal order takes the redexes from the outside in and the last one
    // leaves it at the bottom of the chain of arguments it built.
    let bound = u64::from(2 * BINDERS + 4 * COUNT);
    assert!(search.moves <= bound, "{search:?}");
    // The binders are put back around the result once, not once a step.
    assert!(reduction.metrics.nodes_created <= bound, "{:?}", reduction.metrics);
}

#[test]
fn the_weak_strategies_stay_at_the_head() {
    const COUNT: u32 = 2_000;
    for strategy in [Strategy::CallByName, Strategy::CallByValue] {
        let mut store = TermStore::new();
        // I I I … I a: the head redex is `I I`, at the far end of the
        // chain of functions, and every step leaves `I` there again.
        let identity = identity(&mut store);
        let free = store.var(Index::new(1));
        let chain = store.app_many(identity, std::iter::repeat_n(identity, COUNT as usize));
        let term = store.app(chain, free);
        let (reduction, search) = run(strategy, &mut store, term);
        assert_eq!(reduction.term(), free, "{strategy}");
        assert_eq!(reduction.metrics.beta_steps, u64::from(COUNT) + 1, "{strategy}");
        assert!(search.moves <= 3 * u64::from(COUNT), "{strategy}: {search:?}");
        assert!(reduction.metrics.nodes_created <= 3 * u64::from(COUNT), "{strategy}");
    }
}

#[test]
fn call_by_value_goes_along_the_arguments_once() {
    const COUNT: u32 = 2_000;
    let mut store = TermStore::new();
    // a (F b) (F b) … (F b): the arguments are evaluated left to right,
    // each a few moves from the one before.
    let applier = parse(&mut store, "λx. x a");
    let head = store.var(Index::new(1));
    let free = store.var(Index::ZERO);
    let argument = store.app(applier, free);
    let term = store.app_many(head, std::iter::repeat_n(argument, COUNT as usize));
    let (reduction, search) = run(Strategy::CallByValue, &mut store, term);
    assert_eq!(reduction.metrics.beta_steps, u64::from(COUNT));
    assert!(Strategy::NormalOrder.is_normal_form(&store, reduction.term()));
    assert!(search.moves <= 5 * u64::from(COUNT), "{search:?}");
    assert!(reduction.metrics.nodes_created <= 3 * u64::from(COUNT), "{:?}", reduction.metrics);
}

#[test]
fn a_single_step_costs_the_depth_of_its_redex() {
    // `step` hands back the whole term, so it pays for every ancestor of
    // the redex each time it is called: the stepper keeps nothing about a
    // term between two calls.
    const COUNT: u32 = 300;
    let mut store = TermStore::new();
    let mut term = nested_appliers(&mut store, COUNT);
    let mut stepper = Stepper::new(Strategy::ApplicativeOrder);
    let before = store.len();
    let mut steps = 0;
    while let Some(step) = stepper.step(&mut store, term).unwrap() {
        term = step.term;
        steps += 1;
    }
    assert_eq!(steps, COUNT);
    let built = (store.len() - before) as u64;
    let count = u64::from(COUNT);
    assert!((count * count / 2..=count * count).contains(&built), "{built} nodes");
}

#[test]
fn the_nodes_a_run_creates_are_the_contracta_and_the_terms_someone_is_shown() {
    // 2 2 in normal order: six steps to λx y. x (x (x (x y))). Counted by
    // hand, the contracta and the term the run ends with come to nineteen
    // new nodes, built when the cursor goes up past a replaced subterm.
    // An observer is shown the five terms in between as well, and nine of
    // their nodes are in no contractum and not in the result: λx. _ around
    // the second contractum; λx. λy. _ around the third and the fourth;
    // and λx. λy. x (x (_ y)) around the fifth.
    let source = "(λf x. f (f x)) (λf x. f (f x))";
    let mut store = TermStore::new();
    let term = parse(&mut store, source);
    let mut unobserved_store = store.clone();
    let unobserved = Stepper::new(Strategy::NormalOrder)
        .reduce(&mut unobserved_store, term, Fuel::UNLIMITED)
        .unwrap();
    let mut shown = 0;
    let observed = Stepper::new(Strategy::NormalOrder)
        .reduce_observed(&mut store, term, Fuel::UNLIMITED, |_, _| shown += 1)
        .unwrap();
    assert_eq!(print(&store, observed.term()), "λc d. c (c (c (c d)))");
    assert_eq!(print(&unobserved_store, unobserved.term()), print(&store, observed.term()));
    assert_eq!((unobserved.metrics.beta_steps, observed.metrics.beta_steps), (6, 6));
    assert_eq!((unobserved.metrics.substitutions, observed.metrics.substitutions), (10, 10));
    assert_eq!(shown, 6);
    assert_eq!(unobserved.metrics.nodes_created, 19);
    assert_eq!(observed.metrics.nodes_created, 19 + 9);
}
