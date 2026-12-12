//! Random terms through all three tiers of reduction.
//!
//! The specification says what a step is; the stepper must take the same
//! steps on the store; the machine must arrive where they arrive. The terms
//! come from `lambda_term::testing`, closed and open, and many of them
//! diverge, so every engine runs on a small amount of fuel and the
//! properties say what must hold whether or not it was enough.

mod support;

use lambda_reduce::machine::{self, Machine, Normalizer};
use lambda_reduce::stepper::Step;
use lambda_reduce::{
    Fuel, MachineOptions, Outcome, ReadBackLimit, Reducer, Reduction, Stepper, StepperMetrics,
    Strategy,
    specification::{self, SizeLimit},
};
use lambda_term::testing::{closed_trees, tree_from_choices, trees};
use lambda_term::{TermId, TermStore, TermTree};
use proptest::prelude::*;
use support::machines::{self as machines, MACHINE_OPTIONS};

/// The fuel of every engine on a generated term.
const FUEL: u64 = 48;

/// The largest tree the specification is asked to carry on with.
const NODES: usize = 3_000;

/// Fuel for finishing what another engine began, where no bound is known.
const GENEROUS_FUEL: u64 = 2_000;

/// The most nodes a store may grow to while a stepper spends generous fuel.
/// A term that keeps growing can grow fast, and nothing is learnt from it.
const GENEROUS_NODES: usize = 100_000;

/// How the properties are run: on 512 terms each, or on as many as the
/// environment variable `PROPTEST_CASES` asks for.
///
/// Failures are not persisted. One found here is minimised and kept as a
/// test of its own, next to the code it concerns, rather than as a seed.
fn configuration() -> ProptestConfig {
    let from_environment = ProptestConfig::default();
    let cases = match std::env::var_os("PROPTEST_CASES") {
        Some(_) => from_environment.cases,
        None => 512,
    };
    ProptestConfig { cases, failure_persistence: None, ..from_environment }
}

/// Closed terms, and terms with up to three free variables.
fn terms() -> impl proptest::strategy::Strategy<Value = TermTree> {
    prop_oneof![closed_trees(96), trees(96, 3)]
}

/// The specification's normal form of `tree`, in the store, with the number
/// of steps it took: `None` if the fuel or the size limit ran out first.
fn specified(store: &mut TermStore, tree: &TermTree) -> Option<(TermId, u64)> {
    let limit = SizeLimit::nodes(NODES);
    let normalized = specification::normalize(tree, Fuel::steps(FUEL), limit).ok()?;
    Some((store.insert_tree(&normalized.tree), normalized.beta_steps))
}

fn step_with(
    strategy: Strategy,
    store: &mut TermStore,
    term: TermId,
    fuel: u64,
) -> Reduction<StepperMetrics, TermId> {
    Stepper::new(strategy).reduce(store, term, Fuel::steps(fuel)).unwrap()
}

/// The most nodes a store may grow to while the steppers spend their fuel on
/// a generated term.
const TAME_NODES: usize = 20_000;

/// Whether every strategy can spend its fuel on `tree` without the store
/// outgrowing [`TAME_NODES`].
///
/// About one generated term in a hundred thousand doubles under some
/// strategy with every step, and fifty doublings are not a test. The
/// properties that hand a stepper its fuel in one piece leave those out.
fn is_tame(tree: &TermTree) -> bool {
    Strategy::ALL.into_iter().all(|strategy| {
        let mut store = TermStore::new();
        let mut term = store.insert_tree(tree);
        let mut stepper = Stepper::new(strategy);
        for _ in 0..FUEL {
            let Some(step) = stepper.step(&mut store, term).unwrap() else {
                break;
            };
            term = step.term;
            if store.len() > TAME_NODES {
                return false;
            }
        }
        true
    })
}

/// The normal form normal order reaches from `term` on generous fuel, with
/// the number of steps: `None` if the fuel runs out or the store grows past
/// its budget first.
fn finished_by_normal_order(store: &mut TermStore, term: TermId) -> Option<(TermId, u64)> {
    let mut stepper = Stepper::new(Strategy::NormalOrder);
    let mut current = term;
    for steps in 0..=GENEROUS_FUEL {
        if store.len() > GENEROUS_NODES {
            return None;
        }
        match stepper.step(store, current).unwrap() {
            Some(step) => current = step.term,
            None => return Some((current, steps)),
        }
    }
    None
}

proptest! {
    #![proptest_config(configuration())]

    #[test]
    fn normal_order_takes_the_steps_of_the_specification(tree in terms()) {
        let mut store = TermStore::new();
        let mut stepper = Stepper::new(Strategy::NormalOrder);
        let mut tree = tree;
        let mut term = store.insert_tree(&tree);
        for _ in 0..FUEL {
            prop_assert_eq!(store.is_normal(term), specification::is_normal(&tree));
            let step = stepper.step(&mut store, term).unwrap();
            let Some(next) = specification::step(&tree) else {
                prop_assert_eq!(step, None);
                break;
            };
            let Some(step) = step else {
                return Err(TestCaseError::fail("the stepper stops where the specification goes on"));
            };
            prop_assert_eq!(step.term, store.insert_tree(&next));
            prop_assert!(store.is_redex(step.redex));
            if next.size() > NODES {
                break;
            }
            tree = next;
            term = step.term;
        }
    }

    #[test]
    fn the_machine_finds_the_normal_form_of_the_specification(tree in terms()) {
        let mut store = TermStore::new();
        let term = store.insert_tree(&tree);
        let verdict = specified(&mut store, &tree);
        for options in MACHINE_OPTIONS {
            match verdict {
                // Normal order's fuel must be enough for the machine.
                Some((normal_form, steps)) => {
                    let reduction = machines::normalize(&mut store, term, options, steps);
                    prop_assert_eq!(reduction.finished(), Some(normal_form), "{:?}", options);
                    prop_assert!(reduction.metrics.beta_steps <= steps);
                }
                // Without a verdict the machine may still finish, because it
                // shares what the specification copies. Then normal order
                // gets there too, if it gets anywhere.
                None => {
                    let reduction = machines::normalize(&mut store, term, options, FUEL);
                    match reduction.outcome {
                        Outcome::Finished(_) => {
                            prop_assert!(store.is_normal(reduction.term()));
                            if let Some((normal_form, steps)) =
                                finished_by_normal_order(&mut store, term)
                            {
                                prop_assert_eq!(reduction.term(), normal_form, "{:?}", options);
                                prop_assert!(reduction.metrics.beta_steps <= steps);
                            }
                        }
                        Outcome::OutOfReadBack(_) => unreachable!("nothing here reads back past the default limit"),
                        Outcome::OutOfFuel(_) => {
                            prop_assert_eq!(reduction.metrics.beta_steps, FUEL);
                            prop_assert!(store.free_depth(reduction.term()) <= store.free_depth(term));
                            prop_assert!(store.has_redex(reduction.term()));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn settings_of_the_machine_change_cost_in_an_orderly_way(tree in terms()) {
        let mut store = TermStore::new();
        let term = store.insert_tree(&tree);
        let runs = MACHINE_OPTIONS.map(|options| machines::normalize(&mut store, term, options, FUEL));
        for (options, run) in MACHINE_OPTIONS.into_iter().zip(runs) {
            let unshared = MachineOptions { share_closed_subterms: false, ..options };
            let relaxed = MachineOptions { collection: MACHINE_OPTIONS[0].collection, ..options };
            for (other, other_run) in MACHINE_OPTIONS.into_iter().zip(runs) {
                // Whoever finishes, finishes with the same term.
                if let (Some(result), Some(other_result)) = (run.finished(), other_run.finished()) {
                    prop_assert_eq!(result, other_result);
                }
                // Sharing closed subterms never adds a beta-step.
                if other == unshared && other_run.is_finished() {
                    prop_assert!(run.is_finished());
                    prop_assert!(run.metrics.beta_steps <= other_run.metrics.beta_steps);
                }
                // When memory is reclaimed makes no difference to the work.
                if other == relaxed {
                    prop_assert_eq!(run.outcome, other_run.outcome);
                    prop_assert_eq!(run.term(), other_run.term());
                    prop_assert_eq!(run.metrics.beta_steps, other_run.metrics.beta_steps);
                    prop_assert_eq!(run.metrics.instructions, other_run.metrics.instructions);
                    prop_assert_eq!(run.metrics.thunks_created, other_run.metrics.thunks_created);
                    prop_assert_eq!(run.metrics.thunks_forced, other_run.metrics.thunks_forced);
                }
            }
        }
    }

    #[test]
    fn applicative_order_agrees_whenever_it_finishes(tree in terms()) {
        prop_assume!(is_tame(&tree));
        let mut store = TermStore::new();
        let term = store.insert_tree(&tree);
        let reduction = step_with(Strategy::ApplicativeOrder, &mut store, term, FUEL);
        match reduction.outcome {
            Outcome::Finished(_) => {
                prop_assert!(store.is_normal(reduction.term()));
                // A term with a normal form: the specification may be too
                // slow to find it, but must not find another.
                if let Some((normal_form, _)) = specified(&mut store, &tree) {
                    prop_assert_eq!(reduction.term(), normal_form);
                }
                for options in MACHINE_OPTIONS {
                    let found = machines::normal_form(&mut store, term, options, GENEROUS_FUEL);
                    if let Some(normal_form) = found {
                        prop_assert_eq!(reduction.term(), normal_form, "{:?}", options);
                    }
                }
            }
            Outcome::OutOfReadBack(_) => unreachable!("only the machine stops for reading back"),
            Outcome::OutOfFuel(_) => {
                prop_assert_eq!(reduction.metrics.beta_steps, FUEL);
                prop_assert!(store.has_redex(reduction.term()));
                prop_assert!(store.free_depth(reduction.term()) <= store.free_depth(term));
            }
        }
    }

    #[test]
    fn what_a_weak_strategy_returns_normalises_to_the_normal_form(tree in terms()) {
        prop_assume!(is_tame(&tree));
        let mut store = TermStore::new();
        let term = store.insert_tree(&tree);
        let verdict = specified(&mut store, &tree);

        let by_name = step_with(Strategy::CallByName, &mut store, term, FUEL);
        match (by_name.outcome, verdict) {
            (Outcome::Finished(_), verdict) => {
                prop_assert!(Strategy::CallByName.is_normal_form(&store, by_name.term()));
                // Call by name is the beginning of normal order.
                if let Some((normal_form, steps)) = verdict {
                    let rest = step_with(Strategy::NormalOrder, &mut store, by_name.term(), steps);
                    prop_assert_eq!(rest.finished(), Some(normal_form));
                    prop_assert_eq!(by_name.metrics.beta_steps + rest.metrics.beta_steps, steps);
                }
            }
            (Outcome::OutOfReadBack(_), _) => unreachable!("only the machine stops for reading back"),
            (Outcome::OutOfFuel(_), Some(_)) => {
                return Err(TestCaseError::fail("call by name outlasts normal order"));
            }
            (Outcome::OutOfFuel(_), None) => {
                prop_assert!(!Strategy::CallByName.is_normal_form(&store, by_name.term()));
            }
        }

        let by_value = step_with(Strategy::CallByValue, &mut store, term, FUEL);
        match by_value.outcome {
            Outcome::Finished(_) => {
                prop_assert!(Strategy::CallByValue.is_normal_form(&store, by_value.term()));
                if let Some((normal_form, _)) = verdict {
                    if let Some((rest, _)) = finished_by_normal_order(&mut store, by_value.term()) {
                        prop_assert_eq!(rest, normal_form);
                    }
                }
            }
            Outcome::OutOfReadBack(_) => unreachable!("only the machine stops for reading back"),
            Outcome::OutOfFuel(_) => {
                prop_assert!(!Strategy::CallByValue.is_normal_form(&store, by_value.term()));
            }
        }
    }

    #[test]
    fn fuel_in_slices_buys_what_fuel_at_once_buys(
        tree in terms(),
        slices in proptest::collection::vec(0_u64..9, 1..6),
    ) {
        prop_assume!(slices.iter().any(|&slice| slice > 0));
        prop_assume!(is_tame(&tree));
        let mut store = TermStore::new();
        let term = store.insert_tree(&tree);

        for options in MACHINE_OPTIONS {
            let whole = machines::normalize(&mut store, term, options, FUEL);
            let (mut sliced, outcome) =
                machines::run_in_slices(&mut store, term, options, &slices, FUEL, |_, _| {});
            prop_assert_eq!(outcome.finished(), whole.finished(), "{:?}", options);
            prop_assert_eq!(sliced.metrics().beta_steps, whole.metrics.beta_steps);
            prop_assert_eq!(sliced.metrics().instructions, whole.metrics.instructions);
            prop_assert_eq!(sliced.result(), whole.finished());
            prop_assert_eq!(sliced.snapshot(&mut store).unwrap().term, whole.term());
        }

        for strategy in Strategy::ALL {
            let whole = step_with(strategy, &mut store, term, FUEL);
            let mut stepper = Stepper::new(strategy);
            let mut current = term;
            let mut steps = 0;
            let mut outcome = Outcome::OutOfFuel(term);
            for &slice in slices.iter().cycle() {
                let slice = slice.min(FUEL - steps);
                let part = stepper.reduce(&mut store, current, Fuel::steps(slice)).unwrap();
                steps += part.metrics.beta_steps;
                current = part.term();
                outcome = part.outcome;
                if outcome.is_finished() || steps == FUEL {
                    break;
                }
                prop_assert_eq!(part.metrics.beta_steps, slice);
            }
            prop_assert_eq!(outcome, whole.outcome, "{:?}", strategy);
            prop_assert_eq!(current, whole.term(), "{:?}", strategy);
            prop_assert_eq!(steps, whole.metrics.beta_steps, "{:?}", strategy);
        }
    }

    #[test]
    fn every_pause_of_the_machine_shows_a_term_on_the_way(
        tree in terms(),
        slices in proptest::collection::vec(1_u64..6, 1..4),
    ) {
        let mut store = TermStore::new();
        let term = store.insert_tree(&tree);
        let free = store.free_depth(term);
        let verdict = specified(&mut store, &tree);

        for options in MACHINE_OPTIONS {
            let whole = machines::normalize(&mut store, term, options, FUEL);
            let mut failure = None;
            let mut pauses = 0;
            let (mut machine, _) = machines::run_in_slices(
                &mut store,
                term,
                options,
                &slices,
                FUEL,
                |store, machine| {
                    pauses += 1;
                    let reached = machine.snapshot(store).unwrap().term;
                    if store.free_depth(reached) > free {
                        failure = Some("a pause shows a term with more free variables");
                    }
                    if !store.has_redex(reached) {
                        failure = Some("a pause shows a normal form, yet the machine goes on");
                    }
                    if machine.snapshot(store).unwrap().term != reached {
                        failure = Some("two snapshots of one state differ");
                    }
                    // Wherever the term is known to lead, the pause leads too.
                    let known = verdict.map(|(normal_form, _)| normal_form).or(whole.finished());
                    if let Some(normal_form) = known {
                        let resumed =
                            machines::normal_form(store, reached, MACHINE_OPTIONS[0], GENEROUS_FUEL);
                        if resumed != Some(normal_form) {
                            failure = Some("a pause shows a term with another normal form");
                        }
                    }
                },
            );
            prop_assert_eq!(failure, None, "{:?} after {} pauses", options, pauses);
            // Looking did not disturb the run.
            prop_assert_eq!(machine.result(), whole.finished());
            prop_assert_eq!(machine.metrics().beta_steps, whole.metrics.beta_steps);
            prop_assert_eq!(machine.snapshot(&mut store).unwrap().term, whole.term());
        }
    }

    #[test]
    fn the_first_snapshot_is_the_term_and_the_last_is_the_result(tree in terms()) {
        let mut store = TermStore::new();
        let term = store.insert_tree(&tree);
        for options in MACHINE_OPTIONS {
            let mut machine = Machine::new(&store, term, options).unwrap();
            prop_assert_eq!(machine.snapshot(&mut store).unwrap().term, term);
            prop_assert_eq!(machine.result(), None);
            if machine.run(&mut store, Fuel::steps(FUEL), ReadBackLimit::DEFAULT).unwrap().is_finished() {
                let result = machine.result();
                prop_assert!(result.is_some());
                prop_assert_eq!(Some(machine.snapshot(&mut store).unwrap().term), result);
                // A finished machine stays finished.
                let again = machine.run(&mut store, Fuel::steps(FUEL), ReadBackLimit::DEFAULT).unwrap();
                prop_assert_eq!(again.finished(), result);
                prop_assert_eq!(machine.result(), result);
            } else {
                prop_assert_eq!(machine.result(), None);
            }
        }
    }

    #[test]
    fn a_stepper_as_a_reducer_is_its_steps_one_after_another(tree in terms()) {
        prop_assume!(is_tame(&tree));
        let mut store = TermStore::new();
        let term = store.insert_tree(&tree);
        for strategy in Strategy::ALL {
            // By hand, one step at a time.
            let mut stepper = Stepper::new(strategy);
            let mut by_hand: Vec<Step> = Vec::new();
            let mut current = term;
            let mut finished = false;
            for _ in 0..FUEL {
                let Some(step) = stepper.step(&mut store, current).unwrap() else {
                    finished = true;
                    break;
                };
                by_hand.push(step);
                current = step.term;
            }
            if by_hand.len() as u64 == FUEL && stepper.step(&mut store, current).unwrap().is_none() {
                finished = true;
            }
            let outcome =
                if finished { Outcome::Finished(current) } else { Outcome::OutOfFuel(current) };

            // Observed.
            let mut observed: Vec<Step> = Vec::new();
            let watched = Stepper::new(strategy).reduce_observed(
                &mut store,
                term,
                Fuel::steps(FUEL),
                |_, step| observed.push(*step),
            ).unwrap();
            prop_assert_eq!(&observed, &by_hand, "{:?}", strategy);
            prop_assert_eq!(watched.outcome, outcome);
            prop_assert_eq!(watched.term(), current);
            prop_assert_eq!(watched.metrics.beta_steps, by_hand.len() as u64);
            let occurrences = by_hand.iter().fold(0_u64, |sum, step| sum.saturating_add(step.occurrences));
            prop_assert_eq!(watched.metrics.substitutions, occurrences);

            // Through the trait.
            let mut reducer = Stepper::new(strategy);
            let reduced =
                Reducer::reduce(&mut reducer, &mut store, term, Fuel::steps(FUEL)).unwrap();
            prop_assert_eq!(reduced.outcome, watched.outcome);
            prop_assert_eq!(reduced.metrics.beta_steps, watched.metrics.beta_steps);
            prop_assert_eq!(reduced.metrics.substitutions, watched.metrics.substitutions);
            // Every term exists by now, so this run adds nothing to the store.
            prop_assert_eq!(reduced.metrics.nodes_created, 0);
        }
    }

    #[test]
    fn the_machine_as_a_reducer_is_a_machine_run_to_the_end(tree in terms()) {
        let mut store = TermStore::new();
        let term = store.insert_tree(&tree);
        for options in MACHINE_OPTIONS {
            let mut by_hand = Machine::new(&store, term, options).unwrap();
            let outcome = by_hand.run(&mut store, Fuel::steps(FUEL), ReadBackLimit::DEFAULT).unwrap();
            let reached = match outcome {
                Outcome::Finished(result) => result,
                Outcome::OutOfReadBack(_) => unreachable!("nothing here reads back past the default limit"),
                Outcome::OutOfFuel(()) => by_hand.snapshot(&mut store).unwrap().term,
            };

            let mut reducer = Normalizer::new(options);
            let reduced = Reducer::reduce(&mut reducer, &mut store, term, Fuel::steps(FUEL)).unwrap();
            prop_assert_eq!(&reduced.metrics, by_hand.metrics(), "{:?}", options);
            let reduced_to = match reduced.outcome {
                Outcome::Finished(result) => result,
                Outcome::OutOfReadBack(_) => unreachable!("nothing here reads back past the default limit"),
                Outcome::OutOfFuel(mut paused) => {
                    // What it hands back is the machine where the run left it.
                    prop_assert_eq!(paused.metrics(), by_hand.metrics());
                    paused.snapshot(&mut store).unwrap().term
                }
            };
            prop_assert_eq!(reduced_to, reached, "{:?}", options);
            // The reducer forgets every run before the next.
            let again = reducer.reduce(&mut store, term, Fuel::steps(FUEL)).unwrap();
            prop_assert_eq!(again.metrics, reduced.metrics);
            prop_assert_eq!(again.finished(), outcome.finished());
        }
        let default = machine::normalize(&mut store, term, Fuel::steps(FUEL), ReadBackLimit::DEFAULT).unwrap();
        let configured = Normalizer::new(MachineOptions::default())
            .reduce(&mut store, term, Fuel::steps(FUEL)).unwrap();
        prop_assert_eq!(default.metrics, configured.metrics);
        prop_assert_eq!(default.finished(), configured.finished());
    }
}

/// The properties above say little if the generated terms rarely reduce.
/// This counts, over a fixed sample, how many do what.
#[test]
fn the_generated_terms_are_worth_reducing() {
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    let mut next_byte = move || {
        // A fixed linear congruential sequence: the sample never changes.
        state =
            state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (state >> 56) as u8
    };
    let sample = 2_000;
    let (mut reducible, mut long, mut unfinished, mut open, mut tame) = (0, 0, 0, 0, 0);
    for number in 0..sample {
        let choices: Vec<u8> = (0..96).map(|_| next_byte()).collect();
        let tree = tree_from_choices(&choices, if number % 2 == 0 { 0 } else { 3 });
        open += usize::from(tree.free_depth().get() > 0);
        reducible += usize::from(!specification::is_normal(&tree));
        tame += usize::from(is_tame(&tree));
        match specification::normalize(&tree, Fuel::steps(FUEL), SizeLimit::nodes(NODES)) {
            Ok(normalized) => long += usize::from(normalized.beta_steps >= 3),
            Err(_) => unfinished += 1,
        }
    }
    println!(
        "of {sample} terms: {reducible} reducible, {long} take three steps or more, \
         {unfinished} are not finished within the fuel, {open} are open, {tame} are tame"
    );
    assert!(reducible * 2 >= sample, "{reducible} of {sample} terms have a redex");
    assert!(long * 10 >= sample, "{long} of {sample} terms take three steps or more");
    assert!(unfinished * 100 >= sample, "{unfinished} of {sample} terms outlast the fuel");
    assert!(open * 4 >= sample, "{open} of {sample} terms are open");
    assert!(tame * 100 >= sample * 99, "{tame} of {sample} terms are tame");
}
