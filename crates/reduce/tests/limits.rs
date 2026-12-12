//! The edges: no fuel, exactly enough fuel, terms that never finish, terms
//! that are very deep, and indices at the end of their range.
//!
//! Everything that walks a deep term here runs on a thread with a small
//! stack, where host recursion in proportion to the term would overflow.

mod support;

use lambda_reduce::machine::Machine;
use lambda_reduce::{Fuel, MachineOptions, Outcome, ReadBackLimit, Reducer, Stepper, Strategy};
use lambda_syntax::named;
use lambda_term::analysis::measure;
use lambda_term::{Depth, Index, TermId, TermStore};
use support::machines::{self, MACHINE_OPTIONS};
use support::small_stack::with_small_stack;

const IDENTITY: &str = "(λi. i)";
const OMEGA: &str = "((λw. w w) (λw. w w))";

/// Parses a term that may use the free variables `p` and `q`.
fn parse(store: &mut TermStore, source: &str) -> TermId {
    let options = named::ParseOptions { free_variables: &["p", "q"], ..Default::default() };
    named::parse_with(source, store, options).unwrap_or_else(|error| {
        panic!("test term does not parse:\n{}", error.render(source));
    })
}

/// Terms with a normal form that every strategy reaches.
fn terminating_terms() -> Vec<String> {
    let church_three = "(λf x. f (f (f x)))";
    vec![
        format!("{IDENTITY} p"),
        format!("(λx. x x) ({IDENTITY} {IDENTITY})"),
        format!("{church_three} {church_three} {IDENTITY} q"),
        format!("λz. {church_three} (λx. z x) ({IDENTITY} z)"),
        format!("(λx y. y x x) ({IDENTITY} p) (λa b. a ({IDENTITY} b))"),
    ]
}

mod fuel {
    use super::*;

    #[test]
    fn without_fuel_nothing_happens() {
        let mut sources = terminating_terms();
        sources.push(OMEGA.to_owned());
        for source in &sources {
            let mut store = TermStore::new();
            let term = parse(&mut store, source);
            for strategy in Strategy::ALL {
                let reduction =
                    Stepper::new(strategy).reduce(&mut store, term, Fuel::steps(0)).unwrap();
                // A weak strategy may have nothing to do where the term
                // still has a redex; then it is finished without a step.
                let has_work = Stepper::new(strategy).step(&mut store, term).unwrap().is_some();
                let expected =
                    if has_work { Outcome::OutOfFuel(term) } else { Outcome::Finished(term) };
                assert_eq!(reduction.outcome, expected, "{strategy:?} on {source}");
                assert!(has_work || !strategy.reduces_everywhere(), "{source} has a redex");
                assert_eq!(reduction.term(), term);
                assert_eq!(reduction.metrics.beta_steps, 0);
                assert_eq!(reduction.metrics.nodes_created, 0);
            }
            for options in MACHINE_OPTIONS {
                let reduction = machines::normalize(&mut store, term, options, 0);
                assert!(!reduction.is_finished(), "{options:?} on {source}");
                assert_eq!(reduction.term(), term, "the machine has not moved from the term");
                assert_eq!(reduction.metrics.beta_steps, 0);
            }
        }
    }

    #[test]
    fn a_normal_form_needs_no_fuel() {
        for source in ["p", "λx. x", "λf x. f (f x)", "p (λx. x q) (q p)"] {
            let mut store = TermStore::new();
            let term = parse(&mut store, source);
            for strategy in Strategy::ALL {
                let reduction =
                    Stepper::new(strategy).reduce(&mut store, term, Fuel::steps(0)).unwrap();
                assert_eq!(reduction.finished(), Some(term), "{strategy:?} on {source}");
            }
            for options in MACHINE_OPTIONS {
                let reduction = machines::normalize(&mut store, term, options, 0);
                assert_eq!(reduction.finished(), Some(term), "{options:?} on {source}");
                assert_eq!(reduction.metrics.beta_steps, 0);
            }
        }
    }

    #[test]
    fn exactly_enough_fuel_is_enough_and_one_step_less_is_not() {
        for source in terminating_terms() {
            let mut store = TermStore::new();
            let term = parse(&mut store, &source);
            for strategy in Strategy::ALL {
                let whole =
                    Stepper::new(strategy).reduce(&mut store, term, Fuel::steps(10_000)).unwrap();
                assert!(whole.is_finished(), "{strategy:?} on {source}");
                let needed = whole.metrics.beta_steps;
                assert!(needed > 0 || !strategy.reduces_everywhere(), "{source}");

                let exact =
                    Stepper::new(strategy).reduce(&mut store, term, Fuel::steps(needed)).unwrap();
                assert_eq!(exact.finished(), Some(whole.term()), "{strategy:?} on {source}");
                assert_eq!(exact.metrics.beta_steps, needed);
                if let Some(short) = needed.checked_sub(1) {
                    let stopped = Stepper::new(strategy)
                        .reduce(&mut store, term, Fuel::steps(short))
                        .unwrap();
                    assert!(!stopped.is_finished(), "{strategy:?} on {source}");
                    assert_eq!(stopped.metrics.beta_steps, short);
                }
            }
            for options in MACHINE_OPTIONS {
                let whole = machines::normalize(&mut store, term, options, 10_000);
                assert!(whole.is_finished(), "{options:?} on {source}");
                let needed = whole.metrics.beta_steps;
                assert!(needed > 0, "{source}");

                let exact = machines::normalize(&mut store, term, options, needed);
                assert_eq!(exact.finished(), Some(whole.term()), "{options:?} on {source}");
                assert_eq!(exact.metrics, whole.metrics, "fuel left over changes nothing");
                let stopped = machines::normalize(&mut store, term, options, needed - 1);
                assert!(!stopped.is_finished(), "{options:?} on {source}");
                assert_eq!(stopped.metrics.beta_steps, needed - 1);
                assert!(store.has_redex(stopped.term()), "one step is still to be done");
            }
        }
    }

    #[test]
    fn unlimited_fuel_can_be_granted_again_and_again() {
        let mut store = TermStore::new();
        let term = parse(&mut store, &terminating_terms()[2]);
        let expected = machines::normalize(&mut store, term, MACHINE_OPTIONS[0], 10_000);

        let mut machine = Machine::new(&store, term, MachineOptions::default()).unwrap();
        assert!(
            !machine.run(&mut store, Fuel::steps(1), ReadBackLimit::DEFAULT).unwrap().is_finished()
        );
        // The limit is the steps so far plus the fuel, which must not wrap.
        assert!(
            machine.run(&mut store, Fuel::UNLIMITED, ReadBackLimit::DEFAULT).unwrap().is_finished()
        );
        assert!(
            machine.run(&mut store, Fuel::UNLIMITED, ReadBackLimit::DEFAULT).unwrap().is_finished()
        );
        assert_eq!(machine.result(), expected.finished());
        assert_eq!(machine.metrics().beta_steps, expected.metrics.beta_steps);

        let stepped =
            Stepper::new(Strategy::NormalOrder).reduce(&mut store, term, Fuel::UNLIMITED).unwrap();
        assert_eq!(stepped.finished(), expected.finished());
    }
}

mod divergence {
    use super::*;

    #[test]
    fn a_loop_stops_at_the_bound_and_needs_no_memory_to_get_there() {
        let mut store = TermStore::new();
        let omega = parse(&mut store, OMEGA);
        let nodes = store.len();

        for strategy in Strategy::ALL {
            let reduction =
                Stepper::new(strategy).reduce(&mut store, omega, Fuel::steps(100_000)).unwrap();
            assert!(!reduction.is_finished(), "{strategy:?}");
            assert_eq!(reduction.metrics.beta_steps, 100_000);
            assert_eq!(reduction.term(), omega);
        }
        assert_eq!(store.len(), nodes, "omega reduces to itself: the store has nothing to add");

        for options in MACHINE_OPTIONS {
            let fuel = 3_000_000;
            let reduction = machines::normalize(&mut store, omega, options, fuel);
            assert!(!reduction.is_finished(), "{options:?}");
            assert_eq!(reduction.metrics.beta_steps, fuel);
            assert_eq!(reduction.term(), omega, "{options:?}");
            // Every turn of the loop leaves garbage behind, and nothing else.
            assert!(reduction.metrics.collections > 0, "{options:?}");
            assert!(
                reduction.metrics.peak_survivors < 64,
                "{} objects survive a collection under {options:?}",
                reduction.metrics.peak_survivors
            );
        }
        assert_eq!(store.len(), nodes);
    }

    #[test]
    fn a_term_that_grows_by_one_node_a_step_costs_memory_in_proportion() {
        let mut store = TermStore::new();
        // (λx. x x p) (λx. x x p) → (λx. x x p) (λx. x x p) p → …
        let term = parse(&mut store, "(λx. x x p) (λx. x x p)");

        let steps = 1_000;
        let stepped = Stepper::new(Strategy::NormalOrder)
            .reduce(&mut store, term, Fuel::steps(steps))
            .unwrap();
        assert!(!stepped.is_finished());
        assert_eq!(stepped.metrics.beta_steps, steps);
        let size = measure(&store, stepped.term());
        assert_eq!(size.tree_nodes, measure(&store, term).tree_nodes + 2 * steps);
        // Each step rebuilds the spine above the redex, one node per
        // argument gathered so far, and nothing more.
        assert!(stepped.metrics.nodes_created <= steps * (steps + 10));

        for options in MACHINE_OPTIONS {
            // Every argument waits on the stack, and every collection walks
            // the stack: collecting as often as possible gets less fuel.
            let relaxed = options.collection == MACHINE_OPTIONS[0].collection;
            let fuel = if relaxed { 200_000 } else { 5_000 };
            let reduction = machines::normalize(&mut store, term, options, fuel);
            assert!(!reduction.is_finished(), "{options:?}");
            assert_eq!(reduction.metrics.beta_steps, fuel);
            let size = measure(&store, reduction.term());
            assert_eq!(size.tree_nodes, measure(&store, term).tree_nodes + 2 * fuel);
            assert!(size.distinct_nodes as u64 <= fuel + 20);
            assert!(store.has_redex(reduction.term()));
        }
    }

    #[test]
    fn a_term_that_doubles_every_step_stays_small_where_it_is_shared() {
        let mut store = TermStore::new();
        // With L = λx y. x x (y y): L L p → L L (p p) → L L (p p (p p)) → …
        let term = parse(&mut store, "(λx y. x x (y y)) (λx y. x x (y y)) p");

        // Two normal-order steps make one doubling.
        let steps = 2_000;
        let stepped = Stepper::new(Strategy::NormalOrder)
            .reduce(&mut store, term, Fuel::steps(steps))
            .unwrap();
        assert!(!stepped.is_finished());
        let size = measure(&store, stepped.term());
        assert_eq!(size.tree_nodes, u64::MAX, "the tree is far too large to count");
        assert!(size.distinct_nodes as u64 <= steps + 20, "{} nodes", size.distinct_nodes);
        assert!(stepped.metrics.nodes_created <= 8 * steps);
        assert_eq!(stepped.metrics.substitutions, 2 * steps);

        for options in MACHINE_OPTIONS {
            let fuel = 100_000;
            let nodes = store.len();
            let reduction = machines::normalize(&mut store, term, options, fuel);
            assert!(!reduction.is_finished(), "{options:?}");
            assert_eq!(reduction.metrics.beta_steps, fuel);
            let size = measure(&store, reduction.term());
            assert_eq!(size.tree_nodes, u64::MAX);
            assert!(size.distinct_nodes as u64 <= fuel + 20, "{} nodes", size.distinct_nodes);
            // Showing where the machine stopped adds a term of that size to
            // the store and nothing else.
            assert!((store.len() - nodes) as u64 <= fuel + 20, "{options:?}");
            assert!(store.free_depth(reduction.term()) <= store.free_depth(term));
        }
    }
}

mod depth {
    use super::*;

    /// The Church numeral `λf x. f (f (… x))`, built without recursion.
    fn church(store: &mut TermStore, number: u32) -> TermId {
        let function = store.var(Index::new(1));
        let mut body = store.var(Index::ZERO);
        for _ in 0..number {
            body = store.app(function, body);
        }
        store.abs_many(2, body)
    }

    fn identity(store: &mut TermStore) -> TermId {
        let variable = store.var(Index::ZERO);
        store.abs(variable)
    }

    #[test]
    fn the_numeral_one_million_is_its_own_normal_form() {
        with_small_stack(|| {
            let mut store = TermStore::new();
            let numeral = church(&mut store, 1_000_000);
            assert_eq!(measure(&store, numeral).height, 1_000_002);
            for strategy in Strategy::ALL {
                let reduction =
                    Stepper::new(strategy).reduce(&mut store, numeral, Fuel::steps(10)).unwrap();
                assert_eq!(reduction.finished(), Some(numeral), "{strategy:?}");
                assert_eq!(reduction.metrics.beta_steps, 0);
            }
            // The machine takes the numeral apart and reads it back whole.
            for options in MACHINE_OPTIONS {
                let reduction = machines::normalize(&mut store, numeral, options, 10);
                assert_eq!(reduction.finished(), Some(numeral), "{options:?}");
                assert_eq!(reduction.metrics.beta_steps, 0);
            }
        });
    }

    /// `(λf x. f (f (… x))) I`, with `count` uses of `f`: it reduces to
    /// `λx. I (I (… x))` and from there, one identity at a time, to `λx. x`.
    fn identities(store: &mut TermStore, count: u32) -> TermId {
        let numeral = church(store, count);
        let identity = identity(store);
        store.app(numeral, identity)
    }

    #[test]
    fn twenty_thousand_identities_are_removed_one_at_a_time() {
        with_small_stack(|| {
            let count = 20_000;
            let mut store = TermStore::new();
            let term = identities(&mut store, count);
            let identity = identity(&mut store);
            let steps = u64::from(count) + 1;

            let stepped = Stepper::new(Strategy::NormalOrder)
                .reduce(&mut store, term, Fuel::UNLIMITED)
                .unwrap();
            assert_eq!(stepped.finished(), Some(identity));
            assert_eq!(stepped.metrics.beta_steps, steps);
            assert_eq!(stepped.metrics.substitutions, 2 * u64::from(count));

            // The machine keeps every evaluation pending at the deepest
            // point, each waiting for the one inside it.
            for options in MACHINE_OPTIONS {
                let reduction = machines::normalize(&mut store, term, options, steps);
                assert_eq!(reduction.finished(), Some(identity), "{options:?}");
                assert_eq!(reduction.metrics.beta_steps, steps);
            }
        });
    }

    #[test]
    fn a_million_identities_do_not_exhaust_the_host_stack() {
        with_small_stack(|| {
            let count = 1_000_000;
            let mut store = TermStore::new();
            let term = identities(&mut store, count);
            let identity = identity(&mut store);
            let steps = u64::from(count) + 1;

            // The first step of normal order copies the identity to a
            // million places; each later one removes the outermost copy,
            // which is a small rewrite after a large one a million times
            // over. Stopped one step short, a single identity is left.
            let fuel = 1_000_000;
            let stepped = Stepper::new(Strategy::NormalOrder)
                .reduce(&mut store, term, Fuel::steps(fuel))
                .unwrap();
            assert!(!stepped.is_finished());
            assert_eq!(stepped.metrics.beta_steps, fuel);
            // One abstraction, then an application for each identity left.
            assert_eq!(u64::from(measure(&store, stepped.term()).height), steps - fuel + 2);
            let last =
                Stepper::new(Strategy::NormalOrder).step(&mut store, stepped.term()).unwrap();
            assert_eq!(last.map(|step| step.term), Some(identity));

            // The weak strategies stop at the abstraction the first step gives.
            for strategy in [Strategy::CallByName, Strategy::CallByValue] {
                let weak =
                    Stepper::new(strategy).reduce(&mut store, term, Fuel::UNLIMITED).unwrap();
                assert!(weak.is_finished(), "{strategy:?}");
                assert_eq!(weak.metrics.beta_steps, 1);
                assert_eq!(measure(&store, weak.term()).height, count + 2);
            }

            // Applicative order starts at the bottom, a million nodes down,
            // and works its way up from there: it goes down once, not once
            // for every step.
            let mut applicative = Stepper::new(Strategy::ApplicativeOrder);
            let innermost = applicative.reduce(&mut store, term, Fuel::steps(3)).unwrap();
            assert!(!innermost.is_finished());
            assert_eq!(measure(&store, innermost.term()).height, count);
            let rest = applicative.reduce(&mut store, innermost.term(), Fuel::UNLIMITED).unwrap();
            assert_eq!(rest.finished(), Some(identity));
            assert_eq!(rest.metrics.beta_steps, steps - 3);

            // Collecting as often as possible is left to the smaller test
            // above: every collection walks the whole stack of pending work.
            for options in MACHINE_OPTIONS
                .into_iter()
                .filter(|options| options.collection == MACHINE_OPTIONS[0].collection)
            {
                let reduction = machines::normalize(&mut store, term, options, steps);
                assert_eq!(reduction.finished(), Some(identity), "{options:?}");
                assert_eq!(reduction.metrics.beta_steps, steps);
            }

            // Stopped halfway, the machine holds a term half a million deep.
            let half = steps / 2;
            let paused = machines::normalize(&mut store, term, MACHINE_OPTIONS[0], half);
            assert!(!paused.is_finished());
            assert!(measure(&store, paused.term()).height >= count / 2);
            let resumed = machines::normalize(&mut store, paused.term(), MACHINE_OPTIONS[0], steps);
            assert_eq!(resumed.finished(), Some(identity));
            assert_eq!(resumed.metrics.beta_steps, steps - half);
        });
    }

    #[test]
    fn a_redex_under_two_hundred_thousand_binders_is_found_and_contracted() {
        with_small_stack(|| {
            let binders = 200_000;
            let mut store = TermStore::new();
            let identity = identity(&mut store);
            // The variable of the outermost binder, seen from the bottom.
            let outermost = store.var(Index::new(binders - 1));
            let redex = store.app(identity, outermost);
            let term = store.abs_many(binders, redex);
            let expected = store.abs_many(binders, outermost);
            assert!(store.is_closed(term));

            for strategy in Strategy::ALL {
                let reduction =
                    Stepper::new(strategy).reduce(&mut store, term, Fuel::steps(10)).unwrap();
                assert!(reduction.is_finished(), "{strategy:?}");
                if strategy.reduces_everywhere() {
                    assert_eq!(reduction.term(), expected, "{strategy:?}");
                    assert_eq!(reduction.metrics.beta_steps, 1);
                } else {
                    assert_eq!(reduction.term(), term, "{strategy:?} does not look under a binder");
                }
            }
            for options in MACHINE_OPTIONS {
                // Before its only step the machine stands at the bottom, and
                // the term it shows is the term it was given.
                let paused = machines::normalize(&mut store, term, options, 0);
                assert!(!paused.is_finished(), "{options:?}");
                assert_eq!(paused.term(), term, "{options:?}");

                let reduction = machines::normalize(&mut store, term, options, 1);
                assert_eq!(reduction.finished(), Some(expected), "{options:?}");
                assert_eq!(reduction.metrics.beta_steps, 1);
            }
        });
    }

    #[test]
    fn a_function_takes_a_million_arguments() {
        with_small_stack(|| {
            let count = 1_000_000;
            let mut store = TermStore::new();
            let identity = identity(&mut store);
            let p = store.var(Index::new(1));
            let q = store.var(Index::ZERO);
            // I p q q … q → p q q … q, the redex at the far end of the spine.
            let head = store.app(identity, p);
            let term = store.app_many(head, std::iter::repeat_n(q, count));
            let expected = store.app_many(p, std::iter::repeat_n(q, count));

            for strategy in Strategy::ALL {
                let reduction =
                    Stepper::new(strategy).reduce(&mut store, term, Fuel::steps(10)).unwrap();
                assert_eq!(reduction.finished(), Some(expected), "{strategy:?}");
                assert_eq!(reduction.metrics.beta_steps, 1);
            }
            for options in MACHINE_OPTIONS {
                let reduction = machines::normalize(&mut store, term, options, 1);
                assert_eq!(reduction.finished(), Some(expected), "{options:?}");
            }
        });
    }
}

mod indices {
    use super::*;

    /// The free variable with the largest index there is.
    fn last_variable(store: &mut TermStore) -> TermId {
        store.var(Index::MAX)
    }

    #[test]
    fn the_largest_index_passes_through_the_stepper() {
        let mut store = TermStore::new();
        let last = last_variable(&mut store);
        assert_eq!(store.free_depth(last), Depth::MAX);
        let variable = store.var(Index::ZERO);
        let identity = store.abs(variable);
        // (λx. x) v → v and (λx. x x) v → v v: the argument stays where it
        // is, at the root, so its index stays what it is.
        let applied = store.app(identity, last);
        let self_application = store.app(variable, variable);
        let duplicator = store.abs(self_application);
        let duplicated = store.app(duplicator, last);
        let twice = store.app(last, last);
        for strategy in Strategy::ALL {
            let mut stepper = Stepper::new(strategy);
            assert_eq!(
                stepper.reduce(&mut store, last, Fuel::steps(5)).unwrap().finished(),
                Some(last)
            );
            assert_eq!(
                stepper.reduce(&mut store, applied, Fuel::steps(5)).unwrap().finished(),
                Some(last)
            );
            assert_eq!(
                stepper.reduce(&mut store, duplicated, Fuel::steps(5)).unwrap().finished(),
                Some(twice)
            );
        }
    }

    #[test]
    fn an_index_just_inside_the_range_can_still_move_under_a_binder() {
        let mut store = TermStore::new();
        let nearly_last = store.var(Index::new(Index::MAX.get() - 1));
        let last = last_variable(&mut store);
        // (λx. λy. x) v → λy. v, where v is one binder further from home.
        let outer = store.var(Index::new(1));
        let constant = store.abs_many(2, outer);
        let term = store.app(constant, nearly_last);
        let expected = store.abs(last);
        let reduction =
            Stepper::new(Strategy::NormalOrder).reduce(&mut store, term, Fuel::steps(5)).unwrap();
        assert_eq!(reduction.finished(), Some(expected));
    }

    #[test]
    fn moving_the_largest_index_under_a_binder_is_an_error_that_says_where() {
        let mut store = TermStore::new();
        let last = last_variable(&mut store);
        // (λx. λy. x) v → λy. v needs an index one past the largest.
        let outer = store.var(Index::new(1));
        let constant = store.abs_many(2, outer);
        let term = store.app(constant, last);
        let error = Stepper::new(Strategy::NormalOrder).step(&mut store, term).unwrap_err();
        assert_eq!((error.term, error.redex), (term, term));
        assert!(error.to_string().contains("index limit"), "{error}");
    }

    #[test]
    fn a_free_variable_far_out_costs_the_machine_nothing() {
        let mut store = TermStore::new();
        // As if the term stood under half a billion binders, nearly as
        // many as the machine numbers.
        let far = store.var(Index::new(500_000_000));
        let variable = store.var(Index::ZERO);
        let self_application = store.app(variable, variable);
        let duplicator = store.abs(self_application);
        let inner = store.app(duplicator, far);
        // λy. (λx. x x) v → λy. v v
        let far_under_binder = store.var(Index::new(500_000_001));
        let redex = store.app(duplicator, far_under_binder);
        let term = store.abs(redex);
        let twice = store.app(far_under_binder, far_under_binder);
        let expected = store.abs(twice);
        let expected_inner = store.app(far, far);
        for options in MACHINE_OPTIONS {
            let reduction = machines::normalize(&mut store, term, options, 5);
            assert_eq!(reduction.finished(), Some(expected), "{options:?}");
            let reduction = machines::normalize(&mut store, inner, options, 5);
            assert_eq!(reduction.finished(), Some(expected_inner), "{options:?}");
        }
    }

    #[test]
    fn the_machine_refuses_a_term_beyond_its_deepest_level_at_once() {
        let mut store = TermStore::new();
        let last = last_variable(&mut store);
        // One node, but as if under 2^31 - 1 binders, and the machine
        // numbers the binders it works under in 29 bits.
        let error = Machine::new(&store, last, MachineOptions::default()).unwrap_err();
        let message = error.to_string();
        assert!(message.contains("more than the 536870912 the machine numbers"), "{message}");
    }
}
