use lambda_syntax::named;
use lambda_term::{Node, TermId, TermStore};

use super::{Step, Stepper, StepperMetrics, Strategy};
use crate::fuel::Fuel;
use crate::reduction::{Outcome, Reducer, Reduction};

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
fn reduce(source: &str, strategy: Strategy, fuel: u64) -> (Reduction<StepperMetrics>, String) {
    let mut store = TermStore::new();
    let term = parse(&mut store, source);
    let reduction = Stepper::new(strategy).reduce(&mut store, term, Fuel::steps(fuel));
    (reduction, print(&store, reduction.term))
}

/// Checks that `strategy` takes `source` to `expected` in exactly `steps`
/// steps and then has nothing left to do.
#[track_caller]
fn assert_reduces(strategy: Strategy, source: &str, steps: u64, expected: &str) {
    let (reduction, result) = reduce(source, strategy, 1_000);
    assert_eq!(reduction.outcome, Outcome::Finished, "{strategy:?} on {source}");
    assert_eq!(result, expected, "{strategy:?} on {source}");
    assert_eq!(reduction.metrics.beta_steps, steps, "{strategy:?} on {source}");
}

/// Whether a term is in weak head normal form: an abstraction, or a variable
/// applied to any arguments at all.
fn is_weak_head_normal(store: &TermStore, term: TermId) -> bool {
    match store.node(term) {
        Node::Var(_) | Node::Abs(_) => true,
        Node::App(function, _) => !store.is_abs(function) && is_weak_head_normal(store, function),
    }
}

/// Whether a term has no redex outside its abstractions: the values and the
/// stuck terms of a strict language.
fn has_no_redex_outside_abstractions(store: &TermStore, term: TermId) -> bool {
    match store.node(term) {
        Node::Var(_) | Node::Abs(_) => true,
        Node::App(function, argument) => {
            !store.is_abs(function)
                && has_no_redex_outside_abstractions(store, function)
                && has_no_redex_outside_abstractions(store, argument)
        }
    }
}

mod steps {
    use super::*;

    #[test]
    fn a_stepper_remembers_its_strategy() {
        for strategy in Strategy::ALL {
            assert_eq!(Stepper::new(strategy).strategy(), strategy);
        }
    }

    #[test]
    fn a_step_reports_the_redex_its_contractum_and_the_copies_made() {
        let source = format!("(λx. x x) ({IDENTITY} {IDENTITY})");
        let mut store = TermStore::new();
        let term = parse(&mut store, &source);
        let argument = parse(&mut store, &format!("{IDENTITY} {IDENTITY}"));
        let identity = parse(&mut store, IDENTITY);

        // Outermost first: the whole term is the redex, and the argument is
        // copied to both occurrences of x.
        let copied = parse(&mut store, &format!("{IDENTITY} {IDENTITY} ({IDENTITY} {IDENTITY})"));
        for strategy in [Strategy::NormalOrder, Strategy::CallByName] {
            let step = Stepper::new(strategy).step(&mut store, term);
            assert_eq!(
                step,
                Some(Step { term: copied, redex: term, contractum: copied, occurrences: 2 }),
                "{strategy:?}"
            );
        }

        // Argument first: the redex is `I I`, and the term around it stays.
        let reduced_argument = parse(&mut store, &format!("(λx. x x) {IDENTITY}"));
        for strategy in [Strategy::ApplicativeOrder, Strategy::CallByValue] {
            let step = Stepper::new(strategy).step(&mut store, term);
            assert_eq!(
                step,
                Some(Step {
                    term: reduced_argument,
                    redex: argument,
                    contractum: identity,
                    occurrences: 1,
                }),
                "{strategy:?}"
            );
        }
    }

    #[test]
    fn a_discarded_argument_is_reported_as_zero_occurrences() {
        let source = format!("(λx. a) {OMEGA}");
        let mut store = TermStore::new();
        let term = parse(&mut store, &source);
        let result = parse(&mut store, "a");
        let step = Stepper::new(Strategy::NormalOrder).step(&mut store, term);
        assert_eq!(
            step,
            Some(Step { term: result, redex: term, contractum: result, occurrences: 0 })
        );
    }

    #[test]
    fn a_step_inside_a_term_rebuilds_the_term_around_the_contractum() {
        let mut store = TermStore::new();
        let term = parse(&mut store, &format!("λz. z ({IDENTITY} (a z)) b"));
        let redex = parse_under(&mut store, &format!("{IDENTITY} (a z)"), &["z"]);
        let contractum = parse_under(&mut store, "a z", &["z"]);
        let after = parse(&mut store, "λz. z (a z) b");
        let step = Stepper::new(Strategy::NormalOrder).step(&mut store, term);
        assert_eq!(step, Some(Step { term: after, redex, contractum, occurrences: 1 }));
        // The term before the step is still there, untouched.
        assert_eq!(print(&store, term), "λc. c ((λd. d) (a c)) b");
    }

    #[test]
    fn a_step_that_changes_nothing_is_still_a_step() {
        // Omega contracts to itself.
        let mut store = TermStore::new();
        let term = parse(&mut store, OMEGA);
        for strategy in Strategy::ALL {
            let step = Stepper::new(strategy).step(&mut store, term);
            assert_eq!(
                step,
                Some(Step { term, redex: term, contractum: term, occurrences: 2 }),
                "{strategy:?}"
            );
        }
    }

    #[test]
    fn there_is_no_step_where_the_strategy_has_no_redex() {
        let mut store = TermStore::new();
        let normal = parse(&mut store, "λf. f (λx. x) a");
        let under_binder = parse(&mut store, &format!("λz. {IDENTITY} z"));
        let in_argument = parse(&mut store, &format!("a ({IDENTITY} b)"));
        for strategy in Strategy::ALL {
            assert_eq!(Stepper::new(strategy).step(&mut store, normal), None, "{strategy:?}");
        }
        for strategy in [Strategy::NormalOrder, Strategy::ApplicativeOrder] {
            assert!(Stepper::new(strategy).step(&mut store, under_binder).is_some());
            assert!(Stepper::new(strategy).step(&mut store, in_argument).is_some());
        }
        for strategy in [Strategy::CallByName, Strategy::CallByValue] {
            assert_eq!(Stepper::new(strategy).step(&mut store, under_binder), None);
        }
        assert_eq!(Stepper::new(Strategy::CallByName).step(&mut store, in_argument), None);
        assert!(Stepper::new(Strategy::CallByValue).step(&mut store, in_argument).is_some());
    }
}

mod strategies {
    use super::*;

    #[test]
    fn a_discarded_diverging_argument_decides_between_the_strategies() {
        let source = format!("(λx. a) {OMEGA}");
        // The lazy strategies never look at the argument.
        for strategy in [Strategy::NormalOrder, Strategy::CallByName] {
            assert_reduces(strategy, &source, 1, "a");
        }
        // The eager ones reduce it first, and it reduces to itself for ever.
        for strategy in [Strategy::ApplicativeOrder, Strategy::CallByValue] {
            let mut store = TermStore::new();
            let term = parse(&mut store, &source);
            let reduction = Stepper::new(strategy).reduce(&mut store, term, Fuel::steps(250));
            assert_eq!(reduction.outcome, Outcome::OutOfFuel, "{strategy:?}");
            assert_eq!(reduction.metrics.beta_steps, 250, "{strategy:?}");
            assert_eq!(reduction.term, term, "{strategy:?}: the term never changes");
            assert_eq!(reduction.finished(), None);
        }
    }

    #[test]
    fn copying_an_unevaluated_argument_costs_normal_order_a_step() {
        let source = format!("(λx. x x) ({IDENTITY} {IDENTITY})");
        // (λx. x x) (I I) → (I I) (I I) → I (I I) → I I → I
        assert_reduces(Strategy::NormalOrder, &source, 4, "λc. c");
        assert_reduces(Strategy::CallByName, &source, 4, "λc. c");
        // (λx. x x) (I I) → (λx. x x) I → I I → I
        assert_reduces(Strategy::ApplicativeOrder, &source, 3, "λc. c");
        assert_reduces(Strategy::CallByValue, &source, 3, "λc. c");
    }

    #[test]
    fn the_full_strategies_stop_only_at_normal_forms() {
        let sources = [
            format!("λz. {IDENTITY} z"),
            format!("a ({IDENTITY} b)"),
            format!("λf. f ({IDENTITY} f) (λx. {IDENTITY} (x a))"),
            format!("(λx. λz. {IDENTITY} x) ({IDENTITY} a)"),
        ];
        for source in &sources {
            for strategy in [Strategy::NormalOrder, Strategy::ApplicativeOrder] {
                assert!(strategy.reduces_everywhere());
                let mut store = TermStore::new();
                let term = parse(&mut store, source);
                let reduction = Stepper::new(strategy).reduce(&mut store, term, Fuel::steps(100));
                assert_eq!(reduction.outcome, Outcome::Finished);
                assert!(store.is_normal(reduction.term), "{strategy:?} on {source}");
            }
        }
        assert_reduces(Strategy::NormalOrder, &sources[2], 2, "λc. c c (λd. d a)");
        assert_reduces(Strategy::ApplicativeOrder, &sources[2], 2, "λc. c c (λd. d a)");
    }

    #[test]
    fn call_by_name_stops_at_weak_head_normal_form() {
        let strategy = Strategy::CallByName;
        // An abstraction is a value, whatever its body holds.
        assert_reduces(strategy, &format!("λz. {IDENTITY} z"), 0, "λc. (λd. d) c");
        // A variable in head position ends the reduction; its arguments are
        // left alone, even when they have no normal form.
        assert_reduces(strategy, &format!("a ({IDENTITY} b)"), 0, "a ((λc. c) b)");
        assert_reduces(strategy, &format!("a {OMEGA}"), 0, "a ((λc. c c) (λc. c c))");
        // Arguments are substituted unevaluated …
        assert_reduces(
            strategy,
            &format!("(λx. λz. {IDENTITY} x) ({IDENTITY} a)"),
            1,
            "λc. (λd. d) ((λd. d) a)",
        );
        // … and stay unevaluated when the head turns out to be a variable.
        assert_reduces(strategy, &format!("{IDENTITY} a ({IDENTITY} b)"), 1, "a ((λc. c) b)");
        // Only the head is reduced, as often as it takes.
        assert_reduces(strategy, &format!("{IDENTITY} {IDENTITY} {IDENTITY} a"), 3, "a");
    }

    #[test]
    fn call_by_value_evaluates_arguments_but_never_enters_an_abstraction() {
        let strategy = Strategy::CallByValue;
        assert_reduces(strategy, &format!("λz. {IDENTITY} z"), 0, "λc. (λd. d) c");
        // The argument is evaluated before it is passed; the body the
        // function returns is not touched.
        assert_reduces(
            strategy,
            &format!("(λx. λz. {IDENTITY} x) ({IDENTITY} a)"),
            2,
            "λc. (λd. d) a",
        );
        // An abstraction passed as an argument is passed as it is.
        assert_reduces(strategy, &format!("{IDENTITY} (λz. {IDENTITY} z)"), 1, "λc. (λd. d) c");
        // The arguments of a variable are evaluated as well: the result has
        // no redex outside abstractions.
        assert_reduces(
            strategy,
            &format!("a ({IDENTITY} b) (λz. {IDENTITY} z)"),
            1,
            "a b (λc. (λd. d) c)",
        );
        // A redex whose argument is stuck on a variable is contracted all
        // the same, once the argument has nothing left to do.
        assert_reduces(strategy, &format!("(λx. x x) (a ({IDENTITY} b))"), 2, "a b (a b)");
    }

    #[test]
    fn call_by_value_goes_left_to_right() {
        let mut store = TermStore::new();
        let term = parse(&mut store, &format!("{IDENTITY} a ({IDENTITY} b) ({IDENTITY} a)"));
        let mut contracted = Vec::new();
        let reduction = Stepper::new(Strategy::CallByValue).reduce_observed(
            &mut store,
            term,
            Fuel::steps(10),
            |store, step| contracted.push(print(store, step.redex)),
        );
        assert_eq!(contracted, ["(λc. c) a", "(λc. c) b", "(λc. c) a"]);
        assert_eq!(print(&store, reduction.term), "a b a");
    }

    #[test]
    fn what_a_weak_strategy_returns_is_its_notion_of_a_value() {
        let sources = [
            format!("{IDENTITY} (λz. {IDENTITY} z) a"),
            format!("(λx. λz. {IDENTITY} x) ({IDENTITY} a)"),
            format!("(λf. f ({IDENTITY} a)) (λy. λz. {IDENTITY} y)"),
            format!("a ({IDENTITY} b) ({IDENTITY} {IDENTITY})"),
            format!("(λx. x ({IDENTITY} x)) a"),
            format!("(λx. x x) ({IDENTITY} {IDENTITY}) ({IDENTITY} a) b"),
        ];
        let mut strictly_weak = 0;
        for source in &sources {
            let mut store = TermStore::new();
            let term = parse(&mut store, source);

            let by_name =
                Stepper::new(Strategy::CallByName).reduce(&mut store, term, Fuel::steps(100));
            assert_eq!(by_name.outcome, Outcome::Finished, "{source}");
            assert!(is_weak_head_normal(&store, by_name.term), "{source}");

            let by_value =
                Stepper::new(Strategy::CallByValue).reduce(&mut store, term, Fuel::steps(100));
            assert_eq!(by_value.outcome, Outcome::Finished, "{source}");
            assert!(has_no_redex_outside_abstractions(&store, by_value.term), "{source}");
            // Every such term is also in weak head normal form.
            assert!(is_weak_head_normal(&store, by_value.term), "{source}");

            // Neither result need be normal, but both normalise to what the
            // term normalises to.
            let normal =
                Stepper::new(Strategy::NormalOrder).reduce(&mut store, term, Fuel::steps(100));
            for weak in [by_name, by_value] {
                strictly_weak += usize::from(store.has_redex(weak.term));
                let finished = Stepper::new(Strategy::NormalOrder).reduce(
                    &mut store,
                    weak.term,
                    Fuel::steps(100),
                );
                assert_eq!(finished.finished(), normal.finished(), "{source}");
            }
        }
        assert!(strictly_weak >= 4, "the examples must show results that are not normal");
    }
}

mod runs {
    use super::*;

    #[test]
    fn zero_fuel_performs_no_step() {
        let mut store = TermStore::new();
        let reducible = parse(&mut store, &format!("{IDENTITY} a"));
        let normal = parse(&mut store, "λx. x a");
        for strategy in Strategy::ALL {
            let mut stepper = Stepper::new(strategy);
            let stopped = stepper.reduce(&mut store, reducible, Fuel::steps(0));
            assert_eq!(stopped.outcome, Outcome::OutOfFuel, "{strategy:?}");
            assert_eq!(stopped.term, reducible);
            assert_eq!(stopped.metrics, StepperMetrics::default());
            // A term with nothing to do is finished, fuel or no fuel.
            let finished = stepper.reduce(&mut store, normal, Fuel::steps(0));
            assert_eq!(finished.finished(), Some(normal), "{strategy:?}");
        }
    }

    #[test]
    fn fuel_for_exactly_the_steps_needed_is_enough() {
        let source = format!("(λx. x x) ({IDENTITY} {IDENTITY})");
        let (exact, result) = reduce(&source, Strategy::NormalOrder, 4);
        assert_eq!(exact.outcome, Outcome::Finished);
        assert_eq!(exact.metrics.beta_steps, 4);
        assert_eq!(result, "λc. c");

        let (short, result) = reduce(&source, Strategy::NormalOrder, 3);
        assert_eq!(short.outcome, Outcome::OutOfFuel);
        assert_eq!(short.metrics.beta_steps, 3);
        assert_eq!(result, "(λc. c) (λc. c)", "the term as it stood when the fuel ran out");
    }

    #[test]
    fn every_amount_of_fuel_buys_exactly_that_many_steps() {
        let source = format!("(λx. x x x) ({IDENTITY} {IDENTITY} {IDENTITY})");
        for strategy in Strategy::ALL {
            let (whole, _) = reduce(&source, strategy, 1_000);
            assert_eq!(whole.outcome, Outcome::Finished);
            let needed = whole.metrics.beta_steps;
            assert!(needed >= 5, "{strategy:?} needs {needed} steps");
            for fuel in 0..needed {
                let (part, _) = reduce(&source, strategy, fuel);
                assert_eq!(part.outcome, Outcome::OutOfFuel, "{strategy:?} with {fuel}");
                assert_eq!(part.metrics.beta_steps, fuel, "{strategy:?} with {fuel}");
            }
            let (exact, _) = reduce(&source, strategy, needed);
            assert_eq!(exact.outcome, Outcome::Finished, "{strategy:?}");
        }
    }

    #[test]
    fn a_run_can_be_continued_from_where_the_fuel_ran_out() {
        let source = format!("(λx. x x x) ({IDENTITY} {IDENTITY} {IDENTITY})");
        for strategy in Strategy::ALL {
            let mut store = TermStore::new();
            let term = parse(&mut store, &source);
            let mut stepper = Stepper::new(strategy);
            let whole = stepper.reduce(&mut store, term, Fuel::steps(1_000));

            let mut current = term;
            let mut steps = 0;
            loop {
                let part = stepper.reduce(&mut store, current, Fuel::steps(2));
                steps += part.metrics.beta_steps;
                current = part.term;
                if part.outcome == Outcome::Finished {
                    break;
                }
                assert_eq!(part.metrics.beta_steps, 2);
            }
            assert_eq!(current, whole.term, "{strategy:?}");
            assert_eq!(steps, whole.metrics.beta_steps, "{strategy:?}");
        }
    }

    #[test]
    fn the_observer_sees_every_intermediate_term_in_order() {
        let mut store = TermStore::new();
        let term = parse(&mut store, &format!("(λx. x x) ({IDENTITY} {IDENTITY})"));
        let mut seen = Vec::new();
        let reduction = Stepper::new(Strategy::NormalOrder).reduce_observed(
            &mut store,
            term,
            Fuel::steps(100),
            |store, step| seen.push((print(store, step.redex), print(store, step.term))),
        );
        let expected = [
            ("(λc. c c) ((λc. c) (λc. c))", "(λc. c) (λc. c) ((λc. c) (λc. c))"),
            ("(λc. c) (λc. c)", "(λc. c) ((λc. c) (λc. c))"),
            ("(λc. c) ((λc. c) (λc. c))", "(λc. c) (λc. c)"),
            ("(λc. c) (λc. c)", "λc. c"),
        ];
        let seen: Vec<(&str, &str)> =
            seen.iter().map(|(redex, term)| (redex.as_str(), term.as_str())).collect();
        assert_eq!(seen, expected);
        assert_eq!(reduction.metrics.beta_steps, 4);
    }

    #[test]
    fn observed_steps_chain_from_the_term_to_the_result() {
        let source = format!("(λf. f (f a)) (λy. {IDENTITY} y b) ({IDENTITY} b)");
        for strategy in Strategy::ALL {
            let mut store = TermStore::new();
            let term = parse(&mut store, &source);
            let mut steps: Vec<Step> = Vec::new();
            let reduction = Stepper::new(strategy).reduce_observed(
                &mut store,
                term,
                Fuel::steps(100),
                |store, step| {
                    assert!(store.is_redex(step.redex), "every step contracts a redex");
                    steps.push(*step);
                },
            );
            assert_eq!(reduction.outcome, Outcome::Finished, "{strategy:?}");
            assert_eq!(steps.len() as u64, reduction.metrics.beta_steps);
            assert_eq!(steps.last().map(|step| step.term), Some(reduction.term));
            let occurrences: u64 = steps.iter().map(|step| step.occurrences).sum();
            assert_eq!(occurrences, reduction.metrics.substitutions);

            // Replaying the run one step at a time gives the same steps.
            let mut stepper = Stepper::new(strategy);
            let mut current = term;
            for step in &steps {
                assert_eq!(stepper.step(&mut store, current), Some(*step), "{strategy:?}");
                current = step.term;
            }
            assert_eq!(stepper.step(&mut store, current), None);
        }
    }

    #[test]
    fn the_observer_is_not_called_when_nothing_happens() {
        let mut store = TermStore::new();
        let normal = parse(&mut store, "λx. x a");
        let reducible = parse(&mut store, &format!("{IDENTITY} a"));
        let mut calls = 0;
        let mut stepper = Stepper::new(Strategy::NormalOrder);
        stepper.reduce_observed(&mut store, normal, Fuel::steps(10), |_, _| calls += 1);
        stepper.reduce_observed(&mut store, reducible, Fuel::steps(0), |_, _| calls += 1);
        assert_eq!(calls, 0);
    }

    #[test]
    fn reducing_through_the_trait_is_reducing_unobserved() {
        let source = format!("(λx. x x) ({IDENTITY} {IDENTITY}) ({IDENTITY} a)");
        for strategy in Strategy::ALL {
            let mut store = TermStore::new();
            let term = parse(&mut store, &source);
            let through_trait =
                Reducer::reduce(&mut Stepper::new(strategy), &mut store, term, Fuel::steps(3));
            let direct =
                Stepper::new(strategy).reduce_observed(&mut store, term, Fuel::steps(3), |_, _| {});
            assert_eq!(through_trait.term, direct.term);
            assert_eq!(through_trait.outcome, direct.outcome);
            assert_eq!(through_trait.metrics.beta_steps, direct.metrics.beta_steps);
            assert_eq!(through_trait.metrics.substitutions, direct.metrics.substitutions);
        }
    }

    #[test]
    fn a_stepper_serves_one_term_after_another() {
        let first = format!("(λx. x x) ({IDENTITY} {IDENTITY})");
        let second = format!("a ({IDENTITY} b) (λz. {IDENTITY} z)");
        for strategy in Strategy::ALL {
            let mut store = TermStore::new();
            let terms = [parse(&mut store, &first), parse(&mut store, &second)];
            let fresh: Vec<_> = terms
                .iter()
                .map(|&term| Stepper::new(strategy).reduce(&mut store, term, Fuel::steps(100)))
                .collect();
            let mut reused = Stepper::new(strategy);
            for _ in 0..2 {
                for (term, fresh) in terms.iter().zip(&fresh) {
                    let again = reused.reduce(&mut store, *term, Fuel::steps(100));
                    assert_eq!(again.term, fresh.term, "{strategy:?}");
                    assert_eq!(again.metrics.beta_steps, fresh.metrics.beta_steps);
                }
            }
        }
    }

    #[test]
    fn a_stepper_may_move_from_one_store_to_another() {
        // Handles mean different terms in different stores. In the first
        // store the third node is the normal term `b a`; in the second it is
        // the redex `I b`. What a stepper learned about the one must not be
        // held against the other.
        for strategy in Strategy::ALL {
            let mut stepper = Stepper::new(strategy);

            let mut first = TermStore::new();
            let stuck = parse(&mut first, "b a");
            assert_eq!(stepper.reduce(&mut first, stuck, Fuel::steps(10)).finished(), Some(stuck));

            let mut second = TermStore::new();
            let redex = parse(&mut second, &format!("{IDENTITY} b"));
            assert_eq!(stuck, redex, "the two terms have the same handle, each in its store");
            let reduction = stepper.reduce(&mut second, redex, Fuel::steps(10));
            assert_eq!(reduction.outcome, Outcome::Finished, "{strategy:?}");
            assert_eq!(reduction.metrics.beta_steps, 1, "{strategy:?}");
            assert_eq!(print(&second, reduction.term), "b", "{strategy:?}");

            // The same through single steps.
            let mut stepper = Stepper::new(strategy);
            assert_eq!(stepper.step(&mut first, stuck), None);
            assert!(stepper.step(&mut second, redex).is_some(), "{strategy:?}");
        }
    }
}
