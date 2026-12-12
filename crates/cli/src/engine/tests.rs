//! The engines behind one interface: every one of them is run on the
//! same terms and must tell the same story.

use lambda_syntax::named;
use lambda_term::{TermId, TermStore};

use super::*;
use crate::status::ExitStatus;

fn parse(store: &mut TermStore, text: &str) -> TermId {
    named::parse(text, store).unwrap_or_else(|error| panic!("{}", error.render(text)))
}

fn task(selection: Selection, steps: u64) -> Task {
    Task { selection, fuel: Fuel::steps(steps) }
}

/// Runs `selection` on `text`, looking every `every` beta-steps, and
/// returns the run with the beta-step counts and terms that were seen.
fn watched(
    selection: Selection,
    text: &str,
    steps: u64,
    every: u64,
) -> (TermStore, Run, Vec<Observation>) {
    let mut store = TermStore::new();
    let term = parse(&mut store, text);
    let mut seen = Vec::new();
    let mut observer = |_: &TermStore, observation: &Observation| {
        seen.push(*observation);
        Ok(())
    };
    let watch = Watch { every: Interval::new(every).unwrap(), observer: &mut observer };
    let run = task(selection, steps).reduce(&mut store, term, Some(watch)).unwrap();
    (store, run, seen)
}

/// Church two applied to Church two: four, after a few steps on any engine.
const TWO_TWO: &str = "(λf x. f (f x)) (λf x. f (f x))";
const FOUR: &str = "λf x. f (f (f (f x)))";
const OMEGA: &str = "(λx. x x) (λx. x x)";

#[test]
fn the_selections_are_the_machine_every_strategy_and_the_specification() {
    let all = Selection::all();
    assert_eq!(all.len(), StrategyName::ALL.len() + 2);
    assert_eq!(all.first(), Some(&Selection::Machine));
    assert_eq!(all.last(), Some(&Selection::Specification));
    let names: Vec<String> = all.iter().map(ToString::to_string).collect();
    assert_eq!(
        names,
        [
            "machine",
            "stepper normal-order",
            "stepper applicative-order",
            "stepper call-by-name",
            "stepper call-by-value",
            "specification"
        ]
    );
    for selection in all {
        assert_eq!(selection.strategy().is_some(), selection.engine() == Engine::Stepper);
        assert_eq!(selection.default_fuel(), selection.engine().default_fuel());
    }
}

#[test]
fn a_strategy_is_refused_for_an_engine_that_has_one_order() {
    let arguments = |engine, strategy| EngineArguments { engine, strategy };
    assert_eq!(arguments(Engine::Machine, None).selection().unwrap(), Selection::Machine);
    assert_eq!(
        arguments(Engine::Stepper, None).selection().unwrap(),
        Selection::Stepper(Strategy::NormalOrder)
    );
    assert_eq!(
        arguments(Engine::Stepper, Some(StrategyName::CallByValue)).selection().unwrap(),
        Selection::Stepper(Strategy::CallByValue)
    );
    for engine in [Engine::Machine, Engine::Specification] {
        let error = arguments(engine, Some(StrategyName::NormalOrder)).selection().unwrap_err();
        assert_eq!(error.status(), ExitStatus::Usage);
        assert_eq!(
            error.to_string(),
            format!(
                "--strategy normal-order is for the stepper, and the engine is the {engine}, \
                 which has one order of its own; add `--engine stepper`"
            )
        );
    }
}

#[test]
fn fuel_and_limits_convert_both_ways() {
    assert_eq!(fuel(Limit::AtMost(7)), Fuel::steps(7));
    assert_eq!(fuel(Limit::Unlimited), Fuel::UNLIMITED);
    assert_eq!(fuel_limit(Fuel::steps(7)), Limit::AtMost(7));
    assert_eq!(fuel_limit(Fuel::UNLIMITED), Limit::Unlimited);
    let machine = Task::new(Selection::Machine, None);
    assert_eq!(machine.fuel, Engine::Machine.default_fuel());
    assert_eq!(Task::new(Selection::Machine, Some(Limit::AtMost(3))).fuel, Fuel::steps(3));
}

#[test]
fn a_task_reports_its_engine_its_strategy_and_its_fuel() {
    let stepper = task(Selection::Stepper(Strategy::CallByName), 9);
    assert_eq!(
        stepper.record(Value::Absent).fields(),
        [
            ("engine".to_owned(), Value::text("stepper")),
            ("strategy".to_owned(), Value::text("call-by-name")),
            ("fuel".to_owned(), Value::Count(9)),
        ]
    );
    let machine = Task { selection: Selection::Machine, fuel: Fuel::UNLIMITED };
    assert_eq!(
        machine.record(Value::text("unlimited")).fields(),
        [
            ("engine".to_owned(), Value::text("machine")),
            ("fuel".to_owned(), Value::text("unlimited")),
        ]
    );
}

#[test]
fn every_engine_that_normalises_arrives_at_the_normal_form() {
    for selection in Selection::all().into_iter().filter(|engine| engine.reaches_normal_forms()) {
        let mut store = TermStore::new();
        let term = parse(&mut store, TWO_TWO);
        let expected = parse(&mut store, FOUR);
        let run = task(selection, 1_000).reduce(&mut store, term, None).unwrap();
        assert_eq!(run.ending, Ending::Finished, "{selection}");
        assert_eq!(run.term, expected, "{selection}");
        assert!(run.metrics.beta_steps() > 0, "{selection}");
        assert_eq!(
            run.metrics.record().fields()[0],
            ("beta_steps".to_owned(), Value::Count(run.metrics.beta_steps())),
            "{selection}"
        );
    }
}

#[test]
fn the_weak_strategies_stop_at_a_lambda() {
    for strategy in [Strategy::CallByName, Strategy::CallByValue] {
        let selection = Selection::Stepper(strategy);
        assert!(!selection.reaches_normal_forms());
        let mut store = TermStore::new();
        let term = parse(&mut store, "(λx y. (λz. z) x) (λa. a)");
        let weak = parse(&mut store, "λy. (λz. z) (λa. a)");
        let run = task(selection, 1_000).reduce(&mut store, term, None).unwrap();
        assert_eq!((run.ending, run.term), (Ending::Finished, weak), "{selection}");
    }
}

#[test]
fn every_engine_stops_when_the_fuel_is_used_up() {
    for selection in Selection::all() {
        let mut store = TermStore::new();
        let term = parse(&mut store, OMEGA);
        let run = task(selection, 25).reduce(&mut store, term, None).unwrap();
        assert_eq!(run.ending, Ending::OutOfFuel, "{selection}");
        assert_eq!(run.metrics.beta_steps(), 25, "{selection}");
        // Omega reduces to itself.
        assert_eq!(run.term, term, "{selection}");
    }
}

#[test]
fn fuel_that_is_exactly_enough_finishes_and_one_step_less_does_not() {
    for selection in Selection::all().into_iter().filter(|engine| engine.reaches_normal_forms()) {
        let mut store = TermStore::new();
        let term = parse(&mut store, TWO_TWO);
        let needed = task(selection, 1_000).reduce(&mut store, term, None).unwrap().metrics;
        let needed = needed.beta_steps();
        let exact = task(selection, needed).reduce(&mut store, term, None).unwrap();
        assert_eq!(exact.ending, Ending::Finished, "{selection}");
        let short = task(selection, needed - 1).reduce(&mut store, term, None).unwrap();
        assert_eq!(short.ending, Ending::OutOfFuel, "{selection}");
        assert_eq!(short.metrics.beta_steps(), needed - 1, "{selection}");
    }
}

#[test]
fn no_fuel_at_all_finishes_only_a_term_with_nothing_to_do() {
    for selection in Selection::all() {
        let mut store = TermStore::new();
        let normal = parse(&mut store, "λx. x");
        let run = task(selection, 0).reduce(&mut store, normal, None).unwrap();
        assert_eq!((run.ending, run.term), (Ending::Finished, normal), "{selection}");
        let redex = parse(&mut store, "(λx. x) (λx. x)");
        let run = task(selection, 0).reduce(&mut store, redex, None).unwrap();
        assert_eq!((run.ending, run.term), (Ending::OutOfFuel, redex), "{selection}");
        assert_eq!(run.metrics.beta_steps(), 0, "{selection}");
    }
}

#[test]
fn a_watched_run_sees_the_start_every_interval_and_the_end() {
    for selection in Selection::all().into_iter().filter(|engine| engine.reaches_normal_forms()) {
        let mut store = TermStore::new();
        let term = parse(&mut store, TWO_TWO);
        let unwatched = task(selection, 1_000).reduce(&mut store, term, None).unwrap();
        let total = unwatched.metrics.beta_steps();

        let (_, run, seen) = watched(selection, TWO_TWO, 1_000, 1);
        assert_eq!(run.ending, Ending::Finished, "{selection}");
        assert_eq!(run.metrics.beta_steps(), total, "{selection}: watching changes no count");
        let counts: Vec<u64> = seen.iter().map(|observation| observation.beta_steps).collect();
        assert_eq!(counts, (0..=total).collect::<Vec<_>>(), "{selection}");
        assert_eq!(seen.last().map(|observation| observation.term), Some(run.term));

        let (_, run, seen) = watched(selection, TWO_TWO, 1_000, 4);
        let counts: Vec<u64> = seen.iter().map(|observation| observation.beta_steps).collect();
        let mut expected: Vec<u64> = (0..=total).step_by(4).collect();
        if total % 4 != 0 {
            expected.push(total);
        }
        assert_eq!(counts, expected, "{selection}: the end is seen once");
        assert_eq!(seen.last().map(|observation| observation.term), Some(run.term));
    }
}

#[test]
fn every_term_a_watched_run_sees_reduces_to_the_same_normal_form() {
    for selection in Selection::all().into_iter().filter(|engine| engine.reaches_normal_forms()) {
        let (mut store, run, seen) = watched(selection, TWO_TWO, 1_000, 1);
        for observation in seen {
            let again =
                task(Selection::Machine, 1_000).reduce(&mut store, observation.term, None).unwrap();
            assert_eq!(again.term, run.term, "{selection} after {}", observation.beta_steps);
        }
    }
}

#[test]
fn only_the_stepper_at_every_step_knows_the_redex() {
    let stepper = Selection::Stepper(Strategy::NormalOrder);
    let (store, _, seen) = watched(stepper, "(λx. x) ((λy. y) (λz. z))", 100, 1);
    assert_eq!(seen.len(), 3);
    assert_eq!(seen[0].redex, None, "nothing led to the first term");
    // Normal order contracts the outer redex first: the whole term.
    assert_eq!(seen[1].redex, Some(seen[0].term));
    assert_eq!(seen[2].redex, Some(seen[1].term));
    assert!(store.is_normal(seen[2].term));

    let (_, _, seen) = watched(stepper, "(λx. x) ((λy. y) (λz. z))", 100, 2);
    assert!(seen.iter().all(|observation| observation.redex.is_none()), "two steps, no one redex");
    for selection in [Selection::Machine, Selection::Specification] {
        let (_, _, seen) = watched(selection, TWO_TWO, 100, 1);
        assert!(seen.iter().all(|observation| observation.redex.is_none()), "{selection}");
    }
}

#[test]
fn a_watched_run_out_of_fuel_ends_on_the_term_it_reached() {
    for selection in Selection::all() {
        let (_, run, seen) = watched(selection, OMEGA, 10, 4);
        assert_eq!(run.ending, Ending::OutOfFuel, "{selection}");
        assert_eq!(run.metrics.beta_steps(), 10, "{selection}");
        let counts: Vec<u64> = seen.iter().map(|observation| observation.beta_steps).collect();
        assert_eq!(counts, [0, 4, 8, 10], "{selection}");
    }
}

#[test]
fn an_observer_that_fails_ends_the_run_with_its_error() {
    for selection in Selection::all() {
        let mut store = TermStore::new();
        let term = parse(&mut store, OMEGA);
        let mut looks = 0;
        let mut observer = |_: &TermStore, _: &Observation| {
            looks += 1;
            if looks == 3 { Err(Error::usage("enough")) } else { Ok(()) }
        };
        let watch = Watch { every: Interval::EVERY_STEP, observer: &mut observer };
        let error = task(selection, 1_000).reduce(&mut store, term, Some(watch)).unwrap_err();
        assert_eq!(error.to_string(), "enough", "{selection}");
        assert_eq!(looks, 3, "{selection}: nothing is shown after the failure");
    }
}

#[test]
fn the_specification_refuses_a_term_that_is_too_large_for_it() {
    // The identity applied to itself until the term is just over the limit.
    let mut store = TermStore::new();
    let identity = parse(&mut store, "λx. x");
    let mut term = identity;
    let mut nodes = 2;
    while nodes <= 2_000 {
        term = store.app(term, identity);
        nodes += 3;
    }
    let measured = lambda_term::analysis::measure(&store, term).tree_nodes;
    assert_eq!(measured, 2_003);
    let error = task(Selection::Specification, 10).reduce(&mut store, term, None).unwrap_err();
    assert_eq!(error.status(), ExitStatus::Refused);
    assert_eq!(
        error.to_string(),
        format!(
            "the term has {measured} nodes, and the specification is run on at most 2000; \
             the other engines have no such bound"
        )
    );
    // The other engines take it.
    let run = task(Selection::Machine, 10_000).reduce(&mut store, term, None).unwrap();
    assert_eq!((run.ending, run.term), (Ending::Finished, identity));
}

#[test]
fn the_specification_stops_at_the_last_term_within_its_bound_when_the_term_outgrows_it() {
    // (λx. x x x) (λx. x x x) gains a copy of the function at every step.
    let mut store = TermStore::new();
    let term = parse(&mut store, "(λx. x x x) (λx. x x x)");
    let run = task(Selection::Specification, 100_000).reduce(&mut store, term, None).unwrap();
    let Ending::Outgrown { nodes, limit } = run.ending else {
        panic!("{:?}", run.ending);
    };
    assert_eq!(limit, 2_000);
    assert!(nodes > limit);
    let beta_steps = run.metrics.beta_steps();
    assert!(beta_steps > 0 && beta_steps < 1_000, "{beta_steps}");
    // The term it stopped at is within the bound, and it is the term the
    // stepper reaches in normal order after as many steps: the run is
    // faithful as far as it went.
    assert!(lambda_term::analysis::measure(&store, run.term).tree_nodes <= limit);
    let stepper = Selection::Stepper(Strategy::NormalOrder);
    let stepped = task(stepper, beta_steps).reduce(&mut store, term, None).unwrap();
    assert_eq!((stepped.ending, stepped.term), (Ending::OutOfFuel, run.term));
}

#[test]
fn a_watcher_of_the_specification_sees_the_term_it_stopped_at_last() {
    let (_, run, seen) = watched(Selection::Specification, "(λx. x x x) (λx. x x x)", 100_000, 50);
    assert!(matches!(run.ending, Ending::Outgrown { .. }));
    let last = seen.last().expect("the run was watched");
    assert_eq!((last.beta_steps, last.term), (run.metrics.beta_steps(), run.term));
}

#[test]
fn the_specification_takes_a_term_as_deep_as_its_limit_allows() {
    // Two thousand nodes in one spine: as deep as a term it accepts can be.
    let mut store = TermStore::new();
    let mut term = parse(&mut store, "λx. x");
    for _ in 0..1_997 {
        term = store.abs(term);
    }
    let run = task(Selection::Specification, 10).reduce(&mut store, term, None).unwrap();
    assert_eq!((run.ending, run.term), (Ending::Finished, term));
}
