//! The engines behind one interface: every one of them is run on the
//! same terms and must tell the same story.

use lambda_reduce::CopiedValues;
use lambda_syntax::named;
use lambda_term::{NodeLimit, TermId, TermStore};

use super::*;
use crate::status::ExitStatus;

fn parse(store: &mut TermStore, text: &str) -> TermId {
    named::parse(text, store).unwrap_or_else(|error| panic!("{}", error.render(text)))
}

/// The machine, with the default limit on reading back.
const MACHINE: Selection = Selection::Machine(ReadBackLimit::DEFAULT);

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
    let watch = Watch::every(Interval::new(every).unwrap(), &mut observer);
    let run = task(selection, steps).reduce(&mut store, term, Some(watch)).unwrap();
    (store, run, seen)
}

/// Church two applied to Church two: four, after a few steps on any engine.
const TWO_TWO: &str = "(λf x. f (f x)) (λf x. f (f x))";
const FOUR: &str = "λf x. f (f (f (f x)))";
const OMEGA: &str = "(λx. x x) (λx. x x)";

#[test]
fn the_selections_are_the_machine_every_strategy_and_the_specification() {
    let all = Selection::all(ReadBackLimit::DEFAULT);
    assert_eq!(all.len(), Strategy::ALL.len() + 2);
    assert_eq!(all.first(), Some(&MACHINE));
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
        assert_eq!(selection.read_back().is_some(), selection.engine() == Engine::Machine);
        assert_eq!(selection.default_fuel(), selection.engine().default_fuel());
    }
}

#[test]
fn a_strategy_is_refused_for_an_engine_that_has_one_order() {
    let arguments = |engine, strategy| EngineArguments { engine, strategy, read_back: None };
    assert_eq!(arguments(Engine::Machine, None).selection().unwrap(), MACHINE);
    assert_eq!(
        arguments(Engine::Stepper, None).selection().unwrap(),
        Selection::Stepper(Strategy::NormalOrder)
    );
    assert_eq!(
        arguments(Engine::Stepper, Some(Strategy::CallByValue)).selection().unwrap(),
        Selection::Stepper(Strategy::CallByValue)
    );
    for engine in [Engine::Machine, Engine::Specification] {
        let error = arguments(engine, Some(Strategy::NormalOrder)).selection().unwrap_err();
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
fn a_limit_on_reading_back_is_for_the_machine_alone() {
    let arguments = |engine, strategy, read_back| EngineArguments { engine, strategy, read_back };
    let machine = arguments(Engine::Machine, None, Some(Limit::AtMost(9)));
    assert_eq!(machine.selection().unwrap(), Selection::Machine(ReadBackLimit::steps(9)));
    let unlimited = arguments(Engine::Machine, None, Some(Limit::Unlimited));
    assert_eq!(unlimited.selection().unwrap(), Selection::Machine(ReadBackLimit::UNLIMITED));
    for (engine, strategy) in [(Engine::Stepper, None), (Engine::Specification, None)] {
        let error = arguments(engine, strategy, Some(Limit::AtMost(9))).selection().unwrap_err();
        assert_eq!(error.status(), ExitStatus::Usage);
        assert_eq!(
            error.to_string(),
            format!(
                "--read-back 9 is for the machine, and the engine is the {engine}, whose every \
                 step builds its term; add `--engine machine`"
            )
        );
    }
    // A strategy given to an engine without one is told first.
    let both =
        arguments(Engine::Specification, Some(Strategy::NormalOrder), Some(Limit::AtMost(9)));
    assert!(both.selection().unwrap_err().to_string().starts_with("--strategy normal-order"));
    assert_eq!(read_back_limit(Limit::AtMost(9)), ReadBackLimit::steps(9));
    assert_eq!(read_back_limit(Limit::Unlimited), ReadBackLimit::UNLIMITED);
}

#[test]
fn fuel_and_limits_convert_both_ways() {
    assert_eq!(fuel(Limit::AtMost(7)), Fuel::steps(7));
    assert_eq!(fuel(Limit::Unlimited), Fuel::UNLIMITED);
    assert_eq!(fuel_limit(Fuel::steps(7)), Limit::AtMost(7));
    assert_eq!(fuel_limit(Fuel::UNLIMITED), Limit::Unlimited);
    let machine = Task::new(MACHINE, None);
    assert_eq!(machine.fuel, Engine::Machine.default_fuel());
    assert_eq!(Task::new(MACHINE, Some(Limit::AtMost(3))).fuel, Fuel::steps(3));
}

#[test]
fn a_task_reports_its_engine_its_strategy_its_fuel_and_its_limit_on_reading_back() {
    let stepper = task(Selection::Stepper(Strategy::CallByName), 9);
    assert_eq!(
        stepper.record(&Value::Absent).fields(),
        [
            ("engine".to_owned(), Value::text("stepper")),
            ("strategy".to_owned(), Value::text("call-by-name")),
            ("fuel".to_owned(), Value::Count(9)),
        ]
    );
    let machine = Task { selection: MACHINE, fuel: Fuel::UNLIMITED };
    assert_eq!(
        machine.record(&Value::text("unlimited")).fields(),
        [
            ("engine".to_owned(), Value::text("machine")),
            ("fuel".to_owned(), Value::text("unlimited")),
            ("read_back_limit".to_owned(), Value::Count(ReadBackLimit::DEFAULT.get())),
        ]
    );
    let unlimited = Selection::Machine(ReadBackLimit::UNLIMITED);
    let machine = Task { selection: unlimited, fuel: Fuel::steps(9) };
    assert_eq!(
        machine.record(&Value::Absent).fields(),
        [
            ("engine".to_owned(), Value::text("machine")),
            ("fuel".to_owned(), Value::Count(9)),
            ("read_back_limit".to_owned(), Value::Absent),
        ]
    );
}

#[test]
fn every_engine_that_normalises_arrives_at_the_normal_form() {
    for selection in Selection::all(ReadBackLimit::DEFAULT)
        .into_iter()
        .filter(|engine| engine.reaches_normal_forms())
    {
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
    for selection in Selection::all(ReadBackLimit::DEFAULT) {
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
    for selection in Selection::all(ReadBackLimit::DEFAULT)
        .into_iter()
        .filter(|engine| engine.reaches_normal_forms())
    {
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
    for selection in Selection::all(ReadBackLimit::DEFAULT) {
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
    for selection in Selection::all(ReadBackLimit::DEFAULT)
        .into_iter()
        .filter(|engine| engine.reaches_normal_forms())
    {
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
        if !total.is_multiple_of(4) {
            expected.push(total);
        }
        assert_eq!(counts, expected, "{selection}: the end is seen once");
        assert_eq!(seen.last().map(|observation| observation.term), Some(run.term));
    }
}

#[test]
fn every_term_a_watched_run_sees_reduces_to_the_same_normal_form() {
    for selection in Selection::all(ReadBackLimit::DEFAULT)
        .into_iter()
        .filter(|engine| engine.reaches_normal_forms())
    {
        let (mut store, run, seen) = watched(selection, TWO_TWO, 1_000, 1);
        for observation in seen {
            let again = task(MACHINE, 1_000).reduce(&mut store, observation.term, None).unwrap();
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
    for selection in [MACHINE, Selection::Specification] {
        let (_, _, seen) = watched(selection, TWO_TWO, 100, 1);
        assert!(seen.iter().all(|observation| observation.redex.is_none()), "{selection}");
    }
}

#[test]
fn a_watched_run_out_of_fuel_ends_on_the_term_it_reached() {
    for selection in Selection::all(ReadBackLimit::DEFAULT) {
        let (_, run, seen) = watched(selection, OMEGA, 10, 4);
        assert_eq!(run.ending, Ending::OutOfFuel, "{selection}");
        assert_eq!(run.metrics.beta_steps(), 10, "{selection}");
        let counts: Vec<u64> = seen.iter().map(|observation| observation.beta_steps).collect();
        assert_eq!(counts, [0, 4, 8, 10], "{selection}");
    }
}

#[test]
fn an_observer_that_fails_ends_the_run_with_its_error() {
    for selection in Selection::all(ReadBackLimit::DEFAULT) {
        let mut store = TermStore::new();
        let term = parse(&mut store, OMEGA);
        let mut looks = 0;
        let mut observer = |_: &TermStore, _: &Observation| {
            looks += 1;
            if looks == 3 { Err(Error::usage("enough")) } else { Ok(()) }
        };
        let watch = Watch::every(Interval::EVERY_STEP, &mut observer);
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
    let run = task(MACHINE, 10_000).reduce(&mut store, term, None).unwrap();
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

#[test]
fn the_machine_stops_where_reading_back_runs_out_watched_or_not() {
    let mut store = TermStore::new();
    let term = parse(&mut store, TWO_TWO);
    let full = task(MACHINE, 1_000).reduce(&mut store, term, None).unwrap();
    let Metrics::Machine(metrics) = full.metrics else { panic!("the machine's metrics") };
    let needed = metrics.read_back_steps;
    assert!(needed > 1, "{needed}");
    for (read_back, ending) in [(needed, Ending::Finished), (needed - 1, Ending::OutOfReadBack)] {
        let selection = Selection::Machine(ReadBackLimit::steps(read_back));
        let run = task(selection, 1_000).reduce(&mut store, term, None).unwrap();
        assert_eq!(run.ending, ending, "{read_back}");
        // Watched a beta-step at a time, the limit is still that of the whole run.
        let (_, watched, seen) = watched(selection, TWO_TWO, 1_000, 1);
        assert_eq!(watched.ending, ending, "{read_back}");
        assert_eq!(watched.metrics.beta_steps(), run.metrics.beta_steps());
        assert!(seen.len() > 2);
    }
    // Stopped, the machine has reached a term on the way to the normal form.
    let stopped = Selection::Machine(ReadBackLimit::steps(needed - 1));
    let run = task(stopped, 1_000).reduce(&mut store, term, None).unwrap();
    let rest = task(MACHINE, 1_000).reduce(&mut store, run.term, None).unwrap();
    assert_eq!(rest.term, full.term);
}

/// Runs the machine on `text`, looking every `every` beta-steps at its
/// shared form built with at most `nodes` nodes. A look between two slices
/// is written into a store dropped after it, so every look is copied into
/// a store of its own, returned after the run's.
fn watched_shared(
    text: &str,
    steps: u64,
    every: u64,
    nodes: NodeLimit,
) -> (TermStore, TermStore, Result<Run, Error>, Vec<Observation>) {
    let mut store = TermStore::new();
    let term = parse(&mut store, text);
    let mut looks = TermStore::new();
    let mut seen = Vec::new();
    let mut observer = |looked: &TermStore, observation: &Observation| {
        let term = looks.import(looked, observation.term);
        let redex = observation.redex.map(|redex| looks.import(looked, redex));
        seen.push(Observation { beta_steps: observation.beta_steps, term, redex });
        Ok(())
    };
    let every = Interval::new(every).unwrap();
    let schedule = Schedule::Every(every);
    let watch = Watch {
        schedule,
        form: Form::SharedForm(nodes, CopiedValues::DEFAULT),
        observer: &mut observer,
    };
    let run = task(MACHINE, steps).reduce(&mut store, term, Some(watch));
    (store, looks, run, seen)
}

#[test]
fn the_machine_watched_in_its_shared_form_is_seen_at_the_same_steps_and_ends_the_same() {
    let (mut store, mut looks, run, seen) = watched_shared(TWO_TWO, 1_000, 1, NodeLimit::UNLIMITED);
    let run = run.unwrap();
    let (_, terms, looked) = watched(MACHINE, TWO_TWO, 1_000, 1);
    assert_eq!(run.ending, Ending::Finished);
    assert_eq!(run.metrics.beta_steps(), terms.metrics.beta_steps(), "the form costs no step");
    let counts = |seen: &[Observation]| seen.iter().map(|look| look.beta_steps).collect::<Vec<_>>();
    assert_eq!(counts(&seen), counts(&looked));
    assert_eq!(run.term, parse(&mut store, FOUR));
    // The first look is the term itself and the last the normal form.
    let four = parse(&mut looks, FOUR);
    assert_eq!(seen.first().map(|look| look.term), Some(parse(&mut looks, TWO_TWO)));
    assert_eq!(seen.last().map(|look| look.term), Some(four));
    // Every look is a term that reduces to the same normal form: the
    // shared form is faithful.
    for look in seen {
        let again = task(MACHINE, 1_000).reduce(&mut looks, look.term, None).unwrap();
        assert_eq!(again.term, four, "after {}", look.beta_steps);
    }
}

#[test]
fn a_shared_form_is_smaller_than_the_term_it_stands_for() {
    // After one step the argument, a computation, is shared by four
    // occurrences: read back, it is copied four times. (A small closed
    // value is copied in the shared form too: it holds no work to share.)
    let mut store = TermStore::new();
    let term = parse(&mut store, "(λx. x x x x) ((λa b. b (λc. c a)) (λd. d))");
    let mut last = |form| {
        let mut seen = Vec::new();
        let mut observer = |_: &TermStore, observation: &Observation| {
            seen.push(observation.term);
            Ok(())
        };
        let schedule = Schedule::Every(Interval::EVERY_STEP);
        let watch = Watch { schedule, form, observer: &mut observer };
        let run = task(MACHINE, 1).reduce(&mut store, term, Some(watch)).unwrap();
        assert_eq!(run.ending, Ending::OutOfFuel);
        assert_eq!(seen.last(), Some(&run.term));
        run.term
    };
    let shared = last(Form::SharedForm(NodeLimit::UNLIMITED, CopiedValues::DEFAULT));
    let read_back = last(Form::Term);
    let tree = |term| lambda_term::analysis::measure(&store, term).tree_nodes;
    assert_eq!(tree(read_back), 47, "four copies of eleven nodes, applied");
    assert!(tree(shared) < tree(read_back), "{}", tree(shared));
    // Both stand for the same term.
    let normal = |store: &mut TermStore, term| {
        let run = task(MACHINE, 1_000).reduce(store, term, None).unwrap();
        assert_eq!(run.ending, Ending::Finished);
        run.term
    };
    assert_eq!(normal(&mut store, shared), normal(&mut store, read_back));
}

#[test]
fn a_shared_form_over_its_limit_ends_the_run_with_the_machines_error() {
    let (_, _, run, seen) = watched_shared(OMEGA, 10, 1, NodeLimit::nodes(0));
    let error = run.unwrap_err();
    assert_eq!(error.status(), ExitStatus::Refused, "{error}");
    assert!(error.to_string().contains("more than the limit of 0"), "{error}");
    assert_eq!(seen.len(), 1, "the start is shown, and no look after it");
}

#[test]
fn only_the_machine_has_a_shared_form() {
    for selection in Selection::all(ReadBackLimit::DEFAULT) {
        let form = Form::SharedForm(NodeLimit::UNLIMITED, CopiedValues::DEFAULT);
        assert_eq!(
            form.check(selection).is_ok(),
            selection.engine() == Engine::Machine,
            "{selection}"
        );
        assert!(Form::Term.check(selection).is_ok());
        if selection.engine() == Engine::Machine {
            continue;
        }
        let mut store = TermStore::new();
        let term = parse(&mut store, OMEGA);
        let mut looks = 0;
        let mut observer = |_: &TermStore, _: &Observation| {
            looks += 1;
            Ok(())
        };
        let schedule = Schedule::Every(Interval::EVERY_STEP);
        let watch = Watch { schedule, form, observer: &mut observer };
        let error = task(selection, 10).reduce(&mut store, term, Some(watch)).unwrap_err();
        assert_eq!(error.status(), ExitStatus::Usage);
        assert_eq!(
            error.to_string(),
            format!(
                "the shared form is a form of the machine's state, and the engine is the {}, \
                 whose states are terms; add `--engine machine`",
                selection.engine()
            )
        );
        assert_eq!(looks, 0, "{selection}: refused before anything is shown");
    }
}

/// Runs `selection` on `text` with `fuel`, looking as `schedule` says, and
/// returns the run, or why it failed, and the beta-step counts seen.
fn scheduled(
    selection: Selection,
    text: &str,
    fuel: u64,
    schedule: Schedule,
) -> (Result<Run, Error>, Vec<u64>) {
    let mut store = TermStore::new();
    let term = parse(&mut store, text);
    let mut seen = Vec::new();
    let mut observer = |_: &TermStore, observation: &Observation| {
        seen.push(observation.beta_steps);
        Ok(())
    };
    let watch = Watch { schedule, form: Form::Term, observer: &mut observer };
    let run = task(selection, fuel).reduce(&mut store, term, Some(watch));
    (run, seen)
}

fn evenly(looks: u64, total: Option<u64>) -> Schedule {
    Schedule::Evenly { looks: LookCount::new(looks).unwrap(), total }
}

/// A term that takes many beta-steps on every engine: Church three
/// applied to two, then to the identity, then to itself.
const LONG: &str = "(λf x. f (f (f x))) (λf x. f (f x)) (λy. y) (λz. z)";

#[test]
fn a_list_of_steps_is_seen_where_the_run_reaches_them() {
    for selection in Selection::all(ReadBackLimit::DEFAULT)
        .into_iter()
        .filter(|engine| engine.reaches_normal_forms())
    {
        let (run, _) = scheduled(selection, TWO_TWO, 1_000, Schedule::At(Steps::default()));
        let total = run.unwrap().metrics.beta_steps();
        assert!(total > 3, "{selection}: {total}");
        let steps = Steps::new([3, 1, 3, total + 50]);
        let (run, seen) = scheduled(selection, TWO_TWO, 1_000, Schedule::At(steps));
        assert_eq!(run.unwrap().ending, Ending::Finished);
        assert_eq!(seen, [0, 1, 3, total], "{selection}: the start, the steps and the end");
    }
}

#[test]
fn looks_spread_evenly_are_counted_or_stated_and_are_the_same_either_way() {
    for selection in Selection::all(ReadBackLimit::DEFAULT)
        .into_iter()
        .filter(|engine| engine.reaches_normal_forms())
    {
        let (run, every) =
            scheduled(selection, LONG, 10_000, Schedule::Every(Interval::EVERY_STEP));
        let total = run.unwrap().metrics.beta_steps();
        assert!(total >= 8, "{selection}: {total}");
        let (run, counted) = scheduled(selection, LONG, 10_000, evenly(5, None));
        assert_eq!(run.unwrap().metrics.beta_steps(), total, "{selection}: one run is reported");
        let expected: Vec<u64> = (0..5).map(|look| look * total / 4).collect();
        assert_eq!(counted, expected, "{selection}");
        assert!(counted.iter().all(|step| every.contains(step)));
        let (run, stated) = scheduled(selection, LONG, 10_000, evenly(5, Some(total)));
        assert_eq!(run.unwrap().ending, Ending::Finished);
        assert_eq!(stated, counted, "{selection}");
        // More looks than terms: each term once.
        let (_, dense) = scheduled(selection, LONG, 10_000, evenly(10 * total, None));
        assert_eq!(dense, every, "{selection}");
    }
}

#[test]
fn a_wrong_total_is_an_error_that_names_the_real_one() {
    for selection in Selection::all(ReadBackLimit::DEFAULT)
        .into_iter()
        .filter(|engine| engine.reaches_normal_forms())
    {
        let (run, _) = scheduled(selection, TWO_TWO, 1_000, Schedule::At(Steps::default()));
        let total = run.unwrap().metrics.beta_steps();
        for stated in [total - 1, total + 1, 0, 1_000_000] {
            let (run, _) = scheduled(selection, TWO_TWO, 1_000, evenly(3, Some(stated)));
            let error = run.unwrap_err();
            assert_eq!(error.status(), ExitStatus::Usage);
            assert_eq!(
                error.to_string(),
                format!(
                    "the reduction finished after {total} beta-steps, and {stated} were stated, \
                     over which the looks were spaced; state {total}, or nothing to have them \
                     counted"
                ),
                "{selection}"
            );
        }
    }
}

#[test]
fn a_run_that_stops_short_of_the_total_is_no_error_and_one_that_passes_it_is() {
    for selection in Selection::all(ReadBackLimit::DEFAULT) {
        // Omega never ends: the fuel stops it.
        let (run, seen) = scheduled(selection, OMEGA, 10, evenly(3, Some(100)));
        let run = run.unwrap();
        assert_eq!((run.ending, run.metrics.beta_steps()), (Ending::OutOfFuel, 10));
        assert_eq!(seen, [0, 10], "{selection}: the look at 50 is never reached");
        let (run, _) = scheduled(selection, OMEGA, 10, evenly(3, Some(4)));
        assert_eq!(
            run.unwrap_err().to_string(),
            "the reduction had taken 10 beta-steps, and 4 were stated, over which the looks \
             were spaced; state 10, or nothing to have them counted",
            "{selection}"
        );
        // Counted, the looks are spread over what the fuel allows.
        let (_, seen) = scheduled(selection, OMEGA, 10, evenly(3, None));
        assert_eq!(seen, [0, 5, 10], "{selection}");
    }
}

#[test]
fn the_redex_is_known_wherever_two_looks_are_one_step_apart() {
    let stepper = Selection::Stepper(Strategy::NormalOrder);
    let mut store = TermStore::new();
    let term = parse(&mut store, LONG);
    let mut seen = Vec::new();
    let mut observer = |_: &TermStore, observation: &Observation| {
        seen.push((observation.beta_steps, observation.redex.is_some()));
        Ok(())
    };
    let schedule = Schedule::At(Steps::new([1, 2, 4, 5]));
    let watch = Watch { schedule, form: Form::Term, observer: &mut observer };
    task(stepper, 5).reduce(&mut store, term, Some(watch)).unwrap();
    assert_eq!(seen, [(0, false), (1, true), (2, true), (4, false), (5, true)]);
}

#[test]
fn looks_spread_over_the_shared_form_are_counted_in_that_form() {
    let mut store = TermStore::new();
    let term = parse(&mut store, LONG);
    let mut seen = Vec::new();
    let mut observer = |_: &TermStore, observation: &Observation| {
        seen.push(observation.term);
        Ok(())
    };
    let form = Form::SharedForm(NodeLimit::UNLIMITED, CopiedValues::DEFAULT);
    let watch = Watch { schedule: evenly(3, None), form, observer: &mut observer };
    let run = task(MACHINE, 10_000).reduce(&mut store, term, Some(watch)).unwrap();
    assert_eq!(seen.len(), 3);
    assert_eq!(seen.last(), Some(&run.term));
    // A shared form over its limit fails in the count, before any look.
    let mut looks = 0;
    let mut observer = |_: &TermStore, _: &Observation| {
        looks += 1;
        Ok(())
    };
    let form = Form::SharedForm(NodeLimit::nodes(0), CopiedValues::DEFAULT);
    let watch = Watch { schedule: evenly(3, None), form, observer: &mut observer };
    assert!(task(MACHINE, 3).reduce(&mut store, term, Some(watch)).is_err());
    assert_eq!(looks, 0);
}

/// The distinct subterms of `term`: its nodes as a graph.
fn graph_nodes(store: &TermStore, term: TermId) -> usize {
    let mut seen = std::collections::HashSet::new();
    let mut stack = vec![term];
    while let Some(term) = stack.pop() {
        if seen.insert(term) {
            match store.node(term) {
                lambda_term::Node::Var(_) => {}
                lambda_term::Node::Abs(body) => stack.push(body),
                lambda_term::Node::App(function, argument) => stack.extend([function, argument]),
            }
        }
    }
    seen.len()
}

/// Watching a machine's shared form should cost the memory of one shared
/// form, whatever the number of looks: a timelapse of a real model's
/// pieces takes hundreds of them, each of up to millions of nodes. The
/// run's store only grows, so each look's form is written into a store of
/// its own, dropped after the look.
#[test]
fn watching_the_shared_form_holds_one_look_in_the_store_not_every_look() {
    // Three to the fifth: forms that change at every step.
    let text = "(λf x. f (f (f (f (f x))))) (λf x. f (f (f x)))";
    let mut store = TermStore::new();
    let term = parse(&mut store, text);
    let start = store.len();
    let (mut largest, mut looks) = (0, 0);
    let mut observer = |store: &TermStore, observation: &Observation| {
        largest = largest.max(graph_nodes(store, observation.term));
        looks += 1;
        Ok(())
    };
    let schedule = Schedule::Every(Interval::new(1).unwrap());
    let form = Form::SharedForm(NodeLimit::UNLIMITED, CopiedValues::DEFAULT);
    let watch = Watch { schedule, form, observer: &mut observer };
    task(MACHINE, 100_000).reduce(&mut store, term, Some(watch)).unwrap();
    assert!(looks > 50, "{looks}");
    let added = store.len() - start;
    assert!(
        added <= largest,
        "{looks} looks added {added} nodes to the store, the largest {largest}"
    );
}
