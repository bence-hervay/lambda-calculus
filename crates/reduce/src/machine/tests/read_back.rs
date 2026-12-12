//! Reading back: what its steps count, how their limit stops a run, and
//! that a run stopped and continued ends as one that was not stopped.

use lambda_corpus::{Expectation, Origin, SUITES, Suite};

use super::*;

/// Fuel for a case with a normal form: the longest takes a few thousand
/// beta-steps.
const FUEL: u64 = 20_000;

/// Fuel for a case that diverges.
const DIVERGENCE_FUEL: u64 = 500;

/// The most points of a run at which it is stopped, for each case.
const STOPS: u64 = 48;

/// A case of the corpus, put into a store of its own.
struct Loaded {
    store: TermStore,
    term: TermId,
    fuel: Fuel,
    name: String,
}

/// Every case of the suites of `origin`, each in a store of its own.
fn corpus(origin: Origin) -> impl Iterator<Item = Loaded> {
    SUITES.iter().filter(move |suite| suite.origin() == origin).flat_map(Suite::cases).map(|case| {
        let case = case.unwrap_or_else(|error| panic!("{error}"));
        let mut store = TermStore::new();
        let decoded = case.decode(&mut store).unwrap_or_else(|error| panic!("{error}"));
        let fuel = match decoded.expectation {
            Expectation::NormalForm(_) => FUEL,
            Expectation::Diverges => DIVERGENCE_FUEL,
        };
        let name = format!("{} {}", case.suite(), case.name());
        Loaded { store, term: decoded.term, fuel: Fuel::steps(fuel), name }
    })
}

/// Every case of the corpus.
fn every_case() -> impl Iterator<Item = Loaded> {
    corpus(Origin::HandWritten).chain(corpus(Origin::External))
}

/// All that can be seen of a run: how it ended, what it cost and how many
/// nodes it added to the store.
#[derive(PartialEq, Eq, Debug)]
struct Seen {
    outcome: Outcome,
    metrics: MachineMetrics,
    added: usize,
}

/// Runs `term` in `store` on a fresh machine, without a limit on reading
/// back.
fn seen(store: &mut TermStore, term: TermId, fuel: Fuel, options: MachineOptions) -> Seen {
    let before = store.len();
    let mut machine = Machine::new(store, term, options).unwrap();
    let outcome = machine.run(store, fuel, ReadBackLimit::UNLIMITED).unwrap();
    Seen { outcome, metrics: *machine.metrics(), added: store.len() - before }
}

/// Runs `term` in `store` on a fresh machine, first with `first` steps of
/// reading back and then without a limit, each time with the fuel the
/// whole run would have had left. Returns what the whole run shows, and the
/// machine.
fn seen_stopped_at(
    store: &mut TermStore,
    term: TermId,
    fuel: Fuel,
    options: MachineOptions,
    first: u64,
) -> (Seen, Machine) {
    let before = store.len();
    let mut machine = Machine::new(store, term, options).unwrap();
    let stopped = machine.run(store, fuel, ReadBackLimit::steps(first)).unwrap();
    assert!(machine.metrics().read_back_steps <= first);
    let outcome = match stopped {
        Outcome::OutOfReadBack(()) => {
            let left = fuel.get() - machine.metrics().beta_steps;
            machine.run(store, Fuel::steps(left), ReadBackLimit::UNLIMITED).unwrap()
        }
        finished_or_out_of_fuel => finished_or_out_of_fuel,
    };
    let seen = Seen { outcome, metrics: *machine.metrics(), added: store.len() - before };
    (seen, machine)
}

/// The points of a run of `steps` steps of reading back at which it is
/// stopped: every one of a short run, and some spread over a long one.
fn stops(steps: u64) -> impl Iterator<Item = u64> {
    let stride = steps.div_ceil(STOPS).max(1);
    (0..steps).step_by(usize::try_from(stride).unwrap())
}

#[test]
fn a_run_adds_no_more_nodes_to_the_store_than_it_takes_steps_of_reading_back() {
    for mut case in every_case() {
        for options in machine_options() {
            let seen = seen(&mut case.store, case.term, case.fuel, options);
            assert!(
                seen.added as u64 <= seen.metrics.read_back_steps,
                "{} under {options:?}: {seen:?}",
                case.name
            );
        }
    }
}

#[test]
fn the_steps_of_reading_back_do_not_depend_on_when_memory_is_collected() {
    for case in corpus(Origin::HandWritten) {
        for share_closed_subterms in [true, false] {
            let [relaxed, stressed] =
                [CollectionPolicy::DEFAULT, CollectionPolicy::STRESS].map(|collection| {
                    let options = MachineOptions { share_closed_subterms, collection };
                    let mut store = case.store.clone();
                    seen(&mut store, case.term, case.fuel, options)
                });
            assert_eq!(relaxed.outcome, stressed.outcome, "{}", case.name);
            assert_eq!(
                relaxed.metrics.read_back_steps, stressed.metrics.read_back_steps,
                "{}",
                case.name
            );
            assert_eq!(relaxed.added, stressed.added, "{}", case.name);
        }
    }
}

#[test]
fn a_rerun_in_the_same_store_takes_the_same_steps_and_adds_nothing() {
    for mut case in every_case() {
        for options in machine_options() {
            let first = seen(&mut case.store, case.term, case.fuel, options);
            let again = seen(&mut case.store, case.term, case.fuel, options);
            assert_eq!(again.outcome, first.outcome, "{}", case.name);
            assert_eq!(again.metrics, first.metrics, "{}", case.name);
            assert_eq!(again.added, 0, "{}", case.name);
        }
    }
}

#[test]
fn a_run_stopped_by_its_limit_on_reading_back_and_continued_ends_as_one_that_was_not() {
    let options = [MachineOptions::DEFAULT, machine_options()[3]];
    for case in corpus(Origin::HandWritten) {
        for options in options {
            let mut store = case.store.clone();
            let whole = seen(&mut store, case.term, case.fuel, options);
            for first in stops(whole.metrics.read_back_steps) {
                let mut store = case.store.clone();
                let (stopped, _) =
                    seen_stopped_at(&mut store, case.term, case.fuel, options, first);
                assert_eq!(stopped, whole, "{} stopped at {first} under {options:?}", case.name);
            }
        }
    }
}

/// A normal form, `a a`, read back under one binder and wanted again under
/// two: it is moved there, two nodes' worth of steps.
const MOVED: &str = "λa. (λx. p x (λb. p x)) ((λi. i) (a a))";

#[test]
fn a_run_stopped_inside_a_move_keeps_what_it_moved_and_does_not_count_it_again() {
    let mut store = TermStore::new();
    let term = parse(&mut store, MOVED);
    let whole = seen(&mut store.clone(), term, Fuel::UNLIMITED, MachineOptions::DEFAULT);
    let expected = parse(&mut store, "λa. p (a a) (λb. p (a a))");
    assert_eq!(whole.outcome, Outcome::Finished(expected));
    let mut stopped_inside = 0;
    for first in 0..whole.metrics.read_back_steps {
        let mut store = store.clone();
        let mut machine = Machine::new(&store, term, MachineOptions::DEFAULT).unwrap();
        let outcome =
            machine.run(&mut store, Fuel::UNLIMITED, ReadBackLimit::steps(first)).unwrap();
        assert_eq!(outcome, Outcome::OutOfReadBack(()), "stopped at {first}");
        if machine.reindexer.remembered() == 1 {
            // Half the move is done: `a` under two binders is built, and
            // `a a` there is not.
            stopped_inside += 1;
        }
        let (continued, _) = seen_stopped_at(
            &mut store.clone(),
            term,
            Fuel::UNLIMITED,
            MachineOptions::DEFAULT,
            first,
        );
        assert_eq!(continued.outcome, whole.outcome, "stopped at {first}");
        assert_eq!(continued.metrics, whole.metrics, "stopped at {first}");
    }
    assert_eq!(stopped_inside, 1, "one stop falls between the two nodes of the move");
}

#[test]
fn a_neutral_term_is_taken_apart_whole_or_not_at_all() {
    // Entering `λx` is one step; taking `x x x x` apart is four, the head
    // and three arguments.
    let mut store = TermStore::new();
    let term = parse(&mut store, "λx. x x x x");
    let mut machine = Machine::new(&store, term, MachineOptions::DEFAULT).unwrap();
    let outcome = machine.run(&mut store, Fuel::UNLIMITED, ReadBackLimit::steps(1)).unwrap();
    assert_eq!((outcome, machine.metrics().read_back_steps), (Outcome::OutOfReadBack(()), 1));
    for _ in 0..3 {
        // Three steps do not take it apart, however often they are given.
        let outcome = machine.run(&mut store, Fuel::UNLIMITED, ReadBackLimit::steps(3)).unwrap();
        assert_eq!((outcome, machine.metrics().read_back_steps), (Outcome::OutOfReadBack(()), 1));
    }
    let outcome = machine.run(&mut store, Fuel::UNLIMITED, ReadBackLimit::steps(4)).unwrap();
    assert_eq!((outcome, machine.metrics().read_back_steps), (Outcome::OutOfReadBack(()), 5));
    let outcome = machine.run(&mut store, Fuel::UNLIMITED, ReadBackLimit::UNLIMITED).unwrap();
    assert_eq!(outcome, Outcome::Finished(term));
}

#[test]
fn a_limit_of_no_steps_stops_a_run_before_it_reads_anything_back() {
    let mut store = TermStore::new();
    let term = parse(&mut store, &format!("{IDENTITY} (λa. a)"));
    let mut machine = Machine::new(&store, term, MachineOptions::DEFAULT).unwrap();
    let outcome = machine.run(&mut store, Fuel::UNLIMITED, ReadBackLimit::steps(0)).unwrap();
    assert_eq!(outcome, Outcome::OutOfReadBack(()));
    // The beta-step is taken: evaluation is not reading back.
    assert_eq!((machine.metrics().beta_steps, machine.metrics().read_back_steps), (1, 0));
    let snapshot = machine.snapshot(&mut store).unwrap();
    assert_eq!(snapshot.term, parse(&mut store, "λa. a"));
}

#[test]
fn a_normal_form_too_large_to_read_back_stops_at_the_limit() {
    // Two to the two to the two to the two to the two, as a Church
    // numeral: its normal form has more nodes than there are atoms.
    let two = church(2);
    let source = format!("{two} {two} {two} {two} {two}");
    let mut store = TermStore::new();
    let term = parse(&mut store, &source);
    let limit = 20_000;
    let before = store.len();
    let mut machine = Machine::new(&store, term, MachineOptions::DEFAULT).unwrap();
    let outcome = machine.run(&mut store, Fuel::UNLIMITED, ReadBackLimit::steps(limit)).unwrap();
    assert_eq!(outcome, Outcome::OutOfReadBack(()));
    let steps = machine.metrics().read_back_steps;
    assert!(limit - 4 <= steps && steps <= limit, "{:?}", machine.metrics());
    assert!(((store.len() - before) as u64) <= steps);
    // And it goes on from there.
    let outcome = machine.run(&mut store, Fuel::UNLIMITED, ReadBackLimit::steps(limit)).unwrap();
    assert_eq!(outcome, Outcome::OutOfReadBack(()));
    assert!(machine.metrics().read_back_steps > steps);
}
