//! A normalizer that runs one term after another: each run is the run a
//! fresh machine makes, whatever ran before it and wherever, and it is made
//! in the memory the runs before took.

use lambda_corpus::{Case, Expectation, Origin, SUITES, Suite};
use lambda_syntax::named;

use super::*;
use crate::machine::capacity::Capacity;
use crate::machine::{MachineError, normalize_with};

/// Fuel for a case with a normal form: the longest takes a few thousand
/// beta-steps.
const FUEL: u64 = 20_000;

/// Fuel for a case that diverges, which is handed back paused.
const DIVERGENCE_FUEL: u64 = 500;

/// Every hand-written case of the corpus.
fn cases() -> Vec<Case> {
    SUITES
        .iter()
        .filter(|suite| suite.origin() == Origin::HandWritten)
        .flat_map(Suite::cases)
        .map(|case| case.unwrap_or_else(|error| panic!("{error}")))
        .collect()
}

/// Puts the term of `case` into `store`, with the fuel to run it on.
fn load(case: &Case, store: &mut TermStore) -> (TermId, Fuel) {
    let decoded = case.decode(store).unwrap_or_else(|error| panic!("{error}"));
    let fuel = match decoded.expectation {
        Expectation::NormalForm(_) => FUEL,
        Expectation::Diverges => DIVERGENCE_FUEL,
    };
    (decoded.term, Fuel::steps(fuel))
}

/// All that can be seen of a run: the term it ended at (the normal form,
/// or the term the paused machine stands for), what it cost, and how large
/// the store is afterwards, which counts every node the run built.
#[derive(PartialEq, Eq, Debug)]
struct Run {
    finished: bool,
    term: TermId,
    metrics: MachineMetrics,
    nodes: usize,
}

fn run(normalizer: &mut Normalizer, store: &mut TermStore, term: TermId, fuel: Fuel) -> Run {
    let reduction = normalizer.normalize(store, term, fuel, ReadBackLimit::DEFAULT).unwrap();
    let (finished, term) = match reduction.outcome {
        Outcome::Finished(term) => (true, term),
        Outcome::OutOfFuel(mut paused) | Outcome::OutOfReadBack(mut paused) => {
            (false, paused.reduct(store).unwrap().term)
        }
    };
    Run { finished, term, metrics: reduction.metrics, nodes: store.len() }
}

#[test]
fn a_normalizer_runs_every_case_as_a_fresh_machine_does_whatever_ran_before() {
    let cases = cases();
    for options in machine_options() {
        // Each case in a store of its own, as the runs of a model are.
        let fresh: Vec<Run> = cases
            .iter()
            .map(|case| {
                let mut store = TermStore::new();
                let (term, fuel) = load(case, &mut store);
                run(&mut Normalizer::new(options), &mut store, term, fuel)
            })
            .collect();
        // One normalizer for all of them, forwards and then backwards, so
        // that every case follows another but the first.
        let mut normalizer = Normalizer::new(options);
        let forwards = cases.iter().enumerate();
        for (position, case) in forwards.clone().chain(forwards.rev()) {
            let mut store = TermStore::new();
            let (term, fuel) = load(case, &mut store);
            assert_eq!(
                run(&mut normalizer, &mut store, term, fuel),
                fresh[position],
                "{} under {options:?}",
                case.name()
            );
        }
    }
}

#[test]
fn a_normalizer_runs_every_case_in_one_store_as_fresh_machines_do() {
    let cases = cases();
    for options in machine_options() {
        let mut normalizer = Normalizer::new(options);
        let (mut fresh_store, mut store) = (TermStore::new(), TermStore::new());
        for case in &cases {
            let (term, fuel) = load(case, &mut fresh_store);
            let fresh = run(&mut Normalizer::new(options), &mut fresh_store, term, fuel);
            let (term, fuel) = load(case, &mut store);
            assert_eq!(
                run(&mut normalizer, &mut store, term, fuel),
                fresh,
                "{} under {options:?}",
                case.name()
            );
        }
    }
}

#[test]
fn a_machine_that_failed_runs_the_next_term_as_a_fresh_machine_does() {
    // Three terms: one whose normal form lies under more binders than the
    // capacity has levels for, one whose program is larger than the
    // capacity, and one that fits.
    let sources = ["λa b c d. a", &church(60), "(λf x. f (f x)) (λy. y y) (λz. z)"];
    let terms = |store: &mut TermStore| sources.map(|source| parse(store, source));
    let options = MachineOptions::DEFAULT;
    let instructions = |source: &str| {
        let mut store = TermStore::new();
        let term = parse(&mut store, source);
        u32::try_from(Machine::new(&store, term, options).unwrap().code.len()).unwrap()
    };
    let capacity = Capacity {
        levels: 3,
        instructions: instructions(sources[0]).max(instructions(sources[2])),
    };
    assert!(instructions(sources[1]) > capacity.instructions);

    let mut fresh_store = TermStore::new();
    let [_, _, fits] = terms(&mut fresh_store);
    let mut fresh = Machine::with_capacity(&fresh_store, fits, options, capacity).unwrap();
    let Ok(Outcome::Finished(expected)) =
        fresh.run(&mut fresh_store, Fuel::UNLIMITED, ReadBackLimit::DEFAULT)
    else {
        panic!("the term that fits does not finish");
    };

    let mut store = TermStore::new();
    let [deep, large, fits] = terms(&mut store);
    let mut machine = Machine::with_capacity(&store, deep, options, capacity).unwrap();
    assert!(matches!(
        machine.run(&mut store, Fuel::UNLIMITED, ReadBackLimit::DEFAULT),
        Err(MachineError::TooManyBinders { .. })
    ));
    assert!(matches!(machine.load(&store, large), Err(MachineError::ProgramTooLarge { .. })));
    machine.load(&store, fits).unwrap();
    let Ok(Outcome::Finished(result)) =
        machine.run(&mut store, Fuel::UNLIMITED, ReadBackLimit::DEFAULT)
    else {
        panic!("the term that fits does not finish after the others");
    };
    assert_eq!(named::print(&store, result), named::print(&fresh_store, expected));
    assert_eq!(machine.metrics(), fresh.metrics());
}

#[test]
fn a_normalizer_goes_on_after_an_error_and_after_handing_a_machine_back() {
    let options =
        MachineOptions { collection: CollectionPolicy::STRESS, ..MachineOptions::DEFAULT };
    let source = format!("{} {} p", church(3), church(3));
    let expected = {
        let mut store = TermStore::new();
        let term = parse(&mut store, &source);
        normalize_with(&mut store, term, Fuel::UNLIMITED, ReadBackLimit::DEFAULT, options)
            .unwrap()
            .metrics
    };
    let mut normalizer = Normalizer::new(options);
    let mut store = TermStore::new();
    let term = parse(&mut store, &source);
    let diverging = parse(&mut store, OMEGA);
    let paused = normalizer
        .normalize(&mut store, diverging, Fuel::steps(10), ReadBackLimit::DEFAULT)
        .unwrap();
    assert!(!paused.is_finished());
    assert!(normalizer.machine.is_none(), "the paused machine took the memory with it");
    assert_eq!(
        normalizer
            .normalize(&mut store, term, Fuel::UNLIMITED, ReadBackLimit::DEFAULT)
            .unwrap()
            .metrics,
        expected
    );
    assert_eq!(
        normalizer
            .normalize(&mut store, term, Fuel::UNLIMITED, ReadBackLimit::DEFAULT)
            .unwrap()
            .metrics,
        expected
    );
}

#[test]
fn a_normalizer_runs_a_term_again_in_the_memory_it_already_has() {
    // A run that collects, so that the arenas a collection copies into are
    // used too, and that reads back, so that normal forms are kept.
    let options =
        MachineOptions { collection: CollectionPolicy::STRESS, ..MachineOptions::DEFAULT };
    let source = format!("{} {} p", church(3), church(3));
    let mut normalizer = Normalizer::new(options);
    let memory: Vec<_> = (0..3)
        .map(|_| {
            let mut store = TermStore::new();
            let term = parse(&mut store, &source);
            let reduction = normalizer
                .normalize(&mut store, term, Fuel::UNLIMITED, ReadBackLimit::DEFAULT)
                .unwrap();
            assert!(reduction.metrics.collections > 1);
            normalizer.machine.as_ref().expect("the machine is kept").memory()
        })
        .collect();
    // The first run sets the arenas up; the second may still swap the one
    // a collection copies into with the one it copied from. From then on,
    // a run of the same term allocates nothing.
    assert_eq!(memory[1], memory[2]);
}

/// The distinct subterms of `term`, and how many of them are closed
/// applications, which a machine that shares closed subterms compiles to
/// two instructions.
fn subterms(store: &TermStore, term: TermId) -> std::collections::HashSet<TermId> {
    let mut seen = std::collections::HashSet::new();
    let mut pending = vec![term];
    while let Some(term) = pending.pop() {
        if seen.insert(term) {
            match store.node(term) {
                lambda_term::Node::Var(_) => {}
                lambda_term::Node::Abs(body) => pending.push(body),
                lambda_term::Node::App(function, argument) => {
                    pending.extend([function, argument]);
                }
            }
        }
    }
    seen
}

/// The instructions compiling the subterms `new` takes.
fn instructions_of(store: &TermStore, new: &[TermId], options: MachineOptions) -> usize {
    let closed_applications = new
        .iter()
        .filter(|&&term| {
            matches!(store.node(term), lambda_term::Node::App(..)) && store.is_closed(term)
        })
        .count();
    new.len() + if options.share_closed_subterms { closed_applications } else { 0 }
}

#[test]
fn a_normalizer_compiles_only_what_no_earlier_term_of_the_store_had() {
    for options in machine_options() {
        let mut store = TermStore::new();
        // A large constant, and two terms that apply it.
        let constant = church(300);
        let first = parse(&mut store, &format!("{constant} (λy. y) p"));
        let second = parse(&mut store, &format!("{constant} (λy z. z y) p q"));
        let fresh = |store: &mut TermStore, term| {
            let mut machine = Machine::new(store, term, options).unwrap();
            machine.run(store, Fuel::UNLIMITED, ReadBackLimit::DEFAULT).unwrap();
            (machine.result(), *machine.metrics(), machine.code.len())
        };
        let mut normalizer = Normalizer::new(options);
        let mut run = |store: &mut TermStore, term| {
            let reduction =
                normalizer.normalize(store, term, Fuel::UNLIMITED, ReadBackLimit::DEFAULT).unwrap();
            let length = normalizer.machine.as_ref().expect("the machine is kept").code.len();
            (reduction.finished(), reduction.metrics, length)
        };
        let (result, metrics, alone) = fresh(&mut store, first);
        assert_eq!(run(&mut store, first), (result, metrics, alone));
        // The second term costs the subterms the first did not have.
        let had = subterms(&store, first);
        let mut new: Vec<TermId> =
            subterms(&store, second).into_iter().filter(|term| !had.contains(term)).collect();
        new.sort();
        let added = instructions_of(&store, &new, options);
        assert!(added < 20, "{added} instructions for the second term");
        let (result, metrics, _) = fresh(&mut store, second);
        assert_eq!(run(&mut store, second), (result, metrics, alone + added), "{options:?}");
        // And the first again, nothing.
        let (result, metrics, _) = fresh(&mut store, first);
        assert_eq!(run(&mut store, first), (result, metrics, alone + added), "{options:?}");
        // A term of another store replaces the program.
        let mut other = TermStore::new();
        let third = parse(&mut other, &format!("{constant} (λy. y) p"));
        assert_eq!(run(&mut other, third), fresh(&mut other, third));
    }
}

#[test]
fn a_term_that_does_not_fit_beside_the_program_runs_as_a_fresh_machine_does() {
    let options = MachineOptions::DEFAULT;
    let mut store = TermStore::new();
    let first = parse(&mut store, &format!("{} (λy. y) p", church(30)));
    let second = parse(&mut store, "(λa b c d e. e d c b a) p p p p (λv w x y z. q)");
    let length = |store: &TermStore, term| Machine::new(store, term, options).unwrap().code.len();
    let (first_length, second_length) = (length(&store, first), length(&store, second));
    let capacity = Capacity {
        levels: Capacity::REPRESENTABLE.levels,
        instructions: u32::try_from(first_length.max(second_length)).unwrap(),
    };
    let mut fresh = Machine::with_capacity(&store, second, options, capacity).unwrap();
    fresh.run(&mut store, Fuel::UNLIMITED, ReadBackLimit::DEFAULT).unwrap();
    let mut machine = Machine::with_capacity(&store, first, options, capacity).unwrap();
    machine.run(&mut store, Fuel::UNLIMITED, ReadBackLimit::DEFAULT).unwrap();
    machine.load(&store, second).unwrap();
    assert_eq!(machine.code.len(), second_length, "the program was replaced");
    machine.run(&mut store, Fuel::UNLIMITED, ReadBackLimit::DEFAULT).unwrap();
    assert_eq!((machine.result(), machine.metrics()), (fresh.result(), fresh.metrics()));
}

#[test]
fn a_normalizer_finds_what_the_code_of_its_program_can_start_once_across_its_runs() {
    let options =
        MachineOptions { share_closed_subterms: true, collection: CollectionPolicy::STRESS };
    let mut store = TermStore::new();
    // A table that reaches a shared computation from every node, held by
    // a loop, and a second loop beside the same table.
    let table: String =
        (0..64).map(|entry| format!("c {} ((λi. i) (λi. i)) (", church(entry))).collect::<String>();
    let table = format!("(λc n. {table}n{})", ")".repeat(64));
    let first = parse(&mut store, &format!("(λt. {} (λx. t (λa b. b) x) q) {table}", church(60)));
    let second = parse(&mut store, &format!("(λt. {} (λx. t (λa b. b) x) p) {table}", church(80)));
    let mut normalizer = Normalizer::new(options);
    let mut found = |store: &mut TermStore, term| {
        let reduction =
            normalizer.normalize(store, term, Fuel::UNLIMITED, ReadBackLimit::DEFAULT).unwrap();
        assert!(reduction.metrics.collections > 10);
        normalizer.machine.as_ref().expect("the machine is kept").tracing.reaches_found()
    };
    let once = found(&mut store, first);
    assert!(once > 64, "{once} reaches found, fewer than the cells of the table");
    // The same term again finds nothing; the second, only its own code.
    assert_eq!(found(&mut store, first), once);
    let with_second = found(&mut store, second);
    assert!(with_second - once < 32, "{} more reaches found", with_second - once);
    assert_eq!(found(&mut store, first), with_second);
}
