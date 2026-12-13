//! The machine options every result must hold under.

use lambda_reduce::machine::{CollectionPolicy, Machine, normalize_with};
use lambda_reduce::{Fuel, MachineMetrics, MachineOptions, Outcome, ReadBackLimit, Reduction};
use lambda_term::{TermId, TermStore};

/// Closed-subterm sharing on and off, each with the default collection
/// policy, with a collection of the whole heap as often as possible and
/// with one of the young objects as often as possible. Settings change
/// cost, never results, so every test of a result runs under all six.
pub const MACHINE_OPTIONS: [MachineOptions; 6] = [
    MachineOptions::DEFAULT,
    MachineOptions { share_closed_subterms: false, collection: CollectionPolicy::DEFAULT },
    MachineOptions { share_closed_subterms: true, collection: CollectionPolicy::STRESS },
    MachineOptions { share_closed_subterms: false, collection: CollectionPolicy::STRESS },
    MachineOptions { share_closed_subterms: true, collection: CollectionPolicy::STRESS_YOUNG },
    MachineOptions { share_closed_subterms: false, collection: CollectionPolicy::STRESS_YOUNG },
];

/// A configuration in words, for failure messages.
pub fn name(options: MachineOptions) -> String {
    let sharing = if options.share_closed_subterms { "sharing" } else { "not sharing" };
    let collection = if options.collection == CollectionPolicy::STRESS {
        "collecting as often as possible".to_owned()
    } else if options.collection == CollectionPolicy::STRESS_YOUNG {
        "collecting the young objects as often as possible".to_owned()
    } else if options.collection == CollectionPolicy::DEFAULT {
        "collecting by default".to_owned()
    } else {
        format!("collecting by {:?}", options.collection)
    };
    format!("machine ({sharing} closed subterms, {collection})")
}

/// Normalises `term` with a fresh machine. A run that runs out of fuel
/// ends at the machine's snapshot, so that its term can be compared with
/// the stepper's.
///
/// # Panics
///
/// Panics if the term does not fit the machine: the tests that use this
/// give it terms that do.
#[track_caller]
pub fn normalize(
    store: &mut TermStore,
    term: TermId,
    options: MachineOptions,
    fuel: u64,
) -> Reduction<MachineMetrics, TermId> {
    let reduction = normalize_with(store, term, Fuel::steps(fuel), ReadBackLimit::DEFAULT, options)
        .unwrap_or_else(|error| panic!("{error}"));
    let outcome = match reduction.outcome {
        Outcome::Finished(term) => Outcome::Finished(term),
        Outcome::OutOfReadBack(_) => unreachable!("nothing here reads back past the default limit"),
        Outcome::OutOfFuel(mut machine) => {
            let snapshot = machine.reduct(store).unwrap_or_else(|error| panic!("{error}"));
            Outcome::OutOfFuel(snapshot.term)
        }
    };
    Reduction { outcome, metrics: reduction.metrics }
}

/// A fresh machine for `term`, which has to fit it.
#[track_caller]
pub fn machine(store: &TermStore, term: TermId, options: MachineOptions) -> Machine {
    Machine::new(store, term, options).unwrap_or_else(|error| panic!("{error}"))
}

/// Runs `machine` for `fuel` more steps, which have to stay within its
/// limits.
#[track_caller]
pub fn run(machine: &mut Machine, store: &mut TermStore, fuel: Fuel) -> Outcome {
    machine.run(store, fuel, ReadBackLimit::DEFAULT).unwrap_or_else(|error| panic!("{error}"))
}

/// The normal form of `term`, if a fresh machine finds it within `fuel`
/// steps.
///
/// Unlike [`normalize`] this does not ask where the machine stopped when the
/// fuel runs out. That term can be far larger than the machine's state: the
/// state shares an open subterm among uses at different depths, which the
/// store, where indices depend on the depth, cannot.
pub fn normal_form(
    store: &mut TermStore,
    term: TermId,
    options: MachineOptions,
    fuel: u64,
) -> Option<TermId> {
    run(&mut machine(store, term, options), store, Fuel::steps(fuel)).finished()
}

/// Runs a fresh machine on `term` in slices of fuel taken from `slices` in
/// turn (starting over when they run out), calling `at_pause` whenever a
/// slice ends before the term is normal. Stops after `fuel` steps in all.
///
/// Returns the machine, finished or paused for the last time.
pub fn run_in_slices(
    store: &mut TermStore,
    term: TermId,
    options: MachineOptions,
    slices: &[u64],
    fuel: u64,
    mut at_pause: impl FnMut(&mut TermStore, &mut Machine),
) -> (Machine, Outcome) {
    assert!(slices.iter().any(|&slice| slice > 0), "some slice must make progress");
    let mut machine = machine(store, term, options);
    let mut granted = 0;
    for &slice in slices.iter().cycle() {
        let slice = slice.min(fuel - granted);
        granted += slice;
        match run(&mut machine, store, Fuel::steps(slice)) {
            Outcome::Finished(result) => return (machine, Outcome::Finished(result)),
            Outcome::OutOfReadBack(()) => {
                unreachable!("nothing here reads back past the default limit")
            }
            Outcome::OutOfFuel(()) => {
                assert_eq!(machine.metrics().beta_steps, granted, "a slice is used up exactly");
                if granted == fuel {
                    return (machine, Outcome::OutOfFuel(()));
                }
                at_pause(store, &mut machine);
            }
        }
    }
    unreachable!("a cycle over a non-empty slice list never ends")
}
