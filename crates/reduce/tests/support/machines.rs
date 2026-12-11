//! The machine configurations every result must hold under.

use lambda_reduce::machine::{CollectionPolicy, Machine, Normalizer};
use lambda_reduce::{Fuel, MachineConfig, MachineMetrics, Outcome, Reducer, Reduction};
use lambda_term::{TermId, TermStore};

/// Closed-subterm sharing on and off, each with the default collection
/// policy and with a collection as often as possible. Settings change cost,
/// never results, so every test of a result runs under all four.
pub const CONFIGURATIONS: [MachineConfig; 4] = [
    MachineConfig { share_closed_subterms: true, collection: DEFAULT_COLLECTION },
    MachineConfig { share_closed_subterms: false, collection: DEFAULT_COLLECTION },
    MachineConfig { share_closed_subterms: true, collection: CollectionPolicy::STRESS },
    MachineConfig { share_closed_subterms: false, collection: CollectionPolicy::STRESS },
];

/// [`CollectionPolicy::default`], which is not available in a constant.
const DEFAULT_COLLECTION: CollectionPolicy =
    CollectionPolicy { minimum_objects: 1 << 20, growth_factor: 3 };

/// A configuration in words, for failure messages.
pub fn name(config: MachineConfig) -> String {
    let sharing = if config.share_closed_subterms { "sharing" } else { "not sharing" };
    let collection = if config.collection == CollectionPolicy::STRESS {
        "collecting as often as possible".to_owned()
    } else if config.collection == DEFAULT_COLLECTION {
        "collecting by default".to_owned()
    } else {
        format!("collecting by {:?}", config.collection)
    };
    format!("machine ({sharing} closed subterms, {collection})")
}

/// Normalises `term` with a fresh machine.
pub fn normalize(
    store: &mut TermStore,
    term: TermId,
    config: MachineConfig,
    fuel: u64,
) -> Reduction<MachineMetrics> {
    Normalizer { config }.reduce(store, term, Fuel::steps(fuel))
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
    config: MachineConfig,
    fuel: u64,
) -> Option<TermId> {
    let mut machine = Machine::new(store, term, config);
    match machine.run(store, Fuel::steps(fuel)) {
        Outcome::Finished => machine.result(),
        Outcome::OutOfFuel => None,
    }
}

/// Runs a fresh machine on `term` in slices of fuel taken from `slices` in
/// turn (starting over when they run out), calling `at_pause` whenever a
/// slice ends before the term is normal. Stops after `fuel` steps in all.
///
/// Returns the machine, finished or paused for the last time.
pub fn run_in_slices(
    store: &mut TermStore,
    term: TermId,
    config: MachineConfig,
    slices: &[u64],
    fuel: u64,
    mut at_pause: impl FnMut(&mut TermStore, &mut Machine),
) -> (Machine, Outcome) {
    assert!(slices.iter().any(|&slice| slice > 0), "some slice must make progress");
    let mut machine = Machine::new(store, term, config);
    let mut granted = 0;
    for &slice in slices.iter().cycle() {
        let slice = slice.min(fuel - granted);
        granted += slice;
        match machine.run(store, Fuel::steps(slice)) {
            Outcome::Finished => return (machine, Outcome::Finished),
            Outcome::OutOfFuel => {
                assert_eq!(machine.metrics().beta_steps, granted, "a slice is used up exactly");
                if granted == fuel {
                    return (machine, Outcome::OutOfFuel);
                }
                at_pause(store, &mut machine);
            }
        }
    }
    unreachable!("a cycle over a non-empty slice list never ends")
}

#[test]
fn the_default_collection_policy_is_the_one_spelled_out_here() {
    assert_eq!(DEFAULT_COLLECTION, CollectionPolicy::default());
    assert_eq!(CONFIGURATIONS[0], MachineConfig::default());
}
