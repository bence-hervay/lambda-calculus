//! The machine options every run is repeated under: closed subterms shared
//! and not, each with collections from as often as possible to never.

use lambda_reduce::machine::CollectionPolicy;
use lambda_reduce::{MachineMetrics, MachineOptions};

/// No collection at all: the heap only grows.
pub const NEVER: CollectionPolicy =
    CollectionPolicy { minimum_objects: usize::MAX, growth_factor: 2, young_objects: usize::MAX };

/// When to collect, from as often as possible to never. A policy changes
/// when memory is reclaimed and nothing else, so every run is repeated
/// under each and must come out the same.
pub const POLICIES: [CollectionPolicy; 6] = [
    CollectionPolicy::STRESS,
    CollectionPolicy::STRESS_YOUNG,
    CollectionPolicy { minimum_objects: 64, growth_factor: 2, young_objects: usize::MAX },
    CollectionPolicy { minimum_objects: 4_096, growth_factor: 3, young_objects: usize::MAX },
    CollectionPolicy::DEFAULT,
    NEVER,
];

/// Whether closed subterms are shared, the setting that may change the
/// number of beta-steps.
pub const SHARING: [bool; 2] = [true, false];

/// Every combination of [`SHARING`] and [`POLICIES`], sharing first.
pub fn every_option() -> impl Iterator<Item = MachineOptions> {
    SHARING.into_iter().flat_map(|share_closed_subterms| {
        POLICIES
            .into_iter()
            .map(move |collection| MachineOptions { share_closed_subterms, collection })
    })
}

/// The options in words, for failure messages.
pub fn name(options: MachineOptions) -> String {
    let sharing = if options.share_closed_subterms { "sharing" } else { "not sharing" };
    let collection = match options.collection {
        CollectionPolicy::STRESS => "collecting as often as possible".to_owned(),
        CollectionPolicy::STRESS_YOUNG => {
            "collecting the young objects as often as possible".to_owned()
        }
        CollectionPolicy::DEFAULT => "collecting by default".to_owned(),
        NEVER => "never collecting".to_owned(),
        policy => format!(
            "collecting from {} objects on, at {} times what survived",
            policy.minimum_objects, policy.growth_factor
        ),
    };
    format!("the machine ({sharing} closed subterms, {collection})")
}

/// What a run did, without what the collection policy decides: the counts
/// that must not depend on when memory is reclaimed.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Work {
    /// Beta-steps.
    pub beta_steps: u64,
    /// Instructions executed.
    pub instructions: u64,
    /// Suspended computations created.
    pub thunks_created: u64,
    /// Suspended computations evaluated.
    pub thunks_forced: u64,
}

impl Work {
    /// The part of `metrics` that no collection policy may change.
    pub fn of(metrics: &MachineMetrics) -> Self {
        let MachineMetrics {
            beta_steps,
            instructions,
            thunks_created,
            thunks_forced,
            read_back_steps: _,
            collections: _,
            peak_survivors: _,
            peak_heap_objects: _,
        } = *metrics;
        Self { beta_steps, instructions, thunks_created, thunks_forced }
    }
}
