//! Settings of the machine.

/// How a [`Machine`](super::Machine) runs. The settings change cost, never
/// results.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct MachineConfig {
    /// Evaluate every closed application at most once, wherever and however
    /// often it occurs.
    ///
    /// A closed term means the same thing everywhere, so its value can be
    /// shared by all of its occurrences, like a top-level definition in a
    /// lazy language. This is what makes a program assembled from reusable
    /// closed components affordable. Turn it off to measure plain
    /// call-by-need, where only arguments are shared.
    pub share_closed_subterms: bool,
    /// When the machine reclaims memory.
    pub collection: CollectionPolicy,
}

/// When the machine's garbage collector runs.
///
/// Collection copies what is still reachable, so its cost is proportional to
/// the live data, not to the garbage.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct CollectionPolicy {
    /// No collection happens while the heap holds fewer objects than this.
    pub minimum_objects: usize,
    /// After a collection, the next one waits until the heap has grown to
    /// this many times the objects that survived. Must be at least two.
    pub growth_factor: usize,
}

impl Default for MachineConfig {
    fn default() -> Self {
        Self { share_closed_subterms: true, collection: CollectionPolicy::default() }
    }
}

impl Default for CollectionPolicy {
    fn default() -> Self {
        Self { minimum_objects: 1 << 20, growth_factor: 3 }
    }
}

impl CollectionPolicy {
    /// Collects as often as possible. Slow; for testing the collector.
    pub const STRESS: Self = Self { minimum_objects: 0, growth_factor: 2 };

    /// The heap size that triggers the next collection, given how many
    /// objects survived the last one.
    pub(super) fn next_threshold(self, live_objects: usize) -> usize {
        live_objects.saturating_mul(self.growth_factor.max(2)).max(self.minimum_objects)
    }
}
