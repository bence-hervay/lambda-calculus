//! Settings of the machine.

/// How a [`Machine`](super::Machine) runs. The settings change cost, never
/// results.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct MachineOptions {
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

impl MachineOptions {
    /// Closed subterms shared, memory reclaimed by the
    /// [default policy](CollectionPolicy::DEFAULT).
    pub const DEFAULT: Self =
        Self { share_closed_subterms: true, collection: CollectionPolicy::DEFAULT };
}

/// The [default](Self::DEFAULT) settings.
impl Default for MachineOptions {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// The [default](Self::DEFAULT) policy.
impl Default for CollectionPolicy {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl CollectionPolicy {
    /// The first collection when the heap holds a million objects, each
    /// later one when it has grown to three times what survived the last.
    pub const DEFAULT: Self = Self { minimum_objects: 1 << 20, growth_factor: 3 };

    /// Collects as often as possible. Slow; for testing the collector.
    pub const STRESS: Self = Self { minimum_objects: 0, growth_factor: 2 };

    /// The heap size that triggers the next collection, given how many
    /// objects survived the last one.
    pub(super) fn next_threshold(self, live_objects: usize) -> usize {
        live_objects.saturating_mul(self.growth_factor.max(2)).max(self.minimum_objects)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_defaults_are_the_constants() {
        assert_eq!(MachineOptions::default(), MachineOptions::DEFAULT);
        assert_eq!(CollectionPolicy::default(), CollectionPolicy::DEFAULT);
        assert_eq!(
            MachineOptions::DEFAULT,
            MachineOptions {
                share_closed_subterms: true,
                collection: CollectionPolicy { minimum_objects: 1 << 20, growth_factor: 3 },
            }
        );
    }

    #[test]
    fn the_next_collection_waits_for_the_heap_to_grow() {
        let policy = CollectionPolicy { minimum_objects: 100, growth_factor: 3 };
        assert_eq!(policy.next_threshold(0), 100);
        assert_eq!(policy.next_threshold(33), 100);
        assert_eq!(policy.next_threshold(34), 102);
        assert_eq!(policy.next_threshold(usize::MAX), usize::MAX, "saturating");
        // A factor below two would collect again at once, for ever.
        let careless = CollectionPolicy { minimum_objects: 0, growth_factor: 1 };
        assert_eq!(careless.next_threshold(10), 20);
        assert_eq!(CollectionPolicy::STRESS.next_threshold(0), 0);
        assert_eq!(CollectionPolicy::STRESS.next_threshold(7), 14);
    }
}
