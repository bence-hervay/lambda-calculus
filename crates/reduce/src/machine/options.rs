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
///
/// There are two kinds of collection. One of the whole heap copies
/// everything reachable. Between two of them, the objects made since the
/// last collection, the young ones, can be collected on their own: only
/// those still reachable are copied, and the objects that survived earlier
/// collections, the old ones, are left where they are, unexamined, until
/// the next collection of the whole heap. Most objects die young, and a
/// run that holds large data it has forced already, such as the tables a
/// prepared vector keeps, would otherwise copy that data at every
/// collection. What a collection of the young objects keeps, whatever they
/// reach and whatever an old object they were written into reaches, is
/// old from then on.
///
/// Like the policy, the kind changes what is kept, never the result nor
/// the counts of work of a term's run: a collection of the young objects
/// gives up no shared computation, only one of the whole heap can, and only
/// one that no code that can still run can start. A session's root entered
/// later may start it again, and so it finds a computation that collections
/// of the young objects alone kept.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct CollectionPolicy {
    /// No collection happens while the heap holds fewer objects than this,
    /// and the first is of the whole heap.
    pub minimum_objects: usize,
    /// After a collection of the whole heap, the next one waits until the
    /// heap has grown to this many times the objects that survived. Must
    /// be at least two.
    pub growth_factor: usize,
    /// After the first collection, the objects made since the last one that
    /// set off a collection of those alone, if the heap is not due for one
    /// of the whole heap first. [`usize::MAX`], the default, collects the
    /// whole heap every time.
    ///
    /// A caller chooses young collections, and their window, for the runs
    /// they pay in: 524,288 for products of large matrices with a vector,
    /// whose prepared tables stay forced and held. The time of the 576 × 576
    /// row products of the data family's reproduction, against collecting
    /// the whole heap only (one processor, best of three rounds; a dash was
    /// not measured):
    ///
    /// | variant                         | 262,144 | 524,288 | 1,048,576 |
    /// | :------------------------------ | ------: | ------: | --------: |
    /// | the matrix's product, one term  |    0.84 |    0.78 |      0.98 |
    /// | rows on a vector prepared once  |    0.77 |    0.67 |      0.68 |
    /// | a row a run in a session        |    1.78 |    1.69 |      0.99 |
    /// | the same, never compacting      |    1.79 |       - |         - |
    /// | the same, nothing read back     |    1.77 |       - |         - |
    /// | each row's whole term a run     |    1.81 |       - |         - |
    /// | a row a run, kept Normalizer    |    1.02 |       - |         - |
    ///
    /// Why a session's many small runs lose with the smaller windows is not
    /// known: each run then has one collection of its young objects, which
    /// costs about as much as the run's whole share of the time lost.
    pub young_objects: usize,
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
    /// later one when it has grown to three times what survived the last;
    /// every collection is of the whole heap.
    pub const DEFAULT: Self =
        Self { minimum_objects: 1 << 20, growth_factor: 3, young_objects: usize::MAX };

    /// Collects the whole heap as often as possible. Slow; for testing the
    /// collector.
    pub const STRESS: Self =
        Self { minimum_objects: 0, growth_factor: 2, young_objects: usize::MAX };

    /// Collects the young objects as often as possible, and the whole heap
    /// as often as [`STRESS`](Self::STRESS) does. Slow; for testing the
    /// collection of the young objects.
    pub const STRESS_YOUNG: Self = Self { minimum_objects: 0, growth_factor: 2, young_objects: 0 };

    /// The heap size that triggers the next collection of the whole heap,
    /// given how many objects survived the last one.
    pub(super) fn next_threshold(self, live_objects: usize) -> usize {
        live_objects.saturating_mul(self.growth_factor.max(2)).max(self.minimum_objects)
    }

    /// Whether a collection can be one of the young objects alone.
    pub(super) const fn has_young_collections(self) -> bool {
        self.young_objects != usize::MAX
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
                collection: CollectionPolicy {
                    minimum_objects: 1 << 20,
                    growth_factor: 3,
                    young_objects: usize::MAX,
                },
            }
        );
    }

    #[test]
    fn the_next_collection_waits_for_the_heap_to_grow() {
        let policy =
            CollectionPolicy { minimum_objects: 100, growth_factor: 3, young_objects: usize::MAX };
        assert_eq!(policy.next_threshold(0), 100);
        assert_eq!(policy.next_threshold(33), 100);
        assert_eq!(policy.next_threshold(34), 102);
        assert_eq!(policy.next_threshold(usize::MAX), usize::MAX, "saturating");
        // A factor below two would collect again at once, for ever.
        let careless =
            CollectionPolicy { minimum_objects: 0, growth_factor: 1, young_objects: usize::MAX };
        assert_eq!(careless.next_threshold(10), 20);
        assert_eq!(CollectionPolicy::STRESS.next_threshold(0), 0);
        assert_eq!(CollectionPolicy::STRESS.next_threshold(7), 14);
    }
}
