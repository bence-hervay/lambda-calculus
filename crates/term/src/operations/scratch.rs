//! Hash maps kept as scratch space between the calls of an operation.

use std::fmt;
use std::ops::{Deref, DerefMut};

use rustc_hash::FxHashMap;

/// A hash map that an operation fills anew at every call and keeps in
/// between, so that it does not ask for memory each time.
///
/// A hash map is emptied by wiping every slot it has, used or not. A map
/// that one large call has grown would therefore charge its size to every
/// later call, however small: after a shift of a million nodes, the shift
/// of a single variable would wipe a million slots first.
/// [`start_over`](Self::start_over) is the way to empty a scratch map: it
/// replaces a map that is far larger than its last use needed by an empty
/// one, so that starting over costs no more than a constant times the work
/// the last use did.
///
/// Everything else is the map's own interface, through `Deref`.
pub struct ScratchMap<K, V> {
    entries: FxHashMap<K, V>,
}

impl<K, V> ScratchMap<K, V> {
    /// A map of at most this many slots is always kept: wiping it costs
    /// less than the smallest use of the map does.
    pub const SLOTS_ALWAYS_KEPT: usize = 256;

    /// A larger map is kept only while it has at most this many slots for
    /// every entry its last use made.
    pub const SLOTS_KEPT_PER_ENTRY: usize = 4;

    /// An empty map, which has allocated nothing yet.
    #[must_use]
    pub fn new() -> Self {
        Self { entries: FxHashMap::default() }
    }

    /// Empties the map for its next use and returns what that cost: the
    /// number of slots that were wiped.
    ///
    /// The cost is at most [`SLOTS_ALWAYS_KEPT`](Self::SLOTS_ALWAYS_KEPT)
    /// or [`SLOTS_KEPT_PER_ENTRY`](Self::SLOTS_KEPT_PER_ENTRY) times the
    /// number of entries the map held, whichever is larger. A map with more
    /// slots than that is dropped and replaced by an empty one, which wipes
    /// nothing; the next use then allocates what it needs.
    pub fn start_over(&mut self) -> usize {
        let entries = self.entries.len();
        let kept = entries.saturating_mul(Self::SLOTS_KEPT_PER_ENTRY).max(Self::SLOTS_ALWAYS_KEPT);
        let slots = self.entries.capacity();
        if slots > kept {
            self.entries = FxHashMap::default();
            0
        } else if entries > 0 {
            self.entries.clear();
            slots
        } else {
            // Clearing an empty map would still wipe every slot.
            0
        }
    }
}

impl<K, V> Default for ScratchMap<K, V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K, V> Deref for ScratchMap<K, V> {
    type Target = FxHashMap<K, V>;

    fn deref(&self) -> &Self::Target {
        &self.entries
    }
}

impl<K, V> DerefMut for ScratchMap<K, V> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.entries
    }
}

/// The number of entries and of slots: the contents are scratch.
impl<K, V> fmt::Debug for ScratchMap<K, V> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ScratchMap")
            .field("entries", &self.entries.len())
            .field("slots", &self.entries.capacity())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    type Map = ScratchMap<u32, u32>;

    /// One use of the map: starting over, then `entries` insertions. Returns
    /// the number of slots that starting over wiped.
    fn use_for(map: &mut Map, entries: u32) -> usize {
        let wiped = map.start_over();
        assert!(map.is_empty());
        for key in 0..entries {
            map.insert(key, key * 2);
        }
        assert_eq!(map.len(), entries as usize);
        wiped
    }

    #[test]
    fn a_new_map_has_allocated_nothing_and_starting_over_costs_nothing() {
        let mut map = Map::new();
        assert_eq!((map.len(), map.capacity()), (0, 0));
        assert_eq!(map.start_over(), 0);
        assert_eq!(map.capacity(), 0);
        assert_eq!(format!("{map:?}"), "ScratchMap { entries: 0, slots: 0 }");
        assert_eq!(format!("{:?}", Map::default()), "ScratchMap { entries: 0, slots: 0 }");
    }

    #[test]
    fn a_small_use_after_a_large_one_costs_what_a_small_use_costs() {
        const LARGE: u32 = 100_000;
        const SMALL_USES: usize = 1_000;
        let mut map = Map::new();
        assert_eq!(use_for(&mut map, LARGE), 0);
        let grown = map.capacity();
        assert!(grown >= LARGE as usize);

        // The first use afterwards wipes what the large one left behind,
        // which is in proportion to the work the large one did ...
        assert_eq!(use_for(&mut map, 1), grown);
        assert_eq!(map.capacity(), grown, "it was full, so it is kept");

        // ... the second replaces the map, because one entry did not need
        // it, and no later one pays for the large use again. Wiping the
        // large map every time would come to a hundred million slots.
        assert_eq!(use_for(&mut map, 1), 0);
        let wiped: usize = (0..SMALL_USES).map(|_| use_for(&mut map, 1)).sum();
        assert!(
            wiped <= SMALL_USES * Map::SLOTS_ALWAYS_KEPT,
            "{SMALL_USES} uses for one entry wiped {wiped} slots"
        );
        assert!((1..=Map::SLOTS_ALWAYS_KEPT).contains(&map.capacity()));
    }

    #[test]
    fn a_map_that_is_used_is_kept_for_the_next_use() {
        let mut map = Map::new();
        use_for(&mut map, 10_000);
        let grown = map.capacity();
        for _ in 0..3 {
            assert_eq!(use_for(&mut map, 10_000), grown, "every slot is wiped");
            assert_eq!(map.capacity(), grown, "nothing was allocated again");
        }
        // A use for a quarter of the slots still keeps the map; less does not.
        let quarter = u32::try_from(grown / Map::SLOTS_KEPT_PER_ENTRY).unwrap();
        use_for(&mut map, quarter);
        assert_eq!(use_for(&mut map, quarter - 1), grown);
        assert_eq!(use_for(&mut map, 1), 0, "replaced: too few entries for its slots");
        assert!(map.capacity() < grown);
    }

    #[test]
    fn a_small_map_is_kept_however_little_of_it_is_used() {
        let mut map = Map::new();
        use_for(&mut map, 100);
        let small = map.capacity();
        assert!((100..=Map::SLOTS_ALWAYS_KEPT).contains(&small));
        for _ in 0..3 {
            assert_eq!(use_for(&mut map, 1), small);
            assert_eq!(map.capacity(), small);
        }
        // An empty map is not wiped at all.
        assert_eq!(use_for(&mut map, 0), small);
        assert_eq!(use_for(&mut map, 0), 0);
        assert_eq!(map.capacity(), small);
    }

    #[test]
    fn starting_over_forgets_every_entry() {
        let mut map = Map::new();
        use_for(&mut map, 50);
        assert_eq!(map.get(&7), Some(&14));
        map.start_over();
        assert_eq!(map.get(&7), None);
        assert!(map.is_empty());
    }
}
