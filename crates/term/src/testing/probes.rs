//! How far the store's hash table probes to find its nodes.
//!
//! The table that finds a node by its contents is a `hashbrown` table: a
//! power of two of slots, at most seven eighths of them full, in groups of
//! sixteen. A node's hash picks the slot a search starts at, from its low
//! bits, and a tag of seven bits, from its top bits; a search reads the
//! tags of a group at a time, compares the node with every slot whose tag
//! matches, and goes on to the group one further, then two, then three and
//! so on, until it finds the node, or, for a node not there yet, a group
//! with an empty slot. A hash that spreads the nodes well finds nearly
//! every one in its first group.
//!
//! The table itself does not say where it put anything, so this module
//! builds the same table again from the store's nodes, in the order they
//! were built, by the same rules, growing it as the store's table grows,
//! and counts the groups each search reads. It is a model of the table,
//! not the table: it assumes slots are filled one node at a time as
//! [`intern`](crate::TermStore::intern) fills them, from an empty store.

use crate::TermStore;

/// Slots in a group: what one read of the tags covers.
const GROUP: usize = 16;

/// What searches for the nodes of a store cost: the groups of tags read,
/// and the nodes compared in vain because their tag matched.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct ProbeLengths {
    /// The nodes counted.
    pub nodes: usize,
    /// Groups read to find a node that is there, in the final table, on
    /// average: one if every node is in the group its hash points at.
    pub mean: f64,
    /// Ninety-nine nodes in a hundred are found in at most so many groups.
    pub p99: u32,
    /// The most groups read to find a node.
    pub maximum: u32,
    /// Groups read to add a node, on average, over the store's growth: up
    /// to a group with an empty slot.
    pub insertion_mean: f64,
    /// Nodes compared with the one sought though they differ, because their
    /// tag is the same, per search for a node that is there.
    pub false_matches: f64,
}

/// The probe lengths of the nodes of `store` in a table built from them in
/// order. Takes time and memory in proportion to the store.
#[must_use]
pub fn probe_lengths(store: &TermStore) -> ProbeLengths {
    let hashes: Vec<u64> = (0..store.len()).map(|position| store.hash_at(position)).collect();
    probe_lengths_of(&hashes)
}

/// The probe lengths of nodes with the hashes `hashes`, added in order.
fn probe_lengths_of(hashes: &[u64]) -> ProbeLengths {
    let (table, insertion_groups) = built(hashes);

    let mut lengths: Vec<u32> = Vec::with_capacity(hashes.len());
    let mut false_matches = 0_u64;
    for (id, &hash) in hashes.iter().enumerate() {
        let (groups, misses) = table.find(hash, id_of(id));
        lengths.push(groups);
        false_matches += u64::from(misses);
    }
    let nodes = lengths.len();
    let total: u64 = lengths.iter().map(|&groups| u64::from(groups)).sum();
    lengths.sort_unstable();
    let at = |fraction: f64| {
        let place = ((nodes as f64) * fraction).ceil() as usize;
        lengths.get(place.saturating_sub(1)).copied().unwrap_or(0)
    };
    let per_node = |count: u64| if nodes == 0 { 0.0 } else { count as f64 / nodes as f64 };
    ProbeLengths {
        nodes,
        mean: per_node(total),
        p99: at(0.99),
        maximum: lengths.last().copied().unwrap_or(0),
        insertion_mean: per_node(insertion_groups),
        false_matches: per_node(false_matches),
    }
}

/// The table of nodes with the hashes `hashes`, added in order, and the
/// groups read to add them.
fn built(hashes: &[u64]) -> (Table, u64) {
    let mut table = Table::with_buckets(0);
    let mut groups = 0_u64;
    for (id, &hash) in hashes.iter().enumerate() {
        if table.items == table.capacity() {
            table = table.grown(hashes);
        }
        groups += u64::from(table.insert(hash, id_of(id)));
    }
    (table, groups)
}

/// A node's place in the store, as the table holds it: never zero, so
/// that zero can mean an empty slot.
fn id_of(position: usize) -> u32 {
    u32::try_from(position + 1).expect("a store holds fewer than 2^32 nodes")
}

/// The model of the table: a tag and a node for every slot.
struct Table {
    /// The tag of each slot, `None` for an empty one.
    tags: Vec<Option<u8>>,
    /// The node in each slot, by [`id_of`].
    ids: Vec<u32>,
    items: usize,
}

impl Table {
    fn with_buckets(buckets: usize) -> Self {
        Self { tags: vec![None; buckets], ids: vec![0; buckets], items: 0 }
    }

    /// The nodes the table takes before it grows: all but one slot of a
    /// small table, seven eighths of a large one.
    fn capacity(&self) -> usize {
        let buckets = self.tags.len();
        if buckets <= 8 { buckets.saturating_sub(1) } else { buckets / 8 * 7 }
    }

    /// The slots a table needs for `capacity` nodes.
    fn buckets_for(capacity: usize) -> usize {
        if capacity < 15 {
            // A table of four-byte entries holds at least three.
            match capacity.max(3) {
                0..4 => 4,
                4..8 => 8,
                _ => 16,
            }
        } else {
            (capacity * 8 / 7).next_power_of_two()
        }
    }

    /// The table one node larger than full, with the nodes moved over in
    /// the order of their slots.
    fn grown(&self, hashes: &[u64]) -> Self {
        let capacity = (self.items + 1).max(self.capacity() + 1);
        let mut grown = Self::with_buckets(Self::buckets_for(capacity));
        for &id in self.ids.iter().filter(|&&id| id != 0) {
            grown.insert(hashes[id as usize - 1], id);
        }
        grown
    }

    /// The first slot of the search for `hash`, and its tag.
    fn start(&self, hash: u64) -> (usize, u8) {
        let mask = self.tags.len() - 1;
        (usize::try_from(hash).unwrap_or(usize::MAX) & mask, (hash >> 57) as u8)
    }

    /// The slots of the group that starts at `position`.
    fn group(&self, position: usize) -> impl Iterator<Item = usize> + use<> {
        let buckets = self.tags.len();
        (0..GROUP.min(buckets)).map(move |offset| (position + offset) & (buckets - 1))
    }

    /// Puts `id` in the first empty slot of the search for `hash`, and
    /// returns the groups read.
    fn insert(&mut self, hash: u64, id: u32) -> u32 {
        let (mut position, tag) = self.start(hash);
        let mask = self.tags.len() - 1;
        let (mut stride, mut groups) = (0, 1);
        loop {
            if let Some(slot) = self.group(position).find(|&slot| self.tags[slot].is_none()) {
                self.tags[slot] = Some(tag);
                self.ids[slot] = id;
                self.items += 1;
                return groups;
            }
            stride += GROUP;
            position = (position + stride) & mask;
            groups += 1;
        }
    }

    /// The groups read to find `id` by `hash`, and the slots compared in
    /// vain on the way.
    fn find(&self, hash: u64, id: u32) -> (u32, u32) {
        let (mut position, tag) = self.start(hash);
        let mask = self.tags.len() - 1;
        let (mut stride, mut groups, mut misses) = (0, 1, 0);
        loop {
            for slot in self.group(position) {
                if self.tags[slot] == Some(tag) {
                    if self.ids[slot] == id {
                        return (groups, misses);
                    }
                    misses += 1;
                }
            }
            stride += GROUP;
            position = (position + stride) & mask;
            groups += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{church_numeral, encoded_values, tower};

    #[test]
    fn the_model_grows_as_the_stores_table_grows() {
        let mut store = TermStore::new();
        let mut hashes = Vec::new();
        for count in 0..5_000_u32 {
            let node = store.var(crate::Index::new(count));
            hashes.push(store.hash_at(node.position()));
            let (table, _) = built(&hashes);
            assert_eq!(table.capacity(), store.table_capacity(), "{} nodes", count + 1);
        }
    }

    #[test]
    fn a_hash_that_puts_every_node_in_few_groups_probes_far() {
        // Sixteen starting places for ten thousand nodes.
        let hashes: Vec<u64> = (0..10_000_u64).map(|node| (node % 16) * 1024).collect();
        let lengths = probe_lengths_of(&hashes);
        assert!(lengths.mean > 10.0, "{lengths:?}");
        // The same nodes spread by a hash that mixes.
        let mixed: Vec<u64> =
            (0..10_000_u64).map(|node| node.wrapping_mul(K) ^ (node << 59)).collect();
        assert!(probe_lengths_of(&mixed).mean < 1.1);
    }

    /// An odd constant with its bits spread, for the test above.
    const K: u64 = 0x9e37_79b9_7f4a_7c15;

    #[test]
    fn values_written_as_terms_are_found_in_their_first_group() {
        let mut store = TermStore::new();
        encoded_values(&mut store, 100_000, 64, 24, 1);
        assert!(store.len() > 500_000, "{}", store.len());
        let lengths = probe_lengths(&store);
        assert!(lengths.mean < 1.01, "{lengths:?}");
        assert!(lengths.p99 <= 1 && lengths.maximum <= 4, "{lengths:?}");
        assert!(lengths.insertion_mean < 1.2, "{lengths:?}");
        assert!(lengths.false_matches < 0.01, "{lengths:?}");
    }

    /// A chain of applications to sixteen variables, each built on the
    /// last, found in a table of 2²⁷ buckets, which a store of some sixty
    /// million nodes has: such a table takes a node's bucket from bits 0 to
    /// 26 of its hash. A test cannot build that many, so it builds a few
    /// hundred thousand and looks them up in a table of 2¹⁹ buckets by bits
    /// 8 to 26, the top of those the large table uses, and checks that they
    /// are found at once there too. A hash that keeps bit 26 fixed for this
    /// shape, as `FxHash` does, gives them half of the table's buckets.
    #[test]
    fn a_chain_applied_to_sixteen_variables_is_found_at_once_by_the_bits_a_large_table_uses() {
        let mut store = TermStore::new();
        let variables: Vec<_> = (0..16).map(|index| store.var(crate::Index::new(index))).collect();
        let mut chain = variables[0];
        for argument in 0..1 << 18 {
            chain = store.app(chain, variables[argument % 16]);
        }
        let hashes: Vec<u64> =
            (0..store.len()).map(|position| store.hash_at(position).rotate_right(8)).collect();
        let lengths = probe_lengths_of(&hashes);
        assert!(lengths.mean < 1.01 && lengths.maximum <= 4, "{lengths:?}");
        assert!(lengths.insertion_mean < 1.2, "{lengths:?}");
    }

    #[test]
    fn a_long_chain_of_applications_and_a_tower_of_binders_are_found_at_once() {
        let mut store = TermStore::new();
        church_numeral(&mut store, 1 << 18);
        tower(&mut store, 1 << 18);
        let lengths = probe_lengths(&store);
        assert!(lengths.mean < 1.01 && lengths.maximum <= 4, "{lengths:?}");
    }
}
