//! A value for each of some terms.

use std::fmt;
use std::ops::Index;

use super::index::SlotIndex;
use crate::store::{StoreId, TermId, TermStore};

/// A value of type `T` for each of some terms of one store.
///
/// See the [module](super) for what a table costs and why: in short, a
/// lookup is five memory reads and no hashing, and time and memory depend on
/// the entries, never on the size of the store.
///
/// ```
/// use lambda_term::{Index, TermStore, TermTable};
///
/// let mut store = TermStore::new();
/// let x = store.var(Index::ZERO);
/// let identity = store.abs(x);
///
/// let mut names = TermTable::new();
/// names.insert(identity, "identity");
/// assert_eq!(names.get(identity), Some(&"identity"));
/// assert_eq!(names.get(x), None);
/// assert_eq!(names.len(), 1);
/// ```
#[derive(Clone)]
pub struct TermTable<T> {
    /// Where in `values` the value of a term is, by the term's position.
    index: SlotIndex,
    /// The values, in the order in which their terms were first inserted.
    values: Vec<T>,
    /// The store the table is attached to, if any.
    store: Option<StoreId>,
}

impl<T> TermTable<T> {
    /// An empty table, attached to no store.
    #[must_use]
    pub const fn new() -> Self {
        Self { index: SlotIndex::new(), values: Vec::new(), store: None }
    }

    /// The number of terms that have a value.
    #[must_use]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Whether no term has a value.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// The value of `term`, if it has one.
    #[must_use]
    pub fn get(&self, term: TermId) -> Option<&T> {
        let slot = self.index.get(position_of(term))?;
        Some(&self.values[slot as usize])
    }

    /// Whether `term` has a value.
    #[must_use]
    pub fn contains(&self, term: TermId) -> bool {
        self.index.get(position_of(term)).is_some()
    }

    /// Gives `term` the value `value` and returns the value it had before,
    /// if any.
    pub fn insert(&mut self, term: TermId, value: T) -> Option<T> {
        let next = u32::try_from(self.values.len()).expect("a store holds fewer than 2^32 terms");
        match self.index.claim(position_of(term), next) {
            None => {
                self.values.push(value);
                None
            }
            Some(existing) => Some(std::mem::replace(&mut self.values[existing as usize], value)),
        }
    }

    /// Where the value of `term` is among the values, if it has one. The
    /// place of a value never changes while the table is not cleared, so it
    /// is a cheaper handle on the value than the term: [`at`](Self::at)
    /// reads it back without consulting the index.
    pub(crate) fn slot(&self, term: TermId) -> Option<u32> {
        self.index.get(position_of(term))
    }

    /// The value at a place that [`slot`](Self::slot) or
    /// [`insert_new`](Self::insert_new) returned.
    pub(crate) fn at(&self, slot: u32) -> &T {
        &self.values[slot as usize]
    }

    /// Gives `term`, which has no value yet, the value `value`, and returns
    /// the place of the value.
    ///
    /// # Panics
    ///
    /// Panics if `term` has a value.
    pub(crate) fn insert_new(&mut self, term: TermId, value: T) -> u32 {
        let slot = u32::try_from(self.values.len()).expect("a store holds fewer than 2^32 terms");
        let existing = self.index.claim(position_of(term), slot);
        assert!(existing.is_none(), "term {term:?} has a value already");
        self.values.push(value);
        slot
    }

    /// Removes every entry. The memory is kept for the entries to come.
    pub fn clear(&mut self) {
        self.index.clear();
        self.values.clear();
    }

    /// Makes the table one about the terms of `store`.
    ///
    /// Nothing happens if the table is already attached to this very store.
    /// Otherwise the table is [cleared](Self::clear) first: what it held
    /// was recorded under the handles of another store, or of a clone that
    /// has since gone its own way, or before the table was attached to
    /// anything, and says nothing about this one.
    ///
    /// Call this once before a batch of lookups and insertions whenever the
    /// table outlives a single use; [`get`](Self::get) and
    /// [`insert`](Self::insert) themselves never look at the store.
    pub fn attach(&mut self, store: &TermStore) {
        let identity = store.identity();
        if self.store != Some(identity) {
            self.clear();
            self.store = Some(identity);
        }
    }

    /// The number of four-byte cells in the index that finds the entries.
    ///
    /// The index has a root block of 256 cells as soon as the table has an
    /// entry, and at most three more blocks for every entry; entries with
    /// neighbouring handles share theirs. The size of the store plays no
    /// part. This is the measure of the table's overhead: its other memory
    /// is the values themselves.
    #[must_use]
    pub fn index_cells(&self) -> usize {
        self.index.cells()
    }
}

/// The position of a term as the index wants it.
fn position_of(term: TermId) -> u32 {
    term.to_raw().get() - 1
}

impl<T> Default for TermTable<T> {
    fn default() -> Self {
        Self::new()
    }
}

/// The value of a term that has one.
///
/// # Panics
///
/// Panics if the term has no value.
impl<T> Index<TermId> for TermTable<T> {
    type Output = T;

    fn index(&self, term: TermId) -> &T {
        match self.get(term) {
            Some(value) => value,
            None => panic!("the table has no entry for term {term:?}"),
        }
    }
}

/// The number of entries; the entries themselves can be millions.
impl<T> fmt::Debug for TermTable<T> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.debug_struct("TermTable").field("entries", &self.values.len()).finish()
    }
}

#[cfg(test)]
mod tests {
    use super::super::index::{BLOCK_CELLS, BLOCKS_PER_ENTRY};
    use super::*;
    use crate::binding::Index as VariableIndex;

    /// A store of `count` distinct terms, and their handles in order.
    fn store_of(count: u32) -> (TermStore, Vec<TermId>) {
        let mut store = TermStore::new();
        let terms = (0..count).map(|index| store.var(VariableIndex::new(index))).collect();
        (store, terms)
    }

    #[test]
    fn a_new_table_is_empty() {
        let table: TermTable<u8> = TermTable::default();
        let (_, terms) = store_of(1);
        assert!(table.is_empty());
        assert_eq!(table.len(), 0);
        assert_eq!(table.get(terms[0]), None);
        assert!(!table.contains(terms[0]));
        assert_eq!(table.index_cells(), 0);
        assert_eq!(format!("{table:?}"), "TermTable { entries: 0 }");
    }

    #[test]
    fn values_read_back_under_the_term_they_were_inserted_for() {
        let (_, terms) = store_of(1_000);
        let mut table = TermTable::new();
        // Insertion order is unrelated to handle order.
        for term in terms.iter().rev().step_by(3) {
            assert_eq!(table.insert(*term, term.to_raw().get() * 10), None);
        }
        for (position, term) in terms.iter().rev().enumerate() {
            let expected = (position % 3 == 0).then(|| term.to_raw().get() * 10);
            assert_eq!(table.get(*term).copied(), expected);
            assert_eq!(table.contains(*term), expected.is_some());
        }
        assert_eq!(table.len(), 334);
        assert!(!table.is_empty());
        assert_eq!(table[terms[999]], 10_000);
    }

    #[test]
    fn inserting_again_replaces_the_value_and_returns_the_old_one() {
        let (_, terms) = store_of(3);
        let mut table = TermTable::new();
        assert_eq!(table.insert(terms[0], 'a'), None);
        assert_eq!(table.insert(terms[1], 'b'), None);
        assert_eq!(table.insert(terms[0], 'c'), Some('a'));
        assert_eq!(table.len(), 2);
        assert_eq!((table[terms[0]], table[terms[1]]), ('c', 'b'));
        // A later entry is not disturbed by the replacement.
        assert_eq!(table.insert(terms[2], 'd'), None);
        assert_eq!((table[terms[0]], table[terms[1]], table[terms[2]]), ('c', 'b', 'd'));
    }

    #[test]
    fn a_value_keeps_its_place_and_reads_back_from_it() {
        let (_, terms) = store_of(4);
        let mut table = TermTable::new();
        assert_eq!(table.slot(terms[2]), None);
        let first = table.insert_new(terms[2], 'a');
        let second = table.insert_new(terms[0], 'b');
        assert_ne!(first, second);
        assert_eq!((table.slot(terms[2]), table.slot(terms[0])), (Some(first), Some(second)));
        assert_eq!((*table.at(first), *table.at(second)), ('a', 'b'));
        // Replacing a value and adding others moves nothing.
        assert_eq!(table.insert(terms[2], 'c'), Some('a'));
        let third = table.insert_new(terms[3], 'd');
        assert_eq!(table.slot(terms[2]), Some(first));
        assert_eq!((*table.at(first), *table.at(second), *table.at(third)), ('c', 'b', 'd'));
        assert_eq!(table.len(), 3);
    }

    #[test]
    #[should_panic(expected = "term #1 has a value already")]
    fn inserting_as_new_what_has_a_value_panics_with_the_term() {
        let (_, terms) = store_of(1);
        let mut table = TermTable::new();
        table.insert_new(terms[0], 1);
        table.insert_new(terms[0], 2);
    }

    #[test]
    #[should_panic(expected = "the table has no entry for term #2")]
    fn indexing_a_term_without_a_value_panics_with_the_term() {
        let (_, terms) = store_of(2);
        let mut table = TermTable::new();
        table.insert(terms[0], 1);
        let _ = table[terms[1]];
    }

    #[test]
    fn clearing_empties_the_table_and_keeps_its_memory() {
        let (_, terms) = store_of(5_000);
        let mut table = TermTable::new();
        for term in &terms {
            table.insert(*term, [0_u64; 4]);
        }
        let capacity = table.values.capacity();
        table.clear();
        assert!(table.is_empty());
        assert_eq!(table.index_cells(), 0);
        assert!(terms.iter().all(|term| !table.contains(*term)));
        assert_eq!(table.values.capacity(), capacity);
        table.insert(terms[4_000], [1; 4]);
        assert_eq!(table.len(), 1);
        assert_eq!(table.get(terms[4_000]), Some(&[1; 4]));
        assert_eq!(table.get(terms[4_001]), None);
    }

    #[test]
    fn the_index_grows_with_the_entries_not_with_the_store() {
        // One entry at the top of a large store costs what one entry in a
        // store of its own costs.
        let (_, small) = store_of(1);
        let (_, large) = store_of(1_000_000);
        let mut in_small = TermTable::new();
        in_small.insert(small[0], ());
        let mut in_large = TermTable::new();
        in_large.insert(large[999_999], ());
        assert_eq!(in_small.index_cells(), BLOCKS_PER_ENTRY * BLOCK_CELLS);
        assert_eq!(in_large.index_cells(), BLOCKS_PER_ENTRY * BLOCK_CELLS);

        // Entries for a whole run of handles cost about a cell each.
        let mut dense = TermTable::new();
        for term in &large {
            dense.insert(*term, ());
        }
        let leaves = 1_000_000_usize.div_ceil(BLOCK_CELLS);
        let above_leaves = leaves.div_ceil(BLOCK_CELLS);
        assert_eq!(dense.index_cells(), (1 + 1 + above_leaves + leaves) * BLOCK_CELLS);
        assert!(dense.index_cells() < 1_000_000 + 1_000_000 / 100);

        // The worst case is entries scattered one to a leaf.
        let mut scattered = TermTable::new();
        for term in large.iter().step_by(BLOCK_CELLS) {
            scattered.insert(*term, ());
        }
        assert!(scattered.index_cells() <= scattered.len() * BLOCKS_PER_ENTRY * BLOCK_CELLS);
    }

    #[test]
    fn attaching_to_the_same_store_keeps_the_entries() {
        let (store, terms) = store_of(4);
        let mut table = TermTable::new();
        table.attach(&store);
        table.insert(terms[1], "kept");
        table.attach(&store);
        assert_eq!(table.get(terms[1]), Some(&"kept"));
    }

    #[test]
    fn attaching_to_another_store_empties_the_table() {
        let (first, terms) = store_of(4);
        let (second, same_handles) = store_of(4);
        assert_eq!(terms, same_handles);
        let mut table = TermTable::new();
        table.attach(&first);
        table.insert(terms[1], "about the first store");
        table.attach(&second);
        assert!(table.is_empty());
        table.insert(terms[1], "about the second store");
        // Going back is a change of store like any other.
        table.attach(&first);
        assert!(table.is_empty());
    }

    #[test]
    fn a_clone_of_the_store_counts_as_another_store() {
        let (store, terms) = store_of(4);
        let mut table = TermTable::new();
        table.attach(&store);
        table.insert(terms[0], 1);
        table.attach(&store.clone());
        assert!(table.is_empty());
    }

    #[test]
    fn entries_made_before_the_first_attachment_are_dropped() {
        let (store, terms) = store_of(2);
        let mut table = TermTable::new();
        table.insert(terms[0], 1);
        table.attach(&store);
        assert!(table.is_empty());
    }

    #[test]
    fn a_cloned_table_is_attached_to_the_same_store() {
        let (store, terms) = store_of(2);
        let mut table = TermTable::new();
        table.attach(&store);
        table.insert(terms[0], 1);
        let mut copy = table.clone();
        copy.attach(&store);
        assert_eq!(copy.get(terms[0]), Some(&1));
    }
}
