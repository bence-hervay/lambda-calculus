//! A set of terms.

use std::fmt;

use super::term_table::TermTable;
use crate::store::{TermId, TermStore};

/// A set of terms of one store.
///
/// The set costs what a [`TermTable`] without values costs: see the
/// [module](super). Membership is four memory reads and no hashing, and time
/// and memory depend on the members, never on the size of the store.
///
/// ```
/// use lambda_term::{Index, TermSet, TermStore};
///
/// let mut store = TermStore::new();
/// let x = store.var(Index::ZERO);
/// let identity = store.abs(x);
///
/// let mut seen = TermSet::new();
/// assert!(seen.insert(identity));
/// assert!(!seen.insert(identity), "it was there already");
/// assert!(seen.contains(identity) && !seen.contains(x));
/// ```
#[derive(Clone, Default)]
pub struct TermSet {
    members: TermTable<()>,
}

impl TermSet {
    /// An empty set, attached to no store.
    #[must_use]
    pub const fn new() -> Self {
        Self { members: TermTable::new() }
    }

    /// The number of terms in the set.
    #[must_use]
    pub fn len(&self) -> usize {
        self.members.len()
    }

    /// Whether the set has no terms.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.members.is_empty()
    }

    /// Whether `term` is in the set.
    #[must_use]
    pub fn contains(&self, term: TermId) -> bool {
        self.members.contains(term)
    }

    /// Adds `term` to the set. Returns whether it was new.
    pub fn insert(&mut self, term: TermId) -> bool {
        self.members.insert(term, ()).is_none()
    }

    /// Removes every term. The memory is kept for the terms to come.
    pub fn clear(&mut self) {
        self.members.clear();
    }

    /// Makes the set one of terms of `store`, emptying it first unless it is
    /// already attached to this very store. See [`TermTable::attach`].
    pub fn attach(&mut self, store: &TermStore) {
        self.members.attach(store);
    }
}

/// The number of members; the members themselves can be millions.
impl fmt::Debug for TermSet {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.debug_struct("TermSet").field("members", &self.len()).finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::binding::Index;

    fn store_of(count: u32) -> (TermStore, Vec<TermId>) {
        let mut store = TermStore::new();
        let terms = (0..count).map(|index| store.var(Index::new(index))).collect();
        (store, terms)
    }

    #[test]
    fn a_term_is_a_member_once_it_is_inserted() {
        let (_, terms) = store_of(600);
        let mut set = TermSet::new();
        assert!(set.is_empty());
        for term in terms.iter().step_by(2) {
            assert!(set.insert(*term));
        }
        assert!(!set.is_empty());
        for term in terms.iter().step_by(4) {
            assert!(!set.insert(*term), "{term:?} was inserted before");
        }
        assert_eq!(set.len(), 300);
        for (position, term) in terms.iter().enumerate() {
            assert_eq!(set.contains(*term), position % 2 == 0);
        }
        assert_eq!(format!("{set:?}"), "TermSet { members: 300 }");
    }

    #[test]
    fn clearing_and_changing_the_store_both_empty_the_set() {
        let (store, terms) = store_of(3);
        let mut set = TermSet::default();
        set.attach(&store);
        set.insert(terms[0]);
        set.attach(&store);
        assert!(set.contains(terms[0]), "the same store keeps the members");
        set.clear();
        assert!(!set.contains(terms[0]));
        set.insert(terms[1]);
        set.attach(&store.clone());
        assert!(set.is_empty(), "a clone is another store");
    }

    #[test]
    fn a_set_carries_no_values() {
        let (_, terms) = store_of(1_000);
        let mut set = TermSet::new();
        for term in &terms {
            set.insert(*term);
        }
        // About one index cell per member, and nothing else.
        assert!(set.members.index_cells() < 2_000);
    }
}
