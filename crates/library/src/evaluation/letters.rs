//! The terms of small values a store holds, found again by value: what the
//! terms of many values are built over, such as the weights of the rows of
//! a matrix.

use std::collections::HashMap;

use lambda_term::{StoreId, TermId, TermStore};

/// The terms of small values in one store, by kind and value: built the
/// first time a value of a kind is asked for, and found by a lookup every
/// time after, so that a row of weights in a store that holds them is built
/// over the weights' terms without walking any of them again. It is good
/// for one store; asked about another, it forgets and starts again.
#[derive(Debug, Default)]
pub(crate) struct Letters {
    store: Option<StoreId>,
    terms: HashMap<(u64, i64), TermId>,
}

impl Letters {
    /// The term of `value` of the kind `kind` in `store`: the one built
    /// before, or the one `build` builds now, remembered.
    pub(crate) fn term(
        &mut self,
        store: &mut TermStore,
        kind: u64,
        value: i64,
        build: impl FnOnce(&mut TermStore) -> TermId,
    ) -> TermId {
        if self.store != Some(store.identity()) {
            self.terms.clear();
            self.store = Some(store.identity());
        }
        *self.terms.entry((kind, value)).or_insert_with(|| build(store))
    }

    /// The number of values remembered.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.terms.len()
    }
}
