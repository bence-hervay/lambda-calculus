//! Digesting terms, one at a time or many sharing their subterms.

use super::node::node_digest;
use super::term_digest::TermDigest;
use crate::store::{TermId, TermStore};
use crate::table::TermTable;
use crate::traversal::tabulate;

/// Digests the terms of a store and remembers the digest of every subterm
/// it has met, so that a term costs only the subterms not met before: the
/// terms of a reduction sequence, or values that share their parts, cost
/// about one visit for each node of the store between them.
///
/// It belongs to one store at a time, as a [`TermTable`] does: handed
/// another store, or a clone of the first, it forgets what it knew and
/// starts again.
///
/// ```
/// use lambda_term::{Digester, Index, TermStore, term_digest};
///
/// let mut store = TermStore::new();
/// let x = store.var(Index::ZERO);
/// let identity = store.abs(x);
/// let applied = store.app(identity, identity);
///
/// let mut digester = Digester::new();
/// let first = digester.digest(&store, identity);
/// assert_eq!(digester.subterms(), 2);
/// // Only the application is new.
/// let second = digester.digest(&store, applied);
/// assert_eq!(digester.subterms(), 3);
/// assert_ne!(first, second);
/// assert_eq!(second, term_digest(&store, applied));
/// ```
#[derive(Clone, Default, Debug)]
pub struct Digester {
    table: TermTable<TermDigest>,
}

impl Digester {
    /// A digester that has met no term.
    #[must_use]
    pub const fn new() -> Self {
        Self { table: TermTable::new() }
    }

    /// The digest of `term`, a term of `store`, with one visit to each of
    /// its distinct subterms not met before, on a stack of its own.
    pub fn digest(&mut self, store: &TermStore, term: TermId) -> TermDigest {
        tabulate(store, term, &mut self.table, |_, node| node_digest(node))
    }

    /// The number of distinct subterms whose digests it holds: each cost
    /// one visit, and none costs another until the store changes.
    #[must_use]
    pub fn subterms(&self) -> usize {
        self.table.len()
    }
}

/// The digest of `term`, a term of `store`, with a [`Digester`] used once.
#[must_use]
pub fn term_digest(store: &TermStore, term: TermId) -> TermDigest {
    Digester::new().digest(store, term)
}
