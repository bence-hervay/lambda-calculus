//! Where the walks of the shared form write: a counter or the store, the
//! store of the terms read or another one.
//!
//! A walk that builds a term is run twice, once to count the nodes it
//! would build and once to build them, and everything it remembers on the
//! way is keyed by what it reads, never by what it built, so that the two
//! runs do exactly the same.

use lambda_term::{Importer, Index, Node, TermId, TermSet, TermStore};

/// What a walk writes to.
pub(crate) trait Sink {
    type Term: Copy;
    /// The store the walk reads from.
    fn store(&self) -> &TermStore;
    fn variable(&mut self, index: u32) -> Self::Term;
    fn abstraction(&mut self, body: Self::Term) -> Self::Term;
    fn application(&mut self, function: Self::Term, argument: Self::Term) -> Self::Term;
    /// A term of the store, used as it is.
    fn existing(&mut self, term: TermId) -> Self::Term;
    /// Whether the walk can stop here: a counter has gone past its limit.
    fn is_full(&self) -> bool {
        false
    }
}

/// Counts the nodes it is asked to build: each adds at most one node to
/// the store.
pub(crate) struct Count<'a> {
    store: &'a TermStore,
    pub(crate) nodes: u64,
    /// The count past which a walk that checks can stop.
    limit: u64,
}

impl<'a> Count<'a> {
    /// A counter that never fills.
    pub(crate) fn new(store: &'a TermStore) -> Self {
        Self::up_to(store, u64::MAX)
    }

    /// A counter that is full once it has counted more than `limit`.
    pub(crate) fn up_to(store: &'a TermStore, limit: u64) -> Self {
        Self { store, nodes: 0, limit }
    }
}

impl Sink for Count<'_> {
    type Term = ();
    fn store(&self) -> &TermStore {
        self.store
    }
    fn variable(&mut self, _: u32) {
        self.nodes += 1;
    }
    fn abstraction(&mut self, (): ()) {
        self.nodes += 1;
    }
    fn application(&mut self, (): (), (): ()) {
        self.nodes += 1;
    }
    fn existing(&mut self, _: TermId) {}
    fn is_full(&self) -> bool {
        self.nodes > self.limit
    }
}

/// Builds the nodes in the store.
pub(crate) struct Build<'a> {
    pub(crate) store: &'a mut TermStore,
}

impl Sink for Build<'_> {
    type Term = TermId;
    fn store(&self) -> &TermStore {
        self.store
    }
    fn variable(&mut self, index: u32) -> TermId {
        self.store.var(Index::new(index))
    }
    fn abstraction(&mut self, body: TermId) -> TermId {
        self.store.abs(body)
    }
    fn application(&mut self, function: TermId, argument: TermId) -> TermId {
        self.store.app(function, argument)
    }
    fn existing(&mut self, term: TermId) -> TermId {
        term
    }
}

/// Counts the nodes a build into another store adds to it at most: those
/// it is asked to build, and every distinct subterm of the terms of the
/// store read that it is given as they are, which the build copies.
pub(crate) struct CountCopies<'a> {
    store: &'a TermStore,
    pub(crate) nodes: u64,
    /// The subterms of the store read counted so far.
    copied: &'a mut TermSet,
    pending: &'a mut Vec<TermId>,
}

impl<'a> CountCopies<'a> {
    /// A counter that has counted nothing, its tables emptied.
    pub(crate) fn new(
        store: &'a TermStore,
        copied: &'a mut TermSet,
        pending: &'a mut Vec<TermId>,
    ) -> Self {
        copied.attach(store);
        copied.clear();
        pending.clear();
        Self { store, nodes: 0, copied, pending }
    }
}

impl Sink for CountCopies<'_> {
    type Term = ();
    fn store(&self) -> &TermStore {
        self.store
    }
    fn variable(&mut self, _: u32) {
        self.nodes += 1;
    }
    fn abstraction(&mut self, (): ()) {
        self.nodes += 1;
    }
    fn application(&mut self, (): (), (): ()) {
        self.nodes += 1;
    }
    fn existing(&mut self, term: TermId) {
        self.pending.push(term);
        while let Some(term) = self.pending.pop() {
            if !self.copied.insert(term) {
                continue;
            }
            self.nodes += 1;
            match self.store.node(term) {
                Node::Var(_) => {}
                Node::Abs(body) => self.pending.push(body),
                Node::App(function, argument) => self.pending.extend([function, argument]),
            }
        }
    }
}

/// Builds the nodes in another store than the one read, into which it
/// copies the terms of the store read that it is given as they are.
pub(crate) struct Export<'a> {
    pub(crate) from: &'a TermStore,
    pub(crate) into: &'a mut TermStore,
    pub(crate) importer: &'a mut Importer,
}

impl Sink for Export<'_> {
    type Term = TermId;
    fn store(&self) -> &TermStore {
        self.from
    }
    fn variable(&mut self, index: u32) -> TermId {
        self.into.var(Index::new(index))
    }
    fn abstraction(&mut self, body: TermId) -> TermId {
        self.into.abs(body)
    }
    fn application(&mut self, function: TermId, argument: TermId) -> TermId {
        self.into.app(function, argument)
    }
    fn existing(&mut self, term: TermId) -> TermId {
        self.importer.import(self.from, term, self.into)
    }
}
