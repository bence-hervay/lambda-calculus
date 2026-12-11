//! The hash-consed arena that owns every term.

mod id;
mod metadata;
mod node;

use std::fmt;
use std::hash::BuildHasher;

use hashbrown::HashTable;
use hashbrown::hash_table::Entry;
use rustc_hash::FxBuildHasher;

pub use self::id::TermId;
use self::metadata::Metadata;
pub use self::node::Node;
use self::node::PackedNode;
use crate::binding::{Depth, Index};

/// An append-only arena of lambda terms with maximal sharing.
///
/// Terms are built bottom-up with [`var`](Self::var), [`abs`](Self::abs) and
/// [`app`](Self::app). Building a term that already exists returns the existing
/// handle, so within one store:
///
/// * handle equality is structural (alpha-) equality, in constant time;
/// * a term is stored as a directed acyclic graph, however often its subterms
///   repeat when it is written out as a tree;
/// * facts that depend only on the term itself ([`free_depth`](Self::free_depth),
///   [`has_redex`](Self::has_redex)) are computed once and answered in
///   constant time.
///
/// Nodes are never removed or changed, so a handle stays valid for the life of
/// the store.
#[derive(Clone, Default)]
pub struct TermStore {
    nodes: Vec<PackedNode>,
    metadata: Vec<Metadata>,
    /// Handles of all nodes, keyed by node contents.
    interned: HashTable<TermId>,
}

impl TermStore {
    /// Creates an empty store.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an empty store with room for `capacity` distinct nodes.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            nodes: Vec::with_capacity(capacity),
            metadata: Vec::with_capacity(capacity),
            interned: HashTable::with_capacity(capacity),
        }
    }

    /// The number of distinct nodes in the store.
    #[must_use]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Whether the store holds no nodes at all.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// The variable with the given de Bruijn index.
    pub fn var(&mut self, index: Index) -> TermId {
        self.intern(Node::Var(index))
    }

    /// The abstraction `λ. body`.
    pub fn abs(&mut self, body: TermId) -> TermId {
        self.intern(Node::Abs(body))
    }

    /// The application `function argument`.
    pub fn app(&mut self, function: TermId, argument: TermId) -> TermId {
        self.intern(Node::App(function, argument))
    }

    /// `count` nested abstractions around `body`.
    pub fn abs_many(&mut self, count: u32, body: TermId) -> TermId {
        (0..count).fold(body, |term, _| self.abs(term))
    }

    /// `head` applied to each of `arguments` in turn, associating to the left.
    pub fn app_many(
        &mut self,
        head: TermId,
        arguments: impl IntoIterator<Item = TermId>,
    ) -> TermId {
        arguments.into_iter().fold(head, |function, argument| self.app(function, argument))
    }

    /// The handle of `node`, creating the node if it is new.
    pub fn intern(&mut self, node: Node) -> TermId {
        let packed = PackedNode::pack(node);
        let Self { nodes, metadata, interned } = self;
        let hash = hash_of(packed);
        let entry = interned.entry(
            hash,
            |&existing| nodes[existing.position()] == packed,
            |&existing| hash_of(nodes[existing.position()]),
        );
        match entry {
            Entry::Occupied(occupied) => *occupied.get(),
            Entry::Vacant(vacant) => {
                let id = TermId::from_position(nodes.len());
                let facts = describe(node, nodes, metadata);
                vacant.insert(id);
                nodes.push(packed);
                metadata.push(facts);
                id
            }
        }
    }

    /// The shape of a term and the handles of its immediate subterms.
    #[must_use]
    pub fn node(&self, term: TermId) -> Node {
        self.nodes[term.position()].unpack()
    }

    /// Whether `term` is an abstraction.
    #[must_use]
    pub fn is_abs(&self, term: TermId) -> bool {
        self.nodes[term.position()].is_abs()
    }

    /// The number of enclosing binders `term` needs for all of its variables to
    /// be bound. A closed term has free depth zero.
    #[must_use]
    pub fn free_depth(&self, term: TermId) -> Depth {
        self.metadata[term.position()].free_depth()
    }

    /// Whether `term` has no free variables.
    #[must_use]
    pub fn is_closed(&self, term: TermId) -> bool {
        self.free_depth(term) == Depth::ZERO
    }

    /// Whether `term` contains a beta-redex anywhere, that is, whether it is
    /// *not* in beta-normal form.
    #[must_use]
    pub fn has_redex(&self, term: TermId) -> bool {
        self.metadata[term.position()].has_redex()
    }

    /// Whether `term` is in beta-normal form.
    #[must_use]
    pub fn is_normal(&self, term: TermId) -> bool {
        !self.has_redex(term)
    }

    /// Whether `term` is itself a beta-redex: an abstraction applied to an
    /// argument.
    #[must_use]
    pub fn is_redex(&self, term: TermId) -> bool {
        matches!(self.node(term), Node::App(function, _) if self.is_abs(function))
    }
}

impl fmt::Debug for TermStore {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.debug_struct("TermStore").field("nodes", &self.nodes.len()).finish()
    }
}

/// Hashes a node by its contents.
fn hash_of(node: PackedNode) -> u64 {
    FxBuildHasher.hash_one(node.key())
}

/// Computes the cached facts of a new node from those of its subterms.
fn describe(node: Node, nodes: &[PackedNode], metadata: &[Metadata]) -> Metadata {
    match node {
        Node::Var(index) => Metadata::new(index.binding_depth(), false),
        Node::Abs(body) => {
            let body = metadata[body.position()];
            Metadata::new(body.free_depth().outside_binder(), body.has_redex())
        }
        Node::App(function, argument) => {
            let is_redex = nodes[function.position()].is_abs();
            let function = metadata[function.position()];
            let argument = metadata[argument.position()];
            Metadata::new(
                function.free_depth().max(argument.free_depth()),
                is_redex || function.has_redex() || argument.has_redex(),
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn var(store: &mut TermStore, index: u32) -> TermId {
        store.var(Index::new(index))
    }

    #[test]
    fn equal_terms_share_one_handle() {
        let mut store = TermStore::new();
        let first = {
            let x = var(&mut store, 0);
            let xx = store.app(x, x);
            store.abs(xx)
        };
        let nodes_after_first = store.len();
        let second = {
            let x = var(&mut store, 0);
            let xx = store.app(x, x);
            store.abs(xx)
        };
        assert_eq!(first, second);
        assert_eq!(store.len(), nodes_after_first);
        assert_eq!(nodes_after_first, 3);
    }

    #[test]
    fn different_terms_get_different_handles() {
        let mut store = TermStore::new();
        let x = var(&mut store, 0);
        let y = var(&mut store, 1);
        let xy = store.app(x, y);
        let yx = store.app(y, x);
        let abs_x = store.abs(x);
        let handles = [x, y, xy, yx, abs_x];
        for (position, left) in handles.iter().enumerate() {
            for right in &handles[position + 1..] {
                assert_ne!(left, right);
            }
        }
    }

    #[test]
    fn nodes_read_back_as_written() {
        let mut store = TermStore::new();
        let x = var(&mut store, 4);
        let abs = store.abs(x);
        let app = store.app(abs, x);
        assert_eq!(store.node(x), Node::Var(Index::new(4)));
        assert_eq!(store.node(abs), Node::Abs(x));
        assert_eq!(store.node(app), Node::App(abs, x));
        assert!(store.is_abs(abs));
        assert!(!store.is_abs(x));
        assert!(!store.is_abs(app));
    }

    #[test]
    fn free_depth_follows_binders() {
        let mut store = TermStore::new();
        let x0 = var(&mut store, 0);
        let x2 = var(&mut store, 2);
        assert_eq!(store.free_depth(x0), Depth::new(1));
        assert_eq!(store.free_depth(x2), Depth::new(3));

        let identity = store.abs(x0);
        assert!(store.is_closed(identity));

        let open = store.abs(x2);
        assert_eq!(store.free_depth(open), Depth::new(2));

        let mixed = store.app(identity, open);
        assert_eq!(store.free_depth(mixed), Depth::new(2));
        let closed = store.abs_many(2, mixed);
        assert!(store.is_closed(closed));
    }

    #[test]
    fn redexes_are_detected_at_any_position() {
        let mut store = TermStore::new();
        let x = var(&mut store, 0);
        let identity = store.abs(x);
        assert!(store.is_normal(identity));
        assert!(!store.is_redex(identity));

        let redex = store.app(identity, x);
        assert!(store.is_redex(redex));
        assert!(store.has_redex(redex));

        let under_binder = store.abs(redex);
        assert!(store.has_redex(under_binder));
        assert!(!store.is_redex(under_binder));

        let in_argument = store.app(x, under_binder);
        assert!(store.has_redex(in_argument));
        assert!(!store.is_redex(in_argument));

        let stuck = store.app(x, identity);
        assert!(store.is_normal(stuck));
    }

    #[test]
    fn helpers_build_spines_and_binder_runs() {
        let mut store = TermStore::new();
        let f = var(&mut store, 2);
        let a = var(&mut store, 1);
        let b = var(&mut store, 0);
        let spine = store.app_many(f, [a, b]);
        let fa = store.app(f, a);
        assert_eq!(store.node(spine), Node::App(fa, b));
        assert_eq!(store.app_many(f, []), f);

        let closed = store.abs_many(3, spine);
        assert!(store.is_closed(closed));
        assert_eq!(store.abs_many(0, spine), spine);
    }

    #[test]
    fn a_fresh_store_is_empty() {
        let store = TermStore::with_capacity(16);
        assert!(store.is_empty());
        assert_eq!(store.len(), 0);
        assert_eq!(format!("{store:?}"), "TermStore { nodes: 0 }");
    }
}
