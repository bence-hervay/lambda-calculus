//! The hash-consed arena that owns every term.

mod id;
mod identity;
mod import;
mod metadata;
mod node;
mod node_limit;

use std::fmt;

use hashbrown::HashTable;
use hashbrown::hash_table::Entry;

pub use self::id::TermId;
pub use self::identity::StoreId;
pub use self::import::{ImportMetrics, Importer};
use self::metadata::Metadata;
pub use self::node::Node;
use self::node::PackedNode;
pub use self::node_limit::NodeLimit;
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
///
/// # The order of handles
///
/// Handles are positions in the arena, given out in the order in which nodes
/// are first built, and a node can only be built from handles the store has
/// already given out. Therefore **the subterms of a term always have smaller
/// handles than the term itself**: ascending handle order lists every term
/// after all of its subterms. Side tables keyed by handle
/// ([`table`](crate::table)) and the traversals built on them rely on this.
///
/// # Identity
///
/// Handles of one store mean nothing in another: a term is carried over by
/// [`import`](Self::import), which finds or builds it in the other store.
/// Every store has an [`identity`](Self::identity) by which whatever keeps
/// handles between calls can tell stores apart. A clone is a different store with an identity of
/// its own: it starts with the same terms under the same handles, but the two
/// diverge with the first new term built in either.
pub struct TermStore {
    nodes: Vec<PackedNode>,
    metadata: Vec<Metadata>,
    /// Handles of all nodes, keyed by node contents.
    interned: HashTable<TermId>,
    identity: StoreId,
}

impl Default for TermStore {
    fn default() -> Self {
        Self::with_capacity(0)
    }
}

/// The clone holds the same terms under the same handles and has an
/// [identity](TermStore::identity) of its own.
impl Clone for TermStore {
    fn clone(&self) -> Self {
        Self {
            nodes: self.nodes.clone(),
            metadata: self.metadata.clone(),
            interned: self.interned.clone(),
            identity: StoreId::fresh(),
        }
    }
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
            identity: StoreId::fresh(),
        }
    }

    /// Makes room for `additional` more distinct nodes: building that many
    /// more reallocates neither the arena nor the table that finds a node
    /// by its contents, and rehashes nothing. A caller that knows how many
    /// nodes it is about to add, as an import does, saves the copies and
    /// rehashes that growing step by step would cost.
    ///
    /// Running out of memory, here as anywhere in the store, panics like
    /// any failed allocation.
    pub fn reserve(&mut self, additional: usize) {
        let Self { nodes, metadata, interned, identity: _ } = self;
        nodes.reserve(additional);
        metadata.reserve(additional);
        interned.reserve(additional, |&existing| hash_of(nodes[existing.position()]));
    }

    /// How many distinct nodes the store holds before it has to grow:
    /// building nodes up to this number reallocates nothing and rehashes
    /// nothing.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.nodes.capacity().min(self.metadata.capacity()).min(self.interned.capacity())
    }

    /// What tells this store apart from every other, including its clones.
    #[must_use]
    pub const fn identity(&self) -> StoreId {
        self.identity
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

    /// The hash of the node at `position`, as the table that finds nodes
    /// by their contents has it.
    #[cfg(any(test, feature = "testing"))]
    pub(crate) fn hash_at(&self, position: usize) -> u64 {
        hash_of(self.nodes[position])
    }

    /// How many nodes the table that finds nodes by their contents holds
    /// before it grows.
    #[cfg(test)]
    pub(crate) fn table_capacity(&self) -> usize {
        self.interned.capacity()
    }

    /// The handle of `node`, creating the node if it is new.
    pub fn intern(&mut self, node: Node) -> TermId {
        let packed = PackedNode::pack(node);
        let Self { nodes, metadata, interned, identity: _ } = self;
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

/// Hashes a node by its contents: each word, offset by a constant of its
/// own, is a factor of one 128-bit product, and the two halves of the
/// product are folded together, so that every bit of the hash depends on
/// every bit of the node. The constants are digits of π; their upper
/// halves keep both factors from ever being zero.
///
/// A table of 2ᵏ buckets takes a bucket from the low k bits of a hash and
/// a tag from the top seven, so both ends must vary with every key, and
/// `FxHash`, which the store used before, does not promise it. Its
/// product leaves the upper half of a word out of the lower half of the
/// hash, which it then rotates by 26: hashed as one word with the body in
/// its upper half, an abstraction left bits 26 to 57 empty. Hashed as two
/// words, the low bit of the product is the parity of their sum: a chain
/// of applications to sixteen variables, each built on the last, keeps it
/// fixed, and the rotation makes it bit 26 of the hash. Either way a table
/// of more than 2²⁶ buckets, a store of some sixty million nodes, used
/// half of them or less, and building a term slowed to a crawl there.
fn hash_of(node: PackedNode) -> u64 {
    let (first, second) = node.key();
    let product = u128::from(u64::from(first) ^ 0x243F_6A88_85A3_08D3)
        * u128::from(u64::from(second) ^ 0x1319_8A2E_0370_7344);
    (product as u64) ^ ((product >> 64) as u64)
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

    /// Every bit of the hash of a node varies with each of its words, so
    /// that a table of any size spreads abstractions, and applications of
    /// one function, over all of its buckets.
    #[test]
    fn every_bit_of_a_hash_varies_with_each_word_of_the_node() {
        let id = |position: usize| TermId::from_position(position);
        let mut varying_with_body = 0_u64;
        let mut varying_with_argument = 0_u64;
        let mut varying_with_function = 0_u64;
        let base = hash_of(PackedNode::pack(Node::Abs(id(0))));
        let applied = hash_of(PackedNode::pack(Node::App(id(0), id(0))));
        for position in 1..1 << 12 {
            varying_with_body |= base ^ hash_of(PackedNode::pack(Node::Abs(id(position))));
            varying_with_argument |=
                applied ^ hash_of(PackedNode::pack(Node::App(id(0), id(position))));
            varying_with_function |=
                applied ^ hash_of(PackedNode::pack(Node::App(id(position), id(0))));
        }
        assert_eq!(varying_with_body, u64::MAX, "{varying_with_body:064b}");
        assert_eq!(varying_with_argument, u64::MAX, "{varying_with_argument:064b}");
        assert_eq!(varying_with_function, u64::MAX, "{varying_with_function:064b}");
    }

    /// Whether `nodes` hashed spread over a table as random keys would.
    ///
    /// A table of 2ᵏ buckets takes a bucket from the low k bits of a hash
    /// and a tag from the top seven. Too few keys fit in a test to fill a
    /// table of more than 2²⁶ buckets, where hashes once failed, so the
    /// low bits are checked as a table of 2¹⁹ buckets would use them, and
    /// each bit a table of up to 2³² buckets could use is checked to be
    /// set about as often as not.
    fn spreads(nodes: impl Fn(usize) -> Node) -> Result<(), String> {
        const KEYS: usize = 1 << 18;
        const BITS: u32 = 19;
        let hashes: Vec<u64> = (0..KEYS).map(|key| hash_of(PackedNode::pack(nodes(key)))).collect();
        let mut used = vec![0_u64; (1 << BITS) / 64];
        for hash in &hashes {
            let bucket = *hash as usize & ((1 << BITS) - 1);
            used[bucket / 64] |= 1 << (bucket % 64);
        }
        // Half as many keys as buckets: random keys use 1 − e^(−1/2) of them.
        let count: u32 = used.iter().map(|word| word.count_ones()).sum();
        let expected = f64::from(1_u32 << BITS) * (1.0 - (-0.5_f64).exp());
        if f64::from(count) < 0.97 * expected {
            return Err(format!("{count} of the low buckets used, where {expected:.0} would be"));
        }
        for bit in 0..32 {
            let set = hashes.iter().filter(|hash| *hash >> bit & 1 == 1).count();
            if !(KEYS * 2 / 5..=KEYS * 3 / 5).contains(&set) {
                return Err(format!("bit {bit} set in {set} hashes of {KEYS}"));
            }
        }
        let mut tags = [0_usize; 128];
        for hash in &hashes {
            tags[(hash >> 57) as usize] += 1;
        }
        let (fewest, most) = (tags.iter().min().copied(), tags.iter().max().copied());
        if fewest < Some(KEYS / 128 * 3 / 4) || most > Some(KEYS / 128 * 5 / 4) {
            return Err(format!("tags from {fewest:?} to {most:?} times"));
        }
        Ok(())
    }

    #[test]
    fn the_hashes_of_nodes_built_in_order_spread_like_random_keys() {
        let id = TermId::from_position;
        let shapes: [(&str, &dyn Fn(usize) -> Node); 7] = [
            ("variables", &|key| Node::Var(Index::new(u32::try_from(key).expect("small")))),
            ("a chain of abstractions", &|key| Node::Abs(id(key))),
            ("a chain applied to sixteen variables", &|key| Node::App(id(key + 16), id(key % 16))),
            ("sixteen variables applied to a chain", &|key| Node::App(id(key % 16), id(key + 16))),
            ("terms applied to themselves", &|key| Node::App(id(key), id(key))),
            ("terms applied to the next", &|key| Node::App(id(key), id(key + 1))),
            ("a grid of applications", &|key| Node::App(id(key % 512), id(key / 512))),
        ];
        let failures: Vec<String> = shapes
            .into_iter()
            .filter_map(|(name, shape)| {
                spreads(shape).err().map(|failure| format!("{name}: {failure}"))
            })
            .collect();
        assert!(failures.is_empty(), "{failures:#?}");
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
        assert!(!store.is_closed(open));
        assert!(!store.is_closed(x0));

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
        assert!(!store.is_normal(redex));

        let under_binder = store.abs(redex);
        assert!(store.has_redex(under_binder));
        assert!(!store.is_redex(under_binder));

        let in_argument = store.app(x, under_binder);
        assert!(store.has_redex(in_argument));
        assert!(!store.is_redex(in_argument));
        assert!(!store.is_normal(in_argument));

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
        let mut store = TermStore::with_capacity(16);
        assert!(store.is_empty());
        assert_eq!(store.len(), 0);
        assert_eq!(format!("{store:?}"), "TermStore { nodes: 0 }");
        store.var(Index::ZERO);
        assert!(!store.is_empty());
        assert_eq!(store.len(), 1);
    }

    /// Builds `count` distinct nodes, the variables from `first` on, and
    /// returns how often the table that finds nodes grew on the way: once
    /// for every rehash of all its entries.
    fn rehashes_building(store: &mut TermStore, first: u32, count: u32) -> usize {
        let mut capacity = store.interned.capacity();
        let mut grown = 0;
        for index in first..first + count {
            store.var(Index::new(index));
            if store.interned.capacity() != capacity {
                capacity = store.interned.capacity();
                grown += 1;
            }
        }
        grown
    }

    #[test]
    fn a_reserved_store_does_not_rehash_within_its_reservation() {
        for count in [1, 7, 8, 100, 1_000, 100_000] {
            let mut store = TermStore::new();
            store.reserve(count as usize);
            let capacity = store.capacity();
            assert!(capacity >= count as usize, "room for {count}");
            assert_eq!(rehashes_building(&mut store, 0, count), 0, "{count} nodes");
            assert_eq!(store.capacity(), capacity, "and nothing reallocated");
        }
        // A store that holds nodes already reserves for the new ones, and
        // nodes it has already cost nothing of the reservation.
        let mut store = TermStore::new();
        assert!(rehashes_building(&mut store, 0, 1_000) > 0, "growing step by step rehashes");
        store.reserve(5_000);
        assert_eq!(rehashes_building(&mut store, 0, 1_000), 0, "nodes it has are not new");
        assert_eq!(rehashes_building(&mut store, 1_000, 5_000), 0, "five thousand new ones");
        assert_eq!(store.len(), 6_000);
        // Past the reservation, it grows again.
        let capacity = store.capacity();
        let beyond = u32::try_from(capacity).expect("a small store") + 1;
        assert!(rehashes_building(&mut store, 6_000, beyond) > 0);
    }

    #[test]
    fn reserving_nothing_or_less_than_there_is_room_for_changes_nothing() {
        let mut store = TermStore::with_capacity(100);
        let capacity = store.capacity();
        store.reserve(0);
        store.reserve(10);
        assert_eq!(store.capacity(), capacity);
        assert_eq!(rehashes_building(&mut store, 0, 100), 0);
    }

    /// Every node of `store`, in handle order.
    fn all_terms(store: &TermStore) -> impl Iterator<Item = TermId> {
        (0..store.len()).map(TermId::from_position)
    }

    #[test]
    fn subterms_have_smaller_handles_than_the_terms_that_contain_them() {
        // Thousands of nodes built in a scrambled order, later ones out of
        // earlier ones picked at random, with many of them built twice.
        let mut store = TermStore::new();
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut next = move |bound: usize| {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            usize::try_from(state >> 33).expect("31 bits") % bound
        };
        let mut built = vec![var(&mut store, 0)];
        for _ in 0..5_000 {
            let term = match next(4) {
                0 => store.var(Index::new(u32::try_from(next(6)).expect("small"))),
                1 => store.abs(built[next(built.len())]),
                _ => store.app(built[next(built.len())], built[next(built.len())]),
            };
            built.push(term);
        }
        assert!(store.len() > 1_000 && store.len() < built.len());
        for term in all_terms(&store) {
            match store.node(term) {
                Node::Var(_) => {}
                Node::Abs(body) => assert!(body < term, "{body:?} is the body of {term:?}"),
                Node::App(function, argument) => {
                    assert!(function < term, "{function:?} is the function of {term:?}");
                    assert!(argument < term, "{argument:?} is the argument of {term:?}");
                }
            }
        }
    }

    #[test]
    fn handles_are_given_out_in_the_order_of_first_construction() {
        let mut store = TermStore::new();
        let x = var(&mut store, 0);
        let identity = store.abs(x);
        let again = var(&mut store, 0);
        let applied = store.app(identity, again);
        assert_eq!(x, again);
        assert!(x < identity && identity < applied);
        assert_eq!(all_terms(&store).collect::<Vec<_>>(), [x, identity, applied]);
    }

    #[test]
    #[should_panic(expected = "index out of bounds")]
    fn a_node_cannot_be_built_over_a_handle_the_store_has_not_given_out() {
        let mut store = TermStore::new();
        let x = var(&mut store, 0);
        let later = TermId::from_position(x.position() + 5);
        store.abs(later);
    }

    #[test]
    fn every_store_has_its_own_identity() {
        let first = TermStore::new();
        let second = TermStore::new();
        let third = TermStore::with_capacity(8);
        let fourth = TermStore::default();
        let identities = [first.identity(), second.identity(), third.identity(), fourth.identity()];
        for (position, left) in identities.iter().enumerate() {
            assert!(!identities[position + 1..].contains(left));
        }
    }

    #[test]
    fn building_terms_does_not_change_the_identity() {
        let mut store = TermStore::new();
        let identity = store.identity();
        let x = var(&mut store, 0);
        store.abs(x);
        assert_eq!(store.identity(), identity);
    }

    #[test]
    fn a_clone_holds_the_same_terms_under_a_different_identity() {
        let mut original = TermStore::new();
        let x = var(&mut original, 0);
        let identity = original.abs(x);
        let mut clone = original.clone();
        assert_ne!(clone.identity(), original.identity());
        assert_eq!(clone.len(), original.len());
        assert_eq!(clone.node(identity), original.node(identity));
        assert_eq!(clone.abs(x), identity, "the clone still interns what it was cloned with");

        // The two diverge: the next handle means different terms in each.
        let in_original = original.app(identity, x);
        let in_clone = clone.app(x, identity);
        assert_eq!(in_original, in_clone);
        assert_ne!(original.node(in_original), clone.node(in_clone));
    }
}
