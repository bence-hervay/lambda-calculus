//! Canonical representation of pure untyped lambda terms.
//!
//! Every other crate in the workspace speaks this representation:
//!
//! * [`TermStore`] is an append-only arena of hash-consed nodes in de Bruijn
//!   notation. Structurally equal terms (which, with de Bruijn indices, means
//!   alpha-equivalent terms) always receive the same [`TermId`], so equality is
//!   an integer comparison and repeated subterms cost no extra memory.
//! * [`Index`], [`Level`] and [`Depth`] are distinct types for the three ways of
//!   counting binders, so that they cannot be mixed up silently.
//! * [`TermStore::import`] copies a term from one store into another, and
//!   an [`Importer`] does so for many terms, each costing only the
//!   subterms it has not copied before.
//! * [`NodeLimit`] bounds how many nodes an operation may add to a store,
//!   for every crate whose operations build terms.
//! * [`TermTree`] is the plain textbook tree. It exists for specifications,
//!   tests and small examples, never for the hot path.
//! * [`TermTable`] and [`TermSet`] hold facts about the terms of a store by
//!   handle, without hashing, and [`traversal`] computes such facts for a
//!   term and all of its subterms.
//! * [`TermDigest`] names a term by its structure in 128 bits that are the
//!   same in every store and every run, for identities that outlive a store.
//! * [`option`] gives the small enums that tools offer as choices their
//!   names: one macro, and one error for a name that is not among them.
//! * [`random`] draws the bits of examples that must be the same on every
//!   platform and every run, by xorshift and by `SplitMix64`.
//! * [`memory`] reads what the process holds in memory, now and at its
//!   peak, from Linux's `/proc`, for tools to print beside a run's costs.
//!
//! Algorithms never recurse on the host stack in proportion to the height of a
//! term: a Church numeral for one million is a million nodes deep.
//!
//! ```
//! use lambda_term::{Index, Node, TermStore};
//!
//! let mut store = TermStore::new();
//! // λx. x x, built twice: the second time finds every node there already.
//! let x = store.var(Index::new(0));
//! let body = store.app(x, x);
//! let first = store.abs(body);
//! let nodes = store.len();
//! let x = store.var(Index::new(0));
//! let body = store.app(x, x);
//! let second = store.abs(body);
//! assert_eq!(first, second);
//! assert_eq!(store.len(), nodes);
//! assert_eq!(store.node(first), Node::Abs(body));
//! ```

pub mod analysis;
pub mod binding;
pub mod digest;
pub mod memory;
pub mod operations;
pub mod option;
pub mod random;
pub mod store;
pub mod table;
#[cfg(any(test, feature = "testing"))]
pub mod testing;
pub mod traversal;
pub mod tree;

pub use binding::{Depth, Index, Level};
pub use digest::{Digester, TermDigest, term_digest};
pub use store::{ImportMetrics, Importer, Node, NodeLimit, StoreId, TermId, TermStore};
pub use table::{TermSet, TermTable};
pub use tree::TermTree;

/// The README's examples, compiled and run as doctests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
