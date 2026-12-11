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
//! * [`TermTree`] is the plain textbook tree. It exists for specifications,
//!   tests and small examples, never for the hot path.
//!
//! Algorithms never recurse on the host stack in proportion to the height of a
//! term: a Church numeral for one million is a million nodes deep.

pub mod analysis;
pub mod binding;
pub mod operations;
pub mod store;
#[cfg(feature = "testing")]
pub mod testing;
pub mod traversal;
pub mod tree;

pub use binding::{Depth, Index, Level};
pub use store::{Node, TermId, TermStore};
pub use tree::TermTree;
