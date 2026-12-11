//! Side tables: facts about the terms of a store, kept by handle.
//!
//! A [`TermTable`] maps terms to values and a [`TermSet`] is a set of terms.
//! Both are keyed by [`TermId`](crate::TermId), neither hashes, and both are
//! built for the two ways such a table is used:
//!
//! * **Once**, for one term: the table is created, filled with a fact about
//!   the term and each of its subterms
//!   ([`traversal::tabulate`](crate::traversal::tabulate)), read and dropped.
//!   The term may be three nodes at the top of a store of a hundred million,
//!   so nothing a table does costs time or memory in proportion to the
//!   *store*: only to the terms that are put into it.
//! * **Kept**, for many terms of one growing store: the facts depend only on
//!   the term, so they stay true while the store grows, and each new term
//!   costs only the subterms the table has not seen yet.
//!
//! # What a table costs
//!
//! Values live in one vector, in the order in which they were inserted. An
//! index says where the value of a term is: a tree with a fan-out of 256
//! over the four bytes of the term's position in the arena, whose blocks are
//! created when the first term in their range arrives. A lookup reads four
//! cells of the index and one value; an insertion writes them.
//!
//! The index is the only overhead, and it is bounded by the entries alone:
//! the root block, plus at most three more blocks of 1 KiB for an entry,
//! however large the store and wherever in it the term lies. Terms that
//! were built together have neighbouring positions and share their blocks,
//! so in the usual case the index takes about four bytes for an entry.
//! [`TermTable::index_cells`] reports the size it has reached, and the tests
//! hold it to these bounds.
//!
//! The obvious alternative, a vector with one cell for every position up to
//! the largest key, needs memory in proportion to the store. A request for
//! zeroed memory can be served lazily by the operating system, but an
//! allocator is free to recycle memory and clear it instead, and glibc does
//! so for requests below 32 MiB: measured here, a table for one small term
//! in a store of five million then cost a millisecond and 20 MB on every
//! call. The tree costs the same whatever the allocator does.
//!
//! # One store at a time
//!
//! A handle means something only in the store that gave it out, so a table
//! is good for one store. A table that is kept between calls is
//! [attached](TermTable::attach) to the store it is used with: attaching it
//! to another store, or to a clone of the same one, empties it first. The
//! traversals of this crate attach the tables they are given, once per
//! call; the check is one comparison and no part of a lookup.

mod index;
mod term_set;
mod term_table;

pub use self::term_set::TermSet;
pub use self::term_table::TermTable;
