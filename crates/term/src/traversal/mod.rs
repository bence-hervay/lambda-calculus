//! Bottom-up traversal of terms without host recursion.
//!
//! Both traversals compute a result for a term from the results of its
//! subterms, visit every *distinct* subterm once however often it occurs,
//! and keep their own stack, so that a term a million nodes deep costs heap
//! and not host stack. They differ in where the results are kept:
//!
//! * [`tabulate`] fills a [`TermTable`](crate::TermTable): no hashing, a
//!   cost that depends on the term alone and not on the store around it,
//!   and a table that can be kept between calls and is emptied by itself
//!   when the store changes.
//! * [`fold`] fills a [`FoldMemo`], a hash map. It is the older of the two
//!   and stays until its callers have moved to [`tabulate`].

mod fold;
mod tabulate;

pub use self::fold::{FoldMemo, Folded, fold};
pub use self::tabulate::tabulate;
