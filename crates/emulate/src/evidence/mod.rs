//! The evidence that a component may be computed natively: what a run
//! showed about each component, by its identity, and a policy that
//! computes natively only what has shown it.
//!
//! A [`Ledger`] is an [`Observer`](lambda_library::evaluation::Observer)
//! of a staged run. For every component, known by its
//! [`ComponentIdentity`](lambda_library::evaluation::ComponentIdentity)
//! (the name of its definition and the digest of its term), it counts the
//! applications that were reduced and compared with the native
//! definition, at which positions of the run, how many disagreed, and
//! what the reductions and the native computations cost. The first
//! position is evidence for no later one: a later token reads a cache the
//! first never had, so a comparison there is counted apart, and so is
//! whether the run applied the component at more than one position, as
//! one applied once a run (the encoding of a prompt) has no later
//! position to be compared at.
//!
//! An [`EvidencePolicy`] is built from a ledger and a [`Requirement`]: a
//! component that meets the requirement, with no disagreement, is
//! computed natively; any other is staged as the caller says, but never
//! natively. As the evidence belongs to the identity, a changed definition
//! has none until it is compared again, and a component above it, whose
//! term contains it, has a new identity too.
//!
//! A ledger is [written](Ledger::write) to a file and [read](Ledger::read)
//! back, and ledgers [add up](Ledger::absorb), so that what one run
//! showed counts in the next: the evidence of a component whose term has
//! changed since stays under the old digest, and counts for nothing.

mod file;
mod ledger;
mod policy;
#[cfg(test)]
mod tests;

pub use self::file::{LedgerFileError, LedgerProblem};
pub use self::ledger::{Evidence, KnownComponent, Ledger, PositionsInARun};
pub use self::policy::{EvidencePolicy, Requirement};
