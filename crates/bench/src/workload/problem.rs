//! One term to reduce and the result it must give.

use lambda_reduce::Fuel;
use lambda_term::{TermId, TermStore};

use super::Expectation;

/// A term ready to be reduced.
///
/// The store holds the term and nothing the run is meant to produce. Every
/// repetition reduces the term in a copy of the store, so each one starts
/// from the same state and builds its result from nothing.
#[derive(Clone, Debug)]
pub struct Problem {
    /// What to call the problem when its check fails.
    pub name: String,
    /// The store the term lives in.
    pub store: TermStore,
    /// The term to reduce.
    pub term: TermId,
    /// The beta-steps the engine may take. A run that needs more has failed.
    pub fuel: Fuel,
    /// What the result must be.
    pub expectation: Expectation,
}
