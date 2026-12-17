//! One term to reduce and the result it must give.

use std::rc::Rc;

use lambda_reduce::Fuel;
use lambda_term::{TermId, TermStore};

use super::Expectation;
use super::diagram::run_frames::RunFrames;
use super::store::spine::Spine;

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

impl Problem {
    /// The problem of the [frames](super::Engine::Frames) engine that
    /// draws `frames`, which carry all it needs: its term is the identity,
    /// which nothing reads.
    #[must_use]
    pub fn frames(name: String, frames: RunFrames) -> Self {
        let mut store = TermStore::new();
        let variable = store.var(lambda_term::Index::ZERO);
        let term = store.abs(variable);
        let expectation = Expectation::Frames(Rc::new(frames));
        Self { name, store, term, fuel: Fuel::steps(0), expectation }
    }

    /// The problem of the [store](super::Engine::Store) engine that builds
    /// `spine`, which carries all it needs: its term is the identity,
    /// which nothing reads.
    #[must_use]
    pub fn spine(name: String, spine: Rc<Spine>) -> Self {
        let mut store = TermStore::new();
        let variable = store.var(lambda_term::Index::ZERO);
        let term = store.abs(variable);
        Self { name, store, term, fuel: Fuel::steps(0), expectation: Expectation::Spine(spine) }
    }
}
