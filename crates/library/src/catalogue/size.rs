//! The size of a term, counted three ways.

use lambda_syntax::blc;
use lambda_term::analysis::measure;
use lambda_term::{TermId, TermStore};

/// The size of a term, in the three ways the catalogue counts.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct TermSize {
    /// The size of the term written out as a tree. Saturates at `u64::MAX`.
    pub tree_nodes: u64,
    /// The number of distinct subterms of the term: what it occupies in the
    /// store.
    pub graph_nodes: usize,
    /// The length of the term in binary lambda calculus, in bits. Saturates
    /// at `u64::MAX`.
    pub blc_bits: u64,
}

impl TermSize {
    /// Measures `term`.
    #[must_use]
    pub fn of(store: &TermStore, term: TermId) -> Self {
        let measurements = measure(store, term);
        Self {
            tree_nodes: measurements.tree_nodes,
            graph_nodes: measurements.distinct_nodes,
            blc_bits: blc::encoded_length(store, term),
        }
    }
}
