//! The specification's verdict on a term of a store.

use lambda_reduce::Fuel;
use lambda_reduce::specification::{self, SizeLimit};
use lambda_term::analysis::measure;
use lambda_term::{TermId, TermStore};

/// How much work the specification is asked to do for one term. It walks
/// and copies the whole tree at every step, so both numbers matter.
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    /// The most normal-order steps to take.
    pub steps: u64,
    /// The largest tree, in nodes, to carry on with.
    pub nodes: usize,
}

/// A normal form found by the specification.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Verdict {
    /// The normal form, added to the store the term came from.
    pub normal_form: TermId,
    /// The number of normal-order steps that lead to it.
    pub beta_steps: u64,
}

/// Normalises `term` by the specification, or returns `None` if that takes
/// more than the limits allow: because the term is large, or needs many
/// steps, or has no normal form at all.
pub fn normalize(store: &mut TermStore, term: TermId, limits: Limits) -> Option<Verdict> {
    // Written out as a tree, a term of a store can be far too large to build.
    if measure(store, term).tree_nodes > limits.nodes as u64 {
        return None;
    }
    let tree = store.extract_tree(term);
    let fuel = Fuel::steps(limits.steps);
    let normalized = specification::normalize(&tree, fuel, SizeLimit::nodes(limits.nodes)).ok()?;
    Some(Verdict {
        normal_form: store.insert_tree(&normalized.tree),
        beta_steps: normalized.beta_steps,
    })
}
