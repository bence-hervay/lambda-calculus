//! Terms as text for failure messages.

use lambda_syntax::named;
use lambda_term::analysis::measure;
use lambda_term::{TermId, TermStore};

/// The largest term, in nodes of its tree, that is printed in full.
const PRINTABLE_TREE_NODES: u64 = 2_000;

/// A term in the named notation, or its dimensions if it is too large to
/// print. A term in a store can be astronomically larger as text than as a
/// graph, so a failure message must never print one unseen.
pub fn describe(store: &TermStore, term: TermId, free_variables: &[String]) -> String {
    let measurements = measure(store, term);
    if measurements.tree_nodes > PRINTABLE_TREE_NODES {
        return format!(
            "<a term of {} tree nodes, {} distinct, height {}>",
            measurements.tree_nodes, measurements.distinct_nodes, measurements.height
        );
    }
    let free_variables: Vec<&str> = free_variables.iter().map(String::as_str).collect();
    let options = named::PrintOptions { free_variables: &free_variables, ..Default::default() };
    named::print_with(store, term, &options)
}
