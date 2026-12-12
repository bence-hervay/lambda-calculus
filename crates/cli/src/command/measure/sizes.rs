//! How large a term is, in every way it can be written.

use lambda_term::analysis;

use crate::command::diagram::extent_record;
use crate::limit::Limit;
use crate::picture::{Layouter, Style};
use crate::report::{Record, Value};
use crate::term::{Loaded, format_sizes};

/// The sizes of the term: as a tree and as a graph, in every format, and
/// as a diagram in `style`. The length of the named text is followed as
/// far as `limit`.
pub(super) fn measure(loaded: &Loaded, style: Style, limit: Limit) -> Record {
    let store = &loaded.workspace.store;
    let term = loaded.term;
    let analysis::Measurements { distinct_nodes, tree_nodes, variable_occurrences, height } =
        analysis::measure(store, term);
    let mut record = Record::new()
        .with("tree_nodes", Value::saturating(tree_nodes))
        .with("graph_nodes", Value::size(distinct_nodes))
        .with("variables", Value::saturating(variable_occurrences))
        .with("height", Value::Count(u64::from(height)))
        .with("free_depth", Value::Count(u64::from(store.free_depth(term).get())))
        .with("normal_form", Value::Truth(store.is_normal(term)));
    for (key, value) in format_sizes(store, term, &loaded.free, limit) {
        record.push(key, value);
    }
    for (key, value) in extent_record(Layouter::new(style).extent(store, term)).fields() {
        record.push(format!("diagram_{key}"), value.clone());
    }
    record
}
