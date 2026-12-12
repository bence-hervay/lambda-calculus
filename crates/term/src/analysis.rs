//! Measurements of terms.

use crate::store::{TermId, TermStore};
use crate::table::TermTable;
use crate::traversal::{Folded, tabulate};

/// Sizes of a term, both as the graph that is stored and as the tree it denotes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Measurements {
    /// The number of distinct nodes reachable from the term: its size in memory.
    pub distinct_nodes: usize,
    /// The number of nodes of the term written out as a tree. Saturates at
    /// `u64::MAX`, which sharing makes easy to reach.
    pub tree_nodes: u64,
    /// The number of variable occurrences in the tree. Saturating.
    pub variable_occurrences: u64,
    /// The number of edges on the longest path from the root to a variable.
    pub height: u32,
}

#[derive(Clone, Copy)]
struct Partial {
    tree_nodes: u64,
    variable_occurrences: u64,
    height: u32,
}

/// Measures a term in time linear in its number of distinct nodes: one
/// visit to each, without hashing, as [`tabulate`] describes.
#[must_use]
pub fn measure(store: &TermStore, term: TermId) -> Measurements {
    let mut table: TermTable<Partial> = TermTable::new();
    let total = tabulate(store, term, &mut table, |_, folded| match folded {
        Folded::Var(_) => Partial { tree_nodes: 1, variable_occurrences: 1, height: 0 },
        Folded::Abs(body) => Partial {
            tree_nodes: body.tree_nodes.saturating_add(1),
            variable_occurrences: body.variable_occurrences,
            height: body.height + 1,
        },
        Folded::App(function, argument) => Partial {
            tree_nodes: function.tree_nodes.saturating_add(argument.tree_nodes).saturating_add(1),
            variable_occurrences: function
                .variable_occurrences
                .saturating_add(argument.variable_occurrences),
            height: function.height.max(argument.height) + 1,
        },
    });
    Measurements {
        distinct_nodes: table.len(),
        tree_nodes: total.tree_nodes,
        variable_occurrences: total.variable_occurrences,
        height: total.height,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::binding::Index;
    use crate::tree::TermTree;

    #[test]
    fn a_small_term_is_measured_exactly() {
        let mut store = TermStore::new();
        // λ. λ. 1 (1 0): the Church numeral two.
        let tree = TermTree::abs(TermTree::abs(TermTree::app(
            TermTree::var(1),
            TermTree::app(TermTree::var(1), TermTree::var(0)),
        )));
        let term = store.insert_tree(&tree);
        assert_eq!(
            measure(&store, term),
            Measurements { distinct_nodes: 6, tree_nodes: 7, variable_occurrences: 3, height: 4 }
        );
        assert_eq!(tree.size(), 7);
    }

    #[test]
    fn sharing_separates_graph_size_from_tree_size() {
        let mut store = TermStore::new();
        let mut term = store.var(Index::ZERO);
        for _ in 0..20 {
            term = store.app(term, term);
        }
        let measurements = measure(&store, term);
        assert_eq!(measurements.distinct_nodes, 21);
        assert_eq!(measurements.tree_nodes, (1 << 21) - 1);
        assert_eq!(measurements.variable_occurrences, 1 << 20);
        assert_eq!(measurements.height, 20);
    }

    #[test]
    fn tree_size_saturates_instead_of_overflowing() {
        let mut store = TermStore::new();
        let mut term = store.var(Index::ZERO);
        for _ in 0..100 {
            term = store.app(term, term);
        }
        let measurements = measure(&store, term);
        assert_eq!(measurements.tree_nodes, u64::MAX);
        assert_eq!(measurements.variable_occurrences, u64::MAX);
        assert_eq!(measurements.distinct_nodes, 101);
    }
}
