//! Every small term.

use crate::tree::TermTree;

/// Every tree of exactly `nodes` nodes with at most `free_variables` free
/// variables, each once.
///
/// There are very many: the number grows faster than exponentially with
/// `nodes`, and a term of eight nodes is about as large as a test can
/// afford to enumerate.
#[must_use]
pub fn trees_of_size(nodes: usize, free_variables: u32) -> Vec<TermTree> {
    match nodes {
        0 => Vec::new(),
        1 => (0..free_variables).map(TermTree::var).collect(),
        _ => {
            let mut found: Vec<TermTree> = trees_of_size(nodes - 1, free_variables + 1)
                .into_iter()
                .map(TermTree::abs)
                .collect();
            for function_nodes in 1..nodes - 1 {
                let arguments = trees_of_size(nodes - 1 - function_nodes, free_variables);
                for function in trees_of_size(function_nodes, free_variables) {
                    for argument in &arguments {
                        found.push(TermTree::app(function.clone(), argument.clone()));
                    }
                }
            }
            found
        }
    }
}

/// Every tree of at most `nodes` nodes with at most `free_variables` free
/// variables, each once and the smaller ones first.
#[must_use]
pub fn small_trees(nodes: usize, free_variables: u32) -> Vec<TermTree> {
    (1..=nodes).flat_map(|size| trees_of_size(size, free_variables)).collect()
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;
    use crate::binding::Depth;
    use crate::testing::{abs, app, var};

    /// How many trees of exactly `nodes` nodes are well-scoped under
    /// `binders` binders, counted without building any of them.
    fn tree_count(nodes: usize, binders: u64) -> u64 {
        match nodes {
            0 => 0,
            1 => binders,
            _ => {
                let abstractions = tree_count(nodes - 1, binders + 1);
                let applications: u64 = (1..nodes - 1)
                    .map(|function| {
                        tree_count(function, binders) * tree_count(nodes - 1 - function, binders)
                    })
                    .sum();
                abstractions + applications
            }
        }
    }

    #[test]
    fn the_smallest_closed_terms_are_listed_by_hand() {
        assert_eq!(trees_of_size(0, 0), []);
        assert_eq!(trees_of_size(1, 0), []);
        assert_eq!(trees_of_size(2, 0), [abs(var(0))]);
        assert_eq!(trees_of_size(3, 0), [abs(abs(var(0))), abs(abs(var(1)))]);
        assert_eq!(
            trees_of_size(4, 0),
            [
                abs(abs(abs(var(0)))),
                abs(abs(abs(var(1)))),
                abs(abs(abs(var(2)))),
                abs(app(var(0), var(0))),
            ]
        );
        assert_eq!(trees_of_size(1, 2), [var(0), var(1)]);
        assert_eq!(
            trees_of_size(3, 1),
            [abs(abs(var(0))), abs(abs(var(1))), abs(abs(var(2))), app(var(0), var(0)),]
        );
    }

    #[test]
    fn the_trees_of_a_size_are_all_of_them_and_each_once() {
        for free_variables in 0..3_u32 {
            for nodes in 0..=7 {
                let trees = trees_of_size(nodes, free_variables);
                for tree in &trees {
                    assert_eq!(tree.size(), nodes, "{tree:?}");
                    assert!(tree.free_depth() <= Depth::new(free_variables), "{tree:?}");
                }
                let distinct: HashSet<&TermTree> = trees.iter().collect();
                assert_eq!(distinct.len(), trees.len(), "a tree of {nodes} nodes is listed twice");
                assert_eq!(
                    trees.len() as u64,
                    tree_count(nodes, u64::from(free_variables)),
                    "{nodes} nodes, {free_variables} free variables"
                );
            }
        }
    }

    #[test]
    fn the_small_trees_are_those_of_every_size_up_to_the_largest() {
        assert_eq!(small_trees(0, 3), []);
        assert_eq!(small_trees(1, 2), [var(0), var(1)]);
        let expected: Vec<TermTree> = (1..=6).flat_map(|nodes| trees_of_size(nodes, 1)).collect();
        assert_eq!(small_trees(6, 1), expected);
        assert!(small_trees(6, 1).windows(2).all(|pair| pair[0].size() <= pair[1].size()));
        // What the formats are checked on: closed terms and terms of up to
        // two free variables.
        assert_eq!(small_trees(8, 2).len() as u64, (1..=8).map(|nodes| tree_count(nodes, 2)).sum());
        assert!(small_trees(8, 2).len() > 5_000);
    }
}
