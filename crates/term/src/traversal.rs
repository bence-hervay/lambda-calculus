//! Bottom-up traversal of terms without host recursion.

use rustc_hash::FxHashMap;

use crate::binding::Index;
use crate::store::{Node, TermId, TermStore};

/// A node whose subterms have already been replaced by their computed results.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Folded<T> {
    /// A variable.
    Var(Index),
    /// An abstraction, with the result for its body.
    Abs(T),
    /// An application, with the results for its function and argument.
    App(T, T),
}

/// Results of a fold, keyed by term. Reuse one memo across several calls of
/// [`fold`] to share work between terms that overlap.
pub type FoldMemo<T> = FxHashMap<TermId, T>;

/// Computes a result for `root` from the results of its subterms.
///
/// `combine` is called exactly once for every distinct subterm that is not yet
/// in `memo`, subterms before the terms that contain them. Because the result
/// may depend only on the term itself, shared subterms are visited once: the
/// cost is linear in the size of the term as a graph, not as a tree.
pub fn fold<T: Copy>(
    store: &TermStore,
    root: TermId,
    memo: &mut FoldMemo<T>,
    mut combine: impl FnMut(TermId, Folded<T>) -> T,
) -> T {
    let mut pending = vec![root];
    while let Some(&term) = pending.last() {
        if memo.contains_key(&term) {
            pending.pop();
            continue;
        }
        let folded = match store.node(term) {
            Node::Var(index) => Some(Folded::Var(index)),
            Node::Abs(body) => match memo.get(&body) {
                Some(&body) => Some(Folded::Abs(body)),
                None => {
                    pending.push(body);
                    None
                }
            },
            Node::App(function, argument) => match (memo.get(&function), memo.get(&argument)) {
                (Some(&function), Some(&argument)) => Some(Folded::App(function, argument)),
                (function_result, argument_result) => {
                    if argument_result.is_none() {
                        pending.push(argument);
                    }
                    if function_result.is_none() {
                        pending.push(function);
                    }
                    None
                }
            },
        };
        if let Some(folded) = folded {
            memo.insert(term, combine(term, folded));
            pending.pop();
        }
    }
    memo[&root]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_subterms_are_combined_once() {
        let mut store = TermStore::new();
        // A complete binary tree of applications over one shared leaf.
        let mut term = store.var(Index::ZERO);
        for _ in 0..40 {
            term = store.app(term, term);
        }
        let mut calls = 0_u32;
        let mut memo = FoldMemo::default();
        let leaves = fold(&store, term, &mut memo, |_, folded| {
            calls += 1;
            match folded {
                Folded::Var(_) => 1_u64,
                Folded::Abs(body) => body,
                Folded::App(function, argument) => function + argument,
            }
        });
        assert_eq!(leaves, 1 << 40);
        assert_eq!(calls, 41);
    }

    #[test]
    fn deep_terms_do_not_exhaust_the_host_stack() {
        let mut store = TermStore::new();
        let mut term = store.var(Index::ZERO);
        for _ in 0..500_000 {
            term = store.abs(term);
        }
        let mut memo: FoldMemo<u32> = FoldMemo::default();
        let height = fold(&store, term, &mut memo, |_, folded| match folded {
            Folded::Var(_) => 0,
            Folded::Abs(body) => body + 1,
            Folded::App(function, argument) => function.max(argument) + 1,
        });
        assert_eq!(height, 500_000);
    }

    #[test]
    fn a_memo_carries_over_between_calls() {
        let mut store = TermStore::new();
        let x = store.var(Index::ZERO);
        let inner = store.abs(x);
        let outer = store.app(inner, inner);
        let mut memo = FoldMemo::default();
        let mut visited = Vec::new();
        fold(&store, inner, &mut memo, |term, _| visited.push(term));
        fold(&store, outer, &mut memo, |term, _| visited.push(term));
        assert_eq!(visited, [x, inner, outer]);
    }
}
