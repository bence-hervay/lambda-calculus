//! Folding into a table.

use super::fold::Folded;
use crate::store::{Node, TermId, TermStore};
use crate::table::TermTable;

/// One step of the walk.
enum Task {
    /// Deliver the result of a term, computing it first if the table does
    /// not hold it.
    Visit(TermId),
    /// Compute the result of an abstraction, whose body has just delivered.
    Abs(TermId),
    /// Compute the result of an application, whose function and argument
    /// have just delivered, in that order.
    App(TermId),
}

/// Computes a result for `root` from the results of its subterms and leaves
/// the results of all of them in `table`.
///
/// `combine` is called exactly once for every distinct subterm of `root`
/// (`root` included) that `table` does not hold yet, and its result is
/// stored. Subterms come before the terms that contain them, and the function
/// of an application before its argument. The result may depend only on the
/// term itself.
///
/// The table is [attached](TermTable::attach) to `store` first: one that was
/// last used with a different store, or with a clone, starts empty.
///
/// # Cost
///
/// With `n` the number of distinct subterms the table did not hold, the walk
/// calls `combine` `n` times and reads the table once for each subterm of
/// those `n` nodes, which is at most `2n + 1` times. Nothing is hashed, and
/// nothing depends on the size of the store or on where in it the term lies.
/// In particular:
///
/// * a term stored as a graph costs its size as a graph, however large the
///   tree it denotes;
/// * a second call for the same term costs one lookup;
/// * with a table that is kept, a term that shares all but `n` of its nodes
///   with terms tabulated before costs `n`, so tabulating every term of a
///   reduction sequence costs about one visit for each node of the store.
///
/// The walk keeps its own stack, which holds at most three entries for each
/// level of nesting of the term and is freed on return. A result that waits
/// for the term above it waits in the table: the walk remembers four bytes
/// for it, whatever the size of a result.
///
/// ```
/// use lambda_term::traversal::{Folded, tabulate};
/// use lambda_term::{Index, TermStore, TermTable};
///
/// // x x, doubled five times: 32 leaves in a graph of six nodes.
/// let mut store = TermStore::new();
/// let mut term = store.var(Index::ZERO);
/// for _ in 0..5 {
///     term = store.app(term, term);
/// }
///
/// let mut leaves = TermTable::new();
/// let count = tabulate(&store, term, &mut leaves, |_, node| match node {
///     Folded::Var(_) => 1_u64,
///     Folded::Abs(body) => body,
///     Folded::App(function, argument) => function + argument,
/// });
/// assert_eq!(count, 32);
/// assert_eq!(leaves.len(), 6);
/// ```
pub fn tabulate<T: Copy>(
    store: &TermStore,
    root: TermId,
    table: &mut TermTable<T>,
    mut combine: impl FnMut(TermId, Folded<T>) -> T,
) -> T {
    table.attach(store);
    let mut tasks = vec![Task::Visit(root)];
    // Where in the table the results are that have been delivered and not
    // yet used by the term above them. A place is four bytes whatever a
    // result is, and a long chain of applications has one waiting for
    // every link.
    let mut delivered: Vec<u32> = Vec::new();
    while let Some(task) = tasks.pop() {
        let take = |delivered: &mut Vec<u32>| -> T {
            *table.at(delivered.pop().expect("every subterm has delivered"))
        };
        let (term, folded) = match task {
            Task::Visit(term) => {
                if let Some(known) = table.slot(term) {
                    delivered.push(known);
                    continue;
                }
                match store.node(term) {
                    Node::Var(index) => (term, Folded::Var(index)),
                    Node::Abs(body) => {
                        tasks.push(Task::Abs(term));
                        tasks.push(Task::Visit(body));
                        continue;
                    }
                    Node::App(function, argument) => {
                        // The function is visited first, so it goes on last.
                        tasks.push(Task::App(term));
                        tasks.push(Task::Visit(argument));
                        tasks.push(Task::Visit(function));
                        continue;
                    }
                }
            }
            Task::Abs(term) => (term, Folded::Abs(take(&mut delivered))),
            Task::App(term) => {
                // The argument delivered last.
                let argument = take(&mut delivered);
                let function = take(&mut delivered);
                (term, Folded::App(function, argument))
            }
        };
        let result = combine(term, folded);
        delivered.push(table.insert_new(term, result));
    }
    let root = delivered.pop().expect("the root has delivered");
    *table.at(root)
}

#[cfg(test)]
mod tests {
    use super::super::fold::{FoldMemo, fold};
    use super::*;
    use crate::binding::Index;

    /// The number of leaves of the tree a node stands for.
    fn leaves(folded: Folded<u64>) -> u64 {
        match folded {
            Folded::Var(_) => 1,
            Folded::Abs(body) => body,
            Folded::App(function, argument) => function.saturating_add(argument),
        }
    }

    /// The number of edges on the longest path down from a node.
    fn height(folded: Folded<u32>) -> u32 {
        match folded {
            Folded::Var(_) => 0,
            Folded::Abs(body) => body + 1,
            Folded::App(function, argument) => function.max(argument) + 1,
        }
    }

    /// A store of a few thousand nodes built out of one another at random,
    /// with much sharing, and every handle that was returned on the way.
    fn scrambled(seed: u64, steps: usize) -> (TermStore, Vec<TermId>) {
        let mut store = TermStore::new();
        let mut state = seed;
        let mut next = move |bound: usize| {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            usize::try_from(state >> 33).expect("31 bits") % bound
        };
        let mut built = vec![store.var(Index::ZERO)];
        for _ in 0..steps {
            let term = match next(5) {
                0 => store.var(Index::new(u32::try_from(next(4)).expect("small"))),
                1 | 2 => store.abs(built[next(built.len())]),
                _ => store.app(built[next(built.len())], built[next(built.len())]),
            };
            built.push(term);
        }
        (store, built)
    }

    /// The distinct subterms of `root`, found without any of the machinery
    /// under test.
    fn subterms(store: &TermStore, root: TermId) -> Vec<TermId> {
        let mut found = vec![root];
        let mut next = 0;
        while next < found.len() {
            let children = match store.node(found[next]) {
                Node::Var(_) => vec![],
                Node::Abs(body) => vec![body],
                Node::App(function, argument) => vec![function, argument],
            };
            for child in children {
                if !found.contains(&child) {
                    found.push(child);
                }
            }
            next += 1;
        }
        found
    }

    #[test]
    fn every_distinct_subterm_is_combined_exactly_once() {
        let (store, built) = scrambled(1, 300);
        for &root in built.iter().rev().take(20) {
            let expected = subterms(&store, root);
            let mut calls: Vec<TermId> = Vec::new();
            let mut table = TermTable::new();
            tabulate(&store, root, &mut table, |term, folded| {
                calls.push(term);
                leaves(folded)
            });
            assert_eq!(calls.len(), expected.len(), "one call for each subterm of {root:?}");
            assert_eq!(table.len(), expected.len());
            for term in &expected {
                assert_eq!(calls.iter().filter(|call| *call == term).count(), 1);
                assert!(table.contains(*term));
            }
        }
    }

    #[test]
    fn subterms_are_combined_before_the_terms_that_contain_them() {
        let (store, built) = scrambled(2, 2_000);
        let root = *built.last().expect("terms were built");
        let mut order: TermTable<usize> = TermTable::new();
        let mut calls = 0;
        let mut ranks = TermTable::new();
        tabulate(&store, root, &mut ranks, |term, _| {
            order.insert(term, calls);
            calls += 1;
        });
        for term in subterms(&store, root) {
            match store.node(term) {
                Node::Var(_) => {}
                Node::Abs(body) => assert!(order[body] < order[term]),
                Node::App(function, argument) => {
                    assert!(order[function] < order[term]);
                    assert!(order[argument] < order[term]);
                }
            }
        }
    }

    #[test]
    fn a_function_is_combined_before_its_argument() {
        // (λ. 0) (1 2)
        let mut store = TermStore::new();
        let zero = store.var(Index::ZERO);
        let identity = store.abs(zero);
        let one = store.var(Index::new(1));
        let two = store.var(Index::new(2));
        let one_two = store.app(one, two);
        let root = store.app(identity, one_two);
        let mut order = Vec::new();
        tabulate(&store, root, &mut TermTable::new(), |term, _| order.push(term));
        assert_eq!(order, [zero, identity, one, two, one_two, root]);
    }

    #[test]
    fn shared_subterms_are_combined_once() {
        let mut store = TermStore::new();
        // A complete binary tree of applications over one shared leaf.
        let mut term = store.var(Index::ZERO);
        for _ in 0..40 {
            term = store.app(term, term);
        }
        let mut calls = 0_u32;
        let mut table = TermTable::new();
        let count = tabulate(&store, term, &mut table, |_, folded| {
            calls += 1;
            leaves(folded)
        });
        assert_eq!(count, 1 << 40);
        assert_eq!(calls, 41);
        assert_eq!(table.len(), 41);
    }

    #[test]
    fn the_results_are_those_of_the_hashing_fold() {
        for seed in 0..20 {
            let (store, built) = scrambled(seed, 400);
            let mut table = TermTable::new();
            let mut memo = FoldMemo::default();
            for &root in built.iter().rev().take(10) {
                let tabulated = tabulate(&store, root, &mut table, |_, folded| leaves(folded));
                let folded = fold(&store, root, &mut memo, |_, folded| leaves(folded));
                assert_eq!(tabulated, folded, "the leaves of {root:?} with seed {seed}");
            }
            assert_eq!(table.len(), memo.len());
            for (term, value) in &memo {
                assert_eq!(table.get(*term), Some(value));
            }
        }
    }

    /// Runs `test` on a thread whose stack is far too small for recursion in
    /// proportion to a deep term.
    fn with_small_stack(test: impl FnOnce() + Send + 'static) {
        std::thread::Builder::new()
            .stack_size(128 * 1024)
            .spawn(test)
            .expect("thread spawns")
            .join()
            .expect("the test passes on a small stack");
    }

    #[test]
    fn deep_terms_do_not_exhaust_the_host_stack() {
        with_small_stack(|| {
            let mut store = TermStore::new();
            let variable = store.var(Index::ZERO);
            // Abstractions, then applications nested to the left and to the
            // right: 500 000 levels of each.
            let mut term = variable;
            for _ in 0..500_000 {
                term = store.abs(term);
            }
            for _ in 0..500_000 {
                term = store.app(term, variable);
            }
            for _ in 0..500_000 {
                term = store.app(variable, term);
            }
            let mut table = TermTable::new();
            let levels = tabulate(&store, term, &mut table, |_, folded| height(folded));
            assert_eq!(levels, 1_500_000);
            assert_eq!(table.len(), 1_500_001);
        });
    }

    #[test]
    fn a_kept_table_carries_over_between_calls() {
        let mut store = TermStore::new();
        let x = store.var(Index::ZERO);
        let inner = store.abs(x);
        let outer = store.app(inner, inner);
        let mut table = TermTable::new();
        let mut visited = Vec::new();
        tabulate(&store, inner, &mut table, |term, _| visited.push(term));
        tabulate(&store, outer, &mut table, |term, _| visited.push(term));
        assert_eq!(visited, [x, inner, outer]);
        // Asking again costs no call at all.
        tabulate(&store, outer, &mut table, |term, _| visited.push(term));
        tabulate(&store, x, &mut table, |term, _| visited.push(term));
        assert_eq!(visited, [x, inner, outer]);
    }

    #[test]
    fn a_kept_table_pays_only_for_what_a_growing_store_adds() {
        // Church numerals one after another, each sharing all but three
        // nodes with the one before, as the frames of an animation would.
        let mut store = TermStore::new();
        let function = store.var(Index::new(1));
        let mut body = store.var(Index::ZERO);
        let mut table = TermTable::new();
        let mut calls = 0_u64;
        for count in 1..=1_000_u64 {
            body = store.app(function, body);
            let numeral = store.abs_many(2, body);
            let before = table.len();
            let variables = tabulate(&store, numeral, &mut table, |_, folded| {
                calls += 1;
                leaves(folded)
            });
            assert_eq!(variables, count + 1);
            let added = table.len() - before;
            assert_eq!(added, if count == 1 { 5 } else { 3 }, "numeral {count}");
        }
        // One call for each node of the store, not one for each node of
        // each numeral, which would be half a million.
        assert_eq!(calls, store.len() as u64);
        assert_eq!(calls, 2 + 3 * 1_000);
    }

    #[test]
    fn a_table_kept_across_stores_starts_again() {
        // The same handles mean different terms in the two stores.
        let mut first = TermStore::new();
        let x = first.var(Index::ZERO);
        let xx = first.app(x, x);
        let first_root = first.app(xx, xx);

        let mut second = TermStore::new();
        let y = second.var(Index::ZERO);
        let abstraction = second.abs(y);
        let second_root = second.abs(abstraction);
        assert_eq!((x, xx, first_root), (y, abstraction, second_root));

        let mut table = TermTable::new();
        let count = |store: &TermStore, root, table: &mut TermTable<u64>| {
            tabulate(store, root, table, |_, folded| leaves(folded))
        };
        assert_eq!(count(&first, first_root, &mut table), 4);
        assert_eq!(count(&second, second_root, &mut table), 1);
        assert_eq!(count(&first, first_root, &mut table), 4);
    }

    #[test]
    fn a_table_kept_across_a_clone_that_diverged_starts_again() {
        let mut original = TermStore::new();
        let x = original.var(Index::ZERO);
        let mut clone = original.clone();
        // The next handle is `x x` in one and `λ. x` in the other.
        let in_original = original.app(x, x);
        let in_clone = clone.abs(x);
        assert_eq!(in_original, in_clone);

        let mut table = TermTable::new();
        let count = |store: &TermStore, root, table: &mut TermTable<u64>| {
            tabulate(store, root, table, |_, folded| leaves(folded))
        };
        assert_eq!(count(&original, in_original, &mut table), 2);
        assert_eq!(count(&clone, in_clone, &mut table), 1);
        assert_eq!(count(&original, in_original, &mut table), 2);
    }

    /// The architect's input: a small term interned after a million nodes
    /// that have nothing to do with it.
    #[test]
    fn a_small_term_at_the_top_of_a_large_store_costs_what_it_costs_alone() {
        fn three_nodes(store: &mut TermStore) -> TermId {
            // λ. λ. 99: three nodes that no other term here contains.
            let variable = store.var(Index::new(99));
            store.abs_many(2, variable)
        }
        fn cost(store: &TermStore, root: TermId) -> (u32, usize, usize) {
            let mut calls = 0;
            let mut table = TermTable::new();
            tabulate(store, root, &mut table, |_, folded| {
                calls += 1;
                height(folded)
            });
            (calls, table.len(), table.index_cells())
        }

        let mut alone = TermStore::new();
        let root_alone = three_nodes(&mut alone);

        let mut crowded = TermStore::new();
        let mut unrelated = crowded.var(Index::ZERO);
        for _ in 0..1_000_000 {
            unrelated = crowded.abs(unrelated);
        }
        let root_crowded = three_nodes(&mut crowded);
        assert!(crowded.len() > 1_000_000);

        // Three calls, three entries, and an index of one block per level:
        // the same numbers with and without the million nodes below.
        assert_eq!(cost(&alone, root_alone), (3, 3, 4 * 256));
        assert_eq!(cost(&crowded, root_crowded), (3, 3, 4 * 256));

        // A small term that reaches down to the oldest node of the store
        // pays for the blocks of its own few entries and nothing between.
        let oldest = crowded.var(Index::ZERO);
        let reaching = crowded.app(root_crowded, oldest);
        let (calls, entries, cells) = cost(&crowded, reaching);
        assert_eq!((calls, entries), (5, 5));
        assert!(cells <= (1 + 3 * entries) * 256, "{cells} cells for {entries} entries");
    }
}
