//! Terms for tests, here and in the crates built on this one.
//!
//! | what                 | functions                                         |
//! |----------------------|---------------------------------------------------|
//! | random terms         | [`trees`], [`closed_trees`], [`tree_from_choices`]|
//! | every small term     | [`small_trees`], [`trees_of_size`]                |
//! | a tree written down  | [`var`], [`abs`], [`app`]                         |
//! | large terms          | [`church_numeral`], [`tower`], [`doubled`]        |
//! | a small host stack   | [`with_small_stack`]                              |
//!
//! Random terms are for property tests. They are decoded from a sequence of
//! bytes, each byte steering one choice. Shrinking the bytes shrinks the
//! term, and every byte sequence decodes to a well-scoped term, so no
//! generated input is ever rejected.
//!
//! The small terms are all of them up to a size, for checks that leave
//! nothing out. The large ones are each large in one way: a Church numeral
//! is deep to the right and shares nothing, a tower is nothing but binders,
//! and a doubled term is a tree exponentially larger than its graph.

use std::panic;
use std::thread;

use proptest::prelude::*;

use crate::binding::Index;
use crate::store::{TermId, TermStore};
use crate::tree::TermTree;

// Random terms.

/// The deepest nesting a decoded term can have.
const MAX_HEIGHT: u32 = 24;

/// Decodes a term with at most `free_variables` free variables.
#[must_use]
pub fn tree_from_choices(choices: &[u8], free_variables: u32) -> TermTree {
    decode(&mut choices.iter().copied(), free_variables, MAX_HEIGHT)
}

/// Random closed terms, steered by up to `max_choices` bytes.
pub fn closed_trees(max_choices: usize) -> impl Strategy<Value = TermTree> {
    trees(max_choices, 0)
}

/// Random terms with at most `free_variables` free variables.
pub fn trees(max_choices: usize, free_variables: u32) -> impl Strategy<Value = TermTree> {
    proptest::collection::vec(any::<u8>(), 0..=max_choices)
        .prop_map(move |choices| tree_from_choices(&choices, free_variables))
}

fn decode(choices: &mut impl Iterator<Item = u8>, binders: u32, height_left: u32) -> TermTree {
    let smallest = |binders: u32| {
        if binders == 0 { TermTree::abs(TermTree::var(0)) } else { TermTree::var(0) }
    };
    let Some(choice) = choices.next() else {
        return smallest(binders);
    };
    if height_left == 0 {
        return smallest(binders);
    }
    match choice % 8 {
        0 | 1 if binders > 0 => {
            let index = u32::from(choices.next().unwrap_or(0)) % binders;
            TermTree::var(index)
        }
        0..=4 => TermTree::abs(decode(choices, binders + 1, height_left - 1)),
        _ => {
            let function = decode(choices, binders, height_left - 1);
            let argument = decode(choices, binders, height_left - 1);
            TermTree::app(function, argument)
        }
    }
}

// Every small term.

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

// A tree written down.

/// The variable with the given de Bruijn index: [`TermTree::var`], short
/// enough to write a term with.
#[must_use]
pub fn var(index: u32) -> TermTree {
    TermTree::var(index)
}

/// The abstraction `λ. body`: [`TermTree::abs`], short enough to write a
/// term with.
#[must_use]
pub fn abs(body: TermTree) -> TermTree {
    TermTree::abs(body)
}

/// The application `function argument`: [`TermTree::app`], short enough to
/// write a term with.
#[must_use]
pub fn app(function: TermTree, argument: TermTree) -> TermTree {
    TermTree::app(function, argument)
}

// Large terms.

/// The Church numeral `λf x. f (f (… (f x)))` with `count` applications.
///
/// Nothing in it is shared, and it is as deep as it is long: `count`
/// applications nested to the right under two abstractions.
pub fn church_numeral(store: &mut TermStore, count: u32) -> TermId {
    let function = store.var(Index::new(1));
    let mut body = store.var(Index::ZERO);
    for _ in 0..count {
        body = store.app(function, body);
    }
    store.abs_many(2, body)
}

/// `count` abstractions around the variable bound by the outermost of them:
/// `λ λ … λ. count − 1`, a term that is nothing but binders.
///
/// # Panics
///
/// Panics if `count` is zero: there is then no binder for the variable.
pub fn tower(store: &mut TermStore, count: u32) -> TermId {
    let outermost = count.checked_sub(1).expect("a tower has at least one abstraction");
    let variable = store.var(Index::new(outermost));
    store.abs_many(count, variable)
}

/// `term` applied to itself, the result applied to itself, and so on
/// `doublings` times.
///
/// Written out as a tree the result holds `term` 2^`doublings` times; in
/// the store it is `doublings` nodes more than `term`.
pub fn doubled_term(store: &mut TermStore, term: TermId, doublings: u32) -> TermId {
    (0..doublings).fold(term, |doubled, _| store.app(doubled, doubled))
}

/// `λx. t`, where `t` is `x` [doubled](doubled_term) `doublings` times: a
/// closed term whose tree has 2^`doublings` variables and whose graph has
/// `doublings + 2` nodes.
pub fn doubled(store: &mut TermStore, doublings: u32) -> TermId {
    let variable = store.var(Index::ZERO);
    let body = doubled_term(store, variable, doublings);
    store.abs(body)
}

// A small host stack.

/// The size in bytes of the stack that [`with_small_stack`] runs a test on.
///
/// A term a hundred thousand nodes deep overflows it many times over if
/// anything recurses once per node, and the loops and explicit stacks that
/// the workspace uses instead need only a fraction of it.
pub const SMALL_STACK: usize = 256 * 1024;

/// Runs `test` on a thread with a stack of [`SMALL_STACK`] bytes and returns
/// what it returns, so that recursion on the host stack in proportion to
/// the size of a term fails loudly instead of passing by luck.
///
/// # Panics
///
/// Panics as `test` does, with the same message, and if the thread cannot
/// be started. A stack that overflows ends the whole test process.
pub fn with_small_stack<Outcome: Send + 'static>(
    test: impl FnOnce() -> Outcome + Send + 'static,
) -> Outcome {
    let running =
        thread::Builder::new().stack_size(SMALL_STACK).spawn(test).expect("the thread starts");
    running.join().unwrap_or_else(|panicked| panic::resume_unwind(panicked))
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;
    use crate::analysis::measure;
    use crate::binding::Depth;

    #[test]
    fn empty_choices_decode_to_the_smallest_term() {
        assert_eq!(tree_from_choices(&[], 0), TermTree::abs(TermTree::var(0)));
        assert_eq!(tree_from_choices(&[], 2), TermTree::var(0));
    }

    proptest! {
        #[test]
        fn decoded_terms_respect_the_free_variable_bound(
            choices in proptest::collection::vec(any::<u8>(), 0..200),
            free_variables in 0_u32..4,
        ) {
            let tree = tree_from_choices(&choices, free_variables);
            prop_assert!(tree.free_depth() <= Depth::new(free_variables));
        }

        #[test]
        fn a_small_random_term_is_among_the_small_terms(
            choices in proptest::collection::vec(any::<u8>(), 0..12),
            free_variables in 0_u32..3,
        ) {
            let tree = tree_from_choices(&choices, free_variables);
            if tree.size() <= 5 {
                prop_assert!(small_trees(5, free_variables).contains(&tree), "{tree:?}");
            }
        }
    }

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

    #[test]
    fn the_shorthands_build_the_trees_their_long_forms_build() {
        assert_eq!(var(3), TermTree::var(3));
        assert_eq!(abs(var(0)), TermTree::abs(TermTree::var(0)));
        assert_eq!(
            app(abs(var(0)), var(1)),
            TermTree::app(TermTree::abs(TermTree::var(0)), TermTree::var(1))
        );
    }

    #[test]
    fn a_church_numeral_applies_its_function_as_often_as_it_counts() {
        let mut store = TermStore::new();
        let zero = church_numeral(&mut store, 0);
        assert_eq!(store.extract_tree(zero), abs(abs(var(0))));
        let three = church_numeral(&mut store, 3);
        assert_eq!(
            store.extract_tree(three),
            abs(abs(app(var(1), app(var(1), app(var(1), var(0))))))
        );
        assert!(store.is_closed(three));

        let large = church_numeral(&mut store, 100_000);
        let measured = measure(&store, large);
        assert_eq!(measured.height, 100_002);
        assert_eq!(measured.tree_nodes, 2 * 100_000 + 3);
        assert_eq!(measured.distinct_nodes, 100_000 + 4);
    }

    #[test]
    fn a_tower_is_binders_around_the_variable_of_the_outermost() {
        let mut store = TermStore::new();
        let one = tower(&mut store, 1);
        assert_eq!(store.extract_tree(one), abs(var(0)));
        let three = tower(&mut store, 3);
        assert_eq!(store.extract_tree(three), abs(abs(abs(var(2)))));

        let large = tower(&mut store, 100_000);
        assert!(store.is_closed(large));
        let measured = measure(&store, large);
        assert_eq!(measured.height, 100_000);
        assert_eq!(measured.tree_nodes, 100_001);
    }

    #[test]
    #[should_panic(expected = "a tower has at least one abstraction")]
    fn a_tower_of_no_abstractions_is_refused() {
        tower(&mut TermStore::new(), 0);
    }

    #[test]
    fn a_doubled_term_is_a_large_tree_in_a_small_graph() {
        let mut store = TermStore::new();
        let variable = store.var(Index::new(4));
        assert_eq!(doubled_term(&mut store, variable, 0), variable);
        let twice = doubled_term(&mut store, variable, 2);
        assert_eq!(store.extract_tree(twice), app(app(var(4), var(4)), app(var(4), var(4))));

        let mut store = TermStore::new();
        let none = doubled(&mut store, 0);
        assert_eq!(store.extract_tree(none), abs(var(0)));
        let once = doubled(&mut store, 1);
        assert_eq!(store.extract_tree(once), abs(app(var(0), var(0))));

        let mut store = TermStore::new();
        let large = doubled(&mut store, 40);
        assert_eq!(store.len(), 42);
        assert!(store.is_closed(large));
        let measured = measure(&store, large);
        assert_eq!(measured.distinct_nodes, 42);
        // 2⁴⁰ variables, one application fewer, and the abstraction.
        assert_eq!(measured.tree_nodes, 1 << 41);
        assert_eq!(measured.height, 41);
    }

    #[test]
    fn a_test_on_a_small_stack_runs_and_hands_back_its_result() {
        assert_eq!(with_small_stack(|| 6 * 7), 42);
        let thread = with_small_stack(|| thread::current().id());
        assert_ne!(thread, thread::current().id(), "the test runs on a thread of its own");
        // Deep terms are no trouble for code that does not recurse.
        with_small_stack(|| {
            let mut store = TermStore::new();
            let numeral = church_numeral(&mut store, 300_000);
            assert_eq!(measure(&store, numeral).height, 300_002);
        });
    }

    #[test]
    #[should_panic(expected = "the failure of the test itself")]
    fn a_test_that_fails_on_a_small_stack_fails_with_its_own_message() {
        with_small_stack(|| panic!("the failure of the test itself"));
    }
}
