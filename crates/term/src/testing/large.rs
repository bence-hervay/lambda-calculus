//! Terms that are each large in one way.

use crate::binding::Index;
use crate::store::{TermId, TermStore};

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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::measure;
    use crate::testing::{abs, app, var};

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
}
