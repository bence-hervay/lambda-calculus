//! Where a subterm stands in the picture of a term, found on the graph.

use lambda_term::traversal::{Folded, tabulate};
use lambda_term::{Node, TermId, TermStore, TermTable};

/// The number of variable occurrences of `term` as a tree, saturating, from
/// a table that keeps the counts of the subterms of one store.
pub fn occurrences_count(store: &TermStore, term: TermId, counts: &mut TermTable<u64>) -> u64 {
    tabulate(store, term, counts, |_, folded| match folded {
        Folded::Var(_) => 1,
        Folded::Abs(body) => body,
        Folded::App(function, argument) => function.saturating_add(argument),
    })
}

/// The left column of the first occurrence of `target` in `term`, in the
/// order of the tree (the leftmost, as occurrences never overlap), or
/// `None` if there is none.
///
/// It walks the tree from the root, passing by every subterm that does not
/// hold `target`, so it costs a step for each binder and application
/// above the occurrence and for each subterm beside the way, once the
/// subterms that hold it are known: a step for every node of the graph.
pub fn first_occurrence(
    store: &TermStore,
    term: TermId,
    target: TermId,
    counts: &mut TermTable<u64>,
) -> Option<u64> {
    occurrences_count(store, term, counts);
    let mut holds: TermTable<bool> = TermTable::new();
    let found = tabulate(store, term, &mut holds, |subterm, folded| {
        subterm == target
            || match folded {
                Folded::Var(_) => false,
                Folded::Abs(body) => body,
                Folded::App(function, argument) => function || argument,
            }
    });
    if !found {
        return None;
    }
    let mut at = term;
    let mut left = 0u64;
    while at != target {
        match store.node(at) {
            Node::Var(_) => return None,
            Node::Abs(body) => at = body,
            Node::App(function, argument) => {
                if holds.get(function).copied().unwrap_or(false) {
                    at = function;
                } else {
                    let width = counts.get(function).copied().unwrap_or(0);
                    left = left.saturating_add(width.saturating_mul(4));
                    at = argument;
                }
            }
        }
    }
    Some(left)
}

#[cfg(test)]
mod tests {
    use lambda_syntax::named::parse;
    use lambda_term::TermStore;

    use super::*;

    #[test]
    fn the_first_occurrence_is_found_by_its_column() {
        let mut store = TermStore::new();
        let term = parse("λa. (λx. x) a ((λy. y y) a)", &mut store).unwrap();
        let identity = parse("λx. x", &mut store).unwrap();
        let mut counts = TermTable::new();
        assert_eq!(occurrences_count(&store, term, &mut counts), 5);
        assert_eq!(first_occurrence(&store, term, identity, &mut counts), Some(0));
        let applied = parse("λa. (λy. y y) a", &mut store).unwrap();
        let Node::Abs(inner) = store.node(applied) else { panic!("an abstraction") };
        // (λy. y y) a stands after λx. x and a: two occurrences.
        assert_eq!(first_occurrence(&store, term, inner, &mut counts), Some(8));
        let absent = parse("λz. z (z z)", &mut store).unwrap();
        assert_eq!(first_occurrence(&store, term, absent, &mut counts), None);
    }
}
