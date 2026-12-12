//! Eta-reduction, to compare a normal form with one `nf` printed.
//!
//! `nf` eta-reduces the normal form it prints, and the machine does not, so
//! the two are compared once both are eta-reduced. Eta-reduction turns
//! `λ. M 0` into `M` with its free variables lowered by one, wherever `M`
//! does not refer to the binder it loses. It ends, and where it ends does
//! not depend on the order, so two terms with the same normal form have the
//! same eta-reduced one. On a beta-normal form it gives a beta-normal form:
//! a redex would need `λ. M 0` in the function position of an application,
//! which is a redex already.

use lambda_term::operations::Shifter;
use lambda_term::traversal::{FoldMemo, Folded, fold};
use lambda_term::{Index, Node, TermId, TermStore};

/// Copies `term` of `source` into `target` with every eta-redex reduced.
///
/// One pass, from the leaves up, does it: a body is reduced before its
/// abstraction is looked at, and what a reduction leaves is a part of that
/// body, reduced already, with its free variables lowered, which makes no
/// new redex.
pub(super) fn eta_reduced(source: &TermStore, term: TermId, target: &mut TermStore) -> TermId {
    let mut shifter = Shifter::new();
    let mut memo: FoldMemo<TermId> = FoldMemo::default();
    fold(source, term, &mut memo, |_, folded| match folded {
        Folded::Var(index) => target.var(index),
        Folded::App(function, argument) => target.app(function, argument),
        Folded::Abs(body) => {
            if let Node::App(function, argument) = target.node(body)
                && target.node(argument) == Node::Var(Index::ZERO)
                && let Ok(lowered) = shifter.shift(target, function, -1)
            {
                // Lowering fails exactly when `function` refers to the
                // binder, and then there is no redex.
                lowered
            } else {
                target.abs(body)
            }
        }
    })
}

/// The largest index of a variable in `term`, or `None` if it has none.
pub(super) fn largest_index(store: &TermStore, term: TermId) -> Option<Index> {
    let mut memo: FoldMemo<Option<Index>> = FoldMemo::default();
    fold(store, term, &mut memo, |_, folded| match folded {
        Folded::Var(index) => Some(index),
        Folded::Abs(body) => body,
        Folded::App(function, argument) => function.max(argument),
    })
}

#[cfg(test)]
mod tests {
    use lambda_syntax::de_bruijn::{self, IndexBase, ParseOptions};
    use lambda_term::Depth;

    use super::*;

    /// Reads `text`, which may have free variables.
    fn parse(text: &str, store: &mut TermStore) -> TermId {
        let options = ParseOptions { base: IndexBase::Zero, free_depth: Depth::new(10) };
        de_bruijn::parse_with(text, store, &options).unwrap()
    }

    fn reduced(text: &str) -> String {
        let mut source = TermStore::new();
        let term = parse(text, &mut source);
        let mut target = TermStore::new();
        let reduced = eta_reduced(&source, term, &mut target);
        de_bruijn::print(&target, reduced, IndexBase::Zero)
    }

    #[test]
    fn an_abstraction_that_only_passes_its_argument_on_is_its_function() {
        assert_eq!(reduced("λ 1 0"), "0");
        assert_eq!(reduced("λ λ 1 0"), "λ 0", "the numeral one");
        assert_eq!(reduced("λ 3 2 0"), "2 1", "the free variables are lowered");
        assert_eq!(reduced("λ λ λ 2 1 0"), "λ 0", "one after the other, from the inside");
    }

    #[test]
    fn an_abstraction_whose_function_uses_the_binder_stays() {
        assert_eq!(reduced("λ 0 0"), "λ 0 0");
        assert_eq!(reduced("λ (λ 1) 0"), "λ (λ 1) 0", "a redex, not a normal form");
        assert_eq!(reduced("λ 1 (0 0)"), "λ 1 (0 0)");
        assert_eq!(reduced("λ λ 1 (1 0)"), "λ λ 1 (1 0)", "the numeral two");
        assert_eq!(reduced("λ 0"), "λ 0");
    }

    #[test]
    fn redexes_are_reduced_wherever_they_are() {
        assert_eq!(reduced("(λ 1 0) (λ λ 1 0)"), "0 (λ 0)");
        assert_eq!(reduced("λ 0 (λ 1 0)"), "λ 0 0");
    }

    #[test]
    fn a_numeral_a_million_applications_deep_is_reduced_without_recursion() {
        let depth = 1_000_000;
        let mut source = TermStore::new();
        let mut body = source.var(Index::ZERO);
        let successor = source.var(Index::new(1));
        for _ in 0..depth {
            body = source.app(successor, body);
        }
        let numeral = source.abs_many(2, body);
        let mut target = TermStore::new();
        let reduced = eta_reduced(&source, numeral, &mut target);
        assert_eq!(target.len(), source.len(), "nothing to reduce, all of it copied");
        assert_eq!(largest_index(&target, reduced), Some(Index::new(1)));
    }

    #[test]
    fn the_largest_index_is_that_of_any_variable_bound_or_free() {
        let mut store = TermStore::new();
        let term = parse("λ 0 (λ 5 0) 2", &mut store);
        assert_eq!(largest_index(&store, term), Some(Index::new(5)));
        let term = parse("λ 0", &mut store);
        assert_eq!(largest_index(&store, term), Some(Index::ZERO));
    }
}
