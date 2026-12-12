//! Copying a term from one store into another.

use lambda_term::traversal::{FoldMemo, Folded, fold};
use lambda_term::{TermId, TermStore};

/// Builds `term`, a term of `source`, in `target` and returns its handle
/// there. Only `term` and its subterms are copied, each once.
pub fn transplant(source: &TermStore, term: TermId, target: &mut TermStore) -> TermId {
    let mut copies: FoldMemo<TermId> = FoldMemo::default();
    fold(source, term, &mut copies, |_, folded| match folded {
        Folded::Var(index) => target.var(index),
        Folded::Abs(body) => target.abs(body),
        Folded::App(function, argument) => target.app(function, argument),
    })
}

#[cfg(test)]
mod tests {
    use lambda_syntax::named;
    use lambda_term::Index;

    use super::*;

    #[test]
    fn only_the_term_is_copied_and_it_reads_the_same() {
        let mut source = TermStore::new();
        named::parse("λa b c d. d c b a", &mut source).unwrap();
        let text = "λf x. f (f x) (λy. y f)";
        let term = named::parse(text, &mut source).unwrap();

        let mut target = TermStore::new();
        let copy = transplant(&source, term, &mut target);
        assert_eq!(named::print(&target, copy), named::print(&source, term));
        assert_eq!(target.len(), lambda_term::analysis::measure(&source, term).distinct_nodes);
        assert_eq!(transplant(&source, term, &mut target), copy, "equal terms, equal handles");
    }

    #[test]
    fn a_deep_term_is_copied_without_host_recursion() {
        let mut source = TermStore::new();
        let mut term = source.var(Index::ZERO);
        for _ in 0..500_000 {
            term = source.abs(term);
        }
        let mut target = TermStore::new();
        let copy = transplant(&source, term, &mut target);
        assert_eq!(target.len(), 500_001);
        assert!(target.is_abs(copy));
    }
}
