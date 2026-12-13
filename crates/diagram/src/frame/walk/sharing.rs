//! Which subterms of one term occur in its tree more than once.
//!
//! A subterm that is referred to once in the graph of a term occurs in the
//! tree exactly as often as the one term that refers to it: the walk meets
//! it once for every time it meets that term, and drawing it part by part
//! costs no more than drawing its parent did. A subterm referred to twice
//! or more occurs more often than any one term that refers to it, and
//! drawing it part by part every time would cost the tree; the walk draws
//! it from its [profile](super::profile) instead, which is worked out once.

use lambda_term::{Node, StoreId, TermId, TermStore, TermTable};

/// How often a subterm is referred to in the graph of a term.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum References {
    /// By one term, or it is the term itself.
    Once,
    /// By two terms or more, or twice by one, as in `x x`.
    Shared,
}

/// The references of every subterm of the last term counted.
#[derive(Clone, Debug, Default)]
pub(super) struct Sharing {
    references: TermTable<References>,
    /// The term counted, and the store it belongs to.
    counted: Option<(StoreId, TermId)>,
    /// The terms still to be looked into, kept for their capacity.
    stack: Vec<TermId>,
}

impl Sharing {
    /// Nothing counted yet.
    pub(super) const fn new() -> Self {
        Self { references: TermTable::new(), counted: None, stack: Vec::new() }
    }

    /// The bytes the counts take.
    pub(super) fn bytes(&self) -> usize {
        self.references.len() * size_of::<References>() + self.references.index_cells() * 4
    }

    /// Forgets the counts and keeps the memory.
    pub(super) fn clear(&mut self) {
        self.references.clear();
        self.counted = None;
    }

    /// Counts the references to every subterm of `root`, unless they are
    /// counted already, and adds the distinct subterms looked at to
    /// `visited`.
    pub(super) fn count(&mut self, store: &TermStore, root: TermId, visited: &mut u64) {
        if self.counted == Some((store.identity(), root)) {
            return;
        }
        self.references.attach(store);
        self.references.clear();
        self.references.insert(root, References::Once);
        self.stack.clear();
        self.stack.push(root);
        while let Some(term) = self.stack.pop() {
            *visited += 1;
            let children = match store.node(term) {
                Node::Var(_) => [None, None],
                Node::Abs(body) => [Some(body), None],
                Node::App(function, argument) => [Some(function), Some(argument)],
            };
            for child in children.into_iter().flatten() {
                match self.references.get(child) {
                    None => {
                        self.references.insert(child, References::Once);
                        self.stack.push(child);
                    }
                    Some(References::Once) => {
                        self.references.insert(child, References::Shared);
                    }
                    Some(References::Shared) => {}
                }
            }
        }
        self.counted = Some((store.identity(), root));
    }

    /// Whether `term`, a subterm of the term counted, is referred to more
    /// than once.
    pub(super) fn is_shared(&self, term: TermId) -> bool {
        self.references[term] == References::Shared
    }
}

#[cfg(test)]
mod tests {
    use lambda_term::Index;

    use super::*;

    #[test]
    fn a_subterm_is_shared_if_referred_to_twice_even_by_one_term() {
        let mut store = TermStore::new();
        let x = store.var(Index::ZERO);
        let y = store.var(Index::new(1));
        let pair = store.app(x, x);
        let identity = store.abs(x);
        let lifted = store.abs(y);
        let term = store.app(pair, lifted);
        let term = store.app(term, identity);
        let mut sharing = Sharing::new();
        let mut visited = 0;
        sharing.count(&store, term, &mut visited);
        assert!(sharing.is_shared(x), "x x refers to x twice, and λ. 0 once more");
        assert!(!sharing.is_shared(pair) && !sharing.is_shared(y) && !sharing.is_shared(lifted));
        assert!(!sharing.is_shared(identity));
        assert_eq!(visited, 7);
        // The same term again is not counted again.
        sharing.count(&store, term, &mut visited);
        assert_eq!(visited, 7);
        // Another root is counted afresh: in `λ. 0` alone, x is referred to once.
        sharing.count(&store, identity, &mut visited);
        assert!(!sharing.is_shared(x));
        assert_eq!(visited, 9);
    }
}
