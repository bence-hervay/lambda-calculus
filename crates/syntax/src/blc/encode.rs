//! Writing terms as binary lambda calculus.

use lambda_term::traversal::{FoldMemo, Folded, fold};
use lambda_term::{Node, TermId, TermStore};

use super::bits::Bits;

/// Encodes a term.
///
/// Free variables are encoded like bound ones, by their index; such output is
/// only meaningful to a decoder that allows the same number of free variables.
///
/// The encoding has [`encoded_length`] bits: as large as the term written out
/// as a tree.
#[must_use]
pub fn encode(store: &TermStore, term: TermId) -> Bits {
    let mut bits = Bits::new();
    let mut pending = vec![term];
    while let Some(term) = pending.pop() {
        match store.node(term) {
            Node::Var(index) => {
                for _ in 0..=index.get() {
                    bits.push(true);
                }
                bits.push(false);
            }
            Node::Abs(body) => {
                bits.push(false);
                bits.push(false);
                pending.push(body);
            }
            Node::App(function, argument) => {
                bits.push(false);
                bits.push(true);
                pending.push(argument);
                pending.push(function);
            }
        }
    }
    bits
}

/// The number of bits [`encode`] produces, computed without encoding.
/// Saturates at `u64::MAX`.
#[must_use]
pub fn encoded_length(store: &TermStore, term: TermId) -> u64 {
    let mut memo: FoldMemo<u64> = FoldMemo::default();
    fold(store, term, &mut memo, |_, folded| match folded {
        Folded::Var(index) => u64::from(index.get()) + 2,
        Folded::Abs(body) => body.saturating_add(2),
        Folded::App(function, argument) => function.saturating_add(argument).saturating_add(2),
    })
}

#[cfg(test)]
mod tests {
    use lambda_term::{Index, TermTree};

    use super::*;

    fn encode_tree(tree: &TermTree) -> String {
        let mut store = TermStore::new();
        let term = store.insert_tree(tree);
        let bits = encode(&store, term);
        assert_eq!(encoded_length(&store, term), bits.len() as u64);
        bits.to_text()
    }

    #[test]
    fn well_known_terms_have_their_published_encodings() {
        let identity = TermTree::abs(TermTree::var(0));
        assert_eq!(encode_tree(&identity), "0010");

        let k = TermTree::abs(TermTree::abs(TermTree::var(1)));
        assert_eq!(encode_tree(&k), "0000110");

        // S = λx y z. x z (y z)
        let s = TermTree::abs(TermTree::abs(TermTree::abs(TermTree::app(
            TermTree::app(TermTree::var(2), TermTree::var(0)),
            TermTree::app(TermTree::var(1), TermTree::var(0)),
        ))));
        assert_eq!(encode_tree(&s), "00000001011110100111010");
    }

    #[test]
    fn length_is_computed_without_writing_out_shared_subterms() {
        let mut store = TermStore::new();
        let mut term = store.var(Index::ZERO);
        for _ in 0..80 {
            term = store.app(term, term);
        }
        assert_eq!(encoded_length(&store, term), u64::MAX);
    }
}
