//! Church numerals: a number is the act of doing something that many times.

use lambda_term::{Index, Node, TermId, TermStore};

use super::Encoding;
use super::error::{DecodeError, DecodeStep, Found};
use super::scott;
use crate::typed::{Church, TermType, Typed};

/// The number `n` is `λf x. f (f (… x))` with `n` applications of `f`.
///
/// The term has `n + 4` nodes, so encoding and decoding take time and store
/// space proportional to the number itself. Only this exact form decodes:
/// the eta-short `λf. f` for one is rejected.
impl Encoding for Church {
    fn encode(value: &u64, store: &mut TermStore) -> Typed<Self> {
        let function = store.var(Index::new(1));
        let mut body = store.var(Index::ZERO);
        for _ in 0..*value {
            body = store.app(function, body);
        }
        Typed::assume(store.abs_many(2, body))
    }

    fn decode(store: &TermStore, term: TermId) -> Result<u64, DecodeError> {
        let wrong = |found| DecodeError::new(Self::signature(), found, term);
        scott::check_is_value(store, term).map_err(wrong)?;
        let (binders, mut body) = scott::strip_binders(store, term);
        if binders != 2 {
            return Err(wrong(Found::Binders { expected: 2, found: binders }));
        }
        let function = Index::new(1);
        let mut value = 0_u64;
        loop {
            let malformed = || {
                DecodeError::new(Self::signature(), Found::Body, body)
                    .within(DecodeStep::Successors(value))
            };
            match store.node(body) {
                Node::Var(index) if index == Index::ZERO => return Ok(value),
                Node::Var(_) | Node::Abs(_) => return Err(malformed()),
                Node::App(applied, rest) => match store.node(applied) {
                    Node::Var(index) if index == function => {
                        value += 1;
                        body = rest;
                    }
                    Node::Var(_) | Node::Abs(_) | Node::App(..) => return Err(malformed()),
                },
            }
        }
    }
}
