//! Building the stream of some bytes.

use lambda_term::{Index, TermId, TermStore};

/// The bit `value` as binary lambda calculus writes it: `λx y. x` for 0
/// and `λx y. y` for 1.
pub fn bit(value: bool, store: &mut TermStore) -> TermId {
    let chosen = if value { Index::ZERO } else { Index::new(1) };
    let variable = store.var(chosen);
    store.abs_many(2, variable)
}

/// The end of a stream or of a byte, `λx y. y`: the same term as the bit 1.
pub fn nil(store: &mut TermStore) -> TermId {
    bit(true, store)
}

/// The pair `λz. z head tail` of two closed terms.
///
/// # Panics
///
/// Panics if `head` or `tail` is not closed: under the binder of the pair
/// a free variable would mean another one.
pub fn pair(head: TermId, tail: TermId, store: &mut TermStore) -> TermId {
    assert!(store.is_closed(head) && store.is_closed(tail), "the parts of a pair must be closed");
    let selector = store.var(Index::ZERO);
    let applied = store.app_many(selector, [head, tail]);
    store.abs(applied)
}

/// The byte `value` alone: the list of its eight bits, the most
/// significant first.
pub fn encode_byte(value: u8, store: &mut TermStore) -> TermId {
    // From the least significant bit, which is last, to the most.
    let mut byte = nil(store);
    for place in 0..8 {
        let one = (value >> place) & 1 == 1;
        let bit = bit(one, store);
        byte = pair(bit, byte, store);
    }
    byte
}

/// The stream of `bytes`: every byte a list of its eight bits, the most
/// significant first, and the bytes a list of them.
pub fn encode(bytes: &[u8], store: &mut TermStore) -> TermId {
    let mut built: [Option<TermId>; 256] = [None; 256];
    let mut stream = nil(store);
    for &value in bytes.iter().rev() {
        let byte = match built[usize::from(value)] {
            Some(byte) => byte,
            None => *built[usize::from(value)].insert(encode_byte(value, store)),
        };
        stream = pair(byte, stream, store);
    }
    stream
}
