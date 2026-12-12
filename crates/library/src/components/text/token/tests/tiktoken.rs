//! tiktoken's byte pair encoding, written again from its description, to
//! pin that the specification's one mechanism is tiktoken's, and so Llama
//! 3's.
//!
//! The algorithm is specified by `byte_pair_encode` and
//! `_byte_pair_merge` in tiktoken's `src/lib.rs` (MIT licence), and is
//! described there and here in words: a piece that is a key of the
//! map of ranks is the token of that rank. Otherwise the piece is cut into
//! one part for every byte, and as long as two adjacent parts, one after
//! the other, are a key of the map, the two whose concatenation has the
//! lowest rank are joined, the first of equal ranks. The tokens are the
//! ranks of the parts that are left. Cutting text into pieces is the
//! caller's here, as it is the specification's.
//!
//! This module is written from that description and not from the code,
//! and in another shape than the specification: a map from byte strings
//! to ranks, and parts as places in the piece.

use std::collections::HashMap;

/// The tokens of `piece`, by a map from byte strings to their ranks, which
/// are their tokens.
pub(super) fn encode(ranks: &HashMap<Vec<u8>, u32>, piece: &[u8]) -> Vec<u32> {
    if let Some(&rank) = ranks.get(piece) {
        return vec![rank];
    }
    let mut boundaries: Vec<usize> = (0..=piece.len()).collect();
    loop {
        let mut lowest: Option<(u32, usize)> = None;
        for part in 0..boundaries.len().saturating_sub(2) {
            let joined = &piece[boundaries[part]..boundaries[part + 2]];
            if let Some(&rank) = ranks.get(joined) {
                if lowest.is_none_or(|(least, _)| rank < least) {
                    lowest = Some((rank, part));
                }
            }
        }
        match lowest {
            Some((_, part)) => {
                boundaries.remove(part + 1);
            }
            None => break,
        }
    }
    boundaries.windows(2).map(|part| ranks[&piece[part[0]..part[1]]]).collect()
}
