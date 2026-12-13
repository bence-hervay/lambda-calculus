//! Hugging Face's pre-tokenizer `Digits`, with every digit on its own.

use std::ops::Range;

use super::class::is_digit;

/// The pieces of `text`, as ranges of bytes, in order: every
/// [digit](is_digit) a piece of its own, and every run of other characters
/// between them one piece.
pub(super) fn pieces(text: &str) -> Vec<Range<usize>> {
    let mut pieces = Vec::new();
    let mut start = 0;
    for (position, character) in text.char_indices() {
        if is_digit(character) {
            if start < position {
                pieces.push(start..position);
            }
            start = position + character.len_utf8();
            pieces.push(position..start);
        }
    }
    if start < text.len() {
        pieces.push(start..text.len());
    }
    pieces
}
