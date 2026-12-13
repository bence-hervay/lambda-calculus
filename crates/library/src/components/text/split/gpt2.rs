//! The pattern of GPT-2, which byte-level BPE tokenizers cut text with.
//!
//! ```text
//! 's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
//! ```
//!
//! A regular-expression engine cuts a text into the matches it finds one
//! after another, each the first alternative that matches where the last
//! one ended, its repetitions as long as they can be. The pattern matches
//! wherever it starts, so the matches cover the text. No engine is used
//! here: [`piece_end`] decides the end of a match from the classes of the
//! characters, by the cases below, at the first that applies. A
//! backtracking matcher in the tests holds it to the pattern.
//!
//! 1. An apostrophe and `s`, `t`, `re`, `ve`, `m`, `ll` or `d`, in lower
//!    case: `it's` is `it` and `'s`, and `'sam` is `'s` and `am`.
//! 2. An optional space, `U+0020` and no other, then a run of letters, of
//!    numbers, or of other characters. A run of other characters takes in
//!    the apostrophes that do not start a contraction: `''s` is `''` and
//!    `s`.
//! 3. White space up to the end of the text.
//! 4. White space before something else, all of it but its last
//!    character, which belongs to the next piece: `a  b` is `a`, ` ` and
//!    ` b`. A single character of white space other than a space is a
//!    piece on its own.

use super::class::CharacterClass;

/// The contractions of case 1, after their apostrophe.
pub(super) const CONTRACTIONS: [&str; 7] = ["s", "t", "re", "ve", "m", "ll", "d"];

/// The end of the piece of `text` that starts at `start`, a boundary of a
/// character before the end of `text`.
///
/// # Panics
///
/// Panics if `start` is not such a boundary: a broken contract.
pub(super) fn piece_end(text: &str, start: usize) -> usize {
    let rest = &text[start..];
    let mut characters = rest.chars();
    let first = characters.next().expect("a piece starts before the end of the text");
    if first == '\'' {
        if let Some(contraction) =
            CONTRACTIONS.iter().find(|ending| rest[1..].starts_with(**ending))
        {
            return start + 1 + contraction.len();
        }
    }
    let (space, class) = match CharacterClass::of(first) {
        CharacterClass::WhiteSpace if first == ' ' => match characters.next() {
            Some(second) if CharacterClass::of(second) != CharacterClass::WhiteSpace => {
                (1, CharacterClass::of(second))
            }
            _ => (0, CharacterClass::WhiteSpace),
        },
        class => (0, class),
    };
    if class != CharacterClass::WhiteSpace {
        return start + space + run_length(&rest[space..], class);
    }
    let run = run_length(rest, CharacterClass::WhiteSpace);
    if run == rest.len() {
        return text.len();
    }
    let last = rest[..run].chars().next_back().expect("a run holds a character");
    if run > first.len_utf8() { start + run - last.len_utf8() } else { start + run }
}

/// The pieces of `text`, as ranges of bytes, in order.
pub(super) fn pieces(text: &str) -> Vec<std::ops::Range<usize>> {
    let mut pieces = Vec::new();
    let mut start = 0;
    while start < text.len() {
        let end = piece_end(text, start);
        pieces.push(start..end);
        start = end;
    }
    pieces
}

/// The length in bytes of the run of characters of `class` that `text`
/// starts with.
fn run_length(text: &str, class: CharacterClass) -> usize {
    text.char_indices()
        .find(|&(_, character)| CharacterClass::of(character) != class)
        .map_or(text.len(), |(position, _)| position)
}
