//! The pattern of Llama 3, which the byte-level BPE tokenizers of its
//! family cut text with in a `Split` of their own, before `ByteLevel`.
//!
//! ```text
//! (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
//! ```
//!
//! As for the pattern of [GPT-2](super::gpt2), no engine is used:
//! [`piece_end`] decides the end of a match from the classes of the
//! characters, by the cases below, at the first that applies, and the
//! backtracking matcher of the tests holds it to the pattern.
//!
//! 1. An apostrophe and `s`, `t`, `re`, `ve`, `m`, `ll` or `d`, in either
//!    case: `IT'S` is `IT` and `'S`. Matching without case folds `ſ`, the
//!    long s, to `s`, and so `'ſ` is a contraction too; no other character
//!    folds to one of these letters.
//! 2. A run of letters, after one character that is no letter, number,
//!    carriage return or line feed, if one stands before it: `'sam` is
//!    `'s` and `am`, but `'hello` is one piece, and so is ` hello` or
//!    `\thello`.
//! 3. One to three numbers: `2024` is `202` and `4`.
//! 4. An optional space, `U+0020` and no other, then a run of other
//!    characters, and the carriage returns and line feeds after it.
//! 5. White space up to its last carriage return or line feed, if it has
//!    one: `  \r\n  x` is `  \r\n`, ` ` and ` x`.
//! 6. White space up to the end of the text, or before something else all
//!    of it but its last character, which belongs to the next piece; a
//!    single character of white space before something else is a piece on
//!    its own.

use std::ops::Range;

use super::class::CharacterClass;
use super::gpt2::CONTRACTIONS;

/// Whether `character` is one of the line breaks the pattern names, a
/// carriage return or a line feed.
pub(super) fn is_newline(character: char) -> bool {
    matches!(character, '\r' | '\n')
}

/// Whether `character` is `letter`, a letter of a contraction in lower
/// case, when case is ignored.
fn folds_to(character: char, letter: char) -> bool {
    character.to_ascii_lowercase() == letter || (letter == 's' && character == 'ſ')
}

/// The length in bytes of the contraction that `rest`, after an
/// apostrophe, starts with, if it starts with one.
fn contraction(rest: &str) -> Option<usize> {
    CONTRACTIONS.iter().find_map(|ending| {
        let mut length = 0;
        let mut characters = rest.chars();
        for letter in ending.chars() {
            let character = characters.next().filter(|&character| folds_to(character, letter))?;
            length += character.len_utf8();
        }
        Some(length)
    })
}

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
    let second = characters.next();
    if first == '\'' {
        if let Some(length) = contraction(&rest[1..]) {
            return start + 1 + length;
        }
    }
    let class = CharacterClass::of(first);
    let second_class = second.map(CharacterClass::of);
    if class == CharacterClass::Letter {
        return start + run_length(rest, CharacterClass::Letter);
    }
    let leads = class != CharacterClass::Number && !is_newline(first);
    if leads && second_class == Some(CharacterClass::Letter) {
        let after = first.len_utf8();
        return start + after + run_length(&rest[after..], CharacterClass::Letter);
    }
    if class == CharacterClass::Number {
        let numbers = rest
            .char_indices()
            .take(3)
            .take_while(|&(_, character)| CharacterClass::of(character) == CharacterClass::Number);
        return start
            + numbers.last().map_or(0, |(position, character)| position + character.len_utf8());
    }
    let space = usize::from(first == ' ' && second_class == Some(CharacterClass::Other));
    if class == CharacterClass::Other || space == 1 {
        let run = space + run_length(&rest[space..], CharacterClass::Other);
        return start + run + newlines_length(&rest[run..]);
    }
    let run = run_length(rest, CharacterClass::WhiteSpace);
    let white = &rest[..run];
    if let Some((position, last)) = white.char_indices().rfind(|&(_, c)| is_newline(c)) {
        return start + position + last.len_utf8();
    }
    if run == rest.len() {
        return text.len();
    }
    let last = white.chars().next_back().expect("a run holds a character");
    if run > first.len_utf8() { start + run - last.len_utf8() } else { start + run }
}

/// The pieces of `text`, as ranges of bytes, in order.
pub(super) fn pieces(text: &str) -> Vec<Range<usize>> {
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

/// The length in bytes of the carriage returns and line feeds that `text`
/// starts with.
fn newlines_length(text: &str) -> usize {
    text.bytes().take_while(|&byte| byte == b'\r' || byte == b'\n').count()
}
