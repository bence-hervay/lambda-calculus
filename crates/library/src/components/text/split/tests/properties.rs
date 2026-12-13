//! Properties of the split over random text, drawn from characters that
//! meet every case of the patterns.

use proptest::prelude::*;

use super::matcher::{gpt2, llama3};
use crate::components::text::split::{SplitStep, is_digit, split};

/// Characters of every class and of every literal of the patterns.
const ALPHABET: &[char] = &[
    'a',
    'Z',
    'é',
    'ſ',
    '\'',
    's',
    'S',
    't',
    'T',
    'r',
    'R',
    'e',
    'l',
    'm',
    'd',
    'L',
    'v',
    'V',
    'E',
    'M',
    'D',
    'ﬆ',
    '\u{85}',
    '\u{2028}',
    '1',
    '٣',
    '９',
    '½',
    '\u{11de0}',
    ' ',
    '\t',
    '\n',
    '\r',
    '\u{a0}',
    '\u{3000}',
    '!',
    ',',
    '\u{301}',
    '😀',
    'x',
];

pub(super) fn text() -> impl Strategy<Value = String> {
    proptest::collection::vec(proptest::sample::select(ALPHABET), 0..12)
        .prop_map(|characters| characters.into_iter().collect())
}

/// Whether `pieces` are in order, none empty, and together all of `text`.
fn tiles(pieces: &[std::ops::Range<usize>], text: &str) -> bool {
    let mut end = 0;
    for piece in pieces {
        if piece.start != end || piece.end <= piece.start || !text.is_char_boundary(piece.end) {
            return false;
        }
        end = piece.end;
    }
    end == text.len()
}

proptest! {
    #[test]
    fn gpt2_cuts_as_the_matcher_does(text in text()) {
        let pieces: Vec<&str> =
            split(&[SplitStep::Gpt2], &text).into_iter().map(|piece| &text[piece]).collect();
        prop_assert_eq!(pieces, gpt2().pieces(&text));
    }

    #[test]
    fn llama3_cuts_as_the_matcher_does(text in text()) {
        let pieces: Vec<&str> =
            split(&[SplitStep::Llama3], &text).into_iter().map(|piece| &text[piece]).collect();
        prop_assert_eq!(pieces, llama3().pieces(&text));
    }

    #[test]
    fn every_split_tiles_its_text(text in text()) {
        let all = [&[SplitStep::Gpt2][..], &[SplitStep::Llama3], &[SplitStep::Digits], &[SplitStep::Digits, SplitStep::Gpt2]];
        for steps in all {
            prop_assert!(tiles(&split(steps, &text), &text), "{:?} on {:?}", steps, text);
        }
    }

    #[test]
    fn digits_stand_alone_and_nothing_else_is_cut(text in text()) {
        let pieces = split(&[SplitStep::Digits], &text);
        for pair in pieces.windows(2) {
            let ends_in_digit = text[pair[0].clone()].chars().all(is_digit);
            let starts_with_digit = text[pair[1].clone()].chars().all(is_digit);
            prop_assert!(ends_in_digit || starts_with_digit);
        }
        for piece in &pieces {
            let piece = &text[piece.clone()];
            prop_assert!(piece.chars().count() == 1 || !piece.chars().any(is_digit));
        }
    }

    #[test]
    fn steps_in_sequence_cut_each_piece_of_the_step_before(text in text()) {
        let both = split(&[SplitStep::Digits, SplitStep::Gpt2], &text);
        let mut by_hand = Vec::new();
        for piece in split(&[SplitStep::Digits], &text) {
            let offset = piece.start;
            by_hand.extend(
                SplitStep::Gpt2.pieces(&text[piece]).into_iter().map(|inner| inner.start + offset..inner.end + offset),
            );
        }
        prop_assert_eq!(both, by_hand);
    }
}
