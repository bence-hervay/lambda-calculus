//! Special tokens: found from the left, the longest at each place.

use proptest::prelude::*;

use crate::components::text::split::{Piece, SpecialTokens, SpecialTokensError};
use crate::components::text::token::TokenId;

fn special(tokens: &[(&str, u32)]) -> SpecialTokens {
    SpecialTokens::new(
        tokens
            .iter()
            .map(|&(text, token)| (text.as_bytes().to_vec(), TokenId::new(token)))
            .collect(),
    )
    .expect("the special tokens are well formed")
}

#[test]
fn the_longest_special_token_at_the_first_place_is_taken() {
    let tokens = special(&[("<|", 1), ("<|end|>", 2), ("end", 3)]);
    assert_eq!(
        tokens.split("a<|end|>b<|c end"),
        [
            Piece::Text(0..1),
            Piece::Special(TokenId::new(2)),
            Piece::Text(8..9),
            Piece::Special(TokenId::new(1)),
            Piece::Text(11..13),
            Piece::Special(TokenId::new(3)),
        ]
    );
    // The first place wins over a longer token that starts later.
    let tokens = special(&[("ab", 1), ("bcd", 2)]);
    assert_eq!(tokens.split("abcd"), [Piece::Special(TokenId::new(1)), Piece::Text(2..4)]);
}

#[test]
fn text_without_special_tokens_is_one_piece_and_no_text_is_none() {
    let tokens = special(&[("<s>", 1)]);
    assert_eq!(tokens.split("plain text"), [Piece::Text(0..10)]);
    assert_eq!(tokens.split(""), []);
    assert_eq!(SpecialTokens::default().split("<s>"), [Piece::Text(0..3)]);
    assert!(SpecialTokens::default().is_empty() && !tokens.is_empty());
    assert_eq!(
        tokens.split("<s><s>"),
        [Piece::Special(TokenId::new(1)), Piece::Special(TokenId::new(1))]
    );
}

#[test]
fn special_tokens_are_listed_longest_first() {
    let tokens = special(&[("<a>", 1), ("<abc>", 2), ("<>", 3)]);
    let listed: Vec<(&str, TokenId)> = tokens.tokens().collect();
    assert_eq!(
        listed,
        [("<abc>", TokenId::new(2)), ("<a>", TokenId::new(1)), ("<>", TokenId::new(3))]
    );
}

#[test]
fn special_tokens_without_text_with_bytes_that_are_no_text_or_twice_are_refused() {
    let new = |tokens: Vec<(&[u8], u32)>| {
        SpecialTokens::new(
            tokens
                .into_iter()
                .map(|(bytes, token)| (bytes.to_vec(), TokenId::new(token)))
                .collect(),
        )
    };
    let empty = new(vec![(b"<s>", 1), (b"", 2)]);
    assert_eq!(empty, Err(SpecialTokensError::Empty { token: TokenId::new(2) }));
    assert_eq!(empty.unwrap_err().to_string(), "special token 2 has no text");
    let not_utf8 = new(vec![(b"<\xff>", 4)]);
    assert_eq!(not_utf8, Err(SpecialTokensError::NotUtf8 { token: TokenId::new(4) }));
    assert_eq!(not_utf8.unwrap_err().to_string(), "the bytes of special token 4 are not UTF-8");
    let repeated = new(vec![(b"<s>", 1), (b"</s>", 2), (b"<s>", 3)]);
    let expected = SpecialTokensError::Repeated { token: TokenId::new(3), first: TokenId::new(1) };
    assert_eq!(repeated, Err(expected));
    assert_eq!(
        repeated.unwrap_err().to_string(),
        "special token 3 stands for the same text as special token 1"
    );
}

const SPECIALS: &[(&str, u32)] = &[("<|", 1), ("<|a|>", 2), ("a|>", 3), ("<|ab", 4), ("é", 5)];

/// The length of the longest of [`SPECIALS`] that starts at byte `position`
/// of `text`, if any does.
fn longest_at(text: &str, position: usize) -> Option<usize> {
    SPECIALS
        .iter()
        .filter(|(special, _)| text.as_bytes()[position..].starts_with(special.as_bytes()))
        .map(|(special, _)| special.len())
        .max()
}

proptest! {
    #[test]
    fn special_tokens_are_found_leftmost_and_longest(
        characters in proptest::collection::vec(proptest::sample::select(&['<', '|', '>', 'a', 'b', 'é'][..]), 0..14),
    ) {
        let text: String = characters.into_iter().collect();
        let tokens = special(SPECIALS);
        let mut rebuilt = String::new();
        let mut position = 0;
        for piece in tokens.split(&text) {
            match piece {
                Piece::Special(token) => {
                    let longest = longest_at(&text, position);
                    let (special, _) = SPECIALS.iter().find(|(_, id)| TokenId::new(*id) == token).unwrap();
                    prop_assert_eq!(Some(special.len()), longest);
                    rebuilt.push_str(special);
                    position += special.len();
                }
                Piece::Text(range) => {
                    prop_assert_eq!(range.start, position);
                    prop_assert!(!range.is_empty());
                    for inside in range.clone() {
                        prop_assert_eq!(longest_at(&text, inside), None, "a special token at {}", inside);
                    }
                    rebuilt.push_str(&text[range.clone()]);
                    position = range.end;
                }
            }
        }
        prop_assert_eq!(rebuilt, text);
    }
}
