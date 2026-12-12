//! The tokenizer on a small vocabulary whose every merge is chosen.

use super::*;

/// The specials, the byte tokens of a vocabulary of `bytes` bytes, then
/// `pieces`.
fn vocabulary(bytes: u32, pieces: &[(&str, f32)]) -> Vocabulary {
    let piece = |text: &[u8], score: f32| Piece { bytes: text.to_vec(), score };
    let mut all = vec![piece(b"<unk>", 0.0), piece(b"\n<s>\n", 0.0), piece(b"\n</s>\n", 0.0)];
    all.extend((0..bytes).map(|byte| piece(format!("<0x{byte:02X}>").as_bytes(), 0.0)));
    all.extend(pieces.iter().map(|&(text, score)| piece(text.as_bytes(), score)));
    Vocabulary::new(all, 16).expect("short pieces")
}

/// Every byte, then a space, letters and merges of them.
fn stories() -> Vocabulary {
    vocabulary(
        256,
        &[
            (" ", -1.0),
            ("a", -2.0),
            ("b", -3.0),
            ("c", -4.0),
            ("ab", -5.0),
            ("bc", -1.5),
            (" a", -6.0),
            (" ab", -0.5),
            ("é", -7.0),
        ],
    )
}

/// The token of `text` in `vocabulary`.
fn token(vocabulary: &Vocabulary, text: &str) -> Token {
    vocabulary.token(text.as_bytes()).expect("a piece of the vocabulary")
}

#[test]
fn the_empty_text_is_only_its_specials() {
    let vocabulary = stories();
    assert_eq!(encode(&vocabulary, "", EncodeOptions::default()), Ok(vec![]));
    assert_eq!(encode(&vocabulary, "", EncodeOptions::PROMPT), Ok(vec![BEGINNING]));
    let both = EncodeOptions { beginning: true, end: true };
    assert_eq!(encode(&vocabulary, "", both), Ok(vec![BEGINNING, END]));
}

#[test]
fn the_best_scoring_merge_is_taken_first() {
    let vocabulary = stories();
    // " abc": " a" (−6), "ab" (−5) and "bc" (−1.5) are possible at first;
    // "bc" wins, leaving " ", "a", "bc", of which only " a" merges.
    let tokens = encode(&vocabulary, "abc", EncodeOptions::PROMPT).expect("spellable");
    assert_eq!(tokens, [BEGINNING, token(&vocabulary, " a"), token(&vocabulary, "bc")]);
    // " ab": "ab" (−5) beats " a" (−6), then " " and "ab" make " ab".
    let tokens = encode(&vocabulary, "ab", EncodeOptions::default()).expect("spellable");
    assert_eq!(tokens, [token(&vocabulary, " ab")]);
}

#[test]
fn of_equal_merges_the_leftmost_is_taken() {
    let vocabulary = vocabulary(0, &[(" ", 0.0), ("a", 0.0), ("aa", -1.0)]);
    let aa = token(&vocabulary, "aa");
    let a = token(&vocabulary, "a");
    let tokens = encode(&vocabulary, "aaa", EncodeOptions::default()).expect("spellable");
    assert_eq!(tokens, [token(&vocabulary, " "), aa, a]);
}

#[test]
fn a_merge_scoring_at_or_below_the_floor_is_never_taken() {
    let vocabulary = vocabulary(0, &[(" ", 0.0), ("a", 0.0), (" a", -1e10)]);
    let tokens = encode(&vocabulary, "a", EncodeOptions::default()).expect("spellable");
    assert_eq!(tokens, [token(&vocabulary, " "), token(&vocabulary, "a")]);
}

#[test]
fn a_character_without_a_piece_falls_back_to_its_bytes() {
    let vocabulary = stories();
    let tokens = encode(&vocabulary, "aé€", EncodeOptions::default()).expect("spellable");
    let bytes = "€".as_bytes().iter().map(|&byte| Token(FIRST_BYTE.0 + u32::from(byte)));
    let mut expected = vec![token(&vocabulary, " a"), token(&vocabulary, "é")];
    expected.extend(bytes);
    assert_eq!(tokens, expected);
}

#[test]
fn a_text_the_vocabulary_cannot_spell_is_refused_with_where() {
    let without_space = vocabulary(256, &[("a", 0.0)]);
    assert_eq!(encode(&without_space, "a", EncodeOptions::default()), Err(EncodeError::NoSpace));
    let few_bytes = vocabulary(100, &[(" ", 0.0), ("a", 0.0)]);
    assert_eq!(
        encode(&few_bytes, "aa\u{7f}", EncodeOptions::default()),
        Err(EncodeError::NoByteToken { byte: 0x7f, offset: 2, vocabulary: 105 })
    );
}

#[test]
fn decoding_drops_the_space_after_the_beginning_and_reads_byte_tokens() {
    let vocabulary = stories();
    let space_a = token(&vocabulary, " a");
    let mut output = Vec::new();
    decode(&vocabulary, BEGINNING, space_a, &mut output).expect("in range");
    decode(&vocabulary, space_a, space_a, &mut output).expect("in range");
    decode(&vocabulary, space_a, Token(FIRST_BYTE.0 + 0x41), &mut output).expect("in range");
    assert_eq!(output, b"a aA");
    assert_eq!(
        decode(&vocabulary, BEGINNING, Token(10_000), &mut output),
        Err(TokenOutOfRange { token: Token(10_000), vocabulary: vocabulary.len() })
    );
}

#[test]
fn only_a_piece_of_exactly_two_hexadecimal_digits_is_a_byte() {
    let vocabulary = vocabulary(0, &[("<0x4>", 0.0), ("<0x4g>", 0.0), ("<0x4a>", 0.0)]);
    let decoded = decode_all(&vocabulary, None, &[Token(3), Token(4), Token(5)]).expect("in range");
    assert_eq!(decoded, b"<0x4><0x4g>J");
}

#[test]
fn encoding_then_decoding_gives_the_text_back() {
    let vocabulary = stories();
    for text in ["abc", "a b  c", "€uro é", "cab\n\tba"] {
        let tokens = encode(&vocabulary, text, EncodeOptions::PROMPT).expect("spellable");
        let decoded = decode_all(&vocabulary, None, &tokens[1..]).expect("in range");
        // The dummy prefix is the one space decoding keeps.
        assert_eq!(decoded, format!(" {text}").as_bytes(), "{text}");
        let after_beginning = decode_all(&vocabulary, Some(BEGINNING), &tokens[1..]).expect("ok");
        assert_eq!(after_beginning, text.as_bytes(), "{text}");
    }
}

#[test]
fn of_two_tokens_with_one_piece_the_first_is_found() {
    let vocabulary = vocabulary(0, &[("a", 0.0), ("a", 1.0)]);
    assert!(vocabulary.has_duplicates());
    assert_eq!(vocabulary.token(b"a"), Some(Token(3)));
    assert!(!stories().has_duplicates());
}
