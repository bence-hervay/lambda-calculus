//! llama2.c's pieces as the library's vocabulary: what llama2.c does around
//! encoding and decoding, and every file it would read otherwise refused.

use lambda_library::components::text::token::specification::DecodeError;

use super::super::*;
use crate::model::TokenId;

/// llama2.c's pieces: its three specials, the 256 bytes, then `texts`
/// from token 259 on.
fn pieces(texts: &[(&str, f32)]) -> Pieces {
    let piece = |bytes: &[u8], score| Piece { bytes: bytes.to_vec(), score };
    let mut all = vec![piece(b"<unk>", 0.0), piece(b"\n<s>\n", 0.0), piece(b"\n</s>\n", 0.0)];
    all.extend((0..=u8::MAX).map(|byte| piece(format!("<0x{byte:02X}>").as_bytes(), 0.0)));
    all.extend(texts.iter().map(|&(text, score)| piece(text.as_bytes(), score)));
    Pieces::new(all, 8).expect("pieces of one to eight bytes")
}

/// Token 259 is a space, then `a`, `b`, ` a`, `ab` and ` ab`.
const TEXTS: [(&str, f32); 6] =
    [(" ", -1.0), ("a", -2.0), ("b", -3.0), (" a", -0.5), ("ab", -0.7), (" ab", -0.6)];

fn token(number: u32) -> TokenId {
    TokenId::new(number)
}

#[test]
fn a_text_is_encoded_after_a_space_and_the_beginning_token() {
    let vocabulary = vocabulary(&pieces(&TEXTS)).expect("a vocabulary llama2.c reads alike");
    // " a" scores above "ab", so " ab" is made from " a" and "b".
    assert_eq!(encode(&vocabulary, b"ab", EncodeOptions::PROMPT), [BEGINNING, token(264)]);
    assert_eq!(
        encode(&vocabulary, b"ab", EncodeOptions { beginning: true, end: true }),
        [BEGINNING, token(264), END]
    );
    assert_eq!(encode(&vocabulary, b"ab", EncodeOptions::default()), [token(264)]);
    assert_eq!(
        encode(&vocabulary, b"ba", EncodeOptions::default()),
        [token(259), token(261), token(260)]
    );
    // An empty text has no space in front.
    assert_eq!(encode(&vocabulary, b"", EncodeOptions::PROMPT), [BEGINNING]);
    // A character that is no text falls back to its bytes, 3 + b.
    assert_eq!(
        encode(&vocabulary, "é".as_bytes(), EncodeOptions::default()),
        [token(259), token(3 + 0xC3), token(3 + 0xA9)]
    );
}

#[test]
fn the_token_after_the_beginning_loses_its_space() {
    let vocabulary = vocabulary(&pieces(&TEXTS)).expect("a vocabulary llama2.c reads alike");
    let decoded = |previous, next| {
        let mut output = Vec::new();
        decode(&vocabulary, previous, next, &mut output).map(|()| output)
    };
    assert_eq!(decoded(BEGINNING, token(264)), Ok(b"ab".to_vec()));
    assert_eq!(decoded(token(259), token(264)), Ok(b" ab".to_vec()));
    // A byte keeps its space, and a special token has none to lose.
    assert_eq!(decoded(BEGINNING, token(3 + 0x20)), Ok(b" ".to_vec()));
    assert_eq!(decoded(BEGINNING, END), Ok(b"\n</s>\n".to_vec()));
    assert_eq!(
        decode_all(&vocabulary, Some(BEGINNING), &[token(264), token(262), token(3 + 0x41)]),
        Ok(b"ab aA".to_vec())
    );
    assert_eq!(decode_all(&vocabulary, None, &[token(264)]), Ok(b" ab".to_vec()));
    assert_eq!(
        decode_all(&vocabulary, None, &[token(264), token(265)]),
        Err(DecodeError { position: 1, token: token(265), count: 265 })
    );
    assert_eq!(
        decoded(token(1), token(999)),
        Err(DecodeError { position: 0, token: token(999), count: 265 })
    );
}

#[test]
fn bytes_out_of_their_places_are_refused() {
    let mut swapped = pieces(&TEXTS).pieces().to_vec();
    swapped.swap(3, 4);
    let swapped = Pieces::new(swapped, 8).expect("the same pieces");
    assert_eq!(
        vocabulary(&swapped),
        Err(ConversionError::ByteOutOfPlace { byte: 0, token: token(3) })
    );
    let short = Pieces::new(pieces(&[]).pieces()[..100].to_vec(), 8).expect("fewer pieces");
    assert_eq!(
        vocabulary(&short),
        Err(ConversionError::ByteOutOfPlace { byte: 97, token: token(100) })
    );
}

#[test]
fn a_piece_that_llama2c_could_find_twice_is_refused() {
    assert_eq!(
        vocabulary(&pieces(&[(" ", 0.0), ("a", 0.0), ("a", -1.0)])),
        Err(ConversionError::RepeatedPiece { token: token(261), first: token(260) })
    );
    assert_eq!(
        vocabulary(&pieces(&[(" ", 0.0), ("<unk>", 0.0)])),
        Err(ConversionError::RepeatedPiece { token: token(260), first: token(0) })
    );
}

#[test]
fn a_vocabulary_without_a_space_is_refused() {
    assert_eq!(vocabulary(&pieces(&[("a", 0.0)])), Err(ConversionError::NoSpace));
}

#[test]
fn texts_that_make_a_byte_or_special_piece_are_refused() {
    assert_eq!(
        vocabulary(&pieces(&[(" ", 0.0), ("<un", 0.0), ("k>", 0.0)])),
        Err(ConversionError::MergesIntoNonText {
            token: token(0),
            left: token(260),
            right: token(261)
        })
    );
    assert_eq!(
        vocabulary(&pieces(&[(" ", 0.0), ("<", 0.0), ("0x41>", 0.0)])),
        Err(ConversionError::MergesIntoNonText {
            token: token(3 + 0x41),
            left: token(260),
            right: token(261)
        })
    );
}

#[test]
fn a_text_that_decodes_as_a_byte_is_refused() {
    for text in ["<0x", "<0xZZ>", " <0x4"] {
        assert_eq!(
            vocabulary(&pieces(&[(" ", 0.0), (text, 0.0)])),
            Err(ConversionError::ReadAsByte { token: token(260) }),
            "{text:?}"
        );
    }
}

#[test]
fn a_merge_llama2c_never_makes_is_refused() {
    let lowest = LOWEST_MERGE_SCORE;
    assert_eq!(
        vocabulary(&pieces(&[(" ", -1.0), ("a", -2.0), (" a", lowest)])),
        Err(ConversionError::UnmergeableScore { token: token(261), score: lowest })
    );
    // A text that no two texts make may score as low as it likes.
    assert!(vocabulary(&pieces(&[(" ", -1e11), ("a", -2.0)])).is_ok());
}
