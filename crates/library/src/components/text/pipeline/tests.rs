//! The tests of the pipeline: how it is made, what it refuses, and that
//! it puts the split and the vocabulary together.

use proptest::prelude::*;

use super::{Pipeline, PipelineError, PipelineParts};
use crate::components::text::split::{SpecialTokensError, SplitStep, split};
use crate::components::text::token::{
    Entry, Pairs, Rank, Shortcut, Start, TokenId, VocabularyError, specification,
};

fn id(number: u32) -> TokenId {
    TokenId::new(number)
}

/// The 256 bytes; " t" (256), " th" (257), " the" (258), "in" (259); and
/// the special tokens "<|end|>" (260) and "<|e" (261).
fn parts() -> PipelineParts {
    let mut tokens: Vec<Vec<u8>> = (0..=u8::MAX).map(|byte| vec![byte]).collect();
    for text in [&b" t"[..], b" th", b" the", b"in", b"<|end|>", b"<|e"] {
        tokens.push(text.to_vec());
    }
    PipelineParts {
        tokens,
        merges: vec![
            (id(u32::from(b' ')), id(u32::from(b't'))),
            (id(256), id(u32::from(b'h'))),
            (id(u32::from(b'i')), id(u32::from(b'n'))),
            (id(257), id(u32::from(b'e'))),
        ],
        split: vec![SplitStep::Digits, SplitStep::Gpt2],
        special: vec![id(260), id(261)],
        shortcut: Shortcut::Never,
    }
}

#[test]
fn texts_take_the_positions_of_the_merges_that_make_them_as_ranks() {
    let pipeline = Pipeline::new(parts()).expect("a tokenizer");
    let vocabulary = pipeline.vocabulary();
    assert_eq!(vocabulary.pairs_from(), Pairs::Listed);
    let ranks: Vec<Option<Rank>> = (256..=259).map(|number| vocabulary.rank(id(number))).collect();
    assert_eq!(
        ranks,
        [Some(Rank::new(0)), Some(Rank::new(1)), Some(Rank::new(3)), Some(Rank::new(2))]
    );
    assert_eq!(vocabulary.rank(id(u32::from(b'x'))), Some(Rank::new(4)));
    assert_eq!(vocabulary.entry(id(260)), Some(&Entry::Special(b"<|end|>".to_vec())));
    assert_eq!(pipeline.split(), [SplitStep::Digits, SplitStep::Gpt2]);
    assert_eq!(pipeline.special().tokens().count(), 2);
}

#[test]
fn special_tokens_come_out_whole_and_the_pieces_between_them_are_encoded_alone() {
    let pipeline = Pipeline::new(parts()).expect("a tokenizer");
    let byte = |byte: u8| id(u32::from(byte));
    // "in the" twice: the second "in" follows a special token, and " the"
    // does not merge across the special token before " t".
    assert_eq!(
        pipeline.encode("in the<|end|>in<|e the 42"),
        [id(259), id(258), id(260), id(259), id(261), id(258), byte(b' '), byte(b'4'), byte(b'2'),]
    );
    assert_eq!(pipeline.encode(""), []);
    // A digit is cut off before the pattern sees it: " 4" is no piece.
    assert_eq!(pipeline.encode(" 4"), [byte(b' '), byte(b'4')]);
}

#[test]
fn decoding_writes_the_bytes_of_every_token_and_refuses_unknown_ones() {
    let pipeline = Pipeline::new(parts()).expect("a tokenizer");
    assert_eq!(pipeline.decode(&[id(258), id(261), id(u32::from(b'!'))]), Ok(b" the<|e!".to_vec()));
    let error = pipeline.decode(&[id(258), id(999)]).unwrap_err();
    assert_eq!(
        error.to_string(),
        "token 999 at position 1 is not one of the 262 tokens of the vocabulary"
    );
}

#[test]
fn a_special_token_must_be_a_token_with_a_text() {
    let mut out_of_range = parts();
    out_of_range.special.push(id(262));
    let error = Pipeline::new(out_of_range).unwrap_err();
    assert_eq!(error, PipelineError::SpecialOutOfRange { token: id(262), count: 262 });
    assert_eq!(
        error.to_string(),
        "special token 262 is not one of the 262 tokens of the vocabulary"
    );

    let mut empty = parts();
    empty.tokens[261].clear();
    let error = Pipeline::new(empty).unwrap_err();
    assert_eq!(error, PipelineError::Special(SpecialTokensError::Empty { token: id(261) }));
    assert_eq!(error.to_string(), "special token 261 has no text");
}

#[test]
fn tokens_and_merges_that_make_no_vocabulary_are_refused() {
    let mut twice = parts();
    twice.merges.push((id(u32::from(b'i')), id(u32::from(b'n'))));
    let error = Pipeline::new(twice).unwrap_err();
    let expected = VocabularyError::MadeTwice { merge: 4, token: id(259), first: 2 };
    assert_eq!(error, PipelineError::Vocabulary(expected));
    assert_eq!(error.to_string(), "merge 4 makes token 259, which merge 2 makes");

    let mut special_merged = parts();
    special_merged.merges.push((id(260), id(u32::from(b'x'))));
    let error = Pipeline::new(special_merged).unwrap_err();
    assert_eq!(
        error,
        PipelineError::Vocabulary(VocabularyError::MergeOfNoText { merge: 4, token: id(260) })
    );

    let mut repeated = parts();
    repeated.tokens[259] = b"a".to_vec();
    let error = Pipeline::new(repeated).unwrap_err();
    let expected = VocabularyError::RepeatedText { token: id(259), first: id(u32::from(b'a')) };
    assert_eq!(error, PipelineError::Vocabulary(expected));
}

#[test]
fn a_byte_that_is_no_token_is_left_out_and_its_neighbours_merge() {
    // The byte 0x04, one that `SmolLM2` has no token for, and the byte `q`
    // have no tokens: their places hold texts that no merge makes.
    let mut parts = parts();
    parts.tokens[0x04] = b"\x04\x04".to_vec();
    parts.tokens[usize::from(b'q')] = b"qq".to_vec();
    let pipeline = Pipeline::new(parts).expect("a tokenizer");
    assert_eq!(pipeline.vocabulary().start(), Start::KnownBytes);
    // "iqn" is one piece, which merges into "in" with the `q` left out.
    let text = "iqn q\u{4}";
    assert_eq!(pipeline.encode(text), [id(259), id(u32::from(b' '))]);
    assert_eq!(pipeline.decode(&pipeline.encode(text)), Ok(b"in ".to_vec()));
    assert_eq!(pipeline.encode("\u{4}"), []);
    assert_eq!(pipeline.encode("qq\u{4}\u{4}"), []);
}

#[test]
fn the_shortcut_takes_a_piece_that_is_a_token_as_it_is() {
    let mut parts = parts();
    parts.tokens.push(b" then".to_vec());
    let shortcut = PipelineParts { shortcut: Shortcut::WholePiece, ..parts.clone() };
    let never = Pipeline::new(parts).expect("a tokenizer");
    let shortcut = Pipeline::new(shortcut).expect("a tokenizer");
    let byte = |byte: u8| id(u32::from(byte));
    assert_eq!(never.encode(" then"), [id(258), byte(b'n')]);
    assert_eq!(shortcut.encode(" then"), [id(262)]);
}

proptest! {
    #[test]
    fn encoding_is_the_split_encoded_piece_by_piece_and_decodes_back(
        characters in proptest::collection::vec(
            proptest::sample::select(&['t', 'h', 'e', 'i', 'n', ' ', '<', '|', '>', 'd', '4', 'é', '\n'][..]),
            0..24,
        ),
    ) {
        let text: String = characters.into_iter().collect();
        let pipeline = Pipeline::new(parts()).expect("a tokenizer");
        let tokens = pipeline.encode(&text);
        prop_assert_eq!(pipeline.decode(&tokens).unwrap(), text.as_bytes());
        if !text.contains("<|e") {
            let by_pieces: Vec<TokenId> = split(pipeline.split(), &text)
                .into_iter()
                .flat_map(|piece| specification::encode(pipeline.vocabulary(), text[piece].as_bytes()))
                .collect();
            prop_assert_eq!(tokens, by_pieces);
        }
    }
}
