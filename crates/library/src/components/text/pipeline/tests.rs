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
        begin: None,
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
fn a_token_of_the_beginning_comes_before_every_text_and_must_be_a_token() {
    let begun =
        Pipeline::new(PipelineParts { begin: Some(id(261)), ..parts() }).expect("a tokenizer");
    assert_eq!(begun.begin(), Some(id(261)));
    assert_eq!(begun.encode(""), [id(261)]);
    assert_eq!(begun.encode("in<|end|>"), [id(261), id(259), id(260)]);
    assert_eq!(begun.decode(&begun.encode("in")), Ok(b"<|ein".to_vec()));
    assert_eq!(Pipeline::new(parts()).expect("a tokenizer").begin(), None);

    let error = Pipeline::new(PipelineParts { begin: Some(id(262)), ..parts() }).unwrap_err();
    assert_eq!(error, PipelineError::BeginOutOfRange { token: id(262), count: 262 });
    assert_eq!(
        error.to_string(),
        "the token of the beginning 262 is not one of the 262 tokens of the vocabulary"
    );
}

#[test]
fn tokens_and_merges_that_make_no_vocabulary_are_refused() {
    let mut twice = parts();
    twice.merges.push((id(u32::from(b'i')), id(u32::from(b'n'))));
    let error = Pipeline::new(twice).unwrap_err();
    let expected = VocabularyError::RepeatedMerge { merge: 4, first: 2 };
    assert_eq!(error, PipelineError::Vocabulary(expected));
    assert_eq!(error.to_string(), "merge 4 names the two tokens of merge 2 again");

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

mod staged {
    use lambda_reduce::Fuel;
    use lambda_term::NodeLimit;

    use super::{id, parts};
    use crate::StandardLibrary;
    use crate::components::text::pipeline::{Pipeline, PipelineParts};
    use crate::components::text::token::TooManyNodes;
    use crate::cost::DEFAULT_NODE_LIMIT;
    use crate::evaluation::{ComponentIdentity, HeldName, Native, Stage, Staged};

    /// Enough for every text here.
    const FUEL: Fuel = Fuel::steps(5_000_000);

    const TEXTS: [&str; 5] =
        ["in the end<|end|>", "", " the 2025 thin<|e", "<|end|><|end|>", "it's  in\n the"];

    #[test]
    fn a_staged_run_encodes_and_decodes_as_the_pipeline_does() {
        let pipeline = Pipeline::new(parts()).expect("a tokenizer");
        for stage in [Stage::Compare, Stage::Reduce, Stage::Native, Stage::Descend] {
            let StandardLibrary { mut library, .. } = StandardLibrary::new();
            let name = HeldName::new("the vocabulary");
            let held =
                pipeline.hold_vocabulary(name, library.store_mut(), DEFAULT_NODE_LIMIT).unwrap();
            let policy = move |_: &ComponentIdentity| stage;
            let mut staged = Staged::new(&mut library, policy, FUEL);
            for text in TEXTS {
                let tokens = pipeline.encode(text);
                let encoded = pipeline.encode_with(&mut staged, &held, text);
                assert_eq!(encoded, Ok(tokens.clone()), "{text:?} by {stage:?}");
                let decoded = pipeline.decode_with(&mut staged, &held, &tokens);
                assert_eq!(decoded, Ok(text.as_bytes().to_vec()), "{text:?} by {stage:?}");
            }
            // A number that is no token decodes to nothing, as the term does.
            let decoded = pipeline.decode_with(&mut staged, &held, &[id(105), id(9_999), id(110)]);
            assert_eq!(decoded, Ok(b"in".to_vec()), "by {stage:?}");
        }
    }

    #[test]
    fn a_staged_run_puts_the_token_of_the_beginning_first() {
        let begun = PipelineParts { begin: Some(id(261)), ..parts() };
        let pipeline = Pipeline::new(begun).expect("a tokenizer");
        let StandardLibrary { mut library, .. } = StandardLibrary::new();
        let name = HeldName::new("the vocabulary");
        let held = pipeline.hold_vocabulary(name, library.store_mut(), DEFAULT_NODE_LIMIT).unwrap();
        let mut staged = Staged::new(&mut library, |_: &ComponentIdentity| Stage::Compare, FUEL);
        for text in TEXTS {
            let tokens = pipeline.encode(text);
            assert_eq!(tokens.first(), Some(&id(261)), "{text:?}");
            assert_eq!(pipeline.encode_with(&mut staged, &held, text), Ok(tokens), "{text:?}");
        }
    }

    #[test]
    fn the_native_evaluator_encodes_as_the_pipeline_does() {
        let pipeline = Pipeline::new(parts()).expect("a tokenizer");
        let StandardLibrary { mut library, .. } = StandardLibrary::new();
        let name = HeldName::new("the vocabulary");
        let held = pipeline.hold_vocabulary(name, library.store_mut(), DEFAULT_NODE_LIMIT).unwrap();
        for text in TEXTS {
            assert_eq!(pipeline.encode_with(&mut Native, &held, text), Ok(pipeline.encode(text)));
        }
    }

    #[test]
    fn a_vocabulary_over_its_limit_is_not_held() {
        let pipeline = Pipeline::new(parts()).expect("a tokenizer");
        let StandardLibrary { mut library, .. } = StandardLibrary::new();
        let nodes = pipeline.vocabulary().term_nodes();
        let before = library.store().len();
        let limit = NodeLimit::nodes(nodes as u64 - 1);
        let refused =
            pipeline.hold_vocabulary(HeldName::new("too large"), library.store_mut(), limit);
        assert_eq!(refused.err(), Some(TooManyNodes { nodes, limit }));
        assert_eq!(library.store().len(), before);
    }

    #[test]
    #[should_panic(expected = "the vocabulary held as `another` is not the pipeline's")]
    fn a_vocabulary_held_for_another_pipeline_is_a_mistake() {
        let pipeline = Pipeline::new(parts()).expect("a tokenizer");
        let other = Pipeline::new(parts()).expect("a tokenizer");
        let StandardLibrary { mut library, .. } = StandardLibrary::new();
        let held = other.hold_vocabulary(
            HeldName::new("another"),
            library.store_mut(),
            DEFAULT_NODE_LIMIT,
        );
        let _ = pipeline.encode_with(&mut Native, &held.unwrap(), "in");
    }
}

mod term {
    use std::rc::Rc;

    use lambda_reduce::Fuel;
    use lambda_term::{NodeLimit, TermStore};

    use super::super::checks::{TEXTS, parts};
    use super::super::laws::{PROSE, prose};
    use crate::StandardLibrary;
    use crate::components::text::pipeline::{
        Decode, Encode, Pipeline, PipelineParts, hold, pipeline_term,
    };
    use crate::components::text::split::SplitStep;
    use crate::components::text::token::{Shortcut, TokenId, TooManyNodes};
    use crate::cost::DEFAULT_NODE_LIMIT;
    use crate::evaluation::{ComponentIdentity, Evaluator, HeldName, Stage, Staged, native};

    /// Enough for every text here.
    const FUEL: Fuel = Fuel::steps(50_000_000);

    fn smollm2_like() -> Rc<Pipeline> {
        let both = vec![SplitStep::Digits, SplitStep::Gpt2];
        Rc::new(Pipeline::new(parts(both, Shortcut::Never)).expect("a tokenizer"))
    }

    #[test]
    fn the_count_of_nodes_bounds_the_nodes_the_term_adds() {
        for pipeline in [smollm2_like(), Rc::new(prose())] {
            let mut store = TermStore::new();
            let nodes = pipeline.term_nodes();
            pipeline_term(&pipeline, &mut store, NodeLimit::nodes(nodes as u64)).unwrap();
            assert!(store.len() <= nodes, "{} nodes added, {nodes} counted", store.len());
            assert!(store.len() * 3 > nodes * 2, "{} nodes added, {nodes} counted", store.len());
        }
    }

    #[test]
    fn a_tokenizer_whose_term_passes_the_limit_makes_nothing() {
        let pipeline = smollm2_like();
        let nodes = pipeline.term_nodes();
        let mut store = TermStore::new();
        let limit = NodeLimit::nodes(nodes as u64 - 1);
        assert_eq!(
            pipeline_term(&pipeline, &mut store, limit).err(),
            Some(TooManyNodes { nodes, limit })
        );
        assert!(store.is_empty());
        let held = hold(HeldName::new("too large"), pipeline, &mut store, limit);
        assert_eq!(held.err(), Some(TooManyNodes { nodes, limit }));
        assert!(store.is_empty());
    }

    #[test]
    fn the_whole_tokenizer_is_one_component_at_every_stage() {
        let pipeline = smollm2_like();
        for stage in [Stage::Compare, Stage::Reduce, Stage::Native, Stage::Descend] {
            let StandardLibrary { mut library, .. } = StandardLibrary::new();
            let name = HeldName::new("the tokenizer");
            let held =
                hold(name, Rc::clone(&pipeline), library.store_mut(), DEFAULT_NODE_LIMIT).unwrap();
            let policy = move |_: &ComponentIdentity| stage;
            let mut staged = Staged::new(&mut library, policy, FUEL);
            for text in TEXTS.into_iter().chain([PROSE]) {
                let tokens = pipeline.encode(text);
                let encoded = staged.apply::<Encode>((&held, &text.to_owned()));
                assert_eq!(encoded, Ok(tokens.clone()), "{text:?} by {stage:?}");
                let decoded = staged.apply::<Decode>((&held, &tokens));
                assert_eq!(decoded, Ok(text.as_bytes().to_vec()), "{text:?} by {stage:?}");
            }
            let numbers = vec![TokenId::new(105), TokenId::new(9_999), TokenId::new(110)];
            assert_eq!(staged.apply::<Decode>((&held, &numbers)), Ok(b"in".to_vec()), "{stage:?}");
        }
    }

    #[test]
    fn the_term_puts_the_token_of_the_beginning_first() {
        let both = vec![SplitStep::Digits, SplitStep::Gpt2];
        let begun =
            PipelineParts { begin: Some(TokenId::new(261)), ..parts(both, Shortcut::Never) };
        let pipeline = Rc::new(Pipeline::new(begun).expect("a tokenizer"));
        let StandardLibrary { mut library, .. } = StandardLibrary::new();
        let name = HeldName::new("begun");
        let held =
            hold(name, Rc::clone(&pipeline), library.store_mut(), DEFAULT_NODE_LIMIT).unwrap();
        // Compared: the term is reduced and must give the native tokens.
        let mut staged = Staged::new(&mut library, |_: &ComponentIdentity| Stage::Compare, FUEL);
        for text in ["", "in the end<|end|>"] {
            let tokens = pipeline.encode(text);
            assert_eq!(tokens.first(), Some(&TokenId::new(261)), "{text:?}");
            assert_eq!(staged.apply::<Encode>((&held, &text.to_owned())), Ok(tokens), "{text:?}");
        }
    }

    /// A tokenizer whose listed merges make one text twice and come before
    /// the merges of their parts, taking the shortcut if `shortcut` says
    /// so: the 256 bytes, then "ba" (256), "bab", "ab", "abc", "bc", "cd",
    /// "aa", "aaa", "aba", "cab" and "dc" (266), cut by Llama 3's pattern.
    fn listed_twice(shortcut: Shortcut) -> Rc<Pipeline> {
        let texts: [&[u8]; 11] =
            [b"ba", b"bab", b"ab", b"abc", b"bc", b"cd", b"aa", b"aaa", b"aba", b"cab", b"dc"];
        let mut tokens: Vec<Vec<u8>> = (0..=u8::MAX).map(|byte| vec![byte]).collect();
        tokens.extend(texts.iter().map(|text| text.to_vec()));
        let token = |text: &[u8]| {
            let index = tokens.iter().position(|bytes| bytes == text).expect("a token");
            TokenId::from_index(index).expect("a small vocabulary")
        };
        let merges: [(&[u8], &[u8]); 12] = [
            (b"b", b"ab"),
            (b"b", b"a"),
            (b"ba", b"b"),
            (b"a", b"bc"),
            (b"c", b"d"),
            (b"b", b"c"),
            (b"a", b"a"),
            (b"aa", b"a"),
            (b"a", b"aa"),
            (b"a", b"b"),
            (b"ab", b"a"),
            (b"a", b"ba"),
        ];
        let merges = merges.iter().map(|&(left, right)| (token(left), token(right))).collect();
        let parts = PipelineParts {
            tokens,
            merges,
            split: vec![SplitStep::Llama3],
            special: Vec::new(),
            shortcut,
            begin: None,
        };
        Rc::new(Pipeline::new(parts).expect("a text may be made twice"))
    }

    #[test]
    fn listed_pairs_merge_by_their_places_as_the_reference_does() {
        // The ids Hugging Face's tokenizers (0.23.3) gave for the same
        // tokenizer. "bab" is made at places 0 and 2, so in "baba" and
        // "ababa" its second pair waits behind "b" and "a" (place 1), where
        // ranking by the text made would merge it first; "a" and "bc"
        // (place 3) wait for "bc" (place 5), and in "abcd" never get it,
        // as "c" and "d" (place 4) come first. With the shortcut, "cab"
        // and "dc" are tokens whole, which no merge makes.
        let merged: [(&str, &[u32]); 14] = [
            ("baba", &[256, 256]),
            ("bab", &[257]),
            ("abab", &[97, 257]),
            ("ababa", &[264, 256]),
            ("abcd", &[258, 261]),
            ("abc", &[259]),
            ("bcd", &[98, 261]),
            ("aaaa", &[262, 262]),
            ("aaa", &[263]),
            ("aaaaa", &[262, 263]),
            ("cab", &[99, 258]),
            ("dc", &[100, 99]),
            ("dcab", &[100, 99, 258]),
            (
                "baba abcd aaaa cab dc",
                &[256, 256, 32, 258, 261, 32, 262, 262, 32, 99, 258, 32, 100, 99],
            ),
        ];
        let whole: [(&str, &[u32]); 2] = [("cab", &[265]), ("dc", &[266])];
        for (shortcut, changed) in [(Shortcut::Never, &[][..]), (Shortcut::WholePiece, &whole)] {
            let pipeline = listed_twice(shortcut);
            let StandardLibrary { mut library, .. } = StandardLibrary::new();
            let name = HeldName::new("listed twice");
            let held =
                hold(name, Rc::clone(&pipeline), library.store_mut(), DEFAULT_NODE_LIMIT).unwrap();
            let mut staged = Staged::new(&mut library, |_: &ComponentIdentity| Stage::Reduce, FUEL);
            for &(text, expected) in &merged {
                let expected = changed
                    .iter()
                    .find(|(changed_text, _)| *changed_text == text)
                    .map_or(expected, |(_, ids)| *ids);
                let expected: Vec<TokenId> = expected.iter().map(|&id| TokenId::new(id)).collect();
                assert_eq!(pipeline.encode(text), expected, "{text:?} by {shortcut:?}");
                let reduced = staged.apply::<Encode>((&held, &text.to_owned()));
                assert_eq!(reduced, Ok(expected), "{text:?} as a term by {shortcut:?}");
            }
        }
    }

    #[test]
    fn the_native_evaluator_computes_the_pipeline() {
        let pipeline = Rc::new(prose());
        let mut store = TermStore::new();
        let held =
            hold(HeldName::new("prose"), Rc::clone(&pipeline), &mut store, DEFAULT_NODE_LIMIT)
                .unwrap();
        let text = PROSE.repeat(3);
        assert_eq!(native::<Encode>((&held, &text)), pipeline.encode(&text));
    }
}
