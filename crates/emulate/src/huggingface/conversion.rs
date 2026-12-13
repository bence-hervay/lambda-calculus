//! A described tokenizer converted into the parts the library's tokenizer
//! is made of, the tokens' bytes, the merges, the splits, the special
//! tokens, the shortcut and the token of the beginning, and built into
//! that tokenizer.

use lambda_library::components::text::pipeline::{Pipeline, PipelineParts};
use lambda_library::components::text::split::SplitStep;
use lambda_library::components::text::token::Shortcut;

use super::byte_level::{byte_level_byte, byte_level_character};
use super::conversion_error::{AddedTokenSetting, ModelSetting, TokenizerConversionError};
use super::tokenizer::{
    Decoder, Pattern, PostProcessor, PreTokenizer, SplitBehavior, TokenizerFile,
};
use crate::model::TokenId;

/// The pattern of Llama 3's split, which [`SplitStep::Llama3`] cuts by,
/// as a `tokenizer.json` writes it: a split by any other pattern is
/// refused, however close.
const LLAMA3_PATTERN: &str = concat!(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}",
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
);

/// The library's tokenizer for the tokenizer `file` describes: the
/// [parts](tokenizer_parts) of `file`, built.
///
/// The library works out the token each merge makes from the bytes of its
/// two tokens; the file names it by the text of the two joined. The two
/// agree for every file this conversion takes, as the tests check: the
/// alphabet is undone character by character, and no merge involves an
/// added token.
///
/// # Errors
///
/// Fails where [`tokenizer_parts`] does, and where [`Pipeline::new`]
/// refuses the parts: a token of no text, or an added token whose content
/// is empty, among others.
pub fn pipeline(file: &TokenizerFile) -> Result<Pipeline, TokenizerConversionError> {
    Ok(Pipeline::new(tokenizer_parts(file)?)?)
}

/// The parts of the tokenizer `file` describes, as the library's tokenizer
/// is made of them: every token's bytes, by number, with the byte-level
/// alphabet undone and an added token's text as its UTF-8; the merges in
/// order; the splits; the added tokens, all special; whether a piece that
/// is a token is taken whole (`ignore_merges`); and the token a template
/// puts before the tokens of a text, if one does.
///
/// # Errors
///
/// Fails if the tokenizer normalizes; if it post-processes other than by
/// trimming offsets and by one template that puts a special token first;
/// if its decoders are not byte-level decoding alone; if its pre-tokenizers
/// are not splits the library makes ending in a byte-level step, which
/// splits by GPT-2's pattern or, after a split by Llama 3's, not at all;
/// if its model has an
/// unknown token or falls back to bytes; if an added token is not special
/// or sets `single_word`, `lstrip`, `rstrip` or `normalized`, is written
/// in the byte-level alphabet so that the byte-level decoder would write
/// it otherwise, repeats another's number or text, or leaves a number
/// without a token; if a token
/// that is no added token has a character outside the byte-level alphabet;
/// or if a merge involves an added token.
pub fn tokenizer_parts(file: &TokenizerFile) -> Result<PipelineParts, TokenizerConversionError> {
    if let Some(normalizer) = file.normalizers.first() {
        return Err(TokenizerConversionError::Normalizer(normalizer.clone()));
    }
    let begin = begin_token(&file.post_processors)?;
    if file.decoders != [Decoder::ByteLevel] {
        return Err(TokenizerConversionError::Decoders(file.decoders.clone()));
    }
    let split = split_steps(&file.pre_tokenizers)?;
    let model = &file.model;
    for (set, setting) in [
        (model.unknown.is_some(), ModelSetting::UnknownToken),
        (model.fuse_unknown, ModelSetting::FuseUnknown),
        (model.byte_fallback, ModelSetting::ByteFallback),
    ] {
        if set {
            return Err(TokenizerConversionError::Model(setting));
        }
    }
    let mut tokens: Vec<Option<Vec<u8>>> = vec![None; model.vocabulary.len()];
    let mut added = vec![false; model.vocabulary.len()];
    let mut special = Vec::with_capacity(file.added_tokens.len());
    let mut contents: Vec<&str> = Vec::with_capacity(file.added_tokens.len());
    for token in &file.added_tokens {
        let id = token.id;
        for (set, setting) in [
            (!token.special, AddedTokenSetting::NotSpecial),
            (token.single_word, AddedTokenSetting::SingleWord),
            (token.strip_left, AddedTokenSetting::StripLeft),
            (token.strip_right, AddedTokenSetting::StripRight),
            (token.normalized, AddedTokenSetting::Normalized),
        ] {
            if set {
                return Err(TokenizerConversionError::AddedToken { id, setting });
            }
        }
        if decoded_otherwise(&token.content) {
            let content = token.content.clone();
            return Err(TokenizerConversionError::AddedTokenDecodedOtherwise { id, content });
        }
        let twice =
            || TokenizerConversionError::AddedTokenTwice { id, content: token.content.clone() };
        if contents.contains(&token.content.as_str()) {
            return Err(twice());
        }
        contents.push(&token.content);
        let index = id.index();
        if index > tokens.len() {
            let expected = TokenId::new(tokens.len() as u32);
            return Err(TokenizerConversionError::AddedTokenGap { id, expected });
        }
        if index == tokens.len() {
            tokens.push(None);
            added.push(false);
        }
        if added[index] {
            return Err(twice());
        }
        added[index] = true;
        tokens[index] = Some(token.content.as_bytes().to_vec());
        special.push(id);
    }
    let tokens = tokens
        .into_iter()
        .enumerate()
        .map(|(index, bytes)| match bytes {
            Some(bytes) => Ok(bytes),
            None => alphabet_bytes(index, &model.vocabulary[index]),
        })
        .collect::<Result<Vec<_>, _>>()?;
    check_merges(file, &added)?;
    Ok(PipelineParts {
        tokens,
        merges: model.merges.iter().map(|merge| (merge.left, merge.right)).collect(),
        split,
        special,
        shortcut: if model.ignore_merges { Shortcut::WholePiece } else { Shortcut::Never },
        begin,
    })
}

/// The token the post-processors put before the tokens of a text, if any:
/// a byte-level step trims offsets and changes no token, and one template
/// may put a special token first. A second template is refused.
fn begin_token(processors: &[PostProcessor]) -> Result<Option<TokenId>, TokenizerConversionError> {
    let mut begin = None;
    for processor in processors {
        match processor {
            PostProcessor::ByteLevel { .. } => {}
            PostProcessor::Template { id, .. } if begin.is_none() => begin = Some(*id),
            PostProcessor::Template { .. } => {
                return Err(TokenizerConversionError::PostProcessor(processor.clone()));
            }
        }
    }
    Ok(begin)
}

/// The splits the pre-tokenizers make: digits if asked for, and Llama 3's
/// pattern if split by, then a byte-level step, which must come last and
/// splits by GPT-2's pattern, or not at all after Llama 3's.
fn split_steps(steps: &[PreTokenizer]) -> Result<Vec<SplitStep>, TokenizerConversionError> {
    let mut split = Vec::with_capacity(steps.len());
    let mut byte_level = false;
    for (index, step) in steps.iter().enumerate() {
        let last = index + 1 == steps.len();
        match step {
            PreTokenizer::Digits { individual_digits: true } if !last => {
                split.push(SplitStep::Digits);
            }
            PreTokenizer::Split {
                pattern: Pattern::Regex(pattern),
                behavior: SplitBehavior::Isolated,
                invert: false,
            } if !last && pattern == LLAMA3_PATTERN => split.push(SplitStep::Llama3),
            PreTokenizer::ByteLevel { add_prefix_space: false, use_regex: true, .. } if last => {
                split.push(SplitStep::Gpt2);
                byte_level = true;
            }
            PreTokenizer::ByteLevel { add_prefix_space: false, use_regex: false, .. }
                if last && split.last() == Some(&SplitStep::Llama3) =>
            {
                byte_level = true;
            }
            PreTokenizer::Digits { .. }
            | PreTokenizer::ByteLevel { .. }
            | PreTokenizer::Split { .. }
            | PreTokenizer::Metaspace { .. } => {
                return Err(TokenizerConversionError::PreTokenizer { index, step: step.clone() });
            }
        }
    }
    if !byte_level {
        return Err(TokenizerConversionError::NoByteLevel);
    }
    Ok(split)
}

/// The bytes that the string `token`, of number `index`, writes in the
/// byte-level alphabet.
fn alphabet_bytes(index: usize, token: &str) -> Result<Vec<u8>, TokenizerConversionError> {
    token
        .chars()
        .map(|character| {
            byte_level_byte(character).ok_or_else(|| TokenizerConversionError::OutsideAlphabet {
                id: TokenId::new(index as u32),
                token: token.to_owned(),
                character,
            })
        })
        .collect()
}

/// Whether the byte-level decoder writes other bytes than the UTF-8 of an
/// added token's `text`. As the reference implementation was seen to do,
/// it writes the bytes the characters stand for when every character is
/// in the byte-level alphabet, and the text as it is when one is not; the
/// two differ when every character is in the alphabet and one of them is
/// not printable ASCII, the only characters that stand for their own
/// UTF-8.
fn decoded_otherwise(text: &str) -> bool {
    text.chars().all(|character| byte_level_byte(character).is_some())
        && !text.bytes().all(|byte| byte.is_ascii_graphic())
}

/// Checks that no merge involves an added token. A token may be made by
/// several merges and a merge may come before the merge that makes one of
/// its parts: the library ranks a listed pair by its place, as Hugging
/// Face's BPE does.
fn check_merges(file: &TokenizerFile, added: &[bool]) -> Result<(), TokenizerConversionError> {
    for (index, merge) in file.model.merges.iter().enumerate() {
        for id in [merge.left, merge.right, merge.merged] {
            if added[id.index()] {
                return Err(TokenizerConversionError::MergeOfAddedToken { index, id });
            }
        }
    }
    Ok(())
}

/// The string of `bytes` in the byte-level alphabet: what the vocabulary
/// of a byte-level tokenizer file writes for them.
#[must_use]
pub fn byte_level_string(bytes: &[u8]) -> String {
    bytes.iter().map(|&byte| byte_level_character(byte)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::huggingface::tokenizer::{AddedToken, Bpe, Merge, Normalizer, PrependScheme};

    fn token(number: u32) -> TokenId {
        TokenId::new(number)
    }

    fn special(id: u32, content: &str) -> AddedToken {
        AddedToken {
            id: token(id),
            content: content.to_owned(),
            special: true,
            single_word: false,
            strip_left: false,
            strip_right: false,
            normalized: false,
        }
    }

    /// A tokenizer laid out as `SmolLM2`'s is, of the given vocabulary
    /// and merges (as numbers: left, right, merged).
    fn file(vocabulary: &[&str], merges: &[(u32, u32, u32)]) -> TokenizerFile {
        TokenizerFile {
            added_tokens: vec![special(0, "<|endoftext|>")],
            normalizers: Vec::new(),
            pre_tokenizers: vec![
                PreTokenizer::Digits { individual_digits: true },
                PreTokenizer::ByteLevel {
                    add_prefix_space: false,
                    trim_offsets: true,
                    use_regex: true,
                },
            ],
            model: Bpe {
                vocabulary: vocabulary.iter().map(|&token| token.to_owned()).collect(),
                merges: merges
                    .iter()
                    .map(|&(left, right, merged)| Merge {
                        left: token(left),
                        right: token(right),
                        merged: token(merged),
                    })
                    .collect(),
                unknown: None,
                fuse_unknown: false,
                byte_fallback: false,
                ignore_merges: false,
            },
            post_processors: Vec::new(),
            decoders: vec![Decoder::ByteLevel],
        }
    }

    const VOCABULARY: [&str; 7] = ["<|endoftext|>", "a", "b", "Ġ", "ab", "Ġab", "Ċ"];
    const MERGES: [(u32, u32, u32); 2] = [(1, 2, 4), (3, 4, 5)];

    fn refused(file: &TokenizerFile) -> TokenizerConversionError {
        tokenizer_parts(file).expect_err("refused")
    }

    #[test]
    fn a_tokenizer_like_smollm2s_converts_with_its_alphabet_undone() {
        let parts = tokenizer_parts(&file(&VOCABULARY, &MERGES)).expect("converts");
        let tokens: Vec<&[u8]> = parts.tokens.iter().map(Vec::as_slice).collect();
        assert_eq!(tokens, [&b"<|endoftext|>"[..], b"a", b"b", b" ", b"ab", b" ab", b"\n"]);
        assert_eq!(parts.merges, [(token(1), token(2)), (token(3), token(4))]);
        assert_eq!(parts.split, [SplitStep::Digits, SplitStep::Gpt2]);
        assert_eq!(parts.special, [token(0)]);
        assert_eq!(parts.shortcut, Shortcut::Never);
        let mut whole = file(&VOCABULARY, &MERGES);
        whole.model.ignore_merges = true;
        assert_eq!(tokenizer_parts(&whole).expect("converts").shortcut, Shortcut::WholePiece);
    }

    #[test]
    fn an_added_token_is_its_raw_text_and_may_extend_the_vocabulary() {
        let mut extended = file(&VOCABULARY, &MERGES);
        extended.added_tokens.push(special(7, "<|im_start|> Ġ"));
        let parts = tokenizer_parts(&extended).expect("converts");
        assert_eq!(parts.tokens[7], "<|im_start|> Ġ".as_bytes());
        assert_eq!(parts.special, [token(0), token(7)]);
        let mut gap = file(&VOCABULARY, &MERGES);
        gap.added_tokens.push(special(8, "<|im_end|>"));
        assert_eq!(
            refused(&gap),
            TokenizerConversionError::AddedTokenGap { id: token(8), expected: token(7) }
        );
        let mut twice = file(&VOCABULARY, &MERGES);
        twice.added_tokens.push(special(7, "<|endoftext|>"));
        assert!(matches!(refused(&twice), TokenizerConversionError::AddedTokenTwice { .. }));
        let mut same_number = file(&VOCABULARY, &MERGES);
        same_number.added_tokens.push(special(0, "<|other|>"));
        assert!(matches!(refused(&same_number), TokenizerConversionError::AddedTokenTwice { .. }));
    }

    #[test]
    fn an_added_token_its_decoder_would_write_otherwise_is_refused() {
        // The reference implementation (Hugging Face's tokenizers, 0.23.3)
        // decodes an added token by the byte-level alphabet when every
        // character is in it, and as its text when one is not: "Ġx"
        // decoded to " x" and "<é>" to the bytes 3C E9 3E, where "<a b>",
        // "<Ā x>" and "中" decoded to themselves.
        for content in ["Ġx", "<é>", "Ā"] {
            let mut written = file(&VOCABULARY, &MERGES);
            written.added_tokens.push(special(7, content));
            let content = content.to_owned();
            assert_eq!(
                refused(&written),
                TokenizerConversionError::AddedTokenDecodedOtherwise { id: token(7), content }
            );
        }
        for content in ["<a b>", "<Ā x>", "中", "<|im_end|>"] {
            let mut raw = file(&VOCABULARY, &MERGES);
            raw.added_tokens.push(special(7, content));
            assert_eq!(tokenizer_parts(&raw).expect("converts").tokens[7], content.as_bytes());
        }
    }

    #[test]
    fn an_added_token_with_a_setting_the_library_lacks_is_refused_by_name() {
        type Change = fn(&mut AddedToken);
        let cases: [(Change, AddedTokenSetting); 5] = [
            (|token| token.special = false, AddedTokenSetting::NotSpecial),
            (|token| token.single_word = true, AddedTokenSetting::SingleWord),
            (|token| token.strip_left = true, AddedTokenSetting::StripLeft),
            (|token| token.strip_right = true, AddedTokenSetting::StripRight),
            (|token| token.normalized = true, AddedTokenSetting::Normalized),
        ];
        for (change, setting) in cases {
            let mut changed = file(&VOCABULARY, &MERGES);
            change(&mut changed.added_tokens[0]);
            assert_eq!(
                refused(&changed),
                TokenizerConversionError::AddedToken { id: token(0), setting }
            );
        }
    }

    #[test]
    fn steps_the_library_does_not_take_are_refused_by_name() {
        let mut normalized = file(&VOCABULARY, &MERGES);
        normalized.normalizers.push(Normalizer::Nfc);
        assert_eq!(refused(&normalized), TokenizerConversionError::Normalizer(Normalizer::Nfc));
        let mut processed = bitnet_like();
        let again = PostProcessor::Template { name: "<|endoftext|>".into(), id: token(0) };
        processed.post_processors.push(again.clone());
        assert_eq!(refused(&processed), TokenizerConversionError::PostProcessor(again));
        let mut decoded = file(&VOCABULARY, &MERGES);
        decoded.decoders.push(Decoder::Fuse);
        assert!(matches!(refused(&decoded), TokenizerConversionError::Decoders(_)));
        let mut undecoded = file(&VOCABULARY, &MERGES);
        undecoded.decoders.clear();
        assert_eq!(refused(&undecoded), TokenizerConversionError::Decoders(Vec::new()));
        let metaspace = PreTokenizer::Metaspace {
            replacement: '▁',
            prepend_scheme: PrependScheme::First,
            split: true,
        };
        let prefixed =
            PreTokenizer::ByteLevel { add_prefix_space: true, trim_offsets: true, use_regex: true };
        let digits_last = PreTokenizer::Digits { individual_digits: true };
        let grouped_digits = PreTokenizer::Digits { individual_digits: false };
        for (steps, index) in [
            (vec![metaspace.clone()], 0),
            (vec![prefixed.clone()], 0),
            (vec![digits_last.clone()], 0),
            (vec![grouped_digits.clone(), prefixed.clone()], 0),
            (vec![VOCABULARY_BYTE_LEVEL, digits_last.clone()], 0),
        ] {
            let mut changed = file(&VOCABULARY, &MERGES);
            changed.pre_tokenizers = steps.clone();
            assert_eq!(
                refused(&changed),
                TokenizerConversionError::PreTokenizer { index, step: steps[index].clone() }
            );
        }
        let mut unsplit = file(&VOCABULARY, &MERGES);
        unsplit.pre_tokenizers.clear();
        assert_eq!(refused(&unsplit), TokenizerConversionError::NoByteLevel);
        for (change, setting) in [
            (
                (|model: &mut Bpe| model.unknown = Some(token(1))) as fn(&mut Bpe),
                ModelSetting::UnknownToken,
            ),
            (|model: &mut Bpe| model.fuse_unknown = true, ModelSetting::FuseUnknown),
            (|model: &mut Bpe| model.byte_fallback = true, ModelSetting::ByteFallback),
        ] {
            let mut changed = file(&VOCABULARY, &MERGES);
            change(&mut changed.model);
            assert_eq!(refused(&changed), TokenizerConversionError::Model(setting));
        }
    }

    const VOCABULARY_BYTE_LEVEL: PreTokenizer =
        PreTokenizer::ByteLevel { add_prefix_space: false, trim_offsets: true, use_regex: true };

    /// The byte-level step after Llama 3's split, which does not split.
    const UNSPLIT_BYTE_LEVEL: PreTokenizer =
        PreTokenizer::ByteLevel { add_prefix_space: false, trim_offsets: true, use_regex: false };

    fn split_by(pattern: &str, behavior: SplitBehavior, invert: bool) -> PreTokenizer {
        PreTokenizer::Split { pattern: Pattern::Regex(pattern.to_owned()), behavior, invert }
    }

    /// The tokenizer of [`file`] with `BitNet`'s steps: Llama 3's split
    /// and a byte-level step that does not split, and after encoding a
    /// byte-level step and a template that puts the added token first.
    fn bitnet_like() -> TokenizerFile {
        let mut changed = file(&VOCABULARY, &MERGES);
        changed.pre_tokenizers =
            vec![split_by(LLAMA3_PATTERN, SplitBehavior::Isolated, false), UNSPLIT_BYTE_LEVEL];
        changed.post_processors = vec![
            PostProcessor::ByteLevel { trim_offsets: false },
            PostProcessor::Template { name: "<|endoftext|>".into(), id: token(0) },
        ];
        changed
    }

    #[test]
    fn llama_3s_split_and_a_template_that_puts_a_token_first_convert() {
        let parts = tokenizer_parts(&bitnet_like()).expect("converts");
        assert_eq!(parts.split, [SplitStep::Llama3]);
        assert_eq!(parts.begin, Some(token(0)));
        let built = pipeline(&bitnet_like()).expect("builds");
        assert_eq!(built.encode("ab ab"), [token(0), token(4), token(5)]);
        let mut digits_first = bitnet_like();
        digits_first.pre_tokenizers.insert(0, PreTokenizer::Digits { individual_digits: true });
        let parts = tokenizer_parts(&digits_first).expect("converts");
        assert_eq!(parts.split, [SplitStep::Digits, SplitStep::Llama3]);
        let mut then_gpt2 = bitnet_like();
        then_gpt2.pre_tokenizers[1] = VOCABULARY_BYTE_LEVEL;
        let parts = tokenizer_parts(&then_gpt2).expect("converts");
        assert_eq!(parts.split, [SplitStep::Llama3, SplitStep::Gpt2]);
        // A byte-level step after encoding changes no token.
        let mut trimmed = file(&VOCABULARY, &MERGES);
        trimmed.post_processors.push(PostProcessor::ByteLevel { trim_offsets: true });
        assert_eq!(tokenizer_parts(&trimmed).expect("converts").begin, None);
    }

    #[test]
    fn a_split_by_another_pattern_or_another_behavior_is_refused_with_its_place() {
        let llama3 = |behavior, invert| split_by(LLAMA3_PATTERN, behavior, invert);
        let four_digits = LLAMA3_PATTERN.replace(r"\p{N}{1,3}", r"\p{N}{1,4}");
        let as_text = PreTokenizer::Split {
            pattern: Pattern::String(LLAMA3_PATTERN.to_owned()),
            behavior: SplitBehavior::Isolated,
            invert: false,
        };
        for (steps, index) in [
            (vec![split_by(&four_digits, SplitBehavior::Isolated, false), UNSPLIT_BYTE_LEVEL], 0),
            (vec![llama3(SplitBehavior::Removed, false), UNSPLIT_BYTE_LEVEL], 0),
            (vec![llama3(SplitBehavior::Isolated, true), UNSPLIT_BYTE_LEVEL], 0),
            (vec![as_text, UNSPLIT_BYTE_LEVEL], 0),
            (vec![llama3(SplitBehavior::Isolated, false)], 0),
            (vec![UNSPLIT_BYTE_LEVEL], 0),
            (vec![PreTokenizer::Digits { individual_digits: true }, UNSPLIT_BYTE_LEVEL], 1),
            (
                vec![
                    llama3(SplitBehavior::Isolated, false),
                    PreTokenizer::ByteLevel {
                        add_prefix_space: true,
                        trim_offsets: true,
                        use_regex: false,
                    },
                ],
                1,
            ),
        ] {
            let mut changed = bitnet_like();
            changed.pre_tokenizers = steps.clone();
            assert_eq!(
                refused(&changed),
                TokenizerConversionError::PreTokenizer { index, step: steps[index].clone() },
                "{steps:?}"
            );
        }
    }

    #[test]
    fn a_token_outside_the_alphabet_that_is_no_added_token_is_refused() {
        let vocabulary = ["<|endoftext|>", "a", "b", "Ġ", "ab", "Ġab", "a b"];
        assert_eq!(
            refused(&file(&vocabulary, &MERGES)),
            TokenizerConversionError::OutsideAlphabet {
                id: token(6),
                token: "a b".into(),
                character: ' '
            }
        );
    }

    #[test]
    fn merges_may_make_a_token_twice_or_wait_for_a_part_but_not_join_an_added_token() {
        let vocabulary = ["<|endoftext|>", "a", "b", "c", "ab", "bc", "abc"];
        let twice = [(1, 2, 4), (2, 3, 5), (4, 3, 6), (1, 5, 6)];
        let parts = tokenizer_parts(&file(&vocabulary, &twice)).expect("converts");
        assert_eq!(parts.merges.len(), 4);
        let early = [(4, 3, 6), (1, 2, 4)];
        let built = pipeline(&file(&vocabulary, &early)).expect("converts and builds");
        assert_eq!(built.encode("abc"), [token(6)]);
        let mut added_part = file(&vocabulary, &[(1, 2, 4)]);
        added_part.added_tokens.push(special(4, "ab"));
        assert_eq!(
            refused(&added_part),
            TokenizerConversionError::MergeOfAddedToken { index: 0, id: token(4) }
        );
    }

    #[test]
    fn a_conversion_error_says_what_in_words() {
        let mut added_part = file(&VOCABULARY, &MERGES);
        added_part.added_tokens.push(special(4, "ab"));
        assert_eq!(
            refused(&added_part).to_string(),
            "merge 0 has the added token 4, whose text is raw, not in the alphabet"
        );
        let mut changed = file(&VOCABULARY, &MERGES);
        changed.added_tokens[0].strip_left = true;
        assert_eq!(
            refused(&changed).to_string(),
            "the added token 0 is lstrip, which the conversion does not take"
        );
        let mut written = file(&VOCABULARY, &MERGES);
        written.added_tokens.push(special(7, "Ġx"));
        assert_eq!(
            refused(&written).to_string(),
            "the added token 7 (\"Ġx\") is written in the byte-level alphabet, which its decoder \
             would turn into other bytes than its text"
        );
        assert_eq!(byte_level_string(b" ab\n"), "ĠabĊ");
    }
}
