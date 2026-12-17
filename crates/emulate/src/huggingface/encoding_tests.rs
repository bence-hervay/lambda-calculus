//! A tokenizer file converted and built into the library's tokenizer
//! encodes as the reference implementation does.

use std::rc::Rc;

use lambda_library::StandardLibrary;
use lambda_library::components::text::pipeline::{
    Decode, Pipeline, PipelineError, PipelineParts, hold,
};
use lambda_library::components::text::token::specification::decode_total;
use lambda_library::components::text::utf8::Repair;
use lambda_library::evaluation::{ComponentIdentity, Evaluator, HeldName, Stage, Staged};
use lambda_reduce::Fuel;
use lambda_term::NodeLimit;

use super::tokenizer::{TokenizerFile, read_tokenizer_file};
use super::{TokenizerConversionError, byte_level_string, pipeline, tokenizer_parts};
use crate::json::write_string;
use crate::model::TokenId;

/// The merges of the made-up tokenizer, in order: they make the tokens
/// 257 to 265.
const MERGES: [(&str, &str); 9] = [
    ("Ġ", "t"),
    ("h", "e"),
    ("Ġt", "he"),
    ("t", "h"),
    ("th", "e"),
    ("2", "0"),
    ("e", "n"),
    ("en", "d"),
    ("'", "s"),
];

/// How a file writes its merges: as `"left right"`, or, in the files of
/// later versions, as `["left", "right"]`.
#[derive(Clone, Copy)]
enum MergeForm {
    Spaced,
    Paired,
}

/// The text of a made-up tokenizer laid out as `SmolLM2`'s is: `<|end|>`
/// and `<|start|>`, both special, as 0 and 1; the byte-level characters of
/// every byte but 0x04, in byte order, as 2 to 256; the tokens the merges
/// make as 257 to 265; and two tokens no merge makes, `ab` and `Ġend`.
fn small_tokenizer(form: MergeForm) -> String {
    let quoted = |text: &str| {
        let mut written = String::new();
        write_string(&mut written, text).expect("a string writes");
        written
    };
    let mut vocabulary: Vec<String> = vec!["<|end|>".into(), "<|start|>".into()];
    vocabulary
        .extend((0..=u8::MAX).filter(|&byte| byte != 0x04).map(|byte| byte_level_string(&[byte])));
    vocabulary.extend(MERGES.iter().map(|(left, right)| format!("{left}{right}")));
    vocabulary.extend(["ab".to_owned(), "Ġend".to_owned()]);
    let vocabulary: Vec<String> = vocabulary
        .iter()
        .enumerate()
        .map(|(id, token)| format!("{}: {id}", quoted(token)))
        .collect();
    let merges: Vec<String> = MERGES
        .iter()
        .map(|(left, right)| match form {
            MergeForm::Spaced => quoted(&format!("{left} {right}")),
            MergeForm::Paired => format!("[{}, {}]", quoted(left), quoted(right)),
        })
        .collect();
    let added = |id: u32, content: &str| {
        format!(
            r#"{{"id": {id}, "content": {}, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}}"#,
            quoted(content)
        )
    };
    format!(
        r#"{{
  "version": "1.0",
  "truncation": null,
  "padding": null,
  "added_tokens": [{}, {}],
  "normalizer": null,
  "pre_tokenizer": {{"type": "Sequence", "pretokenizers": [
    {{"type": "Digits", "individual_digits": true}},
    {{"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true}}
  ]}},
  "post_processor": null,
  "decoder": {{"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true}},
  "model": {{
    "type": "BPE",
    "dropout": null,
    "unk_token": null,
    "continuing_subword_prefix": null,
    "end_of_word_suffix": null,
    "fuse_unk": false,
    "byte_fallback": false,
    "ignore_merges": false,
    "vocab": {{{}}},
    "merges": [{}]
  }}
}}"#,
        added(0, "<|end|>"),
        added(1, "<|start|>"),
        vocabulary.join(", "),
        merges.join(", "),
    )
}

/// The made-up tokenizer of [`small_tokenizer`] with `BitNet`'s steps:
/// Llama 3's split before a byte-level step that does not split, and after
/// encoding a byte-level step and a template that puts `<|start|>` first.
fn small_bitnet_like() -> String {
    let replace = |text: String, from: &str, to: &str| {
        assert!(text.contains(from), "{from:?} in the text");
        text.replacen(from, to, 1)
    };
    let text = small_tokenizer(MergeForm::Spaced);
    let text = replace(
        text,
        r#"{"type": "Digits", "individual_digits": true}"#,
        r#"{"type": "Split", "pattern": {"Regex": "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"}, "behavior": "Isolated", "invert": false}"#,
    );
    let text = replace(
        text,
        r#""add_prefix_space": false, "trim_offsets": true, "use_regex": true}"#,
        r#""add_prefix_space": false, "trim_offsets": true, "use_regex": false}"#,
    );
    replace(
        text,
        r#""post_processor": null"#,
        r#""post_processor": {"type": "Sequence", "processors": [
    {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": false, "use_regex": true},
    {"type": "TemplateProcessing",
     "single": [{"SpecialToken": {"id": "<|start|>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}],
     "pair": [{"SpecialToken": {"id": "<|start|>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}, {"SpecialToken": {"id": "<|start|>", "type_id": 1}}, {"Sequence": {"id": "B", "type_id": 1}}],
     "special_tokens": {"<|start|>": {"id": "<|start|>", "ids": [1], "tokens": ["<|start|>"]}}}
  ]}"#,
    )
}

fn small_pipeline(form: MergeForm) -> (TokenizerFile, Pipeline) {
    let file = read_tokenizer_file(small_tokenizer(form).as_bytes()).expect("the reader takes it");
    let built = pipeline(&file).expect("it converts and builds");
    (file, built)
}

fn ids(numbers: &[u32]) -> Vec<TokenId> {
    numbers.iter().map(|&number| TokenId::new(number)).collect()
}

#[test]
fn a_made_up_tokenizer_encodes_as_the_reference_does() {
    // The ids the reference implementation (Hugging Face's tokenizers,
    // 0.23.3) gave for the same file.
    let reference: [(&str, &[u32]); 9] = [
        (" the", &[259]),
        ("the", &[117, 258]),
        ("2025", &[51, 49, 51, 54]),
        ("ab", &[98, 99]),
        (" end", &[33, 264]),
        ("the end<|end|> the", &[117, 258, 33, 264, 0, 259]),
        (
            "<|start|>it's 2025:  the end<|end|>",
            &[1, 106, 117, 265, 33, 51, 49, 51, 54, 59, 33, 259, 33, 264, 0],
        ),
        ("a\u{4}b", &[98, 99]),
        ("the\n\n 20 then", &[117, 258, 11, 11, 33, 51, 49, 259, 111]),
    ];
    for form in [MergeForm::Spaced, MergeForm::Paired] {
        let (_, built) = small_pipeline(form);
        for (text, expected) in reference {
            let tokens = built.encode(text);
            assert_eq!(tokens, ids(expected), "{text:?}");
            // Decoding gives the text back, but for the byte that has no
            // token.
            let decoded = built.decode(&tokens).expect("every token decodes");
            assert_eq!(decoded, text.replace('\u{4}', "").as_bytes(), "{text:?}");
        }
    }
}

#[test]
fn a_made_up_tokenizer_with_bitnets_steps_encodes_as_the_reference_does() {
    // The ids the reference implementation (Hugging Face's tokenizers,
    // 0.23.3) gave for the same file: `<|start|>` first, and the pieces
    // of Llama 3's pattern, which keeps numbers in threes, takes
    // contractions in either case, the long s as an s, and puts the
    // character before a word with it.
    let reference: [(&str, &[u32]); 11] = [
        ("", &[1]),
        ("the end<|end|> the", &[1, 117, 258, 33, 264, 0, 259]),
        (
            "<|start|>it's 2025:  the end<|end|>",
            &[1, 1, 106, 117, 265, 33, 262, 51, 54, 59, 33, 259, 33, 264, 0],
        ),
        ("IT'S the 'S end", &[1, 74, 85, 40, 84, 259, 33, 40, 84, 33, 264]),
        ("it'\u{17f} the", &[1, 106, 117, 40, 198, 192, 259]),
        ("the\n\n 20 then", &[1, 117, 258, 11, 11, 33, 262, 259, 111]),
        (" 2024 12345", &[1, 33, 262, 51, 53, 33, 50, 51, 52, 53, 54]),
        ("a\u{4}b", &[1, 98, 99]),
        ("x\r\n  the  \tend", &[1, 121, 14, 11, 33, 259, 33, 33, 10, 264]),
        ("the's'd 'll.", &[1, 117, 258, 265, 40, 101, 33, 40, 109, 109, 47]),
        ("(the)end", &[1, 41, 117, 258, 42, 264]),
    ];
    let file = read_tokenizer_file(small_bitnet_like().as_bytes()).expect("the reader takes it");
    let built = pipeline(&file).expect("it converts and builds");
    for (text, expected) in reference {
        let tokens = built.encode(text);
        assert_eq!(tokens, ids(expected), "{text:?}");
        let decoded = built.decode(&tokens[1..]).expect("every token decodes");
        assert_eq!(decoded, text.replace('\u{4}', "").as_bytes(), "{text:?}");
    }
}

#[test]
fn a_made_up_tokenizer_with_bitnets_steps_decodes_as_the_reference_does() {
    // The texts the reference implementation (Hugging Face's tokenizers,
    // 0.23.3) decoded the same ids to, special tokens kept: a special
    // token as its text, a character cut between tokens joined, every
    // part that is no UTF-8 one U+FFFD, and a number past the vocabulary
    // left out. The tokens decode to bytes, natively and as the term
    // `pipeline_decode`, and the bytes are made a text by `utf8_repair`.
    let reference: [(&[u32], &str); 12] = [
        (&[1, 117, 258, 267, 0, 259], "<|start|>the end<|end|> the"),
        (&[196, 170], "\u{E9}"),
        (&[196], "\u{FFFD}"),
        (&[196, 259], "\u{FFFD} the"),
        (&[227, 153, 132], "\u{2603}"),
        (&[227, 153, 0], "\u{FFFD}<|end|>"),
        (&[241, 160, 153], "\u{FFFD}"),
        (&[241, 160, 153, 129, 1], "\u{1F600}<|start|>"),
        (&[117, 268, 1000, 258], "the"),
        (&[193, 176, 238, 161, 129, 263], "\u{FFFD}\u{FFFD}\u{FFFD}\u{FFFD}\u{FFFD}en"),
        (&[153, 265, 256], "\u{FFFD}'s\u{FFFD}"),
        (&[262, 11, 257, 245, 145], "20\u{A} t\u{FFFD}\u{FFFD}"),
    ];
    let file = read_tokenizer_file(small_bitnet_like().as_bytes()).expect("the reader takes it");
    let built = Rc::new(pipeline(&file).expect("it converts and builds"));
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let name = HeldName::new("tokenizer");
    let held = hold(name, Rc::clone(&built), library.store_mut(), NodeLimit::UNLIMITED)
        .expect("a small tokenizer is held");
    let compare = |_: &ComponentIdentity| Stage::Compare;
    let mut staged = Staged::new(&mut library, compare, Fuel::steps(10_000_000));
    for (numbers, text) in reference {
        let tokens = ids(numbers);
        let bytes = decode_total(built.vocabulary(), &tokens);
        assert_eq!(String::from_utf8_lossy(&bytes), text, "{numbers:?}");
        let decoded = staged.apply::<Decode>((&held, &tokens)).expect("the term agrees");
        assert_eq!(decoded, bytes, "{numbers:?}");
        let repaired = staged.apply::<Repair>((&decoded,)).expect("the term agrees");
        assert_eq!(repaired, text, "{numbers:?}");
    }
}

#[test]
fn the_pipeline_finds_the_tokens_the_file_says_its_merges_make() {
    let (file, built) = small_pipeline(MergeForm::Paired);
    let vocabulary = built.vocabulary();
    assert_eq!(vocabulary.pair_count(), file.model.merges.len());
    for merge in &file.model.merges {
        assert_eq!(vocabulary.pair(merge.left, merge.right), Some(merge.merged), "{merge:?}");
    }
    let made: Vec<u32> = file.model.merges.iter().map(|merge| merge.merged.get()).collect();
    assert_eq!(made, (257..=265).collect::<Vec<_>>());
}

#[test]
fn both_ways_of_writing_merges_give_the_same_parts() {
    let parts = |form| {
        let text = small_tokenizer(form);
        tokenizer_parts(&read_tokenizer_file(text.as_bytes()).expect("read")).expect("converts")
    };
    let spaced: PipelineParts = parts(MergeForm::Spaced);
    assert_eq!(spaced, parts(MergeForm::Paired));
    assert_eq!(spaced.tokens.len(), 268);
    assert_eq!(spaced.tokens[2], [0x00]);
    assert_eq!(spaced.tokens[5], [0x03]);
    assert_eq!(spaced.tokens[6], [0x05], "0x04 has no token");
    assert_eq!(spaced.tokens[267], b" end");
    assert_eq!(spaced.special, ids(&[0, 1]));
}

#[test]
fn parts_the_library_refuses_are_refused_with_its_error() {
    let text = small_tokenizer(MergeForm::Paired).replace(r#""ab": 266"#, r#""": 266"#);
    let file = read_tokenizer_file(text.as_bytes()).expect("the reader takes a token of no text");
    let error = pipeline(&file).expect_err("the library refuses a token of no text");
    assert!(
        matches!(error, TokenizerConversionError::Pipeline(PipelineError::Vocabulary(_))),
        "{error}"
    );
    assert!(error.to_string().starts_with("the library's tokenizer refuses it: "), "{error}");
}

/// `text` with the first `from` written `to`, which it must hold.
fn edited(text: &str, from: &str, to: &str) -> String {
    assert!(text.contains(from), "{from:?} in the text");
    text.replacen(from, to, 1)
}

#[test]
fn every_refusal_of_the_conversion_comes_from_a_file_the_reader_takes_and_names_its_place() {
    use super::tokenizer::{Normalizer, PostProcessor, PreTokenizer};
    use super::{AddedTokenSetting, ModelSetting};
    use TokenizerConversionError as Refused;

    let base = small_tokenizer(MergeForm::Spaced);
    let added = |id: u32, content: &str| {
        format!(
            r#"{{"id": {id}, "content": "{content}", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}}"#
        )
    };
    let first = added(0, "<|end|>");
    let with_added = |extra: &str| {
        let list = format!("{first}, {}", added(1, "<|start|>"));
        edited(&base, &list, &format!("{list}, {extra}"))
    };
    // The first added token with `from`, one of its settings, written `to`.
    let first_set = |from: &str, to: &str| edited(&base, &first, &edited(&first, from, to));
    let template = r#"{"type": "TemplateProcessing",
     "single": [{"SpecialToken": {"id": "<|start|>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}],
     "pair": [{"SpecialToken": {"id": "<|start|>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}, {"SpecialToken": {"id": "<|start|>", "type_id": 1}}, {"Sequence": {"id": "B", "type_id": 1}}],
     "special_tokens": {"<|start|>": {"id": "<|start|>", "ids": [1], "tokens": ["<|start|>"]}}}"#;
    let steps = r#"{"type": "Digits", "individual_digits": true},
    {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true}"#;
    let token = TokenId::new;
    // Each file, what the conversion must say of it, and the words that
    // name where in the file the refusal stands.
    let cases: Vec<(String, Refused, &str)> = vec![
        (
            edited(&base, r#""normalizer": null"#, r#""normalizer": {"type": "NFC"}"#),
            Refused::Normalizer(Normalizer::Nfc),
            "normalizes the text (Nfc)",
        ),
        (
            edited(
                &base,
                r#""post_processor": null"#,
                &format!(
                    r#""post_processor": {{"type": "Sequence", "processors": [{template}, {template}]}}"#
                ),
            ),
            Refused::PostProcessor(PostProcessor::Template {
                name: "<|start|>".into(),
                id: token(1),
            }),
            "post-processes its tokens (Template",
        ),
        (
            edited(
                &base,
                r#""decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true}"#,
                r#""decoder": null"#,
            ),
            Refused::Decoders(Vec::new()),
            "the decoders are []",
        ),
        (
            edited(&base, r#""individual_digits": true"#, r#""individual_digits": false"#),
            Refused::PreTokenizer {
                index: 0,
                step: PreTokenizer::Digits { individual_digits: false },
            },
            "pre-tokenizer 0 is Digits",
        ),
        (edited(&base, steps, ""), Refused::NoByteLevel, "the pre-tokenizers do not end"),
        (
            edited(&base, r#""unk_token": null"#, r#""unk_token": "ab""#),
            Refused::Model(ModelSetting::UnknownToken),
            "the model sets unk_token",
        ),
        (
            edited(&base, r#""fuse_unk": false"#, r#""fuse_unk": true"#),
            Refused::Model(ModelSetting::FuseUnknown),
            "the model sets fuse_unk",
        ),
        (
            edited(&base, r#""byte_fallback": false"#, r#""byte_fallback": true"#),
            Refused::Model(ModelSetting::ByteFallback),
            "the model sets byte_fallback",
        ),
        (
            first_set(r#""special": true"#, r#""special": false"#),
            Refused::AddedToken { id: token(0), setting: AddedTokenSetting::NotSpecial },
            "the added token 0 is not special",
        ),
        (
            first_set(r#""single_word": false"#, r#""single_word": true"#),
            Refused::AddedToken { id: token(0), setting: AddedTokenSetting::SingleWord },
            "the added token 0 is single_word",
        ),
        (
            first_set(r#""lstrip": false"#, r#""lstrip": true"#),
            Refused::AddedToken { id: token(0), setting: AddedTokenSetting::StripLeft },
            "the added token 0 is lstrip",
        ),
        (
            first_set(r#""rstrip": false"#, r#""rstrip": true"#),
            Refused::AddedToken { id: token(0), setting: AddedTokenSetting::StripRight },
            "the added token 0 is rstrip",
        ),
        (
            first_set(r#""normalized": false"#, r#""normalized": true"#),
            Refused::AddedToken { id: token(0), setting: AddedTokenSetting::Normalized },
            "the added token 0 is normalized",
        ),
        (
            with_added(&first),
            Refused::AddedTokenTwice { id: token(0), content: "<|end|>".into() },
            r#"the added token 0 ("<|end|>") repeats"#,
        ),
        (
            base.replace("<|start|>", "Ġstart"),
            Refused::AddedTokenDecodedOtherwise { id: token(1), content: "Ġstart".into() },
            r#"the added token 1 ("Ġstart")"#,
        ),
        (
            with_added(&added(269, "<|gap|>")),
            Refused::AddedTokenGap { id: token(269), expected: token(268) },
            "the added token 269 leaves number 268",
        ),
        (
            edited(&base, r#""ab": 266"#, r#""a€": 266"#),
            Refused::OutsideAlphabet { id: token(266), token: "a€".into(), character: '€' },
            r#"the token 266 ("a€") has '€'"#,
        ),
        (
            with_added(&added(258, "he")),
            Refused::MergeOfAddedToken { index: 1, id: token(258) },
            "merge 1 has the added token 258",
        ),
    ];
    for (text, refusal, place) in cases {
        let file = read_tokenizer_file(text.as_bytes()).unwrap_or_else(|error| {
            panic!("the reader takes the file refused by {refusal}: {error}")
        });
        let error = pipeline(&file).expect_err(place);
        assert_eq!(error, refusal);
        assert!(error.to_string().contains(place), "{error} names {place:?}");
    }
}
