use super::*;
use crate::huggingface::{FieldError, FieldErrorKind};
use crate::json::Kind;
use crate::model::TokenId;

/// A tokenizer file laid out as `SmolLM2`'s is, with `vocabulary` and
/// `merges` as given.
fn file_text(vocabulary: &str, merges: &str) -> String {
    format!(
        r#"{{
  "version": "1.0",
  "truncation": null,
  "padding": null,
  "added_tokens": [
    {{"id": 0, "content": "<|endoftext|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}}
  ],
  "normalizer": null,
  "pre_tokenizer": {{
    "type": "Sequence",
    "pretokenizers": [
      {{"type": "Digits", "individual_digits": true}},
      {{"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true}}
    ]
  }},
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
    "vocab": {vocabulary},
    "merges": {merges}
  }}
}}"#
    )
}

const VOCABULARY: &str = r#"{"<|endoftext|>": 0, "a": 1, "b": 2, "Ġ": 3, "ab": 4, "Ġab": 5}"#;
const MERGES: &str = r#"["a b", "Ġ ab"]"#;

fn read(text: &str) -> TokenizerFile {
    read_tokenizer_file(text.as_bytes()).expect("a file the reader takes")
}

fn refused(text: &str) -> TokenizerFileError {
    read_tokenizer_file(text.as_bytes()).expect_err("a file the reader refuses")
}

fn field_error(text: &str) -> FieldError {
    match refused(text) {
        TokenizerFileError::Field(error) => error,
        other => panic!("not a field's error: {other}"),
    }
}

fn with(text: &str, from: &str, to: &str) -> String {
    assert!(text.contains(from), "{from:?} in the text");
    text.replacen(from, to, 1)
}

fn token(number: u32) -> TokenId {
    TokenId::new(number)
}

#[test]
fn a_file_like_smollm2s_is_described_as_it_is_written() {
    let file = read(&file_text(VOCABULARY, MERGES));
    assert_eq!(
        file.added_tokens,
        [AddedToken {
            id: token(0),
            content: "<|endoftext|>".into(),
            special: true,
            single_word: false,
            strip_left: false,
            strip_right: false,
            normalized: false,
        }]
    );
    assert!(file.normalizers.is_empty());
    assert_eq!(
        file.pre_tokenizers,
        [
            PreTokenizer::Digits { individual_digits: true },
            PreTokenizer::ByteLevel {
                add_prefix_space: false,
                trim_offsets: true,
                use_regex: true
            },
        ]
    );
    assert!(file.post_processors.is_empty());
    assert_eq!(file.decoders, [Decoder::ByteLevel]);
    assert_eq!(file.model.vocabulary, ["<|endoftext|>", "a", "b", "Ġ", "ab", "Ġab"]);
    assert_eq!(
        file.model.merges,
        [
            Merge { left: token(1), right: token(2), merged: token(4) },
            Merge { left: token(3), right: token(4), merged: token(5) },
        ]
    );
    assert_eq!(file.model.unknown, None);
    assert!(!file.model.fuse_unknown && !file.model.byte_fallback && !file.model.ignore_merges);
}

#[test]
fn merges_may_be_written_as_pairs_and_the_vocabulary_in_any_order() {
    let vocabulary = r#"{"ab": 4, "Ġab": 5, "<|endoftext|>": 0, "b": 2, "a": 1, "Ġ": 3}"#;
    let file = read(&file_text(vocabulary, r#"[["a", "b"], ["Ġ", "ab"]]"#));
    assert_eq!(file.model.vocabulary[4], "ab");
    assert_eq!(file.model.merges[1], Merge { left: token(3), right: token(4), merged: token(5) });
}

#[test]
fn nested_sequences_flatten_in_order() {
    let text = with(
        &file_text(VOCABULARY, MERGES),
        r#""normalizer": null"#,
        r#""normalizer": {"type": "Sequence", "normalizers": [
            {"type": "Prepend", "prepend": "▁"},
            {"type": "Sequence", "normalizers": [{"type": "NFC"}, {"type": "Lowercase"}]},
            {"type": "Replace", "pattern": {"String": " "}, "content": "▁"},
            {"type": "Strip", "strip_left": true, "strip_right": false}
        ]}"#,
    );
    assert_eq!(
        read(&text).normalizers,
        [
            Normalizer::Prepend("▁".into()),
            Normalizer::Nfc,
            Normalizer::Lowercase,
            Normalizer::Replace { pattern: Pattern::String(" ".into()), content: "▁".into() },
            Normalizer::Strip { left: true, right: false },
        ]
    );
}

#[test]
fn every_kind_of_step_the_description_has_is_read() {
    let text = with(
        &file_text(VOCABULARY, MERGES),
        r#""decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true}"#,
        r#""decoder": {"type": "Sequence", "decoders": [
            {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
            {"type": "ByteFallback"},
            {"type": "Fuse"},
            {"type": "Strip", "content": " ", "start": 1, "stop": 0},
            {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "first", "split": false}
        ]}"#,
    );
    let text = with(
        &text,
        r#"{"type": "Digits", "individual_digits": true}"#,
        r#"{"type": "Split", "pattern": {"Regex": "\\s+"}, "behavior": "Isolated", "invert": false},
           {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": true}"#,
    );
    let text = with(
        &text,
        r#""post_processor": null"#,
        r#""post_processor": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": false, "use_regex": true}"#,
    );
    let file = read(&text);
    assert_eq!(
        file.decoders,
        [
            Decoder::Replace { pattern: Pattern::String("▁".into()), content: " ".into() },
            Decoder::ByteFallback,
            Decoder::Fuse,
            Decoder::Strip { content: ' ', start: 1, stop: 0 },
            Decoder::Metaspace {
                replacement: '▁',
                prepend_scheme: PrependScheme::First,
                split: false
            },
        ]
    );
    assert_eq!(
        file.pre_tokenizers[..2],
        [
            PreTokenizer::Split {
                pattern: Pattern::Regex("\\s+".into()),
                behavior: SplitBehavior::Isolated,
                invert: false
            },
            PreTokenizer::Metaspace {
                replacement: '▁',
                prepend_scheme: PrependScheme::Always,
                split: true
            },
        ]
    );
    assert_eq!(file.post_processors, [PostProcessor::ByteLevel { trim_offsets: false }]);
}

#[test]
fn what_the_description_does_not_hold_is_refused_by_field() {
    let base = file_text(VOCABULARY, MERGES);
    let cases = [
        (r#""version": "1.0""#, r#""version": "2.0""#, "version"),
        (r#""truncation": null"#, r#""truncation": {"max_length": 8}"#, "truncation"),
        (r#""padding": null"#, r#""padding": {"length": 8}"#, "padding"),
        (r#""type": "BPE""#, r#""type": "WordPiece""#, "model.type"),
        (r#""dropout": null"#, r#""dropout": 0.1"#, "model.dropout"),
        (
            r#""continuing_subword_prefix": null"#,
            r#""continuing_subword_prefix": "@@""#,
            "model.continuing_subword_prefix",
        ),
        (
            r#""end_of_word_suffix": null"#,
            r#""end_of_word_suffix": "</w>""#,
            "model.end_of_word_suffix",
        ),
        (
            r#""post_processor": null"#,
            r#""post_processor": {"type": "RobertaProcessing"}"#,
            "post_processor.type",
        ),
        (
            r#"{"type": "Digits", "individual_digits": true}"#,
            r#"{"type": "Whitespace"}"#,
            "pre_tokenizer.pretokenizers[0].type",
        ),
        (
            r#""individual_digits": true"#,
            r#""individual_digits": true, "extra": 1"#,
            "pre_tokenizer.pretokenizers[0].extra",
        ),
        (r#""normalizer": null"#, r#""normalizer": {"type": "BertNormalizer"}"#, "normalizer.type"),
    ];
    for (from, to, field) in cases {
        let error = field_error(&with(&base, from, to));
        assert_eq!(error.field, field, "{to}: {error}");
    }
    let text = with(
        &base,
        r#""content": "<|endoftext|>""#,
        r#""content": "<|endoftext|>", "colour": "red""#,
    );
    let error = field_error(&text);
    assert_eq!(
        (error.field.as_str(), error.kind),
        ("added_tokens[0].colour", FieldErrorKind::Unknown)
    );
    let text = with(
        &base,
        r#"{"type": "Digits", "individual_digits": true}"#,
        r#"{"type": "Metaspace", "replacement": "ab", "prepend_scheme": "first", "split": true}"#,
    );
    let error = field_error(&text);
    assert_eq!(error.field, "pre_tokenizer.pretokenizers[0].replacement");
}

#[test]
fn numbers_of_the_vocabulary_must_run_from_zero_without_a_gap_or_repeat() {
    let error = refused(&file_text(r#"{"a": 0, "b": 2}"#, "[]"));
    let TokenizerFileError::Vocabulary { offset, kind } = error else { panic!("{error}") };
    assert_eq!(
        kind,
        VocabularyErrorKind::IdBeyondVocabulary { token: "b".into(), id: 2, count: 2 }
    );
    let text = file_text(r#"{"a": 0, "b": 0}"#, "[]");
    assert!(offset > 0);
    let error = refused(&text);
    let TokenizerFileError::Vocabulary { offset, kind } = error else { panic!("{error}") };
    assert_eq!(kind, VocabularyErrorKind::IdTwice { id: 0, first: "a".into(), second: "b".into() });
    assert_eq!(offset, text.find(r#""b": 0"#).expect("there") as u64);
}

#[test]
fn a_merge_must_be_two_tokens_that_make_a_third() {
    let kind = |merges: &str| match refused(&file_text(VOCABULARY, merges)) {
        TokenizerFileError::Vocabulary { kind, .. } => kind,
        other => panic!("{other}"),
    };
    assert_eq!(kind(r#"["a b", "ab"]"#), VocabularyErrorKind::MergeNotAPair { index: 1 });
    assert_eq!(kind(r#"["a b c"]"#), VocabularyErrorKind::MergeNotAPair { index: 0 });
    assert_eq!(kind(r#"[["a"]]"#), VocabularyErrorKind::MergeNotAPair { index: 0 });
    assert_eq!(kind("[3]"), VocabularyErrorKind::MergeNotAPair { index: 0 });
    assert_eq!(
        kind(r#"["a x"]"#),
        VocabularyErrorKind::MergeOfUnknownToken { index: 0, token: "x".into() }
    );
    assert_eq!(
        kind(r#"["b a"]"#),
        VocabularyErrorKind::MergeMakesNoToken { index: 0, merged: "ba".into() }
    );
}

#[test]
fn an_added_token_must_agree_with_the_vocabulary_and_the_unknown_token_be_one() {
    let text = with(&file_text(VOCABULARY, MERGES), r#""id": 0"#, r#""id": 1"#);
    let error = refused(&text);
    assert!(matches!(
        error,
        TokenizerFileError::Vocabulary {
            kind: VocabularyErrorKind::AddedTokenDiffers { id: 1, .. },
            ..
        }
    ));
    // An added token beyond the vocabulary extends it.
    let text = with(
        &file_text(VOCABULARY, MERGES),
        r#""id": 0, "content": "<|endoftext|>""#,
        r#""id": 6, "content": "<|im_start|>""#,
    );
    assert_eq!(read(&text).added_tokens[0].id, token(6));
    let text = with(&file_text(VOCABULARY, MERGES), r#""unk_token": null"#, r#""unk_token": "a""#);
    assert_eq!(read(&text).model.unknown, Some(token(1)));
    let text =
        with(&file_text(VOCABULARY, MERGES), r#""unk_token": null"#, r#""unk_token": "<unk>""#);
    assert!(matches!(
        refused(&text),
        TokenizerFileError::Vocabulary {
            kind: VocabularyErrorKind::UnknownTokenNotInVocabulary { .. },
            ..
        }
    ));
}

#[test]
fn a_tokenizer_error_says_what_and_where_in_words() {
    let text = file_text(r#"{"a": 0, "b": 0}"#, "[]");
    let offset = text.find(r#""b": 0"#).expect("there");
    assert_eq!(
        refused(&text).to_string(),
        format!("tokenizer.json: at byte {offset}, the tokens \"a\" and \"b\" both have number 0")
    );
    let text = file_text(VOCABULARY, r#"["b a"]"#);
    let offset = text.find(r#""b a""#).expect("there");
    assert_eq!(
        refused(&text).to_string(),
        format!("tokenizer.json: at byte {offset}, merge 0 makes \"ba\", which is no token")
    );
    assert!(refused("{").to_string().starts_with("tokenizer.json is not JSON: at byte 1,"));
}

#[test]
fn a_split_behavior_and_a_prepend_scheme_have_names_that_read_back() {
    for behavior in SplitBehavior::ALL {
        assert_eq!(behavior.name().parse::<SplitBehavior>(), Ok(behavior));
    }
    for scheme in PrependScheme::ALL {
        assert_eq!(scheme.name().parse::<PrependScheme>(), Ok(scheme));
    }
}

/// `BitNet`'s steps after encoding, the added token of [`file_text`] put
/// first: a byte-level step and a template.
const TEMPLATE: &str = r#""post_processor": {"type": "Sequence", "processors": [
    {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": false, "use_regex": true},
    {"type": "TemplateProcessing",
     "single": [{"SpecialToken": {"id": "<|endoftext|>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}],
     "pair": [{"SpecialToken": {"id": "<|endoftext|>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}, {"SpecialToken": {"id": "<|endoftext|>", "type_id": 1}}, {"Sequence": {"id": "B", "type_id": 1}}],
     "special_tokens": {"<|endoftext|>": {"id": "<|endoftext|>", "ids": [0], "tokens": ["<|endoftext|>"]}}}
  ]}"#;

/// The single template of [`TEMPLATE`].
const SINGLE: &str = r#""single": [{"SpecialToken": {"id": "<|endoftext|>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}]"#;

/// [`file_text`] with the steps after encoding of [`TEMPLATE`].
fn templated() -> String {
    with(&file_text(VOCABULARY, MERGES), r#""post_processor": null"#, TEMPLATE)
}

#[test]
fn a_template_that_puts_one_special_token_first_is_read_and_its_pair_passed_over() {
    let file = read(&templated());
    assert_eq!(
        file.post_processors,
        [
            PostProcessor::ByteLevel { trim_offsets: false },
            PostProcessor::Template { name: "<|endoftext|>".into(), id: token(0) },
        ]
    );
    // The type ids mark segments, and a pair is never encoded here.
    let marked = with(
        &templated(),
        r#""type_id": 1}}, {"Sequence": {"id": "B""#,
        r#""type_id": 7}}, {"Sequence": {"id": "B""#,
    );
    assert_eq!(read(&marked).post_processors, file.post_processors);
}

#[test]
fn a_template_of_another_shape_is_refused_with_its_place() {
    let template = "post_processor.processors[1]";
    let special = |id: &str| format!(r#"{{"SpecialToken": {{"id": "{id}", "type_id": 0}}}}"#);
    let sequence = |id: &str| format!(r#"{{"Sequence": {{"id": "{id}", "type_id": 0}}}}"#);
    let single = |pieces: &[String]| format!(r#""single": [{}]"#, pieces.join(", "));
    let filed = r#"{"id": "<|endoftext|>", "ids": [0], "tokens": ["<|endoftext|>"]}"#;
    let end = || special("<|endoftext|>");
    let cases: [(&str, String, String, FieldErrorKind); 14] = [
        (SINGLE, single(&[sequence("A"), end()]), "single".into(), unsupported()),
        (SINGLE, single(&[end(), sequence("A"), end()]), "single".into(), unsupported()),
        (SINGLE, single(&[end(), sequence("B")]), "single".into(), unsupported()),
        (SINGLE, single(&[sequence("A")]), "single".into(), unsupported()),
        (SINGLE, single(&[end(), sequence("C")]), "single[1].Sequence.id".into(), unsupported()),
        (
            SINGLE,
            single(&[special("<|other|>"), sequence("A")]),
            "single[0].SpecialToken.id".into(),
            unsupported(),
        ),
        (
            r#"{"SpecialToken": {"id": "<|endoftext|>", "type_id": 1}}"#,
            special("<|other|>"),
            "pair[2].SpecialToken.id".into(),
            unsupported(),
        ),
        (SINGLE, single(&[end(), r#"{"Text": "A"}"#.into()]), "single[1]".into(), unsupported()),
        (
            SINGLE,
            single(&[r#"{"SpecialToken": {"id": "<|endoftext|>", "type_id": "0"}}"#.into()]),
            "single[0].SpecialToken.type_id".into(),
            FieldErrorKind::WrongKind { expected: Kind::Number, found: Kind::String },
        ),
        (
            filed,
            r#"{"id": "<|endoftext|>", "ids": [0, 1], "tokens": ["<|endoftext|>", "a"]}"#.into(),
            "special_tokens.<|endoftext|>.ids".into(),
            unsupported(),
        ),
        (
            filed,
            r#"{"id": "<|end|>", "ids": [0], "tokens": ["<|endoftext|>"]}"#.into(),
            "special_tokens.<|endoftext|>.id".into(),
            unsupported(),
        ),
        (
            filed,
            r#"{"id": "<|endoftext|>", "ids": [0], "tokens": []}"#.into(),
            "special_tokens.<|endoftext|>.tokens".into(),
            unsupported(),
        ),
        (
            r#""pair": ["#,
            r#""extra": 1, "pair": ["#.into(),
            "extra".into(),
            FieldErrorKind::Unknown,
        ),
        (r#""pair": ["#, r#""couple": ["#.into(), "pair".into(), FieldErrorKind::Missing),
    ];
    for (from, to, field, kind) in cases {
        let error = field_error(&with(&templated(), from, &to));
        let kind = match (error.kind.clone(), kind) {
            (FieldErrorKind::Unsupported { .. }, FieldErrorKind::Unsupported { .. }) => true,
            (found, expected) => found == expected,
        };
        assert_eq!(error.field, format!("{template}.{field}"), "{to}: {error}");
        assert!(kind, "{to}: {error}");
    }
}

/// A value refused as unsupported: the test compares only the kind of
/// the error, not what was found and what is supported.
fn unsupported() -> FieldErrorKind {
    FieldErrorKind::Unsupported { found: String::new(), supported: "" }
}
