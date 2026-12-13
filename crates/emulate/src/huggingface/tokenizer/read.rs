//! Reading a `tokenizer.json` into its description, every field accounted
//! for and the vocabulary checked against the merges and added tokens.

use std::collections::HashMap;

use super::description::{
    AddedToken, Bpe, Decoder, Merge, Normalizer, Pattern, PostProcessor, PreTokenizer,
    PrependScheme, SplitBehavior, TokenizerFile,
};
use super::error::{TokenizerFileError, VocabularyErrorKind};
use crate::huggingface::field_error::FieldError;
use crate::huggingface::fields::{self, Fields};
use crate::json::{self, Kind, ParseOptions, Value};
use crate::model::TokenId;

/// Reads `text` as a `tokenizer.json` with the default limits of JSON.
///
/// # Errors
///
/// As [`read_tokenizer_file_with`].
pub fn read_tokenizer_file(text: &[u8]) -> Result<TokenizerFile, TokenizerFileError> {
    read_tokenizer_file_with(text, ParseOptions::default())
}

/// Reads `text` as a `tokenizer.json` of version 1.0 with a BPE model.
///
/// # Errors
///
/// Fails if the text is not JSON within `options`; if a field is missing,
/// unknown or of the wrong kind, or asks for what the description does not
/// hold (truncation, padding, dropout, a subword prefix or suffix, a model
/// other than BPE, a step of a type it does not know); if the numbers of
/// the vocabulary do not run from zero without a gap or repeat; if a merge
/// is not two tokens whose strings together are a token; if an added token
/// has the number of another string of the vocabulary; or if the unknown
/// token is no token.
pub fn read_tokenizer_file_with(
    text: &[u8],
    options: ParseOptions,
) -> Result<TokenizerFile, TokenizerFileError> {
    let value = json::parse_with(text, options)?;
    let mut fields = Fields::new("", &value)?;
    let version = fields.required("version")?;
    if version.as_str() != Some("1.0") {
        return Err(fields::unsupported("version", version, "\"1.0\"").into());
    }
    fields.null("truncation")?;
    fields.null("padding")?;
    let added_tokens = read_added_tokens(fields.required("added_tokens")?)?;
    let normalizers =
        sequence(fields.optional("normalizer"), "normalizer", "normalizers", normalizer)?;
    let pre_tokenizers = sequence(
        fields.optional("pre_tokenizer"),
        "pre_tokenizer",
        "pretokenizers",
        pre_tokenizer,
    )?;
    let post_processors = sequence(
        fields.optional("post_processor"),
        "post_processor",
        "processors",
        post_processor,
    )?;
    let decoders = sequence(fields.optional("decoder"), "decoder", "decoders", decoder)?;
    let model = read_bpe(fields.required("model")?)?;
    fields.finish()?;
    for (token, value) in added_tokens.iter().zip(fields_values(&value, "added_tokens")) {
        if let Some(string) = model.vocabulary.get(token.id.index())
            && *string != token.content
        {
            return Err(TokenizerFileError::Vocabulary {
                offset: value.offset,
                kind: VocabularyErrorKind::AddedTokenDiffers {
                    id: token.id.get(),
                    content: token.content.clone(),
                    vocabulary: string.clone(),
                },
            });
        }
    }
    Ok(TokenizerFile {
        added_tokens,
        normalizers,
        pre_tokenizers,
        model,
        post_processors,
        decoders,
    })
}

/// The elements of the array at field `key` of the object `value`, which
/// the reader has checked.
fn fields_values<'a>(value: &'a Value, key: &str) -> &'a [Value] {
    value.as_object().and_then(|object| object.get(key)).and_then(Value::as_array).unwrap_or(&[])
}

/// The array `value` at `path`.
fn array<'a>(path: &str, value: &'a Value) -> Result<&'a [Value], FieldError> {
    value.as_array().ok_or_else(|| fields::wrong_kind(path, value, Kind::Array))
}

/// A token's number, `value` at `path`.
fn token_id(path: &str, value: &Value) -> Result<TokenId, FieldError> {
    let number = fields::count(path, value)?;
    u32::try_from(number)
        .map(TokenId::new)
        .map_err(|_| fields::out_of_range(path, value, "a token's number"))
}

fn read_added_tokens(value: &Value) -> Result<Vec<AddedToken>, FieldError> {
    array("added_tokens", value)?
        .iter()
        .enumerate()
        .map(|(index, value)| {
            let path = format!("added_tokens[{index}]");
            let mut fields = Fields::new(&path, value)?;
            let id_value = fields.required("id")?;
            let token = AddedToken {
                id: token_id(&fields.path("id"), id_value)?,
                content: fields.string("content")?.to_owned(),
                special: fields.boolean("special")?,
                single_word: fields.boolean("single_word")?,
                strip_left: fields.boolean("lstrip")?,
                strip_right: fields.boolean("rstrip")?,
                normalized: fields.boolean("normalized")?,
            };
            fields.finish()?;
            Ok(token)
        })
        .collect()
}

/// The steps of `value` at `path`, a step or a `Sequence` of steps under
/// `key`, flattened in order; none if it is absent or `null`. Each step is
/// read by `read`, from its type and its fields.
fn sequence<T>(
    value: Option<&Value>,
    path: &str,
    key: &str,
    read: fn(&str, &Value, &mut Fields<'_>) -> Result<T, FieldError>,
) -> Result<Vec<T>, FieldError> {
    let mut steps = Vec::new();
    let mut pending: Vec<(&Value, String)> = match value {
        Some(value) if !value.is_null() => vec![(value, path.to_owned())],
        _ => Vec::new(),
    };
    while let Some((value, path)) = pending.pop() {
        let mut fields = Fields::new(&path, value)?;
        let kind = fields.required("type")?;
        let type_path = fields.path("type");
        let name = fields::string(&type_path, kind)?;
        if name == "Sequence" {
            let list = fields.required(key)?;
            let list = array(&fields.path(key), list)?;
            fields.finish()?;
            for (index, step) in list.iter().enumerate().rev() {
                pending.push((step, format!("{path}.{key}[{index}]")));
            }
        } else {
            steps.push(read(&type_path, kind, &mut fields)?);
            fields.finish()?;
        }
    }
    Ok(steps)
}

/// A pattern: an object of one field, `String` or `Regex`.
fn pattern(fields: &mut Fields<'_>) -> Result<Pattern, FieldError> {
    let value = fields.required("pattern")?;
    let path = fields.path("pattern");
    let mut pattern = Fields::new(&path, value)?;
    let result = match (pattern.optional("String"), pattern.optional("Regex")) {
        (Some(text), None) => {
            Pattern::String(fields::string(&pattern.path("String"), text)?.to_owned())
        }
        (None, Some(text)) => {
            Pattern::Regex(fields::string(&pattern.path("Regex"), text)?.to_owned())
        }
        _ => return Err(fields::unsupported(&path, value, "{\"String\": …} or {\"Regex\": …}")),
    };
    pattern.finish()?;
    Ok(result)
}

/// The one character of field `key`.
fn character(fields: &mut Fields<'_>, key: &str) -> Result<char, FieldError> {
    let value = fields.required(key)?;
    let path = fields.path(key);
    let text = fields::string(&path, value)?;
    let mut characters = text.chars();
    match (characters.next(), characters.next()) {
        (Some(character), None) => Ok(character),
        _ => Err(fields::unsupported(&path, value, "one character")),
    }
}

/// A value of a named option, field `key`.
fn named<T: std::str::FromStr>(
    fields: &mut Fields<'_>,
    key: &str,
    supported: &'static str,
) -> Result<T, FieldError> {
    let value = fields.required(key)?;
    let path = fields.path(key);
    fields::string(&path, value)?.parse().map_err(|_| fields::unsupported(&path, value, supported))
}

/// Type-checks the booleans `keys`, if there, which say nothing the
/// description keeps.
fn passed_over_booleans(fields: &mut Fields<'_>, keys: &[&str]) -> Result<(), FieldError> {
    for key in keys {
        if let Some(value) = fields.optional(key) {
            fields::boolean(&fields.path(key), value)?;
        }
    }
    Ok(())
}

fn normalizer(path: &str, kind: &Value, fields: &mut Fields<'_>) -> Result<Normalizer, FieldError> {
    Ok(match kind.as_str().unwrap_or_default() {
        "NFC" => Normalizer::Nfc,
        "NFD" => Normalizer::Nfd,
        "NFKC" => Normalizer::Nfkc,
        "NFKD" => Normalizer::Nfkd,
        "Lowercase" => Normalizer::Lowercase,
        "Prepend" => Normalizer::Prepend(fields.string("prepend")?.to_owned()),
        "Replace" => Normalizer::Replace {
            pattern: pattern(fields)?,
            content: fields.string("content")?.to_owned(),
        },
        "Strip" => Normalizer::Strip {
            left: fields.boolean("strip_left")?,
            right: fields.boolean("strip_right")?,
        },
        _ => {
            return Err(fields::unsupported(
                path,
                kind,
                "NFC, NFD, NFKC, NFKD, Lowercase, Prepend, Replace, Strip or Sequence",
            ));
        }
    })
}

fn pre_tokenizer(
    path: &str,
    kind: &Value,
    fields: &mut Fields<'_>,
) -> Result<PreTokenizer, FieldError> {
    Ok(match kind.as_str().unwrap_or_default() {
        "ByteLevel" => PreTokenizer::ByteLevel {
            add_prefix_space: fields.boolean("add_prefix_space")?,
            trim_offsets: fields.boolean("trim_offsets")?,
            use_regex: fields.boolean("use_regex")?,
        },
        "Digits" => {
            PreTokenizer::Digits { individual_digits: fields.boolean("individual_digits")? }
        }
        "Split" => PreTokenizer::Split {
            pattern: pattern(fields)?,
            behavior: named::<SplitBehavior>(
                fields,
                "behavior",
                "Removed, Isolated, MergedWithPrevious, MergedWithNext or Contiguous",
            )?,
            invert: fields.boolean("invert")?,
        },
        "Metaspace" => PreTokenizer::Metaspace {
            replacement: character(fields, "replacement")?,
            prepend_scheme: named::<PrependScheme>(
                fields,
                "prepend_scheme",
                "first, never or always",
            )?,
            split: fields.boolean("split")?,
        },
        _ => {
            return Err(fields::unsupported(
                path,
                kind,
                "ByteLevel, Digits, Split, Metaspace or Sequence",
            ));
        }
    })
}

fn post_processor(
    path: &str,
    kind: &Value,
    fields: &mut Fields<'_>,
) -> Result<PostProcessor, FieldError> {
    match kind.as_str().unwrap_or_default() {
        "ByteLevel" => {
            passed_over_booleans(fields, &["add_prefix_space", "use_regex"])?;
            Ok(PostProcessor::ByteLevel { trim_offsets: fields.boolean("trim_offsets")? })
        }
        _ => Err(fields::unsupported(path, kind, "ByteLevel or Sequence")),
    }
}

fn decoder(path: &str, kind: &Value, fields: &mut Fields<'_>) -> Result<Decoder, FieldError> {
    Ok(match kind.as_str().unwrap_or_default() {
        "ByteLevel" => {
            passed_over_booleans(fields, &["add_prefix_space", "trim_offsets", "use_regex"])?;
            Decoder::ByteLevel
        }
        "ByteFallback" => Decoder::ByteFallback,
        "Fuse" => Decoder::Fuse,
        "Replace" => Decoder::Replace {
            pattern: pattern(fields)?,
            content: fields.string("content")?.to_owned(),
        },
        "Strip" => Decoder::Strip {
            content: character(fields, "content")?,
            start: fields.count("start")?,
            stop: fields.count("stop")?,
        },
        "Metaspace" => Decoder::Metaspace {
            replacement: character(fields, "replacement")?,
            prepend_scheme: named::<PrependScheme>(
                fields,
                "prepend_scheme",
                "first, never or always",
            )?,
            split: fields.boolean("split")?,
        },
        _ => {
            return Err(fields::unsupported(
                path,
                kind,
                "ByteLevel, ByteFallback, Fuse, Replace, Strip, Metaspace or Sequence",
            ));
        }
    })
}

fn read_bpe(value: &Value) -> Result<Bpe, TokenizerFileError> {
    let mut fields = Fields::new("model", value)?;
    let kind = fields.required("type")?;
    if kind.as_str() != Some("BPE") {
        return Err(fields::unsupported(&fields.path("type"), kind, "\"BPE\"").into());
    }
    fields.null("dropout")?;
    fields.null("continuing_subword_prefix")?;
    fields.null("end_of_word_suffix")?;
    let fuse_unknown = fields.boolean("fuse_unk")?;
    let byte_fallback = fields.boolean("byte_fallback")?;
    let ignore_merges = fields.boolean_or("ignore_merges", false)?;
    let unknown_value = fields.present("unk_token");
    let unknown_path = fields.path("unk_token");
    let unknown_name =
        unknown_value.map(|value| fields::string(&unknown_path, value)).transpose()?;
    let vocabulary = read_vocabulary(fields.required("vocab")?)?;
    let numbers: HashMap<&str, TokenId> = vocabulary
        .iter()
        .enumerate()
        .map(|(id, token)| (token.as_str(), TokenId::new(id as u32)))
        .collect();
    let unknown = match (unknown_name, unknown_value) {
        (Some(name), Some(value)) => {
            Some(*numbers.get(name).ok_or_else(|| TokenizerFileError::Vocabulary {
                offset: value.offset,
                kind: VocabularyErrorKind::UnknownTokenNotInVocabulary { token: name.to_owned() },
            })?)
        }
        _ => None,
    };
    let merges = read_merges(fields.required("merges")?, &vocabulary, &numbers)?;
    fields.finish()?;
    Ok(Bpe { vocabulary, merges, unknown, fuse_unknown, byte_fallback, ignore_merges })
}

/// The vocabulary: an object of tokens and their numbers, which must run
/// from zero without a gap or a repeat.
fn read_vocabulary(value: &Value) -> Result<Vec<String>, TokenizerFileError> {
    let object =
        value.as_object().ok_or_else(|| fields::wrong_kind("model.vocab", value, Kind::Object))?;
    let count = object.len();
    let mut slots: Vec<Option<&str>> = vec![None; count];
    for member in object.members() {
        let path = format!("model.vocab.{}", member.key);
        let id = fields::count(&path, &member.value)?;
        let beyond = || TokenizerFileError::Vocabulary {
            offset: member.value.offset,
            kind: VocabularyErrorKind::IdBeyondVocabulary {
                token: member.key.clone(),
                id: id as u64,
                count,
            },
        };
        if id >= count || u32::try_from(id).is_err() {
            return Err(beyond());
        }
        if let Some(first) = slots[id] {
            return Err(TokenizerFileError::Vocabulary {
                offset: member.key_offset,
                kind: VocabularyErrorKind::IdTwice {
                    id: id as u32,
                    first: first.to_owned(),
                    second: member.key.clone(),
                },
            });
        }
        slots[id] = Some(&member.key);
    }
    // No number repeats and none reaches the count, so every slot is full.
    Ok(slots.into_iter().map(|slot| slot.expect("every number taken").to_owned()).collect())
}

/// The merges: each `"left right"` or `["left", "right"]`, two tokens
/// whose strings together are a token.
fn read_merges(
    value: &Value,
    vocabulary: &[String],
    numbers: &HashMap<&str, TokenId>,
) -> Result<Vec<Merge>, TokenizerFileError> {
    let error = |offset, kind| TokenizerFileError::Vocabulary { offset, kind };
    array("model.merges", value)?
        .iter()
        .enumerate()
        .map(|(index, merge)| {
            let not_a_pair = || error(merge.offset, VocabularyErrorKind::MergeNotAPair { index });
            let (left, right) = match (merge.as_str(), merge.as_array()) {
                (Some(text), None) => {
                    let mut parts = text.split(' ');
                    match (parts.next(), parts.next(), parts.next()) {
                        (Some(left), Some(right), None) => (left, right),
                        _ => return Err(not_a_pair()),
                    }
                }
                (None, Some([left, right])) => match (left.as_str(), right.as_str()) {
                    (Some(left), Some(right)) => (left, right),
                    _ => return Err(not_a_pair()),
                },
                _ => return Err(not_a_pair()),
            };
            let number = |token: &str| {
                numbers.get(token).copied().ok_or_else(|| {
                    let kind =
                        VocabularyErrorKind::MergeOfUnknownToken { index, token: token.to_owned() };
                    error(merge.offset, kind)
                })
            };
            let (left, right) = (number(left)?, number(right)?);
            let joined = format!("{}{}", vocabulary[left.index()], vocabulary[right.index()]);
            let merged = numbers.get(joined.as_str()).copied().ok_or_else(|| {
                error(
                    merge.offset,
                    VocabularyErrorKind::MergeMakesNoToken { index, merged: joined.clone() },
                )
            })?;
            Ok(Merge { left, right, merged })
        })
        .collect()
}
