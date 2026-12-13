//! The fields a `config.json` of Hugging Face shares across the
//! architectures this crate reads: the architecture's name, the sizes, the
//! constants of normalisation and rotary positions, the special tokens,
//! and fields that must have one value or be passed over.

use super::config_error::ConfigError;
use super::field_error::FieldError;
use super::fields::{self, Fields};
use crate::json::{self, Kind, Value};
use crate::model::{Constants, Shape, Sizes, TokenId};

/// The fields that say nothing about the computation, read only to be
/// passed over, whatever the architecture.
pub(super) const PASSED_OVER: [&str; 7] = [
    "initializer_range",
    "torch_dtype",
    "transformers_version",
    "use_cache",
    "attention_dropout",
    "pad_token_id",
    "_name_or_path",
];

/// Checks that `architectures` names `name` alone, `words` saying so.
pub(super) fn architecture(
    fields: &mut Fields<'_>,
    name: &str,
    words: &'static str,
) -> Result<(), FieldError> {
    let value = fields.required("architectures")?;
    let path = fields.path("architectures");
    let names = value.as_array().ok_or_else(|| fields::wrong_kind(&path, value, Kind::Array))?;
    match names {
        [only] if only.as_str() == Some(name) => Ok(()),
        _ => Err(fields::unsupported(&path, value, words)),
    }
}

/// Checks each field of `fixed` that is there against the one value the
/// reader takes: the field, that value as JSON, and the value in words.
pub(super) fn fixed(
    fields: &mut Fields<'_>,
    fixed: &[(&str, &str, &'static str)],
) -> Result<(), FieldError> {
    for &(key, expected, words) in fixed {
        let expected = json::parse(expected.as_bytes()).expect("a constant of JSON");
        if let Some(value) = fields.optional(key)
            && *value != expected
        {
            return Err(fields::unsupported(&fields.path(key), value, words));
        }
    }
    Ok(())
}

/// Checks that each of the boolean fields `keys` is false or absent.
pub(super) fn unset(fields: &mut Fields<'_>, keys: &[&str]) -> Result<(), FieldError> {
    for &key in keys {
        if fields.boolean_or(key, false)? {
            let value = fields.optional(key).expect("just read");
            return Err(fields::unsupported(&fields.path(key), value, "false"));
        }
    }
    Ok(())
}

/// The shape the sizes give: `hidden_size`, `intermediate_size`,
/// `num_hidden_layers`, `num_attention_heads`, `num_key_value_heads` (the
/// heads if absent), `vocab_size` and `max_position_embeddings`, with
/// `head_dim`, if there, the width over the heads.
pub(super) fn shape(fields: &mut Fields<'_>) -> Result<Shape, ConfigError> {
    let heads = fields.count("num_attention_heads")?;
    let sizes = Sizes {
        width: fields.count("hidden_size")?,
        hidden: fields.count("intermediate_size")?,
        layers: fields.count("num_hidden_layers")?,
        heads,
        key_value_heads: match fields.optional("num_key_value_heads") {
            Some(value) => fields::count(&fields.path("num_key_value_heads"), value)?,
            None => heads,
        },
        vocabulary: fields.count("vocab_size")?,
        context: fields.count("max_position_embeddings")?,
    };
    let shape = Shape::new(sizes)?;
    if let Some(value) = fields.present("head_dim") {
        let path = fields.path("head_dim");
        if fields::count(&path, value)? != shape.head_width() {
            return Err(fields::unsupported(&path, value, "the width over the heads").into());
        }
    }
    Ok(shape)
}

/// `rms_norm_eps` and `rope_theta`, each the `f32` nearest the decimal the
/// file writes; `rope_theta` is `default_rotary_base` if absent, and must
/// be there if that is `None`.
pub(super) fn constants(
    fields: &mut Fields<'_>,
    default_rotary_base: Option<f32>,
) -> Result<Constants, FieldError> {
    let norm_epsilon = fields.float("rms_norm_eps")?;
    let rotary_base = match (fields.optional("rope_theta"), default_rotary_base) {
        (Some(value), _) => fields::float(&fields.path("rope_theta"), value)?,
        (None, Some(base)) => base,
        (None, None) => fields.float("rope_theta")?,
    };
    Ok(Constants { norm_epsilon, rotary_base })
}

/// `bos_token_id`, the token that begins a sequence if any, and
/// `eos_token_id`, the tokens that end one: a number or a list.
pub(super) fn special_tokens(
    fields: &mut Fields<'_>,
    shape: &Shape,
) -> Result<(Option<TokenId>, Vec<TokenId>), FieldError> {
    let beginning = match fields.present("bos_token_id") {
        Some(value) => Some(token(&fields.path("bos_token_id"), value, shape)?),
        None => None,
    };
    let ends = match fields.present("eos_token_id") {
        Some(value) => tokens(&fields.path("eos_token_id"), value, shape)?,
        None => Vec::new(),
    };
    Ok((beginning, ends))
}

/// The token `value` at `path` names, which must be in the vocabulary.
fn token(path: &str, value: &Value, shape: &Shape) -> Result<TokenId, FieldError> {
    let number = fields::count(path, value)?;
    match u32::try_from(number) {
        Ok(number) if (number as usize) < shape.vocabulary() => Ok(TokenId::new(number)),
        _ => Err(fields::out_of_range(path, value, "a token of the vocabulary")),
    }
}

/// The tokens `value` at `path` names: one number or a list of them.
fn tokens(path: &str, value: &Value, shape: &Shape) -> Result<Vec<TokenId>, FieldError> {
    match value.as_array() {
        Some(values) => values
            .iter()
            .enumerate()
            .map(|(index, value)| token(&format!("{path}[{index}]"), value, shape))
            .collect(),
        None => Ok(vec![token(path, value, shape)?]),
    }
}
