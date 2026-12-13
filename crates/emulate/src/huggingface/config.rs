//! A model's `config.json`: the sizes and constants of a
//! `LlamaForCausalLM`, every field accounted for.

use super::config_error::ConfigError;
use super::field_error::FieldError;
use super::fields::{self, Fields};
use crate::json::{self, Kind, ParseOptions, Value};
use crate::model::{Constants, Shape, Sizes, TokenId};

/// The architecture the reader is built for.
pub const ARCHITECTURE: &str = "LlamaForCausalLM";

/// What a `config.json` of a `LlamaForCausalLM` says.
///
/// The reader takes every field it knows the meaning of and refuses every
/// other: a field that changes what the model computes is either read
/// here or refused, never ignored. The fields that say nothing about the
/// computation (`initializer_range`, `torch_dtype`, `transformers_version`,
/// `use_cache`, `attention_dropout`, `pad_token_id`, `is_llama_config`,
/// `_name_or_path`) are passed over.
#[derive(Clone, PartialEq, Debug)]
pub struct LlamaConfig {
    /// The sizes: `hidden_size`, `intermediate_size`, `num_hidden_layers`,
    /// `num_attention_heads`, `num_key_value_heads` (the heads if absent),
    /// `vocab_size` and `max_position_embeddings`.
    pub shape: Shape,
    /// `rms_norm_eps` and `rope_theta` (10,000 if absent), each the `f32`
    /// nearest the decimal the file writes.
    pub constants: Constants,
    /// `tie_word_embeddings` (false if absent): whether the classifier is
    /// the embedding.
    pub tied_embeddings: bool,
    /// `bos_token_id`: the token that begins a sequence, if any.
    pub beginning: Option<TokenId>,
    /// `eos_token_id`: the tokens that end one, a number or a list.
    pub ends: Vec<TokenId>,
}

/// What the reader takes of the fields that must have one value: the
/// field, its value, and that value in words.
const FIXED: [(&str, &str, &str); 4] = [
    ("hidden_act", r#""silu""#, "\"silu\""),
    ("rope_scaling", "null", "null"),
    ("pretraining_tp", "1", "1"),
    ("model_type", r#""llama""#, "\"llama\""),
];

/// The fields read only to be passed over.
const PASSED_OVER: [&str; 8] = [
    "initializer_range",
    "torch_dtype",
    "transformers_version",
    "use_cache",
    "attention_dropout",
    "pad_token_id",
    "is_llama_config",
    "_name_or_path",
];

/// Reads `text` as a `config.json` with the default limits of JSON.
///
/// # Errors
///
/// As [`read_config_with`].
pub fn read_config(text: &[u8]) -> Result<LlamaConfig, ConfigError> {
    read_config_with(text, ParseOptions::default())
}

/// Reads `text` as the `config.json` of a `LlamaForCausalLM`.
///
/// # Errors
///
/// Fails if the text is not JSON within `options`; if a field is missing,
/// unknown, of the wrong kind, or asks for what the forward pass does not
/// do (biases, an activation other than `silu`, scaled or interleaved rotary
/// positions, a head width other than the width over the heads); or if the
/// sizes make no model.
pub fn read_config_with(text: &[u8], options: ParseOptions) -> Result<LlamaConfig, ConfigError> {
    let value = json::parse_with(text, options)?;
    let mut fields = Fields::new("", &value)?;
    architecture(&mut fields)?;
    for (key, expected, words) in FIXED {
        let expected = json::parse(expected.as_bytes()).expect("a constant of JSON");
        if let Some(value) = fields.optional(key)
            && *value != expected
        {
            return Err(fields::unsupported(&fields.path(key), value, words).into());
        }
    }
    for key in ["attention_bias", "mlp_bias", "rope_interleaved"] {
        if fields.boolean_or(key, false)? {
            let value = fields.optional(key).expect("just read");
            return Err(fields::unsupported(&fields.path(key), value, "false").into());
        }
    }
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
    let norm_epsilon = fields.float("rms_norm_eps")?;
    let rotary_base = match fields.optional("rope_theta") {
        Some(value) => fields::float(&fields.path("rope_theta"), value)?,
        None => Constants::LLAMA.rotary_base,
    };
    let tied_embeddings = fields.boolean_or("tie_word_embeddings", false)?;
    let beginning = match fields.present("bos_token_id") {
        Some(value) => Some(token(&fields.path("bos_token_id"), value, &shape)?),
        None => None,
    };
    let ends = match fields.present("eos_token_id") {
        Some(value) => tokens(&fields.path("eos_token_id"), value, &shape)?,
        None => Vec::new(),
    };
    for key in PASSED_OVER {
        fields.ignore(key);
    }
    fields.finish()?;
    Ok(LlamaConfig {
        shape,
        constants: Constants { norm_epsilon, rotary_base },
        tied_embeddings,
        beginning,
        ends,
    })
}

/// Checks that `architectures` names the one architecture the reader is
/// built for.
fn architecture(fields: &mut Fields<'_>) -> Result<(), FieldError> {
    let value = fields.required("architectures")?;
    let path = fields.path("architectures");
    let names = value.as_array().ok_or_else(|| fields::wrong_kind(&path, value, Kind::Array))?;
    match names {
        [name] if name.as_str() == Some(ARCHITECTURE) => Ok(()),
        _ => Err(fields::unsupported(&path, value, "[\"LlamaForCausalLM\"]")),
    }
}

/// The token `value` at `path` names, which must be in the vocabulary.
fn token(path: &str, value: &Value, shape: &Shape) -> Result<TokenId, FieldError> {
    let number = fields::count(path, value)?;
    match u32::try_from(number) {
        Ok(number) if number_in_vocabulary(number, shape) => Ok(TokenId::new(number)),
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

fn number_in_vocabulary(number: u32, shape: &Shape) -> bool {
    (number as usize) < shape.vocabulary()
}
