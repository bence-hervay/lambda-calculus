//! A model's `config.json`: the sizes and constants of a
//! `LlamaForCausalLM`, every field accounted for.

use super::config_error::ConfigError;
use super::config_fields;
use super::fields::Fields;
use crate::json::{self, ParseOptions};
use crate::model::{Constants, Shape, TokenId};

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
    config_fields::architecture(&mut fields, ARCHITECTURE, "[\"LlamaForCausalLM\"]")?;
    config_fields::fixed(&mut fields, &FIXED)?;
    config_fields::unset(&mut fields, &["attention_bias", "mlp_bias", "rope_interleaved"])?;
    let shape = config_fields::shape(&mut fields)?;
    let constants = config_fields::constants(&mut fields, Some(Constants::LLAMA.rotary_base))?;
    let tied_embeddings = fields.boolean_or("tie_word_embeddings", false)?;
    let (beginning, ends) = config_fields::special_tokens(&mut fields, &shape)?;
    for key in config_fields::PASSED_OVER {
        fields.ignore(key);
    }
    fields.ignore("is_llama_config");
    fields.finish()?;
    Ok(LlamaConfig { shape, constants, tied_embeddings, beginning, ends })
}
