//! The `config.json` of a `BitNetForCausalLM`, every field accounted for.

use super::super::config_error::ConfigError;
use super::super::config_fields;
use super::super::field_error::FieldError;
use super::super::fields::{self, Fields};
use crate::json::{self, Kind, ParseOptions};
use crate::model::{Constants, Shape, TokenId};

/// The architecture the reader is built for.
pub const ARCHITECTURE: &str = "BitNetForCausalLM";

/// What a `config.json` of a `BitNetForCausalLM` says.
///
/// The reader takes every field it knows the meaning of and refuses every
/// other, as [`read_config`](super::super::read_config) does for a Llama.
/// What a `BitNet` must be is checked rather than kept: the activation
/// `relu2`, tied embeddings, and the packed weights of the offline
/// quantisation (`quantization_config` with `quant_method` `bitnet`,
/// `linear_class` `autobitlinear` and `quantization_mode` `offline`). Two
/// fields are accepted for what they are and never acted on:
/// `quantization_config`, which says how the weights were packed and is
/// read here only to be checked, and `auto_map`, which names Python
/// classes of the repository that this crate never loads or runs. The
/// fields that say nothing about the computation (`initializer_range`,
/// `torch_dtype`, `transformers_version`, `use_cache`,
/// `attention_dropout`, `pad_token_id`, `_name_or_path`) are passed over.
///
/// Every matrix the file packs has a multiple of four rows, four weights
/// to a byte, so the reader refuses widths that do not.
#[derive(Clone, PartialEq, Debug)]
pub struct BitNetConfig {
    /// The sizes: `hidden_size`, `intermediate_size`, `num_hidden_layers`,
    /// `num_attention_heads`, `num_key_value_heads` (the heads if absent),
    /// `vocab_size` and `max_position_embeddings`.
    pub shape: Shape,
    /// `rms_norm_eps` and `rope_theta`, which must be there, each the
    /// `f32` nearest the decimal the file writes.
    pub constants: Constants,
    /// `bos_token_id`: the token that begins a sequence, if any.
    pub beginning: Option<TokenId>,
    /// `eos_token_id`: the tokens that end one, a number or a list.
    pub ends: Vec<TokenId>,
}

/// What the reader takes of the fields that must have one value, if they
/// are there: the field, its value, and that value in words.
const FIXED: [(&str, &str, &str); 3] = [
    ("hidden_act", r#""relu2""#, "\"relu2\""),
    ("rope_scaling", "null", "null"),
    ("model_type", r#""bitnet""#, "\"bitnet\""),
];

/// The one value each field of `quantization_config` may have.
const QUANTIZATION: [(&str, &str); 3] = [
    ("quant_method", "bitnet"),
    ("linear_class", "autobitlinear"),
    ("quantization_mode", "offline"),
];

/// Reads `text` as a `config.json` with the default limits of JSON.
///
/// # Errors
///
/// As [`read_config_with`].
pub fn read_config(text: &[u8]) -> Result<BitNetConfig, ConfigError> {
    read_config_with(text, ParseOptions::default())
}

/// Reads `text` as the `config.json` of a `BitNetForCausalLM`.
///
/// # Errors
///
/// Fails if the text is not JSON within `options`; if a field is missing,
/// unknown or of the wrong kind; if it asks for what a `BitNet` of packed
/// weights is not (another activation, untied embeddings, biases, scaled
/// rotary positions, another quantisation, a head width other than the
/// width over the heads); if a matrix would have rows that are not a
/// multiple of four; or if the sizes make no model.
pub fn read_config_with(text: &[u8], options: ParseOptions) -> Result<BitNetConfig, ConfigError> {
    let value = json::parse_with(text, options)?;
    let mut fields = Fields::new("", &value)?;
    config_fields::architecture(&mut fields, ARCHITECTURE, "[\"BitNetForCausalLM\"]")?;
    config_fields::fixed(&mut fields, &FIXED)?;
    config_fields::unset(&mut fields, &["attention_bias", "mlp_bias"])?;
    quantization(&mut fields)?;
    auto_map(&mut fields)?;
    if !fields.boolean("tie_word_embeddings")? {
        let value = fields.optional("tie_word_embeddings").expect("just read");
        return Err(fields::unsupported(&fields.path("tie_word_embeddings"), value, "true").into());
    }
    let shape = config_fields::shape(&mut fields)?;
    packs(&mut fields, &shape)?;
    let constants = config_fields::constants(&mut fields, None)?;
    let (beginning, ends) = config_fields::special_tokens(&mut fields, &shape)?;
    for key in config_fields::PASSED_OVER {
        fields.ignore(key);
    }
    fields.finish()?;
    Ok(BitNetConfig { shape, constants, beginning, ends })
}

/// Checks `quantization_config`: the packed weights of the offline
/// quantisation, every field known.
fn quantization(fields: &mut Fields<'_>) -> Result<(), FieldError> {
    let path = fields.path("quantization_config");
    let mut inner = Fields::new(&path, fields.required("quantization_config")?)?;
    for (key, expected) in QUANTIZATION {
        let value = inner.required(key)?;
        if value.as_str() != Some(expected) {
            let words = match key {
                "quant_method" => "\"bitnet\"",
                "linear_class" => "\"autobitlinear\"",
                _ => "\"offline\": weights packed in the file",
            };
            return Err(fields::unsupported(&inner.path(key), value, words));
        }
    }
    inner.finish()
}

/// Checks `auto_map`, if there: an object of names of Python classes,
/// none of which this crate loads.
fn auto_map(fields: &mut Fields<'_>) -> Result<(), FieldError> {
    let Some(value) = fields.optional("auto_map") else {
        return Ok(());
    };
    let path = fields.path("auto_map");
    let object = value.as_object().ok_or_else(|| fields::wrong_kind(&path, value, Kind::Object))?;
    for member in object.members() {
        fields::string(&fields::join(&path, &member.key), &member.value)?;
    }
    Ok(())
}

/// Checks that every matrix of `shape` has a multiple of four rows: the
/// width, the hidden width and the width of the keys and values.
fn packs(fields: &mut Fields<'_>, shape: &Shape) -> Result<(), FieldError> {
    let checks = [
        ("hidden_size", shape.width(), "a multiple of 4, four rows to a byte"),
        ("intermediate_size", shape.hidden(), "a multiple of 4, four rows to a byte"),
        (
            "num_key_value_heads",
            shape.key_value_width(),
            "heads whose keys are a multiple of 4 wide, four rows to a byte",
        ),
    ];
    for (key, rows, words) in checks {
        if rows % 4 != 0 {
            // Without `num_key_value_heads`, the keys are as wide as the
            // width, checked first.
            let value = fields.optional(key).expect("the field that sets the width");
            return Err(fields::unsupported(&fields.path(key), value, words));
        }
    }
    Ok(())
}
