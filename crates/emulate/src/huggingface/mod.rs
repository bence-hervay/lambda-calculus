//! The files a model is released with on Hugging Face: `config.json`, the
//! weights in safetensors, and `tokenizer.json`.
//!
//! | file                | read by                | into                                   |
//! |---------------------|------------------------|----------------------------------------|
//! | `config.json`       | [`read_config`]        | [`LlamaConfig`]: the [`Shape`](crate::Shape) and [`Constants`](crate::Constants) |
//! | `model.safetensors` | [`crate::safetensors`] then [`LlamaTensors::new`] | the weights, every tensor accounted for |
//! |                     | [`LlamaTensors::float_model`] | a [`FloatModel`](crate::FloatModel)  |
//! | `tokenizer.json`    | [`tokenizer::read_tokenizer_file`] | a [`TokenizerFile`](tokenizer::TokenizerFile) |
//! |                     | [`tokenizer_parts`]    | the parts of the library's tokenizer, the byte-level alphabet undone |
//! |                     | [`pipeline`]           | the library's tokenizer, a [`Pipeline`](lambda_library::components::text::pipeline::Pipeline) |
//!
//! The reader is built for one architecture, `LlamaForCausalLM`, and
//! refuses what it does not compute rather than ignore it: a field of the
//! configuration it does not know, a tensor of the file the model does not
//! read, biases, scaled rotary positions. Hugging Face's Llama turns the
//! halves of each head where this crate's forward pass turns adjacent
//! pairs; [`pairing`] says how the reader reorders rows so that the two
//! agree, and what that does to the order of addition.

mod byte_level;
mod config;
mod config_error;
mod conversion;
mod conversion_error;
mod field_error;
mod fields;
pub mod pairing;
mod tensors;
mod tensors_error;
pub mod tokenizer;

#[cfg(test)]
mod encoding_tests;
#[cfg(test)]
mod tests;

pub use byte_level::{byte_level_byte, byte_level_bytes, byte_level_character};
pub use config::{ARCHITECTURE, LlamaConfig, read_config, read_config_with};
pub use config_error::ConfigError;
pub use conversion::{byte_level_string, pipeline, tokenizer_parts};
pub use conversion_error::{AddedTokenSetting, ModelSetting, TokenizerConversionError};
pub use field_error::{FieldError, FieldErrorKind};
pub use tensors::{LlamaTensors, RowOrigin, file_name};
pub use tensors_error::TensorsError;
