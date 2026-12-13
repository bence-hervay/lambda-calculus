//! The files a model is released with on Hugging Face: `config.json`, the
//! weights in safetensors, and `tokenizer.json`.
//!
//! | file                | read by                | into                                   |
//! |---------------------|------------------------|----------------------------------------|
//! | `config.json`       | [`read_config`]        | [`LlamaConfig`]: the [`Shape`](crate::Shape) and [`Constants`](crate::Constants) |
//! | `model.safetensors` | [`crate::safetensors`] then [`LlamaTensors::new`] | the weights, every tensor accounted for |
//! |                     | [`LlamaTensors::float_model`] | a [`FloatModel`](crate::FloatModel)  |
//! | `tokenizer.json`    | [`tokenizer::read_tokenizer_file`] | a [`TokenizerFile`](tokenizer::TokenizerFile) |
//!
//! The reader is built for one architecture, `LlamaForCausalLM`, and
//! refuses what it does not compute rather than ignore it: a field of the
//! configuration it does not know, a tensor of the file the model does not
//! read, biases, scaled rotary positions. Hugging Face's Llama turns the
//! halves of each head where this crate's forward pass turns adjacent
//! pairs; [`pairing`] says how the reader reorders rows so that the two
//! agree, and what that does to the order of addition.

mod config;
mod config_error;
mod field_error;
mod fields;
pub mod pairing;
mod tensors;
mod tensors_error;
pub mod tokenizer;

#[cfg(test)]
mod tests;

pub use config::{ARCHITECTURE, LlamaConfig, read_config, read_config_with};
pub use config_error::ConfigError;
pub use field_error::{FieldError, FieldErrorKind};
pub use tensors::{LlamaTensors, RowOrigin, file_name};
pub use tensors_error::TensorsError;
