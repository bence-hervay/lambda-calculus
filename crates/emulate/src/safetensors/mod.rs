//! The safetensors format: tensors by name, each with its element type,
//! shape and bytes, read as views of the file without copying.
//!
//! | bytes            | what they are                                                    |
//! |------------------|------------------------------------------------------------------|
//! | 8                | `n`, the length of the header, little-endian                     |
//! | `n`              | the header: a JSON object that begins with `{`, padded with spaces |
//! | the rest         | the tensors' bytes, little-endian, row-major                     |
//!
//! The header maps each tensor's name to an object of three fields:
//! `dtype` (a name such as `"BF16"`, [`Dtype`]), `shape` (the length of
//! each dimension) and `data_offsets` (where its bytes begin and end,
//! counted from the end of the header). The key `__metadata__` holds an
//! object of strings instead.
//!
//! The reader refuses every inconsistency, at the byte where it stands
//! ([`SafetensorsError`]): a header longer than its limit or the file, an
//! unknown field or element type, bytes that are not as many as a tensor's
//! shape and type need, bytes past the end of the file, two tensors that
//! share a byte, and a byte that belongs to no tensor.
//!
//! [`write_safetensors`] writes the format, so that tests build the files
//! they read, malformed ones included.

mod dtype;
mod error;
mod file;
mod view;
mod write;

#[cfg(test)]
mod tests;

pub use dtype::{Dtype, FloatFormat, f16_to_f32};
pub use error::{Place, SafetensorsError, SafetensorsErrorKind, TensorField};
pub use file::{METADATA_KEY, Safetensors, read, read_with};
pub use view::TensorView;
pub use write::{TensorToWrite, write_safetensors};
