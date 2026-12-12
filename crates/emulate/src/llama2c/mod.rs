//! llama2.c's files: its legacy checkpoint and its tokenizer.
//!
//! [`read_checkpoint`] makes a [`FloatModel`](crate::FloatModel) of a
//! checkpoint and [`read_tokenizer`] a [`Vocabulary`](crate::Vocabulary)
//! of a tokenizer file. Both take the whole file as bytes, check its
//! length against what its header asks for before they allocate, and
//! refuse anything malformed with a typed error that says where it is.
//! [`write_checkpoint`] and [`write_tokenizer`] write the same formats,
//! which is how the tests build their files.

mod checkpoint;
mod checkpoint_error;
mod cursor;
mod rotary;
#[cfg(test)]
mod tests;
mod tokenizer;
mod tokenizer_error;

pub use self::checkpoint::{
    Checkpoint, HEADER_BYTES, checkpoint_length, read_checkpoint, write_checkpoint,
};
pub use self::checkpoint_error::CheckpointError;
pub use self::rotary::StoredRotary;
pub use self::tokenizer::{read_tokenizer, tokenizer_length, write_tokenizer};
pub use self::tokenizer_error::{TokenizerError, TokenizerErrorKind, TokenizerField};
