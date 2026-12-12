//! llama2.c's files: its legacy checkpoint and its tokenizer.
//!
//! [`read_checkpoint`] makes a [`FloatModel`](crate::FloatModel) of a
//! checkpoint and [`read_tokenizer`] the [`Pieces`] of a tokenizer file.
//! Both take the whole file as bytes, check its length against what its
//! header asks for before they allocate, and refuse anything malformed
//! with a typed error that says where it is. [`write_checkpoint`] and
//! [`write_tokenizer`] write the same formats, which is how the tests
//! build their files.
//!
//! The tokenizer is the library's
//! ([`components::text::token`](lambda_library::components::text::token)):
//! [`vocabulary()`] makes the pieces its [`Vocabulary`], and [`encode`] and
//! [`decode`] add what llama2.c does around it.
//!
//! [`Vocabulary`]: lambda_library::components::text::token::Vocabulary

mod checkpoint;
mod checkpoint_error;
mod cursor;
mod pieces;
mod rotary;
#[cfg(test)]
mod tests;
mod text;
mod tokenizer;
mod tokenizer_error;
mod vocabulary;

pub use self::checkpoint::{
    Checkpoint, HEADER_BYTES, checkpoint_length, read_checkpoint, write_checkpoint,
};
pub use self::checkpoint_error::CheckpointError;
pub use self::pieces::{Piece, Pieces, PiecesError};
pub use self::rotary::StoredRotary;
pub use self::text::{BEGINNING, END, EncodeOptions, decode, decode_all, encode};
pub use self::tokenizer::{read_tokenizer, tokenizer_length, write_tokenizer};
pub use self::tokenizer_error::{TokenizerError, TokenizerErrorKind, TokenizerField};
pub use self::vocabulary::{ConversionError, FIRST_BYTE, LOWEST_MERGE_SCORE, vocabulary};
