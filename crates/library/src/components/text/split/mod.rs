//! Splitting text into pieces before it is encoded, as a released
//! tokenizer does between finding its special tokens and merging.
//!
//! A byte-level BPE tokenizer does not merge across the whole of a text:
//! it first finds its [special tokens](SpecialTokens), then cuts the text
//! between them into pieces by the classes of their characters, and
//! encodes each piece on its own. The cutting is a sequence of
//! [`SplitStep`]s, each of which cuts every piece the one before made;
//! the tokenizer of `SmolLM2` cuts off every digit and then cuts by the
//! pattern of GPT-2.
//!
//! The classes follow the Unicode version of the tokenizer they reproduce,
//! not that of the compiler: [`CharacterClass`] is that of the regular
//! expressions of Hugging Face's tokenizers, and [`is_digit`] that of its
//! `Digits`. Their tables are generated from the files of the Unicode
//! Character Database that `lambda-corpus` vendors, by
//! `cargo run -p lambda-library --example unicode_tables`, and a test
//! holds them to those files.
//!
//! Text here is a `str`, as for the tokenizers reproduced, which take
//! nothing else.

mod class;
mod digits;
mod gpt2;
mod special;
mod step;
mod tables;
#[cfg(test)]
mod tests;

pub use self::class::{CharacterClass, is_digit};
pub use self::special::{Piece, SpecialTokens, SpecialTokensError};
pub use self::step::{SplitStep, split};
