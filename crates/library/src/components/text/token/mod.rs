//! Tokens: a model's vocabulary, and byte strings encoded into its tokens
//! and decoded back.
//!
//! A [`Vocabulary`] numbers its [entries](Entry) from zero, each a
//! [`TokenId`]. A *text* is a non-empty byte string that encoding makes,
//! with a [`Rank`]; a *byte* entry is the token a byte falls back to when
//! the character it belongs to is no text; a *special* entry is a token
//! that encoding never makes, such as the one that starts a sequence, and
//! that decoding writes as its bytes.
//!
//! # Encoding
//!
//! [`specification::encode`] turns a byte string into tokens in three
//! steps.
//!
//! 1. If the vocabulary takes the [`Shortcut`] and the whole byte string
//!    is a text, it is that token.
//! 2. The byte string [starts](Start) as tokens: every byte as its text of
//!    one byte, or every character as its text, a character that is no
//!    text falling back to the tokens of its bytes.
//! 3. As long as two adjacent tokens are texts whose bytes, one after the
//!    other, are a third text, the pair whose third text has the least
//!    rank merges into it, the leftmost of pairs with equal ranks.
//!
//! This one mechanism is how the tokenizers of the models we mean to run
//! encode, a rank being a score:
//!
//! * llama2.c merges the adjacent pair whose concatenation has the
//!   highest score, the first of equal ones, after starting from
//!   characters that fall back to bytes. [`Rank::dense_from_scores`]
//!   turns its scores into ranks.
//! * tiktoken, and with it Llama 3, joins the adjacent parts whose
//!   concatenation has the lowest rank, after starting from bytes, and
//!   takes a piece that is a token as it is: the shortcut.
//! * A Hugging Face byte-level BPE lists the pairs that merge, in order,
//!   rather than every pair whose concatenation is a text.
//!   [`Vocabulary::check_merges`] tells whether such a list agrees with
//!   the ranks.
//!
//! What a tokenizer does around these steps is left to its caller:
//! llama2.c puts a space before the text and the token that starts a
//! sequence before that, and leaves the space out when it decodes the
//! token after it; Llama 3 cuts text into pieces with a regular expression
//! and encodes each, and wraps a conversation in special tokens.
//!
//! [`specification::decode`] writes the bytes of every token, one after
//! another: a text its bytes, a byte entry its byte, a special entry its
//! bytes. A byte string decodes back from its tokens whatever it is,
//! because every byte that is no part of a text falls back to a token of
//! its own.
//!
//! The terms of both directions, which are checked against the
//! specification, are still to come.

mod entry;
mod error;
mod identity;
mod merges;
mod rank;
mod scheme;
pub mod specification;
#[cfg(test)]
mod tests;
mod vocabulary;

pub use self::entry::Entry;
pub use self::error::VocabularyError;
pub use self::identity::TokenId;
pub use self::merges::{Merge, MergesError};
pub use self::rank::{Rank, ScoreError};
pub use self::scheme::{Shortcut, Start};
pub use self::vocabulary::Vocabulary;
