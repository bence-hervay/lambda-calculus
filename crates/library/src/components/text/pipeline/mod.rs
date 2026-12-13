//! A released tokenizer as a whole: special tokens, the split, and a
//! vocabulary whose pairs are a list of merges.
//!
//! [`Pipeline`] puts [`split`](super::split) and [`token`](super::token)
//! together the way a byte-level BPE tokenizer of Hugging Face's does. It
//! is made from [`PipelineParts`], which is what such a tokenizer's file
//! holds once its byte-level alphabet is undone: the bytes of every token,
//! the merges, the steps of the pre-tokenizer, the special tokens, and
//! whether a piece that is a token is taken as it is.
//!
//! ```
//! use lambda_library::components::text::pipeline::{Pipeline, PipelineParts};
//! use lambda_library::components::text::split::SplitStep;
//! use lambda_library::components::text::token::{Shortcut, TokenId};
//!
//! // The 256 bytes; then " t", " th" and " the"; then a special token.
//! let mut tokens: Vec<Vec<u8>> = (0..=u8::MAX).map(|byte| vec![byte]).collect();
//! tokens.extend([b" t".to_vec(), b" th".to_vec(), b" the".to_vec(), b"<|end|>".to_vec()]);
//! let id = |number| TokenId::new(number);
//! let parts = PipelineParts {
//!     tokens,
//!     merges: vec![(id(32), id(116)), (id(256), id(104)), (id(257), id(101))],
//!     split: vec![SplitStep::Digits, SplitStep::Gpt2],
//!     special: vec![id(259)],
//!     shortcut: Shortcut::Never,
//! };
//! let pipeline = Pipeline::new(parts)?;
//! let tokens = pipeline.encode("in the end<|end|>");
//! assert_eq!(tokens, [id(105), id(110), id(258), id(32), id(101), id(110), id(100), id(259)]);
//! assert_eq!(pipeline.decode(&tokens)?, b"in the end<|end|>");
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! In a staged run, [`Pipeline::encode_with`] finds the special tokens and
//! the pieces natively and encodes every piece by an application of the
//! component [`Encode`](super::token::Encode), with the vocabulary that
//! [`Pipeline::hold`] builds once in the run's store; the run's policy
//! says whether each is reduced as a term, computed natively, or both and
//! compared. The split is not yet a term, so a pipeline is not yet a
//! component of its own.

mod error;
mod parts;
mod staged;
#[cfg(test)]
mod tests;

pub use self::error::PipelineError;
pub use self::parts::{Pipeline, PipelineParts};
