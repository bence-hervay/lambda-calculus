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
//!     begin: None,
//! };
//! let pipeline = Pipeline::new(parts)?;
//! let tokens = pipeline.encode("in the end<|end|>");
//! assert_eq!(tokens, [id(105), id(110), id(258), id(32), id(101), id(110), id(100), id(259)]);
//! assert_eq!(pipeline.decode(&tokens)?, b"in the end<|end|>");
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # As a term
//!
//! [`pipeline_term`] makes the term of a whole tokenizer, a
//! [`TextTokenizer`]: the terms of its vocabulary and of its splitter, and
//! a trie of its special tokens. `pipeline_encode t text` is
//! [`Pipeline::encode`], from a [`Text`] to its tokens, all of it a
//! reduction: the special tokens found at every byte, the text between
//! them read into characters and split, and every piece encoded.
//! `pipeline_decode t tokens` writes the bytes of the tokens back.
//!
//! In a staged run, [`Encode`] and [`Decode`] are the two as components,
//! the tokenizer held under its name by [`hold`], which builds its term
//! once in the run's store. [`Pipeline::encode_with`] stages it a piece at
//! a time instead: it finds the special tokens and the pieces natively
//! and encodes every piece by an application of the component
//! [`token::Encode`](super::token::Encode), with the vocabulary that
//! [`Pipeline::hold_vocabulary`] builds once.

mod checks;
mod component;
mod error;
mod laws;
mod parts;
mod staged;
mod term;
#[cfg(test)]
mod tests;

pub use self::component::{Decode, Encode, HeldPipeline, hold};
pub use self::error::PipelineError;
pub use self::parts::{Pipeline, PipelineParts};
pub use self::term::pipeline_term;

use std::rc::Rc;

use crate::component_group;
use crate::components::Naming;
use crate::components::text::token::TokenId;
use crate::components::text::token::specification::decode_total;
use crate::reference::native::binary;
use crate::typed::{Byte, Function2, List, Text, TextTokenizer, Token};

component_group! {
    /// A whole tokenizer, from text to tokens and back.
    pub struct Pipelines {
        family: "text",
        group: "pipeline",
        names: Naming::Prefixed(&["pipeline"]),
        definitions: include_str!("definitions.lam"),
        laws: laws::laws,
    }

    /// The tokens of a text: [`Pipeline::encode`].
    encode = "pipeline_encode": Function2<TextTokenizer, Text, List<Token>>
        => binary(|pipeline: Rc<Pipeline>, text: String| pipeline.encode(&text)),
        checked with checks::texts;
    /// The bytes of every token, none for a number that is no token, where
    /// [`Pipeline::decode`] rejects it: [`decode_total`].
    decode = "pipeline_decode": Function2<TextTokenizer, List<Token>, List<Byte>>
        => binary(|pipeline: Rc<Pipeline>, tokens: Vec<TokenId>| {
            decode_total(pipeline.vocabulary(), &tokens)
        }),
        checked with checks::token_lists;
}
