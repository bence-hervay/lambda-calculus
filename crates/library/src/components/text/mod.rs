//! Text: the tokens a language model reads, and the bytes they stand for.
//!
//! [`token`] has vocabularies: the tokens of a model, each with the bytes
//! it stands for, and the encoding of a byte string into tokens and back.
//! The native vocabulary and the specification of both directions are
//! what the terms are checked against.
//!
//! [`split`] cuts text into the pieces a released tokenizer encodes one by
//! one: its special tokens, then pieces by the classes of characters.
//! [`pipeline`] puts the two together as a released byte-level BPE
//! tokenizer does, from text to tokens and back.

pub mod pipeline;
pub mod split;
pub mod token;

crate::component_family! {
    /// The groups of the text family.
    pub struct TextFamily in "text" {
        /// Encoding byte strings into tokens and decoding tokens into bytes.
        token: token::Tokens,
        /// Cutting a text into the pieces that are encoded each on its own.
        split: split::Splits,
        /// A whole tokenizer, from text to tokens and back.
        pipeline: pipeline::Pipelines,
    }
}
