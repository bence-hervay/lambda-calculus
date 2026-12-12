//! Text: the tokens a language model reads, and the bytes they stand for.
//!
//! [`token`] has vocabularies: the tokens of a model, each with the bytes
//! it stands for, and the encoding of a byte string into tokens and back.
//! The native vocabulary and the specification of both directions are
//! what the terms are checked against.

pub mod token;

crate::component_family! {
    /// The groups of the text family.
    pub struct TextFamily in "text" {
        /// Encoding byte strings into tokens and decoding tokens into bytes.
        token: token::Tokens,
    }
}
