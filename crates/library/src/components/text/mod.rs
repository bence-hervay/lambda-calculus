//! Text: the tokens a language model reads, and the bytes they stand for.
//!
//! [`token`] has vocabularies: the tokens of a model, each with the bytes
//! it stands for, and the encoding of a byte string into tokens and back.
//! For now it holds the native vocabulary and the specification of both
//! directions, which the terms will be checked against.

pub mod token;
