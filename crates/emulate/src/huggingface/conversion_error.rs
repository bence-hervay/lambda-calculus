//! What keeps a described tokenizer from converting into the parts the
//! library's tokenizer is made of, or those parts from making it.

use std::fmt;

use lambda_library::components::text::pipeline::PipelineError;

use super::tokenizer::{Decoder, Normalizer, PostProcessor, PreTokenizer};
use crate::model::TokenId;

/// A setting of an added token that the conversion does not take.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum AddedTokenSetting {
    /// It is not special: the library matches only special tokens.
    NotSpecial,
    /// `single_word`.
    SingleWord,
    /// `lstrip`.
    StripLeft,
    /// `rstrip`.
    StripRight,
    /// `normalized`.
    Normalized,
}

lambda_term::option::named_option! {
    AddedTokenSetting: "setting of an added token" {
        NotSpecial => "not special",
        SingleWord => "single_word",
        StripLeft => "lstrip",
        StripRight => "rstrip",
        Normalized => "normalized",
    }
}

/// A setting of the model that the conversion does not take.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ModelSetting {
    /// An unknown token (`unk_token`): byte-level text has none.
    UnknownToken,
    /// `fuse_unk`.
    FuseUnknown,
    /// `byte_fallback`.
    ByteFallback,
}

lambda_term::option::named_option! {
    ModelSetting: "setting of a model" {
        UnknownToken => "unk_token",
        FuseUnknown => "fuse_unk",
        ByteFallback => "byte_fallback",
    }
}

/// A described tokenizer that does not convert.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum TokenizerConversionError {
    /// The tokenizer normalizes the text, which the library does not.
    Normalizer(Normalizer),
    /// The tokenizer post-processes its tokens, which the library does not
    /// yet.
    PostProcessor(PostProcessor),
    /// The decoders are not byte-level decoding alone.
    Decoders(Vec<Decoder>),
    /// A pre-tokenizer is not one of the splits the library makes.
    PreTokenizer {
        /// Its position among the pre-tokenizers.
        index: usize,
        /// The step.
        step: PreTokenizer,
    },
    /// The pre-tokenizers do not end in byte-level splitting, which the
    /// alphabet of the vocabulary needs.
    NoByteLevel,
    /// A setting of the model is one the conversion does not take.
    Model(ModelSetting),
    /// An added token has a setting the conversion does not take.
    AddedToken {
        /// Its number.
        id: TokenId,
        /// The setting.
        setting: AddedTokenSetting,
    },
    /// Two added tokens have one number, or one text.
    AddedTokenTwice {
        /// The second's number.
        id: TokenId,
        /// Its text.
        content: String,
    },
    /// An added token's number past the vocabulary leaves a number with no
    /// token.
    AddedTokenGap {
        /// Its number.
        id: TokenId,
        /// The number the next token must have.
        expected: TokenId,
    },
    /// A token of the vocabulary that is no added token has a character
    /// outside the byte-level alphabet.
    OutsideAlphabet {
        /// Its number.
        id: TokenId,
        /// Its string.
        token: String,
        /// The character.
        character: char,
    },
    /// A merge has an added token for a part or a result: its text is raw,
    /// not in the alphabet, so the bytes of the merge would not add up.
    MergeOfAddedToken {
        /// The merge's position in the list.
        index: usize,
        /// The added token.
        id: TokenId,
    },
    /// Two merges make one token: the library's exactness rests on each
    /// token being made by one merge.
    MergedTwice {
        /// The token.
        token: TokenId,
        /// The position of the first merge that makes it.
        first: usize,
        /// The position of the second.
        second: usize,
    },
    /// A merge comes before the merge that makes one of its parts: the
    /// library's exactness rests on every part existing before it merges.
    MergeBeforeItsPart {
        /// The merge's position in the list.
        index: usize,
        /// The part.
        part: TokenId,
        /// The position of the merge that makes the part.
        made_by: usize,
    },
    /// The library's tokenizer refuses the parts.
    Pipeline(PipelineError),
}

impl fmt::Display for TokenizerConversionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Normalizer(normalizer) => write!(
                formatter,
                "the tokenizer normalizes the text ({normalizer:?}), which the conversion does \
                 not take"
            ),
            Self::PostProcessor(processor) => write!(
                formatter,
                "the tokenizer post-processes its tokens ({processor:?}), which the conversion \
                 does not take"
            ),
            Self::Decoders(decoders) => write!(
                formatter,
                "the decoders are {decoders:?}, where the conversion takes byte-level decoding \
                 alone"
            ),
            Self::PreTokenizer { index, step } => write!(
                formatter,
                "pre-tokenizer {index} is {step:?}, which is none of the splits the library makes"
            ),
            Self::NoByteLevel => formatter.write_str(
                "the pre-tokenizers do not end in byte-level splitting, which the vocabulary's \
                 alphabet needs",
            ),
            Self::Model(setting) => {
                write!(formatter, "the model sets {setting}, which the conversion does not take")
            }
            Self::AddedToken { id, setting } => write!(
                formatter,
                "the added token {} is {setting}, which the conversion does not take",
                id.get()
            ),
            Self::AddedTokenTwice { id, content } => write!(
                formatter,
                "the added token {} ({content:?}) repeats the number or the text of another",
                id.get()
            ),
            Self::AddedTokenGap { id, expected } => write!(
                formatter,
                "the added token {} leaves number {} without a token",
                id.get(),
                expected.get()
            ),
            Self::OutsideAlphabet { id, token, character } => write!(
                formatter,
                "the token {} ({token:?}) has {character:?}, which is outside the byte-level \
                 alphabet, and it is no added token",
                id.get()
            ),
            Self::MergeOfAddedToken { index, id } => write!(
                formatter,
                "merge {index} has the added token {}, whose text is raw, not in the alphabet",
                id.get()
            ),
            Self::MergedTwice { token, first, second } => {
                write!(formatter, "merges {first} and {second} both make token {}", token.get())
            }
            Self::MergeBeforeItsPart { index, part, made_by } => write!(
                formatter,
                "merge {index} comes before merge {made_by}, which makes its part {}",
                part.get()
            ),
            Self::Pipeline(error) => {
                write!(formatter, "the library's tokenizer refuses it: {error}")
            }
        }
    }
}

impl std::error::Error for TokenizerConversionError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Pipeline(error) => Some(error),
            Self::Normalizer(_)
            | Self::PostProcessor(_)
            | Self::Decoders(_)
            | Self::PreTokenizer { .. }
            | Self::NoByteLevel
            | Self::Model(_)
            | Self::AddedToken { .. }
            | Self::AddedTokenTwice { .. }
            | Self::AddedTokenGap { .. }
            | Self::OutsideAlphabet { .. }
            | Self::MergeOfAddedToken { .. }
            | Self::MergedTwice { .. }
            | Self::MergeBeforeItsPart { .. } => None,
        }
    }
}

impl From<PipelineError> for TokenizerConversionError {
    fn from(error: PipelineError) -> Self {
        Self::Pipeline(error)
    }
}
