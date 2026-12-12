//! What a token stands for.

use super::Rank;

/// One entry of a [vocabulary](super::Vocabulary): what its token stands
/// for.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum Entry {
    /// Bytes that encoding makes: a text of one character or one byte that
    /// a byte string starts as, or the text that two texts merge into.
    Text {
        /// The bytes, at least one.
        bytes: Vec<u8>,
        /// The rank of the merges that make the text: the lesser, the
        /// earlier.
        rank: Rank,
    },
    /// The token a byte falls back to, where it belongs to a character
    /// that is no text. It decodes to the byte, and never merges; llama2.c
    /// writes these tokens as `<0x41>`.
    Byte(u8),
    /// A token that encoding never makes, such as the one that starts a
    /// sequence. It decodes to its bytes, which may be none.
    Special(Vec<u8>),
}

impl Entry {
    /// The bytes that decoding writes for the token.
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        match self {
            Self::Text { bytes, .. } | Self::Special(bytes) => bytes,
            Self::Byte(byte) => std::slice::from_ref(byte),
        }
    }
}
