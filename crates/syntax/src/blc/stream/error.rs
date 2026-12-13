//! Where and how a term stops being a stream.

use std::fmt;

/// A place in a stream: a byte, and if the place is inside it, a bit of
/// it. Both are counted from zero, the bits from the most significant.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct StreamPosition {
    /// The byte: how many came before it.
    pub byte: u64,
    /// The bit within the byte, from 0 to 8, or `None` for the place
    /// between two bytes, where the stream goes on or ends.
    pub bit: Option<u8>,
}

/// What is wrong at a place of a stream.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum StreamErrorKind {
    /// The rest of the stream, or of a byte, is neither a pair
    /// `λz. z head tail` of closed terms nor the end `λx y. y`.
    NotAList,
    /// An element of a byte is neither the bit 0, `λx y. x`, nor the bit
    /// 1, `λx y. y`.
    NotABit,
    /// A byte ends before its eighth bit.
    ShortByte,
    /// A byte goes on after its eighth bit.
    LongByte,
}

/// A term that is no stream, and the first place at which it is not.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct StreamError {
    /// What is wrong.
    pub kind: StreamErrorKind,
    /// Where: for a byte cut short, the bit at which it ends; for a byte
    /// too long, its ninth bit.
    pub position: StreamPosition,
    /// The term found there, in the named notation if it is short, and as
    /// a note of its size if not.
    pub found: String,
}

impl fmt::Display for StreamError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let StreamPosition { byte, bit } = self.position;
        let found = &self.found;
        match (self.kind, bit) {
            (StreamErrorKind::NotAList, None) => write!(
                formatter,
                "the stream after {byte} bytes is {found}, which is neither a pair \
                 λz. z byte rest nor the end λx y. y"
            ),
            (StreamErrorKind::NotAList, Some(bit)) => write!(
                formatter,
                "byte {byte} of the stream after {bit} bits is {found}, which is neither a pair \
                 λz. z bit rest nor the end λx y. y"
            ),
            (StreamErrorKind::NotABit, bit) => write!(
                formatter,
                "bit {} of byte {byte} of the stream is {found}, which is neither 0, λx y. x, \
                 nor 1, λx y. y",
                bit.unwrap_or(0)
            ),
            (StreamErrorKind::ShortByte, bit) => write!(
                formatter,
                "byte {byte} of the stream ends after {} bits, short of eight",
                bit.unwrap_or(0)
            ),
            (StreamErrorKind::LongByte, _) => {
                write!(formatter, "byte {byte} of the stream goes on after its eighth bit: {found}")
            }
        }
    }
}

impl std::error::Error for StreamError {}
