//! Where the bits of an encoding go.

use std::convert::Infallible;
use std::io;

use super::bits::Bits;
use crate::buffered::Buffered;

/// A destination for the bits of an encoding, in order.
pub(super) trait BitSink {
    /// What can go wrong on the way.
    type Error;

    /// Appends one bit.
    fn bit(&mut self, bit: bool) -> Result<(), Self::Error>;
}

/// A bit string grows; nothing can go wrong short of running out of memory.
impl BitSink for Bits {
    type Error = Infallible;

    fn bit(&mut self, bit: bool) -> Result<(), Infallible> {
        self.push(bit);
        Ok(())
    }
}

/// Bits packed eight to a byte, the first in the most significant position,
/// and passed on to a writer: the layout of [`Bits::as_bytes`].
pub(super) struct Packed<W: io::Write> {
    bytes: Buffered<W>,
    /// The byte that is being filled.
    byte: u8,
    /// How many of its bits are set: fewer than eight.
    filled: u8,
}

impl<W: io::Write> Packed<W> {
    pub(super) fn new(writer: W) -> Self {
        Self { bytes: Buffered::new(writer), byte: 0, filled: 0 }
    }

    /// Pads the last byte with zero bits and hands everything that is still
    /// held to the writer.
    pub(super) fn finish(mut self) -> io::Result<()> {
        if self.filled > 0 {
            self.bytes.push(&[self.byte])?;
        }
        self.bytes.finish()
    }
}

impl<W: io::Write> BitSink for Packed<W> {
    type Error = io::Error;

    fn bit(&mut self, bit: bool) -> io::Result<()> {
        if bit {
            self.byte |= 0x80 >> self.filled;
        }
        self.filled += 1;
        if self.filled == 8 {
            self.bytes.push(&[self.byte])?;
            self.byte = 0;
            self.filled = 0;
        }
        Ok(())
    }
}

/// Bits written as the characters `0` and `1` and passed on to a writer:
/// the text of [`Bits::to_text`].
pub(super) struct Characters<W: io::Write> {
    characters: Buffered<W>,
}

impl<W: io::Write> Characters<W> {
    pub(super) fn new(writer: W) -> Self {
        Self { characters: Buffered::new(writer) }
    }

    /// Hands everything that is still held to the writer.
    pub(super) fn finish(self) -> io::Result<()> {
        self.characters.finish()
    }
}

impl<W: io::Write> BitSink for Characters<W> {
    type Error = io::Error;

    fn bit(&mut self, bit: bool) -> io::Result<()> {
        self.characters.push(if bit { b"1" } else { b"0" })
    }
}
