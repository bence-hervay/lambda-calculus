//! A growable string of bits.

use std::fmt;

/// A sequence of bits, stored eight to a byte with the first bit in the most
/// significant position, which is the byte order binary lambda calculus uses
/// for files.
#[derive(Clone, PartialEq, Eq, Hash, Default)]
pub struct Bits {
    bytes: Vec<u8>,
    length: usize,
}

/// A character other than `0`, `1` or whitespace in a textual bit string.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct InvalidBitCharacter {
    /// The offending character.
    pub character: char,
    /// Its byte offset in the text.
    pub offset: usize,
}

impl fmt::Display for InvalidBitCharacter {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "expected `0` or `1`, found {:?} at byte {}", self.character, self.offset)
    }
}

impl std::error::Error for InvalidBitCharacter {}

impl Bits {
    /// An empty bit string.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// An empty bit string with room for `bits` bits.
    pub(super) fn with_capacity(bits: usize) -> Self {
        Self { bytes: Vec::with_capacity(bits.div_ceil(8)), length: 0 }
    }

    /// The number of bits.
    #[must_use]
    pub fn len(&self) -> usize {
        self.length
    }

    /// Whether there are no bits.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.length == 0
    }

    /// Appends one bit.
    pub fn push(&mut self, bit: bool) {
        let position = self.length % 8;
        if position == 0 {
            self.bytes.push(0);
        }
        if bit {
            *self.bytes.last_mut().expect("a byte was just ensured") |= 0x80 >> position;
        }
        self.length += 1;
    }

    /// The bit at `position`, or `None` past the end.
    #[must_use]
    pub fn get(&self, position: usize) -> Option<bool> {
        (position < self.length).then(|| self.bytes[position / 8] & (0x80 >> (position % 8)) != 0)
    }

    /// The bits in order.
    pub fn iter(&self) -> impl Iterator<Item = bool> + '_ {
        (0..self.length).map(|position| self.bytes[position / 8] & (0x80 >> (position % 8)) != 0)
    }

    /// Reads a string of `0` and `1` characters. Whitespace is ignored, so the
    /// text may be wrapped or grouped freely.
    ///
    /// # Errors
    ///
    /// Fails on the first character that is neither a bit nor whitespace.
    pub fn from_text(text: &str) -> Result<Self, InvalidBitCharacter> {
        let mut bits = Self::new();
        for (offset, character) in text.char_indices() {
            match character {
                '0' => bits.push(false),
                '1' => bits.push(true),
                _ if character.is_whitespace() => {}
                _ => return Err(InvalidBitCharacter { character, offset }),
            }
        }
        Ok(bits)
    }

    /// The bits as a string of `0` and `1` characters.
    #[must_use]
    pub fn to_text(&self) -> String {
        self.iter().map(|bit| if bit { '1' } else { '0' }).collect()
    }

    /// Reads every bit of `bytes`, most significant bit first.
    #[must_use]
    pub fn from_bytes(bytes: &[u8]) -> Self {
        Self { bytes: bytes.to_vec(), length: bytes.len() * 8 }
    }

    /// The bits packed into bytes, most significant bit first. The last byte
    /// is padded with zero bits.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }
}

impl fmt::Debug for Bits {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "Bits({})", self.to_text())
    }
}

impl FromIterator<bool> for Bits {
    fn from_iter<I: IntoIterator<Item = bool>>(bits: I) -> Self {
        let mut collected = Self::new();
        for bit in bits {
            collected.push(bit);
        }
        collected
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_round_trips() {
        let bits = Bits::from_text("0000 0111\n0011 1010").unwrap();
        assert_eq!(bits.len(), 16);
        assert_eq!(bits.to_text(), "0000011100111010");
        assert_eq!(format!("{bits:?}"), "Bits(0000011100111010)");
    }

    #[test]
    fn bytes_are_filled_from_the_most_significant_bit() {
        let bits = Bits::from_text("1010000011").unwrap();
        assert_eq!(bits.as_bytes(), [0b1010_0000, 0b1100_0000]);
        assert_eq!(Bits::from_bytes(&[0b1010_0000]).to_text(), "10100000");
    }

    #[test]
    fn bits_are_addressable() {
        let bits: Bits = [true, false, true].into_iter().collect();
        assert_eq!(bits.get(0), Some(true));
        assert_eq!(bits.get(1), Some(false));
        assert_eq!(bits.get(2), Some(true));
        assert_eq!(bits.get(3), None);
        assert!(!bits.is_empty());
        assert!(Bits::new().is_empty());
    }

    #[test]
    fn other_characters_are_rejected_with_their_position() {
        assert_eq!(Bits::from_text("01 2"), Err(InvalidBitCharacter { character: '2', offset: 3 }));
        assert_eq!(
            Bits::from_text("0x").unwrap_err().to_string(),
            "expected `0` or `1`, found 'x' at byte 1"
        );
    }
}
