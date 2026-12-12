//! A growable string of bits.

use std::fmt;

use super::position::BitPosition;
use crate::source::Span;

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
    /// Where it stands in the text, like every position this crate reports
    /// in a text: [`Span::location`] gives its line and column,
    /// [`Span::excerpt`] shows the line, and [`Span::offset_by`] moves it
    /// if the text was a piece of a larger one.
    ///
    /// A span holds positions below 4 GiB. A character further into a text
    /// than that is reported at the last position a span can hold.
    pub span: Span,
}

impl InvalidBitCharacter {
    /// Formats the error together with the offending line of `source`: its
    /// [location](Span::location), the message, and the
    /// [excerpt](Span::excerpt).
    #[must_use]
    pub fn render(&self, source: &str) -> String {
        let location = self.span.location(source);
        format!("{location}: {}\n{}", self.message(), self.span.excerpt(source))
    }

    /// What is wrong, without where.
    fn message(&self) -> String {
        format!("expected `0` or `1`, found {:?}", self.character)
    }
}

impl fmt::Display for InvalidBitCharacter {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Span { start, end } = self.span;
        write!(formatter, "{} at bytes {start}..{end}", self.message())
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

    /// The position after the last bit: where a term that takes up all of
    /// the bits ends.
    #[must_use]
    pub fn end(&self) -> BitPosition {
        BitPosition::at(self.length)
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
        (position < self.length).then(|| self.is_set(position))
    }

    /// The bits in order.
    pub fn iter(&self) -> impl Iterator<Item = bool> + '_ {
        (0..self.length).map(|position| self.is_set(position))
    }

    /// The bits from `position` on, in order: what follows a term that
    /// [`decode_prefix`](super::decode_prefix) found to end there, such as
    /// the zeros that fill the last byte of a file. Nothing, if the
    /// position is the [end](Self::end) of the bits or lies past it.
    ///
    /// ```
    /// use lambda_syntax::blc::{self, Bits};
    /// use lambda_term::TermStore;
    ///
    /// // The identity, `0010`, in a byte.
    /// let bits = Bits::from_bytes(&[0b0010_0000]);
    /// let (_, end) = blc::decode_prefix(&bits, &mut TermStore::new())?;
    /// let mut padding = bits.after(end);
    /// assert_eq!(padding.len(), 4);
    /// assert!(padding.all(|bit| !bit));
    /// # Ok::<(), blc::DecodeError>(())
    /// ```
    pub fn after(&self, position: BitPosition) -> impl ExactSizeIterator<Item = bool> + '_ {
        let start =
            usize::try_from(position.get()).map_or(self.length, |start| start.min(self.length));
        (start..self.length).map(|position| self.is_set(position))
    }

    /// The bit at `position`, which must be one of the bits.
    fn is_set(&self, position: usize) -> bool {
        self.bytes[position / 8] & (0x80 >> (position % 8)) != 0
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
                _ => {
                    let span = Span::new(position(offset), position(offset + character.len_utf8()));
                    return Err(InvalidBitCharacter { character, span });
                }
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

/// A byte offset as a span coordinate: itself, or the largest coordinate
/// there is for an offset of 4 GiB or more.
fn position(offset: usize) -> u32 {
    u32::try_from(offset).unwrap_or(u32::MAX)
}

impl BitPosition {
    /// Where in `text` the bit at this position is written, for a text the
    /// bits were read from with [`Bits::from_text`]: the span of its `0` or
    /// `1`, whatever whitespace stands around and between the bits.
    ///
    /// A position past the last bit, such as that of a term that ends too
    /// early, is the empty span where the next bit would have been written:
    /// after the last character of the text that is not whitespace.
    ///
    /// This is how a problem the decoder counts in bits is shown in the text
    /// a person wrote; [`DecodeError::render`](super::DecodeError::render)
    /// does it for a decode error. Like every span of this crate it holds
    /// positions below 4 GiB, and a bit further into a text than that is
    /// shown at the last position a span can hold.
    ///
    /// ```
    /// use lambda_syntax::blc::BitPosition;
    ///
    /// let text = "0001 1010\n0110\n";
    /// assert_eq!(BitPosition::new(4).span_in(text).start, 5);
    /// assert_eq!(BitPosition::new(8).span_in(text).text(text), "0");
    /// assert_eq!(BitPosition::new(8).span_in(text).location(text).to_string(), "2:1");
    /// // One past the last bit: the end of the text, its final line feed aside.
    /// assert_eq!(BitPosition::new(12).span_in(text).start, 14);
    /// assert!(BitPosition::new(12).span_in(text).text(text).is_empty());
    /// ```
    #[must_use]
    pub fn span_in(self, text: &str) -> Span {
        let bit = usize::try_from(self.get()).unwrap_or(usize::MAX);
        // `0` and `1` are single bytes, and no byte of another character
        // looks like either of them in UTF-8.
        let written = text.bytes().enumerate().filter(|(_, byte)| matches!(byte, b'0' | b'1'));
        match written.map(|(offset, _)| offset).nth(bit) {
            Some(offset) => Span::new(position(offset), position(offset.saturating_add(1))),
            None => Span::empty(position(text.trim_end().len())),
        }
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
        assert_eq!(bits.end(), BitPosition::new(3));
        assert_eq!(Bits::new().end(), BitPosition::START);
        assert_eq!(Bits::from_bytes(&[0; 3]).end(), BitPosition::new(24));
    }

    #[test]
    fn the_bits_after_a_position_are_those_from_it_to_the_end() {
        let bits = Bits::from_text("1011 0010 01").unwrap();
        let after = |position| bits.after(BitPosition::new(position)).collect::<Bits>().to_text();
        assert_eq!(after(0), "1011001001");
        assert_eq!(after(1), "011001001");
        assert_eq!(after(8), "01");
        assert_eq!(after(9), "1");
        // At the end and past it there is nothing.
        assert_eq!(after(10), "");
        assert_eq!(after(11), "");
        assert_eq!(after(u64::MAX), "");
        assert!(bits.after(bits.end()).next().is_none());
        // How many there are is known without reading them.
        assert_eq!(bits.after(BitPosition::START).len(), bits.len());
        assert_eq!(bits.after(BitPosition::new(7)).len(), 3);
        assert_eq!(bits.after(BitPosition::new(u64::MAX)).len(), 0);
        assert_eq!(Bits::new().after(BitPosition::START).len(), 0);
    }

    #[test]
    fn other_characters_are_rejected_with_their_position() {
        let invalid =
            |character, start, end| InvalidBitCharacter { character, span: Span::new(start, end) };
        assert_eq!(Bits::from_text("01 2"), Err(invalid('2', 3, 4)));
        assert_eq!(Bits::from_text("x"), Err(invalid('x', 0, 1)));
        // The span covers the whole character, and only the first is reported.
        assert_eq!(Bits::from_text("0λ1?"), Err(invalid('λ', 1, 3)));
        assert_eq!(
            Bits::from_text("0x").unwrap_err().to_string(),
            "expected `0` or `1`, found 'x' at bytes 1..2"
        );
    }

    #[test]
    fn a_rejected_character_is_shown_on_its_line() {
        let text = "0000 0111\n0011 1o10\n";
        let error = Bits::from_text(text).unwrap_err();
        assert_eq!(error.span.text(text), "o");
        assert_eq!(error.span.location(text).to_string(), "2:7");
        assert_eq!(error.render(text), "2:7: expected `0` or `1`, found 'o'\n0011 1o10\n      ^");
        // In a piece of a larger text the span moves with the piece.
        let file = format!("term {text}");
        let moved = InvalidBitCharacter { span: error.span.offset_by(5), ..error };
        assert_eq!(moved.span.text(&file), "o");
        assert_eq!(moved.render(&file), "2:7: expected `0` or `1`, found 'o'\n0011 1o10\n      ^");
    }

    #[test]
    fn a_bit_is_found_among_the_whitespace_around_it() {
        let text = "00 10\n 0110\n";
        let span = |bit: u64| BitPosition::new(bit).span_in(text);
        assert_eq!(span(0), Span::new(0, 1));
        assert_eq!(span(2), Span::new(3, 4));
        assert_eq!(span(4), Span::new(7, 8));
        assert_eq!(span(7), Span::new(10, 11));
        // One past the last bit, and further: where the text ends, not its
        // final line feed.
        for past in [8, 9, 800, u64::MAX] {
            assert_eq!(span(past), Span::empty(11), "bit {past}");
        }
        assert_eq!(BitPosition::START.span_in(""), Span::empty(0));
        assert_eq!(BitPosition::START.span_in(" \n\t"), Span::empty(0));
        // Whitespace of several bytes counts as one character.
        let wide = "0\u{2003}1";
        assert_eq!(BitPosition::new(1).span_in(wide), Span::new(4, 5));
        assert_eq!(BitPosition::new(1).span_in(wide).location(wide).to_string(), "1:3");
    }

    #[test]
    fn a_position_past_what_a_span_holds_is_the_last_one_it_holds() {
        assert_eq!(position(0), 0);
        assert_eq!(position(u32::MAX as usize - 1), u32::MAX - 1);
        assert_eq!(position(u32::MAX as usize), u32::MAX);
        if let Ok(beyond) = usize::try_from(u64::from(u32::MAX) + 1) {
            assert_eq!(position(beyond), u32::MAX);
        }
        assert_eq!(position(usize::MAX), u32::MAX);
    }
}
