//! The numbers, strings and byte strings of a journal file: unsigned
//! numbers in as few bytes of seven bits as they take, the lowest first
//! (unsigned LEB128), and strings after their length.

use super::error::JournalFileError;

/// The bytes of a journal file, as they are written.
#[derive(Debug, Default)]
pub(super) struct Writer {
    pub(super) bytes: Vec<u8>,
}

impl Writer {
    /// A number.
    pub(super) fn number(&mut self, mut number: u64) {
        loop {
            let low = (number & 0x7f) as u8;
            number >>= 7;
            if number == 0 {
                self.bytes.push(low);
                return;
            }
            self.bytes.push(low | 0x80);
        }
    }

    /// A count of things, or a place among them.
    pub(super) fn count(&mut self, count: usize) {
        self.number(count as u64);
    }

    /// One byte: a tag, or a flag.
    pub(super) fn byte(&mut self, byte: u8) {
        self.bytes.push(byte);
    }

    /// Sixteen bytes, the lowest first: a digest.
    pub(super) fn wide(&mut self, number: u128) {
        self.bytes.extend_from_slice(&number.to_le_bytes());
    }

    /// Bytes after their length.
    pub(super) fn bytes(&mut self, bytes: &[u8]) {
        self.count(bytes.len());
        self.bytes.extend_from_slice(bytes);
    }

    /// A string after its length in bytes.
    pub(super) fn text(&mut self, text: &str) {
        self.bytes(text.as_bytes());
    }

    /// Whether there is something, and then the thing.
    pub(super) fn optional<T>(&mut self, value: Option<T>, mut write: impl FnMut(&mut Self, T)) {
        match value {
            None => self.byte(0),
            Some(value) => {
                self.byte(1);
                write(self, value);
            }
        }
    }
}

/// A journal file being read: its bytes and how far the reading has got.
#[derive(Debug)]
pub(super) struct Reader<'a> {
    bytes: &'a [u8],
    offset: usize,
}

impl<'a> Reader<'a> {
    /// The reading of `bytes`, from the first.
    pub(super) const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, offset: 0 }
    }

    /// How far the reading has got, in bytes.
    pub(super) const fn offset(&self) -> usize {
        self.offset
    }

    /// The bytes not read yet.
    pub(super) const fn remaining(&self) -> usize {
        self.bytes.len() - self.offset
    }

    /// The error that `what` is malformed, where the reading is.
    pub(super) const fn malformed(&self, what: &'static str) -> JournalFileError {
        JournalFileError::Malformed { offset: self.offset, what }
    }

    /// The next `length` bytes, which are `what`.
    pub(super) fn take(
        &mut self,
        length: usize,
        what: &'static str,
    ) -> Result<&'a [u8], JournalFileError> {
        if length > self.remaining() {
            return Err(JournalFileError::Truncated { offset: self.bytes.len(), what });
        }
        let taken = &self.bytes[self.offset..self.offset + length];
        self.offset += length;
        Ok(taken)
    }

    /// One byte, which is `what`.
    pub(super) fn byte(&mut self, what: &'static str) -> Result<u8, JournalFileError> {
        Ok(self.take(1, what)?[0])
    }

    /// A number, which is `what`: at most ten bytes, the last no larger
    /// than a 64-bit number leaves room for, and none at the end that adds
    /// nothing, so that a number is read from its one encoding only.
    pub(super) fn number(&mut self, what: &'static str) -> Result<u64, JournalFileError> {
        let start = self.offset;
        let mut number = 0_u64;
        for shift in (0..64).step_by(7) {
            let byte = self.byte(what)?;
            let bits = u64::from(byte & 0x7f);
            if shift == 63 && bits > 1 {
                self.offset = start;
                return Err(self.malformed(what));
            }
            number |= bits << shift;
            if byte & 0x80 == 0 {
                if byte == 0 && shift > 0 {
                    self.offset = start;
                    return Err(self.malformed(what));
                }
                return Ok(number);
            }
        }
        self.offset = start;
        Err(self.malformed(what))
    }

    /// A number that fits in 32 bits, which is `what`.
    pub(super) fn small(&mut self, what: &'static str) -> Result<u32, JournalFileError> {
        let start = self.offset;
        let number = self.number(what)?;
        u32::try_from(number).map_err(|_| JournalFileError::Malformed { offset: start, what })
    }

    /// A count of things that take at least `least` bytes each, which are
    /// `what`: no more than the bytes left could hold, so that a count is
    /// checked before anything is made for it.
    pub(super) fn count(
        &mut self,
        least: usize,
        what: &'static str,
    ) -> Result<usize, JournalFileError> {
        let start = self.offset;
        let count = self.number(what)?;
        match usize::try_from(count) {
            Ok(count) if count.saturating_mul(least.max(1)) <= self.remaining() => Ok(count),
            _ => Err(JournalFileError::Truncated { offset: start, what }),
        }
    }

    /// A length that says how much of something else follows, which is
    /// `what`: checked against what follows, not against the bytes left,
    /// as the bits of a tree can be eight to a byte.
    pub(super) fn length(&mut self, what: &'static str) -> Result<usize, JournalFileError> {
        let start = self.offset;
        let length = self.number(what)?;
        usize::try_from(length).map_err(|_| JournalFileError::Malformed { offset: start, what })
    }

    /// Sixteen bytes, the lowest first, which are `what`.
    pub(super) fn wide(&mut self, what: &'static str) -> Result<u128, JournalFileError> {
        let bytes = self.take(16, what)?;
        Ok(u128::from_le_bytes(bytes.try_into().expect("sixteen bytes")))
    }

    /// Bytes after their length, which are `what`.
    pub(super) fn bytes(&mut self, what: &'static str) -> Result<&'a [u8], JournalFileError> {
        let length = self.count(1, what)?;
        self.take(length, what)
    }

    /// A string after its length in bytes, which is `what`.
    pub(super) fn text(&mut self, what: &'static str) -> Result<&'a str, JournalFileError> {
        let start = self.offset;
        let bytes = self.bytes(what)?;
        std::str::from_utf8(bytes).map_err(|_| JournalFileError::Malformed { offset: start, what })
    }

    /// Whether there is something, and then the thing, which is `what`.
    pub(super) fn optional<T>(
        &mut self,
        what: &'static str,
        read: impl FnOnce(&mut Self) -> Result<T, JournalFileError>,
    ) -> Result<Option<T>, JournalFileError> {
        match self.byte(what)? {
            0 => Ok(None),
            1 => read(self).map(Some),
            _ => {
                self.offset -= 1;
                Err(self.malformed(what))
            }
        }
    }
}
