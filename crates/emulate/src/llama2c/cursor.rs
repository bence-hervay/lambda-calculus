//! Little-endian numbers read off the front of a slice of bytes, with the
//! offset of every read kept for errors.

/// A place in a slice of bytes.
pub(super) struct Cursor<'a> {
    bytes: &'a [u8],
    offset: usize,
}

impl<'a> Cursor<'a> {
    /// The start of `bytes`.
    pub(super) const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, offset: 0 }
    }

    /// How many bytes have been read.
    pub(super) const fn offset(&self) -> u64 {
        self.offset as u64
    }

    /// How many bytes are left.
    pub(super) const fn remaining(&self) -> usize {
        self.bytes.len() - self.offset
    }

    /// The next `count` bytes, or `None` if fewer are left (and nothing is
    /// read).
    pub(super) fn take(&mut self, count: usize) -> Option<&'a [u8]> {
        let end = self.offset.checked_add(count).filter(|&end| end <= self.bytes.len())?;
        let taken = &self.bytes[self.offset..end];
        self.offset = end;
        Some(taken)
    }

    /// The next four bytes.
    fn four(&mut self) -> Option<[u8; 4]> {
        self.take(4).map(|bytes| bytes.try_into().unwrap_or_else(|_| unreachable!("four bytes")))
    }

    /// The next little-endian `i32`.
    pub(super) fn i32(&mut self) -> Option<i32> {
        self.four().map(i32::from_le_bytes)
    }

    /// The next little-endian `u32`.
    pub(super) fn u32(&mut self) -> Option<u32> {
        self.four().map(u32::from_le_bytes)
    }

    /// The next little-endian `f32`.
    pub(super) fn f32(&mut self) -> Option<f32> {
        self.four().map(f32::from_le_bytes)
    }
}
