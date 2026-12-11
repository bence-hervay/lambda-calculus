//! Helpers shared by the tests of the exports.

use std::io::{self, Write};

/// A writer that accepts a number of bytes and then reports a full disk.
pub(crate) struct FailingWriter {
    budget: usize,
}

impl FailingWriter {
    /// A writer that fails once more than `budget` bytes have been written.
    pub(crate) const fn after(budget: usize) -> Self {
        Self { budget }
    }
}

impl Write for FailingWriter {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if self.budget == 0 && !bytes.is_empty() {
            return Err(io::Error::from(io::ErrorKind::StorageFull));
        }
        let accepted = bytes.len().min(self.budget);
        self.budget -= accepted;
        Ok(accepted)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}
