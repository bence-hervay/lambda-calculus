//! Where text goes.

use std::convert::Infallible;
use std::{fmt, io};

use crate::buffered::Buffered;

/// A destination for the pieces of a text, in order.
pub(crate) trait Sink {
    /// What can go wrong on the way.
    type Error;

    /// Appends `text`.
    fn text(&mut self, text: &str) -> Result<(), Self::Error>;
}

/// A string grows; nothing can go wrong short of running out of memory.
impl Sink for String {
    type Error = Infallible;

    fn text(&mut self, text: &str) -> Result<(), Infallible> {
        self.push_str(text);
        Ok(())
    }
}

/// Text passed on to anything that takes formatted text, such as the
/// formatter of a `Display` implementation.
pub(crate) struct Formatted<'writer, W: fmt::Write + ?Sized>(pub(crate) &'writer mut W);

impl<W: fmt::Write + ?Sized> Sink for Formatted<'_, W> {
    type Error = fmt::Error;

    fn text(&mut self, text: &str) -> fmt::Result {
        self.0.write_str(text)
    }
}

/// Text passed on, as UTF-8, to anything that takes bytes.
impl<W: io::Write> Sink for Buffered<W> {
    type Error = io::Error;

    fn text(&mut self, text: &str) -> io::Result<()> {
        self.push(text.as_bytes())
    }
}
