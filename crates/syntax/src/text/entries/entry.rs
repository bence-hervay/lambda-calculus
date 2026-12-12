//! One entry of a text.

use super::fragment::Fragment;
use crate::source::LineNumber;

/// A line that starts in the first column, together with the indented lines
/// that continue it.
///
/// ```text
/// xor = λp q.          -- the head
///
///     -- (blank lines and comment lines in between are part of the whole)
///     p (not q)        -- the body starts at this `p` …
///       q              -- … and ends after this `q` and its comment
/// ```
///
/// The three views of an entry overlap: the [head](Self::head) is where the
/// [whole](Self::whole) begins and the [body](Self::body) is where it ends.
/// A reader takes the head apart to find out what the entry is, and then
/// reads the rest of the head line, the body, or everything after some point
/// of the whole, whichever its format says.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Entry<'source> {
    whole: Fragment<'source>,
    /// The length in bytes of the first line.
    head_length: usize,
    /// Where in `whole` the body starts: at its end if nothing continues the
    /// entry.
    body_start: usize,
    line: LineNumber,
}

impl<'source> Entry<'source> {
    /// An entry that spans `whole`, with a head of `head_length` bytes and a
    /// body that starts `body_start` bytes in.
    pub(super) fn new(
        whole: Fragment<'source>,
        head_length: usize,
        body_start: usize,
        line: LineNumber,
    ) -> Self {
        debug_assert!(head_length <= body_start && body_start <= whole.text.len());
        Self { whole, head_length, body_start, line }
    }

    /// The first line of the entry, from the first column to the end of the
    /// line. The line ending is not part of it; white space and a comment at
    /// the end of the line are.
    #[must_use]
    pub fn head(&self) -> Fragment<'source> {
        self.whole.before(self.head_length)
    }

    /// The lines that continue the entry: from the first character of the
    /// first of them, after its indentation, to the end of the last. Blank
    /// lines and comment lines in between are included, those after the last
    /// are not. Empty, and standing at the end of the head, if nothing
    /// continues the entry.
    #[must_use]
    pub fn body(&self) -> Fragment<'source> {
        self.whole.after(self.body_start)
    }

    /// The entry from the first column of its head to the end of its last
    /// line: the head, and everything up to the end of the body.
    #[must_use]
    pub const fn whole(&self) -> Fragment<'source> {
        self.whole
    }

    /// The line the entry starts on: the line of its head.
    #[must_use]
    pub const fn line(&self) -> LineNumber {
        self.line
    }
}
