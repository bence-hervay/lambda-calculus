//! Line-oriented files of entries, the layout of every definition file.
//!
//! ```text
//! -- Church booleans.
//!
//! true  = λa b. a
//! false = λa b. b
//! xor   = λp q.                  -- an entry starts in the first column
//!           p (not q) q          -- and continues on indented lines
//! ```
//!
//! [`entries`] splits such a text into its [entries](Entry) and leaves what
//! an entry says to its caller: a definition `name = term`, a keyed line
//! `term λx. x`, or anything else that fits the layout. Every piece it hands
//! out is a [`Fragment`], which knows where in the text it stands, so that
//! whatever is later found wrong inside one can be reported at its place in
//! the file.
//!
//! # The layout
//!
//! * The text is read line by line. A line ends at a line feed; carriage
//!   returns directly in front of it belong to the line ending, so files
//!   with Windows line endings read the same.
//! * A line without anything but white space is *blank*, and a line whose
//!   first characters after any white space are `--` is a *comment line*.
//!   Neither belongs to an entry and neither ends one: both may stand
//!   anywhere, also between the lines of an entry.
//! * Any other line that starts in the first column begins an entry and is
//!   its [head](Entry::head).
//! * Any other line that starts with white space continues the entry above
//!   it. Those lines are the entry's [body](Entry::body). An indented line
//!   with no entry above it is an [error](EntriesErrorKind::NothingToContinue).
//! * A comment may also follow the text of a line. It is not removed: the
//!   notations of this crate skip comments themselves, and
//!   [`Fragment::without_comment`] cuts one off where a line is read in
//!   another way.
//! * The text must be shorter than 4 GiB, like every source text of this
//!   crate: positions are 32 bits wide.

mod entry;
mod error;
mod fragment;
#[cfg(test)]
mod tests;

pub use self::entry::Entry;
pub use self::error::{EntriesError, EntriesErrorKind};
pub use self::fragment::Fragment;
use crate::source::{LineNumber, Span};

/// Splits `source` into its entries, in the order they stand in.
///
/// ```
/// use lambda_syntax::entries::entries;
///
/// let source = "-- Booleans.\ntrue = λa b. a\nnot = λp.\n    p false true\n";
/// let entries = entries(source)?;
/// assert_eq!(entries.len(), 2);
/// assert_eq!(entries[1].head().text, "not = λp.");
/// assert_eq!(entries[1].body().text, "p false true");
/// assert_eq!(entries[1].whole().text, "not = λp.\n    p false true");
/// assert_eq!(entries[1].line().get(), 3);
/// assert_eq!(entries[1].body().span().text(source), "p false true");
/// # Ok::<(), lambda_syntax::entries::EntriesError>(())
/// ```
///
/// # Errors
///
/// Fails on an indented line that has no entry above it to continue, and on
/// a text of 4 GiB or more. Nothing else is wrong with a text as far as its
/// layout goes: what the entries say is for the caller to judge.
pub fn entries(source: &str) -> Result<Vec<Entry<'_>>, EntriesError> {
    split(source, LONGEST_SOURCE)
}

/// The longest text whose positions fit a [`Span`].
const LONGEST_SOURCE: usize = u32::MAX as usize;

/// An entry whose last line has not been seen yet, as offsets into the
/// source.
struct Open {
    start: usize,
    head_end: usize,
    /// Where the first line that continues the entry starts, after its
    /// indentation.
    body_start: Option<usize>,
    end: usize,
    line: LineNumber,
}

impl Open {
    fn close(self, source: &str) -> Entry<'_> {
        let whole = Fragment { text: &source[self.start..self.end], offset: position(self.start) };
        let head_length = self.head_end - self.start;
        let body_start = self.body_start.map_or(whole.text.len(), |start| start - self.start);
        Entry::new(whole, head_length, body_start, self.line)
    }
}

/// [`entries`] with the size it refuses as a parameter, so that the refusal
/// can be tested on a text that is not 4 GiB long.
fn split(source: &str, longest: usize) -> Result<Vec<Entry<'_>>, EntriesError> {
    debug_assert!(longest <= LONGEST_SOURCE, "positions must fit 32 bits");
    if source.len() > longest {
        return Err(EntriesError { kind: EntriesErrorKind::SourceTooLarge, span: Span::empty(0) });
    }
    let mut entries = Vec::new();
    let mut open: Option<Open> = None;
    let mut next_line_start = 0;
    let mut next_line = LineNumber::FIRST;
    for raw in source.split_inclusive('\n') {
        let start = next_line_start;
        let number = next_line;
        next_line_start += raw.len();
        next_line = next_line.next();

        let line = raw.strip_suffix('\n').unwrap_or(raw).trim_end_matches('\r');
        let content = line.trim_start();
        if content.is_empty() || content.starts_with("--") {
            continue;
        }
        let end = start + line.len();
        let indentation = line.len() - content.len();
        if indentation > 0 {
            let Some(continued) = open.as_mut() else {
                let content_end = start + line.trim_end().len();
                return Err(EntriesError {
                    kind: EntriesErrorKind::NothingToContinue,
                    span: Span::new(position(start + indentation), position(content_end)),
                });
            };
            continued.body_start.get_or_insert(start + indentation);
            continued.end = end;
            continue;
        }
        if let Some(finished) = open.take() {
            entries.push(finished.close(source));
        }
        open = Some(Open { start, head_end: end, body_start: None, end, line: number });
    }
    if let Some(finished) = open {
        entries.push(finished.close(source));
    }
    Ok(entries)
}

/// A byte offset as a span coordinate. [`split`] has checked that the whole
/// source fits.
fn position(offset: usize) -> u32 {
    u32::try_from(offset).expect("the source was checked to be shorter than 4 GiB")
}
