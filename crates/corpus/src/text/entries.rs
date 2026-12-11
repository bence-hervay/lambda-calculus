//! Entries as this format reads them: a key in the first column and its
//! value.
//!
//! The layout itself (which line begins an entry, which continues one, what
//! is a comment, how large a file may be) is that of
//! [`lambda_syntax::entries`]. This module only says what the first line of
//! an entry means here.

use lambda_syntax::entries::{EntriesError, EntriesErrorKind};
use lambda_syntax::{LineNumber, Span, SyntaxErrorKind};

pub(super) use lambda_syntax::entries::Fragment;

use super::error::{ReadError, ReadErrorKind};

/// A keyed line and the indented lines that continue it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Entry<'source> {
    /// The word in the first column, which should be a key.
    pub(super) word: Fragment<'source>,
    /// What follows the word on its own line.
    pub(super) line: Fragment<'source>,
    /// What follows the word up to the end of the last continuation line.
    pub(super) value: Fragment<'source>,
    /// The first line that continues the entry, if any does.
    pub(super) continuation: Option<Span>,
    /// The line the entry starts on.
    pub(super) starts_on: LineNumber,
}

/// Splits `source` into its entries.
///
/// # Errors
///
/// Fails on an indented line that comes before the first entry, and on a
/// file of 4 GiB or more.
pub(super) fn entries(source: &str) -> Result<Vec<Entry<'_>>, ReadError> {
    let entries = lambda_syntax::entries::entries(source).map_err(layout_error)?;
    Ok(entries.iter().map(keyed).collect())
}

/// Reads the head of an entry as a key followed by the rest of its line.
fn keyed<'source>(entry: &lambda_syntax::entries::Entry<'source>) -> Entry<'source> {
    let head = entry.head();
    // The key ends at white space, or at a comment that follows it directly.
    let word_end = head
        .text
        .find(char::is_whitespace)
        .into_iter()
        .chain(head.text.find("--"))
        .min()
        .unwrap_or(head.text.len());
    let body = entry.body();
    Entry {
        word: head.before(word_end),
        line: head.after(word_end),
        value: entry.whole().after(word_end),
        continuation: (!body.is_empty()).then(|| body.first_line().span()),
        starts_on: entry.line(),
    }
}

/// A problem of the layout as an error of this format.
fn layout_error(error: EntriesError) -> ReadError {
    let kind = match error.kind {
        EntriesErrorKind::NothingToContinue => ReadErrorKind::UnexpectedContinuation,
        EntriesErrorKind::SourceTooLarge => ReadErrorKind::Syntax(SyntaxErrorKind::SourceTooLarge),
    };
    ReadError::new(kind, error.span)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn summary(source: &str) -> Vec<(&str, &str, &str)> {
        entries(source)
            .unwrap()
            .into_iter()
            .map(|entry| (entry.word.text, entry.line.text, entry.value.text))
            .collect()
    }

    #[test]
    fn a_word_in_the_first_column_begins_an_entry() {
        assert_eq!(
            summary("case one\nterm λx. x\ndiverges\n"),
            [("case", " one", " one"), ("term", " λx. x", " λx. x"), ("diverges", "", "")]
        );
    }

    #[test]
    fn indented_lines_extend_the_value_of_the_entry_above() {
        let source = "term f\n  a\n\tb\nnormal c";
        assert_eq!(summary(source), [("term", " f", " f\n  a\n\tb"), ("normal", " c", " c")]);
        let entry = entries(source).unwrap()[0];
        let first_continuation = u32::try_from(source.find('a').unwrap()).unwrap();
        assert_eq!(entry.continuation, Some(Span::new(first_continuation, first_continuation + 1)));
        assert_eq!(entries(source).unwrap()[1].continuation, None);
    }

    #[test]
    fn blank_lines_and_comment_lines_belong_to_no_entry() {
        let source = "-- title\n\nterm f\n\n  -- about a\n  a\n-- trailing\n\n";
        // The lines between the entry and its continuation lie inside the
        // value, where the term parser skips them like any other comment.
        assert_eq!(summary(source), [("term", " f", " f\n\n  -- about a\n  a")]);
        assert_eq!(summary("  -- an indented comment is still a comment\n"), []);
        assert_eq!(summary(""), []);
    }

    #[test]
    fn a_comment_may_follow_the_key_directly() {
        assert_eq!(summary("diverges-- no value"), [("diverges", "-- no value", "-- no value")]);
    }

    #[test]
    fn windows_line_endings_are_not_part_of_any_value() {
        assert_eq!(
            summary("case one\r\nterm x\r\n  y\r\n"),
            [("case", " one", " one"), ("term", " x", " x\r\n  y")]
        );
    }

    #[test]
    fn fragments_know_where_they_are() {
        let source = "case one\nfree  a  bc -- names\n";
        let entry = entries(source).unwrap()[1];
        assert_eq!(entry.word.span(), Span::new(9, 13));
        let names = entry.line.without_comment();
        assert_eq!(names.text, "  a  bc ");
        let words: Vec<(&str, Span)> = names.words().map(|word| (word.text, word.span())).collect();
        assert_eq!(words, [("a", Span::new(15, 16)), ("bc", Span::new(18, 20))]);
        assert_eq!(names.trimmed().span(), Span::new(15, 20));
        assert_eq!(names.trimmed_start().text, "a  bc ");
        assert_eq!(names.start(), Span::empty(13));
        assert_eq!(names.after(3).text, "  bc ");
    }

    #[test]
    fn an_indented_line_before_any_entry_is_an_error() {
        let error = entries("-- title\n  term x\n").unwrap_err();
        assert_eq!(error.kind, ReadErrorKind::UnexpectedContinuation);
        assert_eq!(error.span, Span::new(11, 17));
    }
}
