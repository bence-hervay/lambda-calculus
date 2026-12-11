//! Splitting a file into entries: keyed lines with their continuations.

use lambda_syntax::Span;

use super::error::{ReadError, ReadErrorKind};

/// A piece of the file that remembers where it is.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Fragment<'source> {
    pub(super) text: &'source str,
    /// The byte offset of `text` in the file.
    pub(super) offset: u32,
}

impl<'source> Fragment<'source> {
    /// The fragment `text`, which must be a slice of `source`.
    fn of(source: &'source str, text: &'source str) -> Self {
        let offset = text.as_ptr() as usize - source.as_ptr() as usize;
        debug_assert!(offset + text.len() <= source.len(), "the text is part of the source");
        Self { text, offset: position(offset) }
    }

    /// The part `text` of this fragment, which must be a slice of it.
    pub(super) fn part(self, text: &'source str) -> Self {
        Self::of(self.text, text).shifted(self.offset)
    }

    fn shifted(self, by: u32) -> Self {
        Self { text: self.text, offset: self.offset + by }
    }

    /// Where the fragment is in the file.
    pub(super) fn span(self) -> Span {
        Span::new(self.offset, self.offset + position(self.text.len()))
    }

    /// The empty span just before the fragment.
    pub(super) fn start(self) -> Span {
        Span::empty(self.offset)
    }

    /// The fragment without surrounding whitespace.
    pub(super) fn trimmed(self) -> Self {
        self.part(self.text.trim())
    }

    /// The fragment without leading whitespace.
    pub(super) fn trimmed_start(self) -> Self {
        self.part(self.text.trim_start())
    }

    /// The fragment up to the comment that ends its first line, if there is
    /// one. Only meaningful for a fragment within one line.
    pub(super) fn without_comment(self) -> Self {
        match self.text.find("--") {
            Some(comment) => self.part(&self.text[..comment]),
            None => self,
        }
    }

    /// The part after the first `length` bytes.
    pub(super) fn after(self, length: usize) -> Self {
        self.part(&self.text[length..])
    }

    /// The whitespace-separated words of the fragment.
    pub(super) fn words(self) -> impl Iterator<Item = Fragment<'source>> {
        self.text.split_whitespace().map(move |word| self.part(word))
    }
}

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
}

/// Splits `source`, which must be shorter than 4 GiB, into its entries.
///
/// # Errors
///
/// Fails on an indented line that comes before the first entry.
pub(super) fn entries(source: &str) -> Result<Vec<Entry<'_>>, ReadError> {
    let mut entries: Vec<Entry<'_>> = Vec::new();
    for line in source.split_inclusive('\n') {
        let line = Fragment::of(source, line.trim_end_matches(['\n', '\r']));
        let content = line.trimmed();
        if content.text.is_empty() || content.text.starts_with("--") {
            continue;
        }
        if line.text.starts_with(char::is_whitespace) {
            let Some(entry) = entries.last_mut() else {
                let kind = ReadErrorKind::UnexpectedContinuation;
                return Err(ReadError::new(kind, content.span()));
            };
            let end = (line.offset - entry.value.offset) as usize + line.text.len();
            let start = entry.value.offset as usize;
            entry.value = Fragment::of(source, &source[start..start + end]);
            entry.continuation.get_or_insert(content.span());
            continue;
        }
        let word_end = line
            .text
            .find(char::is_whitespace)
            .into_iter()
            .chain(line.text.find("--"))
            .min()
            .unwrap_or(line.text.len());
        let rest = line.after(word_end);
        entries.push(Entry {
            word: line.part(&line.text[..word_end]),
            line: rest,
            value: rest,
            continuation: None,
        });
    }
    Ok(entries)
}

/// A byte offset as a span coordinate. The reader checks up front that the
/// whole file fits.
fn position(offset: usize) -> u32 {
    u32::try_from(offset).expect("the file was checked to be shorter than 4 GiB")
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
