//! Definition files: groups of definitions as plain text.
//!
//! ```text
//! -- Church booleans: a truth value chooses between two alternatives.
//!
//! true  = λa b. a
//! false = λa b. b
//! not   = λp. p false true           -- a comment may follow a definition
//! xor   = λp q.
//!           p (not q) q              -- an indented line continues the term
//! ```
//!
//! # Grammar
//!
//! ```text
//! file       := definition*
//! definition := NAME "=" term        -- NAME starts in the first column
//! ```
//!
//! * The file is read line by line. A line that starts in its first column
//!   begins a definition: a name, an equals sign, and the beginning of a
//!   term. A line that starts with white space continues the term of the
//!   definition above it. Blank lines are ignored everywhere.
//! * A comment runs from `--` to the end of the line, as in the named
//!   notation, and may stand on a line of its own or after anything else.
//! * A `NAME` starts with a letter or an underscore and continues with
//!   letters, digits, underscores and primes: whatever the named notation
//!   reads as one variable.
//! * A `term` is written in the named notation of [`lambda_syntax::named`].
//!   It must be closed. Besides the variables it binds itself it may
//!   mention the definitions above it in the file and every definition the
//!   library already has. As in that notation, a bound variable hides a
//!   definition of the same name.
//! * Definitions are final and are read in order: a name cannot be defined
//!   twice, neither in one file nor across the files of a library, and a
//!   term cannot mention a definition that comes later, or itself.
//!   Recursion is written with a fixed-point combinator.
//! * A name that starts with an underscore is *local* to its file: the
//!   definitions below it can mention it, but it does not become a
//!   definition of the library and another file may use the name again.
//!   Local names are for helpers that are only correct under conditions
//!   their users guarantee, and that should therefore not be handed out.
//!
//! [`Library::load`](super::Library::load) adds a whole file or, if anything
//! is wrong with it, nothing. A [`LoadError`] names the file, the definition
//! and the position, and [`LoadError::render`] shows the offending line.

mod error;
#[cfg(test)]
mod tests;

use lambda_syntax::Span;

pub use self::error::{LoadError, LoadErrorKind};
use super::namespace::{is_name_continue, is_name_start};

/// The text of a definition file and the name it goes by in messages.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct DefinitionFile<'text> {
    /// What to call the file in errors and origins, typically its path.
    pub name: &'text str,
    /// The contents of the file.
    pub text: &'text str,
}

/// One definition as it stands in a file, before its term is parsed.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Entry<'text> {
    /// The name being defined.
    pub name: &'text str,
    /// Where the name stands in the file.
    pub name_span: Span,
    /// The text of the term: everything after the `=`, including the
    /// continuation lines.
    pub term: &'text str,
    /// The offset in the file at which [`term`](Self::term) starts.
    pub term_offset: u32,
    /// The line on which the definition starts, counted from one.
    pub line: usize,
}

impl Entry<'_> {
    /// Whether the definition is local to its file: whether its name starts
    /// with an underscore.
    #[must_use]
    pub fn is_local(&self) -> bool {
        is_local_name(self.name)
    }
}

/// Whether a definition of this name in a file stays local to the file.
pub(super) fn is_local_name(name: &str) -> bool {
    name.starts_with('_')
}

/// A definition whose term may still continue on later lines.
struct Open<'text> {
    name: &'text str,
    name_span: Span,
    term_start: usize,
    line: usize,
}

impl<'text> DefinitionFile<'text> {
    /// Splits the file into its definitions without parsing their terms.
    ///
    /// # Errors
    ///
    /// Fails if a line in the first column does not begin with `NAME =`, if
    /// an indented line has no definition to continue, and if the file is
    /// larger than 4 GiB.
    pub fn entries(&self) -> Result<Vec<Entry<'text>>, LoadError> {
        let text = self.text;
        if u32::try_from(text.len()).is_err() {
            return Err(self.error(None, LoadErrorKind::SourceTooLarge, Span::empty(0)));
        }
        let span = |start: usize, end: usize| {
            let position =
                |offset| u32::try_from(offset).expect("the length of the file was checked");
            Span::new(position(start), position(end))
        };
        let close = |open: Open<'text>, end: usize| {
            let term = text[open.term_start..end].trim_end();
            Entry {
                name: open.name,
                name_span: open.name_span,
                term,
                term_offset: span(open.term_start, open.term_start).start,
                line: open.line,
            }
        };

        let mut entries = Vec::new();
        let mut open: Option<Open<'text>> = None;
        let mut line_start = 0;
        for (line_index, line) in text.split_inclusive('\n').enumerate() {
            let start = line_start;
            line_start += line.len();
            let content = line.trim_end();
            let unindented = content.trim_start();
            if unindented.is_empty() || unindented.starts_with("--") {
                continue;
            }
            let indentation = content.len() - unindented.len();
            if indentation > 0 {
                if open.is_none() {
                    let kind = LoadErrorKind::UnexpectedIndentation;
                    let at = span(start + indentation, start + content.len());
                    return Err(self.error(None, kind, at));
                }
                continue;
            }
            if let Some(finished) = open.take() {
                entries.push(close(finished, start));
            }
            let name_length = name_length(content);
            if name_length == 0 {
                let first = content.chars().next().map_or(0, char::len_utf8);
                let kind = LoadErrorKind::ExpectedName;
                return Err(self.error(None, kind, span(start, start + first)));
            }
            let name = &content[..name_length];
            let after_name = content[name_length..].trim_start();
            let after_name_start = start + content.len() - after_name.len();
            if !after_name.starts_with('=') {
                let found = after_name.chars().next().map_or(0, char::len_utf8);
                let at = span(after_name_start, after_name_start + found);
                return Err(self.error(Some(name), LoadErrorKind::MissingEquals, at));
            }
            open = Some(Open {
                name,
                name_span: span(start, start + name_length),
                term_start: after_name_start + '='.len_utf8(),
                line: line_index + 1,
            });
        }
        if let Some(finished) = open.take() {
            entries.push(close(finished, text.len()));
        }
        Ok(entries)
    }

    /// An error in this file.
    pub(super) fn error(
        &self,
        definition: Option<&str>,
        kind: LoadErrorKind,
        span: Span,
    ) -> LoadError {
        LoadError {
            file: self.name.to_owned(),
            definition: definition.map(str::to_owned),
            kind,
            span,
        }
    }
}

/// The length in bytes of the name at the start of `line`; zero if the line
/// does not start with one.
fn name_length(line: &str) -> usize {
    if !line.chars().next().is_some_and(is_name_start) {
        return 0;
    }
    line.char_indices()
        .find(|&(_, character)| !is_name_continue(character))
        .map_or(line.len(), |(offset, _)| offset)
}
