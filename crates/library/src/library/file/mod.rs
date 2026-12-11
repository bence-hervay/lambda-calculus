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
use lambda_syntax::entries::{self, EntriesErrorKind};

pub use self::error::{LoadError, LoadErrorKind};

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

impl<'text> DefinitionFile<'text> {
    /// Splits the file into its definitions without parsing their terms.
    ///
    /// The layout of the file, with its continuation lines and comments, is
    /// that of [`lambda_syntax::entries`]; what is read here is the
    /// `NAME =` at the start of each entry.
    ///
    /// # Errors
    ///
    /// Fails if a line in the first column does not begin with `NAME =`, if
    /// an indented line has no definition to continue, and if the file is
    /// larger than 4 GiB.
    pub fn entries(&self) -> Result<Vec<Entry<'text>>, LoadError> {
        let entries = entries::entries(self.text).map_err(|error| {
            let kind = match error.kind {
                EntriesErrorKind::NothingToContinue => LoadErrorKind::UnexpectedIndentation,
                EntriesErrorKind::SourceTooLarge => LoadErrorKind::SourceTooLarge,
            };
            self.error(None, kind, error.span)
        })?;
        entries.iter().map(|entry| self.definition(entry)).collect()
    }

    /// Reads an entry of the file as `NAME = term`.
    fn definition(&self, entry: &entries::Entry<'text>) -> Result<Entry<'text>, LoadError> {
        let head = entry.head().trimmed_end();
        let Some((name, after_name)) = head.split_name() else {
            let first = head.text.chars().next().map_or(0, char::len_utf8);
            return Err(self.error(None, LoadErrorKind::ExpectedName, head.before(first).span()));
        };
        let after_name = after_name.trimmed_start();
        if !after_name.text.starts_with('=') {
            let found = after_name.text.chars().next().map_or(0, char::len_utf8);
            let at = after_name.before(found).span();
            return Err(self.error(Some(name.text), LoadErrorKind::MissingEquals, at));
        }
        // The term runs from the equals sign to the end of the entry.
        let term_start = (after_name.offset - entry.whole().offset) as usize + '='.len_utf8();
        let term = entry.whole().after(term_start).trimmed_end();
        Ok(Entry {
            name: name.text,
            name_span: name.span(),
            term: term.text,
            term_offset: term.offset,
            line: entry.line().get() as usize,
        })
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
