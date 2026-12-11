//! Adding a whole definition file.

use lambda_syntax::named::{self, ParseOptions};
use lambda_syntax::{Span, SyntaxErrorKind};

use super::Library;
use super::file::{DefinitionFile, Entry, LoadError, LoadErrorKind, is_local_name};
use super::namespace::{Definition, Origin};

impl Library {
    /// Adds every definition of `file`, in order, and returns them. The
    /// file's local definitions (names that start with an underscore) are
    /// used while reading it and then forgotten.
    ///
    /// # Errors
    ///
    /// Fails on the first problem in the file; see [`LoadErrorKind`] for
    /// what can be wrong. The library is then left as it was: none of the
    /// file's definitions is added.
    pub fn load(&mut self, file: &DefinitionFile<'_>) -> Result<&[Definition], LoadError> {
        let entries = file.entries()?;
        let already_defined = self.namespace.len();
        for position in 0..entries.len() {
            if let Err(error) = self.add_entry(file, &entries, position) {
                self.namespace.truncate(already_defined);
                return Err(error);
            }
        }
        self.namespace.retain_after(already_defined, |definition| !is_local_name(&definition.name));
        Ok(&self.namespace.all()[already_defined..])
    }

    /// Parses and adds the entry at `position`.
    fn add_entry(
        &mut self,
        file: &DefinitionFile<'_>,
        entries: &[Entry<'_>],
        position: usize,
    ) -> Result<(), LoadError> {
        let entry = entries[position];
        if let Some(existing) = self.namespace.get(entry.name) {
            let kind = LoadErrorKind::AlreadyDefined { previous: existing.origin.clone() };
            return Err(file.error(Some(entry.name), kind, entry.name_span));
        }
        let options = ParseOptions { free_variables: &[], definitions: &self.namespace };
        let term = named::parse_with(entry.term, &mut self.store, &options).map_err(|error| {
            let kind = match error.kind {
                SyntaxErrorKind::UnboundVariable(name) => {
                    // Earlier entries are in the namespace, so an unbound
                    // name can only be this entry's or a later one's.
                    match entries[position..].iter().find(|later| later.name == name) {
                        Some(later) if later.line == entry.line => LoadErrorKind::DefinedByItself,
                        Some(later) => LoadErrorKind::DefinedLater { name, line: later.line },
                        None => LoadErrorKind::UnknownName(name),
                    }
                }
                malformed => LoadErrorKind::MalformedTerm(malformed),
            };
            let span =
                Span::new(error.span.start + entry.term_offset, error.span.end + entry.term_offset);
            file.error(Some(entry.name), kind, span)
        })?;
        self.namespace.add(Definition {
            name: entry.name.to_owned(),
            term,
            origin: Origin::File { file: file.name.to_owned(), line: entry.line },
        });
        Ok(())
    }
}
