//! Adding a whole definition file.

use std::collections::HashMap;

use lambda_syntax::named::{self, Definitions, ParseOptions};
use lambda_syntax::{LineNumber, SyntaxErrorKind};
use lambda_term::TermId;

use super::Library;
use super::file::{DefinitionFile, Entry, LoadError, LoadErrorKind, is_internal_name};
use super::namespace::{Definition, Namespace, Origin, Recording};

/// The definitions of a file that are local to it: the internal names of a
/// file without a family.
type LocalDefinitions<'text> = HashMap<&'text str, (TermId, LineNumber)>;

/// What the term of a definition in a file may mention.
struct Scope<'load, 'text> {
    namespace: &'load Namespace,
    family: Option<&'text str>,
    local: &'load LocalDefinitions<'text>,
}

impl Definitions for Scope<'_, '_> {
    fn lookup(&self, name: &str) -> Option<TermId> {
        if !is_internal_name(name) {
            return self.namespace.get(name).map(|definition| definition.term);
        }
        match self.family {
            Some(family) => self.namespace.internal(family, name).map(|found| found.term),
            None => self.local.get(name).map(|&(term, _)| term),
        }
    }
}

impl Library {
    /// Adds every definition of `file`, in order, and returns those that
    /// became definitions of the library. The file's internal definitions
    /// (names that start with an underscore) are used while reading it;
    /// afterwards they are forgotten, or kept for the later files of the
    /// file's [family](DefinitionFile::family) if it has one.
    ///
    /// # Errors
    ///
    /// Fails on the first problem in the file; see [`LoadErrorKind`] for
    /// what can be wrong. The library is then left as it was: none of the
    /// file's definitions is added, internal ones included.
    pub fn load(&mut self, file: &DefinitionFile<'_>) -> Result<&[Definition], LoadError> {
        let entries = file.entries()?;
        let mark = self.namespace.mark();
        let already_defined = self.namespace.len();
        let mut local = LocalDefinitions::new();
        for position in 0..entries.len() {
            if let Err(error) = self.add_entry(file, &entries, position, &mut local) {
                self.namespace.rollback(mark);
                return Err(error);
            }
        }
        Ok(&self.namespace.all()[already_defined..])
    }

    /// Parses and adds the entry at `position`.
    fn add_entry<'text>(
        &mut self,
        file: &DefinitionFile<'text>,
        entries: &[Entry<'text>],
        position: usize,
        local: &mut LocalDefinitions<'text>,
    ) -> Result<(), LoadError> {
        let entry = entries[position];
        let origin = || Origin::File { file: file.name.to_owned(), line: entry.line };
        let previous = match (entry.is_internal(), file.family) {
            (false, _) => self.namespace.get(entry.name).map(|found| found.origin.clone()),
            (true, Some(family)) => {
                self.namespace.internal(family, entry.name).map(|found| found.origin.clone())
            }
            (true, None) => local
                .get(entry.name)
                .map(|&(_, line)| Origin::File { file: file.name.to_owned(), line }),
        };
        if let Some(previous) = previous {
            let kind = LoadErrorKind::AlreadyDefined { previous };
            return Err(file.error(Some(entry.name), kind, entry.name_span));
        }
        let scope = Scope { namespace: &self.namespace, family: file.family, local };
        let recording = Recording::new(&scope);
        let options = ParseOptions { free_variables: &[], definitions: &recording };
        let term = named::parse_with(entry.term, &mut self.store, &options).map_err(|error| {
            let kind = match error.kind {
                SyntaxErrorKind::UnboundVariable(name) => {
                    // Earlier entries are in scope, so an unbound name can
                    // only be this entry's or a later one's.
                    match entries[position..].iter().find(|later| later.name == name) {
                        Some(later) if later.line == entry.line => LoadErrorKind::DefinedByItself,
                        Some(later) => LoadErrorKind::DefinedLater { name, line: later.line },
                        None => LoadErrorKind::UnknownName(name),
                    }
                }
                malformed => LoadErrorKind::MalformedTerm(malformed),
            };
            file.error(Some(entry.name), kind, error.span.offset_by(entry.term_offset))
        })?;
        let mentions = recording.into_mentions();
        let definition =
            move || Definition { name: entry.name.to_owned(), term, origin: origin(), mentions };
        match (entry.is_internal(), file.family) {
            (false, _) => self.namespace.add(definition()),
            (true, Some(family)) => self.namespace.add_internal(family, definition()),
            (true, None) => {
                local.insert(entry.name, (term, entry.line));
                self.namespace.add_named_term(term);
            }
        }
        Ok(())
    }
}
