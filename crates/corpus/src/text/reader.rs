//! Assembling entries into definitions and cases, and checking them.

use std::collections::HashMap;
use std::sync::Arc;

use lambda_syntax::named::{self, NoDefinitions, ParseOptions};
use lambda_syntax::{Span, SyntaxErrorKind};
use lambda_term::{Index, TermId, TermStore};

use super::entries::{Entry, Fragment, entries};
use super::error::{Key, ReadError, ReadErrorKind};
use crate::case::{Case, Definition, Expectation, NamedCase};

/// Reads a collection of cases from text in the format this module
/// documents.
///
/// The cases come back in the order of the file. Each can be decoded into
/// any store, any number of times; the reader has already checked that this
/// succeeds.
///
/// # Errors
///
/// Fails on the first problem in the file. The error carries the position;
/// [`ReadError::render`] shows it with the offending line.
pub fn read(source: &str) -> Result<Vec<Case>, ReadError> {
    if u32::try_from(source.len()).is_err() {
        let kind = ReadErrorKind::Syntax(SyntaxErrorKind::SourceTooLarge);
        return Err(ReadError::new(kind, Span::empty(0)));
    }
    let mut reader = Reader::new(source);
    for entry in entries(source)? {
        reader.entry(entry)?;
    }
    reader.finish()
}

/// A case whose entries are still being collected.
struct OpenCase<'source> {
    name: Fragment<'source>,
    /// The `case` key together with the name: where problems of the case as
    /// a whole are reported.
    header: Span,
    free_variables: Option<Vec<&'source str>>,
    term: Option<Fragment<'source>>,
    normal: Option<Fragment<'source>>,
    diverges: bool,
}

struct Reader<'source> {
    source: &'source str,
    /// Where every term is parsed once, to check it.
    scratch: TermStore,
    definitions: Vec<Definition>,
    /// The definitions so far as terms of the scratch store.
    defined: HashMap<&'source str, TermId>,
    /// `definitions` in the form the cases share, until a new definition
    /// makes it stale.
    shared_definitions: Option<Arc<[Definition]>>,
    open: Option<OpenCase<'source>>,
    /// The line each case name was first used on.
    case_lines: HashMap<&'source str, usize>,
    cases: Vec<Case>,
}

impl<'source> Reader<'source> {
    fn new(source: &'source str) -> Self {
        Self {
            source,
            scratch: TermStore::new(),
            definitions: Vec::new(),
            defined: HashMap::new(),
            shared_definitions: None,
            open: None,
            case_lines: HashMap::new(),
            cases: Vec::new(),
        }
    }

    fn entry(&mut self, entry: Entry<'source>) -> Result<(), ReadError> {
        let Some(key) = Key::from_word(entry.word.text) else {
            let kind = ReadErrorKind::UnknownKey(entry.word.text.to_owned());
            return Err(ReadError::new(kind, entry.word.span()));
        };
        if let (false, Some(continuation)) = (key.takes_term(), entry.continuation) {
            return Err(ReadError::new(ReadErrorKind::UnexpectedContinuation, continuation));
        }
        let at_key = |kind: ReadErrorKind| ReadError::new(kind, entry.word.span());
        match key {
            Key::Let => {
                self.close_case()?;
                self.define(entry)
            }
            Key::Case => {
                self.close_case()?;
                self.open_case(entry)
            }
            Key::Free => {
                if self.described_case(key, entry)?.free_variables.is_some() {
                    return Err(at_key(ReadErrorKind::DuplicateKey(key)));
                }
                let names = self.free_variables(entry)?;
                self.described_case(key, entry)?.free_variables = Some(names);
                Ok(())
            }
            Key::Term => match self.described_case(key, entry)?.term.replace(entry.value) {
                Some(_) => Err(at_key(ReadErrorKind::DuplicateKey(key))),
                None => Ok(()),
            },
            Key::Normal => {
                let case = self.described_case(key, entry)?;
                if case.diverges {
                    return Err(at_key(ReadErrorKind::ConflictingExpectations));
                }
                match case.normal.replace(entry.value) {
                    Some(_) => Err(at_key(ReadErrorKind::DuplicateKey(key))),
                    None => Ok(()),
                }
            }
            Key::Diverges => {
                let case = self.described_case(key, entry)?;
                if case.normal.is_some() {
                    return Err(at_key(ReadErrorKind::ConflictingExpectations));
                }
                if std::mem::replace(&mut case.diverges, true) {
                    return Err(at_key(ReadErrorKind::DuplicateKey(key)));
                }
                let value = entry.line.without_comment().trimmed();
                if value.text.is_empty() {
                    Ok(())
                } else {
                    Err(ReadError::new(ReadErrorKind::UnexpectedValue(key), value.span()))
                }
            }
        }
    }

    /// The case that an entry with `key` describes: the open one.
    fn described_case(
        &mut self,
        key: Key,
        entry: Entry<'source>,
    ) -> Result<&mut OpenCase<'source>, ReadError> {
        self.open
            .as_mut()
            .ok_or_else(|| ReadError::new(ReadErrorKind::OutsideCase(key), entry.word.span()))
    }

    /// Handles `let NAME = term`.
    fn define(&mut self, entry: Entry<'source>) -> Result<(), ReadError> {
        let after_key = entry.value.trimmed_start();
        let name_length = after_key
            .text
            .find(|character: char| character.is_whitespace() || character == '=')
            .unwrap_or(after_key.text.len());
        let name = after_key.part(&after_key.text[..name_length]);
        if name.text.is_empty() {
            return Err(ReadError::new(ReadErrorKind::MissingName(Key::Let), name.start()));
        }
        self.check_name(name)?;
        if self.defined.contains_key(name.text) {
            let kind = ReadErrorKind::DuplicateDefinition(name.text.to_owned());
            return Err(ReadError::new(kind, name.span()));
        }
        let after_name = after_key.after(name_length).trimmed_start();
        let Some(term) = after_name.text.strip_prefix('=') else {
            return Err(ReadError::new(ReadErrorKind::ExpectedEquals, after_name.start()));
        };
        let term = after_name.part(term);
        let parsed = self.parse(term, &[])?;
        self.defined.insert(name.text, parsed);
        self.definitions
            .push(Definition { name: name.text.to_owned(), source: term.text.trim().to_owned() });
        self.shared_definitions = None;
        Ok(())
    }

    /// Handles `case name`.
    fn open_case(&mut self, entry: Entry<'source>) -> Result<(), ReadError> {
        let name = entry.line.without_comment().trimmed();
        if name.text.is_empty() {
            let after_key = Span::empty(entry.word.span().end);
            return Err(ReadError::new(ReadErrorKind::MissingName(Key::Case), after_key));
        }
        let line = name.span().location(self.source).line;
        if let Some(&first_line) = self.case_lines.get(name.text) {
            let kind = ReadErrorKind::DuplicateCase { name: name.text.to_owned(), first_line };
            return Err(ReadError::new(kind, name.span()));
        }
        self.case_lines.insert(name.text, line);
        self.open = Some(OpenCase {
            name,
            header: Span::new(entry.word.span().start, name.span().end),
            free_variables: None,
            term: None,
            normal: None,
            diverges: false,
        });
        Ok(())
    }

    /// Reads the names of `free NAME+`.
    fn free_variables(&mut self, entry: Entry<'source>) -> Result<Vec<&'source str>, ReadError> {
        let mut names: Vec<&'source str> = Vec::new();
        for name in entry.line.without_comment().words() {
            self.check_name(name)?;
            if names.contains(&name.text) {
                let kind = ReadErrorKind::DuplicateFreeVariable(name.text.to_owned());
                return Err(ReadError::new(kind, name.span()));
            }
            names.push(name.text);
        }
        if names.is_empty() {
            let after_key = Span::empty(entry.word.span().end);
            return Err(ReadError::new(ReadErrorKind::MissingName(Key::Free), after_key));
        }
        Ok(names)
    }

    /// Finishes the open case, if there is one: checks that it is complete
    /// and that its terms are what they claim to be.
    fn close_case(&mut self) -> Result<(), ReadError> {
        let Some(case) = self.open.take() else {
            return Ok(());
        };
        let Some(term) = case.term else {
            return Err(ReadError::new(ReadErrorKind::MissingTerm, case.header));
        };
        let free_variables = case.free_variables.unwrap_or_default();
        let parsed_term = self.parse(term, &free_variables)?;
        let expectation = match (case.normal, case.diverges) {
            (Some(normal), false) => {
                let parsed_normal = self.parse(normal, &free_variables)?;
                if self.scratch.has_redex(parsed_normal) {
                    let kind = ReadErrorKind::ExpectationNotNormal;
                    return Err(ReadError::new(kind, normal.trimmed().span()));
                }
                Expectation::NormalForm(normal.text.trim().to_owned())
            }
            (None, true) => {
                if self.scratch.is_normal(parsed_term) {
                    let kind = ReadErrorKind::NormalTermCannotDiverge;
                    return Err(ReadError::new(kind, term.trimmed().span()));
                }
                Expectation::Diverges
            }
            (None, false) => {
                return Err(ReadError::new(ReadErrorKind::MissingExpectation, case.header));
            }
            (Some(_), true) => unreachable!("the second expectation of a case is rejected"),
        };
        let definitions = self
            .shared_definitions
            .get_or_insert_with(|| Arc::from(self.definitions.as_slice()))
            .clone();
        let named = NamedCase {
            definitions,
            free_variables: free_variables.iter().map(|&name| name.to_owned()).collect(),
            term: term.text.trim().to_owned(),
            expectation,
        };
        let line = case.header.location(self.source).line;
        self.cases.push(Case::named(case.name.text.to_owned(), line, named));
        Ok(())
    }

    fn finish(mut self) -> Result<Vec<Case>, ReadError> {
        self.close_case()?;
        if self.cases.is_empty() {
            let end = u32::try_from(self.source.len()).expect("the length was checked by `read`");
            return Err(ReadError::new(ReadErrorKind::NoCases, Span::empty(end)));
        }
        Ok(self.cases)
    }

    /// Parses a term of the file into the scratch store.
    fn parse(
        &mut self,
        term: Fragment<'source>,
        free_variables: &[&str],
    ) -> Result<TermId, ReadError> {
        let options = ParseOptions { free_variables, definitions: &self.defined };
        named::parse_with(term.text, &mut self.scratch, &options)
            .map_err(|error| ReadError::in_term(error, term.offset))
    }

    /// Checks that the named notation reads `name` as one variable, by asking
    /// its parser: the name, with itself in scope, must be that variable.
    fn check_name(&mut self, name: Fragment<'source>) -> Result<(), ReadError> {
        let options = ParseOptions { free_variables: &[name.text], definitions: &NoDefinitions };
        let variable = self.scratch.var(Index::ZERO);
        if named::parse_with(name.text, &mut self.scratch, &options) == Ok(variable) {
            Ok(())
        } else {
            let kind = ReadErrorKind::InvalidName(name.text.to_owned());
            Err(ReadError::new(kind, name.span()))
        }
    }
}
