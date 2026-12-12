//! Assembling entries into definitions and cases, and checking them.

use std::collections::HashMap;
use std::sync::Arc;

use lambda_syntax::named::{self, ParseOptions};
use lambda_syntax::{LineNumber, Span};
use lambda_term::{TermId, TermStore};

use super::entries::{Entry, Fragment, entries};
use super::error::{Key, ReadError, ReadErrorKind};
use crate::case::{Case, Definition, Expectation, Mark, NamedCase};

/// Reads a collection of cases from text in the format this module
/// documents, as the cases of the suite called `suite`.
///
/// The cases come back in the order of the file. Each can be decoded into
/// any store, any number of times; the reader has already checked that this
/// succeeds.
///
/// # Errors
///
/// Fails on the first problem in the file. The error carries the position;
/// [`ReadError::render`] shows it with the offending line.
pub fn read(source: &str, suite: &str) -> Result<Vec<Case>, ReadError> {
    let mut reader = Reader::new(source, suite);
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
    /// The line the case starts on.
    line: LineNumber,
    free_variables: Option<Vec<&'source str>>,
    term: Option<Fragment<'source>>,
    normal: Option<Fragment<'source>>,
    diverges: bool,
    /// The marks, each with where its strategy is named.
    marks: Vec<(Mark, Span)>,
}

struct Reader<'source> {
    source: &'source str,
    /// The name of the suite, which every case shares.
    suite: Arc<str>,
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
    case_lines: HashMap<&'source str, LineNumber>,
    cases: Vec<Case>,
}

impl<'source> Reader<'source> {
    fn new(source: &'source str, suite: &str) -> Self {
        Self {
            source,
            suite: Arc::from(suite),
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
            Key::Beyond => {
                let strategy = entry.line.without_comment().trimmed();
                let case = self.described_case(key, entry)?;
                if strategy.text.is_empty() {
                    let after_key = Span::empty(entry.word.span().end);
                    return Err(ReadError::new(ReadErrorKind::MissingName(key), after_key));
                }
                let Some(mark) = Mark::beyond(strategy.text) else {
                    let kind = ReadErrorKind::UnknownStrategy(strategy.text.to_owned());
                    return Err(ReadError::new(kind, strategy.span()));
                };
                if case.marks.iter().any(|&(marked, _)| marked == mark) {
                    return Err(ReadError::new(
                        ReadErrorKind::DuplicateMark(mark),
                        strategy.span(),
                    ));
                }
                case.marks.push((mark, strategy.span()));
                Ok(())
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
        let name = after_key.before(name_length);
        if name.text.is_empty() {
            return Err(ReadError::new(ReadErrorKind::MissingName(Key::Let), name.start()));
        }
        self.check_name(name)?;
        if self.defined.contains_key(name.text) {
            let kind = ReadErrorKind::DuplicateDefinition(name.text.to_owned());
            return Err(ReadError::new(kind, name.span()));
        }
        let after_name = after_key.after(name_length).trimmed_start();
        if !after_name.text.starts_with('=') {
            return Err(ReadError::new(ReadErrorKind::ExpectedEquals, after_name.start()));
        }
        let term = after_name.after('='.len_utf8());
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
        if let Some(&first) = self.case_lines.get(name.text) {
            let kind =
                ReadErrorKind::DuplicateCase { name: name.text.to_owned(), first_line: first };
            return Err(ReadError::new(kind, name.span()));
        }
        self.case_lines.insert(name.text, entry.starts_on);
        self.open = Some(OpenCase {
            name,
            header: Span::new(entry.word.span().start, name.span().end),
            line: entry.starts_on,
            free_variables: None,
            term: None,
            normal: None,
            diverges: false,
            marks: Vec::new(),
        });
        Ok(())
    }

    /// Reads the names of `free NAME+`.
    fn free_variables(&self, entry: Entry<'source>) -> Result<Vec<&'source str>, ReadError> {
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
                if let Some(&(mark, span)) = case.marks.first() {
                    return Err(ReadError::new(ReadErrorKind::MarkedDivergence(mark), span));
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
            marks: case.marks.iter().map(|&(mark, _)| mark).collect(),
        };
        let suite = Arc::clone(&self.suite);
        self.cases.push(Case::named(suite, case.name.text.to_owned(), case.line, named));
        Ok(())
    }

    fn finish(mut self) -> Result<Vec<Case>, ReadError> {
        self.close_case()?;
        if self.cases.is_empty() {
            let end = u32::try_from(self.source.len())
                .expect("the length was checked when the entries were split");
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
        named::parse_with(term.text, &mut self.scratch, options)
            .map_err(|error| ReadError::in_term(error, term.offset))
    }

    /// Checks that the named notation reads `name` as one variable.
    fn check_name(&self, name: Fragment<'source>) -> Result<(), ReadError> {
        if named::is_name(name.text) {
            Ok(())
        } else {
            let kind = ReadErrorKind::InvalidName(name.text.to_owned());
            Err(ReadError::new(kind, name.span()))
        }
    }
}
