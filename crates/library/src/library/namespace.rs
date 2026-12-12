//! The names of a library.

use std::cell::RefCell;
use std::collections::HashMap;

use lambda_syntax::LineNumber;
use lambda_syntax::named::Definitions;
use lambda_term::TermId;

/// A named closed term.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Definition {
    /// The name.
    pub name: String,
    /// The term the name stands for.
    pub term: TermId,
    /// Where the definition was written.
    pub origin: Origin,
    /// The definitions its text mentions by name, each once, in the order
    /// in which the text first mentions them: what it depends on. Internal
    /// names count, as written. Empty for a term handed to
    /// [`Library::insert`](super::Library::insert), which has no text.
    pub mentions: Vec<Mention>,
}

/// A definition that the text of another one mentions by name.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct Mention {
    /// The name, as the text writes it.
    pub name: String,
    /// The term the name stood for.
    pub term: TermId,
}

/// Where a definition was written.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum Origin {
    /// In a definition file.
    File {
        /// The name of the file.
        file: String,
        /// The line on which the definition starts.
        line: LineNumber,
    },
    /// In a call of [`Library::define`](super::Library::define) or
    /// [`Library::insert`](super::Library::insert).
    Direct,
}

impl std::fmt::Display for Origin {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::File { file, line } => write!(formatter, "{file}:{line}"),
            Self::Direct => formatter.write_str("a direct definition"),
        }
    }
}

/// The names of a library: the definitions anyone can mention, in the order
/// they were made, and the internal definitions of each family.
#[derive(Clone, Debug, Default)]
pub(super) struct Namespace {
    definitions: Vec<Definition>,
    positions: HashMap<String, usize>,
    /// The internal definitions of every family, in the order they were
    /// made.
    internal: Vec<InternalDefinition>,
    internal_positions: HashMap<(String, String), usize>,
    /// Every term that a definition has named, whether the name is still
    /// known or was local to a file: what [`Library::link`] may bind.
    ///
    /// [`Library::link`]: super::Library::link
    named_terms: Vec<TermId>,
}

/// A definition that only the files of one family can mention.
#[derive(Clone, Debug)]
struct InternalDefinition {
    family: String,
    definition: Definition,
}

/// How much a namespace held at some moment, to return to it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Mark {
    definitions: usize,
    internal: usize,
    named_terms: usize,
}

impl Namespace {
    pub(super) fn get(&self, name: &str) -> Option<&Definition> {
        self.positions.get(name).map(|&position| &self.definitions[position])
    }

    /// The internal definition `name` of `family`.
    pub(super) fn internal(&self, family: &str, name: &str) -> Option<&Definition> {
        // The key is a pair of owned strings, and a lookup by borrowed
        // parts would need a key type of its own; internal names are looked
        // up while files are loaded, not in any hot path.
        let key = (family.to_owned(), name.to_owned());
        self.internal_positions.get(&key).map(|&position| &self.internal[position].definition)
    }

    pub(super) fn all(&self) -> &[Definition] {
        &self.definitions
    }

    pub(super) fn len(&self) -> usize {
        self.definitions.len()
    }

    /// Every term that a definition has named so far.
    pub(super) fn named_terms(&self) -> &[TermId] {
        &self.named_terms
    }

    /// Adds a definition whose name the caller has checked to be new.
    pub(super) fn add(&mut self, definition: Definition) {
        let previous = self.positions.insert(definition.name.clone(), self.definitions.len());
        debug_assert!(previous.is_none(), "the caller checks that the name is new");
        self.named_terms.push(definition.term);
        self.definitions.push(definition);
    }

    /// Adds an internal definition of `family` whose name the caller has
    /// checked to be new in that family.
    pub(super) fn add_internal(&mut self, family: &str, definition: Definition) {
        let key = (family.to_owned(), definition.name.clone());
        let previous = self.internal_positions.insert(key, self.internal.len());
        debug_assert!(previous.is_none(), "the caller checks that the name is new");
        self.named_terms.push(definition.term);
        self.internal.push(InternalDefinition { family: family.to_owned(), definition });
    }

    /// Remembers that `term` had a name that is now forgotten: the local
    /// definition of a file.
    pub(super) fn add_named_term(&mut self, term: TermId) {
        self.named_terms.push(term);
    }

    /// What the namespace holds now.
    pub(super) fn mark(&self) -> Mark {
        Mark {
            definitions: self.definitions.len(),
            internal: self.internal.len(),
            named_terms: self.named_terms.len(),
        }
    }

    /// Forgets everything that was added since `mark` was taken.
    pub(super) fn rollback(&mut self, mark: Mark) {
        for definition in self.definitions.drain(mark.definitions.min(self.definitions.len())..) {
            self.positions.remove(&definition.name);
        }
        for internal in self.internal.drain(mark.internal.min(self.internal.len())..) {
            self.internal_positions.remove(&(internal.family, internal.definition.name));
        }
        self.named_terms.truncate(mark.named_terms);
    }
}

impl Definitions for Namespace {
    fn lookup(&self, name: &str) -> Option<TermId> {
        self.get(name).map(|definition| definition.term)
    }
}

/// Definitions that remember which of them the parser asked for: how a
/// definition's [mentions](Definition::mentions) are recorded. The parser
/// asks only for names that no binder of the text binds.
pub(super) struct Recording<'definitions, D: Definitions> {
    definitions: &'definitions D,
    mentions: RefCell<Vec<Mention>>,
}

impl<'definitions, D: Definitions> Recording<'definitions, D> {
    pub(super) const fn new(definitions: &'definitions D) -> Self {
        Self { definitions, mentions: RefCell::new(Vec::new()) }
    }

    /// The names that were found, each once, in the order they were first
    /// asked for.
    pub(super) fn into_mentions(self) -> Vec<Mention> {
        self.mentions.into_inner()
    }
}

impl<D: Definitions> Definitions for Recording<'_, D> {
    fn lookup(&self, name: &str) -> Option<TermId> {
        let term = self.definitions.lookup(name)?;
        let mut mentions = self.mentions.borrow_mut();
        // A definition mentions few names, so a scan is cheaper than a set.
        if !mentions.iter().any(|mention| mention.name == name) {
            mentions.push(Mention { name: name.to_owned(), term });
        }
        Some(term)
    }
}

/// Whether a text is a name as the named notation understands it, so that
/// a term can actually mention it: the rule is the notation's own.
pub(super) use lambda_syntax::named::is_name;

#[cfg(test)]
mod tests {
    use lambda_syntax::named;
    use lambda_term::{Index, TermStore};

    use super::*;

    #[test]
    fn names_are_exactly_what_the_parser_reads_as_one_variable() {
        // If the lexer's idea of a name ever changes, this test notices.
        let candidates = [
            "x", "is_zero", "_", "_1", "x'", "x''", "größe", "変数", "a1b2", "Church", "", "1x",
            "12", "'x", "x y", "x.y", "x-y", "λ", "λx", "xλ", "x=", "(x)", " x", "x ", "x\n",
            "a→b", "--", "x--y",
        ];
        for candidate in candidates {
            let mut store = TermStore::new();
            let options =
                named::ParseOptions { free_variables: &[candidate], ..Default::default() };
            let variable = store.var(Index::ZERO);
            let parses_as_itself =
                named::parse_with(candidate, &mut store, &options) == Ok(variable);
            assert_eq!(is_name(candidate), parses_as_itself, "{candidate:?}");
        }
    }

    #[test]
    fn a_rollback_forgets_names_as_well_as_definitions() {
        let mut store = TermStore::new();
        let term = store.var(Index::ZERO);
        let mut namespace = Namespace::default();
        namespace.add(Definition {
            name: "a".into(),
            term,
            origin: Origin::Direct,
            mentions: Vec::new(),
        });
        let mark = namespace.mark();
        for name in ["b", "c"] {
            namespace.add(Definition {
                name: name.into(),
                term,
                origin: Origin::Direct,
                mentions: Vec::new(),
            });
        }
        namespace.add_internal(
            "family",
            Definition { name: "_d".into(), term, origin: Origin::Direct, mentions: Vec::new() },
        );
        namespace.add_named_term(term);
        assert_eq!(namespace.named_terms().len(), 5);
        namespace.rollback(mark);
        assert_eq!(namespace.len(), 1);
        assert!(namespace.get("a").is_some());
        assert!(namespace.get("b").is_none());
        assert!(namespace.get("c").is_none());
        assert!(namespace.internal("family", "_d").is_none());
        assert_eq!(namespace.named_terms(), [term]);
        // Rolling back to where the namespace already is changes nothing.
        namespace.rollback(mark);
        assert_eq!(namespace.len(), 1);
        assert_eq!(Definitions::lookup(&namespace, "a"), Some(term));
        // A name that was forgotten can be defined again.
        namespace.add(Definition {
            name: "b".into(),
            term,
            origin: Origin::Direct,
            mentions: Vec::new(),
        });
        assert_eq!(namespace.len(), 2);
    }

    #[test]
    fn internal_definitions_belong_to_their_family_and_to_nobody_else() {
        let mut store = TermStore::new();
        let variable = store.var(Index::ZERO);
        let first = store.abs(variable);
        let second = store.abs(first);
        let mut namespace = Namespace::default();
        let definition = |term| Definition {
            name: "_helper".into(),
            term,
            origin: Origin::Direct,
            mentions: Vec::new(),
        };
        namespace.add_internal("natural", definition(first));
        namespace.add_internal("integer", definition(second));
        assert_eq!(namespace.internal("natural", "_helper").map(|found| found.term), Some(first));
        assert_eq!(namespace.internal("integer", "_helper").map(|found| found.term), Some(second));
        assert!(namespace.internal("data", "_helper").is_none());
        assert!(namespace.internal("natural", "_other").is_none());
        // They are no definitions of the library.
        assert!(namespace.get("_helper").is_none());
        assert_eq!(Definitions::lookup(&namespace, "_helper"), None);
        assert!(namespace.all().is_empty());
        assert_eq!(namespace.named_terms(), [first, second]);
    }

    #[test]
    fn origins_print_as_positions() {
        let line = LineNumber::new(7);
        let origin = Origin::File { file: "boolean/definitions.lam".into(), line };
        assert_eq!(origin.to_string(), "boolean/definitions.lam:7");
        assert_eq!(Origin::Direct.to_string(), "a direct definition");
    }
}
