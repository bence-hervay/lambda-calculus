//! The names of a library.

use std::collections::HashMap;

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
}

/// Where a definition was written.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum Origin {
    /// In a definition file.
    File {
        /// The name of the file.
        file: String,
        /// The line on which the definition starts, counted from one.
        line: usize,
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

/// Definitions in the order they were made, and by name.
#[derive(Clone, Debug, Default)]
pub(super) struct Namespace {
    definitions: Vec<Definition>,
    positions: HashMap<String, usize>,
}

impl Namespace {
    pub(super) fn get(&self, name: &str) -> Option<&Definition> {
        self.positions.get(name).map(|&position| &self.definitions[position])
    }

    pub(super) fn all(&self) -> &[Definition] {
        &self.definitions
    }

    pub(super) fn len(&self) -> usize {
        self.definitions.len()
    }

    /// Adds a definition whose name the caller has checked to be new.
    pub(super) fn add(&mut self, definition: Definition) {
        let previous = self.positions.insert(definition.name.clone(), self.definitions.len());
        debug_assert!(previous.is_none(), "the caller checks that the name is new");
        self.definitions.push(definition);
    }

    /// Forgets every definition made after the first `length`.
    pub(super) fn truncate(&mut self, length: usize) {
        self.retain_after(length, |_| false);
    }

    /// Forgets those of the definitions made after the first `length` that
    /// `keep` rejects.
    pub(super) fn retain_after(&mut self, length: usize, keep: impl Fn(&Definition) -> bool) {
        let recent: Vec<Definition> =
            self.definitions.drain(length.min(self.definitions.len())..).collect();
        for definition in recent {
            self.positions.remove(&definition.name);
            if keep(&definition) {
                self.add(definition);
            }
        }
    }
}

impl Definitions for Namespace {
    fn lookup(&self, name: &str) -> Option<TermId> {
        self.get(name).map(|definition| definition.term)
    }
}

/// Whether the character can start a name. Mirrors the lexer of
/// [`lambda_syntax`]: a letter or an underscore, except `λ`.
pub(super) fn is_name_start(character: char) -> bool {
    (character.is_alphabetic() || character == '_') && character != 'λ'
}

/// Whether the character can continue a name. Mirrors the lexer of
/// [`lambda_syntax`]: a letter, a digit, an underscore or a prime, except `λ`.
pub(super) fn is_name_continue(character: char) -> bool {
    (character.is_alphanumeric() || character == '_' || character == '\'') && character != 'λ'
}

/// Whether `text` is a name as the named notation understands it, so that a
/// term can actually mention it.
pub(super) fn is_name(text: &str) -> bool {
    let mut characters = text.chars();
    characters.next().is_some_and(is_name_start) && characters.all(is_name_continue)
}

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
    fn truncation_forgets_names_as_well_as_definitions() {
        let mut store = TermStore::new();
        let term = store.var(Index::ZERO);
        let mut namespace = Namespace::default();
        for name in ["a", "b", "c"] {
            namespace.add(Definition { name: name.into(), term, origin: Origin::Direct });
        }
        namespace.truncate(1);
        assert_eq!(namespace.len(), 1);
        assert!(namespace.get("a").is_some());
        assert!(namespace.get("b").is_none());
        assert!(namespace.get("c").is_none());
        namespace.truncate(5);
        assert_eq!(namespace.len(), 1);
        assert_eq!(Definitions::lookup(&namespace, "a"), Some(term));
    }

    #[test]
    fn selective_forgetting_keeps_the_order_of_what_stays() {
        let mut store = TermStore::new();
        let term = store.var(Index::ZERO);
        let mut namespace = Namespace::default();
        for name in ["a", "_b", "c", "_d", "e"] {
            namespace.add(Definition { name: name.into(), term, origin: Origin::Direct });
        }
        namespace.retain_after(1, |definition| !definition.name.starts_with('_'));
        let names: Vec<&str> =
            namespace.all().iter().map(|definition| definition.name.as_str()).collect();
        assert_eq!(names, ["a", "c", "e"]);
        assert!(namespace.get("_b").is_none());
        assert!(namespace.get("_d").is_none());
        assert_eq!(namespace.get("e").map(|definition| definition.term), Some(term));
        // A name that was forgotten can be defined again.
        namespace.add(Definition { name: "_b".into(), term, origin: Origin::Direct });
        assert_eq!(namespace.len(), 4);
    }

    #[test]
    fn origins_print_as_positions() {
        let origin = Origin::File { file: "boolean/definitions.lam".into(), line: 7 };
        assert_eq!(origin.to_string(), "boolean/definitions.lam:7");
        assert_eq!(Origin::Direct.to_string(), "a direct definition");
    }
}
