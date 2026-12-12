//! Adding one definition at a time.

use std::fmt;

use lambda_syntax::SyntaxError;
use lambda_syntax::named::{self, ParseOptions};
use lambda_term::{Depth, TermId};

use super::Library;
use super::file::is_internal_name;
use super::namespace::{Definition, Origin, Recording, is_name};

/// Why a definition was not added to a library.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum DefineError {
    /// The name is not one the named notation can mention: it must start
    /// with a letter or `_` and continue with letters, digits, `_` or `'`.
    InvalidName {
        /// The rejected name.
        name: String,
    },
    /// The name starts with an underscore. Such names are internal to a
    /// definition file or to a family of files, where they stand for helpers
    /// that are only correct under conditions their users guarantee; a
    /// library does not hand them out, so it does not take them directly.
    LocalName {
        /// The rejected name.
        name: String,
    },
    /// The name is taken. Definitions are final.
    AlreadyDefined {
        /// The name.
        name: String,
        /// Where it was defined before.
        previous: Origin,
    },
    /// The term has free variables. Only closed terms can be mentioned
    /// anywhere without capturing something.
    NotClosed {
        /// The name the term was to receive.
        name: String,
        /// How many enclosing binders the term would need to be closed.
        free_depth: Depth,
    },
    /// The text is not a closed term: it is malformed, or it mentions a name
    /// that is neither bound by a lambda nor defined.
    Malformed {
        /// The name the term was to receive.
        name: String,
        /// What is wrong with the text, and where.
        error: SyntaxError,
    },
}

impl Library {
    /// Defines `name` as the term written in `source`, which may mention
    /// every earlier definition, and returns the term.
    ///
    /// # Errors
    ///
    /// Fails if the name is not a valid name, starts with an underscore or
    /// is already defined, and if the text is not a closed term.
    pub fn define(&mut self, name: &str, source: &str) -> Result<TermId, DefineError> {
        self.check_name_is_free(name)?;
        let recording = Recording::new(&self.namespace);
        let options = ParseOptions { free_variables: &[], definitions: &recording };
        let term = named::parse_with(source, &mut self.store, &options)
            .map_err(|error| DefineError::Malformed { name: name.into(), error })?;
        let mentions = recording.into_mentions();
        self.namespace.add(Definition {
            name: name.into(),
            term,
            origin: Origin::Direct,
            mentions,
        });
        Ok(term)
    }

    /// Defines `name` as `term`, a closed term that already exists in the
    /// library's store.
    ///
    /// # Errors
    ///
    /// Fails if the name is not a valid name, starts with an underscore or
    /// is already defined, and if the term has free variables.
    pub fn insert(&mut self, name: &str, term: TermId) -> Result<(), DefineError> {
        self.check_name_is_free(name)?;
        if !self.store.is_closed(term) {
            let free_depth = self.store.free_depth(term);
            return Err(DefineError::NotClosed { name: name.into(), free_depth });
        }
        let mentions = Vec::new();
        self.namespace.add(Definition {
            name: name.into(),
            term,
            origin: Origin::Direct,
            mentions,
        });
        Ok(())
    }

    fn check_name_is_free(&self, name: &str) -> Result<(), DefineError> {
        if !is_name(name) {
            return Err(DefineError::InvalidName { name: name.into() });
        }
        if is_internal_name(name) {
            return Err(DefineError::LocalName { name: name.into() });
        }
        match self.namespace.get(name) {
            Some(existing) => Err(DefineError::AlreadyDefined {
                name: name.into(),
                previous: existing.origin.clone(),
            }),
            None => Ok(()),
        }
    }
}

impl fmt::Display for DefineError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidName { name } => write!(formatter, "{name:?} is not a valid name"),
            Self::LocalName { name } => write!(
                formatter,
                "`{name}` starts with an underscore, which marks a name that is internal to a \
                 definition file"
            ),
            Self::AlreadyDefined { name, previous } => {
                write!(formatter, "`{name}` is already defined (in {previous})")
            }
            Self::NotClosed { name, free_depth } => write!(
                formatter,
                "the term for `{name}` is not closed: it needs {free_depth} more binder(s)"
            ),
            Self::Malformed { name, error } => {
                write!(formatter, "in the definition of `{name}`: {error}")
            }
        }
    }
}

impl std::error::Error for DefineError {}

#[cfg(test)]
mod tests {
    use lambda_syntax::{LineNumber, Span, SyntaxErrorKind};
    use lambda_term::{Index, Node};

    use super::*;

    #[test]
    fn a_definition_reuses_the_nodes_of_the_definitions_it_mentions() {
        let mut library = Library::new();
        let truth = library.define("true", "λa b. a").unwrap();
        let falsity = library.define("false", "λa b. b").unwrap();
        let nodes = library.store().len();
        let not = library.define("not", "λp. p false true").unwrap();
        // λp. p false true adds p false, p false true and the lambda; the
        // variable p already exists as the b of λa b. b.
        assert_eq!(library.store().len(), nodes + 3);
        let Node::Abs(body) = library.store().node(not) else { panic!("not is a lambda") };
        let Node::App(applied, second) = library.store().node(body) else { panic!() };
        let Node::App(_, first) = library.store().node(applied) else { panic!() };
        assert_eq!((first, second), (falsity, truth));
        assert_eq!(library.definitions().len(), 3);
        assert_eq!(library.definition("not").unwrap().origin, Origin::Direct);
    }

    #[test]
    fn a_bound_variable_hides_a_definition_of_the_same_name() {
        let mut library = Library::new();
        library.define("x", "λa b. a").unwrap();
        let identity = library.define("identity", "λx. x").unwrap();
        let expected = {
            let variable = library.store_mut().var(Index::ZERO);
            library.store_mut().abs(variable)
        };
        assert_eq!(identity, expected);
    }

    #[test]
    fn a_name_cannot_be_defined_twice() {
        let mut library = Library::new();
        let first = library.define("identity", "λx. x").unwrap();
        assert_eq!(
            library.define("identity", "λx y. x"),
            Err(DefineError::AlreadyDefined { name: "identity".into(), previous: Origin::Direct })
        );
        assert_eq!(
            library.insert("identity", first),
            Err(DefineError::AlreadyDefined { name: "identity".into(), previous: Origin::Direct })
        );
        assert_eq!(library.lookup("identity"), Some(first));
        assert_eq!(library.definitions().len(), 1);
    }

    #[test]
    fn a_name_must_be_one_the_notation_can_mention() {
        let mut library = Library::new();
        for name in ["", "two words", "1st", "a.b", "λ", "a-b"] {
            assert_eq!(
                library.define(name, "λx. x"),
                Err(DefineError::InvalidName { name: name.into() }),
                "{name:?}"
            );
        }
        assert!(library.definitions().is_empty());
    }

    #[test]
    fn a_name_with_a_leading_underscore_is_internal_to_files() {
        let mut library = Library::new();
        let identity = library.define("identity", "λx. x").unwrap();
        for name in ["_", "_helper", "__", "_1"] {
            assert_eq!(
                library.define(name, "λx. x"),
                Err(DefineError::LocalName { name: name.into() }),
                "{name:?}"
            );
            assert_eq!(
                library.insert(name, identity),
                Err(DefineError::LocalName { name: name.into() }),
                "{name:?}"
            );
            assert_eq!(library.lookup(name), None);
        }
        assert_eq!(library.definitions().len(), 1);
        // An underscore elsewhere in the name is an ordinary letter.
        assert!(library.define("is_identity", "λx. x").is_ok());
        assert_eq!(
            DefineError::LocalName { name: "_helper".into() }.to_string(),
            "`_helper` starts with an underscore, which marks a name that is internal to a \
             definition file"
        );
    }

    #[test]
    fn an_unknown_name_makes_the_text_malformed() {
        let mut library = Library::new();
        let error = library.define("broken", "λx. x y").unwrap_err();
        assert_eq!(
            error,
            DefineError::Malformed {
                name: "broken".into(),
                error: SyntaxError {
                    kind: SyntaxErrorKind::UnboundVariable("y".into()),
                    span: Span::new(7, 8),
                },
            }
        );
        assert_eq!(
            error.to_string(),
            "in the definition of `broken`: unbound variable `y` at bytes 7..8"
        );
        assert_eq!(library.lookup("broken"), None);
    }

    #[test]
    fn a_definition_cannot_mention_itself() {
        let mut library = Library::new();
        let error = library.define("loop", "λx. loop x").unwrap_err();
        let DefineError::Malformed { error, .. } = error else { panic!("{error}") };
        assert_eq!(error.kind, SyntaxErrorKind::UnboundVariable("loop".into()));
    }

    #[test]
    fn an_inserted_term_must_be_closed() {
        let mut library = Library::new();
        let open = library.store_mut().var(Index::new(2));
        assert_eq!(
            library.insert("open", open),
            Err(DefineError::NotClosed { name: "open".into(), free_depth: Depth::new(3) })
        );
        assert_eq!(library.lookup("open"), None);
        let closed = library.store_mut().abs_many(3, open);
        assert_eq!(library.insert("closed", closed), Ok(()));
        assert_eq!(library.lookup("closed"), Some(closed));
        // The inserted term can be mentioned like any other definition.
        let twice = library.define("twice", "closed closed").unwrap();
        assert_eq!(library.store().node(twice), Node::App(closed, closed));
    }

    #[test]
    fn errors_describe_themselves() {
        let invalid = DefineError::InvalidName { name: "a b".into() };
        assert_eq!(invalid.to_string(), "\"a b\" is not a valid name");
        let taken = DefineError::AlreadyDefined {
            name: "not".into(),
            previous: Origin::File { file: "boolean.lam".into(), line: LineNumber::new(4) },
        };
        assert_eq!(taken.to_string(), "`not` is already defined (in boolean.lam:4)");
        let open = DefineError::NotClosed { name: "f".into(), free_depth: Depth::new(2) };
        assert_eq!(open.to_string(), "the term for `f` is not closed: it needs 2 more binder(s)");
    }
}
