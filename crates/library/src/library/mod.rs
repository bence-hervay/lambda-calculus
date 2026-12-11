//! A library: a term store and the names of the closed terms defined in it.
//!
//! A [`Library`] is where components live. It owns a
//! [`TermStore`] and a namespace that maps names to
//! closed terms in that store. A definition is written as lambda text that
//! may mention every earlier definition by name:
//!
//! ```
//! use lambda_library::Library;
//!
//! let mut library = Library::new();
//! library.define("true", "λa b. a")?;
//! library.define("false", "λa b. b")?;
//! let not = library.define("not", "λp. p false true")?;
//! assert_eq!(library.lookup("not"), Some(not));
//! # Ok::<(), lambda_library::library::DefineError>(())
//! ```
//!
//! Mentioning a definition splices in its term. Because the store is
//! hash-consed this costs nothing: the new term simply points at the node
//! that is already there, and the machine evaluates a closed subterm at most
//! once however many components mention it. A name is therefore pure
//! convenience for the author. Nothing in a term records which definitions
//! it was written with, and every term in a library is an ordinary term that
//! any engine can print, draw or reduce.
//!
//! Definitions are final: a name cannot be redefined, and a definition can
//! only mention names that exist when it is made, so there is no recursion
//! by name. A recursive function is written with a fixed-point combinator
//! like any other term.
//!
//! Whole groups of definitions are kept in [definition files](mod@file) and
//! added with [`Library::load`]. [`Library::evaluate`] runs a typed term on
//! the reduction machine and decodes its normal form.

mod define;
mod evaluate;
pub mod file;
mod load;
mod namespace;

use lambda_syntax::SyntaxError;
use lambda_syntax::named::{self, Definitions, ParseOptions};
use lambda_term::{TermId, TermStore};

pub use self::define::DefineError;
pub use self::evaluate::{EvaluateError, Normalized, OutOfFuel};
pub use self::file::{DefinitionFile, LoadError, LoadErrorKind};
use self::namespace::Namespace;
pub use self::namespace::{Definition, Origin};
use crate::encoding::Encoding;
use crate::typed::{Function, TermType, Typed};

/// A term store together with the named closed terms defined in it.
#[derive(Clone, Debug, Default)]
pub struct Library {
    store: TermStore,
    namespace: Namespace,
}

impl Library {
    /// Creates a library without any definitions.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The store that holds every term of the library.
    #[must_use]
    pub fn store(&self) -> &TermStore {
        &self.store
    }

    /// The store, for building further terms next to the library's own.
    pub fn store_mut(&mut self) -> &mut TermStore {
        &mut self.store
    }

    /// The term a name stands for, if the name is defined.
    #[must_use]
    pub fn lookup(&self, name: &str) -> Option<TermId> {
        self.namespace.get(name).map(|definition| definition.term)
    }

    /// The definition of a name: its term and where it was written.
    #[must_use]
    pub fn definition(&self, name: &str) -> Option<&Definition> {
        self.namespace.get(name)
    }

    /// Every definition, in the order they were made.
    #[must_use]
    pub fn definitions(&self) -> &[Definition] {
        self.namespace.all()
    }

    /// The term a name stands for, asserted to have type `T`. Nothing checks
    /// the assertion; see [`Typed::assume`].
    #[must_use]
    pub fn typed<T: TermType>(&self, name: &str) -> Option<Typed<T>> {
        self.lookup(name).map(Typed::assume)
    }

    /// Parses a closed term that may mention the library's definitions.
    ///
    /// # Errors
    ///
    /// Fails on malformed text and on a name that is neither bound by a
    /// lambda nor defined.
    pub fn parse(&mut self, source: &str) -> Result<TermId, SyntaxError> {
        let options = ParseOptions { free_variables: &[], definitions: &self.namespace };
        named::parse_with(source, &mut self.store, &options)
    }

    /// The canonical term for `value`. See [`Encoding::encode`].
    pub fn encode<T: Encoding>(&mut self, value: &T::Value) -> Typed<T> {
        T::encode(value, &mut self.store)
    }

    /// The application of `function` to `argument`. See [`Typed::apply`].
    pub fn apply<A, B>(&mut self, function: Typed<Function<A, B>>, argument: Typed<A>) -> Typed<B> {
        function.apply(argument, &mut self.store)
    }
}

/// Source text parsed against a library may mention its definitions.
impl Definitions for Library {
    fn lookup(&self, name: &str) -> Option<TermId> {
        Library::lookup(self, name)
    }
}

#[cfg(test)]
mod tests {
    use lambda_syntax::{Span, SyntaxErrorKind};
    use lambda_term::Node;

    use super::*;
    use crate::typed::{Boolean, Church};

    #[test]
    fn a_new_library_is_empty() {
        let library = Library::new();
        assert!(library.definitions().is_empty());
        assert!(library.store().is_empty());
        assert_eq!(library.lookup("anything"), None);
        assert!(library.definition("anything").is_none());
        assert!(library.typed::<Boolean>("anything").is_none());
    }

    #[test]
    fn parsed_text_may_mention_definitions() {
        let mut library = Library::new();
        let identity = library.define("identity", "λx. x").unwrap();
        let twice = library.parse("identity identity").unwrap();
        assert_eq!(library.store().node(twice), Node::App(identity, identity));
        let error = library.parse("identity unknown").unwrap_err();
        assert_eq!(error.kind, SyntaxErrorKind::UnboundVariable("unknown".into()));
        assert_eq!(error.span, Span::new(9, 16));
    }

    #[test]
    fn a_library_serves_as_definitions_for_the_parser() {
        let mut library = Library::new();
        let identity = library.define("identity", "λx. x").unwrap();
        let definitions: &dyn Definitions = &library;
        assert_eq!(definitions.lookup("identity"), Some(identity));
        assert_eq!(definitions.lookup("other"), None);
    }

    #[test]
    fn typed_lookup_and_helpers_go_through_the_store() {
        let mut library = Library::new();
        let successor = library.define("successor", "λn f x. f (n f x)").unwrap();
        let successor: Typed<Function<Church, Church>> =
            library.typed("successor").filter(|typed| typed.term() == successor).unwrap();
        let two = library.encode::<Church>(&2);
        let three = library.apply(successor, two);
        assert_eq!(library.store().node(three.term()), Node::App(successor.term(), two.term()));
        let nodes = library.store().len();
        library.store_mut().abs(three.term());
        assert_eq!(library.store().len(), nodes + 1);
    }
}
