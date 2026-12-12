//! A store with named definitions in it.

use std::collections::HashMap;

use lambda_reduce::Fuel;
use lambda_syntax::named::{self, ParseOptions};
use lambda_term::{TermId, TermStore};

use super::{PRELUDE, transplant};
use crate::workload::{Expectation, Problem, WorkloadError};

/// A closed term with a name: the name, then the term in the named
/// notation. The term may refer to definitions made before it.
pub type Definition = (&'static str, &'static str);

/// Parses the terms of a workload over the definitions made so far.
pub struct Builder {
    store: TermStore,
    definitions: HashMap<&'static str, TermId>,
}

impl Builder {
    /// A builder that knows the [prelude](PRELUDE).
    ///
    /// # Errors
    ///
    /// Fails if a definition of the prelude does not parse.
    pub fn new() -> Result<Self, WorkloadError> {
        let mut builder = Self { store: TermStore::new(), definitions: HashMap::new() };
        builder.define(PRELUDE)?;
        Ok(builder)
    }

    /// Adds `definitions`, in order. A name defined before is redefined for
    /// the terms parsed from now on.
    ///
    /// # Errors
    ///
    /// Fails if a definition does not parse.
    pub fn define(&mut self, definitions: &[Definition]) -> Result<(), WorkloadError> {
        for &(name, source) in definitions {
            let term = self.parse(source)?;
            self.definitions.insert(name, term);
        }
        Ok(())
    }

    /// Adds a definition whose term is built in the store directly, for
    /// terms too large or too regular to be worth writing as text.
    pub fn define_term(
        &mut self,
        name: &'static str,
        build: impl FnOnce(&mut TermStore) -> TermId,
    ) {
        let term = build(&mut self.store);
        self.definitions.insert(name, term);
    }

    /// Parses a closed term that may refer to the definitions.
    ///
    /// # Errors
    ///
    /// Fails if the text is not a closed term over the definitions.
    pub fn parse(&mut self, source: &str) -> Result<TermId, WorkloadError> {
        let options = ParseOptions { free_variables: &[], definitions: &self.definitions };
        named::parse_with(source, &mut self.store, &options)
            .map_err(|error| WorkloadError::Syntax { source: source.to_owned(), error })
    }

    /// The store, with everything parsed so far in it.
    #[must_use]
    pub fn into_store(self) -> TermStore {
        self.store
    }

    /// The problem of reducing `source` to what `expectation` says, in a
    /// store that holds that term and nothing else.
    ///
    /// # Errors
    ///
    /// Fails if `source` does not parse.
    pub fn problem(
        mut self,
        source: &str,
        fuel: Fuel,
        expectation: Expectation,
    ) -> Result<Problem, WorkloadError> {
        let term = self.parse(source)?;
        // Definitions the term does not use stay behind in the old store.
        let mut store = TermStore::new();
        let term = transplant(&self.store, term, &mut store);
        Ok(Problem { name: source.to_owned(), store, term, fuel, expectation })
    }
}

#[cfg(test)]
mod tests {
    use lambda_syntax::SyntaxErrorKind;

    use super::*;

    #[test]
    fn definitions_build_on_earlier_ones() {
        let mut builder = Builder::new().unwrap();
        builder.define(&[("twice", "λf x. f (f x)"), ("four_times", "twice twice")]).unwrap();
        let term = builder.parse("four_times").unwrap();
        let expected = builder.parse("(λf x. f (f x)) (λf x. f (f x))").unwrap();
        assert_eq!(term, expected);
    }

    #[test]
    fn a_term_built_in_the_store_is_a_definition_like_any_other() {
        let mut builder = Builder::new().unwrap();
        builder.define_term("self_application", |store| {
            let variable = store.var(lambda_term::Index::ZERO);
            let application = store.app(variable, variable);
            store.abs(application)
        });
        let term = builder.parse("self_application one").unwrap();
        assert_eq!(term, builder.parse("(λx. x x) one").unwrap());
    }

    #[test]
    fn a_term_that_does_not_parse_is_reported_with_its_text() {
        let mut builder = Builder::new().unwrap();
        let error = builder.parse("add one nowhere").unwrap_err();
        let WorkloadError::Syntax { source, error: syntax } = &error else {
            panic!("expected a syntax error, found {error:?}");
        };
        assert_eq!(source, "add one nowhere");
        assert!(matches!(syntax.kind, SyntaxErrorKind::UnboundVariable(_)), "{syntax:?}");
        assert!(error.to_string().contains("add one nowhere"), "{error}");
        assert!(builder.define(&[("broken", "λ")]).is_err());
    }

    #[test]
    fn a_problem_holds_its_term_and_nothing_else() {
        let builder = Builder::new().unwrap();
        let problem =
            builder.problem("add one two", Fuel::UNLIMITED, Expectation::ChurchNumeral(3)).unwrap();
        assert_eq!(problem.name, "add one two");
        let nodes = lambda_term::analysis::measure(&problem.store, problem.term).distinct_nodes;
        assert_eq!(problem.store.len(), nodes);
    }
}
