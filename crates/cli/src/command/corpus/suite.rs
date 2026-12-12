//! The suites of `lambda-corpus` under one roof.

use lambda_corpus::Case;
use lambda_corpus::external::strong_reduction_tests;
use lambda_corpus::reductions::{COLLECTIONS, Collection};

use crate::error::Error;

/// A suite of the corpus: cases on one subject, under one name.
///
/// `lambda-corpus` has hand-written collections, which are read whole,
/// and a large suite taken from elsewhere, which is read as it is
/// decompressed. Here they are suites alike.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Suite {
    /// A hand-written collection.
    Collection(&'static Collection),
    /// Marvin Borner's strong-reduction-tests.
    StrongReductionTests,
}

impl Suite {
    /// Every suite: the hand-written collections in the order of the
    /// corpus, then the external suite.
    #[must_use]
    pub fn all() -> Vec<Self> {
        COLLECTIONS.iter().map(Self::Collection).chain([Self::StrongReductionTests]).collect()
    }

    /// The name of the suite.
    #[must_use]
    pub const fn name(&self) -> &'static str {
        match self {
            Self::Collection(collection) => collection.name(),
            Self::StrongReductionTests => strong_reduction_tests::NAME,
        }
    }

    /// The suite with the given name.
    ///
    /// # Errors
    ///
    /// Fails, listing the names there are, if no suite has that name.
    pub fn named(name: &str) -> Result<Self, Error> {
        let all = Self::all();
        all.iter().copied().find(|suite| suite.name() == name).ok_or_else(|| Error::UnknownSuite {
            given: name.to_owned(),
            known: all.iter().map(Self::name).collect(),
        })
    }

    /// The number of cases in the suite.
    ///
    /// # Errors
    ///
    /// Fails if the suite, which is built into the command, does not read.
    pub fn case_count(&self) -> Result<usize, Error> {
        match self {
            Self::Collection(_) => Ok(self.cases()?.count()),
            Self::StrongReductionTests => Ok(strong_reduction_tests::CASE_COUNT),
        }
    }

    /// The cases of the suite, in its order. The large suite is read as
    /// the iteration proceeds.
    ///
    /// # Errors
    ///
    /// Fails, at once or at the case concerned, if the suite does not
    /// read.
    pub fn cases(&self) -> Result<Box<dyn Iterator<Item = Result<Case, Error>>>, Error> {
        match self {
            Self::Collection(collection) => match collection.read() {
                Ok(cases) => Ok(Box::new(cases.into_iter().map(Ok))),
                Err(error) => {
                    Err(Error::corpus_text(collection.name(), collection.source(), &error))
                }
            },
            Self::StrongReductionTests => {
                Ok(Box::new(strong_reduction_tests::cases().map(|case| case.map_err(Error::from))))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;
    use crate::status::ExitStatus;

    #[test]
    fn the_suites_are_the_collections_and_the_external_suite() {
        let all = Suite::all();
        assert_eq!(all.len(), COLLECTIONS.len() + 1);
        assert_eq!(all.last(), Some(&Suite::StrongReductionTests));
        let names: HashSet<&str> = all.iter().map(Suite::name).collect();
        assert_eq!(names.len(), all.len(), "no name is used twice");
        for suite in all {
            assert_eq!(Suite::named(suite.name()).unwrap(), suite);
        }
    }

    #[test]
    fn an_unknown_suite_is_answered_with_the_names_there_are() {
        let error = Suite::named("numbers").unwrap_err();
        assert_eq!(error.status(), ExitStatus::Refused);
        let message = error.to_string();
        assert!(message.starts_with("the corpus has no suite `numbers`: expected combinators, "));
        assert!(message.ends_with(" or strong-reduction-tests"), "{message}");
    }

    #[test]
    fn a_hand_written_suite_has_as_many_cases_as_it_yields() {
        let suite = Suite::named("combinators").unwrap();
        let cases: Vec<Case> = suite.cases().unwrap().collect::<Result<_, _>>().unwrap();
        assert_eq!(suite.case_count().unwrap(), cases.len());
        assert!(!cases.is_empty());
    }

    #[test]
    fn the_external_suite_starts_as_its_count_promises() {
        let suite = Suite::StrongReductionTests;
        assert_eq!(suite.case_count().unwrap(), strong_reduction_tests::CASE_COUNT);
        // Only the start is read here: the whole suite is 11.5 MB of text.
        let first: Vec<Case> = suite.cases().unwrap().take(3).collect::<Result<_, _>>().unwrap();
        assert_eq!(first.len(), 3);
    }
}
