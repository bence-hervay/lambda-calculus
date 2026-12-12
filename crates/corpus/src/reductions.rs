//! The hand-written collections of `corpus/reductions`, embedded in the
//! crate.
//!
//! Each collection is one file in the format of [`text`] on one
//! topic. `corpus/README.md` lists them and says how their expectations were
//! established.

use crate::case::Case;
use crate::text::{self, ReadError};

/// A hand-written collection of cases on one topic.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Collection {
    name: &'static str,
    source: &'static str,
}

/// Embeds `corpus/reductions/<name>.txt`.
macro_rules! collection {
    ($name:literal) => {
        Collection {
            name: $name,
            source: include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../corpus/reductions/",
                $name,
                ".txt"
            )),
        }
    };
}

/// Every hand-written collection, in the order `corpus/README.md` lists them:
/// roughly from the simplest subject to the most demanding.
pub const COLLECTIONS: [Collection; 10] = [
    collection!("combinators"),
    collection!("booleans"),
    collection!("numerals"),
    collection!("data"),
    collection!("recursion"),
    collection!("strategies"),
    collection!("binders"),
    collection!("capture"),
    collection!("sharing"),
    collection!("divergence"),
];

impl Collection {
    /// The name of the collection: its file name without the extension.
    #[must_use]
    pub const fn name(&self) -> &'static str {
        self.name
    }

    /// The text of the collection's file.
    #[must_use]
    pub const fn source(&self) -> &'static str {
        self.source
    }

    /// Reads the collection.
    ///
    /// # Errors
    ///
    /// Fails if the embedded file is malformed. The tests of this crate read
    /// every collection, so that is a bug in the corpus, not a condition to
    /// handle; [`cases`](Self::cases) is the convenient way to say so.
    pub fn read(&self) -> Result<Vec<Case>, ReadError> {
        text::read(self.source, self.name)
    }

    /// The cases of the collection, in the order of its file.
    ///
    /// # Panics
    ///
    /// Panics, showing the offending line, if the embedded file is
    /// malformed, which the tests of this crate rule out.
    #[must_use]
    pub fn cases(&self) -> Vec<Case> {
        self.read().unwrap_or_else(|error| {
            panic!("corpus/reductions/{}.txt:{}", self.name, error.render(self.source))
        })
    }
}

/// The collection with the given name, if there is one.
#[must_use]
pub fn collection(name: &str) -> Option<&'static Collection> {
    COLLECTIONS.iter().find(|collection| collection.name == name)
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeSet, HashSet};

    use lambda_term::TermStore;

    use super::*;
    use crate::Expectation;

    #[test]
    fn every_collection_reads() {
        for collection in &COLLECTIONS {
            if let Err(error) = collection.read() {
                panic!(
                    "corpus/reductions/{}.txt:{}",
                    collection.name(),
                    error.render(collection.source())
                );
            }
            assert!(
                collection.cases().len() >= 10,
                "{} is too small to be a topic",
                collection.name()
            );
        }
    }

    #[test]
    fn the_collections_are_exactly_the_files_of_the_directory() {
        let directory = concat!(env!("CARGO_MANIFEST_DIR"), "/../../corpus/reductions");
        let files: BTreeSet<String> = std::fs::read_dir(directory)
            .expect("corpus/reductions exists")
            .map(|entry| entry.expect("the directory is readable").file_name())
            .map(|name| name.into_string().expect("file names are Unicode"))
            .collect();
        let embedded: BTreeSet<String> =
            COLLECTIONS.iter().map(|collection| format!("{}.txt", collection.name())).collect();
        assert_eq!(files, embedded);
        assert_eq!(embedded.len(), COLLECTIONS.len(), "collection names are distinct");
    }

    #[test]
    fn collections_are_found_by_name() {
        for expected in &COLLECTIONS {
            assert_eq!(collection(expected.name()), Some(expected));
        }
        assert_eq!(collection("no such collection"), None);
        assert_eq!(collection("capture").map(Collection::name), Some("capture"));
    }

    #[test]
    fn every_case_decodes_into_a_fresh_store_as_the_reader_promised() {
        let mut total = 0;
        let mut diverging = 0;
        let mut open = 0;
        for collection in &COLLECTIONS {
            let mut names = HashSet::new();
            for case in collection.cases() {
                assert!(names.insert(case.name().to_owned()), "{}", case.name());
                let mut store = TermStore::new();
                let decoded = case.decode(&mut store).unwrap_or_else(|error| panic!("{error}"));
                let free_variables = u32::try_from(case.free_variables().len()).unwrap();
                assert!(store.free_depth(decoded.term).get() <= free_variables);
                match decoded.expectation {
                    Expectation::NormalForm(normal_form) => {
                        assert!(store.is_normal(normal_form), "{}", case.name());
                        // Reduction never invents a free variable.
                        assert!(
                            store.free_depth(normal_form) <= store.free_depth(decoded.term),
                            "{}: the normal form uses a variable the term does not",
                            case.name()
                        );
                    }
                    Expectation::Diverges => {
                        assert!(store.has_redex(decoded.term), "{}", case.name());
                        diverging += 1;
                    }
                }
                open += usize::from(free_variables > 0);
                total += 1;
            }
        }
        assert!(total >= 150, "the corpus has {total} cases");
        assert!(diverging >= 15, "the corpus has {diverging} diverging cases");
        assert!(open >= 40, "the corpus has {open} open cases");
    }

    #[test]
    fn only_the_divergence_collection_expects_divergence() {
        for collection in &COLLECTIONS {
            let diverging =
                collection.cases().iter().filter(|case| case.expects_divergence()).count();
            if collection.name() == "divergence" {
                assert_eq!(diverging, collection.cases().len());
            } else {
                assert_eq!(diverging, 0, "{}", collection.name());
            }
        }
    }
}
