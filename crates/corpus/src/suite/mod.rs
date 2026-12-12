//! Every suite of the corpus, hand-written or taken from elsewhere, as one
//! kind of thing.
//!
//! A [`Suite`] has a name, a description, a number of cases and a way to
//! go through them, whatever its source is: [`SUITES`] lists them all, and
//! [`Suite::named`] finds one by name.
//!
//! ```
//! use lambda_corpus::{Origin, SUITES, Suite};
//!
//! let numerals = Suite::named("numerals").expect("the suite is embedded");
//! assert_eq!(numerals.origin(), Origin::HandWritten);
//! assert_eq!(numerals.cases().count(), numerals.case_count());
//!
//! let total: usize = SUITES.iter().map(|suite| suite.case_count()).sum();
//! assert_eq!(total, 289 + 1_197);
//! ```
//!
//! The cases of a suite come one at a time, each a `Result`, so that a
//! suite of any size can be gone through in the memory of one case: a
//! hand-written suite is read whole when its cases are asked for, and an
//! external one is decompressed and read as the iteration proceeds.

mod cases;
mod error;
#[cfg(test)]
mod tests;

use std::fmt;

pub use self::cases::Cases;
pub use self::error::{SuiteError, SuiteErrorKind};
use crate::external::strong_reduction_tests;
use crate::reductions::{COLLECTIONS, Collection};

/// A suite of the corpus: cases on one subject, under one name.
///
/// The suites there are are listed in [`SUITES`]. The text of a suite is
/// embedded in the crate, so a suite is a small value that can be copied
/// freely; it is read only when its [`cases`](Self::cases) are asked for.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Suite {
    name: &'static str,
    description: &'static str,
    case_count: usize,
    content: Content,
}

/// Where a suite came from.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Origin {
    /// Written for this repository, in the format of [`text`](crate::text):
    /// a collection of [`reductions`](crate::reductions).
    HandWritten,
    /// Taken from elsewhere, with its licence and its provenance under
    /// `corpus/external`; see [`external`](crate::external).
    External,
}

/// The embedded text of a suite.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Content {
    /// A file in the format of [`text`](crate::text).
    Written(&'static str),
    /// Gzip-compressed lines of term / normal-form pairs in the format of
    /// [`pairs`](crate::external::pairs).
    Pairs(&'static [u8]),
}

/// Every suite: the hand-written collections in the order of
/// [`COLLECTIONS`], from the simplest subject to the most demanding, then
/// the suites taken from elsewhere.
pub const SUITES: [Suite; 11] = [
    Suite::written(
        COLLECTIONS[0],
        36,
        "S, K, I, B, C, W and the identities between them; the iota basis",
    ),
    Suite::written(
        COLLECTIONS[1],
        31,
        "Church booleans: the truth tables, and what happens to unknowns",
    ),
    Suite::written(
        COLLECTIONS[2],
        44,
        "Church numerals: successor, sum, product, power, predecessor, comparison",
    ),
    Suite::written(
        COLLECTIONS[3],
        35,
        "pairs, lists and numbers in the Church and the Scott encoding",
    ),
    Suite::written(COLLECTIONS[4], 24, "fixed-point combinators: factorial, Fibonacci, Ackermann"),
    Suite::written(
        COLLECTIONS[5],
        20,
        "terms that normalise only if a diverging part is left alone",
    ),
    Suite::written(
        COLLECTIONS[6],
        35,
        "redexes under binders and inside arguments, open terms, eta-redexes that stay",
    ),
    Suite::written(
        COLLECTIONS[7],
        28,
        "variable-capture traps: each fails under a classic shifting mistake",
    ),
    Suite::written(
        COLLECTIONS[8],
        16,
        "duplicated work, and normal forms far larger than their terms",
    ),
    Suite::written(
        COLLECTIONS[9],
        20,
        "terms without a normal form: loops, growth, divergence that cannot be dropped",
    ),
    Suite {
        name: strong_reduction_tests::NAME,
        description: "Marvin Borner's strong-reduction-tests: data structures and numeral \
                      systems from the tests of the bruijn language",
        case_count: strong_reduction_tests::CASE_COUNT,
        content: Content::Pairs(strong_reduction_tests::COMPRESSED),
    },
];

impl Suite {
    /// The suite with the given name, if there is one.
    #[must_use]
    pub fn named(name: &str) -> Option<&'static Self> {
        SUITES.iter().find(|suite| suite.name == name)
    }

    /// The suite of a hand-written collection.
    const fn written(collection: Collection, case_count: usize, description: &'static str) -> Self {
        Self {
            name: collection.name(),
            description,
            case_count,
            content: Content::Written(collection.source()),
        }
    }

    /// The name of the suite, unique among [`SUITES`]: the file name of a
    /// hand-written collection without its extension, and the name of the
    /// directory of a suite taken from elsewhere.
    #[must_use]
    pub const fn name(&self) -> &'static str {
        self.name
    }

    /// What the cases of the suite are about, in a line.
    #[must_use]
    pub const fn description(&self) -> &'static str {
        self.description
    }

    /// Where the suite came from.
    #[must_use]
    pub const fn origin(&self) -> Origin {
        match self.content {
            Content::Written(_) => Origin::HandWritten,
            Content::Pairs(_) => Origin::External,
        }
    }

    /// The number of cases in the suite, known without reading it. Its
    /// [`cases`](Self::cases) are that many, which the tests of this crate
    /// check for every suite.
    #[must_use]
    pub const fn case_count(&self) -> usize {
        self.case_count
    }

    /// The cases of the suite, in the order of its file.
    ///
    /// Every item is `Ok` for the suites as embedded, which the tests of
    /// this crate check; the errors exist because the readers take nothing
    /// on trust. A hand-written suite that does not read yields one error
    /// and nothing else; an external suite yields an error for each line
    /// that does not read and goes on, and ends with an error if its input
    /// cannot be decompressed.
    #[must_use]
    pub fn cases(&self) -> Cases {
        Cases::of(*self)
    }
}

/// The name, the origin and the count: the content of a suite can be
/// megabytes.
impl fmt::Debug for Suite {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Suite")
            .field("name", &self.name)
            .field("origin", &self.origin())
            .field("case_count", &self.case_count)
            .finish_non_exhaustive()
    }
}
