//! The error of going through the corpus.

use std::fmt;

use crate::case::DecodeError;
use crate::suite::SuiteError;

/// The error of either stage of going through the corpus: reading the
/// cases of a [`Suite`](crate::Suite), and decoding a case into a store.
///
/// Each stage has an error of its own, which says precisely what that
/// stage can refuse. This type is for code that runs both and wants to use
/// `?` throughout:
///
/// ```
/// use lambda_corpus::{Error, Expectation, Suite};
/// use lambda_term::TermStore;
///
/// /// How many cases of a suite expect a normal form that is closed.
/// fn closed_normal_forms(name: &str) -> Result<usize, Error> {
///     let mut count = 0;
///     for case in Suite::named(name).expect("the suite is embedded").cases() {
///         let mut store = TermStore::new();
///         let decoded = case?.decode(&mut store)?;
///         if let Expectation::NormalForm(normal_form) = decoded.expectation {
///             count += usize::from(store.is_closed(normal_form));
///         }
///     }
///     Ok(count)
/// }
///
/// assert_eq!(closed_normal_forms("divergence"), Ok(0));
/// assert!(closed_normal_forms("booleans")? > 0);
/// # Ok::<(), Error>(())
/// ```
///
/// The readers underneath, [`text::read`](crate::text::read) and
/// [`BlcPairs`](crate::external::pairs::BlcPairs), report
/// [`ReadError`](crate::text::ReadError) and
/// [`PairsError`](crate::external::pairs::PairsError) for text that is not
/// one of the embedded suites; a suite reports them as a
/// [`SuiteError`], which says which suite it is.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Error {
    /// A suite, or a line of it, does not read.
    Suite(SuiteError),
    /// A case does not decode into terms.
    Decode(DecodeError),
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Suite(error) => error.fmt(formatter),
            Self::Decode(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for Error {}

impl From<SuiteError> for Error {
    fn from(error: SuiteError) -> Self {
        Self::Suite(error)
    }
}

impl From<DecodeError> for Error {
    fn from(error: DecodeError) -> Self {
        Self::Decode(error)
    }
}
