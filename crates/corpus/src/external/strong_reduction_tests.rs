//! Marvin Borner's *strong-reduction-tests*: 1,197 closed terms with their
//! beta-normal forms.
//!
//! The suite is rebuilt from the tests of the bruijn language and covers many
//! data structures and numeral systems. It lives, gzip-compressed, in
//! `corpus/external/strong-reduction-tests`; the `README.md` there records
//! where it came from and how it was prepared. Decompressed it is about
//! 11.5 MB of text, which is why [`cases`] streams it.

use crate::Case;
use crate::external::pairs::{BlcPairs, PairsError};

/// The name of the suite. Its cases are named by the number of their line.
pub const NAME: &str = "strong-reduction-tests";

/// The number of cases in the suite.
pub const CASE_COUNT: usize = 1_197;

/// The suite as vendored: gzip-compressed lines of two fields.
pub(crate) static COMPRESSED: &[u8] = include_bytes!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../corpus/external/strong-reduction-tests/cases.txt.gz"
));

/// The cases of the suite in the order of its file, decompressed and read as
/// the iteration proceeds.
///
/// Every item is `Ok` for the suite as vendored, which the tests of this
/// crate check; the errors exist because the reader does not take that on
/// trust.
pub fn cases() -> impl Iterator<Item = Result<Case, PairsError>> {
    BlcPairs::from_gzip(NAME, COMPRESSED)
}

#[cfg(test)]
mod tests {
    use lambda_term::TermStore;

    use super::*;
    use crate::Expectation;

    #[test]
    fn the_suite_has_the_documented_number_of_well_formed_lines() {
        let mut count = 0;
        for (position, case) in cases().enumerate() {
            let case = case.unwrap_or_else(|error| panic!("{NAME}: {error}"));
            assert_eq!(case.line().get() as usize, position + 1);
            assert_eq!((case.suite(), case.name()), (NAME, (position + 1).to_string().as_str()));
            count += 1;
        }
        assert_eq!(count, CASE_COUNT);
    }

    #[test]
    fn every_case_decodes_to_a_closed_term_and_a_closed_normal_form() {
        for case in cases() {
            let case = case.expect("the suite is well-formed");
            // A fresh store per case keeps the memory in use that of one case.
            let mut store = TermStore::new();
            let decoded = case.decode(&mut store).unwrap_or_else(|error| panic!("{error}"));
            let Expectation::NormalForm(normal_form) = decoded.expectation else {
                panic!("{}: every case of the suite has a normal form", case.name());
            };
            assert!(store.is_closed(decoded.term), "{}", case.name());
            assert!(store.is_closed(normal_form), "{}", case.name());
            assert!(store.is_normal(normal_form), "{}", case.name());
        }
    }
}
