//! Checking a forward pass against a reference implementation's.
//!
//! The references are the programs of `scripts/reference`, built and run
//! outside the repository as `docs/models.md` says. llama2.c's dumps the
//! logits of every position into a [`LogitsFile`], this crate's passes
//! write the same, and [`compare`] says how far the two agree: whether
//! the same tokens were fed, how many scores are the same bits, the
//! largest difference, and how often the greatest score is at the same
//! token. The one of Hugging Face models writes a directory of
//! [`ReferenceCase`]s, a prompt's ids and scores each.

mod comparison;
mod logits_file;
mod reference_case;
#[cfg(test)]
mod tests;

pub use self::comparison::{Comparison, DifferentVocabularies, compare};
pub use self::logits_file::{
    LOGITS_MARK, LogitsFile, LogitsFileError, LogitsRecord, read_logits, write_logits,
};
pub use self::reference_case::{
    CaseIds, CaseProblem, Precision, ReferenceCase, ReferenceCaseError, RowsShape, parse_case_ids,
    parse_rows, reference_cases,
};
