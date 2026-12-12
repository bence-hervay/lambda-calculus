//! Checking a forward pass against a reference implementation's.
//!
//! The reference is built and run outside the repository; it dumps the
//! logits of every position into a [`LogitsFile`], this crate's passes
//! write the same, and [`compare`] says how far the two agree: whether
//! the same tokens were fed, how many scores are the same bits, the
//! largest difference, and how often the greatest score is at the same
//! token.

mod comparison;
mod logits_file;
#[cfg(test)]
mod tests;

pub use self::comparison::{Comparison, DifferentVocabularies, compare};
pub use self::logits_file::{
    LOGITS_MARK, LogitsFile, LogitsFileError, LogitsRecord, read_logits, write_logits,
};
