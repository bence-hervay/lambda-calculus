//! How far two files of logits agree.

use std::fmt;

use super::logits_file::LogitsFile;
use crate::float::argmax;

/// What two runs of one model on one prompt share.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Comparison {
    /// The records compared: those of the shorter file, up to the first
    /// whose token or position differs.
    pub records: usize,
    /// The first record whose token or position differs, if any.
    pub first_difference: Option<usize>,
    /// The scores compared.
    pub scores: u64,
    /// The scores whose bits are the same.
    pub identical: u64,
    /// The greatest difference between two scores.
    pub largest_difference: f32,
    /// The greatest distance between two scores in units in the last
    /// place: how many `f32` lie between them.
    pub largest_ulps: u64,
    /// The records whose greatest score is at the same token.
    pub same_choice: usize,
}

impl fmt::Display for Comparison {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{} records: {} of {} scores identical, the largest difference {:e} ({} ulps), the \
             same choice at {} records",
            self.records,
            self.identical,
            self.scores,
            self.largest_difference,
            self.largest_ulps,
            self.same_choice
        )?;
        match self.first_difference {
            Some(record) => write!(formatter, "; the tokens part at record {record}"),
            None => write!(formatter, "; the same tokens throughout"),
        }
    }
}

/// Two files of different vocabularies.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct DifferentVocabularies {
    /// The first file's.
    pub reference: usize,
    /// The second's.
    pub candidate: usize,
}

impl fmt::Display for DifferentVocabularies {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "the files score {} and {} tokens", self.reference, self.candidate)
    }
}

impl std::error::Error for DifferentVocabularies {}

/// The position of an `f32` on the line of all of them, so that
/// neighbours differ by one and zero's two signs are the same.
fn ordinal(value: f32) -> i64 {
    let bits = i64::from(i32::from_le_bytes(value.to_le_bytes()));
    if bits < 0 { i64::from(i32::MIN) - bits } else { bits }
}

/// Compares `candidate` with `reference`, record by record, while they
/// were fed the same tokens at the same positions.
///
/// # Errors
///
/// Fails if they score different vocabularies.
pub fn compare(
    reference: &LogitsFile,
    candidate: &LogitsFile,
) -> Result<Comparison, DifferentVocabularies> {
    if reference.vocabulary != candidate.vocabulary {
        return Err(DifferentVocabularies {
            reference: reference.vocabulary,
            candidate: candidate.vocabulary,
        });
    }
    let mut comparison = Comparison {
        records: 0,
        first_difference: None,
        scores: 0,
        identical: 0,
        largest_difference: 0.0,
        largest_ulps: 0,
        same_choice: 0,
    };
    for (index, (expected, found)) in reference.records.iter().zip(&candidate.records).enumerate() {
        if (expected.token, expected.position) != (found.token, found.position) {
            comparison.first_difference = Some(index);
            break;
        }
        comparison.records += 1;
        for (a, b) in expected.logits.iter().zip(&found.logits) {
            comparison.scores += 1;
            if a.to_bits() == b.to_bits() {
                comparison.identical += 1;
            }
            comparison.largest_difference = comparison.largest_difference.max((a - b).abs());
            comparison.largest_ulps =
                comparison.largest_ulps.max(ordinal(*a).abs_diff(ordinal(*b)));
        }
        if argmax(&expected.logits) == argmax(&found.logits) {
            comparison.same_choice += 1;
        }
    }
    if comparison.first_difference.is_none() && reference.records.len() != candidate.records.len() {
        comparison.first_difference = Some(comparison.records);
    }
    Ok(comparison)
}
