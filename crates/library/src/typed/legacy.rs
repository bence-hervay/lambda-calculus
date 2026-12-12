//! The 64-bit view of binary numerals, kept for its callers.

use super::marker::TermType;
use super::signature::Signature;

/// A binary numeral of at most 64 bits, with a `u64` as its value.
///
/// The terms are those of [`number::Binary`](super::number::Binary), whose
/// value is a number of any size and which every component of this crate
/// is typed with. This marker is what the crate offered before, kept under
/// its old path for the callers that encode and decode machine numbers
/// with it; it will make way for the other. A numeral of more than 64 bits
/// does not decode with it.
pub struct Binary(());

impl TermType for Binary {
    type Value = u64;

    fn signature() -> Signature {
        Signature::named("Binary")
    }
}
