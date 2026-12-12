//! The integer family: whole numbers with a sign.
//!
//! [`signed`] has the integers in sign and magnitude, whose magnitudes are
//! the binary numerals of the natural family; their names start with
//! `integer`. [`accumulator`] has integers in two's complement, in base
//! four, for adding up many products; their names start with
//! `accumulator`.

pub mod accumulator;
pub mod signed;
#[cfg(test)]
pub(crate) mod testing;

crate::component_family! {
    /// The groups of the integer family.
    pub struct IntegerFamily in "integer" {
        /// Integers in sign and magnitude.
        signed: signed::SignedIntegers,
        /// Integers in two's complement, in base four, for sums of products.
        accumulator: accumulator::Accumulators,
    }
}
