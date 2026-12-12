//! The integer family: whole numbers with a sign.
//!
//! [`signed`] has the integers in sign and magnitude, whose magnitudes are
//! the binary numerals of the natural family. Every name starts with
//! `integer`.

pub mod signed;
#[cfg(test)]
pub(crate) mod testing;

crate::component_family! {
    /// The groups of the integer family.
    pub struct IntegerFamily in "integer" {
        /// Integers in sign and magnitude.
        signed: signed::SignedIntegers,
    }
}
