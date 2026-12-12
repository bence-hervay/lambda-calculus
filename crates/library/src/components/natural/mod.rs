//! Natural numbers, in unary and in binary.
//!
//! [`church`] has the Church numerals, where a number is the act of doing
//! something that many times, and [`binary`] the numerals that list their
//! bits, with what makes and walks them: the constructors, the successor
//! and the predecessor, addition, multiplication and comparison. The rest
//! of the arithmetic on them is in [`binary_arithmetic`] (subtraction,
//! division, powers, divisors) and the operations on their bits in
//! [`binary_bits`] (shifts, connectives, lengths). Every name says which
//! numerals it works on: `church_add`, `binary_add`. The groups of this
//! family share their internal definitions.

pub mod binary;
pub mod binary_arithmetic;
pub mod binary_bits;
pub mod binary_text;
pub mod church;
#[cfg(test)]
pub(crate) mod testing;

crate::component_family! {
    /// The groups of the natural family.
    pub struct NaturalFamily in "natural" {
        /// Unary arithmetic.
        church: church::ChurchNumerals,
        /// Binary arithmetic and conversions.
        binary: binary::BinaryNumerals,
        /// Subtraction, division, powers and divisors of binary numerals.
        binary_arithmetic: binary_arithmetic::BinaryArithmetic,
        /// Shifts, connectives and lengths of binary numerals.
        binary_bits: binary_bits::BinaryBits,
        /// Decimal digits of binary numerals.
        binary_text: binary_text::BinaryText,
    }
}
