//! Natural numbers, in unary and in binary.
//!
//! [`church`] has the Church numerals, where a number is the act of doing
//! something that many times, [`unary`] the unary numerals as data, which
//! can be taken apart, and [`binary`] the numerals that list their bits,
//! with what makes and walks them: the constructors, the successor and the
//! predecessor, addition, multiplication and comparison. The rest of the
//! arithmetic on them is in [`binary_arithmetic`] (subtraction, division,
//! powers, divisors), the operations on their bits in [`binary_bits`]
//! (shifts, connectives, lengths) and their decimal digits in
//! [`binary_text`]. Every name says which numerals it works on:
//! `church_add`, `unary_add`, `binary_add`. The groups of this
//! family share their internal definitions.
//!
//! # Costs
//!
//! The [cost table](crate::cost) sets each operation on Church numerals
//! beside the same on binary ones, and how they grow with the number is
//! stated as laws, with their exact counts in the [table of closed forms](crate::cost::law).

pub mod binary;
pub mod binary_arithmetic;
pub mod binary_bits;
pub mod binary_text;
pub mod church;
#[cfg(test)]
pub(crate) mod testing;
pub mod unary;

crate::component_family! {
    /// The groups of the natural family.
    pub struct NaturalFamily in "natural" {
        /// Unary arithmetic.
        church: church::ChurchNumerals,
        /// Unary numerals as data.
        unary: unary::UnaryNumerals,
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
