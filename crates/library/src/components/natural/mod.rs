//! Natural numbers, in unary and in binary.
//!
//! [`church`] has the Church numerals, where a number is the act of doing
//! something that many times, and [`binary`] the numerals that list their
//! bits. Every name says which it works on: `church_add`, `binary_add`.
//! The groups of this family share their internal definitions.

pub mod binary;
pub mod church;

crate::component_family! {
    /// The groups of the natural family.
    pub struct NaturalFamily in "natural" {
        /// Unary arithmetic.
        church: church::ChurchNumerals,
        /// Binary arithmetic and conversions.
        binary: binary::BinaryNumerals,
    }
}
