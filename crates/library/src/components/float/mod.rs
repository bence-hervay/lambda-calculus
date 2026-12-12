//! The float family: IEEE 754 binary floating point as terms.
//!
//! [`formats`] has the formats and the constructors of a number,
//! [`arithmetic`] the sum, the difference and the product, [`conversions`]
//! bit patterns. Every name starts with `float` (`float_add`), but for the
//! format `bfloat16`.

pub mod arithmetic;
pub mod conversions;
pub mod formats;
#[cfg(test)]
pub(crate) mod testing;

crate::component_family! {
    /// The groups of the float family.
    pub struct FloatFamily in "float" {
        /// Formats, constructors and signs.
        formats: formats::FloatFormats,
        /// Sums, differences and products.
        arithmetic: arithmetic::FloatArithmetic,
        /// Bit patterns.
        conversions: conversions::FloatConversions,
    }
}
