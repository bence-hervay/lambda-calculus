//! Composites: programs that use several families at once.
//!
//! [`numeric`] has the factorial and the dot product in both numeral
//! systems.
//!
//! # Costs
//!
//! No law of their own is stated: they cost what the numerals' operations
//! they are made of cost, which the [cost table](crate::cost) sets side by
//! side.

pub mod numeric;

crate::component_family! {
    /// The groups of the composite family.
    pub struct CompositeFamily in "composite" {
        /// Factorial and dot product in both numeral systems.
        numeric: numeric::Composites,
    }
}
