//! Composites: programs that use several families at once.
//!
//! [`numeric`] has the factorial and the dot product in both numeral
//! systems.

pub mod numeric;

crate::component_family! {
    /// The groups of the composite family.
    pub struct CompositeFamily in "composite" {
        /// Factorial and dot product in both numeral systems.
        numeric: numeric::Composites,
    }
}
