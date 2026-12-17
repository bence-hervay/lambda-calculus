//! Logic: truth values and the outcomes of comparisons.
//!
//! [`boolean`] has the truth values and their connectives, and
//! [`comparison`] the three outcomes of comparing two things.
//!
//! Both groups are part of the prelude: their names are bare words (`true`,
//! `not`, `is_less`), because every other family is written with them.
//!
//! # Costs
//!
//! Each component takes a fixed few beta-steps, whatever its arguments, so
//! no law is stated for them.

pub mod boolean;
pub mod comparison;

crate::component_family! {
    /// The groups of the logic family.
    pub struct LogicFamily in "logic" {
        /// Truth values and connectives.
        boolean: boolean::Booleans,
        /// The three outcomes of a comparison.
        comparison: comparison::Comparisons,
    }
}
