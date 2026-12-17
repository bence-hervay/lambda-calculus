//! The fraction family: numbers with a part below the point.
//!
//! [`fixed`] has fixed-point numbers, integers that count units of a power
//! of two, built on the [integers](super::integer). Every name starts with
//! `fixed`.
//!
//! # Costs
//!
//! How the operations grow with the width of a number is stated as laws,
//! with their exact counts in the [table of closed forms](crate::cost::law).

pub mod fixed;

crate::component_family! {
    /// The groups of the fraction family.
    pub struct FractionFamily in "fraction" {
        /// Fixed-point numbers, scaled integers.
        fixed: fixed::FixedPoint,
    }
}
