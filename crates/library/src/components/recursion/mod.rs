//! Recursion: functions that refer to themselves.
//!
//! [`fix`] has the fixed-point combinator, which every recursive component
//! of this crate is written with.
//!
//! # Costs
//!
//! The combinator takes a fixed few beta-steps an unfolding; what recursion
//! costs is stated in the laws of the components written with it.

pub mod fix;

crate::component_family! {
    /// The groups of the recursion family.
    pub struct RecursionFamily in "recursion" {
        /// The fixed-point combinator.
        fix: fix::Recursion,
    }
}
