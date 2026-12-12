//! Recursion: functions that refer to themselves.
//!
//! [`fix`] has the fixed-point combinator, which every recursive component
//! of this crate is written with.

pub mod fix;

crate::component_family! {
    /// The groups of the recursion family.
    pub struct RecursionFamily in "recursion" {
        /// The fixed-point combinator.
        fix: fix::Recursion,
    }
}
