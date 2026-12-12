//! Data: values made of other values.
//!
//! [`pair`], [`optional`] and [`list`] are part of the prelude and use bare
//! names (`pair`, `some`, `cons`, `map`). [`mod@tuple`] is a generated group:
//! its definitions depend on the number of fields, so they are written by
//! a function instead of standing in a file.

pub mod list;
pub mod optional;
pub mod pair;
pub mod tuple;

crate::component_family! {
    /// The groups of the data family that are loaded with the standard
    /// library. Tuples are loaded on request, for the number of fields
    /// wanted.
    pub struct DataFamily in "data" {
        /// Pairs and projections.
        pair: pair::Pairs,
        /// Values that may be missing.
        optional: optional::Optionals,
        /// Scott lists.
        list: list::Lists,
    }
}
