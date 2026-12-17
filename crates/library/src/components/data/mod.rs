//! Data: values made of other values.
//!
//! [`pair`], [`optional`] and [`list`] are part of the prelude and use bare
//! names (`pair`, `some`, `cons`, `map`). [`mod@tuple`] is a generated group:
//! its definitions depend on the number of fields, so they are written by
//! a function instead of standing in a file.
//!
//! [`vector`] and [`matrix`] give lists the types of vectors and matrices,
//! whose lengths are part of the type, and the operations on numbers they
//! are made for; their names are prefixed (`vector_dot_with`,
//! `binary_matrix_multiply`).
//!
//! [`trie`] holds tables keyed by binary numerals, which a computed number
//! can read and change in time logarithmic in the key: the table a
//! position found by an argmax is looked up in.
//!
//! # Costs
//!
//! How the operations on lists, vectors, matrices and tries grow with
//! their lengths or their keys is stated as laws, with their exact counts in the
//! [table of closed forms](crate::cost::law).

pub mod list;
pub mod matrix;
pub mod optional;
pub mod pair;
pub mod trie;
pub mod tuple;
pub mod vector;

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
        /// Lists of a length that is part of their type.
        vector: vector::Vectors,
        /// Vectors of rows.
        matrix: matrix::Matrices,
        /// Tables keyed by binary numerals.
        trie: trie::Tries,
    }
}
