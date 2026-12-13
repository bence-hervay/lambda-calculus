//! Displays: pictures that are lambda terms, seen through their diagrams.
//!
//! [`pixel`] has the pixels: terms whose Tromp diagrams are squares of one
//! size, in shades from nearly empty to the densest texture a diagram can
//! have. [`grid`] lays them out in rows, as a term whose diagram shows
//! them in a ribbon of rows, and reads them back from its picture.

pub mod grid;
pub mod pixel;
