//! Displays: pictures that are lambda terms, seen through their diagrams.
//!
//! [`pixel`] has the pixels: terms whose Tromp diagrams are squares of one
//! size, in shades from nearly empty to the densest texture a diagram can
//! have. [`grid`] lays them out in rows, as a term whose diagram shows
//! them in a ribbon of rows, reads them back from its picture, and writes
//! a pixel at a time.
//!
//! | group              | component       | type                                         |
//! |--------------------|-----------------|----------------------------------------------|
//! | [`grid`]           | `display_write` | `Display → Column → Row → Pixel → Display`   |

pub mod grid;
pub mod pixel;

crate::component_family! {
    /// The groups of the display family.
    pub struct DisplayFamily in "display" {
        /// Displays, and writing into them.
        grid: grid::DisplayGrid,
    }
}
