//! Displays: pictures that are lambda terms, seen through their diagrams.
//!
//! [`pixel`] has the pixels: terms whose Tromp diagrams are squares of one
//! size, in shades from nearly empty to the densest texture a diagram can
//! have. [`grid`] lays them out in rows, as a term whose diagram shows
//! them in a ribbon of rows, reads them back from its picture, and writes
//! a pixel at a time. [`text`] writes characters into a display in a
//! font's glyphs, a piece of text at a time, as a model writes it.
//!
//! | group              | component             | type                                                          |
//! |--------------------|-----------------------|---------------------------------------------------------------|
//! | [`grid`]           | `display_write`       | `Display → Column → Row → Pixel → Display`                    |
//! |                    | `display_run`         | `Display → Writes → Display`                                  |
//! | [`text`]           | `display_text_empty`  | `Terminal → Page`                                             |
//! |                    | `display_text_append` | `Terminal → Page → List Byte → Page`                          |
//! |                    | `display_text_show`   | `Terminal → List Byte → Display`                              |
//! |                    | `display_text_put`    | `Terminal → Display → CellColumn → CellRow → List Byte → Display` |
//! |                    | `display_text_glyphs` | `Font → List Byte → List Glyph`                               |

pub mod grid;
pub mod pixel;
pub mod text;

crate::component_family! {
    /// The groups of the display family.
    pub struct DisplayFamily in "display" {
        /// Displays, and writing into them.
        grid: grid::DisplayGrid,
        /// Text written into a display, in a font's glyphs.
        text: text::DisplayText,
    }
}
