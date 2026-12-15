//! Displays: pictures that are lambda terms, seen through their diagrams.
//!
//! [`pixel`] has the pixels: terms whose Tromp diagrams are squares of one
//! size, in shades from nearly empty to the densest texture a diagram can
//! have. [`grid`] lays them out in rows, as a term whose diagram shows
//! them in a ribbon of rows, reads them back from its picture, and writes
//! a pixel at a time. [`text`] writes characters into a display in a
//! font's glyphs, a piece of text at a time, as a model writes it, and
//! [`life`] shows the Game of Life on a display, the writes made by terms
//! as the generations run. [`interleaved`] is a display whose own
//! diagram is its grid: each pixel a square of the diagram, on or off by
//! the density of its texture.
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
//! | [`life`]           | `display_life_show`   | `Screen → Grid → Display`                                     |
//! |                    | `display_life_run`    | `Church → Screen → Grid → Display`                            |

pub mod grid;
pub mod interleaved;
pub mod life;
pub mod pixel;
pub mod text;

crate::component_family! {
    /// The groups of the display family.
    pub struct DisplayFamily in "display" {
        /// Displays, and writing into them.
        grid: grid::DisplayGrid,
        /// Text written into a display, in a font's glyphs.
        text: text::DisplayText,
        /// Text written on an interleaved display.
        interleaved: interleaved::DisplayInterleaved,
        /// The Game of Life shown on a display.
        life: life::DisplayLife,
    }
}
