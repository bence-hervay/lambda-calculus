//! Text on a display: characters drawn in a font's glyphs, in binary
//! pixels, a cell each.
//!
//! A font is read from the `.hex` files of GNU Unifont and unscii
//! ([`read_hex`], [`GlyphSet::from_hex`]), and can be cut down to the
//! glyphs of a range or of a text, so that its term holds no more than a
//! picture needs. A [`TextLayout`] cuts a display into cells of the font's
//! size and a [`Leading`] of blank pixel rows below each row of text, its
//! [`Terminal`] term holds what writing needs, and a [`PageState`] is what
//! the terminal shows: the display, the cursor and the bytes of a
//! character not yet finished.
//!
//! The default terminal, [`TextLayout::default`], writes in unscii-8
//! ([`GlyphSet::unscii_8`]), the 8 × 8 font of unscii by viznut, in the
//! Public Domain, kept whole, on 40 × 12 cells in the binary pixels of size
//! 4. Its printable ASCII glyphs light rows 0 to 6 of their eight and only
//! `, ; _ g j p q y` reach row 7, so one row of leading, the default, puts
//! two blank pixel rows between lines of ordinary text, and one below a
//! descender that stands over a capital or an ascender.
//!
//! Text is bytes, as a model writes it: a byte-level tokenizer's token can
//! end inside a character, and the next one finishes it. So the page takes
//! text a piece at a time, `display_text_append terminal page bytes`, and
//! keeps an unfinished character pending; appending in pieces split
//! anywhere draws what appending the whole does. A line feed goes on to
//! the next row, a character past the last column too, and past the last
//! row the display scrolls up by a row, so that a long text keeps a page
//! of the same size, its last rows.
//!
//! # Terms
//!
//! A [`Glyph`] is the program that stamps its lit pixels into the cell
//! whose lenses it is given, a row of the display opened once for all its
//! lit pixels, and nothing done for the others. A [`Font`] finds the glyph
//! of the character at the head of a list of bytes with a trie on the bits
//! of each byte, a level a byte of UTF-8, and reads what is no UTF-8 as
//! [`String::from_utf8_lossy`] does, each bad part one replacement. The
//! page holds its cursor as the lenses still to come, the columns left in
//! the row and the rows below, so that moving on is taking the head of a
//! list. Writing a character therefore costs the same wherever it goes and
//! however much text came before: a few beta-steps a byte to find it, and
//! a write a lit pixel, which costs the logarithm of the display's sides
//! (see [`grid`](super::grid)). Scrolling takes the trie of the rows apart
//! and builds it again with every row a row of text higher, a few
//! beta-steps a row of pixels. The laws of the group state these costs.
//!
//! ```
//! use std::rc::Rc;
//! use lambda_library::StandardLibrary;
//! use lambda_library::components::display::grid::Shape;
//! use lambda_library::components::display::pixel::{Binary, PixelSize};
//! use lambda_library::components::display::text::{GlyphBitmap, GlyphSet, Leading, PageState, TextLayout};
//! use lambda_library::cost::DEFAULT_NODE_LIMIT;
//! use lambda_library::reference::Specified;
//! use lambda_library::typed::{Byte, List};
//! use lambda_reduce::Fuel;
//!
//! let StandardLibrary { mut library, components } = StandardLibrary::new();
//! let text = &components.display.text;
//! let i = GlyphBitmap::drawn(&["#", "#"]).unwrap();
//! let glyphs = GlyphSet::new(i.size(), [('i', i)])?;
//! let binary = Binary::new(PixelSize::new(2)?);
//! let cells = Shape { columns: 2, rows: 1 };
//! let layout = Rc::new(TextLayout::new(Rc::new(glyphs), cells, Leading(1), binary)?);
//! let terminal = layout.term(library.store_mut(), DEFAULT_NODE_LIMIT)?;
//!
//! // "ii", a line feed and "i é" in three pieces, the last two split
//! // inside the "é", which the font has no glyph for.
//! let mut page = text.empty().apply(&terminal, library.store_mut());
//! for piece in [&b"ii"[..], b"\ni \xC3", b"\xA9"] {
//!     let bytes: Specified<List<Byte>> = Specified::value(piece.to_vec(), library.store_mut());
//!     let append = text.append().apply(&terminal, library.store_mut());
//!     page = append.apply(&page, library.store_mut()).apply(&bytes, library.store_mut());
//! }
//! let whole = PageState::empty(&layout).appended(&layout, "ii\ni é".as_bytes())?;
//! assert_eq!(library.evaluate(page.term(), Fuel::DEFAULT)?, whole);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

pub(crate) mod build;
pub(crate) mod checks;
pub(crate) mod font;
mod glyph;
mod hex;
mod laws;
pub(crate) mod page;
mod terminal;
#[cfg(test)]
mod tests;

use std::rc::Rc;

pub use self::font::{Font, FontError, GlyphSet, REPLACEMENT_CHARACTER, font_term};
pub use self::glyph::{Glyph, GlyphBitmap, GlyphSize};
pub use self::hex::{HexError, HexErrorKind, HexGlyph, read_hex};
pub use self::page::{Cursor, OtherTerminal, Page, PageState, put};
pub use self::terminal::{CellColumn, CellRow, Leading, Terminal, TextLayout, TextLayoutError};
use super::grid::{Canvas, Display, Path};
use crate::component_group;
use crate::components::Naming;
use crate::reference::native::curried;
use crate::typed::{Byte, Force, Function, Function2, Function3, Function5, List};

component_group! {
    /// Text written into a display, in a font's glyphs.
    pub struct DisplayText {
        family: "display",
        group: "text",
        names: Naming::Prefixed(&["display_text"]),
        definitions: include_str!("definitions.lam"),
        laws: laws::laws,
    }

    /// `display_text_empty terminal`: the page with nothing written.
    empty = "display_text_empty": Function<Terminal, Page>
        => curried(|layout: Rc<TextLayout>| PageState::empty(&layout)),
        checked with checks::terminals;

    /// `display_text_append terminal page bytes`: the page with the bytes
    /// written after the pending ones.
    append = "display_text_append": Function3<Terminal, Page, List<Byte>, Page>
        => curried(|layout: Rc<TextLayout>, page: PageState, bytes: Vec<u8>| {
            page.appended(&layout, &bytes).ok()
        }),
        checked with checks::appends;

    /// `display_text_force page next`: `next`, once the page is built.
    /// An appended page holds its display and cursor as values, so this
    /// is all a loop that carries a page needs to keep it forced.
    force = "display_text_force": Force<Page> => ();

    /// `display_text_run terminal page pieces`: the page with every piece
    /// of text appended in turn, each page forced before the next piece.
    run = "display_text_run": Function3<Terminal, Page, List<List<Byte>>, Page>
        => curried(|layout: Rc<TextLayout>, page: PageState, pieces: Vec<Vec<u8>>| {
            pieces.iter().try_fold(page, |page, piece| page.appended(&layout, piece)).ok()
        }),
        checked with checks::runs;

    /// `display_text_show terminal bytes`: the display of the bytes
    /// written on an empty page.
    show = "display_text_show": Function2<Terminal, List<Byte>, Display>
        => curried(|layout: Rc<TextLayout>, bytes: Vec<u8>| {
            PageState::empty(&layout).appended(&layout, &bytes).ok().map(|page| page.canvas().clone())
        }),
        checked with checks::shows;

    /// `display_text_put terminal display column row bytes`: the display
    /// with the cell cleared and the first character of the bytes drawn
    /// in it.
    put = "display_text_put": Function5<Terminal, Display, CellColumn, CellRow, List<Byte>, Display>
        => curried(|layout: Rc<TextLayout>, canvas: Canvas, columns: Vec<Path>, rows: Vec<Path>, bytes: Vec<u8>| {
            let glyph = String::from_utf8_lossy(&bytes).chars().next().map(|character| layout.glyphs().drawn(character).clone());
            let binary = layout.binary();
            put(canvas, &columns, &rows, glyph.as_ref(), binary.on(), binary.off())
        }),
        checked with checks::puts;

    /// `display_text_glyphs font bytes`: the glyph of every character.
    glyphs = "display_text_glyphs": Function2<Font, List<Byte>, List<Glyph>>
        => curried(|font: Rc<GlyphSet>, bytes: Vec<u8>| font.glyphs_of(&bytes)),
        checked with checks::glyph_lists;
}
