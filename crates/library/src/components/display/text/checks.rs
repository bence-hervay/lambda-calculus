//! The fonts, terminals and texts the components are checked on: a font
//! of tiny glyphs with characters of one to four bytes, a terminal of three
//! cells by two in it, and texts that wrap, scroll, break lines, end inside
//! a character and are no UTF-8.

use std::rc::Rc;

use super::terminal::{column_paths, row_paths};
use super::{
    CellColumn, CellRow, Font, GlyphBitmap, GlyphSet, GlyphSize, Leading, Page, PageState,
    Terminal, TextLayout, font_term,
};
use crate::components::display::grid::{Canvas, Display, Shape};
use crate::components::display::pixel::{Binary, PixelSize};
use crate::cost::DEFAULT_NODE_LIMIT;
use crate::library::Library;
use crate::reference::{Specified, Supply};
use crate::typed::{Byte, List};

/// The arguments `display_text_append` is checked on.
type Appending = (Specified<Terminal>, Specified<Page>, Specified<List<Byte>>);

/// The arguments `display_text_put` is checked on.
type Putting = (
    Specified<Terminal>,
    Specified<Display>,
    Specified<CellColumn>,
    Specified<CellRow>,
    Specified<List<Byte>>,
);

/// A font of glyphs two pixels wide and three high: `a`, `b`, a space, a
/// glyph for the line feed, `é` of two bytes, `─` of three and `😀` of
/// four, and no replacement character, so that the outline stands for
/// every other.
pub(super) fn font() -> GlyphSet {
    let glyph = |rows: &[&str]| GlyphBitmap::drawn(rows).expect("a glyph");
    let size = GlyphSize::new(2, 3).expect("a size");
    GlyphSet::new(
        size,
        [
            ('a', glyph(&["##", "#.", "##"])),
            ('b', glyph(&["#.", "##", "##"])),
            (' ', GlyphBitmap::blank(size)),
            ('\n', glyph(&["..", ".#", "##"])),
            ('é', glyph(&[".#", "##", "#."])),
            ('─', glyph(&["..", "##", ".."])),
            ('😀', glyph(&["#.", ".#", "#."])),
        ],
    )
    .expect("glyphs of one size")
}

/// A terminal of `columns` by `rows` cells in [`font`], one blank row of
/// leading, in the binary pixels of the smallest size.
pub(super) fn layout(columns: u32, rows: u32) -> Rc<TextLayout> {
    layout_with(columns, rows, Leading(1))
}

/// A terminal of `columns` by `rows` cells in [`font`] with `leading`.
pub(super) fn layout_with(columns: u32, rows: u32, leading: Leading) -> Rc<TextLayout> {
    let binary = Binary::new(PixelSize::new(PixelSize::MIN).expect("the smallest size"));
    let cells = Shape { columns, rows };
    Rc::new(TextLayout::new(Rc::new(font()), cells, leading, binary).expect("a terminal"))
}

/// The byte strings the components are checked on.
pub(super) fn byte_strings() -> Vec<Vec<u8>> {
    let strings: [&[u8]; 16] = [
        b"",
        b"a",
        b"ab ba",
        "é─😀".as_bytes(),
        b"a\nb",
        b"\n\n\nab",
        b"abababab",
        b"aaa\nb",
        &[0xC3],
        &[0xC3, b'a'],
        &[0xE2, 0x94],
        &[0xE2, 0x94, b'\n', b'b'],
        &[0xFF, 0x80, b'a'],
        &[0xF0, 0x9F, 0x98],
        &[0xED, 0xA0, 0x80, b'b'],
        "x─y😀z".as_bytes(),
    ];
    strings.map(<[u8]>::to_vec).into()
}

fn terminal(layout: &Rc<TextLayout>, library: &mut Library) -> Specified<Terminal> {
    layout.term(library.store_mut(), DEFAULT_NODE_LIMIT).expect("a small font")
}

/// Terminals of one cell, of a row, of a column and of three by two, with
/// no leading, one row and two.
pub(super) fn terminals(library: &mut Library) -> Supply<(Specified<Terminal>,)> {
    Ok([(1, 1, 0), (3, 1, 1), (1, 2, 2), (3, 2, 1)]
        .into_iter()
        .map(|(columns, rows, leading)| {
            (terminal(&layout_with(columns, rows, Leading(leading)), library),)
        })
        .collect())
}

/// Pages of three cells by two: empty, part of a row written, a row full,
/// a character pending and the last row reached, each with every string.
pub(super) fn appends(library: &mut Library) -> Supply<Appending> {
    let layout = layout(3, 2);
    let term = terminal(&layout, library);
    let empty = PageState::empty(&layout);
    let mut supply = Vec::new();
    for before in [&b""[..], b"ab", b"aba", &[b'a', 0xE2], b"a\nbb"] {
        let page = empty.appended(&layout, before).expect("a page of the terminal");
        let page = Specified::value(page, library.store_mut());
        for bytes in byte_strings() {
            let bytes = Specified::value(bytes, library.store_mut());
            supply.push((term.clone(), page.clone(), bytes));
        }
    }
    Ok(supply)
}

/// The arguments `display_text_run` is checked on.
type Running = (Specified<Terminal>, Specified<Page>, Specified<List<List<Byte>>>);

/// Pages of three cells by two, empty and with a character pending, each
/// with texts in pieces: none, an empty one, pieces split inside a
/// character, and enough to scroll.
pub(super) fn runs(library: &mut Library) -> Supply<Running> {
    let layout = layout(3, 2);
    let term = terminal(&layout, library);
    let empty = PageState::empty(&layout);
    let texts: [&[&[u8]]; 5] = [
        &[],
        &[b""],
        &[b"ab", b" ba"],
        &[&[0xC3], &[0xA9, b'a', 0xE2], &[0x94, 0x80]],
        &[
            b"a
b", b"abab", b"", b"ab
", b"b",
        ],
    ];
    let mut supply = Vec::new();
    for before in [&b""[..], &[b'a', 0xE2]] {
        let page = empty.appended(&layout, before).expect("a page of the terminal");
        let page = Specified::value(page, library.store_mut());
        for pieces in texts {
            let pieces: Vec<Vec<u8>> = pieces.iter().map(|piece| piece.to_vec()).collect();
            let pieces = Specified::value(pieces, library.store_mut());
            supply.push((term.clone(), page.clone(), pieces));
        }
    }
    Ok(supply)
}

/// Every string on terminals of one cell and of three by two.
pub(super) fn shows(library: &mut Library) -> Supply<(Specified<Terminal>, Specified<List<Byte>>)> {
    let mut supply = Vec::new();
    for layout in [layout_with(1, 1, Leading(0)), layout(3, 2), layout_with(2, 2, Leading(2))] {
        let term = terminal(&layout, library);
        for bytes in byte_strings() {
            supply.push((term.clone(), Specified::value(bytes, library.store_mut())));
        }
    }
    Ok(supply)
}

/// Every cell of three by two, on a blank display and on one with text,
/// with a character of each length, a bad byte and nothing.
pub(super) fn puts(library: &mut Library) -> Supply<Putting> {
    let layout = layout(3, 2);
    let term = terminal(&layout, library);
    let written =
        PageState::empty(&layout).appended(&layout, b"ab\nba").expect("a page").canvas().clone();
    let displays: [Canvas; 2] = [layout.blank(), written];
    let strings: [&[u8]; 5] = [b"", b"a", "é─".as_bytes(), "😀".as_bytes(), &[0xE2, b'a']];
    let (cells, cell, leading) = (layout.cells(), layout.cell(), layout.leading());
    let mut supply = Vec::new();
    for canvas in displays {
        let display = Specified::value(canvas, library.store_mut());
        for row in 0..cells.rows {
            let row = Specified::value(row_paths(cells, cell, leading, row), library.store_mut());
            for column in 0..cells.columns {
                let column = Specified::value(
                    column_paths(cells, cell, leading, column),
                    library.store_mut(),
                );
                for bytes in strings {
                    let bytes = Specified::value(bytes.to_vec(), library.store_mut());
                    supply.push((
                        term.clone(),
                        display.clone(),
                        column.clone(),
                        row.clone(),
                        bytes,
                    ));
                }
            }
        }
    }
    Ok(supply)
}

/// The font, whole and cut down to `a` and `é`, with every string.
pub(super) fn glyph_lists(
    library: &mut Library,
) -> Supply<(Specified<Font>, Specified<List<Byte>>)> {
    let whole = Rc::new(font());
    let cut = Rc::new(whole.for_text("aé"));
    let mut supply = Vec::new();
    for glyphs in [whole, cut] {
        let term =
            font_term(&glyphs, library.store_mut(), DEFAULT_NODE_LIMIT).expect("a small font");
        for bytes in byte_strings() {
            supply.push((term.clone(), Specified::value(bytes, library.store_mut())));
        }
    }
    Ok(supply)
}
