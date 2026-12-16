//! How the cost of writing on an interleaved display grows: a glyph with
//! the columns it lights and the rows of the display, which each of those
//! columns scans again for its runs; the render with the slots of all the
//! columns, two for every two rows of every column; and a scroll with the
//! pixels, every column moved up and scanned again.
//!
//! The laws write on a page of one cell, in a font of one glyph that
//! lights its whole cell, so that the trie of the cells is one cell deep
//! and every column one run: on a cell `n` pixels wide and one high, a
//! glyph costs a polynomial of degree one in `n`, its columns scanned and
//! their slots rendered; on a cell one pixel wide and `2n` high, of degree
//! one too, one column of `2n` rows scanned and its `2n` slots rendered;
//! and a line feed after the glyph on a cell `n` wide and `2n` high, which
//! scrolls the glyph away, of degree two, `n` columns of `2n` rows moved up
//! and scanned and their slots rendered.
//!
//! Drawing walks to a pixel's column and down to its row, lights it and
//! scans the column again: the last pixel of a canvas `n` pixels wide and
//! one high costs a polynomial of degree one in `n`, the walk along the
//! columns and their slots rendered; the last pixel of a canvas one pixel
//! wide and `2n` high, of degree one too, the walk down the column, its
//! scan and its slots; and every pixel of a canvas `n` wide and `2n` high,
//! of degree three, a column of `2n` rows scanned again for each of the
//! `2n²` pixels. The exact counts are in the
//! [table of closed forms](crate::cost::law).

use std::ops::RangeInclusive;
use std::rc::Rc;

use lambda_reduce::MachineOptions;

use super::{Cycles, DisplayInterleaved, InterleavedPageState, InterleavedText, Layout};
use crate::components::display::grid::Shape;
use crate::components::display::text::{GlyphBitmap, GlyphSet, GlyphSize, Leading};
use crate::cost::DEFAULT_NODE_LIMIT;
use crate::cost::law::{Growth, Pattern, Shape as LawShape, Unit, Workload};
use crate::reference::Specified;
use crate::typed::{Byte, List, Pair, Unary};

/// Text of one cell of `width × height` pixels, no leading, one cycle a
/// pixel, in a font whose `a` lights the whole cell.
fn full_cell(width: u64, height: u64) -> Rc<InterleavedText> {
    let side = |pixels: u64| u32::try_from(pixels).expect("a law's size is small");
    let size = GlyphSize::new(side(width), side(height)).expect("a cell");
    let glyphs = GlyphSet::new(size, [('a', GlyphBitmap::full(size))]).expect("one glyph");
    let cells = Shape { columns: 1, rows: 1 };
    Rc::new(InterleavedText::new(Rc::new(glyphs), cells, Leading(0), Cycles::ONE).expect("cells"))
}

/// A law of the append of `bytes` to the page of `text` after `before`.
fn appending(
    group: &DisplayInterleaved,
    name: &'static str,
    text: fn(u64) -> Rc<InterleavedText>,
    (before, bytes): (&'static [u8], &'static [u8]),
    (degree, leading): (u32, RangeInclusive<u64>),
) -> Growth {
    let append = group.append();
    Growth {
        name: name.into(),
        workload: Workload::new(move |library, input| {
            let text = text(input.size);
            let page = InterleavedPageState::empty(&text)
                .appended(&text, before)
                .expect("a page of the terminal");
            let store = library.store_mut();
            let terminal = text.term(store, DEFAULT_NODE_LIMIT).expect("a small terminal");
            let page = Specified::value(page, store);
            let bytes: Specified<List<Byte>> = Specified::value(bytes.to_vec(), store);
            append.apply(&terminal, store).apply(&page, store).apply(&bytes, store).term().term()
        }),
        patterns: vec![Pattern::Ones],
        sizes: 1..=7,
        unit: Unit::BetaSteps,
        machine: MachineOptions::DEFAULT,
        shape: LawShape::Polynomial { degree, leading },
    }
}

/// The shape of a canvas and the pixels drawn on it, for the size of a
/// law.
type Picture = (fn(u64) -> Shape, fn(u64) -> Vec<(u64, u64)>);

/// A law of drawing on a canvas of `shape(n)` pixels, one cycle a pixel,
/// the pixels of `drawing(n)`.
fn drawing(
    group: &DisplayInterleaved,
    name: &'static str,
    (shape, drawing): Picture,
    (degree, leading): (u32, RangeInclusive<u64>),
) -> Growth {
    let draw = group.draw();
    Growth {
        name: name.into(),
        workload: Workload::new(move |library, input| {
            let layout = Layout::new(shape(input.size), Cycles::ONE).expect("a canvas");
            let store = library.store_mut();
            let canvas = layout.canvas(store, DEFAULT_NODE_LIMIT).expect("a small canvas");
            let positions: Specified<List<Pair<Unary, Unary>>> =
                Specified::value(drawing(input.size), store);
            draw.apply(&canvas, store).apply(&positions, store).term().term()
        }),
        patterns: vec![Pattern::Ones],
        sizes: 1..=7,
        unit: Unit::BetaSteps,
        machine: MachineOptions::DEFAULT,
        shape: LawShape::Polynomial { degree, leading },
    }
}

/// `n`, as a side of a canvas.
fn side(n: u64) -> u32 {
    u32::try_from(n).expect("a law's size is small")
}

/// The laws of the group.
pub(super) fn laws(group: &DisplayInterleaved) -> Vec<Growth> {
    vec![
        appending(
            group,
            "display_interleaved_append (an empty page of one cell n pixels wide, a glyph)",
            |size| full_cell(size, 1),
            (b"", b"a"),
            (1, 100..=130),
        ),
        appending(
            group,
            "display_interleaved_append (an empty page of one cell 2n pixels high, a glyph)",
            |size| full_cell(1, 2 * size),
            (b"", b"a"),
            (1, 50..=70),
        ),
        appending(
            group,
            "display_interleaved_append (a page of one cell n × 2n with a glyph, a line feed)",
            |size| full_cell(size, 2 * size),
            (b"a", b"\n"),
            (2, 40..=55),
        ),
        drawing(
            group,
            "display_interleaved_draw (a canvas n pixels wide and one high, its last pixel)",
            (|n| Shape { columns: side(n), rows: 1 }, |n| vec![(n - 1, 0)]),
            (1, 30..=45),
        ),
        drawing(
            group,
            "display_interleaved_draw (a canvas one pixel wide and 2n high, its last pixel)",
            (|n| Shape { columns: 1, rows: side(2 * n) }, |n| vec![(0, 2 * n - 1)]),
            (1, 55..=80),
        ),
        drawing(
            group,
            "display_interleaved_draw (a canvas n × 2n, every pixel)",
            (
                |n| Shape { columns: side(n), rows: side(2 * n) },
                |n| (0..2 * n).flat_map(|row| (0..n).map(move |column| (column, row))).collect(),
            ),
            (3, 90..=125),
        ),
    ]
}
