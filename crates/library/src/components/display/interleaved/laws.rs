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
//! and scanned and their slots rendered. The exact counts are in the
//! [table of closed forms](crate::cost::law).

use std::ops::RangeInclusive;
use std::rc::Rc;

use lambda_reduce::MachineOptions;

use super::{Cycles, DisplayInterleaved, InterleavedPageState, InterleavedText};
use crate::components::display::grid::Shape;
use crate::components::display::text::{GlyphBitmap, GlyphSet, GlyphSize, Leading};
use crate::cost::DEFAULT_NODE_LIMIT;
use crate::cost::law::{Growth, Pattern, Shape as LawShape, Unit, Workload};
use crate::reference::Specified;
use crate::typed::{Byte, List};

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
    ]
}
