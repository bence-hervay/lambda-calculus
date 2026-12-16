//! Tests of the interleaved display: its terms, its pictures, its limits.

mod average;
mod draw;
mod failures;
mod raster;
mod terms;
mod text;

use lambda_term::{NodeLimit, TermId, TermStore};

use super::{Bits, Cycles, Layout};
use crate::components::display::grid::{Position, Shape};

/// The layout of a display of `columns × rows` pixels, `cycles` cycles a
/// pixel.
fn layout(columns: u32, rows: u32, cycles: u32) -> Layout {
    let cycles = Cycles::new(cycles).expect("at least one cycle");
    Layout::new(Shape { columns, rows }, cycles).expect("a layout")
}

/// The display of `rows`, `1` for on, written from the top.
fn bits(layout: Layout, rows: &[&str]) -> Bits {
    let pixels = rows.iter().flat_map(|row| row.chars().map(|bit| bit == '1')).collect();
    Bits::new(layout, pixels).expect("a bit for every pixel")
}

/// Every display of `layout`, the bits of the `n`th those of `n`.
fn every_display(layout: Layout) -> impl Iterator<Item = Bits> {
    let pixels = layout.shape().pixels() as u32;
    (0..1_u64 << pixels).map(move |number| {
        let bits = (0..pixels).map(|bit| number >> bit & 1 == 1).collect();
        Bits::new(layout, bits).expect("a bit for every pixel")
    })
}

/// The layouts of every shape up to three by three, of one cycle and two.
fn small_layouts() -> impl Iterator<Item = Layout> {
    (1..=3).flat_map(move |columns| {
        (1..=3).flat_map(move |rows| (1..=2).map(move |cycles| layout(columns, rows, cycles)))
    })
}

/// The displays of every shape up to three by three, of one cycle and
/// two: `2 · (2 + 4 + 8 + 4 + 16 + 64 + 8 + 64 + 512)` of them.
const SMALL_DISPLAYS: usize = 2 * 682;

/// The term of `bits` in a store of its own.
fn built(bits: &Bits) -> (TermStore, TermId) {
    let mut store = TermStore::new();
    let term = bits.term(&mut store, NodeLimit::UNLIMITED).expect("no limit").term();
    (store, term)
}

/// The bit at `column` and `row`.
fn at(bits: &Bits, column: u32, row: u32) -> bool {
    bits.get(Position { column, row })
}

/// Example B of the design: four by four pixels, two cycles.
const EXAMPLE_B: [&str; 4] = ["1100", "1000", "1111", "1010"];
