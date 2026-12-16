//! An interleaved display: a picture of `W × H` pixels whose own diagram
//! is the grid, every pixel a square of the diagram, on or off by its
//! density, and the whole a closed normal form.
//!
//! No term draws its pixels as separate marks in a grid (the [grid]
//! module says why), but a texture can change below a point without
//! changing its density. A *rod* `R(h, b) = λx₀ … x_{h−1}. x_b` is `h`
//! lines, one every two rows of the diagram, three columns wide, with a
//! wire down from its `b`th line. A *slot* is two rods with one binder
//! `b`, given to `d` in turn: a long one `A` that reaches below the grid,
//! and a short one `B` that ends at `e`. Between `b` and `e` both have
//! lines and wires, eight pixels of the slot's eight columns in two rows;
//! above `b` they have only lines, and below `e` the short rod's wire goes
//! on without its lines, down to its link below the grid: six either way.
//! So a slot lights one run of rows of its column, `[a, z)`, with
//! `b = aD/2` and `e = zD/2`, and a slot of two rods `Z` whose wires start
//! only below the grid lights none.
//!
//! Each column of the picture is a *cycle*, `C = d A₁ B₁ … A_Q B_Q`: one
//! `d` and `Q = ⌈H/2⌉` slots, as many as a column can have runs of lit
//! pixels, a slot for each run and neutral ones after them. Its `T = 8Q + 4`
//! columns light `6Q + 2 + 2v` of every `2T` pixels in two rows, `v` one
//! where the row is lit: the densities are `(3Q + 1)/T` and `1/T` more,
//! the more rows the fainter the difference, which a film shows averaged
//! over blocks ([`Layout::averaging`]) and stretched
//! ([`Layout::brightness`]). A logical pixel is `D = T·S` columns and rows,
//! its column's cycle repeated `S` times ([`Cycles`]); inside it the
//! texture repeats every `T` columns and two rows, so a square of side `T`
//! anywhere inside one holds exactly its count.
//!
//! The display is `λd. Bal(C₁, …, C_N) Bal(d, …, d)`: the `N = W·S` cycles,
//! the columns in order, applied to each other in a balanced tree, and the
//! tree to a balanced tree of `G` copies of `d`, which make the diagram as
//! much wider than the grid as it is higher: `(W·D + δ) × (H·D + δ)`, the
//! grid at the left, two rows down, below the line of `d`'s binder. Every
//! application has `d` at its head, so the display is a normal form, for
//! beta and for eta, and a value that a reduction leaves alone.
//!
//! [`Bits`] is the native value and its [`Layout`] every measure;
//! [`Bits::term`] makes the term in a store, each rod a chain of binders
//! that every rod of the same index shares, and each repeated cycle and
//! subtree once, after counting it ([`Bits::term_nodes`]).
//! [`specification::term`] is the same term on trees, from the design's
//! definitions, for small displays.
//!
//! [grid]: super::grid#why-a-ribbon

//! # Text
//!
//! An [`InterleavedText`] writes text on the display as a text display
//! does ([`text`](super::text)), the same cells, font and leading, the same
//! page: `display_interleaved_append terminal page bytes` writes the bytes
//! after the pending ones, wraps, breaks lines and scrolls, and its pages
//! are those of [`PageState::appended`](super::text::PageState::appended).
//! The page's display is a state: the cells, each the list of its columns
//! of pixels, each its bits and its *feed*, the rods of its runs and then
//! neutral ones; and the display those columns show. A glyph changes the
//! bits of the columns it lights, at its row of text, and finds their runs
//! again, a few beta-steps a row; a scroll moves every column up by a row
//! of text and finds its runs again. Once the bytes are written, the
//! render hands every column's rods in turn to a *template*, the display
//! with a hole for every rod, and the last hole filled leaves the display
//! itself as a closure whose holes are bound to rods: a value, which the
//! page holds between appends, and whose normal form, read back, is the
//! display of the page's bits, the same term [`Bits::term`] makes. The
//! laws of the group state how what a glyph, a scroll and a render cost
//! grows, and [`TextCosts`] measures it on the page of the film, beside
//! the same appends on a text display, a page forced after each as a loop
//! forces it, and then the parts of an append taken from them. The render
//! is paid at every append, whatever it writes, and is most of what a
//! token costs on a page that does not scroll:
//!
#![doc = include_str!("costs.md")]
//!
//! After a change to the machine or a definition that moves the table,
//! regenerate it and say why it moved:
//!
//! ```sh
//! cargo run -p lambda-library --example cost_table display-text \
//!     > crates/library/src/components/display/interleaved/costs.md
//! ```
//!
//! # Drawing
//!
//! A canvas ([`InterleavedCanvas`], made by [`Layout::canvas`]) is a blank
//! display without a font or cells: its columns of pixels, each its bits
//! and its feed as a column of a page is, the tables the runs of a column
//! are found with, and the template. `display_interleaved_draw canvas
//! positions` lights the pixel at each position in turn, a pair of unary
//! numerals, its column and its row from the top left: it walks to the
//! column and down its bits, lights the bit and finds the column's runs
//! again; then it hands every column's rods to the template, which leaves
//! the display, the same term [`Bits::term`] makes of the pixels
//! [`Layout::drawn`] lights. A pixel lit twice stays lit, and a position
//! off the canvas lights nothing in the term and is refused natively
//! ([`OffTheCanvas`]).

mod average;
mod bits;
mod canvas;
mod checks;
mod costs;
mod laws;
mod layout;
mod page;
mod pieces;
mod sink;
pub mod specification;
mod term;
mod terminal;
#[cfg(test)]
mod tests;

use std::rc::Rc;

pub use self::average::{BlockSide, OFF_BRIGHTNESS, ON_BRIGHTNESS};
pub use self::bits::{Bits, BitsError, LitRun};
pub use self::canvas::{InterleavedCanvas, OffTheCanvas};
pub use self::costs::{AppendCost, TextCosts};
pub use self::layout::{
    Axis, CycleCount, Cycles, Intervals, Layout, LayoutError, NativeSide, Padding, RodHeight,
};
pub use self::page::{InterleavedPage, InterleavedPageState};
pub use self::sink::{InterleavedAppend, InterleavedSink};
pub use self::term::{Interleaved, Pair, Rod, cycle};
pub use self::terminal::{InterleavedTerminal, InterleavedText, InterleavedTextError};
use crate::component_group;
use crate::components::Naming;
use crate::reference::native::curried;
use crate::typed::{self, Byte, Force, Function, Function2, Function3, List, Unary};

component_group! {
    /// Text written and pixels drawn on an interleaved display.
    pub struct DisplayInterleaved {
        family: "display",
        group: "interleaved",
        names: Naming::Prefixed(&["display_interleaved"]),
        definitions: include_str!("definitions.lam"),
        laws: laws::laws,
    }

    /// `display_interleaved_empty terminal`: the page with nothing
    /// written.
    empty = "display_interleaved_empty": Function<InterleavedTerminal, InterleavedPage>
        => curried(|text: Rc<InterleavedText>| InterleavedPageState::empty(&text)),
        checked with checks::terminals;

    /// `display_interleaved_append terminal page bytes`: the page with the
    /// bytes written after the pending ones, and its display rendered.
    append = "display_interleaved_append":
        Function3<InterleavedTerminal, InterleavedPage, List<Byte>, InterleavedPage>
        => curried(|text: Rc<InterleavedText>, page: InterleavedPageState, bytes: Vec<u8>| {
            page.appended(&text, &bytes).ok()
        }),
        checked with checks::appends;

    /// `display_interleaved_force page next`: `next`, once the page is
    /// built. An appended page holds its state and its display as values.
    force = "display_interleaved_force": Force<InterleavedPage> => ();

    /// `display_interleaved_show terminal bytes`: the display of the bytes
    /// written on an empty page.
    show = "display_interleaved_show": Function2<InterleavedTerminal, List<Byte>, Interleaved>
        => curried(|text: Rc<InterleavedText>, bytes: Vec<u8>| {
            InterleavedPageState::empty(&text).appended(&text, &bytes).ok().map(|page| page.bits())
        }),
        checked with checks::shows;

    /// `display_interleaved_draw canvas positions`: the display of the
    /// canvas with the pixel at every position lit, each a column and a
    /// row counted from the top left.
    draw = "display_interleaved_draw":
        Function2<InterleavedCanvas, List<typed::Pair<Unary, Unary>>, Interleaved>
        => curried(|layout: Layout, positions: Vec<(u64, u64)>| layout.drawn(&positions).ok()),
        checked with checks::draws;
}
