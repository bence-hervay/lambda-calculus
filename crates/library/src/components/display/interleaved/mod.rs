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

mod average;
mod bits;
mod layout;
pub mod specification;
mod term;
#[cfg(test)]
mod tests;

pub use self::average::{BlockSide, OFF_BRIGHTNESS, ON_BRIGHTNESS};
pub use self::bits::{Bits, BitsError, LitRun};
pub use self::layout::{
    Axis, CycleCount, Cycles, Intervals, Layout, LayoutError, NativeSide, Padding, RodHeight,
};
pub use self::term::{Interleaved, Pair, Rod, cycle};
