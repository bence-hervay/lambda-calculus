//! An interleaved display: a picture of `W × H` pixels whose own diagram
//! is the grid, every pixel a square of the diagram, on or off by its
//! density.
//!
//! No term draws its pixels as separate marks in a grid (the [grid]
//! module says why), but a texture can change below a point without
//! changing its density. A *rod* `R(h, b) = λx₀ … x_{h−1}. x_b` is `h`
//! lines, one every two rows of the diagram, three columns wide, with a
//! wire down from its `b`th line. A *pair* of rods with one binder `b`, a
//! short one that ends at `e` and a long one that reaches below the
//! display, is denser between `b` and `e`, where both have lines and wires,
//! than above, where they have only lines, or below, where the short rod's
//! wire goes on without its lines: six pixels of a pair's eight columns in
//! two rows above and below, eight between. So a pair lights one run of
//! rows of its column, `P[a, z)`, and a neutral pair `U`, both rods to the
//! bottom with their wires only there, lights none.
//!
//! Each column of the picture is a *cycle* of `Q = ⌈H/2⌉` pairs, as many
//! as a column can have runs of lit pixels: one for each run, then neutral
//! ones. A logical pixel is `D = T·S` columns and rows, its column's cycle,
//! `T` columns, repeated `S` times ([`Cycles`]). Every pair of a lit pixel's
//! cycle but one is the same as in an unlit one, so its density is
//! `1/(8Q)` above the unlit `3/8`: the more rows, the fainter the
//! difference, which a film draws stretched ([`Layout::brightness`]).
//! Inside a pixel the texture repeats every `T` columns and two rows, so a
//! square of side `T` anywhere inside one has exactly its density.
//!
//! All the pairs, the columns in order, are applied to each other in a
//! balanced tree, and the tree to a balanced tree of identities. The long
//! rods hold the tree's links below the display, and the identities make
//! the diagram as much wider than the display as it is higher:
//! `(W·D + δ) × (H·D + δ)`, the display in its top left corner.
//!
//! # Two forms
//!
//! That term, the [`Form::Picture`], is the design as it was drawn: every
//! pair is a rod applied to a rod, a redex, so it is a picture and not a
//! value, and a reduction that reaches it takes it apart. The
//! [`Form::Value`] is a normal form with the same rods in the same places:
//! `λd. …`, each pair the long rod and the short one given to `d`,
//! `d R(L, b) R(e, b)`, so that the short rod's wire still goes on below it
//! as the argument's, and the tree applied to a tree of `d`s. The wire of
//! each pair's `d` runs beside its rods from the top to below the display:
//! a pair is twelve columns, and the densities are `1/3` off and
//! `1/(12Q)` more on. The line of `d`'s binder takes the top two rows, so
//! the display begins two rows down.
//!
//! [`Bits`] is the native value and its [`Layout`] every measure;
//! [`Bits::term`] makes the term in a store, each rod a chain of binders
//! that every rod of the same index shares and each repeated pair and
//! subtree once, after counting it ([`Bits::term_nodes`]).
//! [`specification::term`] is the same term on trees, from the design's
//! definitions, for small displays.
//!
//! [grid]: super::grid#why-a-ribbon

mod bits;
mod layout;
pub mod specification;
mod term;
#[cfg(test)]
mod tests;

pub use self::bits::{Bits, BitsError, LitRun};
pub use self::layout::{
    Axis, Cycles, Form, Intervals, Layout, LayoutError, NativeSide, Padding, PairCount, RodHeight,
};
pub use self::term::{Interleaved, Pair, Rod, cycle};
