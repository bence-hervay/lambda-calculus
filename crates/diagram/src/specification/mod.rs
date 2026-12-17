//! Lambda diagrams by the rules Tromp published, written for obviousness.
//!
//! This module draws a term by the rules that John Tromp gives in words and
//! pictures on [his page](https://tromp.github.io/cl/diagrams.html), as the
//! [top of this crate](crate) spells them out, and it is the definition the
//! crate's fast [layout](crate::layout()) is tested against. Nothing in it is
//! tuned: it recurses over a [`TermTree`], keeps every line of the picture in
//! a list and every cell in a vector, and is meant for small terms only.
//!
//! It works in two steps. First the geometry of the picture is worked out
//! from the term alone:
//!
//! * the columns come from the variable occurrences: occurrence `i`, counted
//!   from the left, owns the columns `4i` to `4i + 2` and draws its vertical
//!   line in the middle one, so a subterm spans the columns of its own
//!   occurrences;
//! * the rows come from binder depth: a subterm under `y` binders starts in
//!   band `y`, and an abstraction there draws its line in that band, across
//!   the columns of its body;
//! * a variable is a vertical line from just below the line of its binder
//!   down to its own band (in the alternative style, down to the line of the
//!   innermost abstraction around it);
//! * an application links a stem of its function to a stem of its argument,
//!   in the lowest band either of them reaches, and lengthens both stems to
//!   the link (the function's one band further, in the standard style).
//!
//! Then the grid is painted from that geometry, one cell for each band and
//! column, in the notation of Tromp's program: a cell is a bar where a
//! vertical line passes, an underscore where only a horizontal one does,
//! and blank where nothing does. So a vertical line shows as a bar where it
//! crosses a horizontal one, whatever order the lines were found in.
//!
//! The definition answers to three oracles:
//!
//! * the pictures published on Tromp's page, kept pixel for pixel in
//!   `tests/published.rs`;
//! * the crate's fast layout, which must draw the same picture on the
//!   hand-drawn examples of `tests/golden.rs` and, in
//!   `tests/differential.rs`, on every tiny term and on many random ones,
//!   open and closed, in both styles;
//! * the output of Tromp's own program, which `scripts/cross-check-tromp.py`
//!   runs as a separate process, outside the test suite, and compares with
//!   the pictures of the `lambda` command.
//!
//! ```
//! use lambda_diagram::Style;
//! use lambda_diagram::specification;
//! use lambda_term::TermTree;
//!
//! // K = λx y. x: the stem of `x` crosses the line of `y`.
//! let k = TermTree::abs(TermTree::abs(TermTree::var(1)));
//! assert_eq!(specification::draw(&k, Style::Standard).to_text(), "___\n_|_\n | \n");
//! ```

mod geometry;
mod grid;
#[cfg(test)]
mod tests;

use lambda_term::TermTree;

use crate::diagram::Style;
use geometry::Geometry;
pub use grid::{Cell, CharacterGrid};

/// Draws the diagram of `tree` in `style`.
///
/// The term may be open: one that needs `k` enclosing abstractions to be
/// closed is drawn as the picture of its closure without the lines of those
/// `k` abstractions. The whole picture is built in memory by recursion over
/// the tree, so this is for small terms only.
#[must_use]
pub fn draw(tree: &TermTree, style: Style) -> CharacterGrid {
    CharacterGrid::painted(&Geometry::of(tree, style))
}
