//! From a term to the lines of its diagram.
//!
//! # The picture
//!
//! Horizontally, every variable occurrence owns three pixel columns, with
//! its vertical line in the middle one, and neighbouring occurrences are one
//! blank column apart. A term with `v` occurrences is therefore `4v − 1`
//! pixels wide, and whatever stands to its right begins `4v` pixels further
//! on.
//!
//! Vertically, the picture is divided into *levels*. The level of a subterm
//! is the number of abstractions around it. Level `y` owns two pixel rows, an
//! upper one, `2y − 1`, and a lower one, `2y`; level 0 has only its lower
//! row. The *height* of a term is the number of levels below its own that
//! its picture reaches: 0 for a variable, one more than its body for an
//! abstraction, one more than the taller of its two parts for an
//! application.
//!
//! In the [standard style](Style::Standard), a term whose left edge is
//! column `x` and whose level is `y` is drawn like this:
//!
//! * A variable with de Bruijn index `n` is a [stem](crate::Role::VariableStem) in
//!   column `x + 1`, from the upper row of level `y − n`, which lies
//!   directly below the line of its binder, down to the lower row of level
//!   `y`.
//! * An abstraction is a [line](crate::Role::AbstractionLine) on the lower row of
//!   level `y` across the whole width of its body, which is drawn at the
//!   same `x` on level `y + 1`.
//! * An application draws its function at `x` and its argument to the right
//!   of it, both on level `y`. Each of the two ends in a stem in the column
//!   of its leftmost variable. Let `m` be the lowest level either of them
//!   reaches. The [link](crate::Role::ApplicationLink) joins the two stems on the
//!   lower row of level `m`. The argument's stem is
//!   [lengthened](crate::Role::ArgumentStemExtension) down to the link if it does
//!   not reach it, and the function's stem is
//!   [lengthened](crate::Role::FunctionStemExtension) through the link to the
//!   lower row of level `m + 1`, where it becomes the stem of the
//!   application.
//!
//! The picture of a closed term of height `h` is `2h + 1` pixels high. The
//! identity `λx. x` and `K = λx y. x` come out as
//!
//! ```text
//! ###      ###
//! .#.      .#.
//! .#.      ###
//!          .#.
//!          .#.
//! ```
//!
//! The [alternative style](Style::Alternative) differs in two ways. A
//! variable stops one level higher, on the line of the innermost abstraction
//! around it, and nothing is drawn below a link: both stems of an
//! application are lengthened exactly down to it. And an application links
//! the nearest stems instead of the leftmost: the stem an application offers
//! to a link on its right is the one its own link *ends* in, and the stem it
//! offers to a link on its left is the one its own link *starts* from. (A
//! variable offers its only stem to both, an abstraction the stems of its
//! body.) The picture is two rows shorter, `2h − 1` pixels.
//!
//! # Open terms
//!
//! A free variable is treated as bound by an abstraction above the picture
//! whose line is not drawn. A term that needs `k` such abstractions to be
//! closed starts on level `k`, so its picture is exactly the picture of its
//! closure `λ … λ. t` without the `k` outer lines: free variables stick out
//! at the top, the further the more distant their invisible binder, and the
//! height is `2(k + h) + 1` pixels (`2(k + h) − 1` in the alternative
//! style). Row 0, where the outermost invisible line would be, stays blank.
//!
//! # Cost
//!
//! Layout runs in two passes. The first computes, for every *distinct*
//! subterm, the facts that do not depend on where it is drawn; it is linear
//! in the term as a graph and yields the size of the whole diagram. That
//! size is checked against the [`Limits`] before the second pass, which
//! walks the term as a tree and emits one segment after another. Neither
//! pass recurses on the host stack.

mod error;
mod metrics;
mod place;
mod style;

use lambda_term::{Depth, TermId, TermStore};

pub use self::error::LayoutError;
use self::metrics::{MetricsMemo, measure};
pub use self::style::Style;
use crate::diagram::Diagram;
use crate::geometry::{Dimensions, Height, Width};
use crate::limits::Limits;

/// How a term is laid out.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Options {
    /// The style of the picture.
    pub style: Style,
    /// The largest diagram that will be built.
    pub limits: Limits,
}

/// Lays out the diagram of `term`.
///
/// The segments are listed in the order a reader meets the nodes of the
/// term: a node before its subterms, a function before its argument. An
/// application lists the extension of its function's stem, then that of its
/// argument's stem if there is one, then its link.
///
/// # Errors
///
/// Fails, without building anything, if the diagram would consist of more
/// segments than `options.limits` allows or would not fit the coordinate
/// range. [`Limits::maximum_pixels`] plays no part here; it bounds
/// [`Diagram::bitmap`].
pub fn layout(store: &TermStore, term: TermId, options: &Options) -> Result<Diagram, LayoutError> {
    let Options { style, limits } = *options;
    let mut memo = MetricsMemo::default();
    let metrics = measure(store, term, style, &mut memo);
    let free_depth = store.free_depth(term);

    // The second condition can only fail where a `usize` is narrower than
    // the limit that was asked for.
    if metrics.segments > limits.maximum_segments || usize::try_from(metrics.segments).is_err() {
        return Err(LayoutError::TooManySegments {
            term,
            segments: metrics.segments,
            limit: limits.maximum_segments,
        });
    }

    // Every variable has an abstraction above it, drawn or not, so there is
    // at least one level and the subtraction below cannot underflow.
    let levels = u64::from(free_depth.get()) + u64::from(metrics.height);
    let width = metrics.width();
    let height = match style {
        Style::Standard => 2 * levels + 1,
        Style::Alternative => 2 * levels - 1,
    };
    let levels_fit = levels <= u64::from(Depth::MAX.get());
    let (Ok(columns), Ok(rows), true) = (u32::try_from(width), u32::try_from(height), levels_fit)
    else {
        return Err(LayoutError::TooLarge { term, width, height });
    };

    let segments = place::place(store, term, free_depth, style, &memo, metrics);
    let dimensions = Dimensions::new(Width::new(columns), Height::new(rows));
    Ok(Diagram::new(style, free_depth, dimensions, segments))
}

#[cfg(test)]
mod tests;
