//! From a term to the lines of its diagram.
//!
//! The rules of the picture are stated at the [top of the crate](crate).
//! This module turns them into segments, in two passes:
//!
//! 1. **Measuring.** For every *distinct* subterm, the facts that do not
//!    depend on where it is drawn: how many variables it has, how far down
//!    it reaches, how many segments it consists of, where its stems are.
//!    One step per node of the term as a graph, each of them a few
//!    additions; the facts are kept in a
//!    [`TermTable`](lambda_term::TermTable), so no step hashes anything or
//!    depends on the size of the store. The facts of the root are the
//!    [`Extent`] of the whole diagram, which is checked against whatever
//!    limit applies before anything else happens.
//! 2. **Placing.** A walk over the term as a tree, from the root down, that
//!    hands one segment after another to a
//!    [`SegmentConsumer`](crate::SegmentConsumer). Every node visited costs
//!    a fixed amount of work and there are at most as many visits as
//!    segments, plus one. Collecting the segments gives a
//!    [`Diagram`]; drawing them gives a
//!    [`Bitmap`] without the list ever existing.
//!
//! Neither pass recurses on the host stack. A [`Layouter`] keeps the facts
//! of the first pass from one term to the next; its [`LayoutMetrics`] count
//! the steps of both, and the tests of the crate hold the claims above
//! against those counts.

mod band;
mod error;
pub(crate) mod exclusive;
mod extent;
mod footprint;
mod layouter;
mod limit;
mod metrics;
mod options;
mod placement;
#[cfg(test)]
mod tests;

use lambda_term::{TermId, TermStore};

pub use self::error::LayoutError;
pub use self::extent::{Extent, PictureTooLarge};
pub use self::layouter::Layouter;
pub use self::limit::SegmentLimit;
pub use self::metrics::LayoutMetrics;
pub use self::options::{DrawOptions, LayoutOptions};
use crate::bitmap::Bitmap;
use crate::diagram::Diagram;
use crate::error::Error;

/// Lays out the diagram of `term` in the standard style, within the
/// [default limit](SegmentLimit::DEFAULT).
///
/// The segments are listed in the order a reader meets the nodes of the
/// term; see [`SegmentConsumer`](crate::SegmentConsumer). To lay out many
/// terms of one store, keep a [`Layouter`].
///
/// # Errors
///
/// Fails, without building anything, if the diagram would consist of more
/// segments than the limit allows or its picture would be larger than a
/// picture can be.
pub fn layout(store: &TermStore, term: TermId) -> Result<Diagram, LayoutError> {
    layout_with(store, term, LayoutOptions::default())
}

/// Lays out the diagram of `term` as `options` say.
///
/// # Errors
///
/// As for [`layout()`], with the limit of `options`; and if that limit
/// admits a diagram there is no memory for.
pub fn layout_with(
    store: &TermStore,
    term: TermId,
    options: LayoutOptions,
) -> Result<Diagram, LayoutError> {
    Layouter::new(options.style).layout(store, term, options.limit)
}

/// Draws the diagram of `term` in the standard style, within the
/// [default limit](crate::PixelLimit::DEFAULT).
///
/// This is the short way from a term to its pixels: the bitmap is the one
/// [`layout()`] followed by [`Diagram::bitmap`] gives, but the segments are
/// drawn as they are placed and never stored, so a diagram of any number of
/// segments can be drawn as long as its picture is within the limit.
///
/// # Errors
///
/// Fails, without building anything, if the picture would hold more pixels
/// than the limit allows or would be larger than a picture can be.
pub fn draw(store: &TermStore, term: TermId) -> Result<Bitmap, Error> {
    draw_with(store, term, DrawOptions::default())
}

/// Draws the diagram of `term` as `options` say.
///
/// # Errors
///
/// As for [`draw()`], with the limit of `options`; and if that limit admits
/// a bitmap there is no memory for.
pub fn draw_with(store: &TermStore, term: TermId, options: DrawOptions) -> Result<Bitmap, Error> {
    Layouter::new(options.style).draw(store, term, options.limit)
}
