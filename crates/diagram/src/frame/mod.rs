//! Diagrams drawn at a reduced scale, into a frame of a chosen size.
//!
//! The picture of a large term is far too large to look at: a million
//! variable occurrences are four million pixels across. A frame shows it
//! at the size asked for, every output pixel a grey that says how much of
//! the part of the picture it stands for is lit.
//!
//! # What a frame is
//!
//! A [`Frame`] gives every output pixel a box of the picture: at a scale
//! of `p/q` output pixels per pixel of the picture, an output pixel is
//! `q/p` pixels of the picture a side, which need not be whole, and each
//! axis has a scale of its own. The **coverage** of an output pixel is the
//! part of its box that lit pixels of the picture cover, counted exactly:
//! in cells of `1/p` of a pixel of the picture, so that the edges of both
//! kinds of pixel lie on cell edges, the coverage is the number of cells
//! of the box inside lit pixels, out of the `q × q` cells of the box (`q`
//! across times `q` down, each axis with its own `q`). It is the box filter
//! of the exact bitmap, with no floating point anywhere. The grey of the
//! pixel is the coverage rounded to one of 256 levels as the [`Rounding`]
//! says; by default a box with anything lit in it is never background.
//!
//! [`specification::coverages`] computes this from the full bitmap, for
//! small terms. The renderer computes the same by walking the term as a
//! graph, and the tests hold the two equal pixel for pixel, and the walk
//! equal to a renderer that takes every segment, on terms with sharing
//! too large for a bitmap.
//!
//! # Which frame
//!
//! A [`Framing`] says what is wanted: the picture fitted into a frame of a
//! given size with its proportions kept, stretched to fill it, drawn at
//! a given [`ScaleRatio`](crate::ScaleRatio), or cut into [`Bands`] that
//! are stacked like the lines of a text and fill the frame with the
//! proportions kept, which suits the diagrams of large computations: they
//! are far wider than high. A picture smaller than its frame is enlarged
//! by a whole factor and centred. To show the frames of
//! a reduction at one scale, the framing is applied once to the size that
//! encloses every picture, and each term is drawn into the same frame.
//!
//! # Cost
//!
//! The renderer walks the term from the root down, as a graph, only as
//! far as the frame needs: a subterm that lies in one column of output
//! pixels adds its lit pixels, counted once per distinct subterm, all at
//! once if it lies in one output pixel and row by row from a profile if
//! it is shared and reaches over several. Every other subterm adds its
//! own lines, links and stems, each of which covers a rectangle of output
//! pixels and adds to it at most nine rectangles of one value in a table
//! of differences, which a pass at the end adds up; a stem that crosses
//! lines owns only the odd rows between them, whose cells in an output
//! row are the same for every stem, and that stretch goes into a second
//! table that is multiplied by them at the end. A line a thousand output
//! pixels long or a stem a million rows high costs a few steps.
//!
//! So the time is a few steps for every subterm the walk visits, which
//! are those that reach over a boundary between two output columns and
//! the parts of the graph referred to once, plus a step for every
//! distinct subterm the worker has not met before and one pass over the
//! frame; a term whose tree doubles while its graph grows by one node
//! costs a few steps more for each column of the frame. The memory is the
//! frame (two tables of eight bytes a pixel, kept by the [`Layouter`] from
//! one frame to the next, and one byte a pixel for the greys) and what the
//! worker keeps of the subterms it has met
//! ([`Layouter::frame_memory`]). Neither the full bitmap nor the segments
//! are ever built.
//!
//! # Limits
//!
//! The size of the picture is worked out on the term as a graph, in 64
//! bits, before anything is drawn: a picture need not be one that could be
//! built, and may be billions of pixels across. The frame is checked against a
//! [`PixelLimit`](crate::PixelLimit), and a scale whose numbers are so
//! large that positions do not fit 64 bits is refused too; see
//! [`FrameError`].

mod accumulate;
mod anchor;
mod aspect;
mod bands;
mod compose;
mod coverage;
mod divisor;
mod error;
mod framing;
mod options;
mod placement;
mod rounding;
pub mod specification;
#[cfg(test)]
mod tests;
mod walk;
mod worker;

use lambda_term::{TermId, TermStore};

pub(crate) use self::accumulate::Sums;
pub use self::anchor::Anchor;
pub(crate) use self::anchor::Edge;
pub use self::aspect::{Aspect, InvalidAspect};
pub use self::bands::Bands;
pub use self::compose::{ComposeOptions, Inset};
pub use self::coverage::{Coverage, Coverages, MarkedCoverages};
pub use self::error::FrameError;
pub use self::framing::{Frame, Framing, Lead, Skip};
pub use self::options::FrameOptions;
pub use self::placement::{LocateOptions, Placement, Rectangle};
pub use self::rounding::Rounding;
pub use self::walk::FrameMemory;
pub(crate) use self::walk::Walker;
use crate::error::Error;
use crate::greymap::Greymap;
use crate::layout::Layouter;

/// Draws `term` in the standard style into the frame `framing` asks for,
/// with the default rounding and within the default limit. To draw many
/// terms of one store, keep a [`Layouter`].
///
/// ```
/// use lambda_diagram::{Dimensions, Framing, Height, Width, frame};
/// use lambda_term::{Index, TermStore};
///
/// let mut store = TermStore::new();
/// let x = store.var(Index::ZERO);
/// let identity = store.abs(x);
/// let small = frame(&store, identity, Framing::fit(Dimensions::new(Width::new(1), Height::new(1))))?;
/// // Five of the nine pixels are lit.
/// assert_eq!(small.as_bytes(), [142]);
/// # Ok::<(), lambda_diagram::Error>(())
/// ```
///
/// # Errors
///
/// Fails, before anything is drawn, if the picture would be larger than a
/// picture can be, or the frame larger than the default limit allows.
pub fn frame(store: &TermStore, term: TermId, framing: Framing) -> Result<Greymap, Error> {
    frame_with(store, term, FrameOptions::new(framing))
}

/// Draws `term` into a frame as `options` say.
///
/// # Errors
///
/// Fails, before anything is drawn, if the picture would be larger than a
/// picture can be, or the frame larger than the limit of `options`
/// allows, or than positions can be counted in; and fails if there is no
/// memory for it.
pub fn frame_with(
    store: &TermStore,
    term: TermId,
    options: FrameOptions,
) -> Result<Greymap, Error> {
    let mut layouter = Layouter::new(options.style);
    let frame = layouter.frame_for(store, term, options.framing)?;
    layouter.draw_frame(store, term, frame, options.rounding, options.limit)
}
