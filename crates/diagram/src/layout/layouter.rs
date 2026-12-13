//! The worker that lays terms out.

use std::ops::ControlFlow;

use lambda_term::{Depth, TermId, TermStore};

use super::error::LayoutError;
use super::extent::Extent;
use super::footprint::Footprints;
use super::limit::SegmentLimit;
use super::metrics::LayoutMetrics;
use super::placement::{Pending, Placed, place};
use crate::bitmap::{Bitmap, Painter, PixelLimit};
use crate::diagram::{Diagram, Segment, SegmentConsumer, Style};
use crate::error::Error;
use crate::frame::{FrameMemory, Sums, Walker};
use crate::geometry::{Dimensions, Position};

/// Lays out diagrams in one [`Style`], remembering what it has learnt about
/// the terms it has met.
///
/// The one-shot functions [`layout`](crate::layout()) and
/// [`draw`](crate::draw()) make a worker, use it once and drop it. Keep a
/// worker instead when one store yields many diagrams, such as the frames
/// of a reduction: what the worker remembers is one small record for every
/// distinct subterm it has measured, so the next term costs only its *new*
/// subterms, and the term that follows a reduction step shares almost
/// everything with the one before.
///
/// A worker can be handed terms of any store in any order. It notices, once
/// per call, when the store is not the one its memory is about (another
/// store, or a clone that has gone its own way), and starts again from
/// nothing; see [`TermStore::identity`].
///
/// Besides the lines ([`layout`](Self::layout)) and the pixels
/// ([`draw`](Self::draw)) of a term, a worker makes its
/// [`picture`](Self::picture) in a format chosen while the program runs,
/// and shows one term after another on a [`canvas`](Self::canvas) of one
/// size, so that the frames of a reduction line up.
///
/// ```
/// use lambda_diagram::{Layouter, PixelLimit, Style};
/// use lambda_term::{Index, TermStore};
///
/// let mut store = TermStore::new();
/// let x = store.var(Index::ZERO);
/// let identity = store.abs(x);
/// let twice = store.app(identity, identity);
///
/// let mut layouter = Layouter::new(Style::Standard);
/// let first = layouter.draw(&store, identity, PixelLimit::DEFAULT)?;
/// assert_eq!(first.to_string(), "###\n.#.\n.#.\n");
/// assert_eq!(layouter.metrics().subterms_measured, 2);
///
/// // `identity` and `x` are known by now: one subterm is new.
/// let second = layouter.draw(&store, twice, PixelLimit::DEFAULT)?;
/// assert_eq!(second.to_string(), "###.###\n.#...#.\n.#####.\n.#.....\n.#.....\n");
/// assert_eq!(layouter.metrics().subterms_measured, 3);
/// # Ok::<(), lambda_diagram::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct Layouter {
    style: Style,
    /// The footprint of every subterm measured so far.
    footprints: Footprints,
    /// The stack of placement, kept for its capacity.
    pending: Vec<Pending>,
    /// The counts of the last frame drawn, kept for their capacity.
    pub(crate) sums: Sums,
    /// What drawing into frames knows of the subterms met.
    pub(crate) walker: Walker,
    metrics: LayoutMetrics,
}

/// A term that has been measured and found to have a picture.
#[derive(Clone, Copy)]
struct Measured {
    term: TermId,
    free_depth: Depth,
    extent: Extent,
    dimensions: Dimensions,
}

impl Layouter {
    /// A worker that lays out in `style` and has met no term yet.
    #[must_use]
    pub const fn new(style: Style) -> Self {
        Self {
            style,
            footprints: Footprints::new(),
            pending: Vec::new(),
            sums: Sums::new(),
            walker: Walker::new(style),
            metrics: LayoutMetrics {
                subterms_measured: 0,
                nodes_placed: 0,
                segments_emitted: 0,
                bitmap_bytes_written: 0,
                frame_steps: 0,
            },
        }
    }

    /// The style the worker lays out in.
    #[must_use]
    pub const fn style(&self) -> Style {
        self.style
    }

    /// What the worker has done since it was made.
    #[must_use]
    pub const fn metrics(&self) -> LayoutMetrics {
        self.metrics
    }

    /// Adds `steps` of drawing into frames to the metrics.
    pub(crate) const fn count_frame_steps(&mut self, steps: u64) {
        self.metrics.frame_steps += steps;
    }

    /// Adds `subterms` measured for drawing into frames to the metrics.
    pub(crate) const fn count_subterms_measured(&mut self, subterms: u64) {
        self.metrics.subterms_measured += subterms;
    }

    /// What the worker keeps to draw into frames, besides the record of
    /// [`remembered_subterms`](Self::remembered_subterms): a summary of
    /// every distinct subterm drawn into a frame, and the profiles of the
    /// subterms that needed one. See [`frame`](mod@crate::frame).
    #[must_use]
    pub fn frame_memory(&self) -> FrameMemory {
        self.walker.memory()
    }

    /// The number of subterms the worker remembers. Its memory is 24 bytes
    /// for each of them, and nothing that grows with the store; see
    /// [`clear`](Self::clear) for the particulars.
    #[must_use]
    pub fn remembered_subterms(&self) -> usize {
        self.footprints.len()
    }

    /// Forgets every subterm the worker remembers, and keeps the memory
    /// they took for the subterms to come.
    ///
    /// Nothing a worker remembers goes stale, so clearing is never needed
    /// for a picture to be right. It is the way to bound the worker's
    /// memory, which otherwise only grows: every distinct subterm it has
    /// measured stays remembered, whether or not a later term contains it.
    /// The price is that the next term is measured from nothing, one step
    /// for each of its distinct subterms. The counts of
    /// [`metrics`](Self::metrics) are not reset; they go on from where
    /// they were. To give the memory back instead of keeping it, drop the
    /// worker and make a new one.
    ///
    /// # What a remembered subterm costs
    ///
    /// **24 bytes**: 20 for its footprint and 4 for its cell in the index
    /// that finds the footprint by the handle of the term. A million
    /// remembered subterms are 24 MB.
    ///
    /// Three things can add to that:
    ///
    /// * The cells of the index come in blocks of 256, 1 KiB each, and
    ///   subterms with neighbouring handles share a block. A store hands
    ///   out handles in order, so the subterms of a term are neighbours as
    ///   a rule; a subterm with no remembered subterm within 256 handles
    ///   has a block to itself, and at worst three.
    /// * A subterm whose picture has 2³² − 1 or more segments or variables,
    ///   which only heavy sharing produces, costs 28 bytes more for counts
    ///   of 64 bits.
    /// * The tables grow by doubling, so up to twice the memory in use can
    ///   be held.
    ///
    /// A worker that has drawn into a [frame](mod@crate::frame) also keeps
    /// a summary of every distinct subterm it has drawn there, 40 bytes and
    /// a cell of an index of its own, with its free variables by index; the
    /// profiles of the subterms that needed one, eight bytes a row; and the
    /// counts of the largest frame it has drawn, sixteen bytes for every
    /// pixel, for the frames to come. [`frame_memory`](Self::frame_memory)
    /// says how much. Clearing forgets the summaries and profiles and keeps
    /// the memory of all three.
    ///
    /// ```
    /// use lambda_diagram::{Layouter, Style};
    /// use lambda_term::{Index, TermStore};
    ///
    /// let mut store = TermStore::new();
    /// let x = store.var(Index::ZERO);
    /// let identity = store.abs(x);
    ///
    /// let mut layouter = Layouter::new(Style::Standard);
    /// let extent = layouter.extent(&store, identity);
    /// assert_eq!(layouter.remembered_subterms(), 2);
    ///
    /// layouter.clear();
    /// assert_eq!(layouter.remembered_subterms(), 0);
    /// // The same answer, measured again.
    /// assert_eq!(layouter.extent(&store, identity), extent);
    /// assert_eq!(layouter.metrics().subterms_measured, 4);
    /// ```
    pub fn clear(&mut self) {
        self.footprints.clear();
        self.walker.clear();
    }

    /// How large the diagram of `term` is, without laying it out.
    ///
    /// The cost is one step for every distinct subterm of `term` the worker
    /// has not met before, and nothing more: no step for a term it knows.
    /// It does not depend on the size of the diagram, which may be far too
    /// large to build.
    pub fn extent(&mut self, store: &TermStore, term: TermId) -> Extent {
        let size =
            self.footprints.measure(store, term, self.style, &mut self.metrics.subterms_measured);
        Extent::of(size, store.free_depth(term), self.style)
    }

    /// How large the picture of `term` is, without drawing it: the
    /// [`extent`](Self::extent) as the size of a picture, at the same cost.
    ///
    /// The canvas for the diagrams of several terms is the one that
    /// [encloses](Dimensions::enclosing) the dimensions of each.
    ///
    /// # Errors
    ///
    /// Fails if the picture would be larger than a picture can be.
    pub fn dimensions(
        &mut self,
        store: &TermStore,
        term: TermId,
    ) -> Result<Dimensions, LayoutError> {
        let extent = self.extent(store, term);
        Ok(self.measured(store, term, extent)?.dimensions)
    }

    /// Lays out the diagram of `term`.
    ///
    /// The segments are listed in the order described for
    /// [`SegmentConsumer`].
    ///
    /// # Errors
    ///
    /// Fails, before building anything, if the diagram would consist of
    /// more segments than `limit` allows, if its picture would be larger
    /// than a picture can be, or if there is no memory for its segments.
    pub fn layout(
        &mut self,
        store: &TermStore,
        term: TermId,
        limit: SegmentLimit,
    ) -> Result<Diagram, LayoutError> {
        let extent = self.extent(store, term);
        if extent.segments > limit.get() {
            return Err(LayoutError::TooManySegments { term, extent, limit });
        }
        let measured = self.measured(store, term, extent)?;
        let mut segments =
            reserved(extent.segments).ok_or(LayoutError::OutOfMemory { term, extent })?;
        let ControlFlow::Continue(()) = self.place_measured(store, measured, &mut segments);
        debug_assert_eq!(
            segments.len() as u64,
            extent.segments,
            "the footprint predicts the segment count"
        );
        Ok(Diagram::new(self.style, measured.free_depth, measured.dimensions, segments))
    }

    /// Hands the segments of the diagram of `term` to `consumer`, one after
    /// another, without keeping them.
    ///
    /// Returns [`ControlFlow::Continue`] when the consumer has received
    /// every segment and [`ControlFlow::Break`] with the consumer's reason
    /// when it stopped placement early. See [`SegmentConsumer`] for the
    /// order in which segments arrive.
    ///
    /// No limit applies here, because nothing is built: a consumer that
    /// wants a bound either stops, or asks for the
    /// [`extent`](Self::extent) first.
    ///
    /// # Errors
    ///
    /// Fails, before the consumer has received anything, if the picture
    /// would be larger than a picture can be.
    pub fn place<C: SegmentConsumer>(
        &mut self,
        store: &TermStore,
        term: TermId,
        consumer: &mut C,
    ) -> Result<ControlFlow<C::Stop>, LayoutError> {
        let extent = self.extent(store, term);
        let measured = self.measured(store, term, extent)?;
        Ok(self.place_measured(store, measured, consumer))
    }

    /// Draws the diagram of `term` straight into a new bitmap of exactly
    /// its size, without building the list of its segments.
    ///
    /// The result is the bitmap [`Diagram::bitmap`] gives. Only the size of
    /// the picture is bounded here: a diagram never has more segments than
    /// its picture has pixels, because every segment covers at least two
    /// pixels that no other segment of its direction covers.
    ///
    /// # Errors
    ///
    /// Fails, before allocating anything, if the picture would be larger
    /// than a picture can be or would hold more pixels than `limit` allows,
    /// and fails if there is no memory for it.
    pub fn draw(
        &mut self,
        store: &TermStore,
        term: TermId,
        limit: PixelLimit,
    ) -> Result<Bitmap, Error> {
        let extent = self.extent(store, term);
        let measured = self.measured(store, term, extent)?;
        let mut bitmap = Bitmap::new(measured.dimensions, limit)?;
        self.paint(store, measured, &mut bitmap, Position::ORIGIN);
        Ok(bitmap)
    }

    /// Draws the diagram of `term` into `canvas`, with the top left corner
    /// of the picture at `origin`.
    ///
    /// Pixels the diagram does not cover are left as they are, so several
    /// diagrams can share a canvas, and a canvas of fixed size can show one
    /// frame of a reduction after another once it has been
    /// [cleared](Bitmap::clear). The cost is that of the diagram alone,
    /// whatever the size of the canvas.
    ///
    /// # Errors
    ///
    /// Fails, before a pixel changes, if the picture would be larger than a
    /// picture can be or does not lie wholly inside `canvas`.
    pub fn draw_onto(
        &mut self,
        store: &TermStore,
        term: TermId,
        canvas: &mut Bitmap,
        origin: Position,
    ) -> Result<(), Error> {
        let extent = self.extent(store, term);
        let measured = self.measured(store, term, extent)?;
        canvas.check_fits(measured.dimensions, origin)?;
        self.paint(store, measured, canvas, origin);
        Ok(())
    }

    /// Checks that a measured term has a picture.
    fn measured(
        &self,
        store: &TermStore,
        term: TermId,
        extent: Extent,
    ) -> Result<Measured, LayoutError> {
        let style = self.style;
        let dimensions =
            extent.dimensions_in(style).ok_or(LayoutError::TooLarge { term, extent, style })?;
        Ok(Measured { term, free_depth: store.free_depth(term), extent, dimensions })
    }

    fn place_measured<C: SegmentConsumer>(
        &mut self,
        store: &TermStore,
        measured: Measured,
        consumer: &mut C,
    ) -> ControlFlow<C::Stop> {
        let mut placed = Placed::default();
        let flow = place(
            store,
            self.style,
            &self.footprints,
            measured.term,
            measured.free_depth,
            measured.dimensions.width,
            &mut self.pending,
            &mut placed,
            consumer,
        );
        self.metrics.nodes_placed += placed.nodes;
        self.metrics.segments_emitted += placed.segments;
        debug_assert!(
            flow.is_break() || placed.segments == measured.extent.segments,
            "the footprint predicts the segment count"
        );
        flow
    }

    /// Draws a measured term that is known to fit `canvas` at `origin`.
    fn paint(&mut self, store: &TermStore, measured: Measured, canvas: &mut Bitmap, at: Position) {
        let mut painter = Painter::new(canvas, at);
        let ControlFlow::Continue(()) = self.place_measured(store, measured, &mut painter);
        self.metrics.bitmap_bytes_written += painter.bytes_written();
    }
}

/// An empty list with room for `count` segments, or `None` if there is no
/// memory for that many.
fn reserved(count: u64) -> Option<Vec<Segment>> {
    let mut segments = Vec::new();
    segments.try_reserve_exact(usize::try_from(count).ok()?).ok()?;
    Some(segments)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_list_that_cannot_be_allocated_is_reported_not_attempted() {
        assert_eq!(reserved(0).map(|segments| segments.len()), Some(0));
        assert!(reserved(1_000).is_some_and(|segments| segments.capacity() >= 1_000));
        // More bytes than an allocation can have, whatever the machine.
        assert!(reserved(u64::MAX / 16).is_none());
        assert!(reserved(u64::MAX).is_none());
    }
}
