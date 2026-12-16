//! Frames of many terms: what a layouter adds to draw at a reduced scale.

use lambda_term::{TermId, TermStore};

use super::accumulate::{Accumulator, Sums, add_up};
use super::coverage::{Coverages, MarkedCoverages, grey_of};
use super::error::{FrameError, is_countable};
use super::framing::{Frame, Framing};
use super::placement::{LocateOptions, Placement};
use super::rounding::Rounding;
use super::walk::MOST_MARKS;
use crate::bitmap::PixelLimit;
use crate::error::Error;
use crate::geometry::PictureSize;
use crate::greymap::Greymap;
use crate::layout::Layouter;

impl Layouter {
    /// The frame `framing` asks for, for the picture of `term`: its size
    /// measured on the term as a graph, without laying anything out.
    ///
    /// For the frames of a reduction at one fixed scale, give
    /// [`Framing::frame`] the size that
    /// [encloses](crate::Dimensions::enclosing) every picture instead, and
    /// draw each term into the frame it returns.
    ///
    /// # Errors
    ///
    /// Fails if the picture would be larger than a picture can be, or the
    /// frame larger than a frame can be.
    pub fn frame_for(
        &mut self,
        store: &TermStore,
        term: TermId,
        framing: Framing,
    ) -> Result<Frame, Error> {
        let picture = self.picture_size(store, term);
        Ok(framing.frame(picture)?)
    }

    /// The size of the picture of `term` in 64 bits, measured on the term
    /// as a graph: what a frame is made for. Unlike
    /// [`dimensions`](Self::dimensions) it is never refused for being more
    /// than `u32::MAX` pixels across; a picture whose width saturates is
    /// refused when it is drawn.
    ///
    /// ```
    /// use lambda_diagram::{Layouter, PictureSize, Style};
    /// use lambda_term::{Index, TermStore};
    ///
    /// // x x, doubled 40 times: 2⁴⁰ variables, 4 · 2⁴⁰ − 1 pixels across.
    /// let mut store = TermStore::new();
    /// let mut term = store.var(Index::ZERO);
    /// for _ in 0..40 {
    ///     term = store.app(term, term);
    /// }
    /// let mut layouter = Layouter::new(Style::Standard);
    /// let size = layouter.picture_size(&store, term);
    /// assert_eq!(size, PictureSize { width: (1 << 42) - 1, height: 83 });
    /// assert!(layouter.dimensions(&store, term).is_err());
    /// ```
    pub fn picture_size(&mut self, store: &TermStore, term: TermId) -> PictureSize {
        let mut measured = 0;
        let size = self.walker.picture_size(store, term, &mut measured);
        self.count_subterms_measured(measured);
        size
    }

    /// Where the first occurrence of each of `parts` is drawn in the
    /// picture of `term`: the box of its picture, in pixels of the
    /// picture, or `None` for a part that `term` does not hold. Measured
    /// on the graph, as [`picture_size`](Self::picture_size) measures, and
    /// in one more pass over it; see [`locate_with`](Self::locate_with).
    pub fn locate(
        &mut self,
        store: &TermStore,
        term: TermId,
        parts: &[TermId],
    ) -> Vec<Option<Placement>> {
        let found = self.locate_with(store, term, parts, LocateOptions::DEFAULT);
        found.into_iter().map(|occurrences| occurrences.first().copied()).collect()
    }

    /// Where the occurrences of each of `parts` are drawn in the picture of
    /// `term`, as many as `options` say, the leftmost first: none for a
    /// part that `term` does not hold. A part shared in the graph of `term`
    /// can occur in its tree many times, each in a box of its own; in a
    /// shared form a shared subterm is bound, and drawn once, where it is
    /// bound.
    ///
    /// It takes a step for every node of the graph of `term`, and for each
    /// occurrence found one for every binder and application above it.
    pub fn locate_with(
        &mut self,
        store: &TermStore,
        term: TermId,
        parts: &[TermId],
        options: LocateOptions,
    ) -> Vec<Vec<Placement>> {
        let mut measured = 0;
        let most = usize::try_from(options.occurrences).unwrap_or(usize::MAX);
        let found = self.walker.locate(store, term, (parts, most), &mut measured);
        self.count_subterms_measured(measured);
        found
    }

    /// Draws the diagram of `term` into `frame`: every pixel the grey of
    /// how much of the box of the picture it stands for is lit, rounded as
    /// `rounding` says. The full picture is never built; see
    /// [`frame`](mod@crate::frame) for what is counted and what it costs.
    ///
    /// ```
    /// use lambda_diagram::{Dimensions, Framing, Height, Layouter, PixelLimit, Rounding, Style, Width};
    /// use lambda_term::{Index, TermStore};
    ///
    /// let mut store = TermStore::new();
    /// let x = store.var(Index::ZERO);
    /// let identity = store.abs(x);
    ///
    /// // `###`, `.#.`, `.#.` in a frame of two by two pixels.
    /// let mut layouter = Layouter::new(Style::Standard);
    /// let size = Dimensions::new(Width::new(2), Height::new(2));
    /// let frame = layouter.frame_for(&store, identity, Framing::fit(size))?;
    /// let greymap = layouter.draw_frame(&store, identity, frame, Rounding::Nearest, PixelLimit::DEFAULT)?;
    /// // An output pixel is a box of one and a half pixels a side: the two
    /// // upper boxes are seven ninths lit, the lower ones three ninths.
    /// assert_eq!(greymap.as_bytes(), [198, 198, 85, 85]);
    /// # Ok::<(), lambda_diagram::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Fails, before anything is drawn, if the picture would be larger
    /// than a picture can be, if the frame holds more pixels than `limit`
    /// allows or splits pixels more finely than 64-bit counts follow, and
    /// fails if there is no memory for it.
    pub fn draw_frame(
        &mut self,
        store: &TermStore,
        term: TermId,
        frame: Frame,
        rounding: Rounding,
        limit: PixelLimit,
    ) -> Result<Greymap, Error> {
        let mut greymap = Greymap::new(frame.dimensions, limit)?;
        self.redraw_frame(store, term, frame, rounding, &mut greymap)?;
        Ok(greymap)
    }

    /// Draws the diagram of `term` into `frame` as
    /// [`draw_frame`](Self::draw_frame) does, onto `greymap`, which keeps
    /// its memory: the frames of a reduction then cost no allocation
    /// beyond the first.
    ///
    /// # Errors
    ///
    /// Fails, with `greymap` as it was, if the picture would be larger
    /// than a picture can be or the frame splits pixels more finely than
    /// 64-bit counts follow, and fails if there is no memory for the
    /// counts.
    ///
    /// # Panics
    ///
    /// Panics if `greymap` is not the size of `frame`.
    pub fn redraw_frame(
        &mut self,
        store: &TermStore,
        term: TermId,
        frame: Frame,
        rounding: Rounding,
        greymap: &mut Greymap,
    ) -> Result<(), Error> {
        assert_eq!(greymap.dimensions(), frame.dimensions, "the greymap is the size of the frame");
        let area = self.accumulate(store, (term, &[]), frame)?;
        let width = frame.dimensions.width.get() as usize;
        let mut rows = greymap.as_bytes_mut().chunks_exact_mut(width.max(1));
        add_up(&mut self.sums.values, frame, |counts| {
            let row = rows.next().expect("a row of greys for every row of counts");
            for (grey, &lit) in row.iter_mut().zip(counts) {
                *grey = grey_of(lit, area, rounding);
            }
        });
        Ok(())
    }

    /// The exact coverage of every pixel of the diagram of `term` drawn
    /// into `frame`: what [`draw_frame`](Self::draw_frame) rounds to
    /// greys.
    ///
    /// # Errors
    ///
    /// Fails as [`draw_frame`](Self::draw_frame) does.
    pub fn frame_coverage(
        &mut self,
        store: &TermStore,
        term: TermId,
        frame: Frame,
        limit: PixelLimit,
    ) -> Result<Coverages, Error> {
        let size = frame.dimensions;
        if size.pixel_count() > limit.get() {
            return Err(FrameError::TooManyPixels { frame: size, limit }.into());
        }
        let area = self.accumulate(store, (term, &[]), frame)?;
        let mut lit = Vec::new();
        let bytes = size.pixel_count().saturating_mul(8);
        lit.try_reserve_exact(size.pixel_count() as usize)
            .map_err(|_| FrameError::OutOfMemory { frame: size, bytes })?;
        add_up(&mut self.sums.values, frame, |counts| lit.extend_from_slice(counts));
        Ok(Coverages::from_parts(size, area, lit))
    }

    /// The exact coverage of every pixel of the diagram of `term` drawn
    /// into `frame`, split by `marks`: for each, the cells covered by what
    /// lies inside its occurrences, and the cells covered by the rest.
    /// Added up, the parts are what [`frame_coverage`](Self::frame_coverage)
    /// gives.
    ///
    /// A pixel of the picture lies inside the innermost marked occurrence
    /// that holds the subterm which draws it: a line of an abstraction,
    /// the link and the stems of an application, a variable's stem up to
    /// its binder, even where the binder lies outside the mark. A subterm
    /// marked twice is the first mark's; the second's coverage is empty.
    ///
    /// It costs what [`frame_coverage`](Self::frame_coverage) does, one
    /// pass more over the graph of `term`, and for every part drawn whole
    /// that holds marked subterms, a step for each mark it holds, its
    /// split worked out once on the graph, and the profiles split by marks
    /// of those over several rows. A subterm marked where the tree repeats
    /// it many times, such as a variable, costs a few steps for each part
    /// drawn whole that holds it, not one for each occurrence.
    ///
    /// # Errors
    ///
    /// Fails, before anything is drawn, if more than eight subterms are
    /// marked, and fails as [`frame_coverage`](Self::frame_coverage) does,
    /// with the counts of every mark in the memory asked for.
    pub fn frame_coverage_marked(
        &mut self,
        store: &TermStore,
        term: TermId,
        frame: Frame,
        marks: &[TermId],
        limit: PixelLimit,
    ) -> Result<MarkedCoverages, Error> {
        let sets: Vec<&[TermId]> = marks.iter().map(std::slice::from_ref).collect();
        self.frame_coverage_marked_sets(store, term, frame, &sets, limit)
    }

    /// The exact coverage of every pixel of the diagram of `term` drawn
    /// into `frame`, split by `marks`, each a set of subterms: for each
    /// mark, the cells covered by what lies inside the occurrences of its
    /// subterms, and the cells covered by the rest, as
    /// [`frame_coverage_marked`](Self::frame_coverage_marked) gives them
    /// for marks of one subterm each. A pixel lies inside the innermost
    /// marked occurrence that holds what draws it, whichever mark that
    /// occurrence is of; a subterm of two marks is the first's.
    ///
    /// A mark of many subterms costs what a mark of one does, and so do
    /// all the subterms of a frame's marks: one walk, whose cost the
    /// subterms held by the parts drawn whole add to, a step for each mark
    /// a part holds. Parts that are coloured alike, such as the regions of
    /// a picture of one kind, are best one mark, however many there are.
    ///
    /// # Errors
    ///
    /// Fails, before anything is drawn, if there are more than eight
    /// marks, however many subterms each has, and fails as
    /// [`frame_coverage`](Self::frame_coverage) does, with the counts of
    /// every mark in the memory asked for.
    pub fn frame_coverage_marked_sets(
        &mut self,
        store: &TermStore,
        term: TermId,
        frame: Frame,
        marks: &[&[TermId]],
        limit: PixelLimit,
    ) -> Result<MarkedCoverages, Error> {
        if marks.len() > MOST_MARKS {
            return Err(FrameError::TooManyMarks { marks: marks.len(), most: MOST_MARKS }.into());
        }
        let size = frame.dimensions;
        if size.pixel_count() > limit.get() {
            return Err(FrameError::TooManyPixels { frame: size, limit }.into());
        }
        let area = self.accumulate(store, (term, marks), frame)?;
        let numbers = self.sums.values.len() / (marks.len() + 1);
        let pixels = size.pixel_count() as usize;
        let bytes = size.pixel_count().saturating_mul(8).saturating_mul(marks.len() as u64 + 1);
        let mut sets = Vec::with_capacity(marks.len() + 1);
        for set in self.sums.values.chunks_exact_mut(numbers.max(1)).take(marks.len() + 1) {
            let mut lit = Vec::new();
            lit.try_reserve_exact(pixels)
                .map_err(|_| FrameError::OutOfMemory { frame: size, bytes })?;
            add_up(set, frame, |counts| lit.extend_from_slice(counts));
            sets.push(Coverages::from_parts(size, area, lit));
        }
        let rest = sets.remove(0);
        Ok(MarkedCoverages { rest, marks: sets })
    }

    /// Counts the lit cells of every output pixel into the worker's sums,
    /// by the walk over the graph, a set of counts for the rest and one
    /// for each of `marks`, and returns the cells of one output pixel.
    fn accumulate(
        &mut self,
        store: &TermStore,
        (term, marks): (TermId, &[&[TermId]]),
        frame: Frame,
    ) -> Result<u64, Error> {
        let picture = self.picture_size(store, term);
        let mut sums = self.prepared_sums(picture, frame, marks.len() + 1)?;
        let free_depth = store.free_depth(term);
        let mut accumulator = Accumulator::new(&mut sums.values, frame, self.style(), free_depth);
        let (mut visited, mut measured) = (0, 0);
        let counts = (&mut visited, &mut measured);
        let walked = self.walker.draw(store, (term, marks), &mut accumulator, counts);
        let rectangles = accumulator.steps();
        self.sums = sums;
        self.count_subterms_measured(measured);
        self.count_frame_steps(walked + visited + rectangles + frame.dimensions.pixel_count());
        Ok(frame.horizontal.denominator() * frame.vertical.denominator())
    }

    /// The worker's sums, taken out of it and zeroed for `sets` sets of
    /// counts of `frame`, once the positions of `picture` in it are known
    /// to be countable.
    fn prepared_sums(
        &mut self,
        picture: PictureSize,
        frame: Frame,
        sets: usize,
    ) -> Result<Sums, Error> {
        if !is_countable(picture, frame) {
            return Err(FrameError::TooFine { picture, frame }.into());
        }
        let size = frame.dimensions;
        let numbers = Sums::numbers(size.width.get(), size.height.get())
            .and_then(|numbers| numbers.checked_mul(sets as u64));
        let bytes = numbers.map_or(u64::MAX, |numbers| numbers.saturating_mul(8));
        let out_of_memory = FrameError::OutOfMemory { frame: size, bytes };
        let numbers =
            numbers.and_then(|numbers| usize::try_from(numbers).ok()).ok_or(out_of_memory)?;
        let mut sums = std::mem::take(&mut self.sums);
        sums.values.clear();
        if sums.values.try_reserve_exact(numbers).is_err() {
            self.sums = sums;
            return Err(out_of_memory.into());
        }
        sums.values.resize(numbers, 0);
        Ok(sums)
    }

    /// The exact coverage of every pixel of `term` drawn into `frame` by
    /// the renderer from segments, which the walk is checked against.
    #[cfg(test)]
    pub(crate) fn frame_coverage_from_segments(
        &mut self,
        store: &TermStore,
        term: TermId,
        frame: Frame,
    ) -> Result<Coverages, Error> {
        let picture = crate::geometry::PictureSize::from(self.dimensions(store, term)?);
        let mut sums = self.prepared_sums(picture, frame, 1)?;
        let free_depth = store.free_depth(term);
        let mut accumulator = Accumulator::new(&mut sums.values, frame, self.style(), free_depth);
        let placed = self.place(store, term, &mut accumulator);
        let std::ops::ControlFlow::Continue(()) = placed?;
        let mut lit = Vec::new();
        add_up(&mut sums.values, frame, |counts| lit.extend_from_slice(counts));
        self.sums = sums;
        let area = frame.horizontal.denominator() * frame.vertical.denominator();
        Ok(Coverages::from_parts(frame.dimensions, area, lit))
    }
}
