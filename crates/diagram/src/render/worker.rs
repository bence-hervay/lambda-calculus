//! Pictures of many terms: what a layouter adds to its layouts and bitmaps.

use std::io::Write;

use lambda_term::{TermId, TermStore};

use super::picture::{Content, Picture};
use super::rendering::Rendering;
use crate::bitmap::Bitmap;
use crate::diagram::Segment;
use crate::error::Error;
use crate::export::ExportError;
use crate::frame::Anchor;
use crate::geometry::{Column, Dimensions, PictureSize, Position, Row};
use crate::greymap::Greymap;
use crate::layout::Layouter;

/// From a term to a picture in a format chosen while the program runs; see
/// the [`render`](crate::render()) function for the one-shot form.
impl Layouter {
    /// Makes the picture of `term` as `rendering` says, exactly as large
    /// as its diagram.
    ///
    /// Everything that can refuse the picture happens here, and in an
    /// order that builds nothing in vain: the size of the picture is
    /// worked out first, then checked against what the format can hold,
    /// and only then is the bitmap or the list of segments built, within
    /// the limit of the rendering. What is left for
    /// [`Picture::write`] is the writer. A picture drawn into a frame is
    /// never built, and may be wider than a built one can be.
    ///
    /// ```
    /// use lambda_diagram::{Layouter, PictureFormat, Rendering, Style};
    /// use lambda_term::{Index, TermStore};
    ///
    /// let mut store = TermStore::new();
    /// let x = store.var(Index::ZERO);
    /// let identity = store.abs(x);
    ///
    /// let mut layouter = Layouter::new(Style::Standard);
    /// let picture = layouter.picture(&store, identity, Rendering::of(PictureFormat::Blocks))?;
    /// // The picture exists: now is the time to create the file for it.
    /// let mut file = Vec::new();
    /// picture.write(&mut file)?;
    /// assert_eq!(String::from_utf8(file).unwrap(), "▀█▀\n ▀\n");
    /// # Ok::<(), lambda_diagram::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Fails, before building anything, if the picture would be larger
    /// than a picture can be, than the format can hold, or than the limit
    /// of `rendering` allows, and fails if there is no memory for it.
    pub fn picture(
        &mut self,
        store: &TermStore,
        term: TermId,
        rendering: Rendering,
    ) -> Result<Picture, Error> {
        match rendering {
            Rendering::Bitmap { encoding, limit } => {
                encoding.check(self.dimensions(store, term)?)?;
                let bitmap = self.draw(store, term, limit)?;
                Ok(Picture::of_bitmap(bitmap, encoding))
            }
            Rendering::Svg { export, limit } => {
                let diagram = self.layout(store, term, limit)?;
                let canvas = diagram.dimensions();
                Ok(Picture::of_segments(canvas, diagram.into_segments(), export, limit))
            }
            Rendering::Greymap { encoding, framing, rounding, limit } => {
                let canvas = self.picture_size(store, term);
                let frame = framing.frame(canvas)?;
                encoding.check(frame.dimensions)?;
                let greymap = self.draw_frame(store, term, frame, rounding, limit)?;
                Ok(Picture::of_greymap(greymap, encoding, canvas, frame, rounding))
            }
        }
    }

    /// A blank picture just large enough to show the diagram of any one of
    /// `terms`: the canvas on which [`redraw`](Self::redraw) shows them one
    /// after another, so that the pictures line up as the frames of an
    /// animation must.
    ///
    /// The canvas is as wide as the widest of the diagrams and as high as
    /// the highest, which costs one step for every distinct subterm the
    /// worker has not met before and nothing for the diagrams themselves.
    /// Without terms it has no pixels.
    ///
    /// A rendering drawn into a frame applies its framing to the canvas,
    /// once: every term is then drawn into the same frame at one scale, the
    /// one at which the largest of them fits, cut into the same bands if
    /// the framing cuts the picture, with the top left corner of its
    /// picture where that of the canvas falls;
    /// [`canvas_with`](Self::canvas_with) holds another corner. Such a canvas is only
    /// measured, and may be wider than a picture that is built can be. So the frames of a
    /// reduction neither zoom nor jump; the price is that the largest
    /// picture must be known before the first is drawn.
    ///
    /// # Errors
    ///
    /// Fails, before building anything, if one of the diagrams is larger
    /// than a picture can be, or if the canvas or its frame is larger than
    /// the format can hold or, for a rendering made from a bitmap or drawn
    /// into a frame, than its limit allows; and fails if there is no memory
    /// for the canvas. A rendering made from the segments has no limit on
    /// the canvas: its limit is on the diagram that is shown.
    pub fn canvas(
        &mut self,
        store: &TermStore,
        terms: impl IntoIterator<Item = TermId>,
        rendering: Rendering,
    ) -> Result<Picture, Error> {
        self.canvas_with(store, terms, rendering, Anchor::TopLeft)
    }

    /// [`canvas`](Self::canvas), on which [`redraw`](Self::redraw) shows
    /// the corner of every term that `anchor` names at that corner of the
    /// canvas, or its centre at the centre; drawn into a frame, where that
    /// corner of the picture of the largest falls. Cut into bands, a
    /// picture held at the right is cut from the right, and its bands are
    /// the first, the last or the middle ones of the frame as the anchor
    /// names the top, the bottom or the centre: see [`Frame::aligned`](crate::Frame::aligned).
    ///
    /// # Errors
    ///
    /// Fails as [`canvas`](Self::canvas) does.
    pub fn canvas_with(
        &mut self,
        store: &TermStore,
        terms: impl IntoIterator<Item = TermId>,
        rendering: Rendering,
        anchor: Anchor,
    ) -> Result<Picture, Error> {
        let mut canvas = self.blank_canvas(store, terms, rendering)?;
        canvas.anchor = anchor;
        Ok(canvas)
    }

    /// The blank canvas of [`canvas`](Self::canvas).
    fn blank_canvas(
        &mut self,
        store: &TermStore,
        terms: impl IntoIterator<Item = TermId>,
        rendering: Rendering,
    ) -> Result<Picture, Error> {
        match rendering {
            Rendering::Bitmap { encoding, limit } => {
                let canvas = self.enclosing(store, terms)?;
                encoding.check(canvas)?;
                Ok(Picture::of_bitmap(Bitmap::new(canvas, limit)?, encoding))
            }
            Rendering::Svg { export, limit } => {
                let canvas = self.enclosing(store, terms)?;
                Ok(Picture::of_segments(canvas, Vec::new(), export, limit))
            }
            Rendering::Greymap { encoding, framing, rounding, limit } => {
                let canvas = terms.into_iter().fold(PictureSize::default(), |canvas, term| {
                    canvas.enclosing(self.picture_size(store, term))
                });
                let frame = framing.frame(canvas)?;
                encoding.check(frame.dimensions)?;
                let greymap = Greymap::new(frame.dimensions, limit)?;
                Ok(Picture::of_greymap(greymap, encoding, canvas, frame, rounding))
            }
        }
    }

    /// The size of the smallest picture that holds the diagram of any one
    /// of `terms`.
    fn enclosing(
        &mut self,
        store: &TermStore,
        terms: impl IntoIterator<Item = TermId>,
    ) -> Result<Dimensions, Error> {
        let mut canvas = Dimensions::default();
        for term in terms {
            canvas = canvas.enclosing(self.dimensions(store, term)?);
        }
        Ok(canvas)
    }

    /// Shows the diagram of `term` on `picture` in place of whatever it
    /// showed: in its top left corner, or at the corner the canvas was
    /// [made with](Self::canvas_with), on a blank background. A picture
    /// drawn into a frame shows it in the same frame, at the same scale.
    ///
    /// The picture keeps its size, its format and its memory, so drawing
    /// one frame after another on a [`canvas`](Self::canvas) allocates
    /// nothing for a picture made from a bitmap or drawn into a frame.
    ///
    /// # Errors
    ///
    /// Fails, with the picture as it was, if the diagram is larger than a
    /// picture can be or does not lie wholly inside the canvas of
    /// `picture`, or, for a picture made from the segments, if it has more
    /// segments than the limit the picture was made with or than there is
    /// memory for.
    pub fn redraw(
        &mut self,
        store: &TermStore,
        term: TermId,
        picture: &mut Picture,
    ) -> Result<(), Error> {
        let anchor = picture.anchor;
        match &mut picture.content {
            Content::Bitmap { bitmap, .. } => {
                let dimensions = self.dimensions(store, term)?;
                let at = anchored(bitmap.dimensions(), dimensions, anchor);
                bitmap.check_fits(dimensions, at)?;
                bitmap.clear();
                self.draw_onto(store, term, bitmap, at)
            }
            Content::Svg { canvas, segments, limit, .. } => {
                let dimensions = self.dimensions(store, term)?;
                let at = anchored(*canvas, dimensions, anchor);
                if !canvas.contains_picture(at, dimensions) {
                    let refusal = ExportError::DoesNotFit {
                        picture: dimensions.into(),
                        canvas: (*canvas).into(),
                    };
                    return Err(refusal.into());
                }
                let laid_out = self.layout(store, term, *limit)?.into_segments();
                *segments = laid_out
                    .into_iter()
                    .map(|segment| {
                        let line = segment.line().translated(at);
                        Segment::new(line, segment.role(), segment.node())
                            .expect("a segment moved inside the canvas is one")
                    })
                    .collect();
                Ok(())
            }
            Content::Greymap { greymap, canvas, frame, rounding, .. } => {
                let size = self.picture_size(store, term);
                if !canvas.holds(size) {
                    return Err(ExportError::DoesNotFit { picture: size, canvas: *canvas }.into());
                }
                let frame = frame.aligned(*canvas, size, anchor);
                self.redraw_frame(store, term, frame, *rounding, greymap)
            }
        }
    }

    /// Writes the picture of `term` to `writer` as `rendering` says:
    /// [`picture`](Self::picture) and [`Picture::write`] in one call.
    ///
    /// # Errors
    ///
    /// Fails, before anything is written, as [`picture`](Self::picture)
    /// does. Fails if `writer` does.
    pub fn render(
        &mut self,
        store: &TermStore,
        term: TermId,
        rendering: Rendering,
        writer: impl Write,
    ) -> Result<(), Error> {
        self.picture(store, term, rendering)?.write(writer)?;
        Ok(())
    }
}

/// Where a picture of `picture` pixels goes on a canvas of `canvas` that
/// holds it, for the corner `anchor` names to lie at that of the canvas;
/// a picture too large for the canvas goes to its corner.
fn anchored(canvas: Dimensions, picture: Dimensions, anchor: Anchor) -> Position {
    let before = |edge: crate::frame::Edge, canvas: u32, picture: u32| {
        let spare = u64::from(canvas.saturating_sub(picture));
        u32::try_from(edge.before(spare)).expect("at most the spare pixels")
    };
    Position::new(
        Column::new(before(anchor.across(), canvas.width.get(), picture.width.get())),
        Row::new(before(anchor.down(), canvas.height.get(), picture.height.get())),
    )
}
