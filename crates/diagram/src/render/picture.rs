//! A picture made and ready to be written.

use std::fmt;
use std::io::Write;

use super::canvas_size::CanvasSize;
use super::rendering::Rendering;
use crate::bitmap::Bitmap;
use crate::diagram::Segment;
use crate::error::Error;
use crate::export::{
    BitmapEncoding, ExportError, ExportOptions, GreymapEncoding, PictureFormat, svg,
};
use crate::frame::{Anchor, Frame, Rounding};
use crate::geometry::{Dimensions, PictureSize};
use crate::greymap::Greymap;
use crate::layout::SegmentLimit;

/// The picture of a term in one format: made, checked against every limit,
/// and ready to be [written](Self::write).
///
/// A picture comes from [`Layouter::picture`](crate::Layouter::picture),
/// which makes it exactly as large as its diagram, or from
/// [`Layouter::canvas`](crate::Layouter::canvas), which makes a blank one
/// of a size of its own for
/// [`Layouter::redraw`](crate::Layouter::redraw) to show one term after
/// another on. Either way everything that could refuse the picture has
/// happened by the time there is one: writing it fails only if the writer
/// does.
///
/// A picture holds the pixels or the segments it is made from, how they
/// are to be written, and, for a canvas, the corner at which a term drawn
/// on it is shown.
#[derive(Clone, PartialEq, Eq)]
pub struct Picture {
    pub(super) content: Content,
    /// The corner of the canvas, or of the picture in its frame, at which
    /// [`redraw`](crate::Layouter::redraw) puts the same corner of a term.
    pub(super) anchor: Anchor,
}

/// What a picture is made from.
#[derive(Clone, PartialEq, Eq)]
pub(super) enum Content {
    /// Pixels, and the format that writes them.
    Bitmap { bitmap: Bitmap, encoding: BitmapEncoding },
    /// Segments on a canvas, written as SVG. A diagram of more than
    /// `limit` segments is not laid out to be shown here.
    Svg { canvas: Dimensions, segments: Vec<Segment>, export: ExportOptions, limit: SegmentLimit },
    /// Greys, the format that writes them, and the frame they were drawn
    /// into: a picture of at most `canvas` pixels, drawn into `frame` with
    /// its greys rounded as `rounding` says.
    Greymap {
        greymap: Greymap,
        encoding: GreymapEncoding,
        canvas: PictureSize,
        frame: Frame,
        rounding: Rounding,
    },
}

impl Picture {
    /// A picture made from `bitmap`, which `encoding` can hold.
    pub(super) const fn of_bitmap(bitmap: Bitmap, encoding: BitmapEncoding) -> Self {
        Self { content: Content::Bitmap { bitmap, encoding }, anchor: Anchor::TopLeft }
    }

    /// A picture made from `segments`, all of which lie inside `canvas`.
    pub(super) const fn of_segments(
        canvas: Dimensions,
        segments: Vec<Segment>,
        export: ExportOptions,
        limit: SegmentLimit,
    ) -> Self {
        Self { content: Content::Svg { canvas, segments, export, limit }, anchor: Anchor::TopLeft }
    }

    /// A picture made from `greymap`, drawn into `frame` for pictures of at
    /// most `canvas` pixels, which `encoding` can hold.
    pub(super) const fn of_greymap(
        greymap: Greymap,
        encoding: GreymapEncoding,
        canvas: PictureSize,
        frame: Frame,
        rounding: Rounding,
    ) -> Self {
        Self {
            content: Content::Greymap { greymap, encoding, canvas, frame, rounding },
            anchor: Anchor::TopLeft,
        }
    }

    /// A blank canvas of size `size`, which
    /// [`Layouter::canvas_size`](crate::Layouter::canvas_size) measured
    /// for `rendering`, on which [`redraw`](crate::Layouter::redraw) shows
    /// each term at the corner `anchor` names: the canvas that
    /// [`Layouter::canvas_with`](crate::Layouter::canvas_with) builds for
    /// the terms whose sizes `size` joins.
    ///
    /// # Errors
    ///
    /// Fails, before building anything, if the canvas or its frame is
    /// larger than the format can hold or, for a rendering made from a
    /// bitmap or drawn into a frame, than its limit allows; and fails if
    /// there is no memory for the canvas. A rendering made from the
    /// segments has no limit on the canvas.
    ///
    /// # Panics
    ///
    /// Panics if `size` was measured for a picture drawn into a frame, and
    /// `rendering` builds one that cannot be as large.
    pub fn canvas(size: CanvasSize, rendering: Rendering, anchor: Anchor) -> Result<Self, Error> {
        let mut canvas = match rendering {
            Rendering::Bitmap { encoding, limit } => {
                let canvas = size.built();
                encoding.check(canvas)?;
                Self::of_bitmap(Bitmap::new(canvas, limit)?, encoding)
            }
            Rendering::Svg { export, limit } => {
                Self::of_segments(size.built(), Vec::new(), export, limit)
            }
            Rendering::Greymap { encoding, framing, rounding, limit } => {
                let canvas = size.picture_size();
                let frame = framing.frame(canvas)?;
                encoding.check(frame.dimensions)?;
                let greymap = Greymap::new(frame.dimensions, limit)?;
                Self::of_greymap(greymap, encoding, canvas, frame, rounding)
            }
        };
        canvas.anchor = anchor;
        Ok(canvas)
    }

    /// The format the picture is written in.
    #[must_use]
    pub const fn format(&self) -> PictureFormat {
        match &self.content {
            Content::Bitmap { encoding, .. } => encoding.format(),
            Content::Svg { .. } => PictureFormat::Svg,
            Content::Greymap { encoding, .. } => encoding.format(),
        }
    }

    /// The size of the picture in pixels, before any enlargement: that of
    /// its diagram, of the canvas it was made as, or of its frame.
    #[must_use]
    pub const fn dimensions(&self) -> Dimensions {
        match &self.content {
            Content::Bitmap { bitmap, .. } => bitmap.dimensions(),
            Content::Svg { canvas, .. } => *canvas,
            Content::Greymap { greymap, .. } => greymap.dimensions(),
        }
    }

    /// The pixels of the picture, or `None` if it is made from segments or
    /// greys.
    #[must_use]
    pub const fn bitmap(&self) -> Option<&Bitmap> {
        match &self.content {
            Content::Bitmap { bitmap, .. } => Some(bitmap),
            Content::Svg { .. } | Content::Greymap { .. } => None,
        }
    }

    /// The greys of the picture, or `None` if it is not drawn into a
    /// frame.
    #[must_use]
    pub const fn greymap(&self) -> Option<&Greymap> {
        match &self.content {
            Content::Greymap { greymap, .. } => Some(greymap),
            Content::Bitmap { .. } | Content::Svg { .. } => None,
        }
    }

    /// The frame the picture is drawn into, or `None` if it is not.
    #[must_use]
    pub const fn frame(&self) -> Option<Frame> {
        match &self.content {
            Content::Greymap { frame, .. } => Some(*frame),
            Content::Bitmap { .. } | Content::Svg { .. } => None,
        }
    }

    /// The segments of the picture, or `None` if it is made from pixels.
    #[must_use]
    pub fn segments(&self) -> Option<&[Segment]> {
        match &self.content {
            Content::Bitmap { .. } | Content::Greymap { .. } => None,
            Content::Svg { segments, .. } => Some(segments),
        }
    }

    /// Writes the picture to `writer`.
    ///
    /// # Errors
    ///
    /// Fails if `writer` does, or if there is no memory for one enlarged
    /// row of a raster format. What the format cannot hold was refused
    /// when the picture was made.
    pub fn write(&self, writer: impl Write) -> Result<(), ExportError> {
        match &self.content {
            Content::Bitmap { bitmap, encoding } => encoding.write(bitmap, writer),
            Content::Svg { canvas, segments, export, .. } => {
                svg::write_segments(segments, *canvas, *export, writer)?;
                Ok(())
            }
            Content::Greymap { greymap, encoding, .. } => encoding.write(greymap, writer),
        }
    }
}

/// The format and the size of the picture, and how much it holds. The
/// pixels and the segments themselves, of which there can be millions, are
/// shown by formatting [`bitmap`](Picture::bitmap) and
/// [`segments`](Picture::segments).
impl fmt::Debug for Picture {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let dimensions = self.dimensions();
        let mut debug = formatter.debug_struct("Picture");
        debug
            .field("format", &self.format())
            .field("width", &dimensions.width.get())
            .field("height", &dimensions.height.get());
        match &self.content {
            Content::Bitmap { bitmap, .. } => debug.field("lit_pixels", &bitmap.lit_pixel_count()),
            Content::Svg { segments, .. } => debug.field("segments", &segments.len()),
            Content::Greymap { greymap, .. } => {
                debug.field("lit_pixels", &greymap.lit_pixel_count())
            }
        };
        debug.finish()
    }
}
