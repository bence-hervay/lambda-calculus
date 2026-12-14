//! Where a picture goes in a frame, and at what scale.

use std::num::{NonZeroU32, NonZeroU64};

use super::anchor::{Anchor, Edge};
use super::aspect::Aspect;
use super::bands::Bands;
use super::error::{FrameError, is_countable};
use crate::geometry::{
    Column, Dimensions, Height, PictureSize, Position, Row, ScaleRatio, ScaleRatios, Width,
};

/// What frame a picture is drawn into, as a caller asks for it.
///
/// Turned into a [`Frame`] by [`frame`](Self::frame) once the size of the
/// picture is known.
///
/// | framing   | the frame is        | the scale                                  | the picture |
/// |-----------|---------------------|--------------------------------------------|-------------|
/// | `Fit`     | the size given      | in its [`Aspect`], the largest that fits   | at its anchor |
/// | `Stretch` | the size given      | one for each axis, the largest that fits   | at its anchor |
/// | `Scaled`  | the picture, scaled | the ratios given                           | at the corner |
/// | `Bands`   | the size given      | in its aspect, the largest at which the bands fit | at its anchor |
///
/// For `Fit` and `Stretch` the largest scale that fits is the exact ratio
/// of the sides when the picture is larger than the frame, and **the
/// largest whole factor** when it is not: a picture smaller than its frame
/// is enlarged so that every one of its pixels becomes a square of whole
/// output pixels, and centred. A whole factor keeps a line of the picture
/// one sharp line; at a fraction above one, lines would come out one or
/// two pixels wide, with grey edges.
///
/// `Fit` and `Bands` keep a proportion between the axes, the [`Aspect`]:
/// a pixel of the picture `high / wide` times as high as wide is drawn
/// `wide · s` output pixels across and `high · s` down, and `s` is chosen
/// as the scale on both axes of a picture of `wide` times as many columns
/// and `high` times as many rows, by the rule above. The default aspect
/// is square, one scale for both axes.
///
/// What the scaled picture leaves of the frame is background, and the
/// [`Anchor`] says where: the named corner of the picture lies at that
/// corner of the frame, or its centre at the centre, which is the default
/// of [`fit`](Self::fit), [`stretch`](Self::stretch) and
/// [`bands`](Self::bands). Centring rounds down: an odd number of spare
/// pixels leaves one more on the right or at the bottom.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Framing {
    /// A frame of the given size, the picture fitted inside it with its
    /// proportions kept, or drawn in the aspect given.
    Fit {
        /// The size of the frame.
        frame: Dimensions,
        /// Where the picture lies in what it leaves of the frame.
        anchor: Anchor,
        /// How many times as high as wide a pixel of the picture is drawn.
        aspect: Aspect,
    },
    /// A frame of the given size, the picture stretched to fill as much of
    /// it as each axis allows on its own. A diagram of a large computation
    /// is far wider than high, and kept in proportion it would be a thin
    /// line across the frame.
    Stretch {
        /// The size of the frame.
        frame: Dimensions,
        /// Where the picture lies in what it leaves of the frame.
        anchor: Anchor,
    },
    /// The picture at the given scale on each axis, in a frame just large
    /// enough for it.
    Scaled(ScaleRatios),
    /// A frame of the given size, the picture cut into [`Bands`] of equal
    /// width, stacked top to bottom like the lines of a text with `gap`
    /// empty output rows between one and the next, all at one scale on
    /// both axes: the largest at which they fit. So a picture far wider
    /// than high can fill the frame with its proportions kept, or in the
    /// aspect given.
    ///
    /// With a `count`, the picture is cut into that many bands, or fewer
    /// if fewer columns of the picture than that are left for the last
    /// ones; without, into as many as make the scale largest, the fewest
    /// of those that tie. A band is at least one output row high, which
    /// bounds the count.
    Bands {
        /// The size of the frame.
        frame: Dimensions,
        /// How many bands, or `None` for the count at which the bands are
        /// largest.
        count: Option<NonZeroU32>,
        /// The empty output rows between one band and the next.
        gap: Height,
        /// From which end the picture is cut, from which edge the bands
        /// are stacked, and where they lie in what they leave of the
        /// frame.
        anchor: Anchor,
        /// How many times as high as wide a pixel of the picture is drawn.
        aspect: Aspect,
    },
}

/// A frame and where a picture lies in it: everything that decides which
/// output pixel stands for which part of the picture.
///
/// The output pixel in column `X` and row `Y` stands for the box of the
/// picture from `(X − origin.column) / horizontal` to
/// `(X − origin.column + 1) / horizontal` across and likewise down, in
/// pixels of the picture, which need not be whole, less the
/// [`Lead`] and past the [`Skip`]. A frame may cut the picture off: what
/// falls outside it is not drawn, and a frame that skips the start of a
/// picture is a window onto it, which costs what it shows. A picture cut into [`Bands`] is drawn so band by band, each
/// with the origin of its own, its columns counted after the lead.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Frame {
    /// The size of the frame in output pixels.
    pub dimensions: Dimensions,
    /// Output pixels per pixel of the picture, across.
    pub horizontal: ScaleRatio,
    /// Output pixels per pixel of the picture, down.
    pub vertical: ScaleRatio,
    /// The output pixel in which the top left corner of the picture lies,
    /// or of its first band.
    pub origin: Position,
    /// How the picture is cut into bands: [`Bands::ONE`] for a picture
    /// that is not.
    pub bands: Bands,
    /// The empty pixels of the picture before it: [`Lead::NONE`] unless
    /// the picture is drawn where a larger one would be, at its right or
    /// its bottom, or is cut into bands from the right.
    pub lead: Lead,
    /// The pixels of the picture before the frame, which it leaves out:
    /// [`Skip::NONE`] unless the frame is a [window](Frame::window) onto
    /// the picture.
    pub skip: Skip,
}

/// Pixels of the picture left empty before it, across and down: the
/// picture is drawn as the lower right part of one larger by as much, in
/// the frame of that one.
///
/// So the pictures of a run drawn into the frame of the largest keep a
/// corner where its corner is, whatever their sizes, and a picture cut
/// into bands from the right has a first band that is short by the lead
/// and a last band that is full.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct Lead {
    /// The empty columns before the left edge of the picture.
    pub columns: u64,
    /// The empty rows above its top edge.
    pub rows: u64,
}

impl Lead {
    /// No empty pixels: the picture is where the frame puts it.
    pub const NONE: Self = Self { columns: 0, rows: 0 };
}

/// Pixels of the picture left out before the frame, across and down: the
/// frame starts that far into the picture, as if its first columns and
/// rows were cut off.
///
/// In a picture cut into [`Bands`] the columns are skipped in every band,
/// counted from its first, and the rows in every band, from its top; a
/// band shows nothing of the rows of the next.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct Skip {
    /// The columns of the picture before the left edge of the frame.
    pub columns: u64,
    /// The rows of the picture above its top edge.
    pub rows: u64,
}

impl Skip {
    /// Nothing left out: the frame starts with the picture.
    pub const NONE: Self = Self { columns: 0, rows: 0 };
}

impl Framing {
    /// A frame of the size `frame`, the picture fitted inside it with its
    /// proportions kept, and centred.
    #[must_use]
    pub const fn fit(frame: Dimensions) -> Self {
        Self::Fit { frame, anchor: Anchor::Centre, aspect: Aspect::SQUARE }
    }

    /// A frame of the size `frame`, the picture stretched to fill as much
    /// of it as each axis allows on its own, and centred.
    #[must_use]
    pub const fn stretch(frame: Dimensions) -> Self {
        Self::Stretch { frame, anchor: Anchor::Centre }
    }

    /// A frame of the size `frame`, the picture cut into `count` bands, or
    /// as many as make them largest, `gap` rows apart, cut from the left
    /// and centred.
    #[must_use]
    pub const fn bands(frame: Dimensions, count: Option<NonZeroU32>, gap: Height) -> Self {
        Self::Bands { frame, count, gap, anchor: Anchor::Centre, aspect: Aspect::SQUARE }
    }

    /// The picture at `ratio` on both axes.
    #[must_use]
    pub const fn scaled(ratio: ScaleRatio) -> Self {
        Self::Scaled(ScaleRatios::uniform(ratio))
    }

    /// The same framing with the picture held at `anchor`, or `None` for a
    /// framing that leaves nothing of the frame empty.
    #[must_use]
    pub const fn with_anchor(self, anchor: Anchor) -> Option<Self> {
        match self {
            Self::Fit { frame, aspect, .. } => Some(Self::Fit { frame, anchor, aspect }),
            Self::Stretch { frame, .. } => Some(Self::Stretch { frame, anchor }),
            Self::Bands { frame, count, gap, aspect, .. } => {
                Some(Self::Bands { frame, count, gap, anchor, aspect })
            }
            Self::Scaled(_) => None,
        }
    }

    /// The same framing with a pixel of the picture drawn `aspect` times
    /// as high as wide, or `None` for a framing that does not choose one
    /// scale for both axes: one that stretches each axis on its own, or
    /// is given its scales.
    #[must_use]
    pub const fn with_aspect(self, aspect: Aspect) -> Option<Self> {
        match self {
            Self::Fit { frame, anchor, .. } => Some(Self::Fit { frame, anchor, aspect }),
            Self::Bands { frame, count, gap, anchor, .. } => {
                Some(Self::Bands { frame, count, gap, anchor, aspect })
            }
            Self::Stretch { .. } | Self::Scaled(_) => None,
        }
    }

    /// The frame for a picture of `picture` pixels: [`Dimensions`], or a
    /// [`PictureSize`] for a picture too large to be built.
    ///
    /// A picture without pixels in a frame of a given size leaves it all
    /// background, at the scale of one.
    ///
    /// ```
    /// use lambda_diagram::{Column, Dimensions, Framing, Height, Position, Row, ScaleRatio, Width};
    ///
    /// let size = |width, height| Dimensions::new(Width::new(width), Height::new(height));
    /// let frame = Framing::fit(size(1920, 1080)).frame(size(4_000_000, 30_000))?;
    /// assert_eq!(frame.horizontal, ScaleRatio::new(1920, 4_000_000).unwrap());
    /// assert_eq!(frame.vertical, frame.horizontal);
    /// // 15 rows high, in the middle.
    /// assert_eq!(frame.origin, Position::new(Column::new(0), Row::new(532)));
    ///
    /// // A small picture is enlarged by a whole factor.
    /// let frame = Framing::fit(size(100, 100)).frame(size(11, 9))?;
    /// assert_eq!(frame.horizontal, ScaleRatio::new(9, 1).unwrap());
    /// assert_eq!(frame.origin, Position::new(Column::new(0), Row::new(9)));
    /// # Ok::<(), lambda_diagram::FrameError>(())
    /// ```
    ///
    /// Cut into bands, a picture two hundred times wider than high fills
    /// a frame of 16 by 9 in ten bands, at a twentieth of its size:
    ///
    /// ```
    /// # use lambda_diagram::{Column, Dimensions, Framing, Height, Position, Row, ScaleRatio, Width};
    /// # let size = |width, height| Dimensions::new(Width::new(width), Height::new(height));
    /// let bands = Framing::bands(size(1920, 1080), None, Height::new(4));
    /// let frame = bands.frame(size(384_000, 2_000))?;
    /// assert_eq!(frame.bands.count.get(), 10);
    /// assert_eq!(frame.bands.width.get(), 38_400);
    /// assert_eq!(frame.horizontal, ScaleRatio::new(1, 20).unwrap());
    /// assert_eq!(frame.vertical, frame.horizontal);
    /// // 100 rows a band and four between two, centred.
    /// assert_eq!(frame.bands.pitch.get(), 104);
    /// assert_eq!(frame.origin, Position::new(Column::new(0), Row::new(22)));
    /// # Ok::<(), lambda_diagram::FrameError>(())
    /// ```
    ///
    /// Held at its bottom right corner and cut from the right, the same
    /// picture ends in the corner of the frame, and its first band is the
    /// short one:
    ///
    /// ```
    /// # use lambda_diagram::{Anchor, Dimensions, Framing, Height, Lead, Width};
    /// # let size = |width, height| Dimensions::new(Width::new(width), Height::new(height));
    /// let bands = Framing::bands(size(1920, 1080), None, Height::new(4))
    ///     .with_anchor(Anchor::BottomRight)
    ///     .expect("a framing of a given size");
    /// let frame = bands.frame(size(383_995, 2_000))?;
    /// assert_eq!(frame.bands.width.get(), 38_400);
    /// assert_eq!(frame.lead, Lead { columns: 5, rows: 0 });
    /// // The last band ends on the last row of the frame.
    /// assert_eq!(frame.origin.row.get() + 10 * 104 - 4, 1080);
    /// # Ok::<(), lambda_diagram::FrameError>(())
    /// ```
    ///
    /// Drawn four times as high as wide, the same picture fills the frame
    /// in five bands, at a fortieth of its width and a tenth of its
    /// height:
    ///
    /// ```
    /// # use lambda_diagram::{Aspect, Dimensions, Framing, Height, ScaleRatio, Width};
    /// # let size = |width, height| Dimensions::new(Width::new(width), Height::new(height));
    /// let bands = Framing::bands(size(1920, 1080), None, Height::new(4))
    ///     .with_aspect(Aspect::new(4, 1).expect("not zero"))
    ///     .expect("a framing that keeps a proportion");
    /// let frame = bands.frame(size(384_000, 2_000))?;
    /// assert_eq!(frame.bands.count.get(), 5);
    /// assert_eq!(frame.horizontal, ScaleRatio::new(1, 40).unwrap());
    /// assert_eq!(frame.vertical, ScaleRatio::new(1, 10).unwrap());
    /// # Ok::<(), lambda_diagram::FrameError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Fails if the framing is `Scaled` and the scaled picture would be
    /// wider or higher than `u32::MAX` pixels, if it is `Bands` with
    /// more bands than the frame holds rows for, one each and the gaps
    /// between them, and if it keeps an aspect in which a side of the
    /// picture is more parts than 64 bits count.
    pub fn frame(self, picture: impl Into<PictureSize>) -> Result<Frame, FrameError> {
        let picture = picture.into();
        match self {
            Self::Fit { frame, anchor, aspect } => {
                fitted(frame, picture, anchor, Proportion::Kept(aspect))
            }
            Self::Stretch { frame, anchor } => fitted(frame, picture, anchor, Proportion::Free),
            Self::Scaled(scale) => {
                let width = u32::try_from(scale.horizontal.scaled_length(picture.width));
                let height = u32::try_from(scale.vertical.scaled_length(picture.height));
                match (width, height) {
                    (Ok(width), Ok(height)) => Ok(Frame {
                        dimensions: Dimensions::new(Width::new(width), Height::new(height)),
                        horizontal: scale.horizontal,
                        vertical: scale.vertical,
                        origin: Position::ORIGIN,
                        bands: Bands::ONE,
                        lead: Lead::NONE,
                        skip: Skip::NONE,
                    }),
                    _ => Err(FrameError::TooLarge { picture, scale }),
                }
            }
            Self::Bands { frame, count, gap, anchor, aspect } => {
                banded(frame, picture, count, gap, anchor, aspect)
            }
        }
    }
}

/// Whether a framing keeps a proportion between its scales.
#[derive(Clone, Copy)]
enum Proportion {
    /// One scale `s`, drawn `wide · s` across and `high · s` down.
    Kept(Aspect),
    /// The largest scale on each axis on its own.
    Free,
}

/// The picture counted in parts of its proportion: `wide` parts a column
/// and `high` parts a row.
fn in_parts(picture: PictureSize, aspect: Aspect) -> Result<PictureSize, FrameError> {
    let width = picture.width.checked_mul(u64::from(aspect.wide()));
    let height = picture.height.checked_mul(u64::from(aspect.high()));
    match (width, height) {
        (Some(width), Some(height)) => Ok(PictureSize { width, height }),
        _ => Err(FrameError::TooLongInProportion { picture, aspect }),
    }
}

/// `scale` times `factor`. The scales that fit a frame have numerators of
/// at most `u32::MAX`, so the product fits 64 bits.
fn times(scale: ScaleRatio, factor: u32) -> ScaleRatio {
    let numerator = scale.numerator().checked_mul(u64::from(factor));
    let numerator = numerator.expect("a scale that fits a frame has a 32-bit numerator");
    ScaleRatio::new(numerator, scale.denominator()).expect("neither is zero")
}

/// The frame of the given size with the picture at `anchor` in it, at the
/// largest scales that fit, in the proportion asked for.
///
/// Below one, the largest scale that fits is the exact ratio of the sides,
/// unless the cells it splits an output pixel into are more than 64 bits
/// count, as for a picture of billions of pixels on both axes: then an
/// output pixel stands for a whole number of pixels of the picture, the
/// fewest that fit, which leaves at most one output pixel of the frame
/// more empty than the exact ratio would when the picture is more than
/// the square of the frame across.
fn fitted(
    frame: Dimensions,
    picture: PictureSize,
    anchor: Anchor,
    proportion: Proportion,
) -> Result<Frame, FrameError> {
    if picture.is_empty() || frame.is_empty() {
        return Ok(Frame { dimensions: frame, ..Frame::actual(frame) });
    }
    let parts = match proportion {
        Proportion::Kept(aspect) => in_parts(picture, aspect)?,
        Proportion::Free => picture,
    };
    let centred = |largest: fn(u32, u64) -> ScaleRatio| {
        let across = largest(frame.width.get(), parts.width);
        let down = largest(frame.height.get(), parts.height);
        let (horizontal, vertical) = match proportion {
            Proportion::Kept(aspect) => {
                let both = across.min(down);
                (times(both, aspect.wide()), times(both, aspect.high()))
            }
            Proportion::Free => (across, down),
        };
        let before = |edge: Edge, frame: u32, picture: u64, scale: ScaleRatio| {
            let scaled = scale.scaled_length(picture);
            // Each scale is at most the ratio of the sides on its axis.
            let scaled = u32::try_from(scaled).expect("the scaled picture fits the frame");
            let before = edge.before(u64::from(frame - scaled));
            u32::try_from(before).expect("at most the spare pixels")
        };
        let column = before(anchor.across(), frame.width.get(), picture.width, horizontal);
        let row = before(anchor.down(), frame.height.get(), picture.height, vertical);
        Frame {
            dimensions: frame,
            horizontal,
            vertical,
            origin: Position::new(Column::new(column), Row::new(row)),
            bands: Bands::ONE,
            lead: Lead::NONE,
            skip: Skip::NONE,
        }
    };
    let exact = centred(largest_fitting);
    Ok(if is_countable(picture, exact) { exact } else { centred(largest_fitting_whole) })
}

/// The frame of the given size with the picture cut into `count` bands, or
/// into the number that makes them largest, `gap` rows apart, at the
/// largest scale at which they fit in `aspect`, cut and placed as `anchor`
/// says. As for [`fitted`], the scale is exact unless 64 bits cannot count
/// the cells it makes.
fn banded(
    frame: Dimensions,
    picture: PictureSize,
    count: Option<NonZeroU32>,
    gap: Height,
    anchor: Anchor,
    aspect: Aspect,
) -> Result<Frame, FrameError> {
    if picture.is_empty() || frame.is_empty() {
        return Ok(Frame { dimensions: frame, ..Frame::actual(frame) });
    }
    // Every band at least one row high, and a gap between two.
    let gap_rows = u64::from(gap.get());
    let most = (u64::from(frame.height.get()) + gap_rows) / (1 + gap_rows);
    if let Some(count) = count
        && u64::from(count.get()) > most
    {
        let most = u32::try_from(most).expect("at most the rows of the frame");
        return Err(FrameError::TooManyBands { count, frame, gap, most });
    }
    in_parts(picture, aspect)?;
    let cut = |largest| cut(frame, picture, count, gap, (anchor, aspect), largest);
    let exact = cut(largest_fitting);
    Ok(if is_countable(picture, exact) { exact } else { cut(largest_fitting_whole) })
}

/// The frame [`banded`] makes, with `largest` for the largest scale that
/// fits a side of the picture, counted in parts of its aspect, into one of
/// the frame. The count, if given, fits, and the picture in parts fits 64
/// bits.
fn cut(
    frame: Dimensions,
    picture: PictureSize,
    count: Option<NonZeroU32>,
    gap: Height,
    (anchor, aspect): (Anchor, Aspect),
    largest: fn(u32, u64) -> ScaleRatio,
) -> Frame {
    let (width, height, gap) =
        (frame.width.get(), u64::from(frame.height.get()), u64::from(gap.get()));
    // As many bands as there are rows for, and as columns to cut.
    let most = ((height + gap) / (1 + gap)).min(picture.width);
    let band_width = |bands: u64| picture.width.div_ceil(bands);
    let band_rows = |bands: u64| (height + gap) / bands - gap;
    // The largest scale across grows with the bands, the largest down
    // shrinks: the best count is where the two cross, or just before.
    // In parts of the aspect, which fit 64 bits for the whole picture.
    let (wide, high) = (u64::from(aspect.wide()), u64::from(aspect.high()));
    let across = |bands: u64| largest(width, band_width(bands) * wide);
    let down = |bands: u64| {
        let rows = u32::try_from(band_rows(bands)).expect("at most the rows of the frame");
        largest(rows, picture.height * high)
    };
    let scale = |bands: u64| across(bands).min(down(bands));
    let bands = match count {
        Some(count) => u64::from(count.get()).min(most),
        None => {
            // The fewest bands at which the scale across is at least the
            // scale down, or one more than there can be.
            let fewest = |from: u64, to: u64, enough: &dyn Fn(u64) -> bool| {
                let (mut low, mut high) = (from, to);
                while low < high {
                    let middle = low + (high - low) / 2;
                    if enough(middle) { high = middle } else { low = middle + 1 }
                }
                low
            };
            let crossing = fewest(1, most + 1, &|bands| across(bands) >= down(bands));
            if crossing > most || crossing > 1 && scale(crossing - 1) >= scale(crossing) {
                // Before the crossing the scale is the one across, which
                // grows with the bands but may stay put: the fewest that
                // reach the best.
                let best = scale(crossing - 1);
                fewest(1, crossing - 1, &|bands| across(bands) >= best)
            } else {
                crossing
            }
        }
    };
    let scale = scale(bands);
    let (horizontal, vertical) = (times(scale, aspect.wide()), times(scale, aspect.high()));
    let width_of_band = band_width(bands);
    // Fewer bands than asked for when the last would have no columns.
    let count = picture.width.div_ceil(width_of_band);
    let rows = vertical.scaled_length(picture.height);
    let rows = u64::try_from(rows).expect("a band fits the rows of the frame");
    let pitch = rows + gap;
    let across_band = horizontal.scaled_length(width_of_band);
    let across_band = u32::try_from(across_band).expect("a band fits the width of the frame");
    let column = anchor.across().before(u64::from(width - across_band));
    let column = u32::try_from(column).expect("inside the frame");
    let row = anchor.down().before(height - (count * pitch - gap));
    // Cut from the right, the first band is the short one.
    let lead = match anchor.across() {
        Edge::End => count * width_of_band - picture.width,
        Edge::Start | Edge::Middle => 0,
    };
    Frame {
        dimensions: frame,
        horizontal,
        vertical,
        origin: Position::new(
            Column::new(column),
            Row::new(u32::try_from(row).expect("inside the frame")),
        ),
        bands: Bands {
            count: NonZeroU32::new(u32::try_from(count).expect("at most the rows of the frame"))
                .expect("a picture with columns has a band"),
            width: NonZeroU64::new(width_of_band).expect("a band has columns"),
            // One band owns every row below its top: its gap is never seen.
            pitch: NonZeroU32::new(u32::try_from(pitch).unwrap_or(u32::MAX))
                .expect("a band has a row"),
        },
        lead: Lead { columns: lead, rows: 0 },
        skip: Skip::NONE,
    }
}

/// The largest scale at which `picture` pixels fit into `frame`: the
/// exact ratio below one, the largest whole factor from one on. Neither is
/// zero.
fn largest_fitting(frame: u32, picture: u64) -> ScaleRatio {
    let frame = u64::from(frame);
    let (numerator, denominator) =
        if frame >= picture { (frame / picture, 1) } else { (frame, picture) };
    ScaleRatio::new(numerator, denominator).expect("both sides have pixels")
}

/// The largest scale at which `picture` pixels fit into `frame` and every
/// output pixel stands for a whole number of them, or every pixel of the
/// picture for a whole number of output pixels.
fn largest_fitting_whole(frame: u32, picture: u64) -> ScaleRatio {
    let frame = u64::from(frame);
    let (numerator, denominator) =
        if frame >= picture { (frame / picture, 1) } else { (1, picture.div_ceil(frame)) };
    ScaleRatio::new(numerator, denominator).expect("both sides have pixels")
}

impl Frame {
    /// The picture of `picture` pixels at its own size, in a frame of
    /// exactly that size.
    #[must_use]
    pub const fn actual(picture: Dimensions) -> Self {
        Self {
            dimensions: picture,
            horizontal: ScaleRatio::ONE,
            vertical: ScaleRatio::ONE,
            origin: Position::ORIGIN,
            bands: Bands::ONE,
            lead: Lead::NONE,
            skip: Skip::NONE,
        }
    }

    /// A window onto a picture: `dimensions` output pixels showing the
    /// picture at `scale`, from the pixel `skip` names, in the frame's top
    /// left corner.
    ///
    /// Drawing it costs what it shows, not what the picture would cost at
    /// that scale: whatever lies before the window, or past it, is passed
    /// over with everything inside it.
    ///
    /// ```
    /// use lambda_diagram::{Dimensions, Frame, Height, ScaleRatio, ScaleRatios, Skip, Width};
    ///
    /// // Ten by ten pixels of a picture, from its column 4000 and row 30,
    /// // each drawn three output pixels a side.
    /// let size = Dimensions::new(Width::new(30), Height::new(30));
    /// let scale = ScaleRatios::uniform(ScaleRatio::new(3, 1).unwrap());
    /// let frame = Frame::window(size, scale, Skip { columns: 4000, rows: 30 });
    /// assert_eq!(frame.skip.columns, 4000);
    /// ```
    #[must_use]
    pub const fn window(dimensions: Dimensions, scale: ScaleRatios, skip: Skip) -> Self {
        Self {
            dimensions,
            horizontal: scale.horizontal,
            vertical: scale.vertical,
            origin: Position::ORIGIN,
            bands: Bands::ONE,
            lead: Lead::NONE,
            skip,
        }
    }

    /// This frame, made for a picture of `canvas` pixels, for a picture of
    /// `picture` pixels that is no larger on either axis, with the corner
    /// `anchor` names where that of the larger picture is: the frame of a
    /// run drawn at one size, for one of its pictures.
    ///
    /// The scale, the origin and the bands are kept. Cut into bands, the
    /// smaller picture is cut from the right when `anchor` names the
    /// right, so that its last band is full, and its bands take the first
    /// of the larger picture's, the last, or those in the middle, as the
    /// anchor names the top, the bottom or the centre.
    #[must_use]
    pub fn aligned(self, canvas: PictureSize, picture: PictureSize, anchor: Anchor) -> Self {
        let rows = anchor.down().before(canvas.height.saturating_sub(picture.height));
        let columns = if self.bands == Bands::ONE {
            anchor.across().before(canvas.width.saturating_sub(picture.width))
        } else {
            let (count, width) = (u64::from(self.bands.count.get()), self.bands.width.get());
            let own = picture.width.div_ceil(width).clamp(1, count);
            let short = match anchor.across() {
                Edge::End => own.saturating_mul(width).saturating_sub(picture.width),
                Edge::Start | Edge::Middle => 0,
            };
            anchor.down().before(count - own).saturating_mul(width).saturating_add(short)
        };
        Self { lead: Lead { columns, rows }, ..self }
    }
}
