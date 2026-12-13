//! Where a picture goes in a frame, and at what scale.

use std::num::{NonZeroU32, NonZeroU64};

use super::bands::Bands;
use super::error::{FrameError, is_countable};
use crate::geometry::{Column, Dimensions, Height, PictureSize, Position, Row, ScaleRatio, Width};

/// What frame a picture is drawn into, as a caller asks for it.
///
/// Turned into a [`Frame`] by [`frame`](Self::frame) once the size of the
/// picture is known.
///
/// | framing   | the frame is        | the scale                                  | the picture |
/// |-----------|---------------------|--------------------------------------------|-------------|
/// | `Fit`     | the size given      | one for both axes, the largest that fits   | centred     |
/// | `Stretch` | the size given      | one for each axis, the largest that fits   | centred     |
/// | `Scaled`  | the picture, scaled | the ratio given                            | at the corner |
/// | `Bands`   | the size given      | one for both axes, the largest at which the bands fit | centred |
///
/// For `Fit` and `Stretch` the largest scale that fits is the exact ratio
/// of the sides when the picture is larger than the frame, and **the
/// largest whole factor** when it is not: a picture smaller than its frame
/// is enlarged so that every one of its pixels becomes a square of whole
/// output pixels, and centred. A whole factor keeps a line of the picture
/// one sharp line; at a fraction above one, lines would come out one or
/// two pixels wide, with grey edges.
///
/// What the scaled picture leaves of the frame is background. Centring
/// rounds down: an odd number of spare pixels leaves one more on the right
/// or at the bottom.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Framing {
    /// A frame of the given size, the picture fitted inside it with its
    /// proportions kept.
    Fit(Dimensions),
    /// A frame of the given size, the picture stretched to fill as much of
    /// it as each axis allows on its own. A diagram of a large computation
    /// is far wider than high, and kept in proportion it would be a thin
    /// line across the frame.
    Stretch(Dimensions),
    /// The picture at the given scale on both axes, in a frame just large
    /// enough for it.
    Scaled(ScaleRatio),
    /// A frame of the given size, the picture cut into [`Bands`] of equal
    /// width, stacked top to bottom like the lines of a text with `gap`
    /// empty output rows between one and the next, all at one scale on
    /// both axes: the largest at which they fit. So a picture far wider
    /// than high can fill the frame with its proportions kept.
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
    },
}

/// A frame and where a picture lies in it: everything that decides which
/// output pixel stands for which part of the picture.
///
/// The output pixel in column `X` and row `Y` stands for the box of the
/// picture from `(X − origin.column) / horizontal` to
/// `(X − origin.column + 1) / horizontal` across and likewise down, in
/// pixels of the picture, which need not be whole. A frame may cut the
/// picture off: what falls outside it is not drawn. A picture cut into
/// [`Bands`] is drawn so band by band, each with the origin of its own.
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
}

impl Framing {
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
    /// let frame = Framing::Fit(size(1920, 1080)).frame(size(4_000_000, 30_000))?;
    /// assert_eq!(frame.horizontal, ScaleRatio::new(1920, 4_000_000).unwrap());
    /// assert_eq!(frame.vertical, frame.horizontal);
    /// // 15 rows high, in the middle.
    /// assert_eq!(frame.origin, Position::new(Column::new(0), Row::new(532)));
    ///
    /// // A small picture is enlarged by a whole factor.
    /// let frame = Framing::Fit(size(100, 100)).frame(size(11, 9))?;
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
    /// let bands = Framing::Bands { frame: size(1920, 1080), count: None, gap: Height::new(4) };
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
    /// # Errors
    ///
    /// Fails if the framing is `Scaled` and the scaled picture would be
    /// wider or higher than `u32::MAX` pixels, and if it is `Bands` with
    /// more bands than the frame holds rows for, one each and the gaps
    /// between them.
    pub fn frame(self, picture: impl Into<PictureSize>) -> Result<Frame, FrameError> {
        let picture = picture.into();
        match self {
            Self::Fit(frame) => Ok(fitted(frame, picture, |across, down| {
                let both = across.min(down);
                (both, both)
            })),
            Self::Stretch(frame) => Ok(fitted(frame, picture, |across, down| (across, down))),
            Self::Scaled(scale) => {
                let width = u32::try_from(scale.scaled_length(picture.width));
                let height = u32::try_from(scale.scaled_length(picture.height));
                match (width, height) {
                    (Ok(width), Ok(height)) => Ok(Frame {
                        dimensions: Dimensions::new(Width::new(width), Height::new(height)),
                        horizontal: scale,
                        vertical: scale,
                        origin: Position::ORIGIN,
                        bands: Bands::ONE,
                    }),
                    _ => Err(FrameError::TooLarge { picture, scale }),
                }
            }
            Self::Bands { frame, count, gap } => banded(frame, picture, count, gap),
        }
    }
}

/// The frame of the given size with the picture centred in it, at the
/// scales `choose` makes of the largest that fit each axis.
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
    choose: impl Fn(ScaleRatio, ScaleRatio) -> (ScaleRatio, ScaleRatio),
) -> Frame {
    if picture.is_empty() || frame.is_empty() {
        return Frame { dimensions: frame, ..Frame::actual(frame) };
    }
    let centred = |largest: fn(u32, u64) -> ScaleRatio| {
        let across = largest(frame.width.get(), picture.width);
        let down = largest(frame.height.get(), picture.height);
        let (horizontal, vertical) = choose(across, down);
        let spare = |frame: u32, picture: u64, scale: ScaleRatio| {
            let scaled = scale.scaled_length(picture);
            // Each scale is at most the ratio of the sides on its axis.
            let scaled = u32::try_from(scaled).expect("the scaled picture fits the frame");
            (frame - scaled) / 2
        };
        let column = spare(frame.width.get(), picture.width, horizontal);
        let row = spare(frame.height.get(), picture.height, vertical);
        Frame {
            dimensions: frame,
            horizontal,
            vertical,
            origin: Position::new(Column::new(column), Row::new(row)),
            bands: Bands::ONE,
        }
    };
    let exact = centred(largest_fitting);
    if is_countable(picture, exact) { exact } else { centred(largest_fitting_whole) }
}

/// The frame of the given size with the picture cut into `count` bands, or
/// into the number that makes them largest, `gap` rows apart, at the
/// largest scale at which they fit, and centred. As for [`fitted`], the
/// scale is exact unless 64 bits cannot count the cells it makes.
fn banded(
    frame: Dimensions,
    picture: PictureSize,
    count: Option<NonZeroU32>,
    gap: Height,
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
    let exact = cut(frame, picture, count, gap, largest_fitting);
    Ok(if is_countable(picture, exact) {
        exact
    } else {
        cut(frame, picture, count, gap, largest_fitting_whole)
    })
}

/// The frame [`banded`] makes, with `largest` for the largest scale that
/// fits a side of the picture into one of the frame. The count, if given,
/// fits.
fn cut(
    frame: Dimensions,
    picture: PictureSize,
    count: Option<NonZeroU32>,
    gap: Height,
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
    let across = |bands: u64| largest(width, band_width(bands));
    let down = |bands: u64| {
        let rows = u32::try_from(band_rows(bands)).expect("at most the rows of the frame");
        largest(rows, picture.height)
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
    let width_of_band = band_width(bands);
    // Fewer bands than asked for when the last would have no columns.
    let count = picture.width.div_ceil(width_of_band);
    let rows = scale.scaled_length(picture.height);
    let rows = u64::try_from(rows).expect("a band fits the rows of the frame");
    let pitch = rows + gap;
    let across_band = scale.scaled_length(width_of_band);
    let across_band = u32::try_from(across_band).expect("a band fits the width of the frame");
    let column = (width - across_band) / 2;
    let row = (height - (count * pitch - gap)) / 2;
    Frame {
        dimensions: frame,
        horizontal: scale,
        vertical: scale,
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
        }
    }
}
