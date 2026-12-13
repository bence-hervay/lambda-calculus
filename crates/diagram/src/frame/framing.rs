//! Where a picture goes in a frame, and at what scale.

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
}

/// A frame and where a picture lies in it: everything that decides which
/// output pixel stands for which part of the picture.
///
/// The output pixel in column `X` and row `Y` stands for the box of the
/// picture from `(X − origin.column) / horizontal` to
/// `(X − origin.column + 1) / horizontal` across and likewise down, in
/// pixels of the picture, which need not be whole. A frame may cut the
/// picture off: what falls outside it is not drawn.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Frame {
    /// The size of the frame in output pixels.
    pub dimensions: Dimensions,
    /// Output pixels per pixel of the picture, across.
    pub horizontal: ScaleRatio,
    /// Output pixels per pixel of the picture, down.
    pub vertical: ScaleRatio,
    /// The output pixel in which the top left corner of the picture lies.
    pub origin: Position,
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
    /// # Errors
    ///
    /// Fails if the framing is `Scaled` and the scaled picture would be
    /// wider or higher than `u32::MAX` pixels.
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
                    }),
                    _ => Err(FrameError::TooLarge { picture, scale }),
                }
            }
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
        return Frame {
            dimensions: frame,
            horizontal: ScaleRatio::ONE,
            vertical: ScaleRatio::ONE,
            origin: Position::ORIGIN,
        };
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
        }
    };
    let exact = centred(largest_fitting);
    if is_countable(picture, exact) { exact } else { centred(largest_fitting_whole) }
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
        }
    }
}
