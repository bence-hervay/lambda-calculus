//! A display's picture as a screen: the cell of every pixel cut out of the
//! ribbon the diagram lays the rows out in, and put where the pixel is.

use std::fmt;

use std::num::NonZeroU32;

use lambda_diagram::{
    Bitmap, BitmapError, Column, Dimensions, FrameError, Grey, Greymap, Height, Pixel, PixelLimit,
    Row, Width,
};

use super::super::pixel::PixelSize;
use super::canvas::Shape;
use super::pixel_depth;
use super::read::{ReadError, check, row_slots};

/// A picture that cannot be cut into a screen.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ScreenError {
    /// The picture does not show a display of the size and shape asked for.
    Picture(ReadError),
    /// The screen has more pixels than the limit allows.
    Pixels(BitmapError),
    /// The greys of a screen averaged in boxes are more than the limit
    /// allows.
    Greys(FrameError),
}

impl fmt::Display for ScreenError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Picture(error) => error.fmt(formatter),
            Self::Pixels(error) => error.fmt(formatter),
            Self::Greys(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for ScreenError {}

impl From<ReadError> for ScreenError {
    fn from(error: ReadError) -> Self {
        Self::Picture(error)
    }
}

impl From<BitmapError> for ScreenError {
    fn from(error: BitmapError) -> Self {
        Self::Pixels(error)
    }
}

impl From<FrameError> for ScreenError {
    fn from(error: FrameError) -> Self {
        Self::Greys(error)
    }
}

/// The side of a pixel's cell on the screen: four picture columns a slot of
/// its pitch, its selector's and its own.
#[must_use]
pub fn cell_side(size: PixelSize) -> u32 {
    4 * size.pitch().0
}

/// The size of the screen of a display of pixels of `size` and `shape`, a
/// cell a pixel; `None` past the sides of a bitmap.
#[must_use]
pub fn screen_dimensions(size: PixelSize, shape: Shape) -> Option<Dimensions> {
    let side = cell_side(size);
    let width = shape.columns.checked_mul(side)?;
    let height = shape.rows.checked_mul(side)?;
    Some(Dimensions::new(Width::new(width), Height::new(height)))
}

/// The row of a display's picture at which every pixel's cell begins: four
/// rows above the line of the pixel's binder `p`. Its band is the one below
/// the binders of both tries and the pixel's `d`, and the line of band `b`
/// is row `2b`.
fn cell_top(shape: Shape) -> u32 {
    let own = pixel_depth(shape) + 1;
    2 * own - 4
}

/// The screen of a picture of a [`Display`](super::Display) of pixels of
/// `size` and `shape`: the square of [`cell_side`] picture pixels of every
/// pixel, from its selector and from four rows above its own binder, cut
/// out of the ribbon and put in the display's column and row, so that the
/// screen looks as the display is meant to.
///
/// # Errors
///
/// Fails if the picture is not one of a display of the size and shape, as
/// [`read`](super::read) checks it, or if the screen would hold more pixels
/// than `limit`.
pub fn screen(
    picture: &Bitmap,
    size: PixelSize,
    shape: Shape,
    limit: PixelLimit,
) -> Result<Bitmap, ScreenError> {
    check(picture, size, shape)?;
    // The picture is as wide as the display's slots, four columns each, so
    // the screen's sides, no wider and no higher, fit.
    let dimensions = screen_dimensions(size, shape).expect("no larger than the picture's width");
    let mut screen = Bitmap::new(dimensions, limit)?;
    let (side, top, slots) = (cell_side(size), cell_top(shape), row_slots(size, shape));
    let pitch = u64::from(size.pitch().0);
    for row in 0..shape.rows {
        for column in 0..shape.columns {
            let left = 4 * (u64::from(row) * slots + 1 + u64::from(column) * pitch);
            let left = u32::try_from(left).expect("a column of the picture");
            for y in 0..side {
                for x in 0..side {
                    let shown = picture.get(Column::new(left + x), Row::new(top + y));
                    if shown.is_some_and(Pixel::is_lit) {
                        let at = (Column::new(column * side + x), Row::new(row * side + y));
                        screen.set(at.0, at.1, Pixel::Lit);
                    }
                }
            }
        }
    }
    Ok(screen)
}

/// `screen` averaged in boxes of `side` pixels a side, a grey a box: the
/// share of its pixels that are lit, from black for none to white for all.
/// Boxes run from the top left; the pixels past the last whole box on the
/// right and at the bottom are left out. A side that divides a cell
/// ([`cell_side`]) gives every pixel of the display the same boxes.
///
/// # Errors
///
/// Fails, before allocating anything, if the greys would be more than
/// `limit` allows.
pub fn box_average(
    screen: &Bitmap,
    side: NonZeroU32,
    limit: PixelLimit,
) -> Result<Greymap, ScreenError> {
    let side = side.get();
    let dimensions = screen.dimensions();
    let (width, height) = (dimensions.width.get() / side, dimensions.height.get() / side);
    let mut greys = Greymap::new(Dimensions::new(Width::new(width), Height::new(height)), limit)?;
    let area = u64::from(side) * u64::from(side);
    for row in 0..height {
        for column in 0..width {
            let mut lit = 0u64;
            for y in 0..side {
                for x in 0..side {
                    let at = (Column::new(column * side + x), Row::new(row * side + y));
                    lit += u64::from(screen.get(at.0, at.1).is_some_and(Pixel::is_lit));
                }
            }
            let level = u8::try_from((255 * lit + area / 2) / area).expect("no more than 255");
            greys.set(Column::new(column), Row::new(row), Grey::new(level));
        }
    }
    Ok(greys)
}
