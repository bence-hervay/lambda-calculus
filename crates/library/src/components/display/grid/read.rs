//! Reading a display back from its picture.

use std::fmt;

use lambda_diagram::{Bitmap, Column, Row};

use super::super::pixel::{PixelSize, Shade, Slot};
use super::canvas::{Canvas, Position, Shape};
use super::pixel_depth;

/// A picture that does not show a display of the size and shape asked for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ReadError {
    /// The picture is not as wide as the display.
    Width {
        /// The display's width.
        expected: u32,
        /// The picture's.
        found: u32,
    },
    /// The picture ends above the pixels' texture.
    Height {
        /// The rows down to the last band of the texture.
        needed: u32,
        /// The picture's.
        found: u32,
    },
    /// A pixel whose texture differs from one band to another.
    Uneven {
        /// The pixel.
        position: Position,
        /// The first band that differs from the one above.
        band: u32,
    },
    /// A pixel whose texture is not that of any shade.
    Unknown {
        /// The pixel.
        position: Position,
    },
}

impl fmt::Display for ReadError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Width { expected, found } => {
                write!(formatter, "the picture is {found} pixels wide; the display is {expected}")
            }
            Self::Height { needed, found } => write!(
                formatter,
                "the picture is {found} pixels high; the pixels' texture reaches {needed}"
            ),
            Self::Uneven { position, band } => {
                write!(formatter, "the pixel at {position} changes its texture at band {band}")
            }
            Self::Unknown { position } => {
                write!(formatter, "the pixel at {position} shows no shade")
            }
        }
    }
}

impl std::error::Error for ReadError {}

/// The bands of a display of `shape` in which every pixel draws its texture.
pub(crate) fn texture_bands(size: PixelSize, shape: Shape) -> std::ops::RangeInclusive<u32> {
    // A pixel drawn alone has its root, free, above it; in a display the
    // root is the display's, and every binder down to the pixel lies between.
    let above = pixel_depth(shape);
    let own = size.texture_bands();
    own.start() + above..=own.end() + above
}

/// The slots one row of the display takes: its selector, and a pitch a pixel.
pub(crate) fn row_slots(size: PixelSize, shape: Shape) -> u64 {
    1 + u64::from(shape.columns) * u64::from(size.pitch().0)
}

/// Whether `picture` has the width of a display of pixels of `size` and
/// `shape`, and the height of its pixels' texture.
pub(crate) fn check(picture: &Bitmap, size: PixelSize, shape: Shape) -> Result<(), ReadError> {
    let dimensions = picture.dimensions();
    let slots = u64::from(shape.rows) * row_slots(size, shape);
    let expected = u32::try_from(4 * slots - 1).unwrap_or(u32::MAX);
    let found = dimensions.width.get();
    if found != expected {
        return Err(ReadError::Width { expected, found });
    }
    let needed = 2 * texture_bands(size, shape).end() + 1;
    if dimensions.height.get() < needed {
        return Err(ReadError::Height { needed, found: dimensions.height.get() });
    }
    Ok(())
}

/// The canvas a picture of a [`Display`](super::Display) of pixels of `size`
/// and `shape` shows, read from the slots in the bands of its texture.
///
/// Every pixel's slots are read in every band of the texture, from the
/// columns the display puts it in; they must agree, and make the pattern of
/// a shade.
///
/// # Errors
///
/// Fails if the picture has not the display's width or not the height of
/// its texture, or if a pixel's texture changes from band to band or is not
/// a shade's.
pub fn read(picture: &Bitmap, size: PixelSize, shape: Shape) -> Result<Canvas, ReadError> {
    check(picture, size, shape)?;
    let bands = texture_bands(size, shape);
    let lit = |column: u64, row: u32| {
        u32::try_from(column).is_ok_and(|column| {
            picture
                .get(Column::new(column), Row::new(row))
                .is_some_and(lambda_diagram::Pixel::is_lit)
        })
    };
    let own = size.slots().0;
    let mut shades = Vec::with_capacity(usize::try_from(shape.pixels()).unwrap_or(0));
    for row in 0..shape.rows {
        for column in 0..shape.columns {
            let position = Position { column, row };
            let first = u64::from(row) * row_slots(size, shape)
                + 1
                + u64::from(column) * u64::from(size.pitch().0)
                + 1;
            let mut pattern: Option<Vec<Slot>> = None;
            for band in bands.clone() {
                let (upper, lower) = (2 * band - 1, 2 * band);
                let shown: Vec<Slot> = (0..u64::from(own))
                    .map(|slot| {
                        let left = 4 * (first + slot);
                        let stem = lit(left + 1, upper);
                        let lined = lit(left, lower) && lit(left + 2, lower);
                        match (lined, stem, lit(left + 3, lower)) {
                            (true, true, true) => Slot::LinedStem,
                            (true, true, false) => Slot::Bar,
                            (true, false, _) => Slot::Lined,
                            (false, true, _) => Slot::Stem,
                            (false, false, _) => Slot::Dark,
                        }
                    })
                    .collect();
                match &pattern {
                    Some(above) if *above != shown => {
                        return Err(ReadError::Uneven { position, band });
                    }
                    Some(_) => {}
                    None => pattern = Some(shown),
                }
            }
            let mut pattern = pattern.unwrap_or_default();
            pattern.insert(0, Slot::Stem);
            let shade = shade_of(size, &pattern).ok_or(ReadError::Unknown { position })?;
            shades.push(shade);
        }
    }
    Canvas::new(shape, shades)
        .map_err(|_| ReadError::Unknown { position: Position { column: 0, row: 0 } })
}

/// The shade whose pattern is `pattern`, if there is one.
fn shade_of(size: PixelSize, pattern: &[Slot]) -> Option<Shade> {
    let marks = pattern.iter().filter(|&&slot| slot == Slot::Bar).count();
    let lined = pattern.iter().filter(|slot| matches!(slot, Slot::Lined | Slot::LinedStem)).count();
    let stems = pattern.iter().filter(|&&slot| slot == Slot::LinedStem).count();
    let shade = Shade::new(
        size,
        u32::try_from(marks).ok()?,
        u32::try_from(lined).ok()?,
        u32::try_from(stems).ok()?,
    )
    .ok()?;
    (shade.pattern() == pattern).then_some(shade)
}
