//! The size of a picture that is never built.

use std::fmt;

use super::dimensions::Dimensions;

/// How many pixels wide and high a picture is, in counts wide enough for
/// a picture that is only ever drawn at a reduced scale.
///
/// A picture that is built has [`Dimensions`], at most `u32::MAX` pixels a
/// side, because that is as far as its columns and rows are numbered. One
/// drawn into a [frame](mod@crate::frame) is only measured: a list of a
/// billion numerals is four billion pixels across and still fits a frame
/// of 1920 × 1080. The width saturates, `u64::MAX` meaning at least that
/// many, and is refused as a picture positions cannot be counted in.
///
/// ```
/// use lambda_diagram::{Dimensions, Height, PictureSize, Width};
///
/// let size = PictureSize::from(Dimensions::new(Width::new(11), Height::new(9)));
/// assert_eq!(size, PictureSize { width: 11, height: 9 });
/// assert_eq!(size.to_string(), "11 × 9");
/// assert_eq!(PictureSize { width: u64::MAX, height: 3 }.to_string(), "at least 18446744073709551615 × 3");
/// ```
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct PictureSize {
    /// The width in pixels. Saturating.
    pub width: u64,
    /// The height in pixels.
    pub height: u64,
}

impl PictureSize {
    /// Whether the picture has no pixels.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.width == 0 || self.height == 0
    }

    /// The size of the smallest picture that holds this one and `other`,
    /// each with its top left corner in the top left corner, as
    /// [`Dimensions::enclosing`] says.
    #[must_use]
    pub const fn enclosing(self, other: Self) -> Self {
        Self {
            width: if self.width > other.width { self.width } else { other.width },
            height: if self.height > other.height { self.height } else { other.height },
        }
    }

    /// Whether a picture of size `inner` lies wholly inside this one when
    /// both have their top left corner in the same place. A picture
    /// without pixels lies inside any.
    #[must_use]
    pub const fn holds(self, inner: Self) -> bool {
        inner.is_empty() || (inner.width <= self.width && inner.height <= self.height)
    }
}

impl From<Dimensions> for PictureSize {
    fn from(dimensions: Dimensions) -> Self {
        Self {
            width: u64::from(dimensions.width.get()),
            height: u64::from(dimensions.height.get()),
        }
    }
}

/// Width first, as in `640 × 480`, a saturated width as `at least` it.
impl fmt::Display for PictureSize {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.width == u64::MAX {
            formatter.write_str("at least ")?;
        }
        write!(formatter, "{} × {}", self.width, self.height)
    }
}
