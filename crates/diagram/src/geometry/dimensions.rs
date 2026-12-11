//! Sizes of pictures.

use std::fmt;

use super::coordinate::{Column, Row};

/// A number of pixel columns.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default)]
pub struct Width(u32);

/// A number of pixel rows.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default)]
pub struct Height(u32);

/// The size of a picture in pixels.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct Dimensions {
    /// The number of pixel columns.
    pub width: Width,
    /// The number of pixel rows.
    pub height: Height,
}

impl Width {
    /// A width of `pixels` columns.
    #[must_use]
    pub const fn new(pixels: u32) -> Self {
        Self(pixels)
    }

    /// The number of columns.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }
}

impl Height {
    /// A height of `pixels` rows.
    #[must_use]
    pub const fn new(pixels: u32) -> Self {
        Self(pixels)
    }

    /// The number of rows.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }
}

impl Dimensions {
    /// The size of a picture `width` columns wide and `height` rows high.
    #[must_use]
    pub const fn new(width: Width, height: Height) -> Self {
        Self { width, height }
    }

    /// The number of pixels in the picture. Cannot overflow: both sides are
    /// below 2³².
    #[must_use]
    pub const fn pixel_count(self) -> u64 {
        self.width.0 as u64 * self.height.0 as u64
    }

    /// Whether the pixel at `column` and `row` lies inside the picture.
    #[must_use]
    pub const fn contains(self, column: Column, row: Row) -> bool {
        column.get() < self.width.0 && row.get() < self.height.0
    }
}

impl fmt::Display for Width {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(formatter)
    }
}

impl fmt::Display for Height {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(formatter)
    }
}

/// Width first, as in `640 × 480`.
impl fmt::Display for Dimensions {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{} × {}", self.width, self.height)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_pixel_count_is_width_times_height() {
        let dimensions = Dimensions::new(Width::new(11), Height::new(9));
        assert_eq!(dimensions.pixel_count(), 99);
        assert_eq!(dimensions.to_string(), "11 × 9");
        assert_eq!(Dimensions::default().pixel_count(), 0);
    }

    #[test]
    fn the_largest_picture_does_not_overflow_the_pixel_count() {
        let dimensions = Dimensions::new(Width::new(u32::MAX), Height::new(u32::MAX));
        assert_eq!(dimensions.pixel_count(), u64::from(u32::MAX) * u64::from(u32::MAX));
    }

    #[test]
    fn a_picture_contains_exactly_the_pixels_below_its_width_and_height() {
        let dimensions = Dimensions::new(Width::new(3), Height::new(2));
        assert!(dimensions.contains(Column::new(0), Row::new(0)));
        assert!(dimensions.contains(Column::new(2), Row::new(1)));
        assert!(!dimensions.contains(Column::new(3), Row::new(1)));
        assert!(!dimensions.contains(Column::new(2), Row::new(2)));
        assert!(!Dimensions::default().contains(Column::new(0), Row::new(0)));
    }
}
