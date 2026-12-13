//! Sizes of pictures.

use std::fmt;

use super::coordinate::{Column, Position, Row};
use super::scale::Scale;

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

    /// The rightmost column of a picture this wide, or `None` if it has no
    /// columns.
    #[must_use]
    pub const fn last_column(self) -> Option<Column> {
        match self.0.checked_sub(1) {
            Some(last) => Some(Column::new(last)),
            None => None,
        }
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

    /// The bottom row of a picture this high, or `None` if it has no rows.
    #[must_use]
    pub const fn last_row(self) -> Option<Row> {
        match self.0.checked_sub(1) {
            Some(last) => Some(Row::new(last)),
            None => None,
        }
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

    /// Whether the picture has no pixels: no columns, no rows, or neither.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.width.0 == 0 || self.height.0 == 0
    }

    /// Whether the pixel at `column` and `row` lies inside the picture.
    #[must_use]
    pub const fn contains(self, column: Column, row: Row) -> bool {
        column.get() < self.width.0 && row.get() < self.height.0
    }

    /// Whether a picture of size `inner` lies wholly inside this one when
    /// its top left corner is put at `origin`. A picture without pixels fits
    /// anywhere.
    #[must_use]
    pub const fn contains_picture(self, origin: Position, inner: Self) -> bool {
        inner.is_empty()
            || (origin.column.get() as u64 + inner.width.0 as u64 <= self.width.0 as u64
                && origin.row.get() as u64 + inner.height.0 as u64 <= self.height.0 as u64)
    }

    /// The size of the smallest picture that holds this one and `other`,
    /// each with its top left corner in the top left corner: as wide as the
    /// wider of the two and as high as the higher. It is the canvas on
    /// which either can be drawn.
    #[must_use]
    pub const fn enclosing(self, other: Self) -> Self {
        let width = if self.width.0 > other.width.0 { self.width } else { other.width };
        let height = if self.height.0 > other.height.0 { self.height } else { other.height };
        Self::new(width, height)
    }

    /// The size of the picture when every pixel becomes a rectangle of
    /// `scale` pixels, or `None` if a side of that picture is longer than
    /// `u32::MAX` pixels.
    #[must_use]
    pub const fn scaled_by(self, scale: Scale) -> Option<Self> {
        let width = self.width.0.checked_mul(scale.horizontal());
        match (width, self.height.0.checked_mul(scale.vertical())) {
            (Some(width), Some(height)) => Some(Self::new(Width(width), Height(height))),
            _ => None,
        }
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

    fn dimensions(width: u32, height: u32) -> Dimensions {
        Dimensions::new(Width::new(width), Height::new(height))
    }

    fn position(column: u32, row: u32) -> Position {
        Position::new(Column::new(column), Row::new(row))
    }

    #[test]
    fn the_pixel_count_is_width_times_height() {
        assert_eq!(dimensions(11, 9).pixel_count(), 99);
        assert_eq!(dimensions(11, 9).to_string(), "11 × 9");
        assert_eq!(Dimensions::default().pixel_count(), 0);
    }

    #[test]
    fn the_largest_picture_does_not_overflow_the_pixel_count() {
        let largest = dimensions(u32::MAX, u32::MAX);
        assert_eq!(largest.pixel_count(), u64::from(u32::MAX) * u64::from(u32::MAX));
    }

    #[test]
    fn a_picture_is_empty_when_either_side_is_zero() {
        assert!(dimensions(0, 0).is_empty());
        assert!(dimensions(0, 3).is_empty());
        assert!(dimensions(3, 0).is_empty());
        assert!(!dimensions(1, 1).is_empty());
    }

    #[test]
    fn the_last_column_and_row_are_one_less_than_the_size() {
        assert_eq!(Width::new(7).last_column(), Some(Column::new(6)));
        assert_eq!(Height::new(1).last_row(), Some(Row::new(0)));
        assert_eq!(Width::new(0).last_column(), None);
        assert_eq!(Height::new(0).last_row(), None);
    }

    #[test]
    fn a_picture_contains_exactly_the_pixels_below_its_width_and_height() {
        let picture = dimensions(3, 2);
        assert!(picture.contains(Column::new(0), Row::new(0)));
        assert!(picture.contains(Column::new(2), Row::new(1)));
        assert!(!picture.contains(Column::new(3), Row::new(1)));
        assert!(!picture.contains(Column::new(2), Row::new(2)));
        assert!(!Dimensions::default().contains(Column::new(0), Row::new(0)));
    }

    #[test]
    fn a_picture_contains_another_that_does_not_stick_out() {
        let canvas = dimensions(10, 6);
        assert!(canvas.contains_picture(Position::ORIGIN, canvas));
        assert!(canvas.contains_picture(position(7, 4), dimensions(3, 2)));
        assert!(!canvas.contains_picture(position(8, 4), dimensions(3, 2)));
        assert!(!canvas.contains_picture(position(7, 5), dimensions(3, 2)));
        assert!(!canvas.contains_picture(position(u32::MAX, 0), dimensions(1, 1)));
        // Nothing sticks out of a picture that has no pixels.
        assert!(canvas.contains_picture(position(99, 99), dimensions(0, 5)));
    }

    #[test]
    fn the_picture_that_encloses_two_is_as_wide_as_the_wider_and_as_high_as_the_higher() {
        assert_eq!(dimensions(11, 5).enclosing(dimensions(7, 9)), dimensions(11, 9));
        assert_eq!(dimensions(7, 9).enclosing(dimensions(11, 5)), dimensions(11, 9));
        assert_eq!(dimensions(3, 3).enclosing(dimensions(3, 3)), dimensions(3, 3));
        // A picture without pixels still has a width or a height to hold.
        assert_eq!(Dimensions::default().enclosing(dimensions(0, 4)), dimensions(0, 4));
        let largest = dimensions(u32::MAX, u32::MAX);
        assert_eq!(largest.enclosing(dimensions(1, 1)), largest);
        let enclosing = dimensions(11, 5).enclosing(dimensions(7, 9));
        for inner in [dimensions(11, 5), dimensions(7, 9)] {
            assert!(enclosing.contains_picture(Position::ORIGIN, inner));
        }
    }

    #[test]
    fn scaling_multiplies_both_sides() {
        let scale = |factor| Scale::new(factor).expect("a nonzero factor");
        assert_eq!(dimensions(3, 2).scaled_by(scale(5)), Some(dimensions(15, 10)));
        assert_eq!(dimensions(3, 2).scaled_by(Scale::ONE), Some(dimensions(3, 2)));
        assert_eq!(dimensions(0, 1).scaled_by(scale(u32::MAX)), Some(dimensions(0, u32::MAX)));
        assert_eq!(dimensions(3, 2).scaled_by(scale(u32::MAX / 2)), None);
        assert_eq!(dimensions(1, 65_536).scaled_by(scale(65_536)), None);
    }
}
