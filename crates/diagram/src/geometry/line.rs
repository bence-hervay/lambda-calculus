//! Straight lines, one pixel wide.

use std::fmt;

use super::coordinate::{Column, Position, Row};
use super::dimensions::Dimensions;

/// The two directions a line can run in.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Orientation {
    /// Along a row.
    Horizontal,
    /// Along a column.
    Vertical,
}

/// A straight run of pixels, one pixel wide. Both ends are included: a line
/// from column 2 to column 5 covers four pixels.
///
/// Every line of a diagram has its ends in order (`left <= right`,
/// `top <= bottom`) and covers at least two pixels. A line built by hand with
/// its ends the wrong way round covers nothing.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Line {
    /// The pixels of `row` from column `left` to column `right`.
    Horizontal {
        /// The row the line runs along.
        row: Row,
        /// The leftmost pixel of the line.
        left: Column,
        /// The rightmost pixel of the line.
        right: Column,
    },
    /// The pixels of `column` from row `top` to row `bottom`.
    Vertical {
        /// The column the line runs along.
        column: Column,
        /// The topmost pixel of the line.
        top: Row,
        /// The bottommost pixel of the line.
        bottom: Row,
    },
}

impl Orientation {
    /// Both orientations.
    pub const ALL: [Self; 2] = [Self::Horizontal, Self::Vertical];

    /// A stable, machine-readable name: `horizontal` or `vertical`.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Horizontal => "horizontal",
            Self::Vertical => "vertical",
        }
    }
}

impl fmt::Display for Orientation {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

impl Line {
    /// The direction the line runs in.
    #[must_use]
    pub const fn orientation(self) -> Orientation {
        match self {
            Self::Horizontal { .. } => Orientation::Horizontal,
            Self::Vertical { .. } => Orientation::Vertical,
        }
    }

    /// The number of pixels the line covers.
    #[must_use]
    pub const fn pixel_count(self) -> u64 {
        let (first, last) = match self {
            Self::Horizontal { left, right, .. } => (left.get(), right.get()),
            Self::Vertical { top, bottom, .. } => (top.get(), bottom.get()),
        };
        if first <= last { (last - first) as u64 + 1 } else { 0 }
    }

    /// Whether the line covers the pixel at `column` and `row`.
    #[must_use]
    pub const fn covers(self, column: Column, row: Row) -> bool {
        match self {
            Self::Horizontal { row: own, left, right } => {
                row.get() == own.get() && left.get() <= column.get() && column.get() <= right.get()
            }
            Self::Vertical { column: own, top, bottom } => {
                column.get() == own.get() && top.get() <= row.get() && row.get() <= bottom.get()
            }
        }
    }

    /// Whether every pixel of the line lies inside a picture of the given
    /// size. A line that covers nothing lies inside every picture.
    #[must_use]
    pub const fn is_within(self, dimensions: Dimensions) -> bool {
        if self.pixel_count() == 0 {
            return true;
        }
        match self {
            Self::Horizontal { row, right, .. } => dimensions.contains(right, row),
            Self::Vertical { column, bottom, .. } => dimensions.contains(column, bottom),
        }
    }

    /// The same line in a picture whose top left corner is at `origin` of
    /// the picture the result is drawn in: moved right by the column of
    /// `origin` and down by its row.
    ///
    /// # Panics
    ///
    /// Panics if the moved line would leave the coordinate range.
    #[must_use]
    pub const fn translated(self, origin: Position) -> Self {
        let (right, down) = (origin.column.get(), origin.row.get());
        match self {
            Self::Horizontal { row, left, right: end } => Self::Horizontal {
                row: row.down_by(down),
                left: left.right_by(right),
                right: end.right_by(right),
            },
            Self::Vertical { column, top, bottom } => Self::Vertical {
                column: column.right_by(right),
                top: top.down_by(down),
                bottom: bottom.down_by(down),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{Height, Width};

    fn horizontal(row: u32, left: u32, right: u32) -> Line {
        Line::Horizontal { row: Row::new(row), left: Column::new(left), right: Column::new(right) }
    }

    fn vertical(column: u32, top: u32, bottom: u32) -> Line {
        Line::Vertical { column: Column::new(column), top: Row::new(top), bottom: Row::new(bottom) }
    }

    #[test]
    fn both_ends_count_as_covered() {
        assert_eq!(horizontal(0, 2, 5).pixel_count(), 4);
        assert_eq!(vertical(1, 3, 3).pixel_count(), 1);
        assert_eq!(horizontal(0, 0, u32::MAX).pixel_count(), 1 << 32);
    }

    #[test]
    fn a_line_with_its_ends_reversed_covers_nothing() {
        assert_eq!(horizontal(0, 5, 2).pixel_count(), 0);
        assert_eq!(vertical(0, 1, 0).pixel_count(), 0);
        assert!(!horizontal(0, 5, 2).covers(Column::new(3), Row::new(0)));
        assert!(horizontal(9, 5, 2).is_within(Dimensions::default()));
    }

    #[test]
    fn coverage_is_the_run_between_the_ends_and_nothing_else() {
        let line = horizontal(4, 2, 5);
        let covered: Vec<u32> =
            (0..8).filter(|&column| line.covers(Column::new(column), Row::new(4))).collect();
        assert_eq!(covered, [2, 3, 4, 5]);
        assert!(!line.covers(Column::new(3), Row::new(3)));

        let line = vertical(4, 2, 5);
        let covered: Vec<u32> =
            (0..8).filter(|&row| line.covers(Column::new(4), Row::new(row))).collect();
        assert_eq!(covered, [2, 3, 4, 5]);
        assert!(!line.covers(Column::new(5), Row::new(3)));
    }

    #[test]
    fn a_line_is_within_a_picture_when_its_far_end_is() {
        let dimensions = Dimensions::new(Width::new(6), Height::new(5));
        assert!(horizontal(4, 0, 5).is_within(dimensions));
        assert!(!horizontal(4, 0, 6).is_within(dimensions));
        assert!(!horizontal(5, 0, 5).is_within(dimensions));
        assert!(vertical(5, 0, 4).is_within(dimensions));
        assert!(!vertical(5, 0, 5).is_within(dimensions));
        assert!(!vertical(6, 0, 4).is_within(dimensions));
    }

    #[test]
    fn a_line_knows_which_way_it_runs() {
        assert_eq!(horizontal(0, 0, 1).orientation(), Orientation::Horizontal);
        assert_eq!(vertical(0, 0, 1).orientation(), Orientation::Vertical);
        assert_eq!(Orientation::Horizontal.to_string(), "horizontal");
        assert_eq!(Orientation::ALL.map(Orientation::name), ["horizontal", "vertical"]);
    }

    #[test]
    fn translating_moves_every_pixel_by_the_origin() {
        let origin = Position::new(Column::new(10), Row::new(100));
        assert_eq!(horizontal(4, 2, 5).translated(origin), horizontal(104, 12, 15));
        assert_eq!(vertical(4, 2, 5).translated(origin), vertical(14, 102, 105));
        assert_eq!(vertical(4, 2, 5).translated(Position::ORIGIN), vertical(4, 2, 5));
    }

    #[test]
    #[should_panic(expected = "beyond the coordinate range")]
    fn translating_past_the_coordinate_range_panics() {
        let origin = Position::new(Column::new(u32::MAX), Row::new(0));
        let _ = horizontal(0, 0, 1).translated(origin);
    }
}
