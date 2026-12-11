//! Positions of pixels.

use std::fmt;

/// A pixel column, counted from the left edge of the picture. The leftmost
/// column is `0`.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default)]
pub struct Column(u32);

/// A pixel row, counted from the top edge of the picture. The topmost row is
/// `0`.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default)]
pub struct Row(u32);

/// One pixel of a picture: where a column and a row meet. Also the place of
/// the top left corner of one picture inside another.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct Position {
    /// The column of the pixel.
    pub column: Column,
    /// The row of the pixel.
    pub row: Row,
}

impl Column {
    /// The column `value` pixels to the right of the left edge.
    #[must_use]
    pub const fn new(value: u32) -> Self {
        Self(value)
    }

    /// The number of pixels to the left of this column.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }

    /// The column `pixels` to the right of this one.
    ///
    /// # Panics
    ///
    /// Panics if there is no such column: columns end at `u32::MAX`.
    #[must_use]
    pub const fn right_by(self, pixels: u32) -> Self {
        Self(self.0.checked_add(pixels).expect("the column lies beyond the coordinate range"))
    }
}

impl Row {
    /// The row `value` pixels below the top edge.
    #[must_use]
    pub const fn new(value: u32) -> Self {
        Self(value)
    }

    /// The number of pixels above this row.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }

    /// The row `pixels` below this one.
    ///
    /// # Panics
    ///
    /// Panics if there is no such row: rows end at `u32::MAX`.
    #[must_use]
    pub const fn down_by(self, pixels: u32) -> Self {
        Self(self.0.checked_add(pixels).expect("the row lies beyond the coordinate range"))
    }
}

impl Position {
    /// The top left pixel.
    pub const ORIGIN: Self = Self::new(Column::new(0), Row::new(0));

    /// The pixel where `column` and `row` meet.
    #[must_use]
    pub const fn new(column: Column, row: Row) -> Self {
        Self { column, row }
    }
}

impl fmt::Display for Column {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(formatter)
    }
}

impl fmt::Display for Row {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(formatter)
    }
}

/// Column first, as in "column 3 of row 5".
impl fmt::Display for Position {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "column {} of row {}", self.column, self.row)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coordinates_read_back_as_written_and_order_by_position() {
        assert_eq!(Column::new(7).get(), 7);
        assert_eq!(Row::new(9).get(), 9);
        assert!(Column::new(1) < Column::new(2));
        assert!(Row::new(3) > Row::new(2));
        assert_eq!(Column::default(), Column::new(0));
        assert_eq!(Row::default(), Row::new(0));
        assert_eq!(format!("{} {}", Column::new(4), Row::new(5)), "4 5");
    }

    #[test]
    fn coordinates_move_by_whole_pixels() {
        assert_eq!(Column::new(7).right_by(5), Column::new(12));
        assert_eq!(Row::new(7).down_by(0), Row::new(7));
        assert_eq!(Column::new(1).right_by(u32::MAX - 1), Column::new(u32::MAX));
    }

    #[test]
    #[should_panic(expected = "the column lies beyond the coordinate range")]
    fn there_is_no_column_past_the_last() {
        let _ = Column::new(1).right_by(u32::MAX);
    }

    #[test]
    #[should_panic(expected = "the row lies beyond the coordinate range")]
    fn there_is_no_row_past_the_last() {
        let _ = Row::new(u32::MAX).down_by(1);
    }

    #[test]
    fn a_position_is_a_column_and_a_row() {
        let position = Position::new(Column::new(3), Row::new(5));
        assert_eq!((position.column, position.row), (Column::new(3), Row::new(5)));
        assert_eq!(position.to_string(), "column 3 of row 5");
        assert_eq!(Position::ORIGIN, Position::default());
    }

    #[test]
    fn the_newtypes_cost_nothing() {
        assert_eq!(size_of::<Column>(), size_of::<u32>());
        assert_eq!(size_of::<Row>(), size_of::<u32>());
        assert_eq!(size_of::<Position>(), 2 * size_of::<u32>());
    }
}
