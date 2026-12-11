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
    fn the_newtypes_cost_nothing() {
        assert_eq!(size_of::<Column>(), size_of::<u32>());
        assert_eq!(size_of::<Row>(), size_of::<u32>());
    }
}
