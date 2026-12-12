//! Column numbers.

use std::fmt;
use std::num::NonZeroU32;

/// The number of a column of a line of source text. The first character of
/// a line stands in column one, and columns count characters, not bytes.
///
/// A source text is shorter than 4 GiB, so the column of any character of
/// it fits.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct ColumnNumber(NonZeroU32);

impl ColumnNumber {
    /// The first column of a line.
    pub const FIRST: Self = Self(NonZeroU32::MIN);

    /// The column with this number.
    ///
    /// # Panics
    ///
    /// Panics if `number` is zero: columns are counted from one. Use
    /// [`ColumnNumber::try_new`] for a number that is not known to be one.
    #[must_use]
    pub const fn new(number: u32) -> Self {
        match Self::try_new(number) {
            Some(column) => column,
            None => panic!("columns are counted from one"),
        }
    }

    /// The column with this number, or `None` for zero: columns are counted
    /// from one.
    #[must_use]
    pub const fn try_new(number: u32) -> Option<Self> {
        match NonZeroU32::new(number) {
            Some(number) => Some(Self(number)),
            None => None,
        }
    }

    /// The number of the column, counted from one.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0.get()
    }

    /// The column after this one. The last column that can be numbered is
    /// its own successor, which no source text is long enough to notice.
    #[must_use]
    pub const fn next(self) -> Self {
        Self(self.0.saturating_add(1))
    }

    /// The column of a character with `characters` characters in front of
    /// it on its line. Saturates like [`next`](Self::next).
    pub(crate) fn after_characters(characters: usize) -> Self {
        let number = u32::try_from(characters).unwrap_or(u32::MAX).saturating_add(1);
        Self(NonZeroU32::new(number).unwrap_or(NonZeroU32::MIN))
    }
}

impl fmt::Display for ColumnNumber {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(formatter)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn columns_are_counted_from_one() {
        assert_eq!(ColumnNumber::FIRST.get(), 1);
        assert_eq!(ColumnNumber::new(1), ColumnNumber::FIRST);
        assert_eq!(ColumnNumber::new(7).get(), 7);
        assert_eq!(ColumnNumber::try_new(0), None);
        assert_eq!(ColumnNumber::try_new(1), Some(ColumnNumber::FIRST));
        assert_eq!(ColumnNumber::try_new(u32::MAX).map(ColumnNumber::get), Some(u32::MAX));
        assert_eq!(ColumnNumber::FIRST.next(), ColumnNumber::new(2));
        assert_eq!(ColumnNumber::new(12).to_string(), "12");
        assert!(ColumnNumber::FIRST < ColumnNumber::FIRST.next());
    }

    #[test]
    #[should_panic(expected = "columns are counted from one")]
    fn there_is_no_column_zero() {
        let _ = ColumnNumber::new(0);
    }

    #[test]
    fn the_last_column_number_is_its_own_successor() {
        let last = ColumnNumber::new(u32::MAX);
        assert_eq!(last.next(), last);
        assert_eq!(ColumnNumber::after_characters(0), ColumnNumber::FIRST);
        assert_eq!(ColumnNumber::after_characters(41).get(), 42);
        assert_eq!(ColumnNumber::after_characters(u32::MAX as usize - 1), last);
        assert_eq!(ColumnNumber::after_characters(u32::MAX as usize), last);
        assert_eq!(ColumnNumber::after_characters(usize::MAX), last);
    }

    #[test]
    fn a_column_number_is_as_small_as_the_integer_it_wraps() {
        assert_eq!(size_of::<ColumnNumber>(), size_of::<u32>());
        assert_eq!(size_of::<Option<ColumnNumber>>(), size_of::<u32>());
    }
}
