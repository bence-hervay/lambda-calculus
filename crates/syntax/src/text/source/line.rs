//! Line numbers.

use std::fmt;
use std::num::NonZeroU32;

/// The number of a line of a source text. The first line is line one.
///
/// A source text is shorter than 4 GiB, so the number of any line that has
/// something on it fits.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct LineNumber(NonZeroU32);

impl LineNumber {
    /// The first line of a text.
    pub const FIRST: Self = Self(NonZeroU32::MIN);

    /// The line with this number.
    ///
    /// # Panics
    ///
    /// Panics if `number` is zero: lines are counted from one. Use
    /// [`LineNumber::try_new`] for a number that is not known to be one.
    #[must_use]
    pub const fn new(number: u32) -> Self {
        match Self::try_new(number) {
            Some(line) => line,
            None => panic!("lines are counted from one"),
        }
    }

    /// The line with this number, or `None` for zero: lines are counted from
    /// one.
    #[must_use]
    pub const fn try_new(number: u32) -> Option<Self> {
        match NonZeroU32::new(number) {
            Some(number) => Some(Self(number)),
            None => None,
        }
    }

    /// The number of the line, counted from one.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0.get()
    }

    /// The line after this one. The last line that can be numbered is its
    /// own successor, which no source text is long enough to notice.
    #[must_use]
    pub const fn next(self) -> Self {
        Self(self.0.saturating_add(1))
    }

    /// The line that lies `newlines` line breaks after the first one.
    /// Saturates like [`next`](Self::next).
    pub(crate) fn after_newlines(newlines: usize) -> Self {
        let number = u32::try_from(newlines).unwrap_or(u32::MAX).saturating_add(1);
        Self(NonZeroU32::new(number).unwrap_or(NonZeroU32::MIN))
    }
}

impl fmt::Display for LineNumber {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(formatter)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lines_are_counted_from_one() {
        assert_eq!(LineNumber::FIRST.get(), 1);
        assert_eq!(LineNumber::new(1), LineNumber::FIRST);
        assert_eq!(LineNumber::new(7).get(), 7);
        assert_eq!(LineNumber::try_new(0), None);
        assert_eq!(LineNumber::try_new(1), Some(LineNumber::FIRST));
        assert_eq!(LineNumber::try_new(u32::MAX).map(LineNumber::get), Some(u32::MAX));
        assert_eq!(LineNumber::FIRST.next(), LineNumber::new(2));
        assert_eq!(LineNumber::FIRST.next().to_string(), "2");
        assert!(LineNumber::FIRST < LineNumber::FIRST.next());
    }

    #[test]
    #[should_panic(expected = "lines are counted from one")]
    fn there_is_no_line_zero() {
        let _ = LineNumber::new(0);
    }

    #[test]
    fn the_last_line_number_is_its_own_successor() {
        let last = LineNumber::new(u32::MAX);
        assert_eq!(last.next(), last);
        assert_eq!(LineNumber::after_newlines(0), LineNumber::FIRST);
        assert_eq!(LineNumber::after_newlines(41).get(), 42);
        assert_eq!(LineNumber::after_newlines(u32::MAX as usize - 1), last);
        assert_eq!(LineNumber::after_newlines(u32::MAX as usize), last);
        assert_eq!(LineNumber::after_newlines(usize::MAX), last);
    }

    #[test]
    fn a_line_number_is_as_small_as_the_integer_it_wraps() {
        assert_eq!(size_of::<LineNumber>(), size_of::<u32>());
        assert_eq!(size_of::<Option<LineNumber>>(), size_of::<u32>());
    }
}
