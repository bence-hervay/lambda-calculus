//! Code points and ranges of them.

use std::fmt;

/// A Unicode code point: a number from `U+0000` to `U+10FFFF`.
///
/// Unlike a `char`, a code point may be a surrogate, to which the database
/// gives a category as to every other.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct CodePoint(u32);

impl CodePoint {
    /// The first code point, `U+0000`.
    pub const MIN: Self = Self(0);

    /// The last code point, `U+10FFFF`.
    pub const MAX: Self = Self(0x10_FFFF);

    /// The code point with this number.
    ///
    /// # Panics
    ///
    /// Panics if `number` is past `U+10FFFF`. Use [`CodePoint::try_new`]
    /// for a number that is not known to be a code point.
    #[must_use]
    pub const fn new(number: u32) -> Self {
        match Self::try_new(number) {
            Some(code_point) => code_point,
            None => panic!("code points end at U+10FFFF"),
        }
    }

    /// The code point with this number, or `None` past `U+10FFFF`.
    #[must_use]
    pub const fn try_new(number: u32) -> Option<Self> {
        if number <= Self::MAX.0 { Some(Self(number)) } else { None }
    }

    /// The number of the code point.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }

    /// The character of the code point, or `None` for a surrogate.
    #[must_use]
    pub const fn to_char(self) -> Option<char> {
        char::from_u32(self.0)
    }
}

impl From<char> for CodePoint {
    fn from(character: char) -> Self {
        Self(u32::from(character))
    }
}

impl fmt::Display for CodePoint {
    /// The code point as the standard writes it: `U+` and at least four
    /// hexadecimal digits, `U+0041`.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "U+{:04X}", self.0)
    }
}

/// The code points from a first to a last one, both included. A range is
/// never empty.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct CodePointRange {
    first: CodePoint,
    last: CodePoint,
}

impl CodePointRange {
    /// The code points from `first` to `last`, or `None` if `last` comes
    /// before `first`.
    #[must_use]
    pub const fn new(first: CodePoint, last: CodePoint) -> Option<Self> {
        if first.0 <= last.0 { Some(Self { first, last }) } else { None }
    }

    /// The range of the one code point.
    #[must_use]
    pub const fn single(code_point: CodePoint) -> Self {
        Self { first: code_point, last: code_point }
    }

    /// The first code point of the range.
    #[must_use]
    pub const fn first(self) -> CodePoint {
        self.first
    }

    /// The last code point of the range.
    #[must_use]
    pub const fn last(self) -> CodePoint {
        self.last
    }

    /// How many code points the range holds: at least one, at most
    /// `0x110000`.
    #[must_use]
    pub const fn count(self) -> u32 {
        self.last.0 - self.first.0 + 1
    }

    /// Whether `code_point` lies in the range.
    #[must_use]
    pub const fn contains(self, code_point: CodePoint) -> bool {
        self.first.0 <= code_point.0 && code_point.0 <= self.last.0
    }
}

impl fmt::Display for CodePointRange {
    /// The range as the database writes it: `U+0041..U+005A`, or one code
    /// point alone.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.first == self.last {
            write!(formatter, "{}", self.first)
        } else {
            write!(formatter, "{}..{}", self.first, self.last)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn code_points_end_at_u_10ffff() {
        assert_eq!(CodePoint::try_new(0x10_FFFF), Some(CodePoint::MAX));
        assert_eq!(CodePoint::try_new(0x11_0000), None);
        assert_eq!(CodePoint::try_new(u32::MAX), None);
        assert_eq!(CodePoint::new(0).get(), CodePoint::MIN.get());
    }

    #[test]
    #[should_panic(expected = "code points end at U+10FFFF")]
    fn a_number_past_the_last_code_point_is_a_broken_contract() {
        let _ = CodePoint::new(0x11_0000);
    }

    #[test]
    fn a_surrogate_is_a_code_point_but_no_character() {
        assert_eq!(CodePoint::new(0xD800).to_char(), None);
        assert_eq!(CodePoint::new(0x41).to_char(), Some('A'));
        assert_eq!(CodePoint::from('λ'), CodePoint::new(0x3BB));
    }

    #[test]
    fn code_points_are_written_with_at_least_four_digits() {
        assert_eq!(CodePoint::new(0x41).to_string(), "U+0041");
        assert_eq!(CodePoint::MAX.to_string(), "U+10FFFF");
        let range = CodePointRange::new(CodePoint::new(0x41), CodePoint::new(0x5A)).unwrap();
        assert_eq!(range.to_string(), "U+0041..U+005A");
        assert_eq!(CodePointRange::single(CodePoint::new(0x20)).to_string(), "U+0020");
    }

    #[test]
    fn a_range_is_never_empty_and_counts_both_ends() {
        let (a, z) = (CodePoint::new(0x41), CodePoint::new(0x5A));
        assert_eq!(CodePointRange::new(z, a), None);
        let range = CodePointRange::new(a, z).unwrap();
        assert_eq!((range.first(), range.last(), range.count()), (a, z, 26));
        assert!(range.contains(a) && range.contains(z) && !range.contains(CodePoint::new(0x5B)));
        let everything = CodePointRange::new(CodePoint::MIN, CodePoint::MAX).unwrap();
        assert_eq!(everything.count(), 0x11_0000);
        assert_eq!(CodePointRange::single(a).count(), 1);
    }
}
