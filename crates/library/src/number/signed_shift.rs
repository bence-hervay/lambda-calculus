//! Integers multiplied and divided by powers of two, with the rounding of
//! the division stated.

use super::{Integer, Natural};

impl Integer {
    /// `self · 2^places`.
    #[must_use]
    pub fn shift_left(&self, places: u64) -> Self {
        Self::from_sign_and_magnitude(self.is_negative(), self.magnitude() << places)
    }

    /// `self / 2^places`, rounded towards zero.
    ///
    /// ```
    /// use lambda_library::number::Integer;
    ///
    /// let shifted = |number: i64| Integer::from(number).shift_right_truncated(1);
    /// assert_eq!([shifted(5), shifted(-5)], [Integer::from(2), Integer::from(-2)]);
    /// ```
    #[must_use]
    pub fn shift_right_truncated(&self, places: u64) -> Self {
        Self::from_sign_and_magnitude(self.is_negative(), self.magnitude() >> places)
    }

    /// `self / 2^places`, rounded down.
    ///
    /// ```
    /// use lambda_library::number::Integer;
    ///
    /// let shifted = |number: i64| Integer::from(number).shift_right_floored(1);
    /// assert_eq!([shifted(5), shifted(-5)], [Integer::from(2), Integer::from(-3)]);
    /// ```
    #[must_use]
    pub fn shift_right_floored(&self, places: u64) -> Self {
        if self.is_negative() {
            // -m / 2^s rounded down is -(m / 2^s rounded up), and m / 2^s
            // rounded up is (m - 1) / 2^s rounded down, plus one.
            let magnitude = (self.magnitude().predecessor() >> places).successor();
            Self::from_sign_and_magnitude(true, magnitude)
        } else {
            self.shift_right_truncated(places)
        }
    }

    /// `self / 2^places`, rounded to the nearest integer, and a half away
    /// from zero: `(2m + 2^places) / 2^(places + 1)` rounded down, for the
    /// magnitude `m`, with the sign of the number.
    ///
    /// ```
    /// use lambda_library::number::Integer;
    ///
    /// let shifted = |number: i64| Integer::from(number).shift_right_rounded(1);
    /// assert_eq!([shifted(5), shifted(-5)], [Integer::from(3), Integer::from(-3)]);
    /// assert_eq!([shifted(4), shifted(-3)], [Integer::from(2), Integer::from(-2)]);
    /// ```
    #[must_use]
    pub fn shift_right_rounded(&self, places: u64) -> Self {
        let doubled = self.magnitude() << 1;
        let half = Natural::one() << places;
        let magnitude = (doubled + half) >> places.saturating_add(1);
        Self::from_sign_and_magnitude(self.is_negative(), magnitude)
    }
}
