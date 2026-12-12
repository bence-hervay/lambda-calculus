//! Division of integers, rounding towards zero or downwards.

use super::{Integer, Natural};

impl Integer {
    /// The quotient rounded towards zero and the remainder, which has the
    /// sign of the dividend: `self = quotient · divisor + remainder` with
    /// `|remainder| < |divisor|`. `None` for a divisor of zero.
    ///
    /// ```
    /// use lambda_library::number::Integer;
    ///
    /// let divided = |a: i64, b: i64| Integer::from(a).divide_truncated(&Integer::from(b));
    /// assert_eq!(divided(7, 2), Some((Integer::from(3), Integer::from(1))));
    /// assert_eq!(divided(-7, 2), Some((Integer::from(-3), Integer::from(-1))));
    /// assert_eq!(divided(7, -2), Some((Integer::from(-3), Integer::from(1))));
    /// assert_eq!(divided(7, 0), None);
    /// ```
    #[must_use]
    pub fn divide_truncated(&self, divisor: &Self) -> Option<(Self, Self)> {
        let (quotient, remainder) = self.magnitude().divide(&divisor.magnitude())?;
        let negative_quotient = self.is_negative() != divisor.is_negative();
        Some((
            Self::from_sign_and_magnitude(negative_quotient, quotient),
            Self::from_sign_and_magnitude(self.is_negative(), remainder),
        ))
    }

    /// The quotient rounded down and the remainder, which has the sign of
    /// the divisor: `self = quotient · divisor + remainder` with
    /// `|remainder| < |divisor|`. `None` for a divisor of zero.
    ///
    /// ```
    /// use lambda_library::number::Integer;
    ///
    /// let divided = |a: i64, b: i64| Integer::from(a).divide_floored(&Integer::from(b));
    /// assert_eq!(divided(7, 2), Some((Integer::from(3), Integer::from(1))));
    /// assert_eq!(divided(-7, 2), Some((Integer::from(-4), Integer::from(1))));
    /// assert_eq!(divided(7, -2), Some((Integer::from(-4), Integer::from(-1))));
    /// assert_eq!(divided(-8, 2), Some((Integer::from(-4), Integer::zero())));
    /// ```
    #[must_use]
    pub fn divide_floored(&self, divisor: &Self) -> Option<(Self, Self)> {
        let (quotient, remainder) = self.magnitude().divide(&divisor.magnitude())?;
        let negative_quotient = self.is_negative() != divisor.is_negative();
        if negative_quotient && !remainder.is_zero() {
            // One more towards minus infinity, and what is left of the
            // divisor, on the divisor's side.
            let remainder: Natural = divisor
                .magnitude()
                .checked_subtract(&remainder)
                .expect("a remainder is smaller than its divisor");
            Some((
                Self::from_sign_and_magnitude(true, quotient.successor()),
                Self::from_sign_and_magnitude(divisor.is_negative(), remainder),
            ))
        } else {
            Some((
                Self::from_sign_and_magnitude(negative_quotient, quotient),
                Self::from_sign_and_magnitude(divisor.is_negative(), remainder),
            ))
        }
    }
}
