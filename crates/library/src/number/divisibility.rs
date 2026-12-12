//! The greatest common divisor of natural numbers.

use super::Natural;

impl Natural {
    /// The greatest common divisor of `self` and `other`: the largest
    /// number that divides both. The divisor of a number and zero is the
    /// number, so that of zero and zero is zero.
    ///
    /// ```
    /// use lambda_library::number::Natural;
    ///
    /// assert_eq!(Natural::from(12).greatest_common_divisor(&Natural::from(18)), 6);
    /// assert_eq!(Natural::from(7).greatest_common_divisor(&Natural::zero()), 7);
    /// assert_eq!(Natural::zero().greatest_common_divisor(&Natural::zero()), 0);
    /// ```
    #[must_use]
    pub fn greatest_common_divisor(&self, other: &Self) -> Self {
        // Euclid's algorithm, on the digits.
        let (mut first, mut second) = (self.digits().clone(), other.digits().clone());
        while second != num_bigint::BigUint::ZERO {
            let remainder = &first % &second;
            first = second;
            second = remainder;
        }
        Self::from_digits(first)
    }
}
