//! Powers of natural numbers that stay within a size.

use super::Natural;

impl Natural {
    /// `self` to the power `exponent`, if the result has at most
    /// `maximum_bits` bits; zero to the power zero is one.
    ///
    /// The exponent may be any number: a power of zero or one is known
    /// without computing it, and every other power with an exponent of more
    /// than `maximum_bits` has more bits than that.
    ///
    /// ```
    /// use lambda_library::number::Natural;
    ///
    /// let three = Natural::from(3);
    /// assert_eq!(three.bounded_power(&Natural::from(4), 64), Some(Natural::from(81)));
    /// // 3^41 has 65 bits.
    /// assert_eq!(three.bounded_power(&Natural::from(41), 64), None);
    /// assert_eq!(Natural::one().bounded_power(&Natural::from(u64::MAX), 1), Some(Natural::one()));
    /// assert_eq!(Natural::zero().bounded_power(&Natural::zero(), 1), Some(Natural::one()));
    /// ```
    #[must_use]
    pub fn bounded_power(&self, exponent: &Self, maximum_bits: u64) -> Option<Self> {
        if exponent.is_zero() {
            return (maximum_bits >= 1).then(Self::one);
        }
        if self.bit_length() <= 1 {
            return Some(self.clone());
        }
        let exponent = u64::try_from(exponent).ok()?;
        // At least `exponent · (bit_length − 1) + 1` bits.
        let least_bits = exponent.checked_mul(self.bit_length() - 1)?.checked_add(1)?;
        if least_bits > maximum_bits {
            return None;
        }
        let power = self.power(u32::try_from(exponent).ok()?);
        (power.bit_length() <= maximum_bits).then_some(power)
    }
}
