//! Taking natural numbers apart by their bits.

use super::Natural;

impl Natural {
    /// The lowest `count` bits of the number: the remainder of its division
    /// by `2^count`.
    ///
    /// ```
    /// use lambda_library::number::Natural;
    ///
    /// assert_eq!(Natural::from(0b1101_0110).low_bits(4), 0b0110);
    /// assert_eq!(Natural::from(5).low_bits(0), 0);
    /// assert_eq!(Natural::from(5).low_bits(64), 5);
    /// ```
    #[must_use]
    pub fn low_bits(&self, count: u64) -> Self {
        if count >= self.bit_length() {
            return self.clone();
        }
        Self::from_bits(self.bits().take(usize::try_from(count).unwrap_or(usize::MAX)))
    }
}
