//! Division by a number that stays the same for many divisions.
//!
//! The axes of a frame divide positions in cells by the cells of a pixel
//! of the picture and of an output pixel, a few times for every subterm
//! the walk visits. A division by such a number is a multiplication by its
//! reciprocal, worked out once, and at most one correction: exact for
//! every dividend, and several times quicker than dividing.

use std::num::NonZeroU64;

/// A divisor, with its reciprocal.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Divisor {
    divisor: NonZeroU64,
    /// ⌊2⁶⁴ / divisor⌋ for a divisor above one, which fits 64 bits; zero
    /// for one, which divides nothing.
    reciprocal: u64,
}

impl Divisor {
    /// Division by `divisor`.
    pub(crate) const fn new(divisor: NonZeroU64) -> Self {
        let reciprocal = match divisor.get() {
            1 => 0,
            divisor => ((1_u128 << 64) / divisor as u128) as u64,
        };
        Self { divisor, reciprocal }
    }

    /// The divisor.
    pub(crate) const fn get(self) -> u64 {
        self.divisor.get()
    }

    /// ⌊`dividend` / divisor⌋.
    pub(crate) const fn divide(self, dividend: u64) -> u64 {
        self.divide_with_remainder(dividend).0
    }

    /// ⌊`dividend` / divisor⌋ and what is left of `dividend`.
    pub(crate) const fn divide_with_remainder(self, dividend: u64) -> (u64, u64) {
        if self.reciprocal == 0 {
            return (dividend, 0);
        }
        let divisor = self.divisor.get();
        // The reciprocal is at most 2⁶⁴ / divisor and more than that less
        // one, so the estimate is at most the quotient, and less than one
        // below it: the quotient or one less. It times the divisor is at
        // most the dividend, so nothing overflows.
        let estimate = ((dividend as u128 * self.reciprocal as u128) >> 64) as u64;
        let remainder = dividend - estimate * divisor;
        if remainder >= divisor {
            (estimate + 1, remainder - divisor)
        } else {
            (estimate, remainder)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn divisor(value: u64) -> Divisor {
        Divisor::new(NonZeroU64::new(value).unwrap())
    }

    fn check(value: u64, dividend: u64) {
        let found = divisor(value).divide_with_remainder(dividend);
        assert_eq!(found, (dividend / value, dividend % value), "{dividend} / {value}");
    }

    #[test]
    fn every_dividend_near_the_edges_divides_exactly() {
        let divisors =
            [1, 2, 3, 5, 7, 10, 255, 256, 1 << 32, (1 << 63) - 1, 1 << 63, (1 << 63) + 1];
        let divisors = divisors.into_iter().chain([u64::MAX - 1, u64::MAX]);
        for value in divisors {
            let dividends = [0, 1, value - 1, value, value.saturating_add(1)];
            let multiples = (1..=4).map(|times: u64| value.saturating_mul(times));
            let near_the_top = (0..4).map(|less| u64::MAX - less);
            for dividend in dividends.into_iter().chain(multiples).chain(near_the_top) {
                check(value, dividend);
                check(value, dividend.saturating_sub(1));
            }
        }
    }

    #[test]
    fn pseudo_random_divisions_are_exact() {
        // A linear congruential generator: Knuth's MMIX constants.
        let mut state = 1_u64;
        let mut next = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            state
        };
        for _ in 0..100_000 {
            let (value, dividend) = (next(), next());
            // Divisors of every length, from one bit to sixty-four.
            let value = (value >> (value % 64)).max(1);
            check(value, dividend);
            check(value, dividend >> (dividend % 64));
        }
    }

    #[test]
    fn one_divides_nothing() {
        assert_eq!(divisor(1).divide_with_remainder(u64::MAX), (u64::MAX, 0));
        assert_eq!(divisor(1).get(), 1);
    }
}
