//! The integer operations the definition is made of, natively.
//!
//! These are prototypes of the native references of library components,
//! on machine integers: [`round_shift`] is the integers' rounding shift
//! (`integer_shift_right_rounded`), [`rescale`] the rescaling by a
//! multiplier and a shift, [`reciprocal`] a rounded quotient
//! (`fixed_divide_rounded`'s rounding), [`square_root`] the integer
//! square root the library does not have yet. Each says exactly what it
//! computes, so that a term can be held to it; each goes when the
//! library's reference lands.

/// `x / 2^shift` rounded to the nearest integer, a half away from zero:
/// `sign(x) · ⌊(2|x| + 2^shift) / 2^(shift + 1)⌋`.
///
/// ```
/// use lambda_emulate::integer::round_shift;
///
/// assert_eq!([round_shift(5, 1), round_shift(-5, 1)], [3, -3]);
/// assert_eq!([round_shift(4, 1), round_shift(-3, 1), round_shift(7, 0)], [2, -2, 7]);
/// ```
///
/// # Panics
///
/// Panics if `shift` is 128 or more, or `x` is `i128::MIN`.
#[must_use]
pub fn round_shift(x: i128, shift: u32) -> i128 {
    assert!(shift < 128 && x != i128::MIN, "a shift and a number within an i128");
    let magnitude = x.unsigned_abs();
    // ⌊m / 2^s + 1/2⌋ is ⌊m / 2^s⌋ plus the bit just below the point.
    let rounded = match shift {
        0 => magnitude,
        _ => (magnitude >> shift) + ((magnitude >> (shift - 1)) & 1),
    };
    let rounded = i128::try_from(rounded).unwrap_or_else(|_| unreachable!("at most |x|"));
    if x < 0 { -rounded } else { rounded }
}

/// `x · multiplier / 2^shift`, rounded once: [`round_shift`] of the exact
/// product.
///
/// # Panics
///
/// Panics if the product does not fit an `i128`, or as [`round_shift`].
#[must_use]
pub fn rescale(x: i128, multiplier: Multiplier) -> i128 {
    let product =
        x.checked_mul(i128::from(multiplier.multiplier)).expect("a product within an i128");
    round_shift(product, multiplier.shift)
}

/// `2^bits / divisor` rounded to the nearest integer, a half up:
/// `⌊(2^(bits + 1) + divisor) / (2 · divisor)⌋`, for a positive divisor;
/// zero for zero.
///
/// # Panics
///
/// Panics if `bits` is 126 or more.
#[must_use]
pub const fn reciprocal(divisor: u128, bits: u32) -> u128 {
    assert!(bits < 126, "a power within a u128");
    if divisor == 0 {
        return 0;
    }
    ((1_u128 << (bits + 1)) + divisor) / (2 * divisor)
}

/// `⌊√value⌋`: the greatest integer whose square is at most `value`.
#[must_use]
pub fn square_root(value: u128) -> u128 {
    if value < 2 {
        return value;
    }
    // Newton's method from above: from any start at or above the root,
    // the iterates fall to it and stop.
    let bits = 128 - value.leading_zeros();
    let mut root = 1_u128 << bits.div_ceil(2);
    loop {
        let next = (root + value / root) / 2;
        if next >= root {
            return root;
        }
        root = next;
    }
}

/// A factor as an integer multiplier and a shift: `multiplier / 2^shift`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct Multiplier {
    /// The integer multiplied by.
    pub multiplier: u64,
    /// The power of two divided by.
    pub shift: u32,
}

impl Multiplier {
    /// The multiplier of `bits` bits closest to `factor`: the shift is
    /// chosen so that the multiplier has exactly `bits` bits (its top bit
    /// set), and the multiplier is `factor · 2^shift` rounded. A factor
    /// too large for any shift of zero or more gets the shift zero and as
    /// many bits as it needs; zero gets zero.
    ///
    /// # Panics
    ///
    /// Panics if `factor` is negative or not finite, or `bits` is zero or
    /// more than 32.
    #[must_use]
    pub fn of(factor: f64, bits: u32) -> Self {
        assert!(factor.is_finite() && factor >= 0.0, "a finite factor of zero or more");
        assert!((1..=32).contains(&bits), "a multiplier of 1 to 32 bits");
        if factor == 0.0 {
            return Self { multiplier: 0, shift: 0 };
        }
        // 2^(bits − 1) ≤ factor · 2^shift < 2^bits.
        let exponent = factor.log2().floor() as i64;
        let mut shift = i64::from(bits) - 1 - exponent;
        // log2 may land a hair off; step until the bound holds.
        while shift > 0 && factor * 2_f64.powi(shift as i32) >= 2_f64.powi(bits as i32) {
            shift -= 1;
        }
        while factor * 2_f64.powi(shift as i32) < 2_f64.powi(bits as i32 - 1) && shift < 120 {
            shift += 1;
        }
        let shift = shift.max(0) as u32;
        let mut multiplier = (factor * 2_f64.powi(shift as i32)).round() as u64;
        if multiplier == 1 << bits && shift > 0 {
            multiplier >>= 1;
            return Self { multiplier, shift: shift - 1 };
        }
        if multiplier == 0 {
            multiplier = 1;
        }
        Self { multiplier, shift }
    }

    /// The factor it stands for.
    #[must_use]
    pub fn factor(self) -> f64 {
        self.multiplier as f64 / 2_f64.powi(self.shift as i32)
    }
}
