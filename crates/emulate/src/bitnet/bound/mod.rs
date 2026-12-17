//! A bound on how far an integer score of the classifier can be from the
//! score binary64 computes, so that the best token can be found by
//! scoring every token in integers and only the candidates the bound
//! leaves in binary64.
//!
//! With the embedding's weights `w_ti` and the final normalised stream
//! `x_i` (binary64), the score binary64 computes is `f_t`, a sum of the
//! `n` products `w_ti · x_i` in some order, and the exact score is
//! `s_t = Σ_i w_ti x_i`. The stream is rounded to `q` fractional bits,
//! `X_i = round(2^q x_i)`, so `|2^q x_i − X_i| ≤ 1/2`, and the weights are
//! integers at one common scale `2^L`, `W_ti = round(w_ti / 2^L)`:
//!
//! * when `L` is the lowest bit any weight has, every `W_ti = w_ti / 2^L`
//!   is exact, the integer score `S_t = Σ_i W_ti X_i` is exact, and the
//!   rounding of the stream is the only step that is not:
//!   `|2^(q−L) s_t − S_t| ≤ R_t / 2`, where `R_t = Σ_i |W_ti|` is a
//!   constant of the model;
//! * when the weights are rounded to `w` bits, `|W_ti| < 2^w`, each moves
//!   by at most `2^(L−1)`, and
//!   `|2^(q−L) s_t − S_t| ≤ (R_t + ‖X‖₁ + n/2) / 2`, where `‖X‖₁` is the
//!   rounded stream's, one sum a position. The scale is the one at which
//!   the largest weight of the embedding takes `w` bits, or, with a scale
//!   a row, the one at which the largest of row `t` does, `L_t`; then
//!   every score and its bound are moved up by `L_t − min L` bits to be
//!   compared, which is exact.
//!
//! Binary64's own rounding adds `|f_t − s_t| ≤ γ_n Σ_i |w_ti x_i|`, with
//! `γ_n = n u / (1 − n u)` and `u = 2^−53`, which is at most
//! `γ_n ‖x‖_∞ Σ_i |w_ti|`: a part in 10⁶ of the bound or less, added to it
//! here (twice over, so that evaluating it in binary64 cannot make it too
//! small). With `D_t` twice the whole bound, in units of `2^(L−q)`, token
//! `t` is a candidate when `2 S_t + D_t ≥ max_u (2 S_u − D_u)`; binary64's
//! best token is always one, because its `f` is at least every other's.
//!
//! `lambda-emulate bitnet classifier` measures the plan on a model's
//! embedding and a reference's cases.

#[cfg(test)]
mod tests;

/// `2^exponent` in binary64, exactly.
///
/// # Panics
///
/// If `2^exponent` is no normal binary64: `exponent` outside −1022 to 1023.
#[must_use]
pub fn power_of_two(exponent: i32) -> f64 {
    assert!((-1022..=1023).contains(&exponent), "2^{exponent} is not a normal binary64");
    f64::from_bits(u64::try_from(1023 + exponent).expect("a normal exponent") << 52)
}

/// The number of bits of `magnitude`: 0 for 0.
#[must_use]
pub const fn bits(magnitude: u128) -> u32 {
    u128::BITS - magnitude.leading_zeros()
}

/// The magnitude of a nonzero binary32 number as `significand ·
/// 2^exponent`, the significand odd.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Dyadic {
    /// Odd.
    pub significand: u32,
    /// The weight of the significand's lowest bit, the lowest bit the
    /// number has.
    pub exponent: i32,
}

impl Dyadic {
    /// The magnitude of `weight`; `None` for zero. `weight` is finite.
    #[must_use]
    pub fn of(weight: f32) -> Option<Self> {
        let raw = weight.to_bits();
        let biased = (raw >> 23) & 0xff;
        let fraction = raw & 0x7f_ffff;
        let (significand, exponent) = if biased == 0 {
            (fraction, -149)
        } else {
            (fraction | 0x80_0000, i32::try_from(biased).expect("eight bits") - 150)
        };
        if significand == 0 {
            return None;
        }
        let zeros = significand.trailing_zeros();
        let exponent = exponent + i32::try_from(zeros).expect("under 32");
        Some(Self { significand: significand >> zeros, exponent })
    }

    /// `⌊log₂ |w|⌋`, the weight of the highest bit.
    #[must_use]
    pub fn top(self) -> i32 {
        self.exponent + i32::try_from(bits(u128::from(self.significand))).expect("under 32") - 1
    }
}

/// The scale `L` at which `row`, whose largest `⌊log₂ |w|⌋` is `largest`,
/// is held in integers of `width` bits, `W = round(w / 2^L)`: one up if
/// the largest rounds to `2^width`.
///
/// # Panics
///
/// If `width` is over 30.
#[must_use]
pub fn scale_of_width(row: &[f32], largest: i32, width: u32) -> i32 {
    let width = i32::try_from(width).ok().filter(|&width| width <= 30).expect("at most 30");
    let scale = largest + 1 - width;
    let factor = power_of_two(-scale);
    let reaches = row
        .iter()
        .any(|&weight| (f64::from(weight) * factor).round_ties_even().abs() >= power_of_two(width));
    if reaches { scale + 1 } else { scale }
}

/// `γ_n = n u / (1 − n u)`, with `u = 2^−53`: how far a sum of `n`
/// products in binary64 can be from the exact sum, a share of the sum of
/// their magnitudes.
#[must_use]
pub fn gamma(elements: usize) -> f64 {
    let elements = elements as f64;
    let unit = f64::EPSILON / 2.0;
    elements * unit / (1.0 - elements * unit)
}

/// What binary64's own rounding adds to a doubled bound at a position, a
/// factor of a row's magnitudes in units of its scale: `γ_n ‖x‖_∞ 2^q`,
/// doubled for the doubled bound and doubled again, so that evaluating it
/// in binary64 cannot make it too small.
#[must_use]
pub fn rounding_factor(elements: usize, largest_entry: f64, fraction: u32) -> f64 {
    let factor = power_of_two(i32::try_from(fraction).expect("a fraction of at most 1023 bits"));
    2.0 * gamma(elements) * largest_entry * 2.0 * factor
}

/// What the bound on one token's score at one position is made of.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct BoundTerms {
    /// `R_t = Σ_i |W_ti|`, at the row's own scale.
    pub row_sum: i64,
    /// `‖X‖₁`, the rounded stream's.
    pub stream_sum: i128,
    /// `n/2`, rounded up.
    pub half: i128,
    /// [`rounding_factor`] at the position.
    pub rounding: f64,
    /// How far the row's scale is above the smallest.
    pub shift: u32,
    /// Whether the weights were rounded to their scale, which widens the
    /// bound.
    pub rounded: bool,
}

impl BoundTerms {
    /// Twice the bound on the score, binary64's own rounding included, in
    /// units of `2^(L−q)` at the smallest scale `L`.
    #[must_use]
    pub fn doubled(self) -> i128 {
        let sum = i128::from(self.row_sum);
        let (widened, magnitudes) = if self.rounded {
            (sum + self.stream_sum + self.half, sum + self.half)
        } else {
            (sum, sum)
        };
        let margin = (self.rounding * magnitudes as f64).ceil() as i128 + 1;
        (widened + margin) << self.shift
    }
}

/// The tokens among `tokens` whose upper bound, `2 S_t + D_t`, reaches the
/// greatest lower bound among them, `max_u (2 S_u − D_u)`: binary64's best
/// token is always one of them.
#[must_use]
pub fn candidates(
    tokens: &[usize],
    lower: impl Fn(usize) -> i128,
    upper: impl Fn(usize) -> i128,
) -> Vec<usize> {
    let floor = tokens.iter().map(|&token| lower(token)).max().unwrap_or(0);
    tokens.iter().copied().filter(|&token| upper(token) >= floor).collect()
}
