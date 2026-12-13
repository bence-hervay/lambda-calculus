//! The exponential correctly rounded, for the tests: the yardstick the
//! fixed algorithms are measured against.
//!
//! It works in fixed point with `bits` bits below the point and a bound
//! on its error, and rounds both ends of the interval the bound gives; if
//! they round to different numbers it tries again with twice the bits
//! (the strategy of A. Ziv, "Fast evaluation of elementary mathematical
//! functions with correctly rounded last bit", ACM TOMS 17(3), 1991). The
//! exponential of a nonzero number is never a number of the format, so
//! the loop ends. `eˣ = 2^n · eʳ` with `0 ≤ r < ln2`, `eʳ` by its series
//! and `ln2` as the sum over `k ≥ 1` of `1/(k · 2^k)`, every term cut to
//! the bits.

use crate::number::Natural;
use crate::number::float::specification::round;
use crate::number::float::{FloatParts, Floating, exact};

/// The fewest bits tried.
const FIRST_BITS: u64 = 128;
/// The most bits tried before giving up.
const LAST_BITS: u64 = 1 << 14;

/// `ln2 · 2^bits`, below the truth by less than `bits` units.
fn ln2(bits: u64) -> Natural {
    let one = Natural::one() << bits;
    let mut sum = Natural::zero();
    for k in 1..=bits {
        let (term, _) = one.divide(&(Natural::from(k) << k)).expect("k is positive");
        if term.is_zero() {
            break;
        }
        sum += term;
    }
    sum
}

/// `eʳ · 2^bits` for `r` the fixed-point number `r · 2^bits`, below 1,
/// and how many units it may be from the truth.
fn exponential_fixed(r: &Natural, bits: u64) -> (Natural, u64) {
    let one = Natural::one() << bits;
    let mut sum = one.clone();
    let mut term = one;
    let mut terms = 0_u64;
    loop {
        terms += 1;
        let product = &term * r;
        let (next, _) = (product >> bits).divide(&Natural::from(terms)).expect("terms is positive");
        if next.is_zero() {
            break;
        }
        sum += &next;
        term = next;
    }
    // Every term is cut, which errs by less than a unit and by less than
    // the error of the term before; what is left out is below two units.
    (sum, terms * terms + 2)
}

/// `eˣ`, rounded to the nearest number of the format, ties to even.
pub(crate) fn exp<const P: usize, const W: usize>(x: Floating<P, W>) -> Floating<P, W> {
    let (negative, magnitude, unit) = match x.parts() {
        FloatParts::NotANumber => return Floating::NAN,
        FloatParts::Zero { .. } => return Floating::ONE,
        FloatParts::Infinite { negative } => {
            return if negative { Floating::ZERO } else { Floating::INFINITY };
        }
        FloatParts::Finite { negative, exponent, significand } => {
            exact::<P, W>(negative, exponent, significand)
        }
    };
    // From 2^(W−1) + P + 1, more than ln2 times that, the result is past
    // the largest number or below half the smallest.
    let bound = Natural::from((1_u64 << (W - 1)) + P as u64 + 1);
    let beyond = if unit >= 0 {
        (&magnitude << unit.unsigned_abs()) >= bound
    } else {
        magnitude >= (bound << unit.unsigned_abs())
    };
    if beyond {
        return if negative { Floating::ZERO } else { Floating::INFINITY };
    }
    let mut bits = FIRST_BITS;
    loop {
        if let Some(result) = attempt(negative, &magnitude, unit, bits) {
            return result;
        }
        bits *= 2;
        assert!(bits <= LAST_BITS, "e^{x:?} needs more than {LAST_BITS} bits");
    }
}

/// `e^(±magnitude · 2^unit)` with `bits` bits, if the error bound leaves
/// no doubt how it rounds.
fn attempt<const P: usize, const W: usize>(
    negative: bool,
    magnitude: &Natural,
    unit: i64,
    bits: u64,
) -> Option<Floating<P, W>> {
    // |x| · 2^bits, cut: below the truth by less than a unit.
    let shift = unit + i64::try_from(bits).expect("bits fit");
    let a = if shift >= 0 {
        magnitude << shift.unsigned_abs()
    } else {
        magnitude >> shift.unsigned_abs()
    };
    let ln2 = ln2(bits);
    // |x| = n · ln2 + r, r off by less than n · bits + 1 units.
    let (n, r) = a.divide(&ln2).expect("ln2 is positive");
    let n = u64::try_from(&n).expect("|x| is bounded");
    let (power, error) = exponential_fixed(&r, bits);
    // The error of r, times eʳ below 2, and that of the series.
    let error = Natural::from(error + 4 * (n * bits + 2));
    let n = i64::try_from(n).expect("|x| is bounded");
    let bits = i64::try_from(bits).expect("bits fit");
    let (value, error, exponent) = if negative {
        // e^−r · 2^bits = 2^(2 bits) / (eʳ · 2^bits), off by at most the
        // error of eʳ, which is at least 1, and a unit for the cut.
        let one = Natural::one() << (2 * bits).unsigned_abs();
        let (quotient, _) = one.divide(&power).expect("eʳ is positive");
        (quotient, error + Natural::from(2_u64), -n - bits)
    } else {
        (power, error, n - bits)
    };
    let low = round::<P, W>(false, &value.checked_subtract(&error)?, exponent);
    let high = round::<P, W>(false, &(value + error), exponent);
    (low == high).then_some(low)
}

/// `2^(j/count)` rounded to the nearest number of the format, for `j`
/// below `count`: what an entry of an exponential's table must be.
pub(crate) fn power_of_two<const P: usize, const W: usize>(j: u64, count: u64) -> Floating<P, W> {
    let mut bits = FIRST_BITS;
    loop {
        // j · ln2 / count, off by less than bits + 1 units.
        let (r, _) = (Natural::from(j) * ln2(bits)).divide(&Natural::from(count)).expect("count");
        let (power, error) = exponential_fixed(&r, bits);
        let error = Natural::from(error + 4 * (bits + 2));
        let exponent = -i64::try_from(bits).expect("bits fit");
        let low = round::<P, W>(false, &power.checked_subtract(&error).expect("e^r ≥ 1"), exponent);
        let high = round::<P, W>(false, &(power + error), exponent);
        if low == high {
            return low;
        }
        bits *= 2;
        assert!(bits <= LAST_BITS, "2^({j}/{count}) needs more than {LAST_BITS} bits");
    }
}
