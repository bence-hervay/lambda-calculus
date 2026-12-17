//! The arithmetic of a step: rescaling, shifts, reciprocals and normalisation.

use super::*;

#[test]
fn a_rescaled_half_goes_away_from_zero() {
    let rescaled = |x: i64, m: u64, s: u64| rescale(&Integer::from(x), &multiplier(m, s));
    assert_eq!(vec![rescaled(5, 1, 1), rescaled(-5, 1, 1)], integers(&[3, -3]));
    assert_eq!(vec![rescaled(7, 3, 2), rescaled(-7, 3, 2)], integers(&[5, -5]));
    assert_eq!(rescaled(-7, 0, 0), Integer::zero());
}

#[test]
fn a_shift_by_negative_places_multiplies() {
    assert_eq!(shift_rounded(&Integer::from(-3), Places(-2)), Integer::from(-12));
    assert_eq!(shift_rounded(&Integer::from(-6), Places(2)), Integer::from(-2));
}

#[test]
fn the_reciprocal_is_the_power_and_half_the_divisor_over_the_divisor() {
    // The numbers engineer's form, `(2^k + ⌊d/2⌋) / d` rounded down.
    for fraction in 0..12 {
        for divisor in 1..200_u64 {
            let power = 1_u64 << fraction;
            let expected = (power + divisor / 2) / divisor;
            let found = reciprocal(&Natural::from(divisor), Fraction(fraction));
            assert_eq!(found, Natural::from(expected), "2^{fraction} / {divisor}");
        }
    }
    assert_eq!(reciprocal(&Natural::zero(), Fraction(10)), Natural::zero());
}

#[test]
fn a_normalised_vector_is_the_vector_over_its_root() {
    // 3 and 4 at the residual's ten bits: the root is 5 · 2^10, and the
    // entries 0.6 and 0.8 at ten bits are 614.4 and 819.2.
    let stream = integers(&[3 << 10, -(4 << 10)]);
    let normalised = normalised_by_default(&stream);
    assert_eq!(normalised, integers(&[614, -819]));
    // A stream of zeros has a root of zero, and a reciprocal of zero.
    assert_eq!(normalised_by_default(&integers(&[0, 0])), integers(&[0, 0]));
}

#[test]
fn epsilon_is_added_under_the_root() {
    // 3² + 4² + 11 = 36: the root is 6, and its reciprocal at ten bits is
    // round(1024 / 6) = 171. At no bits after the point, 3 · 171 / 1024
    // and 4 · 171 / 1024 both round to one; at ten, the entries are
    // 3 · 171 and 4 · 171.
    let widths =
        Widths { norm_reciprocal: Fraction(10), normalised: Fraction(0), ..Widths::DEFAULT };
    let normalised = normalise(
        &integers(&[3, 4]),
        &Natural::from(11_u64),
        widths.norm_reciprocal,
        widths.normalisation_places(),
    );
    assert_eq!(normalised, integers(&[1, 1]));
    let widths =
        Widths { norm_reciprocal: Fraction(10), normalised: Fraction(10), ..Widths::DEFAULT };
    let normalised = normalise(
        &integers(&[3, 4]),
        &Natural::from(11_u64),
        widths.norm_reciprocal,
        widths.normalisation_places(),
    );
    assert_eq!(normalised, integers(&[513, 684]));
}
