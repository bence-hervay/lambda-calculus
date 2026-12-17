//! The bound's pieces, and the bound itself holding on random rows and
//! streams.

use super::*;
use crate::sampling::SplitMix64;

#[test]
fn powers_of_two_and_bits_are_exact() {
    assert_eq!(power_of_two(0), 1.0);
    assert_eq!(power_of_two(-1), 0.5);
    assert_eq!(power_of_two(10), 1024.0);
    assert_eq!(power_of_two(-1022), f64::MIN_POSITIVE);
    assert_eq!(power_of_two(1023), 2_f64.powi(1023));
    assert_eq!([bits(0), bits(1), bits(255), bits(256), bits(u128::MAX)], [0, 1, 8, 9, 128]);
}

#[test]
#[should_panic(expected = "is not a normal binary64")]
fn a_power_of_two_past_binary64_is_a_broken_contract() {
    let _ = power_of_two(1024);
}

#[test]
fn a_weight_is_its_odd_significand_at_its_lowest_bit() {
    assert_eq!(Dyadic::of(0.0), None);
    assert_eq!(Dyadic::of(-0.0), None);
    let of = |weight: f32| Dyadic::of(weight).expect("nonzero");
    assert_eq!(of(1.0), Dyadic { significand: 1, exponent: 0 });
    assert_eq!(of(-0.75), Dyadic { significand: 3, exponent: -2 });
    assert_eq!(of(6.0), Dyadic { significand: 3, exponent: 1 });
    assert_eq!(of(f32::from_bits(1)), Dyadic { significand: 1, exponent: -149 });
    assert_eq!([of(0.75).top(), of(6.0).top(), of(1.0).top(), of(f32::MAX).top()], [-1, 2, 0, 127]);
    let mut generator = SplitMix64::new(3);
    for _ in 0..1000 {
        let weight = f32::from_bits(generator.next_u64() as u32 & 0x7f7f_ffff);
        let Some(dyadic) = Dyadic::of(weight) else { continue };
        assert_eq!(dyadic.significand % 2, 1);
        let value = f64::from(dyadic.significand) * 2_f64.powi(dyadic.exponent);
        assert_eq!(value, f64::from(weight));
        assert!(2_f64.powi(dyadic.top()) <= value && value < 2_f64.powi(dyadic.top() + 1));
    }
}

#[test]
fn a_row_s_scale_holds_its_largest_weight_in_the_width() {
    assert_eq!(scale_of_width(&[0.75, -0.5], -1, 2), -2);
    // 31/32 at 2^−2 rounds to 4, which takes three bits.
    assert_eq!(scale_of_width(&[0.968_75, 0.25], -1, 2), -1);
    assert_eq!(scale_of_width(&[100.0], 6, 8), -1);
}

#[test]
fn an_exact_bound_is_the_row_sum_and_a_margin() {
    let exact =
        BoundTerms { row_sum: 10, stream_sum: 6, half: 2, rounding: 0.0, shift: 0, rounded: false };
    assert_eq!(exact.doubled(), 11);
    assert_eq!(BoundTerms { shift: 2, ..exact }.doubled(), 44);
    let rounded = BoundTerms { rounded: true, rounding: 0.5, ..exact };
    assert_eq!(rounded.doubled(), 10 + 6 + 2 + 6 + 1);
    assert_eq!(gamma(0), 0.0);
    assert!(gamma(2560) > 2560.0 * f64::EPSILON / 2.0 && gamma(2560) < 1e-12);
}

#[test]
fn candidates_are_those_whose_upper_bound_reaches_the_best_lower_bound() {
    let scores = [10_i128, 5, 2, 9];
    let lower = |token: usize| scores[token] - 2;
    let upper = |token: usize| scores[token] + 2;
    assert_eq!(candidates(&[0, 1, 2, 3], lower, upper), [0, 3]);
    assert_eq!(candidates(&[1, 2], lower, upper), [1, 2]);
    assert_eq!(candidates(&[2, 3], lower, upper), [3]);
    assert!(candidates(&[], lower, upper).is_empty());
}

/// Twice `2^(q−L)` times binary64's score of a row and a stream, and the
/// row's doubled integer score and bound, for weights held at `2^scale`,
/// rounded there if they have lower bits.
fn scored(row: &[f32], stream: &[f64], scale: i32, fraction: u32) -> (f64, i128, i128) {
    let to_integer = power_of_two(-scale);
    let weights: Vec<i64> = row
        .iter()
        .map(|&weight| (f64::from(weight) * to_integer).round_ties_even() as i64)
        .collect();
    let rounded = row
        .iter()
        .zip(&weights)
        .any(|(&weight, &integer)| f64::from(weight) * to_integer != integer as f64);
    let to_stream = power_of_two(i32::try_from(fraction).expect("small"));
    let entries: Vec<i64> =
        stream.iter().map(|&x| (x * to_stream).round_ties_even() as i64).collect();
    let integer: i128 =
        weights.iter().zip(&entries).map(|(&w, &x)| i128::from(w) * i128::from(x)).sum();
    let binary64 = row.iter().zip(stream).fold(0.0, |sum, (&w, &x)| sum + f64::from(w) * x);
    let largest = stream.iter().fold(0.0_f64, |largest, x| largest.max(x.abs()));
    let terms = BoundTerms {
        row_sum: weights.iter().map(|w| w.abs()).sum(),
        stream_sum: entries.iter().map(|x| i128::from(x.abs())).sum(),
        half: i128::try_from(row.len().div_ceil(2)).expect("small"),
        rounding: rounding_factor(row.len(), largest, fraction),
        shift: 0,
        rounded,
    };
    let unit = power_of_two(i32::try_from(fraction).expect("small") - scale);
    (2.0 * unit * binary64, 2 * integer, terms.doubled())
}

#[test]
fn binary64_s_score_lies_within_the_bound_of_the_integer_score() {
    let mut generator = SplitMix64::new(11);
    let mut draw = |range: u64| generator.next_u64() % range;
    for case in 0..400 {
        let width = 1 + draw(64) as usize;
        let row: Vec<f32> = (0..width)
            .map(|_| (draw(2049) as f32 - 1024.0) * 2_f32.powi(-12 - draw(4) as i32))
            .collect();
        let stream: Vec<f64> =
            (0..width).map(|_| (draw(1 << 20) as f64 / f64::from(1 << 17)) - 4.0).collect();
        let fraction = 4 + (case % 12);
        // Exact at the lowest bit any weight can have, then rounded above it.
        for scale in [-15, -9] {
            let (binary64, doubled, bound) = scored(&row, &stream, scale, fraction);
            let gap = (binary64 - doubled as f64).abs();
            assert!(gap <= bound as f64, "case {case} at 2^{scale}: {gap} past {bound}");
        }
    }
}
