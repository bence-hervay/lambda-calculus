//! Rows summed in machine integers, in the narrowest width that holds them.

use super::*;

/// A signed integer of a magnitude below `2^bits`, at most 2^126, the
/// extremes of the width drawn as often as the rest.
fn of_bits(bits: u32) -> impl Strategy<Value = Integer> {
    let largest = (1_i128 << bits) - 1;
    let extreme = prop_oneof![Just(largest), Just(-largest), Just(0)];
    let below = (any::<i128>(), any::<bool>()).prop_map(move |(digits, negative)| {
        let magnitude = digits & largest;
        if negative { -magnitude } else { magnitude }
    });
    prop_oneof![1 => extreme, 3 => below].prop_map(Integer::from_i128)
}

/// A row of weights of up to `weight_bits` bits and a vector of entries of
/// up to `entry_bits`, from two shorter than the row to two longer.
fn summed_case() -> impl Strategy<Value = (Vec<Integer>, Vec<Integer>)> {
    (
        prop::sample::select(vec![1_u32, 2, 12, 14, 15, 16, 17, 31, 32, 33, 40]),
        prop::sample::select(vec![1_u32, 10, 12, 31, 32, 33, 62, 63, 64, 65, 70]),
        prop::sample::select(vec![0_usize, 1, 7, 64, 576]),
    )
        .prop_flat_map(|(weight_bits, entry_bits, length)| {
            (
                prop::collection::vec(of_bits(weight_bits), length..=length),
                prop::collection::vec(of_bits(entry_bits), length.saturating_sub(2)..=length + 2),
            )
        })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    #[test]
    fn a_row_summed_in_machine_integers_is_the_row_summed_on_integers(
        (weights, vector) in summed_case(),
    ) {
        let row = WeightRow::new(ProductForm::Digits, 0, &weights).expect("digits hold any");
        let expected: Integer = weights.iter().zip(&vector).map(|(w, x)| w * x).sum();
        prop_assert_eq!(row.integer_dot(&vector), expected.clone());
        prop_assert_eq!(row.dot(&vector), expected);
    }
}

#[test]
fn rows_at_the_limits_of_each_width_are_summed_in_the_narrowest_that_holds_them() {
    // Every weight at the largest magnitude of its width, of each sign and
    // of both, against entries at theirs, in the longest rows a model has
    // and far longer: the sum is the integers' and is taken in the
    // narrowest machine integers the widths allow.
    use Summation::{Bits64, Bits128};
    let cases: [(i64, i64, usize, Summation); 8] = [
        // Ternary weights and activations of ten bits.
        (1, 1023, 8192, Bits64),
        // The lookup form's widest weights and activations of ten bits.
        (4095, 1023, 8192, Bits64),
        // The wide lookup form's, and activations of twelve bits.
        (262_143, 4095, 1 << 16, Bits64),
        // Sixteen bits each, and a row as long as the bits left allow.
        (32_767, 32_767, 1 << 30, Bits64),
        // Thirty-two bits against thirty-two, in a row of one and longer.
        (i64::from(i32::MAX), i64::from(i32::MAX), 1, Bits64),
        (i64::from(i32::MAX), i64::from(i32::MAX), 1 << 16, Bits128),
        // Thirty-two against sixty-four.
        (i64::from(i32::MAX), i64::MAX, 3, Bits128),
        (i64::from(i32::MAX), i64::MAX, 1 << 16, Bits128),
    ];
    for (weight, entry, length, expected) in cases {
        // A row longer than a test holds is checked by its summation alone.
        let held = length.min(1 << 16);
        let weight_bits = 64 - weight.unsigned_abs().leading_zeros();
        let entry_bits = 64 - entry.unsigned_abs().leading_zeros();
        assert_eq!(Summation::of(weight_bits, entry_bits, length), expected, "{weight} · {entry}");
        for signs in [[1, 1], [-1, -1], [1, -1]] {
            let signed = |value: i64, index: usize| Integer::from(value * signs[index % 2]);
            let weights: Vec<Integer> = (0..held).map(|index| signed(weight, index)).collect();
            let vector: Vec<Integer> = (0..held).map(|index| signed(entry, index + 1)).collect();
            let row = WeightRow::new(ProductForm::Digits, 0, &weights).expect("digits hold any");
            let (summation, sum) = row.summed(&vector);
            assert_eq!(sum, row.integer_dot(&vector), "{weight} · {entry} × {held}");
            if held == length {
                assert_eq!(summation, expected, "{weight} · {entry} × {held}");
            }
        }
    }
    // The least values of sixteen and thirty-two bits, which have no
    // positive counterpart in their width.
    for (weight, entry, expected) in [
        (i64::from(i16::MIN), i64::from(i32::MIN), Bits128),
        (i64::from(i32::MIN), i64::MIN, Bits128),
    ] {
        let weights = vec![Integer::from(weight); 1 << 16];
        let vector = vec![Integer::from(entry); 1 << 16];
        let row = WeightRow::new(ProductForm::Digits, 0, &weights).expect("digits hold any");
        let sum = Integer::from_i128((i128::from(weight) * i128::from(entry)) << 16);
        assert_eq!(row.summed(&vector), (expected, sum), "{weight} · {entry}");
    }
}

#[test]
fn a_row_whose_sum_the_widths_do_not_bound_is_summed_on_integers() {
    // The bounds themselves: 63 bits of a sum in 64, 64 in 128, 127 in 128,
    // and 128 on integers.
    assert_eq!(Summation::of(31, 31, 1), Summation::Bits64);
    assert_eq!(Summation::of(32, 31, 1), Summation::Bits128);
    assert_eq!(Summation::of(32, 64, 1 << 30), Summation::Bits128);
    assert_eq!(Summation::of(32, 64, 1 << 31), Summation::Integers);
    // An entry past 64 bits, and weights held as integers.
    let row = WeightRow::new(ProductForm::Digits, 0, &[Integer::from(3), Integer::from(-5)])
        .expect("digits hold any");
    let vector = [Integer::from_i128(1 << 64), Integer::from(7)];
    let expected = Integer::from_i128((3 << 64) - 35);
    assert_eq!(row.summed(&vector), (Summation::Integers, expected));
    let wide = Integer::from_i128(1 << 40);
    let row =
        WeightRow::new(ProductForm::Digits, 0, &[wide, Integer::from(1)]).expect("digits hold any");
    let vector = [Integer::from(2), Integer::from(-1)];
    assert_eq!(row.summed(&vector), (Summation::Integers, Integer::from_i128((1 << 41) - 1)));
}
