//! The tables a step reads: the rotary angles, the powers and the gate function.

use super::*;

#[test]
fn the_rotary_table_holds_the_cosine_and_sine_of_every_pair() {
    let table = RotaryTable::new(3, 2, 10_000.0, Fraction(14));
    assert_eq!(table.positions(), 3);
    let row = |position| -> Vec<(i64, i64)> {
        table
            .row(position)
            .iter()
            .map(|(c, s)| (i64::try_from(c).unwrap(), i64::try_from(s).unwrap()))
            .collect()
    };
    assert_eq!(row(0), [(16_384, 0), (16_384, 0)]);
    // An angle of one radian, and of a hundredth: 10 000^(−2/4) = 0.01.
    assert_eq!(row(1), [(8_852, 13_787), (16_383, 164)]);
}

#[test]
fn the_first_position_turns_nothing_and_a_quarter_turn_swaps_a_pair() {
    let vector = integers(&[3, -5, 7, 11]);
    let still = [(Integer::from(1 << 14), Integer::zero())];
    assert_eq!(rotate(&vector, &still, Fraction(14)), vector);
    let quarter = [(Integer::zero(), Integer::from(1 << 14))];
    assert_eq!(rotate(&vector, &quarter, Fraction(14)), integers(&[5, 3, -11, 7]));
}

#[test]
fn the_power_table_halves_every_sixteen_distances_and_ends_in_zero() {
    let table = PowerTable::new(Fraction(4), Fraction(10));
    let get = |distance: u64| table.get(&Natural::from(distance));
    assert_eq!(table.entries().len(), 178);
    assert_eq!([get(0), get(16), get(32)], [1024, 512, 256].map(Natural::from));
    // 2^(10 − 176/16) is a half, which rounds up to one; after it zero.
    assert_eq!([get(176), get(177), get(178)], [1, 0, 0].map(Natural::from));
    assert_eq!(table.get(&(Natural::one() << 100)), Natural::zero());
}

#[test]
fn the_gate_function_is_zero_below_the_table_and_the_identity_above() {
    let table = GateTable::new(Fraction(8));
    assert_eq!(table.limit(), 4_096);
    let get = |g: i64| table.get(&Integer::from(g));
    // silu(1) = 0.731, silu(−1) = −0.269, at eight bits.
    assert_eq!(vec![get(0), get(256), get(-256)], integers(&[0, 187, -69]));
    assert_eq!(vec![get(-4_097), get(4_096), get(5_000)], integers(&[0, 4_096, 5_000]));
    let huge = Integer::from(1).shift_left(70);
    assert_eq!(table.get(&huge), huge);
    assert_eq!(table.get(&-huge.clone()), Integer::zero());
}
