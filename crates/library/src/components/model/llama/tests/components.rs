//! The components of a step, natively: products, attention, the gated units and the choice.

use super::*;

#[test]
fn every_row_is_rescaled_by_its_own_multiplier() {
    let rows = vec![integers(&[1, 2]), integers(&[3, -4])];
    let matrix = WeightMatrix::new(rows, vec![multiplier(1, 0), multiplier(3, 1)]).unwrap();
    // 17, and −9 · 3 / 2 = −13.5.
    assert_eq!(apply(&matrix, &integers(&[5, 6])), integers(&[17, -14]));
}

#[test]
fn one_position_receives_its_value_and_equal_scores_their_mean() {
    let widths = Widths::DEFAULT;
    let powers = PowerTable::new(widths.exponent, widths.power);
    let query = integers(&[3, 1]);
    let key = integers(&[1, 2]);
    let value = integers(&[100]);
    let one = attended(&query, &[&key], &[&value], &powers, &widths);
    assert_eq!(one, value);
    let other = integers(&[201]);
    let two = attended(&query, &[&key, &key], &[&value, &other], &powers, &widths);
    assert_eq!(two, integers(&[151]), "150.5, a half away from zero");
}

#[test]
fn a_score_past_the_table_receives_nothing() {
    let widths = Widths::DEFAULT;
    let powers = PowerTable::new(widths.exponent, widths.power);
    let query = integers(&[1 << 20]);
    let (near, far) = (integers(&[1 << 20]), integers(&[0]));
    let (kept, lost) = (integers(&[-37, 5]), integers(&[1_000, 1_000]));
    let received = attended(&query, &[&near, &far], &[&kept, &lost], &powers, &widths);
    assert_eq!(received, kept);
}

#[test]
fn the_gated_unit_is_the_gate_function_times_the_up_projection() {
    let widths = Widths::DEFAULT;
    let gates = GateTable::new(widths.gate);
    // silu(1) · 2 at eight bits: 187 · 512 / 256.
    let hidden =
        gated(&integers(&[256, -5_000]), &integers(&[512, 7]), &gates, widths.hidden_places());
    assert_eq!(hidden, integers(&[374, 0]));
}

#[test]
fn the_first_greatest_logit_is_chosen() {
    assert_eq!(choose(&integers(&[1, 5, 5, 2])), TokenId::new(1));
    assert_eq!(residual(&integers(&[1, 2]), &integers(&[-3, 4])), integers(&[-2, 6]));
}

#[test]
fn the_squared_rectifier_squares_what_is_above_zero_and_drops_the_rest() {
    let gate = [3, -1, 0, 3].map(Integer::from);
    let up = [-5, 7, 9, 7].map(Integer::from);
    let unit = squared_gated(&gate, &up, Places(0));
    assert_eq!(unit, [-45, 0, 0, 63].map(Integer::from));
    // 63 / 4 is 15.75, and -45 / 4 is -11.25.
    assert_eq!(squared_gated(&gate, &up, Places(2)), [-11, 0, 0, 16].map(Integer::from));
}
