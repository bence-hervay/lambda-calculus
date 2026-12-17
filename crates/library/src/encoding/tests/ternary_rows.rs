use super::*;
use crate::number::{Integer, integers};
use crate::typed::TernaryRow;

const MINUS: &str = "(λa b c. a)";
const ZERO: &str = "(λa b c. b)";
const PLUS: &str = "(λa b c. c)";
const ADD: &str = "(λx y. x)";
const SUBTRACT: &str = "(λx y. y)";
/// The end of a row whose last block is full.
const FULL: &str = "(λT acc k f. f acc (λf x. x))";

#[test]
fn a_block_is_the_path_of_its_canonical_pattern_and_the_field_of_its_sign() {
    // Blocks of two: 1 −1 is its own pattern, added; 0 0 is a block of
    // zeros; −1 alone, padded with a zero, is the pattern 1 0 taken
    // away, and the end says that one zero was padding.
    let first = format!("(λT acc k. k (T {PLUS} {MINUS} {ADD} acc))");
    let zeros = "(λT acc k. k acc)";
    let last = format!("(λT acc k. k (T {PLUS} {ZERO} {SUBTRACT} acc))");
    let end = "(λT acc k f. f acc (λf x. f x))";
    assert_encodes_as::<TernaryRow<2>>(
        integers(&[1, -1, 0, 0, -1]),
        &format!("λs. s {first} {zeros} {last} {end}"),
    );
    assert_encodes_as::<TernaryRow<2>>(Vec::new(), &format!("λs. s {FULL}"));
}

#[test]
fn every_pattern_of_a_block_is_read_back_from_its_row() {
    let mut store = TermStore::new();
    for length in [0_i64, 1, 3, 4, 5, 243 * 5, 243 * 5 - 2] {
        let weights: Vec<Integer> = (0..length)
            .map(|place| {
                Integer::from(place / 3_i64.pow(u32::try_from(place % 5).unwrap()) % 3 - 1)
            })
            .collect();
        let four = <TernaryRow<4>>::encode(&weights, &mut store);
        assert_eq!(four.decode(&store), Ok(weights.clone()), "{length} weights in fours");
        let five = <TernaryRow<5>>::encode(&weights, &mut store);
        assert_eq!(five.decode(&store), Ok(weights), "{length} weights in fives");
    }
}

#[test]
fn a_block_that_is_not_canonical_reads_as_the_weights_it_adds() {
    // −1 1 taken away is 1 −1; and zeros through the table are zeros.
    let source = format!(
        "λs. s (λT acc k. k (T {MINUS} {PLUS} {SUBTRACT} acc)) \
         (λT acc k. k (T {ZERO} {ZERO} {ADD} acc)) {FULL}"
    );
    let mut store = TermStore::new();
    let term = parse(&mut store, &source);
    assert_eq!(<TernaryRow<2>>::decode(&store, term), Ok(integers(&[1, -1, 0, 0])));
}

#[test]
fn a_term_that_is_not_a_row_of_ternary_blocks_is_told_where() {
    let row = <TernaryRow<2>>::signature;
    let element = |position| [DecodeStep::Element(position)];
    let two = Found::Binders { expected: 1, found: 2 };
    assert_rejects::<TernaryRow<2>>("λf x. f x", row(), two, &[], "λf x. f x");
    assert_rejects::<TernaryRow<2>>("λs. s", row(), Found::Body, &[], "λs. s");
    let short = format!("λs. s (λT acc. acc) {FULL}");
    let three = Found::Binders { expected: 3, found: 2 };
    assert_rejects::<TernaryRow<2>>(&short, row(), three, &element(0), "λT acc. acc");
    let four_ways = format!("λT acc k. k (T (λa b c d. a) {ZERO} {ADD} acc)");
    let wrong_choice = format!("λs. s ({four_ways}) {FULL}");
    assert_rejects::<TernaryRow<2>>(&wrong_choice, row(), Found::Body, &element(0), &four_ways);
    let one_choice = format!("λT acc k. k (T {PLUS} {ADD} acc)");
    let too_short = format!("λs. s ({one_choice}) {FULL}");
    assert_rejects::<TernaryRow<2>>(&too_short, row(), Found::Body, &element(0), &one_choice);
    let swapped = "λT acc k f. f k (λf x. x)";
    let wrong_end = format!("λs. s (λT acc k. k acc) ({swapped})");
    assert_rejects::<TernaryRow<2>>(&wrong_end, row(), Found::Body, &element(1), swapped);
    // Padding of a whole block, and padding over a weight that is not
    // zero.
    let whole = "λT acc k f. f acc (λf x. f (f x))";
    let padded_block = format!("λs. s (λT acc k. k acc) ({whole})");
    assert_rejects::<TernaryRow<2>>(&padded_block, row(), Found::Body, &element(1), whole);
    let one = "λT acc k f. f acc (λf x. f x)";
    let over = format!("λs. s (λT acc k. k (T {PLUS} {PLUS} {ADD} acc)) ({one})");
    assert_rejects::<TernaryRow<2>>(&over, row(), Found::Body, &element(1), one);
}

#[test]
#[should_panic(expected = "a weight of 2 is more than the 1 a row of")]
fn a_weight_past_one_is_a_programming_error() {
    let mut store = TermStore::new();
    let _ = <TernaryRow<4>>::encode(&integers(&[1, 0, 2]), &mut store);
}
