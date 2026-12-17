use super::*;
use crate::number::{Integer, integers};
use crate::typed::LookupRow;

/// The end of a row of two digits.
const END: &str = "(λt a b k f. f a b)";

#[test]
fn a_weight_is_the_paths_of_its_signed_digits_into_its_table() {
    // Tables one choice deep: 6 is −2 + 4·2, the entry of two taken away
    // from the units and the entry of two added to the fours; −1 is the
    // entry of one taken away; zero leaves both accumulators as they are.
    let two = "(λc d e f. e)";
    let one = "(λc d e f. d)";
    let (add, subtract) = ("(λx y. x)", "(λx y. y)");
    let six = format!("(λt a b k. k (t {two} {subtract} a) (t {two} {add} b))");
    let minus_one = format!("(λt a b k. k (t {one} {subtract} a) b)");
    let zero = "(λt a b k. k a b)";
    assert_encodes_as::<LookupRow<1, 2>>(
        integers(&[6, -1, 0, 6]),
        &format!("λs. s {six} {minus_one} {zero} {six} {END}"),
    );
    assert_encodes_as::<LookupRow<1, 2>>(Vec::new(), &format!("λs. s {END}"));
}

#[test]
fn every_weight_of_twelve_bits_is_read_back_from_its_row() {
    let mut store = TermStore::new();
    let weights: Vec<Integer> = (-4095_i64..=4095).map(Integer::from).collect();
    let row = <LookupRow<3, 2>>::encode(&weights, &mut store);
    assert_eq!(row.decode(&store), Ok(weights));
    let single = <LookupRow<6, 1>>::encode(&integers(&[4095, -4095, 0, 64]), &mut store);
    assert_eq!(single.decode(&store), Ok(integers(&[4095, -4095, 0, 64])));
}

#[test]
fn every_weight_of_fourteen_bits_and_the_widest_of_three_digits_are_read_back() {
    let mut store = TermStore::new();
    let mut weights: Vec<Integer> = (-8191_i64..=8191).map(Integer::from).collect();
    weights.extend(integers(&[262_143, -262_143, 133_120, -131_072]));
    let row = <LookupRow<3, 3>>::encode(&weights, &mut store);
    assert_eq!(row.decode(&store), Ok(weights));
}

#[test]
fn a_weight_split_into_other_digits_that_fit_reads_the_same() {
    // 6 as 2 + 4·1, which the encoder does not write.
    let source = format!(
        "λs. s (λt a b k. k (t (λc d e f. e) (λx y. x) a) (t (λc d e f. d) (λx y. x) b)) {END}"
    );
    let mut store = TermStore::new();
    let term = parse(&mut store, &source);
    assert_eq!(<LookupRow<1, 2>>::decode(&store, term), Ok(integers(&[6])));
}

#[test]
fn a_term_that_is_not_a_row_of_lookups_is_told_where() {
    let row = <LookupRow<1, 2>>::signature;
    let element = |position| [DecodeStep::Element(position)];
    let two = Found::Binders { expected: 1, found: 2 };
    assert_rejects::<LookupRow<1, 2>>("λf x. f x", row(), two, &[], "λf x. f x");
    assert_rejects::<LookupRow<1, 2>>("λs. s", row(), Found::Body, &[], "λs. s");
    let three = Found::Binders { expected: 4, found: 3 };
    let short = format!("λs. s (λt a b. a) {END}");
    assert_rejects::<LookupRow<1, 2>>(&short, row(), three, &element(0), "λt a b. a");
    let choice = "λt a b k. k (t (λx y. x) (λx y. x) a) b";
    let wrong_choice = format!("λs. s ({choice}) {END}");
    assert_rejects::<LookupRow<1, 2>>(&wrong_choice, row(), Found::Body, &element(0), choice);
    let swapped = "λt a b k f. f b a";
    let wrong_end = format!("λs. s (λt a b k. k a b) ({swapped})");
    assert_rejects::<LookupRow<1, 2>>(&wrong_end, row(), Found::Body, &element(1), swapped);
    let deep = "λt a b k. k (t (λc d e f. e) (λc d e f. e) (λx y. x) a) b";
    let too_deep = format!("λs. s ({deep}) {END}");
    assert_rejects::<LookupRow<1, 2>>(&too_deep, row(), Found::Body, &element(0), deep);
}

#[test]
#[should_panic(expected = "a weight of 16 is more than the 15 a row of")]
fn a_weight_too_wide_for_the_row_is_a_programming_error() {
    let mut store = TermStore::new();
    let _ = <LookupRow<1, 2>>::encode(&integers(&[3, 16]), &mut store);
}
