use super::*;
use crate::typed::Unary;

#[test]
fn a_unary_numeral_is_zero_or_a_successor() {
    assert_encodes_as::<Unary>(0, "λz s. z");
    assert_encodes_as::<Unary>(2, "λz s. s (λz s. s (λz s. z))");
    let mut store = TermStore::new();
    let large = Unary::encode(&100_000, &mut store);
    assert_eq!(large.decode(&store), Ok(100_000));
}

#[test]
fn a_unary_numeral_says_where_it_goes_wrong() {
    let (_, error) = decode_error::<Unary>("λz s. s (λz s. s (λz s. s))");
    assert_eq!(error.found, Found::Fields { alternative: 1, expected: 1, found: 0 });
    assert_eq!(error.path, [DecodeStep::Units(2)]);
    let (_, error) = decode_error::<Unary>("λf x. f x");
    assert_eq!(error.expected, Unary::signature());
    assert!(error.path.is_empty());
}
