use super::*;
use crate::typed::{Decimal, Digit, Represented};

#[test]
fn a_digit_is_one_of_ten_constructors() {
    assert_encodes_as::<Digit>(0, "λa b c d e f g h i j. a");
    assert_encodes_as::<Digit>(7, "λa b c d e f g h i j. h");
    assert_encodes_as::<Digit>(9, "λa b c d e f g h i j. j");
    let (_, error) = decode_error::<Digit>("λa b c. a");
    assert_eq!(error.found, Found::Binders { expected: 10, found: 3 });
}

#[test]
#[should_panic(expected = "a decimal digit is below ten, and 10 is not")]
fn a_digit_of_ten_is_a_programming_error() {
    let _ = Digit::encode(&10, &mut TermStore::new());
}

#[test]
fn a_decimal_number_is_its_digits_most_significant_first() {
    let two = "λa b c d e f g h i j. c";
    let zero = "λa b c d e f g h i j. a";
    let five = "λa b c d e f g h i j. f";
    assert_encodes_as::<Decimal>(
        natural(205),
        &format!("λn c. c ({two}) (λn c. c ({zero}) (λn c. c ({five}) (λn c. n)))"),
    );
    assert_encodes_as::<Decimal>(natural(0), &format!("λn c. c ({zero}) (λn c. n)"));
    assert_eq!(Decimal::represent(natural(1_000)), [1, 0, 0, 0]);
    let mut store = TermStore::new();
    let large = Natural::from(u64::MAX).power(3);
    let term = Decimal::encode(&large, &mut store);
    assert_eq!(term.decode(&store), Ok(large.clone()));
    assert_eq!(term.representation().decode(&store).unwrap().len(), large.to_string().len());
}

#[test]
fn a_decimal_number_has_a_digit_and_no_zero_in_front() {
    let zero = "λa b c d e f g h i j. a";
    let one = "λa b c d e f g h i j. b";
    let (_, error) = decode_error::<Decimal>("λn c. n");
    assert_eq!((error.expected, error.found), (Decimal::signature(), Found::NoDigits));
    let (_, error) =
        decode_error::<Decimal>(&format!("λn c. c ({zero}) (λn c. c ({one}) (λn c. n))"));
    assert_eq!(error.found, Found::LeadingZeroDigit);
    assert_eq!(
        error.to_string(),
        "expected a value of type `Decimal`, found a number whose first digit is a zero \
         before others (not canonical)"
    );
    let (_, error) = decode_error::<Decimal>("λn c. c (λa b. a) (λn c. n)");
    assert_eq!(error.expected, Digit::signature());
    assert_eq!(error.path, [DecodeStep::Element(0)]);
}

proptest! {
    #[test]
    fn decimal_numbers_survive_the_round_trip(number in naturals()) {
        let mut store = TermStore::new();
        let term = Decimal::encode(&number, &mut store);
        prop_assert_eq!(term.decode(&store), Ok(number));
    }
}
