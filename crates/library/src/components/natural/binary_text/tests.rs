use proptest::prelude::*;

use super::super::testing::{EDGES, numbers, wide_numbers};
use crate::StandardLibrary;
use crate::number::Natural;
use crate::testing::{agrees, assert_agrees};

#[test]
fn every_digit_has_its_value() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let from_digit = components.natural.binary_text.from_digit();
    for digit in 0..10 {
        let value = from_digit.apply_to(digit, library.store_mut());
        assert_eq!(*value.reference().unwrap(), Natural::from(u64::from(digit)));
        assert_agrees(&mut library, &value);
    }
}

#[test]
fn decimal_digits_are_right_at_the_edges() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let text = components.natural.binary_text;
    for number in EDGES.into_iter().chain([9, 10, 11, 99, 100, 101, 1_000_000, 4_294_967_295]) {
        let store = library.store_mut();
        let tenths = text.divide_by_ten().apply_to(Natural::from(number), store);
        let digits = text.to_decimal().apply_to(Natural::from(number), store);
        let expected: Vec<u8> = number.to_string().bytes().map(|byte| byte - b'0').collect();
        let read = text.from_decimal().apply_to(expected.clone(), store);
        assert_eq!(
            *tenths.reference().unwrap(),
            (Natural::from(number / 10), u8::try_from(number % 10).unwrap())
        );
        assert_eq!(*digits.representation().reference().unwrap(), expected);
        assert_eq!(*read.reference().unwrap(), Natural::from(number));
        assert_agrees(&mut library, &tenths);
        assert_agrees(&mut library, &digits);
        assert_agrees(&mut library, &read);
    }
}

#[test]
fn zero_is_the_digit_zero_and_any_zeros_read_as_zero() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let text = components.natural.binary_text;
    let store = library.store_mut();
    let zero = text.to_decimal().apply_to(Natural::zero(), store);
    assert_eq!(*zero.representation().reference().unwrap(), [0]);
    assert_agrees(&mut library, &zero);
    for digits in [vec![], vec![0], vec![0, 0, 0]] {
        let read = text.from_decimal().apply_to(digits, library.store_mut());
        assert_eq!(*read.reference().unwrap(), Natural::zero());
        assert_agrees(&mut library, &read);
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    #[test]
    fn decimal_digits_agree_with_their_reference(number in numbers()) {
        let StandardLibrary { mut library, components } = StandardLibrary::new();
        let text = components.natural.binary_text;
        let store = library.store_mut();
        let digits = text.to_decimal().apply_to(Natural::from(number), store);
        let tenths = text.divide_by_ten().apply_to(Natural::from(number), store);
        agrees(&mut library, &digits)?;
        agrees(&mut library, &tenths)?;
    }

    #[test]
    fn wide_numbers_are_written_and_read_back(number in wide_numbers()) {
        let StandardLibrary { mut library, components } = StandardLibrary::new();
        let text = components.natural.binary_text;
        let store = library.store_mut();
        let digits = text.to_decimal().apply_to(number.clone(), store);
        agrees(&mut library, &digits)?;
        let spelled: Vec<u8> = number.to_string().bytes().map(|byte| byte - b'0').collect();
        let read = text.from_decimal().apply_to(spelled, library.store_mut());
        agrees(&mut library, &read)?;
    }

    #[test]
    fn any_digits_are_read_zeros_in_front_included(
        digits in proptest::collection::vec(0_u8..10, 0..30),
    ) {
        let StandardLibrary { mut library, components } = StandardLibrary::new();
        let read = components.natural.binary_text.from_decimal().apply_to(digits, library.store_mut());
        agrees(&mut library, &read)?;
    }
}
