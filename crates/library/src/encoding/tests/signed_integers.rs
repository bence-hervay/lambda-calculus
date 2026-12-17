use super::*;
use crate::number::Integer;
use crate::typed::{Fixed, Signed};

fn integer(number: i64) -> Integer {
    Integer::from(number)
}

#[test]
fn an_integer_is_zero_or_a_sign_and_a_magnitude() {
    assert_encodes_as::<Signed>(integer(0), "λz p n. z");
    assert_encodes_as::<Signed>(integer(1), "λz p n. p (λe z o. o (λe z o. e))");
    assert_encodes_as::<Signed>(
        integer(-6),
        "λz p n. n (λe z o. z (λe z o. o (λe z o. o (λe z o. e))))",
    );
    let mut store = TermStore::new();
    let large = -Integer::from(Natural::from(u64::MAX).power(3));
    let term = Signed::encode(&large, &mut store);
    assert_eq!(term.decode(&store), Ok(large));
}

#[test]
fn a_fixed_point_number_is_the_integer_that_counts_its_units() {
    // 1.5 with eight digits after the point is 384 units of 2⁻⁸.
    let mut store = TermStore::new();
    let one_and_a_half = <Fixed<8>>::encode(&integer(384), &mut store);
    let integer_term = Signed::encode(&integer(384), &mut store);
    assert_eq!(one_and_a_half.term(), integer_term.term());
    assert_eq!(one_and_a_half.representation(), integer_term);
    assert_eq!(<Fixed<8>>::represent(integer(-3)), integer(-3));
    assert_eq!(<Fixed<8>>::signature().to_string(), "Fixed 8");
    let (_, error) = decode_error::<Fixed<4>>("λz p n. p (λe z o. e)");
    assert_eq!(error.expected, <Fixed<4>>::signature());
    assert_eq!(error.found, Found::ZeroMagnitude);
}

#[test]
fn zero_has_no_sign() {
    let signed_zero = "λz p n. n (λe z o. e)";
    let signature = Signed::signature();
    assert_rejects::<Signed>(signed_zero, signature, Found::ZeroMagnitude, &[], signed_zero);
    let (_, error) = decode_error::<Signed>("λz p n. p (λe z o. e)");
    assert_eq!(
        error.to_string(),
        "expected a value of type `Signed`, found a sign on the magnitude zero (zero has no \
         sign)"
    );
}

#[test]
fn the_magnitude_is_a_canonical_numeral() {
    let padded = "λz p n. p (λe z o. o (λe z o. z (λe z o. e)))";
    let (_, error) = decode_error::<Signed>(padded);
    assert_eq!(error.expected, Binary::signature());
    assert_eq!(error.found, Found::LeadingZeroBit);
    assert_eq!(error.path, [DecodeStep::Magnitude, DecodeStep::Bits(2)]);
    let fields = Found::Fields { alternative: 1, expected: 1, found: 2 };
    let (_, error) = decode_error::<Signed>("λz p n. p (λe z o. e) (λe z o. e)");
    assert_eq!((error.found, error.path), (fields, vec![]));
    let (_, error) = decode_error::<Signed>("λz p. z");
    assert_eq!(error.found, Found::Binders { expected: 3, found: 2 });
}
