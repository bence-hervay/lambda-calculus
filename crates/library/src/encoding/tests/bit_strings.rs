use super::*;

#[test]
fn a_string_of_bits_is_a_numeral_that_may_end_in_zero_bits() {
    assert_encodes_as::<Bits>(vec![], "λe z o. e");
    assert_encodes_as::<Bits>(vec![false], "λe z o. z (λe z o. e)");
    assert_encodes_as::<Bits>(
        vec![true, false, false],
        "λe z o. o (λe z o. z (λe z o. z (λe z o. e)))",
    );
}

#[test]
fn a_canonical_numeral_is_the_string_of_its_bits() {
    let mut store = TermStore::new();
    for number in [0, 1, 2, 6, 13, u64::MAX] {
        let numeral = Binary::encode(&natural(number), &mut store);
        let bits = Binary::represent(natural(number));
        assert_eq!(Bits::encode(&bits, &mut store).term(), numeral.term(), "{number}");
        // The handle of the numeral is a handle of its bits …
        let seen_as_bits: Typed<Bits> = numeral.representation();
        assert_eq!(seen_as_bits.decode(&store), Ok(bits));
    }
    // … but not every string of bits is a numeral.
    let padded = Bits::encode(&vec![true, false], &mut store);
    let error = Binary::decode(&store, padded.term()).unwrap_err();
    assert_eq!(error.found, Found::LeadingZeroBit);
    assert_eq!(error.path, [DecodeStep::Bits(2)]);
}

#[test]
fn a_string_of_bits_must_be_bits_all_the_way() {
    let two = Found::Binders { expected: 3, found: 2 };
    let source = "λe z o. z (λe z o. z (λa b. a))";
    assert_rejects::<Bits>(source, Bits::signature(), two, &[DecodeStep::Bits(2)], "λa b. a");
    let (_, error) = decode_error::<Bits>("λe z o. z");
    assert_eq!(error.found, Found::Fields { alternative: 1, expected: 1, found: 0 });
}
