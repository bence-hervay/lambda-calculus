use super::*;

#[test]
fn a_word_has_all_its_bits_the_zeros_on_top_included() {
    assert_encodes_as::<Word<0>>(natural(0), "λe z o. e");
    assert_encodes_as::<Word<3>>(natural(0), "λe z o. z (λe z o. z (λe z o. z (λe z o. e)))");
    assert_encodes_as::<Word<4>>(
        natural(2),
        "λe z o. z (λe z o. o (λe z o. z (λe z o. z (λe z o. e))))",
    );
    assert_encodes_as::<Word<2>>(natural(3), "λe z o. o (λe z o. o (λe z o. e))");
    let mut store = TermStore::new();
    let wide = Natural::from(u64::MAX).successor();
    let word = <Word<65>>::encode(&wide, &mut store);
    assert_eq!(word.decode(&store), Ok(wide));
}

#[test]
fn a_word_is_the_string_of_its_bits_and_a_numeral_only_if_its_top_bit_is_one() {
    let mut store = TermStore::new();
    let word = <Word<4>>::encode(&natural(5), &mut store);
    let bits: Typed<Bits> = word.representation();
    assert_eq!(bits.decode(&store), Ok(vec![true, false, true, false]));
    assert_eq!(<Word<4>>::represent(natural(5)), vec![true, false, true, false]);
    assert_eq!(Binary::decode(&store, word.term()).unwrap_err().found, Found::LeadingZeroBit);
    let full = <Word<3>>::encode(&natural(5), &mut store);
    assert_eq!(full.term(), Binary::encode(&natural(5), &mut store).term());
}

#[test]
fn a_string_of_another_length_is_not_the_word() {
    let two_bits = "λe z o. z (λe z o. o (λe z o. e))";
    let width = |expected, found| Found::Width { expected, found };
    assert_rejects::<Word<3>>(two_bits, <Word<3>>::signature(), width(3, 2), &[], two_bits);
    assert_rejects::<Word<1>>(two_bits, <Word<1>>::signature(), width(1, 2), &[], two_bits);
    let (_, error) = decode_error::<Word<3>>(two_bits);
    assert_eq!(
        error.to_string(),
        "expected a value of type `Word 3`, found 2 bit(s) where the word has 3"
    );
    // What is wrong inside is reported as for any string of bits.
    let (_, error) = decode_error::<Word<2>>("λe z o. z (λe z o. o (λa b. a))");
    assert_eq!(error.found, Found::Binders { expected: 3, found: 2 });
    assert_eq!(error.path, [DecodeStep::Bits(2)]);
}

#[test]
#[should_panic(expected = "a word of 3 bit(s) holds the numbers below 2^3, and 8 is not one")]
fn a_number_too_large_for_the_word_is_a_programming_error() {
    let mut store = TermStore::new();
    let _ = <Word<3>>::encode(&natural(8), &mut store);
}
