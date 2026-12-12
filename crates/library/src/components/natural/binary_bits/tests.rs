use proptest::prelude::*;

use super::super::testing::{EDGES, numbers, wide_numbers};
use crate::StandardLibrary;
use crate::number::Natural;
use crate::testing::{agrees, assert_agrees};

/// Numbers of places: none, a few, and past the length of every edge.
const PLACES: [u64; 7] = [0, 1, 2, 7, 31, 64, 70];

#[test]
fn shifts_and_low_bits_are_right_at_the_edges() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let bits = components.natural.binary_bits;
    for number in EDGES {
        for places in PLACES {
            let store = library.store_mut();
            let left = bits.shift_left().apply_to(number, store).apply_to(places, store);
            let right = bits.shift_right().apply_to(number, store).apply_to(places, store);
            let low = bits.low_bits().apply_to(number, store).apply_to(places, store);
            let wide = Natural::from(number);
            assert_eq!(*left.reference().unwrap(), &wide << places);
            assert_eq!(*right.reference().unwrap(), &wide >> places);
            let mask = (Natural::one() << places).predecessor();
            assert_eq!(*low.reference().unwrap(), wide & mask, "{number} mod 2^{places}");
            assert_agrees(&mut library, &left);
            assert_agrees(&mut library, &right);
            assert_agrees(&mut library, &low);
        }
    }
}

#[test]
fn the_connectives_are_right_at_the_edges_and_leave_no_leading_zero() {
    // The decoder rejects a leading zero bit, so agreeing with the
    // reference means being canonical: `x and y` and `x xor x` are zero or
    // short whenever the top bits cancel.
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let bits = components.natural.binary_bits;
    for left in EDGES {
        for right in EDGES {
            let store = library.store_mut();
            let and = bits.and().apply_to(left, store).apply_to(right, store);
            let or = bits.or().apply_to(left, store).apply_to(right, store);
            let xor = bits.xor().apply_to(left, store).apply_to(right, store);
            let equal = bits.equal_direct().apply_to(left, store).apply_to(right, store);
            assert_eq!(*and.reference().unwrap(), left & right);
            assert_eq!(*or.reference().unwrap(), left | right);
            assert_eq!(*xor.reference().unwrap(), left ^ right);
            assert_eq!(*equal.reference().unwrap(), left == right);
            assert_agrees(&mut library, &and);
            assert_agrees(&mut library, &or);
            assert_agrees(&mut library, &xor);
            assert_agrees(&mut library, &equal);
        }
    }
}

#[test]
fn the_bit_length_counts_the_bits() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let bit_length = components.natural.binary_bits.bit_length();
    for (number, bits) in
        [(0, 0), (1, 1), (2, 2), (3, 2), (4, 3), (255, 8), (256, 9), (u64::MAX, 64)]
    {
        let store = library.store_mut();
        let counted = bit_length.apply_to(number, store);
        assert_eq!(*counted.reference().unwrap(), bits, "{number}");
        assert_agrees(&mut library, &counted);
    }
    let store = library.store_mut();
    let wide = bit_length.apply_to(Natural::one() << 1_000, store);
    assert_eq!(*wide.reference().unwrap(), 1_001);
    assert_agrees(&mut library, &wide);
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn the_operations_on_bits_agree_with_their_references(
        left in wide_numbers(),
        right in wide_numbers(),
        places in 0_u64..200,
    ) {
        let StandardLibrary { mut library, components } = StandardLibrary::new();
        let bits = components.natural.binary_bits;
        let store = library.store_mut();
        let numbers = [
            bits.and().apply_to(left.clone(), store).apply_to(right.clone(), store),
            bits.or().apply_to(left.clone(), store).apply_to(right.clone(), store),
            bits.xor().apply_to(left.clone(), store).apply_to(right.clone(), store),
            bits.shift_left().apply_to(left.clone(), store).apply_to(places, store),
            bits.shift_right().apply_to(left.clone(), store).apply_to(places, store),
            bits.low_bits().apply_to(left.clone(), store).apply_to(places, store),
            bits.bit_length().apply_to(left.clone(), store),
        ];
        for result in &numbers {
            agrees(&mut library, result)?;
        }
        let store = library.store_mut();
        let equal = bits.equal_direct().apply_to(left.clone(), store).apply_to(right, store);
        let same = bits.equal_direct().apply_to(left.clone(), store).apply_to(left, store);
        agrees(&mut library, &equal)?;
        agrees(&mut library, &same)?;
    }

    #[test]
    fn xor_undoes_itself(left in numbers(), right in numbers()) {
        let StandardLibrary { mut library, components } = StandardLibrary::new();
        let xor = components.natural.binary_bits.xor();
        let store = library.store_mut();
        let once = xor.apply_to(left, store).apply_to(right, store);
        let twice = xor.apply(&once, store).apply_to(right, store);
        prop_assert_eq!(twice.reference().unwrap(), &Natural::from(left));
        agrees(&mut library, &twice)?;
    }
}
