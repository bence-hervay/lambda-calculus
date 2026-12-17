//! An accumulator's digits: read back at their bounds, to spare, too few, dropped and the top ones found.

use super::*;

#[test]
fn an_accumulator_is_read_back_at_the_bounds_of_its_digits() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let accumulator = components.integer.accumulator;
    for value in bounds() {
        let store = library.store_mut();
        let read = accumulator.value().apply_to(value.clone(), store);
        assert_agrees(&mut library, &read);
        // The same integer arrived at by adding it to zero, by name and
        // prepared, and taken away again.
        let store = library.store_mut();
        let by_name =
            accumulator.add().apply(&accumulator.zero(), store).apply_to(value.clone(), store);
        let prepared = accumulator.prepare().apply_to(value.clone(), store);
        let added =
            accumulator.add_prepared().apply(&prepared, store).apply(&accumulator.zero(), store);
        let gone = accumulator.subtract_prepared().apply(&prepared, store).apply(&added, store);
        for sum in [by_name, added, gone] {
            let read = accumulator.value().apply(&sum, library.store_mut());
            assert_agrees(&mut library, &read);
        }
    }
}

#[test]
fn digits_to_spare_in_an_accumulator_change_no_sum() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let accumulator = components.integer.accumulator;
    let spare = [
        (&[0, 0, 0, 0][..], false, 0),
        (&[3, 3, 3][..], true, -1),
        (&[2, 0, 0][..], false, 2),
        (&[1, 3, 3, 3][..], true, -3),
    ];
    for (digits, negative, value) in spare {
        for x in [0, 1, -1, 3, -4, 61, -64, 1000, -1000] {
            let store = library.store_mut();
            let into: Specified<Accumulator> = Specified::new(
                Typed::assume(write_digits(digits, negative, store)),
                Integer::from(value),
            );
            let prepared = accumulator.prepare().apply_to(Integer::from(x), store);
            let sums = [
                accumulator.add().apply(&into, store).apply_to(Integer::from(x), store),
                accumulator.subtract().apply(&into, store).apply_to(Integer::from(x), store),
                accumulator.add_prepared().apply(&prepared, store).apply(&into, store),
                accumulator.subtract_prepared().apply(&prepared, store).apply(&into, store),
            ];
            for sum in sums {
                assert_agrees(&mut library, &sum);
            }
        }
    }
}

#[test]
fn a_number_longer_than_the_accumulator_takes_the_end_with_it() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let accumulator = components.integer.accumulator;
    let long = Integer::from(Natural::from(1_u64) << 40);
    let one = Integer::from(1);
    for start in [0, 1, -1, 2, -2] {
        for x in [long.clone(), -&long, &long - &one, -(&long - &one), &long + &one] {
            let store = library.store_mut();
            let into = Specified::<Accumulator>::value(Integer::from(start), store);
            let prepared = accumulator.prepare().apply_to(x.clone(), store);
            let sums = [
                accumulator.add().apply(&into, store).apply_to(x.clone(), store),
                accumulator.subtract().apply(&into, store).apply_to(x.clone(), store),
                accumulator.add_prepared().apply(&prepared, store).apply(&into, store),
                accumulator.subtract_prepared().apply(&prepared, store).apply(&into, store),
            ];
            for sum in sums {
                assert_agrees(&mut library, &sum);
            }
        }
    }
}

#[test]
fn dropping_digits_rounds_down_and_says_whether_any_was_not_zero() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let accumulator = components.integer.accumulator;
    let mut values = bounds();
    values.extend([Integer::from(Natural::from(1_u64) << 47), Integer::from(-(1_i64 << 40) - 5)]);
    for value in values {
        for digits in [0_u64, 1, 2, 5, 23, 40] {
            let store = library.store_mut();
            let into = Specified::<Accumulator>::value(value.clone(), store);
            let dropped = accumulator.drop_digits().apply_to(digits, store).apply(&into, store);
            assert_agrees(&mut library, &dropped);
        }
    }
    // Spare digits above the value are dropped like any other.
    let store = library.store_mut();
    let spare: Specified<Accumulator> = Specified::new(
        Typed::assume(write_digits(&[0, 1, 0, 0, 3, 3], true, store)),
        Integer::from(-252),
    );
    let dropped = accumulator.drop_digits().apply_to(1, store).apply(&spare, store);
    assert_eq!(dropped.reference(), Ok(&(Integer::from(-63), false)));
    assert_agrees(&mut library, &dropped);
}

#[test]
fn the_top_bits_of_a_magnitude_are_found_with_the_count_and_the_sticky_bit_below() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let accumulator = components.integer.accumulator;
    let mut values = bounds();
    for bits in [1_u64, 2, 3, 4, 5, 6, 7, 8, 24, 25, 47, 48] {
        let power = Integer::from(Natural::from(1_u64) << bits);
        let one = Integer::from(1);
        for value in [&power - &one, power.clone(), &power + &one] {
            values.push(-value.clone());
            values.push(value);
        }
    }
    values.extend([Integer::from(0b1011_0110_i64), Integer::from(-0b1011_0110_i64)]);
    for value in values {
        for bits in [0_u64, 1, 2, 3, 4, 5, 6, 24, 25, 53] {
            let store = library.store_mut();
            let into = Specified::<Accumulator>::value(value.clone(), store);
            let top = accumulator.top().apply_to(bits, store).apply(&into, store);
            assert_agrees(&mut library, &top);
        }
    }
    // Spare digits above, zeros above a positive number and threes above
    // a negative one, are no part of the length.
    for (digits, negative, value) in [(&[2, 1, 0, 0][..], false, 6), (&[2, 2, 3, 3][..], true, -6)]
    {
        let store = library.store_mut();
        let spare: Specified<Accumulator> = Specified::new(
            Typed::assume(write_digits(digits, negative, store)),
            Integer::from(value),
        );
        let top = accumulator.top().apply_to(2, store).apply(&spare, store);
        assert_eq!(top.reference(), Ok(&(Natural::from(3_u64), (Natural::from(1_u64), false))));
        assert_agrees(&mut library, &top);
    }
}

#[test]
fn an_accumulator_is_its_integer() {
    let mut store = lambda_term::TermStore::new();
    for value in bounds() {
        let term = Accumulator::encode(&value, &mut store).term();
        assert_eq!(Accumulator::decode(&store, term), Ok(value));
    }
}
