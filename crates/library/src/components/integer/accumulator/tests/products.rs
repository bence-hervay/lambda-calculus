//! Sums of products, against the product of integers: the multiplier, dot products and the rows of every form.

use super::*;

#[test]
fn weights_of_every_level_add_their_products() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let accumulator = components.integer.accumulator;
    let mut weights: Vec<i64> = (-17..=17).collect();
    weights.extend([255, -256, 257, 4095, -4096, 65_535, -65_536, 65_537, 1 << 20]);
    for w in weights {
        for x in [0, 1, -1, 7, -255, 70_000] {
            let store = library.store_mut();
            let weighed = accumulator.weight().apply_to(Integer::from(w), store);
            let prepared = accumulator.prepare().apply_to(Integer::from(x), store);
            let into = Specified::<Accumulator>::value(Integer::from(-100), store);
            let sum = weighed.apply(&prepared, store).apply(&into, store);
            let read = accumulator.value().apply(&sum, store);
            assert_agrees(&mut library, &read);
        }
    }
}

/// Rows, a weight size and a vector, for every path a row can take: one
/// row and many, ternary weights, and weights past sixteen and sixty-five
/// thousand.
fn product_case() -> impl Strategy<Value = (Vec<Vec<Integer>>, Vec<Integer>)> {
    (
        prop::sample::select(vec![1_usize, 3, 7, 8, 9, 12]),
        prop::sample::select(vec![0_usize, 1, 4, 11]),
        prop::sample::select(vec![1_u32, 2, 4, 8, 12, 18]),
    )
        .prop_flat_map(|(rows, columns, bits)| (matrix(rows, columns, bits), vector(columns)))
}

/// Rows, a weight size of at most twelve bits and a vector: what the rows
/// of lookups hold, from ternary weights to the widest.
fn lookup_case() -> impl Strategy<Value = (Vec<Vec<Integer>>, Vec<Integer>)> {
    (
        prop::sample::select(vec![1_usize, 3, 8, 12]),
        prop::sample::select(vec![0_usize, 1, 4, 11]),
        prop::sample::select(vec![1_u32, 2, 6, 7, 11, 12]),
    )
        .prop_flat_map(|(rows, columns, bits)| (matrix(rows, columns, bits), vector(columns)))
}

/// Rows, a weight size of up to eighteen bits and a vector: what the wide
/// rows of lookups hold, from ternary weights to the widest, fourteen bits
/// among them.
fn wide_lookup_case() -> impl Strategy<Value = (Vec<Vec<Integer>>, Vec<Integer>)> {
    (
        prop::sample::select(vec![1_usize, 3, 8, 12]),
        prop::sample::select(vec![0_usize, 1, 4, 11]),
        prop::sample::select(vec![1_u32, 7, 12, 13, 14, 18]),
    )
        .prop_flat_map(|(rows, columns, bits)| (matrix(rows, columns, bits), vector(columns)))
}

/// Rows of ternary weights and a vector, of every length about a block of
/// four and of five: none, short of one, one, past one and past two.
fn ternary_case() -> impl Strategy<Value = (Vec<Vec<Integer>>, Vec<Integer>)> {
    (
        prop::sample::select(vec![1_usize, 3, 8, 12]),
        prop::sample::select(vec![0_usize, 1, 3, 4, 5, 9, 11, 20]),
    )
        .prop_flat_map(|(rows, columns)| (matrix(rows, columns, 1), vector(columns)))
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn wide_lookup_rows_are_the_product_of_integers_for_every_weight_of_eighteen_bits(
        (m, v) in wide_lookup_case(),
    ) {
        let StandardLibrary { mut library, components } = StandardLibrary::new();
        let rows = components.integer.accumulator.lookup_wide_rows();
        let store = library.store_mut();
        let applied = rows.apply_to(m, store).apply_to(v, store);
        agrees(&mut library, &applied)?;
    }

    #[test]
    fn ternary_rows_are_the_product_of_integers_in_blocks_of_four_and_of_five(
        (m, v) in ternary_case(),
    ) {
        let StandardLibrary { mut library, components } = StandardLibrary::new();
        let four = components.integer.accumulator.ternary_rows::<4>();
        let five = components.integer.accumulator.ternary_rows::<5>();
        let store = library.store_mut();
        let by_four = four.apply_to(m.clone(), store).apply_to(v.clone(), store);
        let by_five = five.apply_to(m, store).apply_to(v, store);
        agrees(&mut library, &by_four)?;
        agrees(&mut library, &by_five)?;
    }

    #[test]
    fn lookup_rows_are_the_product_of_integers_for_every_weight_of_twelve_bits(
        (m, v) in lookup_case(),
    ) {
        let StandardLibrary { mut library, components } = StandardLibrary::new();
        let rows = components.integer.accumulator.lookup_rows();
        let store = library.store_mut();
        let applied = rows.apply_to(m, store).apply_to(v, store);
        agrees(&mut library, &applied)?;
    }

    #[test]
    fn rows_are_the_product_of_integers_on_every_path((m, v) in product_case()) {
        let StandardLibrary { mut library, components } = StandardLibrary::new();
        let rows = components.integer.accumulator.rows();
        let store = library.store_mut();
        let applied = rows.apply_to(m, store).apply_to(v, store);
        agrees(&mut library, &applied)?;
    }

    #[test]
    fn tabled_rows_are_the_product_of_integers_on_every_path((m, v) in product_case()) {
        let StandardLibrary { mut library, components } = StandardLibrary::new();
        let rows = components.integer.accumulator.tabled_rows();
        let store = library.store_mut();
        let applied = rows.apply_to(m, store).apply_to(v, store);
        agrees(&mut library, &applied)?;
    }

    #[test]
    fn digit_rows_are_the_product_of_integers_on_every_path((m, v) in product_case()) {
        let StandardLibrary { mut library, components } = StandardLibrary::new();
        let rows = components.integer.accumulator.digit_rows();
        let store = library.store_mut();
        let applied = rows.apply_to(m, store).apply_to(v, store);
        agrees(&mut library, &applied)?;
    }

    #[test]
    fn a_dot_product_is_the_sum_of_the_products_of_its_entries(
        u in prop::collection::vec(-70_000_i64..70_000, 0..6),
        v in prop::collection::vec(-70_000_i64..70_000, 0..6),
    ) {
        let StandardLibrary { mut library, components } = StandardLibrary::new();
        let dot = components.integer.accumulator.dot();
        let store = library.store_mut();
        let applied = dot
            .apply_to(u.into_iter().map(Integer::from).collect::<Vec<_>>(), store)
            .apply_to(v.into_iter().map(Integer::from).collect::<Vec<_>>(), store);
        agrees(&mut library, &applied)?;
    }

    #[test]
    fn a_prepared_integer_adds_what_the_integer_adds(
        start in -100_000_i64..100_000,
        x in -100_000_i64..100_000,
    ) {
        let StandardLibrary { mut library, components } = StandardLibrary::new();
        let accumulator = components.integer.accumulator;
        let store = library.store_mut();
        let into = Specified::<Accumulator>::value(Integer::from(start), store);
        let prepared = accumulator.prepare().apply_to(Integer::from(x), store);
        let sum = accumulator.add_prepared().apply(&prepared, store).apply(&into, store);
        agrees(&mut library, &sum)?;
        let store = library.store_mut();
        let difference = accumulator.subtract().apply(&into, store).apply_to(Integer::from(x), store);
        agrees(&mut library, &difference)?;
    }
}

#[test]
fn a_multiplier_adds_the_product_whatever_the_signs_and_lengths() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let accumulator = components.integer.accumulator;
    let long = Integer::from(Natural::from(1_u64) << 41);
    let mut numbers = bounds();
    numbers.extend([long.clone(), -long]);
    let starts = [
        (&[][..], false, 0),
        (&[0, 0, 0, 0, 0][..], false, 0),
        (&[3, 3, 3][..], true, -1),
        (&[1, 3, 3, 3][..], true, -3),
        (&[2, 1, 3][..], false, 54),
    ];
    for x in [0, 1, -1, 3, -4, 181, -4097].map(Integer::from) {
        for y in &numbers {
            for (digits, negative, value) in starts {
                let store = library.store_mut();
                let into: Specified<Accumulator> = Specified::new(
                    Typed::assume(write_digits(digits, negative, store)),
                    Integer::from(value),
                );
                let product = accumulator
                    .multiplier()
                    .apply_to(x.clone(), store)
                    .apply_to(y.clone(), store)
                    .apply(&into, store);
                let read = accumulator.value().apply(&product, store);
                assert_agrees(&mut library, &read);
            }
        }
    }
}

#[test]
fn a_zero_of_the_first_vector_of_a_dot_product_leaves_its_entry_of_the_second_unread() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let dot = components.integer.accumulator.dot();
    let prepared: Vec<Integer> = [1_234_i64, 0, -77].map(Integer::from).to_vec();
    let mut costs = Vec::new();
    // The middle entry, against the zero, is small, then of forty bits:
    // reading it would cost more.
    for unread in [1_i64, 3 - (1 << 40)] {
        let read: Vec<Integer> = [-50, unread, 2].map(Integer::from).to_vec();
        let store = library.store_mut();
        let applied = dot.apply_to(prepared.clone(), store).apply_to(read, store);
        assert_agrees(&mut library, &applied);
        let normal = library.normalize(applied.term().term(), FUEL).expect("a normal form");
        costs.push(normal.metrics.beta_steps);
    }
    assert_eq!(costs[0], costs[1]);
}

#[test]
fn tabled_rows_share_entries_across_rows_for_every_magnitude_and_sign() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let rows = components.integer.accumulator.tabled_rows();
    // Every magnitude below 300 in each column, many of them twice, with
    // both signs, against activations of both signs, zero and one.
    let matrix: Vec<Vec<Integer>> = (0..300_i64)
        .map(|row| {
            let magnitude = (row * 37) % 300;
            let sign = if row % 3 == 0 { -1 } else { 1 };
            vec![
                Integer::from(sign * magnitude),
                Integer::from(-sign * ((row * 11) % 260)),
                Integer::from(magnitude % 7),
                Integer::from(row % 5 - 2),
            ]
        })
        .collect();
    let vector: Vec<Integer> = [1_234_i64, -2_047, 0, 1].map(Integer::from).to_vec();
    let store = library.store_mut();
    let applied = rows.apply_to(matrix, store).apply_to(vector, store);
    assert_agrees(&mut library, &applied);
}

#[test]
fn digit_rows_read_every_magnitude_up_to_two_digits_and_past_them() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let rows = components.integer.accumulator.digit_rows();
    // Every magnitude from 0 to 2,100 once, past 2,080, the largest of two
    // digits, with both signs by turns, and every digit of either sign in
    // the last column; against activations of both signs, zero and one.
    let matrix: Vec<Vec<Integer>> = (0..701_i64)
        .map(|row| {
            let sign = if row % 2 == 0 { 1 } else { -1 };
            vec![
                Integer::from(sign * row),
                Integer::from(-sign * (700 + row)),
                Integer::from(if row % 4 < 2 { 1400 + row } else { -1400 - row }),
                Integer::from(row % 65 - 32),
            ]
        })
        .collect();
    let vector: Vec<Integer> = [1_234_i64, -2_047, 0, 1].map(Integer::from).to_vec();
    let store = library.store_mut();
    let applied = rows.apply_to(matrix, store).apply_to(vector, store);
    assert_agrees(&mut library, &applied);
}

#[test]
fn a_dot_product_is_as_long_as_the_shorter_vector() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let dot = components.integer.accumulator.dot();
    let vector =
        |entries: &[i64]| -> Vec<Integer> { entries.iter().map(|&x| Integer::from(x)).collect() };
    let cases = [
        (vector(&[]), vector(&[]), 0),
        (vector(&[]), vector(&[5, 6]), 0),
        (vector(&[5, 6]), vector(&[]), 0),
        (vector(&[3, -2, 0, 7]), vector(&[4, 5]), 2),
        (vector(&[3, -2]), vector(&[4, 5, 6, 7]), 2),
        (vector(&[-16_383, 16_383, 1]), vector(&[16_383, 16_383, -1]), -1),
    ];
    for (u, v, expected) in cases {
        let store = library.store_mut();
        let applied = dot.apply_to(u, store).apply_to(v, store);
        assert_eq!(applied.reference(), Ok(&Integer::from(expected)));
        assert_agrees(&mut library, &applied);
    }
}

#[test]
fn products_that_cancel_read_back_zero_on_both_paths() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let rows = components.integer.accumulator.rows();
    let cancelling = |count: usize| -> Vec<Vec<Integer>> {
        (0..count)
            .map(|row| {
                let w = i64::try_from(row).expect("few rows") + 1;
                [w, -w, 3 * w, -3 * w].map(Integer::from).into()
            })
            .collect()
    };
    let vector: Vec<Integer> = [12, 12, -7, -7].map(Integer::from).into();
    for count in [3, 8, 10] {
        let store = library.store_mut();
        let applied = rows.apply_to(cancelling(count), store).apply_to(vector.clone(), store);
        assert_eq!(applied.reference(), Ok(&vec![Integer::zero(); count]));
        assert_agrees(&mut library, &applied);
    }
}
