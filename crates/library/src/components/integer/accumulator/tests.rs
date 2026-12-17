//! Tests of the accumulator.

use lambda_reduce::{Fuel, MachineOptions, ReadBackLimit, Session};
use lambda_term::TermId;
use proptest::prelude::*;

use super::checks::sample_matrices;
use super::machine::Summation;
use super::*;
use crate::FormedWeight;
use crate::StandardLibrary;
use crate::catalogue::TermSize;
use crate::components::ComponentGroup;
use crate::encoding::Encoding;
use crate::encoding::accumulator::write_digits;
use crate::library::Library;
use crate::number::{Integer, Natural};
use crate::reference::Specified;
use crate::testing::{FUEL, agrees, assert_agrees};
use crate::typed::{Accumulator, List, LookupRow, Signed, TernaryRow, Typed};

/// `4ⁿ`, the first integer with `n + 1` digits.
fn power_of_four(n: u64) -> Integer {
    Integer::from(Natural::from(1_u64) << (2 * n))
}

/// The integers next to the bounds of every number of digits up to six,
/// of both signs: where a digit is added or an end changes.
fn bounds() -> Vec<Integer> {
    let one = Integer::from(1);
    let mut values = vec![Integer::zero(), one.clone(), -&one];
    for n in 1..=6 {
        let power = power_of_four(n);
        for value in [&power - &one, power.clone(), &power + &one] {
            values.push(-&value);
            values.push(value);
        }
    }
    values
}

#[test]
fn every_component_agrees_with_its_reference() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let checked = components.integer.accumulator.check(&mut library, FUEL).unwrap();
    assert_eq!(checked.len(), Accumulators::NAMES.len());
    for component in checked {
        assert!(component.evaluations > 0, "{} was checked on nothing", component.name);
    }
}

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

/// A matrix of `rows` rows of `columns` weights, each drawn below
/// `2^bits` with a sign, a third of them zero.
fn matrix(rows: usize, columns: usize, bits: u32) -> impl Strategy<Value = Vec<Vec<Integer>>> {
    let weight = prop_oneof![
        1 => Just(0_i64),
        2 => (1_i64..(1_i64 << bits), any::<bool>())
            .prop_map(|(magnitude, negative)| if negative { -magnitude } else { magnitude }),
    ];
    prop::collection::vec(
        prop::collection::vec(weight.prop_map(Integer::from), columns..=columns),
        rows..=rows,
    )
}

/// A vector of activations of up to twelve bits, from two shorter than the
/// rows to two longer.
fn vector(columns: usize) -> impl Strategy<Value = Vec<Integer>> {
    prop::collection::vec(
        (-4095_i64..=4095).prop_map(Integer::from),
        columns.saturating_sub(2)..=columns + 2,
    )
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

#[test]
fn the_generated_text_is_as_large_as_it_was() {
    // What the generator writes, pinned: a change to it that makes the
    // text or its terms larger has to change these numbers too.
    let source = Accumulators::definitions();
    let file = source.file(Accumulators::FAMILY);
    let entries = file.entries().unwrap();
    let public = entries.iter().filter(|entry| !entry.is_internal()).count();
    assert_eq!((entries.len(), public), (DEFINITIONS, Accumulators::NAMES.len()));
    assert_eq!(source.text.len(), TEXT_BYTES);
    let StandardLibrary { library, components } = StandardLibrary::new();
    let accumulator = components.integer.accumulator;
    let sizes: Vec<usize> = accumulator
        .listing()
        .iter()
        .map(|listed| TermSize::of(library.store(), listed.term).graph_nodes)
        .collect();
    assert_eq!(sizes, GRAPH_NODES);
}

/// How many definitions the generated text has, the internal ones included.
const DEFINITIONS: usize = 239;
/// How long the generated text is, in bytes.
const TEXT_BYTES: usize = 74_052;
/// The size on the graph of every component, in the order of the listing.
const GRAPH_NODES: [usize; 38] = [
    105, 13, 354, 354, 569, 10, 9, 608, 879, 3198, 3765, 2, 600, 628, 691, 813, 721, 122, 840, 153,
    483, 735, 383, 1103, 792, 1490, 2256, 708, 528, 1221, 541, 1234, 138, 825, 874, 865, 914, 43,
];

#[test]
fn an_accumulator_is_its_integer() {
    let mut store = lambda_term::TermStore::new();
    for value in bounds() {
        let term = Accumulator::encode(&value, &mut store).term();
        assert_eq!(Accumulator::decode(&store, term), Ok(value));
    }
}

/// What the product of a form costs: reduced whole; as
/// `accumulator_apply` of the matrix held in the form; and in its pieces,
/// in a session of the machine, the vector prepared as one root, and every
/// row compiled as a root of its own, applied to it and normalised, one
/// after the other. Each row's result is checked against the native dot
/// product, and the held matrix's against the whole's.
struct Costs {
    whole: u64,
    held: u64,
    pieces: u64,
}

fn whole_and_pieces(
    library: &mut Library,
    form: ProductForm,
    matrix: &[Vec<Integer>],
    vector: &[Integer],
) -> Costs {
    let held =
        FormedMatrix::new(form, matrix.to_vec()).expect("the weights fit").term(library).term();
    let apply = library.lookup("accumulator_apply").expect("accumulator_apply is defined");
    let [product, preparation, row] = [form.product(), form.preparation(), form.row()]
        .map(|name| library.lookup(name).unwrap_or_else(|| panic!("{name} is defined")));
    let store = library.store_mut();
    let rows: Vec<TermId> = matrix.iter().map(|row| form.encode_row(row, store).term()).collect();
    let m = crate::encoding::list::write_list_of_terms(&rows, store);
    let v = Specified::<List<Signed>>::value(vector.to_vec(), store).term().term();
    let applied = store.app(product, m);
    let whole = store.app(applied, v);
    let reduced =
        lambda_reduce::normalize(store, whole, Fuel::UNLIMITED, ReadBackLimit::UNLIMITED).unwrap();
    assert!(reduced.finished().is_some(), "{form} finishes whole");
    let applied = store.app(apply, held);
    let applied = store.app(applied, v);
    let by_held =
        lambda_reduce::normalize(store, applied, Fuel::UNLIMITED, ReadBackLimit::UNLIMITED)
            .unwrap();
    assert_eq!(by_held.finished(), reduced.finished(), "{form} held computes the whole's product");
    let mut session = Session::new(MachineOptions::DEFAULT);
    let prepared = store.app(preparation, v);
    let prepared = session.enter(store, prepared).unwrap();
    let mut pieces = 0;
    for (weights_term, weights) in rows.into_iter().zip(matrix) {
        let compiled = store.app(row, weights_term);
        let compiled = session.enter(store, compiled).unwrap();
        let applied = session.apply(compiled, &[prepared]).unwrap();
        let run = session.normalize(applied, Fuel::UNLIMITED, ReadBackLimit::UNLIMITED).unwrap();
        pieces += run.metrics.beta_steps;
        let normal_form = session.read(applied, store).unwrap().expect("normalised");
        let expected: Integer = weights.iter().zip(vector).map(|(w, x)| w * x).sum();
        assert_eq!(Signed::decode(store, normal_form).unwrap(), expected, "{form}");
    }
    Costs { whole: reduced.metrics.beta_steps, held: by_held.metrics.beta_steps, pieces }
}

#[test]
fn the_pieces_of_every_form_and_its_held_matrix_cost_what_the_whole_costs() {
    // A matrix as a model's: twelve-bit weights, a third of them negative,
    // and rows of a single weight, which multiply integers, with a vector
    // of activations of ten bits and a zero. Whole, the product takes the
    // steps of its pieces and those of the two maps over the rows and of
    // applying each row to the prepared vector, the same in every form; the
    // matrix held in the form, its rows made, takes the steps of the whole
    // less those of mapping the form's row over the matrix.
    let matrix: Vec<Vec<Integer>> = (0..48_i64)
        .map(|r| {
            (0..6)
                .map(|c| {
                    let magnitude = (r * 6 + c) * 997 % 4096;
                    let weight = if (r + c) % 3 == 0 { -magnitude } else { magnitude };
                    Integer::from(if r % 16 == 5 && c > 0 { 0 } else { weight })
                })
                .collect()
        })
        .collect();
    // And a matrix of ternary weights, which every form holds: no two rows
    // alike, since a row entered again is made already in a session.
    let trits: Vec<Vec<Integer>> = (0..48_i64)
        .map(|r| (0..6).map(|c| Integer::from((r * 13 + 5) / 3_i64.pow(c) % 3 - 1)).collect())
        .collect();
    let vector: Vec<Integer> = [700, -1023, 5, 0, 300, -64].map(Integer::from).into();
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    for form in ProductForm::ALL {
        for weights in [&matrix, &trits] {
            if FormedMatrix::new(form, weights.clone()).is_err() {
                continue;
            }
            for rows in [16, 48] {
                let Costs { whole, held, pieces } =
                    whole_and_pieces(&mut library, form, &weights[..rows], &vector);
                let rows = rows as u64;
                assert_eq!(whole, pieces + GLUE_A_ROW * rows + GLUE, "{form} at {rows} rows");
                assert_eq!(
                    whole,
                    held + MAKING_A_ROW * rows + MAKING,
                    "{form} held at {rows} rows"
                );
            }
        }
    }
}

/// The beta-steps of the two maps and the application of a row to the
/// prepared vector, a row.
const GLUE_A_ROW: u64 = 19;
/// The beta-steps that bind the matrix and the vector, and end the maps.
const GLUE: u64 = 15;
/// The beta-steps of mapping a form's row over the matrix, a row, that a
/// matrix held in the form has taken already.
const MAKING_A_ROW: u64 = 8;
/// The beta-steps of binding the matrix and ending that map, less those of
/// taking the held matrix apart.
const MAKING: u64 = 2;

#[test]
fn a_held_matrix_is_its_form_s_preparation_and_its_rows_made_by_the_form() {
    // The term of a row passed alone, the form's row applied to the row in
    // the form's encoding, is the very subterm of the held matrix's term, in
    // every form; and that encoding is the list of the weights in every form
    // that compiles its rows, their paths in the lookup form and their
    // blocks in the ternary form, each read back by the form.
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    for form in ProductForm::ALL {
        for rows in sample_matrices() {
            let Ok(matrix) = FormedMatrix::new(form, rows) else {
                assert!(form.maximum_weight().is_some(), "{form} holds every weight");
                continue;
            };
            let held = matrix.term(&mut library).term();
            for row in matrix.rows() {
                let weights = &row.integers();
                let encoded = form.encode_row(weights, library.store_mut()).term();
                let store = library.store_mut();
                let expected = match form {
                    ProductForm::Plain
                    | ProductForm::Rows
                    | ProductForm::Tabled
                    | ProductForm::Digits
                    | ProductForm::Multipliers => <List<Signed>>::encode(weights, store).term(),
                    ProductForm::Lookup => <LookupRow<3, 2>>::encode(weights, store).term(),
                    ProductForm::LookupWide => <LookupRow<3, 3>>::encode(weights, store).term(),
                    ProductForm::Ternary => <TernaryRow<4>>::encode(weights, store).term(),
                };
                assert_eq!(encoded, expected, "{form}");
                assert_eq!(row.encode(library.store_mut()).term(), encoded, "{form}");
                assert_eq!(
                    form.decode_row(library.store(), encoded).as_ref(),
                    Ok(weights),
                    "{form}"
                );
            }
            let made: Vec<TermId> = matrix
                .rows()
                .iter()
                .map(|row| {
                    let weights = form.encode_row(&row.integers(), library.store_mut());
                    form.make_row(weights, &mut library).term()
                })
                .collect();
            let preparation = library.lookup(form.preparation()).expect("the form is defined");
            let store = library.store_mut();
            let made = crate::encoding::list::write_list_of_terms(&made, store);
            let pair =
                crate::encoding::pair::CONSTRUCTORS.construct(0, &[preparation, made], store);
            assert_eq!(held, pair, "{form}");
        }
    }
}

#[test]
#[should_panic(expected = "the library has no definition of `accumulator_digit_row`")]
fn making_a_row_in_a_library_without_its_form_s_row_panics() {
    let mut library = Library::new();
    let weights = ProductForm::Digits.encode_row(&[Integer::from(3)], library.store_mut());
    let _ = ProductForm::Digits.make_row(weights, &mut library);
}

#[test]
fn a_weight_too_wide_read_from_machine_integers_is_refused_as_from_integers() {
    let weights = [4095_i32, -4095, 0, 0, -7, -4096];
    let rows: Vec<Vec<Integer>> = weights
        .chunks(3)
        .map(|row| row.iter().map(|&weight| Integer::from(i64::from(weight))).collect())
        .collect();
    let small = FormedMatrix::from_small(ProductForm::Lookup, 3, &weights);
    assert_eq!(small, FormedMatrix::new(ProductForm::Lookup, rows.clone()));
    assert!(matches!(small, Err(WeightTooWide { row: 1, column: 2, .. })));
    let wide = FormedMatrix::from_small(ProductForm::LookupWide, 3, &weights);
    assert_eq!(wide, FormedMatrix::new(ProductForm::LookupWide, rows));
    assert!(wide.is_ok());
}

#[test]
#[should_panic(expected = "rows of at least one weight")]
fn a_matrix_of_rows_of_no_weight_read_from_machine_integers_panics() {
    let _ = FormedMatrix::from_small(ProductForm::Digits, 0, &[1_i32]);
}

#[test]
fn a_weight_too_wide_for_the_lookup_form_is_told_where_it_is_and_what_the_form_holds() {
    let rows = vec![
        vec![Integer::from(4095), Integer::from(-4095)],
        vec![Integer::from(0), Integer::from(-7), Integer::from(-4096)],
    ];
    let error = FormedMatrix::new(ProductForm::Lookup, rows.clone()).unwrap_err();
    let expected = WeightTooWide {
        form: ProductForm::Lookup,
        row: 1,
        column: 2,
        weight: Integer::from(-4096),
        maximum: Natural::from(4095_u64),
    };
    assert_eq!(error, expected);
    assert_eq!(
        error.to_string(),
        "the weight -4096 in row 1, column 2 is wider than the 4095 the lookup form holds"
    );
    // The wide lookup form holds it, and every form that compiles its
    // rows.
    for form in ProductForm::ALL {
        let bounded =
            matches!(form, ProductForm::Lookup | ProductForm::LookupWide | ProductForm::Ternary);
        assert_eq!(form.maximum_weight().is_some(), bounded, "{form}");
    }
    assert_eq!(ProductForm::Ternary.maximum_weight(), Some(Natural::one()));
    assert!(FormedMatrix::new(ProductForm::Digits, rows.clone()).is_ok());
    assert!(FormedMatrix::new(ProductForm::LookupWide, rows).is_ok());
    let widest = vec![vec![Integer::from(262_143), Integer::from(-262_144)]];
    let error = FormedMatrix::new(ProductForm::LookupWide, widest).unwrap_err();
    assert_eq!((error.column, error.maximum), (1, Natural::from(262_143_u64)));
}

#[test]
fn a_row_of_lookups_writes_each_weight_once_and_a_node_for_every_other() {
    // As a row is entered for its application, its weights repeat from row
    // to row and are entered once; what is new in a row is its spine.
    let mut store = lambda_term::TermStore::new();
    let weights: Vec<Integer> = (0..576).map(|column| Integer::from(column % 7 - 3)).collect();
    let row = <LookupRow<3, 2>>::encode(&weights, &mut store).term();
    let one = <LookupRow<3, 2>>::encode(&weights[..7].to_vec(), &mut store).term();
    let size = |term| TermSize::of(&store, term).graph_nodes;
    assert_eq!(size(row), size(one) + 576 - 7);
}

#[test]
fn a_row_over_the_alphabet_of_its_weights_adds_its_spine_and_nothing_more() {
    // A store that keeps the term of every distinct weight, as an evaluator
    // does from row to row, builds every further row on top of it: in the
    // lookup form a node a weight and two more, and in the forms of lists
    // at most a cell of four nodes a weight.
    for form in [ProductForm::Lookup, ProductForm::LookupWide, ProductForm::Digits] {
        let mut store = lambda_term::TermStore::new();
        let alphabet: Vec<Typed<FormedWeight>> = (-4095_i64..=4095)
            .map(|weight| form.encode_weight(&Integer::from(weight), &mut store))
            .collect();
        let _ = form.row_of_weights(&[], &mut store);
        for row in 0..3_i64 {
            let weights: Vec<Typed<FormedWeight>> = (0..576_i64)
                .map(|column| (row * 576 + column) * 997 % 8191)
                .map(|index| alphabet[usize::try_from(index).expect("an index of the alphabet")])
                .collect();
            let before = store.len();
            let made = form.row_of_weights(&weights, &mut store);
            let added = store.len() - before;
            match form.maximum_weight() {
                Some(_) => assert_eq!(added, 576 + 2, "{form}, row {row}"),
                None => assert!(added <= 4 * 576, "{form}, row {row}: {added}"),
            }
            let expected: Vec<Integer> = (0..576_i64)
                .map(|column| Integer::from((row * 576 + column) * 997 % 8191 - 4095))
                .collect();
            assert_eq!(form.decode_row(&store, made.term()), Ok(expected), "{form}");
        }
    }
}

#[test]
fn a_ternary_row_over_its_blocks_adds_a_node_a_block_and_two_more() {
    // The ternary form writes its rows by blocks of four: a store that
    // holds the 81 blocks and the end, as an evaluator's does from row to
    // row, builds a row of 2,560 weights from the choices of its weights
    // as 640 nodes of blocks and two more, and reads it back.
    let form = ProductForm::Ternary;
    let mut store = lambda_term::TermStore::new();
    let trit = |index: i64| Integer::from(index.rem_euclid(3) - 1);
    let every_block: Vec<Integer> = (0..81_i64)
        .flat_map(|block| (0..4).map(move |place| trit(block / 3_i64.pow(place))))
        .collect();
    let _ = form.encode_row(&every_block, &mut store);
    let choices: Vec<Typed<FormedWeight>> =
        (-1_i64..=1).map(|weight| form.encode_weight(&Integer::from(weight), &mut store)).collect();
    for row in 0..3_i64 {
        let weights: Vec<i64> =
            (0..2_560_i64).map(|column| (row * 2_560 + column) * 7_919 % 3 - 1).collect();
        let encoded: Vec<Typed<FormedWeight>> = weights
            .iter()
            .map(|&weight| choices[usize::try_from(weight + 1).expect("a trit")])
            .collect();
        let before = store.len();
        let made = form.row_of_weights(&encoded, &mut store);
        assert_eq!(store.len() - before, 2_560 / 4 + 2, "row {row}");
        let expected: Vec<Integer> = weights.into_iter().map(Integer::from).collect();
        assert_eq!(form.decode_row(&store, made.term()), Ok(expected), "row {row}");
    }
}

#[test]
fn ternary_rows_of_the_edge_blocks_are_their_products() {
    // Blocks all zero, all of one sign and of both, as whole rows and
    // beside each other, and rows whose length is no multiple of four, the
    // last block padded with zeros: in blocks of four, through the form's
    // own product, every row read back as it was written. The product by
    // the tag is checked on such rows with the matrices of every form.
    let cases: [(&[&[i64]], &[i64]); 5] = [
        (
            &[
                &[0, 0, 0, 0, 0, 0, 0, 0],
                &[1, 1, 1, 1, 1, 1, 1, 1],
                &[-1, -1, -1, -1, -1, -1, -1, -1],
                &[0, 0, 0, 0, 1, 1, 1, 1],
                &[-1, -1, -1, -1, 0, 0, 0, 0],
                &[1, 1, 1, 1, -1, -1, -1, -1],
            ],
            &[3, -4, 1_000, 7, -2, 90_000, 0, -255],
        ),
        (
            &[&[0, 0, 0, 0, 0, 0, 0], &[1, 1, 1, 1, 1, 1, 1], &[-1, 0, 1, 1, -1, -1, -1]],
            &[127, -128, 5, 0, 1, -1, 64],
        ),
        (&[&[0, 0, 0, 0, 0], &[-1, -1, -1, -1, -1], &[0, 0, 0, 0, 1]], &[9, 8, 7, 6, -5]),
        (&[&[0], &[1], &[-1]], &[-77]),
        (&[&[0, 0], &[1, -1], &[1, 1]], &[100, 100]),
    ];
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let rows = components.integer.accumulator.ternary_rows::<4>();
    for (weights, vector) in cases {
        let matrix: Vec<Vec<Integer>> =
            weights.iter().map(|row| row.iter().map(|&w| Integer::from(w)).collect()).collect();
        let vector: Vec<Integer> = vector.iter().map(|&x| Integer::from(x)).collect();
        let store = library.store_mut();
        for row in &matrix {
            let written = ProductForm::Ternary.encode_row(row, store).term();
            assert_eq!(ProductForm::Ternary.decode_row(store, written).as_ref(), Ok(row));
        }
        let by_form = rows.apply_to(matrix, store).apply_to(vector.clone(), store);
        assert_agrees(&mut library, &by_form);
    }
}

#[test]
fn a_ternary_row_of_any_length_is_written_as_from_its_weights_and_read_back() {
    // Through the choices of its weights or from the weights themselves,
    // a row of every length from none to past two blocks is the same term,
    // its last block padded, and reads back as it was.
    let form = ProductForm::Ternary;
    let mut store = lambda_term::TermStore::new();
    for length in 0..=9_i64 {
        let weights: Vec<Integer> =
            (0..length).map(|column| Integer::from((column * 5 + length) % 3 - 1)).collect();
        let direct = form.encode_row(&weights, &mut store);
        let encoded: Vec<Typed<FormedWeight>> =
            weights.iter().map(|weight| form.encode_weight(weight, &mut store)).collect();
        let built = form.row_of_weights(&encoded, &mut store);
        assert_eq!(direct.term(), built.term(), "{length} weights");
        assert_eq!(form.decode_row(&store, direct.term()), Ok(weights), "{length} weights");
    }
}

#[test]
#[should_panic(expected = "a weight of a ternary row is the choice of −1, 0 or 1")]
fn a_weight_of_another_form_in_a_ternary_row_panics() {
    let mut store = lambda_term::TermStore::new();
    let weight = ProductForm::Lookup.encode_weight(&Integer::from(1), &mut store);
    let _ = ProductForm::Ternary.row_of_weights(&[weight], &mut store);
}

#[test]
fn a_weight_past_one_is_too_wide_for_the_ternary_form() {
    let rows =
        vec![vec![Integer::from(1), Integer::from(0)], vec![Integer::from(-1), Integer::from(2)]];
    let error = FormedMatrix::new(ProductForm::Ternary, rows).unwrap_err();
    assert_eq!((error.row, error.column, &error.maximum), (1, 1, &Natural::one()));
    assert_eq!(
        error.to_string(),
        "the weight 2 in row 1, column 1 is wider than the 1 the ternary form holds"
    );
}

/// A signed integer of a magnitude below `2^bits`, at most 2^126, the
/// extremes of the width drawn as often as the rest.
fn of_bits(bits: u32) -> impl Strategy<Value = Integer> {
    let largest = (1_i128 << bits) - 1;
    let extreme = prop_oneof![Just(largest), Just(-largest), Just(0)];
    let below = (any::<i128>(), any::<bool>()).prop_map(move |(digits, negative)| {
        let magnitude = digits & largest;
        if negative { -magnitude } else { magnitude }
    });
    prop_oneof![1 => extreme, 3 => below].prop_map(Integer::from_i128)
}

/// A row of weights of up to `weight_bits` bits and a vector of entries of
/// up to `entry_bits`, from two shorter than the row to two longer.
fn summed_case() -> impl Strategy<Value = (Vec<Integer>, Vec<Integer>)> {
    (
        prop::sample::select(vec![1_u32, 2, 12, 14, 15, 16, 17, 31, 32, 33, 40]),
        prop::sample::select(vec![1_u32, 10, 12, 31, 32, 33, 62, 63, 64, 65, 70]),
        prop::sample::select(vec![0_usize, 1, 7, 64, 576]),
    )
        .prop_flat_map(|(weight_bits, entry_bits, length)| {
            (
                prop::collection::vec(of_bits(weight_bits), length..=length),
                prop::collection::vec(of_bits(entry_bits), length.saturating_sub(2)..=length + 2),
            )
        })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    #[test]
    fn a_row_summed_in_machine_integers_is_the_row_summed_on_integers(
        (weights, vector) in summed_case(),
    ) {
        let row = WeightRow::new(ProductForm::Digits, 0, &weights).expect("digits hold any");
        let expected: Integer = weights.iter().zip(&vector).map(|(w, x)| w * x).sum();
        prop_assert_eq!(row.integer_dot(&vector), expected.clone());
        prop_assert_eq!(row.dot(&vector), expected);
    }
}

#[test]
fn rows_at_the_limits_of_each_width_are_summed_in_the_narrowest_that_holds_them() {
    // Every weight at the largest magnitude of its width, of each sign and
    // of both, against entries at theirs, in the longest rows a model has
    // and far longer: the sum is the integers' and is taken in the
    // narrowest machine integers the widths allow.
    use Summation::{Bits64, Bits128};
    let cases: [(i64, i64, usize, Summation); 8] = [
        // Ternary weights and activations of ten bits.
        (1, 1023, 8192, Bits64),
        // The lookup form's widest weights and activations of ten bits.
        (4095, 1023, 8192, Bits64),
        // The wide lookup form's, and activations of twelve bits.
        (262_143, 4095, 1 << 16, Bits64),
        // Sixteen bits each, and a row as long as the bits left allow.
        (32_767, 32_767, 1 << 30, Bits64),
        // Thirty-two bits against thirty-two, in a row of one and longer.
        (i64::from(i32::MAX), i64::from(i32::MAX), 1, Bits64),
        (i64::from(i32::MAX), i64::from(i32::MAX), 1 << 16, Bits128),
        // Thirty-two against sixty-four.
        (i64::from(i32::MAX), i64::MAX, 3, Bits128),
        (i64::from(i32::MAX), i64::MAX, 1 << 16, Bits128),
    ];
    for (weight, entry, length, expected) in cases {
        // A row longer than a test holds is checked by its summation alone.
        let held = length.min(1 << 16);
        let weight_bits = 64 - weight.unsigned_abs().leading_zeros();
        let entry_bits = 64 - entry.unsigned_abs().leading_zeros();
        assert_eq!(Summation::of(weight_bits, entry_bits, length), expected, "{weight} · {entry}");
        for signs in [[1, 1], [-1, -1], [1, -1]] {
            let signed = |value: i64, index: usize| Integer::from(value * signs[index % 2]);
            let weights: Vec<Integer> = (0..held).map(|index| signed(weight, index)).collect();
            let vector: Vec<Integer> = (0..held).map(|index| signed(entry, index + 1)).collect();
            let row = WeightRow::new(ProductForm::Digits, 0, &weights).expect("digits hold any");
            let (summation, sum) = row.summed(&vector);
            assert_eq!(sum, row.integer_dot(&vector), "{weight} · {entry} × {held}");
            if held == length {
                assert_eq!(summation, expected, "{weight} · {entry} × {held}");
            }
        }
    }
    // The least values of sixteen and thirty-two bits, which have no
    // positive counterpart in their width.
    for (weight, entry, expected) in [
        (i64::from(i16::MIN), i64::from(i32::MIN), Bits128),
        (i64::from(i32::MIN), i64::MIN, Bits128),
    ] {
        let weights = vec![Integer::from(weight); 1 << 16];
        let vector = vec![Integer::from(entry); 1 << 16];
        let row = WeightRow::new(ProductForm::Digits, 0, &weights).expect("digits hold any");
        let sum = Integer::from_i128((i128::from(weight) * i128::from(entry)) << 16);
        assert_eq!(row.summed(&vector), (expected, sum), "{weight} · {entry}");
    }
}

#[test]
fn a_row_whose_sum_the_widths_do_not_bound_is_summed_on_integers() {
    // The bounds themselves: 63 bits of a sum in 64, 64 in 128, 127 in 128,
    // and 128 on integers.
    assert_eq!(Summation::of(31, 31, 1), Summation::Bits64);
    assert_eq!(Summation::of(32, 31, 1), Summation::Bits128);
    assert_eq!(Summation::of(32, 64, 1 << 30), Summation::Bits128);
    assert_eq!(Summation::of(32, 64, 1 << 31), Summation::Integers);
    // An entry past 64 bits, and weights held as integers.
    let row = WeightRow::new(ProductForm::Digits, 0, &[Integer::from(3), Integer::from(-5)])
        .expect("digits hold any");
    let vector = [Integer::from_i128(1 << 64), Integer::from(7)];
    let expected = Integer::from_i128((3 << 64) - 35);
    assert_eq!(row.summed(&vector), (Summation::Integers, expected));
    let wide = Integer::from_i128(1 << 40);
    let row =
        WeightRow::new(ProductForm::Digits, 0, &[wide, Integer::from(1)]).expect("digits hold any");
    let vector = [Integer::from(2), Integer::from(-1)];
    assert_eq!(row.summed(&vector), (Summation::Integers, Integer::from_i128((1 << 41) - 1)));
}
