use std::cell::RefCell;

use proptest::prelude::*;
use proptest::test_runner::{Config, TestRunner};

use crate::StandardLibrary;
use crate::components::{ComponentGroup, FloatLinear};
use crate::library::Library;
use crate::number::Floating;
use crate::number::float::testing::{any_bits, hard, host32};
use crate::reference::Specified;
use crate::testing::{FUEL, agrees, assert_agrees};

type Binary32 = Floating<24, 8>;

/// The host's loop: from +0, `sum += w * x` in order, which Rust never
/// contracts into a fused multiply-add.
fn host_dot(left: &[Binary32], right: &[Binary32]) -> Binary32 {
    let mut sum = 0.0_f32;
    for (first, second) in left.iter().zip(right) {
        sum += first.to_f32() * second.to_f32();
    }
    host32(sum)
}

/// Numbers of every kind: random patterns, hard significands, and numbers
/// near one, as in a dot product of weights and activations.
fn entries() -> impl Strategy<Value = Binary32> {
    prop_oneof![
        any_bits::<24, 8>(),
        hard::<24, 8>(),
        (-2.0_f32..2.0).prop_map(Floating::from_f32),
        (-2.0_f32..2.0).prop_map(Floating::from_f32),
    ]
}

/// Checks the dot product and the matrix product on `matrix` and `vector`
/// against their references, and the references against the host.
fn products_agree(
    library: &mut Library,
    linear: FloatLinear,
    matrix: [[Binary32; 5]; 3],
    vector: [Binary32; 5],
) -> Result<(), TestCaseError> {
    let store = library.store_mut();
    let format = Specified::value((), store);
    let dot = linear.vector_dot::<24, 8, 5>().apply(&format, store);
    let dot = dot.apply_to(matrix[0], store).apply_to(vector, store);
    prop_assert_eq!(dot.reference(), Ok(&host_dot(&matrix[0], &vector)));
    agrees(library, &dot)?;
    let store = library.store_mut();
    let product = linear.matrix_apply::<24, 8, 3, 5>().apply(&format, store);
    let product = product.apply_to(matrix, store).apply_to(vector, store);
    let expected = matrix.map(|row| host_dot(&row, &vector));
    prop_assert_eq!(product.reference(), Ok(&expected));
    agrees(library, &product)?;
    Ok(())
}

#[test]
fn products_agree_with_a_loop_on_the_host() {
    let StandardLibrary { library, components } = StandardLibrary::new();
    let linear = components.float.linear;
    let library = RefCell::new(library);
    let mut runner =
        TestRunner::new(Config { failure_persistence: None, ..Config::with_cases(60) });
    let strategy =
        (prop::array::uniform3(prop::array::uniform5(entries())), prop::array::uniform5(entries()));
    runner
        .run(&strategy, |(matrix, vector)| {
            products_agree(&mut library.borrow_mut(), linear, matrix, vector)
        })
        .unwrap_or_else(|failure| panic!("{failure}"));
}

#[test]
fn the_sum_starts_at_positive_zero_and_keeps_the_order_of_the_loop() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let linear = components.float.linear;
    let number = Floating::<24, 8>::from_f32;
    let cases: [([Binary32; 3], [Binary32; 3]); 4] = [
        // Products of −0 alone sum to +0, from the +0 the loop starts at.
        ([number(-0.0), number(1.0), number(-0.0)], [number(1.0), number(-0.0), number(1.0)]),
        // Order matters: 1e8 + 1 − 1e8 is 0 from the left, 1 another way.
        ([number(1.0e8), number(1.0), number(-1.0e8)], [number(1.0); 3]),
        // A product that overflows, and an infinity less itself.
        ([number(f32::MAX), number(2.0), number(1.0)], [number(2.0), number(1.0), number(1.0)]),
        ([number(f32::INFINITY), number(1.0), number(f32::NEG_INFINITY)], [number(1.0); 3]),
    ];
    for (left, right) in cases {
        let store = library.store_mut();
        let format = Specified::value((), store);
        let dot = linear.vector_dot::<24, 8, 3>().apply(&format, store);
        let dot = dot.apply_to(left, store).apply_to(right, store);
        assert_eq!(dot.reference(), Ok(&host_dot(&left, &right)));
        assert_agrees(&mut library, &dot);
    }
    let store = library.store_mut();
    let format = Specified::value((), store);
    let empty = linear.vector_dot::<24, 8, 0>().apply(&format, store).apply_to([], store);
    let empty = empty.apply_to([], store);
    assert_eq!(empty.reference(), Ok(&Floating::ZERO));
    assert_agrees(&mut library, &empty);
}

#[test]
fn the_other_formats_agree_with_the_specification() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let linear = components.float.linear;
    let half = |value: f32| Floating::<11, 5>::from_bits(u64::from(value.to_bits() >> 16)).unwrap();
    let store = library.store_mut();
    let format = Specified::value((), store);
    let matrix = [[1.5, -0.25, 3.0], [0.1, 0.2, 0.3]].map(|row| row.map(half));
    let vector = [0.5, 7.0, -1.0].map(half);
    let product = linear.matrix_apply::<11, 5, 2, 3>().apply(&format, store);
    let product = product.apply_to(matrix, store).apply_to(vector, store);
    assert_agrees(&mut library, &product);
    let store = library.store_mut();
    let format = Specified::value((), store);
    let wide = |value: f64| Floating::<53, 11>::from_f64(value);
    let product = linear.matrix_apply::<53, 11, 2, 3>().apply(&format, store);
    let matrix = [[0.1, 0.2, 0.3], [1.0e300, 1.0e300, -1.0e300]].map(|row| row.map(wide));
    let product = product.apply_to(matrix, store).apply_to([0.4, 0.5, 0.6].map(wide), store);
    assert_agrees(&mut library, &product);
}

/// A bfloat16 number as binary32: its bits are binary32's top sixteen.
fn widened(number: Floating<8, 8>) -> Binary32 {
    Floating::from_bits(number.to_bits() << 16).expect("sixteen bits more fit")
}

/// Checks the product of a matrix of bfloat16 with a vector of binary32
/// against its reference, and the reference against the host's loop on
/// the matrix widened.
fn widened_product_agrees(
    library: &mut Library,
    linear: FloatLinear,
    matrix: [[Floating<8, 8>; 5]; 3],
    vector: [Binary32; 5],
) -> Result<(), TestCaseError> {
    let store = library.store_mut();
    let (narrow, format) = (Specified::value((), store), Specified::value((), store));
    let product = linear.matrix_apply_widened::<8, 24, 8, 3, 5>().apply(&narrow, store);
    let product = product.apply(&format, store).apply_to(matrix, store).apply_to(vector, store);
    let expected = matrix.map(|row| host_dot(&row.map(widened), &vector));
    prop_assert_eq!(product.reference(), Ok(&expected));
    agrees(library, &product)?;
    Ok(())
}

#[test]
fn a_bfloat16_matrix_times_a_binary32_vector_agrees_with_a_loop_on_the_host() {
    let StandardLibrary { library, components } = StandardLibrary::new();
    let linear = components.float.linear;
    let library = RefCell::new(library);
    let mut runner =
        TestRunner::new(Config { failure_persistence: None, ..Config::with_cases(40) });
    let weights = prop_oneof![
        any_bits::<8, 8>(),
        hard::<8, 8>(),
        (-0.25_f32..0.25).prop_map(|value| {
            Floating::from_bits(u64::from(value.to_bits() >> 16)).expect("sixteen bits fit")
        }),
    ];
    let strategy =
        (prop::array::uniform3(prop::array::uniform5(weights)), prop::array::uniform5(entries()));
    runner
        .run(&strategy, |(matrix, vector)| {
            widened_product_agrees(&mut library.borrow_mut(), linear, matrix, vector)
        })
        .unwrap_or_else(|failure| panic!("{failure}"));
    // Subnormal weights, the largest, an infinity and a zero of each sign.
    let narrow = |bits: u64| Floating::<8, 8>::from_bits(bits).expect("sixteen bits fit");
    let matrix = [
        [narrow(0x0001), narrow(0x007F), narrow(0x8040), narrow(0x0080), narrow(0x7F7F)],
        [narrow(0x7F80), narrow(0x0000), narrow(0x8000), narrow(0x3F80), narrow(0xFF80)],
        [narrow(0x0001), narrow(0x0001), narrow(0x0001), narrow(0x0001), narrow(0x0001)],
    ];
    let number = Floating::<24, 8>::from_f32;
    let vector = [number(0.75), number(-3.0e-30), number(1.0e38), number(2.0), number(-1.5)];
    widened_product_agrees(&mut library.borrow_mut(), linear, matrix, vector).unwrap();
}

#[test]
fn the_group_checks() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    assert!(components.float.linear.check(&mut library, FUEL).is_ok());
}

#[test]
#[ignore = "prints what a multiply-accumulate costs with weights of bfloat16"]
fn costs_with_bfloat16_weights() {
    use crate::encoding::Encoding;
    use crate::typed::{Float, List};
    use proptest::strategy::ValueTree;
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let linear = components.float.linear;
    let mut runner = TestRunner::deterministic();
    let (rows, columns) = (16, 64);
    let mut draw = |range: std::ops::Range<f32>| -> f32 {
        let magnitude = range.new_tree(&mut runner).unwrap().current();
        let sign = proptest::bool::ANY.new_tree(&mut runner).unwrap().current();
        if sign { -magnitude } else { magnitude }
    };
    let weights: Vec<Vec<f32>> =
        (0..rows).map(|_| (0..columns).map(|_| draw(0.01..0.25)).collect()).collect();
    let vector: Vec<f32> = (0..columns).map(|_| draw(0.5..2.0)).collect();
    // bfloat16 keeps the top 8 bits of the significand, rounded to nearest even.
    let to_bfloat16 = |value: f32| -> Floating<8, 8> {
        let bits = value.to_bits();
        let rounded = bits + 0x7FFF + ((bits >> 16) & 1);
        Floating::<8, 8>::from_bits(u64::from(rounded >> 16)).unwrap()
    };
    let per_product = |library: &mut Library, term: lambda_term::TermId| -> f64 {
        let steps =
            library.normalize(term, lambda_reduce::Fuel::UNLIMITED).unwrap().metrics.beta_steps;
        steps as f64 / (rows * columns) as f64
    };
    // binary32 weights of every bit.
    let store = library.store_mut();
    let format = Specified::value((), store);
    let apply32 = linear.matrix_apply::<24, 8, 1, 1>().apply(&format, store).term().term();
    let full: Vec<Vec<Floating<24, 8>>> =
        weights.iter().map(|row| row.iter().map(|&w| Floating::from_f32(w)).collect()).collect();
    let cast: Vec<Vec<Floating<24, 8>>> = weights
        .iter()
        .map(|row| {
            row.iter()
                .map(|&w| {
                    Floating::from_f32(f32::from_bits((to_bfloat16(w).to_bits() as u32) << 16))
                })
                .collect()
        })
        .collect();
    let vector32: Vec<Floating<24, 8>> = vector.iter().map(|&x| Floating::from_f32(x)).collect();
    let v32 = List::<Float<24, 8>>::encode(&vector32, store).term();
    let m_full = List::<List<Float<24, 8>>>::encode(&full, store).term();
    let m_cast = List::<List<Float<24, 8>>>::encode(&cast, store).term();
    let term_full = store.app_many(apply32, [m_full, v32]);
    let term_cast = store.app_many(apply32, [m_cast, v32]);
    // bfloat16 throughout.
    let format16 = Specified::value((), store);
    let apply16 = linear.matrix_apply::<8, 8, 1, 1>().apply(&format16, store).term().term();
    let narrow: Vec<Vec<Floating<8, 8>>> =
        weights.iter().map(|row| row.iter().map(|&w| to_bfloat16(w)).collect()).collect();
    let vector16: Vec<Floating<8, 8>> = vector.iter().map(|&x| to_bfloat16(x)).collect();
    let m16 = List::<List<Float<8, 8>>>::encode(&narrow, store).term();
    let v16 = List::<Float<8, 8>>::encode(&vector16, store).term();
    let term16 = store.app_many(apply16, [m16, v16]);
    // bfloat16 weights read in their own bits, binary32 activations.
    let (narrow_format, wide_format) = (Specified::value((), store), Specified::value((), store));
    let apply_widened =
        linear.matrix_apply_widened::<8, 24, 8, 1, 1>().apply(&narrow_format, store);
    let apply_widened = apply_widened.apply(&wide_format, store).term().term();
    let term_widened = store.app_many(apply_widened, [m16, v32]);
    println!("binary32, weights of 24 bits: {:.0} a product", per_product(&mut library, term_full));
    println!(
        "binary32, weights of bfloat16 values: {:.0} a product",
        per_product(&mut library, term_cast)
    );
    println!(
        "binary32, weights of bfloat16 read as such: {:.0} a product",
        per_product(&mut library, term_widened)
    );
    println!("bfloat16 throughout: {:.0} a product", per_product(&mut library, term16));
}

#[test]
#[ignore = "prints whether a row's cost is the sum of its operations' costs"]
fn costs_compose() {
    use crate::encoding::Encoding;
    use crate::typed::{Float, List};
    use proptest::strategy::ValueTree;
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let linear = components.float.linear;
    let arithmetic = components.float.arithmetic;
    let mut runner = TestRunner::deterministic();
    let mut draw = |range: std::ops::Range<f32>| -> Binary32 {
        let magnitude = range.new_tree(&mut runner).unwrap().current();
        let sign = proptest::bool::ANY.new_tree(&mut runner).unwrap().current();
        Floating::from_f32(if sign { -magnitude } else { magnitude })
    };
    for columns in [8_usize, 16, 32] {
        for _ in 0..4 {
            let row: Vec<Binary32> = (0..columns).map(|_| draw(0.01..0.25)).collect();
            let vector: Vec<Binary32> = (0..columns).map(|_| draw(0.5..2.0)).collect();
            let store = library.store_mut();
            let format = Specified::value((), store);
            let apply = linear.matrix_apply::<24, 8, 1, 1>().apply(&format, store).term().term();
            let add = arithmetic.add::<24, 8>().apply(&format, store);
            let multiply = arithmetic.multiply::<24, 8>().apply(&format, store);
            let matrix = List::<List<Float<24, 8>>>::encode(&vec![row.clone()], store).term();
            let list = List::<Float<24, 8>>::encode(&vector, store).term();
            let whole = store.app_many(apply, [matrix, list]);
            let mut sum = Binary32::ZERO;
            let mut parts = Vec::new();
            for (&w, &x) in row.iter().zip(&vector) {
                let product = x * w;
                parts.push(multiply.apply_to(x, store).apply_to(w, store).term().term());
                parts.push(add.apply_to(sum, store).apply_to(product, store).term().term());
                sum = sum + product;
            }
            // Each part is measured after operations of its own that have
            // worked out the formats, so that only the part is counted and
            // no part of the row is measured as already done.
            let pair = library.lookup("pair").expect("pairs");
            let store = library.store_mut();
            let (one, other) = (Floating::from_f32(1.5), Floating::from_f32(-0.375));
            let warm_multiply = multiply.apply_to(one, store).apply_to(other, store).term().term();
            let warm_add = add.apply_to(one, store).apply_to(other, store).term().term();
            let warm = store.app_many(pair, [warm_multiply, warm_add]);
            let marginal = |library: &mut Library, term| -> i64 {
                let costs =
                    crate::components::float::testing::marginal_costs(library, warm, &[term]);
                i64::try_from(costs[0]).unwrap()
            };
            let total = marginal(&mut library, whole);
            let separate: i64 = parts.iter().map(|&part| marginal(&mut library, part)).sum();
            println!(
                "{columns:3} columns: the row {total}, its operations alone {separate}, the rest {}",
                total - separate
            );
        }
    }
}
