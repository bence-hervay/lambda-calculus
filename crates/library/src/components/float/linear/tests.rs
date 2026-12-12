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

#[test]
fn the_group_checks() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    assert!(components.float.linear.check(&mut library, FUEL).is_ok());
}
