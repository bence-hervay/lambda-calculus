use std::cell::RefCell;

use proptest::prelude::*;
use proptest::test_runner::{Config, TestRunner};

use crate::StandardLibrary;
use crate::components::{ComponentGroup, FloatLinear};
use crate::library::Library;
use crate::number::Floating;
use crate::number::float::specification;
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

/// Checks the exactly rounded dot product of `left` and `right` against
/// its reference.
fn exact_dot_agrees<const P: usize, const W: usize, const N: usize>(
    library: &mut Library,
    linear: FloatLinear,
    left: [Floating<P, W>; N],
    right: [Floating<P, W>; N],
) -> Result<(), TestCaseError> {
    let store = library.store_mut();
    let format = Specified::value((), store);
    let dot = linear.vector_dot_exact::<P, W, N>().apply(&format, store);
    let dot = dot.apply_to(left, store).apply_to(right, store);
    agrees(library, &dot)
}

#[test]
fn the_exact_dot_product_agrees_with_its_reference_in_every_format() {
    let StandardLibrary { library, components } = StandardLibrary::new();
    let linear = components.float.linear;
    let library = RefCell::new(library);
    let mut runner =
        TestRunner::new(Config { failure_persistence: None, ..Config::with_cases(60) });
    let strategy = (prop::array::uniform5(entries()), prop::array::uniform5(entries()));
    runner
        .run(&strategy, |(left, right)| {
            exact_dot_agrees(&mut library.borrow_mut(), linear, left, right)
        })
        .unwrap_or_else(|failure| panic!("{failure}"));
    let mut runner =
        TestRunner::new(Config { failure_persistence: None, ..Config::with_cases(20) });
    macro_rules! in_format {
        ($p:literal, $w:literal) => {
            let entries = || prop_oneof![any_bits::<$p, $w>(), hard::<$p, $w>()];
            let strategy = (prop::array::uniform4(entries()), prop::array::uniform4(entries()));
            runner
                .run(&strategy, |(left, right)| {
                    exact_dot_agrees(&mut library.borrow_mut(), linear, left, right)
                })
                .unwrap_or_else(|failure| panic!("{failure}"));
        };
    }
    in_format!(11, 5);
    in_format!(8, 8);
    in_format!(53, 11);
}

#[test]
fn the_exact_dot_product_rounds_once_and_meets_no_overflow_on_the_way() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let linear = components.float.linear;
    let number = Floating::<24, 8>::from_f32;
    let one = number(1.0);
    let smallest = number(f32::from_bits(1));
    let cases: [([Binary32; 3], [Binary32; 3], Binary32); 9] = [
        // 1e8 + 1 − 1e8 is 1 exactly, where the loop's sums lose the 1.
        ([number(1.0e8), one, number(-1.0e8)], [one; 3], one),
        // Products past the largest number that cancel: the loop's sum is
        // an infinity less an infinity.
        ([number(f32::MAX), number(f32::MAX), one], [number(2.0), number(-2.0), one], one),
        // A sum past the largest number is an infinity.
        ([number(f32::MAX), number(f32::MAX), one], [one, one, one], number(f32::INFINITY)),
        // Products below the smallest subnormal that add up to it, and to
        // half of it, which rounds to the even +0.
        ([smallest, smallest, smallest], [number(0.5), number(0.25), number(0.25)], smallest),
        ([smallest, smallest, number(0.0)], [number(0.25), number(0.25), one], number(0.0)),
        // Zeros of either sign, and products that cancel exactly: +0.
        ([number(-0.0), one, number(-0.0)], [one, number(-0.0), one], number(0.0)),
        (
            [number(3.0), number(-3.0), number(-0.0)],
            [number(5.0), number(5.0), number(-0.0)],
            number(0.0),
        ),
        // Infinities of one sign stay; of both, and zero times one, the NaN.
        (
            [number(f32::INFINITY), one, number(-2.0)],
            [one, number(f32::MAX), number(f32::MAX)],
            number(f32::INFINITY),
        ),
        (
            [number(f32::INFINITY), number(0.0), one],
            [one, number(f32::INFINITY), one],
            number(f32::NAN),
        ),
    ];
    for (left, right, expected) in cases {
        assert_eq!(specification::dot_exact(&left, &right), expected, "{left:?} · {right:?}");
        let store = library.store_mut();
        let format = Specified::value((), store);
        let dot = linear.vector_dot_exact::<24, 8, 3>().apply(&format, store);
        let dot = dot.apply_to(left, store).apply_to(right, store);
        assert_agrees(&mut library, &dot);
    }
    let infinities = [number(f32::INFINITY), number(f32::NEG_INFINITY)];
    assert_eq!(specification::dot_exact(&infinities, &[one, one]), number(f32::NAN));
    let store = library.store_mut();
    let format = Specified::value((), store);
    let empty = linear.vector_dot_exact::<24, 8, 0>().apply(&format, store).apply_to([], store);
    let empty = empty.apply_to([], store);
    assert_eq!(empty.reference(), Ok(&Floating::ZERO));
    assert_agrees(&mut library, &empty);
}

#[test]
fn the_group_checks() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    assert!(components.float.linear.check(&mut library, FUEL).is_ok());
}
