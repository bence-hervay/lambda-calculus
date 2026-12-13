use std::cell::RefCell;

use proptest::prelude::*;
use proptest::strategy::ValueTree;
use proptest::test_runner::{Config, TestRunner};

use lambda_term::{TermId, TermStore};

use crate::StandardLibrary;
use crate::components::FloatArithmetic;
use crate::components::float::testing::{Binary32, Operation, evaluate, marginal_costs};
use crate::library::Library;
use crate::number::float::testing::{any_bits, close_pairs, hard, host32, special_values};
use crate::number::{FloatParts, Floating, Natural};
use crate::reference::Specified;
use crate::testing::{FUEL, agrees as term_agrees};
use crate::typed::{Float, Function2};

/// The host's operation on two binary32 numbers.
type HostOperation = fn(f32, f32) -> f32;

/// The three operations with the host's.
fn operations(standard: &StandardLibrary) -> [(&'static str, Operation, HostOperation); 4] {
    let arithmetic = standard.components.float.arithmetic;
    [
        ("+", arithmetic.add::<24, 8>(), |left, right| left + right),
        ("-", arithmetic.subtract::<24, 8>(), |left, right| left - right),
        ("×", arithmetic.multiply::<24, 8>(), |left, right| left * right),
        ("/", arithmetic.divide::<24, 8>(), |left, right| left / right),
    ]
}

/// Checks every operation on `left` and `right` against the host and the
/// reference.
fn agrees(
    standard: &mut StandardLibrary,
    left: Binary32,
    right: Binary32,
) -> Result<(), TestCaseError> {
    for (symbol, operation, host) in operations(standard) {
        let expected = host32(host(left.to_f32(), right.to_f32()));
        let (computed, reference, _) = evaluate(standard, &operation, left, right);
        prop_assert_eq!(reference, expected, "the reference of {:?} {} {:?}", left, symbol, right);
        prop_assert_eq!(computed, expected, "{:?} {} {:?}", left, symbol, right);
    }
    let square_root = standard.components.float.arithmetic.square_root::<24, 8>();
    let store = standard.library.store_mut();
    let format = Specified::value((), store);
    let root = square_root.apply(&format, store).apply_to(left, store);
    prop_assert_eq!(root.reference(), Ok(&host32(left.to_f32().sqrt())), "√{:?}", left);
    term_agrees(&mut standard.library, &root)?;
    Ok(())
}

#[test]
fn every_pair_of_special_values_agrees_with_the_host() {
    let mut standard = StandardLibrary::new();
    for left in special_values::<24, 8>() {
        for right in special_values::<24, 8>() {
            agrees(&mut standard, left, right).unwrap();
        }
    }
}

/// Runs `cases` cases of `strategy` through [`agrees`], on one library.
fn agrees_on<S: Strategy<Value = (Binary32, Binary32)>>(strategy: S, cases: u32) {
    let standard = RefCell::new(StandardLibrary::new());
    let mut runner =
        TestRunner::new(Config { failure_persistence: None, ..Config::with_cases(cases) });
    runner
        .run(&strategy, |(left, right)| agrees(&mut standard.borrow_mut(), left, right))
        .unwrap_or_else(|failure| panic!("{failure}"));
}

#[test]
fn random_patterns_agree_with_the_host() {
    agrees_on((any_bits::<24, 8>(), any_bits::<24, 8>()), 300);
}

#[test]
fn hard_numbers_agree_with_the_host() {
    agrees_on((hard::<24, 8>(), hard::<24, 8>()), 300);
}

#[test]
fn numbers_close_to_each_other_agree_with_the_host() {
    agrees_on(close_pairs::<24, 8>(), 300);
    agrees_on(close_pairs::<24, 8>().prop_map(|(left, right)| (right, left)), 300);
}

#[test]
fn ties_carries_and_the_edges_of_the_range_round_as_the_host_does() {
    let mut standard = StandardLibrary::new();
    let number = |value: f32| Floating::from_f32(value);
    let bits = |pattern: u32| Floating::from_f32(f32::from_bits(pattern));
    let below_one = f32::from_bits(0x3F7F_FFFF);
    let cases = [
        // A tie of the sum, to even down and to even up.
        (1.0, f32::EPSILON / 2.0),
        (1.0 + f32::EPSILON, f32::EPSILON / 2.0),
        // One unit either side of a tie.
        (1.0, f32::EPSILON / 2.0 + f32::EPSILON / 4.0),
        (1.0, f32::EPSILON / 4.0),
        // Entirely below the last place, either sign.
        (1.0, 1.0e-30),
        (1.0, -1.0e-30),
        (-1.0e30, 1.0),
        // Massive cancellation, into the subnormals.
        (1.0, -below_one),
        (f32::MIN_POSITIVE, -f32::from_bits(0x007F_FFFF)),
        (f32::from_bits(0x0080_0001), -f32::MIN_POSITIVE),
        // Carries out of the precision and past the largest number.
        (below_one, f32::EPSILON / 4.0),
        (f32::MAX, f32::MAX),
        (f32::MAX, f32::from_bits(0x7300_0000)),
        // Products in the subnormals, at a tie and next to one.
        (f32::MIN_POSITIVE, 0.5),
        (f32::from_bits(1), 0.5),
        (f32::from_bits(1), 0.75),
        (f32::from_bits(3), 0.5),
        (f32::MIN_POSITIVE, below_one),
        // A product that is exactly a tie: (1 + 2^-12)².
        (1.000_244_1, 1.000_244_1),
        (f32::MAX, 1.0 + f32::EPSILON),
        (1.0e-30, 1.0e-30),
        // Quotients: exact, at a tie below the subnormals, overflowing and
        // vanishing; roots of subnormals of both parities of exponent.
        (6.0, 3.0),
        (1.0, 3.0),
        (f32::from_bits(1), 2.0),
        (f32::from_bits(3), 2.0),
        (f32::from_bits(3), 4.0),
        (f32::MAX, f32::MIN_POSITIVE),
        (f32::MIN_POSITIVE, f32::MAX),
        (f32::from_bits(2), 1.0),
        (f32::from_bits(0x0000_0400), 1.0),
        (4.0, 1.0),
        // Quotients of normal numbers that leave the normal range: just
        // the smallest normal number, the largest subnormal one, a tie
        // among the subnormals, a little below and a little past the
        // largest number.
        (f32::from_bits(0x0100_0000), 2.0),
        (f32::from_bits(0x017F_FFFF), 2.0),
        (f32::from_bits(0x017F_FFFF), 2.000_000_2),
        (f32::from_bits(0x0100_0000), 3.0),
        (f32::from_bits(0x0180_0003), 8.0),
        (f32::MAX, 1.000_000_1),
        (f32::MAX, 0.999_999_94),
        (f32::MAX, 0.5),
    ];
    for (left, right) in cases {
        agrees(&mut standard, number(left), number(right)).unwrap();
        agrees(&mut standard, number(right), number(left)).unwrap();
        agrees(&mut standard, number(-left), number(right)).unwrap();
    }
    agrees(&mut standard, bits(0x3F80_0001), bits(0x3F80_0001)).unwrap();
}

/// An operation applied to the format.
type Applied = Specified<Function2<Float<24, 8>, Float<24, 8>, Float<24, 8>>>;

/// `count` values drawn from `strategy`.
fn draw<S: Strategy>(runner: &mut TestRunner, strategy: S, count: usize) -> Vec<S::Value> {
    (0..count).map(|_| strategy.new_tree(runner).unwrap().current()).collect()
}

/// A number of the magnitudes in `range`, of either sign.
fn magnitude(range: std::ops::Range<f32>) -> impl Strategy<Value = Binary32> {
    (range, any::<bool>())
        .prop_map(|(value, negative)| Floating::from_f32(if negative { -value } else { value }))
}

/// Prints the mean, the least and the greatest of the marginal costs of
/// `terms`.
fn report(library: &mut Library, name: &str, terms: &[TermId]) {
    let cold = library.normalize(terms[0], FUEL).unwrap().metrics.beta_steps;
    let costs = marginal_costs(library, terms[0], &terms[1..]);
    let mean = costs.iter().sum::<u64>() as f64 / costs.len() as f64;
    let least = costs.iter().min().unwrap();
    let greatest = costs.iter().max().unwrap();
    println!(
        "{name:40} mean {mean:7.0}  least {least:6}  greatest {greatest:6}  first alone {cold:6}"
    );
}

#[test]
#[ignore = "prints what the operations cost, for the documentation"]
fn costs() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let arithmetic = components.float.arithmetic;
    let conversions = components.float.conversions;
    let binary = components.natural.binary;
    let mut runner = TestRunner::deterministic();
    let count = 300;
    let random = draw(&mut runner, (any_bits::<24, 8>(), any_bits::<24, 8>()), count);
    let similar = draw(&mut runner, (magnitude(0.5..2.0), magnitude(0.5..2.0)), count);
    let steps =
        draw(&mut runner, (magnitude(1.0..8.0), magnitude(0.01..0.25), magnitude(0.5..2.0)), count);
    let hard = draw(&mut runner, close_pairs::<24, 8>(), count);
    let store = library.store_mut();
    let format = Specified::value((), store);
    let add = arithmetic.add::<24, 8>().apply(&format, store);
    let multiply = arithmetic.multiply::<24, 8>().apply(&format, store);
    let add_product = arithmetic.add_product::<24, 8>().apply(&format, store);
    let from_bits = conversions.from_bits::<24, 8>().apply(&format, store);
    let to_bits = conversions.to_bits::<24, 8>().apply(&format, store);
    let pairs = |store: &mut TermStore, operation: &Applied, pairs: &[(Binary32, Binary32)]| {
        pairs
            .iter()
            .map(|&(left, right)| {
                operation.apply_to(left, store).apply_to(right, store).term().term()
            })
            .collect::<Vec<_>>()
    };
    let mut workloads: Vec<(&str, Vec<TermId>)> = vec![
        ("add, random patterns", pairs(store, &add, &random)),
        ("add, numbers near one", pairs(store, &add, &similar)),
        ("add, close exponents, hard significands", pairs(store, &add, &hard)),
        ("multiply, random patterns", pairs(store, &multiply, &random)),
        ("multiply, numbers near one", pairs(store, &multiply, &similar)),
        ("multiply, hard significands", pairs(store, &multiply, &hard)),
    ];
    let mut terms = Vec::new();
    let mut packed = Vec::new();
    let mut unpack = Vec::new();
    let mut pack = Vec::new();
    for &(sum, left, right) in &steps {
        let step = add_product.apply_to(sum, store).apply_to(left, store).apply_to(right, store);
        terms.push(step.term().term());
        let [sum_read, left_read, right_read] = [sum, left, right]
            .map(|number| from_bits.apply_to(Natural::from(number.to_bits()), store));
        let result =
            add_product.apply(&sum_read, store).apply(&left_read, store).apply(&right_read, store);
        packed.push(to_bits.apply(&result, store).term().term());
        unpack.push(sum_read.term().term());
        pack.push(to_bits.apply_to(sum, store).term().term());
    }
    workloads.push(("a + w x, unpacked", terms));
    workloads.push(("a + w x, as bit patterns", packed));
    workloads.push(("from_bits", unpack));
    workloads.push(("to_bits", pack));
    let significands = |pairs: &[(Binary32, Binary32)]| -> Vec<(u64, u64)> {
        pairs
            .iter()
            .filter_map(|(left, right)| match (left.parts(), right.parts()) {
                (
                    FloatParts::Finite { significand: first, .. },
                    FloatParts::Finite { significand: second, .. },
                ) => Some((first, second)),
                _ => None,
            })
            .collect()
    };
    let numerals = significands(&similar);
    workloads.push((
        "binary_multiply, 24 bits",
        numerals
            .iter()
            .map(|&(left, right)| {
                binary.multiply().apply_to(left, store).apply_to(right, store).term().term()
            })
            .collect(),
    ));
    workloads.push((
        "binary_add, 24 bits",
        numerals
            .iter()
            .map(|&(left, right)| {
                binary.add().apply_to(left, store).apply_to(right, store).term().term()
            })
            .collect(),
    ));
    // One operand kept and shared, as a weight compiled into a row is.
    let (kept_left, _) = similar[0];
    let kept = multiply.apply_to(kept_left, store);
    workloads.push((
        "multiply, the left kept",
        similar.iter().map(|&(_, right)| kept.apply_to(right, store).term().term()).collect(),
    ));
    let kept_step = add_product.apply_to(Binary32::ONE, store).apply_to(kept_left, store);
    workloads.push((
        "a + w x, w kept",
        steps
            .iter()
            .map(|&(sum, _, right)| {
                let _ = sum;
                kept_step.apply_to(right, store).term().term()
            })
            .collect(),
    ));
    let (kept_significand, _) = numerals[0];
    let kept_binary = binary.multiply().apply_to(kept_significand, store);
    workloads.push((
        "binary_multiply, 24 bits, the left kept",
        numerals
            .iter()
            .map(|&(_, right)| kept_binary.apply_to(right, store).term().term())
            .collect(),
    ));
    let names =
        ["accumulator_multiplier", "integer_from_natural", "accumulator_value", "accumulator_zero"];
    let [multiplier, from_natural, value, zero] =
        names.map(|name| library.lookup(name).expect("the accumulator is in the library"));
    let store = library.store_mut();
    let significand =
        Specified::<crate::typed::Binary>::value(Natural::from(kept_significand), store)
            .term()
            .term();
    let prepared = store.app(from_natural, significand);
    let prepared = store.app(multiplier, prepared);
    let products = numerals
        .iter()
        .map(|&(_, right)| {
            let right =
                Specified::<crate::typed::Binary>::value(Natural::from(right), store).term().term();
            let right = store.app(from_natural, right);
            let product = store.app_many(prepared, [right, zero]);
            store.app(value, product)
        })
        .collect();
    workloads.push(("accumulator product and read-back, 24 bits, the left kept", products));
    for (name, terms) in workloads {
        report(&mut library, name, &terms);
    }
}

/// Checks every operation on `left` and `right` in the format of `P` and
/// `W` against its reference, the specification.
fn agrees_in_format<const P: usize, const W: usize>(
    library: &mut Library,
    arithmetic: FloatArithmetic,
    left: Floating<P, W>,
    right: Floating<P, W>,
) -> Result<(), TestCaseError> {
    let operations = [
        arithmetic.add::<P, W>(),
        arithmetic.subtract::<P, W>(),
        arithmetic.multiply::<P, W>(),
        arithmetic.divide::<P, W>(),
    ];
    for operation in operations {
        let store = library.store_mut();
        let format = Specified::value((), store);
        let applied = operation.apply(&format, store).apply_to(left, store).apply_to(right, store);
        term_agrees(library, &applied)?;
    }
    let store = library.store_mut();
    let format = Specified::value((), store);
    let root = arithmetic.square_root::<P, W>().apply(&format, store).apply_to(left, store);
    term_agrees(library, &root)?;
    Ok(())
}

/// Checks the operations in the format of `P` and `W` on every pair of
/// its special values and on random, hard and close pairs.
fn format_agrees<const P: usize, const W: usize>(cases: u32) {
    let StandardLibrary { library, components } = StandardLibrary::new();
    let arithmetic = components.float.arithmetic;
    let library = RefCell::new(library);
    for left in special_values::<P, W>() {
        for right in special_values::<P, W>() {
            agrees_in_format(&mut library.borrow_mut(), arithmetic, left, right).unwrap();
        }
    }
    let mut runner =
        TestRunner::new(Config { failure_persistence: None, ..Config::with_cases(cases) });
    let pairs = prop_oneof![
        (any_bits::<P, W>(), any_bits::<P, W>()),
        (hard::<P, W>(), hard::<P, W>()),
        close_pairs::<P, W>(),
        close_pairs::<P, W>().prop_map(|(left, right)| (right, left)),
    ];
    runner
        .run(&pairs, |(left, right)| {
            agrees_in_format(&mut library.borrow_mut(), arithmetic, left, right)
        })
        .unwrap_or_else(|failure| panic!("{failure}"));
}

#[test]
fn binary16_agrees_with_the_specification() {
    format_agrees::<11, 5>(400);
}

#[test]
fn bfloat16_agrees_with_the_specification() {
    format_agrees::<8, 8>(400);
}

#[test]
fn binary64_agrees_with_the_specification() {
    format_agrees::<53, 11>(400);
}

/// Checks `x · w` for `x` of the format of `P` bits and `w` of the narrower
/// one of `Q` against its reference, and the reference against
/// `float_multiply` on `w` widened: the same product of the same numbers.
fn widened_agrees<const Q: usize, const P: usize, const W: usize>(
    library: &mut Library,
    arithmetic: FloatArithmetic,
    left: Floating<P, W>,
    right: Floating<Q, W>,
) -> Result<(), TestCaseError> {
    let widened: Floating<P, W> = crate::number::float::specification::convert(right);
    let store = library.store_mut();
    let (narrow, format) = (Specified::value((), store), Specified::value((), store));
    let multiply = arithmetic.multiply_widened::<Q, P, W>().apply(&narrow, store);
    let applied = multiply.apply(&format, store).apply_to(left, store).apply_to(right, store);
    prop_assert_eq!(applied.reference(), Ok(&(left * widened)), "{:?} · {:?}", left, right);
    term_agrees(library, &applied)?;
    Ok(())
}

/// Checks the widened product on every pair of special values and on
/// random and hard pairs.
fn widened_format_agrees<const Q: usize, const P: usize, const W: usize>(cases: u32) {
    let StandardLibrary { library, components } = StandardLibrary::new();
    let arithmetic = components.float.arithmetic;
    let library = RefCell::new(library);
    for left in special_values::<P, W>() {
        for right in special_values::<Q, W>() {
            widened_agrees(&mut library.borrow_mut(), arithmetic, left, right).unwrap();
        }
    }
    let mut runner =
        TestRunner::new(Config { failure_persistence: None, ..Config::with_cases(cases) });
    let pairs = prop_oneof![
        (any_bits::<P, W>(), any_bits::<Q, W>()),
        (hard::<P, W>(), hard::<Q, W>()),
        (hard::<P, W>(), any_bits::<Q, W>()),
    ];
    runner
        .run(&pairs, |(left, right)| {
            widened_agrees(&mut library.borrow_mut(), arithmetic, left, right)
        })
        .unwrap_or_else(|failure| panic!("{failure}"));
}

#[test]
fn a_binary32_number_times_a_bfloat16_agrees_with_the_host() {
    widened_format_agrees::<8, 24, 8>(600);
    // The reference is the host's product of the binary32 number with the
    // bfloat16 number's bits shifted up, which is its value in binary32.
    let StandardLibrary { library, components } = StandardLibrary::new();
    let library = RefCell::new(library);
    let mut runner =
        TestRunner::new(Config { failure_persistence: None, ..Config::with_cases(200) });
    let pairs = (any_bits::<24, 8>(), any_bits::<8, 8>());
    runner
        .run(&pairs, |(left, right)| {
            let widened = f32::from_bits(u32::try_from(right.to_bits() << 16).unwrap());
            let expected = host32(left.to_f32() * widened);
            let multiply = components.float.arithmetic.multiply_widened::<8, 24, 8>();
            let mut library = library.borrow_mut();
            let store = library.store_mut();
            let (narrow, format) = (Specified::value((), store), Specified::value((), store));
            let applied = multiply.apply(&narrow, store).apply(&format, store);
            let applied = applied.apply_to(left, store).apply_to(right, store);
            prop_assert_eq!(applied.reference(), Ok(&expected));
            Ok(())
        })
        .unwrap_or_else(|failure| panic!("{failure}"));
}

#[test]
fn narrower_formats_down_to_two_bits_and_the_same_format_agree() {
    widened_format_agrees::<4, 11, 5>(200);
    widened_format_agrees::<2, 11, 5>(200);
    widened_format_agrees::<11, 11, 5>(200);
}

#[test]
fn scaling_by_a_power_of_two_rounds_once_as_the_host_does() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let scale_b = components.float.arithmetic.scale_b::<24, 8>();
    for number in special_values::<24, 8>() {
        for scale in [-400, -300, -150, -149, -127, -24, -1, 0, 1, 24, 127, 254, 300, 400] {
            // The product in binary64 is exact, and rounding it to binary32
            // is the one rounding scaleB makes.
            let exact = f64::from(number.to_f32()) * 2.0_f64.powi(scale);
            let expected = host32(exact as f32);
            let store = library.store_mut();
            let format = Specified::value((), store);
            let applied = scale_b.apply(&format, store).apply_to(number, store);
            let applied = applied.apply_to(crate::number::Integer::from(i64::from(scale)), store);
            assert_eq!(applied.reference(), Ok(&expected), "{number:?} · 2^{scale}");
            crate::testing::assert_agrees(&mut library, &applied);
        }
    }
}

#[test]
fn the_group_checks() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    assert!(
        crate::components::ComponentGroup::check(&components.float.arithmetic, &mut library, FUEL)
            .is_ok()
    );
}

#[test]
#[ignore = "prints where a sum in a dot product spends its beta-steps"]
fn addition_parts() {
    use crate::typed::Binary;
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let arithmetic = components.float.arithmetic;
    let mut runner = TestRunner::deterministic();
    // The sums of dot products of 64 steps, as the operands of each step's
    // addition: the sum so far and the rounded product.
    let mut operands = Vec::new();
    for _ in 0..8 {
        let steps = draw(&mut runner, (magnitude(0.01..0.25), magnitude(0.5..2.0)), 64);
        let mut sum = Binary32::ZERO;
        for (w, x) in steps {
            let product = w * x;
            if sum != Binary32::ZERO {
                operands.push((sum, product));
            }
            sum = sum + product;
        }
    }
    let lookup = |library: &Library, name: &str| library.lookup(name).expect(name);
    let [binary_add, integer_difference] =
        ["binary_add", "integer_difference"].map(|name| lookup(&library, name));
    let store = library.store_mut();
    let format = Specified::value((), store);
    let add = arithmetic.add::<24, 8>().apply(&format, store);
    let mut whole = Vec::new();
    let mut exponents = Vec::new();
    let mut significands = Vec::new();
    let mut same_sign = Vec::new();
    let mut shifts = Vec::new();
    for &(left, right) in &operands {
        whole.push(add.apply_to(left, store).apply_to(right, store).term().term());
        let (
            FloatParts::Finite { negative: s, exponent: e, significand: m },
            FloatParts::Finite { negative: t, exponent: f, significand: n },
        ) = (left.parts(), right.parts())
        else {
            continue;
        };
        let numeral = |value: u64, store: &mut TermStore| {
            Specified::<Binary>::value(Natural::from(value), store).term().term()
        };
        let (e_term, f_term) = (numeral(e, store), numeral(f, store));
        exponents.push(store.app_many(integer_difference, [e_term, f_term]));
        let (big, small, shift) = if e >= f { (m, n, e - f) } else { (n, m, f - e) };
        shifts.push(shift);
        let shifted =
            Specified::<Binary>::value(Natural::from(big) << shift.min(40), store).term().term();
        let small = numeral(small, store);
        same_sign.push(s == t);
        let operation = if s == t { binary_add } else { integer_difference };
        significands.push(store.app_many(operation, [shifted, small]));
    }
    let mut histogram = std::collections::BTreeMap::new();
    for shift in &shifts {
        *histogram.entry(*shift).or_insert(0) += 1;
    }
    println!(
        "{} additions, shifts {histogram:?}, same sign {}",
        operands.len(),
        same_sign.iter().filter(|&&same| same).count()
    );
    report(&mut library, "add, in dot products", &whole);
    let (same, opposite): (Vec<_>, Vec<_>) = whole
        .iter()
        .zip(&operands)
        .partition(|(_, (left, right))| (left.to_bits() ^ right.to_bits()) >> 31 == 0);
    let same: Vec<TermId> = same.into_iter().map(|(&term, _)| term).collect();
    let opposite: Vec<TermId> = opposite.into_iter().map(|(&term, _)| term).collect();
    report(&mut library, "add, in dot products, one sign", &same);
    report(&mut library, "add, in dot products, two signs", &opposite);
    report(&mut library, "integer_difference of the exponents", &exponents);
    report(&mut library, "the significands added or subtracted", &significands);
}

#[test]
#[ignore = "prints how an addition's cost varies with its significands alone"]
fn addition_cost_spread() {
    use proptest::strategy::ValueTree;
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let arithmetic = components.float.arithmetic;
    let mut runner = TestRunner::deterministic();
    let store = library.store_mut();
    let format = Specified::value((), store);
    let add = arithmetic.add::<24, 8>().apply(&format, store);
    let multiply = arithmetic.multiply::<24, 8>().apply(&format, store);
    let warm = add.apply_to(Binary32::ONE, store).apply_to(Binary32::ONE, store).term().term();
    let kept = Floating::from_f32(1.3);
    let warm_multiply = multiply.apply_to(kept, store);
    let warm_both = {
        let first = warm_multiply.apply_to(Binary32::ONE, store).term().term();
        let pair = library.lookup("pair").unwrap();
        library.store_mut().app_many(pair, [warm, first])
    };
    // One exponent each and one sign each, significands at random.
    for (left_exponent, right_exponent, same) in
        [(126_u64, 126_u64, true), (126, 124, true), (126, 124, false), (126, 120, true)]
    {
        let mut costs = std::collections::BTreeMap::new();
        for _ in 0..200 {
            let mut significand =
                || (0_u64..(1 << 23)).new_tree(&mut runner).unwrap().current() | (1 << 23);
            let left = Floating::<24, 8>::from_parts(FloatParts::Finite {
                negative: false,
                exponent: left_exponent,
                significand: significand(),
            })
            .unwrap();
            let right = Floating::<24, 8>::from_parts(FloatParts::Finite {
                negative: !same,
                exponent: right_exponent,
                significand: significand(),
            })
            .unwrap();
            let store = library.store_mut();
            let term = add.apply_to(left, store).apply_to(right, store).term().term();
            let cost = marginal_costs(&mut library, warm_both, &[term])[0];
            *costs.entry(cost).or_insert(0) += 1;
        }
        println!(
            "add, exponents {left_exponent} and {right_exponent}, same sign {same}: {} distinct costs, {:?}",
            costs.len(),
            costs.iter().take(12).collect::<Vec<_>>()
        );
    }
    let mut costs = std::collections::BTreeMap::new();
    for _ in 0..200 {
        let significand = (0_u64..(1 << 23)).new_tree(&mut runner).unwrap().current() | (1 << 23);
        let right = Floating::<24, 8>::from_parts(FloatParts::Finite {
            negative: false,
            exponent: 126,
            significand,
        })
        .unwrap();
        let store = library.store_mut();
        let term = warm_multiply.apply_to(right, store).term().term();
        let cost = marginal_costs(&mut library, warm_both, &[term])[0];
        *costs.entry(cost).or_insert(0) += 1;
    }
    println!(
        "multiply by a kept 1.3: {} distinct costs, {:?}",
        costs.len(),
        costs.iter().take(12).collect::<Vec<_>>()
    );
}
