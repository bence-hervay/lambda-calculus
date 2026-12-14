use std::cell::RefCell;

use proptest::prelude::*;
use proptest::test_runner::{Config, TestRunner};

use crate::StandardLibrary;
use crate::components::ComponentGroup;
use crate::number::Floating;
use crate::number::float::testing::{any_bits, special_values};
use crate::testing::{FUEL, agrees, assert_agrees};

#[test]
fn the_exponential_of_every_special_value_is_the_references() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let exp = components.float.elementary.exp();
    let edges = [128.0, -128.0, 127.99, -127.99, 88.72, 88.73, -103.9, -104.0, 1.0e-30, 0.5];
    let values = special_values::<24, 8>()
        .into_iter()
        .chain(edges.into_iter().map(Floating::from_f32))
        .collect::<Vec<_>>();
    for number in values {
        let applied = exp.apply_to(number, library.store_mut());
        assert_agrees(&mut library, &applied);
    }
}

#[test]
fn the_exponential_agrees_with_its_reference() {
    let StandardLibrary { library, components } = StandardLibrary::new();
    let exp = components.float.elementary.exp();
    let library = RefCell::new(library);
    let mut runner =
        TestRunner::new(Config { failure_persistence: None, ..Config::with_cases(150) });
    let numbers = prop_oneof![
        (-110.0_f32..95.0).prop_map(Floating::from_f32),
        (-20.0_f32..0.0).prop_map(Floating::from_f32),
        any_bits::<24, 8>(),
    ];
    runner
        .run(&numbers, |number| {
            let mut library = library.borrow_mut();
            let applied = exp.apply_to(number, library.store_mut());
            agrees(&mut library, &applied)
        })
        .unwrap_or_else(|failure| panic!("{failure}"));
}

#[test]
fn the_binary64_exponential_of_every_special_value_is_the_references() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let exp = components.float.elementary.exp_binary64();
    // Past the cut at 1024, the largest and the smallest results, the
    // subnormal ones, and arguments too small to move the result from 1.
    let edges = [
        1024.0,
        -1024.0,
        1023.99,
        -1023.99,
        709.782_712_893_384,
        709.782_712_893_385,
        -708.396_418_532_264_1,
        -744.440_071_921_381_2,
        -745.133_219_101_941_1,
        -745.2,
        1.0e-300,
        -1.0e-17,
        0.5,
    ];
    let values = special_values::<53, 11>()
        .into_iter()
        .chain(edges.into_iter().map(Floating::from_f64))
        .collect::<Vec<_>>();
    for number in values {
        let applied = exp.apply_to(number, library.store_mut());
        assert_agrees(&mut library, &applied);
    }
}

#[test]
fn the_binary64_exponential_agrees_with_its_reference() {
    let StandardLibrary { library, components } = StandardLibrary::new();
    let exp = components.float.elementary.exp_binary64();
    let library = RefCell::new(library);
    let mut runner =
        TestRunner::new(Config { failure_persistence: None, ..Config::with_cases(100) });
    let numbers = prop_oneof![
        (-746.0_f64..710.0).prop_map(Floating::from_f64),
        (-40.0_f64..=0.0).prop_map(Floating::from_f64),
        any_bits::<53, 11>(),
    ];
    runner
        .run(&numbers, |number| {
            let mut library = library.borrow_mut();
            let applied = exp.apply_to(number, library.store_mut());
            agrees(&mut library, &applied)
        })
        .unwrap_or_else(|failure| panic!("{failure}"));
}

#[test]
fn the_group_checks() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    assert!(components.float.elementary.check(&mut library, FUEL).is_ok());
}

#[test]
#[ignore = "prints what the exponential and a gate cost, for the documentation"]
fn costs() {
    use crate::components::float::testing::marginal_costs;
    use crate::reference::Specified;
    use proptest::strategy::ValueTree;
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let exp = components.float.elementary.exp().term().term();
    let arithmetic = components.float.arithmetic;
    let mut runner = TestRunner::deterministic();
    let numbers: Vec<Floating<24, 8>> = (0..200)
        .map(|_| Floating::from_f32((-4.0_f32..4.0).new_tree(&mut runner).unwrap().current()))
        .collect();
    let store = library.store_mut();
    let format = Specified::value((), store);
    let add = arithmetic.add::<24, 8>().apply(&format, store).term().term();
    let divide = arithmetic.divide::<24, 8>().apply(&format, store).term().term();
    let negate = components.float.formats.negate::<24, 8>().term().term();
    let one =
        <crate::typed::Float<24, 8> as crate::encoding::Encoding>::encode(&Floating::ONE, store)
            .term();
    let mut exponentials = Vec::new();
    let mut gates = Vec::new();
    for number in &numbers {
        let g =
            <crate::typed::Float<24, 8> as crate::encoding::Encoding>::encode(number, store).term();
        exponentials.push(store.app(exp, g));
        // SiLU: g / (1 + e^−g).
        let minus = store.app(negate, g);
        let power = store.app(exp, minus);
        let below = store.app_many(add, [one, power]);
        gates.push(store.app_many(divide, [g, below]));
    }
    for (name, terms) in [("float32_exp", exponentials), ("SiLU", gates)] {
        let costs = marginal_costs(&mut library, terms[0], &terms[1..]);
        let mean = costs.iter().sum::<u64>() as f64 / costs.len() as f64;
        println!(
            "{name}: mean {mean:.0}, least {}, greatest {}",
            costs.iter().min().unwrap(),
            costs.iter().max().unwrap()
        );
    }
}

#[test]
fn the_float8_exponential_of_every_pattern_is_the_references() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let exp = components.float.elementary.exp_float8();
    for bits in 0..256 {
        let number = Floating::<4, 4>::from_bits(bits).expect("eight bits");
        let applied = exp.apply_to(number, library.store_mut());
        assert_agrees(&mut library, &applied);
    }
}
