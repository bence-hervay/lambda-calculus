use std::cell::RefCell;

use proptest::prelude::*;
use proptest::test_runner::{Config, TestRunner};

use crate::StandardLibrary;
use crate::components::{ComponentGroup, FloatNetwork};
use crate::library::Library;
use crate::number::Floating;
use crate::number::float::network;
use crate::number::float::testing::{any_bits, hard, host32};
use crate::reference::Specified;
use crate::testing::{FUEL, agrees, assert_agrees};

type Single = Floating<24, 8>;

/// The float pass's exponential on the exact route: the library's.
fn exp(x: f32) -> f32 {
    Single::from_f32(x).exp().to_f32()
}

/// The float pass of `lambda-emulate`, operation by operation, on the
/// host's `f32`: what the references must give to the bit.
mod pass {
    use super::exp;

    pub(super) fn rms_norm(input: &[f32], gains: &[f32], epsilon: f32) -> Vec<f32> {
        let mut squares = 0.0_f32;
        for x in input {
            squares += x * x;
        }
        let mean = squares / input.len() as f32 + epsilon;
        let reciprocal = 1.0 / mean.sqrt();
        input.iter().zip(gains).map(|(x, gain)| gain * (reciprocal * x)).collect()
    }

    pub(super) fn rotate(vector: &[f32], turns: &[(f32, f32)]) -> Vec<f32> {
        let mut vector = vector.to_vec();
        for head in vector.chunks_exact_mut(2 * turns.len()) {
            for (entries, &(cosine, sine)) in head.chunks_exact_mut(2).zip(turns) {
                let (a, b) = (entries[0], entries[1]);
                entries[0] = a * cosine - b * sine;
                entries[1] = a * sine + b * cosine;
            }
        }
        vector
    }

    pub(super) fn softmax(entries: &[f32]) -> Vec<f32> {
        let mut entries = entries.to_vec();
        let Some(&first) = entries.first() else { return entries };
        let greatest =
            entries.iter().fold(first, |greatest, &x| if x > greatest { x } else { greatest });
        let mut sum = 0.0_f32;
        for x in &mut entries {
            *x = exp(*x - greatest);
            sum += *x;
        }
        for x in &mut entries {
            *x /= sum;
        }
        entries
    }

    pub(super) fn gated(gate: &[f32], up: &[f32]) -> Vec<f32> {
        gate.iter().zip(up).map(|(g, u)| g * (1.0 / (1.0 + exp(-g))) * u).collect()
    }

    pub(super) fn attention(
        scale: f32,
        query: &[f32],
        keys: &[Vec<f32>],
        values: &[Vec<f32>],
    ) -> Vec<f32> {
        let dot = |left: &[f32], right: &[f32]| {
            let mut sum = 0.0_f32;
            for (a, b) in left.iter().zip(right) {
                sum += a * b;
            }
            sum
        };
        let mut scores: Vec<f32> = keys.iter().map(|key| dot(key, query)).collect();
        for score in &mut scores {
            *score /= scale;
        }
        let weights = softmax(&scores);
        (0..query.len())
            .map(|column| {
                let row: Vec<f32> = values.iter().map(|value| value[column]).collect();
                dot(&row, &weights)
            })
            .collect()
    }
}

fn to_host(numbers: &[Single]) -> Vec<f32> {
    numbers.iter().map(|&number| number.to_f32()).collect()
}

fn from_host(numbers: &[f32]) -> Vec<Single> {
    numbers.iter().map(|&number| host32(number)).collect()
}

/// Numbers of every kind, and many near one, as activations are.
fn entries() -> impl Strategy<Value = Single> {
    prop_oneof![
        any_bits::<24, 8>(),
        hard::<24, 8>(),
        (-4.0_f32..4.0).prop_map(Floating::from_f32),
        (-4.0_f32..4.0).prop_map(Floating::from_f32),
        (-4.0_f32..4.0).prop_map(Floating::from_f32),
    ]
}

/// Checks every piece on these numbers against its reference, and the
/// reference against the float pass on the host.
fn pieces_agree(
    library: &mut Library,
    pieces: FloatNetwork,
    x: [Single; 4],
    y: [Single; 4],
    z: [Single; 4],
) -> Result<(), TestCaseError> {
    let store = library.store_mut();
    let format = Specified::value((), store);
    let sum = pieces.vector_add::<24, 8, 4>().apply(&format, store).apply_to(x, store);
    let sum = sum.apply_to(y, store);
    prop_assert_eq!(
        sum.reference(),
        Ok(&[0, 1, 2, 3].map(|j| host32(x[j].to_f32() + y[j].to_f32())))
    );
    agrees(library, &sum)?;

    let epsilon = z[0];
    let store = library.store_mut();
    let format = Specified::value((), store);
    let norm = pieces.rms_norm::<24, 8, 4>().apply(&format, store).apply_to(epsilon, store);
    let norm = norm.apply_to(y, store).apply_to(x, store);
    let host = pass::rms_norm(&to_host(&x), &to_host(&y), epsilon.to_f32());
    prop_assert_eq!(norm.reference().map(|found| found.to_vec()), Ok(from_host(&host)));
    agrees(library, &norm)?;

    let turns = [(z[1], z[2]), (z[3], y[0])];
    let store = library.store_mut();
    let format = Specified::value((), store);
    let rotate = pieces.rotate::<24, 8, 2, 4>().apply(&format, store).apply_to(turns, store);
    let rotate = rotate.apply_to(x, store);
    let host_turns = turns.map(|(cosine, sine)| (cosine.to_f32(), sine.to_f32()));
    let host = pass::rotate(&to_host(&x), &host_turns);
    prop_assert_eq!(rotate.reference().map(|found| found.to_vec()), Ok(from_host(&host)));
    agrees(library, &rotate)?;

    let store = library.store_mut();
    let softmax = pieces.softmax::<4>().apply_to(x, store);
    let host = pass::softmax(&to_host(&x));
    prop_assert_eq!(softmax.reference().map(|found| found.to_vec()), Ok(from_host(&host)));
    agrees(library, &softmax)?;

    let store = library.store_mut();
    let gated = pieces.gated_unit::<4>().apply_to(x, store).apply_to(y, store);
    let host = pass::gated(&to_host(&x), &to_host(&y));
    prop_assert_eq!(gated.reference().map(|found| found.to_vec()), Ok(from_host(&host)));
    agrees(library, &gated)?;

    let (keys, values) = ([x, y, z], [z, x, y]);
    let scale = Floating::from_f32(2.0);
    let store = library.store_mut();
    let head = pieces.attention_head::<3, 4>().apply_to(scale, store).apply_to(z, store);
    let head = head.apply_to(keys, store).apply_to(values, store);
    let host = pass::attention(
        2.0,
        &to_host(&z),
        &keys.map(|key| to_host(&key)),
        &values.map(|value| to_host(&value)),
    );
    prop_assert_eq!(head.reference().map(|found| found.to_vec()), Ok(from_host(&host)));
    agrees(library, &head)?;
    Ok(())
}

#[test]
fn every_piece_agrees_with_its_reference_and_the_float_pass() {
    let StandardLibrary { library, components } = StandardLibrary::new();
    let pieces = components.float.network;
    let library = RefCell::new(library);
    let mut runner =
        TestRunner::new(Config { failure_persistence: None, ..Config::with_cases(40) });
    let vector = || prop::array::uniform4(entries());
    runner
        .run(&(vector(), vector(), vector()), |(x, y, z)| {
            pieces_agree(&mut library.borrow_mut(), pieces, x, y, z)
        })
        .unwrap_or_else(|failure| panic!("{failure}"));
}

#[test]
fn the_edges_of_each_piece_follow_the_float_pass() {
    let StandardLibrary { library, components } = StandardLibrary::new();
    let pieces = components.float.network;
    let mut library = library;
    let number = Single::from_f32;
    let cases: [[f32; 4]; 6] = [
        // Ties for the greatest: the first is taken, and the same.
        [1.0, 3.0, 3.0, -2.0],
        // An infinity, and the NaN.
        [f32::INFINITY, 1.0, 0.0, -1.0],
        [1.0, f32::NAN, 2.0, 0.5],
        // Zeros of both signs: the squares sum to +0, the mean is ε.
        [0.0, -0.0, 0.0, -0.0],
        // Far apart: exponentials that vanish, a sum that overflows.
        [-100.0, 100.0, -1.0e30, 1.0e20],
        [3.0e38, 3.0e38, 1.0e-45, -1.0e-45],
    ];
    for x in cases {
        let x = x.map(number);
        let y = [0.5, -2.0, 1.0e-3, 7.0].map(number);
        pieces_agree(&mut library, pieces, x, y, [1.0e-5, 0.6, 0.8, -1.0].map(number)).unwrap();
    }
}

#[test]
fn the_rotary_table_starts_again_at_every_head_and_leaves_what_has_no_turn() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let rotate = components.float.network.rotate::<24, 8, 2, 9>();
    let number = Single::from_f32;
    let turns = [(number(0.6), number(0.8)), (number(-1.0), number(0.0))];
    let vector = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0].map(number);
    let store = library.store_mut();
    let format = Specified::value((), store);
    let applied = rotate.apply(&format, store).apply_to(turns, store).apply_to(vector, store);
    let expected = [0.6 - 1.6, 0.8 + 1.2, -3.0, -4.0, 3.0 - 4.8, 4.0 + 3.6, -7.0, -8.0, 9.0];
    let expected: Vec<Single> = network::rotate(&turns, &vector)
        .into_iter()
        .zip(expected)
        .map(|(found, wanted)| {
            assert!((found.to_f32() - wanted).abs() < 1.0e-5, "{found:?} for {wanted}");
            found
        })
        .collect();
    assert_eq!(applied.reference().map(|found| found.to_vec()), Ok(expected));
    assert_agrees(&mut library, &applied);
    let empty = components.float.network.rotate::<24, 8, 0, 3>();
    let store = library.store_mut();
    let format = Specified::value((), store);
    let applied = empty
        .apply(&format, store)
        .apply_to([], store)
        .apply_to([1.0, 2.0, 3.0].map(number), store);
    assert_eq!(applied.reference(), Ok(&[1.0, 2.0, 3.0].map(number)));
    assert_agrees(&mut library, &applied);
}

#[test]
fn the_group_checks() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    assert!(components.float.network.check(&mut library, FUEL).is_ok());
}
