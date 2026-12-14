use std::cell::RefCell;

use proptest::prelude::*;
use proptest::test_runner::{Config, TestRunner};

use crate::StandardLibrary;
use crate::components::{ComponentGroup, FloatNetwork};
use crate::cost::{MeasureOptions, NormalOrder, measure_with};
use crate::library::Library;
use crate::number::float::network;
use crate::number::float::testing::{any_bits, hard, host32};
use crate::number::{Floating, Integer, Natural};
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

/// The pieces of `BitNet` b1.58 on the host's `f32`, as its activation
/// quantisation and its squared rectifier are written.
mod bitnet {
    pub(super) fn squared_gated(gate: &[f32], up: &[f32]) -> Vec<f32> {
        let square = |g: f32| if g > 0.0 || g.is_nan() { g * g } else { 0.0 };
        gate.iter().zip(up).map(|(&g, &u)| square(g) * u).collect()
    }

    /// The scale and the integers of eight bits: `127 / max(|x|)`, the
    /// maximum held to the floor, and every `x · scale` rounded to the
    /// nearest, a tie to the even, and cast as the host casts, which
    /// saturates and takes the NaN to zero.
    pub(super) fn quantize(x: &[f32], floor: f32) -> (f32, Vec<i64>) {
        let largest = x.iter().fold(0.0_f32, |largest, &entry| {
            if largest.is_nan() || entry.is_nan() { f32::NAN } else { largest.max(entry.abs()) }
        });
        // A NaN floor, which no model has, makes the scale the NaN, as the
        // family's maximum does; the host's max would pass it over.
        let held = if largest.is_nan() || floor.is_nan() { f32::NAN } else { largest.max(floor) };
        let scale = 127.0 / held;
        let integers = x.iter().map(|&entry| i64::from((entry * scale).round_ties_even() as i8));
        (scale, integers.collect())
    }

    /// The sums brought back: `weight / scale` once, and every sum cast as
    /// the host casts an integer, to the nearest, a tie to the even, times
    /// it.
    pub(super) fn dequantize(weight: f32, scale: f32, sums: &[i64]) -> Vec<f32> {
        let factor = weight / scale;
        sums.iter().map(|&sum| factor * sum as f32).collect()
    }
}

/// Checks the pieces of `BitNet` b1.58 on these numbers against their
/// references, and the references against the host.
fn bitnet_pieces_agree(
    library: &mut Library,
    pieces: FloatNetwork,
    (x, y): ([Single; 4], [Single; 4]),
    floor: Single,
    sums: [i64; 4],
) -> Result<(), TestCaseError> {
    let store = library.store_mut();
    let format = Specified::value((), store);
    let gated = pieces.squared_gated_unit::<24, 8, 4>().apply(&format, store);
    let gated = gated.apply_to(x, store).apply_to(y, store);
    let host = bitnet::squared_gated(&to_host(&x), &to_host(&y));
    prop_assert_eq!(gated.reference().map(|found| found.to_vec()), Ok(from_host(&host)));
    agrees(library, &gated)?;

    let store = library.store_mut();
    let largest = pieces.vector_largest_magnitude::<24, 8, 4>().apply_to(x, store);
    agrees(library, &largest)?;

    let store = library.store_mut();
    let format = Specified::value((), store);
    let quantize = pieces.quantize::<24, 8, 4>().apply(&format, store).apply_to(8, store);
    let quantize = quantize.apply_to(floor, store).apply_to(x, store);
    let (scale, integers) = bitnet::quantize(&to_host(&x), floor.to_f32());
    let integers: Vec<Integer> = integers.into_iter().map(Integer::from).collect();
    prop_assert_eq!(
        quantize.reference().map(|(scale, found)| (*scale, found.to_vec())),
        Ok((host32(scale), integers))
    );
    agrees(library, &quantize)?;

    // The sums of a row brought back by a weight scale and the scale of
    // the activations.
    let store = library.store_mut();
    let format = Specified::value((), store);
    let dequantize = pieces.dequantize::<24, 8, 4>().apply(&format, store).apply_to(y[0], store);
    let dequantize =
        dequantize.apply_to(host32(scale), store).apply_to(sums.map(Integer::from), store);
    let host = bitnet::dequantize(y[0].to_f32(), scale, &sums);
    prop_assert_eq!(dequantize.reference().map(|found| found.to_vec()), Ok(from_host(&host)));
    agrees(library, &dequantize)?;
    Ok(())
}

/// Sums of a ternary product: zero, small, as large as a row of `BitNet`'s
/// makes them, and beyond `2^24`, where they round.
fn sums() -> impl Strategy<Value = i64> {
    prop_oneof![
        Just(0),
        -128_i64..128,
        -877_824_i64..877_824,
        any::<i64>().prop_map(|sum| sum >> 20),
    ]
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
fn the_pieces_of_bitnet_agree_with_their_references_and_the_host() {
    let StandardLibrary { library, components } = StandardLibrary::new();
    let pieces = components.float.network;
    let library = RefCell::new(library);
    let mut runner =
        TestRunner::new(Config { failure_persistence: None, ..Config::with_cases(40) });
    let vector = || prop::array::uniform4(entries());
    let floor = prop_oneof![Just(Single::from_f32(1.0e-5)), entries()];
    runner
        .run(&(vector(), vector(), floor, prop::array::uniform4(sums())), |(x, y, floor, sums)| {
            bitnet_pieces_agree(&mut library.borrow_mut(), pieces, (x, y), floor, sums)
        })
        .unwrap_or_else(|failure| panic!("{failure}"));
}

#[test]
fn the_edges_of_bitnet_s_pieces_follow_the_host() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let pieces = components.float.network;
    let number = Single::from_f32;
    let cases: [[f32; 4]; 7] = [
        // Zeros of both signs: the scale is the floor's.
        [0.0, -0.0, 0.0, -0.0],
        // Ties at the halves of the scaled entries, and the largest.
        [127.0, 0.5, -1.5, 2.5],
        [-63.5, 127.0, 0.25, -0.5],
        // An infinity: the scale is zero, and the NaN of ∞ · 0 is zero.
        [f32::INFINITY, 1.0, -2.0, 0.0],
        // The NaN: the scale is the NaN, and every integer zero.
        [1.0, f32::NAN, 2.0, 0.5],
        // Below the floor, and subnormal.
        [1.0e-7, -1.0e-6, 1.0e-45, -1.0e-45],
        [3.0e38, -3.0e38, 1.0, -1.0],
    ];
    // The largest sums a row of 6,912 weights makes, ties to the even at
    // 2^24 + 1 and 2^24 + 3, and the most an i64 holds.
    let sums = [0, 877_824, -(1 << 24) - 1, (1 << 24) + 3];
    let more = [-877_824, i64::MAX, i64::MIN, 1];
    for (case, x) in cases.into_iter().enumerate() {
        let y = [0.5, -2.0, 1.0e-3, 7.0].map(number);
        let sums = if case % 2 == 0 { sums } else { more };
        bitnet_pieces_agree(&mut library, pieces, (x.map(number), y), number(1.0e-5), sums)
            .unwrap();
    }
}

/// The squared gated unit and the quantisation of the format of `P` and
/// `W` on its special values and its integral boundaries, against their
/// references, to `width` bits.
fn bitnet_pieces_agree_in<const P: usize, const W: usize>(
    library: &mut Library,
    pieces: FloatNetwork,
    width: u64,
) {
    let numbers = crate::number::float::testing::integral_boundaries::<P, W>();
    let floor = Floating::<P, W>::MIN_POSITIVE;
    for chunk in numbers.chunks_exact(4) {
        let x: [Floating<P, W>; 4] = chunk.try_into().expect("chunks of four");
        let store = library.store_mut();
        let format = Specified::value((), store);
        let gated = pieces.squared_gated_unit::<P, W, 4>().apply(&format, store);
        let gated = gated.apply_to(x, store).apply_to([x[3], x[2], x[1], x[0]], store);
        assert_agrees(library, &gated);
        let store = library.store_mut();
        let format = Specified::value((), store);
        let quantize = pieces.quantize::<P, W, 4>().apply(&format, store).apply_to(width, store);
        let quantize = quantize.apply_to(floor, store).apply_to(x, store);
        assert_agrees(library, &quantize);
    }
    let integers = crate::number::float::testing::integer_boundaries::<P, W>();
    for (chunk, scales) in integers.chunks_exact(4).zip(numbers.chunks_exact(2).cycle()) {
        let sums: [Integer; 4] = chunk.to_vec().try_into().expect("chunks of four");
        let store = library.store_mut();
        let format = Specified::value((), store);
        let dequantize = pieces.dequantize::<P, W, 4>().apply(&format, store);
        let dequantize = dequantize.apply_to(scales[0], store).apply_to(scales[1], store);
        let dequantize = dequantize.apply_to(sums, store);
        assert_agrees(library, &dequantize);
    }
}

#[test]
fn the_pieces_of_bitnet_agree_with_their_references_in_every_format() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let pieces = components.float.network;
    bitnet_pieces_agree_in::<11, 5>(&mut library, pieces, 4);
    bitnet_pieces_agree_in::<8, 8>(&mut library, pieces, 8);
    bitnet_pieces_agree_in::<24, 8>(&mut library, pieces, 16);
    bitnet_pieces_agree_in::<53, 11>(&mut library, pieces, 1);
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

/// The host's choice, as `numpy.argmax` and `torch.argmax` make it: the
/// first NaN if there is one, and otherwise the first greatest.
fn host_argmax(logits: &[f32]) -> usize {
    if let Some(position) = logits.iter().position(|logit| logit.is_nan()) {
        return position;
    }
    (1..logits.len())
        .fold(0, |best, position| if logits[position] > logits[best] { position } else { best })
}

/// The host's reading of logits with eight bits after the point: rounded
/// to the nearest, a tie to the even, and cast as the host casts, which
/// saturates and takes the NaN to zero.
fn host_fixed(logits: &[f32]) -> Vec<Integer> {
    logits.iter().map(|&logit| Integer::from((logit * 256.0).round_ties_even() as i64)).collect()
}

/// Checks the choice and the sampled choice on these logits against their
/// references, and the references against the host.
fn choices_agree(
    library: &mut Library,
    pieces: FloatNetwork,
    logits: [Single; 6],
    seed: u64,
) -> Result<(), TestCaseError> {
    use crate::components::control::sample::{LengthLimit, SamplingTable, TableOptions};
    let host = to_host(&logits);
    let store = library.store_mut();
    let argmax = pieces.vector_argmax::<24, 8, 6>().apply_to(logits, store);
    prop_assert_eq!(argmax.reference(), Ok(&Natural::from(host_argmax(&host) as u64)));
    agrees(library, &argmax)?;

    let table = SamplingTable::exponential(TableOptions::DEFAULT, LengthLimit::DEFAULT).unwrap();
    let integers = network::fixed_logits(8, &logits);
    prop_assert_eq!(&integers, &host_fixed(&host));
    let state = Natural::from(seed % 2_147_483_646 + 1);
    let drawn = table.draw(&integers, state.clone());
    let store = library.store_mut();
    let term = table.term(store, lambda_term::NodeLimit::UNLIMITED).unwrap();
    let format = Specified::value((), store);
    let sample = pieces.sample_logits::<24, 8, 6>().apply(&format, store).apply_to(8, store);
    let sample = sample.apply(&term, store).apply_to(logits, store).apply_to(state, store);
    prop_assert_eq!(sample.reference(), Ok(&(drawn.index, drawn.state)));
    agrees(library, &sample)
}

#[test]
fn the_choices_agree_with_their_references_and_the_host() {
    let StandardLibrary { library, components } = StandardLibrary::new();
    let pieces = components.float.network;
    let library = RefCell::new(library);
    let mut runner =
        TestRunner::new(Config { failure_persistence: None, ..Config::with_cases(40) });
    // Logits of few values, so that ties are common, and of every kind.
    let logit = prop_oneof![
        prop::sample::select(vec![-1.0_f32, 0.0, -0.0, 2.5, 2.5, 7.0]).prop_map(Floating::from_f32),
        entries(),
    ];
    runner
        .run(&(prop::array::uniform6(logit), any::<u64>()), |(logits, seed)| {
            choices_agree(&mut library.borrow_mut(), pieces, logits, seed)
        })
        .unwrap_or_else(|failure| panic!("{failure}"));
}

#[test]
fn the_choice_takes_the_first_greatest_and_the_first_nan() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let pieces = components.float.network;
    let number = Single::from_f32;
    let (nan, infinity) = (f32::NAN, f32::INFINITY);
    let cases: [([f32; 6], u64); 7] = [
        // Ties: the first.
        ([1.0, 3.0, -2.0, 3.0, 0.5, 3.0], 1),
        // The zeros are equal: the first of them.
        ([-0.0, 0.0, -1.0, -0.0, -3.0, -0.0], 0),
        // The NaN is above every number, even +∞: the first NaN.
        ([1.0, infinity, nan, 5.0, nan, 2.0], 2),
        ([nan, infinity, 3.0, nan, 1.0, 0.0], 0),
        ([nan; 6], 0),
        // Infinities and the largest numbers.
        ([f32::MAX, -infinity, infinity, f32::MAX, infinity, 0.0], 2),
        ([-infinity; 6], 0),
    ];
    for (logits, expected) in cases {
        assert_eq!(host_argmax(&logits) as u64, expected);
        choices_agree(&mut library, pieces, logits.map(number), expected).unwrap();
    }
    let store = library.store_mut();
    let empty = pieces.vector_argmax::<24, 8, 0>().apply_to([], store);
    assert_eq!(empty.reference(), Ok(&Natural::zero()));
    assert_agrees(&mut library, &empty);
}

#[test]
fn the_choice_agrees_with_its_reference_in_every_format() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let pieces = components.float.network;
    fn choose<const P: usize, const W: usize>(library: &mut Library, pieces: FloatNetwork) {
        let numbers = crate::number::float::testing::integral_boundaries::<P, W>();
        for chunk in numbers.chunks_exact(4) {
            let logits: [Floating<P, W>; 4] = chunk.try_into().expect("chunks of four");
            for logits in [logits, [logits[3], logits[1], logits[2], logits[0]]] {
                let store = library.store_mut();
                let argmax = pieces.vector_argmax::<P, W, 4>().apply_to(logits, store);
                assert_agrees(library, &argmax);
            }
        }
    }
    choose::<11, 5>(&mut library, pieces);
    choose::<8, 8>(&mut library, pieces);
    choose::<53, 11>(&mut library, pieces);
}

#[test]
fn the_float8_softmax_and_head_agree_with_their_references() {
    let StandardLibrary { library, components } = StandardLibrary::new();
    let pieces = components.float.network;
    let library = RefCell::new(library);
    let mut runner =
        TestRunner::new(Config { failure_persistence: None, ..Config::with_cases(60) });
    let number = || any_bits::<4, 4>();
    let pair = || prop::array::uniform2(number());
    let arguments =
        (pair(), number(), pair(), prop::array::uniform2(pair()), prop::array::uniform2(pair()));
    runner
        .run(&arguments, |(scores, scale, query, keys, values)| {
            let mut library = library.borrow_mut();
            let store = library.store_mut();
            let softmax = pieces.softmax_float8::<2>().apply_to(scores, store);
            prop_assert_eq!(
                softmax.reference().map(|found| found.to_vec()),
                Ok(network::softmax(&scores))
            );
            agrees(&mut library, &softmax)?;
            let store = library.store_mut();
            let head = pieces.attention_head_float8::<2, 2>().apply_to(scale, store);
            let head = head.apply_to(query, store).apply_to(keys, store).apply_to(values, store);
            agrees(&mut library, &head)
        })
        .unwrap_or_else(|failure| panic!("{failure}"));
}

/// The beta-steps normal order may take for the float8 softmax of two
/// entries: about five thousand, and a sixth more.
const SOFTMAX_STEPS: u64 = 6_000;

/// The same for the float8 head over two positions of two entries: about
/// twenty thousand, and a sixth more.
const HEAD_STEPS: u64 = 25_000;

/// The beta-steps normal order takes to the normal form of `term`, linked
/// as the library links what it runs, and the normal form the machine
/// agrees with.
fn steps_in_normal_order(library: &mut Library, term: lambda_term::TermId, fuel: u64) -> u64 {
    let linked = library.link(term).term;
    let limits = NormalOrder::Within {
        fuel: lambda_reduce::Fuel::steps(fuel),
        nodes: lambda_term::NodeLimit::UNLIMITED,
    };
    let options =
        MeasureOptions { machine: lambda_reduce::MachineOptions::DEFAULT, normal_order: limits };
    let measured = measure_with(library.store(), linked, FUEL, options).expect("the engines agree");
    measured.normal_order.measured().expect("a normal form within the fuel").beta_steps
}

#[test]
fn the_float8_softmax_and_head_reduce_in_normal_order_in_thousands_of_steps() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let pieces = components.float.network;
    let number = |value: f64| Floating::<53, 11>::from_f64(value).convert::<4, 4>();
    let store = library.store_mut();
    let softmax = pieces.softmax_float8::<2>().apply_to([number(0.0), number(1.0)], store);
    assert_eq!(softmax.reference(), Ok(&[number(0.28125), number(0.75)]));
    let steps = steps_in_normal_order(&mut library, softmax.term().term(), SOFTMAX_STEPS);
    assert!(steps <= SOFTMAX_STEPS, "{steps}");
    let store = library.store_mut();
    let head = pieces.attention_head_float8::<2, 2>().apply_to(number(0.5), store);
    let head = head.apply_to([number(1.0), number(0.0)], store);
    let head = head.apply_to([[number(1.0), number(0.0)], [number(0.0), number(1.0)]], store);
    let head = head.apply_to([[number(1.0), number(2.0)], [number(3.0), number(4.0)]], store);
    let steps = steps_in_normal_order(&mut library, head.term().term(), HEAD_STEPS);
    assert!(steps <= HEAD_STEPS, "{steps}");
}

#[test]
fn the_group_checks() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    assert!(components.float.network.check(&mut library, FUEL).is_ok());
}
