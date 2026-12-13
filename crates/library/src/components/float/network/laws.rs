//! What the pieces of a layer cost, per entry, in binary32 and, for the
//! softmax and the head, in binary64 too: each law's
//! input is `k` entries (or positions of a head eight wide), between 1/2
//! and 2 of either sign, as activations are. A quantisation's scale is
//! worked out once for its vector, and counts against the band of a short
//! one; so does a dequantisation's quotient, whose input is `k` integer
//! sums.

use lambda_reduce::MachineOptions;
use lambda_term::{Index, TermId, TermStore};

use super::FloatNetwork;
use crate::components::float::operands::{RANDOM, bound, near_one};
use crate::cost::law::{Growth, Input, Shape, Unit, Workload};
use crate::encoding::Encoding;
use crate::encoding::float::format;
use crate::number::{FloatParts, Floating, Integer};
use crate::typed::{Church, Float, List, Pair, Signed};

/// Binary32.
type Single = Floating<24, 8>;

/// The term of a list of numbers of binary32.
fn list(numbers: &[Single], store: &mut TermStore) -> TermId {
    List::<Float<24, 8>>::encode(&numbers.to_vec(), store).term()
}

/// `head scale query keys values` for a head eight wide of the format
/// and `k` positions, the scale `√8`.
fn positions<const P: usize, const W: usize>(head: TermId) -> Workload {
    Workload::new(move |library, input| {
        let cons = library.lookup("cons").expect("the standard library has lists");
        let nil = library.lookup("nil").expect("the standard library has lists");
        let store = library.store_mut();
        let drawn = near_one::<P, W>(Input { size: 16 * input.size + 8, ..input });
        let (query, rows) = drawn.split_at(8);
        let (keys, values) = rows.split_at(rows.len() / 2);
        let list = |numbers: &[Floating<P, W>], store: &mut TermStore| {
            List::<Float<P, W>>::encode(&numbers.to_vec(), store).term()
        };
        let mut matrices = [nil, nil];
        for (matrix, entries) in matrices.iter_mut().zip([keys, values]) {
            for row in entries.chunks(8).rev() {
                let row = list(row, store);
                *matrix = store.app_many(cons, [row, *matrix]);
            }
        }
        let scale = Floating::<P, W>::from_integer(&Integer::from(8)).square_root();
        let scale = Float::<P, W>::encode(&scale, store);
        let query = list(query, store);
        store.app_many(head, [scale.term(), query, matrices[0], matrices[1]])
    })
}

/// `count` numbers between 1/2 and 2 from the input.
fn numbers(input: Input, count: u64) -> Vec<Single> {
    near_one::<24, 8>(Input { size: count, ..input })
}

/// `piece arguments… x`, where `x` is `k` numbers and `arguments` what
/// `before` makes of the input and the store.
fn on_entries(
    piece: TermId,
    before: impl Fn(Input, &mut TermStore) -> Vec<TermId> + 'static,
) -> Workload {
    Workload::new(move |library, input| {
        let store = library.store_mut();
        let mut arguments = before(input, store);
        let entries = numbers(input, input.size);
        arguments.push(list(&entries, store));
        store.app_many(piece, arguments)
    })
}

/// A law of the beta-steps per entry on the default machine.
fn law(name: &'static str, workload: Workload, low: u64, high: u64) -> Growth {
    Growth {
        name: name.into(),
        workload,
        patterns: RANDOM.to_vec(),
        sizes: 4..=16,
        unit: Unit::BetaSteps,
        machine: MachineOptions::DEFAULT,
        shape: Shape::Bounded { degree: 1, leading: low..=high },
    }
}

/// The number of the same sign and significand between 1 and 2: numbers
/// of one binade compare their significands, the dearest comparison.
fn one_binade(number: Single) -> Single {
    match number.parts() {
        FloatParts::Finite { negative, significand, .. } => {
            let parts = FloatParts::Finite { negative, exponent: 126, significand };
            Floating::from_parts(parts).expect("a normal significand")
        }
        _ => unreachable!("the operands are normal numbers"),
    }
}

/// The turns of a table of `count` pairs: the cosine and sine of angles
/// spread over a turn and more, as a rotary table's are.
fn turns(count: u64, store: &mut TermStore) -> TermId {
    let turns: Vec<(Single, Single)> = (0..count)
        .map(|pair| {
            let angle = 0.7 * f64::from(u32::try_from(pair).expect("a short table"));
            (Floating::from_f32(angle.cos() as f32), Floating::from_f32(angle.sin() as f32))
        })
        .collect();
    List::<Pair<Float<24, 8>, Float<24, 8>>>::encode(&turns, store).term()
}

/// `k` pairs turned, each by a turn of its own, in a list: `float_turn
/// format` applied once and given every turn and pair.
fn turned(turn: TermId) -> Workload {
    Workload::new(move |library, input| {
        let cons = library.lookup("cons").expect("the standard library has lists");
        let nil = library.lookup("nil").expect("the standard library has lists");
        let store = library.store_mut();
        let step = store.var(Index::ZERO);
        let drawn = numbers(input, 4 * input.size);
        let mut list = nil;
        for chunk in drawn.chunks(4).rev() {
            let by = Pair::<Float<24, 8>, Float<24, 8>>::encode(&(chunk[0], chunk[1]), store);
            let a = Float::<24, 8>::encode(&chunk[2], store).term();
            let b = Float::<24, 8>::encode(&chunk[3], store).term();
            let applied = store.app_many(step, [by.term(), a, b]);
            list = store.app_many(cons, [applied, list]);
        }
        let format = format(24, 8, store);
        bound(store, turn, format, list)
    })
}

/// The laws of the group.
pub(super) fn laws(network: &FloatNetwork) -> Vec<Growth> {
    let vector_add = network.vector_add::<24, 8, 3>().term().term();
    let rms_norm = network.rms_norm::<24, 8, 3>().term().term();
    let turn = network.turn::<24, 8>().term().term();
    let rotate = network.rotate::<24, 8, 2, 4>().term().term();
    let softmax = network.softmax::<3>().term().term();
    let silu = network.silu().term().term();
    let gated_unit = network.gated_unit::<3>().term().term();
    let attention_head = network.attention_head::<2, 3>().term().term();
    let softmax_binary64 = network.softmax_binary64::<3>().term().term();
    let attention_head_binary64 = network.attention_head_binary64::<2, 3>().term().term();
    let squared_gated_unit = network.squared_gated_unit::<24, 8, 3>().term().term();
    let largest_magnitude = network.vector_largest_magnitude::<24, 8, 3>().term().term();
    let quantize = network.quantize::<24, 8, 3>().term().term();
    let dequantize = network.dequantize::<24, 8, 3>().term().term();
    let argmax = network.vector_argmax::<24, 8, 3>().term().term();
    vec![
        law(
            "float_vector_add, two vectors of k entries in binary32",
            on_entries(vector_add, |input, store| {
                let other = numbers(Input { size: input.size + 1, ..input }, input.size + 1);
                vec![format(24, 8, store), list(&other[1..], store)]
            }),
            600,
            1_040,
        ),
        Growth {
            sizes: 8..=24,
            ..law(
                "float_rms_norm, a vector of k entries in binary32",
                on_entries(rms_norm, |input, store| {
                    let gains = numbers(Input { size: input.size + 1, ..input }, input.size + 1);
                    let epsilon = Float::<24, 8>::encode(&Floating::from_f32(1.0e-5), store).term();
                    vec![format(24, 8, store), epsilon, list(&gains[1..], store)]
                }),
                8_000,
                13_500,
            )
        },
        law("float_turn, k pairs turned in binary32", turned(turn), 11_500, 20_000),
        law(
            "float_rotate, a vector of k pairs by a table of four in binary32",
            Workload::new(move |library, input| {
                let store = library.store_mut();
                let format = format(24, 8, store);
                let table = turns(4, store);
                let vector = list(&numbers(input, 2 * input.size), store);
                store.app_many(rotate, [format, table, vector])
            }),
            6_500,
            11_100,
        ),
        law("float32_softmax, k entries", on_entries(softmax, |_, _| Vec::new()), 15_600, 27_200),
        law(
            "float64_softmax, k entries",
            Workload::new(move |library, input| {
                let store = library.store_mut();
                let entries = near_one::<53, 11>(input);
                let entries = List::<Float<53, 11>>::encode(&entries, store).term();
                store.app(softmax_binary64, entries)
            }),
            57_400,
            100_500,
        ),
        law(
            "float32_silu, of k numbers in a list",
            Workload::new(move |library, input| {
                let map = library.lookup("map").expect("the standard library has lists");
                let store = library.store_mut();
                let entries = list(&numbers(input, input.size), store);
                store.app_many(map, [silu, entries])
            }),
            18_900,
            32_900,
        ),
        law(
            "float32_gated_unit, two vectors of k entries",
            on_entries(gated_unit, |input, store| {
                let gate = numbers(Input { size: input.size + 1, ..input }, input.size + 1);
                vec![list(&gate[1..], store)]
            }),
            21_600,
            37_600,
        ),
        Growth {
            sizes: 2..=10,
            ..law(
                "float32_attention_head, k positions of a head eight wide",
                positions::<24, 8>(attention_head),
                54_600,
                95_000,
            )
        },
        Growth {
            sizes: 2..=6,
            ..law(
                "float64_attention_head, k positions of a head eight wide",
                positions::<53, 11>(attention_head_binary64),
                162_400,
                284_300,
            )
        },
        law(
            "float_squared_gated_unit, two vectors of k entries in binary32, every gate above zero",
            Workload::new(move |library, input| {
                let store = library.store_mut();
                let drawn = numbers(input, 2 * input.size);
                let (gate, up) = drawn.split_at(drawn.len() / 2);
                let gate: Vec<Single> = gate.iter().map(|g| g.absolute()).collect();
                let arguments = [format(24, 8, store), list(&gate, store), list(up, store)];
                store.app_many(squared_gated_unit, arguments)
            }),
            5_300,
            9_400,
        ),
        law(
            "float_vector_largest_magnitude, k entries in binary32 of one binade",
            Workload::new(move |library, input| {
                let store = library.store_mut();
                let entries: Vec<Single> =
                    numbers(input, input.size).into_iter().map(one_binade).collect();
                let entries = list(&entries, store);
                store.app(largest_magnitude, entries)
            }),
            290,
            520,
        ),
        Growth {
            sizes: 16..=48,
            ..law(
                // Positive logits of one binade, so that every comparison
                // reads the significands: where the signs or the exponents
                // differ, the significands are never compared.
                "float_vector_argmax, k positive logits of binary32 of one binade",
                Workload::new(move |library, input| {
                    let store = library.store_mut();
                    let logits: Vec<Single> = numbers(input, input.size)
                        .into_iter()
                        .map(|logit| one_binade(logit.absolute()))
                        .collect();
                    let entries = list(&logits, store);
                    store.app(argmax, entries)
                }),
                310,
                540,
            )
        },
        Growth {
            sizes: 16..=48,
            ..law(
                "float_quantize, k entries of binary32 to eight bits",
                on_entries(quantize, |_, store| {
                    let floor = Float::<24, 8>::encode(&Floating::from_f32(1.0e-5), store).term();
                    vec![format(24, 8, store), Church::encode(&8, store).term(), floor]
                }),
                2_500,
                4_500,
            )
        },
        Growth {
            sizes: 16..=48,
            ..law(
                "float_dequantize, k sums of up to twenty bits to binary32",
                Workload::new(move |library, input| {
                    let store = library.store_mut();
                    let sums = sums(input);
                    let format = format(24, 8, store);
                    let weight = Float::<24, 8>::encode(&Floating::from_f32(0.0213), store).term();
                    let scale = Float::<24, 8>::encode(&Floating::from_f32(42.7), store).term();
                    let sums = List::<Signed>::encode(&sums, store).term();
                    store.app_many(dequantize, [format, weight, scale, sums])
                }),
                1_680,
                2_940,
            )
        },
    ]
}

/// `k` integers from the input, each of either sign and below `2^20`, as
/// the sums of a row of ternary weights times activations of eight bits
/// are.
fn sums(input: Input) -> Vec<Integer> {
    let bits = input.pattern.bits(21 * input.size);
    bits.chunks(21)
        .map(|chunk| {
            let magnitude = chunk[1..].iter().rev().fold(0_i64, |n, &bit| n << 1 | i64::from(bit));
            Integer::from(if chunk[0] { -magnitude } else { magnitude })
        })
        .collect()
}
