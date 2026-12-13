//! What conversions cost, each by the conversions of a list of `k`
//! numbers, the conversion applied to its formats once: the integers a
//! quantised product sums to, the products a quantisation rounds, and
//! numbers near one between bfloat16, binary32 and binary64.

use lambda_reduce::MachineOptions;
use lambda_term::{Index, TermId, TermStore};

use super::FloatConversions;
use crate::components::float::operands::{RANDOM, bound, near_one};
use crate::cost::law::{Growth, Input, Shape, Unit, Workload};
use crate::encoding::Encoding;
use crate::encoding::float::format;
use crate::encoding::list::{CONSTRUCTORS, EMPTY};
use crate::number::{Floating, Integer, Natural};
use crate::typed::{Church, Float, Signed};

/// The list of `elements`, each the bound operation applied to it.
fn list(store: &mut TermStore, cons: TermId, elements: Vec<TermId>) -> TermId {
    let operation = store.var(Index::ZERO);
    let mut list = CONSTRUCTORS.construct(EMPTY, &[], store);
    for element in elements.into_iter().rev() {
        let element = store.app(operation, element);
        list = store.app_many(cons, [element, list]);
    }
    list
}

/// `k` integers of either sign and of 12 to 20 bits, as a product of 2,560
/// or 6,912 entries of eight bits by ternary weights sums to.
fn integers(input: Input) -> Vec<Integer> {
    let size = usize::try_from(input.size).expect("a law's size fits");
    let bits = input.pattern.bits(22 * size as u64);
    bits.chunks(22)
        .map(|chunk| {
            let length = 12 + chunk[1..4].iter().fold(0, |n, &bit| n << 1 | u64::from(bit));
            let low = chunk[4..].iter().take(19).fold(0_u64, |n, &bit| n << 1 | u64::from(bit));
            let magnitude =
                Natural::from(1_u64 << (length - 1) | (low & ((1 << (length - 1)) - 1)));
            Integer::from_sign_and_magnitude(chunk[0], magnitude)
        })
        .collect()
}

/// `float_from_integer float32` on `k` integers.
fn from_integers(from_integer: TermId) -> Workload {
    Workload::new(move |library, input| {
        let cons = library.lookup("cons").expect("the standard library has lists");
        let store = library.store_mut();
        let elements =
            integers(input).iter().map(|integer| Signed::encode(integer, store).term()).collect();
        let list = list(store, cons, elements);
        let format = format(24, 8, store);
        bound(store, from_integer, format, list)
    })
}

/// `operation float32` on `k` numbers of binary32 between `2^scale / 2`
/// and `2^scale · 2`, of either sign.
fn binary32(operation: TermId, scale: i64) -> Workload {
    Workload::new(move |library, input| {
        let cons = library.lookup("cons").expect("the standard library has lists");
        let store = library.store_mut();
        let elements = near_one::<24, 8>(input)
            .into_iter()
            .map(|number| Float::<24, 8>::encode(&number.scale_b(scale), store).term())
            .collect();
        let list = list(store, cons, elements);
        let format = format(24, 8, store);
        bound(store, operation, format, list)
    })
}

/// `float_to_integer_saturated float32 8` on `k` numbers of binary32
/// between 32 and 128, of either sign, as a quantisation's products are.
fn saturated(to_integer_saturated: TermId) -> Workload {
    Workload::new(move |library, input| {
        let cons = library.lookup("cons").expect("the standard library has lists");
        let store = library.store_mut();
        let elements = near_one::<24, 8>(input)
            .into_iter()
            .map(|number| Float::<24, 8>::encode(&number.scale_b(6), store).term())
            .collect();
        let list = list(store, cons, elements);
        let format = format(24, 8, store);
        let width = Church::encode(&8, store).term();
        let operation = store.app(to_integer_saturated, format);
        let body = store.abs(list);
        let applied = store.app(operation, width);
        store.app(body, applied)
    })
}

/// `operation` applied to the formats of `P`, `W` and `Q`, `V` once, on
/// `k` numbers of the first between 1/2 and 2.
fn between<const P: usize, const W: usize, const Q: usize, const V: usize>(
    operation: TermId,
) -> Workload {
    Workload::new(move |library, input| {
        let cons = library.lookup("cons").expect("the standard library has lists");
        let store = library.store_mut();
        let elements = near_one::<P, W>(input)
            .into_iter()
            .map(|number: Floating<P, W>| Float::<P, W>::encode(&number, store).term())
            .collect();
        let list = list(store, cons, elements);
        let source = format(P as u64, W as u64, store);
        let target = format(Q as u64, V as u64, store);
        let operation = store.app(operation, source);
        bound(store, operation, target, list)
    })
}

/// A law of the beta-steps on the default machine, from 8 conversions to
/// 40.
fn law(name: &'static str, workload: Workload, low: u64, high: u64) -> Growth {
    Growth {
        name: name.into(),
        workload,
        patterns: RANDOM.to_vec(),
        sizes: 8..=40,
        unit: Unit::BetaSteps,
        machine: MachineOptions::DEFAULT,
        shape: Shape::Bounded { degree: 1, leading: low..=high },
    }
}

/// The same law from 16 conversions to 48: a conversion between formats
/// costs so little beside working out the two formats' constants that a
/// shorter list would count them against the band.
fn longer(law: Growth) -> Growth {
    Growth { sizes: 16..=48, ..law }
}

/// The laws of the group.
pub(super) fn laws(conversions: &FloatConversions) -> Vec<Growth> {
    let from_integer = conversions.from_integer::<24, 8>().term().term();
    let to_integer = conversions.to_integer_nearest::<24, 8>().term().term();
    let toward_zero = conversions.to_integer_toward_zero::<24, 8>().term().term();
    let to_integral = conversions.to_integral_nearest::<24, 8>().term().term();
    let to_integer_saturated = conversions.to_integer_saturated::<24, 8>().term().term();
    let widen = conversions.widen::<8, 8, 24, 8>().term().term();
    let narrow = conversions.convert::<24, 8, 8, 8>().term().term();
    let double = conversions.convert::<53, 11, 24, 8>().term().term();
    vec![
        law(
            "float_from_integer, k integers of 12 to 20 bits to binary32",
            from_integers(from_integer),
            290,
            500,
        ),
        law(
            "float_to_integer_nearest, k numbers of binary32 between 32 and 128",
            binary32(to_integer, 6),
            460,
            820,
        ),
        law(
            "float_to_integer_toward_zero, k numbers of binary32 between 32 and 128",
            binary32(toward_zero, 6),
            450,
            800,
        ),
        law(
            "float_to_integral_nearest, k numbers of binary32 between 32 and 128",
            binary32(to_integral, 6),
            950,
            1_700,
        ),
        law(
            "float_to_integer_saturated, k numbers of binary32 between 32 and 128 to 8 bits",
            saturated(to_integer_saturated),
            630,
            1_120,
        ),
        longer(law(
            "float_widen, k numbers of bfloat16 to binary32",
            between::<8, 8, 24, 8>(widen),
            185,
            330,
        )),
        longer(law(
            "float_convert, k numbers of binary32 to bfloat16",
            between::<24, 8, 8, 8>(narrow),
            210,
            375,
        )),
        longer(law(
            "float_convert, k numbers of binary64 to binary32",
            between::<53, 11, 24, 8>(double),
            400,
            710,
        )),
    ]
}
