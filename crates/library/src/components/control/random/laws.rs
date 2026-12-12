//! How the cost of the generator grows: with the number of draws a number
//! takes, and not at all, in memory, with the number of rounds a strict
//! loop draws for. Every workload starts from the state [`START`], the
//! 10 000th from seed 1, which has as many bits as most states have.

use lambda_reduce::MachineOptions;
use lambda_term::{Index, TermId};

use super::Randoms;
use crate::components::control::memory::{COLLECTING, ROUNDS_PER_SIZE};
use crate::cost::law::{Growth, Input, Pattern, Shape, Unit, Workload};
use crate::encoding::Encoding;
use crate::library::Library;
use crate::number::Natural;
use crate::typed::Church;
use crate::typed::number::Binary;

/// The state every workload starts from.
const START: u64 = 399_268_537;

/// A pattern whose bits do not matter: only the size does.
const SIZE_ONLY: [Pattern; 1] = [Pattern::Ones];

/// The definition `name` of the standard library.
fn defined(library: &Library, name: &str) -> TermId {
    library.lookup(name).unwrap_or_else(|| panic!("{name} is defined"))
}

/// The binary numeral of `value`.
fn binary(library: &mut Library, value: u64) -> TermId {
    Binary::encode(&Natural::from(value), library.store_mut()).term()
}

/// The Church numeral of `count`.
fn church(library: &mut Library, count: u64) -> TermId {
    Church::encode(&count, library.store_mut()).term()
}

/// The laws of the group.
pub(super) fn laws(randoms: &Randoms) -> Vec<Growth> {
    let next = randoms.next().term().term();
    let bits = randoms.bits().term().term();
    vec![
        // A draw: a product of the state and a constant of 16 bits, its
        // reduction, and the force of the state, whose cost varies a little
        // with the bits of the state: 43 400 to 43 900 beta-steps for 16
        // draws (47 600 to 48 200 without closed sharing).
        Growth {
            name: "loop_repeat_strict force_binary (16k) random_next 399268537".into(),
            workload: Workload::new(move |library, input: Input| {
                let repeat = defined(library, "loop_repeat_strict");
                let force = defined(library, "force_binary");
                let rounds = church(library, 16 * input.size);
                let start = binary(library, START);
                library.store_mut().app_many(repeat, [force, rounds, next, start])
            }),
            patterns: SIZE_ONLY.to_vec(),
            sizes: 2..=12,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Bounded { degree: 1, leading: 33_000..=54_000 },
        },
        // A number of 24k bits: k draws, each put above the one before by a
        // shift of 24, and the width read once as a binary numeral: 4 310 to
        // 4 450 beta-steps a draw (4 510 to 4 690 without closed sharing),
        // about 180 a bit.
        Growth {
            name: "random_bits (24k) 399268537".into(),
            workload: Workload::new(move |library, input: Input| {
                let width = church(library, 24 * input.size);
                let start = binary(library, START);
                library.store_mut().app_many(bits, [width, start])
            }),
            patterns: SIZE_ONLY.to_vec(),
            sizes: 1..=8,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Bounded { degree: 1, leading: 3_300..=5_400 },
        },
        // A strict loop that draws a number of 16 bits a round beside the
        // last one: the pair is forced every round, and nothing is kept
        // from one round to the next. 495 or 496 objects (362 to 364
        // without closed sharing) however many rounds.
        Growth {
            name: "loop_repeat_strict (force_pair force_binary force_binary) (64k) \
                   (λp. p (λu x. random_bits 16 x)) (pair 0 399268537)"
                .into(),
            workload: Workload::new(move |library, input: Input| {
                let repeat = defined(library, "loop_repeat_strict");
                let force_pair = defined(library, "force_pair");
                let force = defined(library, "force_binary");
                let pair = defined(library, "pair");
                let rounds = church(library, ROUNDS_PER_SIZE * input.size);
                let sixteen = church(library, 16);
                let (zero, start) = (binary(library, 0), binary(library, START));
                let store = library.store_mut();
                let forced = store.app_many(force_pair, [force, force]);
                // λp. p (λu x. random_bits 16 x)
                let state = store.var(Index::ZERO);
                let drawn = store.app_many(bits, [sixteen, state]);
                let drawn = store.abs(drawn);
                let body = store.abs(drawn);
                let previous = store.var(Index::ZERO);
                let round = store.app(previous, body);
                let round = store.abs(round);
                let start = store.app_many(pair, [zero, start]);
                store.app_many(repeat, [forced, rounds, round, start])
            }),
            patterns: SIZE_ONLY.to_vec(),
            // Up to 384 rounds, which the fuel of the tests can pay for.
            sizes: 2..=6,
            unit: Unit::PeakSurvivors,
            machine: COLLECTING,
            shape: Shape::Bounded { degree: 0, leading: 330..=620 },
        },
    ]
}
