//! How the costs of vector operations grow with the length and with the
//! size of the entries.
//!
//! Against the length, the entries are booleans, the bits of an input, and
//! the operations on them cost a fixed number of beta-steps whatever they
//! are given ([`same`], [`before`]), so that what grows is the walk.
//! Against the size of the entries, the length is fixed and the entries
//! are binary numerals of the input's size.

use lambda_reduce::MachineOptions;

use lambda_term::{Index, TermId, TermStore};

use super::Vectors;
use crate::cost::law::{Growth, Input, Pattern, Seed, Shape, Unit, Workload};
use crate::encoding::Encoding;
use crate::library::Library;
use crate::number::{Integer, Natural};
use crate::typed::number::Binary;
use crate::typed::{Boolean, Church, Function2, List, Signed, Typed};

/// Patterns of entries, every one of which costs the same where the
/// operations do.
pub(in crate::components::data) const ANY_ENTRIES: [Pattern; 3] =
    [Pattern::Ones, Pattern::Alternating, Pattern::Random(Seed(1))];

/// Boolean equality, `λx y. x (y true false) (y false true)`: an operation
/// that looks at both its arguments and costs six beta-steps, whatever
/// they are. It stands for an addition and a multiplication where only the
/// walk around them is measured.
pub(in crate::components::data) fn same(
    store: &mut TermStore,
) -> Typed<Function2<Boolean, Boolean, Boolean>> {
    let truth = Boolean::encode(&true, store).term();
    let falsity = Boolean::encode(&false, store).term();
    let x = store.var(Index::new(1));
    let y = store.var(Index::ZERO);
    let mut chosen = |first: TermId, second: TermId| {
        let partial = store.app(y, first);
        store.app(partial, second)
    };
    let when_true = chosen(truth, falsity);
    let when_false = chosen(falsity, truth);
    let partial = store.app(x, when_true);
    let body = store.app(partial, when_false);
    let inner = store.abs(body);
    Typed::assume(store.abs(inner))
}

/// A closed operation of two arguments made three beta-steps dearer each
/// time it is applied: `λx y. (λr. r) (operation x y)`. Measured against
/// the operation itself in one place, it counts how often the operation in
/// that place is applied.
#[cfg(test)]
pub(in crate::components::data) fn dearer(store: &mut TermStore, operation: TermId) -> TermId {
    let x = store.var(Index::new(1));
    let y = store.var(Index::ZERO);
    let partial = store.app(operation, x);
    let applied = store.app(partial, y);
    let variable = store.var(Index::ZERO);
    let identity = store.abs(variable);
    let body = store.app(identity, applied);
    let inner = store.abs(body);
    store.abs(inner)
}

/// Whether one boolean is less than another, `λx y. x false y`: four
/// beta-steps, whatever they are.
pub(in crate::components::data) fn before(
    store: &mut TermStore,
) -> Typed<Function2<Boolean, Boolean, Boolean>> {
    let falsity = Boolean::encode(&false, store).term();
    let x = store.var(Index::new(1));
    let y = store.var(Index::ZERO);
    let partial = store.app(x, falsity);
    let body = store.app(partial, y);
    let inner = store.abs(body);
    Typed::assume(store.abs(inner))
}

/// The bits of an input as a vector of booleans, of the input's length.
pub(in crate::components::data) fn booleans(library: &mut Library, input: Input) -> TermId {
    <List<Boolean>>::encode(&input.bits(), library.store_mut()).term()
}

/// The two numbers of an input of the laws against the size of the
/// entries: the input, and the input with its bits turned round (and its
/// top bit set, so that it has as many).
pub(in crate::components::data) fn two_numbers(input: Input) -> [Natural; 2] {
    let mut turned = input.bits();
    turned.reverse();
    if let Some(top) = turned.last_mut() {
        *top = true;
    }
    [input.natural(), Natural::from_bits(turned)]
}

/// A vector of binary numerals of the input's size: the [two
/// numbers](two_numbers) of the input by turns, `entries` of them.
pub(in crate::components::data) fn numerals(
    library: &mut Library,
    input: Input,
    entries: usize,
) -> TermId {
    let numbers = two_numbers(input);
    let entries: Vec<Natural> = numbers.iter().cycle().take(entries).cloned().collect();
    <List<Binary>>::encode(&entries, library.store_mut()).term()
}

/// A vector of signed integers of the input's size: the [two
/// numbers](two_numbers) of the input by turns, the second negated,
/// `entries` of them.
pub(in crate::components::data) fn integers(
    library: &mut Library,
    input: Input,
    entries: usize,
) -> TermId {
    let entries: Vec<Integer> = signed_pair(input).iter().cycle().take(entries).cloned().collect();
    <List<Signed>>::encode(&entries, library.store_mut()).term()
}

/// The [two numbers](two_numbers) of an input as integers, the second
/// negated.
pub(in crate::components::data) fn signed_pair(input: Input) -> [Integer; 2] {
    let [first, second] = two_numbers(input);
    [Integer::from(first), -Integer::from(second)]
}

/// Negation, `λp. p false true`: three beta-steps, whatever it is given.
pub(in crate::components::data) fn negation(store: &mut TermStore) -> TermId {
    let truth = Boolean::encode(&true, store).term();
    let falsity = Boolean::encode(&false, store).term();
    let p = store.var(Index::ZERO);
    let partial = store.app(p, falsity);
    let body = store.app(partial, truth);
    store.abs(body)
}

/// The laws of the group, a component at a time.
///
/// The lengths are the inputs', so each component's handle is used as
/// a bare term and the length of its type is a placeholder.
pub(super) fn laws(vectors: &Vectors) -> Vec<Growth> {
    [
        dot_with_laws(vectors),
        argmax_with_laws(vectors),
        binary_dot_laws(vectors),
        binary_argmax_laws(vectors),
        integer_dot_laws(vectors),
        integer_argmax_laws(vectors),
        fixed_dot_laws(vectors),
        fixed_positive_part_laws(vectors),
        fixed_add_laws(vectors),
    ]
    .into_iter()
    .flatten()
    .collect()
}

/// The law of `vector_dot_with`.
fn dot_with_laws(vectors: &Vectors) -> Vec<Growth> {
    let dot_with = vectors.dot_with::<Boolean, 0>().term().term();
    vec![
        // Twelve steps of walk an entry, and the two operations.
        Growth {
            name: "vector_dot_with same same true x x".into(),
            workload: Workload::new(move |library, input| {
                let vector = booleans(library, input);
                let store = library.store_mut();
                let same = same(store).term();
                let truth = Boolean::encode(&true, store).term();
                applied(store, dot_with, &[same, same, truth, vector, vector])
            }),
            patterns: ANY_ENTRIES.to_vec(),
            sizes: 2..=24,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Polynomial { degree: 1, leading: 18..=30 },
        },
    ]
}

/// The laws of `vector_argmax_with`.
fn argmax_with_laws(vectors: &Vectors) -> Vec<Growth> {
    let argmax_with = vectors.argmax_with::<Boolean, 0>().term().term();
    vec![
        // All ones: the first entry is the greatest and no position is
        // ever computed.
        Growth {
            name: "vector_argmax_with before x".into(),
            workload: Workload::new(move |library, input| {
                let vector = booleans(library, input);
                let store = library.store_mut();
                let before = before(store).term();
                applied(store, argmax_with, &[before, vector])
            }),
            patterns: vec![Pattern::Ones],
            sizes: 2..=24,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Polynomial { degree: 1, leading: 12..=20 },
        },
        // A power of two: the greatest entry is the last, and every
        // position up to it is computed, with the carries of a binary
        // successor: from 21k to 26k beta-steps from k = 4 on, 28k to 30k
        // on the machine that shares no closed subterm.
        Growth {
            name: "vector_argmax_with before x".into(),
            workload: Workload::new(move |library, input| {
                let vector = booleans(library, input);
                let store = library.store_mut();
                let before = before(store).term();
                applied(store, argmax_with, &[before, vector])
            }),
            patterns: vec![Pattern::Power],
            sizes: 4..=24,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Bounded { degree: 1, leading: 19..=31 },
        },
        // Any other entries cost between the two.
        Growth {
            name: "vector_argmax_with before x".into(),
            workload: Workload::new(move |library, input| {
                let vector = booleans(library, input);
                let store = library.store_mut();
                let before = before(store).term();
                applied(store, argmax_with, &[before, vector])
            }),
            patterns: vec![
                Pattern::Alternating,
                Pattern::Random(Seed(1)),
                Pattern::Random(Seed(2)),
            ],
            sizes: 2..=24,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Between { lowest: Pattern::Ones, highest: Pattern::Power },
        },
    ]
}

/// The law of `binary_vector_dot`.
fn binary_dot_laws(vectors: &Vectors) -> Vec<Growth> {
    let binary_dot = vectors.binary_dot::<0>().term().term();
    vec![
        // Two entries of 2k ones: two multiplications of 2k ones, each a
        // subtraction and an addition (see the laws of binary_multiply), and
        // the sum of their products, all two bits a step, so the size counts
        // pairs of bits. With more entries the carries of the sums of all
        // ones follow no polynomial. The machine that shares no closed
        // subterm takes 160k. The law starts at two pairs, since 3 = 11 is
        // multiplied by an addition alone.
        Growth {
            name: "binary_vector_dot x x (2 entries of 2k bits)".into(),
            workload: Workload::new(move |library, input| {
                let vector = numerals(library, input, 2);
                applied(library.store_mut(), binary_dot, &[vector, vector])
            })
            .in_pairs(),
            patterns: vec![Pattern::Ones],
            sizes: 2..=8,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Polynomial { degree: 1, leading: 114..=190 },
        },
    ]
}

/// The law of `binary_vector_argmax`.
fn binary_argmax_laws(vectors: &Vectors) -> Vec<Growth> {
    let binary_argmax = vectors.binary_argmax::<0>().term().term();
    vec![
        // Three comparisons of k-bit numbers. The machine that shares no
        // closed subterm takes 39k.
        Growth {
            name: "binary_vector_argmax x (4 entries)".into(),
            workload: Workload::new(move |library, input| {
                let vector = numerals(library, input, 4);
                applied(library.store_mut(), binary_argmax, &[vector])
            }),
            patterns: ANY_ENTRIES.to_vec(),
            sizes: 2..=16,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Polynomial { degree: 1, leading: 27..=44 },
        },
    ]
}

/// The law of `integer_vector_dot`.
fn integer_dot_laws(vectors: &Vectors) -> Vec<Growth> {
    let integer_dot = vectors.integer_dot::<0>().term().term();
    vec![
        // The same with signed integers, the second entry negated: two
        // multiplications of magnitudes of 2k bits, each with its sign, and
        // the sum of their products. The signs add a constant; the machine
        // that shares no closed subterm takes 160k.
        Growth {
            name: "integer_vector_dot x x (2 entries of 2k bits)".into(),
            workload: Workload::new(move |library, input| {
                let vector = integers(library, input, 2);
                applied(library.store_mut(), integer_dot, &[vector, vector])
            })
            .in_pairs(),
            patterns: vec![Pattern::Ones],
            sizes: 2..=8,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Polynomial { degree: 1, leading: 114..=190 },
        },
    ]
}

/// The law of `integer_vector_argmax`.
fn integer_argmax_laws(vectors: &Vectors) -> Vec<Growth> {
    let integer_argmax = vectors.integer_argmax::<0>().term().term();
    vec![
        // Three comparisons of integers of both signs, by turns: the sign
        // decides two of them, and only the one between two positive
        // entries compares the k bits of their magnitudes.
        Growth {
            name: "integer_vector_argmax x (4 entries)".into(),
            workload: Workload::new(move |library, input| {
                let vector = integers(library, input, 4);
                applied(library.store_mut(), integer_argmax, &[vector])
            }),
            patterns: ANY_ENTRIES.to_vec(),
            sizes: 2..=16,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Polynomial { degree: 1, leading: 10..=16 },
        },
    ]
}

/// The law of `fixed_vector_dot`.
fn fixed_dot_laws(vectors: &Vectors) -> Vec<Growth> {
    let fixed_dot = vectors.fixed_dot::<0, 0>().term().term();
    vec![
        // At the scale of the 2k bits, the integer dot product above and the
        // rescaling of its sum, a shift of its 4k + 1 bits by 2k places:
        // 10k + 39 more. The sum of all ones rounds down from three bits
        // on, and up at two, which costs a carry; the law starts at two
        // pairs.
        Growth {
            name: "fixed_vector_dot 2k x x (2 entries of 2k bits)".into(),
            workload: Workload::new(move |library, input| {
                let vector = integers(library, input, 2);
                let store = library.store_mut();
                let scale = Church::encode(&input.size, store).term();
                applied(store, fixed_dot, &[scale, vector, vector])
            })
            .in_pairs(),
            patterns: vec![Pattern::Ones],
            sizes: 2..=8,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Polynomial { degree: 1, leading: 122..=202 },
        },
    ]
}

/// The law of `fixed_vector_positive_part`.
fn fixed_positive_part_laws(vectors: &Vectors) -> Vec<Growth> {
    let fixed_positive_part = vectors.fixed_positive_part::<0, 0>().term().term();
    vec![
        // The walk of `map` and the positive part, which looks at the sign
        // alone: fifteen beta-steps an entry, positive or negative.
        Growth {
            name: "fixed_vector_positive_part x".into(),
            workload: Workload::new(move |library, input| {
                let units: Vec<Integer> = input
                    .bits()
                    .into_iter()
                    .map(|bit| Integer::from(if bit { 1 } else { -1 }))
                    .collect();
                let store = library.store_mut();
                let vector = <List<Signed>>::encode(&units, store).term();
                applied(store, fixed_positive_part, &[vector])
            }),
            patterns: ANY_ENTRIES.to_vec(),
            sizes: 2..=24,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Polynomial { degree: 1, leading: 11..=19 },
        },
    ]
}

/// The law of `fixed_vector_add`.
fn fixed_add_laws(vectors: &Vectors) -> Vec<Growth> {
    let fixed_add = vectors.fixed_add::<0, 0>().term().term();
    vec![
        // Two additions of magnitudes of 2k bits of one sign, each linear
        // in k, the pairs of bits: 44k on either machine.
        Growth {
            name: "fixed_vector_add x x (2 entries of 2k bits)".into(),
            workload: Workload::new(move |library, input| {
                let vector = integers(library, input, 2);
                applied(library.store_mut(), fixed_add, &[vector, vector])
            })
            .in_pairs(),
            patterns: ANY_ENTRIES.to_vec(),
            sizes: 1..=12,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Polynomial { degree: 1, leading: 33..=55 },
        },
    ]
}

/// A term applied to arguments, one after the other.
pub(in crate::components::data) fn applied(
    store: &mut TermStore,
    function: TermId,
    arguments: &[TermId],
) -> TermId {
    arguments.iter().fold(function, |term, &argument| store.app(term, argument))
}
