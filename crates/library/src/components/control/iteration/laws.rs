//! How the cost of a loop grows with the number of its rounds.
//!
//! Each law runs a loop for `k` rounds, the size of the input, with a
//! condition and a body whose own cost is a few beta-steps a round, so that
//! the slope of the law is the cost of a round: the condition, the body
//! and the force, whose costs the comments give, and the loop's own, which
//! the tests of the group hold to its exact number. The bits of the input do
//! not matter to a loop, only their number: the lists the loops walk are
//! lists of the bits, and a count is the size itself.
//!
//! The laws of memory are stated as the [family's](super::super::memory)
//! are: `64k` rounds, on a machine that collects at every chance.

use lambda_reduce::MachineOptions;
use lambda_term::{Index, TermId, TermStore};

use super::Loops;
use crate::components::control::memory::{COLLECTING, ROUNDS_PER_SIZE};
use crate::cost::law::{Growth, Input, Law, Pattern, Shape, SharingPair, Unit, Workload};
use crate::encoding::Encoding;
use crate::library::Library;
use crate::number::Natural;
use crate::typed::number::Binary;
use crate::typed::{Boolean, Church, List};

/// A pattern whose bits do not matter: only the size does.
pub(super) const SIZE_ONLY: [Pattern; 1] = [Pattern::Ones];

/// Terms the workloads are built from, written out: each is the term of
/// the library component of the same meaning, or as cheap as one can be.
pub(super) struct Parts {
    /// `λl. l false (λh t. true)`: whether a list has a first cell.
    pub(super) nonempty: TermId,
    /// `λl. l l (λh t. t)`: a list without its first cell.
    pub(super) rest: TermId,
    /// `λp. p false true`, as `not`.
    pub(super) not: TermId,
    /// `λh s. s`: the body that keeps the state.
    pub(super) keep: TermId,
    /// `λv n. n`, as `force_nothing`.
    pub(super) force_nothing: TermId,
    /// `λv n. v n n`, as `force_boolean`.
    pub(super) force_boolean: TermId,
    /// `false`.
    pub(super) falsity: TermId,
    /// `true`.
    pub(super) truth: TermId,
}

impl Parts {
    /// The parts, in `store`.
    pub(super) fn new(store: &mut TermStore) -> Self {
        let truth = Boolean::encode(&true, store).term();
        let falsity = Boolean::encode(&false, store).term();
        let [zero, one] = [Index::ZERO, Index::new(1)].map(|index| store.var(index));
        let under_two = |store: &mut TermStore, body| {
            let inner = store.abs(body);
            store.abs(inner)
        };
        let constant_true = under_two(store, truth);
        let nonempty = {
            let applied = store.app(zero, falsity);
            let applied = store.app(applied, constant_true);
            store.abs(applied)
        };
        let rest = {
            let second = under_two(store, zero);
            let applied = store.app(zero, zero);
            let applied = store.app(applied, second);
            store.abs(applied)
        };
        let not = {
            let applied = store.app(zero, falsity);
            let applied = store.app(applied, truth);
            store.abs(applied)
        };
        let keep = under_two(store, zero);
        let force_boolean = {
            let applied = store.app(one, zero);
            let applied = store.app(applied, zero);
            under_two(store, applied)
        };
        Self { nonempty, rest, not, keep, force_nothing: keep, force_boolean, falsity, truth }
    }
}

/// The list of booleans of an input: as long as the input is large.
fn list(library: &mut Library, input: Input) -> TermId {
    <List<Boolean>>::encode(&input.bits(), library.store_mut()).term()
}

/// The Church numeral `count`.
fn church(library: &mut Library, count: u64) -> TermId {
    Church::encode(&count, library.store_mut()).term()
}

/// A law of degree one over sizes 2 to 24.
fn linear(
    name: &'static str,
    workload: Workload,
    leading: std::ops::RangeInclusive<u64>,
) -> Growth {
    Growth {
        name: name.into(),
        workload,
        patterns: SIZE_ONLY.to_vec(),
        sizes: 2..=24,
        unit: Unit::BetaSteps,
        machine: MachineOptions::DEFAULT,
        shape: Shape::Polynomial { degree: 1, leading },
    }
}

/// The laws of the group: how its costs grow, and the rule its loops are
/// written by.
pub(super) fn laws(loops: &Loops) -> Vec<Law> {
    let mut laws: Vec<Law> = growth(loops).into_iter().map(Law::from).collect();
    laws.push(Law::Sharing(applied_to_itself(loops)));
    laws
}

/// The rule every loop of the group follows: it goes round by applying
/// itself to itself, never by unfolding `fix`. Curry's `fix` is unfolded
/// afresh every round, and the unfolding is a thunk of its own: 26 thunks
/// more over 24 rounds, 78 against 52, and 3 beta-steps more a round as
/// well. The day the machine ties the knot of a fix once, the two forms
/// meet.
pub(super) fn applied_to_itself(loops: &Loops) -> SharingPair {
    const UNFOLDED: &str = "fix (λself condition body state. condition state (self condition body (body state)) state)";
    let applied = loops.loop_while::<List<Boolean>>().term().term();
    let around = |loop_term: Option<TermId>| {
        Workload::new(move |library: &mut Library, input: Input| {
            let loop_term = loop_term.unwrap_or_else(|| {
                library.parse(UNFOLDED).expect("fix and the booleans are defined")
            });
            let parts = Parts::new(library.store_mut());
            let store = library.store_mut();
            let list = <List<Boolean>>::encode(&input.bits(), store).term();
            store.app_many(loop_term, [parts.nonempty, parts.rest, list])
        })
    };
    SharingPair {
        rule: "a loop applies itself to itself instead of unfolding fix".into(),
        unshared: around(None),
        shared: around(Some(applied)),
        input: Input { size: 24, pattern: SIZE_ONLY[0] },
        unit: Unit::Thunks,
        machine: MachineOptions::DEFAULT,
        at_least_percent: 130,
    }
}

/// The laws of growth of the group: the beta-steps of each loop with its
/// strict form, then their memory.
fn growth(loops: &Loops) -> Vec<Growth> {
    [
        while_step_laws(loops),
        bounded_step_laws(loops),
        repeat_step_laws(loops),
        each_step_laws(loops),
        repeat_memory_laws(loops),
        while_memory_laws(loops),
        range_memory_laws(loops),
        each_memory_laws(loops),
    ]
    .into_iter()
    .flatten()
    .collect()
}

/// The laws of the beta-steps of `loop_while` and `loop_while_strict`.
fn while_step_laws(loops: &Loops) -> Vec<Growth> {
    let while_loop = loops.loop_while::<List<Boolean>>().term().term();
    let while_strict = loops.loop_while_strict::<List<Boolean>>().term().term();
    vec![
        // Twelve beta-steps of condition, choice and body a round, and two
        // for the loop.
        linear(
            "loop_while (λl. l false (λh t. true)) (λl. l l (λh t. t)) x",
            Workload::new(move |library, input| {
                let parts = Parts::new(library.store_mut());
                let list = list(library, input);
                library.store_mut().app_many(while_loop, [parts.nonempty, parts.rest, list])
            }),
            11..=17,
        ),
        // The same, and the force that does nothing: two beta-steps.
        linear(
            "loop_while_strict force_nothing (λl. l false (λh t. true)) (λl. l l (λh t. t)) x",
            Workload::new(move |library, input| {
                let parts = Parts::new(library.store_mut());
                let list = list(library, input);
                library
                    .store_mut()
                    .app_many(while_strict, [parts.force_nothing, parts.nonempty, parts.rest, list])
            }),
            12..=20,
        ),
    ]
}

/// The law of the beta-steps of `loop_bounded`.
fn bounded_step_laws(loops: &Loops) -> Vec<Growth> {
    let bounded = loops.loop_bounded::<List<Boolean>>().term().term();
    vec![
        // As loop_while, the bound never reached: the rest of the numeral
        // is never evaluated.
        linear(
            "loop_bounded (2k) (λl. l false (λh t. true)) (λl. l l (λh t. t)) x",
            Workload::new(move |library, input| {
                let parts = Parts::new(library.store_mut());
                let list = list(library, input);
                let bound = church(library, 2 * input.size);
                library.store_mut().app_many(bounded, [bound, parts.nonempty, parts.rest, list])
            }),
            11..=17,
        ),
    ]
}

/// The laws of the beta-steps of `loop_repeat` and `loop_repeat_strict`.
fn repeat_step_laws(loops: &Loops) -> Vec<Growth> {
    let repeat = loops.loop_repeat::<Boolean>().term().term();
    let repeat_strict = loops.loop_repeat_strict::<Boolean>().term().term();
    vec![
        // Three beta-steps of `not` a round, and none for the loop.
        linear(
            "loop_repeat k not true",
            Workload::new(move |library, input| {
                let parts = Parts::new(library.store_mut());
                let count = church(library, input.size);
                library.store_mut().app_many(repeat, [count, parts.not, parts.truth])
            }),
            2..=4,
        ),
        // Three beta-steps of `not`, four of the force, and two for the
        // loop.
        linear(
            "loop_repeat_strict force_boolean k not true",
            Workload::new(move |library, input| {
                let parts = Parts::new(library.store_mut());
                let count = church(library, input.size);
                library
                    .store_mut()
                    .app_many(repeat_strict, [parts.force_boolean, count, parts.not, parts.truth])
            }),
            7..=11,
        ),
    ]
}

/// The laws of the beta-steps of `loop_each` and `loop_each_strict`.
fn each_step_laws(loops: &Loops) -> Vec<Growth> {
    let each = loops.loop_each::<Boolean, Boolean>().term().term();
    let each_strict = loops.loop_each_strict::<Boolean, Boolean>().term().term();
    vec![
        // Two beta-steps of body an element, four to take the list apart,
        // and three for the loop.
        linear(
            "loop_each x (λh s. s) false",
            Workload::new(move |library, input| {
                let parts = Parts::new(library.store_mut());
                let list = list(library, input);
                library.store_mut().app_many(each, [list, parts.keep, parts.falsity])
            }),
            7..=11,
        ),
        // The same, and four beta-steps of the force.
        linear(
            "loop_each_strict force_boolean x (λh s. s) false",
            Workload::new(move |library, input| {
                let parts = Parts::new(library.store_mut());
                let list = list(library, input);
                library
                    .store_mut()
                    .app_many(each_strict, [parts.force_boolean, list, parts.keep, parts.falsity])
            }),
            10..=16,
        ),
    ]
}

/// The laws of the memory of `loop_repeat` and `loop_repeat_strict`.
fn repeat_memory_laws(loops: &Loops) -> Vec<Growth> {
    let repeat = loops.loop_repeat::<Boolean>().term().term();
    let repeat_strict = loops.loop_repeat_strict::<Boolean>().term().term();
    vec![
        // A lazy loop leaves the state as a chain of `not`s, a thunk a
        // round, that only the end forces: about one object a round
        // survives. The machine looks when the heap has doubled, so what it
        // sees per size varies by a fifth, alike without closed sharing,
        // and the band covers both.
        Growth {
            name: "loop_repeat (64k) not true".into(),
            workload: Workload::new(move |library, input| {
                let parts = Parts::new(library.store_mut());
                let count = church(library, ROUNDS_PER_SIZE * input.size);
                library.store_mut().app_many(repeat, [count, parts.not, parts.truth])
            }),
            patterns: SIZE_ONLY.to_vec(),
            sizes: 2..=16,
            unit: Unit::PeakSurvivors,
            machine: COLLECTING,
            shape: Shape::Bounded { degree: 1, leading: 45..=72 },
        },
        // A strict loop forces the state every round, and keeps the same
        // objects however many rounds it runs.
        Growth {
            name: "loop_repeat_strict force_boolean (64k) not true".into(),
            workload: Workload::new(move |library, input| {
                let parts = Parts::new(library.store_mut());
                let count = church(library, ROUNDS_PER_SIZE * input.size);
                library
                    .store_mut()
                    .app_many(repeat_strict, [parts.force_boolean, count, parts.not, parts.truth])
            }),
            patterns: SIZE_ONLY.to_vec(),
            sizes: 2..=16,
            unit: Unit::PeakSurvivors,
            machine: COLLECTING,
            shape: Shape::Bounded { degree: 0, leading: 14..=24 },
        },
    ]
}

/// The laws of the memory of `loop_while` and `loop_while_strict`.
fn while_memory_laws(loops: &Loops) -> Vec<Growth> {
    let while_loop = loops.loop_while::<List<Boolean>>().term().term();
    let while_strict = loops.loop_while_strict::<List<Boolean>>().term().term();
    vec![
        // A loop whose condition reads a countdown every round and whose
        // state also holds a flag that only the end reads: lazily, the flag
        // is a chain of negations, each holding the pair it was made from,
        // several objects a round; the same on either machine.
        memory(
            "loop_while (count 64k down) beside a flag negated every round",
            Workload::new(move |library, input| {
                let (condition, step, start) = counting(library, input);
                library.store_mut().app_many(while_loop, [condition, step, start])
            }),
            Shape::Bounded { degree: 1, leading: 450..=720 },
        ),
        // Forcing the pair, the countdown and the flag every round keeps
        // the same objects however long it runs, somewhat fewer without
        // closed sharing.
        memory(
            "loop_while_strict (force_pair force_binary force_boolean) (count 64k down) beside a flag",
            Workload::new(move |library, input| {
                let (condition, step, start) = counting(library, input);
                let force =
                    library.parse("force_pair force_binary force_boolean").expect("defined");
                library.store_mut().app_many(while_strict, [force, condition, step, start])
            }),
            Shape::Bounded { degree: 0, leading: 55..=125 },
        ),
    ]
}

/// The laws of the memory of `loop_range` and `loop_range_strict`.
fn range_memory_laws(loops: &Loops) -> Vec<Growth> {
    let range = loops.loop_range::<Binary>().term().term();
    let range_strict = loops.loop_range_strict::<Binary>().term().term();
    vec![
        // The sum of the indices, which only the end reads: a chain of
        // additions, about ten objects a round.
        memory(
            "loop_range (64k) binary_add 0",
            Workload::new(move |library, input| {
                let [bound, add, zero] = summing(library, input);
                library.store_mut().app_many(range, [bound, add, zero])
            }),
            Shape::Bounded { degree: 1, leading: 460..=900 },
        ),
        // Forced every round, the sum keeps what its bits and the walk over
        // the bits of the bound take: it grows with the number of bits,
        // from 148 objects at 128 rounds to 224 at 1024, so the law starts
        // at 384 rounds, where it is 189 (176 without closed sharing).
        Growth {
            sizes: 6..=16,
            ..memory(
                "loop_range_strict force_binary (64k) binary_add 0",
                Workload::new(move |library, input| {
                    let [bound, add, zero] = summing(library, input);
                    let force = library.lookup("force_binary").expect("defined");
                    library.store_mut().app_many(range_strict, [force, bound, add, zero])
                }),
                Shape::Bounded { degree: 0, leading: 150..=280 },
            )
        },
    ]
}

/// The laws of the memory of `loop_each` and `loop_each_strict`.
fn each_memory_laws(loops: &Loops) -> Vec<Growth> {
    let each_binary = loops.loop_each::<Binary, Binary>().term().term();
    let each_binary_strict = loops.loop_each_strict::<Binary, Binary>().term().term();
    vec![
        // The sum of a list of ones, which only the end reads.
        memory(
            "loop_each (64k ones, made as they are walked) binary_add 0",
            Workload::new(move |library, input| {
                let [list, add, zero] = ones(library, input);
                library.store_mut().app_many(each_binary, [list, add, zero])
            }),
            Shape::Bounded { degree: 1, leading: 320..=570 },
        ),
        // Forced every element: 66 to 78 objects (51 to 57 without closed
        // sharing), and the list made as it is walked keeps nothing behind.
        memory(
            "loop_each_strict force_binary (64k ones, made as they are walked) binary_add 0",
            Workload::new(move |library, input| {
                let [list, add, zero] = ones(library, input);
                let force = library.lookup("force_binary").expect("defined");
                library.store_mut().app_many(each_binary_strict, [force, list, add, zero])
            }),
            Shape::Bounded { degree: 0, leading: 45..=95 },
        ),
    ]
}

/// A law of memory, as the family states them.
fn memory(name: &'static str, workload: Workload, shape: Shape) -> Growth {
    Growth {
        name: name.into(),
        workload,
        patterns: SIZE_ONLY.to_vec(),
        sizes: 2..=16,
        unit: Unit::PeakSurvivors,
        machine: COLLECTING,
        shape,
    }
}

/// A binary numeral, in the library's store.
fn numeral(library: &mut Library, value: u64) -> TermId {
    Binary::encode(&Natural::from(value), library.store_mut()).term()
}

/// The condition, the step and the start of a loop that counts `64k` down
/// to zero, which the condition reads every round, beside a flag that is
/// negated every round and only the end reads.
fn counting(library: &mut Library, input: Input) -> (TermId, TermId, TermId) {
    let condition = library.parse("λp. not (binary_is_zero (first p))").expect("defined");
    let step =
        library.parse("λp. pair (binary_predecessor (first p)) (not (second p))").expect("defined");
    let pair = library.lookup("pair").expect("defined");
    let count = numeral(library, ROUNDS_PER_SIZE * input.size);
    let truth = library.lookup("true").expect("defined");
    let start = library.store_mut().app_many(pair, [count, truth]);
    (condition, step, start)
}

/// The bound, the body and the start of the sum of the indices below `64k`.
fn summing(library: &mut Library, input: Input) -> [TermId; 3] {
    let bound = numeral(library, ROUNDS_PER_SIZE * input.size);
    let add = library.lookup("binary_add").expect("defined");
    [bound, add, numeral(library, 0)]
}

/// The list of `64k` ones, made by `loop_repeat` as the loop walks it, and
/// the body and the start of its sum. Made so, the input stays small;
/// written out in the term, the list would keep no more memory, since the
/// machine keeps no cell that the loop has passed.
fn ones(library: &mut Library, input: Input) -> [TermId; 3] {
    let prepend = library.parse("cons binary_one").expect("defined");
    let repeat = library.lookup("loop_repeat").expect("defined");
    let nil = library.lookup("nil").expect("defined");
    let count = church(library, ROUNDS_PER_SIZE * input.size);
    let list = library.store_mut().app_many(repeat, [count, prepend, nil]);
    let add = library.lookup("binary_add").expect("defined");
    [list, add, numeral(library, 0)]
}
