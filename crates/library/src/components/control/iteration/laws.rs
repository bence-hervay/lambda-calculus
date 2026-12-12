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
//! The laws of memory count what survives a collection, on a machine that
//! collects at every chance, and run a loop for `64k` rounds: the machine
//! sees memory only when it collects, at moments that the size decides, and
//! over more rounds those moments matter less.

use lambda_reduce::{CollectionPolicy, MachineOptions};
use lambda_term::{Index, TermId, TermStore};

use super::Loops;
use crate::cost::law::{Growth, Input, Pattern, Shape, Unit, Workload};
use crate::encoding::Encoding;
use crate::library::Library;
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

/// The machine of the laws of memory: it collects whenever the heap has
/// doubled, from the start.
const COLLECTING: MachineOptions =
    MachineOptions { collection: CollectionPolicy::STRESS, ..MachineOptions::DEFAULT };

/// The rounds of a loop in a law of memory, for each unit of the size.
const ROUNDS_PER_SIZE: u64 = 64;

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

/// The laws of the group.
pub(super) fn laws(loops: &Loops) -> Vec<Growth> {
    let while_loop = loops.loop_while::<List<Boolean>>().term().term();
    let while_strict = loops.loop_while_strict::<List<Boolean>>().term().term();
    let bounded = loops.loop_bounded::<List<Boolean>>().term().term();
    let repeat = loops.loop_repeat::<Boolean>().term().term();
    let repeat_strict = loops.loop_repeat_strict::<Boolean>().term().term();
    let each = loops.loop_each::<Boolean, Boolean>().term().term();
    let each_strict = loops.loop_each_strict::<Boolean, Boolean>().term().term();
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
        // A lazy loop leaves the state as a chain of `not`s, a thunk a
        // round, that only the end forces: about one object a round
        // survives. The machine looks when the heap has doubled, so what it
        // sees runs from 52 to 65 objects a size (51 to 64 without closed
        // sharing), and the band covers both.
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
        // A strict loop forces the state every round, and keeps the same 24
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
            shape: Shape::Bounded { degree: 0, leading: 18..=30 },
        },
    ]
}
