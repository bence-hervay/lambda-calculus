//! What the loop costs beside its model, and what it keeps.
//!
//! The laws of beta-steps run the loop for `k` rounds with a model that
//! costs next to nothing, a step that keeps its state and scores the token
//! and a choice that takes the scores for the token, so that what a round
//! costs is what the loop itself costs a token: counting down, asking for
//! the end, putting the token out and going round. The laws of memory are
//! stated as the [family's](super::super::memory) are: `64k` rounds, on a
//! machine that collects at every chance, with a step that makes a new
//! state from the old every round; the tokens are walked by a strict loop
//! as they come, so that what survives is what the loop keeps, and read
//! back whole by the last law, which shows what the output itself keeps.

use lambda_reduce::MachineOptions;
use lambda_term::TermId;

use super::Generations;
use crate::components::control::memory::{COLLECTING, ROUNDS_PER_SIZE};
use crate::cost::law::{Growth, Pattern, Shape, Unit, Workload};
use crate::encoding::Encoding;
use crate::library::Library;
use crate::number::Natural;
use crate::typed::number::Binary;

/// A pattern whose bits do not matter: only the size does.
const SIZE_ONLY: [Pattern; 1] = [Pattern::Ones];

/// The term of `source`, which is written for these laws and parses.
fn parsed(library: &mut Library, source: &str) -> TermId {
    library.parse(source).unwrap_or_else(|error| panic!("{source}: {error}"))
}

/// The binary numeral `value`.
fn numeral(library: &mut Library, value: u64) -> TermId {
    Binary::encode(&Natural::from(value), library.store_mut()).term()
}

/// `generate_tokens` applied to the parts written in `sources` around the
/// count `count`: the force, the step and the choice before it, the end,
/// the state and the token after it.
fn run(
    library: &mut Library,
    tokens: TermId,
    [force, step, choose]: [&str; 3],
    count: u64,
    [end, state, token]: [&str; 3],
) -> TermId {
    let count = numeral(library, count);
    let before = [force, step, choose].map(|source| parsed(library, source));
    let after = [end, state, token].map(|source| parsed(library, source));
    let arguments = before.into_iter().chain([count]).chain(after);
    library.store_mut().app_many(tokens, arguments)
}

/// A law of beta-steps a round, over 2 to 24 rounds. The count goes down
/// by binary predecessors, whose borrows cost more at some counts than at
/// others: what a round costs is in a band, and the counts are no
/// polynomial.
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
        shape: Shape::Bounded { degree: 1, leading },
    }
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

/// The step that keeps its state and scores the token, and the choice
/// that takes the scores for the token.
const STILL: [&str; 3] = ["force_nothing", "λstate token. pair state token", "λscores. scores"];

/// The step that negates its state and scores the token, and the choice
/// that takes the scores for the token, under `force`.
const fn negating(force: &str) -> [&str; 3] {
    [force, "λstate token. pair (not state) token", "λscores. scores"]
}

/// `64k` rounds of the negating step under `force`, from `true` and the
/// token 0, read back whole or, if `walked`, walked by a strict loop that
/// keeps the last token.
fn negations(
    library: &mut Library,
    tokens: TermId,
    force: &str,
    size: u64,
    walked: bool,
) -> TermId {
    let count = ROUNDS_PER_SIZE * size;
    let generated = run(library, tokens, negating(force), count, ["none", "true", "binary_zero"]);
    if !walked {
        return generated;
    }
    let each = parsed(library, "loop_each_strict force_binary");
    let [last, zero] = ["λtoken last. token", "binary_zero"].map(|source| parsed(library, source));
    library.store_mut().app_many(each, [generated, last, zero])
}

/// The laws of the group.
pub(super) fn laws(generations: &Generations) -> Vec<Growth> {
    let tokens = generations.tokens::<Binary, Binary>().term().term();
    vec![
        // About 46 beta-steps a token from 2 tokens on (50 without closed
        // sharing), a few of them the step's and the choice's, and more at
        // the counts whose predecessors borrow far: the band covers 46 to
        // 55 a token on either machine.
        linear(
            "generate_tokens force_nothing (λs t. pair s t) (λp. p) k none 0 0",
            Workload::new(move |library, input| {
                run(library, tokens, STILL, input.size, ["none", "binary_zero", "binary_zero"])
            }),
            35..=68,
        ),
        // An end that is never put out costs about 10 beta-steps a token
        // more, to ask whether the token is the end: 56 to 69 a token on
        // either machine.
        linear(
            "generate_tokens force_nothing (λs t. pair s t) (λp. p) k (some 1) 0 0",
            Workload::new(move |library, input| {
                let end = "some binary_one";
                run(library, tokens, STILL, input.size, [end, "binary_zero", "binary_zero"])
            }),
            42..=83,
        ),
        // The loop holds one state: forced every round, a flag negated
        // every round keeps 92 to 113 objects however long the run (107
        // to 136 without closed sharing), the few more the longer count's
        // bits, while a strict loop walks the tokens as they come.
        memory(
            "loop_each_strict force_binary (generate_tokens force_boolean (λs t. pair (not s) t) \
             (λp. p) (64k) none true 0) (λt l. t) 0",
            Workload::new(move |library, input| {
                negations(library, tokens, "force_boolean", input.size, true)
            }),
            Shape::Bounded { degree: 0, leading: 69..=137 },
        ),
        // Unforced, the flag is a chain of negations that only the end
        // would read: about 3 objects a round survive, 192 to 239 a size
        // on either machine.
        memory(
            "loop_each_strict force_binary (generate_tokens force_nothing (λs t. pair (not s) t) \
             (λp. p) (64k) none true 0) (λt l. t) 0",
            Workload::new(move |library, input| {
                negations(library, tokens, "force_nothing", input.size, true)
            }),
            Shape::Bounded { degree: 1, leading: 144..=287 },
        ),
        // Read back whole, the tokens are a list as deep as it is long,
        // and reading it back holds a few objects a token until the end:
        // 251 to 284 a size on either machine, the size of the output and
        // not of the states.
        memory(
            "generate_tokens force_boolean (λs t. pair (not s) t) (λp. p) (64k) none true 0",
            Workload::new(move |library, input| {
                negations(library, tokens, "force_boolean", input.size, false)
            }),
            Shape::Bounded { degree: 1, leading: 188..=375 },
        ),
    ]
}
