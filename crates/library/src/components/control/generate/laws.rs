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
//!
//! The loop with a rolling window is held to two laws of beta-steps with
//! a model as cheap, whose step logs its token and reads nothing of the
//! log, so that the log is made no further than the loop makes it, its
//! first entry at every token: `k` tokens in a window too wide to roll,
//! what the loop costs a token; and a window of `k + 1` positions that
//! keeps `k` tokens, filled by a prompt of `k + 2` tokens, so that one
//! roll feeds `k` again, what a roll costs beside the steps it makes. A
//! step that reads the log pays for its length, as the log is added to at
//! its end. The same model in a window that rolls at every other token
//! holds the loop to a law of memory: as many objects survive however
//! long the run, the log the step never reads included. The loop that shows its tokens is held to the
//! first with a show that keeps what is shown, which costs next to
//! nothing: what showing costs the loop a token beside the show itself.

use lambda_reduce::MachineOptions;
use lambda_term::TermId;

use super::Generations;
use crate::components::control::memory::{COLLECTING, ROUNDS_PER_SIZE};
use crate::components::text::token::TokenId;
use crate::cost::law::{Growth, Pattern, Shape, Unit, Workload};
use crate::encoding::Encoding;
use crate::library::Library;
use crate::number::Natural;
use crate::typed::number::Binary;
use crate::typed::{List, Token};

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
    if walked { walk(library, generated) } else { generated }
}

/// The tokens of `generated` walked by a strict loop as they come, which
/// keeps the last.
fn walk(library: &mut Library, generated: TermId) -> TermId {
    let each = parsed(library, "loop_each_strict force_binary");
    let [last, zero] = ["λtoken last. token", "binary_zero"].map(|source| parsed(library, source));
    library.store_mut().app_many(each, [generated, last, zero])
}

/// The model of the window's laws, whose step reads nothing of the log:
/// the entry and the scores are the token, which the choice takes.
const LOGGING: [&str; 3] = ["force_nothing", "λlog token. pair token token", "λscores. scores"];

/// `generate_window` with the step that logs its token, for `count`
/// tokens or until 0 is chosen, in a window of `width` that keeps `keep`,
/// after `prompt` tokens 0; or another loop of the window, the parts
/// written in `shows` after the choice.
fn window_run(
    library: &mut Library,
    window: TermId,
    shows: &[&str],
    count: u64,
    (width, keep): (u64, u64),
    prompt: u64,
) -> TermId {
    let mut before: Vec<TermId> = LOGGING.map(|source| parsed(library, source)).into();
    before.extend(shows.iter().map(|source| parsed(library, source)));
    let count = numeral(library, count);
    let end = parsed(library, "none");
    let [width, keep] = [width, keep].map(|value| numeral(library, value));
    let pair = parsed(library, "pair");
    let size = library.store_mut().app_many(pair, [width, keep]);
    let prompt = usize::try_from(prompt).expect("a prompt of a law is short");
    let prompt = List::<Token>::encode(&vec![TokenId::new(0); prompt], library.store_mut()).term();
    let arguments = before.into_iter().chain([count, end, size, prompt]);
    library.store_mut().app_many(window, arguments)
}

/// The show of the laws, which keeps what is shown as it is, and what is
/// shown at first.
const SHOWN: [&str; 2] = ["pair (λshown token. shown) force_nothing", "nil"];

/// The laws of the group.
pub(super) fn laws(generations: &Generations) -> Vec<Growth> {
    let tokens = generations.tokens::<Binary, Binary>().term().term();
    let window = generations.window::<Binary, Binary>().term().term();
    let shown = generations.window_shown::<Binary, Binary, Binary>().term().term();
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
        // In a window that never rolls, the loop costs about three times
        // what generate_tokens does a token: it asks where the token goes
        // as well, counts the room left down as it counts the tokens, and
        // makes the log's first entry, which the step does not read. The
        // band covers 132 to 146 a token on either machine.
        linear(
            "generate_window force_nothing (λl t. pair t t) (λp. p) k none (pair 1000 0) [0]",
            Workload::new(move |library, input| {
                window_run(library, window, &[], input.size, (1_000, 0), 1)
            }),
            100..=195,
        ),
        // A prompt of k + 2 tokens in k + 1 positions that keep k: every
        // token but the last fed once, and the last after a roll that
        // feeds k again, takes the last k from the window, turns them
        // round and counts the room it leaves. Its slope is that of 2k
        // steps, a log made at each, and a roll, a band from k = 16, where
        // the setup no longer shows: 145 to 172 a token on either
        // machine.
        Growth {
            name: "generate_window force_nothing (λl t. pair t t) (λp. p) 1 none \
                   (pair (k + 1) k) [0 × (k + 2)]"
                .into(),
            workload: Workload::new(move |library, input| {
                let size = (input.size + 1, input.size);
                window_run(library, window, &[], 1, size, input.size + 2)
            }),
            patterns: SIZE_ONLY.to_vec(),
            sizes: 16..=48,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Bounded { degree: 1, leading: 100..=215 },
        },
        // In a window of two positions that keeps none, which rolls at
        // every other token, the loop lets go of the log at every roll,
        // though the step never reads it: walked by a strict loop as they
        // come, its tokens leave 164 to 194 objects alive however long the
        // run, on either machine, the few more the longer count's bits.
        memory(
            "loop_each_strict force_binary (generate_window force_nothing (λl t. pair t t) \
             (λp. p) (64k) none (pair 2 0) [0]) (λt l. t) 0",
            Workload::new(move |library, input| {
                let count = ROUNDS_PER_SIZE * input.size;
                let generated = window_run(library, window, &[], count, (2, 0), 1);
                walk(library, generated)
            }),
            Shape::Bounded { degree: 0, leading: 110..=255 },
        ),
        // Showing every token on a sink, with a show that keeps what is
        // shown and costs 2 beta-steps and a force that forces nothing,
        // costs the loop about a fifth more a token than generate_window
        // and a few steps once: beside the show and the force, the loop
        // takes its state apart and makes it again with the token's cell,
        // forces the cell, and turns the tokens round at the end, the same
        // at every token whatever the sink (a test of the group pins that
        // it is the same).
        linear(
            "generate_window_shown force_nothing (λl t. pair t t) (λp. p) (pair (λs t. s) \
             force_nothing) nil k none (pair 1000 0) [0]",
            Workload::new(move |library, input| {
                window_run(library, shown, &SHOWN, input.size, (1_000, 0), 1)
            }),
            110..=235,
        ),
    ]
}

#[cfg(test)]
mod tests {
    use lambda_reduce::MachineOptions;

    use super::{SIZE_ONLY, window_run};
    use crate::StandardLibrary;
    use crate::components::control::memory::{COLLECTING, ROUNDS_PER_SIZE};
    use crate::cost::law::{Growth, Shape, Unit, Workload};
    use crate::testing::FUEL;
    use crate::typed::number::Binary;

    /// The beta-steps of the law whose name begins with `name`, on
    /// `machine`, at every size.
    fn counted(laws: &[Growth], name: &str, machine: MachineOptions) -> Vec<u64> {
        let StandardLibrary { mut library, .. } = StandardLibrary::new();
        let law = laws.iter().find(|law| law.name.starts_with(name)).expect("a law of that name");
        let law = Growth { machine, ..law.clone() };
        let series = law.measure(&mut library, FUEL).expect("measured");
        series[0].counts(Unit::BetaSteps)
    }

    #[test]
    fn showing_costs_the_loop_the_same_few_beta_steps_at_every_token() {
        // The loop that shows its tokens, its show keeping what is shown,
        // against the loop that does not: whatever the count's bits make
        // a token cost, showing adds the same to every token, the show's
        // own two beta-steps among them, and no more than a third of what
        // the cheapest token costs the loop.
        let StandardLibrary { components, .. } = StandardLibrary::new();
        let laws = super::laws(&components.control.generate);
        let unshared = MachineOptions { share_closed_subterms: false, ..MachineOptions::DEFAULT };
        for machine in [MachineOptions::DEFAULT, unshared] {
            let shown = counted(&laws, "generate_window_shown", machine);
            let unshown = counted(&laws, "generate_window force_nothing", machine);
            let added: Vec<u64> = shown.iter().zip(&unshown).map(|(a, b)| a - b).collect();
            let a_token: Vec<u64> = added.windows(2).map(|pair| pair[1] - pair[0]).collect();
            let cheapest = unshown.windows(2).map(|pair| pair[1] - pair[0]).min().expect("sizes");
            assert!(a_token.iter().all(|&steps| steps == a_token[0]), "{machine:?}: {added:?}");
            assert!((2..=cheapest / 3).contains(&a_token[0]), "{a_token:?} of {cheapest}");
        }
    }

    /// The most objects that survive a collection on a machine that
    /// collects at every chance, while the loop shows `64k` tokens with
    /// `showing` from `true`, in a window that rolls every other token, so
    /// that the log keeps nothing: at sizes 2 to 6.
    fn survivors(showing: &'static str) -> Vec<u64> {
        let StandardLibrary { mut library, components } = StandardLibrary::new();
        let shown = components.control.generate.window_shown::<Binary, Binary, Binary>();
        let shown = shown.term().term();
        let law = Growth {
            name: showing.into(),
            workload: Workload::new(move |library, input| {
                let count = ROUNDS_PER_SIZE * input.size;
                window_run(library, shown, &[showing, "true"], count, (2, 0), 1)
            }),
            patterns: SIZE_ONLY.to_vec(),
            sizes: 2..=6,
            unit: Unit::PeakSurvivors,
            machine: COLLECTING,
            shape: Shape::Bounded { degree: 1, leading: 0..=u64::MAX },
        };
        let series = law.measure(&mut library, FUEL).expect("measured");
        series[0].counts(Unit::PeakSurvivors)
    }

    #[test]
    fn a_loop_holds_what_it_shows_as_a_value_on_the_machine() {
        // A flag negated at every token: forced by the loop, it is a value
        // between tokens, on the machine that evaluates by need; not
        // forced, it is a chain of negations still to be made, which keeps
        // at least two objects a token more. What else survives, the same
        // for both, is the loop's own and moves with the collections.
        let forced = survivors("pair (λshown token. not shown) force_boolean");
        let unforced = survivors("pair (λshown token. not shown) force_nothing");
        for (size, (&forced, &unforced)) in (2_u64..).zip(forced.iter().zip(&unforced)) {
            let tokens = ROUNDS_PER_SIZE * size;
            assert!(
                unforced >= forced + 2 * tokens,
                "at {size}: {forced} survive forced, {unforced} not"
            );
        }
    }
}
