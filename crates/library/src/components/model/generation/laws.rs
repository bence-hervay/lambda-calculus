//! How the cost of generation grows: a step with the shape of a dense
//! model, the steps of the period model, and what is alive at once as the
//! steps go on.

use lambda_reduce::{CollectionPolicy, MachineOptions};
use lambda_term::TermId;

use super::Generation;
use crate::components::model::transformer::dense::{DENSE_BITS, dense_model, dense_token_list};
use crate::components::model::transformer::laws::{DENSE_PATTERNS, pattern_tokens};
use crate::components::model::transformer::{DEMONSTRATION_SCALE, period};
use crate::cost::law::{Growth, Input, Law, Pattern, Shape, Unit, Workload};
use crate::encoding::Encoding;
use crate::library::Library;
use crate::number::Natural;
use crate::typed::number::Binary;
use crate::typed::{Church, List};

/// The patterns of the period model's prompts: 3 3 3 3 and 2 2 2 2, which
/// it continues with the same token, so that every step costs the same.
pub(super) const CONSTANT_PROMPTS: [Pattern; 2] = [Pattern::Ones, Pattern::Alternating];

/// `model_generate_step (model_forward_causal_hard s) weights 0 window` for
/// the dense model of width `n` with weights of [`DENSE_BITS`] bits, on a
/// full window of the tokens 0, 1, …, `n − 1`.
pub(super) fn dense_step(library: &mut Library, input: Input) -> TermId {
    let step = library.lookup("model_generate_step").expect("the model family is loaded");
    let forward = library.lookup("model_forward_causal_hard").expect("the model family is loaded");
    let store = library.store_mut();
    let scale = Church::encode(&DENSE_BITS, store).term();
    let weights = dense_model(store, input.size, DENSE_BITS, input.pattern);
    let pad = Binary::encode(&Natural::from(0_u64), store).term();
    let window = <List<Binary>>::encode(&dense_token_list(input.size), store).term();
    let forward = store.app(forward, scale);
    store.app_many(step, [forward, weights, pad, window])
}

/// `model_generate_hard s period 0 n prompt`: the period model generating
/// as many tokens as the size says from the four tokens the pattern gives.
pub(super) fn period_steps(generation: Generation) -> Workload {
    Workload::new(move |library, input| {
        let store = library.store_mut();
        generation
            .generate_hard::<DEMONSTRATION_SCALE, 4, 4, 12, 4, 4>()
            .apply_to(DEMONSTRATION_SCALE as u64, store)
            .apply_to(period(), store)
            .apply_to(Natural::from(0_u64), store)
            .apply_to(input.size, store)
            .apply_to(pattern_tokens(input.pattern).to_vec(), store)
            .term()
            .term()
    })
}

/// The laws of the group.
pub(super) fn laws(generation: &Generation) -> Vec<Law> {
    let generation = *generation;
    let growth = |name: &'static str, workload, patterns: &[Pattern], sizes, shape| Growth {
        name: name.into(),
        workload,
        patterns: patterns.to_vec(),
        sizes,
        unit: Unit::BetaSteps,
        machine: MachineOptions::DEFAULT,
        shape,
    };
    vec![
        // The keys and the values of every position are computed again,
        // n² products a position; the query, the head's output, the
        // feed-forward layer and the unembedding only at the last, which is
        // all a step reads. The terms in n² weigh about eight times the
        // cube's coefficient, so the law is stated from a width of 10, where
        // they are under half: from 207n³ to 243n³, and to 264n³ on the
        // machine that shares no closed subterm.
        Law::Growth(growth(
            "model_generate_step (model_forward_causal_hard s) (dense weights, width n, 4 bits) 0 tokens",
            Workload::new(dense_step),
            &DENSE_PATTERNS,
            10..=12,
            Shape::Bounded { degree: 3, leading: 165..=300 },
        )),
        // Every step from a full window of one token costs the same: n
        // steps are n times one, with no cache of keys and values to make
        // a later step cheaper. The closed forms give the count a step.
        Law::Growth(growth(
            "model_generate_hard s period 0 n tokens",
            period_steps(generation),
            &CONSTANT_PROMPTS,
            1..=8,
            Shape::Polynomial { degree: 1, leading: 10_000..=18_000 },
        )),
        // The strict loop evaluates every window before the next step reads
        // it, so a step leaves the window behind and nothing else: what is
        // alive at once does not grow with the steps: from 1 669 to 1 911
        // objects, and from 1 679 to 1 803 on the machine that shares no
        // closed subterm.
        Law::Growth(Growth {
            unit: Unit::PeakSurvivors,
            machine: MachineOptions {
                collection: CollectionPolicy::STRESS,
                ..MachineOptions::DEFAULT
            },
            ..growth(
                "model_generate_hard s period 0 n tokens, at its peak",
                period_steps(generation),
                &CONSTANT_PROMPTS,
                1..=16,
                Shape::Bounded { degree: 0, leading: 1_400..=2_400 },
            )
        }),
    ]
}
