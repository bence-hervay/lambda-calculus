//! How the cost of a forward pass grows: with the shape of a model whose
//! weights are dense, with the bits of those weights, and with the number
//! of blocks of the demonstrations.

use lambda_reduce::{CollectionPolicy, MachineOptions};
use lambda_term::TermId;

use super::Transformers;
use super::demonstration::{DEMONSTRATION_SCALE, Demonstration};
use super::dense::{DENSE_BITS, dense_model, dense_token_list};
use super::native::SelectionRule;
use super::weights::Weights;
use crate::cost::law::{Growth, Input, Law, Pattern, Seed, Shape, Unit, Workload};
use crate::encoding::Encoding;
use crate::library::Library;
use crate::number::Natural;
use crate::typed::number::Binary;
use crate::typed::{Church, List};

/// The width of the models whose bits grow.
pub(super) const DENSE_WIDTH: u64 = 4;

/// `model_forward_hard s weights tokens` for a dense model of width
/// `width` with weights of `bits` bits, on the tokens 0, 1, …, `width − 1`.
pub(super) fn dense_forward(
    library: &mut Library,
    width: u64,
    bits: u64,
    pattern: Pattern,
) -> TermId {
    let forward = library.lookup("model_forward_hard").expect("the model family is loaded");
    let store = library.store_mut();
    let scale = Church::encode(&bits, store).term();
    let weights = dense_model(store, width, bits, pattern);
    let tokens = <List<Binary>>::encode(&dense_token_list(width), store).term();
    let applied = store.app(forward, scale);
    let applied = store.app(applied, weights);
    store.app(applied, tokens)
}

/// The workload of a law in the width, at [`DENSE_BITS`].
pub(super) fn by_width(library: &mut Library, input: Input) -> TermId {
    dense_forward(library, input.size, DENSE_BITS, input.pattern)
}

/// The workload of a law in the bits, at [`DENSE_WIDTH`].
pub(super) fn by_bits(library: &mut Library, input: Input) -> TermId {
    dense_forward(library, DENSE_WIDTH, input.size, input.pattern)
}

/// The tokens a stacked demonstration is run on: the eight bits the
/// pattern gives a number of eight bits, two to a token, the least
/// significant first. `ones` gives 3 3 3 3, `power` 0 0 0 2 and
/// `alternating` 2 2 2 2.
pub(in crate::components::model) fn pattern_tokens(pattern: Pattern) -> [Natural; 4] {
    let bits = pattern.bits(8);
    std::array::from_fn(|position| {
        Natural::from(u64::from(bits[2 * position]) + 2 * u64::from(bits[2 * position + 1]))
    })
}

/// The patterns of the stacked demonstrations: three different sequences
/// of tokens.
const TOKEN_PATTERNS: [Pattern; 3] = [Pattern::Ones, Pattern::Power, Pattern::Alternating];

/// The patterns of the dense models: two draws of random weights.
pub(in crate::components::model) const DENSE_PATTERNS: [Pattern; 2] =
    [Pattern::Random(Seed(1)), Pattern::Random(Seed(2))];

/// `model_forward_hard` on the demonstration with its block stacked as
/// many times as the size says, on the tokens the pattern gives.
fn stacked(transformers: Transformers, demonstration: Demonstration) -> Workload {
    Workload::new(move |library, input| {
        let base = demonstration.weights();
        let copies = usize::try_from(input.size).unwrap_or(usize::MAX);
        let weights = Weights { blocks: vec![base.blocks[0].clone(); copies], ..base };
        let store = library.store_mut();
        transformers
            .forward::<DEMONSTRATION_SCALE, 4, 4, 12, 4, 4>(SelectionRule::Hard)
            .apply_to(DEMONSTRATION_SCALE as u64, store)
            .apply_to(weights, store)
            .apply_to(pattern_tokens(input.pattern), store)
            .term()
            .term()
    })
}

/// The laws of the group: how a forward pass grows with the shape and the
/// bits of a dense model, in work and at its peak, and with the blocks of
/// the demonstrations.
pub(super) fn laws(transformers: &Transformers) -> Vec<Law> {
    let transformers = *transformers;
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
        // Every matrix of the block is n × n and is applied to n positions:
        // n³ products of a weight and an entry, each with its sum, in each
        // of the seven matrix products (queries, keys, values, the head's
        // output, the two of the feed-forward layer and the unembedding)
        // and in the scores. The law is stated from a width of 8, where a
        // matrix has rows enough to add up its rows in accumulators from a
        // vector prepared once (integer/accumulator), and narrower ones
        // multiply integers at half again the cost: from 1 046n³ to
        // 1 188n³, and to 1 303n³ on the machine that shares no closed
        // subterm.
        Law::Growth(growth(
            "model_forward_hard s (dense weights, width n, 4 bits) tokens",
            Workload::new(by_width),
            &DENSE_PATTERNS,
            8..=10,
            Shape::Bounded { degree: 3, leading: 800..=1_400 },
        )),
        // A product adds its second operand once for every signed digit of
        // its first that is not zero, and a sum or a rounding costs a few
        // steps a bit: the terms in b still weigh at these sizes, and the
        // count per b² falls by about a seventh from 14 bits to 20: from
        // 2 154b² to 2 784b², and to 2 912b² on the machine that shares no
        // closed subterm.
        Law::Growth(growth(
            "model_forward_hard s (dense weights, width 4, b bits) tokens",
            Workload::new(by_bits),
            &DENSE_PATTERNS,
            14..=20,
            Shape::Bounded { degree: 2, leading: 1_600..=3_200 },
        )),
        // From the third copy of the block on, every copy costs what the
        // third does: an exact count a block for given tokens, 24 289 to
        // 24 377 (26 545 on the machine that shares no closed subterm).
        Law::Growth(growth(
            "model_forward_hard (reversal with its block k times) tokens",
            stacked(transformers, Demonstration::Reversal),
            &TOKEN_PATTERNS,
            2..=6,
            Shape::Polynomial { degree: 1, leading: 18_000..=30_000 },
        )),
        // The same, with a count a block that depends on which positions
        // the tokens point at: only the value rows selected are computed,
        // and the output projection of every position. 22 736 to 23 259
        // (25 343 on the machine that shares no closed subterm).
        Law::Growth(growth(
            "model_forward_hard (indirection with its block k times) tokens",
            stacked(transformers, Demonstration::Indirection),
            &TOKEN_PATTERNS,
            2..=6,
            Shape::Polynomial { degree: 1, leading: 17_000..=28_500 },
        )),
        // What is alive at once grows with the weights and the sequence,
        // both n²: the peak on a machine that collects whenever the heap
        // has doubled, from the start. The activations of a position,
        // prepared once, stay alive while every row of the matrix adds
        // them up: from 294n² to 341n², and to 371n² on the machine that
        // shares no closed subterm, stated from a width of 8 as the steps
        // are.
        Law::Growth(Growth {
            unit: Unit::PeakSurvivors,
            machine: MachineOptions {
                collection: CollectionPolicy::STRESS,
                ..MachineOptions::DEFAULT
            },
            ..growth(
                "model_forward_hard s (dense weights, width n, 4 bits) tokens, at its peak",
                Workload::new(by_width),
                &DENSE_PATTERNS,
                8..=10,
                Shape::Bounded { degree: 2, leading: 240..=420 },
            )
        }),
    ]
}
