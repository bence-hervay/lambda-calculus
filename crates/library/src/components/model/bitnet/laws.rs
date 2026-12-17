//! How the cost of a step grows: in the positions its log holds.

use lambda_reduce::MachineOptions;
use lambda_term::TermId;

use super::BitNet;
use super::classifier::Reach;
use super::step::{BitNetEntry, EntryValue, ModelParts, checked_model_with, natively};
use crate::TokenId;
use crate::cost::law::{Growth, Input, Law, Pattern, Seed, Shape, Unit, Workload, split_mix};
use crate::encoding::Encoding;
use crate::library::Library;
use crate::typed::{List, Token};

/// The patterns the law is measured on: the tokens of the log are drawn
/// from their seeds.
const PATTERNS: [Pattern; 2] = [Pattern::Random(Seed(1)), Pattern::Random(Seed(2))];

/// `model_bitnet_float32_step m l 1` for the model `m` the group's checks
/// use, its context one position longer than the log, and the log `l` of
/// `n` tokens drawn on the pattern, each made by the native step.
///
/// # Panics
///
/// Panics if the pattern is not random: a log's tokens are drawn from a
/// seed.
fn step_after_a_log(library: &mut Library, input: Input) -> TermId {
    let Pattern::Random(Seed(seed)) = input.pattern else {
        panic!("a log's tokens are drawn on a random pattern, not {}", input.pattern)
    };
    let length = usize::try_from(input.size).expect("a log that fits in memory");
    let weights = checked_model_with::<24, 8>(length + 1, Reach::BEST);
    let vocabulary = u64::try_from(weights.shape().sizes().vocabulary).expect("a vocabulary");
    let mut draws = split_mix(seed, input.size);
    let mut log: Vec<EntryValue<24, 8>> = Vec::with_capacity(length);
    for _ in 0..length {
        let token = u32::try_from(draws.next_u64() % vocabulary).expect("a token below five");
        let (entry, _) = natively(&weights, &log, TokenId::new(token));
        log.push(entry);
    }
    let function = library.lookup("model_bitnet_float32_step").expect("the model family is loaded");
    let store = library.store_mut();
    let arguments = [
        ModelParts::<24, 8>::encode(&weights, store).term(),
        <List<BitNetEntry<24, 8>>>::encode(&log, store).term(),
        Token::encode(&TokenId::new(1), store).term(),
    ];
    store.app_many(function, arguments)
}

/// The laws of the group.
pub(super) fn laws(_bitnet: &BitNet) -> Vec<Law> {
    vec![
        // A position of the log costs its score, its exponential and its
        // share of the values, and its key and value are read out of the
        // log on the way; the layer's products, the embedding and the
        // classifier cost the same whatever the log, about a third of a
        // step at these lengths, and fall per position as the log grows:
        // from 45 000n to 51 600n from a log of 24 to one of 32, and to
        // 55 600n on the machine that shares no closed subterm.
        Law::Growth(Growth {
            name: "model_bitnet_float32_step (one layer two wide) (log of n) 1".into(),
            workload: Workload::new(step_after_a_log),
            patterns: PATTERNS.to_vec(),
            sizes: 24..=32,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Bounded { degree: 1, leading: 36_000..=60_000 },
        }),
    ]
}
