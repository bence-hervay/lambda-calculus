//! How the cost of a draw grows with the number of logits: those past the
//! table's reach, which are most of a large vocabulary, those within it,
//! and weights that are zero. The first law and the last together bound a
//! draw in the two numbers that decide it, of all the logits and of those
//! within reach. Every workload starts from the state
//! [`START`], the 10 000th from seed 1, which has as many bits as most
//! states have.

use lambda_reduce::MachineOptions;
use lambda_term::TermId;

use super::Samples;
use super::table::{LengthLimit, SamplingTable, TableOptions};
use crate::cost::DEFAULT_NODE_LIMIT;
use crate::cost::law::{Growth, Input, Pattern, Shape, Unit, Workload};
use crate::encoding::Encoding;
use crate::library::Library;
use crate::number::{Integer, Natural};
use crate::typed::List;
use crate::typed::number::{Binary, Signed};

/// The state every workload starts from.
pub(super) const START: u64 = 399_268_537;

/// The logits of a size: this many blocks of them.
const BLOCK: u64 = 128;

/// The greatest logit of a workload: ten nats, with eight bits after the
/// point.
const GREATEST: i64 = 2_560;

/// A logit far below the greatest: thirty nats below, past the table at
/// the temperature 1, which reaches about eleven.
const FAR: i64 = GREATEST - 7_680;

/// A pattern whose bits do not matter: only the size does.
const SIZE_ONLY: [Pattern; 1] = [Pattern::Ones];

/// The table at the temperature 1.
pub(super) fn table_at_one() -> SamplingTable {
    SamplingTable::exponential(TableOptions::DEFAULT, LengthLimit::DEFAULT)
        .expect("the table at the temperature 1 is short")
}

/// The table at the temperature 1, as a term.
fn table(library: &mut Library) -> TermId {
    let table = table_at_one();
    table.term(library.store_mut(), DEFAULT_NODE_LIMIT).expect("its term is small").term().term()
}

/// `count` logits all within the table's reach, the first drawn: the
/// greatest first, and the others at the table's last distance, whose
/// weight is the least the table has. The greatest weighs so much more
/// than all the others together that the draw from [`START`] picks it at
/// every size of its law, so that the search stops at once.
pub(super) fn within_reach(count: usize) -> Vec<Integer> {
    let last = table_at_one().entries().len() - 1;
    let edge = GREATEST - i64::try_from(last).expect("a short table");
    let mut row = vec![Integer::from(GREATEST)];
    row.resize(count, Integer::from(edge));
    row
}

/// The sizes of the laws: `BLOCK × k` logits.
pub(super) const SIZES: std::ops::RangeInclusive<u64> = 2..=8;

/// The list of `logits`.
fn logits(library: &mut Library, logits: Vec<Integer>) -> TermId {
    List::<Signed>::encode(&logits, library.store_mut()).term()
}

/// The binary numeral of `value`.
fn binary(library: &mut Library, value: u64) -> TermId {
    Binary::encode(&Natural::from(value), library.store_mut()).term()
}

/// The laws of the group.
pub(super) fn laws(samples: &Samples) -> Vec<Growth> {
    let by_logits = samples.logits().term().term();
    let weighted = samples.weighted().term().term();
    vec![
        // Logits past the table's reach, the greatest last: each is
        // compared with the greatest and with the greatest less the
        // table's length, and its weight of zero is passed over twice.
        // 46 600 to 50 200 beta-steps for 128 logits (54 000 to 57 700
        // without closed sharing), falling with the size as the one draw
        // is shared among more logits.
        Growth {
            name: "sample_logits (table at 1) ((128k − 1) × −5120, 2560) 399268537".into(),
            workload: Workload::new(move |library, input: Input| {
                let count = (BLOCK * input.size) as usize;
                let mut row = vec![Integer::from(FAR); count - 1];
                row.push(Integer::from(GREATEST));
                let (table, row, start) =
                    (table(library), logits(library, row), binary(library, START));
                library.store_mut().app_many(by_logits, [table, row, start])
            }),
            patterns: SIZE_ONLY.to_vec(),
            sizes: 2..=8,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Bounded { degree: 1, leading: 35_000..=69_000 },
        },
        // Logits that are all the greatest: each has the weight of the
        // distance 0, is added to the total, and is passed over by the
        // search up to the index drawn, which the state and the size
        // decide: 116 000 to 153 000 beta-steps for 128 logits (124 000 to
        // 166 000 without closed sharing), a wide band because how far the
        // search goes is drawn.
        Growth {
            name: "sample_logits (table at 1) (128k × 2560) 399268537".into(),
            workload: Workload::new(move |library, input: Input| {
                let count = (BLOCK * input.size) as usize;
                let row = vec![Integer::from(GREATEST); count];
                let (table, row, start) =
                    (table(library), logits(library, row), binary(library, START));
                library.store_mut().app_many(by_logits, [table, row, start])
            }),
            patterns: SIZE_ONLY.to_vec(),
            sizes: 2..=8,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Bounded { degree: 1, leading: 87_000..=170_000 },
        },
        // Weights of zero before a last one of one: each is passed over by
        // the total and by the search, which count it. 5 600 to 7 000
        // beta-steps for 128 weights (6 200 to 7 700 without closed
        // sharing), falling with the size as the one draw is shared among
        // more weights.
        Growth {
            name: "sample_weighted ((128k − 1) × 0, 1) 399268537".into(),
            workload: Workload::new(move |library, input: Input| {
                let count = (BLOCK * input.size) as usize;
                let mut weights = vec![Natural::zero(); count - 1];
                weights.push(Natural::one());
                let weights = List::<Binary>::encode(&weights, library.store_mut()).term();
                let start = binary(library, START);
                library.store_mut().app_many(weighted, [weights, start])
            }),
            patterns: SIZE_ONLY.to_vec(),
            sizes: 2..=8,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Bounded { degree: 1, leading: 4_200..=8_300 },
        },
        // Logits all within the table's reach, the first drawn: each is
        // compared, its weight looked up and added to the total, and the
        // search stops at the first. 61 000 to 65 000 beta-steps for 128
        // logits (65 600 to 69 400 without closed sharing), falling with
        // the size. With the first law, whose search passes every logit,
        // this bounds a draw from n logits of which m are within reach:
        // it costs no more than the first law's cost of n and this law's
        // of m together.
        Growth {
            name: "sample_logits (table at 1) (2560, (128k − 1) × at the edge) 399268537".into(),
            workload: Workload::new(move |library, input: Input| {
                let count = (BLOCK * input.size) as usize;
                let (table, row, start) =
                    (table(library), logits(library, within_reach(count)), binary(library, START));
                library.store_mut().app_many(by_logits, [table, row, start])
            }),
            patterns: SIZE_ONLY.to_vec(),
            sizes: SIZES,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Bounded { degree: 1, leading: 46_000..=77_000 },
        },
    ]
}
