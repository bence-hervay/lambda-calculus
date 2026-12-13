//! How the cost of the plain product of ternary rows grows: by the weights
//! of the rows, and by the columns for the preparation they share. It is
//! the cost any faster product is measured against.

use lambda_reduce::MachineOptions;

use super::BitNet;
use super::matrix::{TernaryRow, Trit};
use super::types::SignedTrits;
use crate::cost::law::{Growth, Input, Pattern, Seed, Shape, Unit, Workload};
use crate::encoding::Encoding;
use crate::number::Integer;
use crate::typed::{List, Signed};

/// The rows of the matrix a law applies.
const ROWS: usize = 16;

/// A ternary matrix of sixteen rows of `k` weights, about 42% of them
/// zero as in `BitNet`'s matrices, and `k` activations of eight bits, from
/// −127 to 127, drawn from the seed of the input.
fn ternary_rows(input: Input) -> (Vec<TernaryRow>, Vec<Integer>) {
    let Pattern::Random(Seed(seed)) = input.pattern else {
        unreachable!("the law of rows is measured on random inputs only")
    };
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ input.size.wrapping_add(1);
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let columns = usize::try_from(input.size).expect("a law's size fits a usize");
    let mut weight = || match next() % 100 {
        draw if draw < 42 => Trit::Zero,
        draw if draw % 2 == 0 => Trit::Positive,
        _ => Trit::Negative,
    };
    let matrix = (0..ROWS).map(|_| (0..columns).map(|_| weight()).collect()).collect();
    let vector = (0..columns).map(|_| Integer::from((next() % 255) as i64 - 127)).collect();
    (matrix, vector)
}

/// The group's laws.
pub(super) fn laws(group: &BitNet) -> Vec<Growth> {
    let (prepare, row) = (group.prepare_ternary().term().term(), group.ternary_row().term().term());
    vec![
        // Sixteen rows on one prepared vector: per column, sixteen weights
        // added, taken away or passed over, and the preparation of one
        // activation, which a matrix of more rows shares further. Each
        // row's accumulator is read back once, which counts against the
        // band at the small sizes; from 64 columns on the cost a column
        // spans about 700 to 760 beta-steps.
        Growth {
            name: "model_bitnet_ternary_row on 16 × k (42% zero, 8-bit activations)".into(),
            workload: Workload::new(move |library, input| {
                let (matrix, vector) = ternary_rows(input);
                let program = library
                    .parse("λprepare row rows v. (λp. map (λr. row p r) rows) (prepare v)")
                    .expect("the standard library has map");
                let store = library.store_mut();
                let rows = List::<SignedTrits>::encode(&matrix, store).term();
                let vector = List::<Signed>::encode(&vector, store).term();
                [prepare, row, rows, vector]
                    .into_iter()
                    .fold(program, |term, argument| store.app(term, argument))
            }),
            patterns: vec![Pattern::Random(Seed(1)), Pattern::Random(Seed(2))],
            sizes: 64..=128,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Bounded { degree: 1, leading: 560..=940 },
        },
    ]
}
