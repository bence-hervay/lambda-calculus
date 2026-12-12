//! What products of matrices with vectors cost in binary32: a `k × k`
//! matrix times a vector, and a matrix of `k` rows of eight entries times
//! a vector, whose entries are prepared once for all the rows, so that
//! every row costs its eight products and sums alone.

use lambda_reduce::MachineOptions;
use lambda_term::{TermId, TermStore};

use super::FloatLinear;
use crate::components::float::operands::{RANDOM, dot_steps};
use crate::cost::law::{Growth, Input, Shape, Unit, Workload};
use crate::encoding::Encoding;
use crate::encoding::float::format;
use crate::number::Floating;
use crate::typed::{Float, List};

/// Numbers of binary32.
type Numbers = Vec<Floating<24, 8>>;

/// The term of a list of numbers.
fn list(numbers: &Numbers, store: &mut TermStore) -> TermId {
    List::<Float<24, 8>>::encode(numbers, store).term()
}

/// `float_matrix_apply float32 m v` for a matrix of `rows(k)` rows and
/// `columns(k)` columns of weights and a vector of activations, drawn
/// from the bits of the input as the steps of a dot product are.
fn applied(matrix_apply: TermId, rows: fn(u64) -> u64, columns: fn(u64) -> u64) -> Workload {
    Workload::new(move |library, input| {
        let cons = library.lookup("cons").expect("the standard library has lists");
        let nil = library.lookup("nil").expect("the standard library has lists");
        let (row_count, column_count) = (rows(input.size), columns(input.size));
        let steps = dot_steps::<24, 8>(Input { size: (row_count + 1) * column_count, ..input });
        let columns = usize::try_from(column_count).expect("a law's size fits");
        let (weights, activations) = steps.split_at(steps.len() - columns);
        let store = library.store_mut();
        let mut matrix = nil;
        for row in weights.chunks(columns).rev() {
            let row = list(&row.iter().map(|step| step.0).collect(), store);
            matrix = store.app_many(cons, [row, matrix]);
        }
        let vector = list(&activations.iter().map(|step| step.1).collect(), store);
        let format = format(24, 8, store);
        store.app_many(matrix_apply, [format, matrix, vector])
    })
}

/// A law of the beta-steps on the default machine.
fn law(name: &'static str, workload: Workload, degree: u32, low: u64, high: u64) -> Growth {
    Growth {
        name: name.into(),
        workload,
        patterns: RANDOM.to_vec(),
        sizes: 4..=10,
        unit: Unit::BetaSteps,
        machine: MachineOptions::DEFAULT,
        shape: Shape::Bounded { degree, leading: low..=high },
    }
}

/// The laws of the group.
pub(super) fn laws(linear: &FloatLinear) -> Vec<Growth> {
    let matrix_apply = linear.matrix_apply::<24, 8, 2, 3>().term().term();
    vec![
        law(
            "float_matrix_apply, a k × k matrix times a vector in binary32",
            applied(matrix_apply, |size| size, |size| size),
            2,
            1930,
            3540,
        ),
        Growth {
            sizes: 4..=24,
            ..law(
                "float_matrix_apply, k rows of eight times a vector in binary32",
                applied(matrix_apply, |size| size, |_| 8),
                1,
                14_780,
                28_500,
            )
        },
    ]
}
