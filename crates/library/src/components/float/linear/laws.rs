//! What products of matrices with vectors cost in binary32: a `k × k`
//! matrix times a vector, and a matrix of `k` rows of eight entries times
//! a vector, whose entries are prepared once for all the rows, so that
//! every row costs its eight products and sums alone; and the second with
//! weights of bfloat16, read in their own bits; and the exactly rounded
//! dot product of `k` entries in binary32 and in binary64, its one
//! rounding counted against the band of a short one.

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

/// `float_matrix_apply_widened bfloat16 float32 m v` for a matrix of `k`
/// rows of eight weights of bfloat16 and a vector of activations of
/// binary32, drawn as the steps of dot products in each format are.
fn applied_widened(matrix_apply: TermId) -> Workload {
    Workload::new(move |library, input| {
        let cons = library.lookup("cons").expect("the standard library has lists");
        let nil = library.lookup("nil").expect("the standard library has lists");
        let weights = dot_steps::<8, 8>(Input { size: input.size * 8, ..input });
        let activations = dot_steps::<24, 8>(Input { size: 8, ..input });
        let store = library.store_mut();
        let mut matrix = nil;
        for row in weights.chunks(8).rev() {
            let row: Vec<Floating<8, 8>> = row.iter().map(|step| step.0).collect();
            let row = List::<Float<8, 8>>::encode(&row, store).term();
            matrix = store.app_many(cons, [row, matrix]);
        }
        let vector = list(&activations.iter().map(|step| step.1).collect(), store);
        let (narrow, format) = (format(8, 8, store), format(24, 8, store));
        store.app_many(matrix_apply, [narrow, format, matrix, vector])
    })
}

/// `float_vector_dot_widened bfloat16 float32 w x` for `k` weights of
/// bfloat16 and `k` activations of binary32.
fn dot_widened(vector_dot: TermId) -> Workload {
    Workload::new(move |library, input| {
        let weights = dot_steps::<8, 8>(input);
        let activations = dot_steps::<24, 8>(input);
        let store = library.store_mut();
        let weights: Vec<Floating<8, 8>> = weights.iter().map(|step| step.0).collect();
        let weights = List::<Float<8, 8>>::encode(&weights, store).term();
        let vector = list(&activations.iter().map(|step| step.1).collect(), store);
        let (narrow, format) = (format(8, 8, store), format(24, 8, store));
        store.app_many(vector_dot, [narrow, format, weights, vector])
    })
}

/// `float_vector_dot_exact format w x` for `k` weights and `k` activations
/// of the format of `P` and `W`, drawn as the steps of a dot product are.
fn dot_exact<const P: usize, const W: usize>(vector_dot_exact: TermId) -> Workload {
    Workload::new(move |library, input| {
        let steps = dot_steps::<P, W>(input);
        let store = library.store_mut();
        let (weights, activations): (Vec<_>, Vec<_>) = steps.into_iter().unzip();
        let weights = List::<Float<P, W>>::encode(&weights, store).term();
        let activations = List::<Float<P, W>>::encode(&activations, store).term();
        let format = format(P as u64, W as u64, store);
        store.app_many(vector_dot_exact, [format, weights, activations])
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
    let matrix_apply_widened = linear.matrix_apply_widened::<8, 24, 8, 2, 3>().term().term();
    let vector_dot_widened = linear.vector_dot_widened::<8, 24, 8, 3>().term().term();
    let vector_dot_exact = linear.vector_dot_exact::<24, 8, 3>().term().term();
    vec![
        Growth {
            sizes: 4..=24,
            ..law(
                "float_vector_dot_widened, k bfloat16 weights and k binary32 activations",
                dot_widened(vector_dot_widened),
                1,
                2_300,
                3_990,
            )
        },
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
        Growth {
            sizes: 4..=24,
            ..law(
                "float_matrix_apply_widened, k rows of eight bfloat16 times a binary32 vector",
                applied_widened(matrix_apply_widened),
                1,
                10_400,
                17_900,
            )
        },
        Growth {
            sizes: 16..=48,
            ..law(
                "float_vector_dot_exact, k entries of binary32 summed exactly",
                dot_exact::<24, 8>(vector_dot_exact),
                1,
                2_200,
                3_840,
            )
        },
        Growth {
            sizes: 16..=48,
            ..law(
                "float_vector_dot_exact, k entries of binary64 summed exactly",
                dot_exact::<53, 11>(vector_dot_exact),
                1,
                6_030,
                10_550,
            )
        },
    ]
}
