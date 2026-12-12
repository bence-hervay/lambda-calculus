//! What products of matrices with vectors cost in binary32: a `k × k`
//! matrix times one vector, its rows compiled on the way, and the same
//! matrix compiled once and applied to `k` vectors, where every product
//! after the first reuses the compiled rows.

use lambda_reduce::MachineOptions;
use lambda_term::{Index, TermId, TermStore};

use super::FloatLinear;
use crate::components::float::operands::{RANDOM, dot_steps};
use crate::cost::law::{Growth, Input, Shape, Unit, Workload};
use crate::encoding::Encoding;
use crate::encoding::float::format;
use crate::number::Floating;
use crate::typed::{Float, List};

/// Numbers of binary32.
type Numbers = Vec<Floating<24, 8>>;

/// A `k × k` matrix of weights and `vectors` vectors of activations,
/// drawn from the bits of the input as the steps of a dot product are.
fn operands(input: Input, vectors: u64) -> (Vec<Numbers>, Vec<Numbers>) {
    let size = usize::try_from(input.size).expect("a law's size fits");
    let steps = dot_steps::<24, 8>(Input { size: input.size * (input.size + vectors), ..input });
    let (weights, activations) = steps.split_at(size * size);
    let matrix = weights.chunks(size).map(|row| row.iter().map(|step| step.0).collect()).collect();
    let vectors =
        activations.chunks(size).map(|vector| vector.iter().map(|step| step.1).collect()).collect();
    (matrix, vectors)
}

/// The term of a list of numbers.
fn list(numbers: &Numbers, store: &mut TermStore) -> TermId {
    List::<Float<24, 8>>::encode(numbers, store).term()
}

/// `(λproduct. [product v₁, …, product v_j]) (float_matrix_apply float32 m)`
/// for a `k × k` matrix `m` and `j = vectors(k)` vectors: the product of
/// `m` bound once, by a binding, and applied to every vector.
fn applied(matrix_apply: TermId, vectors: fn(u64) -> u64) -> Workload {
    Workload::new(move |library, input| {
        let cons = library.lookup("cons").expect("the standard library has lists");
        let nil = library.lookup("nil").expect("the standard library has lists");
        let (matrix, activations) = operands(input, vectors(input.size));
        let store = library.store_mut();
        let mut rows = nil;
        for row in matrix.iter().rev() {
            let row = list(row, store);
            rows = store.app_many(cons, [row, rows]);
        }
        let product = store.var(Index::ZERO);
        let mut results = nil;
        for vector in &activations {
            let vector = list(vector, store);
            let result = store.app(product, vector);
            results = store.app_many(cons, [result, results]);
        }
        let format = format(24, 8, store);
        let compiled = store.app_many(matrix_apply, [format, rows]);
        let body = store.abs(results);
        store.app(body, compiled)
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
            applied(matrix_apply, |_| 1),
            2,
            2720,
            4890,
        ),
        Growth {
            sizes: 3..=7,
            ..law(
                "float_matrix_apply, a k × k matrix compiled once times k vectors in binary32",
                applied(matrix_apply, |size| size),
                3,
                1960,
                3600,
            )
        },
    ]
}
