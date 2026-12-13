//! The model as the library's `BitNet` components hold it: every matrix a
//! [`TernaryMatrix`] of the library, four weights a byte, its scale and
//! every gain a number of the format the components compute in.

use lambda_library::Floating;
use lambda_library::Lifetime;
use lambda_library::components::model::bitnet::{
    Bfloat16, Embedding, FeedForwardWeights, TernaryMatrix, TernaryRow, Trit,
};

use super::model::{BitNetModel, BitNetModelLayer};
use crate::huggingface::bitnet::{BitNetMatrix, BitNetNorm, Ternary, TernaryMatrix as Packed};

/// `x` in the format of precision `P` and exponent width `W`, rounded once
/// if it does not fit; exact in binary32 and binary64, as the pass's
/// `F::from_f32` is.
fn number<const P: usize, const W: usize>(x: f32) -> Floating<P, W> {
    Floating::<24, 8>::from_f32(x).convert::<P, W>()
}

/// The numbers of `values` in the format `P`, `W`.
#[must_use]
pub fn numbers<const P: usize, const W: usize>(values: &[f32]) -> Vec<Floating<P, W>> {
    values.iter().map(|&x| number(x)).collect()
}

/// The library's trit of a weight of the checkpoint.
const fn trit(weight: Ternary) -> Trit {
    match weight {
        Ternary::Negative => Trit::Negative,
        Ternary::Zero => Trit::Zero,
        Ternary::Positive => Trit::Positive,
    }
}

/// `matrix` as the library holds it, a row at a time, with its scale in
/// the format `P`, `W`.
///
/// # Panics
///
/// Panics if the matrix has no rows, which a checkpoint the reader took
/// never has.
#[must_use]
pub fn ternary_matrix<const P: usize, const W: usize>(matrix: &Packed<'_>) -> TernaryMatrix<P, W> {
    let mut row = vec![Ternary::Zero; matrix.columns()];
    let rows = (0..matrix.rows())
        .map(|number| {
            matrix.read_row(number, &mut row);
            row.iter().map(|&weight| trit(weight)).collect::<TernaryRow>()
        })
        .collect();
    TernaryMatrix::new(rows, number(matrix.scale().value()))
        .expect("a checkpoint's matrix has rows of one length")
}

/// The feed-forward part of `layer`, layer `number` of the model, in the
/// format `P`, `W`, its matrices held for `lifetime`.
#[must_use]
pub fn feed_forward_weights<const P: usize, const W: usize>(
    layer: &BitNetModelLayer<'_>,
    number: usize,
    lifetime: Lifetime,
) -> FeedForwardWeights<P, W> {
    let matrix = |which| ternary_matrix(layer.matrix(which));
    FeedForwardWeights::new(
        number,
        numbers(layer.gains(BitNetNorm::PostAttention)),
        [matrix(BitNetMatrix::Gate), matrix(BitNetMatrix::Up), matrix(BitNetMatrix::Down)],
        numbers(layer.gains(BitNetNorm::FeedForwardSub)),
        lifetime,
    )
}

/// The embedding of `model`, whose numbers are bfloat16 read as binary32,
/// as the library holds it.
///
/// # Panics
///
/// Panics if a number of the embedding is not a bfloat16, which the
/// reader never gives.
#[must_use]
pub fn embedding(model: &BitNetModel<'_>) -> Embedding {
    let rows = (0..model.shape().vocabulary()).map(|token| {
        model
            .embedding_row(token)
            .iter()
            .map(|&x| {
                let number = Floating::<24, 8>::from_f32(x);
                let narrowed: Bfloat16 = number.convert();
                assert_eq!(narrowed.convert::<24, 8>(), number, "a bfloat16");
                narrowed
            })
            .collect()
    });
    Embedding::new(rows).expect("an embedding of rows of one length")
}
