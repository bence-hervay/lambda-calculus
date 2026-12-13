//! The float model as the source of the weights a journal names.

use lambda_library::{Encoding, Float32, Floating, List};
use lambda_term::{TermId, TermStore};

use crate::journal::{ModelPart, UnpackError, WeightSource, WeightsRef};
use crate::model::{FloatMatrix, FloatModel, Tensor};

/// The matrix of `model` that is `part`, if it has one.
fn matrix(model: &FloatModel, part: ModelPart) -> Option<&FloatMatrix> {
    let ModelPart::Matrix { tensor, layer } = part else { return None };
    let Some(layer) = layer else {
        return (tensor == Tensor::Classifier).then(|| model.classifier());
    };
    let layer = model.weights().layers.get(usize::try_from(layer).ok()?)?;
    match tensor {
        Tensor::Query => Some(&layer.query),
        Tensor::Key => Some(&layer.key),
        Tensor::Value => Some(&layer.value),
        Tensor::Output => Some(&layer.output),
        Tensor::Gate => Some(&layer.gate),
        Tensor::Up => Some(&layer.up),
        Tensor::Down => Some(&layer.down),
        Tensor::Embedding
        | Tensor::AttentionNorm
        | Tensor::FeedForwardNorm
        | Tensor::FinalNorm
        | Tensor::RotaryCosines
        | Tensor::RotarySines
        | Tensor::Classifier => None,
    }
}

/// Rows of a matrix, as the list of lists of binary32 numbers that a
/// float weight product applies `float_matrix_apply` to.
impl WeightSource for FloatModel {
    fn weights(&self, weights: WeightsRef, store: &mut TermStore) -> Result<TermId, UnpackError> {
        let (start, end) = (weights.rows.start as usize, weights.rows.end as usize);
        let matrix = matrix(self, weights.part)
            .filter(|matrix| start <= end && end <= matrix.rows())
            .ok_or(UnpackError::NoWeights { weights })?;
        let columns = matrix.columns();
        let rows: Vec<Vec<Floating<24, 8>>> = matrix.entries()[start * columns..end * columns]
            .chunks_exact(columns.max(1))
            .map(|row| row.iter().copied().map(Floating::from_f32).collect())
            .collect();
        Ok(List::<List<Float32>>::encode(&rows, store).term())
    }
}
