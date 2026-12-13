//! The integer model as the source of the weights a journal names.

use lambda_library::{Encoding, Integer, List, Signed};
use lambda_term::{TermId, TermStore};

use super::matrix::IntegerMatrix;
use super::model::IntegerModel;
use crate::journal::{ModelPart, UnpackError, WeightSource, WeightsRef};
use crate::model::Tensor;

impl IntegerModel {
    /// The matrix that is `part`, if the model has one.
    #[must_use]
    pub fn matrix(&self, part: ModelPart) -> Option<&IntegerMatrix> {
        let ModelPart::Matrix { tensor, layer } = part else { return None };
        let Some(layer) = layer else {
            return (tensor == Tensor::Classifier).then_some(&self.classifier);
        };
        let layer = self.layers.get(usize::try_from(layer).ok()?)?;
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
}

/// Rows of a quantised matrix, as the list of lists of the library's
/// integers that a weight product applies `integer_matrix_apply` to.
impl WeightSource for IntegerModel {
    fn weights(&self, weights: WeightsRef, store: &mut TermStore) -> Result<TermId, UnpackError> {
        let (start, end) = (weights.rows.start as usize, weights.rows.end as usize);
        let matrix = self
            .matrix(weights.part)
            .filter(|matrix| start <= end && end <= matrix.rows())
            .ok_or(UnpackError::NoWeights { weights })?;
        let columns = matrix.columns();
        let rows: Vec<Vec<Integer>> = matrix.weights()[start * columns..end * columns]
            .chunks_exact(columns.max(1))
            .map(|row| row.iter().map(|&weight| Integer::from(i64::from(weight))).collect())
            .collect();
        Ok(List::<List<Signed>>::encode(&rows, store).term())
    }
}
